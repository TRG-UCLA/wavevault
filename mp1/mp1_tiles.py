"""Tiling experiments on model problem 1 (2D SH basin).

A region of the grid is cut into rectangular tiles by node lines (vertical lines = grid columns,
horizontal lines = grid rows). Neighbouring tiles share their wall, so every line is stored once.
Restoring every tile from rest with the stored wall displacements imposed is the same arithmetic as
one run on the whole grid in which the line nodes are overwritten at every step: the stencil of an
interior node reaches only its eight neighbours, so prescribed lines decouple the tiles exactly.
`run_batch` advances several such problems at once (first axis = problem), which lets a reference
run and several tilings march in lockstep and be compared in float64 without storing the field.

Arrays are indexed [z, x] as in mp1_solver; batched arrays are [c, z, x].
"""
import numpy as np

from mp1_compress import interp_matrix, time_kernel, HALF_X, BETA_X


# ----------------------------------------------------------------------------- batched solver
def lumped_mass_b(rho, h):
    M = np.zeros(rho.shape[:-2] + (rho.shape[-2] + 1, rho.shape[-1] + 1))
    me = rho * h * h / 4.0
    M[..., :-1, :-1] += me
    M[..., :-1, 1:] += me
    M[..., 1:, 1:] += me
    M[..., 1:, :-1] += me
    return M


def apply_K_b(u, mu6, out):
    """out = K u, batched over leading axes; same arithmetic as mp1_solver.apply_K."""
    a = u[..., :-1, :-1]
    b = u[..., :-1, 1:]
    c = u[..., 1:, 1:]
    d = u[..., 1:, :-1]
    s = a + b + c + d
    out[...] = 0.0
    out[..., :-1, :-1] += mu6 * (5 * a - s - c)
    out[..., :-1, 1:] += mu6 * (5 * b - s - d)
    out[..., 1:, 1:] += mu6 * (5 * c - s - a)
    out[..., 1:, :-1] += mu6 * (5 * d - s - b)
    return out


def run_batch(mu, rho, h, dt, nt, alpha, sources, impose=None, on_step=None, force_scale=1e9, n_cfg=None):
    """Central-difference run of several problems on the same grid.

    mu, rho : element arrays [nz-1, nx-1] (shared) or [C, nz-1, nx-1]
    alpha   : mass-proportional damping per node [nz, nx] (shared) or [C, nz, nx], or None
    sources : list over problems of lists (row, col, stf[nt])
    impose  : impose(u, n) overwrites prescribed displacements of u[C, nz, nx] at step n
    on_step : on_step(n, u) is called with u at step n (n = 0..nt)
    """
    C = len(sources) if n_cfg is None else n_cfg
    nz, nx = mu.shape[-2] + 1, mu.shape[-1] + 1
    M = lumped_mass_b(rho, h)
    mu6 = mu / 6.0
    u = np.zeros((C, nz, nx))
    u_old = np.zeros((C, nz, nx))
    Ku = np.zeros((C, nz, nx))
    if alpha is None:
        c1, c2 = 1.0, 1.0
    else:
        c1 = 1.0 / (1 + alpha * dt / 2)
        c2 = 1 - alpha * dt / 2
    dt2M = dt * dt / M
    sc, sj, si, stf = [], [], [], []
    for c, lst in enumerate(sources):
        for (j, i, f) in lst:
            sc.append(c); sj.append(int(j)); si.append(int(i)); stf.append(np.asarray(f, float))
    sc, sj, si = np.array(sc, int), np.array(sj, int), np.array(si, int)
    STF = np.array(stf) * force_scale if len(stf) else np.zeros((0, nt))
    if impose is not None:
        impose(u, 0)
    if on_step is not None:
        on_step(0, u)
    for n in range(nt):
        apply_K_b(u, mu6, Ku)
        rhs = -Ku
        if len(sc):
            np.add.at(rhs, (sc, sj, si), STF[:, n])
        u_new = (2 * u - c2 * u_old + dt2M * rhs) * c1
        if impose is not None:
            impose(u_new, n + 1)
        u_old, u = u, u_new
        if on_step is not None:
            on_step(n + 1, u)
    return u


# ----------------------------------------------------------------------------- line records
class LineRecorder2:
    """Full-rate float64 records of whole grid columns (vertical lines) and rows (horizontal lines)."""

    def __init__(self, n_cfg, nt, vcols, hrows, nz, nx):
        self.vcols, self.hrows = np.asarray(vcols), np.asarray(hrows)
        self.V = np.zeros((n_cfg, nt + 1, len(vcols), nz))
        self.H = np.zeros((n_cfg, nt + 1, len(hrows), nx))

    def on_step(self, n, u):
        self.V[:, n] = np.swapaxes(u[:, :, self.vcols], 1, 2)
        self.H[:, n] = u[:, self.hrows, :]


# ----------------------------------------------------------------------------- wall data: thin, code, interpolate
def line_coarse(L, q, p, mirror0=False, keep=None, codec=None):
    """Thin a full-rate line record L[n, j] to every q-th step and p-th node, optionally pass the stored
    array through a lossy codec, and interpolate back along the line only.

    keep : (j_lo, j_hi) node range whose samples are stored (others count as zero)
    Returns (SX, n_values, n_bytes): SX[k, j] = line at coarse time k (step k*q) and every node j.
    """
    j = np.arange(0, L.shape[1], p)
    sel = np.ones(len(j), bool) if keep is None else (j >= keep[0]) & (j <= keep[1])
    S = np.ascontiguousarray(L[::q][:, j[sel]])
    nb = S.size * 4
    Sd = S
    if codec is not None:
        Sd, nb = codec(S)
    Sfull = np.zeros((S.shape[0], len(j)))
    Sfull[:, sel] = Sd
    Wx = interp_matrix(np.arange(L.shape[1]), len(j), p, HALF_X, BETA_X, mirror0=mirror0)
    return Sfull @ Wx.T, int(S.size), int(nb)


class WallData:
    """Wall values for every candidate line node at any step, from thinned and coded line records.

    The values of all candidate lines are held as one array SX[k, m] (coarse time k, line node m);
    `at(n)` interpolates them in time to solver step n.
    """

    def __init__(self, lay, q, nt_out):
        self.lay, self.q, self.nt_out = lay, q, nt_out
        self.SX = None
        self.values = {}      # per line: number of stored values
        self.bytes = {}       # per line: coded bytes
        if q > 1:
            K = nt_out // q + 1 + 40
            self.K = K
            ht, bt = time_kernel(q)
            self.ht = ht
            self.Wt = None
            self._bt = bt

    def set_coarse(self, SX):
        """SX[k, m] for k = 0..K-1 (all coarse times of the record), m over lay.n_nodes."""
        self.SX = np.ascontiguousarray(SX)
        K = SX.shape[0]
        self.K = K
        if self.q > 1:
            self.Wt = interp_matrix(np.arange(self.nt_out + 1), K, self.q, self.ht, self._bt)

    def with_values(self, SX):
        """A copy that shares the time interpolation but holds other coarse values (for example the
        difference of two wall data sets, which is the wall error of one against the other)."""
        w = WallData(self.lay, self.q, self.nt_out)
        w.SX = np.ascontiguousarray(SX)
        w.K = self.K
        if self.q > 1:
            w.Wt = self.Wt
        w.values, w.bytes = self.values, self.bytes
        return w

    def at(self, n):
        if self.q == 1:
            return self.SX[n]
        k0 = max(0, n // self.q - self.ht)
        k1 = min(self.K, n // self.q + self.ht + 2)
        return self.Wt[n, k0:k1] @ self.SX[k0:k1]


class Layout:
    """Candidate lines of a region and the tilings that can be formed from them.

    Region: rows 0..iz1 (row 0 = free surface), columns ix0..ix1. Vertical lines are grid columns in
    `vcols` (rows 0..iz1 imposed), horizontal lines are grid rows in `hrows` (columns ix0..ix1 imposed).
    Line nodes are numbered: vertical line a, row j -> a*(iz1+1) + j ; then horizontal lines.
    """

    def __init__(self, nz, nx, iz1, ix0, ix1, vcols, hrows):
        self.nz, self.nx, self.iz1, self.ix0, self.ix1 = nz, nx, iz1, ix0, ix1
        self.vcols, self.hrows = list(vcols), list(hrows)
        self.nv, self.nh = len(self.vcols), len(self.hrows)
        self.len_v, self.len_h = iz1 + 1, ix1 - ix0 + 1
        self.n_nodes = self.nv * self.len_v + self.nh * self.len_h

    def v_slice(self, a):
        return slice(a * self.len_v, (a + 1) * self.len_v)

    def h_slice(self, b):
        o = self.nv * self.len_v
        return slice(o + b * self.len_h, o + (b + 1) * self.len_h)

    def scatter_index(self, vsel, hsel):
        """(flat grid index, line-node index) of the imposed nodes of a tiling that uses the vertical
        lines vsel and the horizontal lines hsel (lists of positions in vcols / hrows). Horizontal
        lines are written first, so vertical lines win at crossings."""
        gi, li = [], []
        for b in hsel:
            cols = np.arange(self.ix0, self.ix1 + 1)
            gi.append(self.hrows[b] * self.nx + cols)
            li.append(np.arange(self.h_slice(b).start, self.h_slice(b).stop))
        for a in vsel:
            rows = np.arange(0, self.iz1 + 1)
            gi.append(rows * self.nx + self.vcols[a])
            li.append(np.arange(self.v_slice(a).start, self.v_slice(a).stop))
        if not gi:
            return np.zeros(0, int), np.zeros(0, int)
        return np.concatenate(gi), np.concatenate(li)

    def tile_geometry(self, vsel, hsel, h):
        """Tiles formed inside the region by the selected lines (the region's outer lines must be
        selected). Returns a list of dicts with index ranges, area and wall (Dirichlet) perimeter."""
        cols = sorted(self.vcols[a] for a in vsel)
        rows = [0] + sorted(self.hrows[b] for b in hsel)
        tiles = []
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for c0, c1 in zip(cols[:-1], cols[1:]):
                Lx, Lz = (c1 - c0) * h, (r1 - r0) * h
                per = 2 * Lz + Lx + (Lx if r0 > 0 else 0.0)
                tiles.append(dict(r0=r0, r1=r1, c0=c0, c1=c1, Lx=Lx, Lz=Lz, area=Lx * Lz, perimeter=per))
        return tiles


def build_wall_data(lay, V, H, q, p_v, p_h, nt_out, codec=None, exact=False, node_p=None):
    """Thin and code every candidate line of a layout.

    V[n, a, j] : full-rate records of the vertical lines over the whole grid depth (j = 0..nz-1)
    H[n, b, i] : full-rate records of the horizontal lines over the whole grid width (i = 0..nx-1)
    Stored samples: wall extent plus HALF_X coarse intervals of margin for the interpolation
    (vertical lines: below the region; horizontal lines: on both sides). The free surface is an
    even mirror for the vertical lines.
    """
    wd = WallData(lay, 1 if exact else q, nt_out)
    if exact:
        SX = np.zeros((nt_out + 1, lay.n_nodes))
        for a in range(lay.nv):
            SX[:, lay.v_slice(a)] = V[: nt_out + 1, a, : lay.len_v]
            wd.values[("v", a)] = lay.len_v * (nt_out + 1); wd.bytes[("v", a)] = lay.len_v * (nt_out + 1) * 8
        for b in range(lay.nh):
            SX[:, lay.h_slice(b)] = H[: nt_out + 1, b, lay.ix0: lay.ix1 + 1]
            wd.values[("h", b)] = lay.len_h * (nt_out + 1); wd.bytes[("h", b)] = lay.len_h * (nt_out + 1) * 8
        wd.SX = SX
        return wd
    K = (V.shape[0] - 1) // q + 1
    SX = np.zeros((K, lay.n_nodes))
    mv = HALF_X * p_v if p_v > 1 else 0
    mh = HALF_X * p_h if p_h > 1 else 0
    for a in range(lay.nv):
        sx, nv, nb = line_coarse(V[:, a, :], q, p_v, mirror0=True, keep=(0, lay.iz1 + 1 + mv), codec=codec)
        SX[:, lay.v_slice(a)] = sx[:, : lay.len_v]
        wd.values[("v", a)] = nv; wd.bytes[("v", a)] = nb
    for b in range(lay.nh):
        sx, nv, nb = line_coarse(H[:, b, :], q, p_h, mirror0=False, keep=(lay.ix0 - 1 - mh, lay.ix1 + 1 + mh), codec=codec)
        SX[:, lay.h_slice(b)] = sx[:, lay.ix0: lay.ix1 + 1]
        wd.values[("h", b)] = nv; wd.bytes[("h", b)] = nb
    wd.set_coarse(SX)
    return wd


def wall_truth(lay, V, H, nt_out):
    """True values of every candidate line node, T[n, m] for n = 0..nt_out."""
    T = np.zeros((nt_out + 1, lay.n_nodes))
    for a in range(lay.nv):
        T[:, lay.v_slice(a)] = V[: nt_out + 1, a, : lay.len_v]
    for b in range(lay.nh):
        T[:, lay.h_slice(b)] = H[: nt_out + 1, b, lay.ix0: lay.ix1 + 1]
    return T


def wall_error_lines(lay, wd, T, n_max=6400, stride=1):
    """Squared error and squared norm of u, v, a per candidate line (sums over nodes and steps 1..n_max-1)."""
    nn = np.arange(0, n_max + 2)
    R = np.stack([wd.at(int(n)) for n in nn])
    d = R - T[: n_max + 2]
    Tm = T[: n_max + 2]
    out = {}
    for kind, name in (("v", lay.nv), ("h", lay.nh)):
        for a in range(name):
            sl = lay.v_slice(a) if kind == "v" else lay.h_slice(a)
            dd, tt = d[:, sl], Tm[:, sl]
            out[(kind, a)] = dict(
                eu=float((dd[1:-1] ** 2).sum()), nu=float((tt[1:-1] ** 2).sum()),
                ev=float(((dd[2:] - dd[:-2]) ** 2).sum()), nv=float(((tt[2:] - tt[:-2]) ** 2).sum()),
                ea=float(((dd[2:] - 2 * dd[1:-1] + dd[:-2]) ** 2).sum()),
                na=float(((tt[2:] - 2 * tt[1:-1] + tt[:-2]) ** 2).sum()))
    return out


# ----------------------------------------------------------------------------- lockstep comparison
class TileEvaluator:
    """Errors of restored problems (c = 1..C-1) against the reference problem (c = 0), accumulated
    while the batch marches. Per node and per time window: sums of squared error of u and of the
    second time difference (acceleration); totals for the first difference (velocity)."""

    def __init__(self, n_cfg, nz, nx, dt, n_max=6400, stride=4, win=800, direct=None):
        self.dt, self.n_max, self.stride, self.win = dt, n_max, stride, win
        self.nw = n_max // win
        C = n_cfg - 1
        # direct[c] = True: problem c + 1 is driven by a wall error alone (no sources), so that its
        # solution is the error field itself (the problem is linear); nothing is subtracted from it.
        d = np.zeros(C, bool) if direct is None else np.asarray(direct, bool)
        self.refw = np.where(d, 0.0, 1.0)[:, None, None]
        self.Eu = np.zeros((self.nw, C, nz, nx)); self.Nu = np.zeros((self.nw, nz, nx))
        self.Ea = np.zeros((self.nw, C, nz, nx)); self.Na = np.zeros((self.nw, nz, nx))
        self.Ev = np.zeros((C, nz, nx)); self.Nv = np.zeros((nz, nx))
        self.surf = np.zeros((n_cfg, n_max + 2, nx))
        self.e_prev = None      # error at step n-1
        self.e_cur = None       # error at step n
        self.r_prev = None
        self.r_cur = None

    def on_step(self, n, u):
        if n > self.n_max + 1:
            return
        self.surf[:, n] = u[:, 0, :]
        m = n - 1                                   # evaluation step
        need = (m >= 1) and (m % self.stride == 0) and (m <= self.n_max)
        nxt = ((n) % self.stride == 0) or ((n + 1) % self.stride == 0) or need
        if not nxt:
            return
        e = u[1:] - self.refw * u[0]
        r = u[0].copy()
        if need and self.e_cur is not None and self.e_prev is not None:
            w = min((m - 1) // self.win, self.nw - 1)
            ec, rc = self.e_cur, self.r_cur
            self.Eu[w] += ec * ec; self.Nu[w] += rc * rc
            dv = e - self.e_prev; rv = r - self.r_prev
            self.Ev += dv * dv; self.Nv += rv * rv
            da = e - 2 * ec + self.e_prev; ra = r - 2 * rc + self.r_prev
            self.Ea[w] += da * da; self.Na[w] += ra * ra
        self.e_prev, self.e_cur = self.e_cur, e
        self.r_prev, self.r_cur = self.r_cur, r


# ----------------------------------------------------------------------------- coders for the stored arrays
def zfp_codec(tol_rel):
    """ZFP in fixed-accuracy mode with the absolute tolerance tol_rel x (rms of the stored array)."""
    import blosc2

    def codec(Sx):
        rms = float(np.sqrt(np.mean(Sx ** 2))) or 1.0
        s = 1e-3 / (tol_rel * rms)
        A = np.ascontiguousarray(Sx * s, dtype=np.float64)
        if min(A.shape) < 4:
            return Sx.astype(np.float32).astype(float), Sx.size * 4
        cp = dict(codec=blosc2.Codec.ZFP_ACC, codec_meta=253, filters=[blosc2.Filter.NOFILTER], filters_meta=[0],
                  splitmode=blosc2.SplitMode.NEVER_SPLIT)
        b = blosc2.asarray(A, cparams=cp, chunks=A.shape, blocks=A.shape)
        return b[:] / s, int(b.schunk.cbytes)
    return codec


def noise_codec(eps, seed=0):
    """Stand-in for an ideal coder: white noise of relative rms eps on the stored samples."""
    rng = np.random.default_rng(seed)

    def codec(Sx):
        return Sx + eps * np.sqrt(np.mean(Sx ** 2)) * rng.standard_normal(Sx.shape), Sx.size * 4
    return codec


def lowpass_time(SX, fs, f_pass=5.5, f_stop=7.5, beta=12.0, atten=110.0):
    """Zero-phase low-pass along the time axis of stored traces SX[k, m] (sampling rate fs): what a
    decoder can do when the stored rate is higher than the band of the simulation needs. Kaiser
    window; pass band flat to about 1e-5 up to f_pass, stop band from f_stop."""
    from scipy.signal import firwin
    from scipy.ndimage import convolve1d
    n = int(np.ceil((atten - 7.95) / (2.285 * 2 * np.pi * (f_stop - f_pass) / fs))) | 1
    taps = firwin(n, 0.5 * (f_pass + f_stop), window=("kaiser", beta), fs=fs)
    return convolve1d(SX, taps, axis=0, mode="constant")


# ----------------------------------------------------------------------------- fitted (learned) interpolation along a wall line
def _fit_weights(Cf, stored, nnb, eps):
    """Ridge-regression weights that predict every node of a line from the nnb nearest stored nodes.

    Cf : second-moment matrix of the line nodes over the training time samples, Cf = L^T L
    Returns (W[n_line, n_stored], relative in-sample residual per node)."""
    n = Cf.shape[0]
    stored = np.asarray(stored)
    ns = len(stored)
    W = np.zeros((n, ns))
    W[stored, np.arange(ns)] = 1.0
    resid = np.zeros(n)
    targets = np.setdiff1d(np.arange(n), stored)
    if len(targets) == 0:
        return W, resid
    m = min(nnb, ns)
    pos = np.searchsorted(stored, targets)
    lo = np.clip(pos - m // 2, 0, ns - m)
    nb = lo[:, None] + np.arange(m)[None, :]
    Sn = stored[nb]
    Css = Cf[Sn[:, :, None], Sn[:, None, :]]
    cst = Cf[Sn, targets[:, None]]
    ctt = Cf[targets, targets]
    dg = np.einsum("tii->ti", Css)
    load = eps ** 2 * dg + 1e-14 * dg.max(axis=1, keepdims=True) + 1e-300
    A = Css + load[:, :, None] * np.eye(m)[None]
    w = np.linalg.solve(A, cst[:, :, None])[:, :, 0]
    W[targets[:, None], nb] = w
    r2 = ctt - 2 * (w * cst).sum(1) + np.einsum("ti,tij,tj->t", w, Css, w)
    resid[targets] = np.sqrt(np.clip(r2, 0, None) / np.where(ctt > 0, ctt, 1.0))
    return W, resid


def fit_line(Ls, p, nnb=12, eps=3e-4, wmax=2.0, rounds=6, extra=None):
    """Stored nodes and interpolation weights of one wall line.

    Ls    : list of dense training records [n_t, n_line] of the line (one per training simulation)
    p     : every p-th node is stored (plus the last node)
    wmax  : nodes whose weight vector is longer than wmax are stored as well (they would amplify coder
            noise; in the model problem these are nodes that carry a source). None switches this off.
    Returns (stored indices, W[n_line, n_stored], relative in-sample residual per node)."""
    n = Ls[0].shape[1]
    Cf = np.zeros((n, n))
    for L in Ls:
        L = np.asarray(L, float)
        Cf += L.T @ L
    stored = np.arange(0, n, p)
    if stored[-1] != n - 1:
        stored = np.append(stored, n - 1)
    if extra is not None:
        stored = np.union1d(stored, extra)
    for r in range(rounds + 1):
        W, resid = _fit_weights(Cf, stored, nnb, eps)
        if wmax is None or r == rounds:
            break
        bad = np.setdiff1d(np.where(np.sqrt((W ** 2).sum(1)) > wmax)[0], stored)
        if len(bad) == 0:
            break
        stored = np.union1d(stored, bad)
    return stored, W, resid


def select_nodes(Cf, tol, p0=8, nnb=12, eps=3e-4, rounds=5):
    """Adaptive choice of the stored nodes of a line: start from every p0-th node and halve every
    interval that holds a node whose fitted relative residual exceeds tol, until none is left or every
    node is stored. Cf = L^T L of the dense records. Returns (stored, W, residual per node)."""
    n = Cf.shape[0]
    st = np.arange(0, n, p0)
    if st[-1] != n - 1:
        st = np.append(st, n - 1)
    for _ in range(rounds):
        W, res = _fit_weights(Cf, st, nnb, eps)
        new = [(s0 + s1) // 2 for s0, s1 in zip(st[:-1], st[1:]) if s1 - s0 > 1 and (res[s0 + 1: s1] > tol).any()]
        if not new:
            break
        st = np.union1d(st, new)
    W, res = _fit_weights(Cf, st, nnb, eps)
    return st, W, res


def line_moments(lay, train, n_fit=6401):
    """Second-moment matrix L^T L of every candidate line, summed over the training records."""
    mom = {}
    for a in range(lay.nv):
        mom[("v", a)] = sum(np.asarray(Vt[:n_fit, a, : lay.len_v]).T @ np.asarray(Vt[:n_fit, a, : lay.len_v]) for Vt, _ in train)
    for b in range(lay.nh):
        mom[("h", b)] = sum(np.asarray(Ht[:n_fit, b, lay.ix0: lay.ix1 + 1]).T @ np.asarray(Ht[:n_fit, b, lay.ix0: lay.ix1 + 1]) for _, Ht in train)
    return mom


def fit_layout_adaptive(mom, tol, p0=8, nnb=12, eps=3e-4):
    """Adaptive stored nodes and weights for every line (mom from line_moments)."""
    return {k: select_nodes(Cf, tol, p0, nnb, eps) for k, Cf in mom.items()}


def fit_error(mom, fit, keys):
    """Relative rms interpolation error over the lines `keys` on the records behind mom."""
    e = s = 0.0
    for k in keys:
        st, W, _ = fit[k]
        Dm = np.eye(mom[k].shape[0])
        Dm[:, st] -= W
        e += float(np.einsum("ij,jk,ik->", Dm, mom[k], Dm))
        s += float(np.trace(mom[k]))
    return float(np.sqrt(max(e, 0.0) / s))


def fit_layout(lay, train, p, nnb=12, eps=3e-4, wmax=2.0, n_fit=6401):
    """Fit every candidate line of a layout. train = [(V, H), ...] dense line records."""
    fit = {}
    for a in range(lay.nv):
        fit[("v", a)] = fit_line([np.asarray(Vt[:n_fit, a, : lay.len_v]) for Vt, _ in train], p, nnb, eps, wmax)
    for b in range(lay.nh):
        fit[("h", b)] = fit_line([np.asarray(Ht[:n_fit, b, lay.ix0: lay.ix1 + 1]) for _, Ht in train], p, nnb, eps, wmax)
    return fit


def build_wall_data_fit(lay, V, H, q, nt_out, fit, codec=None, nnb=12):
    """Wall data from the stored nodes of `fit` (every q-th step), the other nodes predicted with the
    fitted weights. wd.weight_values counts the weights that would have to be kept with the data."""
    wd = WallData(lay, q, nt_out)
    K = (V.shape[0] - 1) // q + 1
    SX = np.zeros((K, lay.n_nodes))
    wd.weight_values = {}
    for kind, n_lines in (("v", lay.nv), ("h", lay.nh)):
        for a in range(n_lines):
            st, W, _ = fit[(kind, a)]
            if kind == "v":
                S = np.ascontiguousarray(np.asarray(V[::q, a, : lay.len_v])[:, st])
                sl = lay.v_slice(a)
            else:
                S = np.ascontiguousarray(np.asarray(H[::q, a, lay.ix0: lay.ix1 + 1])[:, st])
                sl = lay.h_slice(a)
            Sd, nb = S, S.size * 4
            if codec is not None:
                Sd, nb = codec(S)
            SX[:, sl] = Sd @ W.T
            wd.values[(kind, a)] = int(S.size)
            wd.bytes[(kind, a)] = int(nb)
            wd.weight_values[(kind, a)] = int((W.shape[0] - len(st)) * min(nnb, len(st)))
    wd.set_coarse(SX)
    return wd


class TruthDiff:
    """Wall error of a wall data set against the true line values T[n, m] (full rate)."""

    def __init__(self, wd, Tt):
        self.wd, self.Tt = wd, Tt

    def at(self, n):
        return self.wd.at(n) - self.Tt[n]


def wall_error_nodes(lay, wd, V, H, n_max=6400, chunk=400):
    """Sums over steps 1..n_max of the squared wall error and of the squared true value, per candidate
    line node, for the displacement (eu, nu) and its second time difference (ea, na)."""
    eu = np.zeros(lay.n_nodes); nu = np.zeros(lay.n_nodes); ea = np.zeros(lay.n_nodes); na = np.zeros(lay.n_nodes)
    for n0 in range(0, n_max + 1, chunk):
        n1 = min(n0 + chunk, n_max + 1)
        nn = np.arange(max(n0 - 1, 0), n1 + 1)
        Tm = np.zeros((len(nn), lay.n_nodes))
        for a in range(lay.nv):
            Tm[:, lay.v_slice(a)] = V[nn[0]: nn[-1] + 1, a, : lay.len_v]
        for b in range(lay.nh):
            Tm[:, lay.h_slice(b)] = H[nn[0]: nn[-1] + 1, b, lay.ix0: lay.ix1 + 1]
        R = np.stack([wd.at(int(n)) for n in nn])
        d = R - Tm
        i0 = 1 if n0 > 0 else 1          # first evaluated step of the chunk within nn
        dd, tt = d[i0:-1], Tm[i0:-1]
        eu += (dd ** 2).sum(0); nu += (tt ** 2).sum(0)
        ea += ((d[i0 + 1:] - 2 * d[i0:-1] + d[i0 - 1:-2]) ** 2).sum(0)
        na += ((Tm[i0 + 1:] - 2 * Tm[i0:-1] + Tm[i0 - 1:-2]) ** 2).sum(0)
    return dict(eu=eu, nu=nu, ea=ea, na=na)
