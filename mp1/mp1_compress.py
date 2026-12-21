"""Compression experiments on model problem 1 (2D SH basin): shared tools.

Conventions
-----------
* Fields are indexed [z, x]; row 0 is the free surface; time-step index n = 0..nt.
* The region of interest (ROI) is a free-top block: rows 0..iz1, columns ix0..ix1 of the global grid.
* "Lines" are node lines recorded at full rate during the global run (what an in-situ recorder sees):
    left  wall: columns ix0-1 (e, outside), ix0 (b, wall), ix0+1 (i, first inside), rows 0..iz1+mz
    right wall: columns ix1+1 (e), ix1 (b), ix1-1 (i), same rows
    bottom    : rows iz1+1 (e), iz1 (b), iz1-1 (i), columns ix0-mx..ix1+mx
  The margins mz, mx give band-limited interpolation along a wall support beyond the block corners.
* Three ways to drive the local re-solve of a block from stored boundary data:
    D  Dirichlet   : displacement on the wall nodes (1 field)
    C  Cauchy / DRM: displacement on the wall nodes and on the next layer outside (2 fields), applied
                     as Domain Reduction Method effective forces in a block padded with a sponge
    I  impedance   : g = M_blk u_tt + C u_t + K_blk u on the wall nodes (1 field), i.e. the traction the
                     exterior exerts on the block plus a dashpot term; the block is re-solved with the
                     same dashpots, so errors in g radiate out instead of being trapped.
"""
import numpy as np
import scipy.sparse as sp

from mp1_solver import apply_K, lumped_mass


# ----------------------------------------------------------------------------- interpolation
def sinc_kernel(x, half, beta):
    """Kaiser-windowed sinc; x in units of the coarse sampling interval; support |x| < half."""
    x = np.asarray(x, dtype=float)
    r = np.clip(1.0 - (x / half) ** 2, 0.0, None)
    w = np.i0(beta * np.sqrt(r)) / np.i0(beta)
    return np.sinc(x) * w * (np.abs(x) < half)


def interp_matrix(n_idx, K, q, half=16, beta=8.0, mirror0=False, offset=0):
    """W[i, k] = weight of coarse sample k (at fine index offset + k*q) for fine index n_idx[i].

    Samples outside 0..K-1 count as zero, or as an even mirror about fine index `offset` if mirror0.
    """
    if q == 1:
        W = np.zeros((len(n_idx), K))
        k = np.asarray(n_idx) - offset
        ok = (k >= 0) & (k < K)
        W[np.arange(len(n_idx))[ok], k[ok]] = 1.0
        return W
    xi = (np.asarray(n_idx, dtype=float)[:, None] - offset) / q
    k = np.arange(K)[None, :]
    W = sinc_kernel(xi - k, half, beta)
    if mirror0:
        Wm = sinc_kernel(xi + k, half, beta)
        Wm[:, 0] = 0.0
        W = W + Wm
    return W


def time_kernel(q):
    """Kernel (half-width, Kaiser beta) for time interpolation.

    beta = 12 puts the spectral images of the decimated signal about 110 dB down, so that they do not
    dominate the acceleration error; near-critical sampling (q = 64) needs a longer kernel."""
    return (32, 12.0) if q > 48 else (16, 12.0)


HALF_X, BETA_X = 8, 8.0     # spatial interpolation kernel along a wall (resolves wavelengths > ~3 samples)


def resample_line(L, q, p, nt_out, mirror0=False, keep=None, codec=None):
    """Decimate a full-rate line record L[n, j] to every q-th step and p-th node, then interpolate back.

    keep  : (j_lo, j_hi) fine-index range whose samples are stored; samples outside count as zero
    codec : optional function S -> (S_decoded, n_bytes) applied to the stored coarse array (lossy coder)
    Returns (R, S) with R[n, j] for n = 0..nt_out and all j, and S the stored coarse array.
    """
    j = np.arange(0, L.shape[1], p)
    sel = np.ones(len(j), bool) if keep is None else (j >= keep[0]) & (j <= keep[1])
    S = np.ascontiguousarray(L[::q][:, j[sel]])
    info = None
    Sd = S
    if codec is not None:
        Sd, info = codec(S)
    Sfull = np.zeros((S.shape[0], len(j)))
    Sfull[:, sel] = Sd
    ht, bt = time_kernel(q)
    Wt = interp_matrix(np.arange(nt_out + 1), S.shape[0], q, ht, bt)
    Wx = interp_matrix(np.arange(L.shape[1]), len(j), p, HALF_X, BETA_X, mirror0=mirror0)
    return Wt @ Sfull @ Wx.T, S, info


# ----------------------------------------------------------------------------- in-situ line recorder
class LineRecorder:
    """Records, at every step of the global run, the node lines around one free-top block."""

    def __init__(self, nt, iz1, ix0, ix1, mz, mx, probe_every=400):
        self.iz1, self.ix0, self.ix1, self.mz, self.mx = iz1, ix0, ix1, mz, mx
        nr = iz1 + mz + 1
        nc = (ix1 + mx) - (ix0 - mx) + 1
        self.L = {k: np.zeros((nt + 1, nr)) for k in ("Le", "Lb", "Li", "Re", "Rb", "Ri")}
        self.L.update({k: np.zeros((nt + 1, nc)) for k in ("Be", "Bb", "Bi")})
        self.probe_every = probe_every
        self.probes = {}

    def on_step(self, n, u):
        iz1, ix0, ix1, mz, mx = self.iz1, self.ix0, self.ix1, self.mz, self.mx
        r = slice(0, iz1 + mz + 1)
        c = slice(ix0 - mx, ix1 + mx + 1)
        L = self.L
        L["Le"][n] = u[r, ix0 - 1]
        L["Lb"][n] = u[r, ix0]
        L["Li"][n] = u[r, ix0 + 1]
        L["Re"][n] = u[r, ix1 + 1]
        L["Rb"][n] = u[r, ix1]
        L["Ri"][n] = u[r, ix1 - 1]
        L["Be"][n] = u[iz1 + 1, c]
        L["Bb"][n] = u[iz1, c]
        L["Bi"][n] = u[iz1 - 1, c]
        if n % self.probe_every == 0:
            self.probes[n] = u[: iz1 + 1, ix0: ix1 + 1].copy()


class MultiRecorder:
    def __init__(self, recs, extra=None):
        self.recs, self.extra = recs, extra

    def on_step(self, n, u):
        for r in self.recs:
            r.on_step(n, u)
        if self.extra is not None:
            self.extra(n, u)


# ----------------------------------------------------------------------------- generic explicit run
def run_region(mu_e, rho_e, h, dt, nt, alpha=None, add_force=None, impose=None, on_step=None, M=None):
    """Central-difference run on a rectangular sub-grid (same arithmetic as the global run).

    alpha     : mass-proportional damping per node (sponge and/or dashpots divided by nodal mass)
    add_force : add_force(rhs, n) adds nodal forces at step n
    impose    : impose(u, n) overwrites prescribed displacements at step n
    """
    nz, nx = mu_e.shape[0] + 1, mu_e.shape[1] + 1
    if M is None:
        M = lumped_mass(rho_e, h)
    mu6 = mu_e / 6.0
    u = np.zeros((nz, nx))
    u_old = np.zeros((nz, nx))
    Ku = np.zeros((nz, nx))
    if alpha is None:
        c1, c2 = 1.0, 1.0
    else:
        c1 = 1.0 / (1 + alpha * dt / 2)
        c2 = 1 - alpha * dt / 2
    dt2M = dt * dt / M
    if impose is not None:
        impose(u, 0)
    if on_step is not None:
        on_step(0, u)
    for n in range(nt):
        apply_K(u, mu6, Ku)
        rhs = -Ku
        if add_force is not None:
            add_force(rhs, n)
        u_new = (2 * u - c2 * u_old + dt2M * rhs) * c1
        if impose is not None:
            impose(u_new, n + 1)
        u_old, u = u, u_new
        if on_step is not None:
            on_step(n + 1, u)
    return u


# ----------------------------------------------------------------------------- block geometry helpers
class Block:
    """Free-top block of the global grid: rows 0..iz1, columns ix0..ix1 (inclusive)."""

    def __init__(self, model, iz1, ix0, ix1):
        self.iz1, self.ix0, self.ix1 = iz1, ix0, ix1
        self.h = model["h"]
        self.mu = model["mu"][:iz1, ix0:ix1]
        self.rho = model["rho"][:iz1, ix0:ix1]
        self.vs = model["vs"][:iz1, ix0:ix1]
        self.nz, self.nx = iz1 + 1, ix1 - ix0 + 1
        self.model = model

    # ---- variant D -------------------------------------------------------------------------------
    def decode_dirichlet(self, dt, nt, uL, uB, uR, on_step):
        """uL[n, 0..iz1], uR[n, 0..iz1], uB[n, 0..nx-1]: wall displacements at every step."""

        def impose(u, n):
            u[:, 0] = uL[n]
            u[:, -1] = uR[n]
            u[-1, :] = uB[n]

        return run_region(self.mu, self.rho, self.h, dt, nt, impose=impose, on_step=on_step)

    # ---- variant I -------------------------------------------------------------------------------
    def impedance_setup(self):
        """Dashpot coefficient per wall node (rho*Vs*tributary length) and block lumped mass."""
        h = self.h
        Z = self.rho * self.vs                      # element impedance
        nz, nx = self.nz, self.nx
        C = np.zeros((nz, nx))
        # left wall: elements in column 0 ; each contributes h/2 of tributary length to its two wall nodes
        C[:-1, 0] += Z[:, 0] * h / 2
        C[1:, 0] += Z[:, 0] * h / 2
        C[:-1, -1] += Z[:, -1] * h / 2
        C[1:, -1] += Z[:, -1] * h / 2
        C[-1, :-1] += Z[-1, :] * h / 2
        C[-1, 1:] += Z[-1, :] * h / 2
        M = lumped_mass(self.rho, h)
        return C, M

    def decode_impedance(self, dt, nt, gL, gB, gR, on_step):
        """gL[n, 0..iz1-1], gR[n, 0..iz1-1] (corner excluded), gB[n, 0..nx-1] (corners included)."""
        C, M = self.impedance_setup()
        alpha = C / M

        def add_force(rhs, n):
            rhs[:-1, 0] += gL[n]
            rhs[:-1, -1] += gR[n]
            rhs[-1, :] += gB[n]

        return run_region(self.mu, self.rho, self.h, dt, nt, alpha=alpha, add_force=add_force,
                          on_step=on_step, M=M)

    # ---- variant C -------------------------------------------------------------------------------
    def drm_setup(self, nbuf=40, R=1e-3):
        """Padded decode domain, DRM node sets and the sparse coupling blocks K_be, K_eb."""
        m = self.model
        h, iz1, ix0, ix1 = self.h, self.iz1, self.ix0, self.ix1
        r1 = iz1 + nbuf
        c0, c1 = ix0 - nbuf, ix1 + nbuf
        mu = m["mu"][:r1, c0:c1]
        rho = m["rho"][:r1, c0:c1]
        nzd, nxd = r1 + 1, c1 - c0 + 1
        j0, j1 = nbuf, nbuf + (ix1 - ix0)           # wall columns inside the decode domain
        idx = np.arange(nzd * nxd).reshape(nzd, nxd)
        # node sets (order defines the data layout)
        b = np.concatenate([idx[: iz1 + 1, j0], idx[iz1, j0 + 1: j1], idx[: iz1 + 1, j1]])
        e = np.concatenate([idx[: iz1 + 2, j0 - 1], idx[iz1 + 1, j0: j1 + 1], idx[: iz1 + 2, j1 + 1]])
        # layer elements
        el = [(ez, j0 - 1) for ez in range(iz1 + 1)] + [(iz1, ex) for ex in range(j0, j1)] + \
             [(ez, j1) for ez in range(iz1 + 1)]
        Ke = np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]], float)
        rows, cols, vals = [], [], []
        for (ez, ex) in el:
            nodes = [idx[ez, ex], idx[ez, ex + 1], idx[ez + 1, ex + 1], idx[ez + 1, ex]]
            k = mu[ez, ex] / 6.0 * Ke
            for a in range(4):
                for c in range(4):
                    rows.append(nodes[a]); cols.append(nodes[c]); vals.append(k[a, c])
        KL = sp.csr_matrix((vals, (rows, cols)), shape=(nzd * nxd, nzd * nxd))
        Kbe = KL[b][:, e].tocsr()
        Keb = KL[e][:, b].tocsr()
        # sponge in the padding (outside the e layer)
        iz = np.arange(nzd)[:, None]
        ix = np.arange(nxd)[None, :]
        d = np.maximum(np.maximum(j0 - 1 - ix, ix - (j1 + 1)), iz - (iz1 + 1)) / float(nbuf - 1)
        d = np.clip(d, 0, 1)
        vref = float(np.sqrt(mu / rho).max())
        amax = -1.5 * vref / ((nbuf - 1) * h) * np.log(R)
        alpha = amax * d ** 2
        return dict(mu=mu, rho=rho, b=b, e=e, Kbe=Kbe, Keb=Keb, alpha=alpha, j0=j0, j1=j1, nzd=nzd, nxd=nxd)

    def decode_drm(self, dt, nt, ub, ue, on_step, setup=None):
        """ub[n, n_b], ue[n, n_e] in the node order of drm_setup. on_step receives the ROI part."""
        s = setup or self.drm_setup()
        b, e, Kbe, Keb = s["b"], s["e"], s["Kbe"], s["Keb"]
        j0, j1, iz1 = s["j0"], s["j1"], self.iz1

        def add_force(rhs, n):
            f = rhs.reshape(-1)
            f[b] -= Kbe @ ue[n]
            f[e] += Keb @ ub[n]

        def step(n, u):
            on_step(n, u[: iz1 + 1, j0: j1 + 1])

        return run_region(s["mu"], s["rho"], self.h, dt, nt, alpha=s["alpha"], add_force=add_force, on_step=step)


def impedance_lines(model, rec, dt):
    """Impedance data g on the three wall lines of a recorder (full rate), per unit tributary length.

    Returns dict(gL, gR, gB, cornerL, cornerR, CL, CR, CB): gL[n, row] on the extended left line (strip
    operators of the half-plane to the right), etc.; corner*[n] are the block-corner nodal values.
    g is defined so that the block update reproduces the global solution exactly.
    """
    h = model["h"]
    iz1, ix0, ix1, mz, mx = rec.iz1, rec.ix0, rec.ix1, rec.mz, rec.mx
    L = rec.L
    nt1 = L["Lb"].shape[0]
    out = {}

    def strip_vertical(ub, ui, col_el):
        """Nodal g on a vertical line from its own (b) and inner (i) displacement lines."""
        nr = ub.shape[1]
        mu = model["mu"][: nr - 1, col_el]
        rho = model["rho"][: nr - 1, col_el]
        vs = model["vs"][: nr - 1, col_el]
        mu6 = mu / 6.0
        me = rho * h * h / 4.0
        Mn = np.zeros(nr); Mn[:-1] += me; Mn[1:] += me
        Cn = np.zeros(nr); Cn[:-1] += rho * vs * h / 2; Cn[1:] += rho * vs * h / 2
        ell = np.full(nr, h); ell[0] = h / 2; ell[-1] = h / 2
        # stiffness action of the one-element-wide strip on the wall nodes
        a, d_ = ub[:, :-1], ub[:, 1:]            # wall nodes: upper (a) and lower (d) of each element
        bq, c = ui[:, :-1], ui[:, 1:]            # inner nodes: upper (b) and lower (c)
        s = a + bq + c + d_
        Ku = np.zeros_like(ub)
        Ku[:, :-1] += mu6 * (5 * a - s - c)      # node a: 4a - b - 2c - d
        Ku[:, 1:] += mu6 * (5 * d_ - s - bq)     # node d: 4d - a - b*2... (opposite of d is b)
        return Ku, Mn, Cn, ell

    def assemble(ub, Ku, Mn, Cn):
        g = np.zeros_like(ub)
        acc = np.zeros_like(ub)
        vel = np.zeros_like(ub)
        acc[1:-1] = (ub[2:] - 2 * ub[1:-1] + ub[:-2]) / dt ** 2
        vel[1:-1] = (ub[2:] - ub[:-2]) / (2 * dt)
        acc[0] = (ub[1] - 2 * ub[0]) / dt ** 2          # u^{-1} = 0
        vel[0] = ub[1] / (2 * dt)
        g[:-1] = (Mn * acc + Cn * vel + Ku)[:-1]         # last step has no u^{n+1}; not needed
        return g

    # left wall: block elements are in global column ix0 (to the right of the wall)
    Ku, Mn, Cn, ell = strip_vertical(L["Lb"], L["Li"], ix0)
    out["gL"] = assemble(L["Lb"], Ku, Mn, Cn) / ell
    out["ellL"] = ell
    # right wall: block elements in global column ix1-1 (to the left); the strip formula is symmetric
    Ku, Mn, Cn, ell = strip_vertical(L["Rb"], L["Ri"], ix1 - 1)
    out["gR"] = assemble(L["Rb"], Ku, Mn, Cn) / ell
    out["ellR"] = ell
    # bottom wall: block elements in global row iz1-1 (above); horizontal strip
    cs = slice(ix0 - mx, ix1 + mx)
    mu = model["mu"][iz1 - 1, cs]
    rho = model["rho"][iz1 - 1, cs]
    vs = model["vs"][iz1 - 1, cs]
    mu6 = mu / 6.0
    nc = L["Bb"].shape[1]
    me = rho * h * h / 4.0
    Mn = np.zeros(nc); Mn[:-1] += me; Mn[1:] += me
    Cn = np.zeros(nc); Cn[:-1] += rho * vs * h / 2; Cn[1:] += rho * vs * h / 2
    ell = np.full(nc, h); ell[0] = h / 2; ell[-1] = h / 2
    ub, ui = L["Bb"], L["Bi"]
    # element nodes (counter-clockwise from upper-left): a=upper-left (inner), b=upper-right (inner),
    # c=lower-right (wall), d=lower-left (wall)
    a, bq = ui[:, :-1], ui[:, 1:]
    d_, c = ub[:, :-1], ub[:, 1:]
    s = a + bq + c + d_
    Ku = np.zeros_like(ub)
    Ku[:, :-1] += mu6 * (5 * d_ - s - bq)
    Ku[:, 1:] += mu6 * (5 * c - s - a)
    out["gB"] = assemble(ub, Ku, Mn, Cn) / ell
    out["ellB"] = ell

    # block corners: only the single corner element of the block contributes
    def corner(u_c, u_up, u_in, u_diag, ez, ex):
        mu6 = model["mu"][ez, ex] / 6.0
        rho = model["rho"][ez, ex]; vs = model["vs"][ez, ex]
        Mn = rho * h * h / 4.0
        Cn = rho * vs * h            # h/2 from each of the two walls meeting at the corner
        Ku = mu6 * (4 * u_c - u_up - u_in - 2 * u_diag)
        g = np.zeros(nt1)
        acc = np.zeros(nt1); vel = np.zeros(nt1)
        acc[1:-1] = (u_c[2:] - 2 * u_c[1:-1] + u_c[:-2]) / dt ** 2
        vel[1:-1] = (u_c[2:] - u_c[:-2]) / (2 * dt)
        acc[0] = (u_c[1] - 2 * u_c[0]) / dt ** 2
        vel[0] = u_c[1] / (2 * dt)
        g[:-1] = (Mn * acc + Cn * vel + Ku)[:-1]
        return g

    out["cornerL"] = corner(L["Lb"][:, iz1], L["Lb"][:, iz1 - 1], L["Bb"][:, mx + 1], L["Li"][:, iz1 - 1],
                            iz1 - 1, ix0)
    nxb = ix1 - ix0
    out["cornerR"] = corner(L["Rb"][:, iz1], L["Rb"][:, iz1 - 1], L["Bb"][:, mx + nxb - 1], L["Ri"][:, iz1 - 1],
                            iz1 - 1, ix1 - 1)
    return out


# ----------------------------------------------------------------------------- boundary-data assembly
def assemble_D(lines, spec):
    """Wall displacements (left, bottom, right) for the Dirichlet decode from line records."""
    iz1, ix0, ix1, mz, mx = spec
    nxb = ix1 - ix0
    return lines["Lb"][:, : iz1 + 1], lines["Bb"][:, mx: mx + nxb + 1], lines["Rb"][:, : iz1 + 1]


def assemble_C(lines, spec):
    """(ub, ue) in the node order of Block.drm_setup."""
    iz1, ix0, ix1, mz, mx = spec
    nxb = ix1 - ix0
    ub = np.concatenate([lines["Lb"][:, : iz1 + 1], lines["Bb"][:, mx + 1: mx + nxb], lines["Rb"][:, : iz1 + 1]], 1)
    ue = np.concatenate([lines["Le"][:, : iz1 + 2], lines["Be"][:, mx: mx + nxb + 1], lines["Re"][:, : iz1 + 2]], 1)
    return ub, ue


def assemble_I(G, spec):
    """Nodal impedance forces (left, bottom incl. corners, right) from per-unit-length line data."""
    iz1, ix0, ix1, mz, mx = spec
    nxb = ix1 - ix0
    gL = (G["gL"] * G["ellL"])[:, :iz1]
    gR = (G["gR"] * G["ellR"])[:, :iz1]
    gB = (G["gB"] * G["ellB"])[:, mx: mx + nxb + 1].copy()
    gB[:, 0] = G["cornerL"]
    gB[:, -1] = G["cornerR"]
    return gL, gB, gR


def decimate_lines(lines, spec, keys_vertical, keys_horizontal, q, p, nt_out, p_h=None, keys_point=(),
                   codec=None):
    """Decimate (every q-th step, every p-th node; p_h for horizontal lines) and interpolate back.

    Only samples on the wall extent plus the interpolation margin (HALF_X coarse intervals) are kept.
    Returns (reconstructed dict, number of stored values, dict of stored coarse arrays, coded bytes)."""
    iz1, ix0, ix1, mz, mx = spec
    nxb = ix1 - ix0
    out, stored, n, nbytes = {}, {}, 0, 0
    p_h = p if p_h is None else p_h
    mv = HALF_X * p if p > 1 else 0
    mh = HALF_X * p_h if p_h > 1 else 0
    for k in keys_vertical:
        out[k], stored[k], info = resample_line(lines[k], q, p, nt_out, mirror0=True, keep=(0, iz1 + 1 + mv),
                                                codec=codec)
        nbytes += info or 0
    for k in keys_horizontal:
        out[k], stored[k], info = resample_line(lines[k], q, p_h, nt_out, mirror0=False,
                                                keep=(mx - 1 - mh, mx + nxb + 1 + mh), codec=codec)
        nbytes += info or 0
    for k in keys_point:
        r, s, info = resample_line(lines[k][:, None], q, 1, nt_out, codec=None)
        out[k], stored[k] = r[:, 0], s
        nbytes += s.size * 4
    for k in stored:
        n += stored[k].size
    return out, n, stored, nbytes


# ----------------------------------------------------------------------------- evaluation
def psa_spectrum(acc, dt, periods, zeta=0.05):
    """5 %-damped pseudo-acceleration response spectrum of acc[n, sites] (frequency-domain SDOF)."""
    n = acc.shape[0]
    nfft = int(2 ** np.ceil(np.log2(n * 4)))
    A = np.fft.rfft(acc, nfft, axis=0)
    w = 2 * np.pi * np.fft.rfftfreq(nfft, dt)[:, None]
    out = np.zeros((len(periods), acc.shape[1]))
    for i, T in enumerate(periods):
        wn = 2 * np.pi / T
        H = -1.0 / (wn ** 2 - w ** 2 + 2j * zeta * wn * w)
        d = np.fft.irfft(A * H, nfft, axis=0)[: n]
        out[i] = wn ** 2 * np.abs(d).max(axis=0)
    return out


class Evaluator:
    """Accumulates reconstruction errors against the true ROI field, step by step."""

    PERIODS = (0.2, 0.5, 1.0, 2.0)

    def __init__(self, U_true, dt, stride=5, n_max=6400):
        self.Ut, self.dt, self.stride, self.n_max = U_true, dt, stride, n_max
        nt1 = U_true.shape[0]
        self.eu = np.zeros(nt1); self.nu = np.zeros(nt1)
        self.ev = np.zeros(nt1); self.nv = np.zeros(nt1)
        self.ea = np.zeros(nt1); self.na = np.zeros(nt1)
        self.surf = np.zeros((nt1, U_true.shape[2]))
        self.buf = [None, None, None]

    def on_step(self, n, u):
        Ut, dt = self.Ut, self.dt
        self.buf[n % 3] = u.copy()
        self.surf[n] = u[0]
        d = u - Ut[n]
        self.eu[n] = np.sum(d * d)
        self.nu[n] = np.sum(Ut[n].astype(float) ** 2)
        m = n - 1
        if m >= 1 and m % self.stride == 0 and m <= self.n_max:
            u2, u1, u0 = self.buf[n % 3], self.buf[m % 3], self.buf[(n - 2) % 3]
            t2, t1, t0 = Ut[n].astype(float), Ut[m].astype(float), Ut[n - 2].astype(float)
            dv = (u2 - u0) - (t2 - t0)
            da = (u2 - 2 * u1 + u0) - (t2 - 2 * t1 + t0)
            self.ev[m] = np.sum(dv * dv); self.nv[m] = np.sum((t2 - t0) ** 2)
            self.ea[m] = np.sum(da * da); self.na[m] = np.sum((t2 - 2 * t1 + t0) ** 2)

    def feed(self, steps, fields):
        """For reconstructions that are not time-marched: fields[i] is the ROI at step steps[i].

        steps must contain m-1, m, m+1 consecutively for every evaluation step m."""
        for n, u in zip(steps, fields):
            self.on_step(int(n), u)

    def summary(self, surf_true):
        nm, dt = self.n_max, self.dt
        sl = slice(0, nm + 1)
        res = dict(
            E_u=float(np.sqrt(self.eu[sl].sum() / self.nu[sl].sum())),
            E_v=float(np.sqrt(self.ev[sl].sum() / self.nv[sl].sum())),
            E_a=float(np.sqrt(self.ea[sl].sum() / self.na[sl].sum())),
        )
        s_rec, s_true = self.surf[: nm + 2], surf_true[: nm + 2].astype(float)
        v_rec = (s_rec[2:] - s_rec[:-2]) / (2 * dt)
        v_true = (s_true[2:] - s_true[:-2]) / (2 * dt)
        pgv_r, pgv_t = np.abs(v_rec).max(0), np.abs(v_true).max(0)
        e = np.abs(pgv_r / pgv_t - 1)
        res["PGV_med"], res["PGV_max"] = float(np.median(e)), float(e.max())
        a_rec = (s_rec[2:] - 2 * s_rec[1:-1] + s_rec[:-2]) / dt ** 2
        a_true = (s_true[2:] - 2 * s_true[1:-1] + s_true[:-2]) / dt ** 2
        pr = psa_spectrum(a_rec, dt, self.PERIODS)
        pt = psa_spectrum(a_true, dt, self.PERIODS)
        e = np.abs(pr / pt - 1)
        res["PSA_med"], res["PSA_max"] = float(np.median(e)), float(e.max())
        return res


def eval_steps(stride=5, n_max=6400):
    """Evaluation steps m and the list of steps needed to form central differences around them."""
    m = np.arange(stride, n_max + 1, stride)
    need = np.unique(np.concatenate([m - 1, m, m + 1]))
    return m, need
