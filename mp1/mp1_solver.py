"""Model problem 1 (MP1): 2D anti-plane (SH) wave propagation in a sedimentary basin.

Discretisation mirrors an explicit octree/hexahedral code such as Hercules, reduced to 2D:
bilinear 4-node elements, lumped mass, central-difference time stepping, traction-free
top surface, absorbing sponge on the sides and bottom.

    rho * u_tt = d/dx(mu u_x) + d/dz(mu u_z) + f,      u = out-of-plane displacement

All arrays are indexed [z, x] with z downward; row 0 is the free surface.
"""
import numpy as np


# ----------------------------------------------------------------------------- model
def basin_depth_profile(x, x0=1100.0, x1=3100.0, edge=450.0, depth=350.0):
    d = np.zeros_like(x, dtype=float)
    left = (x >= x0) & (x < x0 + edge)
    mid = (x >= x0 + edge) & (x <= x1 - edge)
    right = (x > x1 - edge) & (x <= x1)
    d[left] = depth * 0.5 * (1 - np.cos(np.pi * (x[left] - x0) / edge))
    d[mid] = depth
    d[right] = depth * 0.5 * (1 - np.cos(np.pi * (x1 - x[right]) / edge))
    return d


def build_model(nx=801, nz=281, h=5.0, seed=0, het_std=0.05, het_corr=60.0, vs_min=250.0):
    """Element-wise material model: soft basin (Vs 250 m/s at the surface) in rock."""
    x = np.arange(nx) * h
    z = np.arange(nz) * h
    xe = (np.arange(nx - 1) + 0.5) * h
    ze = (np.arange(nz - 1) + 0.5) * h
    X, Z = np.meshgrid(xe, ze)
    vs_rock = 1000.0 + 1200.0 * np.clip(Z / 400.0, 0, 1)      # weathered rock -> 2200 m/s
    rho_rock = 2300.0 + 300.0 * np.clip(Z / 400.0, 0, 1)
    bd = basin_depth_profile(X)
    vs_sed = vs_min + 1.2 * Z                                  # 250 m/s at surface, gradient
    rho_sed = 1800.0 + 0.5 * Z
    in_basin = Z < bd
    vs = np.where(in_basin, vs_sed, vs_rock)
    rho = np.where(in_basin, rho_sed, rho_rock)
    if het_std > 0:                                            # von Karman-like small-scale heterogeneity
        rng = np.random.default_rng(seed)
        kx = np.fft.fftfreq(nx - 1, d=h) * 2 * np.pi
        kz = np.fft.fftfreq(nz - 1, d=h) * 2 * np.pi
        KX, KZ = np.meshgrid(kx, kz)
        psd = (1 + (KX ** 2 + KZ ** 2) * het_corr ** 2) ** (-(0.3 + 1.0))
        fld = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((nz - 1, nx - 1))) * np.sqrt(psd)))
        vs = vs * (1 + het_std * fld / fld.std())
    vs = np.maximum(vs, vs_min)
    return dict(nx=nx, nz=nz, h=h, x=x, z=z, vs=vs, rho=rho, mu=rho * vs ** 2,
                basin_depth=basin_depth_profile(x), in_basin=in_basin)


def lumped_mass(rho, h):
    M = np.zeros((rho.shape[0] + 1, rho.shape[1] + 1))
    me = rho * h * h / 4.0
    M[:-1, :-1] += me
    M[:-1, 1:] += me
    M[1:, 1:] += me
    M[1:, :-1] += me
    return M


def sponge(nz, nx, h, width=50, vref=2200.0, R=1e-4):
    """Mass-proportional damping coefficient alpha(z, x) in the absorbing strips (sides, bottom)."""
    L = width * h
    amax = -1.5 * vref / L * np.log(R)
    ix = np.arange(nx)
    iz = np.arange(nz)
    dx = np.maximum(0, np.maximum(width - ix, ix - (nx - 1 - width))) / width
    dz = np.maximum(0, iz - (nz - 1 - width)) / width
    d = np.maximum(dx[None, :], dz[:, None])
    return amax * d ** 2


# ----------------------------------------------------------------------------- operator
def apply_K(u, mu6, out):
    """out = K u for bilinear elements; mu6 = mu/6 per element. Node order a,b,c,d counter-clockwise."""
    a = u[:-1, :-1]
    b = u[:-1, 1:]
    c = u[1:, 1:]
    d = u[1:, :-1]
    s = a + b + c + d
    out[...] = 0.0
    out[:-1, :-1] += mu6 * (5 * a - s - c)
    out[:-1, 1:] += mu6 * (5 * b - s - d)
    out[1:, 1:] += mu6 * (5 * c - s - a)
    out[1:, :-1] += mu6 * (5 * d - s - b)
    return out


# ----------------------------------------------------------------------------- source
def bandlimited_wavelet(dt, nt, f_lo=(0.1, 0.3), f_hi=(4.5, 5.5), t0=1.5):
    """Zero-mean wavelet with a flat spectrum between f_lo[1] and f_hi[0] and strictly zero above f_hi[1]."""
    n = int(2 ** np.ceil(np.log2(nt * 2)))
    f = np.fft.rfftfreq(n, dt)
    S = np.zeros_like(f)
    S[(f >= f_lo[1]) & (f <= f_hi[0])] = 1.0
    m = (f > f_lo[0]) & (f < f_lo[1])
    S[m] = 0.5 * (1 - np.cos(np.pi * (f[m] - f_lo[0]) / (f_lo[1] - f_lo[0])))
    m = (f > f_hi[0]) & (f < f_hi[1])
    S[m] = 0.5 * (1 + np.cos(np.pi * (f[m] - f_hi[0]) / (f_hi[1] - f_hi[0])))
    w = np.fft.irfft(S * np.exp(-2j * np.pi * f * t0), n)[:nt]
    t = np.arange(nt) * dt
    w *= np.clip(t / 0.2, 0, 1) ** 2 * (3 - 2 * np.clip(t / 0.2, 0, 1))   # smooth start
    return w / np.abs(w).max()


def rupture_sources(model, dt, nt, n_sub=14, x_top=700.0, z_top=700.0, dip_deg=60.0, spacing=30.0,
                    v_rup=1800.0, seed=1, **wk):
    """Line of sub-sources on a dipping fault, rupturing up-dip from the deepest one, random strengths."""
    rng = np.random.default_rng(seed)
    h = model["h"]
    w = bandlimited_wavelet(dt, nt, **wk)
    dip = np.deg2rad(dip_deg)
    srcs = []
    for k in range(n_sub):
        s = k * spacing
        xs = x_top - s * np.cos(dip)
        zs = z_top + s * np.sin(dip)
        delay = (n_sub - 1 - k) * spacing / v_rup + rng.uniform(0, 0.02)
        amp = rng.lognormal(0.0, 0.5)
        shift = int(round(delay / dt))
        stf = np.zeros(nt)
        stf[shift:] = w[: nt - shift]
        srcs.append((int(round(zs / h)), int(round(xs / h)), amp * stf))
    return srcs


# ----------------------------------------------------------------------------- global run
def run_global(model, dt, nt, sources, alpha, on_step=None, force_scale=1e9):
    """Central-difference run on the whole grid. on_step(n, u) is called with u at step n (n = 0..nt)."""
    nz, nx, h = model["nz"], model["nx"], model["h"]
    M = lumped_mass(model["rho"], h)
    mu6 = model["mu"] / 6.0
    u_old = np.zeros((nz, nx))
    u = np.zeros((nz, nx))
    Ku = np.zeros((nz, nx))
    c1 = 1.0 / (1 + alpha * dt / 2)
    c2 = 1 - alpha * dt / 2
    dt2M = dt * dt / M
    if on_step is not None:
        on_step(0, u)
    for n in range(nt):
        apply_K(u, mu6, Ku)
        rhs = -Ku
        for (js, is_, stf) in sources:
            rhs[js, is_] += force_scale * stf[n]
        u_new = (2 * u - c2 * u_old + dt2M * rhs) * c1
        u_old, u = u, u_new
        if on_step is not None:
            on_step(n + 1, u)
    return u


# ----------------------------------------------------------------------------- block re-solve
def run_block(mu_b, rho_b, h, dt, nt, bc, free_top, u0=None, um1=None, alpha_b=None, on_step=None,
              n0=0, src_b=None, force_scale=1e9):
    """Re-simulate one rectangular block with prescribed displacement on its boundary nodes.

    mu_b, rho_b : element arrays of the block, shape (nzb-1, nxb-1)
    bc(n)       : returns dict(left=[nzb], right=[nzb], bottom=[nxb], top=[nxb] or None) = u at step n
    free_top    : True if the block's top row is the real free surface (no data needed there)
    u0, um1     : interior state at steps n0 and n0-1 (zeros if the block is still at rest)
    The update is the same arithmetic as run_global, so with exact boundary data it reproduces the
    global solution inside the block to round-off.
    """
    nzb, nxb = mu_b.shape[0] + 1, mu_b.shape[1] + 1
    M = lumped_mass(rho_b, h)
    mu6 = mu_b / 6.0
    u = np.zeros((nzb, nxb)) if u0 is None else u0.astype(float).copy()
    u_old = np.zeros((nzb, nxb)) if um1 is None else um1.astype(float).copy()
    Ku = np.zeros((nzb, nxb))
    if alpha_b is None:
        c1, c2 = 1.0, 1.0
    else:
        c1 = 1.0 / (1 + alpha_b * dt / 2)
        c2 = 1 - alpha_b * dt / 2
    dt2M = dt * dt / M

    def impose(arr, n):
        b = bc(n)
        arr[:, 0] = b["left"]
        arr[:, -1] = b["right"]
        arr[-1, :] = b["bottom"]
        if not free_top:
            arr[0, :] = b["top"]

    impose(u, n0)
    if on_step is not None:
        on_step(n0, u)
    for k in range(nt):
        n = n0 + k
        apply_K(u, mu6, Ku)
        rhs = -Ku
        if src_b is not None:
            for (js, is_, stf) in src_b:
                rhs[js, is_] += force_scale * stf[n]
        u_new = (2 * u - c2 * u_old + dt2M * rhs) * c1
        impose(u_new, n + 1)
        u_old, u = u, u_new
        if on_step is not None:
            on_step(n + 1, u)
    return u
