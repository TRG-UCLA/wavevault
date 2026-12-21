"""Baselines on model problem 1 (2D SH basin), to compare with the boundary-trace ("skeleton") method.

M1  sampling-theory resampling: keep every q-th step and every p-th node of the region of interest (ROI),
    reconstruct with Kaiser-windowed sinc interpolation (even mirror at the free surface).
M2  dense sub-volume recording at the native nodes and a fixed output step, stored
    as float32 with lossless coding (Zstd + byte shuffle) or error-bounded coding (ZFP, fixed accuracy).
M3  proper orthogonal decomposition (POD) of ROI snapshots; projection of other scenarios on the basis.
M4  sensor placement by pivoted QR on the POD basis and gappy-POD reconstruction from those sensors.

All errors are measured with mp1_compress.Evaluator, i.e. with the same definitions as for the skeleton.
"""
import os
import time

import numpy as np

import mp1_solver as S
import mp1_compress as Cm

WD = os.environ.get("CS_WORKDIR") or os.getcwd()
CACHE = os.path.join(WD, ".cache", "mp1")
ROI = (80, 200, 640)          # iz1, ix0, ix1 : rows 0..80, columns 200..640 of the global grid


def load_model():
    m = np.load(os.path.join(CACHE, "model.npz"))
    model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
    return model, float(m["dt"]), int(m["nt"]), m["alpha"]


def raw_bytes(U):
    """Size of u, v and a as float32 at every ROI node and every step."""
    return 3 * 4 * U.shape[0] * U.shape[1] * U.shape[2]


# ----------------------------------------------------------------------------- scenarios
def make_scenario(name, record_lines=True, **kw):
    """Global run of one rupture scenario; saves the ROI truth (float32) and the wall lines of the ROI."""
    import pickle
    model, dt, nt, alpha = load_model()
    src = S.rupture_sources(model, dt, nt, **kw)
    iz1, ix0, ix1 = ROI
    rec = Cm.LineRecorder(nt, iz1, ix0, ix1, 144, 144)
    U = np.zeros((nt + 1, iz1 + 1, ix1 - ix0 + 1), np.float32)

    def extra(n, u):
        U[n] = u[: iz1 + 1, ix0: ix1 + 1]

    t0 = time.time()
    S.run_global(model, dt, nt, src, alpha, on_step=Cm.MultiRecorder([rec] if record_lines else [], extra).on_step)
    np.save(os.path.join(CACHE, "u%s_roi.npy" % name), U)
    if record_lines:
        with open(os.path.join(CACHE, "recs_%s.pkl" % name), "wb") as f:
            pickle.dump({"ROI": dict(L=rec.L, probes=rec.probes, spec=(iz1, ix0, ix1, 144, 144))}, f, protocol=4)
    return dict(seconds=time.time() - t0, max_abs_u=float(np.abs(U).max()),
                src_x=(min(s[1] for s in src) * model["h"], max(s[1] for s in src) * model["h"]),
                src_z=(min(s[0] for s in src) * model["h"], max(s[0] for s in src) * model["h"]))


# ----------------------------------------------------------------------------- evaluation of sampled fields
def eval_recon(Sx, q, Utrue, dt, stride=5, n_max=6400, chunk=384):
    """Errors of a field known at every q-th step (Sx[k] = ROI at step k*q, full spatial resolution).

    The field is interpolated to the solver steps with the same Kaiser-sinc kernel as the wall traces."""
    K = Sx.shape[0]
    ht, bt = Cm.time_kernel(q)
    ev = Cm.Evaluator(Utrue, dt, stride=stride, n_max=n_max)
    _, need = Cm.eval_steps(stride, n_max)
    flat = np.ascontiguousarray(Sx.reshape(K, -1), dtype=float)
    for i in range(0, len(need), chunk):
        idx = need[i: i + chunk]
        W = Cm.interp_matrix(idx, K, q, ht, bt)
        ev.feed(idx, (W @ flat).reshape((len(idx),) + Sx.shape[1:]))
    W = Cm.interp_matrix(np.arange(n_max + 2), K, q, ht, bt)
    ev.surf[: n_max + 2] = W @ np.asarray(Sx[:, 0, :], dtype=float)
    return ev.summary(Utrue[:, 0, :])


def read_frames(path, steps, rows, cols):
    """Read whole frames of the stored global field (float32 .npy) at the given steps, keep a sub-region."""
    U = np.load(path, mmap_mode="r")
    off, shp = U.offset, U.shape
    del U
    out = np.zeros((len(steps), rows.stop - rows.start, cols.stop - cols.start), np.float32)
    with open(path, "rb") as f:
        for i, n in enumerate(steps):
            f.seek(off + int(n) * shp[1] * shp[2] * 4)
            out[i] = np.fromfile(f, dtype=np.float32, count=shp[1] * shp[2]).reshape(shp[1], shp[2])[rows, cols]
    return out


# ----------------------------------------------------------------------------- coders
def zfp_nd(A, tol_abs, blocks=None):
    """ZFP fixed-accuracy coding (through Blosc2) of a float32 array; returns (decoded, coded bytes).

    Blosc2 takes the tolerance as a power of ten, so the data are scaled to make it 1e-3."""
    import blosc2
    s = 1e-3 / tol_abs
    X = np.ascontiguousarray(A * s, dtype=np.float32)
    cp = dict(codec=blosc2.Codec.ZFP_ACC, codec_meta=253, filters=[blosc2.Filter.NOFILTER], filters_meta=[0],
              splitmode=blosc2.SplitMode.NEVER_SPLIT)
    b = blosc2.asarray(X, cparams=cp, chunks=X.shape, blocks=blocks or X.shape)
    return b[:].astype(float) / s, int(b.schunk.cbytes)


def lossless_bytes(A, shuffle="byte", clevel=9):
    """Zstd with byte or bit shuffle (Blosc2) on a float32 array; returns coded bytes."""
    import blosc2
    filt = {"byte": blosc2.Filter.SHUFFLE, "bit": blosc2.Filter.BITSHUFFLE, "none": blosc2.Filter.NOFILTER}[shuffle]
    A = np.ascontiguousarray(A, dtype=np.float32)
    return len(blosc2.compress2(A, typesize=4, codec=blosc2.Codec.ZSTD, clevel=clevel, filters=[filt]))


# ----------------------------------------------------------------------------- M1
def m1_sampling(UA, dt, qs=(16, 32, 48, 64), ps=(1, 2, 4, 8), zfp=(), log=print):
    """Resample the ROI in time (q) and space (p). zfp: list of (q, p, tol_rel) to add ZFP on the samples.

    Storage is counted for the samples inside the ROI only (the interpolation margin around the ROI is
    read but not counted, which favours this baseline)."""
    iz1, ix0, ix1 = ROI
    HX = Cm.HALF_X
    pmax = max(ps)
    r1 = iz1 + HX * pmax + 1
    c0, c1 = ix0 - HX * pmax, ix1 + HX * pmax + 1
    t0 = time.time()
    F = read_frames(os.path.join(CACHE, "u_full.npy"), np.arange(0, UA.shape[0], 16), slice(0, r1), slice(c0, c1))
    log("frames read in %.0f s" % (time.time() - t0), F.shape)
    raw = raw_bytes(UA)
    res = []

    def one(q, p, tol=None):
        Fq = F[:: q // 16]
        K = Fq.shape[0]
        jz = np.arange(0, iz1 + (HX * p if p > 1 else 0) + 1, p)
        kx = np.arange(-HX if p > 1 else 0, (ix1 - ix0) // p + (HX + 2 if p > 1 else 1))
        cols = ix0 + kx * p - c0
        ok = (cols >= 0) & (cols < F.shape[2])
        kx, cols = kx[ok], cols[ok]
        Sc = Fq[:, jz][:, :, cols]
        n_roi = K * int(np.sum(jz <= iz1)) * int(np.sum((kx >= 0) & (kx * p <= ix1 - ix0)))
        nbytes = 4 * n_roi
        Sd = Sc.astype(float)
        if tol is not None:
            rms = float(np.sqrt(np.mean(Sd ** 2)))
            Sd, nb = zfp_nd(Sc, tol * rms)
            nbytes = nb * n_roi / Sc.size              # same bits per value on the ROI samples
        if p == 1:
            Sx = Sd
        else:
            Wz = Cm.interp_matrix(np.arange(iz1 + 1), len(jz), p, HX, Cm.BETA_X, mirror0=True)
            Wx = Cm.interp_matrix(np.arange(ix1 - ix0 + 1), len(kx), p, HX, Cm.BETA_X, offset=int(kx[0]) * p)
            Sx = np.einsum("zj,kjc,xc->kzx", Wz, Sd, Wx, optimize=True)
        s = eval_recon(Sx, q, UA, dt)
        r = dict(method="M1 sampling" + ("" if tol is None else " + ZFP"), q=q, p=p, tol=tol, n_values=n_roi,
                 bytes=float(nbytes), CR=raw / nbytes, **s)
        res.append(r)
        log("M1 q=%-2d p=%d tol=%-6s values %8d bytes %9.0f CR %8.0f | E_u %.2e E_v %.2e E_a %.2e | PGV max %.1e PSA max %.1e" % (
            q, p, tol, n_roi, nbytes, r["CR"], s["E_u"], s["E_v"], s["E_a"], s["PGV_max"], s["PSA_max"]))

    for q in qs:
        for p in ps:
            one(q, p)
    for (q, p, tol) in zfp:
        one(q, p, tol)
    return res


# ----------------------------------------------------------------------------- M2
def m2_dense(UA, dt, q=32, tols=(1e-1, 1e-2, 1e-3, 1e-4, 1e-5), log=print):
    """Dense recording of displacement at the native ROI nodes every q-th step (float32)."""
    A = np.ascontiguousarray(UA[::q])
    raw = raw_bytes(UA)
    rms = float(np.sqrt(np.mean(A.astype(float) ** 2)))
    res = []
    s = eval_recon(A.astype(float), q, UA, dt)
    for name, nb in (("float32, no coding", A.nbytes), ("Zstd + byte shuffle", lossless_bytes(A, "byte")),
                     ("Zstd + bit shuffle", lossless_bytes(A, "bit"))):
        r = dict(method="M2 dense, " + name, q=q, p=1, tol=None, n_values=A.size, bytes=float(nb), CR=raw / nb,
                 ratio_vs_float32=A.nbytes / nb, **s)
        res.append(r)
        log("M2 %-22s bytes %9d (x%.2f vs float32) CR %7.0f | E_u %.2e E_v %.2e E_a %.2e | PGV max %.1e PSA max %.1e" % (
            name, nb, A.nbytes / nb, r["CR"], s["E_u"], s["E_v"], s["E_a"], s["PGV_max"], s["PSA_max"]))
    for tol in tols:
        Ad, nb = zfp_nd(A, tol * rms)
        s = eval_recon(Ad, q, UA, dt)
        r = dict(method="M2 dense, ZFP", q=q, p=1, tol=tol, n_values=A.size, bytes=float(nb), CR=raw / nb,
                 ratio_vs_float32=A.nbytes / nb, max_abs_err_over_rms=float(np.abs(Ad - A).max() / rms), **s)
        res.append(r)
        log("M2 ZFP tol %.0e x rms   bytes %9d (x%.2f vs float32) CR %7.0f | E_u %.2e E_v %.2e E_a %.2e | PGV max %.1e PSA max %.1e" % (
            tol, nb, A.nbytes / nb, r["CR"], s["E_u"], s["E_v"], s["E_a"], s["PGV_max"], s["PSA_max"]))
    return res


# ----------------------------------------------------------------------------- M3, M4
def pod_basis(X):
    """Thin SVD of the snapshot matrix X (snapshots in rows) through its Gram matrix.

    Returns singular values (descending) and the orthonormal spatial modes as columns of Phi."""
    G = X @ X.T
    w, V = np.linalg.eigh(G)
    o = np.argsort(w)[::-1]
    w, V = np.clip(w[o], 0, None), V[:, o]
    sv = np.sqrt(w)
    keep = sv > sv[0] * 1e-7
    Phi = (X.T @ V[:, keep]) / sv[keep]
    return sv, Phi


def m3_pod(UA, others, dt, ranks=(10, 20, 40, 60, 80, 100, 120, 160, 200), eval_ranks=(40, 80, 120, 160),
           q=16, q_coef=64, log=print):
    """POD of scenario-A snapshots (every q-th step). others: dict name -> ROI field of another scenario."""
    K = UA[::q].shape[0]
    X = UA[::q].reshape(K, -1).astype(float)
    sv, Phi = pod_basis(X)
    e2 = sv ** 2
    tail = np.sqrt(np.clip(1 - np.cumsum(e2) / e2.sum(), 0, None))        # relative error of rank r (index r-1)
    raw = raw_bytes(UA)
    N = X.shape[1]
    Kc = UA[::q_coef].shape[0]
    res = dict(singular_values=sv.tolist(), rows=[])
    Xo = {k: v[::q].reshape(v[::q].shape[0], -1).astype(float) for k, v in others.items()}
    no = {k: float(np.sum(v ** 2)) for k, v in Xo.items()}
    for r in ranks:
        row = dict(rank=r, err_A=float(tail[r - 1]), n_values=r * (N + Kc), bytes=4.0 * r * (N + Kc),
                   CR=raw / (4.0 * r * (N + Kc)))
        for k, v in Xo.items():
            c = v @ Phi[:, :r]
            row["proj_err_" + k] = float(np.sqrt(max(no[k] - np.sum(c ** 2), 0) / no[k]))
        if r in eval_ranks:
            c = X @ Phi[:, :r]
            s = eval_recon((c @ Phi[:, :r].T).reshape(UA[::q].shape), q, UA, dt)
            row.update(s)
        res["rows"].append(row)
        log("POD rank %3d: values %8d CR %6.0f | scenario A error %.2e | projection error of other scenarios: %s%s" % (
            r, row["n_values"], row["CR"], row["err_A"],
            ", ".join("%s %.2e" % (k, row["proj_err_" + k]) for k in Xo),
            (" | E_u %.2e E_v %.2e E_a %.2e" % (row["E_u"], row["E_v"], row["E_a"])) if "E_u" in row else ""))
    for target in (1e-1, 1e-2, 1e-3, 1e-4):
        res["rank_for_%g" % target] = int(np.argmax(tail <= target) + 1)
    log("rank needed for relative error 1e-1, 1e-2, 1e-3, 1e-4:", [res["rank_for_%g" % t] for t in (1e-1, 1e-2, 1e-3, 1e-4)],
        "| snapshots", K, "| ROI nodes", N)
    return res, Phi, X, Xo


def m4_sensors(Phi, X, Xo, shape, ranks=(40, 80, 120), oversample=2, log=print):
    """Sensors by column-pivoted QR on the leading POD modes; gappy-POD reconstruction from the sensors."""
    from scipy.linalg import qr
    nzr, nxr = shape
    res = []
    for r in ranks:
        ns = oversample * r
        _, _, piv = qr(Phi[:, :ns].T, pivoting=True, mode="economic")
        sens = np.sort(piv[:ns])
        Pinv = np.linalg.pinv(Phi[sens, :r])
        row = dict(rank=r, n_sensors=ns, sensor_rows=(sens // nxr).tolist(), sensor_cols=(sens % nxr).tolist(),
                   frac_surface=float(np.mean(sens // nxr == 0)), cond=float(np.linalg.cond(Phi[sens, :r])))
        for k, v in [("A", X)] + list(Xo.items()):
            a = v[:, sens] @ Pinv.T
            row["err_" + k] = float(np.linalg.norm(v - a @ Phi[:, :r].T) / np.linalg.norm(v))
        res.append(row)
        log("sensors: rank %3d, %3d sensors (%.0f %% on the free surface, median depth row %d) | reconstruction error: %s" % (
            r, ns, 100 * row["frac_surface"], int(np.median(sens // nxr)),
            ", ".join("%s %.2e" % (k[4:], row[k]) for k in row if k.startswith("err_"))))
    return res


def m1_error_map(UA, p, q=16):
    """Root-mean-square (over the stored steps) error map of spatial resampling with factor p, relative
    to the rms of the whole ROI field. No time interpolation: the map isolates the spatial part."""
    iz1, ix0, ix1 = ROI
    HX = Cm.HALF_X
    r1 = iz1 + HX * p + 1
    c0, c1 = ix0 - HX * p, ix1 + HX * p + 1
    F = read_frames(os.path.join(CACHE, "u_full.npy"), np.arange(0, UA.shape[0], q), slice(0, r1), slice(c0, c1))
    jz = np.arange(0, iz1 + HX * p + 1, p)
    kx = np.arange(-HX, (ix1 - ix0) // p + HX + 2)
    cols = ix0 + kx * p - c0
    ok = (cols >= 0) & (cols < F.shape[2])
    kx, cols = kx[ok], cols[ok]
    Sc = F[:, jz][:, :, cols].astype(float)
    Wz = Cm.interp_matrix(np.arange(iz1 + 1), len(jz), p, HX, Cm.BETA_X, mirror0=True)
    Wx = Cm.interp_matrix(np.arange(ix1 - ix0 + 1), len(kx), p, HX, Cm.BETA_X, offset=int(kx[0]) * p)
    Sx = np.einsum("zj,kjc,xc->kzx", Wz, Sc, Wx, optimize=True)
    T = UA[::q].astype(float)
    return np.sqrt(np.mean((Sx - T) ** 2, axis=0)) / np.sqrt(np.mean(T ** 2))
