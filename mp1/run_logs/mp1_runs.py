#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-20 04:21 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_dya58q9gjyqfjee4md0x68fzjn · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 2 · run_194zd5nbee0r7q1jcf7ktr5nfe · succeeded ─────────────────────────────────────────────
import os, sys, platform, shutil, importlib
print("python", sys.version.split()[0], platform.machine(), platform.platform())
print("cpus", os.cpu_count(), "affinity", len(os.sched_getaffinity(0)))
try:
    with open("/proc/meminfo") as f:
        mi = {l.split(":")[0]: l.split(":")[1].strip() for l in f.read().splitlines()[:3]}
    print("mem", mi)
except Exception as e:
    print("meminfo n/a", e)
try:
    print("cgroup mem max", open("/sys/fs/cgroup/memory.max").read().strip(), "cpu.max", open("/sys/fs/cgroup/cpu.max").read().strip())
except Exception as e:
    print("cgroup n/a", e)
print("disk free GB (cwd)", round(shutil.disk_usage(".").free/1e9, 1), "tmp:", round(shutil.disk_usage(os.environ.get("TMPDIR", "/tmp")).free/1e9, 1))
for m in ["numpy", "scipy", "pandas", "matplotlib", "torch", "sklearn", "blosc2", "pywt", "zfpy", "numba", "jax", "zstandard", "h5py"]:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING")

# ── cell 3 · run_g3vgf0dvbw4424w4h778a2vtpa · succeeded ─────────────────────────────────────────────
import numpy as np
# Inputs: PEER 2021 Pacific Rim and PEER-LBNL 2024 slide decks (Istanbul model, Hercules)
runs = {
 "linear 16.4 Hz":            dict(nodes=8.48e9,  dt=4e-4, T=30.0, fmax=16.4, cores=8400,  hours=11.1),
 "linear+topo 16.4 Hz":       dict(nodes=11.60e9, dt=4e-4, T=30.0, fmax=16.4, cores=8400,  hours=16.6),
 "nonlinear 8.2 Hz":          dict(nodes=5.48e9,  dt=4e-4, T=30.0, fmax=8.2,  cores=22400, hours=33.5),
 "nonlinear+topo 8.2 Hz":     dict(nodes=7.48e9,  dt=4e-4, T=30.0, fmax=8.2,  cores=28000, hours=47.5),
}
ppw = 10.0
GB, TB, PB = 1e9, 1e12, 1e15
for name, r in runs.items():
    steps = r["T"]/r["dt"]
    per_step_9f32 = r["nodes"]*9*4
    tot_9f32 = per_step_9f32*steps
    tot_9f64 = 2*tot_9f32
    tot_u = r["nodes"]*3*4*steps
    fs = 1/r["dt"]
    samp_per_period = fs/r["fmax"]
    dec5 = samp_per_period/5.0      # keep 5 samples per shortest period
    dec2 = samp_per_period/2.0      # Nyquist
    sp4 = (ppw/4.0)**3              # 4 points per shortest wavelength
    sp2 = (ppw/2.0)**3              # spatial Nyquist
    print(f"== {name}")
    print(f" steps {steps:,.0f}; solver rate {fs:,.0f} Hz = {samp_per_period:.0f} steps per shortest period")
    print(f" one step u,v,a float32: {per_step_9f32/GB:,.1f} GB; all steps: {tot_9f32/PB:.1f} PB (float64: {tot_9f64/PB:.1f} PB)")
    print(f" displacement only float32, all steps: {tot_u/PB:.2f} PB")
    print(f" time decimation factor: {dec5:.1f}x (5/period) | {dec2:.1f}x (Nyquist)")
    print(f" space resampling factor: {sp4:.1f}x (4 ppw) | {sp2:.0f}x (2 ppw)")
    print(f" u only, 5/period: {tot_u/dec5/TB:,.0f} TB; + 4 ppw: {tot_u/dec5/sp4/TB:,.1f} TB; Nyquist both: {tot_u/dec2/sp2/TB:.2f} TB")
    print(f" overall factor vs u,v,a float32: practical {tot_9f32/(tot_u/dec5/sp4):,.0f}x ; Nyquist limit {tot_9f32/(tot_u/dec2/sp2):,.0f}x")
    print(f" core-hours if 'hours' is wall-clock: {r['cores']*r['hours']:,.0f}")
# 2024 deck, 8 Hz production metadata
el=6.6e9; dt=5e-4; T=30
print("8 Hz production (2024 deck): steps", T/dt, "; linear core-hours", 22400*4.7, "; nonlinear core-hours", 28672*33.3)
# throughput for local re-simulation estimates (linear 16.4 Hz run)
el=8.4e9; steps=75000; ch=8400*11.1
print(f"element-steps per core-hour (linear 16.4 Hz): {el*steps/ch:.3e}; per core-second: {el*steps/ch/3600:.3e}")
# EQSIM comparison (McCallen et al. 2025, Table 4): surface sites, steps
sites=245_792_001; raw_steps=73_972; kept_steps=4_623
print(f"EQSIM SFBA 5 Hz surface: raw float64 3 comp = {sites*3*8*raw_steps/TB:.0f} TB; kept steps float32 = {sites*3*4*kept_steps/TB:.1f} TB; reported raw 396 TB -> stored 290 GB = {396e12/290e9:,.0f}x overall, time factor {raw_steps/kept_steps:.0f}x")

# ── cell 4 · run_anvdtya5dsxrfdpykb9mydctyw · succeeded ─────────────────────────────────────────────
import os, sys, time, importlib, numpy as np
WD = os.environ.get("CS_WORKDIR") or "."
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S; importlib.reload(S)
nx, nz, h = 801, 281, 5.0
dt, T = 1.25e-3, 10.0
nt = int(round(T/dt))
model = S.build_model(nx, nz, h, seed=0)
print("nodes", nx*nz, "| vs min/max", round(model["vs"].min(),1), round(model["vs"].max(),1), "| CFL number", round(model["vs"].max()*dt/h, 3))
w = S.bandlimited_wavelet(dt, nt)
f = np.fft.rfftfreq(nt, dt); W = np.abs(np.fft.rfft(w)); W /= W.max()
for fq in (0.2, 0.5, 2, 4, 4.5, 5.0, 5.5, 6.0, 8.0):
    print(f"  |W|({fq} Hz) = {W[np.argmin(abs(f-fq))]:.2e}")
print("wavelet abs max before t=0.3 s:", np.abs(w[:int(0.3/dt)]).max())
alpha = S.sponge(nz, nx, h, width=50)
srcs = S.rupture_sources(model, dt, nt)
print("subsources (z,x) nodes:", [(j,i) for j,i,_ in srcs][::5], "n =", len(srcs))
t0 = time.time(); mx = []
def on_step(n, u):
    if n % 100 == 0: mx.append(float(np.abs(u).max()))
S.run_global(model, dt, 400, srcs, alpha, on_step=on_step)
el = time.time()-t0
print(f"400 steps in {el:.2f} s -> {el/400*1e3:.2f} ms/step; full run ~{el/400*nt:.0f} s; max|u| trace {mx}")
# octree-equivalent node count: nodes an adaptive mesh with 10 points per local shortest wavelength would have
fmax = 5.5
h_oct = np.maximum(h, model["vs"]/(10*fmax))
print("uniform elements", model["vs"].size, "| octree-equivalent elements at 10 ppw:", int(((h/h_oct)**2).sum()))
print("solver steps per Nyquist interval:", (1/(2*fmax))/dt, "| points per shortest wavelength at Vs_min:", 250/fmax/h)

# ── cell 5 · run_7sv6xa15t62v69sz2f8hwd1284 · succeeded ─────────────────────────────────────────────
import os, sys, time, importlib, numpy as np
WD = os.environ.get("CS_WORKDIR") or "."
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S; importlib.reload(S)
CACHE = os.path.join(WD, ".cache", "mp1"); os.makedirs(CACHE, exist_ok=True)
nx, nz, h = 801, 281, 5.0
dt, T = 1.25e-3, 10.0
nt = int(round(T/dt))
model = S.build_model(nx, nz, h, seed=0)
alpha = S.sponge(nz, nx, h, width=50)
srcs = S.rupture_sources(model, dt, nt)
U = np.lib.format.open_memmap(os.path.join(CACHE, "u_full.npy"), mode="w+", dtype=np.float32, shape=(nt+1, nz, nx))
t0 = time.time()
def on_step(n, u):
    U[n] = u
    if n % 2000 == 0:
        print(n, f"{time.time()-t0:.0f} s", "max|u| =", f"{np.abs(u).max():.3e}", flush=True)
S.run_global(model, dt, nt, srcs, alpha, on_step=on_step)
U.flush(); del U
np.savez(os.path.join(CACHE, "model.npz"), vs=model["vs"], rho=model["rho"], mu=model["mu"], alpha=alpha,
         dt=dt, h=h, nt=nt, nx=nx, nz=nz, basin_depth=model["basin_depth"],
         src_j=[s[0] for s in srcs], src_i=[s[1] for s in srcs], src_stf=np.array([s[2] for s in srcs]))
print("done in", f"{time.time()-t0:.0f} s; file GB:", round(os.path.getsize(os.path.join(CACHE, 'u_full.npy'))/1e9, 2))

# ── cell 6 · run_a01n336x5f43rtt58k7vjhneq8 · succeeded ─────────────────────────────────────────────
import numpy as np
# Zhang et al. 2023 (EESD 52:1161), Table 3: (n_sims, compute nodes, FE nodes x1e9, min element m, avg wall clock h)
tbl = [("1-16", 16, 400, 7.39, 3.05, 4.43), ("17-22", 6, 400, 14.36, 2.44, 8.60), ("23-28", 6, 400, 16.15, 1.83, 9.63),
       ("29-31", 3, 500, 23.78, 1.83, 18.33), ("32-37", 6, 400, 15.33, 2.74, 9.20), ("38-43", 6, 500, 28.52, 2.14, 22.73),
       ("44-57", 14, 400, 20.88, 1.83, 14.96)]
dt, T, cores_per_node = 5e-4, 30.0, 56
steps = T/dt
PB, TB, GB = 1e15, 1e12, 1e9
tot_bytes = 0; tot_ch = 0; nsim = 0
print("steps per run:", steps, "| solver rate Hz:", 1/dt)
for name, n, cn, nodes, hmin, wall in tbl:
    raw = nodes*1e9*9*4*steps
    fmesh = 250/(10*hmin)
    ch = cn*cores_per_node*wall
    tot_bytes += n*raw; tot_ch += n*ch; nsim += n
    print(f"sims {name:6s}: nodes {nodes:5.2f}e9, hmin {hmin} m -> 10-ppw frequency {fmesh:4.1f} Hz; raw u,v,a f32 {raw/PB:5.1f} PB; u only {raw/3/PB:5.2f} PB; {cn*cores_per_node:,} cores x {wall} h = {ch:,.0f} core-h")
print(f"suite: {nsim} sims; raw u,v,a float32 total {tot_bytes/1e18:.2f} EB; total core-hours {tot_ch/1e6:.2f} M")
# what was stored: stations
st = 2912*2 + 16030 + 12
print("stations stored:", st, "| at solver rate, 9 channels f32:", round(st*9*4*steps/GB, 1), "GB per sim;", round(57*st*9*4*steps/TB, 2), "TB for 57 sims")
# representative run for the sampling-theory table: sims 44-57
nodes = 20.88e9; fmax = 12.0; ppw_mesh = 250/1.83/fmax
u_only = nodes*3*4*steps
spp = (1/dt)/fmax
print(f"representative run (sims 44-57): mesh has {ppw_mesh:.1f} points per shortest wavelength at 12 Hz (10 at {250/18.3:.1f} Hz)")
print(f" raw u,v,a {nodes*36*steps/PB:.1f} PB ({nodes*36/GB:.0f} GB per step); u only {u_only/PB:.2f} PB; steps per shortest period {spp:.0f}")
for lab, tper, sp in (("5 samples/period, native mesh", 5, None), ("5 samples/period, 4 ppw", 5, 4.0), ("Nyquist time, 2 ppw", 2, 2.0)):
    ft = spp/tper
    fs = 1.0 if sp is None else (ppw_mesh/sp)**3
    print(f"  {lab}: time x{ft:.1f}, space x{fs:.1f} -> {u_only/ft/fs/TB:,.1f} TB")
# fraction stored today
print("fraction of raw kept today (stations at solver rate / raw u,v,a):", f"{st*9*4*steps/(nodes*36*steps):.2e}")

# ── cell 7 · run_63v3qtyc96z50ftadxcmtfega3 · succeeded ─────────────────────────────────────────────
import os, sys, numpy as np, time, json
WD = os.environ.get("CS_WORKDIR") or "."
C = os.path.join(WD, ".cache", "mp1")
print("cwd", os.getcwd().replace(WD, "<WD>"))
for f in sorted(os.listdir(C)):
    p = os.path.join(C, f); print(f, round(os.path.getsize(p)/1e9, 3), "GB")
print("module dir:", os.path.isdir(os.path.join(WD, "project", "wavecomp")), os.listdir(os.path.join(WD, "project", "wavecomp")) if os.path.isdir(os.path.join(WD, "project", "wavecomp")) else None)
import shutil
print("disk free GB", round(shutil.disk_usage(WD).free/1e9, 1))
print("cpus", os.cpu_count())
try:
    import psutil; print("mem avail GB", round(psutil.virtual_memory().available/1e9, 1))
except Exception as e:
    print(open("/proc/meminfo").read().split("\n")[2])
m = np.load(os.path.join(C, "model.npz"))
print({k: (m[k].shape if m[k].ndim else float(m[k])) for k in m.files})

# ── cell 8 · run_bqa5wxxfmbtb88s3t3dzexsnbz · succeeded ─────────────────────────────────────────────
import os, sys, time, pickle, importlib
import numpy as np
WD = os.environ.get("CS_WORKDIR") or "."
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm
importlib.reload(S); importlib.reload(Cm)
C = os.path.join(WD, ".cache", "mp1")

m = np.load(os.path.join(C, "model.npz"))
model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
srcA = [(int(j), int(i), stf) for j, i, stf in zip(m["src_j"], m["src_i"], m["src_stf"])]
print("sources A: rows", m["src_j"].min(), m["src_j"].max(), "cols", m["src_i"].min(), m["src_i"].max())

BLOCKS = dict(ROI=(80, 200, 640, 144, 144), SB100=(20, 400, 420, 40, 40), SB200=(40, 400, 440, 40, 40), SB300=(60, 400, 460, 40, 40))
recs = {k: Cm.LineRecorder(nt, *v) for k, v in BLOCKS.items()}
U = np.load(os.path.join(C, "u_full.npy"), mmap_mode="r")
chk = {}
def extra(n, u):
    if n in (1000, 3000, 5000, 8000):
        chk[n] = float(np.abs(u - U[n]).max() / np.abs(U[n]).max())
t0 = time.time()
S.run_global(model, dt, nt, srcA, alpha, on_step=Cm.MultiRecorder(list(recs.values()), extra).on_step)
print("global rerun (float64) %.0f s; max rel. difference to stored float32 field at steps:" % (time.time() - t0), chk)
with open(os.path.join(C, "recs_A.pkl"), "wb") as f:
    pickle.dump({k: dict(L=r.L, probes=r.probes, spec=BLOCKS[k]) for k, r in recs.items()}, f, protocol=4)
print("saved recorder data: %.0f MB" % (os.path.getsize(os.path.join(C, "recs_A.pkl")) / 1e6))

# ── cell 9 · run_qsrbh7gdx7pnw5v5njken4n8t8 · succeeded ─────────────────────────────────────────────
import os, sys, time, pickle, importlib, types
import numpy as np
WD = os.environ.get("CS_WORKDIR") or "."
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm
importlib.reload(S); importlib.reload(Cm)
C = os.path.join(WD, ".cache", "mp1")
if "model" not in globals():
    m = np.load(os.path.join(C, "model.npz"))
    model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
    dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
if "RA" not in globals():
    with open(os.path.join(C, "recs_A.pkl"), "rb") as f:
        RA = pickle.load(f)
if "U_roi" not in globals():
    U = np.load(os.path.join(C, "u_full.npy"), mmap_mode="r")
    t0 = time.time(); U_roi = np.ascontiguousarray(U[:, :81, 200:641]); print("ROI truth loaded %.0f s" % (time.time() - t0), U_roi.shape, U_roi.dtype)
    np.save(os.path.join(C, "uA_roi.npy"), U_roi)

def rec_ns(name, R=None):
    R = RA if R is None else R
    spec = R[name]["spec"]
    return types.SimpleNamespace(iz1=spec[0], ix0=spec[1], ix1=spec[2], mz=spec[3], mx=spec[4], L=R[name]["L"], probes=R[name]["probes"], spec=spec)

roi = rec_ns("ROI"); blk = Cm.Block(model, roi.iz1, roi.ix0, roi.ix1)
print("ROI block nodes", blk.nz, "x", blk.nx, "=", blk.nz * blk.nx, "| wall Vs: left %.0f-%.0f, bottom %.0f-%.0f m/s" % (
    model["vs"][:80, 199].min(), model["vs"][:80, 199].max(), model["vs"][80, 200:640].min(), model["vs"][80, 200:640].max()))
print("ROI interior Vs range %.0f-%.0f m/s" % (blk.vs.min(), blk.vs.max()))
G = Cm.impedance_lines(model, roi, dt)
surf_true = U_roi[:, 0, :]

def run_variant(variant, lines=None, Gd=None, nsteps=8000, rec=roi, block=blk, Utrue=U_roi, probes=True):
    ev = Cm.Evaluator(Utrue, dt, n_max=min(6400, nsteps - 1))
    pr = {}
    def on_step(n, u):
        ev.on_step(n, u)
        if probes and n in rec.probes:
            pr[n] = float(np.abs(u - rec.probes[n]).max() / max(np.abs(rec.probes[n]).max(), 1e-300))
    t0 = time.time()
    if variant == "D":
        uL, uB, uR = Cm.assemble_D(lines, rec.spec); block.decode_dirichlet(dt, nsteps, uL, uB, uR, on_step)
    elif variant == "C":
        ub, ue = Cm.assemble_C(lines, rec.spec); block.decode_drm(dt, nsteps, ub, ue, on_step)
    else:
        gL, gB, gR = Cm.assemble_I(Gd, rec.spec); block.decode_impedance(dt, nsteps, gL, gB, gR, on_step)
    return ev, pr, time.time() - t0

res_exact = {}
for v in "DCI":
    ev, pr, sec = run_variant(v, lines=roi.L, Gd=G)
    s = ev.summary(surf_true)
    res_exact[v] = dict(s, sec=sec, probe_max=max(pr.values()), probe_last=pr[8000])
    print(v, "decode %.0f s | max rel. diff to float64 truth at probe steps: %.2e (at step 8000: %.2e) | E_u %.2e E_v %.2e E_a %.2e (vs float32 truth)" % (
        sec, max(pr.values()), pr[8000], s["E_u"], s["E_v"], s["E_a"]))

# ── cell 10 · run_c3tgncnphe5bdg34y9j04zpt2f · succeeded ────────────────────────────────────────────
import time, os, subprocess
def cached():
    for l in open("/proc/meminfo"):
        if l.startswith("Cached:"): return int(l.split()[1]) / 1e6
c0 = cached(); time.sleep(8); c1 = cached()
print("page cache GB: %.2f -> %.2f in 8 s (%.0f MB/s)" % (c0, c1, (c1 - c0) * 1000 / 8))
print(subprocess.run("ps -eo pid,pcpu,pmem,rss,etime,stat,args --sort=-pcpu | head -8", shell=True, capture_output=True, text=True).stdout[:1500])
print(subprocess.run("df -h /root | tail -1; mount | grep -E ' /root| / ' | head -3", shell=True, capture_output=True, text=True).stdout)

# ── cell 11 · run_0fj8vq44f31zvwdzh9pqajeyvm · succeeded ────────────────────────────────────────────
import time, os
WD = os.environ.get("CS_WORKDIR")
p = os.path.join(WD, ".cache", "mp1", "u_full.npy")
def cached():
    for l in open("/proc/meminfo"):
        if l.startswith("Cached:"): return int(l.split()[1]) / 1e6
c0 = cached()
with open(p, "rb", buffering=0) as f:
    f.seek(6_500_000_000)
    t0 = time.time(); n = 0
    while n < 150_000_000:
        b = f.read(8_000_000); n += len(b)
    el = time.time() - t0
print("sequential read of %.0f MB from an uncached part: %.1f s -> %.0f MB/s ; page cache now %.2f GB (was %.2f)" % (n / 1e6, el, n / 1e6 / el, cached(), c0))

# ── cell 12 · run_bwhxpy1g9p2gq55dnx9zq1p50d · succeeded ────────────────────────────────────────────
import os, sys
WD = os.environ.get("CS_WORKDIR")
os.environ["SIREN_WIDTHS"] = "24,48,96,160"
os.environ["SIREN_STEPS"] = "15000"
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2")
exec(open(os.path.join(WD, "project", "wavecomp", "mp1_siren.py")).read())

# ── cell 13 · run_qm6549c85jqw80vd38b2e4pt71 · succeeded ────────────────────────────────────────────
import numpy as np, blosc2, time
print("blosc2", blosc2.__version__, "| ZFP codecs:", [c for c in dir(blosc2.Codec) if "ZFP" in c])
rng = np.random.default_rng(0)
t = np.linspace(0, 20, 256)[:, None]; x = np.linspace(0, 6, 128)[None, :]
A = (np.sin(2 * np.pi * (t - x)) * np.exp(-0.05 * t) + 0.3 * np.sin(5.3 * t + 2 * x)).astype(np.float32)
for meta_try in (-3, 253):
    try:
        cp = dict(codec=blosc2.Codec.ZFP_ACC, codec_meta=meta_try, filters=[blosc2.Filter.NOFILTER], filters_meta=[0], clevel=5, splitmode=blosc2.SplitMode.NEVER_SPLIT)
        b = blosc2.asarray(A, cparams=cp, chunks=A.shape, blocks=(64, 64))
        D = b[:]
        print("codec_meta", meta_try, "-> max abs err %.2e, nbytes %d, cbytes %d, ratio %.1f" % (np.abs(D - A).max(), b.schunk.nbytes, b.schunk.cbytes, b.schunk.nbytes / b.schunk.cbytes))
    except Exception as e:
        print("codec_meta", meta_try, "failed:", type(e).__name__, str(e)[:200])
# lossless reference
for name, cp in (("zstd+shuffle", dict(codec=blosc2.Codec.ZSTD, clevel=5, filters=[blosc2.Filter.SHUFFLE])),
                 ("zstd+bitshuffle", dict(codec=blosc2.Codec.ZSTD, clevel=5, filters=[blosc2.Filter.BITSHUFFLE]))):
    b = blosc2.asarray(A, cparams=cp)
    print(name, "lossless ratio %.2f" % (b.schunk.nbytes / b.schunk.cbytes))
# float64 support?
try:
    cp = dict(codec=blosc2.Codec.ZFP_ACC, codec_meta=-6, filters=[blosc2.Filter.NOFILTER], filters_meta=[0], splitmode=blosc2.SplitMode.NEVER_SPLIT)
    b = blosc2.asarray(A.astype(np.float64), cparams=cp, chunks=A.shape, blocks=(64, 64))
    print("float64 ZFP_ACC 1e-6: max err %.2e ratio %.1f" % (np.abs(b[:] - A).max(), b.schunk.nbytes / b.schunk.cbytes))
except Exception as e:
    print("float64 failed", e)

# ── cell 14 · run_2enepgvq1mszbxqpa7hbwx4vfr · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 15 · run_c8znsshh08ryaepznez8cm09fb · succeeded ────────────────────────────────────────────
importlib.reload(Cm)
RES = []; CURVES = {}
for q in (16, 32, 48, 64):
    for v in "DCI":
        go("time q=%d" % q, v, q, 1, keep_curve=True)

# ── cell 16 · run_jdrbvwj1mfg6yfbkpbt2v0ezcy · succeeded ────────────────────────────────────────────
import os, sys, time, pickle
import numpy as np
WD = os.environ.get("CS_WORKDIR")
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm
C = os.path.join(WD, ".cache", "mp1")
m = np.load(os.path.join(C, "model.npz"))
model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
# Scenario B: a different fault on the other side of the basin, dipping away from it, different slip pattern
srcB = S.rupture_sources(model, dt, nt, n_sub=14, x_top=3300.0, z_top=600.0, dip_deg=120.0, spacing=30.0, v_rup=1800.0, seed=7)
print("scenario B sources: x %.0f-%.0f m, z %.0f-%.0f m" % (min(s[1] for s in srcB) * 5, max(s[1] for s in srcB) * 5, min(s[0] for s in srcB) * 5, max(s[0] for s in srcB) * 5))
rec = Cm.LineRecorder(nt, 80, 200, 640, 144, 144)
UB = np.zeros((nt + 1, 81, 441), np.float32)
def extra(n, u):
    UB[n] = u[:81, 200:641]
t0 = time.time()
S.run_global(model, dt, nt, srcB, alpha, on_step=Cm.MultiRecorder([rec], extra).on_step)
print("scenario B global run %.0f s; max |u| in ROI %.3f" % (time.time() - t0, np.abs(UB).max()))
np.save(os.path.join(C, "uB_roi.npy"), UB)
with open(os.path.join(C, "recs_B.pkl"), "wb") as f:
    pickle.dump({"ROI": dict(L=rec.L, probes=rec.probes, spec=(80, 200, 640, 144, 144))}, f, protocol=4)
np.savez(os.path.join(C, "srcB.npz"), j=[s[0] for s in srcB], i=[s[1] for s in srcB], stf=np.array([s[2] for s in srcB]))
print("saved")

# ── cell 17 · run_z42v6yxwz0r7v3h5fed5av7ny7 · succeeded ────────────────────────────────────────────
# T3: decimation along the walls as well (time step fixed at q = 32, i.e. every 0.04 s)
for p, ph in ((4, 4), (8, 8), (16, 16), (8, 16)):
    for v in "DCI":
        go("space p=%d/%d q=32" % (p, ph), v, 32, p, p_h=ph, keep_curve=(p == 8 and ph == 16))
for q in (48, 64):
    for v in "CI":
        go("space p=8/16 q=%d" % q, v, q, 8, p_h=16)
# T4: independent random errors of 0.1 % (rms) on every stored value
for v in ("D", "C", "Cd", "I"):
    go("noise 1e-3, p=8/16 q=32", v, 32, 8, p_h=16, codec=noise_codec(1e-3), keep_curve=True)
# T5: ZFP error-bounded coding of the stored gathers
for tol in (1e-2, 1e-3, 1e-4):
    for v in ("D", "Cd", "I"):
        go("ZFP tol %.0e, p=8/16 q=32" % tol, v, 32, 8, p_h=16, codec=zfp_codec(tol), extra=dict(tol=tol))
for tol in (1e-2, 1e-3):
    go("ZFP tol %.0e, p=8/16 q=48" % tol, "I", 48, 8, p_h=16, codec=zfp_codec(tol), extra=dict(tol=tol))
np.savez(os.path.join(C, "skeleton_curves.npz"), **{k.replace(" ", "_").replace("=", "").replace("/", "-").replace(",", "") + "__" + r: v for (k, r_), v in [((n, 0), c) for n, c in CURVES.items()] for r, v in (("err", v[0]), ("ref", v[1]))} if False else {})
import pickle
with open(os.path.join(C, "skeleton_curves.pkl"), "wb") as f:
    pickle.dump(CURVES, f)
print("done", len(RES))

# ── cell 18 · run_2n9387bta3kkf5jk72asj38nr3 · succeeded ────────────────────────────────────────────
import os, sys, time
WD = os.environ.get("CS_WORKDIR")
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_baselines as B
# Scenario C: the same fault as scenario A, a different rupture (other random strengths and delays, faster rupture)
info = B.make_scenario("C", n_sub=14, x_top=700.0, z_top=700.0, dip_deg=60.0, spacing=30.0, v_rup=2400.0, seed=11)
print("scenario C: global run %.0f s; max |u| in ROI %.3f; sources x %.0f-%.0f m, z %.0f-%.0f m" % (
    info["seconds"], info["max_abs_u"], *info["src_x"], *info["src_z"]))

# ── cell 19 · run_1cwe9058wrwy1be38d6r4e46ya · succeeded ────────────────────────────────────────────
import os, sys, time, json
import numpy as np
WD = os.environ.get("CS_WORKDIR")
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_baselines as B
model, dt, nt, alpha = B.load_model()
t0 = time.time()
UA = np.load(os.path.join(B.CACHE, "uA_roi.npy"))
print("ROI truth A", UA.shape, UA.dtype, "loaded in %.0f s; raw u,v,a float32: %.2f GB" % (time.time() - t0, B.raw_bytes(UA) / 1e9), flush=True)
def log(*a):
    print(*a, flush=True)
out = {}
# M2: dense recording at the native nodes every 0.04 s (q = 32), lossless and ZFP
out["M2"] = B.m2_dense(UA, dt, q=32, log=log)
with open(os.path.join(B.CACHE, "baseline_results.json"), "w") as f: json.dump(out, f)
# M1: resampling in time and space, and ZFP on top of near-Nyquist samples
out["M1"] = B.m1_sampling(UA, dt, qs=(16, 32, 48, 64), ps=(1, 2, 4, 8),
                          zfp=[(64, 2, 1e-3), (64, 2, 1e-4), (48, 2, 1e-3), (48, 2, 1e-4), (64, 4, 1e-3), (64, 4, 1e-4)], log=log)
with open(os.path.join(B.CACHE, "baseline_results.json"), "w") as f: json.dump(out, f)
print("done in %.0f s" % (time.time() - t0))

# ── cell 20 · run_bdmw9wv067770efrac8p367w40 · succeeded ────────────────────────────────────────────
import os, sys, time, json
import numpy as np
WD = os.environ.get("CS_WORKDIR")
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_baselines as B, mp1_solver as S
model, dt, nt, alpha = B.load_model()
def log(*a):
    print(*a, flush=True)
t0 = time.time()
UA = np.load(os.path.join(B.CACHE, "uA_roi.npy"))
others = {k: np.load(os.path.join(B.CACHE, "u%s_roi.npy" % k), mmap_mode="r") for k in ("B", "C")}
log("scenarios loaded: A", UA.shape, "| rms of ROI field A %.3e, B %.3e, C %.3e" % tuple(
    float(np.sqrt(np.mean(np.asarray(x[::16], dtype=float) ** 2))) for x in (UA, others["B"], others["C"])))
# M3: POD of scenario A; projection of scenarios B (other fault) and C (same fault, other rupture) on its modes
pod, Phi, X, Xo = B.m3_pod(UA, others, dt, log=log)
# M4: sensors chosen by pivoted QR on the POD modes of A, gappy-POD reconstruction of A, B and C
sens = B.m4_sensors(Phi, X, Xo, UA.shape[1:], log=log)
out = dict(M3=pod, M4=sens)
with open(os.path.join(B.CACHE, "pod_results.json"), "w") as f: json.dump(out, f)
# Where does plain spatial resampling lose accuracy? error map for every 2nd and 4th node
x = np.arange(200, 641) * model["h"]; z = np.arange(81) * model["h"]
bd = S.basin_depth_profile(x)
near = np.abs(z[:, None] - bd[None, :]) <= 20.0            # within 20 m of the basin-rock interface
near &= (bd[None, :] > 0)
maps = {}
for p in (2, 4):
    m = B.m1_error_map(UA, p)
    maps[p] = m
    e2 = m ** 2
    log("spatial resampling p=%d: relative error %.2e | share of squared error within 20 m of the basin-rock interface: %.0f %% (those nodes are %.0f %% of the ROI) | median map value %.1e, max %.1e" % (
        p, float(np.sqrt(e2.mean())), 100 * e2[near].sum() / e2.sum(), 100 * near.mean(), float(np.median(m)), float(m.max())))
np.savez(os.path.join(B.CACHE, "m1_error_maps.npz"), p2=maps[2], p4=maps[4], near=near)
log("done in %.0f s" % (time.time() - t0))

# ── cell 21 · run_14kjcxe4pzmp8730k6cnzfwyzk · succeeded ────────────────────────────────────────────
import pickle
if "RES" not in globals() or "go" not in globals():
    raise RuntimeError("driver state missing")
# ---- T6: more operating points for the Dirichlet skeleton on scenario A
for q in (48, 64):
    go("space p=4/4 q=%d" % q, "D", q, 4, p_h=4)
for tol in (1e-3, 1e-4):
    go("ZFP tol %.0e, p=4/4 q=32" % tol, "D", 32, 4, p_h=4, codec=zfp_codec(tol), extra=dict(tol=tol))
go("ZFP tol 1e-04, p=1 q=32", "D", 32, 1, codec=zfp_codec(1e-4), extra=dict(tol=1e-4))
go("ZFP tol 1e-03, p=4/4 q=32", "I", 32, 4, p_h=4, codec=zfp_codec(1e-3), extra=dict(tol=1e-3))
# ---- T7: other rupture scenarios, same recording layout, nothing retrained or retuned
for sc in ("B", "C"):
    with open(os.path.join(C, "recs_%s.pkl" % sc), "rb") as f:
        Rs = pickle.load(f)
    Us = np.load(os.path.join(C, "u%s_roi.npy" % sc))
    rs = rec_ns("ROI", Rs)
    Gs = Cm.impedance_lines(model, rs, dt)
    for (v, q, p, ph, cod, tag) in (("D", 32, 1, 1, None, "p=1 q=32"), ("D", 32, 4, 4, None, "p=4/4 q=32"),
                                    ("D", 32, 8, 16, zfp_codec(1e-3), "ZFP tol 1e-03, p=8/16 q=32"),
                                    ("I", 32, 4, 4, None, "p=4/4 q=32")):
        go("scenario %s, %s" % (sc, tag), v, q, p, p_h=ph, codec=cod, rec=rs, block=blk, Gd=Gs, Utrue=Us, extra=dict(scenario=sc))
    del Rs, Us, rs, Gs
# ---- T8: small blocks inside the soft basin (walls in sediment)
for name in ("SB100", "SB200", "SB300"):
    rb = rec_ns(name)
    bb = Cm.Block(model, rb.iz1, rb.ix0, rb.ix1)
    Ub = np.ascontiguousarray(U_roi[:, : rb.iz1 + 1, rb.ix0 - 200: rb.ix1 - 200 + 1])
    Gb = Cm.impedance_lines(model, rb, dt)
    print("%s: %d x %d nodes, Vs %.0f-%.0f m/s" % (name, bb.nz, bb.nx, bb.vs.min(), bb.vs.max()), flush=True)
    for (v, q, p) in (("D", 32, 1), ("D", 32, 2), ("D", 64, 2), ("D", 32, 4), ("I", 32, 1), ("I", 32, 2)):
        go("%s p=%d q=%d" % (name, p, q), v, q, p, rec=rb, block=bb, Gd=Gb, Utrue=Ub, extra=dict(block=name))
print("done", len(RES))

# ── cell 22 · run_93nxwawbfzqn4q5b91nmmewfka · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    # How much of the wall-trace energy lies outside the propagating cone of the wall's own material?
    # (bottom wall of the ROI: 50 m below the deepest part of the basin; left wall: 100 m outside the basin edge)
    import numpy as np
    h = model["h"]
    def cone_fraction(L, c_min, taper=64):
        """Share of the energy of a trace gather L[n, j] at |k| > 2 pi f / c_min (apparent velocity below c_min)."""
        A = L[:6402].astype(float).copy()
        wx = np.ones(A.shape[1]); r = np.hanning(2 * taper); wx[:taper] = r[:taper]; wx[-taper:] = r[taper:]
        wt = np.ones(A.shape[0]); wt[-400:] = np.hanning(800)[400:]
        F = np.fft.rfft2(A * wt[:, None] * wx[None, :], axes=(1, 0))      # rfft over time (axis 0), fft over space
        f = np.fft.rfftfreq(A.shape[0], dt)[:, None]
        k = np.abs(np.fft.fftfreq(A.shape[1], h))[None, :]                 # cycles per metre
        P = np.abs(F) ** 2
        band = (f > 0.2)
        out = {}
        for name, cc in (("c_min", c_min), ("c_min/2", c_min / 2), ("c_min/4", c_min / 4)):
            out[name] = float(P[(k > f / cc) & band].sum() / P[band].sum())
        return out
    iz1, ix0, ix1, mz, mx = roi.spec
    cB = float(model["vs"][iz1 - 1: iz1 + 1, ix0 - mx: ix1 + mx].min())
    cL = float(model["vs"][: iz1 + mz, ix0 - 1: ix0 + 1].min())
    fb = cone_fraction(roi.L["Bb"], cB)
except Exception:
    __import__("builtins").print("cell 22 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 23 · run_meggezvterbnx474vkab6917qt · succeeded ────────────────────────────────────────────
import numpy as np
h = model["h"]
def cone_fraction(L, c_min, taper=64):
    """Share of the energy of a trace gather L[n, j] at |k| > f / c (apparent velocity below c)."""
    A = L[:6402].astype(float).copy()
    wx = np.ones(A.shape[1]); r = np.hanning(2 * taper); wx[:taper] = r[:taper]; wx[-taper:] = r[taper:]
    wt = np.ones(A.shape[0]); wt[-400:] = np.hanning(800)[400:]
    F = np.fft.fft(np.fft.rfft(A * wt[:, None] * wx[None, :], axis=0), axis=1)
    f = np.fft.rfftfreq(A.shape[0], dt)[:, None] * np.ones((1, A.shape[1]))
    k = np.abs(np.fft.fftfreq(A.shape[1], h))[None, :] * np.ones((F.shape[0], 1))     # cycles per metre
    P = np.abs(F) ** 2
    band = f > 0.2
    tot = P[band].sum()
    return [float(P[(k > f / cc) & band].sum() / tot) for cc in (c_min, c_min / 2, c_min / 4)]
iz1, ix0, ix1, mz, mx = roi.spec
cB = float(model["vs"][iz1 - 1: iz1 + 1, ix0 - mx: ix1 + mx].min())
cL = float(model["vs"][: iz1 + mz, ix0 - 1: ix0 + 1].min())
fb = cone_fraction(roi.L["Bb"], cB)
fl = cone_fraction(np.concatenate([roi.L["Lb"][:, ::-1], roi.L["Lb"][:, 1:]], axis=1), cL)   # even mirror at the free surface
gb = cone_fraction(G["gB"], cB)
print("bottom wall u (min Vs %.0f m/s): energy share with apparent velocity below Vs_min %.2e, below Vs_min/2 %.2e, below Vs_min/4 %.2e" % (cB, *fb))
print("bottom wall g (impedance data) : %.2e, %.2e, %.2e" % tuple(gb))
print("left wall u   (min Vs %.0f m/s): %.2e, %.2e, %.2e" % (cL, *fl))
print("amplitude ratios (sqrt of the first share): u bottom %.1e, g bottom %.1e, u left %.1e" % (fb[0] ** 0.5, gb[0] ** 0.5, fl[0] ** 0.5))

# ------------------------------------------------------------------ storage estimates for 3D runs
def wall_values(area_km2, c, f, T, n_w, n_t, comps=3):
    """Stored values on a wall: n_w samples per shortest apparent wavelength c/f in both directions,
    n_t samples per shortest period, for a record of T seconds."""
    nodes = area_km2 * 1e6 * (n_w * f / c) ** 2
    return nodes * comps * n_t * f * T, nodes
GB = 1e9
print()
print("wall storage per km^2 and 30 s at 12 Hz, float32, three components (n_w samples per wavelength, n_t per period):")
for (n_w, n_t) in ((5.0, 4.5), (2.5, 2.3)):
    print("  n_w=%.1f n_t=%.1f: " % (n_w, n_t) + ", ".join("c=%d m/s: %.3f GB" % (c, 4 * wall_values(1.0, c, 12.0, 30.0, n_w, n_t)[0] / GB) for c in (250, 500, 1000, 2000)))
# (a) dense test box: 0.5 x 0.5 x 0.2 km, 1.8 million native nodes, frames every 0.04 s, 2,500 frames (100 s)
side_area, bot_area = 4 * 0.5 * 0.2, 0.5 * 0.5
dense = 1.8e6 * 3 * 4 * 2500
print()
print("(a) test box 0.5 x 0.5 x 0.2 km: dense native recording, 2,500 frames, float32: %.1f GB" % (dense / GB))
for f in (5.0, 10.0):
    for (n_w, n_t) in ((5.0, 4.5), (2.5, 2.3)):
        for (cs, cb) in ((250.0, 500.0), (400.0, 800.0)):
            v = wall_values(side_area, cs, f, 100.0, n_w, n_t)[0] + wall_values(bot_area, cb, f, 100.0, n_w, n_t)[0]
            print("    f_max %2.0f Hz, n_w %.1f, n_t %.1f, side walls at %3.0f m/s, bottom at %3.0f m/s: %6.3f GB  (dense / skeleton = %5.0f)" % (
                f, n_w, n_t, cs, cb, 4 * v / GB, dense / (4 * v)))
# (b) a whole region: 60 x 60 km, slab from the surface to 200 m, tiled into 2 x 2 km blocks, 12 Hz, 30 s
Lx = Ly = 60.0; depth = 0.2; tile = 2.0
n_lines = int(Lx / tile) + 1
wall_area = 2 * n_lines * Lx * depth
bot_area = Lx * Ly
print()
print("(b) 60 x 60 km slab to 200 m depth in %d tiles of %g x %g km: internal and outer wall area %.0f km^2, bottom area %.0f km^2" % ((Lx / tile) ** 2, tile, tile, wall_area, bot_area))
for (n_w, n_t) in ((5.0, 4.5), (2.5, 2.3)):
    for (cs, cb) in ((400.0, 800.0), (500.0, 1000.0)):
        vw, nw = wall_values(wall_area, cs, 12.0, 30.0, n_w, n_t)
        vb, nb = wall_values(bot_area, cb, 12.0, 30.0, n_w, n_t)
        print("    n_w %.1f, n_t %.1f, walls at %3.0f m/s, bottom at %4.0f m/s: walls %6.1f GB + bottom %6.1f GB = %6.1f GB per scenario (%.1f million recording nodes)" % (
            n_w, n_t, cs, cb, 4 * vw / GB, 4 * vb / GB, 4 * (vw + vb) / GB, (nw + nb) / 1e6))
raw = 20.88e9 * 9 * 4 * 60000
print("    for comparison: every node and step, u, v, a: %.1f PB; today's 21,866 stations with nine channels at every step: %.1f GB" % (raw / 1e15, 21866 * 9 * 4 * 60000 / GB))
# decode cost from the published run statistics (simulations 44 to 57: 20.88e9 nodes, 60,000 steps, 14.96 h wall clock)
for cores in (22400, 28000):
    rate = 20.88e9 * 60000 / (14.96 * cores)
    print("    solver throughput at %d cores: %.2e node-steps per core-hour -> re-solve of a block with 10 million nodes for 60,000 steps: %.0f core-hours; with 1.8 million nodes: %.0f core-hours" % (
        cores, rate, 1e7 * 60000 / rate, 1.8e6 * 60000 / rate))

# ── cell 24 · run_pvxj6fv4sv6zqswyvrvfmr3z40 · succeeded ────────────────────────────────────────────
import json, os
print(open(os.path.join(C, "siren_results.json")).read()[:1500])
print(len(RES), sorted(set(r["name"] for r in RES))[:80])
print({k: type(v).__name__ for k, v in RES[-1].items()})
print("CURVES keys:", list(CURVES.keys()))
import matplotlib; print(matplotlib.__version__)

# ── cell 25 · run_41hct9ffsj82djp54cm1y8pj39 · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import numpy as np, matplotlib.pyplot as plt
import mp1_baselines as B
apply_figure_style()
print("cwd:", os.getcwd())
hh = model["h"]
xn = np.arange(model["nx"]) * hh / 1000.0
zn = np.arange(model["nz"]) * hh / 1000.0
frame = B.read_frames(os.path.join(C, "u_full.npy"), [3200], slice(0, model["nz"]), slice(0, model["nx"]))[0]
mm = np.load(os.path.join(C, "model.npz")); sb = np.load(os.path.join(C, "srcB.npz"))
a_row, a_col = np.asarray(mm["src_j"]), np.asarray(mm["src_i"])
if a_row.max() > 280: a_row, a_col = a_col, a_row
b_row, b_col = np.asarray(sb["j"]), np.asarray(sb["i"])
print("fault A rows %d-%d cols %d-%d | fault B rows %d-%d cols %d-%d | snapshot max |u| %.3f" % (a_row.min(), a_row.max(), a_col.min(), a_col.max(), b_row.min(), b_row.max(), b_col.min(), b_col.max(), np.abs(frame).max()))
iz1, ix0, ix1 = 80, 200, 640
x0, x1, z1 = ix0 * hh / 1000, ix1 * hh / 1000, iz1 * hh / 1000
WALL = "#D55E00"
fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.1), constrained_layout=True)
ax = axes[0]
im = ax.pcolormesh(xn, zn, model["vs"], cmap="viridis", shading="flat", rasterized=True)
cb = fig.colorbar(im, ax=ax, pad=0.01, aspect=14); cb.set_label("Shear wave velocity (m/s)")
ax.plot(a_col * hh / 1000, a_row * hh / 1000, color="white", lw=2.2, solid_capstyle="round")
ax.plot(b_col * hh / 1000, b_row * hh / 1000, color="white", lw=2.2, solid_capstyle="round")
box = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
ax.text(0.78, 0.86, "fault of scenarios A and C", ha="left", va="center", fontsize=8, bbox=box)
ax.text(3.42, 1.08, "fault of\nscenario B", ha="left", va="center", fontsize=8, bbox=box)
ax.plot([x0, x0, x1, x1], [0, z1, z1, 0], color=WALL, lw=2.0)
ax.text(2.1, 0.52, "block to restore; traces are stored on its three walls", ha="center", va="center", fontsize=8, bbox=box)
ax.set_title("Model: a soft basin in rock, 801 x 281 nodes at 5 m")
ax.set_ylabel("Depth (km)")
ax = axes[1]
vmax = float(np.percentile(np.abs(frame), 99.7))
im2 = ax.pcolormesh(xn, zn, frame[:-1, :-1], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="flat", rasterized=True)
cb2 = fig.colorbar(im2, ax=ax, pad=0.01, aspect=14, ticks=[-vmax, 0, vmax]); cb2.set_label("Displacement"); cb2.ax.set_yticklabels(["-", "0", "+"])
ax.plot([x0, x0, x1, x1], [0, z1, z1, 0], color="black", lw=1.0)
ax.set_title("Displacement 4.0 s into scenario A: slow waves trapped in the basin")
ax.set_ylabel("Depth (km)"); ax.set_xlabel("Distance (km)")
for a, l in zip(axes, "ab"):
    a.set_xlim(0, 4.0); a.set_ylim(1.4, 0); a.set_aspect("equal")
    panel_letter(a, l, dx=-0.075)
# Shows: Model problem 1: two maps, distance across, depth down. Top: shear wave velocity with the two faults and the block x 1.0-3.2 km, z 0-0.4 km whose three walls hold the stored traces. Bottom: displacement at 4.0 s of scenario A.
# Methods:
# 1. The 2D antiplane (SH) model has a basin with 250 m/s at the surface set in rock, with 5 % small-scale velocity variation.
# 2. Scenario A is a line of 14 sub-sources rupturing up-dip on the left fault; scenario C uses the same fault, scenario B the right one.
# 3. The lower map is one stored frame of the explicit finite element run (step 3200 of 8000, time step 1.25 ms).
# 4. Its colour scale is symmetric about zero and clipped at the 99.7th percentile of the absolute displacement.
fig.savefig("fig1_model_problem.png")
check_figure(fig, "fig1_model_problem.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ── cell 26 · run_rprnga42crv72yseacm0d7wbh6 · succeeded ────────────────────────────────────────────
import os, json
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import numpy as np, matplotlib.pyplot as plt
apply_figure_style()
bl = json.load(open(os.path.join(C, "baseline_results.json")))
pr = json.load(open(os.path.join(C, "pod_results.json")))
sr = json.load(open(os.path.join(C, "siren_results.json")))
isA = lambda r: ("scenario" not in r) and ("block" not in r) and (not r["name"].startswith("noise"))
S_ = {
    "Wall traces + re-solve (displacement)": [(r["CR"], r["E_u"], r["E_a"]) for r in RES if isA(r) and r["variant"] == "D"],
    "Wall traces + re-solve (impedance)": [(r["CR"], r["E_u"], r["E_a"]) for r in RES if isA(r) and r["variant"] == "I"],
    "Dense recording, 0.04 s frames": [(r["CR"], r["E_u"], r["E_a"]) for r in bl["M2"]],
    "Resampling in space and time": [(r["CR"], r["E_u"], r["E_a"]) for r in bl["M1"]],
    "POD": [(r["CR"], r["E_u"], r["E_a"]) for r in pr["M3"]["rows"] if "E_u" in r],
    "Neural field (SIREN)": [(3 * sr["block_values"] / q_["params"], q_["test_err"], np.nan) for q_ in sr["runs"]],
}
def front(P, j):
    """Non-dominated points: no other point has a higher ratio and a lower error."""
    P = sorted([p for p in P if np.isfinite(p[j])], key=lambda p: -p[0]); out = []; best = np.inf
    for p in P:
        if p[j] < best: out.append(p); best = p[j]
    return np.array(out)
for k, v in S_.items():
    f1 = front(v, 1)
    print("%-40s %2d points | best ratio at displacement error <= 1e-3: %s | <= 1e-2: %s" % (k, len(v),
          ("%.0f" % max([p[0] for p in v if p[1] <= 1e-3])) if any(p[1] <= 1e-3 for p in v) else "none",
          ("%.0f" % max([p[0] for p in v if p[1] <= 1e-2])) if any(p[1] <= 1e-2 for p in v) else "none"))
FOCAL = "#0057B8"
col = dict(zip(S_, focal_palette(list(S_), [list(S_)[0], list(S_)[1]], FOCAL, other="muted")))
mk = {list(S_)[0]: ("o", True), list(S_)[1]: ("s", False), list(S_)[2]: ("^", True), list(S_)[3]: ("D", True), list(S_)[4]: ("X", True), list(S_)[5]: ("P", True)}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True)
for j, ax in zip((1, 2), axes):
    for k, v in S_.items():
        v = np.array([p for p in v if np.isfinite(p[j])])
        if len(v) == 0: continue
        m, filled = mk[k]
        foc = k.startswith("Wall")
        ax.scatter(v[:, 0], v[:, j], marker=m, s=26 if foc else 20, facecolors=col[k] if filled else "white", edgecolors=col[k],
                   linewidths=1.1, zorder=3 if foc else 2, label=k)
        f = front(list(map(tuple, v)), j)
        ax.plot(f[:, 0], f[:, j], color=col[k], lw=1.4 if foc else 0.9, zorder=2 if foc else 1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(30, 4e5)
    ax.set_xlabel("Compression ratio against u, v, a\nat every node and step")
axes[0].set_ylim(3e-7, 2.0); axes[1].set_ylim(1e-4, 2.0)
axes[0].set_ylabel("Relative error of displacement"); axes[1].set_ylabel("Relative error of acceleration")
axes[0].set_title("Displacement"); axes[1].set_title("Acceleration")
axes[1].axhline(1.8e-4, color="#6B6B6B", lw=0.8, ls=":")
axes[1].text(3.5e5, 1.25e-4, "rounding floor of the float32 reference", ha="right", va="center", fontsize=7, color="#6B6B6B")
goodness_arrow(axes[0], text="lower = better", loc="upper left")
axes[0].legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
panel_letter(axes[0], "a", dx=-0.2); panel_letter(axes[1], "b", dx=-0.2)
# Shows: Storage against accuracy on the 2D model problem: two log-log scatter plots, compression ratio across, relative error up (displacement left, acceleration right), six methods. At displacement error up to 1e-3 the best ratio printed above is highest for wall traces with re-solve.
# Methods:
# 1. One rupture scenario (A) was run; the block x 1.0-3.2 km, z 0-0.4 km holds 35,721 nodes and 8,001 steps.
# 2. Compression ratio is the size of displacement, velocity and acceleration as float32 at every node and step, divided by the stored bytes.
# 3. Errors are relative L2 errors over the block and the first 8 s, against the float32 reference; velocity and acceleration by central differences.
# 4. Wall traces: displacement or impedance data on the three walls, kept every 16th to 64th step and every 1st to 16th node, as float32 or ZFP, then a block re-solve.
# 5. Dense recording: every node, every 32nd step, as float32, Zstd or ZFP; resampling: every p-th node and q-th step with windowed-sinc interpolation, with and without ZFP.
# 6. POD: rank 40 to 160 basis of 501 snapshots; neural field: SIREN fitted to a 200 m sub-block for 4 s (displacement only, ratio counted as raw values times three over weights).
# 7. Lines join the non-dominated points of each method.
fig.savefig("fig2_storage_vs_error.png")
check_figure(fig, "fig2_storage_vs_error.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ── cell 27 · run_t7qv4h76r51b8xkk72tmsgwz5j · succeeded ────────────────────────────────────────────
import os, json
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import numpy as np, matplotlib.pyplot as plt
apply_figure_style()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), constrained_layout=True)
handles = []
for j, ax in zip((1, 2), axes):
    for k, v in S_.items():
        v = np.array([p for p in v if np.isfinite(p[j])])
        if len(v) == 0: continue
        m, filled = mk[k]
        foc = k.startswith("Wall")
        hdl = ax.scatter(v[:, 0], v[:, j], marker=m, s=26 if foc else 20, facecolors=col[k] if filled else "white", edgecolors=col[k],
                         linewidths=1.1, zorder=3 if foc else 2, label=k)
        if j == 1: handles.append(hdl)
        f = front(list(map(tuple, v)), j)
        ax.plot(f[:, 0], f[:, j], color=col[k], lw=1.3 if foc else 0.8, zorder=2 if foc else 1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(30, 4e5)
    ax.set_xlabel("Compression ratio against u, v, a\nat every node and step")
axes[0].set_ylim(3e-7, 2.0); axes[1].set_ylim(1e-4, 2.0)
axes[0].set_ylabel("Relative error of displacement"); axes[1].set_ylabel("Relative error of acceleration")
axes[0].set_title("Displacement"); axes[1].set_title("Acceleration")
axes[1].axhline(1.8e-4, color="#6B6B6B", lw=0.8, ls=":")
axes[1].text(3.5e5, 1.3e-4, "rounding floor of the float32 reference", ha="right", va="center", fontsize=7, color="#6B6B6B")
goodness_arrow(axes[0], text="lower = better", loc="upper left")
fig.legend(handles, [h_.get_label() for h_ in handles], loc="outside lower center", ncol=3, fontsize=7, handletextpad=0.3, columnspacing=1.2)
panel_letter(axes[0], "a", dx=-0.2); panel_letter(axes[1], "b", dx=-0.2)
# Shows: Storage against accuracy on the 2D model problem: two log-log scatter plots, compression ratio across, relative error up (displacement left, acceleration right), six methods. At displacement error up to 1e-3 the best ratio is 58,510 for wall traces with re-solve, 659 for dense recording, 190 for resampling.
# Changed: the legend moved below the panels, off the data.
# Methods:
# 1. One rupture scenario (A) was run; the block x 1.0-3.2 km, z 0-0.4 km holds 35,721 nodes and 8,001 steps.
# 2. Compression ratio is the size of displacement, velocity and acceleration as float32 at every node and step, divided by the stored bytes.
# 3. Errors are relative L2 errors over the block and the first 8 s, against the float32 reference; velocity and acceleration by central differences.
# 4. Wall traces: displacement or impedance data on the three walls, kept every 16th to 64th step and every 1st to 16th node, as float32 or ZFP, then a block re-solve.
# 5. Dense recording: every node, every 32nd step, as float32, Zstd or ZFP; resampling: every p-th node and q-th step with windowed-sinc interpolation, with and without ZFP.
# 6. POD: rank 40 to 160 basis of 501 snapshots; neural field: SIREN fitted to a 200 m sub-block for 4 s (displacement only, ratio counted as raw values times three over weights).
# 7. Lines join the non-dominated points of each method.
fig.savefig("fig2_storage_vs_error.png")
check_figure(fig, "fig2_storage_vs_error.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ---------------------------------------------------------------- figure 3: why the data-driven baselines stall
rows = pr["M3"]["rows"]
rk = np.array([r["rank"] for r in rows])
eA = np.array([r["err_A"] for r in rows]); eB = np.array([r["proj_err_B"] for r in rows]); eC = np.array([r["proj_err_C"] for r in rows])
npar = np.array([q_["params"] for q_ in sr["runs"]]) / sr["nyquist_samples"]
nerr = np.array([q_["test_err"] for q_ in sr["runs"]])
em = np.load(os.path.join(C, "m1_error_maps.npz"))
print("POD error at ranks", rk.tolist(), "| A", np.round(eA, 5).tolist(), "| C", np.round(eC, 4).tolist(), "| B", np.round(eB, 3).tolist())
print("SIREN weights / sampling count", np.round(npar, 2).tolist(), "error", np.round(nerr, 3).tolist())
print("error map p=2: min %.1e max %.1e" % (em["p2"].min(), em["p2"].max()))
fig = plt.figure(figsize=(7.2, 5.4), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0])
ax = fig.add_subplot(gs[0, 0])
cA, cC, cB = focal_palette(["A", "C", "B"], ["A"], FOCAL, other="ordinal")
for e, c_, m_, lab in ((eA, cA, "o", "scenario A itself"), (eC, cC, "s", "C: same fault,\nnew rupture"), (eB, cB, "^", "B: another fault")):
    ax.plot(rk, e, color=c_, marker=m_, ms=4, lw=1.3)
end_of_line_labels(ax, [rk, rk, rk], [eA, eC, eB], ["scenario A itself", "C: same fault,\nnew rupture", "B: another fault"], colors=[cA, cC, cB], fontsize=8)
ax.axvline(110, color="#6B6B6B", lw=0.8, ls=":")
ax.text(113, 0.25, "2WT = 110", fontsize=7, color="#6B6B6B", ha="left", va="center")
ax.set_yscale("log"); ax.set_ylim(3e-6, 2); ax.set_xlim(0, 300); ax.set_xticks([0, 50, 100, 150, 200])
ax.set_xlabel("Number of POD modes from scenario A"); ax.set_ylabel("Relative error of displacement")
ax.set_title("A basis from one rupture does not transfer")
panel_letter(ax, "a", dx=-0.2)
ax = fig.add_subplot(gs[0, 1])
ax.plot(npar, nerr, color=FOCAL, marker="o", ms=4, lw=1.3)
ax.axvline(1.0, color="#6B6B6B", lw=0.8, ls=":")
ax.text(1.08, 0.004, "weights = samples\nat the sampling limit", fontsize=7, color="#6B6B6B", ha="left", va="center")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3e-3, 1.2); ax.set_xlim(0.2, 20)
ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"])
ax.set_xlabel("Network weights / sampling-limit count"); ax.set_ylabel("Relative error of displacement")
ax.set_title("A neural field needs more weights than samples")
panel_letter(ax, "b", dx=-0.2)
ax = fig.add_subplot(gs[1, :])
from matplotlib.colors import LogNorm
xx = np.arange(200, 641) * 5.0 / 1000; zz = np.arange(81) * 5.0
im = ax.pcolormesh(xx, zz, np.clip(em["p2"], 1e-4, None)[:-1, :-1], norm=LogNorm(1e-4, 1e-1), cmap="viridis", shading="flat", rasterized=True)
cb = fig.colorbar(im, ax=ax, pad=0.01, aspect=12); cb.set_label("Error / field rms")
ax.set_ylim(400, 0); ax.set_xlabel("Distance (km)"); ax.set_ylabel("Depth (m)")
ax.set_title("Keeping every second node: 73 % of the squared error lies within 20 m of the basin floor")
panel_letter(ax, "c", dx=-0.075)
# Shows: Why three data-only baselines stall: (a) line plot, POD modes across, displacement error up, for scenario A itself, C on A's modes and B on A's modes: A falls to 1e-4 by 100 modes, C stays at 0.046, B at 0.52. (b) line plot, SIREN weights over sampling count across, error up: 0.085 at 1.17, 0.007 at 12.4. (c) map of resampling error, brightest along the basin floor.
# Methods:
# 1. (a) POD modes were computed from 501 snapshots of scenario A in the block; the curves give the error of projecting each scenario's snapshots on the leading modes.
# 2. (a) The dotted line marks twice the bandwidth times the duration (5.5 Hz, 10 s).
# 3. (b) SIREN networks of width 24 to 160 were fitted to a 200 m by 200 m sub-block over 4 s; error is on time steps held out of training.
# 4. (b) The sampling-limit count is the number of space-time samples at two per shortest wavelength and period.
# 5. (c) Every second node was kept in both directions and the field rebuilt by windowed-sinc interpolation; the map is the rms error over 501 frames divided by the rms of the field.
fig.savefig("fig3_data_only_baselines.png")
check_figure(fig, "fig3_data_only_baselines.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ── cell 28 · run_6c2t0d0j25x5x33zssd59bsamk · succeeded ────────────────────────────────────────────
import os, json
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
apply_figure_style()
fig = plt.figure(figsize=(7.2, 5.4), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0])
ax = fig.add_subplot(gs[0, 0])
for e, c_, m_ in ((eA, cA, "o"), (eC, cC, "s"), (eB, cB, "^")):
    ax.plot(rk, e, color=c_, marker=m_, ms=4, lw=1.3)
end_of_line_labels(ax, [rk, rk, rk], [eA, eC, eB], ["scenario A itself", "C: same fault,\nnew rupture", "B: another fault"], colors=[cA, cC, cB], fontsize=8, dx=0.04)
ax.axvline(110, color="#6B6B6B", lw=0.8, ls=":")
ax.text(113, 0.2, "2WT = 110", fontsize=7, color="#6B6B6B", ha="left", va="center")
ax.set_yscale("log"); ax.set_ylim(3e-6, 2); ax.set_xlim(0, 310); ax.set_xticks([0, 50, 100, 150, 200])
ax.set_xlabel("Number of POD modes from scenario A"); ax.set_ylabel("Relative error of displacement")
ax.set_title("One rupture's modes do not transfer")
panel_letter(ax, "a", dx=-0.2)
ax = fig.add_subplot(gs[0, 1])
ax.plot(npar, nerr, color=FOCAL, marker="o", ms=4, lw=1.3)
ax.axvline(1.0, color="#6B6B6B", lw=0.8, ls=":")
ax.text(1.08, 0.004, "weights = samples\nat the sampling limit", fontsize=7, color="#6B6B6B", ha="left", va="center")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3e-3, 1.2); ax.set_xlim(0.2, 20)
ax.set_xticks([0.3, 1, 3, 10]); ax.set_xticklabels(["0.3", "1", "3", "10"])
ax.set_xlabel("Network weights / sampling-limit count"); ax.set_ylabel("Relative error of displacement")
ax.set_title("A neural field needs more weights than samples")
panel_letter(ax, "b", dx=-0.2)
ax = fig.add_subplot(gs[1, :])
xx = np.arange(200, 641) * 5.0 / 1000; zz = np.arange(81) * 5.0
im = ax.pcolormesh(xx, zz, np.clip(em["p2"], 1e-4, None)[:-1, :-1], norm=LogNorm(1e-4, 1e-1), cmap="viridis", shading="flat", rasterized=True)
cb = fig.colorbar(im, ax=ax, pad=0.01, aspect=12); cb.set_label("Error / field rms")
ax.set_ylim(400, 0); ax.set_xlabel("Distance (km)"); ax.set_ylabel("Depth (m)")
ax.set_title("Keeping every second node: 73 % of the squared error lies within 20 m of the basin floor")
panel_letter(ax, "c", dx=-0.075)
# Shows: Why three data-only baselines stall: (a) line plot, POD modes across, displacement error up, for scenario A itself, C on A's modes and B on A's modes: A falls to 1e-4 by 100 modes, C stays at 0.046, B at 0.52. (b) line plot, SIREN weights over sampling count across, error up: 0.085 at 1.17, 0.007 at 12.4. (c) map of resampling error, brightest along the basin floor.
# Changed: shorter title on panel a and the line labels moved clear of the last markers.
# Methods:
# 1. (a) POD modes were computed from 501 snapshots of scenario A in the block; the curves give the error of projecting each scenario's snapshots on the leading modes.
# 2. (a) The dotted line marks twice the bandwidth times the duration (5.5 Hz, 10 s).
# 3. (b) SIREN networks of width 24 to 160 were fitted to a 200 m by 200 m sub-block over 4 s; error is on time steps held out of training.
# 4. (b) The sampling-limit count is the number of space-time samples at two per shortest wavelength and period.
# 5. (c) Every second node was kept in both directions and the field rebuilt by windowed-sinc interpolation; the map is the rms error over 501 frames divided by the rms of the field.
fig.savefig("fig3_data_only_baselines.png")
check_figure(fig, "fig3_data_only_baselines.png", final_width_in=7.2, min_pt=7)
plt.close(fig)
# ---- results table for the memo and for the project files
import csv
rows_out = []
for r in RES:
    rows_out.append(dict(method="wall traces + re-solve", variant={"D": "displacement", "C": "DRM, two layers", "Cd": "DRM, layer + difference", "I": "impedance"}[r["variant"]],
                         case=r["name"], scenario=r.get("scenario", "A"), block=r.get("block", "ROI"), step_factor=r["q"], node_factor_sides=r["p"], node_factor_bottom=r["p_h"],
                         stored_values=r["n_values"], stored_bytes=r["bytes"], compression_ratio=round(r["CR"], 1), E_u=r["E_u"], E_v=r["E_v"], E_a=r["E_a"],
                         PGV_max_err=r["PGV_max"], PSA_max_err=r["PSA_max"], decode_seconds=round(r["decode_s"], 1)))
for r in bl["M2"] + bl["M1"]:
    rows_out.append(dict(method=r["method"] + ("" if r.get("tol") is None else " tol %g" % r["tol"]), variant="", case="", scenario="A", block="ROI", step_factor=r["q"], node_factor_sides=r["p"], node_factor_bottom=r["p"],
                         stored_values=r["n_values"], stored_bytes=int(r["bytes"]), compression_ratio=round(r["CR"], 1), E_u=r["E_u"], E_v=r["E_v"], E_a=r["E_a"],
                         PGV_max_err=r["PGV_max"], PSA_max_err=r["PSA_max"], decode_seconds=""))
for r in pr["M3"]["rows"]:
    rows_out.append(dict(method="POD rank %d" % r["rank"], variant="", case="projection error on A's modes: B %.3g, C %.3g" % (r["proj_err_B"], r["proj_err_C"]), scenario="A", block="ROI", step_factor=16, node_factor_sides=1, node_factor_bottom=1,
                         stored_values=r["n_values"], stored_bytes=int(r["bytes"]), compression_ratio=round(r["CR"], 1), E_u=r.get("E_u", r["err_A"]), E_v=r.get("E_v", ""), E_a=r.get("E_a", ""),
                         PGV_max_err=r.get("PGV_max", ""), PSA_max_err=r.get("PSA_max", ""), decode_seconds=""))
with open("mp1_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
print("rows written:", len(rows_out))

# ── cell 29 · run_205vgwqhwn5nj3qhx6bdewwzkf · succeeded ────────────────────────────────────────────
names = ["model", "dt", "nt", "RA", "U_roi", "roi", "blk", "G", "RES", "go", "zfp_codec", "build_data", "run_config", "run_variant", "Cm", "S", "CURVES", "NT_DEC"]
print({n: (n in globals()) for n in names})
if "U_roi" in globals():
    print(U_roi.shape, U_roi.dtype, len(RES))
if "CURVES" in globals():
    print(list(CURVES.keys()))

# ── cell 30 · run_hpvpssesbt8xfn4bkm8nexpj42 · succeeded ────────────────────────────────────────────
import os, sys, time, pickle, json, types
import numpy as np, blosc2, pandas as pd
WD = os.environ.get("CS_WORKDIR") or "."
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm
C = os.path.join(WD, ".cache", "mp1")
t00 = time.time()
m = np.load(os.path.join(C, "model.npz"))
model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
with open(os.path.join(C, "recs_A.pkl"), "rb") as f:
    RA = pickle.load(f)
U_roi = np.load(os.path.join(C, "uA_roi.npy"))
print("loaded model, wall lines and ROI truth for scenario A in %.0f s" % (time.time() - t00), U_roi.shape, flush=True)

def rec_ns(name, R=None):
    R = RA if R is None else R
    spec = R[name]["spec"]
    return types.SimpleNamespace(iz1=spec[0], ix0=spec[1], ix1=spec[2], mz=spec[3], mx=spec[4], L=R[name]["L"], probes=R[name]["probes"], spec=spec)

roi = rec_ns("ROI"); blk = Cm.Block(model, roi.iz1, roi.ix0, roi.ix1)
G = Cm.impedance_lines(model, roi, dt)
NT_DEC = 6402
VKEYS = dict(D=(["Lb", "Rb"], ["Bb"], []), I=(["gL", "gR"], ["gB"], ["cornerL", "cornerR"]))

def zfp_codec(tol_rel):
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
    rng = np.random.default_rng(seed)
    def codec(Sx):
        return Sx + eps * np.sqrt(np.mean(Sx ** 2)) * rng.standard_normal(Sx.shape), Sx.size * 4
    return codec

def f32_codec(Sx):
    return Sx.astype(np.float32).astype(float), Sx.size * 4

def build_data(variant, rec, Gd, q, p, p_h=None, codec=None, nt_out=NT_DEC):
    kv, kh, kp = VKEYS[variant]
    src = Gd if variant == "I" else rec.L
    out, n, stored, nb = Cm.decimate_lines(src, rec.spec, kv, kh, q, p, nt_out, p_h=p_h, keys_point=kp, codec=codec or f32_codec)
    if variant == "I":
        out.update(ellL=Gd["ellL"], ellR=Gd["ellR"], ellB=Gd["ellB"])
    return out, n, nb

def decode(variant, data, Utrue):
    ev = Cm.Evaluator(Utrue, dt, n_max=6400)
    if variant == "D":
        uL, uB, uR = Cm.assemble_D(data, roi.spec); blk.decode_dirichlet(dt, NT_DEC, uL, uB, uR, ev.on_step)
    else:
        gL, gB, gR = Cm.assemble_I(data, roi.spec); blk.decode_impedance(dt, NT_DEC, gL, gB, gR, ev.on_step)
    return ev

# ------------------------------------------------------------------ check 1: does an error measured on the walls alone predict the interior error?
iz1, ix0, ix1, mz, mx = roi.spec
nxb = ix1 - ix0
WALL = (("Lb", slice(0, iz1 + 1)), ("Rb", slice(0, iz1 + 1)), ("Bb", slice(mx, mx + nxb + 1)))

def wall_error(data):
    num = dict(u=0.0, v=0.0, a=0.0); den = dict(u=0.0, v=0.0, a=0.0)
    for k, sl in WALL:
        T = roi.L[k][:6402, sl]; d = data[k][:6402, sl] - T
        num["u"] += float((d[:6401] ** 2).sum()); den["u"] += float((T[:6401] ** 2).sum())
        num["v"] += float(((d[2:] - d[:-2]) ** 2).sum()); den["v"] += float(((T[2:] - T[:-2]) ** 2).sum())
        num["a"] += float(((d[2:] - 2 * d[1:-1] + d[:-2]) ** 2).sum()); den["a"] += float(((T[2:] - 2 * T[1:-1] + T[:-2]) ** 2).sum())
    return {k: float(np.sqrt(num[k] / den[k])) for k in num}

res = pd.read_csv(os.path.join(WD, "mp1_results.csv"))
sub = res[(res.method == "wall traces + re-solve") & (res.variant == "displacement") & (res.scenario == "A") & (res.block == "ROI")]
rows1 = []
for _, r in sub.iterrows():
    case = r["case"]
    q, p, ph = int(r.step_factor), int(r.node_factor_sides), int(r.node_factor_bottom)
    if "noise" in case:
        cod = noise_codec(1e-3)
    elif "ZFP" in case:
        cod = zfp_codec(float(case.split("tol ")[1].split(",")[0]))
    else:
        cod = None
    data, n, nb = build_data("D", roi, None, q, p, ph, cod)
    w = wall_error(data)
    rows1.append(dict(case=case, wall_u=w["u"], wall_v=w["v"], wall_a=w["a"], int_u=float(r.E_u), int_v=float(r.E_v), int_a=float(r.E_a)))
print()
print("check 1: relative error of the reconstructed wall data (measurable during the run) against the interior error after the block re-solve")
print("%-28s | wall: u %8s v %8s a %8s | interior: u %8s v %8s a %8s | interior/wall: u %5s v %5s a %5s" % ("case", "", "", "", "", "", "", "", "", ""))
for x in rows1:
    print("%-28s | %10.2e %10.2e %10.2e | %10.2e %10.2e %10.2e | %6.2f %6.2f %6.2f" % (
        x["case"], x["wall_u"], x["wall_v"], x["wall_a"], x["int_u"], x["int_v"], x["int_a"],
        x["int_u"] / x["wall_u"], x["int_v"] / x["wall_v"], x["int_a"] / x["wall_a"]))
ru = np.array([x["int_u"] / x["wall_u"] for x in rows1]); ra = np.array([x["int_a"] / x["wall_a"] for x in rows1])
print("interior/wall ratio over %d cases: displacement min %.2f median %.2f max %.2f; acceleration min %.2f median %.2f max %.2f" % (
    len(rows1), ru.min(), np.median(ru), ru.max(), ra.min(), np.median(ra), ra.max()))
print("elapsed %.0f s" % (time.time() - t00), flush=True)

# ------------------------------------------------------------------ check 2: does the error grow during the record? (1 s windows)
win = 800
def windows(ev):
    eu = ev.eu[:6400].reshape(-1, win).sum(1); nu = ev.nu[:6400].reshape(-1, win).sum(1)
    return np.sqrt(eu / nu), np.sqrt(eu), np.sqrt(nu)
curves = {}
for tag, variant, q, p, ph, cod in (("D walls 20 m", "D", 32, 4, 4, None), ("I walls 20 m", "I", 32, 4, 4, None),
                                    ("D 40/80 m + 0.1% noise", "D", 32, 8, 16, noise_codec(1e-3)),
                                    ("I 40/80 m + 0.1% noise", "I", 32, 8, 16, noise_codec(1e-3)),
                                    ("D 40/80 m", "D", 32, 8, 16, None)):
    data, n, nb = build_data(variant, roi, G, q, p, ph, cod)
    ev = decode(variant, data, U_roi)
    rel, e_abs, ref = windows(ev)
    curves[tag] = dict(rel=rel.tolist(), err=e_abs.tolist(), ref=ref.tolist(), E_u=float(np.sqrt(ev.eu[:6401].sum() / ev.nu[:6401].sum())))
    print("check 2: %-24s E_u %.2e | relative displacement error in 1 s windows: %s" % (tag, curves[tag]["E_u"], " ".join("%.1e" % v for v in rel)), flush=True)
    print("         %-24s absolute error norm per window (first window = 1): %s" % ("", " ".join("%.2f" % (v / e_abs[1]) for v in e_abs)))
print("         field norm per 1 s window relative to its peak window: %s" % " ".join("%.2f" % (v / ref.max()) for v in ref))
print("elapsed %.0f s" % (time.time() - t00), flush=True)
with open(os.path.join(C, "checks_results.json"), "w") as f:
    json.dump(dict(check1=rows1, check2=curves), f)

# ── cell 31 · run_thjxmc1dkhs38694qzce8se945 · succeeded ────────────────────────────────────────────
import lzma
from scipy.fft import dctn, idctn
if "roi" not in globals() or "build_data" not in globals():
    raise RuntimeError("set-up cell did not finish; run it first")
t00 = time.time()
# ------------------------------------------------------------------ check 3: one clamped-block solve gives a site kernel; any scenario's history at the site is then a convolution
site_col = 220                       # block column 220 = global column 420, x = 2,100 m, free surface, middle of the basin
NTK = 6400
nzb, nxn = blk.nz, blk.nx
mu6b = blk.mu / 6.0
rL = np.zeros((NTK + 1, nzb - 1)); rR = np.zeros((NTK + 1, nzb - 1)); rB = np.zeros((NTK + 1, nxn))
Kub = np.zeros((nzb, nxn))
def k_on_step(n, u):
    S.apply_K(u, mu6b, Kub)
    rL[n] = Kub[:-1, 0]; rR[n] = Kub[:-1, -1]; rB[n] = Kub[-1, :]
def k_force(rhs, n):
    if n == 0:
        rhs[0, site_col] += 1.0
def k_impose(u, n):
    u[:, 0] = 0.0; u[:, -1] = 0.0; u[-1, :] = 0.0
t0 = time.time()
Cm.run_region(blk.mu, blk.rho, blk.h, dt, NTK, add_force=k_force, impose=k_impose, on_step=k_on_step)
t_kernel = time.time() - t0
nfft = int(2 ** np.ceil(np.log2(2 * (NTK + 1))))
FK = [np.fft.rfft(r, nfft, axis=0) for r in (rL, rR, rB)]

def site_from_walls(uL, uB, uR):
    """u at the site for steps 0..NTK from wall displacements (corners belong to the bottom row)."""
    acc = np.zeros(nfft // 2 + 1, complex)
    for F, w in zip(FK, (uL[: NTK + 1, :-1], uR[: NTK + 1, :-1], uB[: NTK + 1])):
        acc += (F * np.fft.rfft(w, nfft, axis=0)).sum(axis=1)
    return -np.fft.irfft(acc, nfft)[: NTK + 1]

def site_metrics(u_rec, u_true):
    e = float(np.sqrt(((u_rec - u_true) ** 2).sum() / (u_true ** 2).sum()))
    v_r = (u_rec[2:] - u_rec[:-2]) / (2 * dt); v_t = (u_true[2:] - u_true[:-2]) / (2 * dt)
    a_r = (u_rec[2:] - 2 * u_rec[1:-1] + u_rec[:-2]) / dt ** 2; a_t = (u_true[2:] - 2 * u_true[1:-1] + u_true[:-2]) / dt ** 2
    return dict(E_u=e, PGV=float(abs(np.abs(v_r).max() / np.abs(v_t).max() - 1)), PGA=float(abs(np.abs(a_r).max() / np.abs(a_t).max() - 1)),
                E_a=float(np.sqrt(((a_r - a_t) ** 2).sum() / (a_t ** 2).sum())))

print("check 3: site kernel for the free-surface node at x = %.0f m: one clamped-block solve, %.1f s; kernel has %d wall values per step" % (
    (roi.ix0 + site_col) * model["h"], t_kernel, 2 * (nzb - 1) + nxn))
rows3 = []
site_hist = {}
for sc in ("A", "B", "C"):
    if sc == "A":
        rs, Ut_site, probes = roi, U_roi[: NTK + 1, 0, site_col].astype(float), roi.probes
    else:
        with open(os.path.join(C, "recs_%s.pkl" % sc), "rb") as f:
            Rs = pickle.load(f)
        rs = rec_ns("ROI", Rs); probes = rs.probes
        Ut_site = np.array(np.load(os.path.join(C, "u%s_roi.npy" % sc), mmap_mode="r")[: NTK + 1, 0, site_col], dtype=float)
    # (a) full-rate wall data: exactness
    uL = rs.L["Lb"][:, : iz1 + 1]; uR = rs.L["Rb"][:, : iz1 + 1]; uB = rs.L["Bb"][:, mx: mx + nxb + 1]
    t0 = time.time(); us = site_from_walls(uL, uB, uR); t_conv = time.time() - t0
    pk = [n for n in sorted(probes) if 0 < n <= NTK]
    exact = max(abs(us[n] - probes[n][0, site_col]) for n in pk) / max(abs(probes[n][0, site_col]) for n in pk)
    # (b) stored traces: walls every 20 m, every 32nd step, ZFP 1e-3
    data, nvals, nb = build_data("D", rs, None, 32, 4, 4, zfp_codec(1e-3))
    dL, dB, dR = Cm.assemble_D(data, roi.spec)
    uc = site_from_walls(dL, dB, dR)
    mt = site_metrics(uc, Ut_site)
    rows3.append(dict(scenario=sc, exact_rel=float(exact), conv_s=t_conv, bytes=int(nb), **mt))
    site_hist[sc] = dict(true=Ut_site[::4].astype(np.float32), rec=uc[::4].astype(np.float32))
    print("  scenario %s: full-rate wall data -> max difference to the global run at the site %.1e of peak (float64 probes); convolution %.2f s" % (sc, exact, t_conv))
    print("              stored traces (%d bytes) -> displacement error %.2e, acceleration error %.2e, PGV error %.2e, PGA error %.2e" % (nb, mt["E_u"], mt["E_a"], mt["PGV"], mt["PGA"]), flush=True)
    if sc != "A":
        del Rs, rs
print("elapsed %.0f s" % (time.time() - t00), flush=True)

# ------------------------------------------------------------------ check 4: head-room above ZFP for a codec matched to the traces (DCT + uniform quantiser + entropy coding)
def dct_codec(step_rel, log):
    def codec(Sx):
        rms = float(np.sqrt(np.mean(Sx ** 2))) or 1.0
        if min(Sx.shape) < 4:
            log.append((Sx.size * 4, Sx.size * 4, Sx.size)); return Sx.astype(np.float32).astype(float), Sx.size * 4
        step = step_rel * rms
        qi = np.rint(dctn(Sx, norm="ortho") / step).astype(np.int64)
        rec = idctn(qi * step, norm="ortho")
        it, ix = np.meshgrid(np.arange(Sx.shape[0]) / Sx.shape[0], np.arange(Sx.shape[1]) / Sx.shape[1], indexing="ij")
        rad = np.sqrt(it ** 2 + ix ** 2).ravel()
        order = np.argsort(rad, kind="stable")
        flat = qi.ravel()[order]
        assert np.abs(flat).max() < 2 ** 31
        b_lzma = len(lzma.compress(flat.astype(np.int32).tobytes(), preset=9 | lzma.PRESET_EXTREME))
        # ideal entropy with an adaptive model per radial band (32 bands)
        band = np.minimum((rad[order] / rad.max() * 32).astype(int), 31)
        bits = 0.0
        for b in range(32):
            x = flat[band == b]
            if x.size:
                _, cnt = np.unique(x, return_counts=True); pr = cnt / x.size
                bits += float(-(cnt * np.log2(pr)).sum())
        log.append((b_lzma, bits / 8, Sx.size))
        return rec, b_lzma
    return codec

rows4 = []
def run4(tag, q, p, ph, cod, log=None):
    data, nvals, nb = build_data("D", roi, None, q, p, ph, cod)
    w = wall_error(data)
    ev = decode("D", data, U_roi)
    s = ev.summary(U_roi[:, 0, :])
    r = dict(tag=tag, q=q, p=p, ph=ph, values=int(nvals), bytes=int(nb), E_u=s["E_u"], E_v=s["E_v"], E_a=s["E_a"], PGV_max=s["PGV_max"], PSA_max=s["PSA_max"],
             wall_u=w["u"], wall_a=w["a"])
    if log is not None:
        r["bytes_lzma"] = int(sum(x[0] for x in log)); r["bytes_ideal"] = float(sum(x[1] for x in log))
    rows4.append(r)
    extra = "" if log is None else " | DCT: LZMA %7d B, ideal entropy %7.0f B" % (r["bytes_lzma"], r["bytes_ideal"])
    print("  %-34s values %7d bytes %7d | E_u %.2e E_a %.2e PGV max %.1e PSA max %.1e | wall u %.1e a %.1e%s" % (
        tag, nvals, nb, s["E_u"], s["E_a"], s["PGV_max"], s["PSA_max"], w["u"], w["a"], extra), flush=True)

print("check 4: coding the stored wall gathers (Dirichlet data, every 32nd step)")
for (p, ph, lab) in ((4, 4, "walls 20 m"), (1, 1, "every wall node (5 m)")):
    run4("%s, float32" % lab, 32, p, ph, None)
    for tol in (1e-2, 1e-3, 1e-4):
        run4("%s, ZFP tol %.0e" % (lab, tol), 32, p, ph, zfp_codec(tol))
    for st in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
        log = []
        run4("%s, DCT step %.0e" % (lab, st), 32, p, ph, dct_codec(st, log), log)
print("elapsed %.0f s" % (time.time() - t00))
with open(os.path.join(C, "checks_results2.json"), "w") as f:
    json.dump(dict(check3=rows3, check4=rows4, kernel_seconds=t_kernel), f)
np.savez(os.path.join(C, "checks_site_histories.npz"), **{"%s_%s" % (k, kk): vv for k, v in site_hist.items() for kk, vv in v.items()})

# ── cell 32 · run_8vr1m9rrj8q829yay5b7e354jf · succeeded ────────────────────────────────────────────
names = ["model","dt","nt","alpha","RA","U_roi","roi","blk","G","NT_DEC","VKEYS","zfp_codec","noise_codec","f32_codec","build_data","decode","wall_error","dct_codec","run4","rows3","rows4","site_from_walls"]
print({n: (n in globals()) for n in names})

# ── cell 33 · run_f05xpad1k3kv4kzvkggvd9s5zv · succeeded ────────────────────────────────────────────
import os, sys, time, pickle, json, types, lzma
import numpy as np, blosc2
from scipy.fft import dctn, idctn
WD = os.environ["CS_WORKDIR"]
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm
C = os.path.join(WD, ".cache", "mp1")
t00 = time.time()
m = np.load(os.path.join(C, "model.npz"))
model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
with open(os.path.join(C, "recs_A.pkl"), "rb") as f:
    RA = pickle.load(f)
U_roi = np.load(os.path.join(C, "uA_roi.npy"))
print("loaded model, wall lines and block truth for scenario A in %.0f s" % (time.time() - t00), U_roi.shape, flush=True)

def rec_ns(name, R=None):
    R = RA if R is None else R
    spec = R[name]["spec"]
    return types.SimpleNamespace(iz1=spec[0], ix0=spec[1], ix1=spec[2], mz=spec[3], mx=spec[4], L=R[name]["L"], probes=R[name]["probes"], spec=spec)

roi = rec_ns("ROI"); blk = Cm.Block(model, roi.iz1, roi.ix0, roi.ix1)
G = Cm.impedance_lines(model, roi, dt)
NT_DEC = 6402
VKEYS = dict(D=(["Lb", "Rb"], ["Bb"], []), I=(["gL", "gR"], ["gB"], ["cornerL", "cornerR"]))

def zfp_codec(tol_rel):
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
    rng = np.random.default_rng(seed)
    def codec(Sx):
        return Sx + eps * np.sqrt(np.mean(Sx ** 2)) * rng.standard_normal(Sx.shape), Sx.size * 4
    return codec

def f32_codec(Sx):
    return Sx.astype(np.float32).astype(float), Sx.size * 4

def build_data(variant, rec, Gd, q, p, p_h=None, codec=None, nt_out=NT_DEC):
    kv, kh, kp = VKEYS[variant]
    src = Gd if variant == "I" else rec.L
    out, n, stored, nb = Cm.decimate_lines(src, rec.spec, kv, kh, q, p, nt_out, p_h=p_h, keys_point=kp, codec=codec or f32_codec)
    if variant == "I":
        out.update(ellL=Gd["ellL"], ellR=Gd["ellR"], ellB=Gd["ellB"])
    return out, n, nb

def decode(variant, data, Utrue):
    ev = Cm.Evaluator(Utrue, dt, n_max=6400)
    if variant == "D":
        uL, uB, uR = Cm.assemble_D(data, roi.spec); blk.decode_dirichlet(dt, NT_DEC, uL, uB, uR, ev.on_step)
    else:
        gL, gB, gR = Cm.assemble_I(data, roi.spec); blk.decode_impedance(dt, NT_DEC, gL, gB, gR, ev.on_step)
    return ev

iz1, ix0, ix1, mz, mx = roi.spec
nxb = ix1 - ix0

def dct_codec(step_rel, log):
    def codec(Sx):
        rms = float(np.sqrt(np.mean(Sx ** 2))) or 1.0
        if min(Sx.shape) < 4:
            log.append((Sx.size * 4, Sx.size * 4, Sx.size)); return Sx.astype(np.float32).astype(float), Sx.size * 4
        step = step_rel * rms
        qi = np.rint(dctn(Sx, norm="ortho") / step).astype(np.int64)
        rec = idctn(qi * step, norm="ortho")
        it, ix = np.meshgrid(np.arange(Sx.shape[0]) / Sx.shape[0], np.arange(Sx.shape[1]) / Sx.shape[1], indexing="ij")
        rad = np.sqrt(it ** 2 + ix ** 2).ravel()
        order = np.argsort(rad, kind="stable")
        flat = qi.ravel()[order]
        assert np.abs(flat).max() < 2 ** 31
        b_lzma = len(lzma.compress(flat.astype(np.int32).tobytes(), preset=9 | lzma.PRESET_EXTREME))
        band = np.minimum((rad[order] / rad.max() * 32).astype(int), 31)
        bits = 0.0
        for b in range(32):
            x = flat[band == b]
            if x.size:
                _, cnt = np.unique(x, return_counts=True); pr = cnt / x.size
                bits += float(-(cnt * np.log2(pr)).sum())
        log.append((b_lzma, bits / 8, Sx.size))
        return rec, b_lzma
    return codec

# relative error of the reconstructed wall data against the full-rate wall data (what the solver can check in situ)
WALLS = dict(D=(("Lb", slice(0, iz1 + 1)), ("Rb", slice(0, iz1 + 1)), ("Bb", slice(mx, mx + nxb + 1))),
             I=(("gL", slice(0, iz1)), ("gR", slice(0, iz1)), ("gB", slice(mx + 1, mx + nxb))))
def wall_error(variant, data):
    src = roi.L if variant == "D" else G
    num = dict(w=0.0, wtt=0.0); den = dict(w=0.0, wtt=0.0)
    for k, sl in WALLS[variant]:
        T = src[k][:6402, sl]; d = data[k][:6402, sl] - T
        num["w"] += float((d[:6401] ** 2).sum()); den["w"] += float((T[:6401] ** 2).sum())
        num["wtt"] += float(((d[2:] - 2 * d[1:-1] + d[:-2]) ** 2).sum()); den["wtt"] += float(((T[2:] - 2 * T[1:-1] + T[:-2]) ** 2).sum())
    return {k: float(np.sqrt(num[k] / den[k])) for k in num}

# ------------------------------------------------------------------ check 5: impedance wall data with the same coders (does a radiating decode remove the amplification seen with Dirichlet data?)
rows5 = []
def run5(tag, variant, q, p, ph, cod, log=None):
    data, nvals, nb = build_data(variant, roi, G, q, p, ph, cod)
    w = wall_error(variant, data)
    ev = decode(variant, data, U_roi)
    s = ev.summary(U_roi[:, 0, :])
    r = dict(tag=tag, variant=variant, q=q, p=p, ph=ph, values=int(nvals), bytes=int(nb), E_u=s["E_u"], E_v=s["E_v"], E_a=s["E_a"],
             PGV_max=s["PGV_max"], PSA_max=s["PSA_max"], wall=w["w"], wall_tt=w["wtt"])
    extra = ""
    if log is not None:
        lz = int(sum(x[0] for x in log)); ideal = float(sum(x[1] for x in log))
        r["bytes_lzma"] = int(nb); r["bytes_ideal"] = float(nb - lz + ideal)
        extra = " | ideal entropy %7.0f B" % r["bytes_ideal"]
    rows5.append(r)
    print("  %-36s values %7d bytes %7d | E_u %.2e E_v %.2e E_a %.2e PGV max %.1e PSA max %.1e | wall %.1e wall_tt %.1e%s" % (
        tag, nvals, nb, s["E_u"], s["E_v"], s["E_a"], s["PGV_max"], s["PSA_max"], w["w"], w["wtt"], extra), flush=True)

print("check 5: coding impedance wall data (every 32nd step); errors over the block after the re-solve")
for (p, ph, lab) in ((1, 1, "every wall node"), (4, 4, "walls 20 m")):
    run5("I, %s, float32" % lab, "I", 32, p, ph, None)
    for tol in (1e-2, 1e-3, 1e-4):
        run5("I, %s, ZFP tol %.0e" % (lab, tol), "I", 32, p, ph, zfp_codec(tol))
    for st in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
        log = []
        run5("I, %s, DCT step %.0e" % (lab, st), "I", 32, p, ph, dct_codec(st, log), log)
print("elapsed %.0f s" % (time.time() - t00))
with open(os.path.join(C, "checks_results3.json"), "w") as f:
    json.dump(dict(check5=rows5), f)

# ── cell 34 · run_fer7s58v5ad6m488p8qcdve6na · succeeded ────────────────────────────────────────────
from scipy.ndimage import gaussian_filter1d
if "roi" not in globals() or "dct_codec" not in globals():
    raise RuntimeError("set-up cell did not finish; run it first")
t00 = time.time()
# ------------------------------------------------------------------ check 6: why do impedance data tolerate sparse walls less, and does a smooth form of the same data fix it?
# Idea: g = M u_tt + C u_t + K_blk u is multiplied by element stiffness and impedance, which are rough along the wall
# (5 % von Karman heterogeneity), so g is rough even where u and its normal strain are smooth. Two changes, both known
# to the decoder: (i) dashpot coefficient mu/c0 with c0 a smoothed wall velocity, (ii) store g / mu_node and multiply
# back by mu_node (from the archived material model) before the re-solve.
h = model["h"]; vs = model["vs"]; mu = model["mu"]
SIG = 12                                              # smoothing length of c0 along the wall: 12 elements = 60 m
vs2 = vs.copy()
vs2[:, ix0] = vs[:, ix0] ** 2 / gaussian_filter1d(vs[:, ix0], SIG, mode="nearest")
vs2[:, ix1 - 1] = vs[:, ix1 - 1] ** 2 / gaussian_filter1d(vs[:, ix1 - 1], SIG, mode="nearest")
vs2[iz1 - 1, :] = vs[iz1 - 1, :] ** 2 / gaussian_filter1d(vs[iz1 - 1, :], SIG, mode="nearest")
model2 = dict(model); model2["vs"] = vs2                # "vs" is read only for the dashpots (rho*vs); mu and rho are unchanged
blk2 = Cm.Block(model2, roi.iz1, roi.ix0, roi.ix1)
G2 = Cm.impedance_lines(model2, roi, dt)

def mu_node_line(mu_el):
    n = len(mu_el) + 1
    a = np.zeros(n); a[:-1] += mu_el * h / 2; a[1:] += mu_el * h / 2
    ell = np.full(n, h); ell[0] = h / 2; ell[-1] = h / 2
    return a / ell
nrL = roi.L["Lb"].shape[1]
SC = dict(gL=mu_node_line(mu[: nrL - 1, ix0]), gR=mu_node_line(mu[: nrL - 1, ix1 - 1]), gB=mu_node_line(mu[iz1 - 1, ix0 - mx: ix1 + mx]))
assert SC["gB"].shape[0] == roi.L["Bb"].shape[1]
ONE = dict(gL=1.0, gR=1.0, gB=1.0)
print("dashpot mismatch vs2/vs on the three strips: min %.3f max %.3f" % (
    min((vs2[:iz1, ix0] / vs[:iz1, ix0]).min(), (vs2[:iz1, ix1 - 1] / vs[:iz1, ix1 - 1]).min(), (vs2[iz1 - 1, ix0:ix1] / vs[iz1 - 1, ix0:ix1]).min()),
    max((vs2[:iz1, ix0] / vs[:iz1, ix0]).max(), (vs2[:iz1, ix1 - 1] / vs[:iz1, ix1 - 1]).max(), (vs2[iz1 - 1, ix0:ix1] / vs[iz1 - 1, ix0:ix1]).max())))

rows6 = []
win = 800
def run6(tag, block, Gsrc, sc, q, p, ph, cod=None, log=None):
    src = dict(gL=Gsrc["gL"] / sc["gL"], gR=Gsrc["gR"] / sc["gR"], gB=Gsrc["gB"] / sc["gB"], cornerL=Gsrc["cornerL"], cornerR=Gsrc["cornerR"])
    out, nvals, stored, nb = Cm.decimate_lines(src, roi.spec, ["gL", "gR"], ["gB"], q, p, NT_DEC, p_h=ph, keys_point=["cornerL", "cornerR"], codec=cod or f32_codec)
    for k in ("gL", "gR", "gB"):
        out[k] = out[k] * sc[k]
    out.update(ellL=Gsrc["ellL"], ellR=Gsrc["ellR"], ellB=Gsrc["ellB"])
    num = den = 0.0
    for k, sl in WALLS["I"]:
        T = Gsrc[k][:6401, sl]; d = out[k][:6401, sl] - T
        num += float((d ** 2).sum()); den += float((T ** 2).sum())
    wall = float(np.sqrt(num / den))
    ev = Cm.Evaluator(U_roi, dt, n_max=6400)
    gL, gB, gR = Cm.assemble_I(out, roi.spec)
    block.decode_impedance(dt, NT_DEC, gL, gB, gR, ev.on_step)
    s = ev.summary(U_roi[:, 0, :])
    relw = np.sqrt(ev.eu[:6400].reshape(-1, win).sum(1) / ev.nu[:6400].reshape(-1, win).sum(1))
    r = dict(tag=tag, q=q, p=p, ph=ph, values=int(nvals), bytes=int(nb), E_u=s["E_u"], E_v=s["E_v"], E_a=s["E_a"], PGV_max=s["PGV_max"], PSA_max=s["PSA_max"],
             wall_g=wall, rel_windows=relw.tolist())
    extra = ""
    if log is not None:
        lz = int(sum(x[0] for x in log)); ideal = float(sum(x[1] for x in log))
        r["bytes_ideal"] = float(nb - lz + ideal); extra = " | ideal %6.0f B" % r["bytes_ideal"]
    rows6.append(r)
    print("  %-44s values %6d bytes %6d | E_u %.2e E_v %.2e E_a %.2e PGV %.1e PSA %.1e | wall g %.1e | windows 3..8: %s%s" % (
        tag, nvals, nb, s["E_u"], s["E_v"], s["E_a"], s["PGV_max"], s["PSA_max"], wall, " ".join("%.1e" % v for v in relw[2:]), extra), flush=True)

print("check 6: impedance data, every 32nd step; walls thinned to 20 m unless stated")
run6("standard dashpot, g stored", blk, G, ONE, 32, 4, 4)
run6("standard dashpot, g/mu stored", blk, G, SC, 32, 4, 4)
run6("smooth-ratio dashpot, g stored", blk2, G2, ONE, 32, 4, 4)
run6("smooth-ratio dashpot, g/mu stored", blk2, G2, SC, 32, 4, 4)
run6("smooth form, every wall node", blk2, G2, SC, 32, 1, 1)
run6("smooth form, walls 40/80 m", blk2, G2, SC, 32, 8, 16)
run6("smooth form, walls 80/80 m", blk2, G2, SC, 32, 16, 16)
run6("smooth form, walls 40/80 m, 0.1% noise", blk2, G2, SC, 32, 8, 16, noise_codec(1e-3))
run6("smooth form, walls 20 m, ZFP 1e-3", blk2, G2, SC, 32, 4, 4, zfp_codec(1e-3))
run6("smooth form, walls 20 m, ZFP 1e-2", blk2, G2, SC, 32, 4, 4, zfp_codec(1e-2))
for st in (1e-2, 3e-3):
    log = []; run6("smooth form, walls 20 m, DCT %.0e" % st, blk2, G2, SC, 32, 4, 4, dct_codec(st, log), log)
for st in (3e-2, 1e-2, 3e-3):
    log = []; run6("smooth form, every wall node, DCT %.0e" % st, blk2, G2, SC, 32, 1, 1, dct_codec(st, log), log)
log = []; run6("smooth form, walls 40/80 m, ZFP 1e-3", blk2, G2, SC, 32, 8, 16, zfp_codec(1e-3))
print("elapsed %.0f s" % (time.time() - t00))
with open(os.path.join(C, "checks_results4.json"), "w") as f:
    json.dump(dict(check6=rows6, sigma_elements=SIG), f)

# ── cell 35 · run_qqsa46jt2v7zrz1k1vr8qexc2y · succeeded ────────────────────────────────────────────
import pandas as pd, json, os
C = os.path.join(os.environ["CS_WORKDIR"], ".cache", "mp1")
RAW = 35721 * 8001 * 3 * 4          # u, v, a in float32 at every block node and step
frames = []
r1 = json.load(open(os.path.join(C, "checks_results.json")))
d = pd.DataFrame(r1["check1"]).rename(columns=dict(wall_u="wall_err_u", wall_v="wall_err_v", wall_a="wall_err_a", int_u="E_u", int_v="E_v", int_a="E_a"))
d.insert(0, "check", "1 wall error vs interior error, displacement data"); frames.append(d)
rows = []
for tag, v in r1["check2"].items():
    row = dict(check="2 relative displacement error in 1 s windows", case=tag, E_u=v["E_u"])
    row.update({"rel_err_window_%d" % (i + 1): x for i, x in enumerate(v["rel"])})
    rows.append(row)
frames.append(pd.DataFrame(rows))
r2 = json.load(open(os.path.join(C, "checks_results2.json")))
d = pd.DataFrame(r2["check3"]).rename(columns=dict(scenario="case", exact_rel="site_max_diff_full_rate_wall_data", conv_s="convolution_seconds", bytes="stored_bytes", PGV="site_PGV_err", PGA="site_PGA_err"))
d["case"] = "scenario " + d["case"] + ", walls 20 m, every 32nd step, ZFP 1e-3"; d["kernel_seconds"] = r2["kernel_seconds"]
d.insert(0, "check", "3 site history from wall traces by a reciprocity kernel"); frames.append(d)
ren = dict(tag="case", q="step_factor", p="node_factor_sides", ph="node_factor_bottom", values="stored_values", bytes="stored_bytes", PGV_max="PGV_max_err", PSA_max="PSA_max_err",
           bytes_ideal="bytes_at_entropy_limit", wall_u="wall_err_u", wall_a="wall_err_a", wall="wall_err_g", wall_tt="wall_err_g_tt", wall_g="wall_err_g")
d = pd.DataFrame(r2["check4"]).rename(columns=ren).drop(columns=["bytes_lzma"], errors="ignore")
d.insert(0, "check", "4 coders on displacement wall data"); frames.append(d)
r3 = json.load(open(os.path.join(C, "checks_results3.json")))
d = pd.DataFrame(r3["check5"]).rename(columns=ren).drop(columns=["bytes_lzma", "variant"], errors="ignore")
d.insert(0, "check", "5 coders on impedance wall data"); frames.append(d)
r4 = json.load(open(os.path.join(C, "checks_results4.json")))
rows = []
for x in r4["check6"]:
    x = dict(x); w = x.pop("rel_windows")
    x.update({"rel_err_window_%d" % (i + 1): v for i, v in enumerate(w)}); rows.append(x)
d = pd.DataFrame(rows).rename(columns=ren)
d.insert(0, "check", "6 smooth form of impedance wall data"); frames.append(d)
allc = pd.concat(frames, ignore_index=True)
allc["compression_ratio"] = (RAW / allc["stored_bytes"]).round(1)
front = ["check", "case", "step_factor", "node_factor_sides", "node_factor_bottom", "stored_values", "stored_bytes", "bytes_at_entropy_limit", "compression_ratio",
         "E_u", "E_v", "E_a", "PGV_max_err", "PSA_max_err"]
allc = allc[front + [c for c in allc.columns if c not in front]]
allc.to_csv("mp1_checks.csv", index=False)
print(allc.shape, "rows per check:"); print(allc.groupby("check").size().to_string())
print(allc[["check", "case", "stored_bytes", "compression_ratio", "E_u", "E_a"]].iloc[[20, 30, 45, 55, 70]].to_string())
print(os.path.abspath("mp1_checks.csv"))

