#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-20 17:19 UTC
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

# ── cell 36 · run_n13rtdk6btzfm73stqjebq7xpa · succeeded ────────────────────────────────────────────
import os, sys, time, importlib, json
import numpy as np
WD = os.environ["CS_WORKDIR"]
sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
import mp1_solver as S, mp1_compress as Cm, mp1_tiles as T
importlib.reload(T)
C1 = os.path.join(WD, ".cache", "mp1")
CT = os.path.join(WD, ".cache", "mp1t"); os.makedirs(CT, exist_ok=True)
m = np.load(os.path.join(C1, "model.npz"))
model = dict(nx=int(m["nx"]), nz=int(m["nz"]), h=float(m["h"]), vs=m["vs"], rho=m["rho"], mu=m["mu"])
dt, nt, alpha = float(m["dt"]), int(m["nt"]), m["alpha"]
nz, nx, h = model["nz"], model["nx"], model["h"]
srcA = [(int(j), int(i), stf) for j, i, stf in zip(m["src_j"], m["src_i"], m["src_stf"])]
srcB = S.rupture_sources(model, dt, nt, n_sub=14, x_top=3300.0, z_top=600.0, dip_deg=120.0, spacing=30.0, v_rup=1800.0, seed=7)
srcC = S.rupture_sources(model, dt, nt, n_sub=14, x_top=700.0, z_top=700.0, dip_deg=60.0, spacing=30.0, v_rup=2400.0, seed=11)
smooth = S.build_model(nx, nz, h, seed=0, het_std=0.0)
print("rough model: Vs %.0f-%.0f m/s; smooth twin: Vs %.0f-%.0f m/s; max |Vs_rough/Vs_smooth - 1| = %.3f" % (
    model["vs"].min(), model["vs"].max(), smooth["vs"].min(), smooth["vs"].max(), np.abs(model["vs"] / smooth["vs"] - 1).max()))
# region to be tiled and candidate wall lines (100 m lattice)
IZ1, IX0, IX1 = 240, 80, 720                      # z 0..1200 m, x 400..3600 m
VCOLS = [IX0 + 20 * k for k in range(33)]         # x = 400, 500, ..., 3600 m
HROWS = [20 * k for k in range(1, 13)]            # z = 100, 200, ..., 1200 m
lay = T.Layout(nz, nx, IZ1, IX0, IX1, VCOLS, HROWS)
print("region %d x %d nodes; candidate lines: %d vertical, %d horizontal; line nodes %d" % (IZ1 + 1, IX1 - IX0 + 1, lay.nv, lay.nh, lay.n_nodes))
print("sources A rows %d-%d cols %d-%d | B rows %d-%d cols %d-%d | C rows %d-%d cols %d-%d" % (
    min(s[0] for s in srcA), max(s[0] for s in srcA), min(s[1] for s in srcA), max(s[1] for s in srcA),
    min(s[0] for s in srcB), max(s[0] for s in srcB), min(s[1] for s in srcB), max(s[1] for s in srcB),
    min(s[0] for s in srcC), max(s[0] for s in srcC), min(s[1] for s in srcC), max(s[1] for s in srcC)))
names = ["A", "B", "C", "As"]                      # As = scenario A in the smooth twin
MU = np.stack([model["mu"]] * 3 + [smooth["mu"]]); RHO = np.stack([model["rho"]] * 3 + [smooth["rho"]])
rec = T.LineRecorder2(4, nt, VCOLS, HROWS, nz, nx)
chk = {}
Uold = np.load(os.path.join(C1, "u_full.npy"), mmap_mode="r")
def on_step(n, u):
    rec.on_step(n, u)
    if n in (1000, 3000, 5000, 8000):
        chk[n] = float(np.abs(u[0] - Uold[n]).max() / np.abs(Uold[n]).max())
t0 = time.time()
T.run_batch(MU, RHO, h, dt, nt, alpha, [srcA, srcB, srcC, srcA], on_step=on_step)
el = time.time() - t0
print("batch of 4 global runs: %.0f s (%.2f ms per step and problem)" % (el, el / nt / 4 * 1e3))
print("scenario A against the float32 field stored yesterday, max relative difference at steps:", chk)
for c, nm in enumerate(names):
    np.save(os.path.join(CT, "V_%s.npy" % nm), rec.V[c]); np.save(os.path.join(CT, "H_%s.npy" % nm), rec.H[c])
    print("scenario %s: line records saved; max |u| on vertical lines %.3e, on horizontal lines %.3e" % (nm, np.abs(rec.V[c]).max(), np.abs(rec.H[c]).max()))
np.savez(os.path.join(CT, "smooth_model.npz"), vs=smooth["vs"], rho=smooth["rho"], mu=smooth["mu"])
print("done in %.0f s" % (time.time() - t0))

# ── cell 37 · run_8varnph5vp1a7p2z6gzz9mk949 · succeeded ────────────────────────────────────────────
import numpy as np, time, json
NT_DEC = 6402
t0 = time.time()
idx = {nm: c for c, nm in enumerate(names)}
G = {}
for a, col in enumerate(VCOLS):
    G[("v", a)] = "vertical, through basin (x 1200-3000 m)" if 1200 <= col * h <= 3000 else "vertical, in rock"
for b, row in enumerate(HROWS):
    G[("h", b)] = "horizontal, z 100-300 m (cross basin)" if row * h <= 300 else "horizontal, z 400-1200 m (rock)"
GN = ["vertical, through basin (x 1200-3000 m)", "vertical, in rock", "horizontal, z 100-300 m (cross basin)", "horizontal, z 400-1200 m (rock)"]

def agg(er):
    out = {g: dict(eu=0.0, nu=0.0, ea=0.0, na=0.0) for g in GN}
    tot = dict(eu=0.0, nu=0.0, ea=0.0, na=0.0)
    for k, e in er.items():
        for kk in tot:
            out[G[k]][kk] += e[kk]; tot[kk] += e[kk]
    out["all lines"] = tot
    return {g: (float(np.sqrt(v["eu"] / v["nu"])), float(np.sqrt(v["ea"] / v["na"]))) for g, v in out.items()}

S1 = []
print("wall-only error of thinned and sinc-interpolated line records (no coder), scenario A; relative error of u | of acceleration")
for nm, lab in (("A", "rough medium"), ("As", "smooth medium")):
    V, H = rec.V[idx[nm]], rec.H[idx[nm]]
    Tr = T.wall_truth(lay, V, H, NT_DEC)
    for (p, q) in ((1, 32), (2, 32), (4, 32), (8, 32)):
        wd = T.build_wall_data(lay, V, H, q, p, p, NT_DEC)
        r = agg(T.wall_error_lines(lay, wd, Tr))
        S1.append(dict(medium=lab, p=p, q=q, **{g: r[g] for g in r}))
        print("%-13s node spacing %2d m, every %d-th step: " % (lab, p * 5, q) + " ; ".join("%s %.1e|%.1e" % (g.split(" (")[0], r[g][0], r[g][1]) for g in GN + ["all lines"]), flush=True)
    del Tr
print("elapsed %.0f s" % (time.time() - t0), flush=True)

# ---- where along a basin line does the thinning error sit? (x = 2000 m, node spacing 20 m, full time rate)
a0 = VCOLS.index(400)
for nm, lab in (("A", "rough"), ("As", "smooth")):
    L = rec.V[idx[nm]][:6401:4, a0, :]                     # [n, j], whole depth
    for p in (2, 4):
        j = np.arange(0, L.shape[1], p)
        Wx = Cm.interp_matrix(np.arange(L.shape[1]), len(j), p, Cm.HALF_X, Cm.BETA_X, mirror0=True)
        R = L[:, j] @ Wx.T
        e = np.sqrt(((R - L) ** 2).mean(0)); s = np.sqrt((L ** 2).mean(0))
        rowsel = [0, 2, 6, 10, 20, 30, 40, 50, 60, 66, 68, 69, 70, 71, 72, 74, 80, 100, 160, 240]
        print("x=2000 m, %s medium, spacing %2d m: error rms / local signal rms at z(m): " % (lab, p * 5) + " ".join("%d:%.0e" % (r * 5, e[r] / s[r]) for r in rowsel))
    # spatial spectrum inside the sediments (z 0-320 m), even mirror at the free surface
    seg = L[200:, :65]
    A = np.concatenate([seg[:, :0:-1], seg], axis=1) * np.hanning(129)[None, :]
    P = (np.abs(np.fft.rfft(A, axis=1)) ** 2).sum(0)
    k = np.fft.rfftfreq(129, 5.0)
    print("x=2000 m, %s medium, sediment part of the line: share of displacement energy at wavelengths below 40 m: %.1e, below 20 m: %.1e, below 13 m: %.1e (amplitude ratios %.1e, %.1e, %.1e)" % (
        lab, P[k > 1 / 40].sum() / P.sum(), P[k > 1 / 20].sum() / P.sum(), P[k > 1 / 13.3].sum() / P.sum(),
        np.sqrt(P[k > 1 / 40].sum() / P.sum()), np.sqrt(P[k > 1 / 20].sum() / P.sum()), np.sqrt(P[k > 1 / 13.3].sum() / P.sum())))

# ---- learned linear interpolator along a line: weights fitted by ridge regression on dense records
def fit_interp(Ls, jc, nb=6, noise=3e-4):
    """Ls: list of dense records [n, j]; jc: stored (coarse) node indices. Returns (nbr[j, 2nb], W[j, 2nb])."""
    nj = Ls[0].shape[1]
    X = np.concatenate([L[:, jc] for L in Ls]); Y = np.concatenate(Ls)
    nbr = np.zeros((nj, 2 * nb), int); W = np.zeros((nj, 2 * nb))
    for j in range(nj):
        o = np.argsort(np.abs(jc - j), kind="stable")[: 2 * nb]; o.sort()
        Xj = X[:, o]
        Gm = Xj.T @ Xj
        lam = noise ** 2 * np.trace(Gm) / (2 * nb)
        W[j] = np.linalg.solve(Gm + lam * np.eye(2 * nb), Xj.T @ Y[:, j]); nbr[j] = o
    return nbr, W

def apply_interp(L, jc, nbr, W):
    Xc = L[:, jc]
    return np.einsum("njk,jk->nj", Xc[:, nbr], W)

def line_list():
    out = []
    for a in range(lay.nv):
        out.append((("v", a), lambda c, a=a: rec.V[c][:, a, :], True))
    for b in range(lay.nh):
        out.append((("h", b), lambda c, b=b: rec.H[c][:, b, :], False))
    return out

def interp_test(p, train, test, nb=6, noise=3e-4, st_train=8):
    """Relative wall error (u, acceleration) by line group for sinc and for the fitted interpolator, on scenario `test`."""
    acc = {m: {g: dict(eu=0.0, nu=0.0, ea=0.0, na=0.0) for g in GN + ["all lines"]} for m in ("sinc", "fitted")}
    gain = []
    for key, get, mirror in line_list():
        kind = key[0]
        Lt = get(idx[test])[:6402]
        nj = Lt.shape[1]
        if kind == "v":
            lo, hi, sl = 0, lay.iz1 + 1 + Cm.HALF_X * p, slice(0, lay.len_v)
        else:
            lo, hi, sl = lay.ix0 - 1 - Cm.HALF_X * p, lay.ix1 + 1 + Cm.HALF_X * p, slice(lay.ix0, lay.ix1 + 1)
        jall = np.arange(0, nj, p)
        jc = jall[(jall >= lo) & (jall <= hi)]
        # sinc: zero outside the kept range, mirror at the free surface for vertical lines
        Wx = Cm.interp_matrix(np.arange(nj), len(jall), p, Cm.HALF_X, Cm.BETA_X, mirror0=mirror)
        Sf = np.zeros((Lt.shape[0], len(jall))); Sf[:, (jall >= lo) & (jall <= hi)] = Lt[:, jc]
        Rs = (Sf @ Wx.T)[:, sl]
        nbr, W = fit_interp([get(idx[t])[:6401:st_train] for t in train], jc, nb, noise)
        Rf = apply_interp(Lt, jc, nbr, W)[:, sl]
        gain.append(float(np.sqrt((W ** 2).sum(1)).max()))
        Tt = Lt[:, sl]
        for m, R in (("sinc", Rs), ("fitted", Rf)):
            d = R - Tt
            e = dict(eu=float((d[1:-1] ** 2).sum()), nu=float((Tt[1:-1] ** 2).sum()),
                     ea=float(((d[2:] - 2 * d[1:-1] + d[:-2]) ** 2).sum()), na=float(((Tt[2:] - 2 * Tt[1:-1] + Tt[:-2]) ** 2).sum()))
            for g in (G[key], "all lines"):
                for kk in e: acc[m][g][kk] += e[kk]
    res = {m: {g: (float(np.sqrt(v["eu"] / v["nu"])), float(np.sqrt(v["ea"] / v["na"]))) for g, v in acc[m].items()} for m in acc}
    return res, max(gain)

S1b = []
print()
print("spatial interpolation only (full time rate): relative wall error of u | acceleration, by line group")
for (p, train, test) in ((2, ["A"], "C"), (4, ["A"], "C"), (4, ["A", "B"], "C"), (4, ["C"], "C"), (8, ["A", "B"], "C"), (4, ["A"], "B"), (4, ["As"], "As")):
    res, gmax = interp_test(p, train, test)
    S1b.append(dict(p=p, train=train, test=test, res=res, max_weight_norm=gmax))
    for m in ("sinc", "fitted"):
        print("spacing %2d m, fitted on %-4s tested on %-2s, %-6s: " % (p * 5, "+".join(train), test, m) + " ; ".join("%s %.1e|%.1e" % (g.split(" (")[0], res[m][g][0], res[m][g][1]) for g in GN + ["all lines"]) + ("   (largest weight norm %.1f)" % gmax if m == "fitted" else ""), flush=True)
with open(os.path.join(CT, "stage1.json"), "w") as f:
    json.dump(dict(S1=S1, S1b=S1b), f)
print("elapsed %.0f s" % (time.time() - t0))

# ── cell 38 · run_5m0jqezyz7nexq7zvjq2cg6q4m · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import os, sys, gc, time, importlib, json
    import numpy as np
    WD = os.environ["CS_WORKDIR"]
    sys.path.insert(0, os.path.join(WD, "project", "wavecomp"))
    for nm in ("rec", "MU", "RHO", "S1", "S1b"):
        globals().pop(nm, None)
    gc.collect()
    import mp1_solver as S, mp1_compress as Cm, mp1_tiles as T, mp1_tile_sweep as SW
    importlib.reload(T); importlib.reload(SW)

    sm = np.load(os.path.join(SW.CT, "smooth_model.npz"))
    print("smooth model keys:", list(sm.keys()))
    t0 = time.time()
    ctx = SW.load_ctx("A")
    m = np.load(os.path.join(SW.C1, "model.npz"))
    print("source check against the saved scenario A sources:",
          [int(s[0]) for s in ctx["sources"]][:4], list(m["src_j"][:4]), [int(s[1]) for s in ctx["sources"]][:4], list(m["src_i"][:4]),
          "stf equal:", bool(np.allclose(np.array([s[2] for s in ctx["sources"]]), m["src_stf"])))
    spec = [("full", "exact", ["200x200"]), ("full", "full_fit4", ["200x200"]), ("full", "fit4", ["200x200"]),
            ("full", "zfp_fit4", ["200x200"]), ("full", "time", ["200x200"]), ("s200", "fit4", ["400x200"]),
            ("full", "sinc4", ["3200x1200"])]
    cases, walls = SW.make_cases(ctx, spec)
except Exception:
    __import__("builtins").print("cell 38 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 39 · run_10a1h7asn5md7zvn55w4f24258 · succeeded ────────────────────────────────────────────
importlib.reload(T); importlib.reload(SW)
t0 = time.time()
ctx = SW.load_ctx("A")
spec = [("full", "exact", ["200x200"]), ("full", "full_fit4", ["200x200"]), ("full", "fit4", ["200x200"]),
        ("full", "zfp_fit4", ["200x200"]), ("full", "time", ["200x200"]), ("s200", "fit4", ["400x200"]),
        ("full", "sinc4", ["3200x1200"])]
cases, walls = SW.make_cases(ctx, spec)
print(f"{len(cases)} cases, set-up {time.time()-t0:.0f} s")
W = walls["full"]
f4 = W.fit(4)
ns = sum(len(v[0]) for v in f4.values()); nn = sum(v[1].shape[0] for v in f4.values())
print("fitted layout, spacing 4: stored nodes", ns, "of", nn, "; uniform count would be",
      sum(len(np.arange(0, v[1].shape[0], 4)) + (0 if (v[1].shape[0]-1) % 4 == 0 else 1) for v in f4.values()),
      "; largest weight norm", max(float(np.sqrt((v[1]**2).sum(1)).max()) for v in f4.values()))
extra = {k: [int(i) for i in v[0] if i % 4 != 0 and i != v[1].shape[0]-1] for k, v in f4.items()}
print("extra stored nodes by line:", {str(k): v for k, v in extra.items() if v})
res_all = np.concatenate([v[2] for v in f4.values()])
print("in-sample relative residual of the fitted nodes: median %.1e, 95th pct %.1e, max %.1e" % (np.median(res_all[res_all>0]), np.percentile(res_all[res_all>0], 95), res_all.max()))
t0 = time.time()
ev = SW.run_cases(ctx, cases, n_max=800, win=200)
print(f"run {time.time()-t0:.0f} s for {len(cases)+1} problems x 802 steps -> {(time.time()-t0)/802/(len(cases)+1)*1e3:.2f} ms per step and problem")
res, arrays = SW.summarize(ev, cases, ctx)
for d in res:
    ei = np.sqrt(sum(d["eu_int_w"]) / sum(d["nu_int_w"])); ew = np.sqrt(sum(d["eu_wall_w"]) / sum(d["nu_wall_w"]))
    print(f"  {d['name']:26s} direct={d['direct']!s:5s} interior {ei:.3e} walls {ew:.3e} surface {d['surface']}")
s = ev.surf
lhs = s[2] - s[0]; rhs = s[3] + s[4] + s[5]
print("superposition at the surface: max |full error - sum of components| / max |full error| =",
      float(np.abs(lhs - rhs).max() / np.abs(lhs).max()))
print("exact walls: max |restored - reference| / max |reference| at the surface =", float(np.abs(s[1]-s[0]).max()/np.abs(s[0]).max()))
print("arrays:", len(arrays), "; total MB", sum(a.nbytes for a in arrays.values())/1e6)

# ── cell 40 · run_ectyjqwmv3nq9r6wegshpnmc4m · succeeded ────────────────────────────────────────────
for nm in ("ev", "cases", "walls", "W", "arrays", "res", "s", "lhs", "rhs", "f4", "ctx"):
    globals().pop(nm, None)
gc.collect()
import resource
print("shared kernel peak memory so far (MB):", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
print(os.popen("free -m | head -2").read())

# ── cell 41 · run_v3cbkazwz2d6nmxpj9qadch292 · succeeded ────────────────────────────────────────────
big = []
for nm, v in list(globals().items()):
    try:
        nb = v.nbytes if isinstance(v, np.ndarray) else (sum(a.nbytes for a in v.values() if isinstance(a, np.ndarray)) if isinstance(v, dict) else
              (sum(a.nbytes for a in v if isinstance(a, np.ndarray)) if isinstance(v, (list, tuple)) else 0))
    except Exception:
        nb = 0
    if nb > 30e6:
        big.append((nm, nb / 1e6))
print(sorted(big, key=lambda t: -t[1]))
for nm, _ in big:
    globals().pop(nm, None)
for nm in ("GN", "G", "smooth", "model", "interp_test", "line_list", "T0", "Tt", "TA", "TC", "rec2", "wd", "wdA", "sm", "m"):
    globals().pop(nm, None)
gc.collect()
print(os.popen("free -m | head -2").read())

# ── cell 42 · run_jjpgb6e4py0jske1vbwbbx5d8e · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
res = SW.job("P1")

# ── cell 43 · run_33t2mxj24s7f5z789j5bsjfqzx · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
res = SW.job("P2")

# ── cell 44 · run_q52kx0a3424c1ae0658avwbvw4 · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
res = SW.job("P3")

# ── cell 45 · run_jryjrp17wpny3jkw9ptab43mjs · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
res = SW.job("P4")

# ── cell 46 · run_4ag348tqkasa08dvd6wg1ftcgs · succeeded ────────────────────────────────────────────
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml_data as D
kws = D.generate([1, 2, 3, 4], log=lambda s: print(s, flush=True))
for k in kws: print(k)

# ── cell 47 · run_3vb5d3jz8gyvd6tqb0gdazgzzf · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml_data as D
kws = D.generate([5, 6, 7, 8], log=lambda s: print(s, flush=True))
for k in kws: print(k)

# ── cell 48 · run_19xndxdb8dgk7zm83yhp4wg3d7 · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml_data as D
kws = D.generate([9, 10, 11, 12], log=lambda s: print(s, flush=True))
for k in kws: print(k)

# ── cell 49 · run_0rq529gxnmfqw0ymxhzq8b6s1d · succeeded ────────────────────────────────────────────
import os, sys
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml_data as D
kws = D.generate([13, 14, 15, 16], log=lambda s: print(s, flush=True))
for k in kws: print(k)

# ── cell 50 · run_6hsjz18y9vy41nyk8e3xaty9ht · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    import importlib, pandas as pd
    import mp1_tile_analysis as TA
    importlib.reload(T); importlib.reload(SW); importlib.reload(TA)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    cases, tiles, maps = TA.load_sweeps()
except Exception:
    __import__("builtins").print("cell 50 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 51 · run_xt67art6mw85srmq5yesmqxwy8 · succeeded ────────────────────────────────────────────
importlib.reload(TA)
cases, tiles, maps = TA.load_sweeps()
cols = ["family", "tiling", "kind", "n_tiles", "wall_per_area", "Eu_wall", "Eu_int", "rho_u", "Ea_wall", "Ea_int", "rho_a", "pgv_med", "pgv_p95", "pgv_max", "psa_med", "psa_max"]
fmt = {c: (lambda v: f"{v:.2e}") for c in cols if c not in ("family", "tiling", "kind", "n_tiles", "rho_u", "rho_a")}
fmt["rho_u"] = fmt["rho_a"] = lambda v: f"{v:.2f}"
print(cases.sort_values(["family", "kind", "n_tiles"])[cols].to_string(index=False, formatters=fmt))
print("\ninterior / wall error energy per node, by one-second window (0-1 s ... 7-8 s):")
for nm in ["full_100x100_zfp_fit4", "full_400x400_zfp_fit4", "full_3200x1200_zfp_fit4", "full_100x100_fit4", "full_400x400_fit4", "s200_200x200_zfp_fit4", "s200_3200x200_zfp_fit4"]:
    r = cases[cases.name == nm].iloc[0]
    ei = np.array([r[f"eu_int_abs_w{w}"] for w in range(8)]) / r.n_int
    ew = np.array([r[f"eu_wall_abs_w{w}"] for w in range(8)]) / r.n_wall
    print(f"  {nm:26s} interior rms by window:", " ".join(f"{np.sqrt(v):.1e}" for v in ei), "| walls:", " ".join(f"{np.sqrt(v):.1e}" for v in ew))
def E(name, col="Eu_int"): return float(cases[cases.name == name][col].iloc[0])
for col in ("Eu_int", "Ea_int"):
    tot = E("full_200x200_full_fit4", col); parts = [E(f"full_200x200_{k}", col) for k in ("fit4", "zfp_fit4", "time")]
    print(f"\nall errors together, 200x200, {col}: {tot:.3e}; root sum of squares of the three components: {np.sqrt(sum(p*p for p in parts)):.3e} (parts {', '.join(f'{p:.2e}' for p in parts)})")
tot = E("full_800x600_full_fit4"); parts = [E("full_800x600_fit4"), E("full_800x600_zfp_fit4")]
print(f"all errors together, 800x600, Eu_int: {tot:.3e}; root sum of squares of interpolation and coder components: {np.sqrt(sum(p*p for p in parts)):.3e}")
cases.to_pickle(os.path.join(SW.CT, "cases.pkl")); tiles.to_pickle(os.path.join(SW.CT, "tiles.pkl"))

# ── cell 52 · run_ed3562k0jtvnv019p3w3x1e1pt · succeeded ────────────────────────────────────────────
import os, sys, numpy as np, pandas as pd
ok = all(k in globals() for k in ("cases", "tiles", "maps", "SW", "TA", "T"))
print("kernel state ok:", ok)
if not ok:
    sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
    import importlib, json, gc, time
    import mp1_solver as S, mp1_compress as Cm, mp1_tiles as T, mp1_tile_sweep as SW, mp1_tile_analysis as TA
    cases, tiles, maps = TA.load_sweeps()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
print(cases.shape, tiles.shape)
print(list(cases.columns))
print(list(tiles.columns))
print(tiles.head(3).T)
print(sorted(maps.keys())[:8], len(maps))

# ── cell 53 · run_3xfc3c03pz7jxjzxnmve8amwys · succeeded ────────────────────────────────────────────
import os, sys, time
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml_data as D
kws = D.generate([17, 18, 19, 20], log=lambda s: print(s, flush=True))
for k in kws:
    print(k)
for scen in ("A", "B", "C"):
    t0 = time.time()
    print("converted", scen, D.convert_dense(scen), f"{time.time() - t0:.0f} s", flush=True)

# ── cell 54 · run_w0mfdhs03akrxqsdkww5ew1pnq · succeeded ────────────────────────────────────────────
import os, sys, time
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
# Uniform mass-proportional damping of 0.5 per second: free motion loses energy as exp(-0.5 t),
# which is Q = 2 pi f / 0.5, about 38 at 3 Hz. Reference run first, then the restore cases.
SW.damped_reference(0.5, scen="A", rec_tag="Q", log=lambda s: print(s, flush=True))
res = SW.job("DQ", scen="A", spec=[("full", "zfp_fit4", None), ("full", "fit4", None)], alpha_q=0.5, rec_tag="Q")

# ── cell 55 · run_qs76mc4ghrea7hbqh9ev8wk764 · succeeded ────────────────────────────────────────────
t = tiles.copy()
t["Eu_int"] = np.sqrt(t.eu_int / t.nu_int); t["Eu_wall"] = np.sqrt(t.eu_wall / t.nu_wall)
t["rho2_u"] = (t.eu_int / t.n_int) / (t.eu_wall / t.n_wall)
t["rho2_a"] = (t.ea_int / t.n_int) / (t.ea_wall / t.n_wall)
t["PA"] = t.perimeter / t.area
t["sed"] = t.vs_min < 700
print("tiles per kind:", t.groupby("kind").size().to_dict())
for kind in ("zfp_fit4", "fit4", "sinc4", "zfp_sinc4"):
    g = t[(t.kind == kind) & (t.family == "full")]
    q = g.groupby(["tiling", "sed"]).agg(n=("PA", "size"), PA=("PA", "median"), vs=("vs_harm", "median"),
                                          rho_u=("rho2_u", lambda x: np.sqrt(np.median(x))), rho_u_lo=("rho2_u", lambda x: np.sqrt(np.quantile(x, 0.1))),
                                          rho_u_hi=("rho2_u", lambda x: np.sqrt(np.quantile(x, 0.9))),
                                          rho_a=("rho2_a", lambda x: np.sqrt(np.median(x))),
                                          Eu_wall=("Eu_wall", "median"), Eu_int=("Eu_int", "median"))
    print("\n", kind); print(q.sort_values("PA").to_string(float_format=lambda v: f"{v:.3g}"))

# ── cell 56 · run_psb3r7fs8tmbz45e9bm97e3svq · succeeded ────────────────────────────────────────────
import os, sys, time, json
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import numpy as np, pandas as pd
import mp1_tile_sweep as SW
ctx = SW.load_ctx("A")
log = lambda s: print(s, flush=True)
# (interpolation, node spacing in grid steps, coder tolerance relative to each line's rms)
main = [("fit", 4, 1e-3), ("sinc", 4, 1e-3)]
more = [("fit", 4, 1e-2), ("fit", 4, 1e-4), ("fit", 2, 1e-3), ("fit", 8, 1e-3), ("sinc", 2, 1e-3)]
rows = SW.storage_table(ctx, main + more, families=("full",), log=log)
rows += SW.storage_table(ctx, main, families=("s400", "s200"), log=log)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(SW.CT, "storage_table.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
show = ["family", "tiling", "interp", "p", "tol", "n_tiles", "ell_m", "values", "values_formula", "bits_per_value",
        "ratio", "ratio_with_weights", "ratio_formula", "wall_err_u", "wall_err_a"]
print(df[show].to_string(float_format=lambda v: f"{v:.4g}"))

# ── cell 57 · run_ccrjze4g654pe2t6npqdn6axfy · succeeded ────────────────────────────────────────────
def perim_inj(fam, tname):
    """Wall length that feeds error into the region, counting an interior wall once for each side (m), and area (m2)."""
    row = SW.FAMILY_ROW[fam]; Hreg = row * 5.0
    vsel, hsel = next((v, hh) for (n, v, hh) in SW.TILINGS[fam] if n == tname)
    nv, nh = len(vsel), len(hsel)
    Wd = (SW.VCOLS[vsel[-1]] - SW.VCOLS[vsel[0]]) * 5.0
    P = 2 * Hreg + (nv - 2) * 2 * Hreg + Wd + (nh - 1) * 2 * Wd      # outer sides once, inner verticals twice, bottom once, inner horizontals twice
    return P, Wd * Hreg
W8 = [f"w{w}" for w in range(8)]
out = []
for kind in ("zfp_fit4", "fit4", "sinc4", "zfp_sinc4"):
    for _, r in cases[cases.kind == kind].iterrows():
        P, A = perim_inj(r.family, r.tiling)
        ei = np.array([r[f"eu_int_abs_{w}"] for w in W8]); ew = np.array([r[f"eu_wall_abs_{w}"] for w in W8])
        rho2 = (ei / ew) ** 2
        tt = np.arange(8) + 0.5
        ok = tt >= 1.5
        s, b = np.polyfit(tt[ok], rho2[ok], 1)
        out.append(dict(kind=kind, family=r.family, tiling=r.tiling, PA=P / A, rho_u=r.rho_u, rho_a=r.rho_a,
                        slope=s, icpt=b, slope_over_PA=s / (P / A), rho2_w=np.round(rho2, 2)))
G = pd.DataFrame(out)
pd.set_option("display.max_colwidth", 80)
print(G[G.kind == "zfp_fit4"].to_string(float_format=lambda v: f"{v:.3g}"))
print(G[G.kind == "fit4"].to_string(float_format=lambda v: f"{v:.3g}"))
# wall error rms per window for the coder: is the wall error steady in time?
r = cases[(cases.kind == "zfp_fit4") & (cases.tiling == "400x400")].iloc[0]
print("400x400 coder: wall rms per window", [f"{r[f'eu_wall_abs_{w}']:.2e}" for w in W8])
print("400x400 coder: interior rms per window", [f"{r[f'eu_int_abs_{w}']:.2e}" for w in W8])

# ── cell 58 · run_xqjr7pmg26jbtf2eq0tzyzt13w · succeeded ────────────────────────────────────────────
out = []
tt = np.arange(8) + 0.5
for kind in ("zfp_fit4", "fit4", "zfp_sinc4", "sinc4", "time", "sinc2"):
    for _, r in cases[cases.kind == kind].iterrows():
        P, A = perim_inj(r.family, r.tiling)
        ei = np.array([r[f"eu_int_abs_{w}"] for w in W8]) / r.n_int
        ew = np.array([r[f"eu_wall_abs_{w}"] for w in W8]) / r.n_wall
        rho2 = ei / ew
        ok = tt >= 2.5
        s, b = np.polyfit(tt[ok], rho2[ok], 1)
        out.append(dict(kind=kind, family=r.family, tiling=r.tiling, PA=P / A, rho_u=r.rho_u, slope=s, icpt=b,
                        slope_over_PA=s / (P / A), rho2_w=np.round(rho2, 2), wall_rms_w=np.sqrt(ew)))
G = pd.DataFrame(out)
for kind in ("zfp_fit4", "fit4"):
    print(G[G.kind == kind].drop(columns="wall_rms_w").to_string(float_format=lambda v: f"{v:.3g}"))
g = G[(G.kind == "zfp_fit4") & (G.tiling == "400x400") & (G.family == "full")].iloc[0]
print("wall rms per window (coder, 400x400):", np.array2string(g.wall_rms_w, precision=3))
g = G[(G.kind == "fit4") & (G.tiling == "400x400") & (G.family == "full")].iloc[0]
print("wall rms per window (interpolation, 400x400):", np.array2string(g.wall_rms_w, precision=3))

# ── cell 59 · run_qeb9vkt2yv90dm2rw1rbfhnvvf · succeeded ────────────────────────────────────────────
import os, sys, time
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
# Wall error = white noise on the stored samples (relative rms 1e-3 of each line), carried through
# the windowed-sinc interpolation at 20 m node spacing: the case the radiation estimate is derived for.
res = SW.job("P6", scen="A", spec=[("full", "noise_sinc4", None)])

# ── cell 60 · run_phg36x20ajgwxa7dbqwd1hbsem · succeeded ────────────────────────────────────────────
import importlib, time, json
import mp1_tiles as T, mp1_tile_sweep as SW
importlib.reload(SW)
import mp1_ml_data as D
import mp1_ml as ML
importlib.reload(D); importlib.reload(ML)
lay, m = ML.layout()
t0 = time.time()
Xtr, nbr_tr, par_tr, _ = ML.coder_arrays(["R01", "R02"], lay)
Xte, nbr_te, par_te, sizes = ML.coder_arrays(["R03"], lay)
print("arrays", Xtr.shape, Xte.shape, len(sizes), f"{time.time() - t0:.1f} s")
rng = np.random.default_rng(0)
for tgt in (1e-3,):
    delta = float(np.sqrt(12.0) * tgt)
    t0 = time.time()
    Wl = ML.fit_linear(Xtr, nbr_tr, par_tr, delta, rng)
    Wt = ML.fit_linear(Xtr, nbr_tr, par_tr, delta, rng, time_only=True)
    print("fit", f"{time.time() - t0:.1f} s")
    for name, W_ in (("time only", Wt), ("space-time", Wl)):
        t0 = time.time()
        dec, bits, idxs = ML.linear_coder(Xte, nbr_te, par_te, delta, W_)
        err = float(np.sqrt(np.mean((dec[:-1] - Xte[:-1]) ** 2)))
        print(f"  {name}: {bits.mean():.3f} bits per sample, rms error {err:.2e}, max |index| {np.abs(idxs).max()}, {time.time() - t0:.1f} s")
    I0 = np.rint(Xte[:-1] / delta); v, c = np.unique(I0, return_counts=True); pr = c / c.sum()
    print("  entropy of the plainly quantised samples:", float(-(pr * np.log2(pr)).sum()))
print(ML.zfp_rd(Xte, sizes, (1e-2, 1e-3)))
print(ML.dct_rd(Xte, sizes, [np.sqrt(12.0) * 1e-3]))

# ── cell 61 · run_g4w21svqkfyc9m8r0y2e166rmm · succeeded ────────────────────────────────────────────
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
delta = float(np.sqrt(12.0) * 1e-3)
for kind in ("lstm", "tcn"):
    t0 = time.time()
    M, params, hist = ML.train_coder(kind, Xtr, nbr_tr, par_tr, delta, Wl, steps=60, log=print)
    t1 = time.time()
    dec, bits, idxs = ML.neural_coder(M, params, Xte, nbr_te, par_te, delta)
    err = float(np.sqrt(np.mean((dec[:-1] - Xte[:-1]) ** 2)))
    print(f"{kind}: 60 training steps {t1 - t0:.1f} s; closed loop {time.time() - t1:.1f} s; {bits.mean():.3f} bits per sample, rms error {err:.2e}; history {hist[:2]}")

# ── cell 62 · run_ffq2rxdsj50vaspz8s7mw8wxd2 · succeeded ────────────────────────────────────────────
import os, sys, time, json
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
rows = ML.run_m1(log=lambda s: print(s, flush=True))
print(f"done after {time.time() - t0:.0f} s")

# ── cell 63 · run_n860a21mkr0n4spne4z9s33y28 · succeeded ────────────────────────────────────────────
import os, sys, time, json
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
res = ML.run_coders("linear", targets=(1e-2, 1e-3, 1e-4), log=lambda s: print(s, flush=True))
print(f"done after {time.time() - t0:.0f} s; training traces {res['n_train']}, test traces {res['n_test']}, samples per trace {res['K']}")
for r in res["rows"]:
    print(r["target"], "entropy of plainly quantised samples", round(r["pcm_entropy_bits"], 3))

# ── cell 64 · run_0p0d3npbc265njvwvbp52hmf14 · succeeded ────────────────────────────────────────────
import os, sys, time, json
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
res = ML.run_coders("lstm", targets=(1e-3, 1e-4), steps=1200, log=lambda s: print(s, flush=True))
print(f"done after {time.time() - t0:.0f} s")
for r in res["rows"]:
    print(r["target"], {k: v for k, v in r["lstm"].items() if k != "train_hist"}, "training history", r["lstm"]["train_hist"][::3])

# ── cell 65 · run_0acv9zs5gwgnjqkv34xf0e2523 · succeeded ────────────────────────────────────────────
import os, sys, time, json
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
res = ML.run_coders("tcn", targets=(1e-3, 1e-4), steps=800, log=lambda s: print(s, flush=True))
print(f"done after {time.time() - t0:.0f} s")
for r in res["rows"]:
    print(r["target"], {k: v for k, v in r["tcn"].items() if k != "train_hist"}, "training history", r["tcn"]["train_hist"][::2])

# ── cell 66 · run_4kxjka7wxm0nv5h0dczt4jyrd9 · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 67 · run_hney28ac2sfx2qevqzvhy9w0cz · succeeded ────────────────────────────────────────────
importlib.reload(ML)
t0 = time.time()
lay, m = ML.layout()
Xa, ya = ML.restore_data(ML.TRAIN, lay); Xt_, yt_ = ML.restore_data(ML.TEST, lay)
print("restore data", Xa.shape, ya.shape, Xt_.shape, f"{time.time() - t0:.1f} s")
# linear filter only, several window half-lengths: how long a window does the wall-to-site map need?
def windows(X, half):
    K = X.shape[1]
    Xp = np.pad(X, ((0, 0), (half, half), (0, 0)))
    return np.stack([Xp[:, l:l + K] for l in range(2 * half + 1)], 2).reshape(X.shape[0], K, -1)
rel = lambda pred, y: float(np.sqrt(((pred - y) ** 2).sum() / (y ** 2).sum()))
for half in (4, 8, 12, 20):
    Wtr, Wte = windows(Xa, half), windows(Xt_, half)
    A, b = Wtr.reshape(-1, Wtr.shape[-1]), ya.ravel()
    G, g = A.T @ A, A.T @ b
    for lam in (1e-10, 1e-8, 1e-6, 1e-4):
        w = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), g)
        print(f"half window {half} samples, ridge {lam:g}: train {rel(A @ w, b):.4f}, test {rel(Wte.reshape(-1, Wte.shape[-1]) @ w, yt_.ravel()):.4f}, weights {w.size}")
print(f"{time.time() - t0:.1f} s")

# ── cell 68 · run_6em6hh6jydwbc8zasx2d7t1een · succeeded ────────────────────────────────────────────
import os, sys, time, json
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
res = ML.run_restore(n_train_list=(4, 8, 18), half=20, steps=2000, log=lambda s: print(s, flush=True))
for r in res["rows"]:
    print({k: (v if not isinstance(v, dict) else {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()}) for k, v in r.items()})
print(f"learned restore done after {time.time() - t0:.0f} s", flush=True)
t0 = time.time()
out = ML.run_siren(log=lambda s: print(s, flush=True))
print(f"neural field done after {time.time() - t0:.0f} s; sheet values {out['values']}")

# ── cell 69 · run_g17w055qx60f2ag0p0pfrbphhp · succeeded ────────────────────────────────────────────
c = cases[cases.kind.isin(["full_fit4", "fit4", "zfp_fit4", "sinc4"])].copy()
c["pgv_med/Eu"] = c.pgv_med / c.Eu_int; c["pgv_max/Eu"] = c.pgv_max / c.Eu_int
c["pga_med/Ea"] = c.pga_med / c.Ea_int; c["pga_max/Ea"] = c.pga_max / c.Ea_int
c["psa_med/Ea"] = c.psa_med / c.Ea_int; c["psa_max/Ea"] = c.psa_max / c.Ea_int; c["Ev/Eu"] = c.Ev_int / c.Eu_int; c["Ea/Eu"] = c.Ea_int / c.Eu_int
cols = ["family", "tiling", "kind", "Eu_int", "Ev_int", "Ea_int", "pgv_med", "pgv_max", "pga_med", "pga_max", "psa_med", "psa_max", "pgv_med/Eu", "pgv_max/Eu", "pga_max/Ea", "psa_max/Ea"]
print(c[c.family == "full"][cols].to_string(float_format=lambda v: f"{v:.3g}"))
print(c.groupby("kind")[["Ev/Eu", "Ea/Eu", "pgv_med/Eu", "pgv_max/Eu", "pga_med/Ea", "pga_max/Ea", "psa_med/Ea", "psa_max/Ea"]].median().to_string(float_format=lambda v: f"{v:.3g}"))

# ── cell 70 · run_5hhce1pkj830hkt1j7924zjbr6 · succeeded ────────────────────────────────────────────
def growth_table(names, kinds=None):
    """Per case: interior-to-wall mean-square ratio per one-second window for u and acceleration, fitted slope (1/s),
    and the slope divided by the feeding wall length per area (m/s)."""
    rows = []
    tt = np.arange(8) + 0.5
    for nm in names:
        z = np.load(os.path.join(SW.CT, f"sweep_{nm}.npz"))
        for d in json.loads(str(z["summary"])):
            if kinds is not None and d["kind"] not in kinds:
                continue
            P, A = perim_inj(d["family"], d["tiling"])
            r = dict(job=nm, family=d["family"], tiling=d["tiling"], kind=d["kind"], PA=P / A)
            for tag in ("u", "a"):
                ei = np.array(d[f"e{tag}_int_w"]) / d["n_int"]; ew = np.array(d[f"e{tag}_wall_w"]) / d["n_wall"]
                rho2 = ei / ew
                ok = tt >= 2.5
                s, b = np.polyfit(tt[ok], rho2[ok], 1)
                r[f"rho_{tag}"] = float(np.sqrt(ei.sum() / ew.sum()))
                r[f"slope_{tag}"] = s; r[f"cinj_{tag}"] = s / (P / A); r[f"rho2_{tag}_w"] = np.round(rho2, 2)
                r[f"wall_rms_{tag}"] = float(np.sqrt(ew[2:].mean()))
            rows.append(r)
    return pd.DataFrame(rows)
G6 = growth_table(["P6"])
Gz = growth_table(["P2"])
pd.set_option("display.max_colwidth", 90)
show = ["tiling", "kind", "PA", "rho_u", "slope_u", "cinj_u", "rho_a", "slope_a", "cinj_a"]
print(G6[show].to_string(float_format=lambda v: f"{v:.3g}"))
print(Gz[show].to_string(float_format=lambda v: f"{v:.3g}"))
print(G6[["tiling", "rho2_u_w"]].to_string()); print(G6[["tiling", "rho2_a_w"]].to_string())
# white-noise estimate in 2D: slope / (P/A) = (pi/4) f_N d for displacement (mean of (pi/2) f d over 0..f_N), weighted with f^4 for acceleration
fN, dd = 12.5, 20.0
print("estimate for white noise: u", np.pi / 4 * fN * dd, "m/s; acceleration", np.pi / 2 * dd * fN * 5 / 6, "m/s")

# ── cell 71 · run_7e3crxbsaq4vjnnww7agqd3g3z · succeeded ────────────────────────────────────────────
import os, sys, time
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import numpy as np
import mp1_tiles as T, mp1_tile_sweep as SW
# How much does the decoder low-pass change the signal itself? (stored traces of scenario A, every 4th node)
ctx = SW.load_ctx("A")
W = SW.Walls(ctx, "full")
b = W.data("fit", 4, False)
lp = T.lowpass_time(b.SX, 1.0 / (SW.Q * ctx["dt"]))
k1 = 8 * 25
print("relative change of the stored-rate wall values by the low-pass (first 8 s):",
      float(np.sqrt(((lp - b.SX)[:k1] ** 2).sum() / (b.SX[:k1] ** 2).sum())), flush=True)
a = W.data("fit", 4, True)
e = a.SX - b.SX
print("coder error on the walls at the stored rate: rms before", float(np.sqrt((e[:k1] ** 2).mean())),
      "after low-pass", float(np.sqrt((T.lowpass_time(e, 25.0)[:k1] ** 2).mean())), flush=True)
res = SW.job("P7", scen="A", spec=[("full", "zfplp_fit4", None)])

# ── cell 72 · run_dzmde022t60cwmtv1bqa3ezj4p · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 73 · run_rz39amw2p8h0nez0xrf0714wm5 · succeeded ────────────────────────────────────────────
import os, sys, time
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tile_sweep as SW
# The rule tried end to end: for three target errors and three tile sizes, set the wall budgets from the
# amplification estimate, tighten node selection and coder tolerance on the walls until the budgets
# are met, restore every tile, and compare the achieved interior error with the target.
des = SW.rule_job(targets=(1e-2, 1e-3, 1e-4), tilings=("200x200", "400x400", "1600x1200"), name="P8")

# ── cell 74 · run_zt94p40j91eng1a9gq8phgzgrq · succeeded ────────────────────────────────────────────
import os, sys, json, numpy as np, pandas as pd
ok = all(k in globals() for k in ("cases", "tiles", "maps", "SW", "T", "TA"))
print("kernel state present:", ok)
if not ok:
    sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
    import importlib
    import mp1_tiles as T, mp1_tile_sweep as SW, mp1_tile_analysis as TA
    cases, tiles, maps = TA.load_sweeps(["P1", "P2", "P3", "P4"])
print(type(cases), getattr(cases, "shape", None))
print(list(cases.columns)[:80])
print(type(tiles), getattr(tiles, "shape", None))
print(list(tiles.columns)[:80])
cache = os.path.join(os.environ["CS_WORKDIR"], ".cache", "mp1t")
print(sorted(os.listdir(cache)))

# ── cell 75 · run_vjce2dv9n2key6tkh03qy496tc · succeeded ────────────────────────────────────────────
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
c = cases.copy()
print(c[["job","family","tiling","kind","direct","n_tiles","wall_per_area","Eu_wall","Eu_int","Ev_int","Ea_wall","Ea_int","rho_u","rho_a"]].to_string(float_format=lambda v: f"{v:.3g}"))
st = pd.read_csv(os.path.join(cache, "storage_table.csv"))
print(st.shape); print(list(st.columns))
print(st.head(40).to_string(float_format=lambda v: f"{v:.4g}"))

# ── cell 76 · run_8ew8pjgt1jrp9smptfcp4c85p4 · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    print(list(st.columns))
    print(st[st.family != "full"].to_string(float_format=lambda v: f"{v:.4g}"))
    print(sorted(set(zip(st.family, st.interp, st.spacing, st.tol))))
except Exception:
    __import__("builtins").print("cell 76 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 77 · run_yg2h00s5t3y4r42k444ntqnrye · succeeded ────────────────────────────────────────────
import mp1_tile_rule as R, importlib
importlib.reload(R)
# simulations 44 to 57: storage, restore cost and coder-error amplification by tile width (derived; 3D not tested)
f_max, T_rec, H = 12.0, 30.0, 200.0
rows = []
for n_w, n_t in ((2.5, 2.3), (5.0, 4.5)):
    for L in (500.0, 1000.0, 2000.0, 4000.0):
        side_km2 = 2 * (60e3 / L + 1) * 60 * 0.2
        bot_km2 = 3600.0
        per_node = n_t * f_max * T_rec * 12                       # bytes per wall node (3 components, float32)
        gb = lambda c, area: (n_w * f_max / c) ** 2 * 1e6 * area * per_node / 1e9
        for cs, cb in ((400.0, 800.0), (500.0, 1000.0)):
            tot = gb(cs, side_km2) + gb(cb, bot_km2)
            f_nyq = 0.5 * n_t * f_max
            ci_b = R.injection_speed(f_nyq, cb / (f_max * n_w), c=cb, dim=3)
            ci_s = R.injection_speed(f_nyq, cs / (f_max * n_w), c=cs, dim=3)
            feed = ci_b / H + ci_s * 4.0 / L                      # per second
            rho = {te: float(np.sqrt(1 + feed * te)) for te in (1.0, 2.0, 15.0)}
            nodes_m = 36.0 * (L / 1e3) ** 2 * 0.2                  # million nodes in one tile
            rows.append(dict(n_w=n_w, n_t=n_t, L_km=L / 1e3, c_side=cs, c_bottom=cb, side_km2=side_km2, GB=tot,
                             GB_bottom=gb(cb, bot_km2), ci_b=ci_b, ci_s=ci_s, rho_1s=rho[1.0], rho_2s=rho[2.0], rho_15s=rho[15.0],
                             tile_Mnodes=nodes_m, ch_lo=nodes_m / 10 * 160, ch_hi=nodes_m / 10 * 200))
slab = pd.DataFrame(rows)
print(slab.to_string(float_format=lambda v: f"{v:.4g}"))
# relative storage against one tile as wide as the model (bottom wall plus the outer boundary only)
for (nw, cs), g in slab.groupby(["n_w", "c_side"]):
    print(nw, cs, (g.GB / g.GB_bottom).round(2).tolist())

# ── cell 78 · run_attf0ksepv9mx58phjt7sp3ca2 · succeeded ────────────────────────────────────────────
import inspect
print(inspect.getsource(growth_table))
print(inspect.getsource(perim_inj))
print(inspect.getsource(TA.load_sweeps))

# ── cell 79 · run_awff0y1n4bfzt38g5v7g8rjt7w · succeeded ────────────────────────────────────────────
G2 = growth_table(["P2"], kinds=["zfp_fit4"])
GD = growth_table(["DQ"], kinds=["zfp_fit4"])
GDi = growth_table(["DQ"], kinds=["fit4"])
G1i = growth_table(["P1"], kinds=["fit4"])
G7 = growth_table(["P7"])
G6 = growth_table(["P6"])
def show(G, title):
    print(title)
    for _, r in G.iterrows():
        print(f"  {r.tiling:>10s} PA {r.PA:.4f}  rho_u {r.rho_u:5.2f} rho_a {r.rho_a:5.2f}  slope_u {r.slope_u:6.3f}/s cinj {r.cinj_u:6.0f} m/s  rho2_u(t) {r.rho2_u_w}  rho2_a(t) {r.rho2_a_w}")
show(G2, "undamped, ZFP coder error (fit4)")
show(GD, "damped 0.5/s, ZFP coder error (fit4)")
show(G7, "undamped, ZFP coder error after decoder low-pass")
show(G6, "undamped, white noise")
show(G1i, "undamped, fitted interpolation error")
show(GDi, "damped, fitted interpolation error")
# prediction for the damped case: rho2(t) - 1 = cinj * PA * (1 - exp(-alpha t)) / alpha, cinj taken from the undamped slope of the same tiling
alpha = 0.5
tt = np.arange(8) + 0.5
print("damped prediction from the undamped slope (rho2 per window):")
for (_, a), (_, b) in zip(G2.iterrows(), GD.iterrows()):
    s = a.slope_u
    # undamped fit: rho2 = b0 + s t ; damped: b0 + s (1 - exp(-alpha t)) / alpha
    ok = tt >= 2.5
    s0, b0 = np.polyfit(tt[ok], np.asarray(a.rho2_u_w, float)[ok], 1)
    pred = b0 + s0 * (1 - np.exp(-alpha * tt)) / alpha
    print(f"  {a.tiling:>10s} predicted {np.round(pred, 2)}  measured {b.rho2_u_w}")

# ── cell 80 · run_tgx8wbrb170xnabx26htkcr81x · succeeded ────────────────────────────────────────────
z6 = np.load(os.path.join(SW.CT, "sweep_P6.npz"))
names6 = [d["name"] for d in json.loads(str(z6["summary"]))]
print(names6)
nm = [n for n in names6 if "400x400" in n][0]
meu, mea = z6[nm + "__map_eu"], z6[nm + "__map_ea"]
print(meu.shape, z6["map_nu"].shape)
# distance (in nodes) of every node of the region to the nearest wall line of the 400x400 tiling
fam = "full"
_, vsel, hsel = next(t for t in SW.TILINGS[fam] if t[0] == "400x400")
cols = np.array([SW.VCOLS[a] for a in vsel]); rows_w = np.array([SW.HROWS[b] for b in hsel])
print("wall columns", cols, "wall rows", rows_w)
c0 = cols.min()
nr, nc = meu.shape
jj = np.arange(nc) + c0
dist_c = np.abs(jj[None, :] - cols[:, None]).min(0)
ii = np.arange(nr)
dist_r = np.abs(ii[None, :] - rows_w[:, None]).min(0)
D2 = np.minimum(dist_r[:, None], dist_c[None, :])
for dsel in (0, 1, 2, 3, 4, 6, 10, 20, 40):
    msk = D2 == dsel
    print(f"distance {dsel:2d} nodes: n {msk.sum():6d}  mean u error energy {meu[msk].mean():.3e}  mean acc error energy {mea[msk].mean():.3e}")
# same for the ZFP coder case of P2
z2 = np.load(os.path.join(SW.CT, "sweep_P2.npz"))
nm2 = "full_400x400_zfp_fit4"
meu2, mea2 = z2[nm2 + "__map_eu"], z2[nm2 + "__map_ea"]
for dsel in (0, 1, 2, 3, 4, 6, 10, 20, 40):
    msk = D2 == dsel
    print(f"ZFP distance {dsel:2d}: mean u error energy {meu2[msk].mean():.3e}  mean acc error energy {mea2[msk].mean():.3e}")

# ── cell 81 · run_b4zd8fc2vk07m2enb7paar0qay · succeeded ────────────────────────────────────────────
import os, sys, time, json
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_ml as ML
t0 = time.time()
res = ML.run_m2(steps=3000, log=lambda s: print(s, flush=True))
print(f"done after {time.time() - t0:.0f} s")
print(json.dumps(res, indent=1))

# ── cell 82 · run_4yr25m04k6q22zd4qq1kacvfax · failed — kept as far as the statement that failed in the chat, since later cells may use what it set before that; a re-run prints its error and goes on ──
try:
    print(c.iloc[19:][["job","family","tiling","kind","direct","n_tiles","wall_per_area","Eu_wall","Eu_int","Ev_int","Ea_wall","Ea_int","rho_u","rho_a","pgv_med","pgv_max","psa_max"]].to_string(float_format=lambda v: f"{v:.3g}"))
    # damping check done properly: start delay from the undamped fit, then saturation with the decay time 1/alpha
    alpha, tt = 0.5, np.arange(8) + 0.5
    print("\ndamping check, ZFP coder error: growth rate without damping, start delay, predicted and measured level in the last second with damping")
    dq_rows = []
    for (_, a), (_, b) in zip(G2.iterrows(), GD.iterrows()):
        ok = tt >= 2.5
        s0, b0 = np.polyfit(tt[ok], np.asarray(a.rho2_u_w, float)[ok], 1)
        t0 = -b0 / s0
        pred = s0 * (1 - np.exp(-alpha * (7.5 - t0))) / alpha
        meas = float(np.asarray(b.rho2_u_w, float)[7])
        dq_rows.append(dict(tiling=a.tiling, slope=s0, t0=t0, pred=pred, meas=meas, ratio=meas / pred, sat=s0 / alpha, rho_undamped=a.rho_u, rho_damped=b.rho_u,
                            last_undamped=float(np.asarray(a.rho2_u_w, float)[7])))
    dq = pd.DataFrame(dq_rows); print(dq.to_string(float_format=lambda v: f"{v:.3g}"))
    # low-pass at decode time against none (relative errors of the cases)
    cz = cases[(cases.kind == "zfp_fit4")].set_index("tiling")
    z7 = np.load(os.path.join(SW.CT, "sweep_P7.npz")); s7 = {d["tiling"]: d for d in json.loads(str(z7["summary"]))}
    c7, t7, m7 = TA.load_sweeps(["P7"]); cD, tD, mD = TA.load_sweeps(["DQ"]); c6, t6, m6 = TA.load_sweeps(["P6"])
    c7 = c7.set_index("tiling")
    print("\nlow-pass at decode time: interior displacement and acceleration error, without | with")
    for tname in cz.index:
        print(f"  {tname:>10s} u {cz.loc[tname,'Eu_int']:.2e} | {c7.loc[tname,'Eu_int']:.2e}   a {cz.loc[tname,'Ea_int']:.2e} | {c7.loc[tname,'Ea_int']:.2e}   walls u {cz.loc[tname,'Eu_wall']:.2e} | {c7.loc[tname,'Eu_wall']:.2e}  a {cz.loc[tname,'Ea_wall']:.2e} | {c7.loc[tname,'Ea_wall']:.2e}")
except Exception:
    __import__("builtins").print("cell 82 failed; going on:", __import__("builtins").ascii(__import__("sys").exc_info()[1]))

# ── cell 83 · run_jyskph7hwx14jya357w7za9e67 · succeeded ────────────────────────────────────────────
cz = cases[(cases.kind == "zfp_fit4") & (cases.family == "full")].set_index("tiling")
print("low-pass at decode time: interior displacement and acceleration error, without | with")
for tname in cz.index:
    print(f"  {tname:>10s} u {cz.loc[tname,'Eu_int']:.2e} | {c7.loc[tname,'Eu_int']:.2e}   a {cz.loc[tname,'Ea_int']:.2e} | {c7.loc[tname,'Ea_int']:.2e}   walls u {cz.loc[tname,'Eu_wall']:.2e} | {c7.loc[tname,'Eu_wall']:.2e}  a {cz.loc[tname,'Ea_wall']:.2e} | {c7.loc[tname,'Ea_wall']:.2e}")
print("\nwhite noise:"); print(c6[["tiling","Eu_wall","Eu_int","rho_u"]].to_string(float_format=lambda v: f"{v:.3g}"))
print("\ndamped cases:"); print(cD[["tiling","kind","Eu_wall","Eu_int","Ea_wall","Ea_int","rho_u","rho_a"]].to_string(float_format=lambda v: f"{v:.3g}"))
# growth rate of white noise against the estimate (pi/4) f_N d
print("\nwhite noise growth rate over wall length per area (m/s):", G6.cinj_u.round(0).tolist(), " estimate", R.injection_speed(12.5, 20.0, dim=2))
print("ZFP fit4 growth rate over wall length per area (m/s):", G2.cinj_u.round(0).tolist())
# rule prediction of rho for white noise against measured (absolute rms ratio over the 8 s record)
for _, r in G6.iterrows():
    print(f"  {r.tiling:>10s}: rule {R.amplification(196.35, r.PA, 4.0):.2f} measured {r.rho_u:.2f}")

# ── cell 84 · run_mb6tgx6etmb5239qbnxyxy0qxr · succeeded ────────────────────────────────────────────
z8 = np.load(os.path.join(SW.CT, "sweep_P8.npz"), allow_pickle=False)
print([k for k in z8.files if "__" not in k])
des = pd.DataFrame(json.loads(str(z8["designs"])))
print(list(des.columns))
show_cols = [k for k in ["target","tiling","sel_tol","stored_fraction","d_mean","wall_interp_err","budget_interp","rho_c_rule","budget_coder","zfp_tol","wall_coder_err","bits","ratio","ratio_with_weights","ratio_formula","ell","feed_per_area","Eu_int","Ev_int","Ea_int","Eu_wall"] if k in des.columns]
print(des[show_cols].to_string(float_format=lambda v: f"{v:.4g}"))
rest = [k for k in des.columns if k not in show_cols]
print(des[rest].to_string(float_format=lambda v: f"{v:.3g}"))
c8, t8, m8 = TA.load_sweeps(["P8"])
print(c8[["name","tiling","kind","Eu_wall","Eu_int","Ev_int","Ea_wall","Ea_int","rho_u","rho_a","pgv_med","pgv_p95","pgv_max","pga_med","pga_max","psa_med","psa_max"]].to_string(float_format=lambda v: f"{v:.3g}"))

# ── cell 85 · run_patjymym0n5f75zz09z07976m0 · succeeded ────────────────────────────────────────────
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.join(os.environ["CS_WORKDIR"], "project", "wavecomp"))
import mp1_tiles as T, mp1_tile_sweep as SW
t0 = time.time()
ctx = SW.load_ctx("A")
lay, Hf = SW.family_layout(ctx, "full")
mom = T.line_moments(lay, [(ctx["V"], Hf)])
base = T.build_wall_data(lay, ctx["V"], Hf, SW.Q, 1, 1, SW.NT_DEC)
_, vsel, hsel = next(t for t in SW.TILINGS["full"] if t[0] == "200x200")
cases = []
for E, sel_tol, ztol in ((1e-2, 0.03162, 0.01016), (1e-3, 0.003162, 0.001384)):
    fit = T.fit_layout_adaptive(mom, sel_tol)
    plain = T.build_wall_data_fit(lay, ctx["V"], Hf, SW.Q, SW.NT_DEC, fit)
    wd = T.build_wall_data_fit(lay, ctx["V"], Hf, SW.Q, SW.NT_DEC, fit, codec=T.zfp_codec(ztol))
    cases.append(dict(name=f"full_200x200_rule{E:g}_interp", family="full", tiling="200x200", kind=f"rule{E:g}_interp", lay=lay,
                      vsel=vsel, hsel=hsel, wall=plain.with_values(plain.SX - base.SX), direct=True))
    cases.append(dict(name=f"full_200x200_rule{E:g}_coder", family="full", tiling="200x200", kind=f"rule{E:g}_coder", lay=lay,
                      vsel=vsel, hsel=hsel, wall=wd.with_values(wd.SX - plain.SX), direct=True))
print(f"walls ready after {time.time() - t0:.0f} s", flush=True)
ev = SW.run_cases(ctx, cases, log=lambda s: print(s, flush=True))
res, arrays = SW.summarize(ev, cases, ctx)
np.savez_compressed(os.path.join(SW.CT, "sweep_P9.npz"), summary=json.dumps(res), **arrays)
for r in res:
    s_ = lambda k: float(np.sum(r[k]))
    eu_i, eu_w = np.sqrt(s_("eu_int_w") / s_("nu_int_w")), np.sqrt(s_("eu_wall_w") / s_("nu_wall_w"))
    rho = np.sqrt((s_("eu_int_w") / r["n_int"]) / (s_("eu_wall_w") / r["n_wall"]))
    print(f"  {r['name']:34s} u: interior {eu_i:.3e} walls {eu_w:.3e}  ratio of relative errors {eu_i / eu_w:.2f}  rms ratio {rho:.2f}")
print(f"done after {time.time() - t0:.0f} s")

# ── cell 86 · run_1nyt87pezrwx3f3vxbnt1hd0vs · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))

# numbers behind the panels, all printed by earlier cells
sa = st[(st.interp == "fit") & (st.p == 4) & (st.tol == 1e-3)].copy()
print("panel a: measured ratio / formula ratio per family:",
      {f: (g.ratio / g.ratio_formula).round(3).tolist() for f, g in sa.groupby("family")})
widths = np.array([100, 200, 400, 800, 1600, 3200.0])
order = ["100x100", "200x200", "400x400", "800x600", "1600x1200", "3200x1200"]
g6 = G6.set_index("tiling").loc[order]; g2 = G2.set_index("tiling").loc[order]; g1 = G1i.set_index("tiling").loc[order]
gd = GD.set_index("tiling").loc[order]
rule_b = np.array([R.amplification(R.injection_speed(12.5, 20.0, dim=2), pa, 4.0) for pa in g6.PA])
print("panel b: noise", g6.rho_u.round(2).tolist(), "estimate", rule_b.round(2).tolist(), "ZFP", g2.rho_u.round(2).tolist(), "interpolation", g1.rho_u.round(2).tolist())
print("panel d:", des[["target", "tiling", "Eu_int"]].assign(over=lambda d: d.Eu_int / d.target).round(6).values.tolist())

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.7))
fig.subplots_adjust(left=0.085, right=0.975, top=0.94, bottom=0.085, wspace=0.30, hspace=0.42)
size_col = {"200x200": "#4292c6", "400x400": "#2171b5", "1600x1200": "#08306b"}
size_mk = {"200x200": "o", "400x400": "s", "1600x1200": "D"}
size_lab = {"200x200": "200 m tiles", "400x400": "400 m tiles", "1600x1200": "1.6 × 1.2 km tiles"}

# (a) compression ratio against area per stored wall length
ax = axs[0, 0]
fam_style = {"full": ("o", "#000000", "full depth, 1 to 384 tiles"), "s400": ("s", "#6B6B6B", "top 400 m, 1 to 16 tiles"), "s200": ("^", "#6B6B6B", "top 200 m, 1 to 16 tiles")}
ell_line = np.array([40.0, 800.0])
ax.plot(ell_line, 3 * (32 / 10.0) * 32 * 4 * ell_line / 5.0, color="#000000", lw=0.8, ls="--", zorder=1, label="formula, 10 bits per value")
for fam, (mk, col, lab) in fam_style.items():
    g = sa[sa.family == fam]
    ax.plot(g.ell_m, g.ratio, mk, ms=5, mfc=col if fam != "s200" else "white", mec=col, mew=1.0, ls="none", zorder=3, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(40, 800); ax.set_ylim(8e3, 3e5)
ax.set_xticks([50, 100, 200, 400, 800]); ax.set_xticklabels(["50", "100", "200", "400", "800"]); ax.minorticks_off()
ax.set_yticks([1e4, 3e4, 1e5, 3e5]); ax.set_yticklabels(["10k", "30k", "100k", "300k"])
ax.set_xlabel("Restored area per metre of stored wall (m)")
ax.set_ylabel("Compression ratio")
ax.set_title("Storage follows the wall length")
ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2)
panel_letter(ax, "a")

# (b) amplification against tile width
ax = axs[0, 1]
ax.plot(widths, rule_b, color="#6B6B6B", lw=1.0, ls="--", zorder=1, label="estimate for white noise")
ax.plot(widths, g6.rho_u, "o-", color="#6B6B6B", ms=4.5, lw=1.0, zorder=3, label="white noise on stored values")
ax.plot(widths, g2.rho_u, "s-", color="#D55E00", ms=4.5, lw=1.2, zorder=4, label="ZFP coder error")
ax.plot(widths, g1.rho_u, "^-", color="#007A5A", ms=5, lw=1.0, zorder=3, label="interpolation error")
ax.set_xscale("log"); ax.set_xlim(80, 4000); ax.set_ylim(0, 6.2)
ax.set_xticks(widths); ax.set_xticklabels(["0.1", "0.2", "0.4", "0.8", "1.6", "3.2"]); ax.minorticks_off()
ax.set_xlabel("Tile width (km)")
ax.set_ylabel("Error inside tiles / error on walls")
ax.set_title("Smaller tiles amplify wall error more")
ax.legend(loc="upper right", handlelength=2.0, borderaxespad=0.2)
panel_letter(ax, "b")

# (c) growth in time, with and without damping
ax = axs[1, 0]
tt = np.arange(8) + 0.5
for tname in ("200x200", "400x400", "1600x1200"):
    ax.plot(tt, np.asarray(g2.loc[tname, "rho2_u_w"], float), size_mk[tname] + "-", color=size_col[tname], ms=4, lw=1.2, zorder=3)
    ax.plot(tt, np.asarray(gd.loc[tname, "rho2_u_w"], float), size_mk[tname] + "--", color=size_col[tname], ms=4, lw=1.0, mfc="white", zorder=3)
end_of_line_labels(ax, [tt] * 3, [np.asarray(g2.loc[t_, "rho2_u_w"], float) for t_ in size_col], [size_lab[t_].replace(" tiles", "") for t_ in size_col],
                   colors=[size_col[t_] for t_ in size_col])
ax.plot([], [], "-", color="#6B6B6B", lw=1.2, label="no damping")
ax.plot([], [], "--", color="#6B6B6B", lw=1.0, label="damping 0.5 per second")
ax.set_xlim(0, 9.6); ax.set_ylim(0, 25)
ax.set_xticks([0, 2, 4, 6, 8])
ax.set_xlabel("Time (s)")
ax.set_ylabel("Mean-square error inside / on walls")
ax.set_title("Trapped coder error grows with time")
ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.2)
panel_letter(ax, "c")

# (d) achieved against target error of the rule
ax = axs[1, 1]
lim = np.array([4e-5, 2.5e-2])
ax.plot(lim * 100, lim * 100, color="#000000", lw=0.8, ls="--", zorder=1)
ax.text(0.0052, 0.0064, "achieved = target", rotation=38, rotation_mode="anchor", fontsize=7, color="#6B6B6B", ha="left", va="bottom")
for tname, off in (("200x200", 0.80), ("400x400", 1.0), ("1600x1200", 1.25)):
    g = des[des.tiling == tname]
    ax.plot(g.target * 100 * off, g.Eu_int * 100, size_mk[tname], color=size_col[tname], ms=5.5, ls="none", zorder=3, label=size_lab[tname])
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim * 100); ax.set_ylim(lim * 100)
ax.set_xticks([0.01, 0.1, 1.0]); ax.set_xticklabels(["0.01", "0.1", "1"]); ax.minorticks_off()
ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.set_xlabel("Target displacement error (%)")
ax.set_ylabel("Achieved error inside tiles (%)")
ax.set_title("The rule met eight of nine targets")
ax.legend(loc="lower right", handlelength=1.2, borderaxespad=0.2)
panel_letter(ax, "d")

# Shows: Tile size study, four panels: compression ratio against area per wall length with formula line; error amplification against tile width; its growth in time with and without damping; achieved against target error for three tile sizes.
# Methods:
# 1. 2D SH basin model, rupture A; the region of 3.2 km by 1.2 km (or its top 400 m or 200 m) is cut into tiles that share walls.
# 2. Walls keep every 4th node and every 32nd step; other wall nodes come from fitted interpolation weights; stored values are coded with ZFP at tolerance 1e-3.
# 3. Panel a: raw size of three float32 fields over coded wall bytes for 16 tilings; the line is 3 x (32/10) x 32 x 4 x l/h.
# 4. Panels b and c: the error field is marched with one wall error component on the walls; ratios are rms error at interior nodes over rms error at wall nodes, whole 8 s record (b) or per one-second window (c).
# 5. Damping in panel c is mass-proportional at 0.5 per second, with its own reference run.
# 6. Panel d: stored nodes and ZFP tolerance are tightened on the walls until the budgets of the rule are met, then all tiles are restored; markers are offset sideways for visibility.
fig.savefig("fig4_tile_size.png")
check_figure(fig, "fig4_tile_size.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ── cell 87 · run_vtzgygx976pafgy69zac0mc8xq · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.7))
fig.subplots_adjust(left=0.085, right=0.975, top=0.94, bottom=0.085, wspace=0.30, hspace=0.42)

# (a) compression ratio against area per stored wall length
ax = axs[0, 0]
ax.plot(ell_line, 3 * (32 / 10.0) * 32 * 4 * ell_line / 5.0, color="#000000", lw=0.8, ls="--", zorder=1, label="formula, 10 bits per value")
for fam, (mk, col, lab) in fam_style.items():
    g = sa[sa.family == fam]
    ax.plot(g.ell_m, g.ratio, mk, ms=5, mfc=col if fam != "s200" else "white", mec=col, mew=1.0, ls="none", zorder=3, label=lab)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(40, 800); ax.set_ylim(8e3, 3e5)
ax.set_xticks([50, 100, 200, 400, 800]); ax.set_xticklabels(["50", "100", "200", "400", "800"]); ax.minorticks_off()
ax.set_yticks([1e4, 3e4, 1e5, 3e5]); ax.set_yticklabels(["10k", "30k", "100k", "300k"])
ax.set_xlabel("Restored area per metre of stored wall (m)")
ax.set_ylabel("Compression ratio")
ax.set_title("Storage follows the wall length")
ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
panel_letter(ax, "a")

# (b) amplification against tile width
ax = axs[0, 1]
ax.plot(widths, rule_b, color="#6B6B6B", lw=1.0, ls="--", zorder=1, label="estimate for white noise")
ax.plot(widths, g6.rho_u, "o-", color="#6B6B6B", ms=4.5, lw=1.0, zorder=3, label="white noise on stored values")
ax.plot(widths, g2.rho_u, "s-", color="#D55E00", ms=4.5, lw=1.2, zorder=4, label="ZFP coder error")
ax.plot(widths, g1.rho_u, "^-", color="#007A5A", ms=5, lw=1.0, zorder=3, label="interpolation error")
ax.set_xscale("log"); ax.set_xlim(80, 4000); ax.set_ylim(0, 6.2)
ax.set_xticks(widths); ax.set_xticklabels(["0.1", "0.2", "0.4", "0.8", "1.6", "3.2"]); ax.minorticks_off()
ax.set_xlabel("Tile width (km)")
ax.set_ylabel("Error inside tiles / error on walls")
ax.set_title("Smaller tiles amplify wall error more")
ax.legend(loc="upper right", handlelength=2.0, borderaxespad=0.2)
panel_letter(ax, "b")

# (c) growth in time, with and without damping
ax = axs[1, 0]
for tname in ("200x200", "400x400", "1600x1200"):
    ax.plot(tt, np.asarray(g2.loc[tname, "rho2_u_w"], float), size_mk[tname] + "-", color=size_col[tname], ms=4, lw=1.2, zorder=3)
    ax.plot(tt, np.asarray(gd.loc[tname, "rho2_u_w"], float), size_mk[tname] + "--", color=size_col[tname], ms=4, lw=1.0, mfc="white", zorder=3)
end_of_line_labels(ax, [tt] * 3, [np.asarray(g2.loc[t_, "rho2_u_w"], float) for t_ in size_col], [size_lab[t_].replace(" tiles", "") for t_ in size_col],
                   colors=[size_col[t_] for t_ in size_col])
ax.plot([], [], "-", color="#6B6B6B", lw=1.2, label="no damping")
ax.plot([], [], "--", color="#6B6B6B", lw=1.0, label="damping 0.5 per second")
ax.set_xlim(0, 9.6); ax.set_ylim(0, 25)
ax.set_xticks([0, 2, 4, 6, 8])
ax.set_xlabel("Time (s)")
ax.set_ylabel("Mean-square error inside / on walls")
ax.set_title("Trapped coder error grows unless damped")
ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.2)
panel_letter(ax, "c")

# (d) achieved against target error of the rule
ax = axs[1, 1]
ax.plot(lim * 100, lim * 100, color="#000000", lw=0.8, ls="--", zorder=1, label="achieved = target")
for tname, off in (("200x200", 0.80), ("400x400", 1.0), ("1600x1200", 1.25)):
    g = des[des.tiling == tname]
    ax.plot(g.target * 100 * off, g.Eu_int * 100, size_mk[tname], color=size_col[tname], ms=5.5, ls="none", zorder=3, label=size_lab[tname])
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim * 100); ax.set_ylim(lim * 100)
ax.set_xticks([0.01, 0.1, 1.0]); ax.set_xticklabels(["0.01", "0.1", "1"]); ax.minorticks_off()
ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.set_xlabel("Target displacement error (%)")
ax.set_ylabel("Achieved error inside tiles (%)")
ax.set_title("The rule met eight of nine targets")
ax.legend(loc="upper left", handlelength=1.8, borderaxespad=0.2)
panel_letter(ax, "d")

# Shows: Tile size study, four panels: compression ratio against area per wall length with formula line; error amplification against tile width; its growth in time with and without damping; achieved against target error for three tile sizes.
# Changed: legends of panels a and d moved off the data, the diagonal of panel d named in its legend, title of panel c says that damping stops the growth.
# Methods:
# 1. 2D SH basin model, rupture A; the region of 3.2 km by 1.2 km (or its top 400 m or 200 m) is cut into tiles that share walls.
# 2. Walls keep every 4th node and every 32nd step; other wall nodes come from fitted interpolation weights; stored values are coded with ZFP at tolerance 1e-3.
# 3. Panel a: raw size of three float32 fields over coded wall bytes for 16 tilings; the line is 3 x (32/10) x 32 x 4 x l/h.
# 4. Panels b and c: the error field is marched with one wall error component on the walls; ratios are rms error at interior nodes over rms error at wall nodes, whole 8 s record (b) or per one-second window (c).
# 5. Damping in panel c is mass-proportional at 0.5 per second, with its own reference run.
# 6. Panel d: stored nodes and ZFP tolerance are tightened on the walls until the budgets of the rule are met, then all tiles are restored; markers are offset sideways for visibility.
fig.savefig("fig4_tile_size.png")
check_figure(fig, "fig4_tile_size.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ── cell 88 · run_g7xz34jtgjftn7shz46qzgfw1y · succeeded ────────────────────────────────────────────
out_dir = os.getcwd()
print("cells save in:", os.path.relpath(out_dir, os.environ["CS_WORKDIR"]))
# 1. storage table
st.to_csv("mp1_tile_storage.csv", index=False)
# 2. every restore case with region-wide errors and the growth per one-second window
def with_growth(df, G):
    g = G.set_index(["family", "tiling", "kind"]) if G is not None and len(G) else None
    rows = []
    for _, r in df.iterrows():
        d = {k: r[k] for k in ["job", "name", "family", "tiling", "kind", "direct", "n_tiles", "wall_per_area", "Eu_wall", "Eu_int", "Ev_wall", "Ev_int",
                               "Ea_wall", "Ea_int", "rho_u", "rho_a", "pgv_med", "pgv_p95", "pgv_max", "pga_med", "pga_p95", "pga_max", "psa_med", "psa_p95", "psa_max"]}
        P, A = perim_inj(r["family"], r["tiling"]); d["feeding_wall_per_area"] = P / A
        for w in range(8):
            ei, ew = r[f"eu_int_abs_w{w}"] / r["n_int"], r[f"eu_wall_abs_w{w}"] / r["n_wall"]
            d[f"rho2_u_s{w}"] = ei / ew if ew > 0 else np.nan
        rows.append(d)
    return pd.DataFrame(rows)
c7r = c7.reset_index()
allc = pd.concat([with_growth(x, None) for x in (cases, c6, c7r, cD.assign(job="DQ"), c8)], ignore_index=True)
allc["damping_per_s"] = np.where(allc.job == "DQ", 0.5, 0.0)
allc.to_csv("mp1_tile_cases.csv", index=False)
des.to_csv("mp1_tile_rule_designs.csv", index=False)
slab.to_csv("mp1_tile_sims44_57.csv", index=False)
print(len(st), len(allc), len(des), len(slab))
# tables for the memo
sf = st[(st.family == "full") & (st.interp == "fit") & (st.p == 4) & (st.tol == 1e-3)]
print(sf[["tiling", "n_tiles", "ell_m", "bits_per_value", "ratio", "ratio_formula", "ratio_with_weights", "wall_err_u"]].to_string(float_format=lambda v: f"{v:.5g}"))
i1 = cases[(cases.job == "P1") & (cases.kind == "fit4")].set_index("tiling"); z1 = cases[(cases.job == "P2") & (cases.kind == "zfp_fit4")].set_index("tiling")
print("tiling | wall interp | wall coder | interior interp | interior coder | combined interior | acceleration combined")
for tname in order:
    comb = np.hypot(i1.loc[tname, "Eu_int"], z1.loc[tname, "Eu_int"]); comba = np.hypot(i1.loc[tname, "Ea_int"], z1.loc[tname, "Ea_int"])
    print(f"  {tname:>10s} {i1.loc[tname,'Eu_wall']:.2e} {z1.loc[tname,'Eu_wall']:.2e} | {i1.loc[tname,'Eu_int']:.2e} {z1.loc[tname,'Eu_int']:.2e} | {comb:.2e} | acc {comba:.2e}")
print(cases[cases.kind.isin(["full_fit4"])][["tiling", "Eu_int", "Ea_int", "pgv_med", "pgv_max", "psa_max"]].to_string())
print("weights share of stored bytes, 10 s record:", ((2 * sf.weight_values) / (sf.bytes + 2 * sf.weight_values)).round(3).tolist())

# ── cell 89 · run_cdv2qm8z5sdn0mtx2mc2zyxphp · succeeded ────────────────────────────────────────────
import time
t0 = time.time()
ctxA = SW.load_ctx("A")
layF, HfF = SW.family_layout(ctxA, "full")
momF = T.line_moments(layF, [(ctxA["V"], HfF)])
fit4 = T.fit_layout(layF, [(ctxA["V"], HfF)], 4)
keys_all = list(momF.keys())
e_full = T.fit_error(momF, fit4, keys_all)
print(f"fitted weights at full precision: wall interpolation error {e_full:.4e} ({time.time() - t0:.0f} s)")
wmax_seen = max(float(np.abs(fit4[k][1]).max()) for k in keys_all)
print("largest weight magnitude:", round(wmax_seen, 3), " weights per line example:", fit4[keys_all[0]][1].shape)
for bits_w in (16, 12, 10, 8):
    step = 2.0 * 2.5 / 2 ** bits_w                      # uniform quantiser over [-2.5, 2.5]
    fq = {k: (v[0], np.round(v[1] / step) * step, v[2]) for k, v in fit4.items()}
    print(f"  weights at {bits_w} bits: wall interpolation error {T.fit_error(momF, fq, keys_all):.4e}")

# ── cell 90 · run_qdr72s2hhg117tnrhak0xqbyh8 · succeeded ────────────────────────────────────────────
need = ["cases", "c6", "c7", "cD", "c8", "with_growth", "perim_inj", "TA", "SW", "st", "des", "slab", "np", "pd", "os"]
missing = [n for n in need if n not in globals()]
print("missing:", missing)
if not missing:
    c9, t9, m9 = TA.load_sweeps(("P9",))
    print(c9[["job", "name", "family", "tiling", "kind", "direct", "n_tiles", "Eu_wall", "Eu_int", "rho_u"]].to_string())
    c7r = c7.reset_index()
    allc = pd.concat([with_growth(x, None) for x in (cases, c6, c7r, cD.assign(job="DQ"), c8, c9)], ignore_index=True)
    allc["damping_per_s"] = np.where(allc.job == "DQ", 0.5, 0.0)
    allc.to_csv("mp1_tile_cases.csv", index=False)
    print(len(allc), "rows written;", allc.job.value_counts().to_dict())

# ── cell 91 · run_a5bd9annqz9dsadegpg352x2pj · cancelled — left out: it did not succeed, so a re-run skips it ──

# ── cell 92 · run_w003r2kapd0gs4913qkhhjbq30 · succeeded ────────────────────────────────────────────
import json, os
import numpy as np, pandas as pd
MLD = os.path.join(os.environ["CS_WORKDIR"], ".cache", "mp1ml")
J = lambda f: json.load(open(os.path.join(MLD, f)))
cl, cs, ct = J("coder_linear.json"), J("coder_lstm.json"), J("coder_tcn.json")
rd = {
    "plain quantisation + entropy code": [(r["delta"] / np.sqrt(12.0), r["pcm_entropy_bits"]) for r in cl["rows"]],
    "ZFP (actual bytes)": [(r["err"], r["bits"]) for r in cl["zfp"]],
    "DCT + entropy code": [(r["err"], r["bits"]) for r in cl["dct"]],
    "linear prediction in time": [(r["linear_time"]["err"], r["linear_time"]["bits"]) for r in cl["rows"]],
    "linear prediction in space and time": [(r["linear_spacetime"]["err"], r["linear_spacetime"]["bits"]) for r in cl["rows"]],
    "LSTM predictor": [(r["lstm"]["err"], r["lstm"]["bits"]) for r in cs["rows"]],
    "dilated 1D CNN predictor": [(r["tcn"]["err"], r["tcn"]["bits"]) for r in ct["rows"]],
}
def bits_at(pts, e):
    pts = sorted(pts)                                  # by error
    x = np.log10([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    i = int(np.clip(np.searchsorted(x, np.log10(e)) - 1, 0, len(x) - 2))
    return float(y[i] + (y[i + 1] - y[i]) * (np.log10(e) - x[i]) / (x[i + 1] - x[i]))
rows = []
for name, pts in rd.items():
    r = dict(coder=name, n_points=len(pts))
    for e in (1e-3, 1e-4):
        r[f"bits_at_{e:g}"] = bits_at(pts, e)
    rows.append(r)
ctab = pd.DataFrame(rows)
for e in ("0.001", "0.0001"):
    z = ctab.loc[ctab.coder == "ZFP (actual bytes)", f"bits_at_{e}"].iloc[0]
    l = ctab.loc[ctab.coder == "linear prediction in space and time", f"bits_at_{e}"].iloc[0]
    ctab[f"zfp_over_this_{e}"] = z / ctab[f"bits_at_{e}"]
    ctab[f"saving_vs_linear_st_{e}"] = 1 - ctab[f"bits_at_{e}"] / l
print(ctab.to_string(float_format=lambda v: f"{v:.3f}"))
print("measured points:")
for name, pts in rd.items():
    print(f"  {name:38s}", "  ".join(f"{b:.2f} bits at {e:.2e}" for e, b in pts))
print("parameters: LSTM", cs["rows"][0]["lstm"]["n_params"], " CNN", ct["rows"][0]["tcn"]["n_params"], " traces train/test", cl["n_train"], cl["n_test"], " samples per trace", cl["K"])

# ── cell 93 · run_xkqvmz5datyg7jkkmgnm4s6xgh · succeeded ────────────────────────────────────────────
import importlib
ML = importlib.reload(ML)
lay_m, m_m = ML.layout()
lines_m = ML.bench_lines(lay_m)
dsm = dict(np.load(os.path.join(MLD, "m2_dataset.npz")))
eps_m = float(dsm["eps"])
keys_m = [k for k, _, _ in lines_m]
train_line = np.array([(k[1] % 2 == 0) for k in keys_m])
held = (~train_line)[dsm["line"]] & dsm["ev"]
trn = train_line[dsm["line"]] & dsm["ev"]
nrg = dsm["energy"]
def m2_errs(w, sel, sel_lines, test=True):
    Css, cst, ctt, col = (dsm["Css_t"], dsm["cst_t"], dsm["ctt_t"], 1) if test else (dsm["Css"], dsm["cst"], dsm["ctt"], 0)
    q = np.clip(np.einsum("ti,tij,tj->t", w, Css, w) - 2 * (w * cst).sum(1) + ctt, 0, None)
    return float(np.sqrt(q[sel].sum() / nrg[sel_lines, col].sum())), float(np.median(np.sqrt(q[sel] / ctt[sel]))), q
dg = np.einsum("tii->ti", dsm["Css"])
w_ridge = np.linalg.solve(dsm["Css"] + (eps_m ** 2 * dg + 1e-14 * dg.max(1, keepdims=True))[:, :, None] * np.eye(12)[None], dsm["cst"][:, :, None])[:, :, 0]
first = {li: int(np.argmax(dsm["line"] == li)) for li in range(len(keys_m))}
count = {li: int((dsm["line"] == li).sum()) for li in range(len(keys_m))}
def copy_weights(mode):
    w = w_ridge.copy()
    for li, k in enumerate(keys_m):
        if train_line[li]:
            continue
        nbs = [lj for lj in (li - 1, li + 1) if 0 <= lj < len(keys_m) and keys_m[lj][0] == k[0] and train_line[lj] and count[lj] == count[li]]
        if mode == "one":
            nbs = nbs[:1]
        w[first[li]: first[li] + count[li]] = np.mean([w_ridge[first[lj]: first[lj] + count[lj]] for lj in nbs], 0)
    return w
print("lines:", len(keys_m), "training", int(train_line.sum()), "held-out", int((~train_line).sum()), "| interpolated nodes evaluated: training", int(trn.sum()), "held-out", int(held.sum()))
print("held-out lines, new ruptures: rms error over the lines | median node error")
for name, w in (("band-limited (sinc)", dsm["base"]), ("copied from one adjacent wall", copy_weights("one")), ("mean of the adjacent walls' weights", copy_weights("both")), ("fitted on the wall itself (ridge)", w_ridge)):
    a = m2_errs(w, held, ~train_line); b = m2_errs(w, trn, train_line)
    print(f"  {name:36s} held-out {a[0]:.3e} | {a[1]:.3e}    training lines {b[0]:.3e} | {b[1]:.3e}")
# where does the error energy sit: share of the held-out error energy of sinc in the worst 10% of nodes; depth of those nodes
q_s = m2_errs(dsm["base"], held, ~train_line)[2]; q_r = m2_errs(w_ridge, held, ~train_line)[2]
o = np.argsort(q_s[held])[::-1]
print("share of the sinc error energy in the worst 10% of held-out nodes:", round(float(q_s[held][o[: len(o) // 10]].sum() / q_s[held].sum()), 3))
vert = np.array([keys_m[l][0] == "v" for l in dsm["line"]])
for nm, sel in (("vertical walls", held & vert), ("horizontal walls", held & ~vert)):
    den = nrg[~train_line, 1].sum()
    print(f"  {nm}: {int(sel.sum())} nodes, sinc error energy share {q_s[sel].sum() / q_s[held].sum():.3f}, ridge share {q_r[sel].sum() / q_r[held].sum():.3f}")

# ── cell 94 · run_9n75q0gw412wbzfk2a9g6k2nzd · succeeded ────────────────────────────────────────────
m1 = J("m1_results.json"); rs = J("restore_results.json"); sr = J("siren_wall.json"); m2a = J("m2_results.json")
def build_ml_table():
    rows = []
    def add(model, method, setting, fitted_on, tested_on, metric, value, unit):
        rows.append(dict(model=model, method=method, setting=setting, fitted_on=fitted_on, tested_on=tested_on, metric=metric, value=float(value), unit=unit))
    fit_name = {"-": "nothing", "AB": "ruptures A and B", "train18": "18 ruptures", "C": "rupture C"}
    for r in m1:
        sp = {2: "every 2nd node (10 m)", 4: "every 4th node (20 m)", 8: "every 8th node (40 m)"}.get(r["param"], f"adaptive, tolerance {r['param']:g}")
        for t, tn in (("C", "rupture C"), ("test_random", "4 new random ruptures")):
            add("1 fitted interpolation", r["method"], sp, fit_name[r["trained_on"]], tn, "wall displacement error", r[f"err_u_{t}"], "relative rms")
            add("1 fitted interpolation", r["method"], sp, fit_name[r["trained_on"]], tn, "wall acceleration error", r[f"err_a_{t}"], "relative rms")
        add("1 fitted interpolation", r["method"], sp, fit_name[r["trained_on"]], "-", "stored share of wall nodes", r["stored_fraction"], "fraction")
    for res, tag in [(m2a, "first training: loss per node, rate 2e-3, batches of 1024")] + [(J(f), t) for f, t in (("m2b_energy_results.json", "second training: energy loss, all nodes per step"), ("m2b_log_results.json", "second training: loss per node, all nodes per step")) if os.path.exists(os.path.join(MLD, f))]:
        for row in res["rows"]:
            for k, v in row.items():
                if k in ("lines", "n_nodes"):
                    continue
                name = k.split("_")[0]
                meth = {"sinc": "band-limited", "ridge": "fitted on the wall itself", "cnn": "1D CNN from the velocity model", "copy": "copied from the adjacent training walls"}[name]
                tested = ("18 fitting ruptures" if "train_scen" in k else "5 ruptures kept out") + ", " + row["lines"].replace("lines", "walls")
                add("2 CNN weights from the velocity model", meth, tag if name == "cnn" else "every 4th node (20 m)", "19 training walls, 18 ruptures" if name == "cnn" else ("the wall, 18 ruptures" if name == "ridge" else ("adjacent walls, 18 ruptures" if name == "copy" else "nothing")),
                    tested, "median node displacement error" if k.endswith("median_node") else "wall displacement error", v, "relative rms")
    for name, pts in rd.items():
        mdl = "3 LSTM coder" if name.startswith("LSTM") else ("4 dilated 1D CNN coder" if name.startswith("dilated") else "3-4 reference coders")
        for e, b in pts:
            add(mdl, name, f"measured point at error {e:.3e}", "18 ruptures" if ("prediction" in name or "predictor" in name) else "nothing", "5 ruptures kept out", "bits per stored sample", b, "bits")
        for e in (1e-3, 1e-4):
            add(mdl, name, f"brought to error {e:g}", "18 ruptures" if ("prediction" in name or "predictor" in name) else "nothing", "5 ruptures kept out", "bits per stored sample", bits_at(pts, e), "bits")
    add("3 LSTM coder", "LSTM predictor", "size", "-", "-", "parameters", cs["rows"][0]["lstm"]["n_params"], "count")
    add("4 dilated 1D CNN coder", "dilated 1D CNN predictor", "size", "-", "-", "parameters", ct["rows"][0]["tcn"]["n_params"], "count")
    for r in sr["rows"]:
        add("5 neural field of a wall sheet", "SIREN", f"width {r['width']}, {r['params']} parameters", "the sheet itself", "the sheet itself", "stored bytes", r["bytes_f32"], "bytes")
        add("5 neural field of a wall sheet", "SIREN", f"width {r['width']}, {r['params']} parameters", "the sheet itself", "the sheet itself", "sheet error", r["err"], "relative rms")
    for r in sr["stored_nodes"]:
        add("5 neural field of a wall sheet", "every 4th node, ZFP, fitted weights", f"ZFP tolerance {r['tol']:g}", "the sheet itself", "the sheet itself", "stored bytes with weights", r["bytes"] + r["weights_bytes"], "bytes")
        add("5 neural field of a wall sheet", "every 4th node, ZFP, fitted weights", f"ZFP tolerance {r['tol']:g}", "the sheet itself", "the sheet itself", "sheet error", r["err"], "relative rms")
    add("5 neural field of a wall sheet", "raw sheet", "single precision", "-", "-", "stored bytes", sr["values"] * 4, "bytes")
    for r in rs["rows"]:
        for meth, lab in (("linear", "linear filter, +-0.8 s"), ("cnn", "1D CNN"), ("lstm", "LSTM"), ("linear+cnn", "linear filter + 1D CNN"), ("linear+lstm", "linear filter + LSTM")):
            add("6 learned site restore", lab, f"{rs['channels']} wall traces, window of {rs['window']} samples", f"{r['n_train']} ruptures", "5 ruptures kept out", "site displacement error", r[meth]["test"], "relative rms")
    for r in rs["window_scan"]:
        add("6 learned site restore", f"linear filter, +-{r['seconds']:g} s", f"{rs['channels']} wall traces", "18 ruptures", "5 ruptures kept out", "site displacement error", r["test"], "relative rms")
    return pd.DataFrame(rows)
mlt = build_ml_table()
mlt.to_csv("mp1_ml_results.csv", index=False)
print(len(mlt), "rows;", mlt.model.value_counts().to_dict())
k = mlt[(mlt.model.str.startswith("1")) & (mlt.metric == "wall displacement error") & (mlt.tested_on == "4 new random ruptures")]
print(k[["method", "setting", "fitted_on", "value"]].to_string())
print("M1 stored shares:", sorted(set(round(v, 4) for v in mlt[(mlt.metric == "stored share of wall nodes")].value)))

# ── cell 95 · run_kx8km717tcvh0ht6rayjx209ft · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

GREY, BLUE, ORANGE = "#6B6B6B", "#1F6FB2", "#C85200"
pctfmt = FuncFormatter(lambda v, _: f"{v:g}")

def m2_panel_rows():
    """Rows of the weight-prediction panel: (label, error in %, colour, marker, filled)."""
    held_a = m2a["rows"][1]
    rows = [("weights of the adjacent walls", 100 * m2_errs(copy_weights("both"), held, ~train_line)[0], BLUE, "s", False),
            ("band-limited interpolation", 100 * held_a["sinc_test_scen"], GREY, "o", True)]
    fe, fl = os.path.join(MLD, "m2b_energy_results.json"), os.path.join(MLD, "m2b_log_results.json")
    if os.path.exists(fl):
        rows.append(("1D CNN, trained on log error per node", 100 * json.load(open(fl))["rows"][1]["cnn_test_scen"], ORANGE, "D", False))
    else:
        rows.append(("1D CNN, trained on log error per node", 100 * held_a["cnn_test_scen"], ORANGE, "D", False))
    if os.path.exists(fe):
        rows.append(("1D CNN, trained on error energy", 100 * json.load(open(fe))["rows"][1]["cnn_test_scen"], ORANGE, "D", True))
    rows.append(("weights fitted on the wall itself", 100 * held_a["ridge_test_scen"], BLUE, "s", True))
    return rows

def draw_ml_figure(path, changed=None):
    apply_figure_style()
    fig = plt.figure(figsize=(7.2, 8.3))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 0.9, 1.0], hspace=0.60, wspace=0.50, left=0.105, right=0.975, top=0.955, bottom=0.065)
    # a: interpolation error against stored share of wall nodes
    ax = fig.add_subplot(gs[0, 0])
    s = [r for r in m1 if r["method"] == "sinc, uniform"]
    fu = [r for r in m1 if r["method"] == "fitted, uniform" and r["trained_on"] == "train18"]
    fa = [r for r in m1 if r["method"] == "fitted, adaptive" and r["trained_on"] == "train18"]
    g = lambda rows, k: [100 * r[k] for r in rows]
    ax.plot(g(s, "stored_fraction"), g(s, "err_u_test_random"), "-o", color=GREY, ms=5, label="band-limited interpolation")
    ax.plot(g(fu, "stored_fraction"), g(fu, "err_u_test_random"), "--s", color=BLUE, mfc="white", ms=5, label="fitted weights, even spacing")
    ax.plot(g(fa, "stored_fraction"), g(fa, "err_u_test_random"), "-^", color=BLUE, ms=5, label="fitted weights, nodes chosen by the fit")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([12.5, 25, 50]); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(11.5, 58); ax.set_ylim(0.0012, 20)
    ax.set_xlabel("Wall nodes stored (%)"); ax.set_ylabel("Wall error on new ruptures (%)")
    ax.set_title("Fitted weights need fewer wall nodes")
    ax.legend(loc="lower left", handlelength=2.2)
    panel_letter(ax, "a")
    # b: weights predicted from the velocity model, on walls not used in training
    ax = fig.add_subplot(gs[0, 1])
    rows = m2_panel_rows()
    for i, (lab, v, col, mk, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0.03, v], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([v], [y], mk, color=col, mfc=col if filled else "white", ms=6, zorder=2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(pctfmt)
    ax.set_xlim(0.03, 8); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Wall error on walls not used in training (%)")
    ax.set_title("Weights predicted by a CNN do not transfer")
    ax.tick_params(axis="y", length=0)
    panel_letter(ax, "b", dx=-0.95)
    # c: coders at equal error
    ax = fig.add_subplot(gs[1, :])
    order_c = ["plain quantisation + entropy code", "ZFP (actual bytes)", "linear prediction in time", "DCT + entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    names_c = ["uniform quantiser and entropy code", "ZFP", "linear prediction in time", "cosine transform and entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    cols_c = [GREY, GREY, BLUE, GREY, BLUE, ORANGE, ORANGE]
    for i, (nm, col) in enumerate(zip(order_c, cols_c)):
        y = len(order_c) - 1 - i
        b3, b4 = bits_at(rd[nm], 1e-3), bits_at(rd[nm], 1e-4)
        ax.plot([b3, b4], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([b3], [y], "o", color=col, ms=6, zorder=2)
        ax.plot([b4], [y], "s", color=col, mfc="white", ms=6, zorder=2)
    ax.set_yticks(range(len(order_c))); ax.set_yticklabels(names_c[::-1])
    ax.set_xlim(0, 13.5); ax.set_ylim(-0.6, len(order_c) - 0.4)
    ax.set_xlabel("Bits per stored sample")
    ax.set_title("Prediction halves the bits of ZFP, and a 1D CNN saves 5 to 14% more")
    ax.tick_params(axis="y", length=0)
    hd = [Line2D([], [], marker="o", ls="", color="black", ms=6, label="at 0.1% trace error"),
          Line2D([], [], marker="s", ls="", color="black", mfc="white", ms=6, label="at 0.01% trace error"),
          Line2D([], [], marker="o", ls="", color=GREY, ms=6, label="nothing fitted"),
          Line2D([], [], marker="o", ls="", color=BLUE, ms=6, label="fitted linear model"),
          Line2D([], [], marker="o", ls="", color=ORANGE, ms=6, label="neural network")]
    ax.legend(handles=hd, loc="lower right", ncol=1)
    panel_letter(ax, "c", dx=-0.40)
    # d: neural field of one wall sheet against stored nodes
    ax = fig.add_subplot(gs[2, 0])
    ax.plot([r["bytes_f32"] / 1e3 for r in sr["rows"]], [100 * r["err"] for r in sr["rows"]], "-D", color=ORANGE, ms=5, label="neural field (SIREN)")
    ax.plot([(r["bytes"] + r["weights_bytes"]) / 1e3 for r in sr["stored_nodes"]], [100 * r["err"] for r in sr["stored_nodes"]], "-s", color=BLUE, ms=5,
            label="every 4th node, ZFP,\nfitted weights")
    raw_kb = sr["values"] * 4 / 1e3
    ax.axvline(raw_kb, color=GREY, ls=":", lw=1.2)
    ax.text(raw_kb * 0.92, 0.016, "raw sheet", ha="right", va="bottom", color=GREY, fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(pctfmt); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(1.6, 220); ax.set_ylim(0.012, 300)
    ax.set_xlabel("Stored bytes for one wall sheet (kB)"); ax.set_ylabel("Error of the rebuilt sheet (%)")
    ax.set_title("A neural field costs more than the raw sheet")
    ax.legend(loc="upper right")
    panel_letter(ax, "d")
    # e: learned restore of one site against the number of training ruptures
    ax = fig.add_subplot(gs[2, 1])
    nn = [r["n_train"] for r in rs["rows"]]
    ax.plot(nn, [100 * r["lstm"]["test"] for r in rs["rows"]], "--D", color=ORANGE, mfc="white", ms=5, label="LSTM")
    ax.plot(nn, [100 * r["cnn"]["test"] for r in rs["rows"]], "-D", color=ORANGE, ms=5, label="1D CNN")
    ax.plot(nn, [100 * r["linear"]["test"] for r in rs["rows"]], "-s", color=BLUE, ms=5, label="fitted linear filter")
    ax.axhspan(0.015, 0.029, color="black", alpha=0.35, lw=0)
    ax.text(3.6, 0.036, "exact kernel from one block solve", ha="left", va="bottom", fontsize=plt.rcParams["legend.fontsize"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(nn); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(3.4, 21.5); ax.set_ylim(0.008, 150)
    ax.set_xlabel("Ruptures used for training"); ax.set_ylabel("Site error on new ruptures (%)")
    ax.set_title("Learned site restore stays far from exact")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17))
    panel_letter(ax, "e")
    # Shows: Six models on wall data, five panels: wall error against stored nodes; wall error of predicted weights; bits per sample of seven coders; sheet error against bytes; site error against training ruptures. The 1D CNN coder needs 3.2 bits at 0.1% error, ZFP 7.3.
    # Methods:
    # 1. 23 ruptures were simulated on the 2D basin model; 18 were used for fitting and 5 were kept out for testing.
    # 2. Panel a: wall nodes not stored are rebuilt from the 12 nearest stored nodes with band-limited or fitted (ridge) weights; error is relative rms on 4 new ruptures.
    # 3. Panel b: weights of walls left out of training, taken from adjacent walls, from a 1D CNN that reads the velocity model, or fitted on the wall itself.
    # 4. Panel c: bits per stored sample of seven coders on the traces of the ruptures kept out, each brought to the same error by interpolation in log error; predictive and transform coders are ideal code lengths, ZFP is coded bytes.
    # 5. Panel d: a SIREN network fitted to one wall sheet of one rupture at four widths, against the same sheet as stored nodes with ZFP and fitted weights.
    # 6. Panel e: displacement at one surface site predicted from 31 wall traces by a fitted linear filter, a 1D CNN and an LSTM; the band is the error with the exact reciprocity kernel.
    if changed:
        pass
    fig.savefig(path)
    out = check_figure(fig, path, final_width_in=7.2, min_pt=7)
    plt.close(fig)
    return out

print("panel b rows:", [(r[0], round(r[1], 4)) for r in m2_panel_rows()])
print("panel c values:", {nm: (round(bits_at(rd[nm], 1e-3), 2), round(bits_at(rd[nm], 1e-4), 2)) for nm in rd})
print("panel d:", [(r["bytes_f32"] / 1e3, round(100 * r["err"], 3)) for r in sr["rows"]], [((r["bytes"] + r["weights_bytes"]) / 1e3, round(100 * r["err"], 4)) for r in sr["stored_nodes"]], "raw kB", sr["values"] * 4 / 1e3)
print("panel e:", [(r["n_train"], round(100 * r["linear"]["test"], 2), round(100 * r["cnn"]["test"], 1), round(100 * r["lstm"]["test"], 1)) for r in rs["rows"]])
res_fig = draw_ml_figure(os.path.join(os.environ["CS_WORKDIR"], ".cache", "fig5_draft.png"))
print(res_fig)

# ── cell 96 · run_2qmfpmr65wfepka1064pz65m8r · succeeded ────────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

GREY, BLUE, ORANGE = "#6B6B6B", "#1F6FB2", "#C85200"
pctfmt = FuncFormatter(lambda v, _: f"{v:g}")

def draw_ml_figure(path):
    apply_figure_style()
    small = plt.rcParams["legend.fontsize"]
    fig = plt.figure(figsize=(7.2, 8.3))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 0.9, 1.0], hspace=0.60, wspace=0.42, left=0.105, right=0.975, top=0.955, bottom=0.065)
    # a: interpolation error against stored share of wall nodes
    ax = fig.add_subplot(gs[0, 0])
    s = [r for r in m1 if r["method"] == "sinc, uniform"]
    fu = [r for r in m1 if r["method"] == "fitted, uniform" and r["trained_on"] == "train18"]
    fa = [r for r in m1 if r["method"] == "fitted, adaptive" and r["trained_on"] == "train18"]
    g = lambda rows, k: [100 * r[k] for r in rows]
    ax.plot(g(s, "stored_fraction"), g(s, "err_u_test_random"), "-o", color=GREY, ms=5, label="band-limited")
    ax.plot(g(fu, "stored_fraction"), g(fu, "err_u_test_random"), "--s", color=BLUE, mfc="white", ms=5, label="fitted, even spacing")
    ax.plot(g(fa, "stored_fraction"), g(fa, "err_u_test_random"), "-^", color=BLUE, ms=5, label="fitted, chosen nodes")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([12.5, 25, 50]); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(11.5, 62); ax.set_ylim(0.002, 30)
    ax.set_xlabel("Wall nodes stored (%)"); ax.set_ylabel("Wall error on new ruptures (%)")
    ax.set_title("Fitted weights need fewer wall nodes")
    ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.1)
    panel_letter(ax, "a")
    # b: weights predicted from the velocity model, on walls not used in training
    ax = fig.add_subplot(gs[0, 1])
    rows = m2_panel_rows()
    for i, (lab, v, col, mk, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0.03, v], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([v], [y], mk, color=col, mfc=col if filled else "white", ms=6, zorder=2)
        ax.text(0.034, y + 0.16, lab, ha="left", va="bottom", fontsize=small)
    ax.set_yticks([])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(pctfmt)
    ax.set_xlim(0.03, 8); ax.set_ylim(-0.45, len(rows) - 0.25)
    ax.set_xlabel("Wall error on walls not used in training (%)")
    ax.set_title("Weights predicted by a CNN do not transfer")
    panel_letter(ax, "b", dx=-0.08)
    # c: coders at equal error
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[0.24, 0.76], wspace=0.0)
    ax = fig.add_subplot(sub[0, 1])
    order_c = ["plain quantisation + entropy code", "ZFP (actual bytes)", "linear prediction in time", "DCT + entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    names_c = ["uniform quantiser and entropy code", "ZFP", "linear prediction in time", "cosine transform and entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    cols_c = [GREY, GREY, BLUE, GREY, BLUE, ORANGE, ORANGE]
    for i, (nm, col) in enumerate(zip(order_c, cols_c)):
        y = len(order_c) - 1 - i
        b3, b4 = bits_at(rd[nm], 1e-3), bits_at(rd[nm], 1e-4)
        ax.plot([b3, b4], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([b3], [y], "o", color=col, ms=6, zorder=2)
        ax.plot([b4], [y], "s", color=col, mfc="white", ms=6, zorder=2)
    ax.set_yticks(range(len(order_c))); ax.set_yticklabels(names_c[::-1], fontsize=small)
    ax.set_xlim(0, 13.5); ax.set_ylim(-0.6, len(order_c) - 0.4)
    ax.set_xlabel("Bits per stored sample")
    ax.set_title("Prediction halves the bits of ZFP, and a 1D CNN saves 5 to 14% more")
    ax.tick_params(axis="y", length=0)
    hd = [Line2D([], [], marker="o", ls="", color="black", ms=6, label="at 0.1% trace error"),
          Line2D([], [], marker="s", ls="", color="black", mfc="white", ms=6, label="at 0.01% trace error"),
          Line2D([], [], marker="o", ls="", color=GREY, ms=6, label="nothing fitted"),
          Line2D([], [], marker="o", ls="", color=BLUE, ms=6, label="fitted linear model"),
          Line2D([], [], marker="o", ls="", color=ORANGE, ms=6, label="neural network")]
    ax.legend(handles=hd, loc="lower right", ncol=1)
    panel_letter(ax, "c", dx=-0.415)
    # d: neural field of one wall sheet against stored nodes
    ax = fig.add_subplot(gs[2, 0])
    ax.plot([r["bytes_f32"] / 1e3 for r in sr["rows"]], [100 * r["err"] for r in sr["rows"]], "-D", color=ORANGE, ms=5)
    ax.plot([(r["bytes"] + r["weights_bytes"]) / 1e3 for r in sr["stored_nodes"]], [100 * r["err"] for r in sr["stored_nodes"]], "-s", color=BLUE, ms=5)
    raw_kb = sr["values"] * 4 / 1e3
    ax.axvline(raw_kb, color=GREY, ls=":", lw=1.2)
    ax.text(raw_kb * 0.90, 120, "raw sheet", ha="right", va="center", color=GREY, fontsize=small)
    ax.text(2.2, 7.0, "neural field", ha="left", va="center", color=ORANGE, fontsize=small)
    ax.text(3.0, 0.0075, "every 4th node, ZFP,\nfitted weights", ha="left", va="bottom", color=BLUE, fontsize=small)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(pctfmt); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(1.6, 220); ax.set_ylim(0.005, 300)
    ax.set_xlabel("Stored bytes for one wall sheet (kB)"); ax.set_ylabel("Error of the rebuilt sheet (%)")
    ax.set_title("A neural field costs more than the raw sheet")
    panel_letter(ax, "d")
    # e: learned restore of one site against the number of training ruptures
    ax = fig.add_subplot(gs[2, 1])
    nn = [r["n_train"] for r in rs["rows"]]
    ax.plot(nn, [100 * r["lstm"]["test"] for r in rs["rows"]], "--D", color=ORANGE, mfc="white", ms=5, label="LSTM")
    ax.plot(nn, [100 * r["cnn"]["test"] for r in rs["rows"]], "-D", color=ORANGE, ms=5, label="1D CNN")
    ax.plot(nn, [100 * r["linear"]["test"] for r in rs["rows"]], "-s", color=BLUE, ms=5, label="fitted linear filter")
    ax.axhspan(0.015, 0.029, color="black", alpha=0.35, lw=0)
    ax.text(3.6, 0.036, "exact kernel from one block solve", ha="left", va="bottom", fontsize=small)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(nn); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(3.4, 21.5); ax.set_ylim(0.008, 150)
    ax.set_xlabel("Ruptures used for training"); ax.set_ylabel("Site error on new ruptures (%)")
    ax.set_title("Learned site restore stays far from exact")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17))
    panel_letter(ax, "e")
    # Shows: Six models on wall data, five panels: wall error against stored nodes; wall error of predicted weights; bits per sample of seven coders; sheet error against bytes; site error against training ruptures. The 1D CNN coder needs 3.2 bits at 0.1% error, ZFP 7.3.
    # Methods:
    # 1. 23 ruptures were simulated on the 2D basin model; 18 were used for fitting and 5 were kept out for testing.
    # 2. Panel a: wall nodes not stored are rebuilt from the 12 nearest stored nodes with band-limited or fitted (ridge) weights; error is relative rms on 4 new ruptures.
    # 3. Panel b: weights for walls left out of training, taken from adjacent walls, from a 1D CNN that reads the velocity model, or fitted on the wall itself.
    # 4. Panel c: bits per stored sample of seven coders on the traces of the ruptures kept out, each brought to the same error by interpolation in log error; predictive and transform coders are ideal code lengths, ZFP is coded bytes.
    # 5. Panel d: a SIREN network fitted to one wall sheet of one rupture at four widths, against the same sheet as stored nodes with ZFP and fitted weights.
    # 6. Panel e: displacement at one surface site predicted from 31 wall traces by a fitted linear filter, a 1D CNN and an LSTM; the band is the error with the exact reciprocity kernel.
    fig.savefig(path)
    out = check_figure(fig, path, final_width_in=7.2, min_pt=7)
    plt.close(fig)
    return out

draw_ml_figure(os.path.join(os.environ["CS_WORKDIR"], ".cache", "fig5_draft.png"))

# ── cell 97 · run_8pz9j4277ssb9s3d3gf205t2rv · succeeded ────────────────────────────────────────────
import inspect, os, json, glob
names = ["draw_ml_figure", "m2_panel_rows", "build_ml_table", "mlt", "rd", "bits_at", "ctab", "m1", "rs", "sr", "m2a", "dsm", "copy_weights", "MLD", "J"]
print({n: (n in globals()) for n in names})
print(sorted(os.path.basename(p) for p in glob.glob(os.path.join(os.environ["CS_WORKDIR"], ".cache", "mp1ml", "*.json"))))
try:
    src = inspect.getsource(draw_ml_figure)
    print(len(src.splitlines()), "lines")
    print(src)
except Exception as e:
    print("no source:", repr(e))

# ── cell 98 · run_agxnys4wsp3zy39y6qyndzv81r · succeeded ────────────────────────────────────────────
import inspect
print(inspect.getsource(m2_panel_rows))
print(inspect.getsource(build_ml_table))

# ── cell 99 · run_xjfj6bxjeecx9v69vj0zgk4q3k · succeeded ────────────────────────────────────────────
def keys(d, depth=0, maxdepth=2, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            t = type(v).__name__
            s = "" if isinstance(v, (dict, list)) else f" = {v!r}"[:90]
            print(pre + f"{k}: {t}{s}" + (f" (len {len(v)})" if isinstance(v, (list, dict)) else ""))
            if depth < maxdepth and isinstance(v, dict):
                keys(v, depth + 1, maxdepth, pre + "    ")
            if depth < maxdepth and isinstance(v, list) and v and isinstance(v[0], dict):
                keys(v[0], depth + 1, maxdepth, pre + "    [0] ")
for f in ("coder_linear.json", "coder_lstm.json", "coder_tcn.json", "restore_results.json", "siren_wall.json", "m1_results.json", "m2_results.json"):
    print("=====", f)
    keys(J(f))

# ── cell 100 · run_mak5tq6fq40ct00ce741qg034c · succeeded ───────────────────────────────────────────
fe = os.path.join(MLD, "m2b_energy_results.json")
print("energy result saved:", os.path.exists(fe), "| log result saved:", os.path.exists(os.path.join(MLD, "m2b_log_results.json")))
m2b = J("m2b_energy_results.json")
print({k: v for k, v in m2b.items() if k != "rows"})
for row in m2b["rows"]:
    print(row["lines"], row["n_nodes"], {k: f"{100*v:.4f}%" for k, v in row.items() if k not in ("lines", "n_nodes")})
mlt = build_ml_table()
mlt.to_csv("mp1_ml_results.csv", index=False)
print(len(mlt), "rows;", mlt.model.value_counts().to_dict())
q = mlt[(mlt.model.str.startswith("2")) & (mlt.metric == "wall displacement error") & mlt.tested_on.str.startswith("5 ruptures")]
print(q[["method", "setting", "tested_on", "value"]].assign(value=lambda d: (100 * d.value).round(4)).to_string(index=False))
print("panel b rows:")
for r in m2_panel_rows():
    print("  ", r[0], f"{r[1]:.4f}%")

# ── cell 101 · run_cxxkwkrhc7kg0f2eyzzd2fp1h6 · succeeded ───────────────────────────────────────────
import os
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}

# the table of model 2 without the copied-weight rows on training walls (there the copy is the wall's own fit) and without repeated rows
_src = inspect.getsource(build_ml_table) if "copy_skip" not in globals() else None
if _src is not None:
    _src = _src.replace('if k in ("lines", "n_nodes"):', 'if k in ("lines", "n_nodes") or (k.startswith("copy") and row["lines"] == "training lines"):')
    _src = _src.replace("return pd.DataFrame(rows)", "return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)")
    exec(_src, globals()); copy_skip = True
mlt = build_ml_table()
mlt.to_csv("mp1_ml_results.csv", index=False)
print(len(mlt), "rows in mp1_ml_results.csv;", mlt.model.value_counts().to_dict())

def draw_ml_figure(path):
    apply_figure_style()
    small = plt.rcParams["legend.fontsize"]
    fig = plt.figure(figsize=(7.2, 8.3))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 0.9, 1.0], hspace=0.60, wspace=0.42, left=0.105, right=0.975, top=0.955, bottom=0.065)
    # a: interpolation error against stored share of wall nodes
    ax = fig.add_subplot(gs[0, 0])
    s = [r for r in m1 if r["method"] == "sinc, uniform"]
    fu = [r for r in m1 if r["method"] == "fitted, uniform" and r["trained_on"] == "train18"]
    fa = [r for r in m1 if r["method"] == "fitted, adaptive" and r["trained_on"] == "train18"]
    g = lambda rows, k: [100 * r[k] for r in rows]
    ax.plot(g(s, "stored_fraction"), g(s, "err_u_test_random"), "-o", color=GREY, ms=5, label="band-limited")
    ax.plot(g(fu, "stored_fraction"), g(fu, "err_u_test_random"), "--s", color=BLUE, mfc="white", ms=5, label="fitted, even spacing")
    ax.plot(g(fa, "stored_fraction"), g(fa, "err_u_test_random"), "-^", color=BLUE, ms=5, label="fitted, chosen nodes")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([12.5, 25, 50]); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(11.5, 62); ax.set_ylim(0.002, 30)
    ax.set_xlabel("Wall nodes stored (%)"); ax.set_ylabel("Wall error (%)")
    ax.set_title("Fitted weights need fewer wall nodes")
    ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.1)
    panel_letter(ax, "a")
    # b: weights predicted from the velocity model, on walls not used in training
    ax = fig.add_subplot(gs[0, 1])
    rows = m2_panel_rows()
    for i, (lab, v, col, mk, filled) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([0.03, v], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([v], [y], mk, color=col, mfc=col if filled else "white", ms=6, zorder=2)
        ax.text(0.034, y + 0.16, lab, ha="left", va="bottom", fontsize=small)
    ax.set_yticks([])
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(pctfmt)
    ax.set_xlim(0.03, 8); ax.set_ylim(-0.45, len(rows) - 0.25)
    ax.set_xlabel("Wall error on walls not used in training (%)")
    ax.set_title("Weights predicted by a CNN do not transfer")
    panel_letter(ax, "b", dx=-0.08)
    # c: coders at equal error
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[0.24, 0.76], wspace=0.0)
    ax = fig.add_subplot(sub[0, 1])
    order_c = ["plain quantisation + entropy code", "ZFP (actual bytes)", "linear prediction in time", "DCT + entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    names_c = ["uniform quantiser and entropy code", "ZFP", "linear prediction in time", "cosine transform and entropy code",
               "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"]
    cols_c = [GREY, GREY, BLUE, GREY, BLUE, ORANGE, ORANGE]
    for i, (nm, col) in enumerate(zip(order_c, cols_c)):
        y = len(order_c) - 1 - i
        b3, b4 = bits_at(rd[nm], 1e-3), bits_at(rd[nm], 1e-4)
        ax.plot([b3, b4], [y, y], color="#C8C8C8", lw=1, zorder=1)
        ax.plot([b3], [y], "o", color=col, ms=6, zorder=2)
        ax.plot([b4], [y], "s", color=col, mfc="white", ms=6, zorder=2)
    ax.set_yticks(range(len(order_c))); ax.set_yticklabels(names_c[::-1], fontsize=small)
    ax.set_xlim(0, 13.5); ax.set_ylim(-0.6, len(order_c) - 0.4)
    ax.set_xlabel("Bits per stored sample")
    ax.set_title("A fitted linear predictor gets most of the gain over ZFP")
    ax.tick_params(axis="y", length=0)
    hd = [Line2D([], [], marker="o", ls="", color="black", ms=6, label="at 0.1% trace error"),
          Line2D([], [], marker="s", ls="", color="black", mfc="white", ms=6, label="at 0.01% trace error"),
          Line2D([], [], marker="o", ls="", color=GREY, ms=6, label="nothing fitted"),
          Line2D([], [], marker="o", ls="", color=BLUE, ms=6, label="fitted linear model"),
          Line2D([], [], marker="o", ls="", color=ORANGE, ms=6, label="neural network")]
    ax.legend(handles=hd, loc="lower right", ncol=1)
    panel_letter(ax, "c", dx=-0.415)
    # d: neural field of one wall sheet against stored nodes
    ax = fig.add_subplot(gs[2, 0])
    ax.plot([r["bytes_f32"] / 1e3 for r in sr["rows"]], [100 * r["err"] for r in sr["rows"]], "-D", color=ORANGE, ms=5)
    ax.plot([(r["bytes"] + r["weights_bytes"]) / 1e3 for r in sr["stored_nodes"]], [100 * r["err"] for r in sr["stored_nodes"]], "-s", color=BLUE, ms=5)
    raw_kb = sr["values"] * 4 / 1e3
    ax.axvline(raw_kb, color=GREY, ls=":", lw=1.2)
    ax.text(raw_kb * 0.90, 120, "raw sheet", ha="right", va="center", color=GREY, fontsize=small)
    ax.text(2.2, 7.0, "neural field", ha="left", va="center", color=ORANGE, fontsize=small)
    ax.text(3.0, 0.0075, "every 4th node, ZFP,\nfitted weights", ha="left", va="bottom", color=BLUE, fontsize=small)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(pctfmt); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(1.6, 220); ax.set_ylim(0.005, 300)
    ax.set_xlabel("Stored bytes for one wall sheet (kB)"); ax.set_ylabel("Sheet error (%)")
    ax.set_title("A neural field costs more than the raw sheet")
    panel_letter(ax, "d")
    # e: learned restore of one site against the number of training ruptures
    ax = fig.add_subplot(gs[2, 1])
    nn = [r["n_train"] for r in rs["rows"]]
    ax.plot(nn, [100 * r["lstm"]["test"] for r in rs["rows"]], "--D", color=ORANGE, mfc="white", ms=5, label="LSTM")
    ax.plot(nn, [100 * r["cnn"]["test"] for r in rs["rows"]], "-D", color=ORANGE, ms=5, label="1D CNN")
    ax.plot(nn, [100 * r["linear"]["test"] for r in rs["rows"]], "-s", color=BLUE, ms=5, label="fitted linear filter")
    ax.axhspan(0.015, 0.029, color="black", alpha=0.35, lw=0)
    ax.text(3.6, 0.036, "exact kernel from one block solve", ha="left", va="bottom", fontsize=small)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(nn); ax.xaxis.set_major_formatter(pctfmt); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(pctfmt)
    ax.set_xlim(3.4, 21.5); ax.set_ylim(0.008, 150)
    ax.set_xlabel("Ruptures used for training"); ax.set_ylabel("Site error (%)")
    ax.set_title("Learned site restore stays far from exact")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17))
    panel_letter(ax, "e")
    # Shows: Six models on wall data, five panels: wall error vs stored nodes; wall error by source of weights; bits per sample of seven coders; sheet error vs bytes; site error vs training ruptures. At 0.1% error the 1D CNN coder needs 3.2 bits, ZFP 7.3.
    # Methods:
    # 1. 23 ruptures were simulated on the 2D basin model; 18 were used for fitting and 5 were kept out for testing. All errors are relative rms on ruptures kept out.
    # 2. Panel a: wall nodes not stored are rebuilt from the 12 nearest stored nodes with band-limited or fitted (ridge) weights, for even spacing and for nodes chosen by the fit.
    # 3. Panel b: weights for 18 walls left out of training, copied from adjacent walls, band-limited, predicted by a 1D CNN that reads the velocity model (two training losses), or fitted on the wall itself.
    # 4. Panel c: bits per stored sample of seven coders on the traces of the ruptures kept out, each brought to the same error by interpolation in log error; predictive and transform coders are ideal code lengths, ZFP is coded bytes.
    # 5. Panel d: a SIREN network fitted to one wall sheet of one rupture at four widths, against the same sheet as stored nodes with ZFP and fitted weights.
    # 6. Panel e: displacement at one surface site predicted from 31 wall traces by a fitted linear filter, a 1D CNN and an LSTM; the band is the error with the exact reciprocity kernel.
    fig.savefig(path)
    out = check_figure(fig, path, final_width_in=7.2, min_pt=7)
    plt.close(fig)
    return out

print(len("Six models on wall data, five panels: wall error vs stored nodes; wall error by source of weights; bits per sample of seven coders; sheet error vs bytes; site error vs training ruptures. At 0.1% error the 1D CNN coder needs 3.2 bits, ZFP 7.3."), "characters in the Shows line")
print("coder bits at 0.1% and 0.01%:", {k: (round(bits_at(v, 1e-3), 2), round(bits_at(v, 1e-4), 2)) for k, v in rd.items()})
res = draw_ml_figure("fig5_ml_models.png")
print(res)

# ── cell 102 · run_r6vhv7xhhjrfp26ew99f7s613a · succeeded ───────────────────────────────────────────
print("coder bits (3 decimals):")
for k, v in rd.items():
    print(f"  {k:38s} {bits_at(v, 1e-3):.3f}  {bits_at(v, 1e-4):.3f}")
lin3, lin4 = bits_at(rd["linear prediction in space and time"], 1e-3), bits_at(rd["linear prediction in space and time"], 1e-4)
z3, z4 = bits_at(rd["ZFP (actual bytes)"], 1e-3), bits_at(rd["ZFP (actual bytes)"], 1e-4)
d3, d4 = bits_at(rd["DCT + entropy code"], 1e-3), bits_at(rd["DCT + entropy code"], 1e-4)
for k in ("linear prediction in time", "linear prediction in space and time", "LSTM predictor", "dilated 1D CNN predictor"):
    b3, b4 = bits_at(rd[k], 1e-3), bits_at(rd[k], 1e-4)
    print(f"  {k:38s} ZFP/x {z3/b3:.2f} {z4/b4:.2f} | saving vs linear ST {100*(1-b3/lin3):.1f}% {100*(1-b4/lin4):.1f}% | saving vs DCT {100*(1-b3/d3):.1f}% {100*(1-b4/d4):.1f}%")
print("window scan of the linear site filter:")
for r in rs["window_scan"]:
    print("  ", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
print("site restore rows:")
for r in rs["rows"]:
    print("  n_train", r["n_train"], {m: round(100 * r[m]["test"], 3) for m in ("linear", "cnn", "lstm", "linear+cnn", "linear+lstm")}, "| seconds cnn/lstm", round(r["cnn"].get("seconds", float("nan")), 1), round(r["lstm"].get("seconds", float("nan")), 1), "| params", r["linear"]["n_params"], r["cnn"]["n_params"], r["lstm"]["n_params"])
print("coder training histories (first, last entries):")
for nm, c, key in (("lstm", cs, "lstm"), ("tcn", ct, "tcn")):
    for row in c["rows"]:
        h = row[key]["train_hist"]
        print("  ", nm, "target", row["target"], "entries", len(h), "first", h[0], "last", h[-1])
print("linear coder rows:")
for row in cl["rows"]:
    print("  target", row["target"], "time-only bits", round(row["linear_time"]["bits"], 3), "err", f"{row['linear_time']['err']:.3e}", "| space-time bits", round(row["linear_spacetime"]["bits"], 3), "err", f"{row['linear_spacetime']['err']:.3e}", "| pcm", round(row["pcm_entropy_bits"], 3))
print("siren rows:")
for r in sr["rows"]:
    print("  ", r)
for r in sr["stored_nodes"]:
    print("  ", r, "total kB", (r["bytes"] + r["weights_bytes"]) / 1e3)

# ── cell 103 · run_t8zwtvv9x7h10jzyqyptgenrfe · succeeded ───────────────────────────────────────────
print(inspect.getsource(m2_errs))
print(inspect.getsource(copy_weights))
print(type(dsm), (list(dsm.keys()) if hasattr(dsm, "keys") else None))
for k in (dsm.keys() if hasattr(dsm, "keys") else []):
    v = dsm[k]
    print("  ", k, getattr(v, "shape", None), getattr(v, "dtype", None))
print("held:", type(held), getattr(held, "shape", None), "trn:", type(trn), getattr(trn, "shape", None), "train_line:", getattr(train_line, "shape", None), "nrg:", getattr(nrg, "shape", None), "w_ridge:", getattr(w_ridge, "shape", None))

# ── cell 104 · run_77dv8tycq1feeta572npg7xjgy · succeeded ───────────────────────────────────────────
F = dsm["F"]
pos = F[:, 1].argmax(1)
ii = np.arange(len(F))
depth_m = F[ii, 2, pos] * 400.0
sl_win = F[:, 0]                                   # slowness along the 45-node window, in node spacings per shortest wavelength
contrast = sl_win.max(1) / sl_win.min(1)
vertical = F[:, 3, 0] > 0.5
e_copy, med_copy, q_copy = m2_errs(copy_weights("both"), held, ~train_line)
e_sinc, med_sinc, q_sinc = m2_errs(dsm["base"], held, ~train_line)
e_ridge, med_ridge, q_ridge = m2_errs(w_ridge, held, ~train_line)
print(f"held-out walls, ruptures kept out: copied {100*e_copy:.3f}% (median node {100*med_copy:.3f}%), band-limited {100*e_sinc:.3f}% ({100*med_sinc:.3f}%), fitted {100*e_ridge:.4f}% ({100*med_ridge:.4f}%)")
# difference between the window's slowness and the slowness of the same node indices on the adjacent training walls
nb_diff = np.zeros(len(F))
for li, k in enumerate(keys_m):
    if train_line[li]:
        continue
    a = slice(first[li], first[li] + count[li])
    d = []
    for lj in (li - 1, li + 1):
        if 0 <= lj < len(keys_m) and keys_m[lj][0] == k[0] and train_line[lj] and count[lj] == count[li]:
            b = slice(first[lj], first[lj] + count[lj])
            d.append(np.abs(sl_win[b] - sl_win[a]).max(1) / sl_win[a].max(1))
    nb_diff[a] = np.max(d, 0)
sel = held
tot = q_copy[sel].sum()
print("held-out evaluated nodes:", int(sel.sum()), "| vertical:", int((sel & vertical).sum()), "| horizontal:", int((sel & ~vertical).sum()))
print(f"share of the copied-weight error energy on vertical walls: {q_copy[sel & vertical].sum()/tot:.3f}")
for name, flag in (("window crosses a slowness contrast above 1.5", contrast > 1.5), ("window crosses a contrast above 2", contrast > 2.0),
                   ("neighbour wall's slowness differs by more than 10% in the window", nb_diff > 0.10), ("differs by more than 30%", nb_diff > 0.30)):
    f = sel & flag
    print(f"  {name}: {int(f.sum())} of {int(sel.sum())} nodes ({f.sum()/sel.sum():.1%}), share of copied-weight error energy {q_copy[f].sum()/tot:.3f}, of band-limited error energy {q_sinc[f].sum()/q_sinc[sel].sum():.3f}")
rel_copy = np.sqrt(q_copy / dsm["ctt_t"]); rel_sinc = np.sqrt(q_sinc / dsm["ctt_t"])
for name, f in (("neighbour slowness within 10%", sel & (nb_diff <= 0.10)), ("neighbour slowness differs by more than 10%", sel & (nb_diff > 0.10))):
    print(f"  {name}: n {int(f.sum())}; copied: rms {100*np.sqrt(q_copy[f].sum()/dsm['ctt_t'][f].sum()):.3f}% median {100*np.median(rel_copy[f]):.3f}% | band-limited: rms {100*np.sqrt(q_sinc[f].sum()/dsm['ctt_t'][f].sum()):.3f}% median {100*np.median(rel_sinc[f]):.3f}%")
order = np.argsort(-q_copy * sel)[:12]
print("the 12 held-out nodes with the largest copied-weight error energy:")
for s in order:
    print(f"   wall {keys_m[dsm['line'][s]]}, depth {depth_m[s]:.0f} m, contrast in window {contrast[s]:.2f}, neighbour difference {nb_diff[s]:.2f}, copied {100*rel_copy[s]:.1f}%, band-limited {100*rel_sinc[s]:.2f}%, share of energy {q_copy[s]/tot:.3f}")

# ── cell 105 · run_psqrvwzjcmfcx1kha905j1kg8s · succeeded ───────────────────────────────────────────
lines_id = dsm["line"]
tot = q_copy[held].sum(); tot_s = q_sinc[held].sum()
rows_w = []
for li, k in enumerate(keys_m):
    if train_line[li]:
        continue
    f = held & (lines_id == li)
    rows_w.append((q_copy[f].sum() / tot, k, int(f.sum()), 100 * np.sqrt(q_copy[f].sum() / dsm["ctt_t"][f].sum()), 100 * np.sqrt(q_sinc[f].sum() / dsm["ctt_t"][f].sum()), 100 * np.sqrt(q_ridge[f].sum() / dsm["ctt_t"][f].sum()), q_sinc[f].sum() / tot_s))
rows_w.sort(reverse=True)
print("share of copied-weight error energy by held-out wall (wall, nodes, copied %, band-limited %, fitted %, share of band-limited error energy):")
for r in rows_w:
    print(f"   {r[0]:.4f}  {str(r[1]):10s} {r[2]:4d}  {r[3]:8.3f}  {r[4]:7.3f}  {r[5]:7.4f}  {r[6]:.3f}")
two = sum(r[0] for r in rows_w[:2])
print(f"two walls with the largest share: {two:.3f}")
rest = held & ~np.isin(lines_id, [keys_m.index(rows_w[0][1]), keys_m.index(rows_w[1][1])])
print(f"copied weights on the other 16 walls: rms {100*np.sqrt(q_copy[rest].sum()/dsm['ctt_t'][rest].sum()):.3f}% against band-limited {100*np.sqrt(q_sinc[rest].sum()/dsm['ctt_t'][rest].sum()):.3f}% and fitted {100*np.sqrt(q_ridge[rest].sum()/dsm['ctt_t'][rest].sum()):.4f}%")
lay_, m_ = ML.layout() if "ML" in globals() else (None, None)
if lay_ is not None:
    h_ = float(m_["h"])
    print("x of walls v9 and v25 (m):", lay_.vcols[9] * h_, lay_.vcols[25] * h_, "| all vertical wall x from", lay_.vcols[0] * h_, "to", lay_.vcols[-1] * h_)
    vs = m_["vs"]
    for a in (9, 25, 8, 10, 24, 26, 16):
        c = lay_.vcols[a]
        col = vs[:, min(c, vs.shape[1] - 1)]
        print(f"   wall v{a}: Vs at depths 2.5, 22.5, 47.5, 97.5, 197.5, 347.5 m:", [round(float(col[i])) for i in (0, 4, 9, 19, 39, 69)])

# ── cell 106 · run_kevqqwp98whwqme99wmhbyh1vp · succeeded ───────────────────────────────────────────
i9, i25 = keys_m.index(("v", 9)), keys_m.index(("v", 25))
rel = lambda q, f: float(np.sqrt(q[f].sum() / dsm["ctt_t"][f].sum()))
f9, f25 = held & (lines_id == i9), held & (lines_id == i25)
rest = held & ~np.isin(lines_id, [i9, i25])
M2NAME = "2 CNN weights from the velocity model"
extra = []
def addx(method, fitted_on, tested_on, metric, value, unit="relative rms"):
    extra.append(dict(model=M2NAME, method=method, setting="every 4th node (20 m)", fitted_on=fitted_on, tested_on=tested_on, metric=metric, value=float(value), unit=unit))
for tag, f in (("held-out wall at x = 1300 m (basin flank)", f9), ("held-out wall at x = 2900 m (basin flank)", f25), ("the other 16 held-out walls", rest)):
    addx("copied from the adjacent training walls", "adjacent walls, 18 ruptures", "5 ruptures kept out, " + tag, "wall displacement error", rel(q_copy, f))
    addx("band-limited", "nothing", "5 ruptures kept out, " + tag, "wall displacement error", rel(q_sinc, f))
    addx("fitted on the wall itself", "the wall, 18 ruptures", "5 ruptures kept out, " + tag, "wall displacement error", rel(q_ridge, f))
addx("copied from the adjacent training walls", "adjacent walls, 18 ruptures", "5 ruptures kept out, held-out walls", "share of the error energy on the two walls on the basin flanks", (q_copy[f9].sum() + q_copy[f25].sum()) / q_copy[held].sum(), "fraction")
mlt = pd.concat([build_ml_table(), pd.DataFrame(extra)], ignore_index=True)
mlt.to_csv("mp1_ml_results.csv", index=False)
print(len(mlt), "rows")
print(pd.DataFrame(extra)[["method", "tested_on", "metric", "value"]].assign(value=lambda d: d.value.map(lambda v: f"{v:.5f}")).to_string(index=False))

