"""Training and test data for the machine-learning experiments on model problem 1.

Each scenario is one rupture simulation on the same basin model. Stored per scenario, at every
STRIDE-th solver step in float32: the displacement of every candidate wall line node of the
full-depth layout (mp1_tile_sweep), and of the surface row.
"""
import os
import sys
import json
import time

import numpy as np

import mp1_solver as S
import mp1_tiles as T
import mp1_tile_sweep as SW

STRIDE = 8                      # records are kept at 100 Hz (solver: 800 Hz)
ML = os.path.join(SW.WD, ".cache", "mp1ml")


def random_fault(seed):
    """Random line fault in the rock below and beside the basin."""
    rng = np.random.default_rng(1000 + seed)
    while True:
        kw = dict(n_sub=14, x_top=float(rng.uniform(500, 3500)), z_top=float(rng.uniform(450, 750)),
                  dip_deg=float(rng.uniform(45, 135)), spacing=30.0, v_rup=float(rng.uniform(1500, 2600)), seed=int(seed))
        xe = kw["x_top"] - 13 * 30.0 * np.cos(np.deg2rad(kw["dip_deg"]))
        ze = kw["z_top"] + 13 * 30.0 * np.sin(np.deg2rad(kw["dip_deg"]))
        if 350 < xe < 3650 and ze < 1130:
            return kw


def line_index(ctx):
    lay, _ = SW.family_layout(ctx, "full")
    gi, li = lay.scatter_index(list(range(lay.nv)), list(range(lay.nh)))
    return lay, gi, li


def generate(seeds, log=print):
    """Simulate the scenarios `seeds` in one batch and save their records."""
    os.makedirs(ML, exist_ok=True)
    m = np.load(os.path.join(SW.C1, "model.npz"))
    dt, nt, h = float(m["dt"]), int(m["nt"]), float(m["h"])
    ctx = dict(nz=int(m["nz"]), nx=int(m["nx"]), H=None)
    lay, gi, li = line_index(ctx)
    kws = [random_fault(s) for s in seeds]
    srcs = [S.rupture_sources(dict(h=h), dt, nt, **kw) for kw in kws]
    n_rec = nt // STRIDE + 1
    lines = np.zeros((len(seeds), n_rec, lay.n_nodes), np.float32)
    surf = np.zeros((len(seeds), n_rec, ctx["nx"]), np.float32)
    t0 = time.time()

    def on_step(n, u):
        if n % STRIDE == 0:
            k = n // STRIDE
            lines[:, k, li] = u.reshape(len(seeds), -1)[:, gi]
            surf[:, k] = u[:, 0, :]
        if n % 2000 == 0 and n > 0:
            log(f"   step {n}: {time.time() - t0:.0f} s")

    T.run_batch(m["mu"], m["rho"], h, dt, nt, m["alpha"], srcs, on_step=on_step)
    for i, s in enumerate(seeds):
        np.savez(os.path.join(ML, f"scen_R{s:02d}.npz"), lines=lines[i], surf=surf[i], params=json.dumps(kws[i]))
    log(f"saved {len(seeds)} scenarios after {time.time() - t0:.0f} s: " + ", ".join(f"R{s:02d}" for s in seeds))
    return kws


def convert_dense(scen):
    """Bring the dense line records of scenario A, B, C or As into the same format (no surface row)."""
    os.makedirs(ML, exist_ok=True)
    ctx = SW.load_ctx(scen)
    lay, gi, li = line_index(ctx)
    V, H = ctx["V"], ctx["H"]
    n_rec = (V.shape[0] - 1) // STRIDE + 1
    lines = np.zeros((n_rec, lay.n_nodes), np.float32)
    for a in range(lay.nv):
        lines[:, lay.v_slice(a)] = V[::STRIDE, a, : lay.len_v]
    for b in range(lay.nh):
        lines[:, lay.h_slice(b)] = H[::STRIDE, b, lay.ix0: lay.ix1 + 1]
    surf = np.asarray(V[::STRIDE, :, 0], np.float32)      # surface values at the vertical lines only
    np.savez(os.path.join(ML, f"scen_{scen}.npz"), lines=lines, surf_at_vlines=surf, params=json.dumps(SW.SCEN_KW.get(scen, {})))
    return lines.shape


def load(scen):
    return np.load(os.path.join(ML, f"scen_{scen}.npz"))
