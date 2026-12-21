"""Tile-size sweeps on model problem 1: storage and restore error of tilings with shared walls.

A job marches the reference simulation and a list of cases in lockstep (mp1_tiles.run_batch). A case
is a tiling (a choice of wall lines) plus wall data. Because the problem is linear, the error field
caused by one wall-error component (thinning in space, the coder, thinning in time) is the solution
of the source-free problem driven by that wall error alone; such cases are marked direct.
"""
import os
import sys
import json
import time

import numpy as np

import mp1_solver as S
import mp1_compress as Cm
import mp1_tiles as T

WD = os.environ.get("CS_WORKDIR", ".")
C1 = os.path.join(WD, ".cache", "mp1")
CT = os.path.join(WD, ".cache", "mp1t")
NT_DEC = 6402          # steps marched
N_MAX = 6400           # last evaluated step (8 s)
Q = 32                 # every 32-nd step is stored (25 Hz; the source band ends at 5.5 Hz)
VCOLS = [80 + 20 * k for k in range(33)]     # candidate vertical lines, x = 400 ... 3600 m
HROWS = [20 * k for k in range(1, 13)]       # candidate horizontal lines, z = 100 ... 1200 m

SCEN_KW = dict(
    A=dict(),
    B=dict(n_sub=14, x_top=3300.0, z_top=600.0, dip_deg=120.0, spacing=30.0, v_rup=1800.0, seed=7),
    C=dict(n_sub=14, x_top=700.0, z_top=700.0, dip_deg=60.0, spacing=30.0, v_rup=2400.0, seed=11),
)


def load_ctx(scen="A", alpha_q=0.0, rec_tag=""):
    """Model, sources and dense line records of a scenario. alpha_q (1/s) adds a uniform
    mass-proportional damping (free motion loses energy as exp(-alpha_q t), Q = 2 pi f / alpha_q);
    rec_tag names the records of that damped reference run (see damped_reference)."""
    m = np.load(os.path.join(C1, "model.npz"))
    dt, nt, h = float(m["dt"]), int(m["nt"]), float(m["h"])
    nz, nx = int(m["nz"]), int(m["nx"])
    if scen == "As":
        sm = np.load(os.path.join(CT, "smooth_model.npz"))
        mu, rho, vs = sm["mu"], sm["rho"], sm["vs"]
        kw = SCEN_KW["A"]
    else:
        mu, rho, vs = m["mu"], m["rho"], m["vs"]
        kw = SCEN_KW[scen]
    src = S.rupture_sources(dict(h=h), dt, nt, **kw)
    V = np.load(os.path.join(CT, f"V_{scen}{rec_tag}.npy"), mmap_mode="r")
    H = np.load(os.path.join(CT, f"H_{scen}{rec_tag}.npy"), mmap_mode="r")
    return dict(scen=scen, mu=mu, rho=rho, vs=vs, alpha=m["alpha"] + alpha_q, h=h, dt=dt, nt=nt, nz=nz, nx=nx,
                sources=src, V=V, H=H)


def damped_reference(alpha_q, scen="A", rec_tag="Q", log=print):
    """Reference run of a scenario with the uniform damping alpha_q added, with full-rate records of
    every candidate line, saved as V_{scen}{rec_tag}.npy and H_{scen}{rec_tag}.npy."""
    m = np.load(os.path.join(C1, "model.npz"))
    dt, nt, h = float(m["dt"]), int(m["nt"]), float(m["h"])
    nz, nx = int(m["nz"]), int(m["nx"])
    src = S.rupture_sources(dict(h=h), dt, nt, **SCEN_KW[scen])
    rec = T.LineRecorder2(1, nt, VCOLS, HROWS, nz, nx)
    t0 = time.time()
    T.run_batch(m["mu"], m["rho"], h, dt, nt, m["alpha"] + alpha_q, [src], on_step=rec.on_step)
    np.save(os.path.join(CT, f"V_{scen}{rec_tag}.npy"), rec.V[0])
    np.save(os.path.join(CT, f"H_{scen}{rec_tag}.npy"), rec.H[0])
    log(f"damped reference ({alpha_q:g} per s) of scenario {scen}: {time.time() - t0:.0f} s, "
        f"peak surface displacement {np.abs(rec.V[0][:, :, 0]).max():.3e}")


# ----------------------------------------------------------------------------- tilings
FAMILY_ROW = dict(full=240, s400=80, s200=40)      # last row of the region (z = 1200, 400, 200 m)
TILINGS = dict(
    full=[("100x100", list(range(33)), list(range(12))),
          ("200x200", list(range(0, 33, 2)), [1, 3, 5, 7, 9, 11]),
          ("400x400", list(range(0, 33, 4)), [3, 7, 11]),
          ("800x600", list(range(0, 33, 8)), [5, 11]),
          ("1600x1200", [0, 16, 32], [11]),
          ("3200x1200", [0, 32], [11])],
    s400=[(f"{w}x400", list(range(0, 33, w // 100)), [0]) for w in (200, 400, 800, 1600, 3200)],
    s200=[(f"{w}x200", list(range(0, 33, w // 100)), [0]) for w in (200, 400, 800, 1600, 3200)],
)


def family_layout(ctx, fam):
    """(layout, records of its horizontal lines) of a family of tilings."""
    row = FAMILY_ROW[fam]
    if fam == "full":
        return T.Layout(ctx["nz"], ctx["nx"], row, 80, 720, VCOLS, HROWS), ctx["H"]
    return T.Layout(ctx["nz"], ctx["nx"], row, 80, 720, VCOLS, [row]), ctx["H"][:, [HROWS.index(row)]]


class Walls:
    """Wall data sets of one family of tilings, built on demand and kept."""

    def __init__(self, ctx, fam, q=Q, tol=1e-3, train=None):
        self.ctx, self.fam, self.q, self.tol = ctx, fam, q, tol
        self.lay, self.Hf = family_layout(ctx, fam)
        self.train = train            # dense records the interpolation weights are fitted on
        self._c = {}
        self._fit = {}

    def fit(self, p):
        if p not in self._fit:
            tr = self.train or [(self.ctx["V"], self.Hf)]
            self._fit[p] = T.fit_layout(self.lay, tr, p)
        return self._fit[p]

    def data(self, interp, p, coded):
        """Wall data as it would be decoded: interp = 'sinc' or 'fit', node spacing p, coder on or off."""
        key = (interp, p, (coded, self.tol) if coded else None)
        if key not in self._c:
            codec = None
            if coded == "noise":            # white noise of relative rms tol on the stored samples (ideal coder)
                codec = T.noise_codec(self.tol, seed=p)
            elif coded:
                codec = T.zfp_codec(self.tol)
            V = self.ctx["V"]
            if interp == "sinc":
                self._c[key] = T.build_wall_data(self.lay, V, self.Hf, self.q, p, p, NT_DEC, codec=codec)
            else:
                self._c[key] = T.build_wall_data_fit(self.lay, V, self.Hf, self.q, NT_DEC, self.fit(p), codec=codec)
        return self._c[key]

    def truth(self):
        if "truth" not in self._c:
            self._c["truth"] = T.wall_truth(self.lay, self.ctx["V"], self.Hf, NT_DEC)
        return self._c["truth"]

    def get(self, kind):
        """Wall data of a case kind. Returns (wall object, direct).

        sinc4 / fit4       error of the interpolation along the walls alone (node spacing 4 h)
        zfp_sinc4 / zfp_fit4   error of the coder alone, as it comes out of the interpolation
        zfplp_fit4         the same after the decoder low-pass filters the stored traces to the source band
        time               error of the thinning in time alone
        exact              the true wall values at every node and step (full problem)
        full_sinc4 / full_fit4  the decoded wall data with every error (full problem)
        """
        if kind in self._c:
            return self._c[kind]
        base = self.data("sinc", 1, False)                 # every node, every q-th step
        if kind == "exact":
            w = T.WallData(self.lay, 1, NT_DEC)
            w.SX = self.truth()
            direct = False
        elif kind == "time":
            w, direct = T.TruthDiff(base, self.truth()), True
        elif kind.startswith("full_"):
            interp, p = kind[5:9].rstrip("0123456789"), int(kind[5:].lstrip("sincfit"))
            w, direct = self.data(interp, p, True), False
        elif kind.startswith("zfplp_"):                  # coder error after a decoder low-pass to the source band
            interp, p = kind[6:].rstrip("0123456789"), int(kind[6:].lstrip("sincfit"))
            a, b = self.data(interp, p, True), self.data(interp, p, False)
            w, direct = a.with_values(T.lowpass_time(a.SX - b.SX, 1.0 / (self.q * self.ctx["dt"]))), True
        elif kind.startswith("zfp_"):
            interp, p = kind[4:].rstrip("0123456789"), int(kind[4:].lstrip("sincfit"))
            a, b = self.data(interp, p, True), self.data(interp, p, False)
            w, direct = a.with_values(a.SX - b.SX), True
        elif kind.startswith("noise_"):
            interp, p = kind[6:].rstrip("0123456789"), int(kind[6:].lstrip("sincfit"))
            a, b = self.data(interp, p, "noise"), self.data(interp, p, False)
            w, direct = a.with_values(a.SX - b.SX), True
        else:
            interp, p = kind.rstrip("0123456789"), int(kind.lstrip("sincfit"))
            a = self.data(interp, p, False)
            w, direct = a.with_values(a.SX - base.SX), True
        self._c[kind] = (w, direct)
        return w, direct


# ----------------------------------------------------------------------------- lockstep run and summaries
def run_cases(ctx, cases, n_max=N_MAX, stride=8, win=800, log=print):
    """March the reference (problem 0) and the cases in lockstep. Returns the evaluator."""
    C = len(cases) + 1
    idx = [c["lay"].scatter_index(c["vsel"], c["hsel"]) for c in cases]
    walls = []
    for c in cases:
        if not any(c["wall"] is w for w in walls):
            walls.append(c["wall"])
    wid = [next(i for i, w in enumerate(walls) if w is c["wall"]) for c in cases]
    direct = np.array([bool(c["direct"]) for c in cases])
    ev = T.TileEvaluator(C, ctx["nz"], ctx["nx"], ctx["dt"], n_max=n_max, stride=stride, win=win, direct=direct)
    t0 = time.time()

    def impose(u, n):
        vals = [w.at(n) for w in walls]
        for k, (gi, li) in enumerate(idx):
            u[k + 1].reshape(-1)[gi] = vals[wid[k]][li]

    def on_step(n, u):
        ev.on_step(n, u)
        if n % 1600 == 0 and n > 0:
            log(f"   step {n}: {time.time() - t0:.0f} s")

    sources = [ctx["sources"]] + [([] if d else ctx["sources"]) for d in direct]
    T.run_batch(ctx["mu"], ctx["rho"], ctx["h"], ctx["dt"], n_max + 2, ctx["alpha"], sources, impose=impose, on_step=on_step)
    return ev


def surface_metrics(ev, k, direct, lay, dt, periods=(0.2, 0.3, 0.5, 1.0, 2.0)):
    """Errors of peak ground velocity, peak ground acceleration and 5 %-damped spectral acceleration
    at the surface nodes of the region: [median, 95th percentile, largest] of the absolute relative error."""
    ref = ev.surf[0][:, lay.ix0: lay.ix1 + 1]
    x = ev.surf[k + 1][:, lay.ix0: lay.ix1 + 1]
    rest = ref + x if direct else x

    def peaks(a):
        v = (a[2:] - a[:-2]) / (2 * dt)
        acc = (a[2:] - 2 * a[1:-1] + a[:-2]) / dt ** 2
        return np.abs(v).max(0), np.abs(acc).max(0), acc

    pgv0, pga0, acc0 = peaks(ref)
    pgv1, pga1, acc1 = peaks(rest)
    sites = np.arange(4, ref.shape[1], 8)
    P0 = Cm.psa_spectrum(acc0[:, sites], dt, periods)
    P1 = Cm.psa_spectrum(acc1[:, sites], dt, periods)

    def stat(e):
        e = np.abs(e)
        return [float(np.median(e)), float(np.percentile(e, 95)), float(e.max())]

    return dict(pgv=stat((pgv1 - pgv0) / pgv0), pga=stat((pga1 - pga0) / pga0), psa=stat((P1 - P0) / P0))


def summarize(ev, cases, ctx):
    """Per case: sums of squared error and squared reference over the tile interiors and over the wall
    nodes (per one-second window), the same per tile, and surface metrics."""
    nz, nx, h = ctx["nz"], ctx["nx"], ctx["h"]
    Nu, Na, Nv = ev.Nu, ev.Na, ev.Nv
    Nu_t, Na_t = Nu.sum(0), Na.sum(0)
    slow = 1.0 / ctx["vs"]
    out, arrays = [], {}
    for k, c in enumerate(cases):
        lay = c["lay"]
        gi, _ = lay.scatter_index(c["vsel"], c["hsel"])
        wall = np.zeros(nz * nx, bool)
        wall[gi] = True
        wall = wall.reshape(nz, nx)
        reg = np.zeros((nz, nx), bool)
        reg[: lay.iz1 + 1, lay.ix0: lay.ix1 + 1] = True
        inter = reg & ~wall
        Eu, Ea, Ev = ev.Eu[:, k], ev.Ea[:, k], ev.Ev[k]
        Eu_t, Ea_t = Eu.sum(0), Ea.sum(0)
        d = dict(name=c["name"], family=c["family"], tiling=c["tiling"], kind=c["kind"], direct=bool(c["direct"]),
                 n_int=int(inter.sum()), n_wall=int(wall.sum()))
        for tag, m in (("int", inter), ("wall", wall)):
            d[f"eu_{tag}_w"] = [float(Eu[w][m].sum()) for w in range(ev.nw)]
            d[f"nu_{tag}_w"] = [float(Nu[w][m].sum()) for w in range(ev.nw)]
            d[f"ea_{tag}_w"] = [float(Ea[w][m].sum()) for w in range(ev.nw)]
            d[f"na_{tag}_w"] = [float(Na[w][m].sum()) for w in range(ev.nw)]
            d[f"ev_{tag}"] = float(Ev[m].sum())
            d[f"nv_{tag}"] = float(Nv[m].sum())
        d["surface"] = surface_metrics(ev, k, c["direct"], lay, ctx["dt"])
        tiles = lay.tile_geometry(c["vsel"], c["hsel"], h)
        tg = np.zeros((len(tiles), 6))
        tv = np.zeros((len(tiles), 12))
        tw = np.zeros((len(tiles), ev.nw))
        for i, t in enumerate(tiles):
            r0, r1, c0, c1 = t["r0"], t["r1"], t["c0"], t["c1"]
            ri = slice(0 if r0 == 0 else r0 + 1, r1)
            ci = slice(c0 + 1, c1)
            pm = np.zeros((r1 - r0 + 1, c1 - c0 + 1), bool)
            pm[:, 0] = True
            pm[:, -1] = True
            pm[-1, :] = True
            if r0 > 0:
                pm[0, :] = True
            blk = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            sl = slow[r0:r1, c0:c1]
            tg[i] = (r0, r1, c0, c1, t["area"], t["perimeter"])
            tv[i] = (Eu_t[ri, ci].sum(), Nu_t[ri, ci].sum(), Ea_t[ri, ci].sum(), Na_t[ri, ci].sum(),
                     Eu_t[blk][pm].sum(), Nu_t[blk][pm].sum(), Ea_t[blk][pm].sum(), Na_t[blk][pm].sum(),
                     Eu_t[ri, ci].size, pm.sum(), 1.0 / sl.mean(), 1.0 / sl.max())
            tw[i] = [Eu[w][ri, ci].sum() for w in range(ev.nw)]
        arrays[f"{c['name']}__tile_geom"] = tg
        arrays[f"{c['name']}__tile_vals"] = tv
        arrays[f"{c['name']}__tile_eu_w"] = tw
        arrays[f"{c['name']}__map_eu"] = Eu_t.astype(np.float32)
        arrays[f"{c['name']}__map_ea"] = Ea_t.astype(np.float32)
        out.append(d)
    arrays["map_nu"] = Nu_t.astype(np.float32)
    arrays["map_na"] = Na_t.astype(np.float32)
    arrays["nu_w"] = Nu.sum(axis=(1, 2))
    return out, arrays


def make_cases(ctx, spec, walls=None):
    """spec = list of (family, kind, list of tiling names or None for all)."""
    walls = walls if walls is not None else {}
    cases = []
    for fam, kind, names in spec:
        if fam not in walls:
            walls[fam] = Walls(ctx, fam)
        W = walls[fam]
        w, direct = W.get(kind)
        for (tname, vsel, hsel) in TILINGS[fam]:
            if names is not None and tname not in names:
                continue
            cases.append(dict(name=f"{fam}_{tname}_{kind}", family=fam, tiling=tname, kind=kind, lay=W.lay,
                              vsel=vsel, hsel=hsel, wall=w, direct=direct))
    return cases, walls


JOBS = dict(
    P1=[("full", "sinc4", None), ("full", "fit4", None)],
    P2=[("full", "zfp_sinc4", None), ("full", "zfp_fit4", None)],
    P3=[("s400", "fit4", None), ("s400", "zfp_fit4", None),
        ("full", "exact", ["200x200"]), ("full", "full_fit4", ["200x200", "800x600"]), ("full", "time", ["200x200"])],
    P4=[("s200", "fit4", None), ("s200", "zfp_fit4", None), ("full", "sinc2", ["100x100", "400x400", "3200x1200"])],
    P5=[("full", "noise_fit4", None), ("s200", "noise_fit4", None)],
)


def job(name, scen="A", spec=None, n_max=N_MAX, tag="", alpha_q=0.0, rec_tag=""):
    t0 = time.time()
    ctx = load_ctx(scen, alpha_q=alpha_q, rec_tag=rec_tag)
    cases, _ = make_cases(ctx, spec or JOBS[name])
    print(f"job {name}: scenario {scen}, {len(cases)} cases, walls ready after {time.time() - t0:.0f} s", flush=True)
    ev = run_cases(ctx, cases, n_max=n_max, win=800 if n_max >= 800 else max(n_max // 4, 8),
                   log=lambda s: print(s, flush=True))
    res, arrays = summarize(ev, cases, ctx)
    out = os.path.join(CT, f"sweep_{name}{tag}.npz")
    np.savez_compressed(out, summary=json.dumps(res), **arrays)
    print(f"job {name}: done after {time.time() - t0:.0f} s, saved {os.path.basename(out)}", flush=True)
    for d in res:
        ei = np.sqrt(sum(d["eu_int_w"]) / sum(d["nu_int_w"]))
        ew = np.sqrt(sum(d["eu_wall_w"]) / sum(d["nu_wall_w"]))
        ai = np.sqrt(sum(d["ea_int_w"]) / sum(d["na_int_w"]))
        aw = np.sqrt(sum(d["ea_wall_w"]) / sum(d["na_wall_w"]))
        print(f"  {d['name']:28s} u: interior {ei:.2e} walls {ew:.2e} | acceleration: interior {ai:.2e} walls {aw:.2e}"
              f" | PGV median {d['surface']['pgv'][0]:.1e} max {d['surface']['pgv'][2]:.1e}", flush=True)
    return res


# ----------------------------------------------------------------------------- storage of every tiling
def storage_table(ctx, settings, families=("full", "s400", "s200"), log=print):
    """Stored values, coded bytes and wall error of every tiling for a list of wall settings
    (interp, p, tol). Raw size: three float32 fields at every node of the region and every step."""
    rows = []
    h, q = ctx["h"], Q
    nt_rec = ctx["V"].shape[0]
    for fam in families:
        W = Walls(ctx, fam)
        lay = W.lay
        n_reg = (lay.iz1 + 1) * (lay.ix1 - lay.ix0 + 1)
        raw = 3 * 4 * n_reg * nt_rec
        for (interp, p, tol) in settings:
            t0 = time.time()
            W.tol = tol
            wd = W.data(interp, p, True)
            we = T.wall_error_nodes(lay, wd, ctx["V"], W.Hf)
            for (tname, vsel, hsel) in TILINGS[fam]:
                keys = [("v", a) for a in vsel] + [("h", b) for b in hsel]
                vals = sum(wd.values[k] for k in keys)
                byts = sum(wd.bytes[k] for k in keys)
                wv = sum(wd.weight_values[k] for k in keys) if interp == "fit" else 0
                _, li = lay.scatter_index(vsel, hsel)
                wall_el = len(vsel) * lay.iz1 + len(hsel) * (lay.ix1 - lay.ix0)      # own wall length in elements
                area_el = lay.iz1 * (lay.ix1 - lay.ix0)
                ell = area_el / wall_el * h
                bits = 8.0 * byts / vals
                rows.append(dict(
                    family=fam, tiling=tname, interp=interp, p=p, q=q, tol=tol,
                    n_tiles=(len(vsel) - 1) * len(hsel), wall_length_m=wall_el * h, ell_m=ell,
                    values=int(vals), values_formula=wall_el / p * nt_rec / q, bytes=int(byts), bits_per_value=bits,
                    weight_values=int(wv), raw_bytes=int(raw), ratio=raw / byts, ratio_with_weights=raw / (byts + 2 * wv),
                    ratio_formula=3 * (32 / bits) * q * p * ell / h,
                    wall_err_u=float(np.sqrt(we["eu"][li].sum() / we["nu"][li].sum())),
                    wall_err_a=float(np.sqrt(we["ea"][li].sum() / we["na"][li].sum()))))
            log(f"  {fam} {interp} p={p} tol={tol:g}: {time.time() - t0:.0f} s")
    return rows


# ----------------------------------------------------------------------------- the rule, tried end to end
def rule_job(targets=(1e-2, 1e-3, 1e-4), tilings=("200x200", "400x400", "1600x1200"), scen="A", name="P8", rho_i=1.5,
             march=True, log=lambda s: print(s, flush=True)):
    """For each target interior error and tiling: budgets from mp1_tile_rule, stored nodes and coder
    tolerance tightened on the walls until the measured wall errors meet the budgets (possible during a
    run, where the dense wall values are at hand), then the full restore. Saves sweep_{name}.npz and
    returns the table of designs with the achieved errors."""
    import mp1_tile_rule as R
    t0 = time.time()
    ctx = load_ctx(scen)
    lay, Hf = family_layout(ctx, "full")
    h, dt = ctx["h"], ctx["dt"]
    T_rec = N_MAX * dt
    f_nyq = 0.5 / (Q * dt)
    mom = T.line_moments(lay, [(ctx["V"], Hf)])
    tols = [10 ** x for x in np.arange(-0.8, -4.61, -0.1)]
    fits = {}
    reg_rows, reg_cols = lay.iz1 + 1, lay.ix1 - lay.ix0 + 1
    raw = 3 * 4 * reg_rows * reg_cols * ctx["V"].shape[0]
    cases, designs = [], []
    for E in targets:
        for tname in tilings:
            _, vsel, hsel = next(t for t in TILINGS["full"] if t[0] == tname)
            keys = [("v", a) for a in vsel] + [("h", b) for b in hsel]
            gi, li = lay.scatter_index(vsel, hsel)
            E_i = E / (np.sqrt(2.0) * rho_i)
            for tol in tols:                                   # loosest node selection that meets the budget
                if tol not in fits:
                    fits[tol] = T.fit_layout_adaptive(mom, tol)
                e_i = T.fit_error(mom, fits[tol], keys)
                if e_i <= E_i:
                    break
            fit = fits[tol]
            n_line = sum(mom[k].shape[0] for k in keys)
            n_st = sum(len(fit[k][0]) for k in keys)
            d_mean = h * n_line / n_st
            wall_el = len(vsel) * lay.iz1 + len(hsel) * (lay.ix1 - lay.ix0)
            area_el = lay.iz1 * (lay.ix1 - lay.ix0)
            ell = area_el / wall_el * h
            nv, nh = len(vsel), len(hsel)
            Wd, Hreg = (lay.ix1 - lay.ix0) * h, lay.iz1 * h
            feed = (2 * Hreg + (nv - 2) * 2 * Hreg + Wd + (nh - 1) * 2 * Wd) / (Wd * Hreg)
            rho_c = R.amplification(R.injection_speed(f_nyq, d_mean, dim=2), feed, R.effective_time(T_rec))
            E_c = E / (np.sqrt(2.0) * rho_c)
            plain = T.build_wall_data_fit(lay, ctx["V"], Hf, Q, NT_DEC, fit)
            k1 = N_MAX // Q + 1
            ztol = E_c / 0.06
            for _ in range(3):                                 # coder tolerance that meets the budget on the walls
                wd = T.build_wall_data_fit(lay, ctx["V"], Hf, Q, NT_DEC, fit, codec=T.zfp_codec(ztol))
                e_c = float(np.sqrt(((wd.SX - plain.SX)[:k1, li] ** 2).sum() / (plain.SX[:k1, li] ** 2).sum()))
                if 0.8 * E_c <= e_c <= 1.05 * E_c:
                    break
                ztol *= 0.93 * E_c / e_c
            vals = sum(wd.values[k] for k in keys)
            byts = sum(wd.bytes[k] for k in keys)
            wv = sum(wd.weight_values[k] for k in keys)
            bits = 8.0 * byts / vals
            d = dict(target=E, tiling=tname, sel_tol=tol, wall_interp_err=e_i, budget_interp=E_i, stored_fraction=n_st / n_line,
                     d_mean=d_mean, ell=ell, feed_per_area=feed, rho_c_rule=rho_c, budget_coder=E_c, zfp_tol=ztol, wall_coder_err=e_c,
                     values=int(vals), bytes=int(byts), bits=bits, weight_values=int(wv), ratio=raw / byts,
                     ratio_with_weights=raw / (byts + 2 * wv),
                     ratio_formula=R.compression_ratio(bits, Q, d_mean / h, ell / h, dim=2))
            designs.append(d)
            cases.append(dict(name=f"full_{tname}_rule{E:g}", family="full", tiling=tname, kind=f"rule{E:g}", lay=lay,
                              vsel=vsel, hsel=hsel, wall=wd, direct=False))
            log(f"  target {E:g}, {tname}: nodes kept {n_st / n_line:.3f} (wall interpolation error {e_i:.2e}), coder tolerance {ztol:.2e} "
                f"(wall coder error {e_c:.2e}), rule amplification {rho_c:.2f}, {bits:.2f} bits, ratio {raw / byts:.0f}")
    log(f"designs ready after {time.time() - t0:.0f} s; marching {len(cases)} cases")
    if not march:
        return designs
    ev = run_cases(ctx, cases, log=log)
    res, arrays = summarize(ev, cases, ctx)
    for d, r in zip(designs, res):
        s_ = lambda k: float(np.sum(r[k]))
        d["Eu_int"] = float(np.sqrt(s_("eu_int_w") / s_("nu_int_w")))
        d["Ea_int"] = float(np.sqrt(s_("ea_int_w") / s_("na_int_w")))
        d["Ev_int"] = float(np.sqrt(r["ev_int"] / r["nv_int"]))
        d["Eu_wall"] = float(np.sqrt(s_("eu_wall_w") / s_("nu_wall_w")))
        d["pgv_med"], d["pgv_p95"], d["pgv_max"] = r["surface"]["pgv"]
        d["pga_med"], d["pga_p95"], d["pga_max"] = r["surface"]["pga"]
        d["psa_med"], d["psa_p95"], d["psa_max"] = r["surface"]["psa"]
        log(f"  target {d['target']:g}, {d['tiling']}: achieved interior error u {d['Eu_int']:.2e} (target x {d['Eu_int'] / d['target']:.2f}), "
            f"velocity {d['Ev_int']:.2e}, acceleration {d['Ea_int']:.2e}, PGV median {d['pgv_med']:.1e}, ratio {d['ratio']:.0f}")
    np.savez_compressed(os.path.join(CT, f"sweep_{name}.npz"), summary=json.dumps(res), designs=json.dumps(designs), **arrays)
    log(f"job {name}: done after {time.time() - t0:.0f} s")
    return designs
