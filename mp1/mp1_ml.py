"""Machine-learning experiments on the wall data of model problem 1.

M1  fitted (ridge) interpolation along the walls with adaptive choice of the stored nodes
M2  1D CNN that reads the velocity model along a wall and outputs the interpolation weights
M3  LSTM predictive coder for the stored traces
M4  dilated causal 1D CNN (TCN) predictive coder
M5  neural field (SIREN) fitted to the space-time sheet of one wall
M6  learned maps from the wall traces of a tile to a surface site (linear filter, 1D CNN, LSTM)

Data: mp1_ml_data (records at 100 Hz of every candidate wall line node for 23 rupture scenarios).
"""
import os
import sys
import json
import time

import numpy as np

import mp1_tiles as T
import mp1_tile_sweep as SW
import mp1_ml_data as D
from mp1_compress import interp_matrix, HALF_X, BETA_X

TRAIN = ["A", "B"] + [f"R{i:02d}" for i in range(1, 17)]
TEST = ["C"] + [f"R{i:02d}" for i in range(17, 21)]
OUT = D.ML


def layout():
    m = np.load(os.path.join(SW.C1, "model.npz"))
    ctx = dict(nz=int(m["nz"]), nx=int(m["nx"]), H=None)
    lay, _ = SW.family_layout(ctx, "full")
    return lay, m


def bench_lines(lay):
    """Near-surface benchmark walls (those of the 400 m slab). For the interpolation tests each line
    comes with a margin, so that every method sees neighbours on both sides of the evaluated nodes:
    vertical lines rows 0..144 (evaluated: rows 0..80), horizontal lines z = 100..400 m over the whole
    region width (evaluated: 320 m inside both ends). Returns (key, node indices, evaluated mask)."""
    out = []
    for a in range(lay.nv):
        idx = lay.v_slice(a).start + np.arange(145)
        ev = np.arange(145) <= 80
        out.append((("v", a), idx, ev))
    for b in range(4):
        idx = np.arange(lay.h_slice(b).start, lay.h_slice(b).stop)
        j = np.arange(len(idx))
        out.append((("h", b), idx, (j >= 64) & (j <= len(idx) - 65)))
    return out


def node_slowness(vs):
    s = 1.0 / vs
    nz, nx = vs.shape[0] + 1, vs.shape[1] + 1
    acc = np.zeros((nz, nx))
    cnt = np.zeros((nz, nx))
    for dz in (0, 1):
        for dx in (0, 1):
            acc[dz:dz + nz - 1, dx:dx + nx - 1] += s
            cnt[dz:dz + nz - 1, dx:dx + nx - 1] += 1
    return acc / cnt


def line_coords(lay, key, n):
    """(rows, cols) of the first n nodes of a line."""
    kind, a = key
    if kind == "v":
        return np.arange(n), np.full(n, lay.vcols[a])
    return np.full(n, lay.hrows[a]), lay.ix0 + np.arange(n)


# ============================================================================= M1: fitted interpolation, adaptive nodes
def moments(scens, lines, accel=False):
    """Sum over scenarios of L^T L per line (L = 100 Hz records, or their second time difference)."""
    out = {k: np.zeros((len(idx), len(idx))) for k, idx, _ in lines}
    for s in scens:
        X = D.load(s)["lines"].astype(np.float64)
        if accel:
            X = X[2:] - 2 * X[1:-1] + X[:-2]
        for k, idx, _ in lines:
            L = X[:, idx]
            out[k] += L.T @ L
    return out


def interp_error(Cf, st, W, ev):
    """Error energy and signal energy over the evaluated nodes for line = W @ stored."""
    Dm = np.eye(Cf.shape[0])
    Dm[:, st] -= W
    Dm = Dm[ev]
    return float(np.einsum("ij,jk,ik->", Dm, Cf, Dm)), float(np.trace(Cf[np.ix_(ev, ev)]))


def uniform_nodes(n, p):
    st = np.arange(0, n, p)
    return st if st[-1] == n - 1 else np.append(st, n - 1)


def select_nodes(Cf, tol, p0=8, nnb=12, eps=3e-4, rounds=4):
    """Adaptive choice of stored nodes: start from every p0-th node and halve every interval that holds
    a node whose fitted relative residual exceeds tol, until none is left or every node is stored."""
    st = uniform_nodes(Cf.shape[0], p0)
    for _ in range(rounds):
        W, res = T._fit_weights(Cf, st, nnb, eps)
        new = [(s0 + s1) // 2 for s0, s1 in zip(st[:-1], st[1:]) if s1 - s0 > 1 and (res[s0 + 1: s1] > tol).any()]
        if not new:
            break
        st = np.union1d(st, new)
    W, res = T._fit_weights(Cf, st, nnb, eps)
    return st, W, res


def run_m1(log=print):
    lay, m = layout()
    lines = bench_lines(lay)
    sets = dict(train18=TRAIN, AB=["A", "B"], C=["C"], test_random=TEST[1:])
    mom = {k: moments(v, lines) for k, v in sets.items()}
    moma = {k: moments(v, lines, accel=True) for k, v in (("C", ["C"]), ("test_random", TEST[1:]))}
    rows = []

    def evaluate(name, train, param, nodes_w):
        """nodes_w: key -> (stored, W). Errors on scenario C and on the four random test ruptures."""
        r = dict(method=name, trained_on=train, param=param)
        n_st = sum(int(ev[st].sum()) for (k, idx, ev) in lines for st in [nodes_w[k][0]])
        n_ev = sum(int(ev.sum()) for (_, _, ev) in lines)
        r["stored_fraction"] = n_st / n_ev
        for tname in ("C", "test_random"):
            for tag, M in (("u", mom[tname]), ("a", moma[tname])):
                e = s = 0.0
                for k, idx, ev in lines:
                    st, W = nodes_w[k]
                    a, b = interp_error(M[k], st, W, ev)
                    e += a
                    s += b
                r[f"err_{tag}_{tname}"] = float(np.sqrt(e / s))
        rows.append(r)
        log(f"  {name:22s} {train:8s} {str(param):6s} stored {r['stored_fraction']:.3f}  u: C {r['err_u_C']:.2e} random {r['err_u_test_random']:.2e}"
            f"  a: C {r['err_a_C']:.2e} random {r['err_a_test_random']:.2e}")

    for p in (2, 4, 8):
        nw = {}
        for k, idx, ev in lines:
            n = len(idx)
            st = uniform_nodes(n, p)
            nw[k] = (st, interp_matrix(np.arange(n), len(st), p, HALF_X, BETA_X, mirror0=(k[0] == "v")))
        evaluate("sinc, uniform", "-", p, nw)
        for tr in ("AB", "train18", "C"):
            nw = {}
            for k, idx, ev in lines:
                st = uniform_nodes(len(idx), p)
                W, _ = T._fit_weights(mom[tr][k], st, 12, 3e-4)
                nw[k] = (st, W)
            evaluate("fitted, uniform", tr, p, nw)
    for tol in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        for tr in ("train18", "AB"):
            nw = {}
            for k, idx, ev in lines:
                st, W, _ = select_nodes(mom[tr][k], tol)
                nw[k] = (st, W)
            evaluate("fitted, adaptive", tr, tol, nw)
    json.dump(rows, open(os.path.join(OUT, "m1_results.json"), "w"))
    return rows


# ============================================================================= M2: 1D CNN that outputs interpolation weights
def m2_dataset(lay, m, lines, mom_train, mom_test, p=4, nnb=12, eps=3e-4):
    """One sample per non-stored node: the velocity model along its 12-neighbour window (features) and
    the second-moment blocks that give the interpolation error of any weight vector."""
    slow = node_slowness(m["vs"])
    h = float(m["h"])
    F, B, CS, CT, CTT, CSt, CTt, CTTt, LID, EV, NRG = [], [], [], [], [], [], [], [], [], [], []
    for li, (k, idx, ev) in enumerate(lines):
        n = len(idx)
        st = uniform_nodes(n, p)
        ns = len(st)
        rows, cols = line_coords(lay, k, n)
        sl = slow[rows, cols] * 5.5 * p * h                     # node spacing in shortest local wavelengths
        dep = rows * h / 400.0
        Wsinc = interp_matrix(np.arange(n), ns, p, HALF_X, BETA_X, mirror0=(k[0] == "v"))
        targets = np.setdiff1d(np.arange(n), st)
        pos = np.searchsorted(st, targets)
        lo = np.clip(pos - nnb // 2, 0, ns - nnb)
        nb = lo[:, None] + np.arange(nnb)[None, :]
        Sn = st[nb]
        span = (nnb - 1) * p + 1
        fine = Sn[:, :1] + np.arange(span)[None, :]
        f = np.zeros((len(targets), 4, span), np.float32)
        f[:, 0] = sl[fine]
        f[:, 1] = (fine == targets[:, None])
        f[:, 2] = dep[fine]
        f[:, 3] = 1.0 if k[0] == "v" else 0.0
        F.append(f)
        B.append(Wsinc[targets[:, None], nb])
        for M, (a_, b_, c_) in ((mom_train[k], (CS, CT, CTT)), (mom_test[k], (CSt, CTt, CTTt))):
            a_.append(M[Sn[:, :, None], Sn[:, None, :]])
            b_.append(M[Sn, targets[:, None]])
            c_.append(M[targets, targets])
        LID.append(np.full(len(targets), li))
        EV.append(ev[targets])
        NRG.append((float(np.trace(mom_train[k][np.ix_(ev, ev)])), float(np.trace(mom_test[k][np.ix_(ev, ev)]))))
    cat = lambda x: np.concatenate(x)
    return dict(F=cat(F), base=cat(B), Css=cat(CS), cst=cat(CT), ctt=cat(CTT), Css_t=cat(CSt), cst_t=cat(CTt), ctt_t=cat(CTTt),
                line=cat(LID), ev=cat(EV), energy=np.array(NRG), eps=eps)


def run_m2(steps=4000, seed=0, log=print):
    import jax
    jax.config.update("jax_enable_x64", True)      # the error of a weight vector is a difference of large terms
    import jax.numpy as jnp
    import optax
    lay, m = layout()
    lines = bench_lines(lay)
    mom_tr = moments(TRAIN, lines)
    mom_te = moments(TEST, lines)
    ds = m2_dataset(lay, m, lines, mom_tr, mom_te)
    keys = [k for k, _, _ in lines]
    # lines used to train the network: every second vertical line and the horizontal lines at 100 and 300 m
    train_line = np.array([(k[0] == "v" and k[1] % 2 == 0) or (k[0] == "h" and k[1] % 2 == 0) for k in keys])
    is_tr = train_line[ds["line"]]
    eps = ds["eps"]

    def resid(w, Css, cst, ctt, reg):
        dg = jnp.einsum("tii->ti", Css)
        q = jnp.einsum("ti,tij,tj->t", w, Css, w) - 2 * (w * cst).sum(1) + ctt + reg * eps ** 2 * (w * w * dg).sum(1)
        return jnp.maximum(q, 0.0) / ctt

    def init(key):
        ks = jax.random.split(key, 6)
        he = lambda k, shp, fan: jax.random.normal(k, shp) * np.sqrt(2.0 / fan)
        return dict(c1=he(ks[0], (16, 4, 5), 20), b1=jnp.zeros(16), c2=he(ks[1], (32, 16, 5), 80), b2=jnp.zeros(32),
                    c3=he(ks[2], (32, 32, 5), 160), b3=jnp.zeros(32), d1=he(ks[3], (32 * 12, 96), 32 * 12), e1=jnp.zeros(96),
                    d2=jnp.zeros((96, 12)), e2=jnp.zeros(12))

    def conv(x, w, b, stride):
        y = jax.lax.conv_general_dilated(x, w, (stride,), "SAME", dimension_numbers=("NCH", "OIH", "NCH"))
        return jax.nn.gelu(y + b[None, :, None])

    def net(p, f, base):
        x = conv(f, p["c1"], p["b1"], 1)
        x = conv(x, p["c2"], p["b2"], 2)
        x = conv(x, p["c3"], p["b3"], 2)
        x = x.reshape(x.shape[0], -1)
        x = jax.nn.gelu(x @ p["d1"] + p["e1"])
        return base + x @ p["d2"] + p["e2"]

    A = {k: jnp.asarray(ds[k][is_tr], jnp.float64) for k in ("F", "base", "Css", "cst", "ctt")}
    Fall, Ball = jnp.asarray(ds["F"], jnp.float64), jnp.asarray(ds["base"], jnp.float64)
    span = ds["F"].shape[2]
    log(f"  {ds['F'].shape[0]} interpolated nodes ({int(is_tr.sum())} on training lines), window of {span} fine nodes")

    def loss(p, idx):
        w = net(p, A["F"][idx], A["base"][idx])
        return jnp.mean(jnp.log(resid(w, A["Css"][idx], A["cst"][idx], A["ctt"][idx], 1.0) + 1e-10))

    params = init(jax.random.PRNGKey(seed))
    params = jax.tree_util.tree_map(lambda a: a.astype(jnp.float64), params)
    opt = optax.adam(optax.cosine_decay_schedule(2e-3, steps, alpha=0.02))
    state = opt.init(params)
    ntr = int(is_tr.sum())

    @jax.jit
    def step(p, s, key):
        idx = jax.random.randint(key, (1024,), 0, ntr)
        l, g = jax.value_and_grad(loss)(p, idx)
        u, s = opt.update(g, s)
        return optax.apply_updates(p, u), s, l

    key = jax.random.PRNGKey(seed + 1)
    t0 = time.time()
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, l = step(params, state, k)
        if i % 500 == 0 or i == steps - 1:
            log(f"   step {i}: loss {float(l):.3f} ({time.time() - t0:.0f} s)")
    w_net = np.asarray(jax.jit(net)(params, Fall, Ball))
    # ridge weights from the dense records of the training scenarios on the same node (needs dense data on that line)
    dg = np.einsum("tii->ti", ds["Css"])
    w_ridge = np.linalg.solve(ds["Css"] + (eps ** 2 * dg + 1e-14 * dg.max(1, keepdims=True))[:, :, None] * np.eye(12)[None],
                              ds["cst"][:, :, None])[:, :, 0]
    res = dict(n_params=int(sum(np.size(v) for v in params.values())), rows=[])
    nrg = ds["energy"]
    for grp, sel_lines in (("training lines", train_line), ("held-out lines", ~train_line)):
        sel = sel_lines[ds["line"]] & ds["ev"]
        row = dict(lines=grp, n_nodes=int(sel.sum()))
        for name, w in (("sinc", ds["base"]), ("ridge", w_ridge), ("cnn", w_net)):
            for tag, (Css, cst, ctt, col) in (("train_scen", (ds["Css"], ds["cst"], ds["ctt"], 0)),
                                              ("test_scen", (ds["Css_t"], ds["cst_t"], ds["ctt_t"], 1))):
                q = np.einsum("ti,tij,tj->t", w, Css, w) - 2 * (w * cst).sum(1) + ctt
                row[f"{name}_{tag}"] = float(np.sqrt(np.clip(q[sel], 0, None).sum() / nrg[sel_lines, col].sum()))
        res["rows"].append(row)
        log("  " + json.dumps(row))
    json.dump(res, open(os.path.join(OUT, "m2_results.json"), "w"))
    return res


def run_m2b(steps=3000, seed=0, loss_kind="energy", lr=5e-4, log=print):
    """Second version of M2. The same network, with three changes:
    the convolutions are written as matrix products (about ten times faster on a CPU), the learning rate
    warms up from zero so that the band-limited start is kept, and the loss can be chosen:
      'log'     mean log of each node's relative residual (every node counts the same, as in run_m2)
      'energy'  residual energy over signal energy of all training nodes (the error measure of the archive).
    Every step uses all nodes of the training lines. Also evaluated: weights copied from the adjacent
    training walls (no network), as the simplest way to serve a wall without dense records of its own."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    lay, m = layout()
    lines = bench_lines(lay)
    cache = os.path.join(OUT, "m2_dataset.npz")
    if os.path.exists(cache):
        ds = dict(np.load(cache))
        ds["eps"] = float(ds["eps"])
    else:
        ds = m2_dataset(lay, m, lines, moments(TRAIN, lines), moments(TEST, lines))
        np.savez(cache, **ds)
    keys = [k for k, _, _ in lines]
    train_line = np.array([(k[1] % 2 == 0) for k in keys])
    is_tr = train_line[ds["line"]]
    eps = ds["eps"]

    def q_of(w, Css, cst, ctt, reg=1.0):
        dg = jnp.einsum("tii->ti", Css)
        q = jnp.einsum("ti,tij,tj->t", w, Css, w) - 2 * (w * cst).sum(1) + ctt + reg * eps ** 2 * (w * w * dg).sum(1)
        return jnp.maximum(q, 0.0)

    def init(key):
        ks = jax.random.split(key, 6)
        he = lambda k, shp, fan: jax.random.normal(k, shp) * np.sqrt(2.0 / fan)
        return dict(c1=he(ks[0], (16, 4, 5), 20), b1=jnp.zeros(16), c2=he(ks[1], (32, 16, 5), 80), b2=jnp.zeros(32),
                    c3=he(ks[2], (32, 32, 5), 160), b3=jnp.zeros(32), d1=he(ks[3], (32 * 12, 96), 32 * 12), e1=jnp.zeros(96),
                    d2=jnp.zeros((96, 12)), e2=jnp.zeros(12))

    def conv(x, w, b, stride):                       # kernel 5, 'same' padding, as in run_m2
        L = x.shape[2]
        xp = jnp.pad(x, ((0, 0), (0, 0), (2, 2)))
        cols = jnp.stack([xp[:, :, i:i + L] for i in range(5)], -1)[:, :, ::stride]
        return jax.nn.gelu(jnp.einsum("bclk,ock->bol", cols, w) + b[None, :, None])

    def net(p, f, base):
        x = conv(f, p["c1"], p["b1"], 1)
        x = conv(x, p["c2"], p["b2"], 2)
        x = conv(x, p["c3"], p["b3"], 2)
        x = x.reshape(x.shape[0], -1)
        x = jax.nn.gelu(x @ p["d1"] + p["e1"])
        return base + x @ p["d2"] + p["e2"]

    A = {k: jnp.asarray(ds[k][is_tr], jnp.float64) for k in ("F", "base", "Css", "cst", "ctt")}
    Fall, Ball = jnp.asarray(ds["F"], jnp.float64), jnp.asarray(ds["base"], jnp.float64)

    def loss(p):
        q = q_of(net(p, A["F"], A["base"]), A["Css"], A["cst"], A["ctt"])
        if loss_kind == "log":
            return jnp.mean(jnp.log(q / A["ctt"] + 1e-10))
        return jnp.log(jnp.sum(q) / jnp.sum(A["ctt"]))

    params = jax.tree_util.tree_map(lambda a: a.astype(jnp.float64), init(jax.random.PRNGKey(seed)))
    warm = min(300, steps // 5)
    opt = optax.adam(optax.warmup_cosine_decay_schedule(0.0, lr, warm, steps, end_value=lr * 0.01))
    state = opt.init(params)

    @jax.jit
    def step(p, s):
        l, g = jax.value_and_grad(loss)(p)
        u, s = opt.update(g, s)
        return optax.apply_updates(p, u), s, l

    netj = jax.jit(net)
    nrg = ds["energy"]
    held = (~train_line)[ds["line"]] & ds["ev"]
    trn = train_line[ds["line"]] & ds["ev"]

    def errs(w, sel, sel_lines, test=True):
        Css, cst, ctt, col = (ds["Css_t"], ds["cst_t"], ds["ctt_t"], 1) if test else (ds["Css"], ds["cst"], ds["ctt"], 0)
        q = np.clip(np.einsum("ti,tij,tj->t", w, Css, w) - 2 * (w * cst).sum(1) + ctt, 0, None)
        return float(np.sqrt(q[sel].sum() / nrg[sel_lines, col].sum())), float(np.median(np.sqrt(q[sel] / ctt[sel])))

    t0 = time.time()
    hist = []
    for i in range(steps):
        params, state, l = step(params, state)
        if i % 250 == 0 or i == steps - 1:
            w_now = np.asarray(netj(params, Fall, Ball))
            e_tr, e_he = errs(w_now, trn, train_line)[0], errs(w_now, held, ~train_line)[0]
            hist.append((i, float(l), e_tr, e_he))
            log(f"   step {i}: loss {float(l):.3f}  test-rupture error on training lines {e_tr:.2e}, on held-out lines {e_he:.2e} ({time.time() - t0:.0f} s)")
    w_net = np.asarray(netj(params, Fall, Ball))
    dg = np.einsum("tii->ti", ds["Css"])
    w_ridge = np.linalg.solve(ds["Css"] + (eps ** 2 * dg + 1e-14 * dg.max(1, keepdims=True))[:, :, None] * np.eye(12)[None],
                              ds["cst"][:, :, None])[:, :, 0]
    # weights copied from the adjacent training walls (mean of the two neighbours where both exist)
    first = {li: int(np.argmax(ds["line"] == li)) for li in range(len(keys))}
    count = {li: int((ds["line"] == li).sum()) for li in range(len(keys))}
    w_copy = w_ridge.copy()
    for li, k in enumerate(keys):
        if train_line[li]:
            continue
        nbs = [lj for lj in (li - 1, li + 1) if 0 <= lj < len(keys) and keys[lj][0] == k[0] and train_line[lj] and count[lj] == count[li]]
        w_copy[first[li]: first[li] + count[li]] = np.mean([w_ridge[first[lj]: first[lj] + count[lj]] for lj in nbs], 0)
    res = dict(n_params=int(sum(np.size(v) for v in params.values())), loss=loss_kind, lr=lr, steps=steps, seed=seed, hist=hist, rows=[])
    for grp, sel, sl in (("training lines", trn, train_line), ("held-out lines", held, ~train_line)):
        row = dict(lines=grp, n_nodes=int(sel.sum()))
        for name, w in (("sinc", ds["base"]), ("copy", w_copy), ("cnn", w_net), ("ridge", w_ridge)):
            for tag, test in (("train_scen", False), ("test_scen", True)):
                row[f"{name}_{tag}"], row[f"{name}_{tag}_median_node"] = errs(w, sel, sl, test)
        res["rows"].append(row)
        log("  " + json.dumps(row))
    json.dump(res, open(os.path.join(OUT, f"m2b_{loss_kind}_results.json"), "w"))
    return res


# ============================================================================= M3, M4: predictive coders for the stored traces
LAGS = 6
N_RES = 3          # earlier residuals of the linear predictor that the networks also see


def coder_arrays(scens, lay, p=4, sub=4):
    """Stored traces of the near-surface walls at 25 Hz, one array [K, ns] per line and scenario,
    each divided by its rms. Returns X[N+1, K] (last row = zeros for missing neighbours),
    nbr[N, 5] (rows of the nodes j-2..j+2 of the same array), parity[N], meta."""
    Xs, nbrs, par, meta = [], [], [], []
    off = 0
    for s in scens:
        L = D.load(s)["lines"][::sub].astype(np.float64)
        for a in range(lay.nv):
            meta.append((s, ("v", a), lay.v_slice(a).start + np.arange(0, 81, p)))
        for b in range(4):
            meta.append((s, ("h", b), np.arange(lay.h_slice(b).start, lay.h_slice(b).stop, p)))
        for (_, _, idx) in meta[-(lay.nv + 4):]:
            Aa = L[:, idx]
            Aa = Aa / (np.sqrt(np.mean(Aa ** 2)) or 1.0)
            ns = Aa.shape[1]
            j = np.arange(ns)
            nb = np.stack([j + o for o in (-2, -1, 0, 1, 2)], 1)
            nbrs.append(np.where((nb >= 0) & (nb < ns), nb + off, -1))
            Xs.append(Aa.T)
            par.append(j % 2)
            off += ns
    X = np.concatenate(Xs + [np.zeros((1, Xs[0].shape[1]))]).astype(np.float32)
    nbr = np.concatenate(nbrs)
    nbr[nbr < 0] = off
    sizes = [x.shape[0] for x in Xs]
    return X, nbr, np.concatenate(par), sizes


def window_np(dec, nbr_sel, k, pas):
    """Context of the samples (nodes sel, time k): six earlier steps of the nodes j-2..j+2 and, in the
    second pass, the values of the two neighbours just decoded at step k."""
    n = nbr_sel.shape[0]
    win = np.zeros((n, LAGS * 5 + 2), np.float32)
    for l in range(1, LAGS + 1):
        if k - l >= 0:
            win[:, (l - 1) * 5: l * 5] = dec[nbr_sel, k - l]
    if pas == 1:
        win[:, LAGS * 5:] = dec[nbr_sel[:, [1, 3]], k]
    return win


def logistic_bits_np(i, s):
    a = (i + 0.5) / s
    b = (i - 0.5) / s
    sg = lambda x: 0.5 * (1 + np.tanh(0.5 * x))
    d = sg(a) - sg(b)
    mm = np.abs(i) / s
    lp = -mm - 2 * np.log1p(np.exp(-mm)) - np.log(s)
    return -np.where(d > 1e-7, np.log(np.maximum(d, 1e-12)), lp) / np.log(2.0)


def fit_linear(X, nbr, par, delta, rng, n_seq=6000, time_only=False):
    """Least-squares predictor weights for both passes, fitted on inputs that carry the quantisation noise."""
    N, K = X.shape[0] - 1, X.shape[1]
    sel = rng.choice(N, min(n_seq, N), replace=False)
    Xn = X + rng.uniform(-delta / 2, delta / 2, X.shape).astype(np.float32)
    Xn[-1] = 0
    Wl = np.zeros((2, LAGS * 5 + 2))
    for pas in (0, 1):
        s = sel[par[sel] == pas]
        AtA = np.zeros((32, 32))
        Atb = np.zeros(32)
        for k in range(1, K):
            w = window_np(Xn, nbr[s], k, pas).astype(np.float64)
            if time_only:
                keep = np.zeros(32, bool)
                keep[2:30:5] = True
                w = w * keep
            AtA += w.T @ w
            Atb += w.T @ X[s, k].astype(np.float64)
        lam = 1e-10 * np.trace(AtA) / 32
        Wl[pas] = np.linalg.lstsq(AtA + lam * np.eye(32), Atb, rcond=None)[0]
    return Wl


def closed_loop(X, nbr, par, delta, predict, post=None):
    """Code every sample in time order (first pass: even nodes, second pass: odd nodes).
    predict(k, pas, sel, win) -> (mu, s); post(k, pas, sel, i) is called after the indices i are known.
    Returns decoded values, bits per sample, indices."""
    N, K = X.shape[0] - 1, X.shape[1]
    dec = np.zeros_like(X)
    bits = np.zeros((N, K), np.float32)
    idxs = np.zeros((N, K), np.int32)
    sels = [np.where(par == 0)[0], np.where(par == 1)[0]]
    for k in range(K):
        for pas in (0, 1):
            sel = sels[pas]
            win = window_np(dec, nbr[sel], k, pas)
            mu, s = predict(k, pas, sel, win)
            i = np.rint((X[sel, k] - mu) / delta)
            dec[sel, k] = mu + i * delta
            bits[sel, k] = logistic_bits_np(i, s)
            idxs[sel, k] = i
            if post is not None:
                post(k, pas, sel, i)
    return dec, bits, idxs


def linear_coder(X, nbr, par, delta, Wl, beta=0.7, c0=0.35, c1=0.9):
    """Linear prediction with a backward-adaptive scale: s = c0 + c1 x (running mean of |index|)."""
    N = X.shape[0] - 1
    ema = np.zeros(N)

    def predict(k, pas, sel, win):
        return win @ Wl[pas], c0 + c1 * ema[sel]

    def post(k, pas, sel, i):
        ema[sel] = beta * ema[sel] + (1 - beta) * np.abs(i)

    return closed_loop(X, nbr, par, delta, predict, post)


def slog(x, delta):
    import jax.numpy as jnp
    return jnp.sign(x) * jnp.log1p(jnp.abs(x) / delta) / np.log1p(1.0 / delta)


def rlog(r):
    import jax.numpy as jnp
    return jnp.sign(r) * jnp.log1p(jnp.abs(r)) / 3.0


def make_model(kind, n_h=32, n_ch=48, dil=(1, 2, 4, 8)):
    """Predictor = linear part (as in the linear coder) + a network that outputs a correction of the
    mean (in units of its own predicted scale) and the scale of the logistic code."""
    import jax
    import jax.numpy as jnp
    n_in = LAGS * 5 + 3 + N_RES

    def init(key, Wl):
        ks = jax.random.split(key, 12)
        p = dict(Wl=jnp.asarray(Wl, jnp.float32), wmu=jnp.zeros(n_h if kind == "lstm" else n_ch),
                 ws=jnp.zeros(n_h if kind == "lstm" else n_ch), bs=jnp.asarray(0.0))
        if kind == "lstm":
            s = 1 / np.sqrt(n_h)
            p.update(Wx=jax.random.uniform(ks[0], (n_in, 4 * n_h), minval=-s, maxval=s),
                     Wh=jax.random.uniform(ks[1], (n_h, 4 * n_h), minval=-s, maxval=s),
                     b=jnp.zeros(4 * n_h).at[n_h:2 * n_h].set(1.0))
        else:
            p.update(W0=jax.random.normal(ks[0], (n_in, n_ch)) * np.sqrt(1.0 / n_in), b0=jnp.zeros(n_ch),
                     Wa=jnp.stack([jax.random.normal(ks[2 + i], (n_ch, n_ch)) * np.sqrt(1.0 / n_ch) for i in range(len(dil))]),
                     Wb=jnp.stack([jax.random.normal(ks[6 + i], (n_ch, n_ch)) * np.sqrt(1.0 / n_ch) for i in range(len(dil))]),
                     bb=jnp.zeros((len(dil), n_ch)))
        return p

    def lstm_step(p, hc, z):
        h, c = hc
        g = z @ p["Wx"] + h @ p["Wh"] + p["b"]
        i, f, gg, o = jnp.split(g, 4, axis=-1)
        c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(gg)
        h = jax.nn.sigmoid(o) * jnp.tanh(c)
        return (h, c)

    def tcn_seq(p, z):                      # z [B, K, n_in] -> hidden [B, K, n_ch]
        h = jnp.tanh(z @ p["W0"] + p["b0"])
        K = h.shape[1]
        for i, d in enumerate(dil):
            hs = jnp.pad(h, ((0, 0), (d, 0), (0, 0)))[:, :K]
            h = h + jax.nn.gelu(h @ p["Wa"][i] + hs @ p["Wb"][i] + p["bb"][i])
        return h

    def head(p, hid, win, flag, delta):
        lin = (win * jnp.where(flag[..., None] > 0.5, p["Wl"][1], p["Wl"][0])).sum(-1)
        s = jnp.clip(jnp.exp(hid @ p["ws"] + p["bs"]), 0.05, 1e7)
        return lin + s * delta * (hid @ p["wmu"]), s

    def seq_forward(p, win, flag, delta, res):   # win [B, K, 32], flag [B], res [B, K, N_RES]
        fl = jnp.broadcast_to(flag[:, None], win.shape[:2])
        z = jnp.concatenate([slog(win, delta), fl[..., None], rlog(res)], -1)
        if kind == "lstm":
            B = win.shape[0]
            h0 = (jnp.zeros((B, n_h)), jnp.zeros((B, n_h)))

            def f(hc, zk):
                hc = lstm_step(p, hc, zk)
                return hc, hc[0]
            _, hid = jax.lax.scan(f, h0, z.transpose(1, 0, 2))
            hid = hid.transpose(1, 0, 2)
        else:
            hid = tcn_seq(p, z)
        return head(p, hid, win, fl, delta)

    return dict(init=init, seq_forward=seq_forward, lstm_step=lstm_step, tcn_seq=tcn_seq, head=head, kind=kind, n_h=n_h, n_ch=n_ch,
                rf=1 + sum(dil))


def train_coder(kind, Xtr, nbr, par, delta, Wl, steps=1200, batch=256, lr=2e-3, seed=0, log=print):
    import jax
    import jax.numpy as jnp
    import optax
    M = make_model(kind)
    params = M["init"](jax.random.PRNGKey(seed), Wl)
    Wl0 = jnp.asarray(Wl, jnp.float32)          # fixed copy: its residuals are an input of the network
    Xj, nbrj, parj = jnp.asarray(Xtr), jnp.asarray(nbr), jnp.asarray(par, jnp.float32)
    N, K = Xtr.shape[0] - 1, Xtr.shape[1]

    def bits_fn(e, s):
        a = (e + 0.5) / s
        b = (e - 0.5) / s
        d = jax.nn.sigmoid(a) - jax.nn.sigmoid(b)
        mm = jnp.abs(e) / s
        lp = -mm - 2 * jax.nn.softplus(-mm) - jnp.log(s)
        return -jnp.where(d > 1e-7, jnp.log(jnp.maximum(d, 1e-12)), lp) / np.log(2.0)

    def windows(xn, flag):                  # xn [B, 5, K] -> [B, K, 32]
        lag = [jnp.pad(xn, ((0, 0), (0, 0), (l, 0)))[..., :K] for l in range(1, LAGS + 1)]
        lagged = jnp.stack(lag, 1).reshape(xn.shape[0], LAGS * 5, K)
        cur = xn[:, jnp.array([1, 3]), :] * flag[:, None, None]
        return jnp.concatenate([lagged, cur], 1).transpose(0, 2, 1)

    def loss(p, idx, key):
        xn = Xj[nbrj[idx]]
        noise = jax.random.uniform(key, xn.shape, minval=-delta / 2, maxval=delta / 2)
        xn = jnp.where(nbrj[idx][:, :, None] == N, 0.0, xn + noise)
        flag = parj[idx]
        w = windows(xn, flag)
        lin0 = (w * jnp.where(flag[:, None, None] > 0.5, Wl0[1], Wl0[0])).sum(-1)
        r = (xn[:, 2, :] - lin0) / delta          # residual of the fixed linear predictor, as the decoder sees it
        res = jnp.stack([jnp.pad(r, ((0, 0), (l, 0)))[:, :K] for l in range(1, N_RES + 1)], -1)
        mu, s = M["seq_forward"](p, w, flag, delta, res)
        return jnp.mean(bits_fn((Xj[idx] - mu) / delta, s))

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.05)))
    state = opt.init(params)

    @jax.jit
    def step(p, s, key):
        k1, k2 = jax.random.split(key)
        idx = jax.random.randint(k1, (batch,), 0, N)
        l, g = jax.value_and_grad(loss)(p, idx, k2)
        u, s = opt.update(g, s)
        return optax.apply_updates(p, u), s, l

    key = jax.random.PRNGKey(seed + 7)
    t0 = time.time()
    hist = []
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, l = step(params, state, k)
        if i % 100 == 0 or i == steps - 1:
            hist.append((i, float(l)))
            if i % 300 == 0 or i == steps - 1:
                log(f"   {kind} step {i}: {float(l):.3f} bits per sample in training ({time.time() - t0:.0f} s)")
    return M, params, hist


def neural_coder(M, params, X, nbr, par, delta, Wl):
    """Closed-loop coding with a trained LSTM or TCN predictor."""
    import jax
    import jax.numpy as jnp
    N, K = X.shape[0] - 1, X.shape[1]
    kind = M["kind"]
    n_in = LAGS * 5 + 3 + N_RES
    Wl0 = np.asarray(Wl, np.float32)
    R = np.zeros((N, N_RES), np.float32)        # earlier residuals of the fixed linear predictor, newest first
    last = dict(mu=np.zeros(N, np.float32), lin=np.zeros(N, np.float32))

    def post(k, pas, sel, i):
        r = (last["mu"][sel] + i * delta - last["lin"][sel]) / delta
        R[sel, 1:] = R[sel, :-1]
        R[sel, 0] = r

    if kind == "lstm":
        H = np.zeros((N, M["n_h"]), np.float32)
        Cc = np.zeros((N, M["n_h"]), np.float32)

        @jax.jit
        def stepf(p, h, c, win, flag, res):
            z = jnp.concatenate([slog(win, delta), flag[:, None], rlog(res)], -1)
            h, c = M["lstm_step"](p, (h, c), z)
            mu, s = M["head"](p, h, win, flag, delta)
            return h, c, mu, s

        def predict(k, pas, sel, win):
            flag = np.full(len(sel), float(pas), np.float32)
            h, c, mu, s = stepf(params, H[sel], Cc[sel], win, flag, R[sel])
            H[sel] = np.asarray(h)
            Cc[sel] = np.asarray(c)
            mu = np.asarray(mu)
            last["mu"][sel] = mu
            last["lin"][sel] = win @ Wl0[pas]
            return mu, np.asarray(s)
    else:
        Z = np.zeros((N, K, n_in), np.float32)

        @jax.jit
        def seqf(p, z, win, flag):
            hid = M["tcn_seq"](p, z)[:, -1]
            return M["head"](p, hid, win, flag, delta)

        slog_j = jax.jit(lambda w: slog(w, delta))
        rlog_j = jax.jit(rlog)
        nw = LAGS * 5 + 2
        Rf = M["rf"]

        def predict(k, pas, sel, win):
            flag = np.full(len(sel), float(pas), np.float32)
            Z[sel, k, :nw] = np.asarray(slog_j(win))
            Z[sel, k, nw] = pas
            Z[sel, k, nw + 1:] = np.asarray(rlog_j(R[sel]))
            k0 = max(0, k - Rf + 1)
            z = Z[sel, k0:k + 1]
            if z.shape[1] < Rf:
                z = np.concatenate([np.zeros((len(sel), Rf - z.shape[1], n_in), np.float32), z], 1)
            mu, s = seqf(params, z, win, flag)
            mu = np.asarray(mu)
            last["mu"][sel] = mu
            last["lin"][sel] = win @ Wl0[pas]
            return mu, np.asarray(s)

    return closed_loop(X, nbr, par, delta, predict, post)


def zfp_rd(X, sizes, tols):
    """ZFP on every stored array [K, ns]: bits per sample and rms error (arrays have unit rms)."""
    out = []
    for tol in tols:
        codec = T.zfp_codec(tol)
        nb = e2 = n = 0
        o = 0
        for ns in sizes:
            A = np.ascontiguousarray(X[o:o + ns].T.astype(np.float64))
            Ad, b = codec(A)
            nb += b
            e2 += float(((Ad - A) ** 2).sum())
            n += A.size
            o += ns
        out.append(dict(tol=tol, bits=8.0 * nb / n, err=float(np.sqrt(e2 / n))))
    return out


def dct_rd(X, sizes, deltas, n_band=32):
    """Transform coder: 2D DCT of every array, uniform quantiser, logistic code with one scale per
    frequency band (ideal arithmetic coding; the 32 scales per array are not counted)."""
    from scipy.fft import dctn, idctn
    out = []
    for dq in deltas:
        bits = e2 = n = 0.0
        o = 0
        for ns in sizes:
            A = X[o:o + ns].T.astype(np.float64)
            o += ns
            Cc = dctn(A, norm="ortho")
            kt, kx = np.meshgrid(np.arange(A.shape[0]) / A.shape[0], np.arange(A.shape[1]) / A.shape[1], indexing="ij")
            r = np.sqrt(kt ** 2 + kx ** 2).ravel()
            band = np.minimum((np.argsort(np.argsort(r)) * n_band) // r.size, n_band - 1)
            I = np.rint(Cc / dq)
            e2 += float(((idctn(I * dq, norm="ortho") - A) ** 2).sum())
            n += A.size
            ii = I.ravel()
            for bnd in range(n_band):
                v = ii[band == bnd]
                mabs = np.abs(v).mean()
                best = min(float(logistic_bits_np(v, s).sum()) for s in (0.08, 0.15, 0.3, 0.5 * mabs + 0.2, mabs + 0.2, 1.5 * mabs + 0.2, 2.5 * mabs + 0.2))
                bits += best
        out.append(dict(delta=dq, bits=bits / n, err=float(np.sqrt(e2 / n))))
    return out


def run_coders(kind, targets=(1e-3, 1e-4), steps=1200, log=print, n_test=None):
    """Train one predictor per target rms error and code the test scenarios in closed loop."""
    lay, m = layout()
    Xtr, nbr_tr, par_tr, _ = coder_arrays(TRAIN, lay)
    Xte, nbr_te, par_te, sizes = coder_arrays(TEST if n_test is None else TEST[:n_test], lay)
    rng = np.random.default_rng(0)
    res = dict(kind=kind, n_train=int(Xtr.shape[0] - 1), n_test=int(Xte.shape[0] - 1), K=int(Xte.shape[1]), rows=[])
    for tgt in targets:
        delta = float(np.sqrt(12.0) * tgt)
        Wl = fit_linear(Xtr, nbr_tr, par_tr, delta, rng)
        row = dict(target=tgt, delta=delta)
        if kind == "linear":
            Wt = fit_linear(Xtr, nbr_tr, par_tr, delta, rng, time_only=True)
            for name, W_ in (("linear_time", Wt), ("linear_spacetime", Wl)):
                best = None
                for c0, c1, beta in ((0.3, 0.6, 0.6), (0.35, 0.9, 0.7), (0.3, 1.2, 0.8), (0.5, 0.9, 0.5)):
                    dec, bits, idxs = linear_coder(Xte, nbr_te, par_te, delta, W_, beta=beta, c0=c0, c1=c1)
                    b = float(bits.mean())
                    if best is None or b < best[0]:
                        best = (b, float(np.sqrt(np.mean((dec[:-1] - Xte[:-1]) ** 2))), (c0, c1, beta), idxs)
                row[name] = dict(bits=best[0], err=best[1], scale_model=best[2])
                v, c = np.unique(best[3], return_counts=True)
                pr = c / c.sum()
                row[name]["static_entropy_bits"] = float(-(pr * np.log2(pr)).sum())
                log(f"  target {tgt:g}: {name}: {best[0]:.3f} bits per sample, rms error {best[1]:.2e}, static entropy {row[name]['static_entropy_bits']:.3f}")
            I0 = np.rint(Xte[:-1] / delta)
            v, c = np.unique(I0, return_counts=True)
            pr = c / c.sum()
            row["pcm_entropy_bits"] = float(-(pr * np.log2(pr)).sum())
        else:
            M, params, hist = train_coder(kind, Xtr, nbr_tr, par_tr, delta, Wl, steps=steps, log=log)
            t0 = time.time()
            dec, bits, idxs = neural_coder(M, params, Xte, nbr_te, par_te, delta, Wl)
            row[kind] = dict(bits=float(bits.mean()), err=float(np.sqrt(np.mean((dec[:-1] - Xte[:-1]) ** 2))), train_hist=hist,
                             n_params=int(sum(np.size(v) for v in params.values())))
            log(f"  target {tgt:g}: {kind}: {row[kind]['bits']:.3f} bits per sample, rms error {row[kind]['err']:.2e} (closed loop {time.time() - t0:.0f} s)")
        res["rows"].append(row)
    if kind == "linear":
        res["zfp"] = zfp_rd(Xte, sizes, (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5))
        res["dct"] = dct_rd(Xte, sizes, [np.sqrt(12.0) * t for t in (3e-3, 1e-3, 3e-4, 1e-4, 3e-5)])
        for r in res["zfp"]:
            log(f"  ZFP tolerance {r['tol']:g}: {r['bits']:.3f} bits per sample, rms error {r['err']:.2e}")
        for r in res["dct"]:
            log(f"  DCT step {r['delta']:.2e}: {r['bits']:.3f} bits per sample, rms error {r['err']:.2e}")
    json.dump(res, open(os.path.join(OUT, f"coder_{kind}.json"), "w"))
    return res


# ============================================================================= M5: neural field on the sheet of one wall
def run_siren(widths=(16, 32, 64, 128), steps=6000, batch=4096, scen="C", line=16, log=print):
    import jax
    import jax.numpy as jnp
    import optax
    lay, m = layout()
    L = D.load(scen)["lines"][::4].astype(np.float64)
    idx = lay.v_slice(line).start + np.arange(81)
    A = L[:, idx]                                              # [251, 81] sheet: time x depth
    A = A / np.sqrt(np.mean(A ** 2))
    lam = 250.0 / 5.5
    tt = np.arange(A.shape[0]) * 0.04 * 5.5
    zz = np.arange(81) * 5.0 / lam
    Tg, Zg = np.meshgrid(tt, zz, indexing="ij")
    Xc = jnp.asarray(np.stack([Zg.ravel(), Tg.ravel()], 1), jnp.float32)
    y = jnp.asarray(A.ravel(), jnp.float32)
    W0 = 30.0

    def init(key, width, depth=3):
        sizes = [2] + [width] * depth + [1]
        ps = []
        for i in range(len(sizes) - 1):
            key, k1, k2 = jax.random.split(key, 3)
            a, b = sizes[i], sizes[i + 1]
            lim = 0.25 if i == 0 else np.sqrt(6.0 / a) / W0
            bias = jax.random.uniform(k2, (b,), minval=-np.pi / W0, maxval=np.pi / W0) if i == 0 else jnp.zeros(b)
            ps.append((jax.random.uniform(k1, (a, b), minval=-lim, maxval=lim), bias))
        return ps

    def net(ps, x):
        hdn = x
        for Wt, b in ps[:-1]:
            hdn = jnp.sin(W0 * (hdn @ Wt + b))
        Wt, b = ps[-1]
        return (hdn @ Wt + b)[:, 0] * W0

    out = dict(values=int(A.size), rows=[])
    for w in widths:
        ps = init(jax.random.PRNGKey(0), w)
        opt = optax.adam(optax.cosine_decay_schedule(1e-3, steps, alpha=0.01))
        st = opt.init(ps)

        @jax.jit
        def step(ps, st, key):
            ib = jax.random.randint(key, (batch,), 0, Xc.shape[0])
            l, g = jax.value_and_grad(lambda q: jnp.mean((net(q, Xc[ib]) - y[ib]) ** 2))(ps)
            u, st = opt.update(g, st)
            return optax.apply_updates(ps, u), st, l

        t0 = time.time()
        key = jax.random.PRNGKey(1)
        for i in range(steps):
            key, kk = jax.random.split(key)
            ps, st, l = step(ps, st, kk)
        err = float(jnp.sqrt(jnp.mean((net(ps, Xc) - y) ** 2)))
        npar = int(sum(a.size + b.size for a, b in ps))
        out["rows"].append(dict(width=w, params=npar, bytes_f32=4 * npar, err=err, seconds=time.time() - t0))
        log(f"  SIREN width {w}: {npar} parameters ({4 * npar} bytes as float32), rms error {err:.3e}, {time.time() - t0:.0f} s")
    # the same sheet as stored nodes + coder: every 4th node, ZFP, fitted interpolation back to 81 nodes
    Lf = D.load(scen)["lines"].astype(np.float64)[:, idx]
    st_nodes = np.arange(0, 81, 4)
    W, _ = T._fit_weights(Lf.T @ Lf, st_nodes, 12, 3e-4)
    S = np.ascontiguousarray(A[:, st_nodes])
    for tol in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        Sd, nb = T.zfp_codec(tol)(S)
        err = float(np.sqrt(np.mean((Sd @ W.T - A) ** 2)))
        out.setdefault("stored_nodes", []).append(dict(tol=tol, bytes=int(nb), weights_bytes=int(60 * 12 * 2), err=err))
        log(f"  stored nodes + ZFP tolerance {tol:g}: {nb} bytes (+ {60 * 12 * 2} bytes of weights), rms error {err:.3e}")
    json.dump(out, open(os.path.join(OUT, "siren_wall.json"), "w"))
    return out


# ============================================================================= M6: learned restore of a surface site from the wall traces of its tile
def restore_data(scens, lay, p=4, sub=4):
    """Tile x 1900-2100 m, z 0-200 m (basin centre). Inputs: stored traces of its three walls
    (every p-th node, 25 Hz); output: the displacement at the surface in the middle of the tile."""
    left = lay.v_slice(15).start + np.arange(0, 41, p)
    right = lay.v_slice(17).start + np.arange(0, 41, p)
    bottom = lay.h_slice(1).start + np.arange(300 + p, 340, p)
    idx = np.concatenate([left, right, bottom])
    site = lay.v_slice(16).start
    Xs, ys = [], []
    for s in scens:
        L = D.load(s)["lines"][::sub].astype(np.float64)
        sc = np.sqrt(np.mean(L[:, idx] ** 2))
        Xs.append(L[:, idx] / sc)
        ys.append(L[:, site] / sc)
    return np.stack(Xs), np.stack(ys)           # [S, K, C], [S, K]


def run_restore(n_train_list=(4, 8, 18), half=20, steps=2000, log=print):
    """Wall traces of a tile -> displacement at a surface site, learned from ruptures and tested on others.
    Of n training ruptures the last quarter is held out to choose the ridge term or the stopping step.
    Models: linear filter over +-half samples (ridge), 1D CNN and LSTM alone, and CNN and LSTM trained
    on what the linear filter leaves (hybrids)."""
    import jax
    import jax.numpy as jnp
    import optax
    lay, m = layout()
    Xtr_all, ytr_all = restore_data(TRAIN, lay)
    Xte, yte = restore_data(TEST, lay)
    K, C = Xte.shape[1], Xte.shape[2]
    out = dict(channels=int(C), window=2 * half + 1, n_test=int(Xte.shape[0]), rows=[], window_scan=[])

    def windows(X, hw):                       # [S, K, C] -> [S, K, (2 hw + 1) C]
        Xp = np.pad(X, ((0, 0), (hw, hw), (0, 0)))
        return np.stack([Xp[:, l:l + K] for l in range(2 * hw + 1)], 2).reshape(X.shape[0], K, -1)

    def rel(pred, y):
        return float(np.sqrt(((pred - y) ** 2).sum() / (y ** 2).sum()))

    def ridge(Xa, ya, Xv, yv, hw):
        Wa, Wv = windows(Xa, hw), windows(Xv, hw)
        A, b = Wa.reshape(-1, Wa.shape[-1]), ya.ravel()
        G, g = A.T @ A, A.T @ b
        best = None
        for lam in (1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
            w = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), g)
            e = rel(Wv.reshape(-1, Wv.shape[-1]) @ w, yv.ravel())
            if best is None or e < best[0]:
                best = (e, lam, w)
        return best

    kw = 2 * (half // 3) + 3                      # three layers of this width see about +-half samples

    def cnn_init(key, ch=32):
        ks = jax.random.split(key, 4)
        he = lambda k, shp, fan: jax.random.normal(k, shp) * np.sqrt(1.0 / fan)
        return dict(c1=he(ks[0], (ch, C, kw), C * kw), c2=he(ks[1], (ch, ch, kw), ch * kw), c3=he(ks[2], (ch, ch, kw), ch * kw),
                    c4=jnp.zeros((1, ch, 1)))

    def cnn(p, X):
        x = X.transpose(0, 2, 1)
        cv = lambda x, w: jax.lax.conv_general_dilated(x, w, (1,), "SAME", dimension_numbers=("NCH", "OIH", "NCH"))
        h = jax.nn.gelu(cv(x, p["c1"]))
        h = jax.nn.gelu(cv(h, p["c2"]))
        h = jax.nn.gelu(cv(h, p["c3"]))
        return cv(h, p["c4"])[:, 0]

    def lstm_init(key, nh=48):
        ks = jax.random.split(key, 3)
        sc = 1 / np.sqrt(nh)
        return dict(Wx=jax.random.uniform(ks[0], (C, 4 * nh), minval=-sc, maxval=sc),
                    Wh=jax.random.uniform(ks[1], (nh, 4 * nh), minval=-sc, maxval=sc),
                    b=jnp.zeros(4 * nh).at[nh:2 * nh].set(1.0), wo=jnp.zeros(nh))

    def lstm(p, X):                           # the output at step k is read after the input of step k + half
        nh = p["wo"].shape[0]
        Xs = jnp.pad(X, ((0, 0), (0, half), (0, 0)))

        def f(hc, x):
            h, c = hc
            g = x @ p["Wx"] + h @ p["Wh"] + p["b"]
            i, ff, gg, o = jnp.split(g, 4, axis=-1)
            c = jax.nn.sigmoid(ff) * c + jax.nn.sigmoid(i) * jnp.tanh(gg)
            h = jax.nn.sigmoid(o) * jnp.tanh(c)
            return (h, c), h
        B = X.shape[0]
        _, hs = jax.lax.scan(f, (jnp.zeros((B, nh)), jnp.zeros((B, nh))), Xs.transpose(1, 0, 2))
        return (hs @ p["wo"]).transpose(1, 0)[:, half:]

    def train_net(init, fwd, Xa, ta, Xv, tv, scale_a, scale_v):
        """Fit fwd to targets ta (errors relative to scale_a); keep the parameters of the best validation step."""
        Xa, ta, Xv, tv = (jnp.asarray(a, jnp.float32) for a in (Xa, ta, Xv, tv))
        params = init(jax.random.PRNGKey(0))
        opt = optax.chain(optax.clip_by_global_norm(1.0),
                          optax.adamw(optax.cosine_decay_schedule(2e-3, steps, alpha=0.02), weight_decay=1e-4))
        st = opt.init(params)
        lossf = lambda p, X, t, sc: jnp.sum((fwd(p, X) - t) ** 2) / sc

        @jax.jit
        def step(p, st):
            l, g = jax.value_and_grad(lossf)(p, Xa, ta, scale_a)
            u, st = opt.update(g, st, p)
            return optax.apply_updates(p, u), st, l

        vloss = jax.jit(lambda p: lossf(p, Xv, tv, scale_v))
        best = (np.inf, params, 0)
        for i in range(steps):
            params, st, l = step(params, st)
            if i % 50 == 49:
                v = float(vloss(params))
                if v < best[0]:
                    best = (v, params, i + 1)
        return best[1], best[2], jax.jit(fwd)

    for ntr in n_train_list:
        nv = max(1, ntr // 4)
        Xa, ya, Xv, yv = Xtr_all[:ntr - nv], ytr_all[:ntr - nv], Xtr_all[ntr - nv:ntr], ytr_all[ntr - nv:ntr]
        row = dict(n_train=ntr, n_fit=ntr - nv, n_validation=nv)
        ev, lam, w = ridge(Xa, ya, Xv, yv, half)
        lin = lambda X: windows(X, half) @ w
        row["linear"] = dict(test=rel(lin(Xte), yte), validation=ev, train=rel(lin(Xa), ya), ridge=lam, n_params=int(w.size))
        ra, rv, rt = ya - lin(Xa), yv - lin(Xv), yte - lin(Xte)
        sa, sv = float((ya ** 2).sum()), float((yv ** 2).sum())
        for name, init, fwd in (("cnn", cnn_init, cnn), ("lstm", lstm_init, lstm)):
            t0 = time.time()
            p1, i1, f1 = train_net(init, fwd, Xa, ya, Xv, yv, sa, sv)
            pt = np.asarray(f1(p1, jnp.asarray(Xte, jnp.float32)))
            row[name] = dict(test=rel(pt, yte), train=rel(np.asarray(f1(p1, jnp.asarray(Xa, jnp.float32))), ya), stop_step=i1,
                             n_params=int(sum(np.size(v) for v in p1.values())), seconds=time.time() - t0)
            p2, i2, f2 = train_net(init, fwd, Xa, ra, Xv, rv, sa, sv)
            pt = np.asarray(f2(p2, jnp.asarray(Xte, jnp.float32)))
            row["linear+" + name] = dict(test=rel(lin(Xte) + pt, yte), stop_step=i2,
                                         train=rel(lin(Xa) + np.asarray(f2(p2, jnp.asarray(Xa, jnp.float32))), ya))
        out["rows"].append(row)
        log(f"  {ntr} training ruptures ({nv} held out): test error linear filter {row['linear']['test']:.4f}, "
            f"1D CNN {row['cnn']['test']:.4f}, LSTM {row['lstm']['test']:.4f}, "
            f"linear + CNN {row['linear+cnn']['test']:.4f}, linear + LSTM {row['linear+lstm']['test']:.4f}")
    ntr = n_train_list[-1]
    nv = max(1, ntr // 4)
    for hw in (4, 8, 12, 20, 30, 40):
        ev, lam, w = ridge(Xtr_all[:ntr - nv], ytr_all[:ntr - nv], Xtr_all[ntr - nv:ntr], ytr_all[ntr - nv:ntr], hw)
        e = rel(windows(Xte, hw) @ w, yte)
        out["window_scan"].append(dict(half=hw, seconds=hw * 0.04, test=e, validation=ev, ridge=lam, n_params=int(w.size)))
        log(f"  linear filter, window +-{hw * 0.04:.2f} s: test error {e:.4f} (validation {ev:.4f}, {w.size} weights)")
    json.dump(out, open(os.path.join(OUT, "restore_results.json"), "w"))
    return out
