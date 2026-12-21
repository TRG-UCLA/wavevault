"""Neural-field (SIREN) compression of one space-time block of model problem 1.

Block: x 2000-2200 m, z 0-200 m (41 x 41 nodes, soft basin sediments), t 2-6 s (3201 steps).
The network maps (x, z, t) -> u. Coordinates are scaled so that one unit is one shortest
wavelength in space (Vs,min / fmax) and one period of fmax in time, and the first layer is
initialised to cover that band. Trained on every 4th step, tested on steps never seen in training.
"""
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

WD = os.environ.get("CS_WORKDIR") or "."
C = os.path.join(WD, ".cache", "mp1")
U = np.load(os.path.join(C, "uA_roi.npy"), mmap_mode="r")          # ROI rows 0..80, global columns 200..640
n0, n1 = 1600, 4800
blk = np.asarray(U[n0:n1 + 1, :41, 200:241], dtype=np.float32)       # global columns 400..440
dt, h, fmax, vmin = 1.25e-3, 5.0, 5.5, 250.0
lam = vmin / fmax
tt = (np.arange(n1 - n0 + 1) * dt * fmax).astype(np.float32)
zz = (np.arange(41) * h / lam).astype(np.float32)
xx = (np.arange(41) * h / lam).astype(np.float32)
scale = float(blk.std())
n_nyq = (200.0 / (lam / 2) + 1) ** 2 * (2 * fmax * (n1 - n0) * dt)
print("block", blk.shape, "rms %.3e" % scale, "| raw values %d | space-time Nyquist samples %.0f" % (blk.size, n_nyq))

train_t = np.arange(0, blk.shape[0], 4)
test_t = np.arange(2, blk.shape[0], 20)


def make(tidx):
    T, Z, X = np.meshgrid(tt[tidx], zz, xx, indexing="ij")
    return np.stack([X.ravel(), Z.ravel(), T.ravel()], 1).astype(np.float32), (blk[tidx] / scale).ravel()


Xtr, ytr = make(train_t)
Xte, yte = make(test_t)
Xtr_j, ytr_j = jnp.asarray(Xtr), jnp.asarray(ytr)
W0 = 30.0


def init(key, width, depth):
    sizes = [3] + [width] * depth + [1]
    params = []
    for i in range(len(sizes) - 1):
        key, k1, k2 = jax.random.split(key, 3)
        m, n = sizes[i], sizes[i + 1]
        if i == 0:
            lim = 0.25                                   # W0*lim = 7.5 rad/unit ~ 1.2 x the band edge (2 pi)
            b = jax.random.uniform(k2, (n,), minval=-np.pi / W0, maxval=np.pi / W0)
        else:
            lim = np.sqrt(6.0 / m) / W0
            b = jnp.zeros(n)
        params.append((jax.random.uniform(k1, (m, n), minval=-lim, maxval=lim), b))
    return params


def net(params, x):
    hdn = x
    for Wt, b in params[:-1]:
        hdn = jnp.sin(W0 * (hdn @ Wt + b))
    Wt, b = params[-1]
    return (hdn @ Wt + b)[:, 0] * W0


def loss_fn(params, x, y):
    return jnp.mean((net(params, x) - y) ** 2)


def n_params(params):
    return int(sum(Wt.size + b.size for Wt, b in params))


def train(width, depth=3, steps=15000, batch=8192, lr=5e-4, seed=0):
    key = jax.random.PRNGKey(seed)
    params = init(key, width, depth)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.01)
    opt = optax.adam(sched)
    state = opt.init(params)

    @jax.jit
    def step(params, state, key):
        idx = jax.random.randint(key, (batch,), 0, Xtr_j.shape[0])
        l, g = jax.value_and_grad(loss_fn)(params, Xtr_j[idx], ytr_j[idx])
        upd, state = opt.update(g, state)
        return optax.apply_updates(params, upd), state, l

    pred = jax.jit(net)
    t0 = time.time()
    hist = []
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, l = step(params, state, k)
        if i % 1000 == 0 or i == steps - 1:
            hist.append((i, float(l)))
    sec = time.time() - t0
    err = []
    for X_, y_ in ((Xtr, ytr), (Xte, yte)):
        num = den = 0.0
        for s in range(0, X_.shape[0], 200000):
            p = np.asarray(pred(params, jnp.asarray(X_[s:s + 200000])))
            num += float(np.sum((p - y_[s:s + 200000]) ** 2))
            den += float(np.sum(y_[s:s + 200000] ** 2))
        err.append(float(np.sqrt(num / den)))
    return dict(width=width, depth=depth, params=n_params(params), steps=steps, seconds=sec,
                train_err=err[0], test_err=err[1], loss_hist=hist)


if __name__ == "__main__" or True:
    widths = [int(w) for w in os.environ.get("SIREN_WIDTHS", "24,48,96,160").split(",")]
    steps = int(os.environ.get("SIREN_STEPS", "15000"))
    out = dict(block_values=int(blk.size), nyquist_samples=float(n_nyq), runs=[])
    for w in widths:
        r = train(w, steps=steps)
        out["runs"].append(r)
        print("width %d: %d parameters (%.2f x Nyquist count), %d steps in %.0f s, rel. L2 error train %.3f, held-out steps %.3f"
              % (w, r["params"], r["params"] / n_nyq, steps, r["seconds"], r["train_err"], r["test_err"]), flush=True)
        with open(os.path.join(C, "siren_results.json"), "w") as f:
            json.dump(out, f)
