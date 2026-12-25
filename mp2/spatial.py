# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
"""Coarse-to-fine prediction using donors on the same vertical face."""

import numpy as np

weights = {
    2: np.array([1, 1]) / 2,
    4: np.array([-1, 9, 9, -1]) / 16,
    6: np.array([3, -25, 150, 150, -25, 3]) / 256,
    8: np.array([-5, 49, -245, 1225, 1225, -245, 49, -5]) / 2048,
}
assert all(x.sum() == 1 for x in weights.values())


def plan(ticks):
    vals = ticks.tolist()
    lookup = {tuple(x): i for i, x in enumerate(vals)}
    if len(lookup) != len(vals):
        raise ValueError("duplicate prescribed node coordinates")
    active = np.ones(len(vals), bool)
    layers = []
    for scale in (1, 2, 4, 8, 16, 32):
        for ax in range(3):
            ds = np.diff(np.unique(ticks[:, ax]))
            if not len(ds):
                continue
            step = int(ds.min()) * scale
            test = np.flatnonzero(active & ((ticks[:, ax] % (2 * step)) == step))
            # Nodes on a vertical face must only use donors within that face.
            if ax < 2:
                u = ticks[:, ax]
                test = test[(u[test] != u.min()) & (u[test] != u.max())]
            todo = {j: [] for j in weights}
            for i in test:
                x = vals[i].copy()
                neighbors = []
                for z in (1, 3, 5, 7):
                    x[ax] = vals[i][ax] - z * step
                    a = lookup.get(tuple(x))
                    x[ax] = vals[i][ax] + z * step
                    b = lookup.get(tuple(x))
                    if a is None or b is None or not active[a] or not active[b]:
                        break
                    neighbors = [a] + neighbors + [b]
                if neighbors:
                    todo[len(neighbors)].append([i] + neighbors)
            for j, group in todo.items():
                if not group:
                    continue
                t = np.array(group, dtype=int)
                active[t[:, 0]] = False
                layers.append(t)
    layers.append(np.flatnonzero(active)[:, None])
    active[:] = False
    for layer in reversed(layers):
        assert active[layer[:, 1:]].all() and not active[layer[:, 0]].any()
        active[layer[:, 0]] = True
        for st in range(0, len(layer), 96):
            yield layer[st : st + 96]
    assert active.all()


def pred(z, r):
    if r.shape[1] == 1:
        return 0.0
    w = weights[r.shape[1] - 1]
    v = z[r[:, 1]] * w[0]
    for j in range(1, len(w)):
        v += z[r[:, j + 1]] * w[j]
    return v
