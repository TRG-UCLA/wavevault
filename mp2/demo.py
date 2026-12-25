# SPDX-License-Identifier: GPL-3.0-only
"""Generate a tiny 3-D elastic recording and check the central node analytically."""

import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .archive import convert, query
from .codec import N, dt
from .replay import CORNERS
from .shared import HISTORY, MESH, ORDER

H, RHO, VS, VP = 10.0, 2000.0, 100.0, 200.0
MU, LAMBDA = RHO * VS**2, RHO * (VP**2 - 2 * VS**2)


def _exact(rows):
    bits = np.ascontiguousarray(rows, dtype="<f8").view("<u8").copy()
    for _ in range(ORDER):
        bits[:, 1:] -= bits[:, :-1]
    values = (bits << 1) ^ (-(bits >> 63))
    return b"E" + values.view("u1").reshape(*rows.shape, 8).transpose(2, 0, 1).tobytes()


def make_recording(directory):
    """Eight Hex8 cells, 26 prescribed boundary nodes and a free interior node."""
    directory = Path(directory)
    directory.mkdir()
    grid = dict(
        format="hercules-wavevault-grid-2",
        grid_id="mp2-demo",
        steps=N,
        dt_s=dt,
        rtol=0.0,
        depth_m=2 * H,
        x_m=[H, 3 * H],
        y_m=[H, 3 * H],
    )
    (directory / "grid.json").write_text(json.dumps(grid))
    metadata = dict(
        block_frames=512, rtol=0.0, byteorder="little", grid_id=grid["grid_id"], grid_index=0
    )
    nodes = list(product(range(1, 4), range(1, 4), range(3)))
    center = (2, 2, 1)
    nodes.remove(center)
    nodes.append(center)
    lines = [f"WV1 {H} {dt} {N} 8 0 26 1 1 8"]
    c = H * dt**2 / 9
    for i, origin in enumerate(product((1, 2), (1, 2), (0, 1))):
        ids = " ".join(str(nodes.index(tuple(x))) for x in CORNERS + origin)
        lines.append(f"E {i} 30 {H} {VS} {VP} {RHO} {MU*c} {LAMBDA*c} {ids}")
    for i, (x, y, z) in enumerate(nodes):
        column = i if i < 26 else 0
        mass = RHO * H**3 / 2 ** sum((x != 2, y != 2, z != 1))
        lines.append(f"{'W' if i<26 else 'I'} {i} {x} {y} {z} {column} {mass}")
    with ZipFile(directory / "tile-0.wvm", "x", ZIP_DEFLATED) as z:
        z.writestr("metadata.json", json.dumps(dict(metadata, format=MESH)))
        z.writestr("mesh.txt", "\n".join(lines) + "\n")
        z.writestr("sources.txt", "".join(f"{i} 0 0\n" for i in range(26)))

    # Uniform motion on every face, with a small permanent offset.
    t = np.arange(N) * dt
    signal = 0.003 * np.exp(-(((t - 4) / 0.42) ** 2)) * np.sin(2 * np.pi * 1.5 * t)
    signal += 0.0002 * (1 + np.tanh((t - 8) / 0.5))
    signal[:1024] = 0.0
    wall = signal[:, None] * [1.0, -0.4, 0.25]
    with ZipFile(directory / "wall-0-0.wvs", "x", ZIP_DEFLATED) as z:
        z.writestr("metadata.json", json.dumps(dict(metadata, format=HISTORY, part=0, steps=N)))
        z.writestr("nodes.txt", "".join(f"{i}\n" for i in reversed(range(26))))
        for start in range(0, N, 512):
            values = np.tile(wall[start : start + 512].T, (26, 1))
            z.writestr(f"wall/{start}/0", _exact(values))
    return wall


def center_solution(wall):
    """Uniform boundary translation leaves a diagonal spring at the center."""
    factor = 8 * (4 * MU + LAMBDA) * dt**2 / (9 * RHO * H**2)
    center = np.zeros_like(wall)
    for i in range(len(wall) - 1):
        center[i + 1] = 2 * center[i] - center[i - 1] + factor * (wall[i] - center[i])
    return center


def run(directory):
    directory = Path(directory)
    directory.mkdir()
    wall = make_recording(directory / "shared")
    convert(directory / "shared", directory / "archive", [0])
    points = np.array([[10, 20, 10], [20, 20, 10], [15, 20, 10]])
    np.savetxt(directory / "sites.xyz", points, fmt="%g")
    got = query(directory / "archive", points)
    # Test replay against an independent recurrence driven by the decoded walls.
    exact = center_solution(got[:, 0])
    np.testing.assert_allclose(got[:, 1], exact, atol=2e-12, rtol=0.0)
    np.testing.assert_allclose(got[:, 2], (got[:, 0] + exact) / 2, atol=2e-12, rtol=0.0)
    ref = center_solution(wall)
    for label, a, b in [("Prescribed", got[:, 0], wall), ("Interior", got[:, 1], ref)]:
        error = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"{label} displacement relative L2 error: {error:.6g}")
    np.save(directory / "motion.npy", got, allow_pickle=False)
    print("Center and off-node interpolation agree with the independent recurrence.")
