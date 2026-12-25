# SPDX-License-Identifier: GPL-3.0-only
"""Run from the repository root with python -m unittest discover -s mp2/tests."""

import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from mp2 import box_points, codec, convert, demo, query
from mp2.replay import Grid, Tile
from mp2.shared import decode


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.shared = root / "source"
        cls.archive = root / "output"
        cls.wall = demo.make_recording(cls.shared)
        convert(cls.shared, cls.archive, [0], workers=2)

    def test_shared_files_and_replay(self):
        tile = Grid(self.shared / "grid.json").load(0)
        for i, frames in tile.archive.shared_blocks(codec.N, 3 * tile.nw, None):
            np.testing.assert_array_equal(frames, np.tile(self.wall[i : i + len(frames)], (1, 26)))

        got = query(self.archive, [[20, 20, 10], [10, 20, 10], [15, 20, 10], [20, 20, 10]])
        np.testing.assert_array_equal(got[:, 0], got[:, 3])
        np.testing.assert_array_equal(got[:512], 0.0)
        center = demo.center_solution(got[:, 1])
        np.testing.assert_allclose(got[:, 0], center, rtol=0, atol=2e-12)
        np.testing.assert_allclose(got[:, 2], (got[:, 0] + got[:, 1]) / 2, rtol=0, atol=2e-12)
        for y, ref in [(got[:, 0], demo.center_solution(self.wall)), (got[:, 1], self.wall)]:
            self.assertLess(np.linalg.norm(y - ref) / np.linalg.norm(ref), 0.006)

    def test_bkt2_memory(self):
        # Identical shear and bulk filters give a scalar check on each component.
        with ZipFile(self.shared / "tile-0.wvm") as file:
            lines = file.read("mesh.txt").decode().splitlines()
        lines[0] = lines[0].replace("WV1", "WV2") + " bkt2"
        for i in range(1, 9):
            lines[i] += " 9"
        lines.append("A 9" + " 0.05 0.1 0.03 0.2 0.06 0 0" * 2)
        root = Path(self.tmp.name) / "attenuating"
        root.mkdir()
        (root / "mesh.txt").write_text("\n".join(lines) + "\n")
        tile = Tile(root)
        wall = self.wall[1500:2500] - self.wall[1500]
        computed = np.array(
            [
                state[-1]
                for state in tile.replay(np.broadcast_to(wall[:, None, :], (len(wall), 26, 3)))
            ]
        )
        # Solve for the displacement difference between center and walls.
        g = np.array([0.03, 0.06])[:, None]
        memory = np.zeros((2, 3))
        previous = np.zeros(3)
        ref = np.zeros_like(wall)
        factor = 8 * (4 * demo.MU + demo.LAMBDA) * codec.dt**2 / (9 * demo.RHO * demo.H**2)
        for j in range(len(wall) - 1):
            diff = wall[j] - ref[j]
            memory = np.exp(-g) * memory + g * 0.5 * ((1 - g) * diff + previous)
            filtered = diff + 0.05 * (diff - previous) - np.array([0.1, 0.2]) @ memory
            ref[j + 1] = 2 * ref[j] - ref[j - 1] + factor * filtered
            previous = diff
        np.testing.assert_allclose(computed, ref, atol=1e-12, rtol=0)

    def test_invalid_requests_and_integrity(self):
        with self.assertRaises(FileExistsError):
            convert(self.shared, self.archive, [0])
        with self.assertRaises(ValueError):
            query(self.archive, [[9, 20, 10]])
        with self.assertRaises(ValueError):
            query(self.archive, [[20, 20, np.nan]])
        mesh = Grid(self.shared / "grid.json").load(0)
        ticks = mesh.ticks[: mesh.nw]
        payload = (self.archive / "tile-0.wgp").read_bytes()
        for bad in (payload[:-1], payload + b"x", payload[:-1] + bytes([payload[-1] ^ 1])):
            with self.assertRaises(ValueError):
                codec.coefficients(bad, ticks)
        with self.assertRaises(ValueError):
            codec.coefficients(payload, ticks[::-1])
        path = self.archive / "manifest.json"
        original = path.read_bytes()
        try:
            info = json.loads(original)
            info["tiles"]["0"]["sha"] = "0" * 64
            path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "checksum"):
                query(self.archive, [[15, 20, 10]])
        finally:
            path.write_bytes(original)

    def test_route_and_drm(self):
        grid = Grid(self.shared / "grid.json")
        grid.axes[0] = np.array([10, 20, 30])
        np.testing.assert_array_equal(
            grid.route([[10, 10, 0], [20, 20, 2], [30, 30, 20]]), [0, 1, 1]
        )
        points = box_points(20, 20, 8, 8, 6, 2, 30)
        self.assertEqual(points.shape, (4 * 5 * 4 + 25 + 4 * 3 * 3 + 9, 3))
        self.assertEqual(points[:, 2].max(), 6)
        with self.assertRaises(ValueError):
            box_points(20, 20, 8, 8, 6, 2.5, 0)

    def test_neighbor_tiles(self):
        # One face belongs to the first tile. The second tile needs both files.
        root = Path(self.tmp.name) / "pair"
        demo.make_recording(root)
        meta = json.loads((root / "grid.json").read_text())
        meta["x_m"].append(50.0)
        (root / "grid.json").write_text(json.dumps(meta))
        with ZipFile(root / "tile-0.wvm") as z:
            lines = z.read("mesh.txt").decode().splitlines()
            metadata = json.loads(z.read("metadata.json"))
        nodes = [line.split() for line in lines[9:]]
        by_coord = {tuple(row[2:5]): row[1] for row in nodes}
        local, sources, ids = [], [], {}
        for row in nodes:
            old = row[1]
            row[2] = str(int(row[2]) + 2)
            shared = row[2] == "3"
            row[1] = by_coord[tuple(row[2:5])] if shared else str(27 + int(old))
            ids[old] = row[1]
            if row[0] == "W":
                sources.append(f"{row[1]} {int(not shared)} 0")
                if not shared:
                    local.append(row[1])
        for i in range(1, 9):
            row = lines[i].split()
            row[9:] = [ids[k] for k in row[9:]]
            lines[i] = " ".join(row)
        lines[9:] = [" ".join(row) for row in nodes]
        with ZipFile(root / "tile-1.wvm", "x") as z:
            z.writestr("mesh.txt", "\n".join(lines) + "\n")
            z.writestr("sources.txt", "\n".join(sources) + "\n")
            z.writestr("metadata.json", json.dumps(dict(metadata, grid_index=1)))
        with ZipFile(root / "wall-0-0.wvs") as z:
            metadata = json.loads(z.read("metadata.json"))
        # Deliberately make each node's amplitude different, and reverse storage order.
        weights = np.arange(1, len(local) + 1)
        with ZipFile(root / "wall-1-0.wvs", "x", compression=ZIP_DEFLATED) as z:
            z.writestr("metadata.json", json.dumps(dict(metadata, grid_index=1)))
            z.writestr("nodes.txt", "\n".join(reversed(local)) + "\n")
            for i in range(0, codec.N, 512):
                block = self.wall[i : i + 512, None, :] * weights[None, ::-1, None]
                z.writestr(f"wall/{i}/0", demo._exact(block.reshape(len(block), -1).T))
        tile = Grid(root / "grid.json").load(1)
        factors = np.array(
            [1 if r.endswith("0 0") else 1 + local.index(r.split()[0]) for r in sources]
        )
        for start, block in tile.archive.shared_blocks(codec.N, 3 * tile.nw, None, 2):
            expected = self.wall[start : start + len(block), None, :] * factors[None, :, None]
            np.testing.assert_array_equal(block.reshape(expected.shape), expected)
        packed = root / "packed"
        convert(root, packed, [1, 0], workers=2)
        got = query(packed, [[50, 30, 20], [10, 20, 10], [30, 20, 10], [50, 30, 20]])
        np.testing.assert_array_equal(got[:, 0], got[:, 3])
        for row, scale in enumerate((weights[-1], 1, 1)):
            target = self.wall * scale
            self.assertLess(np.linalg.norm(got[:, row] - target) / np.linalg.norm(target), 0.006)
        # Internal seams are owned by the higher index, even with a partial archive.
        info = json.loads((packed / "manifest.json").read_text())
        del info["tiles"]["1"]
        (packed / "manifest.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "lacks tiles"):
            query(packed, [[30, 20, 10]])

    def test_cosine_history(self):
        # A linear history has zero second differences and zero end slopes.
        frames = 514
        values = np.arange(frames, dtype=float) * 0.125 - 5.0
        params = np.array([*values[:2], *values[-2:], 0.0, 0.0, 1.0], dtype="<f8")
        raw = b"C\x01" + params.tobytes() + bytes((frames - 2) * 4)
        np.testing.assert_array_equal(decode(raw, 1, frames, 0.001)[0], values)
