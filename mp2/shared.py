# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
"""Read shared Hercules wall records and mesh-to-history maps."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.fft import idct

MESH = "hercules-wavevault-mesh-1"
HISTORY = "hercules-wavevault-history-1"
CHANNELS = 128
ORDER = 9


def unshuffle(data, rows, frames, width):
    raw = np.frombuffer(data, np.uint8).reshape(width, rows, frames)
    z = raw.transpose(1, 2, 0).copy().view(f"<u{width}").reshape(rows, frames)
    return (z >> 1) ^ (-(z & 1))


def exact_decode(data, rows, frames):
    bits = unshuffle(data, rows, frames, 8)
    for _ in range(ORDER):
        np.cumsum(bits, axis=1, dtype=np.uint64, out=bits)
    return bits.astype(np.uint64, copy=False).view(np.float64)


def trend(slopes, size):
    # Approximate the two end slopes of the second differences to reduce
    # derivative jumps in the even extension used by the cosine transform.
    u = np.arange(size) / (size - 1)
    return slopes @ ((size - 1) * np.stack([u - u * u / 2, u * u / 2]))


def reconstruct(params, quantized, prediction=None):
    size = quantized.shape[1]
    edges = params[:, :4]
    second = idct(quantized * params[:, 6:7], norm="ortho") + trend(params[:, 4:6], size)
    if prediction is not None:
        second += np.diff(prediction, n=2, axis=1)
    first = np.cumsum(np.column_stack([edges[:, 1] - edges[:, 0], second]), axis=1)
    x = np.cumsum(np.column_stack([edges[:, 0], first]), axis=1)
    # Correct integrated drift with a cubic through the four endpoint
    # errors. Then copy these samples exactly so cross-block differences
    # use only original values.
    j = np.arange(size + 2, dtype=float)
    h = j * (j - 1)
    end = edges[:, 2:] - x[:, -2:]
    x += h * ((end[:, :1] / h[-2]) * (size + 1 - j) + (end[:, 1:] / h[-1]) * (j - size))
    x[:, [0, 1, -2, -1]] = edges
    return x


def decode(data, rows, frames, tol, prediction=None):
    if data[:1] == b"E":
        return exact_decode(data[1:], rows, frames)
    if not tol or data[:1] != b"C" or frames < 32:
        raise ValueError("unexpected WaveVault block type")
    mask = np.frombuffer(data, np.uint8, count=rows, offset=1)
    if np.any(mask > 1) or not mask.any():
        raise ValueError("invalid WaveVault trace mask")
    keep = mask.astype(bool)
    count = int(keep.sum())
    start = 1 + rows
    params = np.frombuffer(data, "<f8", count=7 * count, offset=start).reshape(count, 7)
    if not np.isfinite(params).all() or (params[:, 6] <= 0).any():
        raise ValueError("invalid transform parameters")
    start += params.nbytes
    end = start + count * (frames - 2) * 4
    codes = (
        unshuffle(data[start:end], count, frames - 2, 4)
        .astype(np.uint32, copy=False)
        .view(np.int32)
    )
    out = np.empty((rows, frames))
    out[keep] = reconstruct(params, codes, None if prediction is None else prediction[keep])
    if count < rows:
        out[~keep] = exact_decode(data[end:], rows - count, frames)
    elif len(data) != end:
        raise ValueError("trailing WaveVault block data")
    return out


def groups(start, channels, cache=False, columns=None):
    prefix = "motion" if cache else "wall"
    offsets = (
        range(0, channels, CHANNELS)
        if columns is None
        else np.unique(columns // CHANNELS) * CHANNELS
    )
    for col in offsets:
        width = min(CHANNELS, channels - col)
        yield f"{prefix}/{start}/{col}", slice(col, col + width), width


def member(z, key, limit):
    info = z.getinfo(key)
    if info.file_size > limit:
        raise ValueError(f"oversized archive member {key}")
    return z.read(info)


class Archive:
    """A .wvm file and, for conversion only, its sibling .wvs parts."""

    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(path) as z:
            if len(set(z.namelist())) != len(z.infolist()):
                raise ValueError("duplicate ZIP member")
            meta = json.loads(member(z, "metadata.json", 4096))
            if meta["format"] != MESH:
                raise ValueError("expected a shared WaveVault mesh (.wvm)")
            self.grid_id = meta["grid_id"]
            self.grid_index = meta["grid_index"]
            self.tol = meta["rtol"]
            self.frames = meta["block_frames"]
            self.byteorder = meta["byteorder"]
            if (
                not self.grid_id
                or type(self.grid_index) is not int
                or self.grid_index < 0
                or not 0 <= self.tol < 1
                or self.frames != (514 if self.tol else 512)
                or self.byteorder not in ("little", "big")
            ):
                raise ValueError("invalid shared recording parameters")
            self._mesh = z.read("mesh.txt")
            with z.open("sources.txt") as stream:
                self.sources = np.loadtxt(stream, dtype=np.int64, ndmin=2)

    def bind(self, tile, walls):
        self._mesh = None
        if (
            self.sources.shape != (tile.nw, 3)
            or (self.sources[:, 1:] < 0).any()
            or not np.array_equal(self.sources[:, 0], [int(row[0]) for row in walls])
        ):
            raise ValueError("shared source map does not match prescribed nodes")
        self.steps = tile.steps

    def mesh(self):
        if self._mesh is not None:
            return self._mesh
        with zipfile.ZipFile(self.path) as z:
            return z.read("mesh.txt")

    def shared_parts(self, columns=None):
        """Map requested components, preserving order and repetitions."""
        if columns is None:
            columns = np.arange(len(self.sources) * 3)
        columns = np.asarray(columns)
        if (
            columns.ndim != 1
            or columns.dtype.kind not in "iu"
            or np.any(columns < 0)
            or np.any(columns >= len(self.sources) * 3)
        ):
            raise ValueError("invalid shared WaveVault column selection")
        subset = self.sources[columns // 3]
        indices = {}
        for i, (_, owner, part) in enumerate(subset):
            indices.setdefault((owner, part), []).append(i)
        for (owner, part), rows in indices.items():
            path = self.path.parent / f"wall-{owner}-{part}.wvs"
            yield path, owner, part, np.asarray(rows), subset[rows, 0], columns[rows].astype(
                np.intp
            ) % 3

    def history_index(self, z, owner, part):
        if len(set(z.namelist())) != len(z.infolist()):
            raise ValueError("duplicate ZIP member in WaveVault history")
        meta = json.loads(member(z, "metadata.json", 4096))
        if (
            not isinstance(meta, dict)
            or meta.get("format") != HISTORY
            or meta["grid_id"] != self.grid_id
            or meta["byteorder"] != self.byteorder
            or type(meta["grid_index"]) is not int
            or meta["grid_index"] != owner
            or type(meta["part"]) is not int
            or meta["part"] != part
            or type(meta["steps"]) is not int
            or meta["steps"] != self.steps
            or meta["rtol"] != self.tol
            or meta["block_frames"] != self.frames
        ):
            raise ValueError(f"mismatched WaveVault history {z.filename}")
        ids = member(z, "nodes.txt", 65536).splitlines()
        index = {int(node): i for i, node in enumerate(ids)}
        if not 0 < len(index) == len(ids) <= 2720:
            raise ValueError("invalid WaveVault history node list")
        return index

    def shared_blocks(self, steps, channels, columns, workers=1):
        # All parts have one common time grid. Resolve the permutation once,
        # then read only the 128-channel groups containing requested nodes.
        if steps != self.steps or channels != 3 * len(self.sources):
            raise ValueError("inconsistent shared WaveVault dimensions")
        with ExitStack() as files:
            sources = []
            for path, owner, part, dst, ids, components in self.shared_parts(columns):
                z = files.enter_context(zipfile.ZipFile(path))
                index = self.history_index(z, owner, part)
                src = 3 * np.array([index[node] for node in ids]) + components
                order = np.argsort(src)
                src, dst = src[order], dst[order]
                for _, cols, width in groups(0, len(index) * 3, columns=src):
                    a, b = np.searchsorted(src, [cols.start, cols.stop])
                    sources.append((z, cols.start, width, src[a:b] - cols.start, dst[a:b]))
            # Scatter disjoint destination columns. Python's ZipFile locks
            # individual reads. Decompression and transforms can overlap.
            count = min(workers, len(sources))
            if count > 1:
                pool = files.enter_context(ThreadPoolExecutor(max_workers=count))

            def scatter(source):
                z, offset, width, src, dst = source
                data = member(z, f"wall/{start}/{offset}", 1 + width * (1 + size * 8))
                out[:, dst] = decode(data, width, size, self.tol)[src].T

            for start in range(0, steps, self.frames):
                size = min(self.frames, steps - start)
                out = np.empty((size, channels if columns is None else len(columns)))
                if count > 1:
                    list(pool.map(scatter, sources))
                else:
                    for source in sources:
                        scatter(source)
                if not np.isfinite(out).all():
                    raise ValueError(f"nonfinite decoded data at frame {start}")
                yield start, out
