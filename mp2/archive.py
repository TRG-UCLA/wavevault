# SPDX-License-Identifier: GPL-3.0-only
"""Convert a shared recording and query independently replayable tile pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import codec
from .replay import Grid


def _grid(directory, openmp=None):
    grid = Grid(Path(directory) / "grid.json", openmp)
    if grid.steps != codec.N or grid.dt != codec.dt:
        raise ValueError("MP2 requires 45000 steps of 0.002 s")
    return grid


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _checked(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"size mismatch for {path.name}")
    data = path.read_bytes()
    if _digest(data) != digest:
        raise ValueError(f"checksum mismatch for {path.name}")
    return data


def convert(source, destination, tiles, *, workers=1):
    """Pack a selection from a shared grid. Publish the manifest last."""
    grid = _grid(source)
    ids = sorted(set(tiles))
    if not ids or any(type(k) is not int or not 0 <= k < grid.nx * grid.ny for k in ids):
        raise ValueError("specify valid tile indices")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    index = grid.index.read_bytes()
    (destination / "grid.json").write_bytes(index)
    manifest = {"grid_sha": _digest(index), "tiles": {}}
    for k in ids:
        tile = grid.load(k)
        mesh = tile.directory.read_bytes()
        histories = np.empty((3 * tile.nw, codec.N))
        end = 0
        for start, block in tile.archive.shared_blocks(codec.N, 3 * tile.nw, None, workers):
            if start != end:
                raise ValueError("missing or repeated history block")
            end += len(block)
            histories[:, start:end] = block.T
        if end != codec.N:
            raise ValueError("incomplete shared history")
        data = codec.pack(histories, tile.ticks[: tile.nw])
        del histories
        (destination / f"tile-{k}.wvm").write_bytes(mesh)
        (destination / f"tile-{k}.wgp").write_bytes(data)
        manifest["tiles"][str(k)] = dict(
            mesh_bytes=len(mesh), mesh_sha=_digest(mesh), motion_bytes=len(data), sha=_digest(data)
        )
    temporary = destination / "manifest.part"
    temporary.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="ascii")
    temporary.rename(destination / "manifest.json")
    return manifest


def _cpu(tile, sample, blob):
    history = codec.unpack(blob, tile.ticks[: tile.nw])

    def frames():
        for i in range(0, codec.N, 384):
            block = np.ascontiguousarray(history[:, i : i + 384].T)
            yield from block.reshape(-1, tile.nw, 3)

    result = np.empty((codec.N, sample.shape[0], 3))
    count = 0
    for state in tile.replay(frames()):
        result[count] = sample @ state
        count += 1
    if count != codec.N:
        raise ValueError("incomplete replay")
    return result


def _gpu(tile, sample, blob, library):
    """Use the CUDA replay operator with double-buffered cuBLAS synthesis."""
    import ctypes as ct
    from .replay import cuda_setup

    lib = ct.CDLL(str(Path(library).resolve(strict=True)))
    ptr = ct.c_void_p
    setup = lib.wavevault_cuda_open_v1
    setup.argtypes = [ct.POINTER(ptr)] + [ct.c_int] * 13 + [ptr] * 13
    setup.restype = ct.c_char_p
    release = lib.wavevault_cuda_close_v1
    release.argtypes, release.restype = [ptr], None
    stream = lib.mp2_stream
    stream.argtypes = [ptr, ct.c_int, ct.c_int] + [ptr] * 4
    stream.restype = ct.c_char_p
    spec, trend = codec.coefficients(blob, tile.ticks[: tile.nw])
    angle = np.arange(codec.M) * 2 * np.pi / codec.M
    wheel = np.column_stack((2 * np.cos(angle), -2 * np.sin(angle)))
    result = np.empty((codec.N, sample.shape[0], 3))
    handle, _ = cuda_setup(tile, sample, setup)
    try:
        error = stream(
            handle,
            len(spec),
            3 * sample.shape[0],
            *(a.ctypes.data_as(ptr) for a in (spec, trend, wheel, result)),
        )
        if error:
            raise RuntimeError(error.decode())
    finally:
        release(handle)
    return result


def query(directory, points, *, openmp=None, cuda=None):
    """Return float64 displacements in metres with shape (45000, points, 3)."""
    if openmp is not None and cuda is not None:
        raise ValueError("choose one accelerator")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    grid = _grid(directory, openmp)
    if manifest["grid_sha"] != _digest(grid.index.read_bytes()):
        raise ValueError("grid checksum mismatch")
    points = np.asarray(points, dtype=float)
    ids = grid.route(points)
    missing = set(map(int, ids)) - set(map(int, manifest["tiles"]))
    if missing:
        raise ValueError(f"archive lacks tiles {sorted(missing)}")
    result = np.empty((codec.N, len(points), 3))
    for k in np.unique(ids):
        rows = np.flatnonzero(ids == k)
        info = manifest["tiles"][str(k)]
        _checked(directory / f"tile-{k}.wvm", info["mesh_bytes"], info["mesh_sha"])
        blob = _checked(directory / f"tile-{k}.wgp", info["motion_bytes"], info["sha"])
        tile = grid.load(int(k))
        sample = tile.sample_matrix(points[rows]).tocsr()
        sample.eliminate_zeros()
        result[:, rows] = (
            _gpu(tile, sample, blob, cuda) if cuda is not None else _cpu(tile, sample, blob)
        )
    if not np.isfinite(result).all():
        raise ValueError("nonfinite query result")
    return result
