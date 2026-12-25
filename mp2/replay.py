# SPDX-License-Identifier: GPL-3.0-only
# Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
"""Native octree interpolation, Hex8 operators and WV1/WV2 displacement replay."""

import io
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse

from .shared import Archive


def box_layout(length_x, length_y, depth, spacing):
    """Return (name, rows, columns, point_offset) for all ten complete faces."""
    if not all(math.isfinite(v) for v in (length_x, length_y, depth, spacing)) or spacing <= 0:
        raise ValueError("box dimensions must be finite and spacing positive")
    counts = []
    for length in (length_x, length_y, depth):
        count = length / spacing
        if not math.isfinite(count):
            raise ValueError("box dimensions exceed count limits")
        rounded = round(count)
        if (
            rounded < 1
            or rounded > 2147483644
            or abs(count - rounded) > 1e-8 + 16 * math.ulp(1.0) * abs(count)
        ):
            raise ValueError("box dimensions must be positive integer multiples of spacing")
        counts.append(rounded)
    nx, ny, nz = counts
    if nx < 3 or ny < 3 or nz < 2:
        raise ValueError("exterior lengths must exceed 2*spacing and depth must exceed spacing")
    layout, offset = [], 0
    for side, label in enumerate(("exterior", "interior")):
        x, y, z = nx - 2 * side, ny - 2 * side, nz - side
        for face, rows, columns in (
            ("front", y + 1, z + 1),
            ("back", y + 1, z + 1),
            ("left", x + 1, z + 1),
            ("right", x + 1, z + 1),
            ("bottom", x + 1, y + 1),
        ):
            layout.append((f"{label}_{face}", rows, columns, offset))
            offset += rows * columns
    if offset > 2147483647 // 3:
        raise ValueError("box faces exceed MPI point-count limits")
    return layout


# Same corner order as psolve.cc compute_K(): X changes fastest.
CORNERS = np.array([[i & 1, (i >> 1) & 1, i >> 2] for i in range(8)])


def box_points(cx, cy, lx, ly, depth, h, strike):
    """Return all ten grids in drm_output_points.h order, including shared edges."""
    if not all(map(math.isfinite, (cx, cy, strike))):
        raise ValueError("box center and strike must be finite")
    angle = math.remainder(strike, 360.0) * math.pi / 180.0
    c, s = (v if abs(v) >= 4 * math.ulp(1.0) else 0.0 for v in (math.cos(angle), math.sin(angle)))
    faces = []
    for i, (_, rows, columns, _) in enumerate(box_layout(lx, ly, depth, h)):
        side, face = divmod(i, 5)
        hx, hy, bottom = lx / 2 - side * h, ly / 2 - side * h, depth - side * h
        row, col = np.indices((rows, columns)).reshape(2, -1)
        if face < 2:
            x = -hx if face == 0 else hx
            y = np.where(row == rows - 1, hy, -hy + row * h)
        else:
            x = np.where(row == rows - 1, hx, -hx + row * h)
            y = -hy if face == 2 else hy
        if face == 4:
            y = np.where(col == columns - 1, hy, -hy + col * h)
            z = np.full(len(col), bottom)
        else:
            z = np.where(col == columns - 1, bottom, col * h)
        faces.append(np.column_stack((cx + c * x - s * y, cy + s * x + c * y, z)))
    return np.vstack(faces)


def stiffness():
    """Integrate the Hex8 shear and lambda terms with a 2 x 2 x 2 Gauss rule."""
    signs = 2 * CORNERS - 1
    shear = np.zeros((24, 24))
    bulk = np.zeros_like(shear)
    for q in product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
        terms = 1 + signs * q
        g = signs * terms.prod(axis=1)[:, None] / (8 * terms)
        shear += np.kron(g @ g.T, np.eye(3)) + np.einsum("ib,ja->iajb", g, g).reshape(24, 24)
        bulk += np.outer(g, g)
    # Physical Jacobian and gradients give h/2. Stored c1,c2 include h*dt^2/9.
    return 4.5 * shear, 4.5 * bulk


def read_spectra(rows, elements, model):
    """Expand rank-local WV2 dictionaries by global spectrum ID."""
    spectra = {}
    for key, *values in rows:
        key = int(key)
        if key in spectra or len(values) != 14:
            raise ValueError("duplicate or incomplete BKT spectrum")
        branch = np.asarray(values, dtype=float).reshape(2, 7)
        if not np.isfinite(branch).all() or np.any(branch[:, 2::2] < 0):
            raise ValueError("invalid BKT spectrum")
        if model in ("bkt", "bkt2") and np.any(branch[:, 5:] != 0):
            raise ValueError("unexpected third mechanism in two-mechanism model")
        # The GPU updates the memory only when both leading rates are active.
        rates = branch[:, 2::2]
        active = branch[:, 1::2] != 0
        if np.any(active & (rates == 0)) or np.any(
            active.any(axis=1) & (rates[:, :2] == 0).any(axis=1)
        ):
            raise ValueError("missing BKT relaxation rate")
        spectra[key] = branch
    try:
        return np.array([spectra[int(row[16])] for row in elements])
    except KeyError as exc:
        raise ValueError(f"unknown BKT spectrum {exc}") from exc


def assemble(entries, rows, cols, shape):
    """Scatter a stack of 24 x 24 element blocks into a sparse matrix."""
    return sparse.coo_matrix(
        (entries.ravel(), (np.repeat(rows, 24, axis=1).ravel(), np.tile(cols, (1, 24)).ravel())),
        shape=shape,
    ).tocsr()


def compact_rows(op):
    """Pair a column and a repeated coefficient index in one uint32 when possible."""
    # Work on the bits so every original coefficient, including -0, is retained.
    limit = 1 << min(12, 32 - (op.shape[1] - 1).bit_length())
    raw = op.data.view(np.uint64)
    if np.unique(raw[:16384]).size <= limit:
        table = np.unique(raw)
        if 0 < len(table) <= limit:
            bits = max(1, (len(table) - 1).bit_length())
            entries = np.empty(len(raw), dtype=np.uint32)
            for start in range(0, len(raw), 1 << 20):
                s = slice(start, start + (1 << 20))
                ids = np.searchsorted(table, raw[s]).astype(np.uint32)
                entries[s] = (op.indices[s].astype(np.uint32) << bits) | ids
            return bits, entries, table.view(np.float64)
    return 0, op.indices, op.data


def validate_csr(matrix):
    matrix.check_format(full_check=True)
    if (
        max(*matrix.shape, matrix.nnz) > np.iinfo(np.int32).max
        or matrix.indices.dtype != np.int32
        or matrix.indptr.dtype != np.int32
        or matrix.data.dtype != np.float64
    ):
        raise ValueError("Native replay requires float64 CSR with 32-bit indices")


def native_arrays(op, filters):
    """Keep the CPU and CUDA operators, spectrum tables and rounding probes identical."""
    op = op.tocsr()
    validate_csr(op)
    bits, indices, values = compact_rows(op)
    state_size = op.shape[1]
    # A separate multiply and add rounds this dot product to zero. Match
    # the local SciPy and NumPy kernels independently, once at setup.
    x, y = 1 + 2.0**-27, 1 - 2.0**-27
    probe = sparse.csr_matrix([[-1.0, x]])
    fused = int((probe @ np.array([1.0, y]))[0] != 0)
    n = count = fused_memory = 0
    arrays = [op.indptr, indices, values]
    if filters is None:
        arrays.extend([None] * 5)
    else:
        interpolate, b, a, now, past, decay = filters
        validate_csr(interpolate)
        n, count = interpolate.shape[0], len(a)
        if 3 * n != op.shape[1] or 3 * interpolate.shape[1] > np.iinfo(np.int32).max:
            raise ValueError("incompatible filter dimensions for native replay")
        state_size = 3 * interpolate.shape[1]
        p = np.zeros((count, 3 * n))
        p[0], p[1] = -1.0, x
        q = np.ones_like(p)
        q[1] = y
        fused_memory = int(np.einsum("ij,ij->j", p, q)[0] != 0)
        params = np.column_stack(
            [b[::3]] + [v[j, ::3] for j in range(count) for v in (now, past, decay, a)]
        )
        table, ids = np.unique(params, axis=0, return_inverse=True)
        arrays.extend(
            [ids.astype(np.int32), table, interpolate.indptr, interpolate.indices, interpolate.data]
        )
    return (op.shape[0], bits, fused, fused_memory, n, count), arrays, state_size


def native_force(library, op, filters=None):
    """Prepare an optional OpenMP force calculation for one replay."""
    import ctypes as ct

    lib = ct.CDLL(str(Path(library).resolve(strict=True)))
    try:
        apply = lib.wavevault_force_v1
    except AttributeError as exc:
        raise ValueError("expected a WaveVault OpenMP library with wavevault_force_v1") from exc
    apply.restype = None
    apply.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 13

    sizes, arrays, state_size = native_arrays(op, filters)
    rows, bits, _, _, n, count = sizes
    arrays.extend([np.zeros(3 * n), np.zeros(3 * n * count), np.empty(3 * n)] if n else [None] * 3)
    result = np.empty(rows)
    arrays.append(result)
    # ctypes pointers retain their contiguous owners for the entire replay.
    args = list(sizes)
    args.extend(
        None if v is None else np.ascontiguousarray(v).ctypes.data_as(ct.c_void_p) for v in arrays
    )
    print(
        f"OpenMP force operator: {len(result)} rows, {op.nnz} entries, "
        f"{len(arrays[2]) if bits else 0} dictionary values"
    )

    def advance(state):
        if (
            state.shape != (state_size,)
            or state.dtype != np.float64
            or not state.flags.c_contiguous
            or not state.flags.aligned
        ):
            raise ValueError("expected a contiguous native float64 state vector")
        apply(*args, state.ctypes.data)
        return result

    return advance


class Tile:
    def __init__(self, directory, openmp_lib=None):
        self.openmp_lib = openmp_lib
        self.directory = Path(directory)
        self.archive = Archive(self.directory) if self.directory.is_file() else None
        groups = {k: [] for k in "EWIDA"}
        with self.open_mesh() as f:
            magic, tick, dt, steps, ne, nd, nw, ni, mode, precision, *extra = f.readline().split()
            if magic == "WV1" and not extra:
                self.damping = "none"
            elif (
                magic == "WV2" and len(extra) == 1 and extra[0] in ("bkt", "bkt2", "bkt3", "bkt3f")
            ):
                self.damping = extra[0]
            else:
                raise ValueError("unsupported WaveVault format or damping model")
            self.tick, self.dt, self.steps = float(tick), float(dt), int(steps)
            self.nw, self.ni = int(nw), int(ni)
            self.reference = mode == "2"
            if (
                mode not in ("1", "2")
                or precision not in ("4", "8")
                or not 0 < self.tick < np.inf
                or not 0 < self.dt < np.inf
                or min(self.steps, int(ne), self.nw, self.ni) < 1
            ):
                raise ValueError("invalid WaveVault header")
            for line in f:
                key, *fields = line.split()
                groups[key].append(fields)
        if [len(groups[k]) for k in "EDWI"] != [int(ne), int(nd), self.nw, self.ni]:
            raise ValueError("incomplete mesh")
        if bool(groups["A"]) != (magic == "WV2") or any(
            len(row) != (17 if magic == "WV2" else 16) for row in groups["E"]
        ):
            raise ValueError("inconsistent mesh format or attenuation data")
        self.spectra = read_spectra(groups["A"], groups["E"], self.damping) if groups["A"] else None
        for key in "WI":
            groups[key].sort(key=lambda row: int(row[4]))
            if any(len(row) != 6 or int(row[4]) != i for i, row in enumerate(groups[key])):
                raise ValueError("invalid wall or interior column order")
        anchors = groups["W"] + groups["I"]
        self.mass = np.array([float(row[5]) for row in groups["I"]])
        if not np.all(np.isfinite(self.mass) & (self.mass > 0)):
            raise ValueError("invalid interior mass")
        nodes = anchors + groups["D"]
        index = {int(row[0]): i for i, row in enumerate(nodes)}
        if len(index) != len(nodes):
            raise ValueError("duplicate global node ID")
        self.ticks = xyz = np.array([row[1:4] for row in nodes], dtype=np.int64)
        # C maps independent motion to all corners. Distribute forces with C.T.
        rows = list(range(len(anchors)))
        cols = rows.copy()
        weights = [1.0] * len(anchors)
        for i, row in enumerate(groups["D"], len(anchors)):
            parents = [index[int(p)] for p in row[5:]]
            n = len(parents)
            if (
                n not in (2, 4)
                or n != int(row[4])
                or len(set(parents)) != n
                or max(parents) >= len(anchors)
                or np.any(xyz[parents].sum(axis=0) != xyz[i] * n)
            ):
                raise ValueError("invalid hanging-node constraint")
            rows.extend([i] * n)
            cols.extend(parents)
            weights.extend([1 / n] * n)
        self.constraint = sparse.csr_matrix(
            (weights, (rows, cols)), shape=(len(nodes), len(anchors))
        )
        self.elements = np.array([[index[int(k)] for k in row[8:16]] for row in groups["E"]])
        self.coeff = np.array([row[6:8] for row in groups["E"]], dtype=float)
        if self.elements.shape != (int(ne), 8) or not np.isfinite(self.coeff).all():
            raise ValueError("invalid connectivity or elastic coefficients")
        # Validate corners in bounded batches. Preserve insertion order at
        # refinement boundaries so queries use the same containing leaf.
        levels = np.array([row[1] for row in groups["E"]], dtype=np.int64)
        if np.any((levels < 0) | (levels > 30)):
            raise ValueError("invalid octree level")
        self.cells = {}
        for start in range(0, len(levels), 8192):
            ids = self.elements[start : start + 8192]
            sides = 1 << (30 - levels[start : start + 8192])
            origins = xyz[ids[:, 0]]
            if np.any(origins % sides[:, None]) or not np.array_equal(
                xyz[ids], origins[:, None, :] + CORNERS * sides[:, None, None]
            ):
                raise ValueError("inconsistent octree geometry")
            for side, origin, corners in zip(sides.tolist(), origins.tolist(), ids):
                level_cells = self.cells.setdefault(side, {})
                key = tuple(origin)
                if key in level_cells:
                    raise ValueError("duplicate octree cell")
                level_cells[key] = corners
        if self.archive:
            self.archive.bind(self, groups["W"])

    def open_mesh(self):
        if self.archive:
            return io.StringIO(self.archive.mesh().decode("ascii"))
        return (self.directory / "mesh.txt").open()

    def sample_matrix(self, points):
        """Resolve queries against the actual union of recorded leaves."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("expected rows of three coordinates")
        rows, cols, weights = [], [], []
        for i, point in enumerate(points):
            if not np.isfinite(point).all() or np.any(point < 0):
                raise ValueError(f"invalid point {i}")
            ticks = point / self.tick
            for side, cells in self.cells.items():
                # Test either neighbor on an exact grid plane, including the upper face.
                options = []
                for t in ticks:
                    start = int(np.floor(t / side)) * side
                    options.append((start, start - side) if t == start else (start,))
                origin = next((p for p in product(*options) if p in cells), None)
                if origin is not None:
                    rel = (ticks - origin) / side
                    rows.extend([i] * 8)
                    cols.extend(cells[origin])
                    weights.extend(np.where(CORNERS, rel, 1 - rel).prod(axis=1))
                    break
            else:
                raise ValueError(f"point {i} lies outside recorded mesh: {point}")
        shape = (len(points), self.constraint.shape[0])
        return sparse.csr_matrix((weights, (rows, cols)), shape=shape) @ self.constraint

    def operator(self):
        """Return the memoryless WV1 operator."""
        if self.spectra is not None:
            raise ValueError("WV2 requires stateful BKT replay")
        k1, k2 = stiffness()
        dofs = (3 * self.elements[:, :, None] + np.arange(3)).reshape(-1, 24)
        c1, c2 = self.coeff.T
        entries = c1[:, None, None] * k1 + c2[:, None, None] * k2
        n = 3 * self.constraint.shape[0]
        k = assemble(entries, dofs, dofs, (n, n))
        c = sparse.kron(self.constraint, sparse.eye(3), format="csr")
        interior = c[:, 3 * self.nw :]
        return (interior.T @ (k @ c)).tocsr()

    def _bkt_system(self):
        """Assemble the shear/bulk operator and corner filters once per replay."""
        k1, k2 = stiffness()
        c1, c2 = self.coeff.T
        # At material interfaces a corner can have several different filters.
        # Share histories only for identical (corner, branch coefficients).
        spectra, labels = np.unique(self.spectra.reshape(-1, 7), axis=0, return_inverse=True)
        n = self.constraint.shape[0]
        keys = labels.reshape(-1, 2, 1) * n + self.elements[:, None, :]
        unique, inverse = np.unique(keys, return_inverse=True)
        interpolate = self.constraint[unique % n]
        filters = spectra[unique // n]
        # Apply C.T only after adding the two sets of filtered nodal forces.
        rows = (3 * self.elements[:, :, None] + np.arange(3)).reshape(-1, 24)
        cols = (3 * inverse.reshape(-1, 2, 8, 1) + np.arange(3)).reshape(-1, 2, 24)
        shape = (3 * n, 3 * len(unique))
        shear = assemble(c1[:, None, None] * (k1 - 2 * k2 / 3), rows, cols[:, 0], shape)
        bulk = assemble((c2 + 2 * c1 / 3)[:, None, None] * k2, rows, cols[:, 1], shape)
        distribute = sparse.kron(self.constraint[:, self.nw :].T, sparse.eye(3), format="csr")
        op = distribute @ (shear + bulk)

        # Scaled rates and b/rmax match kernelDampingCalcConv. Inactive
        # branches pass through unmodified, including infinite bulk Q.
        count = 2 if self.damping in ("bkt", "bkt2") else 3
        b = filters[:, 0].repeat(3)
        a = filters[:, 1::2].T[:count].repeat(3, axis=1)
        g = filters[:, 2::2].T[:count].repeat(3, axis=1)
        decay, now, past = np.exp(-g), (g / 2) * (1 - g), g / 2
        return op, (interpolate, b, a, now, past, decay)

    def _bkt_force(self):
        op, filters = self._bkt_system()
        if self.openmp_lib is not None:
            return native_force(self.openmp_lib, op, filters)
        interpolate, b, a, now, past, decay = filters
        memory = np.zeros_like(decay)
        previous = np.zeros_like(b)

        def advance(state):
            nonlocal previous
            u = (interpolate @ state.reshape(-1, 3)).ravel()
            memory[:] = now * u + past * previous + decay * memory
            filtered = u + b * (u - previous) - np.einsum("ij,ij->j", a, memory)
            previous = u
            return op @ filtered

        return advance

    def replay(self, wall):
        """Advance from rest using a time-major iterator of (nw, 3) wall frames."""
        if self.spectra is None:
            op = self.operator()
            force = op.dot if self.openmp_lib is None else native_force(self.openmp_lib, op)
            del op
        else:
            force = self._bkt_force()
        previous = np.zeros(3 * self.ni)
        current = previous.copy()
        mass = self.mass.repeat(3)
        for step, boundary in enumerate(wall):
            state = np.concatenate((boundary.ravel(), current))
            if not np.isfinite(state).all():
                raise ValueError(f"nonfinite motion at step {step}")
            yield state.reshape(-1, 3)
            if step + 1 < self.steps:
                previous, current = current, 2 * current - previous - force(state) / mass


def cuda_setup(tile, sample, open_query):
    """Transfer the operator once. The shared library owns only device copies."""
    import ctypes as ct

    op, filters = (tile.operator(), None) if tile.spectra is None else tile._bkt_system()
    sizes, arrays, state_size = native_arrays(op, filters)
    rows, bits, fused, fused_memory, corners, count = sizes
    sample = sample.tocsr()
    capacity = _cuda_capacity(tile, sample)
    nw, points = 3 * tile.nw, 3 * sample.shape[0]
    limit = np.iinfo(np.int32).max
    if state_size != 3 * (tile.nw + tile.ni) or rows != 3 * tile.ni or not 0 < tile.steps <= limit:
        raise ValueError("invalid WaveVault CUDA query dimensions")
    # Transpose within warps only when padding stays within 50% of CSR.
    slices = None
    if bits:
        widths = np.maximum.reduceat(np.diff(arrays[0]), np.arange(0, rows, 32))
        ends = 32 * np.cumsum(widths, dtype=np.int64)
        if ends[-1] <= min(limit, op.nnz * 3 // 2):
            slices = np.r_[0, ends].astype(np.int32)
    arrays.extend([tile.mass, sample.indptr, sample.indices, sample.data, slices])
    pointers = [
        None if a is None else np.ascontiguousarray(a).ctypes.data_as(ct.c_void_p) for a in arrays
    ]
    # SciPy's sparse matrix times three columns can use a different kernel.
    x, y = 1 + 2.0**-27, 1 - 2.0**-27
    probe = sparse.csr_matrix([[-1.0, x]]) @ np.array([[1.0] * 3, [y] * 3])
    handle = ct.c_void_p()
    error = open_query(
        ct.byref(handle),
        nw,
        rows,
        points,
        tile.steps,
        capacity,
        3 * corners,
        count,
        bits,
        len(arrays[2]),
        len(arrays[4]) if corners else 0,
        fused,
        fused_memory,
        int(probe[0, 0] != 0),
        *pointers,
    )
    if error:
        raise RuntimeError(f"WaveVault CUDA setup: {error.decode()}")
    return handle, capacity


def _cuda_capacity(tile, sample):
    validate_csr(sample)
    points = 3 * sample.shape[0]
    if sample.shape[1] != tile.nw + tile.ni or not 0 < points <= np.iinfo(np.int32).max:
        raise ValueError("invalid WaveVault CUDA sample dimensions")
    return max(1, min(1024, (1 << 23) // max(3 * tile.nw, points)))


class Grid:
    """Route locations by requested bounds, independent of leaf overhang."""

    def __init__(self, index, openmp_lib=None):
        self.index = Path(index)
        self.openmp_lib = openmp_lib
        meta = json.loads(self.index.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") not in ("hercules-wavevault-grid-2",):
            raise ValueError("unsupported WaveVault grid")
        self.grid_id, self.steps = meta["grid_id"], meta["steps"]
        self.dt, self.depth, self.rtol = meta["dt_s"], meta["depth_m"], meta["rtol"]
        if (
            not isinstance(self.grid_id, str)
            or not self.grid_id
            or type(self.steps) is not int
            or self.steps < 1
            or not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (self.dt, self.depth, self.rtol)
            )
            or self.dt <= 0
            or self.depth <= 0
            or not 0 <= self.rtol < 1
        ):
            raise ValueError("invalid WaveVault grid parameters")
        self.axes = []
        for key in ("x_m", "y_m"):
            values = meta[key]
            if (
                not isinstance(values, list)
                or len(values) < 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
                or values[0] <= 0
                or not np.all(np.diff(np.asarray(values, float)) > 0)
            ):
                raise ValueError(f"invalid grid edges in {key}")
            self.axes.append(np.asarray(values, float))
        self.nx, self.ny = (len(a) - 1 for a in self.axes)
        self.metadata = meta

    def route(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError("expected nonempty rows of three coordinates")
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] >= 0) & (points[:, 2] <= self.depth)
        locations = []
        for dim, edges in enumerate(self.axes):
            p = points[:, dim]
            valid &= (p >= edges[0]) & (p <= edges[-1])
            # Higher-index tile on a seam. Include the outermost upper face.
            locations.append(np.searchsorted(edges[1:-1], p, side="right"))
        if not valid.all():
            raise ValueError(f"point {np.flatnonzero(~valid)[0]} outside requested WaveVault grid")
        return locations[0] * self.ny + locations[1]

    def load(self, number):
        if not 0 <= number < self.nx * self.ny:
            raise ValueError("invalid grid tile index")
        tile = Tile(self.index.parent / f"tile-{number}.wvm", self.openmp_lib)
        a = tile.archive
        if (
            a is None
            or a.grid_id != self.grid_id
            or a.grid_index != number
            or tile.steps != self.steps
            or tile.dt != self.dt
            or a.tol != self.rtol
        ):
            raise ValueError(f"tile {number} does not match its WaveVault grid")
        return tile
