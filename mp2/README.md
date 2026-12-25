# Model Problem 2 — 3D ground motion from Hercules tiles

Can someone choose a new site **after** a regional earthquake simulation and
recover the motion there? MP2 extends the shared-wall idea of MP1 to three
displacement components on an octree mesh. Each query replays the tiles
containing the requested points. A vertical soil profile, a collection of
stations and the two surfaces of a Domain Reduction Method (DRM) box are
all sets of points.

Hercules records the mesh and prescribed displacements during the regional
run. This directory contains the **offline** steps. Once a tile is packed,
querying it requires neither the regional executable nor the other tiles'
wall files. You need the original recording to pack additional tiles. The
example generates its own recording.

## Try it on a CPU

Use Python 3.10 or newer with NumPy and SciPy. Run these commands from the
repository root. MP2 has its own dependencies and does not import MP1.

```sh
python -m pip install -r mp2/requirements.txt
python -m mp2 demo mp2/demo-output
python -m unittest discover -s mp2/tests -v
```

The example uses eight 10 m hexahedra, 26 prescribed nodes moving together
and one free node at the center. It writes a shared recording in `shared/`,
a packed copy in `archive/`, three locations in `sites.xyz` and the recovered
displacements in `motion.npy`. Choose a new output directory for each run.

The uniform translation makes the center motion independently calculable.
For wall displacement $w_n$ and center displacement $u_n$, symmetry reduces
the elastic update in each component to

$$
u_{n+1} = 2u_n-u_{n-1}
+ \frac{8(4\mu+\lambda)\Delta t^2}{9\rho h^2}(w_n-u_n).
$$

Here $h$ is the cell edge, $\rho$ is density, and $\lambda$ and $\mu$ are the
Lamé parameters. The center starts at rest. The demo checks the center and the
midpoint between it and a wall against this recurrence driven by **decoded**
wall motion to an absolute tolerance of $2\times10^{-12}$ m. A second comparison
uses the **original** wall motion to include compression error.

| Example quantity | Reference | Typical relative L2 error |
| --- | --- | ---: |
| Prescribed displacement | Input signal | 0.00401 |
| Interior displacement | Recurrence with input signal | 0.00404 |

These are dimensionless waveform errors over time and three components.
The synthetic translation is deliberately simple. Neither these errors nor
its file size predict peak acceleration accuracy or regional storage savings.

## Pack and request sites

The following examples reuse the generated recording. All output paths must
be new. For real recordings use the corresponding grid directory, tile IDs
and site coordinates.

```sh
python -m mp2 pack mp2/demo-output/shared mp2/demo-output/subset --tiles 0 --workers 2
python -m mp2 query mp2/demo-output/subset --points mp2/demo-output/sites.xyz \
    --out mp2/demo-output/sites.npy
python -m mp2 query mp2/demo-output/subset --box 20 20 8 8 6 2 30 \
    --out mp2/demo-output/box.npy
```

- `--tiles` accepts one or more zero-based IDs. `--workers` controls shared
  record decoding threads and defaults to one. Conversion processes one tile
  at a time. A completed archive contains `grid.json`, `manifest.json` and a
  `tile-ID.wvm` mesh paired with a `tile-ID.wgp` motion file for each tile.
  Conversion writes the manifest last. A failed conversion can leave a partial
  directory.
- `--points` reads whitespace-separated rows of X north, Y east and depth
  positive down, in metres in the solver frame. Repeated locations and input
  order are preserved. Output is a float64 NumPy array in metres with shape
  `(45000, number_of_points, 3)`, ordered X, Y, Z. Frame $i$ is at $0.002i$ s.
- `--box X Y LX LY DEPTH STEP DEGREES` takes a surface center, exterior
  lengths, depth and grid spacing in metres, then rotation from X toward Y.
  Dimensions must be integer multiples of spacing with at least three
  horizontal intervals and two depth intervals. The inner surface is inset
  by one step. Each surface has front, back, left, right and bottom faces,
  exterior first. Shared edges repeat. The example returns 150 points.
  `mp2.box_points` returns their coordinates and `mp2.replay.box_layout`
  gives row counts, column counts and starting offsets. This is a displacement
  array. Converting it to the load format of a particular DRM solver is separate.

For a vertical profile, query all depths together so the tile is solved once.

```python
import numpy as np
from mp2 import query

depths = np.arange(0.0, 21.0, 2.0)
sites = np.array([[20., 20., z] for z in depths])
u = query("mp2/demo-output/archive", sites)
print(u.shape)  # (45000, 11, 3)
```

IDs follow `ix * ny + iy`. An internal seam belongs to the higher index. The
outermost upper edges are included. Requests outside the recorded depth or
footprint, or requiring unpacked tiles absent from the subset, fail. Within
a tile, the reader locates the containing leaf and interpolates trilinearly
with the recorded hanging-node constraints.

## What is stored and what is solved

1. [Shared input](shared.py) reads a `hercules-wavevault-grid-2` index,
   `tile-ID.wvm` meshes and `wall-OWNER-PART.wvs` records. Shared node IDs
   determine the source of each prescribed displacement. Conversion needs
   every referenced part, including parts owned by neighboring tiles.
   It accepts exact blocks and the cosine-transform blocks used in this
   recording format. The reader does not convert fixed DRM faces or `.wvt` files.
2. [Packing](codec.py) removes a linear trend, adds 300 samples of tapered
   continuation on each end and transforms the histories in time. This
   research profile fixes 45,000 frames at 2 ms. The spectral taper is flat
   through 10 Hz and reaches zero at 12.25 Hz. The encoder weights frequencies,
   [predicts from neighboring nodes](spatial.py), quantizes residuals and
   compresses them with zlib. It retains the historical `gp05-q1` and
   `gp05-p3` format identifiers for compatibility. Every prescribed node
   is represented. Each tile carries its own copy of shared motion.
3. [Replay](replay.py) synthesizes the prescribed displacement at the
   original timestep, advances the interior from rest using the recorded
   element coefficients and lumped masses, and samples the requested points.
   WV1 covers undamped linear elastic solids. WV2 includes attenuation
   memory for the BKT family. The tests cover WV1 and a BKT2 recurrence.
   Other accepted BKT variants need independent comparisons. Nonlinear,
   acoustic, poroelastic and coupled interiors are outside this example.
   Interior forcing must already be represented through prescribed nodes.

Packing is lossy even when the shared recording was exact. A 2 ms output
interval does not restore discarded frequencies. The quantization parameter
0.0025 is a scale for weighted coefficients. Establish application accuracy
against direct reference traces for the desired quantity and bandwidth.
Report prescribed-node and interior errors separately. For storage comparisons
count the grid, manifest, all meshes and all motion files. A dense float64
displacement baseline is $24N_{independent}N_{frames}$ bytes for three
components per unique independent node. This baseline can be calculated
without writing it.

Use trusted archives and native libraries. Checksums catch accidental changes.
CPU conversion and replay each materialize one tile's prescribed histories
in memory. Budget `8 * 45000 * 3 * prescribed_nodes` bytes for those alone,
plus the operator, work arrays and output. A query holds the complete result
in memory. Thousands of sites may require smaller batches.

## Optional accelerators

The default reference path uses SciPy. For OpenMP on Linux, compile the
force operator with a C11 compiler and run the same query.

```sh
cc -std=c11 -O3 -ffp-contract=off -fopenmp -fPIC -shared \
    mp2/accelerators/wavevault_cpu.c -lm -o mp2/demo-output/cpu.so
OMP_NUM_THREADS=2 python -m mp2 query mp2/demo-output/archive \
    --points mp2/demo-output/sites.xyz --openmp mp2/demo-output/cpu.so \
    --out mp2/demo-output/openmp.npy
```

The experimental CUDA path streams synthesized blocks through the GPU
operator using cuBLAS. Choose the architecture for your GPU. The example
build targets compute capability 9.0. Compile only `synthesis.cu`, which
includes the replay kernels. The CUDA path requires a separate runtime
comparison on supported hardware.

```sh
nvcc -std=c++17 -O3 -arch=sm_90 --fmad=false -Xcompiler=-fPIC -shared \
    mp2/accelerators/synthesis.cu -lcublas -o mp2/demo-output/gpu.so
python -m mp2 query mp2/demo-output/archive --points mp2/demo-output/sites.xyz \
    --cuda mp2/demo-output/gpu.so --out mp2/demo-output/gpu.npy
```

Compare each accelerated result with `motion.npy` on the same sites and
frames before using it for new measurements. Use at most one accelerator
per query.

## Provenance

The MP2 implementation adapts the Hercules GPU WaveVault postprocessing
code for standalone use. The MP2 source in this directory is distributed
under [GPL-3.0-only](COPYING). This applies only to MP2. MP1 and the other
repository files retain their existing terms. No regional recordings or
Hercules solver binaries are included.
