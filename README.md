# WaveVault

Physics-based compression of the output of large explicit finite element wave propagation
simulations. Instead of saving the full displacement, velocity and acceleration fields, WaveVault
saves thinned traces on the walls of a block (or of tiles that share walls) during the run. Any
state inside the block is restored later by re-running the same solver on that block alone, driven
by the stored wall traces.

This repository holds the first model problem (MP1): the code, the result tables and the figures.
It is research code from an exploratory study, not a packaged library.

**Status: everything here is tested in 2D only** (anti-plane SH waves, 801 x 281 nodes). The 3D
forms of the formulas in `mp1_tile_rule.py` follow from the same derivation and are not yet tested.
The work is unpublished.

## Main results of model problem 1

| Result | Value | Source |
| --- | --- | --- |
| Wall traces plus re-solve, one block | 3.43 GB to 59 kB (ratio 58,510) at 0.02% displacement error | `mp1/results/mp1_results.csv` |
| Dense recording of the same block with ZFP | ratio 659 | `mp1/results/mp1_results.csv` |
| Tiles that share walls, storage formula | measured ratios 1% to 2.4% below the formula, 1 to 384 tiles | `mp1/results/mp1_tile_storage.csv` |
| Sampling rule for a target error | met 8 of 9 targets | `mp1/results/mp1_tile_rule_designs.csv` |
| Fitted (ridge) wall interpolation | 7 to 24 times less wall error than band-limited interpolation | `mp1/results/mp1_ml_results.csv` |

POD, QR sensor placement and a SIREN neural field were tested as baselines. Networks that replace
stored samples or the solver lost to the fitted linear models in these tests; the networks were
small and not tuned.

## Layout

```
mp1/
  mp1_solver.py         2D SH solver: bilinear elements, lumped mass, central differences, sponge
  mp1_compress.py       wall recording, interpolation, coders, block re-solve, error measures
  mp1_baselines.py      resampling, dense recording with Zstd/ZFP, POD, QR sensors
  mp1_siren.py          SIREN neural field of one space-time block
  mp1_tiles.py          tilings with shared walls, batched solver
  mp1_tile_sweep.py     tile size sweeps: storage and restore error
  mp1_tile_analysis.py  tables from the sweeps
  mp1_tile_rule.py      storage formula, error growth law, sampling rule for a target error
  mp1_ml_data.py        wall records of 23 rupture scenarios (18 for fitting, 5 kept out)
  mp1_ml.py             six ML models on wall data
  results/              result tables (CSV)
  figures/              fig1 to fig5 (PNG)
  run_logs/             every cell that ran, in order, as exported from the analysis sessions
```

`run_logs/mp1_tile_ml_runs.py` (106 cells) continues `run_logs/mp1_runs.py` (35 cells) and repeats
its cells. The logs are a record of what ran, in the order it ran. They are not clean drivers:
the figure cells load a plot styling helper that is not in this repository, and one machine path in
them was replaced by `"."` and one comment was reworded.

## Running

```
pip install -r requirements.txt
cd mp1
python -c "import mp1_solver as S; print(S.build_model().keys())"
```

The modules import each other by name, so run from inside `mp1/`. They read and write intermediate
arrays under `$CS_WORKDIR/.cache/` (the current directory if `CS_WORKDIR` is not set). The reference
wavefields, wall records and rupture scenarios are not stored here, because they are large and can
be regenerated: a full 2D reference run took about 92 s on the machine used. The order of the steps
is the order of the cells in `run_logs/`.

Package versions are not pinned. `requirements.txt` lists what the modules import.

## Not tested yet

3D elastic waves, realistic attenuation (only mass-proportional damping was used), nonlinear soil,
a production code such as Hercules, a coder trained through the block solver, and a neural operator
decoder.

## License

No license has been chosen. All rights reserved by the authors until one is added.
