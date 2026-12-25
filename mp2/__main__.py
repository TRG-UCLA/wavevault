# SPDX-License-Identifier: GPL-3.0-only
"""Command-line interface. Run python -m mp2 from the repository root."""

import argparse
from pathlib import Path

import numpy as np

from . import box_points, convert, query
from .demo import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    demo = commands.add_parser("demo", help="generate and verify a miniature 3-D elastic example")
    demo.add_argument("directory", type=Path, help="new directory")
    pack = commands.add_parser("pack", help="convert selected shared-grid tiles")
    pack.add_argument("source", type=Path, help="directory with grid.json, .wvm and .wvs files")
    pack.add_argument("output", type=Path, help="new archive directory")
    pack.add_argument("--tiles", type=int, nargs="+", required=True)
    pack.add_argument("--workers", type=int, default=1, help="shared-record decoding threads")
    read = commands.add_parser(
        "query", help="extract displacement in metres, shape (45000, sites, 3)"
    )
    read.add_argument("archive", type=Path)
    loc = read.add_mutually_exclusive_group(required=True)
    loc.add_argument("--points", type=Path, help="text file with X north, Y east, depth (m)")
    loc.add_argument(
        "--box", type=float, nargs=7, metavar=("X", "Y", "LX", "LY", "DEPTH", "STEP", "DEGREES")
    )
    accel = read.add_mutually_exclusive_group()
    accel.add_argument("--openmp", type=Path, help="trusted OpenMP library")
    accel.add_argument("--cuda", type=Path, help="trusted MP2 CUDA library")
    read.add_argument("--out", type=Path, required=True, help="new NumPy file")
    args = parser.parse_args()
    if args.task == "demo":
        run(args.directory)
    elif args.task == "pack":
        info = convert(args.source, args.output, args.tiles, workers=args.workers)
        print(f"Packed {len(info['tiles'])} tiles.")
    else:
        if args.out.exists():
            parser.error("output already exists")
        points = np.loadtxt(args.points, ndmin=2) if args.points else box_points(*args.box)
        result = query(args.archive, points, openmp=args.openmp, cuda=args.cuda)
        with args.out.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
        print(f"Wrote {result.shape} displacements to {args.out}")


if __name__ == "__main__":
    main()
