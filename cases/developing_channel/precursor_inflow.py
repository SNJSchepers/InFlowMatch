#!/usr/bin/env python3
"""Precursor planes -> constant/boundaryData/inlet on this case's inlet face centres.

    python3 precursor_inflow.py --planes ../precursor/postProcessing/inflowPlanes/inlet

The precursor writes vertex planes (``points`` + ``<t>/U``).  Each plane is put
on its tensor grid (seam averaged), interpolated onto the inlet face centres
(``0/C``, from ``Allrun.pre``) and written with times shifted to start at 0.
On the recipe mesh this is the average of the four vertices around each face.
Needs numpy and the inflowmatch package (no torch).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from inflowmatch.grid import Grid
from inflowmatch.inlet import BoundaryDataWriter, InletMap, read_face_centres
from inflowmatch.io_openfoam import list_time_dirs, read_vector_field


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--planes", required=True, help="patch directory of the precursor planes")
    p.add_argument("--case", default=".", help="this case (default .)")
    p.add_argument("--patch", default="inlet")
    p.add_argument("--dt-rtol", type=float, default=1e-6, help="tolerance on uniform spacing")
    a = p.parse_args()

    planes, case = Path(a.planes), Path(a.case)
    grid = Grid.from_points_file(planes / "points")
    times = list_time_dirs(planes)
    t = np.array([s for s, _ in times])
    dt = float(np.median(np.diff(t)))
    if np.abs(np.diff(t) / dt - 1).max() > a.dt_rtol:
        raise SystemExit(f"planes not uniform in time (dt {dt:g} s)")
    imap = InletMap(grid, read_face_centres(case / "0" / "C", a.patch))
    out = BoundaryDataWriter(case / "constant" / "boundaryData" / a.patch, imap, dt)
    for _, d in times:
        out.write(grid.to_tensor(read_vector_field(d / "U", dtype=np.float64)))
    print(f"{len(times)} planes every {dt:g} s, 0 .. {(len(times) - 1) * dt:.6g} s "
          f"-> {out.dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
