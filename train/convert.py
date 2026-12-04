#!/usr/bin/env python3
"""Convert the sampled planes of one LES into a training cache.

    python train/convert.py --sparse  <case>/postProcessing/inletSparse/inlet \
                            --bursts  <case>/postProcessing \
                            --u-bulk 20.0 --nu 1.569e-5 --out data/U20

Two streams of planes, written by the precursor LES on the inlet plane
(OpenFOAM ``surfaceFormat boundaryData``, see cases/):

* ``--sparse``: one patch directory (``points`` + ``<time>/U``), planes about one
  decorrelation time apart, uniform in time.  Trains the plane model.
  Written to ``U_raw.npy``.
* ``--bursts``: a directory holding ``burst000/inlet``, ``burst001/inlet``, ...,
  each a short time-resolved sequence at the solver step.  Trains the
  autoregressive model.  Written to ``U_bursts.npy``.  The first frame of every
  burst is dropped (it lands on whatever step the solver was at).

Either stream may be given alone.  The planes are put on a tensor grid
(``grid.npz``); the duplicated spanwise seam plane is averaged.  No-slip at the
walls and the bulk velocity (to 0.05 m/s of ``--u-bulk``) are checked.
``--u-bulk`` and ``--nu`` are recorded in the metadata, from which training
reads the condition.
"""
from __future__ import annotations

import argparse

from inflowmatch.cache import convert, convert_bursts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sparse", help="patch directory of the sparse stream")
    p.add_argument("--bursts", help="directory containing burst*/inlet")
    p.add_argument("--u-bulk", type=float, required=True, help="bulk velocity of the LES [m/s]")
    p.add_argument("--nu", type=float, required=True, help="kinematic viscosity [m^2/s]")
    p.add_argument("--out", required=True, help="cache directory")
    p.add_argument("--field", default="U")
    p.add_argument("--dt-rtol", type=float, default=1e-9,
                   help="tolerance on uniform spacing of the sparse stream; raise only for "
                        "records stitched from restarted runs")
    a = p.parse_args()
    if not (a.sparse or a.bursts):
        p.error("give --sparse and/or --bursts")
    if a.sparse:
        case = convert(a.sparse, a.out, u_bulk=a.u_bulk, nu=a.nu, field=a.field,
                       dt_rtol=a.dt_rtol)
        print(f"sparse stream ready: {case!r}\n")
    if a.bursts:
        b = convert_bursts(a.bursts, a.out, u_bulk=a.u_bulk, nu=a.nu, field=a.field)
        print(f"bursts ready: {b!r}  ({b.n_bursts} independent realisations: "
              f"{100 * (2 / b.n_bursts) ** 0.5:.0f}% error on a variance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
