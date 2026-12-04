"""Command line: ``inflowmatch generate ...``.

Writes a turbulent inflow for an OpenFOAM channel case directly into
``<case>/constant/boundaryData/<patch>``, on the face centres of the inlet
patch.  Before the first run, in the case::

    postProcess -func writeCellCentres -time 0      # writes 0/C

and use for the inlet velocity::

    inlet
    {
        type            timeVaryingMappedFixedValue;
        mapMethod       nearest;
        offset          (0 0 0);
        setAverage      false;
    }
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

BC_SNIPPET = """    {patch}
    {{
        type            timeVaryingMappedFixedValue;
        mapMethod       nearest;
        offset          (0 0 0);
        setAverage      false;
    }}"""


def _generate(a) -> int:
    from .generate import DEFAULT_AR, DEFAULT_PLANE, InflowGenerator
    from .inlet import BoundaryDataWriter, InletMap, read_face_centres

    if a.case is None and a.npy is None:
        print("give --case (OpenFOAM output) and/or --npy (array output)", file=sys.stderr)
        return 2
    gen = InflowGenerator(a.u_bulk, a.h, a.nu, a.lz,
                          plane_ckpt=a.plane or DEFAULT_PLANE, ar_ckpt=a.ar or DEFAULT_AR,
                          n_steps=a.n_steps, spinup=a.spinup, anchor=a.anchor,
                          mean_anchor=not a.no_mean_anchor, envelope=a.envelope,
                          seed=a.seed, device=a.device)
    if a.end_time is not None:
        frames = math.ceil(a.end_time / gen.dt + 1e-9) + 1
    else:
        frames = a.frames
    print(gen.info + f"planes {frames}, t = 0 .. {(frames - 1) * gen.dt:.6g} s\n", flush=True)

    writer = None
    if a.case is not None:
        case = Path(a.case)
        cfile = Path(a.centres) if a.centres else case / "0" / "C"
        if not cfile.exists():
            print(f"{cfile} not found: run 'postProcess -func writeCellCentres -time 0' in "
                  f"the case first, or pass --centres", file=sys.stderr)
            return 2
        centres = read_face_centres(cfile, a.patch)
        imap = InletMap(gen.grid, centres, y0=a.y0, z0=a.z0)
        out = case / "constant" / "boundaryData" / a.patch
        writer = BoundaryDataWriter(out, imap, gen.dt)
        print(f"{len(centres)} inlet faces, lower wall y0 = {imap.y0:.6g} m, "
              f"z0 = {imap.z0:.6g} m -> {out}", flush=True)
    U = None
    if a.npy is not None:
        npy = Path(a.npy); npy.mkdir(parents=True, exist_ok=True)
        U = np.lib.format.open_memmap(npy / "U.npy", mode="w+", dtype=np.float32,
                                      shape=(frames, gen.grid.ny, gen.grid.nz, 3))
        np.savez(npy / "grid.npz", y=gen.grid.y, z=gen.grid.z, lz=gen.grid.lz,
                 t=np.arange(frames) * gen.dt)
        (npy / "info.txt").write_text(gen.info)

    tic = time.time()
    for k, u in enumerate(gen.planes(frames)):
        if writer is not None:
            writer.write(u)
        if U is not None:
            U[k] = u
    if U is not None:
        U.flush()
    e = 100 * np.array(gen.bulk_err)
    print(f"\n{frames} planes in {time.time() - tic:.0f} s; bulk velocity before correction "
          f"{e.mean():+.2f}% ({e.min():+.2f} .. {e.max():+.2f}%), restored on every plane")
    if writer is not None:
        print(f"\nIn 0/U, use for the inlet patch:\n{BC_SNIPPET.format(patch=a.patch)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="inflowmatch",
                                description="Turbulent inflow generation for LES of channel flow.")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate an inflow",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c = g.add_argument_group("condition")
    c.add_argument("--u-bulk", type=float, required=True, help="bulk velocity [m/s]")
    c.add_argument("--h", type=float, required=True, help="channel HALF-height [m]")
    c.add_argument("--nu", type=float, required=True, help="kinematic viscosity [m^2/s]")
    c.add_argument("--lz", type=float, default=None,
                   help="spanwise width of the periodic inlet [m] (default 3h)")
    d = g.add_argument_group("duration (one of)")
    dd = d.add_mutually_exclusive_group(required=True)
    dd.add_argument("--end-time", type=float, help="cover t = 0 .. end-time [s]")
    dd.add_argument("--frames", type=int, help="number of planes")
    o = g.add_argument_group("output")
    o.add_argument("--case", help="OpenFOAM case: writes constant/boundaryData/<patch>")
    o.add_argument("--patch", default="inlet", help="inlet patch name (default inlet)")
    o.add_argument("--centres", help="face centres file (default <case>/0/C); .npy or text also")
    o.add_argument("--y0", type=float, default=None,
                   help="y of the lower wall (default: face centres symmetric about the centre)")
    o.add_argument("--z0", type=float, default=None, help="spanwise start of the inlet (default: from the faces)")
    o.add_argument("--npy", help="also write U.npy + grid.npz on the generator grid to this folder")
    m = g.add_argument_group("model (defaults as in the paper)")
    m.add_argument("--n-steps", type=int, default=40, help="midpoint ODE steps per plane")
    m.add_argument("--spinup", type=int, default=500, help="steps before the first written plane")
    m.add_argument("--anchor", type=int, default=128, help="draws for stress anchoring; 0 = off")
    m.add_argument("--no-mean-anchor", action="store_true", help="switch mean anchoring off")
    m.add_argument("--envelope", choices=["hybrid", "law"], default="hybrid",
                   help="rms law input (hybrid: as trained, DNS trend above Re_tau 840)")
    m.add_argument("--plane", help="plane-model weights (default: released)")
    m.add_argument("--ar", help="autoregressive-model weights (default: released)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    a = p.parse_args(argv)
    return _generate(a)


if __name__ == "__main__":
    raise SystemExit(main())
