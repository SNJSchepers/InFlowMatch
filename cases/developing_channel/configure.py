#!/usr/bin/env python3
"""Set up the developing channel with one of four inlets.  Standard library only.

    python3 configure.py --u-bulk 20 --nu 1.569e-5 --h 0.00875 --inlet inflowmatch

A channel with an inlet and a convective outlet, periodic in z, on the
cross-section mesh of the precursor.  The inlet (``--inlet``):

* ``inflowmatch``: planes from ``inflowmatch generate``;
* ``precursor``: planes from the ``inflow`` stage of ``../precursor``,
  mapped by ``precursor_inflow.py``;
* ``fsm``: OpenFOAM's digital-filter inlet (``turbulentDigitalFilterInlet``,
  forward stepwise method);
* ``dfsem``: OpenFOAM's divergence-free synthetic eddy method
  (``turbulentDFSEMInlet``).
  Both synthetic inlets take the mean, the Reynolds stresses and length scales
  measured on a periodic LES, written by ``synthetic_inputs.py``.

Writes:

    system/caseParameters     condition, mesh, run and averaging times
    system/decomposeParDict
    system/setExprFieldsDict  initial field (1/7 power law)
    system/stations           instantaneous planes at x/h = --stations
    system/sampleMeans        time-averaged profiles every h/2 (Allpost)
    constant/inletBC          the inlet condition

Defaults are those of the comparison in the paper: Lx = 30h, statistics after
3 flow-throughs, 13.6 flow-throughs in all.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from channel import Channel, decompose_dict, write_dict  # noqa: E402

SCRIPT = "developing_channel/configure.py"

MAPPED = """\
// Planes in constant/boundaryData/inlet/<t>/U, exactly on the inlet face
// centres, so 'nearest' hands every face its own value; linear in time.
// Do not use planarInterpolation: on this stretched grid its triangulation
// misplaces values (inlet flux -1%, single faces off by up to 18 m/s; v2506).
type            timeVaryingMappedFixedValue;
mapMethod       nearest;
setAverage      false;
value           uniform ({ub:g} 0 0);
"""

FSM = """\
// Digital filter, forward stepwise method (Klein et al. 2003; Xie & Castro 2008),
// as in tutorials/incompressible/pimpleFoam/LES/planeChannel.
// Mean U and R: profiles in constant/boundaryData/inlet (synthetic_inputs.py).
// L: one set of integral scales, (Lxu Lxv Lxw / Lyu Lyv Lyw / Lzu Lzv Lzw),
// x row Lagrangian time scales [s], y and z rows lengths [m], measured on a
// periodic LES in constant/fsmScales (synthetic_inputs.py).
type            turbulentDigitalFilterInlet;
fsm             true;
n               ({ny} {nz});            // generation plane = the inlet faces (y z)
#include        "$FOAM_CASE/constant/fsmScales"
mean            {{ type mappedFile; mapMethod nearest; fieldTable U; }}
R               {{ type mappedFile; mapMethod nearest; }}
value           uniform ({ub:g} 0 0);
"""

DFSEM = """\
// Divergence-free synthetic eddy method (Poletto, Craft & Revell 2013), as in
// tutorials/incompressible/pimpleFoam/LES/planeChannel.  U, R and L: profiles
// in constant/boundaryData/inlet (synthetic_inputs.py).
type            turbulentDFSEMInlet;
delta           {h:.10g};              // channel half-height
U               {{ type mappedFile; mapMethod nearest; }}
R               {{ type mappedFile; mapMethod nearest; }}
L               {{ type mappedFile; mapMethod nearest; }}
d               4;                      // eddy density; 1 leaves isolated eddies
nCellPerEddy    1;
// The amplitude constant is not dimensionless: the fluctuations scale with
// sqrt(length unit), and scale 1 reproduces R only for h = 1 m.  1/sqrt(h)
// gives the core rms within 1-10%; near-wall u' ~65% (eddies limited to one cell).
scale           {scale:.4g};
value           uniform ({ub:g} 0 0);
"""


def initial_field(c: Channel) -> str:
    return f"""\
// 1/7 power-law mean profile at the bulk velocity, no fluctuations.  The inflow
// replaces it within one flow-through; statistics start at tStats.
expressions
(
    U
    {{
        field       U;
        dimensions  [0 1 -1 0 0 0 0];
        variables
        (
            "Ub = {c.u_bulk:.10g}"
            "h = {c.h:.10g}"
            "d = (pos().y() <= h) ? pos().y() : 2*h - pos().y()"
        );
        expression
        #{{
            vector(Ub*8.0/7.0*pow(max(d, 0)/h, 1.0/7.0), 0, 0)
        #}};
    }}
);
"""


def stations(c: Channel, xs) -> str:
    rows = []
    for x in xs:
        name = "x" + f"{x:g}".replace(".", "h") + ("" if "." in f"{x:g}" else "h")
        rows.append(f"        {name:<8}{{ ${{_plane}} point ({max(x * c.h, 1e-5):.8g} "
                    f"{c.h:.8g} 0); }}")
    return f"""\
// Instantaneous planes at x/h = {' '.join(f'{x:g}' for x in xs)}, one per
// decorrelation time ({c.dt_sparse:g} s), from tStats on.  Same format as the
// precursor's sparse stream: train/convert.py reads them.
stations
{{
    type                surfaces;
    libs                (sampling);
    writeControl        adjustableRunTime;
    writeInterval       {c.dt_sparse:.8g};
    timeStart           $tStats;
    interpolationScheme cellPoint;
    surfaceFormat       boundaryData;
    formatOptions       {{ boundaryData {{ format binary; }} }}
    fields              (U);
    _plane
    {{
        type            cuttingPlane;
        normal          (1 0 0);
        interpolate     true;
        triangulate     false;
    }}
    surfaces
    {{
{chr(10).join(rows)}
    }}
}}
"""


def sample_means(c: Channel, lx_h: float) -> str:
    n = int(math.floor(lx_h * 2 + 1e-9)) - 1
    rows = "\n".join(f"            x{k:03d} {{ ${{_plane}} point ({k * c.h / 2:.8g} {c.h:.8g} 0); }}"
                     f"   // x/h {k / 2:g}" for k in range(1, n + 1))
    return f"""\
// Time-averaged profiles every h/2 and the mean wall shear stress, from the
// averages of the last write:  ./Allpost
functions
{{
    wallMeans
    {{
        type                surfaces;
        libs                (sampling);
        surfaceFormat       raw;
        interpolationScheme cell;
        fields              (wallShearStressMean);
        surfaces
        {{
            walls {{ type patch; patches (bottomWall topWall); interpolate false; }}
        }}
    }}
    profileMeans
    {{
        type                surfaces;
        libs                (sampling);
        surfaceFormat       raw;
        interpolationScheme cellPoint;
        fields              (UMean UPrime2Mean);
        _plane
        {{
            type            cuttingPlane;
            normal          (1 0 0);
            interpolate     true;
            triangulate     false;
        }}
        surfaces
        {{
{rows}
        }}
    }}
}}
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--u-bulk", type=float, required=True, help="bulk velocity [m/s]")
    p.add_argument("--nu", type=float, required=True, help="kinematic viscosity [m^2/s]")
    p.add_argument("--h", type=float, required=True, help="channel half-height [m]")
    p.add_argument("--inlet", required=True, choices=["inflowmatch", "precursor", "fsm", "dfsem"])
    p.add_argument("--lx", type=float, default=30.0, help="length / h (default 30)")
    p.add_argument("--lz", type=float, default=3.0, help="width / h (default 3)")
    p.add_argument("--np", type=int, default=960, help="MPI ranks (default 960)")
    p.add_argument("--t-stats", type=float, default=3.0,
                   help="start of the statistics, in flow-throughs (default 3)")
    p.add_argument("--t-end", type=float, default=13.6,
                   help="end of the run, in flow-throughs (default 13.6)")
    p.add_argument("--stations", type=float, nargs="+",
                   default=[0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25],
                   help="x/h of the instantaneous planes")
    a = p.parse_args()

    case = Path(__file__).resolve().parent
    c = Channel(a.u_bulk, a.nu, a.h, a.lx, a.lz)
    n_writes = max(1, round(a.t_end))                     # one write per flow-through,
    t_end = a.t_end * c.ftt                               # the last at endTime
    params = c.parameters() + f"""
// run
deltaT0             {c.dt_dense / 10:.4g};
endTimeRun          {t_end:.10g};      // {a.t_end:g} flow-throughs
writeIntervalRun    {t_end / n_writes:.10g};
tStats              {a.t_stats * c.ftt:.10g};      // {a.t_stats:g} flow-throughs
"""
    write_dict(case / "system" / "caseParameters", params, SCRIPT)
    write_dict(case / "system" / "decomposeParDict", decompose_dict(a.np), SCRIPT)
    write_dict(case / "system" / "setExprFieldsDict", initial_field(c), SCRIPT)
    write_dict(case / "system" / "stations",
               stations(c, [x for x in a.stations if x < a.lx]), SCRIPT)
    write_dict(case / "system" / "sampleMeans", sample_means(c, a.lx), SCRIPT)
    bc = {"inflowmatch": MAPPED, "precursor": MAPPED, "fsm": FSM, "dfsem": DFSEM}[a.inlet]
    write_dict(case / "constant" / "inletBC",
               bc.format(ub=a.u_bulk, ny=2 * c.n, nz=c.nz, h=a.h, scale=1 / math.sqrt(a.h)),
               SCRIPT)
    (case / "constant" / "inletType").write_text(a.inlet + "\n")

    c.report()
    print(f"  run {t_end:.6g} s = {a.t_end:g} flow-throughs, statistics from "
          f"{a.t_stats * c.ftt:.6g} s;  {c.cells / a.np / 1e3:.0f}k cells per rank")
    print("\nnext:  ./Allrun.pre   (mesh and inlet face centres), then the inlet data:")
    cond = f"--u-bulk {a.u_bulk:g} --h {a.h:g} --nu {a.nu:g}"
    if a.inlet == "inflowmatch":
        print(f"  inflowmatch generate {cond} --lz {c.lz:.10g} --end-time {t_end:.10g} --case .")
    elif a.inlet == "precursor":
        print(f"  ../precursor: configure.py {cond} --inflow-time {t_end:.10g} ..., "
              "./Allrun.pre, ./Allrun init, ./Allrun inflow")
        print("  python3 precursor_inflow.py --planes <precursor>/postProcessing/inflowPlanes/inlet")
    else:
        print("  python3 synthetic_inputs.py --cache <cache of a periodic LES at this condition>")
    print("then:  ./Allrun.decompose  (serial), ./Allrun  (parallel)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
