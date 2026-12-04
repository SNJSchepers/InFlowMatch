#!/usr/bin/env python3
"""Set up the periodic precursor channel at a condition.  Standard library only.

    python3 configure.py --u-bulk 20 --nu 1.569e-5 --h 0.00875 --np 192

Writes, from (U_b, nu, h) and the box size:

    system/caseParameters    condition, mesh, and the end time of every stage
    system/setExprFieldsDict the initial field
    system/decomposeParDict
    system/inletSampler      the sampled plane, shared by every stream
    system/campaignFunctions the training data: sparse stream + bursts
    system/inflowFunctions   (with --inflow-time) continuous planes for an inlet

The stages, run by ``Allrun <stage>``:

* ``init`` (after the serial ``Allrun.pre``): from a perturbed laminar profile, ``--init`` flow-throughs.
* ``campaign``: from the end of ``init``, the training data of InFlowMatch:
    * sparse stream: one plane per decorrelation time (23 t_nu), at least
      ``--n-sparse`` planes and ``--min-turnovers`` eddy turnovers h/u_tau;
      ``postProcessing/inletSparse/inlet``;
    * bursts: ``--n-bursts`` x ``--burst-frames`` planes at 1.54 t_nu, spread
      evenly over the run; ``postProcessing/burstNNN/inlet``.
  Convert both with ``train/convert.py``.
* ``inflow``: from the end of ``init``, planes every 1.54 t_nu for
  ``--inflow-time`` seconds: a precursor inlet for ``../developing_channel``.
  Run it in a copy of the case made after ``init``.

The training LES were run with these settings at Lx = 6h, Lz = 3h.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from channel import Channel, decompose_dict, write_dict  # noqa: E402

SCRIPT = "precursor/configure.py"


def sampler(c: Channel) -> str:
    return f"""\
// The plane all streams sample: just downstream of the periodic inlet.
// cellPoint + interpolate gives values on the mesh vertices, exactly zero at
// the walls; boundaryData is the format timeVaryingMappedFixedValue reads.
type                surfaces;
libs                (sampling);
interpolationScheme cellPoint;
surfaceFormat       boundaryData;
formatOptions       {{ boundaryData {{ format binary; }} }}
fields              (U);

surfaces
{{
    inlet
    {{
        type            cuttingPlane;
        point           (1e-05 {c.h:.10g} 0);
        normal          (1 0 0);
        interpolate     true;
        triangulate     false;
    }}
}}
"""


def initial_field(c: Channel) -> str:
    return """\
// Initial field: laminar profile plus near-wall streaks and noise, so the
// flow becomes turbulent within a few flow-throughs.
expressions
(
    U
    {{
        field       U;
        dimensions  [0 1 -1 0 0 0 0];
        variables
        (
            "Ubar = {Ub:.10g}"
            "h = {h:.10g}"
            "utau = 0.09*Ubar*pow(2*h*Ubar/{nu:.10g}, -0.12)"
            "d = (pos().y() <= h) ? pos().y() : 2*h - pos().y()"
            "yPlus = d*utau/{nu:.10g}"
            "zPlus = pos().z()*utau/{nu:.10g}"
            "xPlus = pos().x()*utau/{nu:.10g}"
            "streak = 0.125*Ubar*(yPlus/40)*exp(-0.00055*sqr(yPlus) + 0.5)*cos(2*pi()*zPlus/200)"
            "wiggle = (Ubar/200)*yPlus*exp(-0.00055*sqr(yPlus))*sin(2*pi()*xPlus/500)"
            "dev = 1 + 0.4*(rand() - 0.5)"
        );
        expression
        #{{
            vector
            (
                1.5*Ubar*d/h*(2 - d/h) + 4*streak*dev + 8*(rand() - 0.5),
                8*(rand() - 0.5),
                4*wiggle*dev + 8*(rand() - 0.5)
            )
        #}};
    }}
);
""".format(Ub=c.u_bulk, h=c.h, nu=c.nu)


def campaign(c: Channel, t0: float, a) -> tuple[str, float, str]:
    """(functions, endTime, report) of the training-data stage."""
    want = max(a.n_sparse * c.dt_sparse, a.min_turnovers * c.t_eddy)
    n_steps = math.ceil(want / c.dt_sparse) * c.n_sparse_steps     # in dense intervals
    total = n_steps * c.dt_dense
    spacing = (n_steps - a.burst_frames) // (a.n_bursts - 1) if a.n_bursts > 1 else 0
    if a.n_bursts > 1 and spacing * c.dt_dense < 5 * c.n_sparse_steps * c.dt_dense:
        raise SystemExit("bursts closer than 5 decorrelation times: fewer --n-bursts")
    out = [f"""\
// Sparse stream: one plane per decorrelation time ({c.dt_sparse:g} s), the
// plane model's training data.
inletSparse
{{
    #include "inletSampler"
    writeControl    adjustableRunTime;
    writeInterval   {c.dt_sparse:.8g};
    timeStart       {t0:.10g};
}}

// Bursts: {a.n_bursts} x {a.burst_frames} planes every {c.dt_dense:g} s, spaced
// {spacing * c.dt_dense:.6g} s apart: the autoregressive model's training data.
"""]
    for k in range(a.n_bursts):
        ts = t0 + k * spacing * c.dt_dense
        te = ts + (a.burst_frames - 0.5) * c.dt_dense      # half-step margin on the last write
        out.append(f"burst{k:03d} {{ #include \"inletSampler\" writeControl adjustableRunTime; "
                   f"writeInterval {c.dt_dense:.8g}; timeStart {ts:.10g}; timeEnd {te:.10g}; }}\n")
    n_sparse = n_steps // c.n_sparse_steps
    report = (f"  campaign: {total:.6g} s = {total / c.t_eddy:.0f} h/u_tau, "
              f"{n_sparse} sparse planes + {a.n_bursts} x {a.burst_frames} burst planes")
    return "".join(out), t0 + total, report


def inflow(c: Channel, t0: float, duration: float) -> tuple[str, float]:
    # the first write lands one interval after t0: n planes span (n-1) dt
    n = math.ceil(duration / c.dt_dense) + 1
    end = t0 + n * c.dt_dense
    return f"""\
// Inlet planes for a developing channel: every {c.dt_dense:g} s, {n} planes
// ({duration:g} s).  Map them onto the inlet with developing_channel/precursor_inflow.py.
inflowPlanes
{{
    #include "inletSampler"
    writeControl    adjustableRunTime;
    writeInterval   {c.dt_dense:.8g};
    timeStart       {t0:.10g};
}}
""", end


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--u-bulk", type=float, required=True, help="bulk velocity [m/s]")
    p.add_argument("--nu", type=float, required=True, help="kinematic viscosity [m^2/s]")
    p.add_argument("--h", type=float, required=True, help="channel half-height [m]")
    p.add_argument("--lx", type=float, default=6.0, help="box length / h (default 6)")
    p.add_argument("--lz", type=float, default=3.0, help="box width / h (default 3)")
    p.add_argument("--np", type=int, default=192, help="MPI ranks (default 192)")
    p.add_argument("--init", type=float, default=100.0,
                   help="flow-throughs of the init stage (default 100)")
    p.add_argument("--n-sparse", type=int, default=2000, help="minimum sparse planes")
    p.add_argument("--min-turnovers", type=float, default=90.0,
                   help="minimum campaign length in h/u_tau (default 90)")
    p.add_argument("--n-bursts", type=int, default=80)
    p.add_argument("--burst-frames", type=int, default=64)
    p.add_argument("--inflow-time", type=float, default=None,
                   help="length [s] of the inflow stage (the developing channel's endTime)")
    a = p.parse_args()

    case = Path(__file__).resolve().parent
    c = Channel(a.u_bulk, a.nu, a.h, a.lx, a.lz)
    t_init = max(1, round(a.init * c.ftt / c.dt_dense)) * c.dt_dense   # on the write grid
    # writes about every 10 flow-throughs, with init ending exactly on one, so
    # that the next stage starts from it
    write_interval = t_init / max(1, round(a.init / 10))
    funcs, t_campaign, rep = campaign(c, t_init, a)
    params = c.parameters() + f"""
// stages (Allrun <stage>); each starts where init ends
deltaT0             {c.dt_dense / 10:.4g};
writeIntervalInit   {write_interval:.10g};      // ~10 flow-throughs
endTimeInit         {t_init:.10g};
endTimeCampaign     {t_campaign:.10g};
"""
    write_dict(case / "system" / "setExprFieldsDict", initial_field(c), SCRIPT)
    write_dict(case / "system" / "inletSampler", sampler(c), SCRIPT)
    write_dict(case / "system" / "campaignFunctions", funcs, SCRIPT)
    if a.inflow_time:
        f, t_inflow = inflow(c, t_init, a.inflow_time)
        write_dict(case / "system" / "inflowFunctions", f, SCRIPT)
        params += f"endTimeInflow       {t_inflow:.10g};\n"
    write_dict(case / "system" / "caseParameters", params, SCRIPT)
    write_dict(case / "system" / "decomposeParDict", decompose_dict(a.np), SCRIPT)

    c.report()
    print(f"  init: {t_init:.6g} s = {a.init:g} flow-throughs")
    print(rep)
    if a.inflow_time:
        print(f"  inflow: {t_inflow - t_init:.6g} s of planes every {c.dt_dense:g} s")
    print(f"  {c.cells / a.np / 1e3:.0f}k cells per rank on {a.np} ranks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
