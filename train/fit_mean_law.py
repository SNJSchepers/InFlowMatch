#!/usr/bin/env python3
"""Fit the analytic mean-profile law to the mean profile of one LES, and score it.

    python train/fit_mean_law.py --cache data/U20 --u-tau 1.0469

The models are conditioned on, and normalised by, an analytic law rather than
a measured profile, so that they can be used where no data exist
(:mod:`inflowmatch.correlations`).  This is the one step that ties that law to
data: it fits ``(kappa, B, Pi)`` of the modified log-wake law (or of Spalding
plus a Coles wake, ``--no-centre-term``) to the mean profile of a cache, and
reports how well the fitted law reproduces u_tau from the bulk velocity and the
profile itself.  Run it once per flow family; to use the result, enter the
constants in ``inflowmatch.correlations`` and retrain.

u_tau of the data is needed to put the profile in wall units.  By default it
is estimated from the wall gradient between the wall and the first grid point,
which on a grid with y+_1 ~ 2 reads ~0.2% low; pass ``--u-tau`` if a better
value is known.  The released constants were fitted with ``--u-tau 1.0469``
on the U_b = 20 m/s LES.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import case_condition
from inflowmatch.cache import load_case
from inflowmatch.correlations import (CALIBRATED_LAW, MODIFIED_LAW, TEXTBOOK_LAW,
                                      MeanProfileLaw, dean_u_tau)
from inflowmatch.evaluation.metrics import friction_velocity


def score(law, grid, mean_plus, u_tau_true, u_bulk, nu) -> dict:
    """How well does this law reproduce u_tau and the profile?"""
    ut = law.u_tau_from_bulk(grid, u_bulk, nu)
    # the profile error is taken at the true u_tau, so that it does not repeat
    # the u_tau error
    resid = law.profile(grid, u_tau_true, nu)[:, 0] - mean_plus[:, 0]
    uc = float(mean_plus[:, 0].max())
    return {"kappa": law.kappa, "B": law.B, "pi_wake": law.pi_wake,
            "centre_term": law.centre_term, "provenance": law.provenance,
            "u_tau": float(ut), "u_tau_rel_err": float(ut / u_tau_true - 1.0),
            "profile_max_abs_err_plus": float(np.abs(resid).max()),
            "profile_max_err_pct_of_Uc": float(100 * np.abs(resid).max() / uc)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--u-tau", type=float, default=None,
                   help="friction velocity of the data [m/s]; default: two-point wall gradient")
    p.add_argument("--no-centre-term", action="store_true",
                   help="fit Spalding + Coles wake instead of the modified log-wake law")
    p.add_argument("--out", default=None, help="write the scores as JSON")
    args = p.parse_args()

    case = load_case(args.cache)
    grid = case.grid
    u_bulk, nu = case_condition(case.meta, None, args.cache)
    h = float(grid.y[-1]) / 2.0
    mean = np.asarray(case.U).mean(axis=(0, 2))
    if args.u_tau is None:
        u_tau = friction_velocity(mean[:, 0], grid.y, nu)["u_tau"]
        src = "two-point wall gradient"
    else:
        u_tau, src = args.u_tau, "given"
    mean_plus = mean / u_tau
    re_tau = u_tau * h / nu
    centre = not args.no_centre_term

    print(f"  {args.cache}: U_b {u_bulk:.3f} m/s, u_tau {u_tau:.4f} m/s ({src}), "
          f"Re_tau {re_tau:.1f}")
    ud = dean_u_tau(u_bulk, h, nu)
    print(f"  Dean's correlation (cross-check): u_tau {ud:.4f} ({100 * (ud / u_tau - 1):+.2f}%)")
    fitted = MeanProfileLaw.calibrate(grid, mean_plus, u_tau, nu, centre_term=centre,
                                      provenance=("modified log-wake " if centre else "")
                                      + f"fitted on Re_tau={re_tau:.0f} LES")

    print(f"\n  {'law':<16s} {'kappa':>7s} {'B':>7s} {'Pi':>7s} {'u_tau':>8s} {'err':>8s} "
          f"{'max|dU+|':>9s} {'% of Uc':>8s}")
    rows = {}
    for name, law in (("textbook", TEXTBOOK_LAW), ("CALIBRATED_LAW", CALIBRATED_LAW),
                      ("MODIFIED_LAW", MODIFIED_LAW), ("fitted here", fitted)):
        s = score(law, grid, mean_plus, u_tau, u_bulk, nu)
        rows[name] = s
        print(f"  {name:<16s} {s['kappa']:7.4f} {s['B']:7.4f} {s['pi_wake']:7.4f} "
              f"{s['u_tau']:8.4f} {100 * s['u_tau_rel_err']:+7.2f}% "
              f"{s['profile_max_abs_err_plus']:9.3f} {s['profile_max_err_pct_of_Uc']:7.2f}%")

    print("\n  constants for inflowmatch/correlations.py:")
    print(f"  MeanProfileLaw(kappa={fitted.kappa:.4f}, B={fitted.B:.4f}, "
          f"pi_wake={fitted.pi_wake:.4f}{', centre_term=True' if centre else ''},\n"
          f"                 provenance={fitted.provenance!r})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print(f"\n  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
