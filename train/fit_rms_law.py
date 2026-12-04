#!/usr/bin/env python3
"""Fit the analytic rms envelope to the rms profiles of one LES, and score it.

    python train/fit_rms_law.py --cache data/U20

The rms envelope is an input of the models, not their target, so it only has
to be roughly right: an envelope 19% wrong on average performs as well as the
exact profile.  The near-wall exponents ``p = (1, 2, 1)`` are held at their
exact values from continuity and no-slip; ``(a, y_peak, q)`` are fitted per
component, on ``log(rms)``, so that the near-wall decades count as much as the
peak.

The rms is computed in the models' own coordinates (u_tau from the mean law at
the cache's bulk velocity), on the training split.  The released
Reynolds-dependent law ``RMS_LAW_RE`` interpolates two such fits, at
U_b = 10 and 20 m/s; to use new fits, enter them in
``inflowmatch.correlations`` and retrain.

Note: on the released U_b = 20 m/s cache this script gives
a = (2.833, 1.199, 1.420), y_peak = (15.2, 75.1, 51.3), q = (0.416, 0.390, 0.478),
up to 4% from the constants of the released models (``CALIBRATED_RMS_LAW``),
which were fitted on an earlier processing of the same LES.  The difference is
far inside what the envelope tolerates; the released models are defined by the
constants they were trained with.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from common import case_condition
from inflowmatch.cache import load_case
from inflowmatch.correlations import CALIBRATED_RMS_LAW, MEAN_LAWS, RmsProfileLaw
from inflowmatch.datasets import Normalizer, make_split


def measured_rms(case, grid, norm):
    """rms profile in wall units of the normalisation, on the training split."""
    split = make_split(case.n_snapshots, dt=case.meta["dt"])
    x = norm.forward(np.asarray(case.U[split.train_indices]))
    rms = np.sqrt(((x * norm.g[:, None, :]) ** 2).mean(axis=(0, 2)))
    full = np.zeros((grid.ny, 3), dtype=np.float64)
    full[norm.interior] = rms
    return full


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--mean-law", choices=sorted(MEAN_LAWS), default="calibrated",
                   help="law that sets u_tau (the released rms fits used 'calibrated')")
    p.add_argument("--out", default=None, help="write the fitted constants as JSON")
    args = p.parse_args()

    case = load_case(args.cache)
    grid = case.grid
    u_bulk, nu = case_condition(case.meta, None, args.cache)
    norm = Normalizer.from_law(grid, MEAN_LAWS[args.mean_law], u_bulk=u_bulk, nu=nu)
    u_tau = norm.u_tau
    re_tau = u_tau * (grid.y[-1] / 2) / nu
    true = measured_rms(case, grid, norm)
    d_plus = np.asarray(grid.d_wall) * u_tau / nu
    interior = np.zeros(grid.ny, dtype=bool)
    interior[norm.interior] = True
    fit_mask = interior & (true[:, 0] > 1e-6)
    print(f"  {args.cache}: u_tau {u_tau:.4f} m/s (from the {args.mean_law} law), "
          f"Re_tau {re_tau:.1f}; fitting {fit_mask.sum()} of {grid.ny} rows")

    p_fixed = (1.0, 2.0, 1.0)
    a, yp, q = [], [], []
    for c, name in enumerate("uvw"):
        y = true[fit_mask, c]
        lo = d_plus[fit_mask] <= re_tau * 0.999
        a0 = float(np.max(np.where(lo, y, 0.0)))
        y0 = float(d_plus[fit_mask][np.argmax(np.where(lo, y, 0.0))])

        def resid(theta, c=c, y=y):
            law = RmsProfileLaw(a=(theta[0],) * 3, y_peak=(theta[1],) * 3,
                                q=(theta[2],) * 3, p=(p_fixed[c],) * 3)
            model = law.profile(grid, u_tau, nu)[fit_mask, 0]
            return np.log(np.maximum(model, 1e-8)) - np.log(y)

        sol = least_squares(resid, [a0, y0, 0.55],
                            bounds=([0.1, 1.0, 0.05], [10.0, 400.0, 5.0]))
        a.append(sol.x[0]); yp.append(sol.x[1]); q.append(sol.x[2])
    fitted = RmsProfileLaw(a=tuple(a), y_peak=tuple(yp), q=tuple(q), p=p_fixed,
                           provenance=f"fitted on Re_tau={re_tau:.0f} LES")

    print(f"\n  {'law':<20}{'mean |err|':>12}{'max |err|':>12}")
    for label, law in (("CALIBRATED_RMS_LAW", CALIBRATED_RMS_LAW), ("fitted here", fitted)):
        model = law.profile(grid, u_tau, nu)
        rel = np.abs(model[fit_mask] - true[fit_mask]) / true[fit_mask]
        print(f"  {label:<20}{100 * rel.mean():>11.1f}%{100 * rel.max():>11.1f}%")
    model = fitted.profile(grid, u_tau, nu)
    for c, name in enumerate("uvw"):
        rel = np.abs(model[fit_mask, c] - true[fit_mask, c]) / true[fit_mask, c]
        print(f"    {name}': mean {100 * rel.mean():5.1f}%  max {100 * rel.max():5.1f}%")

    print("\n  constants for inflowmatch/correlations.py:")
    print(f"  RmsProfileLaw(a=({a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}),\n"
          f"                y_peak=({yp[0]:.2f}, {yp[1]:.2f}, {yp[2]:.2f}),\n"
          f"                q=({q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}),\n"
          f"                provenance={fitted.provenance!r})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"re_tau": float(re_tau), "u_tau": float(u_tau), "a": a, "y_peak": yp, "q": q},
            indent=2))
        print(f"\n  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
