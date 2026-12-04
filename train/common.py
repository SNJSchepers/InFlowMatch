"""Helpers shared by the training scripts."""
from __future__ import annotations

import numpy as np


def case_condition(meta: dict, u_bulk=None, name="cache"):
    """(U_b, nu) of a cache: U_b from the argument or the metadata, nu from the metadata."""
    if "nu" not in meta:
        raise SystemExit(f"{name}: no 'nu' in the cache metadata; reconvert with train/convert.py")
    ub = u_bulk if u_bulk is not None else meta.get("u_bulk")
    if ub is None:
        raise SystemExit(f"{name}: no 'u_bulk' in the cache metadata; pass --u-bulks")
    return float(ub), float(meta["nu"])


def outer_metrics(U, grid, prof, u_tau):
    """Outer-layer readout ``(outer -u'v'+, large-scale u'+^2)``, for monitoring.

    * mean of -u'v'+ over eta 0.2-0.8, both halves folded (sign flipped above
      the centreline);
    * u'+^2 at eta ~ 0.27 in spanwise wavelengths longer than h, both walls.
    """
    h = float(grid.y[-1]) / 2.0
    d = np.minimum(grid.y, 2 * h - grid.y)
    eta = d / h
    sgn = np.where(grid.y <= h, 1.0, -1.0)
    uvp = -sgn * prof.uv / u_tau**2
    m = (eta >= 0.2) & (eta <= 0.8)
    outer_uv = float(uvp[m].mean())
    js = [int(np.argmin(np.abs(grid.y - e * h))) for e in (0.27, 2 - 0.27)]
    lam = grid.lz / np.maximum(np.arange(grid.nz // 2 + 1), 1e-12)
    big = (lam > h) & (np.arange(grid.nz // 2 + 1) > 0)
    e = 0.0
    for j in js:
        f = (U[:, j, :, 0] - prof.mean[j, 0]) / u_tau
        F = np.fft.rfft(f, axis=-1) / grid.nz
        P = np.abs(F) ** 2
        P[:, 1:] *= 2.0                                   # one-sided
        if grid.nz % 2 == 0:
            P[:, -1] /= 2.0
        e += float(P[:, big].sum(axis=1).mean())
    return outer_uv, e / len(js)


def large_scale_corr(a, b, grid, u_tau, nu, j, lam_min=200.0):
    """Correlation of the spanwise large scales (lambda_z+ > lam_min) of u' at row j.

    Sample by sample between two plane ensembles: about 0.98 for consecutive
    LES planes, 0 for independent draws.  Measures whether one step of the
    autoregressive model keeps the large structures.
    """
    k_max = int(grid.lz / (nu / u_tau) / lam_min)

    def lowpass(U):
        f = np.asarray(U[:, j, :, 0], dtype=np.float64)
        f = f - f.mean(axis=1, keepdims=True)
        F = np.fft.rfft(f, axis=1)
        F[:, k_max + 1:] = 0.0
        return np.fft.irfft(F, n=f.shape[1], axis=1)

    x, y = lowpass(a), lowpass(b)
    num = (x * y).sum(axis=1)
    den = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1)) + 1e-30
    return float((num / den).mean())
