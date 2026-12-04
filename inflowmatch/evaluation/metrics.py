"""Turbulence statistics for inlet-plane velocity ensembles.

This module deliberately does **not** import :mod:`inflowmatch`.  It consumes plain
numpy arrays of shape ``(n_samples, ny, nz, 3)`` in SI m/s together with a grid
object exposing ``y``, ``z``, ``dz``, ``d_wall``.  That keeps one implementation
of every statistic usable on the LES data and on generated planes alike, which
is the only way the numbers can be compared honestly.

Averaging convention
--------------------
``<.>`` denotes an average over the spanwise direction *and* over samples.  The
spanwise direction is homogeneous and periodic, so this is legitimate and buys
roughly 15 extra independent structures per snapshot.

Wall units
----------
Everything with a ``+`` suffix is normalised with ``u_tau`` and ``nu`` supplied
by the caller, never with a hard-coded value.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _field

import numpy as np

__all__ = [
    "Profiles", "compute_profiles", "friction_velocity", "spanwise_spectra",
    "quadrant_analysis", "total_stress_balance", "seam_continuity",
]


# --------------------------------------------------------------------------- #
#  One-point statistics
# --------------------------------------------------------------------------- #
@dataclass
class Profiles:
    """One-point statistics as functions of the wall-normal coordinate."""

    y: np.ndarray          #: (ny,) wall-normal coordinate [m]
    mean: np.ndarray       #: (ny, 3) <U_i>
    rms: np.ndarray        #: (ny, 3) sqrt(<u_i' u_i'>)
    uv: np.ndarray         #: (ny,)   <u'v'>
    skewness: np.ndarray   #: (ny, 3)
    flatness: np.ndarray   #: (ny, 3)
    n_samples: int
    u_tau: float
    nu: float
    extra: dict = _field(default_factory=dict)

    # -- wall-unit views ---------------------------------------------------
    @property
    def y_plus(self) -> np.ndarray:
        return self.y * self.u_tau / self.nu

    @property
    def mean_plus(self) -> np.ndarray:
        return self.mean / self.u_tau

    @property
    def rms_plus(self) -> np.ndarray:
        return self.rms / self.u_tau

    @property
    def uv_plus(self) -> np.ndarray:
        return self.uv / self.u_tau**2

    @property
    def tke_plus(self) -> np.ndarray:
        """Turbulent kinetic energy k+ = 0.5 (u'^2 + v'^2 + w'^2) / u_tau^2."""
        return 0.5 * (self.rms_plus**2).sum(axis=1)

    def peak_urms(self) -> tuple[float, float]:
        """``(peak u'_rms+, y+ at which it occurs)`` searched in the lower half."""
        half = self.y <= 0.5 * self.y[-1]
        prof = self.rms_plus[half, 0]
        j = int(np.argmax(prof))
        return float(prof[j]), float(self.y_plus[half][j])


def compute_profiles(
    U: np.ndarray,
    grid,
    u_tau: float,
    nu: float,
    mean: np.ndarray | None = None,
    chunk: int = 256,
) -> Profiles:
    """Accumulate one-point statistics over an ensemble.

    Two passes in chunks, so this works on a memmapped array larger than RAM.
    ``mean`` may be supplied to use a reference mean profile (for instance the
    training-split mean) instead of the ensemble's own.
    """
    n = U.shape[0]
    ny = U.shape[1]

    if mean is None:
        acc = np.zeros((ny, 3), dtype=np.float64)
        for s in range(0, n, chunk):
            acc += U[s:s + chunk].sum(axis=(0, 2), dtype=np.float64)
        mean = acc / (n * U.shape[2])

    m2 = np.zeros((ny, 3), dtype=np.float64)
    m3 = np.zeros((ny, 3), dtype=np.float64)
    m4 = np.zeros((ny, 3), dtype=np.float64)
    uv = np.zeros(ny, dtype=np.float64)
    for s in range(0, n, chunk):
        f = U[s:s + chunk].astype(np.float64) - mean[None, :, None, :]
        m2 += (f**2).sum(axis=(0, 2))
        m3 += (f**3).sum(axis=(0, 2))
        m4 += (f**4).sum(axis=(0, 2))
        uv += (f[..., 0] * f[..., 1]).sum(axis=(0, 2))
    count = n * U.shape[2]
    m2 /= count
    m3 /= count
    m4 /= count
    uv /= count

    rms = np.sqrt(m2)
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = np.where(m2 > 0, m3 / np.maximum(m2, 1e-300)**1.5, 0.0)
        flat = np.where(m2 > 0, m4 / np.maximum(m2, 1e-300)**2, 0.0)

    return Profiles(
        y=np.asarray(grid.y), mean=mean, rms=rms, uv=uv,
        skewness=skew, flatness=flat,
        n_samples=n, u_tau=u_tau, nu=nu,
    )


def friction_velocity(mean_u: np.ndarray, y: np.ndarray, nu: float) -> dict:
    """``u_tau`` from the mean streamwise gradient at each wall.

    Uses a one-sided two-point difference, which is what the first interior
    point at y+ = 1.63 supports; the viscous sublayer is linear there to well
    within the statistical error.
    """
    dudy_bot = (mean_u[1] - mean_u[0]) / (y[1] - y[0])
    dudy_top = (mean_u[-2] - mean_u[-1]) / (y[-1] - y[-2])
    ut_bot = float(np.sqrt(nu * abs(dudy_bot)))
    ut_top = float(np.sqrt(nu * abs(dudy_top)))
    return {
        "u_tau_bottom": ut_bot,
        "u_tau_top": ut_top,
        "u_tau": 0.5 * (ut_bot + ut_top),
        "wall_asymmetry": abs(ut_bot - ut_top) / (0.5 * (ut_bot + ut_top)),
    }


def total_stress_balance(prof: Profiles, h: float) -> dict:
    """Check ``dU+/dy+ - <u'v'>+ = 1 - d/h``, the exact momentum balance.

    This is the sharpest cheap test available from a single plane: it couples
    the mean profile and the shear stress, and a model that gets either wrong
    breaks it.  A wall-resolved LES sits a few percent low because the
    subgrid-scale stress is missing from the resolved field.
    """
    y, nu, u_tau = prof.y, prof.nu, prof.u_tau
    d = np.minimum(y, y[-1] - y)

    dudy = np.gradient(prof.mean[:, 0], y)              # SI, 2nd order on non-uniform y
    viscous = nu * dudy / u_tau**2                      # = dU+/dy+
    # Reynolds stress with the sign convention of the lower wall.
    sign = np.where(y <= 0.5 * y[-1], 1.0, -1.0)
    reynolds = -sign * prof.uv_plus

    # Both terms expressed in the lower-wall sense (derivative w.r.t. wall distance).
    total = viscous * sign + reynolds
    target = 1.0 - d / h

    # Normalise the error by the WALL stress (which is 1 in these units), not by
    # the local target: the target vanishes at the centreline, so a local
    # relative error there is divided by ~0 and reports nonsense.
    interior = (d / h > 0.05) & (d / h < 0.95)
    err = np.abs(total - target)[interior]
    return {
        "d_over_h": d / h,
        "viscous": viscous * sign,
        "reynolds": reynolds,
        "total": total,
        "target": target,
        "max_rel_error": float(err.max()),      # in units of the wall stress
        "mean_rel_error": float(err.mean()),
    }


def seam_continuity(U: np.ndarray, grid, y_index: int, chunk: int = 256) -> dict:
    """Check that discarding the duplicate spanwise plane left a clean periodic seam.

    This must be done in physical space.  A correlation reconstructed from the
    spectrum is even and periodic *by construction*, so it can never reveal a
    seam defect -- it would always report continuity.

    Two direct tests: the variance of each spanwise plane, and the correlation
    of each adjacent plane pair including the wrap pair ``(nz-1, 0)``.  If the
    discarded plane's interpolation had bled into its neighbour, that plane's
    variance would be visibly low and the two pairs touching it anomalous.
    """
    f = np.asarray(U[:, y_index, :, 0], dtype=np.float64)
    f = f - f.mean(axis=0, keepdims=True) - f.mean(axis=1, keepdims=True) + f.mean()

    var = (f**2).mean(axis=0)                                   # (nz,)
    nxt = np.roll(f, -1, axis=1)
    cov = (f * nxt).mean(axis=0)
    r_adj = cov / np.sqrt(var * np.roll(var, -1))

    v_rel = var / np.median(var)
    return {
        "plane_variance_rel": v_rel,
        "adjacent_correlation": r_adj,
        "wrap_correlation": float(r_adj[-1]),
        "median_correlation": float(np.median(r_adj)),
        "wrap_zscore": float((r_adj[-1] - np.median(r_adj)) / r_adj.std()),
        "last_plane_variance_rel": float(v_rel[-1]),
        "variance_scatter": float(v_rel.std()),
    }


# --------------------------------------------------------------------------- #
#  Two-point statistics
# --------------------------------------------------------------------------- #
def spanwise_spectra(
    U: np.ndarray,
    grid,
    y_indices,
    mean: np.ndarray | None = None,
    chunk: int = 256,
) -> dict:
    """One-dimensional spanwise energy spectra ``E_aa(k_z)`` at selected heights.

    Normalised so that ``sum_k E_aa(k) = <u_a' u_a'>`` exactly (Parseval), which
    makes the spectra directly comparable with the rms profiles.

    This is the sharpest test of the fluctuation-damping failure: a model that
    regresses to the mean loses the high-wavenumber tail while keeping the
    low-wavenumber content, which is invisible in a bulk TKE number but obvious
    here.
    """
    y_indices = np.atleast_1d(np.asarray(y_indices))
    nz = U.shape[2]
    n = U.shape[0]

    if mean is None:
        acc = np.zeros((U.shape[1], 3), dtype=np.float64)
        for s in range(0, n, chunk):
            acc += U[s:s + chunk].sum(axis=(0, 2), dtype=np.float64)
        mean = acc / (n * nz)

    n_k = nz // 2 + 1
    power = np.zeros((len(y_indices), 3, n_k), dtype=np.float64)
    for s in range(0, n, chunk):
        blk = U[s:s + chunk][:, y_indices].astype(np.float64)
        blk = blk - mean[None, y_indices, None, :]
        F = np.fft.rfft(blk, axis=2) / nz                 # (b, ny_sel, n_k, 3)
        power += (np.abs(F)**2).sum(axis=0).transpose(0, 2, 1)
    power /= n

    # Fold the negative wavenumbers onto the positive ones (Parseval weights).
    weight = np.full(n_k, 2.0)
    weight[0] = 1.0
    if nz % 2 == 0:
        weight[-1] = 1.0
    power *= weight[None, None, :]

    kz = 2.0 * np.pi * np.arange(n_k) / grid.lz          # [1/m]
    return {
        "kz": kz,
        "E": power,                                       # (n_y_sel, 3, n_k)
        "y_indices": y_indices,
        "variance": power.sum(axis=2),                    # (n_y_sel, 3)
    }


def quadrant_analysis(
    U: np.ndarray, grid, y_index: int, u_tau: float,
    mean: np.ndarray | None = None, chunk: int = 256,
) -> dict:
    """Quadrant decomposition of ``(u', v')`` at one height.

    Q2 (ejections: u'<0, v'>0) and Q4 (sweeps: u'>0, v'<0) must dominate the
    momentum transfer.  A model can match every one-point marginal and still
    fail this completely, because it tests the *joint* u-v phase relation --
    which is exactly what carries the Reynolds stress.
    """
    n = U.shape[0]
    if mean is None:
        acc = np.zeros((U.shape[1], 3), dtype=np.float64)
        for s in range(0, n, chunk):
            acc += U[s:s + chunk].sum(axis=(0, 2), dtype=np.float64)
        mean = acc / (n * U.shape[2])

    counts = np.zeros(4)
    stress = np.zeros(4)
    for s in range(0, n, chunk):
        blk = U[s:s + chunk][:, y_index].astype(np.float64) - mean[y_index]
        up, vp = blk[..., 0].ravel(), blk[..., 1].ravel()
        quad = np.where(up > 0, np.where(vp > 0, 0, 3), np.where(vp > 0, 1, 2))
        contrib = up * vp
        for q in range(4):
            m = quad == q
            counts[q] += m.sum()
            stress[q] += contrib[m].sum()

    total = counts.sum()
    # Normalise by the sum of the |contributions|, not by the signed sum.  The
    # signed sum tends to zero for any uncorrelated field (every baseline), so
    # dividing by it produces meaningless large numbers.  With this
    # denominator the metric is always well posed: ~0.5 for uncorrelated noise
    # (all four quadrants equal), ~0.8 for real wall turbulence where
    # ejections and sweeps dominate.
    denom = np.abs(stress).sum()
    return {
        "y_index": int(y_index),
        "fraction": counts / total,                       # Q1..Q4 by population
        "stress_fraction": stress / max(denom, 1e-30),
        "stress_plus": stress / total / u_tau**2,
        "net_stress_plus": float(stress.sum() / total / u_tau**2),
    }


