"""The inlet-patch geometry, and the mapping between OpenFOAM and tensor order.

Two facts about this patch drive everything in this module:

1. The 19481 points form an **exact tensor product** of 161 wall-normal (y)
   levels and 121 spanwise (z) levels, but they are stored in OpenFOAM's native
   unstructured vertex order.  ``np.lexsort((z, y))`` recovers the tensor
   ordering; the inverse permutation is kept so we can write results back out
   in the order OpenFOAM expects.

2. The last spanwise plane duplicates the first (they are the same physical
   plane of a cyclic patch).  Keeping both would double-count one plane in every
   average and -- more seriously -- would make an FFT over 121 samples of a
   120-periodic signal simply wrong.  The canonical *analysis* view therefore
   folds the two copies together by averaging, leaving ``nz_full-1`` planes
   spanning exactly ``Lz``.  See :meth:`Grid.to_tensor` for why averaging rather
   than discarding.

Conventions used throughout the project
---------------------------------------
* Array layout is ``(..., ny, nz, 3)`` with components ordered ``(u, v, w)``
  along ``(x, y, z)`` = (streamwise, wall-normal, spanwise).
* ``y`` runs 0 -> 2h across the full channel; ``d = min(y, 2h - y)`` is the
  distance to the nearest wall.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as C
from .io_openfoam import read_vector_field

__all__ = ["Grid"]


def _axis_levels(v: np.ndarray, tol: float) -> np.ndarray:
    """Distinct coordinate levels, merging values that differ only by round-off.

    ``np.unique`` is not usable here: the sampled ``points`` file has
    y-coordinates that vary by ~1e-18 *within* one tensor row, so ``np.unique``
    reports thousands of levels instead of 243.  Worse, ``np.lexsort`` on the
    raw values interleaves adjacent rows, which still passes a no-slip check
    while every spanwise derivative and FFT is computed on scrambled data.
    Merge by physical tolerance instead.
    """
    s = np.sort(v)
    cut = np.nonzero(np.diff(s) > tol)[0]
    starts = np.concatenate(([0], cut + 1))
    stops = np.concatenate((cut + 1, [s.size]))
    return np.array([s[a:b].mean() for a, b in zip(starts, stops)])


def _snap(v: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Map each coordinate onto its level, so the subsequent lexsort is exact."""
    if levels.size == 1:
        return np.full(v.shape, levels[0])
    edges = 0.5 * (levels[1:] + levels[:-1])
    return levels[np.searchsorted(edges, v)]


@dataclass(frozen=True)
class Grid:
    """Tensor-product description of the inlet patch."""

    y: np.ndarray        #: (ny,) wall-normal node coordinates [m], 0 .. 2h
    z: np.ndarray        #: (nz,) spanwise node coordinates [m], 0 .. Lz (exclusive)
    perm: np.ndarray     #: (npts,) OpenFOAM order -> tensor order
    inv_perm: np.ndarray  #: (npts,) tensor order -> OpenFOAM order
    nz_full: int         #: spanwise planes in the file, including the seam duplicate

    # ------------------------------------------------------------------ sizes
    @property
    def ny(self) -> int:
        return len(self.y)

    @property
    def nz(self) -> int:
        return len(self.z)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nz

    # ------------------------------------------------------- derived geometry
    @property
    def dz(self) -> float:
        """Spanwise spacing [m] (uniform)."""
        return float(self.z[1] - self.z[0])

    @property
    def lz(self) -> float:
        """Spanwise period [m].  ``nz * dz``, *not* ``z[-1] - z[0]``."""
        return self.nz * self.dz

    @property
    def d_wall(self) -> np.ndarray:
        """(ny,) distance to the nearest wall [m].

        Measured against the grid's own extent rather than :data:`C.LY`, and
        clipped at zero: ``y[-1]`` can overshoot the nominal height by round-off,
        and a negative wall distance would give the analytic mean profile a
        non-zero velocity on a wall row, breaking exact no-slip.
        """
        return np.maximum(np.minimum(self.y - self.y[0], self.y[-1] - self.y), 0.0)

    @property
    def y_plus(self) -> np.ndarray:
        """(ny,) wall-normal coordinate in viscous units, measured from y=0."""
        return self.y / C.DELTA_NU

    @property
    def d_plus(self) -> np.ndarray:
        """(ny,) distance to the nearest wall in viscous units."""
        return self.d_wall / C.DELTA_NU

    @property
    def z_plus(self) -> np.ndarray:
        return self.z / C.DELTA_NU

    @property
    def eta(self) -> np.ndarray:
        """(ny,) wall distance normalised by the half height: 0 at walls, 1 at centre.

        THIS grid's half height, ``y[-1]/2``, not ``C.H``: at any other channel
        height a constant would give a wrong eta, a wrong wake term in the
        mean-profile law and a wrong u_tau solved from it.
        """
        return self.d_wall / (float(self.y[-1]) / 2.0)

    # ------------------------------------------------------------- integration
    def dy_weights(self) -> np.ndarray:
        """(ny,) trapezoidal weights for integrating over the channel height."""
        w = np.zeros(self.ny)
        w[1:] += 0.5 * np.diff(self.y)
        w[:-1] += 0.5 * np.diff(self.y)
        return w

    def bulk_average(self, field_y: np.ndarray) -> float:
        """Height average of a wall-normal profile, ``(1/2h) int f dy``.

        Normalised by **this grid's** height, not by :data:`C.LY`: a constant
        belonging to one case must never leak into code that has to work at any
        condition (at h = 0.67 h_ref it would report 13.3 m/s for a 20 m/s flow).
        """
        w = self.dy_weights()
        return float(np.dot(w, field_y) / w.sum())

    # ------------------------------------------------------- index conversion
    def to_tensor(self, flat: np.ndarray) -> np.ndarray:
        """``(npts, 3)`` in OpenFOAM order -> ``(ny, nz, 3)`` on the analysis grid.

        The seam plane is folded away, so the result has ``nz`` (not
        ``nz_full``) spanwise planes.

        **The two seam copies are averaged, not discarded.**  Planes ``0`` and
        ``nz_full-1`` are the same physical location sampled twice: they sit on
        the cyclic patch boundary, and the sampler interpolates each from a
        one-sided stencil, so each carries its own interpolation error.  Simply
        keeping one of them leaves that error in the field, and because the
        error is uncorrelated with the neighbouring plane it shows up as a kink
        exactly at the seam.  Measured on the U_b = 20 m/s training data at
        y+ = 14, over 2302 snapshots:

            keep plane 0      wrap-pair correlation 0.783 vs 0.835 median  (-5.9 sigma)
            keep plane 181    0.780 vs 0.835                              (-5.8 sigma)
            average the two   0.832 vs 0.835                              (-0.2 sigma)

        The averaged field is clean at every wall distance tested (y+ = 6, 14,
        90).  This is not cosmetic: a discontinuity at the seam radiates energy
        across the whole spanwise spectrum, and averaging halves the spurious
        content at the Nyquist wavenumber (E(k_Nyq) 0.138 -> 0.064).  That is
        precisely the band in which an over-smoothing generator is diagnosed, so
        leaving it in would have put a data artefact into the model's yardstick.

        Averaging is also the statistically correct combination: two unbiased
        estimates of one quantity, so the mean has half the error variance.
        """
        out = flat[self.perm].reshape(self.ny, self.nz_full, -1)
        folded = out[:, : self.nz].copy()
        folded[:, 0] = 0.5 * (out[:, 0] + out[:, self.nz_full - 1])
        return folded

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_points_file(cls, path: str | Path) -> "Grid":
        """Build the grid from an OpenFOAM ``points`` file, verifying its structure."""
        pts = read_vector_field(path, dtype=np.float64)
        return cls.from_points(pts)

    @classmethod
    def from_points(cls, pts: np.ndarray) -> "Grid":
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

        if not np.allclose(x, x[0]):
            raise ValueError("inlet patch is not planar in x")

        # A tolerance far above coordinate round-off (~1e-18 m) and far below the
        # smallest real spacing (~3e-5 m), so it cannot merge two genuine levels.
        tol = 1e-9 * max(np.ptp(y), np.ptp(z))
        y_levels = _axis_levels(y, tol)
        z_levels = _axis_levels(z, tol)
        ny, nz_full = len(y_levels), len(z_levels)
        if ny * nz_full != len(pts):
            raise ValueError(
                f"points are not a tensor product: {ny} x {nz_full} != {len(pts)}"
            )

        perm = np.lexsort((_snap(z, z_levels), _snap(y, y_levels)))  # y slow, z fast

        # Verify the layout against the *unsnapped* coordinates, so this stays a
        # real check on the data rather than a check on the snapping above.
        y_grid = y[perm].reshape(ny, nz_full)
        z_grid = z[perm].reshape(ny, nz_full)
        if np.ptp(y_grid, axis=1).max() > tol:
            raise ValueError("y is not constant along a tensor row after lexsort")
        if np.ptp(z_grid, axis=0).max() > tol:
            raise ValueError("z is not constant along a tensor column after lexsort")

        inv_perm = np.argsort(perm)

        # Drop the duplicate seam plane: z[-1] coincides with z[0] + Lz.
        dz = np.diff(z_levels)
        if not np.allclose(dz, dz[0], rtol=1e-9):
            raise ValueError("spanwise spacing is not uniform")
        z_keep = z_levels[: nz_full - 1]

        return cls(
            y=y_levels.copy(),
            z=z_keep.copy(),
            perm=perm,
            inv_perm=inv_perm,
            nz_full=nz_full,
        )

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            y=self.y, z=self.z, perm=self.perm,
            inv_perm=self.inv_perm, nz_full=self.nz_full,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Grid":
        d = np.load(path)
        return cls(
            y=d["y"], z=d["z"], perm=d["perm"],
            inv_perm=d["inv_perm"], nz_full=int(d["nz_full"]),
        )

    def describe(self) -> str:
        dyp = np.diff(self.y) / C.DELTA_NU
        return "\n".join([
            f"  grid       : {self.ny} (y) x {self.nz} (z)"
            f"   [+1 seam plane dropped, file has {self.nz_full}]",
            f"  y          : 0 .. {self.y[-1]*1e3:.3f} mm      "
            f"y+ first node = {self.y_plus[1]:.2f}",
            f"  dy+        : {dyp.min():.2f} (wall) .. {dyp.max():.2f} (centre)"
            f"   growth ratio max = {np.max(dyp[1:]/dyp[:-1]):.4f}",
            f"  dz+        : {self.dz/C.DELTA_NU:.2f} (uniform)   "
            f"Lz+ = {self.lz/C.DELTA_NU:.0f}",
            f"  channel    : 2h+ = {C.LY/C.DELTA_NU:.0f}",
        ])


# --------------------------------------------------------------------------- #
def channel_grid(h: float, lz: float, nu: float, u_bulk: float) -> "Grid":
    """The grid of the generator, and of the training LES, built from (h, Lz, nu, U_b).

    Reproduces the meshes of the training LES exactly, so a
    generator can be run at a condition for which no mesh or data exist:

    * the mesh is sized with Pope's friction estimate,
      u_tau = 0.09 * nu/h * Re^0.88 with Re = 2h U_b / nu -- deliberately the
      SAME (slightly inaccurate) estimate the training meshes used, because what
      matters is reproducing the training meshes, not u_tau; the network's own
      u_tau comes from the calibrated profile law;
    * first cell 2 delta_nu, centre cell 10 delta_nu, geometric grading over N
      cells per half, N chosen so the cells fill h (``grading.py``);
    * spanwise spacing = the centre cell, round(Lz/dz) cells, periodic.

    ``y`` holds the 2N+1 vertex heights, ``z`` the spanwise vertices without the
    seam duplicate.  The permutation is the identity: this grid has no OpenFOAM
    point ordering of its own.
    """
    import math
    H = 2.0 * h
    re = H * u_bulk / nu
    u_tau_pope = 0.09 * 2.0 * nu / H * re ** 0.88
    dnu = nu / u_tau_pope
    a, b = 2.0 * dnu, 10.0 * dnu

    def total(n):
        s = math.log(b / a) / (n - 1)
        return a * math.expm1(n * s) / math.expm1(s)

    lo, hi = 2, 2
    while total(hi) < h:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if total(mid) < h else (lo, mid)
    n = min((max(2, lo - 1), lo), key=lambda m: abs(total(m) - h))

    r = (b / a) ** (1.0 / (n - 1))                      # blockMesh expansion
    cells = r ** np.arange(n); cells *= h / cells.sum()
    half = np.concatenate([[0.0], np.cumsum(cells)])
    y = np.concatenate([half, 2.0 * h - half[-2::-1]])
    nz = int(round(lz / b))
    z = np.arange(nz) * (lz / nz)
    ident = np.arange(len(y) * (nz + 1))
    return Grid(y=y, z=z, perm=ident, inv_perm=ident, nz_full=nz + 1)
