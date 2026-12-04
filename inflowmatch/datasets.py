"""Splitting, normalisation, windowing and symmetry augmentation.

Three decisions in this module carry most of the statistical risk, so each is
spelled out where it is implemented:

**The split is contiguous with a purge gap, never random.**  Neighbouring
snapshots in time are strongly correlated, so a random split puts, for almost
every validation snapshot, a near-identical field into the training set.  The
validation loss would then look healthy while the model memorised the data.

**The model sees fluctuations, not the total field.**  The velocity is divided
by ``u_tau`` and the mean profile is subtracted, both from the analytic law
(:meth:`Normalizer.from_law`), exactly as at generation time.  The mean is then
exact by construction rather than learned.

**The fluctuations are not whitened by the rms profile.**  That would condition
the target nicely, but also bake the answer into the architecture: whether the
model reproduces the turbulence intensity is the main test, and normalising
by the rms makes it tautologically true.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants as C

__all__ = ["Split", "make_split", "BurstSplit", "make_burst_split",
           "Normalizer", "augment_batch"]


# --------------------------------------------------------------------------- #
#  Train / validation split
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Split:
    """A leakage-safe contiguous split of a time series of snapshots."""

    n_snapshots: int
    train_end: int      #: exclusive
    val_start: int
    purge: int
    per_tau: int = C.DECORRELATION_SNAPSHOTS
    #: snapshots per decorrelation time *of this record*.  It is a property of the
    #: sampling interval, not of the flow: a stream stored every 25 us needs 16,
    #: one stored every decorrelation time (330 us) needs 1.

    @property
    def train_indices(self) -> np.ndarray:
        return np.arange(0, self.train_end)

    @property
    def val_indices(self) -> np.ndarray:
        return np.arange(self.val_start, self.n_snapshots)

    @property
    def n_train_independent(self) -> int:
        return len(self.train_indices) // self.per_tau

    @property
    def n_val_independent(self) -> int:
        return len(self.val_indices) // self.per_tau

    def describe(self) -> str:
        return "\n".join([
            f"  train : [0, {self.train_end})        {len(self.train_indices):5d} snapshots"
            f"  (~{self.n_train_independent} independent)",
            f"  purge : [{self.train_end}, {self.val_start})     "
            f"{self.purge:5d} snapshots discarded",
            f"  val   : [{self.val_start}, {self.n_snapshots})     "
            f"{len(self.val_indices):5d} snapshots"
            f"  (~{self.n_val_independent} independent)",
            f"  NOTE: {self.n_val_independent} independent validation samples means"
            f" ~{100/np.sqrt(max(self.n_val_independent,1)):.0f}% error bars on any",
            "        variance-like quantity.  Select models on generated statistics,",
            "        not on validation loss.",
        ])


def make_split(n_snapshots: int = C.N_SNAPSHOTS,
               train_fraction: float = 0.78,
               purge: int | None = None,
               dt: float | None = None) -> Split:
    """Contiguous split with a purge band of at least one decorrelation time.

    ``dt`` is the sampling interval of *this* record [s].  The purge is a
    physical duration, so it must be converted at the record's own ``dt``; pass
    ``case.meta["dt"]``.  Omitting it falls back to :data:`C.DT`, which
    mis-sizes the gap for any other stream.

    **The gap is one eddy turnover, not one decorrelation time.**  ``tau`` is
    measured on ``u'`` at ``y+ ~ 15``, i.e. on the near-wall streaks, and it is
    the right interval for calling two snapshots independent *samples*.  It is
    the wrong interval for a leakage gap.  What leaks across a contiguous split
    is whatever is still recognisable from one side to the other, and that is
    the large-scale motion, which decorrelates on ``T_eddy = h/u_tau`` -- 25
    times slower than ``tau`` here (measured: R_uu at y+ = 99 is
    still 0.14 at lag 10).  A two-snapshot gap would leave the outer field of
    the first validation snapshot visibly related to the last training one, and
    the memorisation check would then be scoring a val set that is partly train.

    The gap costs 25 of 2302 snapshots, ~1%.
    """
    per_tau = (C.DECORRELATION_SNAPSHOTS if dt is None
               else max(1, int(np.ceil(C.DECORRELATION_TIME / dt))))
    if purge is None:
        step = C.DT if dt is None else dt
        purge = max(2 * per_tau, int(np.ceil(C.T_EDDY / step)))
    train_end = int(round(train_fraction * n_snapshots))
    val_start = train_end + purge
    if val_start >= n_snapshots:
        raise ValueError("purge gap leaves no validation data")
    return Split(n_snapshots=n_snapshots, train_end=train_end,
                 val_start=val_start, purge=purge, per_tau=per_tau)


# --------------------------------------------------------------------------- #
#  Normalisation
# --------------------------------------------------------------------------- #
class Normalizer:
    """Maps between SI velocity fields and the model's working coordinates.

    Forward (data -> model)::

        u_plus  = U / u_tau
        u_fluc  = u_plus - <U>_plus(y)          mean from the TRAIN split only
        x       = u_fluc / g(y)                 near-wall preconditioner

    Inverse (model -> data) applies the steps in reverse and re-attaches the
    two wall rows, which are identically zero.

    The preconditioner ``g``
    ------------------------
    Continuity plus no-slip forces the near-wall behaviour ``u', w' ~ y`` and
    ``v' ~ y^2``, so ``g`` is anisotropic::

        g_u = g_w = (d/c)   / (1 + d/c)
        g_v       = (d/c)^2 / (1 + (d/c)^2)

    with ``d`` the wall distance in viscous units.  ``c`` is chosen so that
    ``g >= 0.5`` at the first interior point (``d+ = 1.63``); a larger ``c``
    would force the network to output a large multiple of the target there,
    which is badly conditioned and shows up as near-wall noise.

    Note what this does and does not encode: it imposes only the asymptotic
    *power law*, which is derivable from continuity, and leaves the *magnitude*
    of the rms entirely to the model.  The turbulence-intensity test stays honest.
    """

    def __init__(self, grid, mean_plus: np.ndarray, u_tau: float = C.U_TAU,
                 c_plus: float = 1.63, mode: str = "fluc",
                 rms_plus: np.ndarray | None = None,
                 mean_source: str = "measured", nu: float = C.NU):
        self.grid = grid
        self.u_tau = float(u_tau)
        # Stored so every wall-unit quantity here derives from THIS case's
        # (u_tau, nu), not from inflowmatch.constants.  ``grid.d_plus`` is pinned to
        # the 20 m/s DELTA_NU; using it for a 10 m/s case would scale the
        # preconditioner's wall distance by 1.84x and nobody would notice --
        # the code would run and the near-wall rows would be wrong.
        self.nu = float(nu)
        self.mode = mode
        self.c_plus = float(c_plus)
        self.mean_source = mean_source

        self.interior = slice(1, grid.ny - 1)
        self.mean_plus = np.asarray(mean_plus, dtype=np.float32)     # (ny, 3)

        d_plus = (np.asarray(grid.d_wall, dtype=np.float64) * self.u_tau
                  / self.nu)[self.interior]
        r = d_plus / self.c_plus
        g = np.empty((len(d_plus), 3), dtype=np.float64)
        g[:, 0] = r / (1.0 + r)
        g[:, 1] = r**2 / (1.0 + r**2)
        g[:, 2] = r / (1.0 + r)

        if mode == "whiten":
            if rms_plus is None:
                raise ValueError("whiten mode needs rms_plus")
            g = np.asarray(rms_plus, dtype=np.float64)[self.interior]
            g = np.maximum(g, 1e-3)
        elif mode != "fluc":
            raise ValueError(f"unknown mode {mode!r}")

        self.g = g.astype(np.float32)                                # (ny_int, 3)

    @property
    def ny_interior(self) -> int:
        return self.grid.ny - 2

    def forward(self, U: np.ndarray) -> np.ndarray:
        """SI ``(..., ny, nz, 3)`` -> model coordinates ``(..., ny_int, nz, 3)``."""
        x = np.asarray(U, dtype=np.float32) / np.float32(self.u_tau)
        x = x - self.mean_plus[..., :, None, :]
        x = x[..., self.interior, :, :]
        return x / self.g[:, None, :]

    def inverse(self, x: np.ndarray) -> np.ndarray:
        """Model coordinates -> SI ``(..., ny, nz, 3)``, wall rows re-attached."""
        x = np.asarray(x, dtype=np.float32) * self.g[:, None, :]
        shape = list(x.shape)
        shape[-3] = self.grid.ny
        out = np.zeros(shape, dtype=np.float32)
        out[..., self.interior, :, :] = x
        out = out + self.mean_plus[..., :, None, :]
        # No-slip is exact: the mean profile itself vanishes at the walls.
        out[..., 0, :, :] = 0.0
        out[..., -1, :, :] = 0.0
        return out * np.float32(self.u_tau)

    @classmethod
    def from_case(cls, case, split: Split, **kwargs) -> "Normalizer":
        """Fit the mean profile on the training split only."""
        train = case.U[split.train_indices]
        mean_plus = train.mean(axis=(0, 2), dtype=np.float64) / C.U_TAU
        rms_plus = None
        if kwargs.get("mode") == "whiten":
            f = train.astype(np.float64) / C.U_TAU - mean_plus[None, :, None, :]
            rms_plus = np.sqrt((f**2).mean(axis=(0, 2)))
        return cls(case.grid, mean_plus=mean_plus, rms_plus=rms_plus, **kwargs)

    @classmethod
    def from_law(cls, grid, law, u_bulk: float, nu: float = C.NU,
                 **kwargs) -> "Normalizer":
        """Build the normalisation from an analytic profile law, not from data.

        This is the path the tool ships with, and it is used **at training time
        too**.  ``u_tau`` is not measured and not taken from a friction
        correlation: it is the value at which ``law`` integrates to ``u_bulk``,
        so the profile and the velocity scale cannot contradict each other
        (:meth:`inflowmatch.correlations.MeanProfileLaw.u_tau_from_bulk`).

        Everything the network then sees is derivable from ``h``, ``nu`` and
        ``u_bulk`` alone -- the three numbers someone setting up an LES has
        before they have any data.  Fitting the normalisation to a measured
        profile and then generating with an analytic one would shift the input
        distribution at inference by exactly the error of the law, which the
        network has no way to know about; training on the analytic profile
        instead makes that error a residual it is fit to correct.

        The measured ``u_tau`` is only a yardstick for evaluation, never an
        input.
        """
        u_tau = law.u_tau_from_bulk(grid, u_bulk, nu)
        mean_plus = law.profile(grid, u_tau, nu)
        kwargs.setdefault("nu", nu)
        return cls(grid, mean_plus=mean_plus, u_tau=u_tau,
                   mean_source=f"analytic ({law.provenance})", **kwargs)

    def d_plus(self) -> np.ndarray:
        """(ny,) wall distance in the viscous units of *this* normalisation.

        ``grid.d_plus`` uses the measured ``u_tau`` from :mod:`inflowmatch.constants`.
        Conditioning features must use this instead, or an analytic set-up would
        smuggle a measurement back in.
        """
        return self.grid.d_wall * self.u_tau / self.nu

    def state_dict(self) -> dict:
        return {"mean_plus": self.mean_plus, "g": self.g,
                "u_tau": self.u_tau, "mode": self.mode, "c_plus": self.c_plus,
                "mean_source": self.mean_source}


def augment_batch(x, rng=None, roll: bool = True, flip_z: bool = True,
                  flip_y: bool = True):
    """Apply the exact symmetry group of the plane channel.

    * spanwise roll (the span is periodic and homogeneous)          -- order nz
    * spanwise reflection ``z -> -z`` with ``w -> -w``               -- order 2
    * wall-normal reflection ``y -> 2h-y`` with ``v -> -v``          -- order 2

    These are exact symmetries of the target *distribution*, so augmenting with
    them is a correct statement about the density, not fabricated data.

    Honest accounting of what they buy: they prevent the model from keying on
    absolute ``z`` or on which wall it is near, and they force equivariance,
    which is a real capacity saving when data is scarce.  They create **zero**
    new independent large-scale realisations -- the count of independent
    outer-layer states stays at ~100.  A large augmented dataset size in a log
    line should not be mistaken for statistical power.

    **Time reversal is deliberately not in this group.**  It is a symmetry of
    the Navier-Stokes equations only without viscosity; real turbulence has a
    direction (energy cascades down the scales and dissipates), and it shows up
    in exactly the statistics the time model is judged on -- a time-reversed
    burst has the wrong sign of the velocity-gradient skewness.  Augmenting
    with it would be fabricating data, not restating the density.

    Works on ``(B, ny, nz, 3)`` planes and ``(B, T, ny, nz, 3)`` space-time
    blocks alike: every axis is addressed from the right, so the leading
    dimensions are free.  Torch tensors stay on the GPU; numpy also works.
    """
    is_torch = hasattr(x, "device")
    if is_torch:
        import torch

        b, nz = x.shape[0], x.shape[-2]
        dev = x.device
        if roll:
            # One shared shift per batch keeps this a single cheap op; the
            # window sampler already decorrelates offsets across steps.
            shift = int(torch.randint(0, nz, (1,), device=dev).item())
            x = torch.roll(x, shift, dims=-2)
        if flip_z:
            m = torch.rand(b, device=dev) < 0.5
            if m.any():
                y = x.clone()
                y[m] = torch.flip(x[m], dims=[x.ndim - 2])
                y[m, ..., 2] = -y[m, ..., 2]
                x = y
        if flip_y:
            m = torch.rand(b, device=dev) < 0.5
            if m.any():
                y = x.clone()
                y[m] = torch.flip(x[m], dims=[x.ndim - 3])
                y[m, ..., 1] = -y[m, ..., 1]
                x = y
        return x

    rng = rng or np.random.default_rng()
    x = np.asarray(x)
    if roll:
        x = np.roll(x, int(rng.integers(0, x.shape[-2])), axis=-2)
    if flip_z and rng.random() < 0.5:
        x = x[..., ::-1, :].copy()
        x[..., 2] *= -1.0
    if flip_y and rng.random() < 0.5:
        x = x[..., ::-1, :, :].copy()
        x[..., 1] *= -1.0
    return x


# --------------------------------------------------------------------------- #
#  The burst stream (training data of the autoregressive model)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BurstSplit:
    """Train/val split of the burst stream, **over bursts, never over frames**.

    Splitting on frames would be the same leak the plane model avoids, only
    worse: two frames 22 us apart correlate at 0.98, so a frame-level split
    puts near-copies of the training data in the validation set and the model
    can score perfectly by memorising 80 short movies.

    The independent unit is the burst, and there are only 80 of them.  That is
    the number every error bar on this model derives from -- sqrt(2/64) = 18%
    on a training-set variance, sqrt(2/15) = 37% on a validation one.  Those
    are wide, and no amount of window sampling narrows them: sliding a window
    along a burst yields correlated views of one frozen large-scale state, not
    new realisations of it.
    """

    n_bursts: int
    train_end: int      #: exclusive
    val_start: int
    purge: int

    @property
    def train_bursts(self) -> np.ndarray:
        return np.arange(0, self.train_end)

    @property
    def val_bursts(self) -> np.ndarray:
        return np.arange(self.val_start, self.n_bursts)

    def describe(self) -> str:
        nt, nv = len(self.train_bursts), len(self.val_bursts)
        return "\n".join([
            f"  train : bursts [0, {self.train_end})      {nt:3d} bursts",
            f"  purge : {self.purge} burst(s) discarded",
            f"  val   : bursts [{self.val_start}, {self.n_bursts})    {nv:3d} bursts",
            f"  NOTE: {nv} independent validation realisations means "
            f"~{100*(2/max(nv,1))**0.5:.0f}% error bars on a variance.",
        ])


def make_burst_split(n_bursts: int, train_fraction: float = 0.8,
                     purge: int = 1) -> BurstSplit:
    """Contiguous split over bursts with a one-burst purge.

    Contiguous rather than random for the usual reason, but the argument is
    weaker here and worth being precise about: consecutive bursts are 9.59 ms
    apart, which is 1.15 eddy turnovers, so they are *nearly* independent
    already.  The purge costs one burst out of 80 and removes the residual.
    """
    train_end = int(round(train_fraction * n_bursts))
    val_start = train_end + purge
    if val_start >= n_bursts:
        raise ValueError("purge leaves no validation bursts")
    return BurstSplit(n_bursts=n_bursts, train_end=train_end,
                      val_start=val_start, purge=purge)


