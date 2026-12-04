"""Analytic mean profile and friction velocity, from ``h``, ``nu`` and ``U_bulk``.

Why this module exists
----------------------
The models are conditioned on the mean velocity profile and normalised by
``u_tau``.  Measured from data, both would be fine for a demonstration and
fatal for a tool: someone who wants an inlet at a condition they have no data
for cannot supply either.  If they could, they would not need the generator.

So the conditioning has to be constructible from the three numbers a user of an
LES actually has -- channel half height ``h``, viscosity ``nu``, and the bulk
velocity ``U_bulk`` they want at the inlet.  This module does that.

The important design decision is that the analytic profile is used **at training
time as well**.  Training on the measured profile and generating with an
analytic one would hand the network, at inference, an input distribution it has
never seen, shifted by exactly the error of the correlation.  Training on the
analytic profile instead means the network is fit against real data while being
fed the same approximate inputs it will get in production: it learns the
*residual* between the correlation and reality and can interpolate that residual
across conditions.  The measured ``u_tau`` keeps a job -- it is the yardstick
the result is scored against -- but it stops being an input.

How ``u_tau`` is obtained
-------------------------
Not from a separate friction correlation.  Given a law of the wall, ``u_tau`` is
already determined: it is the value for which the profile integrates to the
requested bulk velocity.  :meth:`MeanProfileLaw.u_tau_from_bulk` solves that
one-dimensional root problem.  This is strictly better than pairing a profile
law with an independent friction correlation, because the two cannot then
disagree.  :func:`dean_u_tau` is provided only as an independent cross-check.

Calibration, and how far the uncalibrated laws are off
------------------------------------------------------
Measured on the reference training case (``Re_tau = 584``, ``U_bulk = 20 m/s``,
measured ``u_tau = 1.0469``):

====================================================  ==========  =========
construction                                           u_tau       error
====================================================  ==========  =========
Dean's correlation (:func:`dean_u_tau`)                1.0929       +4.4%
Spalding bulk-matched, no wake, ``kappa=.41 B=5.2``    1.0969       +4.8%
Spalding + Coles wake, textbook constants, ``Pi=.2``   1.0718       +2.4%
Spalding + Coles wake, calibrated (:data:`CALIBRATED_LAW`)  1.0467   -0.02%
Modified log-wake, calibrated (:data:`MODIFIED_LAW`)   1.0467       -0.02%
====================================================  ==========  =========

A 6% error in ``u_tau`` is a 6% error in every wall unit in the problem, so the
uncalibrated laws are not good enough to condition on.  Calibrated on one
LES, the same functional form is accurate to 0.02% there, and within 0.5% on
u_tau at the four other training conditions (out of sample).

The calibrated constants (:data:`CALIBRATED_LAW`) are **not** universal.  They
are effective parameters for this family of low-Re wall-resolved channel LES,
where the log layer is barely a decade wide and ``kappa`` and ``B`` trade off
strongly against each other.  Refit them before relying on them for another
flow family.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = [
    "MeanProfileLaw", "TEXTBOOK_LAW", "CALIBRATED_LAW", "MODIFIED_LAW",
    "MEAN_LAWS", "mean_law_for_checkpoint",
    "RmsProfileLaw", "CALIBRATED_RMS_LAW", "RmsProfileLawRe", "RMS_LAW_RE",
    "spalding_y_plus", "spalding_u_plus", "dean_u_tau",
]


# --------------------------------------------------------------------------- #
#  Spalding's law
# --------------------------------------------------------------------------- #
def spalding_y_plus(u_plus, kappa: float = 0.41, B: float = 5.2):
    """Spalding's law in its natural (explicit) direction, ``y+(u+)``.

    A single expression covering viscous sublayer, buffer layer and log layer
    with no piecewise blending -- which is why it is the right choice here: a
    blended profile has a kink, and the kink would appear in the conditioning
    channel the network sees.
    """
    u = np.asarray(u_plus, dtype=np.float64)
    ku = kappa * u
    return u + np.exp(-kappa * B) * (
        np.expm1(ku) - ku - ku**2 / 2.0 - ku**3 / 6.0
    )


def spalding_u_plus(y_plus, kappa: float = 0.41, B: float = 5.2,
                    tol: float = 1e-12, max_iter: int = 100):
    """Invert Spalding's law: ``u+(y+)``.

    ``y+(u+)`` is smooth and strictly increasing, so a damped Newton iteration
    from the viscous-sublayer guess converges in a handful of steps.  Done with
    plain numpy so the runtime path carries no dependency beyond it.
    """
    y = np.asarray(y_plus, dtype=np.float64)
    u = np.where(y < 1.0, y, (1.0 / kappa) * np.log(np.maximum(y, 1.0)) + B)
    u = np.maximum(u, 0.0)
    for _ in range(max_iter):
        ku = kappa * u
        e = np.exp(-kappa * B)
        f = u + e * (np.expm1(ku) - ku - ku**2 / 2.0 - ku**3 / 6.0) - y
        df = 1.0 + e * kappa * (np.expm1(ku) - ku - ku**2 / 2.0)
        step = f / np.maximum(df, 1e-12)
        # cap the step: far out in the log layer the derivative is large and an
        # undamped Newton step can jump to negative u+.
        step = np.clip(step, -0.5 * (u + 1.0), 0.5 * (u + 1.0))
        u = np.maximum(u - step, 0.0)
        if np.all(np.abs(step) < tol * (1.0 + u)):
            break
    return u


def dean_u_tau(u_bulk: float, h: float, nu: float,
               a: float = 0.073, b: float = 0.25) -> float:
    """Dean (1978) friction correlation, ``c_f = a Re_b^-b``, ``Re_b = U_b 2h/nu``.

    Kept only as an independent cross-check on
    :meth:`MeanProfileLaw.u_tau_from_bulk`; it is not used to build any
    conditioning input.  ``h`` is the channel HALF height.
    """
    re_b = u_bulk * 2.0 * h / nu
    c_f = a * re_b ** (-b)
    return float(u_bulk * np.sqrt(c_f / 2.0))


# --------------------------------------------------------------------------- #
#  The profile law
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MeanProfileLaw:
    """Spalding's law plus a Coles wake, as a function of wall distance.

    ``u+(d+, eta) = spalding(d+; kappa, B) + (2 Pi / kappa) sin^2(pi eta / 2)``
    ``               [ - eta^3 / (3 kappa) ]``


    with ``d+`` the distance to the *nearest* wall in viscous units and
    ``eta = d/h`` the same distance in outer units (0 at a wall, 1 at the
    centreline).  Using nearest-wall distance makes the profile symmetric about
    the centreline by construction, and zero at both walls -- so no-slip is
    exact in the analytic profile just as it is in the measured one.

    ``centre_term`` adds the bracketed term of the modified log-wake law (Guo &
    Julien).  Without it the log term still has slope ``1/(kappa h)`` at the
    centreline, so the symmetric profile has a cusp there that no choice of
    ``(kappa, B, Pi)`` can remove: every fit overshoots ``U_c`` by 0.2-0.4 m/s
    at all five training conditions.  The cubic cancels that slope exactly at
    ``eta = 1`` and adds no parameter.
    """

    kappa: float = 0.41
    B: float = 5.2
    pi_wake: float = 0.2
    provenance: str = "textbook"
    centre_term: bool = False

    # ------------------------------------------------------------- profile
    def u_plus(self, d_plus, eta) -> np.ndarray:
        """Mean streamwise velocity in wall units."""
        d_plus = np.asarray(d_plus, dtype=np.float64)
        eta = np.asarray(eta, dtype=np.float64)
        wake = (2.0 * self.pi_wake / self.kappa) * np.sin(0.5 * np.pi * eta) ** 2
        if self.centre_term:
            wake = wake - eta ** 3 / (3.0 * self.kappa)
        return spalding_u_plus(d_plus, self.kappa, self.B) + wake

    def profile(self, grid, u_tau: float, nu: float) -> np.ndarray:
        """``(ny, 3)`` mean profile in wall units, ``v`` and ``w`` identically zero.

        Same shape and meaning as the measured ``Normalizer.mean_plus``, so the
        two are drop-in replacements for each other.
        """
        d_plus = grid.d_wall * u_tau / nu
        out = np.zeros((grid.ny, 3), dtype=np.float64)
        out[:, 0] = self.u_plus(d_plus, grid.eta)
        return out.astype(np.float32)

    # ------------------------------------------------------- inverse problem
    def bulk(self, grid, u_tau: float, nu: float) -> float:
        """Bulk velocity [m/s] implied by this law at a given ``u_tau``."""
        w = grid.dy_weights()
        u_plus = self.u_plus(grid.d_wall * u_tau / nu, grid.eta)
        return float((w * u_plus).sum() / w.sum() * u_tau)

    def u_tau_from_bulk(self, grid, u_bulk: float, nu: float,
                        tol: float = 1e-12) -> float:
        """Solve ``bulk(u_tau) = u_bulk`` for ``u_tau``.

        This is the whole point of the module: the user supplies the bulk
        velocity they want, and the friction velocity -- and therefore every
        wall unit downstream of it -- follows from the profile law rather than
        from a separate correlation that could contradict it.

        ``bulk`` is strictly increasing in ``u_tau``, so plain bisection is
        used: it cannot fail, and this is called once per case.
        """
        lo, hi = 1e-6, max(u_bulk, 1.0)
        while self.bulk(grid, hi, nu) < u_bulk:
            hi *= 2.0
            if hi > 1e6:
                raise RuntimeError("u_tau bracket failed; check nu and grid")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.bulk(grid, mid, nu) < u_bulk:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol * hi:
                break
        return 0.5 * (lo + hi)

    # ------------------------------------------------------------ calibration
    @classmethod
    def calibrate(cls, grid, mean_plus_measured: np.ndarray, u_tau: float,
                  nu: float, fit_wake: bool = True,
                  provenance: str = "calibrated",
                  centre_term: bool = False) -> "MeanProfileLaw":
        """Least-squares fit of ``(kappa, B, Pi)`` to a measured mean profile.

        ``mean_plus_measured`` is ``(ny,)`` or ``(ny, 3)`` in wall units.  This
        is an offline step run once per case family, so it is the only place
        scipy is used; the runtime path stays pure numpy.

        Fit the constants you have data for and then *use the fitted law
        everywhere*, including at conditions you have no data for.  The residual
        the network learns is then the residual of this law, consistently.
        """
        from scipy.optimize import least_squares    # offline only

        target = np.asarray(mean_plus_measured, dtype=np.float64)
        if target.ndim == 2:
            target = target[:, 0]
        d_plus = grid.d_wall * u_tau / nu
        eta = grid.eta

        def residual(q):
            law = cls(kappa=q[0], B=q[1],
                      pi_wake=q[2] if fit_wake else 0.0, centre_term=centre_term)
            return law.u_plus(d_plus, eta) - target

        q0 = [0.41, 5.2, 0.2]
        lo = [0.30, 3.0, -0.5 if fit_wake else 0.0]
        hi = [0.50, 8.0, 1.5 if fit_wake else 1e-9]
        sol = least_squares(residual, q0, bounds=(lo, hi))
        return cls(kappa=float(sol.x[0]), B=float(sol.x[1]),
                   pi_wake=float(sol.x[2]) if fit_wake else 0.0,
                   provenance=provenance, centre_term=centre_term)

    def with_provenance(self, tag: str) -> "MeanProfileLaw":
        return replace(self, provenance=tag)

    def summary(self) -> str:
        return (f"  kappa = {self.kappa:.4f}, B = {self.B:.3f}, "
                f"Pi = {self.pi_wake:.4f}{', centre term' if self.centre_term else ''}"
                f"   [{self.provenance}]")


#: Canonical constants.  Off by ~6% on this case -- see the module docstring.
TEXTBOOK_LAW = MeanProfileLaw(kappa=0.41, B=5.2, pi_wake=0.2,
                              provenance="textbook")

#: Fitted to the mean profile of the U_b = 20 m/s LES (Re_tau 584).  Recovers
#: u_tau to -0.02% and the profile to 1.4% of U_c in the worst place.
#: Constants fitted at Re_tau 512 on a similar LES gave -0.94% on u_tau here:
#: the law transfers, far better than the textbook constants, but the
#: effective constants drift with Re_tau.
CALIBRATED_LAW = MeanProfileLaw(kappa=0.4551, B=7.0449, pi_wake=0.2535,
                                provenance="fitted on Re_tau=584 LES")

#: The modified log-wake law (``centre_term``), fitted on the same profile; the
#: law of the released models.  Over the five training conditions the
#: centreline error drops from +0.23..+0.40 m/s (:data:`CALIBRATED_LAW`) to
#: -0.10..+0.13 m/s, the outer mean shear (d > 0.3h) from 1.02-1.18 to
#: 0.98-1.12 of the LES, with u_tau within 0.5% everywhere.  The four conditions
#: other than U_b = 20 m/s are out of sample.
MODIFIED_LAW = MeanProfileLaw(kappa=0.4735, B=7.3609, pi_wake=0.4186, centre_term=True,
                              provenance="modified log-wake fitted on Re_tau=584 LES")

#: Named laws a checkpoint can record as ``ck["mean_law"]``.
MEAN_LAWS = {"calibrated": CALIBRATED_LAW, "modified": MODIFIED_LAW}


def mean_law_for_checkpoint(ck: dict) -> MeanProfileLaw:
    """The mean law a checkpoint was trained with.

    A checkpoint that records no law was trained on :data:`CALIBRATED_LAW`.  Using any
    other law at inference would shift the network's inputs by the difference
    of the two laws (see the module docstring).
    """
    return MEAN_LAWS[ck.get("mean_law", "calibrated")]


# --------------------------------------------------------------------------- #
#  An approximate rms envelope
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RmsProfileLaw:
    """A deliberately crude analytic envelope for the rms profiles.

    Why this is allowed to be crude
    -------------------------------
    No analytic form for the rms profiles is anywhere near as good as
    Spalding's law is for the mean, and it does not need to be.  A network fed
    an rms envelope **19% wrong in the mean, 34% at worst, with the inner peak
    displaced from y+ 14 to y+ 21** performed identically to one given the
    exact measured profile (E(k) ratio 0.945 vs 0.951 at lambda_z+ 26-40; both
    amplitudes within noise).  The network does not use the envelope as
    information about the answer (it puts the peak back in the right place
    regardless); it uses it to avoid spending capacity on the amplitude scale.
    For that, roughly right is enough.

    So the design target here is "within ~20% everywhere", not "as good as
    Spalding".  That is achievable with three parameters per component.

    The functional form
    -------------------
    For each component, with ``x = d+ / y0``::

        f(x) = x^p / (1 + x^(p+q))

    * ``x -> 0``: ``f ~ x^p``.  The exponents ``p = (1, 2, 1)`` for ``(u, v, w)``
      are **not fitted** -- they follow exactly from continuity plus no-slip, and
      the LES cannot resolve deep enough into the sublayer to measure them
      anyway (a fit over d+ in [0.5, 4] returns 0.94 / 1.43 / 0.74, which is a
      statement about the first few grid points, not about the physics).
    * ``x -> inf``: ``f ~ x^-q``, giving the decay toward the channel centre.
    * the peak sits at ``x* = (p/q)^(1/(p+q))``, so ``y0`` is set from the
      requested peak location and ``f`` is renormalised to make the peak exactly
      ``a``.

    Honest limitation: the outer part is written in **inner** units, so the
    approach to the centreline is tied to ``Re_tau`` rather than scaling on
    ``eta``, which is not what the physics does.  At one Reynolds number the two
    are indistinguishable and the error budget swallows the difference.  The
    same caveat as
    :data:`CALIBRATED_LAW` applies: these are effective constants for this
    low-Re wall-resolved LES family, not universal ones.
    """

    a: tuple            #: peak rms in wall units, (u, v, w)
    y_peak: tuple       #: peak location in d+, (u, v, w)
    q: tuple            #: outer decay exponent, (u, v, w)
    p: tuple = (1.0, 2.0, 1.0)   #: near-wall exponent -- physics, never fitted
    provenance: str = "unfitted"

    def profile(self, grid, u_tau: float, nu: float) -> np.ndarray:
        """``(ny, 3)`` rms envelope in wall units.  Zero at both walls."""
        d_plus = np.asarray(grid.d_wall, dtype=np.float64) * u_tau / nu
        out = np.zeros((grid.ny, 3), dtype=np.float64)
        for c in range(3):
            p, q = float(self.p[c]), float(self.q[c])
            x_star = (p / q) ** (1.0 / (p + q))
            f_star = x_star**p / (1.0 + x_star ** (p + q))
            x = np.maximum(d_plus, 0.0) / (self.y_peak[c] / x_star)
            out[:, c] = self.a[c] * (x**p / (1.0 + x ** (p + q))) / f_star
        return out.astype(np.float32)

    def summary(self) -> str:
        return "  " + "  ".join(
            f"{n}': peak {self.a[i]:.3f} @ d+ {self.y_peak[i]:.1f}, q {self.q[i]:.3f}"
            for i, n in enumerate("uvw"))


#: Fitted to the U_b = 20 m/s LES (Re_tau 584).  See the class docstring for
#: why an envelope this crude is sufficient.  Scored against the measured
#: profiles: **9.4% mean relative error**, well inside the ~19% shown to cost
#: nothing.  Coverage within 20% is 98% of rows for ``u'``, 96% for ``w'``, 73%
#: for ``v'``.  The large *relative* errors are all at the first interior point,
#: where the values are tiny (``v'`` 0.006 against a measured 0.027, next to a
#: ``u'`` peak of 2.67), and ``v' ~ d+^2`` is exact there while the LES at
#: ``d+ = 1.94`` has not reached that asymptote.
CALIBRATED_RMS_LAW = RmsProfileLaw(
    a=(2.7152, 1.1929, 1.4067),
    y_peak=(16.07, 65.78, 52.02),
    q=(0.4034, 0.3861, 0.4636),
    provenance="fitted on Re_tau=584 LES",
)


@dataclass(frozen=True)
class RmsProfileLawRe:
    """An rms envelope whose constants drift with Reynolds number.

    The fixed-constant :class:`RmsProfileLaw` fitted at Re_tau 584 is 22-35%
    off at Re_tau 317, a systematic over-prediction, because the peak
    amplitudes and, for the outer-scaled ``v'`` and ``w'``, the peak positions
    in wall units grow with Re.  This interpolates the constants of two fits
    **linearly in ln Re_tau**: amplitudes and peak positions as power laws, the
    decay exponent linearly.

    Between the two fitted Reynolds numbers it is as good as the fits.  Well
    above them the power laws overpredict the DNS (v' +45%, w' +27% at
    Re_tau = 2000), so the tool uses :func:`inflowmatch.conditioning.hybrid_rms_law`
    above the training range.  The mean-profile law is deliberately NOT made
    Re-dependent: it transfers to within 0.5% on u_tau without it.
    """

    lo: RmsProfileLaw
    re_lo: float
    hi: RmsProfileLaw
    re_hi: float

    def at(self, re_tau: float) -> RmsProfileLaw:
        w = (np.log(re_tau) - np.log(self.re_lo)) / (np.log(self.re_hi) - np.log(self.re_lo))
        def pw(a, b):      # power law in Re: log-linear
            return tuple(float(np.exp((1 - w) * np.log(x) + w * np.log(y)))
                         for x, y in zip(a, b))
        def lin(a, b):
            return tuple(float((1 - w) * x + w * y) for x, y in zip(a, b))
        return RmsProfileLaw(a=pw(self.lo.a, self.hi.a),
                             y_peak=pw(self.lo.y_peak, self.hi.y_peak),
                             q=lin(self.lo.q, self.hi.q), p=self.lo.p,
                             provenance=f"interpolated to Re_tau={re_tau:.0f} "
                                        f"between {self.re_lo:.0f} and {self.re_hi:.0f}")

    def profile(self, grid, u_tau: float, nu: float) -> np.ndarray:
        h = float(grid.y[-1]) / 2.0
        return self.at(u_tau * h / nu).profile(grid, u_tau, nu)

    @property
    def provenance(self) -> str:
        return f"Re-dependent, fitted at Re_tau {self.re_lo:.0f} and {self.re_hi:.0f}"

    def summary(self) -> str:
        return (f"  Re_tau {self.re_lo:.0f}:{self.lo.summary()}\n"
                f"  Re_tau {self.re_hi:.0f}:{self.hi.summary()}")


#: Fits at the U_b = 10 and 20 m/s LES (Re_tau 317 and 584).
RMS_LAW_RE = RmsProfileLawRe(
    lo=RmsProfileLaw(a=(2.6066, 1.0274, 1.1890), y_peak=(15.45, 51.98, 42.89),
                     q=(0.5108, 0.4827, 0.5251),
                     provenance="fitted on Re_tau=317 LES (10 m/s)"),
    re_lo=317.3,
    hi=CALIBRATED_RMS_LAW,
    re_hi=583.7,
)


# --------------------------------------------------------------------------- #
class IncrementScaleLaw:
    """Analytic scale of one autoregressive step, s(y), in working coordinates.

    The increment model generates
    ``(x_{n+1} - x_n) / s(y)``.  ``s`` is a normalisation, not a prediction --
    as long as the SAME s is used at training and inference, an error in it only
    changes the std of the target the network learns (1.1 instead of 1.0 where s
    is 10% off) and the reconstructed field is exact.  What it must be is
    computable at a condition with no data, which is what this provides::

        s_c(y) = sqrt(2 D_c(d+)) * rms+_c(y) / g_c(d+)

    * ``D_c(d+)`` is the EFFECTIVE one-step decorrelation, 1 - rho, defined so
      that the formula reproduces the measured increment std at 20 m/s given
      the analytic envelope -- i.e. it absorbs the envelope's own near-wall
      error (v' 76% low at d+ = 1.94), which is inner-scaled and therefore
      transfers.  Fitting the TRUE 1 - rho instead left a 4x outlier at the
      first row.  Measured on the 20, 10 m/s and 0.67h bursts the decorrelation
      collapses in d+ and not in d/h, so it is fitted once, at 20 m/s, as a
      polynomial of ln D in ln d+, and held fixed.  Unseen conditions: the
      target std stays within ~0.74-1.16 of unity (10 m/s, 0.67h).  Outside the fitted range
      it is clamped to the end values (the outer region is nearly flat).
    * ``rms+`` from the analytic envelope, ``g`` the near-wall preconditioner --
      both already analytic.
    * For a step other than ``dt_plus_ref``, D scales as (dt+/dt_ref+)^2, the
      small-lag behaviour of an autocorrelation.
    """

    coef = (
        (0.0005595966381, -0.01631844669, 0.2001731359, -1.344606218, 5.388987457, -13.15432812, 18.99784972, -14.00123926, -0.987946741),
        (0.0001600545733, -0.005546570158, 0.08216446868, -0.6649815521, 3.122670768, -8.424870103, 12.57460723, -10.79769617, 4.395861146),
        (0.0003464743274, -0.01037128381, 0.1302120566, -0.8887445674, 3.55813213, -8.399253472, 11.31686218, -8.40049502, 1.017323913),
    )
    dplus_range = (1.93775, 583.739)
    dt_plus_ref = 1.53627
    provenance = "effective 1-rho fitted on the Re_tau=584 bursts, inner-scaled"

    def decorrelation(self, d_plus, dt_plus=None):
        lx = np.log(np.clip(np.asarray(d_plus, dtype=np.float64), *self.dplus_range))
        D = np.stack([np.exp(np.polyval(c, lx)) for c in self.coef], axis=-1)
        if dt_plus is not None:
            D = D * (dt_plus / self.dt_plus_ref) ** 2
        return D

    def profile(self, normalizer, rms_law, dt_plus=None):
        """(ny_interior, 3) scale for this normalizer's condition."""
        g = normalizer.grid
        rms = rms_law.profile(g, normalizer.u_tau, normalizer.nu)[normalizer.interior]
        d_plus = normalizer.d_plus()[normalizer.interior]
        D = self.decorrelation(d_plus, dt_plus)
        return (np.sqrt(2.0 * D) * rms / normalizer.g).astype(np.float32)


INCREMENT_LAW = IncrementScaleLaw()
