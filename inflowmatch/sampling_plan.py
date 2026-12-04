"""How long to run a precursor, and how often to write.

Everything in this module answers one of three questions, for *any* channel
case:

1. **What is the eddy turnover time?**  ``T_eddy = h / u_tau`` -- the time a
   structure of the size of the channel half height takes to turn over at the
   velocity scale of the turbulence that carries the stress.  It is the natural
   clock of the large scales, and therefore the unit in which record *length*
   is quoted.

2. **How far apart are two snapshots independent?**  That is not derivable from
   ``h`` and ``u_tau``; it must be *measured* from a record, because it is set
   by the slowest-decorrelating structure in the plane (in a channel: the
   near-wall streaks in ``u`` at ``y+ ~ 15``).  :func:`measure_decorrelation`
   does the measurement; it reports two definitions, which differ by ~1.7x here
   and are both defensible -- see the class docstring.

3. **How should the writes be laid out?**  A dense burst costs ``burst_len``
   files per statistically independent realisation; a sparse stream costs one.
   The two generative models want different things, so a campaign carries both
   streams.  :func:`plan_campaign` does that arithmetic and
   :func:`burst_functions_text` emits the OpenFOAM dict fragment from the very
   same numbers, so the design and the run cannot drift apart.

Nothing here imports the constants of the reference case: pass a
:class:`CaseSpec`.  :func:`reference_case` builds the one for that case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CaseSpec", "Decorrelation", "CampaignPlan",
    "reference_case", "measure_decorrelation", "measure_span_independence",
    "plan_campaign", "burst_functions_text",
]


# =============================================================================
# the case
# =============================================================================

@dataclass(frozen=True)
class CaseSpec:
    """The physical parameters a sampling design depends on.

    Only four numbers are genuinely required.  ``lz`` and ``n_points`` are used
    for the statistical-error and disk estimates respectively; ``dt_solver`` is
    the write-time quantum (see :attr:`dt_solver`).
    """

    nu: float                    #: kinematic viscosity [m^2/s]
    h: float                     #: channel HALF height [m]
    u_tau: float                 #: friction velocity [m/s]
    lz: float = float("nan")     #: spanwise period [m]
    n_points: int = 0            #: points written per snapshot
    dt_solver: float = 2.5e-5    #: write intervals are rounded to a multiple of this
    name: str = "case"

    # ------------------------------------------------------------- derived
    @property
    def re_tau(self) -> float:
        return self.u_tau * self.h / self.nu

    @property
    def delta_nu(self) -> float:
        """Viscous length nu/u_tau [m]."""
        return self.nu / self.u_tau

    @property
    def t_nu(self) -> float:
        """Viscous time nu/u_tau^2 [s]."""
        return self.nu / self.u_tau ** 2

    @property
    def t_eddy(self) -> float:
        """Eddy turnover time h/u_tau [s].

        This is a *definition*, not a measurement.  It is the only sensible
        way to make the record length comparable across Reynolds numbers and
        geometries.
        """
        return self.h / self.u_tau

    def turnovers(self, duration: float) -> float:
        """A duration [s] expressed in eddy turnovers."""
        return duration / self.t_eddy

    def summary(self) -> str:
        return "\n".join([
            f"  case      = {self.name}",
            f"  Re_tau    = {self.re_tau:.1f}",
            f"  delta_nu  = {self.delta_nu * 1e6:.2f} um",
            f"  t_nu      = {self.t_nu * 1e6:.3f} us",
            f"  T_eddy    = h/u_tau = {self.t_eddy * 1e3:.3f} ms"
            f"  ({self.t_eddy / self.t_nu:.0f} wall units)",
        ])


def reference_case() -> CaseSpec:
    """The reference training case (U_b = 20 m/s), from :mod:`inflowmatch.constants`."""
    from . import constants as C
    return CaseSpec(nu=C.NU, h=C.H, u_tau=C.U_TAU, lz=C.LZ,
                    n_points=C.N_POINTS, dt_solver=C.DT_SOLVER,
                    name=f"channel Re_tau {C.RE_TAU:.0f}")


# =============================================================================
# 2 -- decorrelation, measured
# =============================================================================

@dataclass(frozen=True)
class Decorrelation:
    """Two measured answers to "how far apart is independent?".

    ``t_1e`` -- the first lag at which the autocorrelation drops below 1/e.
    Cheap, robust, and the conventional quote.  It is an *underestimate*
    whenever the autocorrelation is not a pure exponential.

    ``t_int`` -- the integral time scale, ``int_0^{first zero} R(t) dt``.  This
    is the statistically correct one: the variance of a mean over a record of
    length ``T`` behaves as if it contained ``T / (2 t_int)`` independent
    samples.  It is also the noisier estimate, because it is dominated by the
    long low-amplitude tail of ``R``, which a short record resolves badly.

    Use ``t_1e`` to set a write interval and ``t_int`` to decide whether you
    believe your error bars.  Where they disagree by a lot, the record is too
    short to say.
    """

    dt: float                #: snapshot spacing of the record used [s]
    lag_1e: int              #: first lag with R < 1/e
    lag_int: float           #: integral scale, in lags
    lag_zero: int            #: first lag with R < 0 (integration cutoff)
    y_plus: float            #: height at which it was measured
    component: int           #: 0=u, 1=v, 2=w
    acf: np.ndarray = field(repr=False, default=None)

    @property
    def t_1e(self) -> float:
        return self.lag_1e * self.dt

    @property
    def t_int(self) -> float:
        return self.lag_int * self.dt

    def n_independent(self, duration: float, which: str = "1e") -> float:
        """Independent realisations in a record of length ``duration`` [s]."""
        tau = self.t_1e if which == "1e" else 2.0 * self.t_int
        return duration / tau


def _acf(seq: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of a (n_t, n_space) record, averaged over space."""
    seq = np.asarray(seq, dtype=np.float64)
    seq = seq - seq.mean(axis=0, keepdims=True)
    n = seq.shape[0]
    denom = (seq * seq).mean()
    max_lag = int(min(max_lag, n - 1))
    return np.array([(seq[: n - k] * seq[k:]).mean() / denom
                     for k in range(max_lag)])


def measure_decorrelation(U, dt: float, y_index: int, y_plus: float = float("nan"),
                          component: int = 0, max_lag: int = 600) -> Decorrelation:
    """Measure the temporal decorrelation of one component at one height.

    ``U`` is ``(n_t, ny, nz, 3)``.  The correlation is averaged over the whole
    spanwise line, which is what makes the estimate usable from a record only a
    few turnovers long.

    Which height to pass matters: in a channel the streamwise component near
    ``y+ ~ 15`` decorrelates ~3x more slowly than anything else, so it is the
    binding constraint and the one to design against.
    """
    ac = _acf(U[:, y_index, :, component], max_lag)
    below = int(np.argmax(ac < 1.0 / np.e)) if (ac < 1.0 / np.e).any() else len(ac)
    zero = int(np.argmax(ac < 0.0)) if (ac < 0.0).any() else len(ac)
    lag_int = float(np.trapz(ac[:zero])) if zero > 1 else 0.0
    return Decorrelation(dt=dt, lag_1e=below, lag_int=lag_int, lag_zero=zero,
                         y_plus=y_plus, component=component, acf=ac)


def slowest_decorrelation(U, grid, case: CaseSpec, max_lag: int = 600
                          ) -> tuple[Decorrelation, list[Decorrelation]]:
    """Scan heights and components; return the slowest, plus the whole scan.

    This removes the one hand-tuned choice from the design: instead of asserting
    that ``u`` at ``y+ = 15`` is the binding constraint, measure it.
    """
    d_plus = grid.d_wall / case.delta_nu
    targets = [5.0, 15.0, 30.0, 100.0, case.re_tau]
    out = []
    for yt in targets:
        j = int(np.argmin(np.abs(d_plus - yt)))
        for c in range(3):
            out.append(measure_decorrelation(U, case.dt_solver, j,
                                             y_plus=float(d_plus[j]),
                                             component=c, max_lag=max_lag))
    return max(out, key=lambda d: d.lag_1e), out


def measure_span_independence(U, grid, y_index: int, component: int = 0) -> float:
    """Independent structures across the span, from the two-point correlation.

    ``Lz / (2 * Lambda_z)`` with ``Lambda_z`` the spanwise integral length
    scale.  Needed because a snapshot is not one sample: the span already
    averages over several structures, and that is what makes ~110 snapshots
    give ~5% error bars rather than ~13%.
    """
    a = np.asarray(U[:, y_index, :, component], dtype=np.float64)
    a = a - a.mean()
    nz = a.shape[1]
    f = np.fft.rfft(a, axis=1)
    r = np.fft.irfft((f * np.conj(f)).real, n=nz, axis=1).mean(axis=0)
    r = r / r[0]
    half = nz // 2
    zero = int(np.argmax(r[:half] < 0.0)) if (r[:half] < 0.0).any() else half
    lam = float(np.trapz(r[:zero])) * grid.dz if zero > 1 else grid.dz
    return max(grid.lz / (2.0 * lam), 1.0)


def variance_error(n_independent: float, n_span: float = 1.0) -> float:
    """Relative 1-sigma error on a variance-like statistic.

    ``sqrt(2 / N_eff)`` for a Gaussian, with ``N_eff`` = independent snapshots
    times independent structures per snapshot.  Differences smaller than this
    are noise; do not tune against them.
    """
    return float(np.sqrt(2.0 / max(n_independent * n_span, 1.0)))


# =============================================================================
# 3 -- the campaign
# =============================================================================

@dataclass(frozen=True)
class CampaignPlan:
    """A two-stream write design and everything that follows from it.

    Stream A (sparse) feeds the snapshot model: one write per decorrelation
    time, so every file bought is a new realisation.

    Stream B (bursts) feeds the space-time model: dense writes, but only inside
    short windows spaced far enough apart to be mutually independent.  A burst
    costs ``burst_len`` files for *one* independent realisation, which is why
    it must not be the only stream.
    """

    case: CaseSpec
    tau: float                #: decorrelation time used for the design [s]
    dt_sparse: float          #: stream A interval [s]
    n_sparse: int             #: stream A files
    dt_dense: float           #: stream B interval [s]
    burst_len: int            #: snapshots per burst
    n_bursts: int
    burst_spacing: float      #: start-to-start spacing of bursts [s]
    total_time: float         #: physical time to simulate [s]
    bytes_per_snapshot: float

    # ------------------------------------------------------------- derived
    @property
    def burst_duration(self) -> float:
        return self.burst_len * self.dt_dense

    @property
    def n_burst_files(self) -> int:
        return self.burst_len * self.n_bursts

    @property
    def n_files(self) -> int:
        return self.n_sparse + self.n_burst_files

    @property
    def gib(self) -> float:
        return self.n_files * self.bytes_per_snapshot / 1024 ** 3

    @property
    def turnovers(self) -> float:
        return self.case.turnovers(self.total_time)

    @property
    def blocks_per_burst(self) -> int:
        """Sliding windows of 32 frames a burst yields (for the space-time model)."""
        return max(self.burst_len - 32 + 1, 0)

    def summary(self) -> str:
        c = self.case
        return "\n".join([
            f"  T_eddy               = {c.t_eddy*1e3:.3f} ms",
            f"  decorrelation tau    = {self.tau*1e3:.3f} ms"
            f"  ({self.tau/c.t_eddy:.3f} T_eddy, {self.tau/c.t_nu:.1f} wall units)",
            "",
            f"  total simulated time = {self.total_time*1e3:.1f} ms"
            f"  = {self.turnovers:.0f} eddy turnovers",
            "",
            f"  A  sparse : every {self.dt_sparse*1e6:.0f} us"
            f"  -> {self.n_sparse} files, ~{self.n_sparse} independent samples",
            f"  B  bursts : {self.n_bursts} x {self.burst_len} @ {self.dt_dense*1e6:.0f} us"
            f"  -> {self.n_burst_files} files",
            f"             burst length {self.burst_duration*1e3:.3f} ms"
            f"  ({self.burst_duration/self.tau:.1f} tau),"
            f" spacing {self.burst_spacing*1e3:.1f} ms"
            f" ({self.burst_spacing/c.t_eddy:.1f} T_eddy)",
            f"             {self.n_bursts} independent realisations,"
            f" {self.n_bursts * self.blocks_per_burst} sliding 32-frame blocks",
            "",
            f"  total                = {self.n_files} files, {self.gib:.2f} GiB",
        ])


def _round_to(value: float, quantum: float) -> float:
    """Round *up* to a whole multiple of the solver write quantum.

    Write intervals that are not multiples of the stored time step force
    OpenFOAM's ``adjustableRunTime`` to cut pathological time steps to land on
    them exactly.
    """
    return float(np.ceil(value / quantum - 1e-9) * quantum)


def _floor_to(value: float, quantum: float) -> float:
    """Round *down* to a whole multiple of the write quantum."""
    return float(np.floor(value / quantum + 1e-9) * quantum)


def plan_campaign(case: CaseSpec, tau: float, *,
                  n_independent: int = 2000,
                  burst_len: int = 128,
                  n_bursts: int = 40,
                  dt_dense: float | None = None,
                  burst_independence: float = 2.0,
                  bytes_per_snapshot: float | None = None) -> CampaignPlan:
    """Lay out a two-stream campaign.

    ``n_independent`` is the design target for the snapshot model and, through
    ``total_time = n_independent * tau``, it is what sets the run length.
    ``n_bursts`` must fit inside that run with at least ``burst_independence``
    eddy turnovers between burst starts; if it does not, the run is lengthened
    to accommodate the bursts rather than silently correlating them.
    """
    dt_dense = case.dt_solver if dt_dense is None else dt_dense
    if bytes_per_snapshot is None:
        bytes_per_snapshot = case.n_points * 3 * 8 + 4096   # binary doubles + header

    dt_sparse = _round_to(tau, case.dt_solver)
    t_from_samples = n_independent * dt_sparse

    spacing = _round_to(burst_independence * case.t_eddy, case.dt_solver)
    t_from_bursts = (n_bursts - 1) * spacing + burst_len * dt_dense

    total = max(t_from_samples, t_from_bursts)
    if t_from_bursts < t_from_samples and n_bursts > 1:
        # spread the bursts over the whole run: more separation for free, and
        # a run killed early still yields a proportionally smaller dataset.
        # round DOWN, so the last burst still closes inside the run.
        spacing = _floor_to((total - burst_len * dt_dense) / (n_bursts - 1),
                            case.dt_solver)

    return CampaignPlan(
        case=case, tau=tau, dt_sparse=dt_sparse,
        n_sparse=int(round(total / dt_sparse)),
        dt_dense=dt_dense, burst_len=burst_len, n_bursts=n_bursts,
        burst_spacing=spacing, total_time=total,
        bytes_per_snapshot=bytes_per_snapshot,
    )


# =============================================================================
# the OpenFOAM side, generated from the same numbers
# =============================================================================

def burst_functions_text(plan: CampaignPlan, *, t0: float = 0.0,
                         include: str = "inletSamplerCommon",
                         calibration_include: str | None = None,
                         n_calibration: int = 0) -> str:
    """The ``system/burstFunctions`` fragment for a plan.

    ``timeEnd`` carries a half-step margin so floating-point comparison cannot
    drop the last write of a burst.  The first ``n_calibration`` bursts may use
    a different include (extra downstream planes for the Taylor calibration).
    """
    lines = [
        "// generated -- do not edit by hand",
        f"// {plan.n_bursts} bursts x {plan.burst_len} @ {plan.dt_dense:g} s,"
        f" spacing {plan.burst_spacing:g} s",
        "",
    ]
    for k in range(plan.n_bursts):
        ts = t0 + k * plan.burst_spacing
        te = ts + (plan.burst_len - 0.5) * plan.dt_dense
        inc = calibration_include if (k < n_calibration and calibration_include) else include
        lines += [
            f"burst{k:03d}",
            "{",
            f'    #include "{inc}"',
            "    writeControl    adjustableRunTime;",
            f"    writeInterval   {plan.dt_dense:.8g};",
            f"    timeStart       {ts:.10g};",
            f"    timeEnd         {te:.10g};",
            "}",
            "",
        ]
    return "\n".join(lines)
