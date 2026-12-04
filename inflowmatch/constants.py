"""Constants of the reference training case: channel flow of air at U_b = 20 m/s.

These describe the LES the models were developed on (Re_tau = 584, h = 8.75 mm,
L_z = 3h).  They are used by the data conversion and the training, and as a
yardstick in the tests.  Generation does not use them: every condition is built
from (U_b, h, nu, L_z) through the analytic laws of :mod:`.correlations`.

``U_TAU`` is measured from the data; the tests recompute it and assert
agreement to within ``U_TAU_TOL``, so a change of data cannot silently shift
every wall unit.

The case stores 2302 snapshots one decorrelation time apart (0.76 s, 91 eddy
turnovers), so every snapshot is an independent sample: about 2.9% error on
a variance.
"""

# --- Given by the simulation set-up -----------------------------------------
# nu is read from constant/transportProperties of the case, not inferred.
NU = 1.569e-5      #: kinematic viscosity [m^2/s]
H = 0.00875        #: channel HALF height [m]
LY = 2.0 * H       #: full channel height (wall to wall) [m]  = 0.0175
LZ = 0.02625       #: spanwise extent [m] = 3h (periodic)
DT = 3.3e-4        #: time between stored snapshots [s]  (the sparse stream)
# The interval at which the solver can write (and the burst interval), as
# opposed to the interval at which the sparse stream does.  sampling_plan rounds
# write intervals to multiples of it.
DT_SOLVER = 2.2e-5  #: write-time quantum [s] = 1.54 t_nu (the burst interval)
N_SNAPSHOTS = 2302  #: number of snapshots in the sparse stream
N_POINTS = 44226   #: points on the inlet patch = 243 * 182

# --- Measured from the data ------------------------------------------------
# u_tau is obtained from the mean streamwise velocity gradient at the wall,
#     u_tau = sqrt(nu * |dU/dy|_wall),
# averaged over the two walls (which agreed to 0.07%).  The gradient is taken
# from a U = a*d + b*d^3 fit over the viscous sublayer rather than a two-point
# difference: y+_1 = 1.94 is far enough from the wall that the cubic term is
# already worth ~0.4% of the slope.
U_TAU = 1.0469     #: friction velocity [m/s]
U_BULK = 19.998    #: bulk velocity [m/s], = (1/2h) * int U dy
U_TAU_TOL = 0.005  #: relative tolerance when re-verifying U_TAU against data

# --- Derived ----------------------------------------------------------------
RE_TAU = U_TAU * H / NU        #: friction Reynolds number ~ 583.8
RE_BULK = U_BULK * H / NU      #: bulk Reynolds number (half-height based)
DELTA_NU = NU / U_TAU          #: viscous length scale [m] ~ 1.499e-5
T_EDDY = H / U_TAU             #: eddy turnover time [s] ~ 8.358 ms

# --- Sampling / statistics bookkeeping --------------------------------------
# The sparse stream stores one snapshot per decorrelation time: the lag-1
# autocorrelation of u' is 0.31 at y+ = 5.9 and at y+ = 14.1, below 1/e.  The
# outer region is slower (R_uu at y+ = 99 is still 0.14 at lag 10, 0.4 T_eddy);
# the large scales converge through the length of the record instead.
DECORRELATION_SNAPSHOTS = 1
DECORRELATION_TIME = DECORRELATION_SNAPSHOTS * DT   # 3.3e-4 s = 23.1 wall units


def n_independent(n_snapshots: int = N_SNAPSHOTS) -> int:
    """Number of statistically independent snapshots in a record."""
    return n_snapshots // DECORRELATION_SNAPSHOTS


def eddy_turnovers(n_snapshots: int = N_SNAPSHOTS) -> float:
    """Length of a record in eddy turnover times h/u_tau."""
    return n_snapshots * DT / T_EDDY


def summary() -> str:
    """Human-readable dump of the case parameters."""
    return "\n".join([
        f"  nu        = {NU:.3e} m^2/s",
        f"  h         = {H*1e3:.3f} mm   (2h = {LY*1e3:.3f} mm)",
        f"  Lz        = {LZ*1e3:.3f} mm  = {LZ/H:.2f} h",
        f"  U_bulk    = {U_BULK:.3f} m/s",
        f"  u_tau     = {U_TAU:.4f} m/s",
        f"  Re_tau    = {RE_TAU:.1f}",
        f"  Re_bulk   = {RE_BULK:.0f}",
        f"  delta_nu  = {DELTA_NU*1e6:.2f} um",
        f"  T_eddy    = {T_EDDY*1e3:.3f} ms",
        f"  record    = {eddy_turnovers():.2f} eddy turnovers"
        f"  ({n_independent()} independent snapshots)",
    ])
