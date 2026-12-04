"""Mesh and timing of a channel case, from (U_b, nu, h).  Standard library only.

Shared by ``precursor/configure.py`` and ``developing_channel/configure.py``, so
that both build the same cross-section mesh, the mesh the training LES used
and the generator's own grid (``inflowmatch.grid.channel_grid``):

* sized with Pope's friction estimate u_tau = 0.09 (nu/2h) Re^0.88, Re = 2h U_b/nu;
* first cell 2 delta_nu, centre cell 10 delta_nu, geometric grading over N
  cells per half channel, N chosen so the cells fill h;
* streamwise and spanwise spacing equal to the centre cell.

Time intervals are set in viscous units t_nu = nu/u_tau^2, with u_tau from the
calibrated Spalding + Coles wake law at the requested bulk velocity:

* ``dt_dense`` = 1.54 t_nu, rounded to two digits: the interval of the bursts
  and of the inflow planes (the generator's own step);
* ``dt_sparse`` = the integer multiple of dt_dense nearest 23.1 t_nu, the
  decorrelation time of u' at y+ ~ 5: one plane per independent realisation.
"""
from __future__ import annotations

import math

# Spalding + Coles wake, fitted to the Re_tau = 584 LES (CALIBRATED_LAW in
# inflowmatch.correlations).  Used here only to set time intervals.
KAPPA, B_LOG, PI_WAKE = 0.4490, 7.200, 0.2049

DT_DENSE_PLUS = 1.54     # burst / inflow interval in t_nu
TAU_PLUS = 23.1          # decorrelation time of u' at y+ ~ 5, in t_nu

HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  written by {script}: edit the arguments, not this file
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""


def write_dict(path, body, script):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER.format(script=script, obj=path.name) + body
                    + "\n// ************************************************************************* //\n")


def round_sig(x, sig=2):
    return 0.0 if x == 0 else round(x, -int(math.floor(math.log10(abs(x)))) + sig - 1)


# --------------------------------------------------------------------------- #
#  mesh
# --------------------------------------------------------------------------- #
def _total_length(n, a, b):
    """Length of n cells graded geometrically from a to b."""
    s = math.log(b / a) / (n - 1)
    return a * math.expm1(n * s) / math.expm1(s)


def mesh_layout(u_bulk, nu, h):
    """(N per half, first cell, centre cell, grading, Re_tau of the Pope estimate)."""
    re = 2.0 * h * u_bulk / nu
    u_tau = 0.09 * nu / h * re ** 0.88
    dnu = nu / u_tau
    a, b = 2.0 * dnu, 10.0 * dnu
    lo, hi = 2, 2
    while _total_length(hi, a, b) < h:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if _total_length(mid, a, b) < h:
            lo = mid + 1
        else:
            hi = mid
    n0 = max(2, lo - 1)
    n = n0 if abs(_total_length(n0, a, b) - h) <= abs(_total_length(lo, a, b) - h) else lo
    return n, a, b, b / a, u_tau * h / nu


# --------------------------------------------------------------------------- #
#  u_tau from the bulk velocity
# --------------------------------------------------------------------------- #
def _spalding_u_plus(y_plus, tol=1e-12):
    """Invert Spalding's law y+(u+) for u+ (damped Newton)."""
    if y_plus <= 0.0:
        return 0.0
    k, ekb = KAPPA, math.exp(-KAPPA * B_LOG)
    u = min(y_plus, math.log(max(y_plus, 1.1)) / k + B_LOG)
    for _ in range(100):
        ku = k * u
        e = math.exp(ku)
        f = u + ekb * (e - 1.0 - ku - ku * ku / 2.0 - ku ** 3 / 6.0) - y_plus
        df = 1.0 + ekb * k * (e - 1.0 - ku - ku * ku / 2.0)
        step = max(-0.5 * (u + 1.0), min(0.5 * (u + 1.0), f / df))
        u -= step
        if abs(step) < tol * (1.0 + u):
            break
    return u


def _bulk(u_tau, nu, h, n=2000):
    """Bulk velocity of the law: average over the half channel, d = h s^2."""
    total, prev = 0.0, 0.0
    for i in range(1, n):
        s = i / (n - 1)
        d = h * s * s
        up = _spalding_u_plus(d * u_tau / nu) + (2.0 * PI_WAKE / KAPPA) * math.sin(
            0.5 * math.pi * d / h) ** 2
        cur = up * 2.0 * s
        total += 0.5 * (prev + cur) / (n - 1)
        prev = cur
    return u_tau * total


def u_tau_from_bulk(u_bulk, nu, h):
    lo, hi = 1e-3 * u_bulk, 0.5 * u_bulk
    while hi - lo > 1e-12 * u_bulk:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _bulk(mid, nu, h) < u_bulk else (lo, mid)
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
#  the case
# --------------------------------------------------------------------------- #
class Channel:
    """Geometry, mesh and time scales of a channel at (U_b, nu, h)."""

    def __init__(self, u_bulk, nu, h, lx_h, lz_h):
        self.u_bulk, self.nu, self.h = u_bulk, nu, h
        self.lx, self.lz = lx_h * h, lz_h * h
        self.n, self.dy1, self.dx, self.grading, self.re_tau_pope = mesh_layout(u_bulk, nu, h)
        self.nx = round(self.lx / self.dx)
        self.nz = round(self.lz / self.dx)
        self.u_tau = u_tau_from_bulk(u_bulk, nu, h)
        self.re_tau = self.u_tau * h / nu
        self.t_nu = nu / self.u_tau ** 2
        self.t_eddy = h / self.u_tau
        self.ftt = self.lx / u_bulk
        self.dt_dense = round_sig(DT_DENSE_PLUS * self.t_nu, 2)
        self.n_sparse_steps = max(1, round(TAU_PLUS * self.t_nu / self.dt_dense))
        self.dt_sparse = self.n_sparse_steps * self.dt_dense

    @property
    def cells(self):
        return self.nx * 2 * self.n * self.nz

    def parameters(self):
        """Body of system/caseParameters, read by the dictionaries of both cases."""
        return f"""\
// condition
Ub              {self.u_bulk:.10g};    // bulk velocity [m/s]
nuValue         {self.nu:.10g};    // kinematic viscosity [m^2/s]
hHalf           {self.h:.10g};    // channel half-height [m]

// geometry: x from 0, y from 0 to 2h, z centred on 0
xMax            {self.lx:.10g};
yMax            {2 * self.h:.10g};
zMin            {-self.lz / 2:.10g};
zMax            {self.lz / 2:.10g};

// mesh: {self.n} cells per half, {self.dy1:.4g} m at the wall to {self.dx:.4g} m at the centre
nCellsX         {self.nx};
nCellsYHalf     {self.n};
nCellsZ         {self.nz};
gradingY        {self.grading:.10g};

// derived: u_tau = {self.u_tau:.5g} m/s (law), Re_tau = {self.re_tau:.1f},
// t_nu = {self.t_nu:.4g} s, flow-through = {self.ftt:.6g} s, {self.cells / 1e6:.1f}M cells
"""

    def report(self, out=print):
        out(f"  U_b {self.u_bulk:g} m/s, nu {self.nu:g} m^2/s, h {self.h * 1e3:g} mm: "
            f"u_tau {self.u_tau:.4f} m/s, Re_tau {self.re_tau:.1f}")
        out(f"  mesh {self.nx} x {2 * self.n} x {self.nz} = {self.cells / 1e6:.1f}M cells, "
            f"first cell {self.dy1 / (self.nu / self.u_tau):.2f} delta_nu, "
            f"centre and spanwise {self.dx / (self.nu / self.u_tau):.2f} delta_nu")
        out(f"  dense interval {self.dt_dense:g} s ({self.dt_dense / self.t_nu:.2f} t_nu), "
            f"sparse {self.dt_sparse:g} s ({self.dt_sparse / self.t_nu:.1f} t_nu), "
            f"flow-through {self.ftt:.6g} s")


def decompose_dict(n_procs):
    return (f"numberOfSubdomains {n_procs};\n\n"
            "method          scotch;\n")
