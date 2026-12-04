#!/usr/bin/env python3
"""Inputs of the synthetic inlets (fsm, dfsem), measured on a periodic LES.

    python3 synthetic_inputs.py --cache data/U20

From a cache of the same condition (``train/convert.py``; bursts needed for
the FSM time scales), writes into this case:

    constant/boundaryData/inlet/points   the face-centre heights at x = 0, z = 0
    constant/boundaryData/inlet/0/U      mean velocity           (both inlets)
    constant/boundaryData/inlet/0/R      Reynolds stresses       (both inlets)
    constant/boundaryData/inlet/0/L      length-scale profile    (dfsem)
    constant/fsmScales                   the nine integral scales (fsm)

The synthetic inlets get the measured statistics, symmetrised about the
centreline: their best case, and more than InFlowMatch gets (h, nu, U_b).

* DFSEM's L profile: k^1.5/eps with eps the production -<uv> dU/dy (local
  equilibrium), limited near the wall by kappa d / C_mu^0.75 and clipped to
  [dz, h/2].
* FSM's scales, at one height (``--y-plus``, both walls): the x row are
  Lagrangian time scales [s], integrals of the single-point autocorrelation in
  the bursts; the y and z rows are lengths [m], integrals of the two-point
  correlations of the sparse planes (wall-normal towards the centre, and
  spanwise).  All integrals run to the first zero crossing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from inflowmatch.cache import load_bursts, load_case
from inflowmatch.evaluation.metrics import friction_velocity

HDR = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}

"""


def write_list(path: Path, cls: str, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(HDR.format(cls=cls, obj=path.name))
        f.write(f"{len(data)}\n(\n")
        if data.ndim == 1:
            f.writelines(f"{v:.9g}\n" for v in data)
        else:
            f.writelines("(" + " ".join(f"{v:.9g}" for v in row) + ")\n" for row in data)
        f.write(")\n")


def plane_stats(U, chunk=128):
    """Mean (ny, 3), variances (ny, 3) and <uv> (ny,) over snapshots and z."""
    n = len(U)
    s1 = s2 = suv = 0.0
    for i in range(0, n, chunk):
        a = np.asarray(U[i:i + chunk], dtype=np.float64)
        s1 = s1 + a.sum(axis=(0, 2))
        s2 = s2 + (a ** 2).sum(axis=(0, 2))
        suv = suv + (a[..., 0] * a[..., 1]).sum(axis=(0, 2))
    m = n * U.shape[2]
    mean = s1 / m
    return mean, s2 / m - mean ** 2, suv / m - mean[:, 0] * mean[:, 1]


def integral(r, x):
    """Trapezoid integral of r up to its first zero crossing; x a spacing or coordinates."""
    k = int(np.argmax(r <= 0)) if np.any(r <= 0) else len(r)
    if np.isscalar(x):
        return float(np.trapz(r[:k], dx=x))
    return float(np.trapz(r[:k], x[:k]))


def fsm_scales(case, bursts, mean, j):
    """(3, 3): rows x (time [s]), y, z (length [m]); columns u, v, w."""
    y, ny = case.grid.y, case.grid.ny
    jm = ny - 1 - j
    T = []
    for i in range(3):
        rs = []
        for row in (j, jm):
            f = np.asarray(bursts.U[:, :, row, :, i], dtype=np.float64) - mean[row, i]
            nf = f.shape[1]
            r = np.array([(f[:, : nf - lag] * f[:, lag:]).mean() for lag in range(nf - 1)])
            rs.append(r / r[0])
        T.append(integral(0.5 * (rs[0] + rs[1]), bursts.dt))
    U = case.U[::4]                                    # about one plane per 4 tau: independent
    Ly, Lz = [], []
    for i in range(3):
        F = np.asarray(U[..., i], dtype=np.float64) - mean[None, :, None, i]
        rz = []
        for row in (j, jm):
            spec = np.abs(np.fft.rfft(F[:, row, :], axis=1)) ** 2
            r = np.fft.irfft(spec.mean(0), n=F.shape[2])
            rz.append(r[: F.shape[2] // 2] / r[0])
        Lz.append(integral(0.5 * (rz[0] + rz[1]), case.grid.dz))
        ly = []
        for row, rows in ((j, np.arange(j, ny // 2 + 1)), (jm, np.arange(jm, ny // 2 - 1, -1))):
            f0 = F[:, row, :]
            r = np.array([(f0 * F[:, k, :]).mean()
                          / np.sqrt((f0 ** 2).mean() * (F[:, k, :] ** 2).mean()) for k in rows])
            ly.append(integral(r, np.abs(y[rows] - y[row])))
        Ly.append(0.5 * (ly[0] + ly[1]))
    return np.array([T, Ly, Lz])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True, help="cache of a periodic LES at this condition")
    p.add_argument("--case", default=".", help="this case (default .)")
    p.add_argument("--y-plus", type=float, default=100.0,
                   help="height of the FSM integral scales (default 100)")
    a = p.parse_args()

    case = load_case(a.cache)
    grid = case.grid
    y, ny = np.asarray(grid.y, dtype=np.float64), grid.ny
    h = y[-1] / 2.0
    nu = float(case.meta["nu"])
    mean, var, uv = plane_stats(case.U)
    u_tau = friction_velocity(mean[:, 0], y, nu)["u_tau"]

    def even(f): return 0.5 * (f + f[::-1])
    def odd(f): return 0.5 * (f - f[::-1])
    U = even(mean[:, 0])
    uu, vv, ww = (np.maximum(even(var[:, i]), 1e-8) for i in range(3))   # R must stay
    uvs = odd(uv)                                                        # positive definite
    uvs = np.sign(uvs) * np.minimum(np.abs(uvs), 0.95 * np.sqrt(uu * vv))

    d = np.minimum(y, 2 * h - y)
    k = 0.5 * (uu + vv + ww)
    eps = np.abs(uvs * np.gradient(U, y))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(eps > 0, k ** 1.5 / eps, np.inf)
    L = np.clip(np.minimum(L, 0.41 * d / 0.09 ** 0.75), grid.dz, h / 2)

    # on the face-centre heights (midway between grid rows), so that 'nearest'
    # hands every face row its own value; a vertex line would put the wall
    # faces halfway between a wall value and the first interior one
    def mid(f): return 0.5 * (f[1:] + f[:-1])
    out = Path(a.case) / "constant" / "boundaryData" / "inlet"
    zero = np.zeros(ny - 1)
    write_list(out / "points", "vectorField", np.stack([zero, mid(y), zero], axis=1))
    write_list(out / "0" / "U", "vectorField", np.stack([mid(U), zero, zero], axis=1))
    write_list(out / "0" / "R", "symmTensorField",
               np.stack([mid(uu), mid(uvs), zero, mid(vv), zero, mid(ww)], axis=1))
    write_list(out / "0" / "L", "scalarField", mid(L))
    print(f"profiles: {ny - 1} face-centre heights, bulk {np.trapz(U, y) / (2 * h):.4f} m/s, "
          f"u_tau {u_tau:.4f} m/s -> {out}")

    j = int(np.argmin(np.abs(y[: ny // 2] * u_tau / nu - a.y_plus)))
    S = fsm_scales(case, load_bursts(a.cache), mean, j)
    f = Path(a.case) / "constant" / "fsmScales"
    f.write_text(
        f"// Integral scales at y+ = {y[j] * u_tau / nu:.0f} of {a.cache}, synthetic_inputs.py.\n"
        "// Rows x (Lagrangian time [s]), y, z (length [m]); columns u v w.\n"
        "L\n(\n" + "".join("    " + " ".join(f"{v:.6g}" for v in row) + "\n" for row in S)
        + ");\n")
    print("FSM scales in wall units: Tx+ " + " ".join(f"{v * u_tau ** 2 / nu:.1f}" for v in S[0])
          + ", Ly+ " + " ".join(f"{v * u_tau / nu:.0f}" for v in S[1])
          + ", Lz+ " + " ".join(f"{v * u_tau / nu:.0f}" for v in S[2]) + f" -> {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
