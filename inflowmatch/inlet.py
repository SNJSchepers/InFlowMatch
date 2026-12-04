"""From generated planes to an OpenFOAM inlet, on the user's own mesh.

The generator works on its own wall-scaled grid.  The planes are interpolated
onto the face centres of the inlet patch of the user's mesh (bilinear in y,
periodic in z) and written as ``constant/boundaryData/<patch>`` exactly on
those points.  With ``mapMethod nearest`` in ``timeVaryingMappedFixedValue``,
every face then receives its own value, with no interpolation by OpenFOAM
(whose ``planarInterpolation`` misbehaves on strongly stretched grids).

The face centres are read from the ``0/C`` field that

    postProcess -func writeCellCentres -time 0

writes in the case, or from any (n, 3) array.  On a mesh built with the
generator's own recipe, each face centre lies midway between four grid points,
and the interpolation reduces to their average.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  written by InFlowMatch
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      binary;
    arch        "LSB;label=32;scalar=64";
    class       vectorField;
    object      {obj};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""


def read_face_centres(path, patch="inlet"):
    """Face centres (n, 3) of ``patch`` from an OpenFOAM ``C`` field, or a plain array file.

    ``path`` is the ``0/C`` file written by ``postProcess -func writeCellCentres``
    (ASCII or binary), a ``.npy`` file, or a text file with three columns.
    """
    path = Path(path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).reshape(-1, 3)
    raw = path.read_bytes()
    if b"FoamFile" not in raw[:4096]:
        return np.loadtxt(path, dtype=np.float64).reshape(-1, 3)
    bf = raw.find(b"boundaryField")
    if bf < 0:
        raise ValueError(f"{path}: no boundaryField")
    m = re.compile(rb"\b" + re.escape(patch.encode()) + rb"\s*\{").search(raw, bf)
    if m is None:
        raise ValueError(f"{path}: patch '{patch}' not found in boundaryField")
    v = re.compile(rb"value\s+nonuniform\s+List<vector>\s*(\d+)\s*\(").search(raw, m.end())
    if v is None:
        raise ValueError(f"{path}: patch '{patch}' has no nonuniform vector value")
    n = int(v.group(1))
    if re.search(rb"format\s+binary", raw[:4096]):
        return np.frombuffer(raw, dtype="<f8", count=3 * n, offset=v.end()).reshape(n, 3).copy()
    body = raw[v.end():]
    nums = re.findall(rb"[-+0-9.eE]+", body[: body.find(b";")])
    a = np.array(nums[: 3 * n], dtype=np.float64)
    if a.size != 3 * n:
        raise ValueError(f"{path}: expected {n} vectors, read {a.size / 3:g}")
    return a.reshape(n, 3)


class InletMap:
    """Bilinear map from the generator grid to a set of inlet face centres.

    Parameters
    ----------
    grid
        The generator grid (``InflowGenerator.grid``): y from 0 to 2h,
        z = 0, dz, ... with period ``grid.lz``.
    centres
        (n, 3) face centres of the inlet patch, in mesh coordinates.
    y0
        y of the lower wall in mesh coordinates.  Default: the face centres
        are taken to be symmetric about the channel centre, y0 = mid - h.
    z0
        Spanwise start of the inlet in mesh coordinates.  Default: the first
        face centre minus half the spanwise face spacing.  Statistically the
        spanwise origin does not matter (the flow is periodic and homogeneous in
        z); it only decides where the generator's grid points fall.
    """

    def __init__(self, grid, centres, y0=None, z0=None):
        c = np.asarray(centres, dtype=np.float64)
        self.centres = c
        y = np.asarray(grid.y, dtype=np.float64)
        if y0 is None:
            y0 = 0.5 * (c[:, 1].min() + c[:, 1].max()) - 0.5 * y[-1]
        if z0 is None:
            zs = np.sort(c[:, 2])
            gaps = np.diff(zs)
            gaps = gaps[gaps > 1e-9 * grid.lz]                # skip points sharing a z
            z0 = zs[0] - 0.5 * (gaps.min() if gaps.size else 0.0)
        self.y0, self.z0 = float(y0), float(z0)
        yr = c[:, 1] - y0
        tol = 1e-9 * y[-1]
        if yr.min() < -tol or yr.max() > y[-1] + tol:
            raise ValueError(
                f"face centres span y = {yr.min() + y0:.6g} .. {yr.max() + y0:.6g}, outside the "
                f"channel {y0:.6g} .. {y0 + y[-1]:.6g}: check --y0 and --h")
        span = np.ptp(c[:, 2])
        if span > grid.lz * (1 + 1e-6):
            raise ValueError(f"face centres span {span:.6g} m in z, more than Lz = {grid.lz:.6g} m")
        yr = np.clip(yr, 0.0, y[-1])
        self.iy = np.clip(np.searchsorted(y, yr, side="right") - 1, 0, len(y) - 2)
        self.wy = (yr - y[self.iy]) / (y[self.iy + 1] - y[self.iy])
        nz = len(grid.z)
        s = (c[:, 2] - z0) / grid.dz                     # wrap onto the periodic generator span
        self.iz = np.floor(s).astype(np.int64) % nz
        self.wz = s - np.floor(s)
        self.iz1 = (self.iz + 1) % nz

    def __call__(self, u):
        """Plane (ny, nz, 3) on the generator grid -> (n, 3) at the face centres."""
        iy, wy, iz, iz1, wz = self.iy, self.wy[:, None], self.iz, self.iz1, self.wz[:, None]
        lo = (1 - wz) * u[iy, iz] + wz * u[iy, iz1]
        hi = (1 - wz) * u[iy + 1, iz] + wz * u[iy + 1, iz1]
        return (1 - wy) * lo + wy * hi


def write_vectors(path, a, obj):
    """Write an (n, 3) array as a binary OpenFOAM vectorField."""
    a = np.ascontiguousarray(np.asarray(a).reshape(-1, 3), dtype="<f8")
    with open(path, "wb") as f:
        f.write(_HEADER.format(obj=obj).encode())
        f.write(f"{len(a)}\n(".encode())
        f.write(a.tobytes())
        f.write(b")\n")


class BoundaryDataWriter:
    """Writes ``boundaryData/<patch>``: the face centres once, then one ``<t>/U`` per plane."""

    def __init__(self, folder, inlet_map, dt):
        self.dir = Path(folder)
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f"{self.dir} exists and is not empty; move it away first")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.map, self.dt, self.k = inlet_map, dt, 0
        write_vectors(self.dir / "points", inlet_map.centres, "points")

    def write(self, u):
        name = f"{self.k * self.dt:.10g}"
        (self.dir / name).mkdir()
        write_vectors(self.dir / name / "U", self.map(u.astype(np.float64)), "U")
        self.k += 1
        return name
