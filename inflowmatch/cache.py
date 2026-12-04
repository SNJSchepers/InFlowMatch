"""One-time conversion of the sampled LES planes into a fast array cache.

Each case is stored as ``.npy`` arrays opened with ``mmap_mode='r'``: zero-copy,
page-cached random access with no library in the call path.  :func:`load_case`
and :func:`load_bursts` are the only entry points the training code uses.

The cache stores **raw SI velocities, losslessly**.  Normalisation by ``u_tau``
is done on the fly, so the cache is not tied to any choice of ``u_tau``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import constants as C
from .grid import Grid
from .io_openfoam import list_time_dirs, read_vector_field

__all__ = ["Case", "BurstCase", "convert", "convert_bursts", "load_case",
           "load_bursts"]

CACHE_VERSION = 1


@dataclass
class Case:
    """A converted dataset: the velocity array plus its geometry and metadata."""

    U: np.ndarray        #: (n_snap, ny, nz, 3) float32, SI m/s, tensor order
    grid: Grid
    times: np.ndarray    #: (n_snap,) simulation times [s]
    meta: dict

    @property
    def n_snapshots(self) -> int:
        return self.U.shape[0]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        gb = self.U.nbytes / 1024**3
        return (f"<Case {self.n_snapshots} snapshots of "
                f"{self.grid.ny}x{self.grid.nz}, {gb:.2f} GB>")


def convert(
    patch_dir: str | Path,
    cache_dir: str | Path,
    field: str = "U",
    verbose: bool = True,
    u_bulk_expected: float | None = None,
    dt_rtol: float = 1e-9,
) -> Case:
    """Convert an OpenFOAM ``boundaryData`` patch directory into the array cache.

    Every structural assumption this project relies on is asserted here, once,
    so that downstream code may take the tensor layout for granted.
    """
    patch_dir, cache_dir = Path(patch_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid.from_points_file(patch_dir / "points")
    time_dirs = list_time_dirs(patch_dir)
    n_snap = len(time_dirs)
    if n_snap == 0:
        raise RuntimeError(f"no time directories found in {patch_dir}")

    if verbose:
        print(f"[convert] {patch_dir}")
        print(grid.describe())
        print(f"  snapshots  : {n_snap}")

    times = np.array([t for t, _ in time_dirs])
    dt = np.diff(times)
    # dt_rtol > 0 is for records stitched from restarted runs (30 m/s, 1.5h):
    # one interval at each run switch is off the grid.  Harmless on the sparse
    # stream, whose samples are one decorrelation time apart anyway.
    dt = np.full_like(dt, np.median(dt)) if dt_rtol > 1e-9 else dt
    if not np.allclose(np.diff(times), dt[0], rtol=dt_rtol):
        raise ValueError("snapshot times are not uniformly spaced")

    out_path = cache_dir / f"{field}_raw.npy"
    U = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32,
        shape=(n_snap, grid.ny, grid.nz, 3),
    )

    t0 = time.time()
    for i, (_, tdir) in enumerate(time_dirs):
        flat = read_vector_field(tdir / field)
        if flat.shape[0] != grid.ny * grid.nz_full:
            raise ValueError(f"{tdir/field}: expected {grid.ny*grid.nz_full} points, "
                             f"got {flat.shape[0]}")
        U[i] = grid.to_tensor(flat)
        if verbose and (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"    {i+1:5d}/{n_snap}  ({rate:5.1f} files/s, "
                  f"eta {(n_snap-i-1)/rate:5.1f}s)")
    U.flush()
    elapsed = time.time() - t0
    if verbose:
        print(f"  converted in {elapsed:.1f}s  ->  {out_path} "
              f"({U.nbytes/1024**3:.2f} GB)")

    _verify(U, grid, verbose=verbose, u_bulk_expected=u_bulk_expected)

    grid.save(cache_dir / "grid.npz")
    np.save(cache_dir / "times.npy", times)
    meta = {
        "cache_version": CACHE_VERSION,
        "source": str(patch_dir),
        "field": field,
        "n_snapshots": int(n_snap),
        "ny": int(grid.ny), "nz": int(grid.nz), "nz_full": int(grid.nz_full),
        "dt": float(dt[0]),
        "t_start": float(times[0]), "t_end": float(times[-1]),
        "nu": C.NU, "h": float(grid.y[-1]) / 2.0,   # this case, not C.H
        "convert_seconds": round(elapsed, 1),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    return Case(U=U, grid=grid, times=times, meta=meta)


def _verify(U: np.ndarray, grid: Grid, verbose: bool = True,
            u_bulk_expected: float | None = None) -> None:
    """Assert the physical invariants the rest of the project assumes."""
    wall_max = max(np.abs(U[:, 0]).max(), np.abs(U[:, -1]).max())
    if wall_max > 1e-10:
        raise ValueError(f"no-slip violated in the source data: max |U| at wall = {wall_max:.3e}")

    mean_u = U[..., 0].mean(axis=(0, 2))          # time+span mean of streamwise
    u_bulk = grid.bulk_average(mean_u)
    # The expected value has to be passed for any case that is not the 20 m/s
    # one -- C.U_BULK describes the reference case, not every dataset.
    target = C.U_BULK if u_bulk_expected is None else u_bulk_expected
    if abs(u_bulk - target) > 0.05:
        raise ValueError(f"bulk velocity {u_bulk:.4f} m/s deviates from {target}")

    if verbose:
        print(f"  checks     : no-slip exact (max |U|_wall = {wall_max:.2e}), "
              f"bulk = {u_bulk:.4f} m/s")


def load_case(cache_dir: str | Path, field: str = "U", mmap: bool = True) -> Case:
    """Load a converted case.  This is the only entry point training code should use."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta.json").read_text())
    U = np.load(cache_dir / f"{field}_raw.npy", mmap_mode="r" if mmap else None)
    return Case(
        U=U,
        grid=Grid.load(cache_dir / "grid.npz"),
        times=np.load(cache_dir / "times.npy"),
        meta=meta,
    )

# --------------------------------------------------------------------------- #
#  The burst stream (training data of the autoregressive model)
# --------------------------------------------------------------------------- #
@dataclass
class BurstCase:
    """The dense stream: ``n_bursts`` short, time-resolved sequences.

    Deliberately a separate type from :class:`Case` rather than a
    ``(n, ny, nz, 3)`` array with a burst index bolted on.  The two streams
    answer different questions and have incompatible notions of "a sample":

    * ``Case`` -- 2302 snapshots one decorrelation time apart.  Every snapshot
      is an independent realisation, so ``n_snapshots`` *is* the sample size.
    * ``BurstCase`` -- 80 bursts of 62 frames at 22 us.  A burst spans 1.36 ms
      = 0.16 T_eddy, so the large scales are one frozen state *within* a burst:
      sliding a training window along a burst gives correlated views of that
      state, not new samples of it.  **The independent-sample budget is
      ``n_bursts``, 80 -- not ``n_bursts * n_frames``, 4960.**

    Confusing the two would quote 8x too-narrow error bars on every statistic
    the time model is judged by (sqrt(2/80) = 16%, not sqrt(2/4960) = 2%), so
    the distinction is enforced by the type rather than left to a comment.
    """

    U: np.ndarray        #: (n_bursts, n_frames, ny, nz, 3) float32, SI m/s
    grid: Grid
    t0: np.ndarray       #: (n_bursts,) simulation time of each burst's frame 0 [s]
    meta: dict

    @property
    def n_bursts(self) -> int:
        return self.U.shape[0]

    @property
    def n_frames(self) -> int:
        return self.U.shape[1]

    @property
    def dt(self) -> float:
        return float(self.meta["dt"])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        gb = self.U.nbytes / 1024**3
        return (f"<BurstCase {self.n_bursts} x {self.n_frames} frames of "
                f"{self.grid.ny}x{self.grid.nz}, {gb:.2f} GB>")


def convert_bursts(
    root: str | Path,
    cache_dir: str | Path,
    pattern: str = "burst",
    field: str = "U",
    n_frames: int | None = None,
    verbose: bool = True,
    u_bulk_expected: float | None = None,
) -> BurstCase:
    """Convert ``<root>/burst*/inlet`` into one ``(n_bursts, n_frames, ...)`` array.

    Two pieces of data hygiene, both measured on the training data rather
    than assumed:

    **The first frame of every burst is dropped.**  In 20 of the 80 bursts the
    interval between frames 0 and 1 differs from 22 us by up to 6.9%: the
    sampler's first write lands on whatever step the solver happened to be at.
    After dropping frame 0 the remaining intervals are uniform to 5e-12
    relative.  A time model trained on a non-uniform grid would be learning a
    dt that varies from sample to sample -- silently, since nothing downstream
    inspects the timestamps.

    **All 80 bursts are kept, at the cost of two frames.**  ``burst000`` has 63
    frames where the rest have 64, so after dropping frame 0 the common length
    is 62.  The alternative -- keeping 63 frames and discarding ``burst000`` --
    trades an independent realisation for one frame of window, and realisations
    are the scarce resource here (80 of them, 16% error bars) while 62 frames
    is already 4.1 decorrelation times.
    """
    root, cache_dir = Path(root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    burst_dirs = sorted(d for d in root.iterdir()
                        if d.is_dir() and d.name.startswith(pattern))
    if not burst_dirs:
        raise FileNotFoundError(f"no '{pattern}*' directories under {root}")

    patches = [d / "inlet" for d in burst_dirs]
    grid = Grid.from_points_file(patches[0] / "points")
    if verbose:
        print(f"[convert_bursts] {root}")
        print(grid.describe())

    # --- lay out the time axis, dropping frame 0 of each burst ---------------
    # list_time_dirs() scans the directory, so it is called exactly once per
    # burst and the (time -> path) pairs are kept.  Looking a path up per frame
    # instead would rescan 80 x 62 times over a slow filesystem.
    per_burst = [list_time_dirs(p)[1:] for p in patches]   # [1:] drops frame 0
    common = min(len(t) for t in per_burst)
    n_frames = common if n_frames is None else min(n_frames, common)

    steps = np.concatenate([np.diff([t for t, _ in b[:n_frames]])
                            for b in per_burst])
    dt = float(np.median(steps))
    spread = float(np.ptp(steps) / dt)
    if spread > 1e-6:
        raise ValueError(
            f"burst frames are not uniformly spaced after dropping frame 0: "
            f"spread {spread:.2e} of dt={dt:.3e}"
        )

    if verbose:
        print(f"  bursts     : {len(patches)}")
        print(f"  frames     : {n_frames} per burst at dt = {dt*1e6:.2f} us"
              f"   (span {n_frames*dt*1e3:.3f} ms"
              f" = {n_frames*dt/C.DECORRELATION_TIME:.1f} tau"
              f" = {n_frames*dt/C.T_EDDY:.3f} T_eddy)")
        print("  dropped    : frame 0 of every burst (off-grid solver write)"
              + (f", and {common-n_frames} trailing frames" if n_frames < common else ""))

    out_path = cache_dir / f"{field}_bursts.npy"
    U = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32,
        shape=(len(patches), n_frames, grid.ny, grid.nz, 3),
    )

    t0 = np.zeros(len(patches))
    tic = time.time()
    for i, frames in enumerate(per_burst):
        t0[i] = frames[0][0]
        for j, (_, tdir) in enumerate(frames[:n_frames]):
            U[i, j] = grid.to_tensor(read_vector_field(tdir / field))
        if verbose and (i + 1) % 10 == 0:
            rate = (i + 1) / (time.time() - tic)
            print(f"    {i+1:3d}/{len(patches)}  ({rate:.1f} bursts/s, "
                  f"eta {(len(patches)-i-1)/rate:5.1f}s)")
    U.flush()
    elapsed = time.time() - tic

    if verbose:
        print(f"  converted in {elapsed:.1f}s  ->  {out_path} "
              f"({U.nbytes/1024**3:.2f} GB)")

    _verify(U.reshape(-1, grid.ny, grid.nz, 3), grid, verbose=verbose,
            u_bulk_expected=u_bulk_expected)

    grid.save(cache_dir / "grid.npz")
    np.save(cache_dir / "burst_t0.npy", t0)
    meta = {
        "cache_version": CACHE_VERSION,
        "source": str(root),
        "field": field,
        "n_bursts": int(len(patches)),
        "n_frames": int(n_frames),
        "ny": int(grid.ny), "nz": int(grid.nz), "nz_full": int(grid.nz_full),
        "dt": dt,
        "nu": C.NU, "h": float(grid.y[-1]) / 2.0,   # this case, not C.H
        "convert_seconds": round(elapsed, 1),
    }
    (cache_dir / "meta_bursts.json").write_text(json.dumps(meta, indent=2))
    return BurstCase(U=U, grid=grid, t0=t0, meta=meta)


def load_bursts(cache_dir: str | Path, field: str = "U",
                mmap: bool = True) -> BurstCase:
    """Load a converted burst stream."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / "meta_bursts.json").read_text())
    U = np.load(cache_dir / f"{field}_bursts.npy",
                mmap_mode="r" if mmap else None)
    return BurstCase(U=U, grid=Grid.load(cache_dir / "grid.npz"),
                     t0=np.load(cache_dir / "burst_t0.npy"), meta=meta)
