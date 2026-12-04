"""Physics and plumbing invariants of the data pipeline.

These assert *physics*, not ML metrics.  They are the things that would
otherwise break silently six months from now.

    python -m pytest tests/ -v          (or simply: python tests/test_data_pipeline.py)
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inflowmatch.evaluation import metrics as M
from inflowmatch import constants as C
from inflowmatch.cache import load_case

CACHE = ROOT / "cache"
pytestmark = pytest.mark.skipif(
    not (CACHE / "meta.json").exists(),
    reason="LES cache not available (see train/)",
)


@pytest.fixture(scope="module")
def case():
    return load_case(CACHE)


# --------------------------------------------------------------------- geometry
def test_grid_is_tensor_product(case):
    g = case.grid
    # Shapes come from the data, not from a hard-wired grid: what must hold on
    # any dataset is the structure.
    assert g.ny * g.nz_full == C.N_POINTS
    assert g.nz == g.nz_full - 1          # seam duplicate folded away


def test_spanwise_spacing_uniform(case):
    dz = np.diff(case.grid.z)
    assert np.allclose(dz, dz[0], rtol=1e-9)


def test_span_period_uses_nz_not_endpoint(case):
    """``lz`` must be ``nz*dz``; using ``z[-1]-z[0]`` would lose one cell."""
    g = case.grid
    assert g.lz == pytest.approx(C.LZ, rel=1e-9)
    assert g.lz > g.z[-1] - g.z[0]


def test_wall_normal_grid_symmetric(case):
    y = case.grid.y
    assert np.allclose(y, y[-1] - y[::-1], atol=1e-12)




def test_permutation_is_a_bijection(case):
    g = case.grid
    assert np.array_equal(np.sort(g.perm), np.arange(C.N_POINTS))
    assert np.array_equal(g.perm[g.inv_perm], np.arange(C.N_POINTS))


# ------------------------------------------------------------------- physics
def test_no_slip_is_exact(case):
    U = case.U[::100]
    assert np.abs(U[:, 0]).max() < 1e-10
    assert np.abs(U[:, -1]).max() < 1e-10


def test_bulk_velocity(case):
    mean_u = case.U[::10].mean(axis=(0, 2), dtype=np.float64)[:, 0]
    assert case.grid.bulk_average(mean_u) == pytest.approx(C.U_BULK, abs=0.05)


def test_friction_velocity_matches_constants(case):
    mean_u = case.U.mean(axis=(0, 2), dtype=np.float64)[:, 0]
    ut = M.friction_velocity(mean_u, case.grid.y, C.NU)
    assert ut["u_tau"] == pytest.approx(C.U_TAU, rel=C.U_TAU_TOL)
    assert ut["wall_asymmetry"] < 0.01


def test_viscous_sublayer_is_linear(case):
    """u+ = y+ for y+ < 5 -- the most basic wall-turbulence sanity check."""
    mean_u = case.U.mean(axis=(0, 2), dtype=np.float64)[:, 0]
    d_plus = case.grid.d_plus
    sub = (d_plus > 0) & (d_plus < 5)
    u_plus = mean_u / C.U_TAU
    assert np.abs(u_plus[sub] - d_plus[sub]).max() / d_plus[sub].max() < 0.05


def test_peak_urms_matches_dns(case):
    prof = M.compute_profiles(case.U[::4], case.grid, u_tau=C.U_TAU, nu=C.NU)
    peak, y_at = prof.peak_urms()
    assert 2.4 < peak < 3.0          # DNS Re_tau 543 gives 2.77
    assert 10 < y_at < 20            # buffer layer


def test_spectra_satisfy_parseval(case):
    """sum_k E(k) must equal the variance, or every spectral plot is misnormalised."""
    g = case.grid
    idx = [8, 20, 80]
    prof = M.compute_profiles(case.U[::8], g, u_tau=C.U_TAU, nu=C.NU)
    spec = M.spanwise_spectra(case.U[::8], g, idx, mean=prof.mean)
    for i, j in enumerate(idx):
        for c in range(3):
            assert spec["variance"][i, c] == pytest.approx(
                prof.rms[j, c] ** 2, rel=1e-6
            )


def test_reynolds_stress_sign(case):
    """<u'v'> must be negative near the lower wall: momentum goes toward it."""
    prof = M.compute_profiles(case.U[::8], case.grid, u_tau=C.U_TAU, nu=C.NU)
    j = int(np.argmin(np.abs(case.grid.d_plus[:80] - 50)))
    assert prof.uv[j] < 0


def test_total_stress_balance(case):
    prof = M.compute_profiles(case.U[::4], case.grid, u_tau=C.U_TAU, nu=C.NU)
    bal = M.total_stress_balance(prof, h=C.H)
    # A wall-resolved LES sits a few percent low (missing subgrid stress).
    assert bal["mean_rel_error"] < 0.10


def test_quadrants_dominated_by_ejections_and_sweeps(case):
    """Ejections (Q2) and sweeps (Q4) must carry most of the momentum flux.

    Fractions are signed: Q2 and Q4 are negative because they transport
    momentum toward the wall.  Uncorrelated noise would give |Q2|+|Q4| ~ 0.5
    (all four quadrants equal); real wall turbulence gives ~0.87.
    """
    q = M.quadrant_analysis(case.U[::8], case.grid, 8, C.U_TAU)
    q2, q4 = q["stress_fraction"][1], q["stress_fraction"][3]
    assert q2 < 0 and q4 < 0
    assert 0.75 < abs(q2) + abs(q4) < 0.95
    assert q["net_stress_plus"] < 0


def test_seam_has_no_kink(case):
    """Dropping one spanwise plane must leave a clean periodic seam."""
    seam = M.seam_continuity(case.U[::4], case.grid, 8)
    assert abs(seam["wrap_zscore"]) < 3.0
    assert 0.5 < seam["last_plane_variance_rel"] < 1.5


# ---------------------------------------------------------------- symmetries
def test_wall_normal_reflection_is_a_symmetry(case):
    """y -> 2h-y with v -> -v must preserve the statistics.

    Verified within the sampling error implied by ~128 independent snapshots.
    """
    prof = M.compute_profiles(case.U[::4], case.grid, u_tau=C.U_TAU, nu=C.NU)
    for c, anti in ((0, False), (1, True), (2, False)):
        r = prof.rms_plus[:, c]
        assert np.abs(r - r[::-1]).max() / r.mean() < 0.20
    mean_u = prof.mean_plus[:, 0]
    assert np.abs(mean_u - mean_u[::-1]).max() < 0.15    # in u_tau units


def test_augmentation_preserves_statistics(case):
    """Spanwise roll and reflection must not change any one-point statistic."""
    g = case.grid
    U = np.asarray(case.U[::16], dtype=np.float64)
    base = M.compute_profiles(U, g, u_tau=C.U_TAU, nu=C.NU)

    rolled = np.roll(U, 37, axis=2)
    p_roll = M.compute_profiles(rolled, g, u_tau=C.U_TAU, nu=C.NU)
    assert np.allclose(p_roll.rms, base.rms, rtol=1e-10)
    assert np.allclose(p_roll.uv, base.uv, rtol=1e-10)

    flipped = U[:, :, ::-1, :].copy()
    flipped[..., 2] *= -1.0
    p_flip = M.compute_profiles(flipped, g, u_tau=C.U_TAU, nu=C.NU)
    assert np.allclose(p_flip.rms, base.rms, rtol=1e-10)
    assert np.allclose(p_flip.uv, base.uv, rtol=1e-10)


def test_wall_reflection_maps_fields_correctly(case):
    """The y-flip must also negate v, or it is not the physical symmetry."""
    g = case.grid
    U = np.asarray(case.U[:16], dtype=np.float64)
    flipped = U[:, ::-1, :, :].copy()
    flipped[..., 1] *= -1.0
    p0 = M.compute_profiles(U, g, u_tau=C.U_TAU, nu=C.NU)
    p1 = M.compute_profiles(flipped, g, u_tau=C.U_TAU, nu=C.NU)
    # <u'v'> is antisymmetric under this map.
    assert np.allclose(p1.uv, -p0.uv[::-1], rtol=1e-10, atol=1e-14)


# ------------------------------------------------------------ split integrity
def test_train_val_split_is_purged():
    """Random splitting leaks: neighbouring snapshots are ~99% correlated."""
    from inflowmatch.datasets import make_split

    split = make_split(n_snapshots=1801, train_fraction=0.78)
    assert split.train_end + split.purge <= split.val_start
    assert split.purge >= C.DECORRELATION_SNAPSHOTS
    assert set(split.train_indices).isdisjoint(set(split.val_indices))
    gap = split.val_start - split.train_end
    assert gap >= C.DECORRELATION_SNAPSHOTS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "--no-header", "-x"]))
