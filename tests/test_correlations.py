"""Invariants of the analytic conditioning path.

The generator has to be drivable from ``h``, ``nu`` and ``U_bulk`` alone, so
these tests check the two things that would silently break that: the profile
law itself, and the guarantee that nothing on the analytic path smuggles a
measured quantity back in.
"""

from pathlib import Path

import numpy as np
import pytest

from inflowmatch import constants as C
from inflowmatch.cache import load_case
from inflowmatch.correlations import (CALIBRATED_LAW, MODIFIED_LAW, TEXTBOOK_LAW,
                                 MeanProfileLaw, dean_u_tau, mean_law_for_checkpoint,
                                 spalding_u_plus, spalding_y_plus)
from inflowmatch.datasets import Normalizer
from inflowmatch.grid import channel_grid
from inflowmatch.models import build_static_features


HAVE_CACHE = (Path(__file__).resolve().parents[1] / "cache").exists()


@pytest.fixture(scope="module")
def case():
    if not HAVE_CACHE:
        pytest.skip("LES cache not available (see train/)")
    return load_case("cache")


@pytest.fixture(scope="module")
def grid():
    """The U20 LES grid; without the data, the recipe that reproduces it exactly."""
    if HAVE_CACHE:
        return load_case("cache").grid
    return channel_grid(C.H, 3 * C.H, C.NU, 20.0)


# --------------------------------------------------------------- Spalding
def test_spalding_inverse_is_exact():
    y = np.logspace(-3, 3.5, 500)
    for kappa, B in ((0.41, 5.2), (0.449, 7.2), (0.384, 4.27)):
        u = spalding_u_plus(y, kappa, B)
        assert np.abs(spalding_y_plus(u, kappa, B) / y - 1.0).max() < 1e-10


def test_spalding_reproduces_both_asymptotes():
    """u+ = y+ in the viscous sublayer, log law far from the wall."""
    kappa, B = 0.41, 5.2
    y = np.array([1e-3, 1e-2, 0.1])
    assert np.allclose(spalding_u_plus(y, kappa, B), y, rtol=2e-3)
    y = np.array([300.0, 1000.0, 3000.0])
    log = np.log(y) / kappa + B
    assert np.abs(spalding_u_plus(y, kappa, B) / log - 1.0).max() < 0.02


def test_spalding_is_monotone_and_vanishes_at_the_wall():
    y = np.concatenate([[0.0], np.logspace(-4, 3.5, 400)])
    u = spalding_u_plus(y)
    assert u[0] == 0.0
    assert np.all(np.diff(u) > 0)


# --------------------------------------------------------- the profile law
def test_profile_is_symmetric_and_satisfies_no_slip(grid):
    """No-slip must stay exact by construction on the analytic path too."""
    prof = CALIBRATED_LAW.profile(grid, C.U_TAU, C.NU)
    assert prof.shape == (grid.ny, 3)
    assert prof[0, 0] == 0.0 and prof[-1, 0] == 0.0
    assert np.allclose(prof[:, 1:], 0.0)              # v and w have no mean
    assert np.allclose(prof[:, 0], prof[::-1, 0], atol=1e-6)


def test_u_tau_from_bulk_inverts_bulk(grid):
    """The solve is the exact inverse of the forward evaluation."""
    for u_bulk in (5.0, 20.0, 60.0):
        ut = CALIBRATED_LAW.u_tau_from_bulk(grid, u_bulk, C.NU)
        assert CALIBRATED_LAW.bulk(grid, ut, C.NU) == pytest.approx(u_bulk, rel=1e-9)


def test_calibrated_law_recovers_the_measured_u_tau(grid):
    """The headline claim: bulk velocity in, correct friction velocity out.

    This is what makes the tool usable without data, so it is asserted rather
    than merely reported.  The uncalibrated forms are checked to be worse, which
    is the reason the calibration step exists.
    """
    ut = CALIBRATED_LAW.u_tau_from_bulk(grid, C.U_BULK, C.NU)
    assert ut == pytest.approx(C.U_TAU, rel=0.005)

    textbook = TEXTBOOK_LAW.u_tau_from_bulk(grid, C.U_BULK, C.NU)
    assert abs(textbook / C.U_TAU - 1) > 0.02
    assert abs(dean_u_tau(C.U_BULK, C.H, C.NU) / C.U_TAU - 1) > 0.02


def test_calibration_recovers_the_shipped_constants(grid, case):
    """Refitting the data reproduces CALIBRATED_LAW, so the constants in the
    module are traceable to the record rather than hand-tuned."""
    mean_plus = np.asarray(case.U).mean(axis=(0, 2)) / C.U_TAU
    fitted = MeanProfileLaw.calibrate(grid, mean_plus, C.U_TAU, C.NU)
    assert fitted.kappa == pytest.approx(CALIBRATED_LAW.kappa, abs=5e-3)
    assert fitted.B == pytest.approx(CALIBRATED_LAW.B, abs=5e-2)
    assert fitted.pi_wake == pytest.approx(CALIBRATED_LAW.pi_wake, abs=5e-3)


def test_analytic_profile_tracks_the_measured_one(grid, case):
    """Quantifies the price of portability: what the network must absorb."""
    measured = np.asarray(case.U).mean(axis=(0, 2))[:, 0] / C.U_TAU
    analytic = CALIBRATED_LAW.profile(grid, C.U_TAU, C.NU)[:, 0]
    err = np.abs(analytic - measured)
    assert err.max() < 0.5                      # wall units
    assert err.max() / measured.max() < 0.02    # < 2% of the centreline velocity


# ------------------------------------------------------------- normaliser
def test_analytic_normalizer_round_trips(grid, case):
    norm = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=C.U_BULK)
    U = np.asarray(case.U[:4])
    back = norm.inverse(norm.forward(U))
    assert np.abs(back - U).max() < 1e-4        # float32 through a ~20 m/s field
    assert np.all(back[:, 0] == 0.0) and np.all(back[:, -1] == 0.0)


def test_analytic_normalizer_needs_no_measurement(grid):
    """u_tau and the mean profile must depend only on (h, nu, U_bulk).

    A different bulk velocity has to move them; if it does not, something is
    reading a cached measurement instead of the law.
    """
    a = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=20.0)
    b = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=10.0)
    assert b.u_tau < a.u_tau
    assert 0.4 < b.u_tau / a.u_tau < 0.6        # roughly linear, sub-linear in Re
    assert not np.allclose(a.mean_plus, b.mean_plus)
    assert "analytic" in a.mean_source


def test_static_features_carry_no_measured_quantity(grid):
    """The conditioning built at 10 m/s must differ from the one at 20 m/s.

    grid.d_plus is tied to the single measured u_tau in constants.py; passing
    the normaliser's own d_plus is what keeps the analytic path self-contained,
    and this test fails if that argument is ever dropped.
    """
    feats = []
    for u_bulk in (10.0, 20.0):
        n = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=u_bulk)
        feats.append(build_static_features(grid, n.mean_plus, interior=n.interior,
                                           d_plus=n.d_plus()))
    assert feats[0].shape == (3, grid.ny - 2, 1)
    assert not np.allclose(feats[0][1], feats[1][1])     # log(d+) channel moved


def test_rms_features_are_off_by_default(grid):
    """Reproducing the rms profile is the experiment; it must not be an input
    unless explicitly asked for."""
    n = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=C.U_BULK)
    plain = build_static_features(grid, n.mean_plus, interior=n.interior)
    rms = np.ones((grid.ny, 3), dtype=np.float32)
    with_rms = build_static_features(grid, n.mean_plus, rms, interior=n.interior)
    assert plain.shape[0] == 3
    assert with_rms.shape[0] == 6


def test_re_tau_feature_is_optional_and_constant(grid):
    n = Normalizer.from_law(grid, CALIBRATED_LAW, u_bulk=C.U_BULK)
    f = build_static_features(grid, n.mean_plus, interior=n.interior,
                              re_tau=512.0, d_plus=n.d_plus())
    assert f.shape[0] == 4
    assert np.allclose(f[-1], f[-1].flat[0])


# ------------------------------------------------------ modified log-wake
def test_modified_law_is_flat_at_the_centreline():
    """The centre term cancels the log slope at eta = 1; the plain law has a cusp.

    Not to machine zero: Spalding's law is not exactly logarithmic at d+ ~ 600,
    so ~2% of the slope remains (0.05 against 2.1 in u+ per unit eta).
    """
    re_tau = 584.0
    eta = np.array([1.0 - 1e-6, 1.0])

    def slope(law):
        u = law.u_plus(eta * re_tau, eta)
        return (u[1] - u[0]) / 1e-6                       # du+/deta at the centre

    assert slope(CALIBRATED_LAW) > 1.5
    assert abs(slope(MODIFIED_LAW)) < 0.05 * slope(CALIBRATED_LAW)


def test_modified_law_keeps_no_slip_and_bulk(grid):
    ut = MODIFIED_LAW.u_tau_from_bulk(grid, C.U_BULK, C.NU)
    prof = MODIFIED_LAW.profile(grid, ut, C.NU)[:, 0]
    assert prof[0] == 0.0 and prof[-1] == 0.0
    assert MODIFIED_LAW.bulk(grid, ut, C.NU) == pytest.approx(C.U_BULK, rel=1e-9)
    assert abs(ut / C.U_TAU - 1) < 0.005          # fitted here: u_tau to 0.5%


def test_checkpoints_without_a_law_default_to_calibrated():
    assert mean_law_for_checkpoint({}) is CALIBRATED_LAW
    assert mean_law_for_checkpoint({"mean_law": "modified"}) is MODIFIED_LAW
