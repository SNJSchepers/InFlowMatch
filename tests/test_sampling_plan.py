"""Invariants of the sampling design.

These are arithmetic guarantees, not statistics: a burst layout that overlaps,
or a write interval that is not a whole multiple of the solver's stored time
step, produces a corrupt or pathologically slow run.
"""

import numpy as np
import pytest

from inflowmatch import sampling_plan as SP


@pytest.fixture
def case():
    return SP.reference_case()


def test_t_eddy_is_h_over_utau(case):
    assert case.t_eddy == pytest.approx(case.h / case.u_tau)
    assert case.t_eddy / case.t_nu == pytest.approx(case.re_tau, rel=1e-9)


def test_write_intervals_are_multiples_of_the_solver_quantum(case):
    for tau in (3.1e-4, 3.75e-4, 4.0e-4, 1.7e-3):
        plan = SP.plan_campaign(case, tau)
        ratio = plan.dt_sparse / case.dt_solver
        assert ratio == pytest.approx(round(ratio), abs=1e-9)
        assert plan.dt_sparse >= tau


def test_bursts_do_not_overlap_and_fit_in_the_run(case):
    plan = SP.plan_campaign(case, 4.0e-4, n_independent=2000,
                            n_bursts=40, burst_len=128)
    assert plan.burst_spacing > plan.burst_duration
    last_end = (plan.n_bursts - 1) * plan.burst_spacing + plan.burst_duration
    assert last_end <= plan.total_time + 1e-12


def test_bursts_stay_independent_when_they_drive_the_run_length(case):
    """Asking for many bursts and few samples must lengthen the run, not
    squeeze the bursts together."""
    plan = SP.plan_campaign(case, 4.0e-4, n_independent=10,
                            n_bursts=40, burst_len=128,
                            burst_independence=2.0)
    assert plan.burst_spacing >= 2.0 * case.t_eddy - case.dt_solver
    assert plan.total_time > 10 * plan.dt_sparse


def test_emitted_dict_has_one_entry_per_burst_with_ordered_windows(case):
    plan = SP.plan_campaign(case, 4.0e-4, n_bursts=8, burst_len=64)
    text = SP.burst_functions_text(plan)
    assert text.count("writeControl") == plan.n_bursts
    starts = [float(l.split()[1].rstrip(";"))
              for l in text.splitlines() if "timeStart" in l]
    ends = [float(l.split()[1].rstrip(";"))
            for l in text.splitlines() if "timeEnd" in l]
    assert starts == sorted(starts)
    # every burst window closes before the next opens ...
    assert all(e < s for e, s in zip(ends, starts[1:]))
    # ... and is long enough to keep its last write, but not the next one.
    for s, e in zip(starts, ends):
        n = int(np.floor((e - s) / plan.dt_dense)) + 1
        assert n == plan.burst_len


def test_decorrelation_of_white_noise_is_one_lag():
    rng = np.random.default_rng(0)
    U = rng.standard_normal((4000, 3, 8, 3))
    d = SP.measure_decorrelation(U, dt=1.0, y_index=1, component=0)
    assert d.lag_1e == 1
    assert d.t_int < 2.0


def test_decorrelation_recovers_a_known_exponential():
    """An AR(1) with correlation time T has R = exp(-k/T): 1/e at lag T."""
    rng = np.random.default_rng(1)
    T, n = 20.0, 60000
    a = np.exp(-1.0 / T)
    x = np.zeros((n, 64))
    for k in range(1, n):
        x[k] = a * x[k - 1] + np.sqrt(1 - a * a) * rng.standard_normal(64)
    U = x[:, None, :, None] * np.ones((1, 3, 1, 3))
    d = SP.measure_decorrelation(U, dt=1.0, y_index=1, component=0, max_lag=400)
    assert d.lag_1e == pytest.approx(T, rel=0.15)
    assert d.t_int == pytest.approx(T, rel=0.25)
