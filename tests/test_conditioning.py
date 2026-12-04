"""Conditioning of the released models (inflowmatch.conditioning)."""
import numpy as np
import pytest
import torch

from inflowmatch.conditioning import RE_TRAIN_MAX, hybrid_rms_law, static_for
from inflowmatch.correlations import RMS_LAW_RE, mean_law_for_checkpoint
from inflowmatch.datasets import Normalizer
from inflowmatch.generate import DEFAULT_AR, DEFAULT_PLANE
from inflowmatch.grid import channel_grid


@pytest.mark.parametrize("path", [DEFAULT_PLANE, DEFAULT_AR])
def test_only_re_tau_matters(path):
    """Air and water at the same U_b h / nu get identical model inputs."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    law = mean_law_for_checkpoint(ck)
    st = []
    for ub, h, nu in [(20.0, 0.00875, 1.569e-5), (20.0 * 0.00875 / 1.569e-5 * 1e-6 / 0.05, 0.05, 1e-6)]:
        g = channel_grid(h, 3 * h, nu, ub)
        n = Normalizer.from_law(g, law, u_bulk=ub, nu=nu)
        st.append(static_for(ck, g, n, "cpu", rms_law=hybrid_rms_law(n.u_tau * h / nu)).numpy())
    assert st[0].shape == st[1].shape
    np.testing.assert_allclose(st[0], st[1], rtol=1e-6, atol=1e-6)


def test_hybrid_law_is_the_trained_law_in_range_and_continuous():
    for re in (317.0, 584.0, RE_TRAIN_MAX):
        a, b = hybrid_rms_law(re), RMS_LAW_RE.at(re)
        assert a.a == b.a and a.y_peak == b.y_peak
    lo, hi = hybrid_rms_law(RE_TRAIN_MAX), hybrid_rms_law(RE_TRAIN_MAX * (1 + 1e-9))
    np.testing.assert_allclose(lo.a, hi.a, rtol=1e-6)
    np.testing.assert_allclose(lo.y_peak, hi.y_peak, rtol=1e-6)
