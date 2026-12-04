"""The burst data the autoregressive model is trained on, and its augmentation."""
from pathlib import Path

import numpy as np
import pytest
import torch

from inflowmatch import constants as C
from inflowmatch.cache import load_bursts
from inflowmatch.datasets import augment_batch, make_burst_split

CACHE = Path(__file__).resolve().parents[1] / "cache"
needs_bursts = pytest.mark.skipif(not (CACHE / "meta_bursts.json").exists(),
                                  reason="burst cache not available (see train/)")


def test_augmentation_preserves_energy():
    """The group acts by permutation and sign flip, so the second moment is kept exactly.

    Asserted on ``mean(x**2)`` rather than ``std``: negating ``v`` on a random
    subset of the batch changes the mean, so ``std`` is only approximately kept.
    """
    x = torch.randn(64, 9, 11, 3)
    a = augment_batch(x)
    assert a.shape == x.shape
    for c in range(3):
        assert (a[..., c] ** 2).mean().item() == pytest.approx(
            (x[..., c] ** 2).mean().item(), rel=1e-6)


@needs_bursts
def test_burst_split_is_over_bursts_not_frames():
    """Frames 22 us apart correlate at 0.98; splitting on them would leak."""
    s = make_burst_split(80)
    assert set(s.train_bursts).isdisjoint(s.val_bursts)
    assert s.val_start - s.train_end == s.purge >= 1


@needs_bursts
def test_burst_frames_are_uniformly_spaced():
    case = load_bursts(CACHE)
    assert case.dt == pytest.approx(2.2e-5, rel=1e-6)


@needs_bursts
def test_bursts_reproduce_the_sparse_stream_statistics():
    """Two independently sampled streams of one flow must agree."""
    case = load_bursts(CACHE)
    U = np.asarray(case.U[::8]).reshape(-1, case.grid.ny, case.grid.nz, 3)
    m = U.mean(axis=(0, 2))
    prof = np.sqrt(((U - m[None, :, None, :]) ** 2).mean(axis=(0, 2)))
    peak = prof[: case.grid.ny // 2, 0].max() / C.U_TAU
    assert peak == pytest.approx(2.66, abs=0.15)
    assert case.grid.bulk_average(m[:, 0]) == pytest.approx(C.U_BULK, abs=0.05)


@needs_bursts
def test_no_slip_is_exact_in_every_burst_frame():
    case = load_bursts(CACHE)
    U = np.asarray(case.U[::16])
    assert np.abs(U[:, :, 0]).max() < 1e-10
    assert np.abs(U[:, :, -1]).max() < 1e-10
