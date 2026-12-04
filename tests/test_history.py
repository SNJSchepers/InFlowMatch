"""The context a chain builds at inference must equal the one trained on."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from inflowmatch.history import History

ROOT = Path(__file__).resolve().parents[1]
_JOINT = ROOT / "train" / "train_ar.py"     # the training script of the AR model
_spec = importlib.util.spec_from_file_location("_joint", _JOINT)
pytestmark = pytest.mark.skipif(not _JOINT.exists(), reason="training scripts not in train/ yet")


def _joint():
    sys.path.insert(0, str(_JOINT.parent))   # the training scripts import train/common.py
    m = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = m              # dataclasses look their module up here
    _spec.loader.exec_module(m)
    return m


class _Norm:
    @staticmethod
    def forward(a): return np.asarray(a, dtype=np.float32)


class _Case:
    def __init__(self, U): self.U, self.norm = U, _Norm()


def test_chain_history_matches_training_windows():
    j = _joint()
    k, s = 4, 2
    U = np.random.default_rng(0).normal(size=(1, 20, 3, 5, 3)).astype(np.float32)
    case = _Case(U)
    for start in (0, 3):                       # chain starting at the burst start / later
        h = History(k, s)
        for n in range(start, 18):
            h.push(torch.from_numpy(U[0, n])[None])
            win = j.get_windows(case, np.array([[0, n]]), k, s, floors=np.array([start]))
            assert torch.equal(h.cond(), j.as_cond(win[:, 1:])), (start, n)
            assert torch.equal(win[0, 0], torch.from_numpy(U[0, n + 1]))


def test_single_plane_history_is_the_plane():
    x = torch.randn(2, 3, 5, 3)
    h = History(1, 1); h.push(torch.zeros_like(x)); h.push(x)
    assert torch.equal(h.cond(), x)
