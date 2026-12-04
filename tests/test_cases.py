"""The case templates reproduce the training LES: mesh and write intervals."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cases"))
from channel import Channel  # noqa: E402

from inflowmatch.grid import channel_grid

NU = 1.569e-5
# (U_b, h): grid (ny, nz) and (dense, sparse) intervals of the five training caches
TRAINING = [
    (20.0, 0.00875, (243, 181), (22e-6, 330e-6)),
    (10.0, 0.00875, (133, 98), (76e-6, 1140e-6)),
    (30.0, 0.00875, (347, 259), (11e-6, 165e-6)),
    (20.0, 0.0058335, (171, 127), (20e-6, 300e-6)),
    (20.0, 0.013125, (347, 259), (25e-6, 375e-6)),
]


@pytest.mark.parametrize("ub,h,shape,dts", TRAINING)
def test_training_cases(ub, h, shape, dts):
    c = Channel(ub, NU, h, 6.0, 3.0)
    assert (2 * c.n + 1, c.nz) == shape
    assert c.dt_dense == pytest.approx(dts[0], rel=1e-9)
    assert c.dt_sparse == pytest.approx(dts[1], rel=1e-9)


@pytest.mark.parametrize("ub,h", [(t[0], t[1]) for t in TRAINING] + [(5.0, 0.05)])
def test_same_mesh_as_generator(ub, h):
    """The case mesh is the generator's grid: same vertex heights, same span."""
    c = Channel(ub, NU, h, 6.0, 3.0)
    g = channel_grid(h, 3.0 * h, NU, ub)
    assert len(g.y) == 2 * c.n + 1 and len(g.z) == c.nz
    q = c.grading ** (1.0 / (c.n - 1))
    y = np.concatenate([[0.0], np.cumsum(c.dy1 * q ** np.arange(c.n))])
    y = y * h / y[-1]                                     # blockMesh scales to the block
    np.testing.assert_allclose(g.y[: c.n + 1], y, rtol=0, atol=1e-6 * h)
