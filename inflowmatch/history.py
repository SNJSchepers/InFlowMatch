"""Past-plane context for the autoregressive increment model.

A model conditioned on one plane 22 us back sees ~30 wall units of upstream
flow (Taylor), too little to know which sharp structures are about to arrive.
With ``k`` planes ``stride`` LES steps apart it sees
``(k-1)*stride`` steps further upstream.

The conditioning is the ``k`` planes concatenated on the component axis, NEWEST
FIRST: ``[x_n, x_{n-s}, ..., x_{n-(k-1)s}]`` -> ``(..., ny, nz, 3k)``.  A slot
reaching before the first plane available repeats that first plane.  Training
builds its windows with exactly this rule, so the start of a chain (one plane,
all slots equal) is a state the model has seen.  ``k = 1`` is a single-plane
model.
"""

from __future__ import annotations

import torch


def window_indices(n: int, k: int, stride: int, first: int = 0) -> list[int]:
    """Indices of the ``k`` context planes for newest plane ``n``, newest first,
    clamped to ``first`` (the oldest plane available)."""
    return [max(n - i * stride, first) for i in range(k)]


class History:
    """Rolling buffer of generated planes; ``cond()`` is the model's input."""

    def __init__(self, k: int = 1, stride: int = 1):
        self.k, self.stride = int(k), int(stride)
        self.buf: list[torch.Tensor] = []

    @classmethod
    def for_checkpoint(cls, ck: dict) -> "History":
        return cls(int(ck.get("history", 1) or 1), int(ck.get("history_stride", 1) or 1))

    def push(self, x: torch.Tensor) -> None:
        self.buf.append(x)
        del self.buf[:-((self.k - 1) * self.stride + 1)]

    def cond(self) -> torch.Tensor:
        idx = window_indices(len(self.buf) - 1, self.k, self.stride)
        return torch.cat([self.buf[i] for i in idx], dim=-1)

    @property
    def last(self) -> torch.Tensor:
        return self.buf[-1]
