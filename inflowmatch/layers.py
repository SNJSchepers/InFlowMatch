"""Building blocks for the flow-matching velocity field.

Two design choices here are specific to this problem and worth stating.

**Padding encodes the boundary conditions.**  The spanwise direction is
periodic, so it gets circular padding -- this is not a convenience, it makes the
network exactly translation-equivariant in ``z``, which is what allows training
on narrow spanwise windows and sampling the full span with the same weights.
The wall-normal direction is not periodic and gets replicate padding.

**Time enters only through modulation, never through concatenation.**  At small
``t`` the field is nearly white noise and the correct velocity is dominated by
the local value; at large ``t`` the field is smooth and long-range structure
matters.  Because each block's output is gated by a learned ``gamma_k(t)``, the
network can amplify or suppress each dilation level -- that is, each physical
scale -- as a continuous function of ``t``.  That is precisely the right knob
for the multi-scale message passing, and it costs one zero-initialised linear
layer per block.  Concatenating ``t`` as an extra input channel (as the
PointNet flow-matching paper does) instead forces every layer to re-derive the
noise level from scratch.

All modulation layers are **zero-initialised** (AdaLN-Zero), so every block
starts as the identity and the untrained network is the zero velocity field --
the ODE then returns the prior, which is a sane, interpretable starting point
and makes training stable from the first step.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TimeEmbedding", "ResBlock", "pad_yz"]


def pad_yz(x: torch.Tensor, py: int, pz: int) -> torch.Tensor:
    """Replicate padding in the wall-normal direction, circular in the spanwise one.

    ``x`` is ``(B, C, ny, nz)``.
    """
    if pz > 0:
        x = F.pad(x, (pz, pz, 0, 0), mode="circular")
    if py > 0:
        x = F.pad(x, (0, 0, py, py), mode="replicate")
    return x


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of the flow-matching time, followed by an MLP."""

    def __init__(self, dim: int = 256, n_freq: int = 64,
                 max_period: float = 1000.0):
        super().__init__()
        self.n_freq = n_freq
        freqs = torch.exp(
            torch.linspace(0.0, math.log(max_period), n_freq)
        )
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        a = t[:, None] * self.freqs[None, :]
        return self.mlp(torch.cat([torch.sin(a), torch.cos(a)], dim=1))


class ResBlock(nn.Module):
    """Residual convolution block with AdaLN-Zero time modulation.

        h~ = GroupNorm(h)
        h~ = (1 + alpha(t)) * h~ + beta(t)
        h  = h + gamma(t) * Conv(SiLU(Conv(h~)))

    ``alpha``, ``beta`` and ``gamma`` come from one zero-initialised linear layer,
    so the block is the identity at initialisation.
    """

    def __init__(self, channels: int, t_dim: int, dilation: int = 1,
                 kernel: int = 3, n_groups: int = 8):
        super().__init__()
        self.dilation = dilation
        self.pad = dilation * (kernel - 1) // 2

        self.norm = nn.GroupNorm(min(n_groups, channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel, dilation=dilation)
        self.conv2 = nn.Conv2d(channels, channels, kernel, dilation=dilation)

        self.modulation = nn.Linear(t_dim, 3 * channels)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        alpha, beta, gamma = self.modulation(emb).chunk(3, dim=1)
        shape = (-1, alpha.shape[1], 1, 1)

        y = self.norm(h)
        y = y * (1.0 + alpha.view(shape)) + beta.view(shape)

        y = self.conv1(pad_yz(y, self.pad, self.pad))
        y = F.silu(y)
        y = self.conv2(pad_yz(y, self.pad, self.pad))

        return h + gamma.view(shape) * y


