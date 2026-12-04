"""The flow-matching velocity field ``v_theta(x_t, t)``.

A convolutional network.  The generator grid is an exact tensor product, so
a convolution with circular spanwise padding is the correct inductive bias:
exact translation equivariance in z, and fast cuDNN kernels.  The price is
that the weights are tied to the grid spacing; the grid is therefore always
built in wall units (:func:`inflowmatch.grid.channel_grid`), so that one set
of weights serves every Reynolds number.

No-slip
-------
Nothing in this module enforces no-slip, and nothing needs to.  The state is
**interior only** (``ny - 2`` rows): the wall rows are identically zero in the
data, carry no information, and are re-attached as exact zeros by
:meth:`inflowmatch.datasets.Normalizer.inverse`.  The constraint is therefore exact
by construction and there is nothing to tune -- strictly better than
multiplying by a mask that vanishes at the wall, which would also introduce a
0/0 in the inverse transform.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import constants as C
from .layers import ResBlock, TimeEmbedding

__all__ = ["VelocityFieldCNN", "build_static_features"]


def build_static_features(grid, mean_plus: np.ndarray,
                          rms_plus: np.ndarray | None = None,
                          interior: slice = slice(1, -1),
                          re_tau: float | None = None,
                          d_plus: np.ndarray | None = None) -> np.ndarray:
    """Per-height conditioning features, ``(n_feat, ny_int, 1)``.

    The network is told the one-point statistics it is *not* being tested on
    (the wall-normal coordinate and the mean profile) so that its capacity goes
    into modelling the spatial *structure*.

    Absolute ``z`` is deliberately **absent**, which is what makes the network
    exactly translation-equivariant in the spanwise direction.

    Two features are optional, for reasons that matter
    --------------------------------------------------
    ``rms_plus`` -- the rms profiles of u, v, w.  The released models receive
    them from the analytic, Reynolds-number dependent rms law
    (:mod:`inflowmatch.conditioning`), never from data: a user at an unmeasured
    condition has no data to supply.  The law only sets the envelope; the
    network is trained against the real data, so reproducing the rms is still
    what it is judged on.

    ``re_tau`` -- an explicit constant channel.  Strictly redundant, because
    ``d+ = eta * Re_tau`` and both are present, but as an explicit scalar it is
    global and reaches every block, which helps when several Reynolds numbers
    are trained together.

    ``d_plus`` overrides ``grid.d_plus``, which is tied to the single measured
    ``u_tau`` in :mod:`inflowmatch.constants`.  Pass the value implied by the profile
    law when the conditioning is built analytically, so that no feature the
    network sees depends on a measurement the user of the tool cannot make.
    """
    eta = grid.eta[interior]                                   # 0 at walls, 1 at centre
    dp = (grid.d_plus if d_plus is None else np.asarray(d_plus))[interior]
    ref = C.RE_TAU if re_tau is None else re_tau
    log_d = np.log1p(dp) / np.log1p(ref)

    feats = [eta, log_d, mean_plus[interior, 0] / 20.0]
    if rms_plus is not None:
        feats += [rms_plus[interior, c] / 3.0 for c in range(3)]
    if re_tau is not None:
        feats.append(np.full_like(eta, np.log(re_tau) / np.log(2000.0)))
    return np.stack(feats, axis=0)[:, :, None].astype(np.float32)


class VelocityFieldCNN(nn.Module):
    """Residual CNN predicting the flow-matching velocity field.

    Parameters
    ----------
    static_features
        ``(n_feat, ny, 1)`` array of per-height conditioning channels, broadcast
        across the span.  Registered as a buffer so it moves with the model and
        is saved in the checkpoint.
    dilations
        Dilation of each residual block.  Half the receptive field is
        ``2 * sum(dilations)`` **grid points**, and grid points are the wrong
        unit to reason in: what matters is how many *wall units* the network can
        see, and that changes when the mesh changes even though the dilations do
        not.

        The default ``[1,2,4,8]*2`` gives 60 points, about 580 wall units on
        the generator grid (dz+ = 9.7): a third of a 3h span at Re_tau = 584.
        Refining a mesh at fixed dilations silently shrinks what the network
        sees, which measurably cost accuracy in the outer layer.

        So: when the grid changes, re-derive the dilations from the target in
        wall units.  ``2 * sum(dilations) * dz+`` is the number to hold fixed.
    """

    def __init__(self, static_features: np.ndarray, channels: int = 64,
                 t_dim: int = 256, dilations=(1, 2, 4, 8, 1, 2, 4, 8),
                 n_out: int = 3, cond_channels: int = 0):
        super().__init__()
        self.register_buffer(
            "static", torch.from_numpy(np.ascontiguousarray(static_features))
        )
        n_static = static_features.shape[0]
        # Autoregressive models: the previous plane(s), concatenated as
        # input channels.  The network then learns
        # p(x_{n+1} | x_n) -- which, from the data, means "keep the large scales
        # and redraw the small ones".  Zero for the plane model; the value is
        # saved with the checkpoint.
        self.cond_channels = int(cond_channels)

        self.time_embed = TimeEmbedding(t_dim)
        self.input_proj = nn.Conv2d(n_out + n_static + self.cond_channels,
                                    channels, 1)
        self.blocks = nn.ModuleList(
            [ResBlock(channels, t_dim, dilation=d) for d in dilations]
        )
        self.out_norm = nn.GroupNorm(min(8, channels), channels)
        self.output_proj = nn.Conv2d(channels, n_out, 1)

        # Zero-initialised head: the untrained model is the zero velocity field,
        # so the sampling ODE is the identity and returns the prior.
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor | None = None,
                static: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` is ``(B, ny, nz, 3)``; returns the same shape.

        ``cond`` is the previous plane, same shape as ``x``, required iff the
        model was built with ``cond_channels > 0``.

        ``static`` overrides the registered conditioning features for this
        batch, ``(n_feat, ny, 1)``.  This is how one network trains on several
        Reynolds numbers at once: each case has its own grid height and its own
        analytic profiles, so the features that describe "which flow is this"
        must travel with the batch rather than live in the model.  The
        registered buffer stays as the default so single-case checkpoints load
        and sample exactly as before.
        """
        h = x.permute(0, 3, 1, 2)                       # -> (B, 3, ny, nz)
        b, _, ny, nz = h.shape

        st = self.static if static is None else static
        static = st.to(h.dtype).expand(-1, -1, nz)
        static = static.unsqueeze(0).expand(b, -1, -1, -1)
        feats = [h, static]
        if self.cond_channels:
            if cond is None:
                raise ValueError("this model is conditioned on the previous "
                                 "plane; pass cond=")
            feats.append(cond.permute(0, 3, 1, 2).to(h.dtype))
        elif cond is not None:
            raise ValueError("cond= given to a model built without cond_channels")
        h = torch.cat(feats, dim=1)

        emb = self.time_embed(t.to(h.dtype))
        h = self.input_proj(h)
        for block in self.blocks:
            h = block(h, emb)
        h = self.output_proj(self.out_norm(h))

        return h.permute(0, 2, 3, 1)                    # -> (B, ny, nz, 3)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def receptive_field(self) -> int:
        """Half receptive field in grid points (3x3 kernels, two convs per block)."""
        return 2 * sum(b.dilation for b in self.blocks)


class EMA:
    """Exponential moving average of the weights, used for all sampling.

    Standard for flow-matching and diffusion models and genuinely important for
    sample quality; it costs one extra copy of the parameters (a few MB here).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def copy_to(self, model: nn.Module) -> dict:
        """Swap EMA weights in, returning the originals so they can be restored."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                  if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)
        return backup

    @staticmethod
    def restore(model: nn.Module, backup: dict) -> None:
        model.load_state_dict(backup, strict=False)

def _load_from_checkpoint(cls, ck: dict, device=None, **overrides):
    """Rebuild a model exactly as it was trained, from its checkpoint.

    The architecture is read from the checkpoint, and the load is verified.
    A checkpoint with nine residual blocks loaded into a default eight-block
    model would otherwise drop the extra block's weights **silently** and
    produce plausible-looking rubbish.  ``strict=False`` is needed only because ``static`` is passed to the
    constructor rather than loaded, but anything else missing or unexpected is
    an error.
    """
    kwargs = {"channels": int(ck["channels"])}
    if "dilations" in ck:
        kwargs["dilations"] = tuple(ck["dilations"])
    for key in ("endpoints", "t_dilations", "endpoint_channels", "cond_channels"):
        if key in ck and key in cls.__init__.__code__.co_varnames:
            kwargs[key] = ck[key]
    kwargs.update(overrides)

    model = cls(ck["static"], **kwargs)
    try:
        report = model.load_state_dict(ck["model"], strict=False)
    except RuntimeError as e:
        # A width mismatch (e.g. a checkpoint trained with endpoint_channels
        # loaded into a model built without them) fails inside PyTorch before
        # the key check below can run.  Same diagnosis, same message.
        raise ValueError(
            f"checkpoint does not match the model it was loaded into "
            f"(tensor shape mismatch).\n  built with: {kwargs}\n"
            f"  {str(e).splitlines()[0]}"
        ) from e
    unexpected = list(report.unexpected_keys)
    missing = [k for k in report.missing_keys if k != "static"]
    if missing or unexpected:
        raise ValueError(
            f"checkpoint does not match the model it was loaded into.\n"
            f"  missing:    {missing[:6]}{' ...' if len(missing) > 6 else ''}\n"
            f"  unexpected: {unexpected[:6]}{' ...' if len(unexpected) > 6 else ''}\n"
            f"  built with: {kwargs}\n"
            f"A checkpoint without a 'dilations' key was trained with the "
            f"default (1,2,4,8,1,2,4,8); pass it explicitly if it differs."
        )
    return model.to(device) if device is not None else model


VelocityFieldCNN.from_checkpoint = classmethod(
    lambda cls, ck, device=None, **kw: _load_from_checkpoint(cls, ck, device, **kw))
