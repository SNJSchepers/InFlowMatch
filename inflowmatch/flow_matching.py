"""Conditional flow matching (rectified flow) and its ODE sampler.

Why the turbulence intensity is not damped
------------------------------------------
Flow matching is an L2 regression whose minimiser is a conditional
expectation::

    v*(x, t) = E[ x1 - x0 | x_t = x ]

By the continuity-equation result of Lipman et al. (2023), ``v*`` is exactly
the velocity field whose flow ODE transports the prior ``N(0, I)`` onto the
data distribution.  Variance in the output is produced by integrating from a
random ``x0``, not by the network emitting a variable field: averaging in
*velocity-field space* does not average in *sample space*.  A perfectly fit
flow-matching model therefore has exactly the correct turbulence intensity.

In practice damping can still creep in through (i) ODE truncation error at
too few steps, (ii) network spectral bias at high wavenumber, (iii) fitting
error near ``t -> 1`` where the fine scales are set.  The spectral tests in
``evaluation`` remain the arbiter.

Hard constraints come for free
------------------------------
If ``P`` is a *linear* projector onto a subspace ``V``, and the data lies in
``V``, and the prior is projected into ``V``, then the whole construction stays
in ``V``::

    x0 = P(xi) in V,  x1 in V  =>  x_t = (1-t)x0 + t x1 in V
                                   target = x1 - x0 in V
    v_theta outputs into V     =>  the ODE never leaves V

Prior, path, target and velocity field all live in the constrained subspace, so
the constraint is exact at every step of sampling -- not merely at the endpoint.
Both constraints this project needs qualify: the no-slip mask (a diagonal
operator) and the curl of a vector potential (a linear differential operator).
A *nonlinear* constraint would not, which is a real architectural selection
criterion rather than a convenience.
"""

from __future__ import annotations

from typing import Callable

import torch

__all__ = ["FlowMatching", "sample_ode"]


class FlowMatching:
    """The conditional-OT (rectified flow) training objective.

    Parameters
    ----------
    sigma_min
        Width of the Gaussian around the data endpoint.  ``0`` gives the pure
        rectified-flow / optimal-transport path, which is what we use: the
        conditional paths are straight lines, so few integration steps suffice.
    time_sampler
        ``'uniform'`` or ``'logit_normal'``.  The latter (Stable Diffusion 3)
        concentrates training on intermediate ``t``.  **Measured on this
        problem and found harmful**: gradient flatness in the core fell from
        0.8 of the LES value to 0.2-0.4, halfway to a phase-scrambled field.
        Do not use it to fix damped spectra.
    """

    def __init__(self, sigma_min: float = 0.0, time_sampler: str = "uniform",
                 logit_normal_mean: float = 0.0, logit_normal_std: float = 1.0,
                 grad_weight: float = 0.0):
        self.sigma_min = float(sigma_min)
        self.time_sampler = time_sampler
        self.ln_mean = logit_normal_mean
        self.ln_std = logit_normal_std
        # Weight on an additional MSE between the SPATIAL GRADIENTS of the
        # predicted and target velocity fields.  In Fourier terms this
        # multiplies the loss at wavenumber k by (1 + grad_weight * k^2): the
        # plain MSE is energy-weighted, so the fine scales -- ~2% of the energy
        # -- receive ~2% of the gradient signal, and come out soft (measured: a
        # 10-25% deficit in gradient flatness).  This
        # term hands them signal in proportion to their sharpness instead.
        self.grad_weight = float(grad_weight)

    # ------------------------------------------------------------------ time
    def sample_t(self, n: int, device, dtype=torch.float32) -> torch.Tensor:
        if self.time_sampler == "uniform":
            return torch.rand(n, device=device, dtype=dtype)
        if self.time_sampler == "logit_normal":
            u = torch.randn(n, device=device, dtype=dtype) * self.ln_std + self.ln_mean
            return torch.sigmoid(u)
        raise ValueError(f"unknown time sampler {self.time_sampler!r}")

    # ------------------------------------------------------------------ path
    def interpolate(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        """Return ``(x_t, target)`` for the conditional path.

        With ``sigma_min = 0``::

            x_t    = (1 - t) x0 + t x1
            target = dx_t/dt = x1 - x0
        """
        shape = (-1,) + (1,) * (x1.dim() - 1)
        tt = t.view(shape)
        if self.sigma_min == 0.0:
            x_t = (1.0 - tt) * x0 + tt * x1
            target = x1 - x0
        else:
            a = 1.0 - (1.0 - self.sigma_min) * tt
            x_t = a * x0 + tt * x1
            target = x1 - (1.0 - self.sigma_min) * x0
        return x_t, target

    # ------------------------------------------------------------------ loss
    def loss(self, model: Callable, x1: torch.Tensor,
             x0: torch.Tensor | None = None,
             project: Callable | None = None,
             weight_fn: Callable | None = None,
             return_parts: bool = False):
        """Flow-matching loss for a batch of data samples ``x1``.

        ``project`` is the linear constraint projector ``P``; when given it is
        applied to the prior and to the model output, so no gradient is spent
        on the null space.
        """
        if x0 is None:
            x0 = torch.randn_like(x1)
            if project is not None:
                x0 = project(x0)

        t = self.sample_t(x1.shape[0], x1.device, x1.dtype)
        x_t, target = self.interpolate(x0, x1, t)

        pred = model(x_t, t)
        if project is not None:
            pred = project(pred)

        per_sample = ((pred - target) ** 2).flatten(1).mean(dim=1)
        if self.grad_weight:
            # Central differences on the two spatial axes (-3: y, -2: z), the
            # component axis untouched.  z is periodic; y is not, so the y
            # difference is one-sided at the walls via the interior slice.
            # Forward differences, not central: a central difference is
            # exactly blind to the Nyquist mode (the alternating pattern has
            # d[i+1] == d[i-1]), and the Nyquist band is precisely where the
            # softness lives.
            d = pred - target
            dz = torch.roll(d, -1, dims=-2) - d
            dy = d[..., 1:, :, :] - d[..., :-1, :, :]
            g2 = dz.flatten(1).pow(2).mean(dim=1) + dy.flatten(1).pow(2).mean(dim=1)
            per_sample = per_sample + self.grad_weight * g2
        if weight_fn is not None:
            per_sample = per_sample * weight_fn(t)
        loss = per_sample.mean()

        if return_parts:
            return loss, {"t": t.detach(), "per_sample": per_sample.detach()}
        return loss


@torch.no_grad()
def sample_ode(model: Callable, shape, device, n_steps: int = 20,
               method: str = "midpoint", project: Callable | None = None,
               x0: torch.Tensor | None = None, generator=None,
               dtype=torch.float32, return_trajectory: bool = False):
    """Integrate ``dx/dt = v_theta(x, t)`` from ``t=0`` (prior) to ``t=1`` (data).

    Because the conditional-OT paths are straight in expectation, ``midpoint``
    at 20 steps (40 network evaluations) typically beats Euler at 40 steps.
    Determinism is a feature: a fixed ``x0`` gives a bitwise reproducible
    sample, which makes regression tests and latent interpolation possible --
    neither of which a stochastic ancestral sampler offers cleanly.

    Parameters
    ----------
    method
        ``'euler'`` (1 evaluation/step), ``'midpoint'`` or ``'heun'`` (2 each).
    """
    if x0 is None:
        x0 = torch.randn(*shape, device=device, dtype=dtype, generator=generator)
        if project is not None:
            x0 = project(x0)
    x = x0.clone()

    traj = [x.clone()] if return_trajectory else None
    dt = 1.0 / n_steps

    def v(state, t_scalar):
        t = torch.full((state.shape[0],), t_scalar, device=device, dtype=state.dtype)
        out = model(state, t)
        return project(out) if project is not None else out

    for k in range(n_steps):
        t0 = k * dt
        if method == "euler":
            x = x + dt * v(x, t0)
        elif method == "midpoint":
            k1 = v(x, t0)
            k2 = v(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            x = x + dt * k2
        elif method == "heun":
            k1 = v(x, t0)
            k2 = v(x + dt * k1, t0 + dt)
            x = x + 0.5 * dt * (k1 + k2)
        else:
            raise ValueError(f"unknown method {method!r}")
        if return_trajectory:
            traj.append(x.clone())

    return (x, traj) if return_trajectory else x


