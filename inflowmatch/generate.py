"""Generate a turbulent inflow for a channel from (U_b, h, nu, L_z) alone.

No data is needed.  The grid follows the same wall-scaled recipe as the
training LES (:func:`inflowmatch.grid.channel_grid`); u_tau and the mean
profile come from the analytic profile law the models were trained with, and
every conditioning input is computed analytically (:mod:`.conditioning`).

Two models, in sequence: the plane model draws a first plane from noise, the
autoregressive model advances it one time step at a time.  The time step is
fixed in viscous units (the step the autoregressive model was trained on,
about 1.54 nu/u_tau^2), so in seconds it depends on the condition.

Three corrections are applied to every plane that is returned (the chain itself
continues from the uncorrected plane, so its dynamics are the trained ones):

* mass flux: the bulk velocity is restored to U_b exactly, by adding a multiple
  of the mean profile (zero at the walls, uniform in z);
* stress anchoring: each plane is mapped onto the Reynolds stresses of
  independent plane-model draws at the same condition (a Lund transform built
  from a running estimate of the chain's own stresses);
* mean anchoring: each plane is shifted by the difference between the law's
  mean profile and the running mean of the chain.

Example::

    gen = InflowGenerator(u_bulk=20.0, h=0.00875, nu=1.569e-5, lz=0.02625)
    for k, u in enumerate(gen.planes(1000)):   # u: (ny, nz, 3) in m/s
        ...
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .conditioning import ENVELOPES, increment_scale_for, static_for
from .correlations import mean_law_for_checkpoint
from .datasets import Normalizer
from .flow_matching import sample_ode
from .grid import channel_grid
from .history import History
from .models import VelocityFieldCNN

WEIGHTS = Path(__file__).resolve().parent / "weights"
DEFAULT_PLANE = WEIGHTS / "plane_P4.pt"
DEFAULT_AR = WEIGHTS / "ar_P4.pt"


def fold_stress(C):
    """Keep uu, vv, ww, uv; average the two walls (uv changes sign)."""
    C = C.copy()
    C[:, 0, 2] = C[:, 2, 0] = C[:, 1, 2] = C[:, 2, 1] = 0.0
    R = C[::-1].copy()
    R[:, 0, 1] *= -1; R[:, 1, 0] *= -1
    return 0.5 * (C + R)


def plane_stress(u, mean):
    """(ny, 3, 3) stress tensor of planes u (n, ny, nz, 3) about mean (ny, 3)."""
    f = u - mean[None, :, None, :]
    return np.einsum("nyzi,nyzj->yij", f, f) / (f.shape[0] * f.shape[2])


class RunningMean:
    """Per-height running mean of the chain: cumulative for ``tau`` steps, then exponential."""

    def __init__(self, tau):
        self.tau, self.n, self.m = tau, 0, None

    def update(self, u):
        self.n += 1
        a = max(1.0 / self.tau, 1.0 / self.n)
        m = u.mean(axis=1)                                     # (ny, 3)
        self.m = m if self.m is None else (1 - a) * self.m + a * m


class StressAnchor:
    """Lund transform of each plane onto a target stress tensor per height.

    The chain's stresses are tracked with a running average (cumulative for
    the first ``tau`` steps, exponential after), and each plane's fluctuation
    about the running mean is mapped by A = L_T L_C^-1, Cholesky in the order
    (v, u, w): v is only rescaled, u receives the share of v that sets <uv>.
    """
    ORDER = [1, 0, 2]

    def __init__(self, target, tau):
        self.T, self.tau, self.n = target, tau, 0
        self.m = self.C = None
        self.A = np.tile(np.eye(3), (len(target), 1, 1))
        self._P = np.eye(3)[self.ORDER]
        self.ok = [j for j in range(len(target)) if np.all(np.diag(target[j]) > 1e-10)]

    def update(self, u):
        self.n += 1
        a = max(1.0 / self.tau, 1.0 / self.n)
        m = u.mean(axis=1)
        self.m = m if self.m is None else (1 - a) * self.m + a * m
        C = fold_stress(plane_stress(u[None], self.m))
        self.C = C if self.C is None else (1 - a) * self.C + a * C
        P, o, j = self._P, self.ORDER, self.ok
        try:                                   # all heights at once
            LT = np.linalg.cholesky(self.T[j][:, o][:, :, o])
            LC = np.linalg.cholesky(self.C[j][:, o][:, :, o])
        except np.linalg.LinAlgError:          # early steps: a height not yet SPD
            return
        self.A[j] = P.T @ (LT @ np.linalg.inv(LC)) @ P

    def apply(self, u):
        f = u - self.m[:, None, :]
        return self.m[:, None, :] + np.einsum("yij,yzj->yzi", self.A, f)


class InflowGenerator:
    """Inflow planes of a channel at one condition.

    Parameters
    ----------
    u_bulk, h, nu, lz
        Bulk velocity [m/s], channel HALF-height [m], kinematic viscosity
        [m^2/s] and spanwise width of the (periodic) inlet [m].
    plane_ckpt, ar_ckpt
        Model weights; default: the released models.
    n_steps
        Midpoint ODE steps per plane (2 network evaluations each).
    spinup
        Steps generated before the first returned plane.
    anchor, anchor_tau
        Plane-model draws that set the target stresses (0: no stress
        anchoring), and the time constant [steps] of the running estimate.
    mean_anchor, mean_tau
        Mean anchoring on/off, and the time constant [steps] of the running mean.
    mass_flux_fix
        Restore the bulk velocity to U_b on every plane.
    envelope
        rms law used as model input: ``"hybrid"`` (as trained up to
        Re_tau = 840, DNS trend above) or ``"law"`` (power laws throughout).
    """

    def __init__(self, u_bulk, h, nu, lz=None, *, plane_ckpt=DEFAULT_PLANE, ar_ckpt=DEFAULT_AR,
                 n_steps=40, spinup=500, anchor=128, anchor_tau=500.0, mean_anchor=True,
                 mean_tau=500.0, mass_flux_fix=True, envelope="hybrid", seed=0, device=None,
                 verbose=True):
        self.u_bulk, self.h, self.nu = float(u_bulk), float(h), float(nu)
        self.lz = float(lz) if lz is not None else 3.0 * self.h
        self.n_steps, self.spinup, self.anchor_n = n_steps, spinup, anchor
        self.anchor_tau, self.mean_anchor, self.mean_tau = anchor_tau, mean_anchor, mean_tau
        self.mass_flux_fix, self.seed, self.verbose = mass_flux_fix, seed, verbose
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.grid = channel_grid(self.h, self.lz, self.nu, self.u_bulk)
        ck_p = torch.load(plane_ckpt, map_location="cpu", weights_only=False)
        ck_a = torch.load(ar_ckpt, map_location="cpu", weights_only=False)
        self.law = mean_law_for_checkpoint(ck_a)
        self.norm = Normalizer.from_law(self.grid, self.law, u_bulk=self.u_bulk, nu=self.nu)
        law_p = mean_law_for_checkpoint(ck_p)
        self.norm_p = self.norm if law_p is self.law else Normalizer.from_law(
            self.grid, law_p, u_bulk=self.u_bulk, nu=self.nu)
        self.u_tau = self.norm.u_tau
        self.re_tau = self.u_tau * self.h / self.nu
        t_nu = self.nu / self.u_tau ** 2

        self.rms_law = ENVELOPES[envelope](self.re_tau)
        env_for = lambda ck: self.rms_law if ck.get("multi_re", False) else None
        self.st_p = static_for(ck_p, self.grid, self.norm_p, self.dev, rms_law=env_for(ck_p))
        self.st_a = static_for(ck_a, self.grid, self.norm, self.dev, rms_law=env_for(ck_a))
        self.m_p = VelocityFieldCNN.from_checkpoint(ck_p, self.dev); self.m_p.eval()
        self.m_a = VelocityFieldCNN.from_checkpoint(ck_a, self.dev); self.m_a.eval()
        self.inc = increment_scale_for(ck_a, self.norm, self.dev)
        self.ck_a = ck_a
        self.dt = float(ck_a.get("increment_dt_plus") or 1.536) * t_nu
        self.mean_si = (self.norm.mean_plus[:, 0] * self.u_tau).astype(np.float64)
        self.bulk_err = []
        self.info = (
            f"U_b {self.u_bulk} m/s   h {self.h} m   Lz {self.lz} m   nu {self.nu}\n"
            f"u_tau {self.u_tau:.5f} m/s (profile law: {self.law.provenance})   "
            f"Re_tau {self.re_tau:.1f}\n"
            f"grid {self.grid.ny} x {self.grid.nz} (+seam)   "
            f"dz+ {self.grid.dz / (self.nu / self.u_tau):.2f}\n"
            f"dt {self.dt * 1e6:.2f} us = {self.dt / t_nu:.3f} nu/u_tau^2\n"
            f"plane model {plane_ckpt}\nautoregressive model {ar_ckpt}\n"
            f"ODE steps {n_steps}   spin-up {spinup} steps   stress anchor "
            + (f"{anchor} plane-model draws, tau {anchor_tau:g} steps" if anchor else "off")
            + "   mean anchor " + (f"on (law), tau {mean_tau:g} steps" if mean_anchor else "off")
            + f"\nrms law ({envelope}): {self.rms_law.provenance}\n")
        re_train = [float(c["re_tau"]) for c in ck_p.get("cases", []) if "re_tau" in c]
        self.re_train = (min(re_train), max(re_train)) if re_train else None
        if self.re_train and not (0.99 * self.re_train[0] <= self.re_tau
                                  <= 1.01 * self.re_train[1]):
            self.info += (f"WARNING: Re_tau {self.re_tau:.0f} is outside the training range "
                          f"{self.re_train[0]:.0f}-{self.re_train[1]:.0f}. Near-wall statistics "
                          f"carry over; above the range the outer layer degrades.\n")

    # ------------------------------------------------------------------ internals
    def _log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def _fix_flux(self, x):
        """Restore bulk = U_b exactly; return the corrected state and plane."""
        norm, grid = self.norm, self.grid
        u = norm.inverse(x.float().cpu().numpy())[0].astype(np.float64)
        b = grid.bulk_average(u[..., 0].mean(axis=1))
        self.bulk_err.append(b / self.u_bulk - 1)
        if not self.mass_flux_fix:
            return x, u.astype(np.float32)
        u[..., 0] += (self.u_bulk - b) / self.u_bulk * self.mean_si[:, None]
        xc = torch.from_numpy(norm.forward(u[None].astype(np.float32))).to(x.device)
        return xc, u.astype(np.float32)

    def _restore_bulk(self, u):
        b = self.grid.bulk_average(u[..., 0].mean(axis=1))
        u[..., 0] += (self.u_bulk - b) / self.u_bulk * self.mean_si[:, None]
        return u

    # ------------------------------------------------------------------ public
    def planes(self, frames):
        """Yield ``frames`` planes (ny, nz, 3), float32, in m/s, after the spin-up.

        The spanwise seam column (z = Lz, equal to z = 0) is not included.
        """
        dev, grid, norm = self.dev, self.grid, self.norm
        g = torch.Generator(device=dev).manual_seed(self.seed)
        shape = (1, norm.ny_interior, grid.nz, 3)
        tic = time.time()
        plane_field = lambda z, t: self.m_p(z, t, static=self.st_p)

        anchor = None
        if self.anchor_n > 0:
            draws = []
            with torch.no_grad():
                for b in range(0, self.anchor_n, 8):
                    sb = (min(8, self.anchor_n - b),) + shape[1:]
                    xb = sample_ode(plane_field, sb, dev, n_steps=self.n_steps, method="midpoint",
                                    x0=torch.randn(sb, device=dev, generator=g))
                    draws.append(self.norm_p.inverse(xb.float().cpu().numpy()).astype(np.float64))
            draws = np.concatenate(draws)
            anchor = StressAnchor(fold_stress(plane_stress(draws, draws.mean(axis=(0, 2)))),
                                  self.anchor_tau)
            del draws
            self._log(f"  stress target from {self.anchor_n} plane-model draws  "
                      f"[{time.time() - tic:.0f}s]")

        target_mean = np.zeros((grid.ny, 3))
        target_mean[:, 0] = self.mean_si                       # the law; v = w = 0
        running = RunningMean(self.mean_tau)

        def output(k, u):
            """Update the running estimates; return the corrected plane past the spin-up."""
            u64 = u.astype(np.float64)
            running.update(u64)
            if anchor is not None:
                anchor.update(u64)
            if k < self.spinup:
                return None
            if anchor is None and not self.mean_anchor:
                return u
            if anchor is not None:
                u64 = anchor.apply(u64)
            if self.mean_anchor:
                shift = target_mean - running.m
                shift[0] = shift[-1] = 0.0                     # walls stay exactly zero
                u64 = u64 + shift[:, None, :]
            if self.mass_flux_fix:
                u64 = self._restore_bulk(u64)
            return u64.astype(np.float32)

        total = self.spinup + frames
        with torch.no_grad():
            x = sample_ode(plane_field, shape, dev, n_steps=self.n_steps, method="midpoint",
                           x0=torch.randn(shape, device=dev, generator=g))
            if self.norm_p is not norm:
                x = torch.from_numpy(norm.forward(self.norm_p.inverse(
                    x.float().cpu().numpy()))).to(dev)
            x, u = self._fix_flux(x)
            out = output(0, u)
            if out is not None:
                yield out
            hist = History.for_checkpoint(self.ck_a); hist.push(x)
            for k in range(1, total):
                prev, cond = x, hist.cond()
                d = sample_ode(lambda z, t: self.m_a(z, t, cond, static=self.st_a), shape, dev,
                               n_steps=self.n_steps, method="midpoint",
                               x0=torch.randn(shape, device=dev, generator=g))
                x = d if self.inc is None else prev + self.inc * d
                x, u = self._fix_flux(x)
                out = output(k, u)
                if out is not None:
                    yield out
                hist.push(x)
                if k % 100 == 0:
                    self._log(f"  step {k}/{total} (spin-up {self.spinup})  "
                              f"[{time.time() - tic:.0f}s]")
