"""Conditioning inputs of the two models at a requested condition.

Everything a model needs besides its own state is computed here from analytic
laws (:mod:`inflowmatch.correlations`), so that an inflow can be generated
where no data exists:

* :func:`static_for`: the static input channels (eta, log d+, U+ and the rms
  law of the three components) for one checkpoint on one grid;
* :func:`increment_scale_for`: the scale s(y) of the autoregressive increment;
* :func:`hybrid_rms_law`: the rms law used as input. Up to the top of the
  training range it is ``RMS_LAW_RE`` (what the models were trained with);
  above it, ``RMS_LAW_RE`` at the top of the range is scaled with the growth
  of the rms peaks of the DNS of Lee and Moser (2015), because the power laws
  of ``RMS_LAW_RE`` overpredict the DNS there (v' +45%, w' +27% at
  Re_tau = 2000).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from .correlations import CALIBRATED_RMS_LAW, RMS_LAW_RE
from .models import build_static_features

RE_LES = 583.7         # Re_tau of the LES that CALIBRATED_RMS_LAW was fitted on
RE_TRAIN_MAX = 840.0   # top of the training range of the released models (U30, H1.5)

# Peaks of u', v', w' (in wall units) and their wall distance d+, from the DNS of
# Lee and Moser (2015), files LM_Channel_{0550,1000,2000}_vel_fluc_prof.dat,
# at their exact Re_tau (file headers).  Only the growth with Re_tau is used.
_RE_DNS = np.array([543.496, 1000.512, 1994.756])
_A_DNS = np.array([
    [2.7654559317775744, 1.0339534102679868, 1.3663443017880532],
    [2.8462696448105294, 1.0796672070873794, 1.463560521563186],
    [2.928689425165105, 1.11026950470831, 1.5556372422119833],
])
_YPEAK_DNS = np.array([
    [14.8009085257477, 77.86223376309594, 39.51343627363347],
    [15.21630047872461, 90.83756336582316, 42.53695683633031],
    [15.34586077328899, 107.8644390706229, 45.85199264691642],
])


def dns_peaks_at(re_tau: float):
    """rms peaks and their d+ of the DNS, interpolated linearly in ln(Re_tau)."""
    if not _RE_DNS[0] <= re_tau <= _RE_DNS[-1]:
        raise ValueError(f"Re_tau {re_tau:.0f} outside the DNS range "
                         f"{_RE_DNS[0]:.0f}-{_RE_DNS[-1]:.0f}")
    lr, lx = np.log(re_tau), np.log(_RE_DNS)
    a = np.array([np.interp(lr, lx, _A_DNS[:, c]) for c in range(3)])
    yp = np.array([np.interp(lr, lx, _YPEAK_DNS[:, c]) for c in range(3)])
    return a, yp


def anchored_rms_law(re_tau, base=CALIBRATED_RMS_LAW, re_base=RE_LES):
    """``base`` (an rms law valid at ``re_base``) scaled with the DNS peak trend."""
    a_re, yp_re = dns_peaks_at(re_tau)
    a_b, yp_b = dns_peaks_at(re_base)
    a_new = np.array(base.a) * (a_re / a_b)
    yp_new = np.array(base.y_peak) * (yp_re / yp_b)
    return dataclasses.replace(
        base,
        a=tuple(float(x) for x in a_new),
        y_peak=tuple(float(x) for x in yp_new),
        provenance=f"law at {re_base:.0f} x DNS trend, Re_tau {re_tau:.0f}")


def hybrid_rms_law(re_tau):
    """The rms law of the tool: as trained up to RE_TRAIN_MAX, the DNS trend beyond.

    Continuous at RE_TRAIN_MAX, and every training condition sees exactly its
    training inputs.
    """
    if re_tau <= RE_TRAIN_MAX:
        return RMS_LAW_RE.at(re_tau)
    law = anchored_rms_law(re_tau, RMS_LAW_RE.at(RE_TRAIN_MAX), RE_TRAIN_MAX)
    return dataclasses.replace(law, provenance=f"hybrid: {law.provenance}")


ENVELOPES = {"law": RMS_LAW_RE.at, "anchored": anchored_rms_law, "hybrid": hybrid_rms_law}


def static_for(ck, grid, norm, dev, force_re_tau=None, rms_law=None):
    """Static input channels of checkpoint ``ck`` at this condition.

    Mirrors how the checkpoint was trained: the Re-dependent rms law for a
    multi-Re model and the fixed one otherwise, and an explicit Reynolds-number
    channel only if that model has one.  ``rms_law`` (anything with
    ``.profile(grid, u_tau, nu)``) overrides the rms law, e.g. with
    :func:`hybrid_rms_law`.
    """
    multi_re = bool(ck.get("multi_re", False))
    if rms_law is None:
        rms_law = RMS_LAW_RE if multi_re else CALIBRATED_RMS_LAW
    rms = rms_law.profile(grid, norm.u_tau, norm.nu)
    if force_re_tau is not None:
        re_tau = force_re_tau
    elif multi_re and bool(ck.get("re_channel", True)):
        re_tau = norm.u_tau * (float(grid.y[-1]) / 2) / norm.nu
    else:
        re_tau = None
    st = build_static_features(grid, norm.mean_plus, rms, interior=norm.interior,
                               re_tau=re_tau, d_plus=norm.d_plus())
    if st.shape[0] != ck["static"].shape[0]:
        raise ValueError(f"{st.shape[0]} static channels built, checkpoint wants "
                         f"{ck['static'].shape[0]}")
    return torch.from_numpy(st).to(dev)


def increment_scale_for(ck, norm, dev):
    """Scale s(y) of the autoregressive increment at this condition, or None.

    A model trained with the analytic law (``increment_law``) recomputes s from
    the law at the condition being generated; the step is fixed in viscous
    units, so the law is evaluated at the training dt+.
    """
    if ck.get("increment_law"):
        from .correlations import INCREMENT_LAW
        s = INCREMENT_LAW.profile(norm, RMS_LAW_RE, dt_plus=ck["increment_dt_plus"])
        return torch.as_tensor(s[:, None, :], device=dev)
    s = ck.get("increment_scale")
    return None if s is None else torch.as_tensor(s, device=dev)
