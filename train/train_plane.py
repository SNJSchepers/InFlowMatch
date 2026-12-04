#!/usr/bin/env python3
"""Train the plane model: one flow-matching generator for several conditions.

    python train/train_plane.py --caches data/U10 data/U20 data/U30 data/H0.67 data/H1.5 \
        --out runs/plane

Every input of the model is computed from (U_b, h, nu) through the analytic
laws: the mean profile and u_tau from the mean law, the rms envelope from the
Re-dependent rms law.  The trained model can therefore be asked for any bulk
velocity and needs no data to answer.

All conditions are meshed at the same resolution in wall units, so a
convolution over grid cells sees the same local physics in each.  Every batch
is drawn from one condition (with probability proportional to its number of
training planes) together with its own static inputs; the kernels are shared.

The final weights are used (``final.pt``).  Generated statistics are logged at
every probe for monitoring: the peak of u_rms+ and, in the outer layer, the
shear stress and the large-scale energy, each against the validation data.
The peak levels off early in training while the outer layer keeps improving,
so the peak is not a usable selection criterion.

Defaults are the recipe of the released models (45000 steps, about 3.3 h on an
RTX 4060 Ti for the five conditions).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common import case_condition, outer_metrics
from inflowmatch.cache import load_case
from inflowmatch.correlations import MEAN_LAWS, RMS_LAW_RE
from inflowmatch.datasets import Normalizer, augment_batch, make_split
from inflowmatch.evaluation import metrics as M
from inflowmatch.flow_matching import FlowMatching, sample_ode
from inflowmatch.models import EMA, VelocityFieldCNN, build_static_features


@dataclass
class Case:
    name: str
    u_bulk: float
    nu: float
    grid: object
    norm: Normalizer
    re_tau: float
    static: np.ndarray
    x_train: torch.Tensor
    x_val: np.ndarray
    peak_data: float           #: peak u'+ of the validation planes
    outer_data: tuple          #: outer_metrics() of the validation planes

    def to_dict(self):
        return {"name": self.name, "u_bulk": self.u_bulk, "nu": self.nu, "re_tau": self.re_tau,
                "u_tau": self.norm.u_tau, "static": self.static, "peak_data": self.peak_data}


def load_cases(caches, u_bulks, mean_law):
    out = []
    for cache, ub_arg in zip(caches, u_bulks):
        case = load_case(cache)
        grid = case.grid
        ub, nu = case_condition(case.meta, ub_arg, cache)
        split = make_split(case.n_snapshots, dt=case.meta["dt"])
        norm = Normalizer.from_law(grid, MEAN_LAWS[mean_law], u_bulk=ub, nu=nu)
        re_tau = norm.u_tau * (float(grid.y[-1]) / 2.0) / nu
        rms = RMS_LAW_RE.profile(grid, norm.u_tau, nu)
        static = build_static_features(grid, norm.mean_plus, rms, interior=norm.interior,
                                       re_tau=None, d_plus=norm.d_plus())
        U_tr = np.asarray(case.U[split.train_indices])
        U_va = np.asarray(case.U[split.val_indices])
        prof = M.compute_profiles(U_va, grid, u_tau=norm.u_tau, nu=nu)
        peak, _ = prof.peak_urms()
        out.append(Case(str(cache), ub, nu, grid, norm, re_tau, static,
                        torch.from_numpy(norm.forward(U_tr)), norm.forward(U_va), peak,
                        outer_metrics(U_va, grid, prof, norm.u_tau)))
        print(f"  {str(cache):<20} U_b {ub:6.3f}  u_tau {norm.u_tau:.4f}  Re_tau {re_tau:5.0f}  "
              f"grid {grid.ny}x{grid.nz}  train {len(U_tr)} / val {len(U_va)}  "
              f"peak u'+ (data) {peak:.3f}")
        del U_tr, U_va
    return out


@torch.no_grad()
def probe_case(model, c: Case, device, n_samples, batch, n_steps, seed):
    model.eval()
    st = torch.from_numpy(c.static).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for s in range(0, n_samples, batch):
        n = min(batch, n_samples - s)
        shape = (n, c.norm.ny_interior, c.grid.nz, 3)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            x = sample_ode(lambda z, t: model(z, t, static=st), shape, device,
                           n_steps=n_steps, method="midpoint", generator=g)
        out.append(x.float().cpu().numpy())
    model.train()
    U = c.norm.inverse(np.concatenate(out))
    prof = M.compute_profiles(U, c.grid, u_tau=c.norm.u_tau, nu=c.nu)
    peak, _ = prof.peak_urms()
    ouv, els = outer_metrics(U, c.grid, prof, c.norm.u_tau)
    return {"peak": peak, "peak_err": abs(peak - c.peak_data) / c.peak_data,
            "outer_uv_err": ouv / c.outer_data[0] - 1, "large_u_err": els / c.outer_data[1] - 1}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caches", nargs="+", required=True, help="cache directories, one per condition")
    p.add_argument("--u-bulks", nargs="+", type=float, default=None,
                   help="bulk velocities [m/s]; default: from each cache's metadata")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=45000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--probe-every", type=int, default=3000)
    p.add_argument("--probe-samples", type=int, default=64)
    # architecture and optimiser of the released models
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 16, 1, 2, 4, 8])
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--mean-law", choices=sorted(MEAN_LAWS), default="modified")
    args = p.parse_args()
    u_bulks = args.u_bulks or [None] * len(args.caches)
    if len(u_bulks) != len(args.caches):
        raise SystemExit("--caches and --u-bulks must have the same length")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("-- conditions -------------------------------------------------------")
    cases = load_cases(args.caches, u_bulks, args.mean_law)

    model = VelocityFieldCNN(cases[0].static, channels=args.channels,
                             dilations=tuple(args.dilations)).to(device)
    ema = EMA(model, decay=args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.steps, pct_start=0.05)
    fm = FlowMatching(sigma_min=0.0)
    statics = [torch.from_numpy(c.static).to(device) for c in cases]
    n_tr = np.array([len(c.x_train) for c in cases], dtype=float)
    p_case = n_tr / n_tr.sum()
    print("-- model ------------------------------------------------------------")
    print(f"  parameters {model.n_parameters()/1e6:.3f} M, channels {args.channels}")
    for i, c in enumerate(cases):
        dnu = c.nu / c.norm.u_tau
        rf = model.receptive_field() * c.grid.dz / dnu
        print(f"  {c.name:<20} half receptive field {rf:.0f} wall units = "
              f"{rf / (c.grid.lz / dnu):.2f} of the span, drawn with p = {p_case[i]:.2f}")

    def save(tag, step):
        torch.save({"model": ema.shadow, "static": cases[0].static,
                    "channels": args.channels, "dilations": list(args.dilations),
                    "cond_channels": 0, "profiles": "analytic", "mean_law": args.mean_law,
                    "rms": "RMS_LAW_RE", "u_bulk": cases[0].u_bulk,
                    "cases": [c.to_dict() for c in cases], "multi_re": True,
                    "re_channel": False, "step": step}, out / f"{tag}.pt")

    print("-- training (generated vs validation data, monitoring only) ----------")
    hist, t0 = [], time.time()
    running, n_run = 0.0, 0
    for step in range(1, args.steps + 1):
        ci = int(rng.choice(len(cases), p=p_case))
        c = cases[ci]
        idx = rng.integers(0, len(c.x_train), size=args.batch)
        xb = augment_batch(c.x_train[idx].to(device, non_blocking=True))
        st = statics[ci]
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = fm.loss(lambda x, t: model(x, t, static=st), xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update(model)
        running += loss.item(); n_run += 1

        if step % args.probe_every == 0 or step == args.steps:
            backup = ema.copy_to(model)
            res = {c.name: probe_case(model, c, device, args.probe_samples, args.batch, 20,
                                      seed=step) for c in cases}
            EMA.restore(model, backup)
            mins = (time.time() - t0) / 60
            print(f"  step {step:6d}/{args.steps}  loss {running / max(n_run, 1):.4f}  "
                  f"[{mins:.1f} min]", flush=True)
            for n, r in res.items():
                print(f"      {n:<20} peak u'+ {100 * r['peak_err']:4.1f}%   outer -uv "
                      f"{100 * r['outer_uv_err']:+5.1f}%   large-scale u "
                      f"{100 * r['large_u_err']:+5.1f}%", flush=True)
            hist.append({"step": step, "loss": running / max(n_run, 1), "cases": res,
                         "minutes": mins})
            running, n_run = 0.0, 0
            (out / "history.json").write_text(json.dumps(hist, indent=1))

    save("final", args.steps)
    mins = (time.time() - t0) / 60
    print(f"\nTraining done in {mins:.1f} min ({60 * mins / args.steps:.3f} s/step)"
          f" -> {out / 'final.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
