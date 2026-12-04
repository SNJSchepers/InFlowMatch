#!/usr/bin/env python3
"""Train the autoregressive model: one time step of the chain, for several conditions.

    python train/train_ar.py --caches data/U10 data/U20 data/U30 data/H0.67 data/H1.5 \
        --out runs/ar

The model generates the increment ``(x_{n+1} - x_n) / s(y)`` of one LES time
step, conditioned on the past planes ``x_n, x_{n-8}, ..., x_{n-56}`` (8 planes,
8 steps apart).  It is trained on the time-resolved bursts of every condition:
every batch is one condition with its own static inputs and increment scale
``s(y)``; the kernels are shared.  Every input is computed from (U_b, h, nu)
through the analytic laws, as for the plane model.

Two measures make the training context look like the one met in a chain:

* conditioning noise: every context plane is generated at inference, so every
  one is corrupted during training, with a random level up to ``--cond-noise``
  times s(y);
* truncated history: in a fraction ``--history-trunc`` of the windows the
  history is cut short, as at the start of a chain where fewer planes exist
  than slots (the missing slots repeat the oldest plane).

Each condition is advanced at its own LES step, whose dt+ differs by a few
percent between conditions; s(y) is evaluated at each condition's own dt+.
The checkpoint records the first condition's dt+, which generation then uses
at every condition.

Checkpoint selection: at every probe, one step is generated from real context
on validation bursts, and the score is the error in the peak of u_rms+ plus
that in the correlation of the large scales with the previous plane.  The best
score is kept as ``best.pt`` (the released model); ``final.pt`` is the end of
training.  ``--resume`` continues from ``state.pt`` after a crash.

Defaults are the recipe of the released models (30000 steps, about 5.7 h on an
RTX 4060 Ti for the five conditions).  The bursts are read from the
memory-mapped caches per batch, so the data need not fit in memory.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common import case_condition, large_scale_corr
from inflowmatch.cache import load_bursts
from inflowmatch.correlations import INCREMENT_LAW, MEAN_LAWS, RMS_LAW_RE
from inflowmatch.datasets import Normalizer, augment_batch, make_burst_split
from inflowmatch.evaluation import metrics as M
from inflowmatch.flow_matching import FlowMatching, sample_ode
from inflowmatch.history import window_indices
from inflowmatch.models import EMA, VelocityFieldCNN, build_static_features

REF_POINTS = 243 * 181     #: grid points of the U_b = 20 m/s training grid


@dataclass
class Case:
    name: str
    u_bulk: float
    nu: float
    grid: object
    norm: Normalizer
    U: np.ndarray              #: memmap (n_bursts, n_frames, ny, nz, 3), SI
    train_pairs: np.ndarray    #: (n, 2) burst, frame of x_n
    val_pairs: np.ndarray
    static: torch.Tensor
    inc: torch.Tensor          #: s(y), (ny_int, 1, 3)
    dt: float
    dt_plus: float
    re_tau: float
    batch: int = 4             #: per-case batch, fixed points per step


def _pairs(bursts, n_frames):
    return np.array([(b, f) for b in bursts for f in range(n_frames - 1)])


def load_cases(caches, u_bulks, device, batch, mean_law):
    out = []
    for cache, ub_arg in zip(caches, u_bulks):
        b = load_bursts(cache)
        grid = b.grid
        ub, nu = case_condition(b.meta, ub_arg, cache)
        split = make_burst_split(b.n_bursts)
        norm = Normalizer.from_law(grid, MEAN_LAWS[mean_law], u_bulk=ub, nu=nu)
        rms = RMS_LAW_RE.profile(grid, norm.u_tau, nu)
        st = build_static_features(grid, norm.mean_plus, rms, interior=norm.interior,
                                   re_tau=None, d_plus=norm.d_plus())
        dt_plus = b.dt * norm.u_tau ** 2 / nu
        s = INCREMENT_LAW.profile(norm, RMS_LAW_RE, dt_plus=dt_plus)
        n_f = b.U.shape[1]
        c = Case(str(cache), ub, nu, grid, norm, b.U,
                 _pairs(split.train_bursts, n_f), _pairs(split.val_bursts, n_f),
                 torch.from_numpy(st).to(device),
                 torch.as_tensor(s[:, None, :], dtype=torch.float32, device=device),
                 b.dt, dt_plus, norm.u_tau * (float(grid.y[-1]) / 2) / nu)
        # Same number of grid points per step as `batch` on the 20 m/s grid: a
        # larger grid at full batch exceeds the memory of a 4 GB GPU.
        c.batch = int(min(batch, max(1, round(batch * REF_POINTS / (grid.ny * grid.nz)))))
        out.append(c)
        print(f"  {str(cache):<20} U_b {ub:6.3f}  u_tau {norm.u_tau:.4f}  Re_tau {c.re_tau:4.0f}"
              f"  grid {grid.ny}x{grid.nz}  dt {b.dt*1e6:.0f} us = {dt_plus:.3f} t_nu"
              f"  pairs {len(c.train_pairs)} train / {len(c.val_pairs)} val")
    return out


def get_windows(c: Case, bf: np.ndarray, k: int = 1, stride: int = 1, floors=None):
    """Normalised ``[x_{n+1}, x_n, x_{n-s}, ..., x_{n-(k-1)s}]`` for each (burst, n),
    as a CPU tensor ``(B, k+1, ny, nz, 3)``.  Context slots before ``floors``
    (default: the burst's first frame) repeat the frame at the floor, the same
    rule :class:`inflowmatch.history.History` applies at the start of a chain."""
    floors = np.zeros(len(bf), dtype=int) if floors is None else floors
    planes = [c.U[b, f + 1] for b, f in bf]
    for (b, f), lo in zip(bf, floors):
        planes += [c.U[b, i] for i in window_indices(f, k, stride, int(lo))]
    x = torch.from_numpy(c.norm.forward(np.stack(planes)))
    B = len(bf)
    return torch.cat([x[:B, None], x[B:].reshape(B, k, *x.shape[1:])], dim=1)


def as_cond(ctx: torch.Tensor) -> torch.Tensor:
    """(B, k, ny, nz, 3) newest first -> (B, ny, nz, 3k), the model's cond input."""
    return torch.cat(ctx.unbind(1), dim=-1)


@torch.no_grad()
def probe_case(model, c: Case, device, n_samples, batch, seed, k, stride):
    """One step from real context: peak u'+ and large-scale carry, generated vs real."""
    model.eval()
    rng = np.random.default_rng(seed)
    bf = c.val_pairs[rng.integers(0, len(c.val_pairs), size=n_samples)]
    gen = torch.Generator(device=device).manual_seed(seed)
    xs, prev, nxt = [], [], []
    for s in range(0, n_samples, batch):
        w = get_windows(c, bf[s:s + batch], k, stride)
        x0 = w[:, 1].to(device); cond = as_cond(w[:, 1:]).to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            d = sample_ode(lambda z, t: model(z, t, cond, static=c.static), tuple(x0.shape),
                           device, n_steps=20, method="midpoint", generator=gen)
        xs.append((x0 + c.inc * d.float()).cpu().numpy())
        prev.append(w[:, 1].numpy()); nxt.append(w[:, 0].numpy())
    model.train()
    U_gen = c.norm.inverse(np.concatenate(xs))
    U_prev = c.norm.inverse(np.concatenate(prev))
    U_next = c.norm.inverse(np.concatenate(nxt))
    pk_g, _ = M.compute_profiles(U_gen, c.grid, u_tau=c.norm.u_tau, nu=c.nu).peak_urms()
    pk_r, _ = M.compute_profiles(U_next, c.grid, u_tau=c.norm.u_tau, nu=c.nu).peak_urms()
    j15 = int(np.argmin(np.abs(c.norm.d_plus()[: c.grid.ny // 2] - 15.0)))
    cg = large_scale_corr(U_gen, U_prev, c.grid, c.norm.u_tau, c.nu, j15)
    cr = large_scale_corr(U_next, U_prev, c.grid, c.norm.u_tau, c.nu, j15)
    return {"peak_gen": pk_g, "peak_real": pk_r, "carry_gen": cg, "carry_real": cr,
            "err": abs(pk_g - pk_r) / pk_r + abs(cg - cr)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caches", nargs="+", required=True, help="cache directories, one per condition")
    p.add_argument("--u-bulks", nargs="+", type=float, default=None,
                   help="bulk velocities [m/s]; default: from each cache's metadata")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=4,
                   help="batch on the 20 m/s grid; scaled to equal grid points elsewhere")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--probe-every", type=int, default=2500)
    p.add_argument("--probe-samples", type=int, default=48)
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/state.pt (written at every probe)")
    # architecture, context and optimiser of the released models
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--dilations", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 1, 2, 4, 8, 16, 1, 2, 4, 8])
    p.add_argument("--history", type=int, default=8, help="number of past planes")
    p.add_argument("--history-stride", type=int, default=8, help="LES steps between them")
    p.add_argument("--history-trunc", type=float, default=0.2,
                   help="fraction of windows with a randomly shortened history")
    p.add_argument("--cond-noise", type=float, default=1.0)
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
    cases = load_cases(args.caches, u_bulks, device, args.batch, args.mean_law)
    c0 = cases[0]
    K, S = args.history, args.history_stride
    model = VelocityFieldCNN(c0.static.cpu().numpy(), channels=args.channels,
                             dilations=tuple(args.dilations), cond_channels=3 * K).to(device)
    ema = EMA(model, decay=args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=args.steps, pct_start=0.05)
    fm = FlowMatching(sigma_min=0.0)
    print(f"  parameters {model.n_parameters()/1e6:.3f} M, conditions drawn with equal probability")
    print(f"  history {K} planes, {S} steps apart: reaches {(K-1)*S} LES steps back "
          f"({(K-1)*S*c0.dt_plus:.0f} t_nu); {100*args.history_trunc:.0f}% truncated")

    def save(tag, step):
        torch.save({"model": ema.shadow, "static": c0.static.cpu().numpy(),
                    "channels": args.channels, "dilations": list(args.dilations),
                    "cond_channels": 3 * K, "increment_scale": c0.inc.cpu().numpy(),
                    "history": K, "history_stride": S,
                    "increment_law": True,
                    "cond_noise": float(args.cond_noise), "increment_dt": float(c0.dt),
                    "increment_dt_plus": float(c0.dt_plus),
                    "normalizer": c0.norm.state_dict(), "profiles": "analytic",
                    "mean_law": args.mean_law,
                    "u_bulk": c0.u_bulk, "multi_re": True, "re_channel": False,
                    "rms": "RMS_LAW_RE",
                    "cases": [{"name": c.name, "u_bulk": c.u_bulk, "nu": c.nu, "re_tau": c.re_tau,
                               "dt_plus": c.dt_plus} for c in cases],
                    "step": step}, out / f"{tag}.pt")

    print("-- training (selection: mean over conditions of peak error + carry error) --")
    hist, best, t0 = [], {"score": np.inf}, time.time()
    running, n_run = 0.0, 0
    start = 1
    if args.resume and (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); ema.shadow = st["ema"]
        rng.bit_generator.state = st["rng"]; torch.set_rng_state(st["torch_rng"].cpu())
        hist, best, start = st["hist"], st["best"], st["step"] + 1
        t0 -= 60 * hist[-1]["minutes"] if hist else 0
        print(f"  resumed at step {start} from {out / 'state.pt'}")
    for step in range(start, args.steps + 1):
        c = cases[int(rng.integers(len(cases)))]
        bf = c.train_pairs[rng.integers(0, len(c.train_pairs), size=c.batch)]
        floors = None
        if K > 1:
            reach = rng.integers(0, (K - 1) * S + 1, size=len(bf))
            short = rng.random(len(bf)) < args.history_trunc
            floors = np.where(short, np.maximum(bf[:, 1] - reach, 0), 0)
        win = augment_batch(get_windows(c, bf, K, S, floors).to(device, non_blocking=True))
        xb, ctx = win[:, 0], win[:, 1:]
        if args.cond_noise > 0:
            lvl = args.cond_noise * torch.rand(ctx.shape[0], 1, 1, 1, 1, device=device)
            ctx = ctx + lvl * c.inc * torch.randn_like(ctx)
        xb = (xb - ctx[:, 0]) / c.inc
        cond = as_cond(ctx)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = fm.loss(lambda x, t: model(x, t, cond, static=c.static), xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update(model)
        running += loss.item(); n_run += 1

        if step % args.probe_every == 0 or step == args.steps:
            backup = ema.copy_to(model)
            res = {c.name: probe_case(model, c, device, args.probe_samples, c.batch, step, K, S)
                   for c in cases}
            EMA.restore(model, backup)
            score = float(np.mean([r["err"] for r in res.values()]))
            mins = (time.time() - t0) / 60
            print(f"  step {step:6d}/{args.steps}  loss {running/max(n_run,1):.4f}"
                  f"  score {100*score:5.1f}%  [{mins:.1f} min]", flush=True)
            for n, r in res.items():
                print(f"      {n:<20} u' {r['peak_gen']:.3f}/{r['peak_real']:.3f}"
                      f"  carry {r['carry_gen']:.3f}/{r['carry_real']:.3f}", flush=True)
            hist.append({"step": step, "loss": running / max(n_run, 1), "score": score,
                         "cases": res, "minutes": mins})
            running, n_run = 0.0, 0
            if score < best["score"]:
                best = {"score": score, "step": step}
                save("best", step)
            (out / "history.json").write_text(json.dumps(hist, indent=1, default=float))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "ema": ema.shadow,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "hist": hist, "best": best, "step": step}, out / "state.tmp")
            (out / "state.tmp").replace(out / "state.pt")

    save("final", args.steps)
    mins = (time.time() - t0) / 60
    print(f"\nTraining done in {mins:.1f} min ({60*mins/args.steps:.3f} s/step)")
    print(f"Best score {100*best['score']:.2f}% at step {best['step']} -> {out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
