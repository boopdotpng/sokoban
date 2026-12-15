"""Pretrain the blind player on random play: board once, then predict what each
move would feel like (blind/data.py), for T moves, without ever seeing the board again.

    python -m blind.baselines.pretrain --run ctx-1 --compile                   # LLM-style context model (5090)
    python -m blind.baselines.pretrain --run canvas-1 --arch canvas --loops 2 --steps 160 --compile
    python -m blind.baselines.pretrain --run smoke --iters 50 --batch 64 --steps 32   # quick check

Writes runs/<run>/metrics.jsonl and runs/<run>/model.pt.

What to watch: `mem_bal`. The "memory cases" are the predictions a cheat gets
wrong, where the cheat keeps every box at its starting square but is handed
the true player position: a box the model pushed earlier changes the answer.
They come in two kinds: a box *left* (truth: walk) or a box *arrived* (truth:
blocked or push). `mem_bal` is the mean of the accuracies on the two kinds,
so no fixed habit scores above 0.5 ("always walk", "always blocked", "ignore
boxes" all get 0.5; the cheat gets 0). 0.5 = no memory, 1.0 = perfect.

`acc` and `box_acc` are easy to inflate: the cheat gets ~90% `acc`, and
"always blocked" gets most box cases. Even mem_bal has a floor above 0.5:
moves are sticky, so the move history alone says a lot ("after 5 lefts, left
is probably blocked"). `--no-board` trains the same model with the board
blanked out; its scores are the real floor.

Length curriculum: training starts at `--start-steps` moves and doubles
whenever training accuracy reaches `--grow-at`, up to `--steps`. Looking at
the board has to be learned before tracking can be, and in a 400-move
sequence only 1 prediction in 401 is a pure "look" lesson.

`by_t` breaks accuracy down by how many moves since the model saw the board.
Eval runs `--eval-steps` moves (for the canvas, default twice the training
length, so the last buckets are moves it never trained on).
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from blind.data import ROOT, make_env
from blind.baselines.data import batch
from blind.baselines.model import N_OUTCOMES, Config, build


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def scores(logits, b, buckets):
    """acc (all), box_acc (a box is adjacent), mem_bal (needs remembered pushes; 0.5 = none),
    overall and per bucket of steps: by_t rows are [first step, acc, box_acc, mem_bal]."""
    live = b["live"][..., None].expand_as(b["target"])
    right = (logits.argmax(-1) == b["target"]) & live
    mem = b["mem_dep"] & live
    left, arrived = mem & (b["target"] == 1), mem & (b["target"] != 1)
    frac = lambda m, sl=slice(None): ((right[sl] & m[sl]).sum() / m[sl].sum().clamp(min=1)).item()
    metrics = {"acc": lambda sl=slice(None): frac(live, sl),
               "box_acc": lambda sl=slice(None): frac(b["box_dep"] & live, sl),
               "mem_bal": lambda sl=slice(None): 0.5 * (frac(left, sl) + frac(arrived, sl))}
    out = {k: round(f(), 4) for k, f in metrics.items()}
    out["mem_left"], out["mem_arrived"] = round(frac(left), 4), round(frac(arrived), 4)
    out["mem_frac"] = round((mem.sum() / live.sum()).item(), 4)  # how rare memory cases are
    out["by_t"] = [[lo] + [round(f(slice(lo, lo + buckets)), 4) for f in metrics.values()]
                   for lo in range(0, logits.shape[0], buckets)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="blind-1")
    ap.add_argument("--iters", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--arch", default="context", choices=["context", "canvas"])
    ap.add_argument("--steps", type=int, default=400, help="moves per training sequence")
    ap.add_argument("--eval-steps", type=int, default=None, help="default: --steps (context), 2x --steps (canvas)")
    ap.add_argument("--start-steps", type=int, default=8, help="length curriculum: first sequence length")
    ap.add_argument("--grow-at", type=float, default=0.95, help="double the length at this training accuracy")
    ap.add_argument("--no-board", action="store_true", help="control: blank board, moves only")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--loops", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    dev = pick_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = os.path.join(ROOT, "runs", args.run)
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config(arch=args.arch, dim=args.dim, heads=args.heads, loops=args.loops, max_moves=args.steps)
    model = build(cfg).to(dev)
    eval_steps = args.eval_steps or (args.steps if args.arch == "context" else 2 * args.steps)
    fwd = model
    if args.arch == "canvas":
        model.grad_ckpt = True
        if args.compile:
            model._step = torch.compile(model._step)
    elif args.compile:
        fwd = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / args.warmup)
                                              * 0.5 * (1 + math.cos(math.pi * min(i / args.iters, 1))))
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type=dev.type, enabled=False)

    train_env = make_env("train", args.batch, max_steps=args.steps + 1)
    eval_env = make_env("valid", 512, max_steps=eval_steps + 1)
    eval_batch = batch(eval_env, eval_steps, np.random.default_rng(12345), dev)  # fixed, so evals are comparable
    buckets = max(1, eval_steps // 8)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params / 1e3:.0f}k params on {dev}; {train_env.num_levels} train levels, "
          f"{eval_env.num_levels} valid levels", flush=True)
    # the cheat: boxes frozen at the start, true player position. A model has to beat this on mem_acc.
    from blind.baselines.data import frozen_boxes, outcomes
    cheat = F.one_hot(outcomes(frozen_boxes(eval_batch["obs"])), N_OUTCOMES).float()
    cs = scores(cheat, eval_batch, buckets=buckets)
    print(f"[frozen-boxes cheat] acc {cs['acc']:.4f}  box_acc {cs['box_acc']:.4f}  mem_bal {cs['mem_bal']:.4f}  "
          f"(mem cases are {100 * cs['mem_frac']:.1f}% of predictions)", flush=True)

    log = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    log.write(json.dumps({"config": asdict(cfg), "args": vars(args), "params": n_params, "eval_steps": eval_steps,
                          "cheat": {k: cs[k] for k in ("acc", "box_acc", "mem_bal")}}) + "\n")
    t0 = time.time()
    cur_steps, recent = min(args.start_steps, args.steps), []
    blank = (lambda o: torch.zeros_like(o)) if args.no_board else (lambda o: o)
    for it in range(args.iters + 1):
        if it % args.eval_every == 0 or it == args.iters:
            model.eval()
            with torch.no_grad(), torch.autocast(**amp):
                logits = model(blank(eval_batch["obs"][0]), eval_batch["actions"])
            s = scores(logits.float(), eval_batch, buckets=buckets)
            model.train()
            rec = {"iter": it, "eval": s, "min": round((time.time() - t0) / 60, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[eval {it}] acc {s['acc']:.4f}  box_acc {s['box_acc']:.4f}  mem_bal {s['mem_bal']:.4f} (left {s['mem_left']:.3f}, arrived {s['mem_arrived']:.3f})   "
                  "by step (acc/box/mem_bal): " + " ".join(f"{lo}:" + "/".join(f"{v:.2f}" for v in r) for lo, *r in s["by_t"]),
                  flush=True)
            torch.save({"config": asdict(cfg), "model": model.state_dict(), "iter": it}, os.path.join(out_dir, "model.pt"))
        if it == args.iters:
            break

        b = batch(train_env, cur_steps, rng, dev)
        with torch.autocast(**amp):
            logits = fwd(blank(b["obs"][0]), b["actions"])
        loss = F.cross_entropy(logits.float().reshape(-1, N_OUTCOMES), b["target"].reshape(-1), reduction="none")
        live = b["live"][..., None].expand_as(b["target"]).reshape(-1).float()
        loss = (loss * live).sum() / live.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc = ((logits.detach().argmax(-1) == b["target"]) & b["live"][..., None]).sum() / (4 * b["live"].sum())
        recent = (recent + [acc.item()])[-20:]
        if cur_steps < args.steps and len(recent) == 20 and min(recent) >= args.grow_at:
            cur_steps, recent = min(2 * cur_steps, args.steps), []
            print(f"[curriculum] iter {it}: sequences now {cur_steps} moves", flush=True)
            log.write(json.dumps({"iter": it, "curriculum": cur_steps}) + "\n")
        if it % 50 == 0:
            s = scores(logits.detach().float(), b, buckets=cur_steps + 1)
            rec = {"iter": it, "steps": cur_steps, "loss": round(loss.item(), 4), "acc": s["acc"], "box_acc": s["box_acc"], "mem_bal": s["mem_bal"],
                   "grad_norm": round(gn.item(), 3), "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{it:6d}  loss {rec['loss']:.4f}  acc {rec['acc']:.4f}  box_acc {rec['box_acc']:.4f}  mem_bal {rec['mem_bal']:.4f}  "
                  f"gn {rec['grad_norm']:.2f}  T={cur_steps}  {rec['min']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
