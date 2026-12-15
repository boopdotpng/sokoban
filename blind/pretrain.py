"""Train on random moves. Validate on fixed trajectories and matched push/walk pairs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from blind.data import ROOT, dataset_id, make_env, outcomes, random_play
from blind.memory import pairs, evaluate
from blind.model import Grid


def batch(env, steps, rng, device):
    obs, actions, live = random_play(env, steps, rng, stick=0.15)
    obs = torch.from_numpy(obs).to(device)
    target = outcomes(obs)
    target[~torch.from_numpy(live).to(device)] = -100  # ignored by cross entropy
    return obs[0], torch.from_numpy(actions).long().to(device), target


def accuracy(logits, target):
    return ((logits.argmax(-1) == target).sum() / (target != -100).sum()).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="physics-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iters", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--attention", action="store_true", help="use full-board attention before pooling")
    parser.add_argument("--init", help="start from saved Grid weights")
    parser.add_argument("--start-steps", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.steps <= 300 or args.start_steps < 1:
        parser.error("use positive sequence lengths and at most 300 moves")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    architecture = dict(attention=args.attention)
    model = Grid(**architecture).to(device, memory_format=torch.channels_last)
    source = dataset_id()
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=True)
        if checkpoint.get("dataset") != source:
            parser.error("initial weights must come from the same physics dataset")
        if bool(checkpoint.get("architecture", {}).get("attention")) != args.attention:
            parser.error("choose the same --attention setting as the initial checkpoint")
        model.load_state_dict(checkpoint["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    env = make_env("train", args.batch, args.steps + 1)
    horizon = max(32, args.steps)
    valid = batch(make_env("valid", 128, horizon + 1), horizon, np.random.default_rng(1), device)
    cases = pairs(device)
    folder = Path(ROOT, "runs", args.run)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def log(**record):
        record["min"] = round((time.monotonic() - start) / 60, 3)
        line = json.dumps(record)
        print(line, flush=True)
        with (folder / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    log(config="grid", dataset=source, args=vars(args), params=sum(p.numel() for p in model.parameters()),
        device=device, pairs=len(cases[2]))
    steps = min(args.start_steps, args.steps)
    for it in range(1, args.iters + 1):
        board, actions, target = batch(env, steps, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(board, actions)
            loss = F.cross_entropy(logits.flatten(0, 2), target.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if it % 50 == 0 or it == args.iters:
            log(iter=it, steps=steps, loss=loss.item(), acc=accuracy(logits, target))
        if it % args.eval_every == 0 or it == args.iters:
            with torch.no_grad():
                x, a, y = valid
                pred = model(x, a)
                short = min(steps, len(a)) + 1
                acc = accuracy(pred[:short], y[:short])
                perfect = ((pred.argmax(-1) == y) | (y == -100)).all(2).all(0).float().mean()
                log(iter=it, eval=dict(acc=accuracy(pred, y), prefix=acc, last=accuracy(pred[-1], y[-1]),
                                       perfect=perfect.item(), pairs=evaluate(model, cases)))
            torch.save(dict(model=model.state_dict(), architecture=architecture, dataset=source, iter=it, args=vars(args)), folder / "temp.pt")
            (folder / "temp.pt").replace(folder / "model.pt")
            if acc > 0.97:
                steps = min(steps * 2, args.steps)


if __name__ == "__main__":
    main()
