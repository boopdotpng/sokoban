"""Greedy DRC benchmarks and viewer episodes. Solver answers are used only for scoring."""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soko.env import SokobanEnv
from soko.generate import generate
from zero.drc import architecture, load_drc
from zero.train_drc import distant_scores, environment, parse_schedule


def boards(args, split, n):
    if split.startswith("large-"):
        size = int(split.split("-")[1])
        rng = random.Random(args.seed + size)
        env = SokobanEnv(n, h=size, w=size, max_steps=args.hard_max_steps)
        env.end_on_deadlock()
        for i in range(n):
            env.add_level(generate(rng, size, size, args.large_boxes), str(i))
        return env, range(n)
    name = args.valid if split == "valid" else split
    env, levels = environment(args, name, n)
    return env, levels[:n]


def play(model, device, env, levels, waves=False):
    env.reset(np.arange(env.n_envs), list(levels))
    state, frames = None, []
    while not env.done.all():
        logits, _, state = model(torch.tensor(env.obs, device=device), state)
        action = logits.argmax(1).cpu().numpy()
        if waves:
            frames.append((action, logits.softmax(1).cpu(), state[-2].cpu()))
        env.step(action)
    return frames


def score(env, levels, cache):
    won = env.solved.astype(bool)
    dead = env.deadlocked.astype(bool) & ~won
    gaps, ratios = [], []
    for i in np.flatnonzero(won):
        level = levels[i]
        if level not in cache:
            solution = env.solve(level)
            cache[level] = len(solution[0]) if solution is not None else None
        optimum = cache[level]
        if optimum:
            gaps.append(int(env.steps[i]) - optimum)
            ratios.append(int(env.steps[i]) / optimum)
    return dict(n=len(won), solved=int(won.sum()), greedy=float(won.mean()), dead=float(dead.mean()),
                timeout=float((~won & ~dead).mean()), win_moves=float(env.steps[won].mean()) if won.any() else None,
                compared=len(gaps), exact_opt=gaps.count(0)/len(gaps) if gaps else None,
                move_gap=float(np.mean(gaps)) if gaps else None, move_ratio=float(np.mean(ratios)) if gaps else None)


def export(model, args, summary, pair, group, out):
    model.init_ticks, model.ticks = pair
    env, levels = boards(args, args.wave_split, args.wave_levels)
    frames = play(model, args.device, env, levels, waves=True)
    actions, probs, hidden = zip(*frames)
    for i, level in enumerate(levels):
        length = int(env.steps[i])
        h = torch.stack([x[i] for x in hidden[:length]])
        channels = h.square().mean((0, 2, 3)).topk(min(3, model.width)).indices.tolist()
        maps = {"h_norm": h.norm(dim=1), **{f"ch{k}": h[:, k] for k in channels}}
        row = dict(run=summary["run"], step=summary["iter"], group=group+i, member=0, group_size=1,
                   level_id=f"{args.wave_split}/{env.level_name(level)}", level=env.level_rows(level),
                   max_steps=env.max_steps, solved=bool(env.solved[i]), init_ticks=pair[0], ticks=pair[1],
                   actions=[int(a[i]) for a in actions[:length]], probs=[p[i].tolist() for p in probs[:length]],
                   overlays={k: v.double().numpy().round(3).tolist() for k, v in maps.items()})
        if args.trace:
            env.reset([i], [level])
            obs = torch.tensor(env.obs[i:i+1], device=args.device)
            state, trace = None, []
            for _ in range(model.init_ticks):
                _, _, state = model(obs, state, ticks=1, init_ticks=1)
                trace.append(state[-2][0].norm(dim=0).double().cpu().numpy().round(3).tolist())
            row["initial_h_norm"] = trace
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ticks", help="comma-separated counts, applied to every move unless --init-ticks is set")
    mode.add_argument("--pairs", help="comma-separated init:move pairs")
    p.add_argument("--init-ticks", type=int)
    p.add_argument("--splits", help="comma-separated splits (default valid,hard unless exporting only)")
    p.add_argument("--large-boards", action="store_true")
    p.add_argument("--large-sizes", default="12,14")
    p.add_argument("--json", type=Path, help="write summary and results to this file")
    p.add_argument("--export-waves", type=Path)
    p.add_argument("--wave-split", default="hard")
    p.add_argument("--trace", action="store_true", help="include first-move per-tick norms in wave episodes")
    p.add_argument("--seed", type=int, default=41)
    for key, value in dict(n=256, max_steps=120, hard_max_steps=200, large_n=64, large_boxes=3, wave_levels=4).items():
        p.add_argument("--"+key.replace("_", "-"), type=int, default=value)
    args = p.parse_args()
    if args.pairs and args.init_ticks is not None:
        p.error("--pairs already specifies initial ticks")
    if args.trace and not args.export_waves:
        p.error("--trace requires --export-waves")
    if any(type(v) is int and v < 1 for k, v in vars(args).items() if k != "seed"):
        p.error("counts must be positive")
    args.end_on_deadlock = True
    return args


@torch.inference_mode()
def main():
    args = arguments()
    if args.device == "cpu":
        torch.set_num_threads(2)
    model, saved, step = load_drc(args.checkpoint, args.device)
    summary = dict(run=saved["run"], iter=step, dataset=saved["dataset"],
                   params=sum(p.numel() for p in model.parameters()), **architecture(saved))
    print(" ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    args.valid = summary["dataset"]
    if args.valid == "curriculum":
        args.valid = "boxoban"
    if args.pairs:
        pairs = parse_schedule(args.pairs)
    elif args.ticks:
        pairs = [(args.init_ticks or t, t) for t in map(int, args.ticks.split(","))]
    else:
        pairs = [(args.init_ticks or model.init_ticks, model.ticks)]
    if min(map(min, pairs)) < 1:
        raise ValueError("ticks must be positive")
    if args.export_waves:
        args.export_waves.parent.mkdir(parents=True, exist_ok=True)
        with args.export_waves.open("x") as out:
            for j, pair in enumerate(pairs):
                export(model, args, summary, pair, j*args.wave_levels, out)

    splits = args.splits.split(",") if args.splits else ([] if args.export_waves else ["valid", "hard"])
    if args.large_boards:
        splits += [f"large-{int(s)}" for s in args.large_sizes.split(",")]
    results, diagnostics = [], {}
    if splits:
        print("split      init:move  solve%   dead%   time%   moves  opt/wins  exact%     gap   ratio   dist%      TV")
    for split in splits:
        env, levels = boards(args, split, args.large_n if split.startswith("large-") else args.n)
        cache = {}
        for init, ticks in pairs:
            model.init_ticks, model.ticks = init, ticks
            if init not in diagnostics:
                diagnostics[init] = distant_scores(model, args.device)
            play(model, args.device, env, levels)
            r = dict(split=split, init_ticks=init, ticks=ticks, **score(env, levels, cache), **diagnostics[init])
            results.append(r)
            fields = []
            for key in ("greedy", "dead", "timeout", "win_moves", "exact_opt", "move_gap", "move_ratio", "distant", "distant_tv"):
                if key == "exact_opt":
                    fields.append(f"{r['compared']}/{r['solved']}".rjust(9))
                scale = 100 if key in ("greedy", "dead", "timeout", "exact_opt", "distant") else 1
                fields.append(f"{r[key]*scale:7.2f}" if r[key] is not None else "      -")
            print(f"{split:10} {init:4}:{ticks:<4}", *fields, flush=True)
    if args.json:
        args.json.write_text(json.dumps(dict(model=summary, results=results), allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
