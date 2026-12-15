"""PPO and GRPO curriculum. Keep all evaluation rooms separate across stages."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from soko.env import SokobanEnv
from blind.data import ROOT, dataset_id
from blind.rl import GraphSampler, load_agent, play, update
from blind import ppo
from blind.paired import GoalPairs, memory_scores

GROUP = 8
TARGET = 0.60
CHECKS = 3
# name, dataset, upper bound on optimal moves for short rooms, episode limit
STAGES = [
    ("1 box", "boxes1", None, 48),
    ("2 boxes · short", "boxes2", 8, 64),
    ("2 boxes · all", "boxes2", None, 96),
    ("3 boxes · short", "boxes3", 15, 96),
    ("3 boxes · all", "boxes3", None, 128),
    ("Boxoban · unfiltered", "unfiltered", None, 200),
    ("Boxoban · medium", "medium", None, 300),
]


def pools(env, source, limit):
    data = Path(ROOT) / "data"
    if source.startswith("boxes"):
        ids = np.array(env.load_levels(str(data / "generated" / f"{source}.txt")))
        if source == "boxes1":
            return ids[256:], ids[:128]
        # Reserve the same rooms even after removing the short-room restriction.
        cutoff = 8 if source == "boxes2" else 15
        short = np.array([len(env.solve(int(i))[0]) <= cutoff for i in ids])
        easy, other = ids[short], ids[~short]
        if limit:
            return easy[128:], easy[:128]
        return np.r_[easy[128:], other[128:]], ids[np.isin(ids, np.r_[easy[:128], other[:128]])][:128]
    folder = data / "boxoban-levels" / source
    train = [env.load_levels(str(folder / "train" / f"{i:03}.txt")) for i in range(10)]
    valid = env.load_levels(str(folder / "valid/000.txt"))
    return np.concatenate(train), np.array(valid[:128])


class Rooms:
    """Shuffle without replacement, mixing a quarter of the batch from near misses."""
    def __init__(self, ids, rng):
        self.ids, self.rng = ids, rng
        self.pending, self.retry = [], set()

    def draw(self, n):
        selected = []
        if self.retry:
            selected = self.rng.choice(sorted(self.retry), min(n // 4, len(self.retry)), replace=False).tolist()
            self.retry.difference_update(selected)
        while len(selected) < n:
            if not self.pending:
                self.pending = self.rng.permutation(self.ids).tolist()
            room = self.pending.pop()
            if room not in selected:
                selected.append(room)
                self.retry.discard(room)
        return np.asarray(selected)

    def record(self, ids, wins):
        self.retry.update(ids[(wins > 0) & (wins <= GROUP // 2)].tolist())


def evaluate(agent, env, ids, device, seed):
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(seed)
        counts, deaths, timeouts = [], [], []
        for group in np.split(ids, GROUP):
            play(agent, env, group.repeat(GROUP), device)
            counts.extend(env.solved.reshape(-1, GROUP).sum(1))
            deaths.append(env.deadlocked.mean())
            timeouts.append(((env.solved | env.deadlocked) == 0).mean())
        play(agent, env, ids, device, greedy=True)
        solved = env.steps[env.solved.astype(bool)]
        return dict(win_moves=float(solved.mean()) if len(solved) else None, sampled=float(np.mean(counts) / GROUP), greedy=float(env.solved.mean()),
                    passed=float((np.array(counts) > GROUP // 2).mean()),
                    sampled_dead=float(np.mean(deaths)), sampled_timeout=float(np.mean(timeouts)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="main-1")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--init", default="weights/blind/grpo/model.pt")
    p.add_argument("--think", type=int, help="extra shared policy passes per move")
    p.add_argument("--efficiency", type=float, help="winner-only relative speed weight (0 to 0.25)")
    p.add_argument("--paired", action="store_true", help="start at two boxes, mix goal pairs and decay rules loss")
    p.add_argument("--resume", action="store_true", help="continue this run from its last completed evaluation")
    p.add_argument("--bf16", action="store_true", help="mixed precision for CUDA training rollouts and updates")
    p.add_argument("--cuda-graphs", action="store_true", help="capture the training rollout once per stage")
    p.add_argument("--ppo", action="store_true", help="initialize a persistent planner from physics weights")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--fixed", action="store_true", help="force exactly --depth passes")
    p.add_argument("--budget", type=float, default=4.)
    args = p.parse_args()
    if args.ppo and (args.think or args.efficiency or args.cuda_graphs or args.depth < 1 or args.budget < 1):
        p.error("PPO uses its own rollout graphs and --depth/--budget settings")
    if args.ppo:
        args.bf16 = torch.cuda.is_available()
    if args.cuda_graphs and not torch.cuda.is_available():
        p.error("--cuda-graphs requires CUDA")
    if args.bf16 and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        p.error("--bf16 requires a compatible CUDA GPU")
    if min(args.iters, args.eval_every) < 1:
        p.error("use positive counts")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(314)
    rng = np.random.default_rng(314)
    folder = Path(ROOT, "runs", args.run)
    ck = torch.load(folder / "model.pt" if args.resume else args.init, map_location="cpu", weights_only=True)
    if ck.get("dataset") != dataset_id():
        p.error("expected a clean RL checkpoint")
    if args.ppo:
        architecture = ck["architecture"]
        agent = ppo.Planner(architecture, args.depth, args.fixed)
        agent.dataset = ck["dataset"]
        if args.resume:
            agent.load_state_dict(ck["model"])
            for name in ("depth", "fixed", "budget"):
                if getattr(args, name) != ck["curriculum"][name]:
                    p.error(f"resume requires matching {name}")
        else:
            agent.grid.load_state_dict(ck["model"])
        promotion = ck.get("promotion")
        avg_depth = ck.get("avg_depth", args.budget)
    else:
        agent = load_agent(ck)
    previous = ck.get("curriculum", {})
    for key in ("think", "efficiency"):
        if getattr(args, key) is None:
            setattr(args, key, previous.get(key, 0))
        if args.resume and getattr(args, key) != previous.get(key, 0):
            p.error("use a new run to change thinking or efficiency")
    if args.think < 0 or not 0 <= args.efficiency <= 0.25:
        p.error("use nonnegative thinking steps and efficiency in [0, 0.25]")
    agent.think = args.think
    agent.to(device, memory_format=torch.channels_last)
    heads = [p for name, p in agent.named_parameters() if not name.startswith("grid.")]
    opt = torch.optim.AdamW([dict(params=agent.grid.parameters(), lr=5e-6),
                             dict(params=heads, lr=.0003 if args.ppo else .001)], fused=device == "cuda")
    it = moves = attempts = elapsed = 0
    if args.resume and previous.get("paired", False) != args.paired:
        p.error("use the original run's --paired setting")
    first_stage = max(2 if args.paired and not args.ppo else 1, ck.get("stage", 1))
    if args.resume:
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        it, first_stage = ck["iter"], ck["stage"]
        last = rows[-1]
        if "eval" not in last or (last["iter"], last["stage"]) != (it, first_stage):
            p.error("metrics must end at the same evaluation as model.pt")
        if args.iters != rows[0]["args"]["iters"] or it >= args.iters:
            p.error("resume requires the original, unfinished update budget")
        elapsed = last["min"] * 60
        prev = next((r for r in reversed(rows) if "attempts" in r), {})
        attempts, moves = prev.get("attempts", 0), prev.get("transitions", 0)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            rng.bit_generator.state = ck["rng"]
            torch.set_rng_state(ck["torch_rng"])
            if device == "cuda" and "cuda_rng" in ck:
                torch.cuda.set_rng_state(ck["cuda_rng"])
        else:
            rng = np.random.default_rng(314 + it)
            torch.manual_seed(314 + it)
        print(f"Resuming {it=} stage={first_stage} bf16={args.bf16} optimizer_restored={'optimizer' in ck}", flush=True)
    else:
        folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic() - elapsed

    def log(**row):
        line = json.dumps(dict(row, min=(time.monotonic()-start)/60, time=time.time()))
        print(line, flush=True)
        with (folder / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    if not args.resume:
        log(config="ppo" if args.ppo else "grpo", dataset=agent.dataset, args=dict(vars(args), group=GROUP, groups=8 if args.ppo else 32),
        params=sum(p.numel() for p in agent.parameters()), device=device, eval_n=128,
        stages=len(STAGES), target=TARGET, checks=CHECKS)
    for stage, (name, source, limit, steps) in enumerate(STAGES, 1):
        if stage < first_stage:
            continue
        groups = 32 if steps <= 96 else 16 if steps <= 200 else 8
        if args.ppo:
            groups = 8 if steps <= 96 else 4
            agent.graphs.clear()
            if stage > 1 and promotion is None:
                promotion = it
        env = SokobanEnv(groups * GROUP, max_steps=steps)
        test = SokobanEnv(128, max_steps=steps)
        train, valid = pools(env, source, limit)
        pools(test, source, limit)
        if len(train) < groups or len(valid) != 128 or np.intersect1d(train, valid).size:
            raise ValueError(f"bad split for {name}")
        for game in (env, test):
            game.end_on_deadlock()
        rooms = Rooms(train, rng)
        pairs = GoalPairs(env, stage) if args.paired and stage > 1 else None
        sampler = GraphSampler(agent, steps, args.bf16) if args.cuda_graphs else None
        info = dict(bf16=args.bf16, cuda_graphs=args.cuda_graphs or (args.ppo and device == "cuda"), stage=stage, name=name, groups=groups, steps=steps)
        streak, best = 0, -1
        continuing = args.resume and stage == first_stage
        if continuing:
            streak = last["streak"]
            best = max(r["eval"]["passed"] for r in rows if "eval" in r and r["stage"] == stage)
            rooms.pending = ck.get("pending", [])
            rooms.retry = set(ck.get("retry", []))
        while True:
            if continuing:
                continuing = False  # this evaluation already counted toward promotion
            else:
                scores = evaluate(agent, test, valid, device, 123 + it)
                if pairs:
                    scores.update(pairs.diagnose(agent, test, valid, device))
                    scores.update(memory_scores(agent.grid, device))
                streak = streak + 1 if scores["passed"] >= TARGET else 0
                state = dict(optimizer=opt.state_dict(), rng=rng.bit_generator.state,
                             torch_rng=torch.get_rng_state(), pending=rooms.pending,
                             retry=sorted(map(int, rooms.retry)))
                if args.ppo:
                    state.update(architecture=architecture, promotion=promotion, avg_depth=avg_depth)
                if device == "cuda":
                    state["cuda_rng"] = torch.cuda.get_rng_state()
                torch.save(dict(**state, model=agent.state_dict(), iter=it, dataset=agent.dataset,
                                args=ck["args"], curriculum=vars(args), **info), folder / "temp.pt")
                (folder / "temp.pt").replace(folder / "model.pt")
                if scores["passed"] > best:
                    best = scores["passed"]
                    (folder / f"best-{stage}.pt").write_bytes((folder / "model.pt").read_bytes())
                log(iter=it, eval=scores, streak=streak, **info)
            if it >= args.iters:
                return
            if streak >= CHECKS and stage < len(STAGES):
                break
            for _ in range(min(args.eval_every, args.iters - it)):
                it += 1
                ordinary = groups//2 if pairs else groups
                ids = rooms.draw(ordinary)
                if pairs:
                    ids = np.concatenate([ids, pairs.draw(groups, rng)])
                weight = 0.1 * (1 - it/args.iters) if pairs else 0.1
                roll = play(agent, env, ids.repeat(GROUP), device, bf16=args.bf16, sampler=sampler)
                counts = env.solved.reshape(-1, GROUP).sum(1)
                rooms.record(ids[:ordinary], counts[:ordinary])
                moves += int(env.steps.sum())
                attempts += env.n_envs
                if args.ppo:
                    weight = 0.
                    price = 0. if args.fixed else ppo.compute_price(stage, promotion, it, avg_depth, args.budget)
                    stats = ppo.update(agent, opt, roll, price, args.bf16)
                    avg_depth = .95 * avg_depth + .05 * stats["depth"]
                else:
                    stats = update(agent, opt, roll, GROUP, bf16=args.bf16, efficiency=args.efficiency, rules_weight=weight)
                log(iter=it, **info, rules_weight=weight, attempts=attempts, transitions=moves, solve=float(env.solved.mean()),
                    passed=float((counts > GROUP // 2).mean()), any_win=float((counts > 0).mean()),
                    mixed=float(((counts > 0) & (counts < GROUP)).mean()), moves=float(env.steps.mean()),
                    dead=float(env.deadlocked.mean()), timeout=float(((env.solved | env.deadlocked) == 0).mean()),
                    blocked=roll["blocked"], **stats)


if __name__ == "__main__":
    main()
