"""Blind one-box GRPO. One group = independent attempts at the same puzzle."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from soko.env import SokobanEnv
from blind.data import ROOT, dataset_id, outcomes
from blind.model import Grid


class Agent(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.think = 0
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.grid = Grid(**weights.get("architecture", {}))
        self.dataset = weights.get("dataset")
        self.grid.load_state_dict(weights["model"])
        self.policy = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 4))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)


def load_agent(ck):
    agent = Agent(ck["args"]["init"])
    agent.load_state_dict(ck["model"])
    agent.think = ck.get("curriculum", {}).get("think", 0)
    return agent


def advantages(wins, group):
    rewards = wins.float().reshape(-1, group)
    centered = rewards - rewards.mean(1, keepdim=True)
    std = centered.square().mean(1, keepdim=True).sqrt()
    return (centered / std.clamp_min(1e-6)).flatten()


def make_game(n, steps):
    env = SokobanEnv(n, max_steps=steps)
    env.load_levels(str(Path(ROOT, "data/generated/boxes1.txt")))
    env.end_on_deadlock()
    return env


def sample(agent, board, steps, greedy, bf16):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        state = agent.grid.encode(board)
        # Blind play needs no simulator feedback. Sample on the GPU, then send
        # one action matrix to the CPU instead of synchronizing after every move.
        actions, old = [], []
        for t in range(steps):
            features, _ = agent.grid.policy_read(state, agent.think)
            logits = agent.policy(features).float()
            action = logits.argmax(1) if greedy else torch.multinomial(logits.softmax(1), 1).squeeze(1)
            old.append(logits.log_softmax(1).gather(1, action[:, None]).squeeze(1))
            actions.append(action)
            if t + 1 < steps:
                state = agent.grid.step(state, action)
    return torch.stack(actions), torch.stack(old)


class GraphSampler:
    """Capture the blind rollout once per stage. Weights update in place."""
    def __init__(self, agent, steps, bf16):
        self.agent, self.steps, self.bf16 = agent, steps, bf16
        self.graph = None

    @torch.no_grad()
    def __call__(self, board):
        if self.graph is None:
            self.board = board.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            args = self.agent, self.board, self.steps, False, self.bf16
            with torch.random.fork_rng(devices=[board.device]), torch.cuda.stream(stream):
                for _ in range(2):
                    sample(*args)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = sample(*args)
        self.board.copy_(board)
        self.graph.replay()
        # The next replay overwrites the graph's buffers.
        return tuple(t.clone() for t in self.outputs)


@torch.no_grad()
def play(agent, env, ids, device, greedy=False, *, bf16=False, goal_view="normal", sampler=None):
    env.reset(np.arange(len(ids)), ids)
    board = env.obs
    if goal_view != "normal":
        # Only change the agent's initial view. Scoring always uses the real goals.
        board = env.obs & 253
        if goal_view == "scrambled":
            rng = np.random.default_rng(174)
            for i, row in enumerate(board):
                cells = np.flatnonzero(env.obs[i].ravel() == 0)
                row.flat[rng.choice(cells, int(env.n_boxes[i]), replace=False)] = 2
        elif goal_view != "hidden":
            raise ValueError(goal_view)
    board = torch.tensor(board, device=device)
    extra = {}
    if hasattr(agent, "rollout"):
        # Disable the autocast weight cache so graph replays see optimizer updates.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=board.is_cuda, cache_enabled=False):
            extra = agent.rollout(board, env.max_steps, greedy)
        actions, old = extra.pop("actions"), extra.pop("old")
        extra["board"] = board
    elif sampler is None:
        actions, old = sample(agent, board, env.max_steps, greedy, bf16)
    else:
        assert not greedy
        actions, old = sampler(board)
    boards = np.empty((len(actions), *env.obs.shape), dtype=np.uint8)
    blocked = 0
    for t, move in enumerate(actions.byte().cpu().numpy()):
        boards[t] = env.obs
        live = env.done == 0
        env.step(move)
        blocked += (live & (env.moved == 0)).sum()
        if env.done.all():
            break
    n = t + 1
    if extra:
        for key in ("values", "depths"):
            extra[key] = extra[key][:n]
    lengths = torch.tensor(env.steps, device=device)
    return dict(**extra, obs=torch.as_tensor(boards[:n], device=device), actions=actions[:n],
                old=old[:n], live=torch.arange(n, device=device)[:, None] < lengths,
                deadlocked=torch.tensor(env.deadlocked, device=device, dtype=torch.bool),
                wins=torch.tensor(env.solved, device=device), blocked=float(blocked / env.steps.sum()))


def move_advantages(roll, group, penalty, efficiency=0.0):
    """Add a local negative signal only on the push that ended the attempt."""
    live = roll["live"]
    last = torch.arange(len(live), device=live.device)[:, None] == live.sum(0) - 1
    bad_push = last & roll["deadlocked"][None, :]
    adv = advantages(roll["wins"], group)
    if efficiency:
        # Center a bounded speed score among winners only. Apply after GRPO
        # normalization so even an all-win group gets a small, bounded signal.
        wins = roll["wins"].float().view(-1, group)
        speed = 1 / (1 + live.sum(0).view_as(wins) / 16)
        mean = (speed * wins).sum(1, keepdim=True) / wins.sum(1, keepdim=True).clamp_min(1)
        adv = adv + efficiency * (wins * (speed - mean)).flatten()
    return adv[None, :] - penalty * bad_push.float()


def update(agent, opt, roll, group, penalty=0.0, *, bf16=False, efficiency=0.0, rules_weight=0.1):
    actions, live = roll["actions"], roll["live"]
    adv = move_advantages(roll, group, penalty, efficiency)
    # Pack once in time-major order. The spatial readout has no interaction
    # between examples, so padded states can be discarded before its convolutions.
    index = live.flatten().nonzero().flatten()
    target = outcomes(roll["obs"].flatten(0, 1)[index]).flatten()
    selected_actions = actions.flatten()[index, None]
    old = roll["old"].flatten()[index]
    adv = adv.flatten()[index]
    # Two passes on the same attempts. The saved sampling probabilities stay fixed.
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            state = agent.grid.encode(roll["obs"][0])
            states = [state]
            for action in actions[:-1]:
                state = agent.grid.step(state, action)
                states.append(state)
            packed = torch.cat(states).permute(0, 2, 3, 1).index_select(0, index)
            features, rule_features = agent.grid.policy_read(packed.permute(0, 3, 1, 2), agent.think)
            logp = agent.policy(features).float().log_softmax(-1)
            selected = logp.gather(1, selected_actions).squeeze(1)
            ratio = (selected - old).exp()
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            policy = -gain.mean()
            entropy = -(logp.exp() * logp).sum(-1).mean()
            rules = agent.grid.outcome(rule_features).reshape(-1, 5)
            aux = F.cross_entropy(rules, target)
            loss = policy + rules_weight * aux - 0.01 * entropy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return dict(loss=loss.item(), entropy=entropy.item(), clip=((ratio - 1).abs() > .2).float().mean().item(),
                rules=(rules.argmax(1) == target).float().mean().item(), aux=aux.item())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="grpo-clean")
    p.add_argument("--init", default="weights/blind/rules-300/model.pt")
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--deadlock-penalty", type=float, default=0.0, help="extra negative advantage on a terminal deadlocking push")
    p.add_argument("--bf16", action="store_true", help="mixed precision for CUDA training rollouts and updates")
    args = p.parse_args()
    if args.bf16 and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        p.error("--bf16 requires a compatible CUDA GPU")
    if not np.isfinite(args.deadlock_penalty) or args.deadlock_penalty < 0:
        p.error("deadlock penalty must be finite and nonnegative")
    if not 1 <= args.steps <= 300 or args.group < 2 or min(args.groups, args.iters, args.eval_every) < 1:
        p.error("use 1–300 moves, at least two attempts, and positive counts")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    agent = Agent(args.init).to(device, memory_format=torch.channels_last)
    if agent.dataset != dataset_id():
        p.error("use a checkpoint trained on the current physics-only dataset")
    opt = torch.optim.AdamW([dict(params=agent.grid.parameters(), lr=1e-5),
                             dict(params=agent.policy.parameters(), lr=0.003)], fused=device == "cuda")
    env = make_game(args.groups * args.group, args.steps)
    test = make_game(256, args.steps)
    test_ids = np.arange(test.n_envs)
    if env.num_levels < test.n_envs + args.groups:
        p.error("generate more one-box levels")
    folder = Path(ROOT, "runs", args.run)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def log(**data):
        line = json.dumps(dict(data, min=(time.monotonic() - start) / 60, time=time.time()))
        print(line, flush=True)
        with (folder / "metrics.jsonl").open("a") as f:
            print(line, file=f)

    log(config="grpo", dataset=agent.dataset, args=vars(args), params=sum(p.numel() for p in agent.parameters()),
        device=device, levels=env.num_levels - test.n_envs, eval_n=test.n_envs)
    total = 0
    for it in range(args.iters + 1):
        if it:
            levels = rng.choice(env.num_levels - test.n_envs, args.groups, replace=False) + test.n_envs
            roll = play(agent, env, levels.repeat(args.group), device, bf16=args.bf16)
            counts = env.solved.reshape(-1, args.group).sum(1)
            total += int(env.steps.sum())
            log(iter=it, solve=float(env.solved.mean()), any_win=float((counts > 0).mean()),
                mixed=float(((counts > 0) & (counts < args.group)).mean()), moves=float(env.steps.mean()),
                dead=float(env.deadlocked.mean()), timeout=float(((env.solved | env.deadlocked) == 0).mean()),
                blocked=roll["blocked"], transitions=total, **update(agent, opt, roll, args.group, args.deadlock_penalty, bf16=args.bf16))
        if it % args.eval_every == 0 or it == args.iters:
            # Same boards and sampling seed each time, isolated from training RNG.
            with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
                torch.manual_seed(123)
                scores = {}
                for mode in ("sampled", "greedy"):
                    play(agent, test, test_ids, device, greedy=mode == "greedy")
                    scores[mode] = float(test.solved.mean())
                    scores[mode + "_dead"] = float(test.deadlocked.mean())
                    scores[mode + "_timeout"] = float(((test.solved | test.deadlocked) == 0).mean())
            torch.save(dict(model=agent.state_dict(), dataset=agent.dataset, iter=it, args=vars(args)), folder / "temp.pt")
            (folder / "temp.pt").replace(folder / "model.pt")
            log(iter=it, eval=scores)


if __name__ == "__main__":
    main()
