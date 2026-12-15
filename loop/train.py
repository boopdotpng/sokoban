"""Recurrent PPO trainer for SokoLoop (megakernel-friendly Looped Spatial Transformer).

Uses the exact same Boxoban data splits, D4 augmentation, reward, and held-out Hard evaluation
protocol as zero/train_drc.py so every learning curve is 100% apples-to-apples with DRC.

Two-stage curriculum (unfiltered -> medium; Hard is strictly held-out eval):
    python -m loop.train --run loop-unfiltered --dataset two-stage --device cuda --bf16 --cuda-bptt \
        --epochs 1 --envs 1360 --minibatches 4 --unroll 20 --init-ticks 8 --ticks 4 --iters 6000

Or explicit stage-by-stage (exact match to drc-unfiltered -> drc-medium):
    python -m loop.train --run loop64-unf --dataset boxoban --device cuda --bf16 --cuda-bptt
    python -m loop.train --run loop64-med --dataset medium --init runs/loop64-unf/best.pt ...
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from loop.model import SokoLoop, architecture, checkpoint_weights
from soko.env import ROOT, SokobanEnv
from zero.drc import CELLS, INVERSE, augment
from zero.paired import paired_rooms

DATA = Path(ROOT) / "data"
BOXOBAN = DATA / "boxoban-levels"
TWO_STAGE = ("boxoban", "medium")


def environment(args, name, n, train=False):
    limit = args.hard_max_steps if name == "hard" else args.max_steps
    env = SokobanEnv(n, max_steps=limit)
    env.end_on_deadlock(args.end_on_deadlock)
    folder = BOXOBAN / ("unfiltered" if name == "boxoban" else name)
    if train:
        for path in sorted((folder / "train").glob("*.txt"))[:args.train_files]:
            env.load_levels(path)
        levels = range(env.num_levels)
    else:
        levels = env.load_levels((folder if name == "hard" else folder / "valid") / "000.txt")
    if not levels or (not train and n > len(levels)):
        raise ValueError(f"{name}: insufficient levels ({len(levels)})")
    return env, levels


def gae(reward, value, last, terminal, timeout, timeout_value, gamma=0.99, lam=0.95):
    nxt = torch.cat((value[1:], last[None]))
    nxt = torch.where(timeout, timeout_value, nxt).masked_fill(terminal, 0)
    delta = reward + gamma * nxt - value
    carry = gamma * lam * ~(terminal | timeout)
    adv = torch.empty_like(value)
    tail = 0.0
    for t in reversed(range(len(value))):
        tail = delta[t] + carry[t] * tail
        adv[t] = tail
    return adv


def logprob(logp, action):
    return logp.gather(-1, action[..., None]).squeeze(-1)


def _rollout_step(model, obs, state, first, bf16, block):
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        logits, v, out_state = model.step_static(obs, state, first, block)
    lp = logits.log_softmax(-1)
    action = (logits - torch.empty_like(logits).exponential_().clamp_min(1e-20).log()).argmax(-1)
    return action, logprob(lp, action), v, out_state


class CapturedRollout:
    """One CUDA graph for fixed-batch live rollouts (no_grad)."""
    def __init__(self, model, obs, state, first, bf16, block=None, pool=None):
        self.obs = obs.clone()
        self.state = state.clone()
        self.first = first.clone()
        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.random.fork_rng(devices=[obs.device]), torch.cuda.stream(stream):
            for _ in range(3):
                _rollout_step(model, self.obs, self.state, self.first, bf16, block)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.out = _rollout_step(model, self.obs, self.state, self.first, bf16, block)
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, obs, state, first):
        self.obs.copy_(obs)
        self.state.copy_(state)
        self.first.copy_(first)
        self.graph.replay()
        action, lp, v, out_state = self.out
        return action.clone(), lp.clone(), v.clone(), out_state.clone()


def reset_indices(first):
    """Pack reset positions on CPU. Round to whole minibatches to reuse the compiled block."""
    batch = first.shape[1]
    ids = np.flatnonzero(first)
    padded = np.zeros(((len(ids) + batch - 1) // batch, batch), dtype=np.int64)
    padded.flat[:len(ids)] = ids
    return padded


def replay_sequence(model, state, block, obs_seq, first_seq, resets):
    """Batch independent work across the unroll, keeping only the actual recurrence serial."""
    steps, batch = first_seq.shape
    planes, boards, bh, bw = model._encode(obs_seq.flatten(0, 1))
    bias = model.block.attention_bias(bh, bw, boards.device, boards.dtype)
    block = model.block if block is None else block
    fresh = model.init_state(batch, bh * bw, boards.device, boards.dtype)
    # A new episode has no dependency on previous moves. Run its extra ticks BEFORE
    # the regular ones, in dense batches with the same shape as a normal tick.
    extra = model.init_ticks - model.ticks
    starts = fresh.expand(steps, -1, -1, -1)
    if extra and resets.numel():
        prefixes = []
        for ids in resets.unbind():
            subset = boards.index_select(0, ids)
            h = fresh
            for _ in range(extra):
                h = block(h, subset, bh, bw, bias)
            prefixes.append(h)
        # Only reset rows are selected below. Padded outputs never contribute gradients.
        rank = first_seq.flatten().cumsum(0).clamp_min_(1) - 1
        starts = torch.cat(prefixes).index_select(0, rank).unflatten(0, (steps, batch))
    states = []
    for t, board in enumerate(boards.unflatten(0, (steps, batch)).unbind()):
        state = torch.where(first_seq[t, :, None, None], starts[t], state)
        for _ in range(model.ticks):
            state = block(state, board, bh, bw, bias)
        states.append(state)
    logits, values = model._readout(torch.cat(states), planes)
    return logits.view(steps, batch, -1), values.view(steps, batch)


def _grad_step(model, state, bf16, entropy_coef, block, obs_seq, first_seq, act_seq, old_seq,
               adv_seq, tgt_seq, resets):
    model.zero_grad(set_to_none=False)
    if getattr(model, "_cuda_bptt", False):
        from loop.recurrent import ppo_grad
        return ppo_grad(model, state, entropy_coef, obs_seq, first_seq, act_seq, old_seq, adv_seq, tgt_seq)
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        if model.init_ticks >= model.ticks:
            logits, val = replay_sequence(model, state, block, obs_seq, first_seq, resets)
        else:
            # Inverted tick schedules need extra work on continuing states.
            logits, values = [], []
            for t in range(obs_seq.shape[0]):
                z, v, state = model.step_static(obs_seq[t], state, first_seq[t], block)
                logits.append(z)
                values.append(v)
            logits, val = torch.stack(logits), torch.stack(values)
        lp = logits.log_softmax(-1)
        sel = logprob(lp, act_seq)
        ent = -(lp.exp() * lp).sum(-1).mean()
        ratio = (sel - old_seq).exp()
        actor = -torch.minimum(ratio * adv_seq, ratio.clamp(0.8, 1.2) * adv_seq).mean()
        mse = F.mse_loss(val, tgt_seq)
        loss = actor + 0.5 * mse - entropy_coef * ent
        clip = ((ratio - 1).abs() > 0.2).float().mean()
    loss.backward()
    return torch.stack((loss.detach(), mse.detach(), ent.detach(), clip.detach()))


class CapturedUpdate:
    """One CUDA graph for fixed-shape BPTT forward + PPO loss + backward."""
    def __init__(self, model, inputs, state, bf16, entropy_coef, block=None, pool=None, stream=None, warmup=True):
        self.inputs = [x.clone() for x in inputs]
        self.state = state.clone()
        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        stream = stream if stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # The same kernels run for every reset count. A second full eager warmup
        # beside the captured activations would double peak memory.
        if warmup:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _grad_step(model, self.state, bf16, entropy_coef, block, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.stats = _grad_step(model, self.state, bf16, entropy_coef, block, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.grads = [(p, p.grad) for p in model.parameters()]

    def __call__(self, inputs, state):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.state.copy_(state)
        for param, grad in self.grads:
            param.grad = grad
        self.graph.replay()
        return self.stats.clone()


class Rollout:
    def __init__(self, args, name, rng, saved=None):
        self.args, self.rng = args, rng
        self.env, self.levels = environment(args, name, args.envs, train=True)
        self.gpu = None
        if args.megakernel and args.gpu_boards:
            from loop.gpu_rollout import GPUBoards
            self.gpu = GPUBoards(self.env)
        self.sym = np.zeros(args.envs, dtype=np.uint8)
        self.history = np.zeros((args.max_steps, args.envs), dtype=np.uint8)
        self.returns = np.zeros(args.envs)
        self.state = None
        if args.device == "cuda":
            self.cells_t = torch.as_tensor(CELLS, device="cuda", dtype=torch.long)
            self.raw_obs = torch.empty((args.envs, 10, 10), dtype=torch.uint8, pin_memory=True)
            self.sym_t = torch.zeros(args.envs, device="cuda", dtype=torch.long)
            self.first_t = torch.zeros(args.envs, device="cuda", dtype=torch.bool)
        ids = np.arange(args.envs)
        if saved is None:
            self.reset(ids)
        else:
            self.sym, self.history, self.returns, levels, steps = (
                saved[k].numpy() for k in ("sym", "history", "returns", "levels", "steps")
            )
            dtype = torch.bfloat16 if args.bf16 else torch.float32
            self.state = saved["state"].to(args.device, dtype)
            if args.device == "cuda":
                self.sym_t.copy_(torch.from_numpy(self.sym.astype(np.int64)))
            for t in range(int(steps.max()), -1, -1):
                start = ids[steps == t]
                if len(start):
                    self.env.reset(start, levels[start])
                if t:
                    self.env.step(self.history[np.maximum(steps - t, 0), ids])

        if self.gpu is not None:
            self.gpu.start(self)

    def snapshot(self):
        if self.gpu is not None:
            return self.gpu.snapshot(self.state)
        return dict(state=self.state, sym=torch.tensor(self.sym), history=torch.tensor(self.history),
                    returns=torch.tensor(self.returns), levels=torch.tensor(self.env.level),
                    steps=torch.tensor(self.env.steps))

    def reset(self, ids):
        fresh = self.rng.integers(self.levels.start, self.levels.stop, len(ids))
        self.env.reset(ids, fresh)
        if self.args.augment:
            self.sym[ids] = self.rng.integers(8, size=len(ids))
            if self.args.device == "cuda":
                self.sym_t.copy_(torch.from_numpy(self.sym.astype(np.int64)))
        self.returns[ids] = 0

    def observe(self):
        if self.args.device == "cuda":
            self.raw_obs.copy_(torch.from_numpy(self.env.obs))
            raw = self.raw_obs.to("cuda", non_blocking=True)
            if self.args.augment:
                return raw.view(-1, 100).gather(1, self.cells_t[self.sym_t]).view(-1, 10, 10)
            return raw
        return torch.tensor(augment(self.env.obs, self.sym), device=self.args.device)

    @torch.no_grad()
    def collect(self, model):
        if self.gpu is not None:
            return self.gpu.collect(model, self)
        a, env = self.args, self.env
        mk = None
        if a.megakernel:
            mk = getattr(model, "_megakernel", None)
            if mk is None:
                from loop.megakernel import Megakernel
                mk = model._megakernel = Megakernel(model)
            mk.refresh()
            if self.state is None:
                self.state = model.init_state(a.envs, 100, a.device, torch.bfloat16)
        use_graph = a.device == "cuda" and a.cuda_graphs and mk is None
        if use_graph and self.state is None:
            dtype = torch.bfloat16 if a.bf16 else torch.float32
            self.state = model.init_state(a.envs, 100, a.device, dtype)
        batch = SimpleNamespace(state=self.state)
        obs, actions, old, values = [], [], [], []
        first, terminal, timeout = np.zeros((3, a.unroll, a.envs), dtype=bool)
        reward = np.empty(first.shape, dtype=np.float32)
        final_obs, final_state = [], []
        completed = []
        wins = deaths = 0
        for t in range(a.unroll):
            first[t] = env.steps == 0
            obs.append(self.observe())
            if mk is not None:
                self.first_t.copy_(torch.from_numpy(first[t]))
                logits, v, self.state = mk(obs[-1], self.state, self.first_t)
                action = (logits - torch.empty_like(logits).exponential_().clamp_min(1e-20).log()).argmax(-1)
                actions.append(action)
                old.append(logprob(logits.log_softmax(-1), action))
                values.append(v)
            elif use_graph:
                self.first_t.copy_(torch.from_numpy(first[t]))
                graphs = getattr(model, "_rollout_graphs", None)
                if graphs is None:
                    graphs = model._rollout_graphs = {}
                    model._rollout_pool = torch.cuda.graph_pool_handle()
                    model._rollout_block = torch.compile(model.block.forward) if a.compile else None
                key = (model.init_ticks, model.ticks)
                runner = graphs.get(key)
                if runner is None:
                    runner = CapturedRollout(model, obs[-1], self.state, self.first_t,
                                             a.bf16, model._rollout_block, model._rollout_pool)
                    graphs[key] = runner
                action, lp_sel, v, self.state = runner(obs[-1], self.state, self.first_t)
                actions.append(action)
                old.append(lp_sel)
                values.append(v)
            else:
                logits, v, self.state = model(obs[-1], self.state, first[t])
                lp = logits.log_softmax(-1)
                action = (logits - torch.empty_like(logits).exponential_().clamp_min(1e-20).log()).argmax(-1)
                actions.append(action)
                old.append(logprob(lp, action))
                values.append(v)
            moves = INVERSE[self.sym, action.cpu().numpy()]
            self.history[env.steps, np.arange(a.envs)] = moves
            prev, dead = env.on_goal.copy(), env.deadlocked.copy()
            env.step(moves)
            reward[t] = (env.on_goal - prev) - 0.01 + 10.0 * env.solved - a.deadlock_penalty * (env.deadlocked - dead)
            self.returns += reward[t]
            terminal[t] = env.solved | (env.deadlocked & env.done)
            timeout[t] = env.done.astype(bool) & ~terminal[t]
            if timeout[t].any():
                ids = np.flatnonzero(timeout[t])
                final_obs.append(augment(env.obs[ids], self.sym[ids]))
                final_state.append(self.state.index_select(0, torch.as_tensor(ids, device=a.device)))
            ids = np.flatnonzero(env.done)
            if len(ids):
                completed.extend(self.returns[ids])
                wins += int(env.solved[ids].sum())
                deaths += int(env.deadlocked[ids].sum())
                self.reset(ids)

        batch.obs, batch.action, batch.old, batch.value = map(torch.stack, (obs, actions, old, values))
        batch.first = first
        batch.reward, batch.terminal, batch.timeout = (
            torch.as_tensor(x, device=a.device) for x in (reward, terminal, timeout)
        )
        value_of = mk if mk is not None else model
        last = value_of(self.observe(), self.state, torch.as_tensor(env.steps == 0, device=a.device))[1]
        boot = torch.zeros_like(batch.value)
        if final_obs:
            st = torch.cat(final_state, dim=0)
            final = torch.tensor(np.concatenate(final_obs), device=a.device)
            boot[batch.timeout] = value_of(final, st)[1]
        adv = gae(batch.reward, batch.value, last, batch.terminal, batch.timeout, boot, gamma=a.gamma, lam=a.lam)
        batch.target = adv + batch.value
        batch.adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        n = len(completed)
        batch.stats = dict(episodes=n, solve=wins / max(n, 1), dead=deaths / max(n, 1),
                           timeout=int(timeout.sum()) / max(n, 1), mean_return=sum(completed) / max(n, 1))
        return batch


def replay(model, b, ids):
    idx = torch.as_tensor(ids, device=b.obs.device)
    state = None if b.state is None else b.state.index_select(0, idx)
    logits, values = [], []
    for obs, first in zip(b.obs.index_select(1, idx), b.first[:, ids]):
        z, v, state = model(obs, state, first)
        logits.append(z)
        values.append(v)
    lp = torch.stack(logits).log_softmax(-1)
    return logprob(lp, b.action[:, idx]), torch.stack(values), -(lp.exp() * lp).sum(-1).mean()


def update(model, opt, b, args, rng):
    stats = []
    use_graph = args.device == "cuda" and args.cuda_graphs and b.state is not None
    first_t = torch.as_tensor(b.first, device=args.device) if use_graph else None
    for _ in range(args.epochs):
        for ids in np.split(rng.permutation(args.envs), args.minibatches):
            idx = torch.as_tensor(ids, device=args.device)
            if use_graph:
                if model.init_ticks > model.ticks and not args.cuda_bptt:
                    resets = reset_indices(b.first[:, ids])
                else:
                    resets = np.empty((0, len(ids)), dtype=np.int64)
                inputs = (b.obs.index_select(1, idx), first_t.index_select(1, idx),
                          b.action.index_select(1, idx), b.old.index_select(1, idx),
                          b.adv.index_select(1, idx), b.target.index_select(1, idx),
                          torch.as_tensor(resets, device=args.device))
                state = b.state.index_select(0, idx).contiguous()
                graphs = getattr(model, "_update_graphs", None)
                if graphs is None:
                    graphs = model._update_graphs = {}
                    # All variants replay serially. Use one capture stream so they can
                    # reuse the same allocation pool for saved BPTT activations.
                    model._update_pool = torch.cuda.graph_pool_handle()
                    model._update_stream = torch.cuda.Stream()
                    model._update_block = torch.compile(model.block.forward) if args.compile and not args.cuda_bptt else None
                key = (model.init_ticks, model.ticks, len(resets))
                runner = graphs.get(key)
                if runner is None:
                    runner = CapturedUpdate(model, inputs, state, args.bf16,
                                            args.entropy, model._update_block, model._update_pool,
                                            model._update_stream, warmup=not graphs)
                    graphs[key] = runner
                stats.append(runner(inputs, state))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            else:
                with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16):
                    lp, value, entropy = replay(model, b, ids)
                ratio = (lp - b.old[:, idx]).exp()
                adv = b.adv[:, idx]
                actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                mse = F.mse_loss(value, b.target[:, idx])
                loss = actor + 0.5 * mse - args.entropy * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                clip = ((ratio - 1).abs() > 0.2).float().mean()
                stats.append(torch.stack((loss, mse, entropy, clip)).detach())
    ev = 1 - (b.target - b.value).var(unbiased=False) / b.target.var(unbiased=False).clamp_min(1e-8)
    return dict(b.stats, explained=float(ev), **dict(zip(("loss", "value_mse", "entropy", "clip"),
                                                       torch.stack(stats).mean(0).tolist())))


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def greedy(model, args, name, n, episodes=None, it=0):
    env, levels = environment(args, name, n)
    env.reset(np.arange(n), list(levels[:n]))
    state, moves = None, []
    while not env.done.all():
        logits, _, state = model(torch.tensor(env.obs, device=args.device), state)
        action = logits.argmax(1).cpu().numpy()
        moves.append(action)
        env.step(action)
    won = env.solved.astype(bool)
    if episodes is not None:
        actions = np.stack(moves)
        for i in range(min(n, 4)):
            append(episodes, dict(run=args.run, step=it, group=i, member=0, group_size=1,
                                  level_id=f"{name}/{env.level_name(i)}", level=env.level_rows(i),
                                  max_steps=args.max_steps, actions=actions[:env.steps[i], i].tolist(),
                                  solved=bool(won[i])))
    return dict(greedy=float(won.mean()), dead=float(env.deadlocked.mean()),
                timeout=float((~won & ~env.deadlocked.astype(bool)).mean()),
                win_moves=float(env.steps[won].mean()) if won.any() else None)


@torch.no_grad()
def evaluate(model, args, name, episodes=None, it=0):
    model.eval()
    with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16):
        scores = greedy(model, args, name, args.eval_n, episodes, it)
        hard = greedy(model, args, "hard", args.hard_eval_n)
        diagnostic = distant_scores(model, args.device)
    model.train()
    return dict(scores, hard=hard["greedy"], hard_win_moves=hard["win_moves"], **diagnostic)


def distant_scores(model, device):
    board, desired = rooms()
    logits = model(board.to(device))[0].cpu()
    correct = (logits.argmax(1) == desired).view(-1, 2)
    p = logits.softmax(1)
    tv = 0.5 * (p[::2] - p[1::2]).abs().sum(1)
    return dict(distant=float(correct.all(1).float().mean()), distant_tv=float(tv.mean()))


rooms = lru_cache(maxsize=1)(paired_rooms)


def parse_schedule(spec):
    if not spec:
        return None
    pairs = []
    for item in spec.split(","):
        a, b = item.split(":")
        pair = (int(a), int(b))
        if min(pair) < 1:
            raise ValueError("tick schedule values must be positive")
        pairs.append(pair)
    return pairs


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    default_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default=default_dev)
    p.add_argument("--dataset", choices=("boxoban", "medium", "two-stage"), default="two-stage")
    p.add_argument("--train-files", type=int)
    p.add_argument("--promote", type=float, default=0.95, help="greedy valid threshold to advance boxoban -> medium")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--stage2-lr", type=float, default=1e-4, help="LR after auto-promoting to medium in two-stage mode")
    p.add_argument("--stage2-min-lr", type=float, default=2e-5, help="final cosine LR in stage 2 (two-stage mode)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--deadlock-penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--tick-schedule", help="optional batch-uniform init:ticks schedule, e.g. 4:2,8:4,16:8")
    for key, default in dict(width=64, heads=4, ff_mult=3, registers=12, head_dim=128,
                             ticks=4, init_ticks=8, max_steps=160, hard_max_steps=200,
                             envs=None, unroll=20, epochs=1, minibatches=4,
                             iters=6000, eval_every=100, eval_n=256, hard_eval_n=256).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key, default in (("augment", True), ("end-on-deadlock", True), ("bf16", None),
                         ("compile", False), ("cuda-graphs", True), ("megakernel", None), ("gpu-boards", True), ("cuda-bptt", None)):
        p.add_argument("--" + key, action=argparse.BooleanOptionalAction, default=default)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--init", help="path to SokoLoop checkpoint to initialize model weights from")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--eval-only", choices=("model", "best", "best-hard"), nargs="?", const="model")
    p.add_argument("--eval-ticks", help="comma-separated ticks for both first and subsequent moves")
    args = p.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        p.error("use a single run name")
    directory = Path(ROOT) / "runs" / args.run
    saved = None
    if args.resume or args.eval_only:
        saved = torch.load(directory / f"{args.eval_only or 'model'}.pt", map_location="cpu", weights_only=True)
        settings = dict(architecture(saved["args"]))
        settings.update(saved["args"])
        for k in ("resume", "eval_only", "eval_ticks", "device", "compile", "cuda_graphs", "init", "megakernel", "gpu_boards", "cuda_bptt"):
            settings.pop(k, None)
        p.set_defaults(**settings)
        args = p.parse_args()
        overrides = {"iters", "bf16", "eval_every", "eval_n", "hard_eval_n", "hard_max_steps",
                     "min_lr", "stage2_lr", "stage2_min_lr", "tick_schedule", "promote"}
        if args.eval_only:
            overrides.update(("ticks", "init_ticks"))
        for k, v in settings.items():
            if k not in overrides and getattr(args, k) != v:
                p.error(f"checkpoint requires {k}={v}")
    elif (directory / "metrics.jsonl").exists():
        p.error("run exists, use --resume or a new run name")
    if args.envs is None:
        args.envs = 1024 if args.device == "cuda" else (64 if args.device == "mps" else 32)
    args.bf16 = args.device == "cuda" and args.bf16 is not False
    if args.megakernel is None:  # small BF16 model on CUDA
        args.megakernel = (args.device == "cuda" and args.bf16 and
                           (args.width, args.heads, args.ff_mult, args.registers, args.head_dim) == (64, 4, 3, 12, 128))
    elif args.megakernel and args.device != "cuda":
        p.error("--megakernel requires --device cuda")
    if args.megakernel and (args.width, args.heads, args.ff_mult, args.registers, args.head_dim) != (64, 4, 3, 12, 128):
        p.error("--megakernel requires SokoLoop small")
    if args.cuda_bptt is None:
        args.cuda_bptt = args.megakernel and args.cuda_graphs and args.bf16
    if args.cuda_bptt and not (args.megakernel and args.cuda_graphs and args.bf16):
        p.error("--cuda-bptt requires BF16 CUDA graphs and the small megakernel")
    if args.registers < 0:
        p.error("--registers must be nonnegative")
    if any(type(v) is int and v < 1 for k, v in vars(args).items() if k not in ("seed", "registers")):
        p.error("counts must be positive")
    if args.envs % args.minibatches:
        p.error("--envs must be divisible by --minibatches")
    if args.eval_ticks and not args.eval_only:
        p.error("--eval-ticks requires --eval-only")
    if args.tick_schedule:
        parse_schedule(args.tick_schedule)
    return args, directory, saved


def main():
    args, directory, saved = arguments()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif args.device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    stages = TWO_STAGE if args.dataset == "two-stage" else (args.dataset,)
    model = SokoLoop(**architecture(vars(args)), ticks=args.ticks, init_ticks=args.init_ticks)
    model.to(args.device)
    model._cuda_bptt = args.cuda_bptt
    model.block.fast_attention = args.megakernel and args.compile and args.bf16 and not args.cuda_bptt
    stage, start, best, best_hard, elapsed, stage_start = 0, 0, -1.0, -1.0, 0.0, 0
    if saved:
        model.load_state_dict(checkpoint_weights(saved))
        stage, start, best, elapsed = (saved[k] for k in ("stage", "iter", "best", "elapsed"))
        best_hard = saved.get("best_hard", -1.0)
        stage_start = saved.get("stage_start", 0)
    elif args.init:
        init_ck = torch.load(args.init, map_location="cpu", weights_only=True)
        source = architecture(init_ck["args"])
        if source != architecture(vars(args)):
            raise ValueError(f"--init architecture mismatch: {source}")
        model.load_state_dict(checkpoint_weights(init_ck))
    if args.eval_only:
        counts = [int(x) for x in args.eval_ticks.split(",")] if args.eval_ticks else [None]
        for count in counts:
            if count is not None:
                model.init_ticks = model.ticks = count
            print(json.dumps(dict(iter=start, name=stages[stage], ticks=model.ticks, init_ticks=model.init_ticks,
                                  eval=evaluate(model, args, stages[stage]))), flush=True)
        return

    directory.mkdir(exist_ok=True, parents=True)
    metrics = directory / "metrics.jsonl"
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.device == "cuda")
    budget = model.budget()
    header = dict(config="soko_loop", args=vars(args), params=budget["params_total"],
                  budget=budget, stages=len(stages))
    if saved:
        if start >= args.iters:
            raise ValueError("set --iters above the saved update")
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if args.device == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        rng.bit_generator.state = saved["numpy_rng"]
        rows = [json.loads(s) for s in metrics.read_text().splitlines() if s.endswith("}")]
        retained = [header] + [r for r in rows if "iter" in r and r["iter"] <= start]
        metrics.with_suffix(".tmp").write_text("".join(json.dumps(r) + "\n" for r in retained))
        metrics.with_suffix(".tmp").replace(metrics)
    else:
        append(metrics, header)
    print(json.dumps(header), flush=True)

    rollout = Rollout(args, stages[stage], rng, saved["rollout"] if saved else None)
    del saved
    schedule = parse_schedule(args.tick_schedule)
    origin = time.monotonic() - elapsed
    for it in range(start + 1, args.iters + 1):
        begin = time.monotonic()
        if stage > 0 and args.stage2_lr is not None:
            hi = args.stage2_lr
            lo = args.stage2_min_lr if args.stage2_min_lr is not None else hi
            span = max(args.iters - stage_start - 1, 1)
            frac = min(1.0, max(0.0, (it - stage_start - 1) / span))
            lr = lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * frac))
            for group in opt.param_groups:
                group["lr"] = lr
        elif args.min_lr is not None:
            frac = (it - 1) / max(args.iters - 1, 1)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * frac))
            for group in opt.param_groups:
                group["lr"] = lr
        else:
            lr = args.lr
        if schedule:
            model.init_ticks, model.ticks = schedule[int(rng.integers(len(schedule)))]
        with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16, cache_enabled=False):
            batch = rollout.collect(model)
        collected = time.monotonic()
        stats = update(model, opt, batch, args, rng)
        updated = time.monotonic()
        moves = args.envs * args.unroll
        info = dict(iter=it, stage=stage + 1, name=stages[stage], transitions=it * moves)
        row = dict(info, **stats, lr=lr, ticks=model.ticks, init_ticks=model.init_ticks,
                   moves_s=moves / (updated - begin), rollout_s=moves / (collected - begin),
                   update_ms=(updated - collected) * 1000,
                   time=time.time(), min=(time.monotonic() - origin) / 60)
        append(metrics, row)
        print(json.dumps(row), flush=True)
        if it % args.eval_every and it != args.iters:
            continue
        model.init_ticks, model.ticks = args.init_ticks, args.ticks
        scores = evaluate(model, args, stages[stage], directory / "episodes.jsonl", it)
        elapsed = time.monotonic() - origin
        row = dict(info, eval=scores, min=elapsed / 60, time=time.time())
        append(metrics, row)
        print(json.dumps(row), flush=True)
        improved = scores["greedy"] > best
        best = max(best, scores["greedy"])
        improved_hard = scores["hard"] > best_hard
        best_hard = max(best_hard, scores["hard"])
        checkpoint = dict(model=model.state_dict(), optimizer=opt.state_dict(), args=vars(args),
                          iter=it, stage=stage, stage_start=stage_start, best=best, best_hard=best_hard,
                          elapsed=elapsed, rollout=rollout.snapshot(), torch_rng=torch.get_rng_state(),
                          numpy_rng=rng.bit_generator.state,
                          cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None)

        def save(filename):
            torch.save(checkpoint, directory / "checkpoint.tmp")
            (directory / "checkpoint.tmp").replace(directory / filename)

        if improved:
            save("best.pt")
        if improved_hard:
            save("best-hard.pt")
        if scores["greedy"] >= args.promote and stage + 1 < len(stages):
            save(f"stage{stage + 1}-final.pt")
            stage, best, stage_start = stage + 1, -1.0, it
            checkpoint.update(stage=stage, stage_start=stage_start, best=best, rollout=None)
            if it < args.iters:
                rollout = Rollout(args, stages[stage], rng)
        save("model.pt")


if __name__ == "__main__":
    main()
