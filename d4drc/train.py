"""Recurrent PPO trainer for D4-equivariant DRC (D4DRC) on live Sokoban boards.

Uses the exact same Boxoban splits, evaluation protocol, and viewer format as zero/train_drc.py.
Because D4DRC is strictly D4-equivariant, D4 data augmentation is mathematically redundant
(off by default; enable with --augment as a sanity check).

Example (5090, ~180k-param 64ch D4DRC, two-stage unfiltered -> medium):
    python -m d4drc.train --run d4drc-g8-1 --dataset two-stage --device cuda --bf16 --compile \
        --groups 8 --layers 3 --head-groups 16 --tick-schedule 4:2,8:4,16:8 \
        --envs 256 --unroll 20 --epochs 2 --minibatches 4 --iters 20000 --eval-every 100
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

from d4drc.model import D4DRC, architecture, select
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


def _rollout_step(model, obs, state, first, bf16, cells):
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        logits, v, out_state = model.step_static(obs, state, first, cells)
    lp = logits.log_softmax(-1)
    action = (logits - torch.empty_like(logits).exponential_().clamp_min(1e-20).log()).argmax(-1)
    return action, logprob(lp, action), v, out_state


class CapturedRollout:
    """One CUDA graph for fixed-batch live rollouts (no_grad)."""
    def __init__(self, model, obs, state, first, bf16, cells=None, pool=None):
        self.obs = obs.clone()
        self.state = tuple(x.clone() for x in state)
        self.first = first.clone()
        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.random.fork_rng(devices=[obs.device]), torch.cuda.stream(stream):
            for _ in range(3):
                _rollout_step(model, self.obs, self.state, self.first, bf16, cells)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.out = _rollout_step(model, self.obs, self.state, self.first, bf16, cells)
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, obs, state, first):
        self.obs.copy_(obs)
        for dst, src in zip(self.state, state):
            dst.copy_(src)
        self.first.copy_(first)
        self.graph.replay()
        action, lp, v, out_state = self.out
        return action.clone(), lp.clone(), v.clone(), tuple(x.clone() for x in out_state)


def _grad_step(model, state, bf16, entropy_coef, cells, obs_seq, first_seq, act_seq, old_seq,
               adv_seq, tgt_seq):
    model.zero_grad(set_to_none=False)
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        # Expand D4 base kernels once per minibatch and reuse across all unroll steps & ticks.
        expanded = model.expand_cells()
        logits, values = [], []
        for t in range(obs_seq.shape[0]):
            z, v, state = model.step_static(obs_seq[t], state, first_seq[t], cells, expanded=expanded)
            logits.append(z)
            values.append(v)
        lp = torch.stack(logits).log_softmax(-1)
        sel = logprob(lp, act_seq)
        val = torch.stack(values)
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
    def __init__(self, model, inputs, state, bf16, entropy_coef, cells=None, pool=None):
        self.inputs = [x.clone() for x in inputs]
        self.state = tuple(x.clone() for x in state)
        if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
            torch.autograd.graph.set_override_stale_capture_stream(True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _grad_step(model, self.state, bf16, entropy_coef, cells, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.stats = _grad_step(model, self.state, bf16, entropy_coef, cells, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.grads = [(p, p.grad) for p in model.parameters()]

    def __call__(self, inputs, state):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        for dst, src in zip(self.state, state):
            dst.copy_(src)
        for param, grad in self.grads:
            param.grad = grad
        self.graph.replay()
        return self.stats.clone()


class Rollout:
    def __init__(self, args, name, rng, saved=None):
        self.args, self.rng = args, rng
        self.env, self.levels = environment(args, name, args.envs, train=True)
        self.sym = np.zeros(args.envs, dtype=np.uint8)
        self.history = np.zeros((args.max_steps, args.envs), dtype=np.uint8)
        self.returns = np.zeros(args.envs)
        self.hard_prob = float(args.hard_replay)
        self.revisit_pen = float(args.revisit_penalty)
        self.hard_list, self.hard_pos = [], {}
        self.seen = [set() for _ in range(args.envs)] if self.revisit_pen > 0 else None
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
            if "hard_pool" in saved:
                self.hard_list = saved["hard_pool"].tolist()
                self.hard_pos = {lvl: i for i, lvl in enumerate(self.hard_list)}
            dtype = torch.bfloat16 if args.bf16 else torch.float32
            if args.device == "cuda":
                self.state = tuple(
                    x.to(args.device, dtype).contiguous(memory_format=torch.channels_last)
                    for x in saved["state"]
                )
                self.sym_t.copy_(torch.from_numpy(self.sym.astype(np.int64)))
            else:
                self.state = tuple(x.to(args.device, dtype) for x in saved["state"])
            for t in range(int(steps.max()), -1, -1):
                start = ids[steps == t]
                if len(start):
                    self.env.reset(start, levels[start])
                    if self.seen is not None:
                        for i in start:
                            self.seen[i] = {self.env.obs[i].tobytes()}
                if t:
                    self.env.step(self.history[np.maximum(steps - t, 0), ids])
                    if self.seen is not None:
                        for i in ids[steps >= t]:
                            self.seen[i].add(self.env.obs[i].tobytes())

    def snapshot(self):
        return dict(
            state=tuple(x.detach().cpu() for x in self.state) if self.state is not None else None,
            sym=torch.tensor(self.sym),
            history=torch.tensor(self.history),
            returns=torch.tensor(self.returns),
            levels=torch.tensor(self.env.level),
            steps=torch.tensor(self.env.steps),
            hard_pool=torch.tensor(self.hard_list, dtype=torch.int32),
        )

    def _hard_add(self, level_id):
        if level_id in self.hard_pos:
            return
        if len(self.hard_list) >= 16384:
            evict = int(self.rng.integers(len(self.hard_list)))
            del self.hard_pos[self.hard_list[evict]]
            self.hard_list[evict] = level_id
            self.hard_pos[level_id] = evict
        else:
            self.hard_pos[level_id] = len(self.hard_list)
            self.hard_list.append(level_id)

    def _hard_remove(self, level_id):
        pos = self.hard_pos.pop(level_id, None)
        if pos is not None:
            last = self.hard_list.pop()
            if pos < len(self.hard_list):
                self.hard_list[pos] = last
                self.hard_pos[last] = pos

    def reset(self, ids):
        fresh = self.rng.integers(self.levels.start, self.levels.stop, len(ids))
        if self.hard_prob > 0 and len(self.hard_list) >= 64:
            use_hard = self.rng.random(len(ids)) < self.hard_prob
            k = int(use_hard.sum())
            if k:
                picks = self.rng.integers(len(self.hard_list), size=k)
                fresh[use_hard] = np.fromiter((self.hard_list[j] for j in picks), dtype=np.int64, count=k)
        self.env.reset(ids, fresh)
        if self.seen is not None:
            for i in ids:
                self.seen[i] = {self.env.obs[i].tobytes()}
        if self.args.augment:
            self.sym[ids] = self.rng.integers(8, size=len(ids))
            if self.args.device == "cuda":
                self.sym_t.copy_(torch.from_numpy(self.sym.astype(np.int64)))
        self.returns[ids] = 0.0

    def observe(self):
        if self.args.device == "cuda":
            self.raw_obs.copy_(torch.from_numpy(self.env.obs))
            raw = self.raw_obs.to("cuda", non_blocking=True)
            if self.args.augment:
                return raw.view(-1, 100).gather(1, self.cells_t[self.sym_t]).view(-1, 10, 10)
            return raw
        if self.args.augment:
            return torch.tensor(augment(self.env.obs, self.sym), device=self.args.device)
        return torch.tensor(self.env.obs.copy(), device=self.args.device)

    @torch.no_grad()
    def collect(self, model):
        a, env = self.args, self.env
        use_graph = a.device == "cuda"
        if use_graph and self.state is None:
            dtype = torch.bfloat16 if a.bf16 else torch.float32
            self.state = tuple(
                torch.zeros(a.envs, model.width, 10, 10, device="cuda", dtype=dtype)
                .to(memory_format=torch.channels_last)
                for _ in range(2 * model.layers)
            )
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
            if use_graph:
                self.first_t.copy_(torch.from_numpy(first[t]))
                graphs = getattr(model, "_rollout_graphs", None)
                if graphs is None:
                    graphs = model._rollout_graphs = {}
                    model._rollout_pool = torch.cuda.graph_pool_handle()
                    model._rollout_cells = [torch.compile(c) for c in model.cells] if a.compile else None
                key = (model.init_ticks, model.ticks)
                runner = graphs.get(key)
                if runner is None:
                    runner = CapturedRollout(model, obs[-1], self.state, self.first_t,
                                             a.bf16, model._rollout_cells, model._rollout_pool)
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
            act_np = action.cpu().numpy()
            moves = INVERSE[self.sym, act_np] if a.augment else act_np.astype(np.uint8)
            self.history[env.steps, np.arange(a.envs)] = moves
            prev, dead = env.on_goal.copy(), env.deadlocked.copy()
            env.step(moves)
            reward[t] = (
                a.goal_reward * (env.on_goal - prev)
                - 0.01
                + 10.0 * env.solved
                - a.deadlock_penalty * (env.deadlocked - dead)
            )
            if self.seen is not None:
                for i in range(a.envs):
                    if not env.solved[i]:
                        key = env.obs[i].tobytes()
                        if key in self.seen[i]:
                            reward[t, i] -= self.revisit_pen
                        else:
                            self.seen[i].add(key)
            self.returns += reward[t]
            terminal[t] = env.solved | (env.deadlocked & env.done)
            timeout[t] = env.done.astype(bool) & ~terminal[t]
            if timeout[t].any():
                ids = np.flatnonzero(timeout[t])
                obs_to = augment(env.obs[ids], self.sym[ids]) if a.augment else env.obs[ids].copy()
                final_obs.append(obs_to)
                final_state.append(select(self.state, torch.as_tensor(ids, device=a.device)))
            ids = np.flatnonzero(env.done)
            if len(ids):
                completed.extend(self.returns[ids])
                wins += int(env.solved[ids].sum())
                deaths += int(env.deadlocked[ids].sum())
                if self.hard_prob > 0:
                    for i in ids:
                        lvl = int(env.level[i])
                        if env.solved[i]:
                            self._hard_remove(lvl)
                        else:
                            self._hard_add(lvl)
                self.reset(ids)

        batch.obs, batch.action, batch.old, batch.value = map(torch.stack, (obs, actions, old, values))
        batch.first = first
        batch.reward, batch.terminal, batch.timeout = (
            torch.as_tensor(x, device=a.device) for x in (reward, terminal, timeout)
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=a.bf16):
            last = model(self.observe(), self.state, env.steps == 0)[1]
            boot = torch.zeros_like(batch.value)
            if final_obs:
                st = tuple(torch.cat(xs) for xs in zip(*final_state))
                final = torch.tensor(np.concatenate(final_obs), device=a.device)
                boot[batch.timeout] = model(final, st)[1]
        adv = gae(batch.reward, batch.value, last, batch.terminal, batch.timeout, boot)
        batch.target = adv + batch.value
        batch.adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        n = len(completed)
        batch.stats = dict(
            episodes=n,
            solve=wins / max(n, 1),
            dead=deaths / max(n, 1),
            timeout=int(timeout.sum()) / max(n, 1),
            mean_return=sum(completed) / max(n, 1),
        )
        return batch


def replay(model, b, ids):
    idx = torch.as_tensor(ids, device=b.obs.device)
    state = None if b.state is None else select(b.state, idx)
    expanded = model.expand_cells()
    logits, values = [], []
    obs_seq = b.obs.index_select(1, idx)
    first_seq = torch.as_tensor(b.first[:, ids], device=b.obs.device, dtype=torch.bool)
    for t in range(obs_seq.shape[0]):
        z, v, state = model.step_static(obs_seq[t], state, first_seq[t], expanded=expanded)
        logits.append(z)
        values.append(v)
    lp = torch.stack(logits).log_softmax(-1)
    return logprob(lp, b.action[:, idx]), torch.stack(values), -(lp.exp() * lp).sum(-1).mean()


def update_fast(model, opt, b, args, rng):
    from d4drc.fast import fused_saved_tape_forward, fused_unroll_forward
    stats = []
    first_t = b.first if torch.is_tensor(b.first) else torch.as_tensor(b.first, device=args.device, dtype=torch.bool)
    if getattr(b, "saved_tape", None) is not None and args.epochs == 1 and args.minibatches == 1:
        with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16, cache_enabled=False):
            logits, value = fused_saved_tape_forward(model, b.obs, first_t, b.saved_tape)
        lp = logits.log_softmax(-1)
        sel = logprob(lp, b.action)
        entropy = -(lp.exp() * lp).sum(-1).mean()
        ratio = (sel - b.old).exp()
        actor = -torch.minimum(ratio * b.adv, ratio.clamp(0.8, 1.2) * b.adv).mean()
        mse = F.mse_loss(value, b.target)
        loss = actor + 0.5 * mse - args.entropy * entropy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        clip = ((ratio - 1).abs() > 0.2).float().mean()
        stats.append(torch.stack((loss, mse, entropy, clip)).detach())
    else:
        for _ in range(args.epochs):
            for ids in np.split(rng.permutation(args.envs), args.minibatches):
                idx = torch.as_tensor(ids, device=args.device)
                obs_mb = b.obs.index_select(1, idx)
                first_mb = first_t.index_select(1, idx)
                act_mb = b.action.index_select(1, idx)
                old_mb = b.old.index_select(1, idx)
                adv_mb = b.adv.index_select(1, idx)
                tgt_mb = b.target.index_select(1, idx)
                st_mb = tuple(
                    x.index_select(0, idx).contiguous(memory_format=torch.channels_last)
                    for x in b.state
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16, cache_enabled=False):
                    logits, value = fused_unroll_forward(model, obs_mb, first_mb, st_mb)
                lp = logits.log_softmax(-1)
                sel = logprob(lp, act_mb)
                entropy = -(lp.exp() * lp).sum(-1).mean()
                ratio = (sel - old_mb).exp()
                actor = -torch.minimum(ratio * adv_mb, ratio.clamp(0.8, 1.2) * adv_mb).mean()
                mse = F.mse_loss(value, tgt_mb)
                loss = actor + 0.5 * mse - args.entropy * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                clip = ((ratio - 1).abs() > 0.2).float().mean()
                stats.append(torch.stack((loss, mse, entropy, clip)).detach())
    ev = 1 - (b.target - b.value).var(unbiased=False) / b.target.var(unbiased=False).clamp_min(1e-8)
    return dict(
        b.stats,
        explained=float(ev),
        **dict(zip(("loss", "value_mse", "entropy", "clip"), torch.stack(stats).mean(0).tolist())),
    )


def extract_level_bank(args, name):
    env, _ = environment(args, name, min(args.envs, 4096), train=True)
    levels = np.empty((env.num_levels, 100), dtype=np.uint8)
    for i in range(0, len(levels), env.n_envs):
        n = min(len(levels) - i, env.n_envs)
        env.reset(np.arange(n), np.arange(i, i + n))
        levels[i : i + n] = env.obs[:n].reshape(n, 100)
    return levels


def update(model, opt, b, args, rng):
    if getattr(args, "fast", False):
        return update_fast(model, opt, b, args, rng)
    stats = []
    use_graph = args.device == "cuda" and b.state is not None
    first_t = torch.as_tensor(b.first, device=args.device) if use_graph else None
    for _ in range(args.epochs):
        for ids in np.split(rng.permutation(args.envs), args.minibatches):
            idx = torch.as_tensor(ids, device=args.device)
            if use_graph:
                inputs = (
                    b.obs.index_select(1, idx),
                    first_t.index_select(1, idx),
                    b.action.index_select(1, idx),
                    b.old.index_select(1, idx),
                    b.adv.index_select(1, idx),
                    b.target.index_select(1, idx),
                )
                state = tuple(
                    x.index_select(0, idx).contiguous(memory_format=torch.channels_last)
                    for x in b.state
                )
                graphs = getattr(model, "_update_graphs", None)
                if graphs is None:
                    graphs = model._update_graphs = {}
                    model._update_pool = torch.cuda.graph_pool_handle()
                    model._update_cells = [torch.compile(c) for c in model.cells] if args.compile else None
                key = (model.init_ticks, model.ticks)
                runner = graphs.get(key)
                if runner is None:
                    runner = CapturedUpdate(model, inputs, state, args.bf16,
                                            args.entropy, model._update_cells, model._update_pool)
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
    return dict(
        b.stats,
        explained=float(ev),
        **dict(zip(("loss", "value_mse", "entropy", "clip"), torch.stack(stats).mean(0).tolist())),
    )


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def greedy(model, args, name, n, episodes=None, it=0):
    env, levels = environment(args, name, n)
    env.reset(np.arange(n), list(levels[:n]))
    state, moves = None, []
    while not env.done.all():
        logits, _, state = model(torch.tensor(env.obs.copy(), device=args.device), state)
        action = logits.argmax(1).cpu().numpy()
        moves.append(action)
        env.step(action)
    won = env.solved.astype(bool)
    if episodes is not None:
        actions = np.stack(moves)
        for i in range(min(n, 4)):
            append(
                episodes,
                dict(
                    run=args.run,
                    step=it,
                    group=i,
                    member=0,
                    group_size=1,
                    level_id=f"{name}/{env.level_name(i)}",
                    level=env.level_rows(i),
                    max_steps=args.max_steps,
                    actions=actions[: env.steps[i], i].tolist(),
                    solved=bool(won[i]),
                ),
            )
    return dict(
        greedy=float(won.mean()),
        dead=float(env.deadlocked.mean()),
        timeout=float((~won & ~env.deadlocked.astype(bool)).mean()),
        win_moves=float(env.steps[won].mean()) if won.any() else None,
    )


def distant_scores(model, device):
    board, desired = rooms()
    logits = model(board.to(device))[0].cpu()
    correct = (logits.argmax(1) == desired).view(-1, 2)
    p = logits.softmax(1)
    tv = 0.5 * (p[::2] - p[1::2]).abs().sum(1)
    return dict(distant=float(correct.all(1).float().mean()), distant_tv=float(tv.mean()))


rooms = lru_cache(maxsize=1)(paired_rooms)


@torch.no_grad()
def evaluate(model, args, name, episodes=None, it=0):
    model.eval()
    with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16):
        scores = greedy(model, args, name, args.eval_n, episodes, it)
        hard = greedy(model, args, "hard", args.hard_eval_n)
        diagnostic = distant_scores(model, args.device)
    model.train()
    return dict(scores, hard=hard["greedy"], hard_win_moves=hard["win_moves"], **diagnostic)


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
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--dataset", choices=("boxoban", "medium", "two-stage"), default="two-stage")
    p.add_argument("--train-files", type=int)
    p.add_argument("--promote", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--lr-flat-frac", type=float, default=0.0,
                   help="hold LR flat in Stage 1 and first fraction of final stage before cosine decay")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--goal-reward", type=float, default=1.0, help="per-box-on-goal shaping reward")
    p.add_argument("--deadlock-penalty", type=float, default=0.0)
    p.add_argument("--revisit-penalty", type=float, default=0.0)
    p.add_argument("--hard-replay", type=float, default=0.0)
    p.add_argument("--forget-bias", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--tick-schedule", help="comma-separated init:ticks pairs, e.g. 4:2,8:4,16:8")
    for key, default in dict(
        groups=8,
        layers=3,
        head_groups=16,
        enc_layers=1,
        ticks=4,
        init_ticks=8,
        max_steps=120,
        hard_max_steps=200,
        envs=None,
        unroll=20,
        epochs=2,
        minibatches=4,
        iters=20000,
        eval_every=100,
        eval_n=128,
        hard_eval_n=128,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    for key, default in (
        ("augment", False),
        ("end-on-deadlock", True),
        ("bf16", None),
        ("compile", False),
        ("tied", False),
        ("fast", False),
    ):
        p.add_argument("--" + key, action=argparse.BooleanOptionalAction, default=default)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--init", help="path to D4DRC checkpoint to initialize weights from")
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
        settings = dict(
            architecture(saved["args"]),
            hard_replay=0.0,
            revisit_penalty=0.0,
            forget_bias=1.0,
            enc_layers=1,
            lr_flat_frac=0.0,
            goal_reward=1.0,
            weight_decay=0.01,
        )
        settings.update(saved["args"])
        for k in ("resume", "eval_only", "eval_ticks", "device", "compile", "init", "fast"):
            settings.pop(k, None)
        p.set_defaults(**settings)
        args = p.parse_args()
        overrides = {
            "iters",
            "bf16",
            "eval_every",
            "eval_n",
            "hard_eval_n",
            "hard_max_steps",
            "min_lr",
            "lr_flat_frac",
            "tick_schedule",
            "hard_replay",
            "revisit_penalty",
            "goal_reward",
            "deadlock_penalty",
        }
        if args.eval_only:
            overrides.update(("ticks", "init_ticks"))
        for k, v in settings.items():
            if k not in overrides and getattr(args, k) != v:
                p.error(f"checkpoint requires {k}={v}")
    elif (directory / "metrics.jsonl").exists():
        p.error("run exists, use --resume or a new run name")
    if not 0.0 <= args.hard_replay < 1.0 or args.revisit_penalty < 0.0:
        p.error("--hard-replay must be in [0, 1) and --revisit-penalty nonnegative")
    if args.envs is None:
        args.envs = 256 if args.device == "cuda" else 32
    args.bf16 = args.device == "cuda" and args.bf16 is not False
    if any(type(v) is int and v < 1 for k, v in vars(args).items() if k != "seed"):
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
    model = D4DRC(**architecture(vars(args)), ticks=args.ticks, init_ticks=args.init_ticks)
    model.to(args.device)
    if args.device == "cuda":
        model.to(memory_format=torch.channels_last)
    stage, start, best, best_hard, elapsed = 0, 0, -1.0, -1.0, 0.0
    stage_start = 0
    if saved:
        model.load_state_dict(saved["model"])
        stage, start, best, elapsed = (saved[k] for k in ("stage", "iter", "best", "elapsed"))
        best_hard = saved.get("best_hard", -1.0)
        stage_start = saved.get("stage_start", 0)
    elif args.init:
        init_ck = torch.load(args.init, map_location="cpu", weights_only=True)
        source = architecture(init_ck["args"])
        if source != architecture(vars(args)):
            raise ValueError(f"--init architecture mismatch: {source}")
        model.load_state_dict(init_ck["model"])
    if args.eval_only:
        counts = [int(x) for x in args.eval_ticks.split(",")] if args.eval_ticks else [None]
        for count in counts:
            if count is not None:
                model.init_ticks = model.ticks = count
            print(
                json.dumps(
                    dict(
                        iter=start,
                        name=stages[stage],
                        ticks=model.ticks,
                        init_ticks=model.init_ticks,
                        eval=evaluate(model, args, stages[stage]),
                    )
                ),
                flush=True,
            )
        return

    directory.mkdir(exist_ok=True, parents=True)
    metrics = directory / "metrics.jsonl"
    opt = torch.optim.AdamW(
        model.param_groups(args.weight_decay),
        lr=args.lr,
        fused=(args.device == "cuda"),
    )
    budget = model.budget()
    header = dict(config="d4drc", args=vars(args), params=budget["params_total"], budget=budget, stages=len(stages))
    if saved:
        if start >= args.iters:
            raise ValueError("set --iters above the saved update")
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        torch.random.set_rng_state(saved["torch_rng"])
        if args.device == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        if metrics.exists():
            kept = [
                line
                for line in metrics.read_text().splitlines()
                if json.loads(line).get("iter", 0) <= start
            ]
            metrics.write_text("\n".join(kept) + ("\n" if kept else ""))
    else:
        append(metrics, header)

    print(json.dumps(header), flush=True)
    if args.fast:
        from d4drc.fast import GPURollout
        if args.device != "cuda":
            raise ValueError("--fast requires --device cuda")
        rollout = GPURollout(args, extract_level_bank(args, stages[stage]), rng)
    else:
        rollout = Rollout(args, stages[stage], rng, saved["rollout"] if saved else None)
    schedule = parse_schedule(args.tick_schedule)
    episodes = directory / "episodes.jsonl"
    clock = time.perf_counter()
    moves_per = args.envs * args.unroll

    def checkpoint(path, it):
        state = dict(
            args=vars(args),
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            stage=stage,
            stage_start=stage_start,
            iter=it,
            best=best,
            best_hard=best_hard,
            elapsed=elapsed + time.perf_counter() - clock,
            rng=rng.bit_generator.state,
            torch_rng=torch.random.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None,
            rollout=None if args.fast else rollout.snapshot(),
        )
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    for it in range(start + 1, args.iters + 1):
        if args.min_lr is not None:
            if args.lr_flat_frac > 0.0 and stage + 1 < len(stages):
                lr_now = args.lr
            else:
                s_tot = max(args.iters - stage_start - 1, 1)
                s_flat = int(round(s_tot * args.lr_flat_frac))
                s_pos = it - 1 - stage_start
                if s_pos <= s_flat:
                    lr_now = args.lr
                else:
                    frac = min(1.0, (s_pos - s_flat) / max(s_tot - s_flat, 1))
                    lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
        if schedule is not None:
            model.init_ticks, model.ticks = schedule[int(rng.integers(len(schedule)))]
        t0 = time.perf_counter()
        batch = rollout.collect(model, gae) if args.fast else rollout.collect(model)
        t_roll = time.perf_counter() - t0
        stats = update(model, opt, batch, args, rng)
        dt = time.perf_counter() - t0
        row = dict(
            iter=it,
            stage=stage,
            name=stages[stage],
            transitions=it * moves_per,
            **stats,
            ticks=model.ticks,
            init_ticks=model.init_ticks,
            moves_s=moves_per / dt,
            rollout_ms=t_roll * 1000.0,
            update_ms=(dt - t_roll) * 1000.0,
            time=time.time(),
            min=(elapsed + time.perf_counter() - clock) / 60.0,
        )
        if args.min_lr is not None:
            row["lr"] = opt.param_groups[0]["lr"]
        append(metrics, row)
        if it % args.eval_every == 0 or it == args.iters:
            saved_ticks = (model.init_ticks, model.ticks)
            model.init_ticks, model.ticks = args.init_ticks, args.ticks
            scores = evaluate(model, args, stages[stage], episodes, it)
            model.init_ticks, model.ticks = saved_ticks
            ev_row = dict(
                iter=it,
                stage=stage,
                name=stages[stage],
                transitions=it * moves_per,
                eval=scores,
                min=(elapsed + time.perf_counter() - clock) / 60.0,
                time=time.time(),
            )
            append(metrics, ev_row)
            print(
                f"it={it:5d} [{stages[stage]}] valid={scores['greedy']:.3f} hard={scores['hard']:.3f} "
                f"dead={scores['dead']:.3f} dist={scores['distant']:.2f} "
                f"moves/s={row['moves_s']:.0f}",
                flush=True,
            )
            if scores["greedy"] > best:
                best = scores["greedy"]
                checkpoint(directory / "best.pt", it)
            if scores["hard"] > best_hard:
                best_hard = scores["hard"]
                checkpoint(directory / "best-hard.pt", it)
            if stage + 1 < len(stages) and scores["greedy"] >= args.promote:
                stage += 1
                stage_start = it
                best = -1.0
                if args.fast:
                    from d4drc.fast import GPURollout
                    rollout = GPURollout(args, extract_level_bank(args, stages[stage]), rng)
                else:
                    rollout = Rollout(args, stages[stage], rng)
                print(f"promoted -> {stages[stage]} at iter {it}", flush=True)
            checkpoint(directory / "model.pt", it)


if __name__ == "__main__":
    main()
