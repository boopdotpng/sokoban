"""Single-launch CUDA collection, with the CPU simulator used for level loading and resume."""
from types import SimpleNamespace

import numpy as np
import torch

from loop.megakernel import Megakernel, extension
from drc.model import CELLS, INVERSE


class GPUBoards:
    def __init__(self, env):
        levels = np.empty((env.num_levels, 100), np.uint8)
        for i in range(0, len(levels), env.n_envs):
            n = min(len(levels) - i, env.n_envs)
            env.reset(np.arange(n), np.arange(i, i+n))
            levels[i:i+n] = env.obs[:n].reshape(n, 100)
        self.levels = torch.as_tensor(levels, device="cuda")
        extension().prepare_levels(self.levels)
        self.cells = torch.as_tensor(CELLS, dtype=torch.uint8, device="cuda")
        self.inverse = torch.as_tensor(INVERSE, device="cuda")

    def start(self, rollout):
        e = rollout.env
        meta = np.stack((e.level, rollout.sym, e.steps, e.deadlocked), axis=1)
        self.meta = torch.as_tensor(meta, dtype=torch.int32, device="cuda")
        self.history = torch.as_tensor(rollout.history, device="cuda")
        self.returns = torch.as_tensor(rollout.returns, device="cuda", dtype=torch.float32)
        self.current = rollout.observe()

    def snapshot(self, state):
        level, sym, steps, _ = self.meta.cpu().unbind(1)
        return dict(state=state, sym=sym.byte(), history=self.history.cpu(),
                    returns=self.returns.double().cpu(), levels=level, steps=steps)

    @torch.no_grad()
    def collect(self, model, rollout):
        from loop.train import gae
        a = rollout.args
        mk = getattr(model, "_megakernel", None)
        if mk is None:
            mk = model._megakernel = Megakernel(model)
        else:
            mk.refresh()
        t, b = a.unroll, a.envs
        if rollout.state is None:
            rollout.state = model.init_state(b, 100, "cuda", torch.bfloat16)
        batch = SimpleNamespace(state=rollout.state)
        obs = self.current.new_empty((t+1, b, 10, 10))
        obs[0].copy_(self.current)
        final = torch.empty_like(obs[:-1])
        final_state = batch.state.new_empty((t, b, 112, 64))
        noise = torch.empty(t, b, 4, device="cuda").exponential_().clamp_min_(1e-20).log_().neg_()
        draws = torch.randint(len(self.levels) * (8 if a.augment else 1), (t, b), device="cuda", dtype=torch.int32)
        record = torch.empty(t, b, 9, device="cuda")
        scratch = torch.empty(b, 100, 64, device="cuda")
        logits = torch.empty(b, 4, device="cuda")
        batch.value = torch.empty(t, b, device="cuda")
        rollout.state = torch.empty_like(batch.state)
        mk.ext.rollout([self.levels, self.cells, self.inverse, noise, draws, self.meta, self.returns,
                        self.history, obs, final, final_state, record, batch.state, mk.params, mk.weights,
                        scratch, logits, batch.value, rollout.state],
                       model.ticks, model.init_ticks, a.end_on_deadlock, a.deadlock_penalty)
        self.current = obs[-1].clone()
        batch.obs = obs[:-1]
        act, batch.old, batch.reward, first, win, death, timeout, returns, terminal = record.unbind(-1)
        batch.action = act.long()
        batch.timeout, batch.terminal = timeout.bool(), terminal.bool()
        last = mk(self.current, rollout.state, self.meta[:, 2] == 0)[1]
        # Bootstrap truncations from the board before reset, with its own carried state.
        boot = torch.zeros_like(batch.value)
        ids = batch.timeout.flatten().nonzero().flatten()
        if ids.numel():
            boot.view(-1)[ids] = mk(final.flatten(0, 1)[ids], final_state.flatten(0, 1)[ids])[1]
        adv = gae(batch.reward, batch.value, last, batch.terminal, batch.timeout, boot, gamma=a.gamma, lam=a.lam)
        batch.target = adv + batch.value
        batch.adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        batch.first = first.bool().cpu().numpy()
        n, wins, deaths, trunc, total = torch.stack(
            [x.sum() for x in (terminal + timeout, win, death, timeout, returns)]).tolist()
        batch.stats = dict(episodes=int(n), solve=wins / max(n, 1), dead=deaths / max(n, 1),
                           timeout=trunc / max(n, 1), mean_return=total / max(n, 1))
        return batch
