"""Cross-check complete augmented rollouts against the C++ simulator and one-step policy."""
from types import SimpleNamespace

import numpy as np
import torch

from loop.model import SokoLoop
from loop.train import Rollout, environment, logprob
from zero.drc import augment, INVERSE


@torch.no_grad()
def check():
    torch.manual_seed(42)
    model = SokoLoop(ticks=2, init_ticks=3).cuda()
    a = SimpleNamespace(gamma=0.99, lam=0.95, max_steps=11, unroll=24, envs=128, device="cuda", train_files=1,
                        augment=True, megakernel=True, gpu_boards=True, bf16=True,
                        end_on_deadlock=True, deadlock_penalty=0.25)
    rng = np.random.default_rng(9)
    sim, _ = environment(a, "boxoban", a.envs, train=True)
    for end in (True, False):
        a.end_on_deadlock = end
        sim.end_on_deadlock(end)
        roll = Rollout(a, "boxoban", rng)
        # Preselect levels and symmetries, then replay exactly the same draws in the simulator.
        start = roll.snapshot()
        random = torch.cuda.get_rng_state()
        torch.empty(a.unroll, a.envs, 4, device="cuda").exponential_()
        draws = torch.randint(sim.num_levels * 8, (a.unroll, a.envs), device="cuda", dtype=torch.int32).cpu().numpy()
        torch.cuda.set_rng_state(random)
        b = roll.collect(model)
        obs, actions = b.obs.cpu().numpy(), b.action.cpu().numpy()
        sym = start["sym"].numpy().copy()
        sim.reset(np.arange(a.envs), start["levels"].numpy())
        state = b.state
        for t in range(a.unroll):
            np.testing.assert_array_equal(augment(sim.obs, sym), obs[t])
            np.testing.assert_array_equal(sim.steps == 0, b.first[t])
            z, v, state = model._megakernel(b.obs[t], state, b.first[t])
            torch.testing.assert_close(v, b.value[t], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(logprob(z.log_softmax(-1), b.action[t]), b.old[t], atol=1e-5, rtol=1e-5)
            prev, dead = sim.on_goal.copy(), sim.deadlocked.copy()
            sim.step(INVERSE[sym, actions[t]])
            r = sim.on_goal - prev - 0.01 + 10 * sim.solved - 0.25 * (sim.deadlocked - dead)
            np.testing.assert_allclose(r, b.reward[t].cpu().numpy(), atol=1e-6)
            term = sim.solved | (sim.deadlocked & sim.done)
            np.testing.assert_array_equal(term, b.terminal[t].cpu().numpy())
            np.testing.assert_array_equal(sim.done & ~term, b.timeout[t].cpu().numpy())
            ids = np.flatnonzero(sim.done)
            sym[ids] = draws[t, ids] // sim.num_levels
            sim.reset(ids, draws[t, ids] % sim.num_levels)
        np.testing.assert_array_equal(augment(sim.obs, sym), roll.gpu.current.cpu().numpy())
        torch.testing.assert_close(state, roll.state)
        restored = Rollout(a, "boxoban", rng, roll.snapshot())
        torch.testing.assert_close(restored.gpu.current, roll.gpu.current)
        torch.testing.assert_close(restored.gpu.meta, roll.gpu.meta)
        print(f"{a.envs * a.unroll} moves, end_on_deadlock={end}, {b.stats['episodes']} episodes: PASS")


if __name__ == "__main__":
    check()
