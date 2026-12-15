"""python -m tests.check_rl after building the simulator and generating levels."""
import numpy as np
import torch
from torch import nn

from scripts.watch import render
from zero.model import Grid
from zero.rl import advantages, make_game, play, update, move_advantages


torch.set_num_threads(2)
torch.manual_seed(1)
wins = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
a = advantages(wins, 4)
torch.testing.assert_close(a[:4], torch.tensor([-1., -1., -1., 3.]) / 3**0.5)
assert not a[4:].any() and not advantages(1 - wins, 4)[4:].any()

# All attempts lose. Penalize only the last live push in each deadlock.
case = dict(wins=torch.zeros(3), live=torch.tensor([[1,1,1],[0,1,1],[0,1,1]], dtype=torch.bool),
            deadlocked=torch.tensor([True, False, True]))
assert not move_advantages(case, 3, 0).any()
torch.testing.assert_close(move_advantages(case, 3, 2),
                           torch.tensor([[-2.,0,0],[0,0,0],[0,0,-2.]]))

agent = nn.Module()
agent.grid = Grid()
agent.think = 0
agent.policy = nn.Linear(64, 4)
env = make_game(32, 12)
roll = play(agent, env, np.arange(8).repeat(4), "cpu")
assert np.array_equal(roll["live"].sum(0).numpy(), env.steps)
assert (roll["obs"][0].view(8, 4, 10, 10) == roll["obs"][0, ::4, None]).all()
with torch.no_grad():
    state = agent.grid.encode(roll["obs"][0])
    for t, action in enumerate(roll["actions"]):
        logp = agent.policy(agent.grid.read(state)).log_softmax(1)
        torch.testing.assert_close(logp[torch.arange(32), action], roll["old"][t])
        state = agent.grid.step(state, action)
stats = update(agent, torch.optim.AdamW(agent.parameters()), roll, 4, penalty=2)
assert all(np.isfinite(list(stats.values())))
data = '{"config":"grid","args":{"iters":4}}\n{"iter":4,"eval":{"acc":1}}\n{"iter":'
screen, done = render("test", "local", data)
assert done and "100.000%" in screen
print("Passed group normalization, rollout masking, action replay, update and dashboard checks.")

# Group-relative efficiency matters only for successful attempts.
race = dict(wins=torch.tensor([1,1,0,0]), deadlocked=torch.zeros(4, dtype=torch.bool),
            live=torch.arange(10)[:, None] < torch.tensor([3,9,1,10]))
base = move_advantages(race, 4, 0)
fast = move_advantages(race, 4, 0, 0.2)
assert fast[0,0] > base[0,0] and fast[0,1] < base[0,1]
torch.testing.assert_close(fast[:,2:], base[:,2:])
race["wins"].fill_(1)
assert move_advantages(race, 4, 0, 0.2)[0,2] > 0

state = agent.grid.encode(roll["obs"][0])
before = state.detach().clone()
original = agent.grid.read(state)
params = sum(p.numel() for p in agent.parameters())
agent.think = 2
features, rules = agent.grid.policy_read(state, agent.think)
torch.testing.assert_close(state, before)
torch.testing.assert_close(original, rules)
assert not torch.equal(features, rules)
assert sum(p.numel() for p in agent.parameters()) == params
roll = play(agent, env, np.arange(8).repeat(4), "cpu")
with torch.no_grad():
    state = agent.grid.encode(roll["obs"][0])
    for t, action in enumerate(roll["actions"]):
        policy, _ = agent.grid.policy_read(state, 2)
        logp = agent.policy(policy).log_softmax(1)
        torch.testing.assert_close(logp[torch.arange(32), action], roll["old"][t])
        state = agent.grid.step(state, action)
stats = update(agent, torch.optim.AdamW(agent.parameters()), roll, 4, efficiency=0.2)
assert all(np.isfinite(list(stats.values())))
print("Passed winner-only speed signal and shared-weight thinking checks.")

if torch.cuda.is_available():
    from zero.rl import GraphSampler

    agent.to("cuda", memory_format=torch.channels_last)
    ids = np.arange(8).repeat(4)
    bf16 = torch.cuda.is_bf16_supported()
    sampler = GraphSampler(agent, env.max_steps, bf16)
    for offset in (0, 8):
        torch.manual_seed(42)
        expected = play(agent, env, ids + offset, "cuda", bf16=bf16)
        torch.manual_seed(42)
        actual = play(agent, env, ids + offset, "cuda", bf16=bf16, sampler=sampler)
        for key in ("actions", "old", "live"):
            torch.testing.assert_close(actual[key], expected[key])
        fresh = play(agent, env, ids + offset, "cuda", bf16=bf16, sampler=sampler)
        assert not torch.equal(actual["actions"], fresh["actions"])
        with torch.no_grad():
            agent.policy.weight.neg_()
    print("Verified CUDA rollout replay, fresh randomness and updated weights.")
