"""Run with python -m tests.check_grid after python -m scripts.make_pretrain."""
import numpy as np
import torch

from zero.data import PLAYER, make_env, outcomes
from zero.memory import pairs
from zero.model import Grid

torch.set_num_threads(4)
board, actions, direction, unchanged = pairs("cpu")
n = len(board)
env = make_env("valid", n, len(actions) + 1)
# Match each scenario to its source level using its full initial board.
levels = make_env("valid", env.num_levels, 33)
levels.reset(np.arange(env.num_levels), np.arange(env.num_levels))
ids = {x.tobytes(): i for i, x in enumerate(levels.obs)}
env.reset(np.arange(n), np.array([ids[x.tobytes()] for x in board.numpy()]))
for t, action in enumerate(actions, 1):
    env.step(action.numpy().astype(np.uint8))
    assert not env.done.any()
    if t % 2 == 0:
        obs = torch.tensor(env.obs)
        assert torch.equal(obs & PLAYER, board & PLAYER)
        actual = outcomes(obs)[torch.arange(n), direction.repeat(2)]
        assert torch.equal(actual, torch.cat([torch.ones_like(unchanged), unchanged]))

model = Grid()
pred = model(board[:3], actions[:4, :3])
assert pred.shape == (5, 3, 4, 5)
torch.testing.assert_close(pred[:3], model(board[:3], actions[:2, :3]))
pred[-1].sum().backward()
assert model.write.weight.grad.abs().sum() > 0
print(f"Verified {n // 2} pairs, causal predictions, and recurrent gradients.")

# Global readout mixes distant cells, never different examples or future states.
global_model = Grid(attention=True)
assert sum(p.numel() for p in global_model.parameters()) < sum(p.numel() for p in model.parameters())
x = torch.randn(2, 64, 10, 10, requires_grad=True)
y = global_model.read[4](x)
grad = torch.autograd.grad(y[0, 0, 0, 0], x)[0]
assert grad[0, :, 9, 9].abs().sum() > 0 and not grad[1].any()
pred = global_model(board[:3], actions[:4, :3])
torch.testing.assert_close(pred[:3], global_model(board[:3], actions[:2, :3]))
state = global_model.encode(board[:3])
torch.testing.assert_close(global_model.policy_read(state, 2)[1], global_model.read(state))
print("Verified global attention reach, example isolation, causality and rules readout.")
