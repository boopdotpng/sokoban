"""Check packed PPO replay, including all parameter gradients across episode resets."""
import torch

from loop.check_loop import random_boards
from loop.model import SokoLoop
from loop.train import replay_sequence, reset_indices


def check(device):
    torch.manual_seed(31)
    m = SokoLoop(ticks=2, init_ticks=4).to(device)
    obs = random_boards(12).to(device).view(4, 3, 10, 10)
    state = torch.randn(3, 112, 64, device=device, requires_grad=True)
    params = (state, *m.parameters())
    mixed = torch.tensor([[1, 0, 0], [1, 0, 1], [0, 0, 0], [1, 1, 0]], dtype=torch.bool)
    for mask in (mixed, torch.zeros_like(mixed), torch.ones_like(mixed), mixed):
        first = mask.to(device)
        ids = torch.as_tensor(reset_indices(mask.numpy()), device=device)
        h = state
        zs, vs = [], []
        for x, f in zip(obs, first):
            z, v, h = m.step_static(x, h, f)
            zs.append(z)
            vs.append(v)
        ref = torch.stack(zs), torch.stack(vs)
        actual = replay_sequence(m, state, None, obs, first, ids)
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-4)
        grad = tuple(torch.randn_like(x) for x in ref)
        torch.testing.assert_close(torch.autograd.grad(actual, params, grad),
                                   torch.autograd.grad(ref, params, grad), atol=5e-5, rtol=1e-3)
        print(f"{device} {int(mask.sum())} resets, {m.init_ticks}/{m.ticks} ticks: PASS")
        if mask.all():
            m.init_ticks = m.ticks


if __name__ == "__main__":
    torch.set_num_threads(2)
    check("cpu")
    if torch.cuda.is_available():
        check("cuda")
