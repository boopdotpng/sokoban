"""CUDA replay, BPTT and attention checks against independent FP32 autograd."""
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from loop.attention import Attention
from loop.check_loop import random_boards
from loop.model import SokoLoop
from loop.recurrent import replay_cuda
from loop.train import replay_sequence, reset_indices


def check_attention():
    q, k, v = torch.randn(8, 112, 3, 4, 16, dtype=torch.bfloat16, device="cuda").unbind(2)
    bias = torch.randn(1, 4, 112, 112, device="cuda") * 0.1
    args = [x.requires_grad_() for x in (q, k, v, bias)]
    ref = sdpa(*(x.float().transpose(1, 2) for x in args[:3]), attn_mask=bias).transpose(1, 2)
    out = Attention.apply(*args)
    grad = torch.randn_like(out)
    for x, y in zip((out, *torch.autograd.grad(out, args, grad)), (ref, *torch.autograd.grad(ref, args, grad))):
        assert (x-y).float().norm() < 0.01*y.float().norm()
    print("Attention forward and backward: PASS")


def check(ticks, init_ticks, steps):
    m = SokoLoop(ticks=ticks, init_ticks=init_ticks).cuda()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    b = 16
    obs = random_boards(steps*b).cuda().view(steps,b,10,10)
    first = torch.rand(steps,b,device="cuda") < 0.25
    first[:,0] = True
    first[:,1] = False
    state = torch.randn(b,112,64,device="cuda",requires_grad=True)
    params = dict(state=state, **dict(m.named_parameters()))
    ids = torch.as_tensor(reset_indices(first.cpu().numpy()), device="cuda")
    ref = replay_sequence(m, state, None, obs, first, ids)
    out = replay_cuda(m, state, obs, first)
    print(ticks, init_ticks, steps, "forward max abs", [(x-y).abs().max().item() for x,y in zip(ref,out)])
    grad = tuple(torch.randn_like(x) for x in ref)
    expected = torch.autograd.grad(ref, tuple(params.values()), grad)
    actual = torch.autograd.grad(out, tuple(params.values()), grad)
    errors = {}
    for name,x,y in zip(params,actual,expected):
        errors[name] = float((x-y).norm()/y.norm().clamp_min(1e-7))
    print("gradient relative L2", {k: round(v, 4) for k,v in errors.items()})
    assert all((x-y).abs().max() < 0.02 for x,y in zip(ref,out))
    assert all(e < 0.1 for e in errors.values())
    assert torch.count_nonzero(actual[0][0]) == 0
    print("BPTT: PASS")



def check_ppo(steps=20, batch=64):
    from loop.train import _grad_step

    torch.manual_seed(5)
    model = SokoLoop().cuda()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p)*0.03)
    obs = random_boards(steps*batch).view(steps, batch, 10, 10).cuda()
    first = torch.rand(steps, batch, device="cuda") < 0.13
    first[0, :3] = True
    state = torch.randn(batch, 112, 64, device="cuda")
    inputs = (model, state, False, 0.01, None, obs, first,
              torch.randint(4, (steps, batch), device="cuda"),
              torch.randn(steps, batch, device="cuda")*0.3-1.4,
              torch.randn(steps, batch, device="cuda"), torch.randn(steps, batch, device="cuda"),
              torch.as_tensor(reset_indices(first.cpu().numpy()), device="cuda"))
    ref = _grad_step(*inputs)
    grad = {k: p.grad.clone() for k, p in model.named_parameters()}
    model._cuda_bptt = True
    out = _grad_step(*inputs)
    torch.testing.assert_close(ref, out, rtol=0.01, atol=0.003)
    errors = {k: float((p.grad-grad[k]).norm()/grad[k].norm().clamp_min(1e-8)) for k,p in model.named_parameters()}
    print(f"PPO {steps} moves x {batch} boards, worst relative gradient L2 {max(errors.values()):.3%}")
    assert all(e < 0.1 for e in errors.values()), errors


if __name__ == "__main__":
    torch.manual_seed(11)
    check_attention()
    check(1,1,1)
    check(4,8,5)
    check_ppo()
    check_ppo(3, 340)  # two waves of boards on the 5090
