"""Fused CUDA PPO update and a differentiable recurrent-only path for parity tests."""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}{'a' if major >= 9 else ''}"
    return load(name=f"sokoloop_bptt_sm{arch}", sources=[str(Path(__file__).with_suffix(".cu"))],
                extra_cuda_cflags=["-O3", "--use_fast_math", "-Xptxas=-v",
                                   f"-gencode=arch=compute_{arch},code=sm_{arch}"])


def tiles(w):
    return (w.reshape(-1, 8, 4, 2, 4, 2).permute(0, 1, 4, 2, 3, 5)
            .contiguous().reshape(-1).bfloat16())


def pack_tiles(weights):
    # Store the matrix and its transpose as independent 64x64 tiles.
    qkv, proj, up, down, gate = (a.view(-1, 64) for a in
                                weights.split([12288, 4096, 12288, 12288, 4096]))
    down = down.view(64, 192)
    mats = torch.cat([a.reshape(-1, 64, 64) for a in (qkv, proj, up)] +
                     [down.view(64, 3, 64).transpose(0, 1), gate[None]])
    forward = torch.cat([tiles(mats[:7]),
                         tiles(down.view(8, 8, 3, 64).transpose(1, 2).reshape(-1, 64)),
                         tiles(gate)])
    transposed = tiles(mats.transpose(1, 2))
    return forward, transposed


class Recurrent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, boards, first, params_fwd, params_grad, weights, ticks, init_ticks):
        forward, transposed = pack_tiles(weights)
        out, tape = extension().run(state, boards, first, params_fwd, forward, first, ticks, init_ticks, False)
        ctx.save_for_backward(boards, first, params_fwd, transposed, tape)
        ctx.counts = ticks, init_ticks
        return out

    @staticmethod
    def backward(ctx, grad):
        ds, db, dp, dw = extension().run(grad.contiguous(), *ctx.saved_tensors, *ctx.counts, True)
        return ds, db, None, None, dp, dw, None, None


def replay_cuda(model, state, obs, first):
    from loop.megakernel import pack
    planes, boards, _, _ = model._encode(obs.flatten(0, 1))
    params_fwd, params_grad, weights = pack(model, training=True)
    states = Recurrent.apply(state.float(), boards.float().contiguous(), first, params_fwd, params_grad, weights,
                             model.ticks, model.init_ticks)
    z, v = model._readout(states.flatten(0, 1), planes)
    return z.view(*first.shape, -1), v.view(first.shape)


def ppo_grad(model, state, entropy, obs, first, action, old, adv, target):
    """Fuse encoder, ticks, policy, PPO loss and reverse sweep over the entire minibatch."""
    from loop.megakernel import pack
    params_fwd, params_grad, weights = pack(model, training=True)
    with torch.no_grad():
        w, wt = pack_tiles(weights)
        stats, dp, dw = extension().ppo([obs, first, action, old, adv, target, state.float(), params_fwd, w, wt],
                                       model.ticks, model.init_ticks, entropy)
    # Only the adjoints of the parameter packing remain (lookup table + compact bias).
    torch.autograd.backward((params_grad, weights), (dp, dw))
    return stats
