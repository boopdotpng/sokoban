"""Parity + speed check of the CUDA megakernel against SokoLoop.step_static (run on a CUDA GPU).

    python -m loop.check_megakernel [--batch 1024] [--checkpoint runs/<run>/model.pt]
"""
import argparse
import time

import torch

from loop.check_loop import random_boards
from loop.megakernel import Megakernel
from loop.model import SokoLoop, load_loop
from loop.train import CapturedRollout


def model_under_test(checkpoint):
    if checkpoint:
        return load_loop(checkpoint, "cuda")[0]
    torch.manual_seed(0)
    m = SokoLoop(ticks=4, init_ticks=8).cuda().eval().requires_grad_(False)
    # Fresh init leaves gates, biases and relative-position tables at constants; perturb every tensor
    # so all code paths (rel-bias indexing, register biases, gate weights, dw bias) are exercised.
    for p in m.parameters():
        p.add_(torch.randn_like(p) * 0.1)
    return m


def compare(model, mk, batch, moves=6):
    print(f"=== parity over {moves} moves, B={batch}, ticks {model.init_ticks}/{model.ticks} ===")
    gen = torch.Generator().manual_seed(1)
    state = None
    worst = dict(logits=0.0, value=0.0, state=0.0, tv=0.0)
    agree = []
    for move in range(moves):
        obs = random_boards(batch, seed=100 + move).cuda()
        first = (torch.rand(batch, generator=gen) < (1.0 if move == 0 else 0.15)).cuda()
        k_logits, k_value, k_state = mk(obs, state, first)
        torch.cuda.synchronize()
        # Teacher-forced reference: same bf16 input state, fp32 math.
        ref_in = None if state is None else state.float()
        with torch.no_grad():
            r_logits, r_value, r_state = model.step_static(obs, ref_in, first)
        err = dict(logits=(k_logits - r_logits).abs().max().item(),
                   value=(k_value - r_value).abs().max().item(),
                   state=(k_state.float() - r_state).abs().max().item(),
                   tv=0.5 * (k_logits.softmax(-1) - r_logits.softmax(-1)).abs().sum(-1).max().item())
        agree.append((k_logits.argmax(-1) == r_logits.argmax(-1)).float().mean().item())
        for k, v in err.items():
            worst[k] = max(worst[k], v)
        print(f"  move {move}: first={int(first.sum()):4d}  " + "  ".join(f"{k} {v:.2e}" for k, v in err.items())
              + f"  argmax {agree[-1]:.4f}")
        state = k_state
    # bf16 tolerance: the kernel stores the carried state in bf16 (like the bf16 rollout path); for
    # reference, PyTorch's own bf16 autocast path is off from fp32 by ~2e-2 logits / ~9e-2 state.
    ok = worst["logits"] < 2e-2 and worst["value"] < 2e-2 and worst["state"] < 1.5e-1 and min(agree) > 0.97
    print(f"  worst: " + "  ".join(f"{k} {v:.2e}" for k, v in worst.items()) + f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def benchmark(model, mk, batch, reps=50):
    print(f"\n=== rollout step throughput, B={batch} (15% first moves) ===")
    obs = random_boards(batch, seed=7).cuda()
    first = torch.rand(batch, device="cuda") < 0.15
    state = model.init_state(batch, 100, "cuda", torch.bfloat16)

    def timed(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps

    t_mk = timed(lambda: mk(obs, state, first))
    graph = CapturedRollout(model, obs, state, first, bf16=True)
    t_graph = timed(lambda: graph(obs, state, first))
    print(f"  PyTorch bf16 + CUDA graph: {1e3 * t_graph:7.3f} ms/step  {batch / t_graph:12,.0f} moves/s")
    print(f"  megakernel:                {1e3 * t_mk:7.3f} ms/step  {batch / t_mk:12,.0f} moves/s"
          f"   ({t_graph / t_mk:.1f}x)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--checkpoint")
    args = p.parse_args()
    model = model_under_test(args.checkpoint)
    mk = Megakernel(model)
    print(f"shared memory per CTA: {mk.ext.SMEM:,} bytes")
    ok = compare(model, mk, 64)
    ok &= compare(model, mk, args.batch, moves=3)
    benchmark(model, mk, args.batch)
    print("\nMEGAKERNEL PARITY PASSED" if ok else "\nMEGAKERNEL PARITY FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
