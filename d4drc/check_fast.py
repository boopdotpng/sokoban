"""CUDA parity & RTX 5090 throughput/MFU benchmark for d4drc/fast.py.

Run on the 5090 from ~/sokoban:
    python3 -m d4drc.check_fast
"""
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F

from d4drc.fast import GPURollout, ext, fused_unroll_forward
from d4drc.model import D4DRC
from d4drc.train import gae, update_fast
from soko.env import ROOT, SokobanEnv


def check_soko_parity():
    """Verify GPU Sokoban simulator matches C++ SokobanEnv bit-for-bit over 50 moves."""
    B = 64
    env = SokobanEnv(B, max_steps=120)
    env.end_on_deadlock(True)
    lvls = env.load_levels(f"{ROOT}/data/boxoban-levels/hard/000.txt")
    bank = np.empty((len(lvls), 100), dtype=np.uint8)
    for i in range(0, len(lvls), B):
        n = min(len(lvls) - i, B)
        env.reset(np.arange(n), np.arange(i, i + n))
        bank[i : i + n] = env.obs[:n].reshape(n, 100)

    k = ext()
    levels_g = torch.from_numpy(bank).cuda()
    k.soko_mark_dead(levels_g)

    init_ids = np.arange(B, dtype=np.int32)
    env.reset(np.arange(B), init_ids)
    obs_g = torch.empty((B, 10, 10), device="cuda", dtype=torch.uint8)
    fobs_g = torch.empty_like(obs_g)
    meta_g = torch.empty((B, 5), device="cuda", dtype=torch.int32)
    ret_g = torch.zeros((B,), device="cuda", dtype=torch.float32)
    seen_g = torch.empty((B, 120), device="cuda", dtype=torch.int64)
    k.soko_reset(levels_g, torch.from_numpy(init_ids).cuda(), obs_g, meta_g, ret_g, seen_g)
    assert np.array_equal(obs_g.cpu().numpy(), env.obs), "initial obs mismatch"

    rng = np.random.default_rng(42)
    rew = torch.empty(B, device="cuda", dtype=torch.float32)
    term = torch.empty(B, device="cuda", dtype=torch.bool)
    to = torch.empty(B, device="cuda", dtype=torch.bool)
    won = torch.empty(B, device="cuda", dtype=torch.bool)
    dead = torch.empty(B, device="cuda", dtype=torch.bool)
    ep_ret = torch.empty(B, device="cuda", dtype=torch.float32)
    seen_cpu = [{env.obs[i].tobytes()} for i in range(B)]
    rev_pen = 0.02

    for step in range(50):
        acts = rng.integers(4, size=B, dtype=np.int64)
        draws = rng.integers(len(lvls), size=B, dtype=np.int32)
        prev_og = env.on_goal.copy()
        prev_dead = env.deadlocked.copy()
        env.step(acts.astype(np.uint8))
        expected_rew = (env.on_goal - prev_og) - 0.01 + 10.0 * env.solved
        for i in range(B):
            if not env.solved[i]:
                key = env.obs[i].tobytes()
                if key in seen_cpu[i]:
                    expected_rew[i] -= rev_pen
                else:
                    seen_cpu[i].add(key)
        done_ids = np.flatnonzero(env.done)
        if len(done_ids):
            env.reset(done_ids, draws[done_ids])
            for i in done_ids:
                seen_cpu[i] = {env.obs[i].tobytes()}

        k.soko_step(
            levels_g, torch.from_numpy(acts).cuda(), torch.from_numpy(draws).cuda(),
            obs_g, fobs_g, meta_g, ret_g, seen_g, rew, term, to, won, dead, ep_ret,
            120, True, 1.0, 0.0, rev_pen,
        )
        assert np.array_equal(obs_g.cpu().numpy(), env.obs), f"obs mismatch at step {step}"
        assert np.allclose(rew.cpu().numpy(), expected_rew, atol=1e-5), f"rew mismatch at step {step}"
    print("[OK] GPU Sokoban simulator (with revisit_penalty) matches C++ SokobanEnv bit-for-bit over 50 steps")


def check_bptt_parity():
    """Verify fused forward & backward gradients match PyTorch FP32 reference closely."""
    torch.manual_seed(7)
    T, B = 6, 16
    env = SokobanEnv(B, max_steps=120)
    lvls = env.load_levels(f"{ROOT}/data/boxoban-levels/hard/000.txt")
    env.reset(np.arange(B), list(lvls[:B]))
    rng = np.random.default_rng(13)

    obs_list, first_list = [], []
    for t in range(T):
        if t in (2, 4):
            env.reset(np.array([1, 5, 9]), [lvls[20 + t], lvls[30 + t], lvls[40 + t]])
        obs_list.append(env.obs.copy())
        first_list.append(env.steps == 0)
        env.step(rng.integers(4, size=B, dtype=np.uint8))
    obs_seq = torch.from_numpy(np.stack(obs_list)).cuda()
    first_seq = torch.from_numpy(np.stack(first_list)).cuda()
    acts = torch.randint(4, (T, B), device="cuda")
    tgts = torch.randn((T, B), device="cuda")

    for tied in (False, True):
        model_ref = D4DRC(groups=6, layers=3, ticks=3, init_ticks=6, tied=tied, head_groups=16).cuda()
        model_fast = D4DRC(groups=6, layers=3, ticks=3, init_ticks=6, tied=tied, head_groups=16).cuda()
        model_fast.load_state_dict(model_ref.state_dict())

        st0 = tuple(
            (torch.randn(B, model_ref.width, 10, 10, device="cuda") * 0.2)
            .bfloat16()
            .contiguous(memory_format=torch.channels_last)
            for _ in range(2 * model_ref.layers)
        )

        # Reference FP32 autograd
        st = tuple(x.float() for x in st0)
        ref_l, ref_v = [], []
        for t in range(T):
            z, v, st = model_ref.step_static(obs_seq[t], st, first_seq[t])
            ref_l.append(z)
            ref_v.append(v)
        ref_l = torch.stack(ref_l)
        ref_v = torch.stack(ref_v)
        loss_ref = F.cross_entropy(ref_l.reshape(-1, 4), acts.reshape(-1)) + 0.5 * F.mse_loss(ref_v, tgts)
        loss_ref.backward()

        # Fused BF16 CUDA forward + backward
        with torch.autocast("cuda", torch.bfloat16, enabled=True, cache_enabled=False):
            fast_l, fast_v = fused_unroll_forward(model_fast, obs_seq, first_seq, st0)
        loss_fast = F.cross_entropy(fast_l.reshape(-1, 4), acts.reshape(-1)) + 0.5 * F.mse_loss(fast_v, tgts)
        loss_fast.backward()

        l_err = (fast_l - ref_l).abs().max().item()
        v_err = (fast_v - ref_v).abs().max().item()
        worst_cos = 1.0
        worst_name = ""
        for (name, p_ref), (_, p_fast) in zip(model_ref.named_parameters(), model_fast.named_parameters()):
            g_r = p_ref.grad.float().reshape(-1)
            g_f = p_fast.grad.float().reshape(-1)
            cos = F.cosine_similarity(g_r[None], g_f[None]).item()
            if cos < worst_cos:
                worst_cos, worst_name = cos, name
        print(
            f"[OK] BPTT parity (tied={tied}): logit_max={l_err:.4f}, val_max={v_err:.4f}, "
            f"min_grad_cos={worst_cos:.5f} ({worst_name})"
        )
        assert l_err < 0.05 and v_err < 0.05 and worst_cos > 0.995, (l_err, v_err, worst_cos, worst_name)


def benchmark_5090():
    """Measure exact moves/sec and BF16 MFU on RTX 5090 across batch/minibatch configs."""
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    env = SokobanEnv(1024, max_steps=120)
    lvls = env.load_levels(f"{ROOT}/data/boxoban-levels/medium/train/000.txt")
    bank = np.empty((len(lvls), 100), dtype=np.uint8)
    for i in range(0, len(lvls), 1024):
        n = min(len(lvls) - i, 1024)
        env.reset(np.arange(n), np.arange(i, i + n))
        bank[i : i + n] = env.obs[:n].reshape(n, 100)

    print("\n--- RTX 5090 Fused Engine Throughput & MFU (D4DRC-g6, 97.7k params, 48ch, 3L) ---")
    PEAK_TFLOPS = 209.5  # RTX 5090 dense BF16-in FP32-acc peak
    for envs, mb, epochs, init_t, t in [
        (512, 1, 1, 4, 4),
        (512, 1, 1, 2, 2),
        (1024, 2, 1, 8, 4),
        (1024, 4, 1, 8, 4),
        (1024, 2, 1, 8, 2),
        (1024, 4, 1, 16, 4),
    ]:
        model = D4DRC(groups=6, layers=3, ticks=t, init_ticks=init_t, head_groups=16).cuda()
        model.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.param_groups(0.01), lr=3e-4, fused=True)
        args = SimpleNamespace(
            envs=envs, unroll=20, minibatches=mb, epochs=epochs, max_steps=120,
            end_on_deadlock=True, goal_reward=1.0, deadlock_penalty=0.0,
            bf16=True, entropy=0.01, device="cuda", fast=True,
        )
        rng = np.random.default_rng(1)
        ro = GPURollout(args, bank, rng)
        # Warmup (cuDNN autotuner + CUDA caches)
        for _ in range(3):
            b = ro.collect(model, gae)
            update_fast(model, opt, b, args, rng)
        torch.cuda.synchronize()
        iters = 10
        t_roll = t_upd = 0.0
        for _ in range(iters):
            t0 = time.perf_counter()
            b = ro.collect(model, gae)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            update_fast(model, opt, b, args, rng)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            t_roll += t1 - t0
            t_upd += t2 - t1
        total_moves = iters * envs * 20
        moves_s = total_moves / (t_roll + t_upd)
        # Honest FLOPs/move: 149.3M FLOPs/tick * (t + ~0.04*(init_t - t)) * (3 if zero-replay else 1 + 3*epochs)
        eff_t = t + 0.04 * (init_t - t)
        mult = 3 if (mb == 1 and epochs == 1 and init_t == t) else (1 + 3 * epochs)
        flops_per_move = 149.3e6 * eff_t * mult
        tflops = moves_s * flops_per_move / 1e12
        mfu = 100.0 * tflops / PEAK_TFLOPS
        print(
            f"  B={envs:4d} mb={mb} ep={epochs} {init_t:2d}:{t:<2d} | "
            f"{moves_s:7.0f} moves/s | roll={1000*t_roll/iters:5.1f}ms upd={1000*t_upd/iters:5.1f}ms | "
            f"{tflops:5.1f} TFLOPS ({mfu:4.1f}% MFU)"
        )


if __name__ == "__main__":
    check_soko_parity()
    check_bptt_parity()
    benchmark_5090()
