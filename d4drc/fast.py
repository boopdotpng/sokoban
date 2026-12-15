"""High-MFU Zero-Copy C++/CUDA Engine for D4DRC on RTX 5090 (Blackwell).

Entire (T x ticks x layers) forward rollout and reverse-time BPTT run in single C++
calls with zero intermediate tape copies, in-place reset/scatter kernels, Blackwell
cuDNN v9 NHWC BF16 implicit-GEMM convs (~165-173 TFLOPS), and single giant
conv_bwd_weight + dW_inject GEMMs per layer.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.cpp_extension import load

from d4drc.model import D4DRC

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        src = Path(__file__).parent / "fast_kernels.cu"
        build_dir = Path(__file__).parent / "__cuda_build__"
        build_dir.mkdir(exist_ok=True)
        _EXT = load(
            name="d4drc_fast_kernels_v3",
            sources=[str(src)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _EXT


def _expand_d4_params(model: D4DRC):
    iw_list, ib_list, gw_list, gb_list = [], [], [], []
    for cell in model.cells:
        iw, ib, gw, gb = cell.expand_params()
        iw_list.append(iw.bfloat16().contiguous())
        ib_list.append(ib.float().contiguous())
        gw_list.append(gw.bfloat16().contiguous(memory_format=torch.channels_last))
        gb_list.append(gb.bfloat16().contiguous())
    return iw_list, ib_list, gw_list, gb_list


class _FusedD4ConvLSTMUnroll(torch.autograd.Function):
    """Single-C++-call zero-copy recurrent unroll + giant-GEMM backward."""

    @staticmethod
    def forward(ctx, boards_flat, first, T, B, ticks, init_ticks, layers, tied, *rest):
        k = ext()
        n_state = 2 * layers
        n_cells = 1 if tied else layers
        state = list(rest[:n_state])
        p = rest[n_state:]
        iw_list = [p[4 * i].bfloat16().contiguous() for i in range(n_cells)]
        ib_list = [p[4 * i + 1].float().contiguous() for i in range(n_cells)]
        gw_list = [p[4 * i + 2].bfloat16().contiguous(memory_format=torch.channels_last) for i in range(n_cells)]
        gb_list = [p[4 * i + 3].bfloat16().contiguous() for i in range(n_cells)]

        out = k.unroll_fwd_cpp(
            boards_flat, first, state, iw_list, ib_list, gw_list, gb_list,
            T, B, ticks, init_ticks, layers, tied,
        )
        top_h = out[0]
        reset_ids = out[1]
        reset_rank = out[2]
        R = int(reset_ids.numel())
        extra = init_ticks - ticks
        pos = 3
        x_tapes = out[pos : pos + layers]; pos += layers
        cprev_tapes = out[pos : pos + layers]; pos += layers
        pool_tapes = out[pos : pos + layers]; pos += layers
        am_tapes = out[pos : pos + layers]; pos += layers
        if R > 0 and extra > 0:
            pref_tapes = out[pos : pos + 5 * layers]; pos += 5 * layers
        else:
            pref_tapes = []
        gates_flat = out[pos:]

        ctx.meta = (T, B, ticks, init_ticks, layers, tied, n_state)
        ctx.lists = (iw_list, gw_list, x_tapes, cprev_tapes, pool_tapes, am_tapes, gates_flat, pref_tapes)
        ctx.save_for_backward(first, reset_ids, reset_rank)
        return top_h

    @staticmethod
    def backward(ctx, d_top_h_flat):
        k = ext()
        T, B, ticks, init_ticks, layers, tied, n_state = ctx.meta
        iw_list, gw_list, x_tapes, cprev_tapes, pool_tapes, am_tapes, gates_flat, pref_tapes = ctx.lists
        first, reset_ids, reset_rank = ctx.saved_tensors

        grads = k.unroll_bwd_cpp(
            d_top_h_flat.float().contiguous(memory_format=torch.channels_last),
            first, reset_ids, reset_rank,
            iw_list, gw_list, x_tapes, cprev_tapes, pool_tapes, am_tapes, gates_flat, pref_tapes,
            T, B, ticks, init_ticks, layers, tied,
        )
        d_boards_flat = grads[0]
        param_grads = grads[1:]
        return (d_boards_flat, None, None, None, None, None, None, None, *([None] * n_state), *param_grads)


class _FusedSavedTapeBackward(torch.autograd.Function):
    """Zero-replay backward reusing the tape already recorded during rollout."""

    @staticmethod
    def forward(ctx, boards_flat, first, top_h_flat, tape_bundle, layers, tied, *expanded_flat):
        ctx.meta = (
            tape_bundle["T"], tape_bundle["B"], tape_bundle["ticks"], tape_bundle["init_ticks"],
            layers, tied,
        )
        ctx.lists = (
            tape_bundle["iw_list"], tape_bundle["gw_list"],
            tape_bundle["x_tapes"], tape_bundle["cprev_tapes"],
            tape_bundle["pool_tapes"], tape_bundle["am_tapes"],
            tape_bundle["gates_flat"],
        )
        ctx.save_for_backward(first)
        return top_h_flat.clone()

    @staticmethod
    def backward(ctx, d_top_h_flat):
        k = ext()
        T, B, ticks, init_ticks, layers, tied = ctx.meta
        iw_list, gw_list, x_tapes, cprev_tapes, pool_tapes, am_tapes, gates_flat = ctx.lists
        (first,) = ctx.saved_tensors
        empty_i64 = torch.empty(0, device=first.device, dtype=torch.int64)
        zero_rank = torch.zeros((T, B), device=first.device, dtype=torch.int64)
        grads = k.unroll_bwd_cpp(
            d_top_h_flat.float().contiguous(memory_format=torch.channels_last),
            first, empty_i64, zero_rank,
            iw_list, gw_list, x_tapes, cprev_tapes, pool_tapes, am_tapes, gates_flat, [],
            T, B, ticks, init_ticks, layers, tied,
        )
        return (grads[0], None, None, None, None, None, *grads[1:])


def fused_saved_tape_forward(model: D4DRC, obs_seq: torch.Tensor, first_seq: torch.Tensor, saved_tape: dict):
    """Zero-replay readout + backward directly from rollout's saved tape (skips replay forward!)."""
    T, B = obs_seq.shape[:2]
    planes, boards_flat = model._encode(obs_seq.reshape(T * B, 10, 10))
    boards_nhwc = boards_flat.bfloat16().contiguous(memory_format=torch.channels_last)
    expanded_flat = []
    for cell in model.cells:
        iw, ib, gw, gb = cell.expand_params()
        expanded_flat.extend((iw, ib, gw, gb))
    top_h_flat = _FusedSavedTapeBackward.apply(
        boards_nhwc, first_seq, saved_tape["top_h"], saved_tape, model.layers, model.tied, *expanded_flat,
    )
    logits, values = model._readout(top_h_flat, planes)
    return logits.view(T, B, 4), values.view(T, B)


def fused_unroll_forward(model: D4DRC, obs_seq: torch.Tensor, first_seq: torch.Tensor, state_in):
    """Run full [T, B] replay forward + readout with zero-copy C++ BPTT and giant dW GEMMs."""
    T, B = obs_seq.shape[:2]
    planes, boards_flat = model._encode(obs_seq.reshape(T * B, 10, 10))
    boards_nhwc = boards_flat.bfloat16().contiguous(memory_format=torch.channels_last)

    expanded_flat = []
    for cell in model.cells:
        iw, ib, gw, gb = cell.expand_params()
        expanded_flat.extend((iw, ib, gw, gb))

    top_h_flat = _FusedD4ConvLSTMUnroll.apply(
        boards_nhwc, first_seq, T, B, model.ticks, model.init_ticks, model.layers, model.tied,
        *state_in, *expanded_flat,
    )
    logits, values = model._readout(top_h_flat, planes)
    return logits.view(T, B, 4), values.view(T, B)


class GPURollout:
    """Zero-copy, minimal-sync GPU Sokoban rollout using C++ think_eval_cpp + GPU simulator."""

    def __init__(self, args, level_bank_np: np.ndarray, rng: np.random.Generator):
        self.args = args
        self.rng = rng
        self.device = torch.device("cuda")
        self.B = args.envs
        self.count = len(level_bank_np)

        k = ext()
        self.levels = torch.from_numpy(np.ascontiguousarray(level_bank_np.reshape(self.count, 100))).to(self.device)
        k.soko_mark_dead(self.levels)

        self.obs = torch.empty((self.B, 10, 10), device=self.device, dtype=torch.uint8)
        self.final_obs = torch.empty((self.B, 10, 10), device=self.device, dtype=torch.uint8)
        self.meta = torch.empty((self.B, 5), device=self.device, dtype=torch.int32)
        self.returns = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        self.revisit_pen = float(getattr(args, "revisit_penalty", 0.0))
        self.hard_prob = float(getattr(args, "hard_replay", 0.0))
        self.hard_list, self.hard_pos = [], {}
        if self.revisit_pen > 0.0:
            self.seen_hashes = torch.empty((self.B, args.max_steps), device=self.device, dtype=torch.int64)
        else:
            self.seen_hashes = torch.empty((0, 0), device=self.device, dtype=torch.int64)

        self._rew = torch.empty((self.B,), device=self.device, dtype=torch.float32)
        self._term = torch.empty((self.B,), device=self.device, dtype=torch.bool)
        self._to = torch.empty((self.B,), device=self.device, dtype=torch.bool)
        self._won = torch.empty((self.B,), device=self.device, dtype=torch.bool)
        self._dead = torch.empty((self.B,), device=self.device, dtype=torch.bool)
        self._ep_ret = torch.empty((self.B,), device=self.device, dtype=torch.float32)

        # Persistent per-unroll buffers (allocated once, zero 1.2GB allocator thrash!).
        T = args.unroll
        self._obs_seq = torch.empty((T, self.B, 10, 10), device=self.device, dtype=torch.uint8)
        self._fobs_seq = torch.empty((T, self.B, 10, 10), device=self.device, dtype=torch.uint8)
        self._first_seq = torch.empty((T, self.B), device=self.device, dtype=torch.bool)
        self._lvl_seq = torch.empty((T, self.B), device=self.device, dtype=torch.int32)
        self._act_seq = torch.empty((T, self.B), device=self.device, dtype=torch.int64)
        self._old_seq = torch.empty((T, self.B), device=self.device, dtype=torch.float32)
        self._val_seq = torch.empty((T, self.B), device=self.device, dtype=torch.float32)
        self._rew_seq = torch.empty((T, self.B), device=self.device, dtype=torch.float32)
        self._term_seq = torch.empty((T, self.B), device=self.device, dtype=torch.bool)
        self._to_seq = torch.empty((T, self.B), device=self.device, dtype=torch.bool)
        self._won_seq = torch.empty((T, self.B), device=self.device, dtype=torch.bool)
        self._dead_seq = torch.empty((T, self.B), device=self.device, dtype=torch.bool)
        self._ep_ret_seq = torch.empty((T, self.B), device=self.device, dtype=torch.float32)
        self._to_state_bufs = None

        init_ids = torch.from_numpy(rng.integers(0, self.count, size=self.B, dtype=np.int32)).to(self.device)
        k.soko_reset(self.levels, init_ids, self.obs, self.meta, self.returns, self.seen_hashes)
        self.state = None

    def _hard_add(self, level_id: int):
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

    def _hard_remove(self, level_id: int):
        pos = self.hard_pos.pop(level_id, None)
        if pos is not None:
            last = self.hard_list.pop()
            if pos < len(self.hard_list):
                self.hard_list[pos] = last
                self.hard_pos[last] = pos

    @torch.no_grad()
    def collect(self, model: D4DRC, gae_fn):
        a = self.args
        k = ext()
        B, T = self.B, a.unroll
        W, L = model.width, model.layers
        if self.state is None:
            self.state = [
                torch.zeros((B, W, 10, 10), device=self.device, dtype=torch.bfloat16)
                .contiguous(memory_format=torch.channels_last)
                for _ in range(2 * L)
            ]
        if self._to_state_bufs is None:
            self._to_state_bufs = [
                torch.empty((T * B, W, 10, 10), device=self.device, dtype=torch.bfloat16)
                .contiguous(memory_format=torch.channels_last)
                for _ in range(2 * L)
            ]
        start_state = tuple(x.clone() for x in self.state)

        iw_list, ib_list, gw_list, gb_list = _expand_d4_params(model)
        draws_all = torch.randint(0, self.count, (T, B), device=self.device, dtype=torch.int32)
        if self.hard_prob > 0.0 and len(self.hard_list) >= 64:
            pool_t = torch.tensor(self.hard_list, device=self.device, dtype=torch.int32)
            use_hard = torch.rand((T, B), device=self.device) < self.hard_prob
            hard_draws = pool_t[torch.randint(0, len(self.hard_list), (T, B), device=self.device)]
            draws_all = torch.where(use_hard, hard_draws, draws_all)

        obs_seq, fobs_seq = self._obs_seq, self._fobs_seq
        first_seq, lvl_seq = self._first_seq, self._lvl_seq
        act_seq, old_seq, val_seq = self._act_seq, self._old_seq, self._val_seq
        rew_seq, term_seq, to_seq = self._rew_seq, self._term_seq, self._to_seq
        won_seq, dead_seq, ep_ret_seq = self._won_seq, self._dead_seq, self._ep_ret_seq
        to_state_bufs = self._to_state_bufs

        # Zero-replay optimization: when epochs==1 and minibatches==1 (and init_ticks==ticks),
        # record the rollout tape directly so update skips the entire replay forward pass!
        save_tape = (a.epochs == 1 and a.minibatches == 1 and model.init_ticks == model.ticks)
        recorded_gates = [[] for _ in range(L)] if save_tape else None

        ticks, init_ticks = model.ticks, model.init_ticks
        extra = init_ticks - ticks

        with torch.autocast("cuda", torch.bfloat16, enabled=a.bf16, cache_enabled=False):
            for t in range(T):
                obs_seq[t].copy_(self.obs)
                f_t = self.meta[:, 1] == 0
                first_seq[t].copy_(f_t)

                planes, board = model._encode(self.obs)
                board = board.bfloat16().contiguous(memory_format=torch.channels_last)

                # In-place zeroing ONLY for reset envs (zero 60MB torch.where copy!).
                k.zero_state_if_first(self.state, f_t)
                if extra > 0:
                    r_ids = torch.nonzero(f_t, as_tuple=False).squeeze(1)
                    if r_ids.numel() > 0:
                        b_r = board.index_select(0, r_ids).contiguous(memory_format=torch.channels_last)
                        st_r = [s.index_select(0, r_ids).contiguous(memory_format=torch.channels_last) for s in self.state]
                        st_r = k.think_eval_cpp(b_r, st_r, iw_list, ib_list, gw_list, gb_list, extra, L, model.tied)
                        for s, sr in zip(self.state, st_r):
                            s.index_copy_(0, r_ids, sr)

                if save_tape:
                    res = k.step_record_cpp(board, self.state, iw_list, ib_list, gw_list, gb_list, t, T, ticks, L, model.tied)
                    self.state = res[: 2 * L]
                    g_step = res[2 * L :]
                    for tk_i in range(ticks):
                        for j in range(L):
                            recorded_gates[j].append(g_step[tk_i * L + j])
                else:
                    self.state = k.think_eval_cpp(board, self.state, iw_list, ib_list, gw_list, gb_list, ticks, L, model.tied)
                logits, v = model._readout(self.state[-2], planes)

                lp = logits.log_softmax(-1)
                action = (logits - torch.empty_like(logits).exponential_().clamp_min(1e-20).log()).argmax(-1)
                act_seq[t].copy_(action)
                old_seq[t].copy_(lp.gather(-1, action[:, None]).squeeze(-1))
                val_seq[t].copy_(v)

                lvl_seq[t].copy_(self.meta[:, 0])
                k.soko_step(
                    self.levels, action, draws_all[t], self.obs, fobs_seq[t], self.meta, self.returns,
                    self.seen_hashes,
                    self._rew, self._term, self._to, self._won, self._dead, self._ep_ret,
                    a.max_steps, a.end_on_deadlock, a.goal_reward, a.deadlock_penalty, self.revisit_pen,
                )
                rew_seq[t].copy_(self._rew)
                term_seq[t].copy_(self._term)
                to_seq[t].copy_(self._to)
                won_seq[t].copy_(self._won)
                dead_seq[t].copy_(self._dead)
                ep_ret_seq[t].copy_(self._ep_ret)
                # Copy ONLY the ~0-2 timed-out boards into timeout snapshot buffer (~1 us!).
                k.copy_state_if_mask(
                    [buf.narrow(0, t * B, B) for buf in to_state_bufs],
                    self.state,
                    self._to,
                )

            # Bootstrap value at T+1 (on a clone so self.state stays clean for next unroll!).
            f_last = self.meta[:, 1] == 0
            planes_l, board_l = model._encode(self.obs)
            board_l = board_l.bfloat16().contiguous(memory_format=torch.channels_last)
            st_l = [s.clone() for s in self.state]
            k.zero_state_if_first(st_l, f_last)
            if extra > 0:
                r_ids = torch.nonzero(f_last, as_tuple=False).squeeze(1)
                if r_ids.numel() > 0:
                    st_r = k.think_eval_cpp(
                        board_l.index_select(0, r_ids).contiguous(memory_format=torch.channels_last),
                        [s.index_select(0, r_ids).contiguous(memory_format=torch.channels_last) for s in st_l],
                        iw_list, ib_list, gw_list, gb_list, extra, L, model.tied,
                    )
                    for s, sr in zip(st_l, st_r):
                        s.index_copy_(0, r_ids, sr)
            st_l = k.think_eval_cpp(board_l, st_l, iw_list, ib_list, gw_list, gb_list, ticks, L, model.tied)
            _, last_v = model._readout(st_l[-2], planes_l)

            # Timeout bootstrap ONCE after the 20-move loop (ZERO per-move timeout sync!).
            boot = torch.zeros_like(val_seq)
            to_flat = torch.nonzero(to_seq.reshape(-1), as_tuple=False).squeeze(1)
            if to_flat.numel() > 0:
                b_obs = fobs_seq.reshape(T * B, 10, 10).index_select(0, to_flat)
                b_st = [
                    buf.index_select(0, to_flat).contiguous(memory_format=torch.channels_last)
                    for buf in to_state_bufs
                ]
                p_to, bd_to = model._encode(b_obs)
                bd_to = bd_to.bfloat16().contiguous(memory_format=torch.channels_last)
                b_st = k.think_eval_cpp(bd_to, b_st, iw_list, ib_list, gw_list, gb_list, ticks, L, model.tied)
                _, v_to = model._readout(b_st[-2], p_to)
                boot.reshape(-1).index_copy_(0, to_flat, v_to)

        adv = gae_fn(rew_seq, val_seq, last_v, term_seq, to_seq, boot)
        target = adv + val_seq
        adv_norm = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        done_mask = term_seq | to_seq
        n_ep = int(done_mask.sum().item())
        n_win = int(won_seq.sum().item())
        n_dead = int(dead_seq.sum().item())
        n_to = int(to_seq.sum().item())
        mean_ret = float(ep_ret_seq.sum().item()) / max(n_ep, 1)

        if self.hard_prob > 0.0 and n_ep > 0:
            done_idx = torch.nonzero(done_mask.reshape(-1), as_tuple=False).squeeze(1)
            fin_lvls = lvl_seq.reshape(-1).index_select(0, done_idx).cpu().tolist()
            fin_wons = won_seq.reshape(-1).index_select(0, done_idx).cpu().tolist()
            for lvl_id, w_flag in zip(fin_lvls, fin_wons):
                if w_flag:
                    self._hard_remove(lvl_id)
                else:
                    self._hard_add(lvl_id)

        saved_tape = None
        if save_tape:
            tt = k.get_tape_tensors(L)
            gates_flat = [g for j in range(L) for g in recorded_gates[j]]
            saved_tape = dict(
                top_h=tt[0],
                x_tapes=tt[1 : 1 + L],
                cprev_tapes=tt[1 + L : 1 + 2 * L],
                pool_tapes=tt[1 + 2 * L : 1 + 3 * L],
                am_tapes=tt[1 + 3 * L : 1 + 4 * L],
                gates_flat=gates_flat,
                iw_list=iw_list,
                gw_list=gw_list,
                T=T, B=B, ticks=ticks, init_ticks=init_ticks,
            )

        return SimpleNamespace(
            state=start_state,
            obs=obs_seq,
            first=first_seq,
            action=act_seq,
            old=old_seq,
            value=val_seq,
            reward=rew_seq,
            terminal=term_seq,
            timeout=to_seq,
            target=target,
            adv=adv_norm,
            saved_tape=saved_tape,
            stats=dict(
                episodes=n_ep,
                solve=n_win / max(n_ep, 1),
                dead=n_dead / max(n_ep, 1),
                timeout=n_to / max(n_ep, 1),
                mean_return=mean_ret,
                hard_pool=len(self.hard_list),
            ),
        )
