"""Megakernel-native weight-tied Looped Spatial Transformer (SokoLoop).

Designed jointly for global multi-push planning and single-CTA GPU megakernel execution:
  - 100 board cells (10x10) + R=12 global scratchpad tokens -> N=112 (= 7 x 16, Tensor Core aligned).
  - Single weight-tied block looped T times per move, keeping [112, D] state in SMEM across all ticks.
  - Every tick: board re-injection -> 3x3 depthwise conv -> full 2D-rel-bias MHA (QK-RMSNorm)
    -> ReLU^2 FFN -> bounded gated state update: h = (1 - g) * h + g * RMSNorm(u).
  - Persistent state h carries across game moves (reset only on new episode).
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """Single-reduction RMSNorm (zero mean subtraction; trivial warp-reduce in CUDA)."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class LoopBlock(nn.Module):
    """One weight-tied thinking tick over N = H*W + R tokens."""
    def __init__(self, dim=64, heads=4, ff_mult=3, registers=12, max_rel=9):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.ff_dim = dim * ff_mult
        self.registers = registers
        self.max_rel = max_rel
        self.rel_span = 2 * max_rel + 1

        # 1. Local 3x3 depthwise spatial mixing (exact grid neighbors; 9 floats/channel).
        self.norm_dw = RMSNorm(dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        nn.init.zeros_(self.dw.bias)
        self.alpha_dw = nn.Parameter(torch.full((dim,), 0.5))

        # 2. Global full attention over all 112 tokens with 2D relative position bias + QK-RMSNorm.
        self.norm_attn = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.alpha_attn = nn.Parameter(torch.full((dim,), 0.5))

        # Relative 2D bias table for spatial<->spatial + compact biases for scratchpad registers.
        self.rel_bias = nn.Parameter(torch.zeros(heads, self.rel_span * self.rel_span))
        self.s2r_bias = nn.Parameter(torch.zeros(heads, registers))
        self.r2s_bias = nn.Parameter(torch.zeros(heads, registers))
        self.r2r_bias = nn.Parameter(torch.zeros(heads, registers, registers))

        # 3. ReLU^2 FFN (no exp/erf; sharp in small models).
        self.norm_ffn = RMSNorm(dim)
        self.w_up = nn.Linear(dim, self.ff_dim, bias=False)
        self.w_down = nn.Linear(self.ff_dim, dim, bias=False)
        self.alpha_ffn = nn.Parameter(torch.full((dim,), 0.5))

        # 4. Bounded gated state update: h' = (1 - g) * h + g * RMSNorm(u).
        # Bias initialized to -1.0 -> sigmoid(-1) ~ 0.27 blend per tick (like LSTM forget bias +1).
        self.norm_out = RMSNorm(dim)
        self.gate = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)

        # Cache (H_b, W_b) -> [S, S] relative-index lookup table.
        self._rel_cache = {}
        self.fast_attention = False

    def _rel_indices(self, bh, bw, device):
        key = (bh, bw, device)
        idx = self._rel_cache.get(key)
        if idx is None:
            ys = torch.arange(bh, device=device)
            xs = torch.arange(bw, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1)  # [S, 2]
            dy = (coords[:, None, 0] - coords[None, :, 0]).clamp(-self.max_rel, self.max_rel) + self.max_rel
            dx = (coords[:, None, 1] - coords[None, :, 1]).clamp(-self.max_rel, self.max_rel) + self.max_rel
            idx = dy * self.rel_span + dx  # [S, S]
            self._rel_cache[key] = idx
        return idx

    def attention_bias(self, bh, bw, device, dtype):
        """Materialize [1, H, S+R, S+R] attention bias once per move (shared across all T ticks)."""
        s, r = bh * bw, self.registers
        idx = self._rel_indices(bh, bw, device)
        ss = self.rel_bias[:, idx]  # [H, S, S]
        if r == 0:
            return ss.unsqueeze(0).to(dtype)
        sr = self.s2r_bias[:, None, :].expand(self.heads, s, r)
        rs = self.r2s_bias[:, :, None].expand(self.heads, r, s)
        top = torch.cat((ss, sr), dim=-1)
        bot = torch.cat((rs, self.r2r_bias), dim=-1)
        return torch.cat((top, bot), dim=-2).unsqueeze(0).to(dtype)

    def forward(self, h, board, bh, bw, attn_bias):
        """Run one tick. h: [B, S+R, D], board: [B, S, D], attn_bias: [1, H, S+R, S+R]."""
        b, n, d = h.shape
        s = bh * bw

        # 1. Board re-injection on spatial tokens + local 3x3 depthwise conv.
        sp = h[:, :s] + board
        sp_n = self.norm_dw(sp).transpose(1, 2).reshape(b, d, bh, bw)
        sp_dw = self.dw(sp_n).reshape(b, d, s).transpose(1, 2)
        sp = sp + self.alpha_dw * sp_dw
        u = torch.cat((sp, h[:, s:]), dim=1) if self.registers else sp

        # 2. Global multi-head self-attention with QK-RMSNorm + 2D relative bias.
        qkv = self.qkv(self.norm_attn(u)).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, d_h]
        q, k = self.q_norm(q), self.k_norm(k)
        if self.fast_attention and n == 112 and d == 64 and self.heads == 4 and v.dtype == torch.bfloat16:
            from loop.attention import Attention
            attn = Attention.apply(q.bfloat16(), k.bfloat16(), v, attn_bias.contiguous())
        else:
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                  attn_mask=attn_bias).transpose(1, 2)
        attn = attn.reshape(b, n, d)
        u = u + self.alpha_attn * self.proj(attn)

        # 3. ReLU^2 FFN.
        ff = self.w_down(F.relu(self.w_up(self.norm_ffn(u))).square())
        u = u + self.alpha_ffn * ff

        # 4. Bounded gated state update (keeps ||h|| strictly bounded for any T).
        u_norm = self.norm_out(u)
        g = torch.sigmoid(self.gate(u_norm))
        return h + g * (u_norm - h)


class SokoLoop(nn.Module):
    """Weight-tied Looped Spatial Transformer with persistent per-episode board memory."""
    def __init__(self, width=64, heads=4, ff_mult=3, registers=12, head_dim=128,
                 ticks=4, init_ticks=8, actions=4):
        super().__init__()
        self.width = width
        self.heads = heads
        self.ff_mult = ff_mult
        self.registers = registers
        self.head_dim = head_dim
        self.ticks = ticks
        self.init_ticks = init_ticks
        self.actions = actions
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8], dtype=torch.uint8), persistent=False)

        # Board encoder (runs once per move; output held constant across all T ticks).
        self.enc_conv = nn.Conv2d(4, width, 3, padding=1)
        self.enc_norm = RMSNorm(width)
        if registers > 0:
            self.reg_init = nn.Parameter(torch.randn(1, registers, width) * 0.1)
        else:
            self.register_parameter("reg_init", None)

        # Single weight-tied looped block.
        self.block = LoopBlock(dim=width, heads=heads, ff_mult=ff_mult, registers=registers)

        # Readout: [player_cell, mean(registers), max(spatial_cells)] -> MLP -> policy + value.
        readout_in = 3 * width if registers > 0 else 2 * width
        self.head_norm = RMSNorm(readout_in)
        self.head_fc = nn.Linear(readout_in, head_dim)
        self.policy = nn.Linear(head_dim, actions)
        self.value = nn.Linear(head_dim, 1)

    def _encode(self, obs):
        planes = (obs[..., None] & self.bits).ne(0).permute(0, 3, 1, 2).float()  # [B, 4, H, W]
        b, _, bh, bw = planes.shape
        board = F.silu(self.enc_conv(planes)).flatten(2).transpose(1, 2)  # [B, S, D]
        board = self.enc_norm(board)
        return planes, board, bh, bw

    def init_state(self, batch_size, s, device, dtype):
        sp = torch.zeros(batch_size, s, self.width, device=device, dtype=dtype)
        if self.registers > 0:
            reg = self.reg_init.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
            return torch.cat((sp, reg), dim=1)
        return sp

    def think(self, board, state, count, bh, bw, block=None):
        block = self.block if block is None else block
        attn_bias = self.block.attention_bias(bh, bw, board.device, board.dtype)
        h = state
        for _ in range(count):
            h = block(h, board, bh, bw, attn_bias)
        return h

    def _readout(self, h, planes):
        s = planes.shape[2] * planes.shape[3]
        sp = h[:, :s]
        player_mask = planes[:, 3].flatten(1).unsqueeze(-1).to(h.dtype)  # [B, S, 1]
        player = (sp * player_mask).sum(dim=1)
        cell_max = sp.amax(dim=1)
        if self.registers > 0:
            reg_mean = h[:, s:].mean(dim=1)
            feat = torch.cat((player, reg_mean, cell_max), dim=1)
        else:
            feat = torch.cat((player, cell_max), dim=1)
        z = F.silu(self.head_fc(self.head_norm(feat)))
        return self.policy(z).float(), self.value(z).squeeze(1).float()

    def step_static(self, obs, state, first, block=None):
        """Static-shape step for CUDA graphs / torch.compile (no dynamic indexing)."""
        planes, board, bh, bw = self._encode(obs)
        b, s, _ = board.shape
        fresh = self.init_state(b, s, board.device, board.dtype)
        if state is None:
            state = fresh
        else:
            state = torch.where(first[:, None, None], fresh, state)
        ticks, init_ticks = self.ticks, self.init_ticks
        state = self.think(board, state, min(ticks, init_ticks), bh, bw, block)
        if init_ticks != ticks:
            more = self.think(board, state, abs(init_ticks - ticks), bh, bw, block)
            extra = first if init_ticks > ticks else ~first
            state = torch.where(extra[:, None, None], more, state)
        logits, value = self._readout(state, planes)
        return logits, value, state

    def forward(self, obs, state=None, first=None, *, ticks=None, init_ticks=None):
        """obs: [B, H, W] uint8, state: [B, H*W+R, D] or None, first: [B] bool (CPU/GPU) or None."""
        ticks = self.ticks if ticks is None else ticks
        init_ticks = self.init_ticks if init_ticks is None else init_ticks
        if min(ticks, init_ticks) < 1:
            raise ValueError("each move requires at least one tick")
        planes, board, bh, bw = self._encode(obs)
        b, s, _ = board.shape
        if first is None:
            first = np.full(b, state is None, dtype=bool)
        elif torch.is_tensor(first):
            first = first.cpu().numpy().astype(bool)
        fresh = self.init_state(b, s, board.device, board.dtype)
        if state is None or first.all():
            state = fresh
        elif first.any():
            mask = torch.as_tensor(first, device=obs.device)[:, None, None]
            state = torch.where(mask, fresh, state)
        if first.all() or not first.any() or ticks == init_ticks:
            state = self.think(board, state, init_ticks if first.all() else ticks, bh, bw)
        else:
            state = self.think(board, state, min(ticks, init_ticks), bh, bw)
            extra = first if init_ticks > ticks else ~first
            ids = torch.as_tensor(np.flatnonzero(extra), device=obs.device)
            more = self.think(board.index_select(0, ids), state.index_select(0, ids),
                              abs(ticks - init_ticks), bh, bw)
            state = state.index_copy(0, ids, more)
        logits, value = self._readout(state, planes)
        return logits, value, state

    def budget(self, bh=10, bw=10):
        """Exact parameter count and bf16 SRAM footprint per board."""
        n = bh * bw + self.registers
        p_enc = sum(p.numel() for p in (self.enc_conv.weight, self.enc_conv.bias, self.enc_norm.weight))
        p_reg = self.reg_init.numel() if self.reg_init is not None else 0
        p_blk = sum(p.numel() for p in self.block.parameters())
        p_head = sum(p.numel() for m in (self.head_norm, self.head_fc, self.policy, self.value)
                     for p in m.parameters())
        state_bytes = n * self.width * 2
        board_bytes = (bh * bw) * self.width * 2
        blk_bytes = p_blk * 2
        return dict(
            tokens=n,
            width=self.width,
            heads=self.heads,
            head_dim=self.width // self.heads,
            ff_dim=self.block.ff_dim,
            params_total=p_enc + p_reg + p_blk + p_head,
            params_encoder=p_enc + p_reg,
            params_block=p_blk,
            params_head=p_head,
            smem_state_kb=round(state_bytes / 1024, 2),
            smem_board_kb=round(board_bytes / 1024, 2),
            smem_total_per_board_kb=round((state_bytes + board_bytes) / 1024, 2),
            block_weights_bf16_kb=round(blk_bytes / 1024, 2),
        )


def architecture(args):
    return dict(
        width=args.get("width", 64),
        heads=args.get("heads", 4),
        ff_mult=args.get("ff_mult", 3),
        registers=args.get("registers", 12),
        head_dim=args.get("head_dim", 128),
        actions=args.get("actions", 4),
    )


def checkpoint_weights(saved):
    # Older trainers registered torch.compile(block) as a second submodule.
    # Drop only those aliases and keep strict checks on the actual parameters.
    return {k: v for k, v in saved["model"].items()
            if not k.startswith(("_update_block._orig_mod.", "_rollout_block._orig_mod."))}


def load_loop(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    args = saved["args"]
    model = SokoLoop(**architecture(args), ticks=args["ticks"], init_ticks=args["init_ticks"])
    model.load_state_dict(checkpoint_weights(saved))
    model.to(device).eval().requires_grad_(False)
    return model, args, saved["iter"]
