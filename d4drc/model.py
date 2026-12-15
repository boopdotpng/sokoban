"""Strictly D4-equivariant Deep Repeated ConvLSTM (D4-DRC).

Every layer operates on the regular representation of D4 (shape [B, C*8, H, W] with
logical fiber layout [B, C, 8, H, W]). Under any dihedral board symmetry g in D4:
  - Internal state (h_j, c_j) transforms equivariantly: rho(g) h_j
  - Policy logits permute identically to the action symmetry: FORWARD[g]
  - Value scalar is strictly invariant across all 8 symmetries

Expanding the compact D4 base weights once per move (or once per BPTT chunk) reduces
every thinking tick to standard cuDNN F.conv2d / F.linear at full Tensor Core speed.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from d4drc.group import D4_DIR_ORIS, D4GroupConv2d, D4GroupLinear, D4LayerNorm, D4LiftConv2d


def pool(h: torch.Tensor) -> torch.Tensor:
    """Spatial max + mean pool per (group, orientation) channel: [B, C*8, H, W] -> [B, 2*C*8]."""
    return torch.cat((h.amax((2, 3)), h.mean((2, 3))), dim=1)


def select(state, ids):
    return tuple(x.index_select(0, ids) for x in state)


class D4ConvLSTMCell(nn.Module):
    """D4-equivariant ConvLSTM cell with equivariant global pool-and-inject."""
    def __init__(self, groups: int, forget_bias: float = 1.0):
        super().__init__()
        self.groups = groups
        self.width = groups * 8
        self.inject = D4GroupLinear(2 * groups, groups)
        self.gates = D4GroupConv2d(3 * groups, 4 * groups)
        with torch.no_grad():
            # Forget gate bias across all 8 orientations of each group.
            self.gates.bias[groups : 2 * groups].fill_(forget_bias)

    def expand_params(self):
        iw, ib = self.inject.expand_params()
        gw, gb = self.gates.expand_params()
        return iw, ib, gw, gb

    @staticmethod
    def step_expanded(board, lower, h, c, iw, ib, gw, gb):
        context = F.linear(pool(h), iw, ib)[:, :, None, None]
        x = torch.cat((board, lower, h + context), dim=1)
        i, f, o, g = F.conv2d(x, gw, gb, padding=1).chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * c.tanh(), c

    def forward(self, board, lower, h, c, expanded=None):
        iw, ib, gw, gb = self.expand_params() if expanded is None else expanded
        return self.step_expanded(board, lower, h, c, iw, ib, gw, gb)


class D4DRC(nn.Module):
    """Strictly D4-equivariant Deep Repeated ConvLSTM for live-board Sokoban."""
    def __init__(self, groups: int = 8, layers: int = 3, ticks: int = 4, init_ticks: int = 8,
                 *, tied: bool = False, head_groups: int = 16, forget_bias: float = 1.0,
                 enc_layers: int = 1):
        super().__init__()
        self.groups = groups
        self.width = groups * 8
        self.layers = layers
        self.tied = tied
        self.head_groups = head_groups
        self.forget_bias = forget_bias
        self.enc_layers = enc_layers
        self.ticks = ticks
        self.init_ticks = init_ticks

        self.register_buffer("bits", torch.tensor([1, 2, 4, 8], dtype=torch.uint8), persistent=False)
        self.register_buffer("dir_oris", torch.from_numpy(D4_DIR_ORIS), persistent=False)  # [4, 2]

        self.enc_conv = D4LiftConv2d(4, groups)
        self.enc_conv2 = D4GroupConv2d(groups, groups) if enc_layers >= 2 else None
        self.cells = nn.ModuleList(
            D4ConvLSTMCell(groups, forget_bias=forget_bias) for _ in range(1 if tied else layers)
        )

        # Equivariant readout: [player, max_pool, mean_pool] -> [B, head_groups, 8]
        self.head_norm = D4LayerNorm(3 * groups)
        self.head_fc = D4GroupLinear(3 * groups, head_groups)
        self.policy = nn.Linear(head_groups, 1, bias=False)
        self.value = nn.Linear(head_groups, 1)

    def expand_cells(self):
        return tuple(c.expand_params() for c in self.cells)

    def _encode(self, obs: torch.Tensor):
        planes = (obs[..., None] & self.bits).ne(0).permute(0, 3, 1, 2)
        board = F.silu(self.enc_conv(planes.float()))
        if self.enc_conv2 is not None:
            board = F.silu(self.enc_conv2(board))
        return planes, board

    def _readout(self, h: torch.Tensor, planes: torch.Tensor):
        player = (h * planes[:, 3:4]).sum((2, 3))  # [B, groups*8]
        feat = torch.cat((player, pool(h)), dim=1)  # [B, 3*groups*8]
        z = F.silu(self.head_fc(self.head_norm(feat))).view(h.shape[0], self.head_groups, 8)
        # Policy: score each of the 8 orientations, then average the 2 stabilizing orientations per action.
        ori_scores = self.policy(z.transpose(1, 2)).squeeze(-1)  # [B, 8]
        logits = ori_scores[:, self.dir_oris].mean(dim=-1).float()  # [B, 4]
        # Value: strictly D4-invariant mean across all 8 orientations.
        value = self.value(z.mean(dim=-1)).squeeze(1).float()  # [B]
        return logits, value

    def think(self, board, state, count, cells=None, expanded=None):
        """Run `count` recurrent sweeps. Top layer feeds back to bottom each sweep."""
        cells = self.cells if cells is None else cells
        if expanded is None:
            expanded = tuple(c.expand_params() for c in self.cells)
        for _ in range(count):
            lower, out = state[-2], []
            for j in range(self.layers):
                k = 0 if self.tied else j
                lower, c = cells[k](board, lower, *state[2 * j : 2 * j + 2], expanded=expanded[k])
                out.extend((lower, c))
            state = tuple(out)
        return state

    def step_static(self, obs, state, first, cells=None, expanded=None):
        """Static-shape step for CUDA graphs / torch.compile (no dynamic indexing)."""
        planes, board = self._encode(obs)
        if state is None:
            state = (torch.zeros_like(board),) * (2 * self.layers)
        reset = first[:, None, None, None]
        state = tuple(x.masked_fill(reset, 0) for x in state)
        if expanded is None:
            expanded = self.expand_cells()
        ticks, init_ticks = self.ticks, self.init_ticks
        state = self.think(board, state, min(ticks, init_ticks), cells, expanded)
        if init_ticks != ticks:
            more = self.think(board, state, abs(init_ticks - ticks), cells, expanded)
            extra = reset if init_ticks > ticks else ~reset
            state = tuple(torch.where(extra, y, x) for x, y in zip(state, more))
        logits, value = self._readout(state[-2], planes)
        return logits, value, state

    def forward(self, obs, state=None, first=None, *, ticks=None, init_ticks=None):
        """obs: [B, H, W] uint8, state: tuple of 2*layers [B, groups*8, H, W] or None."""
        ticks = self.ticks if ticks is None else ticks
        init_ticks = self.init_ticks if init_ticks is None else init_ticks
        if min(ticks, init_ticks) < 1:
            raise ValueError("each move requires at least one tick")
        planes, board = self._encode(obs)
        if first is None:
            first = np.full(len(obs), state is None, dtype=bool)
        elif torch.is_tensor(first):
            first = first.cpu().numpy().astype(bool)
        if state is None or first.all():
            state = (torch.zeros_like(board),) * (2 * self.layers)
        elif first.any():
            mask = torch.as_tensor(first, device=obs.device)[:, None, None, None]
            state = tuple(x.masked_fill(mask, 0) for x in state)
        expanded = self.expand_cells()
        if first.all() or not first.any() or ticks == init_ticks:
            state = self.think(board, state, init_ticks if first.all() else ticks, expanded=expanded)
        else:
            state = self.think(board, state, min(ticks, init_ticks), expanded=expanded)
            extra = first if init_ticks > ticks else ~first
            ids = torch.as_tensor(np.flatnonzero(extra), device=obs.device)
            more = self.think(board.index_select(0, ids), select(state, ids),
                              abs(ticks - init_ticks), expanded=expanded)
            state = tuple(x.index_copy(0, ids, y) for x, y in zip(state, more))
        logits, value = self._readout(state[-2], planes)
        return logits, value, state

    def param_groups(self, weight_decay: float = 0.01):
        """Exclude biases and 1D norm parameters from weight decay."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def budget(self, bh: int = 10, bw: int = 10):
        """Exact parameter count and per-board SRAM footprint (for 5090 megakernel sizing)."""
        s = bh * bw
        p_enc = sum(p.numel() for p in self.enc_conv.parameters())
        if self.enc_conv2 is not None:
            p_enc += sum(p.numel() for p in self.enc_conv2.parameters())
        p_cells = sum(p.numel() for p in self.cells.parameters())
        p_head = sum(p.numel() for m in (self.head_norm, self.head_fc, self.policy, self.value)
                     for p in m.parameters())
        # State: 2 * layers tensors of [width, H, W]; board: [width, H, W].
        state_bf16_b = 2 * self.layers * self.width * s * 2
        board_bf16_b = self.width * s * 2
        # Mixed precision option: h in bf16, c in fp32 (better long-horizon precision).
        state_mixed_b = self.layers * self.width * s * (2 + 4)
        # FLOPs per tick (conv + inject matmul, 2*MACs):
        conv_flops = 2 * self.layers * (3 * self.width) * (4 * self.width) * 9 * s
        inj_flops = 2 * self.layers * (2 * self.width) * self.width
        return dict(
            groups=self.groups,
            width=self.width,
            layers=self.layers,
            tied=self.tied,
            head_groups=self.head_groups,
            params_total=p_enc + p_cells + p_head,
            params_encoder=p_enc,
            params_cells=p_cells,
            params_head=p_head,
            smem_state_bf16_kb=round(state_bf16_b / 1024, 2),
            smem_board_bf16_kb=round(board_bf16_b / 1024, 2),
            smem_total_bf16_kb=round((state_bf16_b + board_bf16_b) / 1024, 2),
            smem_mixed_h_bf16_c_fp32_kb=round((state_mixed_b + board_bf16_b) / 1024, 2),
            cell_weights_bf16_kb=round(p_cells * 2 / 1024, 2),
            flops_per_tick_m=round((conv_flops + inj_flops) / 1e6, 2),
        )


def architecture(args):
    return dict(
        groups=args.get("groups", 8),
        layers=args.get("layers", 3),
        tied=args.get("tied", False),
        head_groups=args.get("head_groups", 16),
        forget_bias=args.get("forget_bias", 1.0),
        enc_layers=args.get("enc_layers", 1),
    )


def load_d4drc(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    args = saved["args"]
    model = D4DRC(**architecture(args), ticks=args["ticks"], init_ticks=args["init_ticks"])
    model.load_state_dict(saved["model"])
    model.to(device)
    if str(device).startswith("cuda"):
        model.to(memory_format=torch.channels_last)
    model.eval().requires_grad_(False)
    return model, args, saved["iter"]
