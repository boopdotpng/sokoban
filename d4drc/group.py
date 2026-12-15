"""Exact D4 dihedral group algebra and regular-representation equivariant layers.

Conventions match `drc/model.py` exactly:
  - sym in 0..7: rot90(k = sym % 4) CCW, then horizontal flip if sym >= 4.
  - Actions: 0=up (-y), 1=down (+y), 2=left (-x), 3=right (+x).

Regular-representation feature maps have shape [B, C * 8, H, W] (logically [B, C, 8, H, W])
or [B, C * 8] (logically [B, C, 8]). Under a board transformation T_g:
  (rho(g) F)[c, h] = T_g(F[c, g^{-1} h]).

All spatial and channel expansions precompute static integer index tables so every forward
tick executes standard cuDNN F.conv2d / F.linear with 8x fewer parameters than an unconstrained
layer of the same channel width.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _transform_np(grid: np.ndarray, sym: int) -> np.ndarray:
    out = np.rot90(grid, sym % 4, axes=(-2, -1))
    return out[..., ::-1] if sym >= 4 else out


def _build_d4_tables():
    """Derive exact D4 multiplication, inverse, 3x3 spatial permutation, and action tables."""
    base = np.arange(9, dtype=np.int64).reshape(3, 3)
    imgs = [_transform_np(base, g) for g in range(8)]
    by_bytes = {im.tobytes(): g for g, im in enumerate(imgs)}

    # Left action composition: T_{mul[a, b]}(x) == T_a(T_b(x)).
    mul = np.zeros((8, 8), dtype=np.int64)
    for a in range(8):
        for b in range(8):
            mul[a, b] = by_bytes[_transform_np(imgs[b], a).tobytes()]

    inv = np.zeros(8, dtype=np.int64)
    for g in range(8):
        for h in range(8):
            if mul[g, h] == 0:
                inv[g] = h
                break

    # Spatial 3x3 gather index: T_g(kernel_flat)[p] == kernel_flat[spatial_3x3[g, p]].
    spatial_3x3 = np.stack([im.reshape(9) for im in imgs], axis=0)  # [8, 9]

    # Action map: center (1, 1) -> neighbor in {0: up, 1: down, 2: left, 3: right}.
    # In imgs[g], where did the original neighbor cell move?
    # Original neighbor indices in 3x3: up=1, down=7, left=3, right=5.
    nbr_idx = [1, 7, 3, 5]
    forward_act = np.zeros((8, 4), dtype=np.int64)
    for g in range(8):
        flat = imgs[g].reshape(9)
        for a, orig_cell in enumerate(nbr_idx):
            new_pos = int(np.flatnonzero(flat == orig_cell)[0])
            forward_act[g, a] = nbr_idx.index(new_pos)

    # For each action a in 0..3, the 2 group elements h such that forward_act[h, 0] == a.
    dir_oris = np.zeros((4, 2), dtype=np.int64)
    for a in range(4):
        oris = np.flatnonzero(forward_act[:, 0] == a)
        assert len(oris) == 2
        dir_oris[a] = oris

    return mul, inv, spatial_3x3, forward_act, dir_oris


D4_MUL, D4_INV, D4_SPATIAL_3X3, D4_FORWARD_ACT, D4_DIR_ORIS = _build_d4_tables()


def _group_conv_index():
    """Precompute flat gather index [8, 8, 9] mapping [8, 9] base kernel -> [8, 8, 9].

    For output orientation h_o, input orientation h_i, spatial pos p in 0..8:
      K[c_o, h_o, c_i, h_i, p] = W[c_o, c_i, h_o^{-1} h_i, spatial_3x3[h_o, p]].
    """
    idx = np.zeros((8, 8, 9), dtype=np.int64)
    for ho in range(8):
        ho_inv = D4_INV[ho]
        for hi in range(8):
            rel = D4_MUL[ho_inv, hi]
            idx[ho, hi, :] = rel * 9 + D4_SPATIAL_3X3[ho]
    return torch.from_numpy(idx)


def _group_linear_index():
    """Precompute gather index [8, 8] mapping [8] base weight -> [8, 8].

    For output orientation h_o, input orientation h_i:
      M[c_o, h_o, c_i, h_i] = W[c_o, c_i, h_o^{-1} h_i].
    """
    idx = np.zeros((8, 8), dtype=np.int64)
    for ho in range(8):
        ho_inv = D4_INV[ho]
        for hi in range(8):
            idx[ho, hi] = D4_MUL[ho_inv, hi]
    return torch.from_numpy(idx)


class D4LiftConv2d(nn.Module):
    """Lifting 3x3 convolution: scalar planes [B, C_in, H, W] -> regular [B, C_out*8, H, W]."""
    def __init__(self, in_channels: int, out_groups: int, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_groups = out_groups
        self.out_channels = out_groups * 8
        self.weight = nn.Parameter(torch.empty(out_groups, in_channels, 9))
        self.bias = nn.Parameter(torch.zeros(out_groups)) if bias else None
        self.register_buffer("spatial_idx", torch.from_numpy(D4_SPATIAL_3X3), persistent=False)  # [8, 9]
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_channels * 9)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def expand_params(self):
        # weight: [C_out, C_in, 9] -> gather [8, 9] -> [C_out, 8, C_in, 3, 3]
        w = self.weight[:, :, self.spatial_idx]  # [C_out, C_in, 8, 9]
        w = w.permute(0, 2, 1, 3).reshape(self.out_channels, self.in_channels, 3, 3)
        b = self.bias.repeat_interleave(8) if self.bias is not None else None
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.expand_params()
        return F.conv2d(x, w, b, padding=1)


class D4GroupConv2d(nn.Module):
    """Regular D4 3x3 group convolution: [B, C_in*8, H, W] -> [B, C_out*8, H, W]."""
    def __init__(self, in_groups: int, out_groups: int, bias: bool = True):
        super().__init__()
        self.in_groups = in_groups
        self.out_groups = out_groups
        self.in_channels = in_groups * 8
        self.out_channels = out_groups * 8
        # Flattened (8 * 9 = 72) fiber+spatial dimension for single-gather expansion.
        self.weight = nn.Parameter(torch.empty(out_groups, in_groups, 72))
        self.bias = nn.Parameter(torch.zeros(out_groups)) if bias else None
        self.register_buffer("expand_idx", _group_conv_index().reshape(-1), persistent=False)  # [576]
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_channels * 9)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def expand_params(self):
        # [C_out, C_in, 72] -> index_select(2, [576]) -> [C_out, C_in, 8, 8, 9]
        w = self.weight.index_select(2, self.expand_idx).view(self.out_groups, self.in_groups, 8, 8, 9)
        w = w.permute(0, 2, 1, 3, 4).reshape(self.out_channels, self.in_channels, 3, 3)
        b = self.bias.repeat_interleave(8) if self.bias is not None else None
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.expand_params()
        return F.conv2d(x, w, b, padding=1)


class D4GroupLinear(nn.Module):
    """Regular D4 equivariant linear map: [..., C_in*8] -> [..., C_out*8]."""
    def __init__(self, in_groups: int, out_groups: int, bias: bool = True):
        super().__init__()
        self.in_groups = in_groups
        self.out_groups = out_groups
        self.in_features = in_groups * 8
        self.out_features = out_groups * 8
        self.weight = nn.Parameter(torch.empty(out_groups, in_groups, 8))
        self.bias = nn.Parameter(torch.zeros(out_groups)) if bias else None
        self.register_buffer("expand_idx", _group_linear_index().reshape(-1), persistent=False)  # [64]
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def expand_params(self):
        w = self.weight.index_select(2, self.expand_idx).view(self.out_groups, self.in_groups, 8, 8)
        w = w.permute(0, 2, 1, 3).reshape(self.out_features, self.in_features)
        b = self.bias.repeat_interleave(8) if self.bias is not None else None
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.expand_params()
        return F.linear(x, w, b)


class D4LayerNorm(nn.Module):
    """D4-equivariant LayerNorm over [..., C*8] with affine params shared across the 8 orientations."""
    def __init__(self, groups: int, eps: float = 1e-5):
        super().__init__()
        self.groups = groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(groups))
        self.bias = nn.Parameter(torch.zeros(groups))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean/var across all C*8 features is strictly D4-invariant (D4 only permutes orientations).
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).square().mean(dim=-1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        w = self.weight.repeat_interleave(8)
        b = self.bias.repeat_interleave(8)
        return y * w + b
