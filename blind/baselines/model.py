"""The blind player, two ways. Both get the starting board once, then only
their own moves, and both are tiny looped transformers: one shared block
applied `loops` times. They differ in where memory lives.

Context (LLM-style): the sequence is the board, then every move so far.

    [100 board cells] [start] [move 1] [move 2] ... [move T]

The board cells see each other; each move token sees the board and every
earlier move (causal). Prediction t is read off token 100 + t, the state
after t moves. Memory = attention over the history, like Othello-GPT. All T
predictions train in one parallel pass.

Canvas (recurrent): the state is 100 cell slots + 1 "self" slot, carried from
move to move. Each move:

    self slot += embed(move)
    repeat `loops` times: canvas = canvas + Block(canvas)
    canvas = rmsnorm(canvas)

Memory = whatever it writes into those 101 vectors. No history, so no
context limit, but it has to be trained through T sequential steps.

Either way, each prediction is the felt outcome of all 4 directions
(blind/data.py): logits [T+1, B, 4, N_OUTCOMES].
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_OUTCOMES = 5  # see blind/data.py
N_TOKENS = 5  # up, down, left, right, start
START = 4


@dataclass
class Config:
    arch: str = "context"  # "context" or "canvas"
    dim: int = 128
    heads: int = 4
    loops: int = 6  # shared-block applications (per move, for the canvas)
    max_moves: int = 400  # context only: longest move sequence
    h: int = 10
    w: int = 10


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim, bias=False), nn.GELU(), nn.Linear(4 * dim, dim, bias=False))

    def forward(self, x, mask=None):
        B, S, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, S, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, S, D))
        return x + self.mlp(self.n2(x))


class Board(nn.Module):
    """Board -> 100 cell vectors: the 4 flag bits (wall, goal, box, player) + row and column embeddings."""

    def __init__(self, cfg):
        super().__init__()
        self.cell = nn.Linear(4, cfg.dim)
        self.row = nn.Parameter(torch.randn(cfg.h, 1, cfg.dim) * 0.02)
        self.col = nn.Parameter(torch.randn(1, cfg.w, cfg.dim) * 0.02)

    def forward(self, obs):  # uint8 [B, H, W] -> [B, H*W, D]
        bits = ((obs.long()[..., None] >> torch.arange(4, device=obs.device)) & 1).float()
        return (self.cell(bits) + self.row + self.col).flatten(1, 2)


class Context(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        n = cfg.h * cfg.w
        self.board = Board(cfg)
        self.move = nn.Embedding(N_TOKENS, cfg.dim)
        self.pos = nn.Parameter(torch.randn(cfg.max_moves + 1, cfg.dim) * 0.02)  # position in the move sequence
        self.block = Block(cfg.dim, cfg.heads)
        self.feel = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, 4 * N_OUTCOMES))
        # prefix-LM mask: board cells see all cells; move tokens see the board and moves up to themselves
        S = n + cfg.max_moves + 1
        mask = torch.ones(S, S, dtype=torch.bool).tril()
        mask[:n, :n] = True
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, obs0, actions, return_hidden=False):
        """obs0 uint8 [B, H, W], actions int64 [T, B] -> logits [T+1, B, 4, N_OUTCOMES]
        (and the residual stream at the T+1 prediction tokens [T+1, B, D] if return_hidden)."""
        T, B = actions.shape
        n = self.cfg.h * self.cfg.w
        assert T <= self.cfg.max_moves, f"{T} moves > max_moves {self.cfg.max_moves}"
        toks = torch.cat([torch.full((B, 1), START, device=actions.device), actions.T], 1)
        x = torch.cat([self.board(obs0), self.move(toks) + self.pos[: T + 1]], 1)
        mask = self.mask[: n + T + 1, : n + T + 1]
        for _ in range(self.cfg.loops):
            x = self.block(x, mask)
        h = x[:, n:].transpose(0, 1)  # [T+1, B, D]
        logits = self.feel(h).view(T + 1, B, 4, N_OUTCOMES)
        return (logits, h) if return_hidden else logits


class Canvas(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.board = Board(cfg)
        self.self0 = nn.Parameter(torch.randn(1, 1, cfg.dim) * 0.02)
        self.move = nn.Embedding(N_TOKENS, cfg.dim)
        self.block = Block(cfg.dim, cfg.heads)
        self.norm = nn.RMSNorm(cfg.dim, elementwise_affine=False)
        self.feel = nn.Sequential(nn.RMSNorm(cfg.dim), nn.Linear(cfg.dim, 4 * N_OUTCOMES))
        self.grad_ckpt = False  # recompute each step in backward: memory flat in T

    def step(self, canvas, action):
        canvas = torch.cat([canvas[:, :1] + self.move(action)[:, None], canvas[:, 1:]], 1)
        for _ in range(self.cfg.loops):
            canvas = self.block(canvas)
        return self.norm(canvas)

    def _step(self, canvas, action):
        if self.grad_ckpt and self.training:
            return checkpoint(self.step, canvas, action, use_reentrant=False)
        return self.step(canvas, action)

    def forward(self, obs0, actions, return_hidden=False):
        """Same interface as Context; hidden is the whole canvas [T+1, B, 101, D]."""
        B = obs0.shape[0]
        canvas = torch.cat([self.self0.expand(B, 1, -1), self.board(obs0)], 1)
        canvas = self._step(canvas, torch.full((B,), START, device=obs0.device))
        logits, hidden = [], []
        for t in range(actions.shape[0] + 1):
            if t:
                canvas = self._step(canvas, actions[t - 1])
            logits.append(self.feel(canvas[:, 0]).view(B, 4, N_OUTCOMES))
            if return_hidden:
                hidden.append(canvas)
        logits = torch.stack(logits)
        return (logits, torch.stack(hidden)) if return_hidden else logits


def build(cfg: Config) -> nn.Module:
    return {"context": Context, "canvas": Canvas}[cfg.arch](cfg)
