"""Blind dynamics. Only encode() sees a board. Each action updates local memory."""
import torch
from torch import nn


class BoardAttention(nn.Module):
    """Every location reads every other location, with explicit row and column IDs."""
    def __init__(self, width):
        super().__init__()
        cells = torch.arange(100)
        axes = torch.eye(10)
        self.register_buffer("pos", torch.cat([axes[cells // 10], axes[cells % 10]], 1), persistent=False)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width + 20, 3 * 48, bias=False)
        self.out = nn.Linear(48, width, bias=False)

    def forward(self, x):
        n, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        pos = self.pos.to(tokens.dtype).expand(n, -1, -1)
        features = torch.cat([self.norm(tokens), pos], -1)
        q, k, v = self.qkv(features).view(n, h*w, 3, 3, 16).permute(2, 0, 3, 1, 4).unbind()
        mixed = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        residual = self.out(mixed.transpose(1, 2).reshape(n, h*w, 48))
        return (tokens + residual).transpose(1, 2).reshape(n, c, h, w)


class Grid(nn.Module):
    def __init__(self, width=64, attention=False):
        super().__init__()
        self.encoder = nn.Conv2d(4, width, 1)
        self.action = nn.Embedding(4, width)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.write = nn.Conv2d(width, 2 * width, 3, padding=1)
        # Start biased toward retaining the previous state.
        nn.init.constant_(self.write.bias[:width], -2)
        mid = 48 if attention else width
        self.read = nn.Sequential(
            nn.Conv2d(width, mid, 3, padding=1), nn.SiLU(),
            nn.Conv2d(mid, width, 3, padding=1), nn.SiLU(),
            BoardAttention(width) if attention else nn.Identity(),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
        )
        self.outcome = nn.Linear(width, 4 * 5)

    def encode(self, board):
        flags = (board[..., None].long() >> torch.arange(4, device=board.device)) & 1
        return self.encoder(flags.float().permute(0, 3, 1, 2)).tanh()

    def step(self, state, action):
        x = self.local(state) + self.action(action)[:, :, None, None]
        gate, candidate = self.write(torch.nn.functional.silu(x)).chunk(2, dim=1)
        return state + gate.sigmoid() * (candidate.tanh() - state)

    def policy_read(self, state, think=0):
        """Return policy and rules features. Only real actions change persistent state."""
        if think == 0:
            features = self.read(state)
            return features, features
        scratch = state
        for i in range(think + 1):
            # Reuse both spatial layers before discarding location via max pooling.
            x = self.read[1](self.read[0](scratch))
            x = self.read[3](self.read[2](x))
            x = self.read[4](x)
            if i == 0:
                rules = self.read[6](self.read[5](x))
            if i < think:
                scratch = scratch + 0.1 * x.tanh()
        return self.read[6](self.read[5](x)), rules

    def forward(self, board, actions):
        state = self.encode(board)
        states = [state]
        for action in actions:
            state = self.step(state, action)
            states.append(state)
        # Read all timesteps together. No communication between examples or times.
        features = self.read(torch.cat(states))
        return self.outcome(features).reshape(len(states), len(board), 4, 5)
