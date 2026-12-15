"""Live-board Deep Repeated ConvLSTM and per-episode dihedral augmentation."""
import numpy as np
import torch
from torch import nn

# Rotate counterclockwise, then optionally mirror left/right.
def transform(board, sym):
    board = np.rot90(board, sym % 4, axes=(-2, -1))
    return board[..., ::-1] if sym >= 4 else board


CELLS = np.stack([transform(np.arange(100).reshape(10, 10), s).ravel() for s in range(8)])
DIRECTIONS = np.array([-10, 10, -1, 1])
# Difference between original indices for each transformed direction.
INVERSE = np.array([[DIRECTIONS.tolist().index(row[44+d] - row[44]) for d in DIRECTIONS]
                    for row in CELLS], dtype=np.uint8)
FORWARD = INVERSE.argsort(1)


def augment(obs, sym):
    return np.take_along_axis(obs.reshape(-1, 100), CELLS[sym], axis=1).reshape(obs.shape)


def pool(h):
    return torch.cat((h.amax((2, 3)), h.mean((2, 3))), 1)


class ConvLSTMCell(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inject = nn.Linear(2*width, width)
        self.gates = nn.Conv2d(3*width, 4*width, 3, padding=1)
        with torch.no_grad():
            self.gates.bias[width:2*width].fill_(1.)

    def forward(self, board, lower, h, c):
        context = self.inject(pool(h))[:, :, None, None]
        x = torch.cat((board, lower, h + context), 1)
        i, f, o, g = self.gates(x).chunk(4, 1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * c.tanh(), c


class SeparableConvLSTMCell(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inject = nn.Linear(2*width, width)
        self.dw = nn.Conv2d(3*width, 3*width, 3, padding=1, groups=3*width, bias=False)
        self.pw = nn.Conv2d(3*width, 4*width, 1)
        with torch.no_grad():
            self.pw.bias[width:2*width].fill_(1.)

    def forward(self, board, lower, h, c):
        context = self.inject(pool(h))[:, :, None, None]
        x = torch.cat((board, lower, h + context), 1)
        i, f, o, g = self.pw(self.dw(x)).chunk(4, 1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        return o.sigmoid() * c.tanh(), c


def select(state, ids):
    return tuple(x.index_select(0, ids) for x in state)


class DRC(nn.Module):
    def __init__(self, width=32, layers=3, ticks=3, init_ticks=8, *, tied=False, separable=False, head_dim=128):
        super().__init__()
        self.width, self.layers = width, layers
        self.tied, self.separable, self.head_dim = tied, separable, head_dim
        self.ticks, self.init_ticks = ticks, init_ticks
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8], dtype=torch.uint8), persistent=False)
        self.encoder = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.SiLU())
        cell_cls = SeparableConvLSTMCell if separable else ConvLSTMCell
        self.cells = nn.ModuleList(cell_cls(width) for _ in range(1 if tied else layers))
        self.head = nn.Sequential(nn.LayerNorm(3*width), nn.Linear(3*width, head_dim), nn.SiLU())
        self.policy = nn.Linear(head_dim, 4)
        self.value = nn.Linear(head_dim, 1)

    def think(self, board, state, count, cells=None):
        # Each sweep feeds the previous top layer back to the bottom.
        cells = self.cells if cells is None else cells
        for _ in range(count):
            lower, out = state[-2], []
            for j in range(self.layers):
                cell = cells[0 if self.tied else j]
                lower, c = cell(board, lower, *state[2*j:2*j+2])
                out.extend((lower, c))
            state = tuple(out)
        return state

    def step_static(self, obs, state, first, cells=None):
        """Static-shape step for CUDA graphs / torch.compile (no dynamic indexing)."""
        planes = (obs[..., None] & self.bits).ne(0).permute(0, 3, 1, 2)
        board = self.encoder(planes.float())
        if state is None:
            state = (torch.zeros_like(board),) * (2*self.layers)
        reset = first[:, None, None, None]
        state = tuple(x.masked_fill(reset, 0) for x in state)
        ticks, init_ticks = self.ticks, self.init_ticks
        state = self.think(board, state, min(ticks, init_ticks), cells)
        if init_ticks != ticks:
            more = self.think(board, state, abs(init_ticks - ticks), cells)
            extra = reset if init_ticks > ticks else ~reset
            state = tuple(torch.where(extra, y, x) for x, y in zip(state, more))
        h = state[-2]
        player = (h * planes[:, 3:4]).sum((2, 3))
        z = self.head(torch.cat((player, pool(h)), 1))
        return self.policy(z).float(), self.value(z).squeeze(1).float(), state

    def forward(self, obs, state=None, first=None, *, ticks=None, init_ticks=None):
        """State is (h0, c0, h1, c1, ...). Pass CPU reset flags to avoid GPU sync."""
        ticks = self.ticks if ticks is None else ticks
        init_ticks = self.init_ticks if init_ticks is None else init_ticks
        if min(ticks, init_ticks) < 1:
            raise ValueError("each move requires at least one tick")
        planes = (obs[..., None] & self.bits).ne(0).permute(0, 3, 1, 2)
        board = self.encoder(planes.float())
        if first is None:
            first = np.full(len(obs), state is None)
        elif torch.is_tensor(first):
            first = first.cpu().numpy()
        if state is None or first.all():
            state = (torch.zeros_like(board),) * (2*self.layers)
        elif first.any():
            mask = torch.as_tensor(first, device=obs.device)[:, None, None, None]
            state = tuple(x.masked_fill(mask, 0) for x in state)
        if first.all() or not first.any() or ticks == init_ticks:
            state = self.think(board, state, init_ticks if first.all() else ticks)
        else:
            state = self.think(board, state, min(ticks, init_ticks))
            extra = first if init_ticks > ticks else ~first
            ids = torch.as_tensor(np.flatnonzero(extra), device=obs.device)
            more = self.think(board.index_select(0, ids), select(state, ids), abs(ticks-init_ticks))
            state = tuple(x.index_copy(0, ids, y) for x, y in zip(state, more))
        h = state[-2]
        player = (h * planes[:, 3:4]).sum((2, 3))
        z = self.head(torch.cat((player, pool(h)), 1))
        return self.policy(z).float(), self.value(z).squeeze(1).float(), state


def architecture(args):
    return dict(width=args.get("width", 32), layers=args.get("layers", 3),
                tied=args.get("tied", False), separable=args.get("separable", False),
                head_dim=args.get("head_dim", 128))


def load_drc(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    args = saved["args"]
    model = DRC(**architecture(args), ticks=args["ticks"], init_ticks=args["init_ticks"])
    model.load_state_dict(saved["model"])
    model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    return model, args, saved["iter"]
