"""The C++ sim (sim/env.cpp) from Python: a batched env and the optimal solver.

Build it first: `make` at the repo root.

    from soko.env import SokobanEnv
    env = SokobanEnv(n_envs=4096, max_steps=200)
    env.load_levels("data/boxoban-levels/hard/000.txt")
    env.reset(env_ids=np.arange(8), level_ids=42)    # one GRPO group: 8 envs, same level
    env.step(actions)                                # uint8 [n_envs]: 0 up, 1 down, 2 left, 3 right
    env.obs          # uint8 [n_envs, H, W] cell flags: 1 wall, 2 goal, 4 box, 8 player
    env.done, env.solved, env.pushed, env.moved, env.on_goal, env.steps
    env.deadlocked   # a box is stuck for good (cheap checks, misses some)
    env.solve(42)    # (fewest-moves actions, pushes), a few ms on Boxoban

The arrays are views of the env's own memory and update in place on every
step/reset; copy them to keep a snapshot. One-hot on the GPU:
((obs[..., None] >> torch.arange(4)) & 1).

solve_rows(rows) solves a single level given as text, without an env.
"""

import ctypes as C
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "sim", "build", "libsokoban.dylib" if sys.platform == "darwin" else "libsokoban.so")

_u8p = C.POINTER(C.c_uint8)
_i32p = C.POINTER(C.c_int32)


def _load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{os.path.normpath(path)} not found; run `make` at the repo root")
    lib = C.CDLL(path)
    sig = {
        "soko_create": (C.c_void_p, [C.c_int, C.c_int, C.c_int, C.c_int]),
        "soko_destroy": (None, [C.c_void_p]),
        "soko_last_error": (C.c_char_p, [C.c_void_p]),
        "soko_load_levels": (C.c_int, [C.c_void_p, C.c_char_p, C.c_char_p]),
        "soko_add_level": (C.c_int, [C.c_void_p, C.c_char_p, C.c_char_p]),
        "soko_num_levels": (C.c_int, [C.c_void_p]),
        "soko_reset": (C.c_int, [C.c_void_p, _i32p, _i32p, C.c_int]),
        "soko_step": (None, [C.c_void_p, _u8p]),
        "soko_level_text": (C.c_int, [C.c_void_p, C.c_int, C.c_char_p, C.c_int]),
        "soko_level_name": (C.c_int, [C.c_void_p, C.c_int, C.c_char_p, C.c_int]),
        "soko_render": (C.c_int, [C.c_void_p, C.c_int, C.c_char_p, C.c_int]),
        "soko_set_end_on_deadlock": (None, [C.c_void_p, C.c_int]),
        "soko_set_max_steps": (None, [C.c_void_p, C.c_int]),
        "soko_solve_text": (C.c_int, [C.c_char_p, C.c_longlong, C.c_char_p, C.c_int, C.POINTER(C.c_double)]),
        "soko_solve_level": (C.c_int, [C.c_void_p, C.c_int, C.c_longlong, C.c_char_p, C.c_int, C.POINTER(C.c_double)]),
    }
    for name in ("obs", "done", "solved", "pushed", "moved", "deadlocked"):
        sig[f"soko_{name}"] = (_u8p, [C.c_void_p])
    for name in ("on_goal", "steps", "level", "player", "n_boxes"):
        sig[f"soko_{name}"] = (_i32p, [C.c_void_p])
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


_lib = None


def lib():
    """The loaded C++ library (loaded once)."""
    global _lib
    if _lib is None:
        _lib = _load(LIB)
    return _lib


SOLVE_STATUS = {-1: "unsolvable", -2: "limit", -3: "invalid", -4: "limit"}  # same strings the viewer uses


def solve_rows(rows, max_states: int = 3_000_000) -> dict:
    """Fewest-moves solution of one level given as text rows.
    Returns {"status": "solved", "actions": "udlr...", "moves", "pushes", "states", "ms"}
    or {"status": <reason>, "states", "ms"}."""
    buf = C.create_string_buffer(8192)
    stats = (C.c_double * 3)()
    m = lib().soko_solve_text("\n".join(rows).encode(), max_states, buf, len(buf), stats)
    out = {"status": SOLVE_STATUS.get(m, "solved"), "states": int(stats[1]), "ms": round(stats[2], 2)}
    if m >= 0:
        out.update(actions=buf.value.decode(), moves=m, pushes=int(stats[0]))
    return out


class SokobanEnv:
    def __init__(self, n_envs: int, h: int = 10, w: int = 10, max_steps: int = 200):
        self._lib = lib()
        self._e = self._lib.soko_create(n_envs, h, w, max_steps)
        if not self._e:
            raise ValueError("bad env sizes")
        self.n_envs, self.h, self.w, self.max_steps = n_envs, h, w, max_steps
        L = self._lib
        view = lambda fn, *shape: np.ctypeslib.as_array(fn(self._e), shape=shape)
        self.obs = view(L.soko_obs, n_envs, h, w)
        self.done = view(L.soko_done, n_envs)
        self.solved = view(L.soko_solved, n_envs)
        self.pushed = view(L.soko_pushed, n_envs)
        self.moved = view(L.soko_moved, n_envs)
        self.deadlocked = view(L.soko_deadlocked, n_envs)
        self.on_goal = view(L.soko_on_goal, n_envs)
        self.steps = view(L.soko_steps, n_envs)
        self.level = view(L.soko_level, n_envs)
        self.player = view(L.soko_player, n_envs)
        self.n_boxes = view(L.soko_n_boxes, n_envs)

    def __del__(self):
        if getattr(self, "_e", None):
            self._lib.soko_destroy(self._e)
            self._e = None

    def _err(self):
        return self._lib.soko_last_error(self._e).decode()

    @property
    def num_levels(self) -> int:
        return self._lib.soko_num_levels(self._e)

    def load_levels(self, path: str, prefix: str = "") -> range:
        """Append every level in a file. Returns the range of new level ids."""
        start = self.num_levels
        n = self._lib.soko_load_levels(self._e, os.fsencode(path), prefix.encode())
        if n < 0:
            raise OSError(self._err())
        return range(start, start + n)

    def add_level(self, rows, name: str = "") -> int:
        text = rows if isinstance(rows, str) else "\n".join(rows)
        i = self._lib.soko_add_level(self._e, text.encode(), name.encode())
        if i < 0:
            raise ValueError(self._err())
        return i

    def reset(self, env_ids, level_ids) -> None:
        env_ids = np.ascontiguousarray(env_ids, dtype=np.int32)
        level_ids = np.ascontiguousarray(np.broadcast_to(level_ids, env_ids.shape), dtype=np.int32)
        if self._lib.soko_reset(self._e, env_ids.ctypes.data_as(_i32p), level_ids.ctypes.data_as(_i32p), len(env_ids)):
            raise IndexError(self._err())

    def step(self, actions) -> None:
        a = np.ascontiguousarray(actions, dtype=np.uint8)
        assert a.shape == (self.n_envs,), f"actions must have shape ({self.n_envs},)"
        self._lib.soko_step(self._e, a.ctypes.data_as(_u8p))

    def set_max_steps(self, n: int) -> None:
        """Step limit for episodes; applies from the next step on."""
        self._lib.soko_set_max_steps(self._e, n)
        self.max_steps = n

    def end_on_deadlock(self, on: bool = True) -> None:
        """End episodes as soon as `deadlocked` fires (saves rollout time; the episode is a fail)."""
        self._lib.soko_set_end_on_deadlock(self._e, int(on))

    def solve(self, level_id: int, max_states: int = 3_000_000):
        """Fewest-moves solution of a level: (actions as a uint8 array, pushes), or None
        if it has no solution or the search hit max_states. Takes a few ms on Boxoban."""
        buf = C.create_string_buffer(8192)
        stats = (C.c_double * 3)()
        m = self._lib.soko_solve_level(self._e, level_id, max_states, buf, len(buf), stats)
        if m < 0:
            return None
        return np.array(["udlr".index(ch) for ch in buf.value.decode()], dtype=np.uint8), int(stats[0])

    def _text(self, fn, i) -> str:
        buf = C.create_string_buffer(4096)
        n = fn(self._e, i, buf, len(buf))
        if n < 0:
            buf = C.create_string_buffer(-n)
            fn(self._e, i, buf, len(buf))
        return buf.value.decode()

    def level_rows(self, level_id: int) -> list[str]:
        """Level as text rows, at its original size (what the viewer's episode `level` wants)."""
        return self._text(self._lib.soko_level_text, level_id).rstrip("\n").split("\n")

    def level_name(self, level_id: int) -> str:
        return self._text(self._lib.soko_level_name, level_id)

    def render(self, env_id: int) -> str:
        return self._text(self._lib.soko_render, env_id)
