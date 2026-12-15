"""Sokoban rules: the reference implementation. Stdlib only.

The ground truth the C++ sim (sim/) and the viewer (viewer/js/engine.js) are
checked against; see docs/SPEC.md and tests/. Speed doesn't matter here.

Cells are indexed i = r * w + c. A Level holds the static part (walls, goals)
plus the starting boxes and player; the moving state is (boxes, player).
"""

from __future__ import annotations

from dataclasses import dataclass

# Action encoding (shared with the viewer and the C++ sim): 0 up, 1 down, 2 left, 3 right.
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_CHARS = "udlr"


@dataclass(frozen=True)
class Level:
    h: int
    w: int
    walls: frozenset[int]
    goals: frozenset[int]
    boxes: frozenset[int]  # initial boxes
    player: int  # initial player

    def delta(self, a: int) -> int:
        dr, dc = DIRS[a]
        return dr * self.w + dc

    def neighbor(self, i: int, a: int) -> int | None:
        """Cell one step from i in direction a, or None if it leaves the grid."""
        dr, dc = DIRS[a]
        r, c = divmod(i, self.w)
        r, c = r + dr, c + dc
        if 0 <= r < self.h and 0 <= c < self.w:
            return r * self.w + c
        return None

    def blocked(self, i: int | None) -> bool:
        return i is None or i in self.walls

    def rows(self, boxes: frozenset[int] | None = None, player: int | None = None) -> list[str]:
        boxes = self.boxes if boxes is None else boxes
        player = self.player if player is None else player
        out = []
        for r in range(self.h):
            row = []
            for c in range(self.w):
                i = r * self.w + c
                g = i in self.goals
                if i in self.walls:
                    ch = "#"
                elif i == player:
                    ch = "+" if g else "@"
                elif i in boxes:
                    ch = "*" if g else "$"
                else:
                    ch = "." if g else " "
                row.append(ch)
            out.append("".join(row).rstrip())
        return out


def parse(rows: list[str]) -> Level:
    rows = [r for r in rows if r.strip()]
    h, w = len(rows), max(len(r) for r in rows)
    walls, goals, boxes, players = set(), set(), set(), []
    for r, row in enumerate(rows):
        for c, ch in enumerate(row.ljust(w)):
            i = r * w + c
            if ch == "#":
                walls.add(i)
            elif ch in " -_":
                pass
            elif ch == ".":
                goals.add(i)
            elif ch == "$":
                boxes.add(i)
            elif ch == "*":
                boxes.add(i)
                goals.add(i)
            elif ch == "@":
                players.append(i)
            elif ch == "+":
                players.append(i)
                goals.add(i)
            else:
                raise ValueError(f"unknown level character {ch!r} at row {r}, col {c}")
    if len(players) != 1:
        raise ValueError(f"level needs exactly one player, found {len(players)}")
    if len(boxes) != len(goals) or not boxes:
        raise ValueError(f"level has {len(boxes)} boxes and {len(goals)} goals; they must match and be > 0")
    return Level(h, w, frozenset(walls), frozenset(goals), frozenset(boxes), players[0])


def step(lv: Level, boxes: frozenset[int], player: int, a: int) -> tuple[frozenset[int], int, bool]:
    """One move. Returns (boxes, player, pushed). Walking into a wall or an
    unpushable box is a no-op (but still costs the agent a step)."""
    t = lv.neighbor(player, a)
    if lv.blocked(t):
        return boxes, player, False
    if t in boxes:
        b = lv.neighbor(t, a)
        if lv.blocked(b) or b in boxes:
            return boxes, player, False
        return (boxes - {t}) | {b}, t, True
    return boxes, t, False


def is_solved(lv: Level, boxes: frozenset[int]) -> bool:
    return boxes == lv.goals


# ---------------------------------------------------------------- level files


def read_levels(path: str) -> list[tuple[str, list[str]]]:
    """Read a Boxoban/XSB-style file: optional '; name' lines, levels separated
    by blank lines or comment lines."""
    out, name, cur = [], None, []

    def flush():
        nonlocal cur, name
        if cur:
            out.append((name or str(len(out)), cur))
        cur, name = [], None

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(";"):
                flush()
                name = line[1:].strip()
            elif not line.strip():
                flush()
            else:
                cur.append(line.rstrip())
    flush()
    return out


def write_levels(path: str, levels: list[tuple[str, list[str]]]) -> None:
    with open(path, "w") as f:
        for name, rows in levels:
            f.write(f"; {name}\n")
            f.write("\n".join(rows) + "\n\n")
