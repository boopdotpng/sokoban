"""A slow, simple solver: breadth-first search over pushes. Stdlib only.

Push-optimal, not move-optimal. It exists so the reference side (test vectors,
level generation) doesn't depend on the C++ code it's checking. For real work
use the C++ solver: soko.env.solve_rows() or SokobanEnv.solve().
"""

from collections import deque

from soko.rules import Level, is_solved


def live_cells(lv: Level) -> frozenset[int]:
    """Cells a lone box could still be pushed to a goal from. A box on any
    other cell is a simple deadlock (corners, dead wall stretches)."""
    live = set(lv.goals)
    q = deque(lv.goals)
    while q:
        x = q.popleft()
        for a in range(4):
            # The box got to x by a push in direction a: it came from y = x - d,
            # with the player standing at y - d.
            back = a ^ 1  # opposite direction (0<->1, 2<->3)
            y = lv.neighbor(x, back)
            if lv.blocked(y) or y in live:
                continue
            z = lv.neighbor(y, back)
            if lv.blocked(z):
                continue
            live.add(y)
            q.append(y)
    return frozenset(live)


def _reach(lv: Level, boxes: frozenset[int], start: int) -> dict[int, tuple[int, int] | None]:
    """BFS over cells the player can walk to. Maps cell -> (prev cell, action)."""
    par: dict[int, tuple[int, int] | None] = {start: None}
    q = deque([start])
    while q:
        x = q.popleft()
        for a in range(4):
            y = lv.neighbor(x, a)
            if lv.blocked(y) or y in boxes or y in par:
                continue
            par[y] = (x, a)
            q.append(y)
    return par


def _walk(par: dict[int, tuple[int, int] | None], to: int) -> list[int]:
    path = []
    while par[to] is not None:
        to, a = par[to]
        path.append(a)
    return path[::-1]


def solve(lv: Level, boxes: frozenset[int] | None = None, player: int | None = None,
          max_states: int = 300_000) -> list[int] | None:
    """Breadth-first search over pushes (push-optimal, not move-optimal).
    Returns a list of actions, [] if already solved, or None if unsolvable
    or the state budget ran out."""
    boxes = lv.boxes if boxes is None else boxes
    player = lv.player if player is None else player
    if is_solved(lv, boxes):
        return []
    live = live_cells(lv)
    if not boxes <= live:
        return None
    par0 = _reach(lv, boxes, player)
    start = (boxes, min(par0))
    parent: dict = {start: None}
    q = deque([(boxes, player, par0, start)])
    while q:
        bx, pl, par, key = q.popleft()
        for b in bx:
            for a in range(4):
                stand = lv.neighbor(b, a ^ 1)
                dest = lv.neighbor(b, a)
                if stand not in par or lv.blocked(dest) or dest in bx or dest not in live:
                    continue
                nb = (bx - {b}) | {dest}
                npar = _reach(lv, nb, b)
                nkey = (nb, min(npar))
                if nkey in parent:
                    continue
                parent[nkey] = (key, _walk(par, stand) + [a])
                if is_solved(lv, nb):
                    moves = []
                    k = nkey
                    while parent[k] is not None:
                        k, seg = parent[k]
                        moves = seg + moves
                    return moves
                if len(parent) > max_states:
                    return None
                q.append((nb, b, npar, nkey))
    return None
