"""Compares the C++ solver's move counts with plain breadth-first search over
every (player, boxes) state, which is optimal by construction but slow. Also
replays each C++ solution through the Python rules to check it really solves.

    python -m tests.check_solver_optimal
"""
import json
import os
import sys
from collections import deque

from soko.env import solve_rows
from soko.rules import is_solved, parse, read_levels, step

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bfs_moves(lv, cap=3_000_000):
    start = (lv.player, lv.boxes)
    seen = {start}
    q = deque([(start, 0)])
    while q:
        (p, b), d = q.popleft()
        if is_solved(lv, b):
            return d
        for a in range(4):
            nb, np_, _ = step(lv, b, p, a)
            if (np_, nb) not in seen:
                seen.add((np_, nb))
                q.append(((np_, nb), d + 1))
        if len(seen) > cap:
            return None
    return -1


levels = [rows for _, rows in read_levels(os.path.join(ROOT, "levels", "starter.txt"))]
levels += [json.loads(l)["level"] for l in open(os.path.join(ROOT, "tests", "vectors.jsonl"))][:120]
bad = checked = 0
for rows in levels:
    lv = parse(rows)
    sol = solve_rows(rows, 2_000_000)
    m = sol.get("moves", -1)
    ref = bfs_moves(lv)
    if ref is None:
        continue
    checked += 1
    if m != ref:
        bad += 1
        print("mismatch:", m, "vs BFS", ref, rows)
        continue
    if m > 0:
        b, p = lv.boxes, lv.player
        for ch in sol["actions"]:
            b, p, _ = step(lv, b, p, "udlr".index(ch))
        if not is_solved(lv, b):
            bad += 1
            print("solution doesn't solve:", rows)
print(f"{bad} problems" if bad else f"solver is optimal on all {checked} levels checked")
sys.exit(1 if bad else 0)
