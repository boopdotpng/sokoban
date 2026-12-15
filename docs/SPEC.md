# Sokoban spec

The contract shared by the Python reference (`soko/rules.py`), the browser
viewer (`viewer/js/engine.js`) and the C++ simulator. If the C++ sim
passes `tests/vectors.jsonl`, the viewer can replay what it produces.

## Level text

One character per cell, rows top to bottom. Short rows are padded with floor.

| char | cell |
|---|---|
| `#` | wall |
| ` ` `-` `_` | floor |
| `.` | goal |
| `$` | box |
| `*` | box on a goal |
| `@` | player |
| `+` | player on a goal |

A valid level has exactly one player and as many boxes as goals (at least one).

Level files use the Boxoban layout: a `; name` line, the rows, a blank line.
DeepMind's Boxoban files load as is.

## Cells and actions

Cell index `i = r * w + c`, where `w` is the longest row's length.

| action | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| direction | up (r−1) | down (r+1) | left (c−1) | right (c+1) |

`a ^ 1` is the opposite direction.

## Step

Given the player at `p` and action `a`, let `t` be one cell from `p` in direction `a`:

1. If `t` is off the grid or a wall: nothing changes.
2. If `t` holds a box, let `b` be one cell past `t`. If `b` is off the grid,
   a wall or another box: nothing changes. Otherwise the box moves `t → b`
   and the player moves to `t` (a **push**).
3. Otherwise the player moves to `t`.

A step that changes nothing still counts as a step for agents, so it costs
time against the step limit.

The level is **solved** when every box is on a goal. The episode ends on
solve or at `max_steps`. Actions after the solve are ignored (the viewer
stops replaying there too).

## Deadlocks (C++ env only, not part of the rules)

After a push, the env sets `deadlocked` if the box landed on a dead cell (no
goal reachable by pushing it, even on an empty board) or completed a 2×2
block of walls and boxes containing a box off its goal. Both mean the level
can no longer be solved. The checks are sound but incomplete. With
`end_on_deadlock` on, the episode ends (`done`) at that step.

## Episode lines (what trainers write)

Append one JSON object per line to `runs/<run>/episodes.jsonl`. The viewer
streams new lines as they're written. Only `level` and `actions` are required.

```jsonc
{
  "run": "nca-v3",            // run name
  "step": 1200,               // training step; groups are keyed by (run, step, group)
  "group": 37,                // GRPO group id: all members start from the same level
  "group_size": 8,            // in follow mode the viewer jumps to a group once it has this many
  "member": 3,                // index within the group
  "level_id": "boxoban-hard/0042",
  "level": ["#####", "#@$.#", "#####"],
  "max_steps": 120,
  "actions": [3, 3, 0],
  "solved": true,             // optional, recomputed from actions if missing
  "reward": 0.82,
  "advantage": 1.31,
  "probs": [[0.1, 0.1, 0.1, 0.7]],     // optional, one row per action: P(up, down, left, right)
  "overlays": {                         // optional, one H×W map per action (nested or flat)
    "h12": [[[0.0, 0.3, ...], ...]],
    "pca0": [[...]]
  }
}
```

`probs[t]` and `overlays[name][t]` describe the state the agent saw when it
chose `actions[t]`. Overlays are scaled per rollout to their own maximum
absolute value. Any negative value switches that overlay to a blue/orange
diverging map.

Overlays are big. Log a few groups every N steps, not every rollout, and
round to 3 decimals.

## Test vectors

`python -m scripts.make_vectors` writes `tests/vectors.jsonl`, one case per line:

```jsonc
{
  "level": [...],        // level rows
  "actions": [...],      // applied in order, even past a solve
  "players": [...],      // player cell index after each action
  "pushed": [...],       // 1 if that action pushed a box
  "solved_at": 14,       // actions taken when first solved, or null
  "final": [...]         // level rows after all actions
}
```

Every 4th case follows a real solution, so solves are covered.
`node tests/check_js_engine.mjs` checks the viewer's engine against these. Do
the same for the C++ sim.
