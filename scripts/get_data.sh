#!/usr/bin/env bash
# Download Boxoban and build the generated datasets into data/. Needs `make` first.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
[ -d data/boxoban-levels ] || git clone --depth 1 https://github.com/deepmind/boxoban-levels data/boxoban-levels
$PY -m scripts.import_boxoban    # Boxoban sets into levels/ for the viewer
$PY -m scripts.make_pretrain     # data/pretrain: random physics rooms (blind agents)
$PY -m scripts.make_curriculum   # data/generated: easy 1-3 box levels
$PY -m scripts.make_goal_pairs   # data/goal-pairs: paired memory/`distant` tests
$PY -m scripts.extra_pairs
