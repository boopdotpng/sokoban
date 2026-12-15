# DRC failure anatomy and SAE features

2026-12-13. Model: `weights/drc/medium/model.pt` (352,837 params), greedy, 8:4 ticks unless stated otherwise.
Evaluation: the first 1000 boards of `data/boxoban-levels/hard/002.txt`, where it wins 563.
Summary files are in `results/interp/`. Raw activations and SAE checkpoints are in `runs/interp/` (gitignored); everything regenerates in minutes on an M4 Pro.
For the SokoLoop transformer and its comparison with this model, see `INTERP_LOOP.md`.

## 1. How games fail

`scripts/failure_anatomy.py` uses the optimal solver to find each failed game's point of no return (PNR): the first state it proves unsolvable.

| Ticks | Won | Irreversible mistake | Still solvable at the end (loops) |
|---|---:|---:|---:|
| 8:4 | 563 | 288 (157 end in the env's deadlock check, 131 time out) | 149 |
| 32:2 | 580 | 335 | 85 |

- **Fatal push.**
  - Timing: median step 13, push 1–10. The game then lasts a median of 74 more moves.
  - Confidence: median 0.996 against 0.99999 for pushes in won games; 10th percentile 0.64 against 0.99.
- **After the PNR.**
  - Value falls 0.62 across the fatal push (median +0.04 across ordinary pushes) and halves within about 5 moves.
  - Revisited states rise to 60% of moves by +40 and 91% by +80.
  - Within failed games, post-PNR states are separable with AUC 0.85 from the value head and 0.89 from a linear probe on pooled state.
- **Before the game starts.**
  - Value at t=0 predicts the outcome with AUC 0.52–0.54 at matched solution length.
  - First-move confidence is 0.957 in won games and 0.956 in lost ones.
- **Loops.** These start revisiting by about step 16 and still have about 52 optimal moves left: they never found a plan.
- **More initial thinking (32:2).** Turns loops into wins and into confident mistakes.

## 2. SAE

- **Data** (`scripts/sae_collect.py`): one 192-dim vector per (move, floor cell) — h and c of all 3 layers. Labels:
  - cell contents;
  - the direction the agent next enters the cell;
  - the direction a box is next pushed off it;
  - whether the move is past the PNR.
- **Sets:** training 5.8M vectors (hard/001 plus medium/valid/000, 2000 games); evaluation 3.2M (hard/002).
- **Model** (`scripts/sae_train.py`): Matryoshka TopK SAE (prefixes 32/128/512/full) with AuxK, 8 epochs.
- **Splice test:** every move, the floor-cell state is replaced by the SAE reconstruction and the game continues.

| SAE | FVU | FVU, L2 c | Splice win rate (baseline 56.3%, mean 0%) |
|---|---:|---:|---:|
| 2048 features, k=16 | 0.130 | 0.042 | 35.3% |
| 2048 features, k=32 | 0.070 | n/a | 43.6% |
| 4096 features, k=16 | 0.127 | n/a | 34.8% |

The number of active features k matters; doubling the dictionary at k=16 does not help.

**Concepts** (`scripts/sae_analyze.py`). The best single feature for "a box will be pushed in direction D from this cell, and there is no box here now" reaches AUC 0.69–0.93. That is about the same as the best raw channel (0.88–0.92). No clear gain over channels yet.

**The "lost" feature: feature 6 (k16), reproduced as feature 25 (k32, cosine 0.64).**
- Its decoder sits mostly in L2: c 55%, h 26%. It fires on floor cells across the whole board.
- Mean activation per move: 0.05 in won games, 0.64 in loop games, 3.8 after the PNR.
- Spearman correlation with value: −0.86. Within failed games it separates post-PNR states with AUC 0.85, the same as value.
- It has the largest jump across the fatal push of any feature (effect size 0.63).

**Steering** (`scripts/sae_steer.py`). Edits keep the SAE error and are applied every move. Columns are won / deadlock / timeout / revisited states:

| Edit | Won | Deadlock | Timeout | Revisits |
|---|---:|---:|---:|---:|
| None | 56.3% | 15.7% | 28.0% | 47% |
| Suppress feature 6 | 55.0% | 1.7% | 43.3% | 59% |
| Inject feature 6, α=1 | 28.8% | 17.6% | 53.6% | 73% |
| Inject feature 6, α=2 | 12.2% | 19.3% | 68.5% | 83% |
| Inject feature 6, α=4 | 4.4% | 26.7% | 68.9% | 86% |
| Random direction, same norm, α=1 | 52.9% | | | 50% |
| Random direction, same norm, α=2 | 48.5% | | | 55% |
| Random direction, same norm, α=4 | 37.8% | | | 68% |

**Reading.** After a confident fatal push, the network detects the loss within a few moves and writes a global "lost" state into L2's memory. That state causally switches it into wandering and late desperation pushes. It has no useful action in that mode, which motivates a restart/undo action.

## Reproduce

```sh
py=../.venv/bin/python; ck=weights/drc/medium/model.pt; h=data/boxoban-levels/hard
$py scripts/failure_anatomy.py $ck --levels $h/002.txt --n 1000 --json results/interp/anatomy-8-4.json
$py scripts/failure_anatomy.py $ck --levels $h/002.txt --n 1000 --init-ticks 32 --ticks 2 --json results/interp/anatomy-32-2.json
$py scripts/sae_collect.py $ck --levels $h/001.txt data/boxoban-levels/medium/valid/000.txt --n 1000 1000 --out runs/interp/sae/train.npz
$py scripts/sae_collect.py $ck --levels $h/002.txt --n 1000 --out runs/interp/sae/eval.npz
$py scripts/sae_train.py --train runs/interp/sae/train.npz --eval runs/interp/sae/eval.npz --m 2048 --k 16 --epochs 8 --out runs/interp/sae/m2048-k16.pt
$py scripts/sae_analyze.py runs/interp/sae/m2048-k16.pt runs/interp/sae/eval.npz
$py scripts/sae_steer.py runs/interp/sae/m2048-k16.pt --feature 6 --json runs/interp/sae/m2048-k16/steer-f6.json
```

Timing on an M4 Pro:
- Anatomy: under 1 minute.
- Collection: about 1 minute (3.4 GB of npz).
- SAE training: about 4 minutes.
- Analysis: about 1 minute.
- Steering sweep: about 4 minutes.
