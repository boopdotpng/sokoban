# SokoLoop interp vs the DRC

2026-12-14. Models:
- `weights/loop/medium/model.pt`: SokoLoop D=64, 77,097 params (48.4k in the recurrent block), trained 8:4.
- `weights/loop/medium-8tick/model.pt`: same architecture, trained 16:8.
- `weights/drc/medium/model.pt`: DRC, 352,837 params, 8:4.

Unless stated otherwise: greedy, the first 256 boards of `data/boxoban-levels/hard/002.txt`, 200-step cap, MPS.
Each model runs at its training ticks.

**Sources.**
- Raw logs: `results/interp/loop64/`.
- Scripts: `scripts/loop_interp/`. Run them from the repo root.
- `ablations.log` ends in a traceback: the probe section crashed because of a `no_grad` bug. `phase4b_probes.py` is the fixed rerun and produced `plan-probes.log`.
- `internals.log` was written by an earlier version of `phase4_mech_interp.py`. Its trailing ablations use n=128; use the n=256 ones in `ablations.log`.

## 1. Headline (`ladder-ticks-memory-d4.log`)

| Model | Unfiltered valid | Medium valid | Hard/002 | Hard/002 D4-8x union |
|---|---:|---:|---:|---:|
| drc-medium (8:4) | 98.8% | 83.2% | **56.2%** | **87.9%** |
| loop-medium (8:4) | 95.7% | 62.1% | 32.8% | 65.2% |
| loop-medium-8tick (16:8) | 96.5% | 65.2% | 39.1% | 75.4% |

- **The models fail on different boards.**
  - Single pass: both win 68, DRC only 76, loop only 32, neither 80.
  - D4 union: both 183, DRC only 42, loop only 10, neither 21. Together they solve 91.8%.
- **SokoLoop has the same orientation gap as the DRC.**
  - loop-t8: 38.3% mean per symmetry vs 75.4% union.
  - DRC: 55.2% vs 87.9%.
  - Committing to whatever plan the orientation suggests is not specific to ConvLSTMs.
- **1000-board GPU numbers** (from the T3 chat "Sokoban SAE Findings and Next Steps"; the script was lost with the vast instance):
  - loop-medium-8tick on hard/002: 37.0% canonical, 73.2% D4 union.
  - Test-time tick sweep on the same 1000 boards:

    | Ticks | Solve | Deadlocks |
    |---|---:|---:|
    | 4:4 | 30.8% | 47.5% |
    | 8:4 | 32.2% | |
    | 16:8 | 37.0% | 35.8% |
    | 32:8 | 37.0% | |
    | 32:16 | 36.0% | 25.8% |
    | 48:16 | 36.5% | |

    Blank cells weren't reported.

## 2. Test-time ticks (`ladder-ticks-memory-d4.log`)

Columns are ticks before the first move : ticks per move after that.

| Model | 4:2 | 8:4 | 16:4 | 16:8 | 32:4 | 32:8 | 32:16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| loop-t8 | 22.3% | 29.3% | 31.2% | **39.1%** | 31.6% | 38.7% | 37.1% |
| loop-m1 | 26.2% | 32.8% | 32.8% | 35.9% | | 33.6% | |
| DRC (`tick-sweep-cpu-partial.log`) | 53.5% | 56.2% | | 52.0% | | 51.2% | (32:2) 59.0% |

- More initial ticks do almost nothing for SokoLoop (16:8 → 32:8 is −0.4 points). More ticks per move help (+7.9 points from 16:4 to 16:8 for t8).
- More ticks trade deadlocks for timeouts (t8 at 32:16: 28% dead, 35% timeout).

## 3. Failure anatomy (`failure-anatomy.log`, exact-solver PNR)

| Model | Won | Irreversible (env deadlock / timeout after PNR) | Solvable loops |
|---|---:|---:|---:|
| DRC | 56.2% | 30.1% (16.4% / 13.7%) | 13.7% |
| loop-m1 | 32.8% | 58.6% (44.5% / 14.1%) | 8.6% |
| loop-t8 | 39.1% | 53.9% (35.9% / 18.0%) | 7.0% |

- **The gap is immediate deadlocks**, not loops. SokoLoop has *fewer* loops in solvable states than the DRC. The gap is present on short puzzles too: with optimal length ≤45, DRC wins 68.9% and loop-t8 50.0%.
- **Fatal pushes look the same in both models.** Median step 12.5–16, median push number 4, confidence about 0.99. Value drops about 0.3–0.4 across the fatal push.
- **SokoLoop detects "lost" better after the fact.**
  - Within failed games, post-PNR value AUC is 0.90 (m1) and 0.90 (t8), vs 0.81 for the DRC.
  - A probe on the registers alone reaches 0.93 / 0.91.
- **SokoLoop has some signal at t=0.**
  - Value AUC for win vs fail at t=0: m1 0.685, t8 0.596, DRC 0.572.
  - m1 is less confident on boards it goes on to fail (0.927 vs 0.974 on wins); t8 shows no such gap.
  - Not controlled for solution length, unlike `INTERP.md`.

## 4. Memory, registers, ablations (`ablations.log`, loop-t8, 16:8)

| Ablation | Win | Dead | Timeout |
|---|---:|---:|---:|
| Baseline | 39.1% | 35.9% | 25.0% |
| Replace all 12 registers with their mean every tick | 37.9% | 35.9% | 26.2% |
| Zero the registers' contribution to the readout | 34.8% | 23.0% | 42.2% |
| Block cell↔register attention | 5.1% | 45.7% | 49.2% |
| Zero the registers every tick | 5.1% | 28.9% | 66.0% |
| Zero head 0 / 1 / 2 / 3 | 2.0% / 12.5% / 27.0% / 9.0% | | |
| Zero the depthwise conv / attention / FFN | 0% / 0% / 0% | | |

- **Reset `h` every move:** 0% for every model, DRC included. Memory carried across moves is necessary.
- **The registers act as one global summary channel**, not as a 12-slot scratchpad.
  - Within a board they are near-identical: pairwise cosine 0.975 (t8), 0.966 (m1).
  - Collapsing them to their mean costs 1.2 points.
  - Cutting cells off from them costs 34 points.

## 5. Internals (`internals.log`, move 0, ticks 1–32)

- **Update gate.** At tick 16 the median spatial channel has g = 0.97, and p10 is 0.49. Most channels are rewritten every tick; only a handful carry memory.
- **Sublayer update norms per tick.** Depthwise conv about 2.5, attention about 1.6, FFN about 21. The FFN dominates before `norm_out`.
- **Attention is diffuse.**
  - Spatial-query entropy is 4.17–4.48, against a maximum of ln 112 = 4.72.
  - 14–31% of each head's attention mass lands on walls.
  - Only 7–11% lands on boxes, and 5–14% on goals.
  - QK-norm weights are about 0.96. Since `d_head = 16`, the logits are capped at about ±3.7 before the bias.
- **Convergence.** The policy converges over ticks: the flip rate falls from 0.34 at tick 2 to 0.02 at tick 16, and entropy from 0.31 to 0.10. This is the same pattern as the DRC.
- **State geometry.**
  - Floor-cell `h` has effective rank 25.5/64, with 52 dims for 99% of variance.
  - R²(board → h16) = 0.30.

## 6. Plan probes (`plan-probes.log`, won games, floor cells with no box)

| Representation | Future visit (≤10 moves) | Future push, any direction | Future push direction |
|---|---:|---:|---:|
| loop64 `h` (64d) | 0.890 | 0.990 | 0.992 |
| DRC L0 / L1 / L2 (64d each) | 0.861 / 0.844 / 0.880 | 0.973 / 0.971 / 0.956 | 0.986 / 0.991 / 0.975 |
| DRC all layers (192d) | 0.903 | 0.990 | 0.996 |

Restricted to the 140 won boards the models share.

- **SokoLoop encodes the future plan about as well as the DRC, dimension for dimension.**
- **It builds the plan more slowly over the initial ticks** (future-push AUC, any direction / direction):

  | Tick | DRC, all layers | loop64 |
  |---|---|---|
  | 1 | | 0.860 / 0.921 |
  | 4 | 0.949 / 0.971 | 0.918 / 0.949 |
  | 8 | 0.970 / 0.982 | 0.947 / 0.964 |
  | 16 | | 0.958 / 0.971 |

  loop64 needs 16 ticks to approach what the DRC has at tick 4.
- **Effective rank across won games:** loop64 19.5/64 (51 dims for 99%); DRC all layers 27.6/192 (98 dims for 99%).

## Caveats

- n=256 boards means about ±3 points of noise per number. The D4 numbers are on the same 256 boards.
- All checkpoints are `best-hard.pt`, which was selected on hard/000, not hard/002.
- The probes are logistic regressions on won games only, so they show the plan is decodable, not that it is used.
- The architecture fixes this suggests (attention temperature, a dense 3×3 mixer, separating slow memory from per-tick compute, fewer registers) are hypotheses that haven't been tested yet.
