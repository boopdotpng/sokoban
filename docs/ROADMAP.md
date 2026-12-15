# Sokoban roadmap

Compiled 2026-12-13 from the T3 chats ("Sokoban Long-Horizon Planning", "Improve Sokoban Planning with Weight Edits",
the Path B and compression delegate threads), the Claude transcripts, DRC.md, WEIGHT_EDITS.md, README.md and runs/.

## Where we are

- **Model:** DRC (3 ConvLSTM layers, width 32), **352,837 params**.
  - Sees the live board every tick.
  - Thinks for 8 ticks before the first move, then 3–4 ticks per move.
  - Trained with PPO from scratch: no solver labels, no search.
- **Single pass (greedy, one orientation):** about 55% on Boxoban hard, which was never trained on (`weights/drc/medium/model.pt`).
  - 55.4% on 820 reserved boards at 8:4 ticks.
  - 57.8% at 32:2.
  - The weight edit gets 59.5%.
- **Union over the 8 board symmetries (D4-8x):** 86.7% on 256 hard boards, and 89–92% on file 001 (with the edit).
  - Solves are 1.14× optimal length on average.
  - 24% are exactly optimal.
- **Main open problem:** the network usually finds *a* working plan in some orientation. It commits with high confidence to the plan from whichever orientation it was given. When that plan is wrong, it deadlocks or loops.
  - Entropy *falls* as ticks increase (0.25 → 0.07).
  - 100% of timeouts are limit cycles.
  - Doubling the move limit adds 0 solves.

## Experiment log

| # | Phase | What | Result | Status |
|---|---|---|---|---|
| 1 | Blind agents | Saw the start board once, then played from memory. Rules pretraining, GRPO, curriculum, ponder (186k–273k params) | World model is fine (probes: goals 1.0, boxes 0.95), but stalled at 2 boxes (about 30% greedy). `distant` was 0 in every run. More thinking passes did nothing | Abandoned; runs in `runs/_archive_blind` |
| 2 | Opus side test | LLM solving hard levels | 4/5 at about $1 each | Reference point |
| 3 | Path B: drc-unfiltered | DRC + PPO on unfiltered Boxoban, about 100M moves, 5090 at 23–26k moves/s | Valid 98.4%, hard 21.1%, `distant` 100% from iter 500 | Done |
| 4 | Tick sweep, drc-unfiltered | More ticks per move | 32:32 *hurts* (hard 10.5%) | Done |
| 5 | drc-medium | Fine-tune on medium with a random tick schedule | Hard 55%. Zero-shot 12×12 boards 100%, 14×14 97–100% | Done; **this is the best model** |
| 6 | Long thinking | 32:16 ticks | Deadlocks 23% → 7%, optimal 8% → 18%, but solve rate 43% because of timeouts | Done |
| 7 | PLR-1/2 | Prioritized replay of failed levels, revisit penalty | 47–49% on hard; stopped | Killed; checkpoints lost |
| 8 | D4 portfolio | Ways to combine the 8 orientations | Logit averaging 57%, sampling pass@8 63%, tick-config union 64.5%, **D4-8x union 86.7%**. Picking the orientation by the value head: 49.2% (*worse* than a single pass) | Done |
| 9 | Pivot A: d4-a3 | Clone the shortest D4 win into one pass (`zero/d4_self_improve.py`) | **Collapsed**: single 55 → 37%, D4 86 → 74% | Failed; checkpoint lost |
| 10 | Pivot B: drc-23k-kd-1 | 23k separable model, PPO + distillation from the best model, on medium | `distant` 100% but valid 5–6%, hard 1% | Paused; checkpoint lost |
| 11 | Compression tiers | Tied 127k / separable 23k / 13.6k param variants | Implemented; only the 23k was trained (#10) | Open |
| 12 | Weight extrapolation | `W + 0.12·(W_med − W_unf)` | Greedy +2.7 points, pass@8 +3.1 points (CI +1.2 to +5.0), D4 89 → 92%. Held-out 820 boards: 55.4 → 58.2% | Done; `runs/weight-lab` |
| 13 | Per-layer edits | Keep the encoder unchanged, scale the rest | 59.5% at 32:2; no clear advantage over the uniform edit. Missed the 65% target | Done |
| 14 | Memory transplant | Swap memory at the first point where the two models disagree, n=606 | Move flips: L0 15%, L1 20%, **L2 41%**, all layers 60%. Board 530: transplanting memory solves it, forcing the move doesn't | Done; plan is mostly in **L2's memory** |
| 15 | Failure analysis | `interp_drc.py` | Failures are confident, not indecisive. Hidden state converges 16× by tick 32. Timeouts are all cycles | Done |

## How solid the claims are

- **"Plans far-out objectives."** The `distant` metric is narrow and saturated:
  - One box, one lane, goal 3–4 cells away, first move only.
  - The 23k model that can't play also scores 100%.
  - Stronger evidence: 55% on held-out 4-box hard levels (median optimal solution 55 moves), zero-shot larger boards, more initial thinking helps, and the L2 memory transplant.
  - Still missing: probes for the planned future box/agent paths (the Taufeeque/Bush-style analysis) and a harder multi-box `distant` test.
- **"Beats DeepMind at stock."** There are no baseline numbers or matched protocol in the repo yet. To make the claim, pin down:
  - Which paper and table.
  - Level split and number of boards.
  - Step limit, ticks and training steps.
  - Their param count.

  Report the D4 union as an 8×-compute result next to their thinking-step numbers, not as a stock result.
- **Eval noise.** 128-board evals move 0.78 points per board. Use the 820 reserved boards, or all 3,076 unused hard boards, for anything you plan to report.

## Failure anatomy (`scripts/failure_anatomy.py`, results in `results/interp/anatomy-*.json`)

Setup: `best-hard.pt` on 1000 boards from hard/002, greedy. For each failed episode, the exact solver finds the
point of no return (PNR): the first state it proves unsolvable.

| Ticks | Won | Irreversible mistake | Never unsolvable (loops) |
|---|---:|---:|---:|
| 8:4 | 563 | 288 (157 caught by the deadlock check, 131 time out) | 149 |
| 32:2 | 580 | 335 | 85 |

- **Two different failure modes.**
  - **Irreversible mistake (two-thirds of failures).** The fatal push comes early: median step 13, push 1–10.
    - It is usually confident (median p = 0.996) but less so than normal pushes in won games (median 0.99999). The 10th percentile is 0.64 vs 0.99.
    - The cheap deadlock check catches only about half of these. The rest wander for a median of 74 more moves, with revisits climbing to about 90% of moves.
  - **Loops in a still-solvable state (one-third).** These start revisiting by step 16 and finish with about 52 optimal moves still left, i.e. they never found a plan at all.
- **More initial thinking moves boards between the two modes.** At 32:2, loops drop from 149 to 85, but confident fatal mistakes rise from 288 to 335. So longer thinking helps it *find* a plan, not *check* one.
- **The model does notice after the fact.**
  - Within failed games, the value head separates post-PNR from pre-PNR states with AUC 0.85, and a linear probe on pooled memory reaches 0.89.
  - Value drops 0.62 across the fatal move vs +0.04 (median) across normal pushes, and it halves within about 5 moves.
  - Nothing in the policy acts on this.
- **It does not know beforehand.**
  - Value at t=0 predicts win/fail with AUC 0.52–0.54 once solution length is controlled for.
  - First-move confidence is 0.957 for won games vs 0.956 for failed ones.
  - This explains why value-based orientation routing failed.

## SAE on per-cell state (`scripts/sae_collect.py`, `sae_train.py`, `sae_analyze.py`, `sae_steer.py`)

- **Data.** Activations from `best-hard.pt` playing greedily.
  - One 192-dim vector per (move, floor cell): h and c of all 3 layers.
  - Training: 5.8M vectors from hard/001 + medium/valid/000. Evaluation: 3.2M from hard/002.
- **SAE.** Matryoshka TopK with AuxK; about 4 minutes on an M4 Pro.

| SAE | Variance unexplained | Win rate with state replaced by the SAE's reconstruction (baseline 56.3%, mean-ablation 0%) |
|---|---:|---:|
| 2048 features, k=16 | 13% | 35.3% |
| 2048 features, k=32 | 7% | 43.6% |

- **A "lost" feature.** Feature 6 in the k16 SAE; an independently trained k32 SAE finds the same thing as feature 25 (cosine 0.64).
  - It is written mostly into L2's memory (c 55%, h 26%) and broadcast over floor cells across the board.
  - Mean activation per move: 0.05 in won games, 0.64 in games that loop in a solvable state, 3.8 after the point of no return.
  - Spearman correlation with the value head is −0.86. Within failed games it separates post-PNR states with AUC 0.85, the same as the value head.
  - It jumps more than any other feature across the fatal push (effect size 0.63).
- **It is causal for the wandering.**

  | Edit | Won | Deadlock | Timeout | Revisits |
  |---|---:|---:|---:|---:|
  | None | 56.3% | 15.7% | 28.0% | 47% |
  | Inject feature 6, α=1 | 28.8% | | | 73% |
  | Inject feature 6, α=2 | 12.2% | | | 83% |
  | Inject feature 6, α=4 | 4.4% | | | 86% |
  | Random direction with the same norm, α=1 / 2 / 4 | 52.9% / 48.5% / 37.8% | | | |
  | Suppress feature 6 | 55.0% | **1.7%** | 43.3% | |

  - Injecting it makes the agent wander, far more than the random-direction control.
  - Suppressing it leaves the win rate about the same, but the late "desperation pushes" into simple deadlocks disappear and those games time out instead.
  - Reading: the network knows it's lost and switches modes, but it has no useful action for that mode.

## Next experiments (ranked)

### 1. Where does the commitment happen? (cheap diagnostic, do first)
- Take boards where the canonical orientation fails and another orientation wins.
  - Find the step where the two trajectories split.
  - Force the winning first k moves.
  - Note when the canonical run starts solving.
- In parallel, probe L2 for the planned box paths over ticks to see when the decoded plan stops changing.
- What it tells you:
  - If it's the first move or two (k ≤ 2), the fix is *selecting before acting*.
  - If it's deep, the fix is *recovery*.

### 2. Make the network choose among its own plans (verifier head)
- The value head can't select an orientation (49.2%), but the D4 rollouts already provide perfect labels: which orientations win.
- Train a small head to predict, from L2's memory after the initial ticks, "this orientation will solve".
- Ceiling: 87–92% for about 8× the *thinking* compute, with no environment rollouts. Everything stays inside the network, which fits the end-to-end goal.

### 3. Learned in-context search: restart with memory (the most interesting one)
- Add a `restart` action (or reset automatically on deadlock or a detected cycle). The board resets; the ConvLSTM memory carries over.
- Reward solving within K attempts, with a small cost per attempt.
- Test:
  - Does attempt 2 beat a fresh attempt?
  - Does it beat a fresh attempt in a different orientation?
  - Does memory avoid the plan that just failed? Check with the L2 transplant tools.
- This turns 8 independent tries into a search the network learns itself, which matches the "aggressively loop, limit params, see what behavior comes out" goal.
- Cheap version first, with no training: external backtracking. On deadlock or cycle, rewind and continue with an orientation not yet tried (or a perturbed L2 state).

### 4. Distillation that doesn't collapse
- Pivot A failed because it was pure cloning.
- Retry with PPO plus a *small* cloning term on a buffer of D4 wins.
- Track single-pass and D4 numbers together: making the model fully symmetric removes the diversity the union depends on.

### 5. Minimum capacity
- Is the 23k failure a capacity problem or an optimization problem? Compare:
  - 23k trained from scratch on unfiltered first.
  - The 127k tied model.
  - An untied, narrow model of about 90k params where L2 keeps its own dynamics.
- Train with random tick counts so that extra thinking keeps helping.

### 6. Harder evals
- Multi-box `distant`.
- All 3,076 unused hard boards.
- Microban / XSokoban-style sets and procedurally generated larger levels.

## Housekeeping
- Almost all of `sokoban/` is **untracked in git**. Commit it.
- The drc-23k-kd-1, plr-1/2 and d4-a3 checkpoints were lost when the Vast instance was destroyed. Copy checkpoints off the instance before tearing it down.
- Save `eval_drc.py` and `interp_drc.py` outputs to `runs/` as JSON. Several results exist only in chat logs.
