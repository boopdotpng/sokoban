# D4-DRC Mechanistic Interpretability, SAE Analysis, and Bottlenecks

2026-12-14. Model: `weights/d4drc/two-stage/model.pt` (`groups=6`, `width=48`, `layers=3`, `97,741` params, iter `9,000`), compared directly against `weights/drc/medium/model.pt` (`352,837` params, `INTERP.md`) and `weights/loop/medium-8tick/model.pt` (`77,097` params, `INTERP_LOOP.md`).
Evaluation: `data/boxoban-levels/hard/002.txt` (`n=1000` unless noted), greedy, 200-step cap.
Scripts: `scripts/d4drc_interp/`. Raw JSON results: `results/interp/d4drc/`.

---

## 1. Headline Comparison vs Previous Models

| Model | Params | Unf valid (`256`) | Med valid (`1000`) | Hard/002 (`8:4`) | Hard/002 (`32:2` / best) | Hard/002 D4-8x union |
|---|---:|---:|---:|---:|---:|---:|
| `loop-medium-8tick` | 77,097 | 96.5% | 65.2% *(256)* | 29.3% *(256)* | 39.1% *(16:8, 256)* | 75.4% *(256)* |
| `drc-medium` | 352,837 | 98.8% | 83.2% *(256)* | 56.3% | 58.0% *(32:2)* | 87.9% *(256)* |
| **`d4drc-two-stage`** | **97,741** | **98.8%** *(99.2% @ 32:2)* | **85.5%** *(**89.9%** @ 32:2)* | **65.0%** | **70.2%** *(64:2)* | **66.0%** *(0% gap)* |

### Board-level overlap (`hard/002`)
- **`d4drc` vs `drc` (`n=1000`, `32:2`):** `d4drc` 697 vs `drc` 580 → `both=470`, `d4drc_only=227`, `drc_only=110`, `neither=193` (union **80.7%**).
- **`d4drc` `32:2` vs `drc` D4-8x union (`n=256`):** `d4drc` 180 vs `drc_union` 225 → `both=171`, `d4drc_only=9`, `drc_union_only=54`, `neither=22` (union **91.4%**).
- **Tick-schedule diversity (`n=1000`):** `d4drc 8:4` (650) vs `32:2` (697) has `48` vs `95` unique solves (union **74.5%**; union of `8:4, 32:2, 64:2` = **75.7%**).
- **Stochastic sampling (`n=256`):** Single-pass `T=1.0` **beats greedy** by **+3.4pt** at `8:4` (`69.4%` vs `66.0%`) and **+1.6pt** at `32:2` (`71.9%` vs `70.3%`); `pass@16` reaches **80.9%** (`32:2`, `T=1.0`).

---

## 2. Exact-Solver Failure Anatomy (`hard/002`, `n=1000`)

| Model | Ticks | Won | Irreversible (env dead / post-PNR timeout) | Solvable loops | Post-PNR value AUC | Post-PNR probe AUC | `t=0` value AUC (win vs loop) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `drc-medium` | `8:4` | 563 | 288 (`157` / `131`) | 149 | 0.85 | 0.89 | ~0.54 |
| **`d4drc-two-stage`** | **`8:4`** | **649** | **194 (`33` / `161`)** | **157** | **0.944** | **0.966** *(D4-inv)* | **0.665** |
| `drc-medium` | `32:2` | 580 | 335 | 85 | — | — | — |
| **`d4drc-two-stage`** | **`32:2`** | **697** | **223 (`84` / `139`)** | **80** | **0.927** | **0.913** *(D4-inv)* | **0.754** |

- **Irreversible mistakes cut by 33%** (`288 → 194` at `8:4`, `335 → 223` at `32:2`), and **simple env deadlocks cut 5×** (`157 → 33` at `8:4`).
- **Fatal pushes happen early and confidently:** median step `8` (72% on pushes `1–5`), median confidence `0.9986` (`p10 = 0.65` vs `0.999` on won pushes). Value drops `-0.62` immediately across the fatal push; the model then survives a median of `188` moves wandering (`81%` revisits) rather than walking into an env deadlock.
- **Solvable loops (`157` at `8:4`, `80` at `32:2`):** Start revisiting at median step `17` with median `54` optimal moves left; `45/157` at `8:4` are literal 2-step `U-D`/`L-R` oscillations. Sharp accuracy cliff past optimal length 60 (`46–60` moves: **73.9%** win, `10.2%` loop → `61–80` moves: **53.5%** win, **`23.9%` loop**).
- **Loops are genuine planning failures, not accidental tie-breaks:** Forcing the model out of repeated states with a zero-search per-state action tabu (`phase5_diagnostics.py`) gains only `+1.7pt` at `8:4` (`64.9% → 66.6%`) and `-0.3pt` at `32:2` (`69.7% → 69.4%`), while **exploding deadlocks from `3.3% → 30.8%`**. Exact D4-symmetric boards in `hard/002`: **0 / 1000**.

---

## 3. Weight, Gate, D4-Irrep, and Circuit Anatomy (`phase3_weights_and_live.json`)

### 3.1 Width (`groups=6`) is saturated
- **Effective rank** (won floor cells):
  - `all_h` (144d): **`57.2 / 144` (39.7%)**, **`128 / 144`** dims for 99% variance.
  - `L0_h` (48d): **`33.4 / 48` (69.6%)**, **`46 / 48`** dims for 99% variance.
  - `L1_h` (48d): **`26.0 / 48` (54.1%)**, **`43 / 48`** dims for 99% variance.
  - `L2_h` (48d): **`22.7 / 48` (47.2%)**, **`45 / 48`** dims for 99% variance.
  - Full `all_hc` (288d): **`47.5 / 288`** (`169` dims for 99%), nearly **2×** `drc-medium` (`27.6 / 192`, `98` dims for 99%).
- **18 / 18 groups are indispensable:** Zeroing *any single* `(layer, group)` channel crashes `hard/002` (`n=256`, `8:4`, baseline `66.0%`) by **-28.9pt to -66.0pt** (`L1_g2` → `0.0%`, `L2_g0` → `0.0%`, `L2_g4` → `1.6%`, `L1_g5` → `4.7%`, `L0_g5` → `7.4%`; smallest drop is `L2_g2` at `-28.9pt`).

### 3.2 Complete circuit wiring & D4-irrep specialization
- **Policy readout is 100% local to the player cell:** `zero_readout_player` → **0.0%** (`-66.0pt`), whereas `zero_readout_max_pool` (`+0.0pt`) and `zero_readout_mean_pool` (`+0.4pt`) have zero policy effect (they feed only the value head; `cos(w_policy, w_value) = -0.011`).
- **Global communication & top-down recurrence:** `zero_feedback_L2_to_L0` → **0.0%**; `zero_inject_L0` → **9.8%** (`-56.2pt`, deadlocks `2.7% → 44.1%`); `zero_inject_L2` → **45.3%** (`-20.7pt`); `zero_inject_L1` → **59.0%** (`-7.0pt`).
- **Exact group-level monosemanticity:**
  - **L0 (Perception + global broadcast + agent approach):** `L0_g3` (`52% A1` scalar, strongest player encoder norm `0.64`); `L0c[g1]` encodes all 4 future agent-entry directions (`AUC 0.809–0.817` across `U/D/L/R` orientations `o5/o7/o2/o6`); `L0_g5` (`39% E_dir`, `push_dir=0.941`).
  - **L1 (Box-push planner — peak `push=0.977, dir=0.991`):** Single group **`L1c[g0]`** encodes all 4 future box-push directions with **0.883–0.897 raw single-channel AUC** (`o7=U, o1=D, o6=L, o2=R`); `L1_g1` (`43% E_dir`, `push=0.923`) and `L1_g2` (`45% E_dir`, `o=0.237`, `-66.0pt`) route directional plans.
  - **L2 (Execution, navigation, and global value/solvability):** `L2_g0` (`1.87` player readout norm — 2× every other group, `-66.0pt`) is the action head; `L2_g5` (`50% E_dir`, `push=0.926`) and `L2_g1` (`visit=0.843`) carry plans to readout; **`L2_g2`** (`52% A1` scalar, longest memory `f=0.527`, `|c|=0.80`, strongest `mean_pool` readout `0.964`, smallest policy ablation `-28.9pt`) is the global value/solvability accumulator.
- **Cross-move memory reset:** Unlike `drc-medium` and `loop64` (both `0%`), `d4drc-two-stage` still needs memory at `8:8` (`1.6%`) but solves **`25.0%`** reactively at `16:16` (`0.4%` dead).

### 3.3 The `f ≈ 0.32/tick` memory half-life & per-move tick collapse
- Despite `f_bias ≈ +0.95`, live forget gates sit at **`f = 0.312` (L0), `0.332` (L1), `0.329` (L2)** (dropping to **`0.265` in L1 during timeouts**), with `0.0%` cell saturation (`|c| ≈ 0.28–0.41`).
- That gives a **0.6-tick cell half-life** (`0.32^4 = 1.0%`, `0.32^8 = 0.01%`). Consequently, extra *per-move* ticks overwrite the committed plan and trigger oscillation: `64:2` = **70.2%** (`21.5%` timeout) → `8:4` = **65.0%** (`31.7%` timeout) → `16:8` = **56.4%** (`42.2%` timeout).
- **Causal verification (zero-shot forget-gate bias edit, `n=500`):**
  - Adding `+0.25` to `f_bias` jumps `8:4` from `65.8% → 68.4%` (**+2.6pt**, timeouts `31.6% → 23.6%`) and `16:8` from `56.2% → 59.4%` (**+3.2pt**).
  - Subtracting `-0.50` collapses `8:4` to `27.2%` (**72.2% timeouts**).
  - Using `tabu_action_on_state` rescues **+7.7pt** at `16:8` (`56.3% → 64.0%`), confirming that `16:8`'s extra failures are forgetting-induced loops.
- **Unconverged initial thinking at `init_ticks=8`:** At `t=8`, won boards have a `2.4%` policy flip rate while timeout boards are still flipping at **`11.3%`** (`4.7×` higher) and still changing at `t=16` (`5.0%`); move-0 future-push probe climbs `0.909 (t=1) → 0.960 (t=4) → 0.975 (t=16)`.

---

## 4. Matryoshka TopK SAE & Causal Steering

Trained on 5.68M floor-cell vectors (`288` dims = 3 layers × `(h, c)` × 48; `hard/001` + `medium/valid/000`), evaluated on 3.26M vectors (`hard/002`), 8 epochs.

| SAE | FVU (full) | FVU `L2c` | Alive | Splice win rate (base `65.8%`, mean `0%`) |
|---|---:|---:|---:|---:|
| `m=2048, k=16` | 0.178 | 0.128 | 99.4% | 41.0% *(62.3% retention)* |
| **`m=2048, k=32`** | **0.118** | **0.091** | **98.9%** | **55.6%** *(84.5% retention)* |
| `m=4096, k=32` | 0.117 | 0.090 | 96.5% | 54.6% *(83.0% retention)* |

- Higher FVU than `drc-medium` at `k=16` (`0.178` vs `0.130`, `L2c` `0.128` vs `0.042`) confirms denser multi-feature packing per cell; `k=32` recovers **84.5%** of baseline win rate (higher retention than `drc-medium`'s `77.4%`).
- **Two clean opposite D4-invariant global features in L2:**
  - **"Lost / no-plan" (`k16 f10`, `73%` L2, `72% A1`):** within-failure PNR AUC **`0.921`**, loop-vs-won AUC **`0.920`**, Spearman with value **`-0.955`**, fatal-push jump **`+0.85`** (`won=1.10`, `loop=5.41`, `post-PNR=10.51`). Reproduced in `k32 f26` (`loop AUC 0.928`, `Spearman -0.940`) and `m4096 f26` (`loop AUC 0.929`, `Spearman -0.941`).
  - **"Active winning plan" (`k16 f30`, `75%` L2, `98% A1`):** `won=4.59`, `loop=0.37`, `post-PNR=0.02`, inverted loop AUC **`0.916`**, fatal-push jump **`-0.56`**.
  - **Solvable loops fire the exact same "lost / no-plan" state as post-PNR unsolvable boards.**
- **Causal steering contrast vs `drc-medium`:** Unlike `drc-medium` (where injecting `f6` at `α=4` crashed wins to `4.4%` vs `37.8%` random), injecting `f10` or `f30` in `d4drc-two-stage` is **less destructive than a random direction of the same norm** (`α=15`: `f10` `27.4%`, `f30` `37.6%` vs random `1.6%` / `0.0%`). Because `f10/f30` sit in the D4-invariant `A1` subspace, exact D4 equivariance prevents them from directly biasing directional policy logits—they cleanly feed the value head instead of leaking into asymmetric desperation pushes.

---

## 5. Bottlenecks & Next Direction (Does Scaling Fix It?)

**Verdict: Yes — scaling width (`groups`) + longer thinking/training directly targets the primary bottleneck, paired with 3 small architectural/training fixes.**

1. **Width / representational capacity (`groups=6` → `groups=12` or `groups=16`) — #1 bottleneck:**
   - Every single layer is near full rank (`L0_h` 69.6% erank, 46/48 dims for 99% var), 18/18 groups are indispensable (`-29pt` to `-66pt` each), and the model literally lacks capacity to hold multi-box contingency plans past ~60 optimal moves (`73.9% → 53.5%` cliff).
   - Because D4-DRC has 8× parameter sharing, `groups=12` (`width=96`, 3 layers) is still only **~375k params** (same size as old `drc-medium`, with **3×** the effective D4-equivariant width of `g6`!).
2. **Depth / propagation horizon + `init_ticks` (`layers=3 → 4` or `5`, train with `init_ticks=16..32, ticks=2..3`):**
   - Timeout boards haven't converged at `t=8` (`11.3%` flip rate vs `2.4%` won), and `32:2` / `64:2` already beat `8:4` by **+5.2pt** (`70.2%` vs `65.0%`) at *half* the per-move compute!
   - Training with `--tick-schedule 8:2,16:2,32:2` (or `8:2,16:3,32:2`) aligns training with the optimal asymmetric inference regime (`deep init thinking, lean per-move update`) instead of wasting ticks on `ticks=4` where `f ≈ 0.32` decays the plan.
3. **Training-data & RL bottleneck (trained only on `medium`, zero `hard_replay`, entropy collapsed to `0.072`):**
   - `d4drc-two-stage` plateaued at `88%` on `medium` train around iter 8,300–9,000 with `entropy=0.072`, `revisit_penalty=0.0`, `hard_replay=0.0`, and `max_steps=120`.
   - Adding **online hard-board replay** (`--hard-replay 0.25–0.5` — replaying failed `medium` boards, keeping `hard/` strictly held out), **higher `max_steps=160`**, **slightly higher entropy (`0.015`)**, and a **small revisit penalty (`-0.02`)** directly targets both the >60-move cliff and the ~15% solvable-loop / early-fatal-push plateau.
4. **Memory persistence (`f ≈ 0.32/tick`):**
   - Initializing `f_bias = +1.5` or `+2.0` (instead of `+1.0`) or testing a **per-group LayerNorm / residual skip on `c`** gives the recurrent cell longer cross-move memory without needing `ticks=2` to preserve plans.
