# Direct weight edits for the Sokoban DRC

Run from the Sokoban directory with the simulator built (`make`). The saved
experiment is `weights/drc/edits/extrap.pt`. It works with `zero.drc.load_drc`
and the standard evaluation scripts. It contains model weights, the source
configuration, iteration, and edit provenance. Use the original training
checkpoint if you need to resume PPO.

## Try the edit

```bash
base=weights/drc/medium/model.pt
lab=runs/weight-lab
py=../.venv/bin/python

# Recreate the edit under a new name. Existing files are never replaced.
"$py" scripts/edit_drc.py edit "$base" "$lab/my-edit.pt" \
    --donor weights/drc/unfiltered/model.pt --mix=-0.12

# One greedy attempt per board
"$py" scripts/edit_drc.py eval "$base" "$lab/my-edit.pt" --device mps \
    --levels data/boxoban-levels/hard/002.txt --n 1000

# Eight independent action samples per board, with paired randomness across models
"$py" scripts/edit_drc.py eval "$base" "$lab/my-edit.pt" --device mps \
    --levels data/boxoban-levels/hard/001.txt --n 512 --seed 41 \
    --temperature 1 --attempts 8 --jsonl "$lab/my-results.jsonl"

# Eight greedy orientations encoded directly in weights, one attempt each
"$py" scripts/edit_drc.py eval "$base" "$lab/my-edit.pt" --device mps \
    --levels data/boxoban-levels/hard/001.txt --n 512 --d4
```

The model started Medium training from the unfiltered checkpoint at iteration
2450. Subtracting those starting weights from the Medium checkpoint at
iteration 4300 gives the direction in which training moved the parameters.
The edit takes another 12% step in that direction, with no gradient updates.

```text
W_edit = W_medium + 0.12 * (W_medium - W_unfiltered)
```

All 352,837 parameters changed. The size of the change was 4.33% of the
original weight vector's L2 norm. This arithmetic assumes corresponding
parameters have the same roles, as they do for snapshots on one training
trajectory. Independently initialized runs need not have that property.

## Other experiments

- `--wall 0.9` scales the encoder's wall input filters. Each board plane has
  its own control. `--forget` shifts the bias before the forget sigmoid.
  `--write` scales the ConvLSTM candidate kernels.
- `--gain 0.5` halves the final policy weights and bias. This doubles effective
  sampling temperature and preserves greedy decisions. It controls randomness.
- `--sym 1` encodes the policy of a 90-degree counterclockwise board rotation.
  The edit inverse-transforms every spatial convolution and reorders policy
  rows. Because pooling is invariant and the hidden state transforms with
  the board, the model can play in original coordinates. Use `--d4` in eval
  to apply all eight variants in turn without saving seven more checkpoints.
- `--temperature 1 --opening 16` samples only the first 16 actions and then
  plays greedily. The default opening covers all 200 moves. Sampling uses
  independent Gumbel noise for each board, move, attempt and action.
- `--attempts` is per orientation. Use one attempt with `--d4` for a budget
  of eight. Multiple greedy attempts in the same orientation repeat the same
  plan. All runs start with zero memory, use the checkpoint's tick counts
  (8 then 4 here), and stop on solve, detected deadlock, or 200 actions.

The JSON field `solved` counts boards with at least one win. Divide by `n` for
pass@k. `mean_solve` is the fraction of all attempts that won. `first_pushes`
counts distinct initial pushes per board, averaged across boards. In each
per-board row of `pushes`, -1 means no push and other entries encode
`4 * box_cell_before_push + direction` in original coordinates. Use
`--jsonl` to append board-level outcomes, lengths and pushes.

Run `python -m tests.check_edit_drc` to check weight arithmetic,
symmetry across recurrent moves, sampling equivalence and safe export.

## Local MPS experiment

The first 256 boards of Hard file 000 were used to explore coefficients and
other changes. The original solved 142 greedily and 222 using all eight
orientations. On that development set, the 12% extrapolation solved 146 and
a 10% reduction in the encoder's wall weights solved 148. Both were carried
forward, along with their combination.

On the first 512 boards of Hard file 001, the original solved 292 greedily.
Wall scaling solved 295, extrapolation solved 311 and the combination solved
306. We selected extrapolation alone for a separate check on all 1,000
boards of file 002. The three board sets have no identical starting states
even after accounting for rotations and reflections.

On file 002, extrapolation improved greedy solves from **563 to 590**.
There were 76 new wins and 49 regressions. Detected deadlocks rose from
157 to 166. In 65 of the 76 new wins, both policies made the same first
push. Recording the first push alone cannot identify the cause of the gains.

The viewer's `weight-lab` run contains 18 selected pairs replayed on CPU
and verified in the simulator. Member 0 is the original and member 1 is
the edit. Board 211 diverges at move 4 and the edit wins in 86 moves.
Board 1 starts with 60 identical moves before diverging and the edit wins
in 93. Board 25 shows a regression, with the original winning in 38 moves
and the edit timing out. These examples were selected to illustrate changes.

| Evaluation | Original | Extrapolated |
| --- | ---: | ---: |
| Greedy, file 002 | 563/1000 | 590/1000 |
| Sampled attempts won, files 001 and 002 | 4996/8192 | 5155/8192 |
| Eight samples, same orientation, file 001 | 357/512 | 374/512 |
| Eight samples, same orientation, file 002 | 356/512 | 371/512 |
| Eight orientations, greedy, file 001 | 456/512 | 463/512 |
| Eight orientations, sampled, file 001 | 463/512 | 472/512 |

Each eight-attempt row counts boards solved at least once. Sampling used
temperature 1 on the first 512 boards of each file, seed 41 for file 001 and
73 for file 002. On these 1,024 boards, the eight-sample edit gained 66 wins
and lost 34, a net improvement of 3.13 percentage points (approximate paired
95% interval of +1.22 to +5.03 points, treating each board as one observation).

The sampled eight-orientation difference was smaller and less certain.
The edit gained 16 and lost 7 on file 001 (approximately -0.07 to +3.59
points for the paired 95% interval). The combination `--mix=-0.12 --donor
weights/drc/unfiltered/model.pt --wall 0.9` in `combo.pt` also reached 472/512 **greedily**
across orientations, gaining 21 and losing 5 against the original greedy
orientations. Both orientation comparisons are exploratory on file 001.

A temperature control, `half.pt`, reached 374/512 with eight ordinary samples
on file 001, but reduced the mean success per attempt from 61.7% to 59.4%.
Extrapolation alone reached the same coverage while improving the mean to
63.6%. The combined edit with half gain reached 377/512 and averaged 61.1%.

Per-board records under `runs/weight-lab` are in `held.jsonl` and
`sampling.jsonl` for file 001, and `confirm.jsonl` and `replicate.jsonl`
for file 002. The development sweeps are in `development/`.

## Layer-specific extrapolation

`scripts/layer_drc.py` applies the same training direction with an independent
coefficient for each group. A **positive** coefficient moves farther along
training, so `{"all": 0.12}` equals the older editor's `--mix=-0.12`.
Unspecified coefficients default to zero. Each recipe starts from the same
original tensors.

- `all` sets the default for every parameter, including the critic.
- `encoder`, `cell0`, `cell1`, `cell2`, `head`, `policy` and `value` override
  whole layers. Cells are numbered bottom to top. The head includes the
  LayerNorm and shared MLP. The policy is the final action projection.
- `input`, `forget`, `output`, `candidate` and `inject` override cell settings
  across all recurrent layers. `cell1.forget` and similar names have highest
  priority. Each gate edit includes both weights and biases.

Run from the Sokoban directory. The checkpoint keeps its original 8:4
schedule. The evaluation flag `--ticks 16 3` changes that for one run.

```bash
py=../.venv/bin/python
lab=runs/weight-lab/layers
hard=data/boxoban-levels/hard
"$py" scripts/layer_drc.py --recipe '{"all":0.12,"encoder":0}' --output "$lab/my-layer-edit.pt"
"$py" scripts/layer_drc.py --recipe '{"cell0":0.12,"cell1.forget":0.2,"head":0.32}' --device mps
"$py" scripts/layer_drc.py --device mps --sweep "$lab/comparison.json" \
    --levels "$hard/001.txt" "$hard/003.txt" --offset 512 --n 820 --ticks 8 4
"$py" -m tests.check_layer_drc
```

A sweep file maps labels to recipes, for example
`{"original":{},"uniform":{"all":0.12},"keep_encoder":{"all":0.12,"encoder":0}}`.
The evaluator uses greedy argmax throughout, one attempt in the original
orientation, a 200-move limit and termination on detected deadlocks.
`--offset` indexes the concatenation of the level files in argument order.

### Results on 820 reserved Hard boards

All sets below were disjoint up to rotations and reflections. The screen used
51 configurations, including controls, on the first 384 boards of file 002.
We ran eight finalists on the remaining 616 and ranked them by total wins
across all 1,000. Keeping the encoder unchanged and extrapolating the rest
by 12% won 592, compared with 590 for the uniform edit. This is a small
selection-set difference.

On the first 512 boards of file 001, testing nine schedules for that edit
gave 330/512 at 16:3 and 329/512 at 32:2. On the last 744 boards of file
000, the best of 14 configurations at 16:3 was an 18% edit with the original
encoder, at 422/744. The following results use only the last 488 boards of
file 001 and all 332 boards of file 003.

| Initial and later ticks | Original | Uniform 12% | Keep encoder, 12% |
| --- | ---: | ---: | ---: |
| 8:4 | 454 (55.4%) | 475 (57.9%) | 477 (58.2%) |
| 16:3 | 472 (57.6%) | 486 (59.3%) | 486 (59.3%) |
| 32:2 | 474 (57.8%) | 486 (59.3%) | 488 (59.5%) |

The additional 18% candidate won 482/820 at 16:3. No setting reached 65%.
At 8:4, the 12% layer edit gained 10 wins and lost 8 against the uniform
edit. The data do not establish a reliable advantage over uniform editing.
The checkpoint is `weights/drc/edits/keep-encoder.pt` and the per-board
results are in `test.jsonl` in the same directory.

### What happens at the first different move?

The offline report at `runs/weight-lab/layers/decisions.html` compares the
original with the 12% edit that retains the encoder. Both use 8:4. Select a
tick to probe the action head after an intermediate sweep. Only the last
sweep selects an action. The optional overlays show hidden-state norms,
which measure activity and do not attribute decisions to individual squares.

On the 820 boards the edit reduced timeouts from 248 to 203 but increased
detected deadlocks from 118 to 140. The fraction of moves revisiting an
identical board fell from 48.0% to 44.0%. The models had identical action
sequences on 180 boards, differed immediately on 34, and first diverged
after a shared prefix on 606. On those 606 boards, we kept the original
weights and board fixed and replaced incoming hidden and cell states just
before the first disagreement. The original picked the edited action in
90 cases with only the bottom layer replaced, 124 with the middle, 246
with the top and 363 with all layers. These effects overlap.

| One-time intervention on original | Wins / 606 | Gained | Lost |
| --- | ---: | ---: | ---: |
| Unchanged control | 282 | 0 | 0 |
| Swap all incoming memory | 292 | 25 | 15 |
| Force only the edited move | 297 | 26 | 11 |

All 606 control outcomes matched the initial run. The interventions are
diagnostics that depend on a second policy. They are excluded from greedy
benchmark scores. When both interventions produced the same immediate
move, they still had different final outcomes on 10 of 363 boards. Board
530 is one of four where the memory swap succeeded and forcing that move
alone failed. Board 616 shows a regression. These selected examples show
that memory can affect later decisions. They do not identify a particular
plan representation or prove a general benefit from swapping states.

To regenerate the scan and report, choose new output paths. The scan runs
on MPS and the inspector replays individual ticks on CPU, checking the
first disagreement, its probabilities, episode lengths and outcomes.

```bash
"$py" scripts/trace_drc.py weights/drc/medium/model.pt "$lab/keep-encoder.pt" \
    --device mps --levels "$hard/001.txt" "$hard/003.txt" --offset 512 --n 820 \
    --forks --output "$lab/my-forks.json"
"$py" scripts/inspect_moves.py "$lab/my-forks.json" --boards 530 691 579 616 614 \
    --output "$lab/my-decisions.html"
```
