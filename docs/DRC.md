# Live-board Sokoban PPO

Run from the Sokoban root with NumPy, a CUDA PyTorch build for the RTX 5090,
and Boxoban installed under `data/boxoban-levels`. Use a fresh run name.

```bash
cd ~/sokoban
make
python -m zero.train_drc --run drc-unfiltered --device cuda --bf16 --dataset boxoban \
  --envs 256 --unroll 20 --epochs 2 --minibatches 4 --iters 20000 --eval-every 100
```

From the local checkout, `./watch.sh drc-unfiltered` reads the remote run over the
`vast5090` SSH alias. On the training machine use `./watch.sh drc-unfiltered local --once`.
Run `make serve` on the machine with the logs to replay greedy validation
episodes at http://127.0.0.1:8000.

```bash
# Resume at the latest evaluation. --iters is the total update target.
python -m zero.train_drc --run drc-unfiltered --device cuda --resume --iters 20000

# Read-only evaluation at training depth, then a sweep with equal ticks on every move.
python -m zero.train_drc --run drc-unfiltered --device cuda --eval-only best
python -m zero.train_drc --run drc-unfiltered --device cuda --eval-only best --eval-ticks 3,8,16,32
python -m zero.train_drc --run drc-unfiltered --device cuda --eval-only model --init-ticks 16 --ticks 3
```

* **Network.** 352,837 parameters. A 3×3 convolution and SiLU encode the four
  live board bits every move. Three width-32 ConvLSTMs sweep eight times
  initially and three times thereafter. Every layer gets the board, the
  preceding layer (top feeds bottom), and its own state with projected spatial
  max and mean added. Forget bias starts at +1. After thinking, player-cell,
  max and mean features feed LayerNorm, a 128-unit MLP, four move logits and
  a scalar critic. Memory persists across moves and resets independently.
* **Data.** Training samples all unfiltered train files with a new random D4
  symmetry per episode. Use `--train-files 1` for a smoke test or
  `--dataset medium` for medium alone. With `--dataset curriculum`, install
  `data/generated/boxes{1,2,3}.txt`. Each reserves the first 256 boards.
  Greedy validation at or above `--promote 0.6` advances one stage through
  one, two and three boxes, unfiltered and medium. Boxoban evaluation uses
  the current split's valid/000.txt (120 moves) and hard/000.txt (200 moves,
  via `--hard-max-steps`), 128 boards each.
* **Reward.** Each move costs 0.01, each net new box on a goal earns 1,
  and solving earns 10 more. Deadlocks end play by default, with an optional
  positive `--deadlock-penalty` subtracted once. With `--no-end-on-deadlock`
  play continues to the limit. Timeouts at 120 moves bootstrap the final
  board and stop GAE. Solves and terminal deadlocks bootstrap zero.
* **PPO.** Gamma 0.99, lambda 0.95, normalized advantages, clip 0.2,
  value MSE weight 0.5, entropy weight 0.01, gradient norm limit 0.5 and
  AdamW at 0.0003. Minibatches split environments and replay full 20-move
  chunks with resets. CUDA uses channels-last weights, fused AdamW and bf16
  autocast with float32 probabilities, values and losses. Optional `--compile`
  compiles the recurrent cells. Reported moves/s includes rollout and update.
* **Training evaluation.** Only the paired-room diagnostic calls the solver. Distant
  counts pairs where both greedy first moves are optimal, divided by 56.
  TV averages half the L1 distance between paired move distributions.
  Neither affects learning or promotion. Each evaluation writes metrics,
  four viewer episodes at most, and `model.pt` with optimizer, RNG and live
  episodes. `best.pt` tracks the highest greedy validation rate per stage.
  Resume restores saved settings and trims metrics after the checkpoint.
  Keep training files and their order unchanged.

Run `python -m tests.check_drc` for CPU checks including resume and the viewer log.

## Compression and self-distillation

Each tied layer has its own hidden and cell state. All layers reuse one
cell's weights. The separable cell uses a depthwise 3×3 convolution followed
by pointwise gate mixing. These counts include both policy and value heads.

| Run | Width | State slots | Cell | Head | Parameters |
| --- | ---: | ---: | --- | ---: | ---: |
| Original | 32 | 3 | independent | 128 | 352,837 |
| tied | 32 | 3 | shared | 128 | 127,237 |
| sep | 32 | 3 | shared separable | 64 | 23,269 |
| tiny | 24 | 1 | separable | 48 | 13,613 |

On the 5090, run the three PPO experiments and their distilled counterparts
sequentially with Bash. Each command uses a fresh run name.

```bash
train_pair() {
  local name="$1"
  shift
  local opts=(--device cuda --bf16 --dataset medium --envs 256 --iters 20000)
  python -m zero.train_drc --run "$name" "${opts[@]}" "$@"
  python -m zero.train_drc --run "$name-kd" "${opts[@]}" "$@" \
    --teacher weights/drc/medium/model.pt
}
train_pair tied --tied
train_pair sep --tied --separable --head-dim 64
train_pair tiny --width 24 --layers 1 --separable --head-dim 48
```

The frozen teacher sees the student's augmented observations and resets.
Its recurrent state persists across unrolls and checkpoints. Keep its file
available for resume. The teacher cross-entropy weight starts at 0.5 and
falls linearly to zero. Use `--distill-coef` or `--no-distill-decay` to
change this. Training uses no solver targets.

## Benchmarks and planning fields

```bash
ck=weights/drc/medium/model.pt
python scripts/eval_drc.py "$ck" --device cuda --ticks 2,4,8,12,16,32 \
  --splits valid,hard --n 256 --hard-max-steps 200 --json sweep.json
python scripts/eval_drc.py "$ck" --device cuda --pairs 8:4,16:8,32:16 \
  --large-boards --large-sizes 12,14 --large-n 64 --large-boxes 3
python scripts/eval_drc.py "$ck" --device cuda --init-ticks 16 --ticks 4 \
  --export-waves runs/med-waves/episodes.jsonl --wave-levels 4 --wave-split hard --trace
make serve
```

`valid` selects the checkpoint dataset's validation set (unfiltered for
curriculum). Large boards use deterministic reverse play with seed 41 by
default. The C++ solver runs once per winning level per split across the
sweep. `opt/wins` reports solver coverage. Exact matches, mean excess moves
and mean move ratio use only wins with a known optimum. A dash means no
observations. JSON stores rates as fractions.

Wave export creates a new file and skips benchmarks unless splits or large
boards are requested. The viewer shows the top hidden layer's norm and its
three highest-energy channels per episode. The optional `initial_h_norm`
array records one map per thinking tick before the first move, separate
from the viewer's one-frame-per-action overlays.
