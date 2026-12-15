# sokoban

[Current PPO experiment, architecture and training commands](BLIND_PPO.md)

Can a tiny looped network learn to solve Sokoban with no solutions shown to it?

It gets the starting board once, then plays blind. First it learns the rules
by feel (pretraining on random play), then it learns to solve by RL against
the simulator. The solver is only a yardstick. Alongside: a fast C++ sim, an
optimal solver, and a browser viewer to play levels and watch agents.

```
make                    # build the C++ sim and solver
make serve              # viewer at http://127.0.0.1:8000
```

Data (gitignored): `make data` (see `scripts/get_data.sh`).

## Data separation

Only `data/pretrain/{train,valid}.txt` feeds rules training and its curriculum.
The 65,000 training rooms and 1,000 validation rooms have distinct wall layouts.
They use 33–52 connected floor tiles and random placements of 1–4 boxes, goals
and a player. They need not be solvable for learning move outcomes.
The RL generator uses 32 floor tiles. No sequence of moves can change walls.

The physics dataset SHA-256 is recorded in metrics and checkpoints. The trainers
reject initial weights with a missing or different dataset ID. Older grid-1,
grid-300 and grpo-1 runs used overlapping data and remain historical baselines.

## Blind pretraining

The network sees the starting board once. For each move it predicts the result
of trying each direction (blocked, walk, push, push onto a goal, push off a goal).
The simulator supplies targets during training. The model receives only its own
actions after the starting board. The action policy is added during RL.

The simulator packs a tile into a byte (wall 1, goal 2, box 4, player 8).
`Grid.encode` unpacks the starting board into four binary channels in that
order. A box on a goal is 6, or [0, 1, 1, 0]. For a batch of B boards the
1×1 encoder maps [B, 4, 10, 10] to [B, 64, 10, 10] and applies tanh.
Only the hidden grid persists. The policy and rules heads read the same
64 features after two 3×3 convolutions and spatial max pooling.

- `blind/model.py` encodes the board into a 10×10 grid of 64 features. Each move
  mixes nearby features and learns how much of each old value to keep.
- `blind/data.py` generates random play and labels using `soko/env.py`.
- `blind/pretrain.py` starts with four moves and doubles the horizon when validation
  accuracy through the current horizon exceeds 97%. Default maximum is 16.
- `blind/memory.py` tests two histories on the same board. Push and return, or walk
  away and return. After identical movements, the model must predict a walk in
  the first case and the original push type in the second. A pair scores one
  only if both answers are right. This tests one kind of memory. It cannot
  establish that the model tracks every cell.
- `blind/baselines/` preserves the original context and canvas experiments.
  Their sticky random moves and memory metric differ from this evaluation.

## Run

With NumPy, PyTorch, the built simulator and the datasets above:

```
python -m blind.pretrain --run physics-1
python -m blind.eval_memory runs/physics-1/model.pt  # longer test on valid/001
```

Use a fresh run name each time. Metrics and the latest evaluated weights go in
`runs/<run>/`. Validation covers the initial board through the requested horizon (at least 32 moves).
The paired test reports separate scores at 2, 4, 8, 16 and 32 moves.
These measure rule prediction, not puzzle solve rate.

### Longer memory

Fine-tune the first checkpoint with a fresh optimizer. Training doubles the
length from 64 to 128 to 256 and caps it at 300. The held-out check reports
accuracy at each move and the fraction of trajectories with every direction
correct at every step so far.

```
python -u -m blind.pretrain --run physics-300 --init runs/physics-1/model.pt --steps 300 --start-steps 64 --batch 64 --iters 800 --eval-every 100 --lr 0.0001
python -m blind.eval_memory weights/blind/rules-300/model.pt
```

## One-box RL and monitoring

```
python -m blind.rl --run grpo-clean          # on the machine with physics-300 and generated levels
```


Each update starts 32 random one-box puzzles with 8 attempts apiece. The
policy samples directions from a new linear head on the pretrained features.
Only the starting board and sampled actions enter the recurrent state. A
solve earns 1. Detected deadlocks and the 48-move timeout earn 0.

Within each group we subtract mean reward and divide by population standard
deviation. Ties give zero advantages. Two optimizer passes replay the same
actions from the start. At each live step we use the smaller of the raw and
clipped probability ratio times the attempt's advantage, then average across
live moves. Longer attempts contribute more terms. We also minimize 0.1 times
rules cross-entropy and subtract 0.01 times policy entropy. No critic or
reference-policy KL penalty. Each iteration logs one rollout batch.

- **Sampled / greedy** measure one try per board on the first 256 generated
  levels, excluded from both rules training and RL updates in the clean run.
  Sampled draws moves from the policy. Greedy picks the highest probability.
- **Solved** counts individual attempts. **Any win** counts boards with at least
  one win. **Mixed groups** counts boards with wins and losses in the batch.
- **Outside clip** measures probability ratios outside [0.8, 1.2] on the
  second pass. Entropy ranges from 0 (certain) to ln(4) ≈ 1.386 (uniform).
  Rules accuracy uses the visited states, so it changes with the policy.

### Deadlock experiment

```
python -m blind.rl --run grpo-dead --deadlock-penalty 2
python -m blind.rl --run grpo-light --deadlock-penalty 0.25
python -m blind.compare_rl runs/{grpo-clean,grpo-dead,grpo-light}/model.pt
```

The optional penalty is subtracted from the advantage on the final push
that activated the simulator's deadlock detector. Earlier moves retain the
usual relative advantage. Even when all eight games fail, the detected
pushes get a negative signal. The detector supplies no input to the agent.
The default is zero for the clean baseline. Compare solve rates, detected
deadlocks and timeouts together. The comparison uses the same 256 RL
holdout boards, once greedy and with ten sampling seeds per board.

## Sim and solver

- `sim/env.cpp` builds `sim/build/libsokoban.{so,dylib}`: N envs stepped in one call, zero-copy numpy views
  through `soko/env.py`. About 117M steps/s on one M-series core.
- `sim/solver.hpp`: fewest moves (A* over pushes, ties broken by fewest pushes). Solves all 3,332 Boxoban
  hard levels, about 4 ms each, worst 174 ms. Optimal solutions there run 14 to 168 moves, median 55.
- Deadlocks: `env.deadlocked` fires when a box lands on a dead cell or completes a frozen 2×2 block.
  It never fires on a solvable position and catches about 89% of lost ones.

`SPEC.md` is the contract between the reference, the sim and the viewer: rules, action encoding
(0–3 = up, down, left, right), the episode format trainers write to `runs/<run>/episodes.jsonl`.

## Viewer

Open **Play** to push boxes yourself, or **Watch agents** to replay runs (live as they train).

Play: arrows or WASD, Z or Backspace to undo, R to restart, H for a hint, `[` `]` for levels.
With the solver built, Play shows the fewest possible moves, how many are left from your position, and tells you when you're stuck.
Watch: Space to play or pause, ← → to step, 1–9 to open a rollout, Esc to go back to the group, `[` `]` for groups.

## Main rollout

```
python -m blind.main --run main-1 --iters 3000 --init weights/blind/grpo/model.pt
```

Starts with the clean one-box policy and a fresh optimizer. The deadlock
penalty stays off. Each room gets eight attempts. Five wins pass it for this
round. Up to a quarter of the next batch comes from rooms with 1–4 wins.
The rest cycle through shuffled training rooms, including previous passes
and zero-win rooms on later sweeps.

At entry and every 50 updates, evaluate 128 held-out rooms with eight samples
and one greedy attempt each. Pass at least 77 rooms by sampled majority for
three consecutive checks to advance. Greedy results are reported separately.
The validation set is used for promotion, so preserve separate test data for
final comparisons. At the update budget training ends regardless of stage.

| Stage | Move cap | Rooms per update |
| --- | ---: | ---: |
| One box | 48 | 32 |
| Two boxes, optimal length ≤8 | 64 | 32 |
| Two boxes, all lengths | 96 | 32 |
| Three boxes, optimal length ≤15 | 96 | 32 |
| Three boxes, all lengths | 128 | 16 |
| Boxoban unfiltered | 200 | 16 |
| Boxoban medium | 300 | 8 |

The solver only supplies difficulty buckets for generated rooms. No solution
actions go to the agent. Boxoban uses training files 000–009 and validation
file 000. Each check saves model.pt and retains the best pass rate checkpoint
for each stage as best-N.pt. At a completed evaluation, restart a stopped run with
`python -m blind.main --run main-1 --resume --bf16`. The last metrics row must
match model.pt. New checkpoints include AdamW, random generator states and
room queues. Older checkpoints restart with fresh optimizer and sampling state.

### CUDA performance

Both trainers generate the blind action sequence on-device and transfer it
to the simulator once. Only live states enter the policy and rules readout
during training. CUDA uses fused AdamW. Add `--bf16` to either RL command
for mixed-precision rollouts and training, retaining float32 log probabilities
and full-precision evaluation. This can change sampled moves and learning
curves. Already-running processes keep their loaded code.

### Shared-weight thinking and efficiency

The model sees all 100 tiles at initialization. A single pass through the two
3×3 readout layers lets each output tile combine a 5×5 region of the current
hidden grid before max pooling over all tiles. With `--think 2`, each decision
uses a temporary copy of the grid. Twice, it adds 0.1 × tanh(readout features)
before running the same layers again. This gives a theoretical 13×13 receptive
field before pooling, clipped at board boundaries. Only actual moves advance
memory. The rules head always uses the first pass.

`--efficiency 0.2` adjusts the GRPO advantage of winning attempts by
0.2 × (speed − mean winning speed in the group), where speed = 16/(16+moves).
Failures retain their original advantages. A lone win gets no adjustment.
This gives a small preference for short wins even when every attempt succeeds.
No optimal move counts are supplied to the model.

```
python -m blind.main --init runs/main-1/model.pt --run trial-control --iters 150 --bf16
python -m blind.main --init runs/main-1/model.pt --run trial-speed --iters 150 --bf16 --efficiency 0.2
python -m blind.main --init runs/main-1/model.pt --run trial-think --iters 150 --bf16 --efficiency 0.2 --think 2
python -m blind.eval_thinking runs/{trial-control,trial-speed,trial-think}/model.pt
```

Starting a new run from a curriculum checkpoint starts at its stage with new
optimizer and counters. Use `blind.rl.load_agent` to restore the saved loop count.

### Tile probes and global attention

```
python -m blind.probe_tiles runs/main-1/model.pt runs/trial-think/model.pt
python -m blind.pretrain --attention --run global-1
python -m blind.pretrain --attention --run global-300 --init runs/global-1/model.pt --steps 300 --start-steps 64 --batch 64 --iters 800 --eval-every 100 --lr 0.0001
python -m blind.rl --run global-rl --init runs/global-300/model.pt
python -m blind.probe_tiles weights/blind/grpo/model.pt runs/global-rl/model.pt
```

At each probe time, fit a separate ridge regression on the first 600 physics
validation trajectories. Predict four flags from each 64-channel tile without
neighbor information. Test on the remaining 400 trajectories, ignoring games
that ended. Rank all cells per flag and take the known number of each object.
Near means within two rows AND two columns of the player. Report recall in
each distance bin and the fraction of boards with every position of that
object recovered. This measures accessible information, not policy use.
`tile-examples.json` contains true and decoded tile bits in row-major hex.

To test policy use, 56 pairs of constructed push lanes move the goal between
opposite endpoints while keeping walls, box and player fixed. Measure how
often both greedy first moves agree with the shortest solutions and the mean
total variation distance between action distributions. The layouts are
translations and rotations of a narrow problem family, not independent samples
of typical game performance.

With --attention, the two local readout convolutions have 48 intermediate
channels. Each of 100 cells carries 64 features plus one-hot row and column
IDs into three full attention heads. A residual adds their output back
before spatial pooling. The local gated update remains independent of the
readout. Earlier checkpoints without architecture metadata use the local model.

### Paired-goal experiment

```
python -m blind.main --run goals-1 --init runs/global-rl/model.pt --paired --iters 20000 --eval-every 200 --bf16
```

Run both generators in order. The second replaces stage 2 with a larger
sample generated by exploring reachable pushes on training and validation
walls separately. Both members have the same player, boxes and walls.
One goal changes. Reaching either solved arrangement puts a box on a cell
from which no goal of the other arrangement can be reached. The audit
checks both directions, optimal length limits and separation by starting
state ignoring goals. The files contain no solution sequences.

Paired runs start at short two-box rooms. Half of each batch uses ordinary
curriculum rooms, the other half uses matched variants, eight independent
attempts per variant. Win is the only environment reward. The auxiliary
rules weight decreases linearly from 0.1 to zero over the run. Entropy
regularization stays at 0.01. The standard validation pass rate still governs
promotion. Extra diagnostics only observe progress.

- Normal / hidden / scrambled use the same ordinary validation IDs and true
  simulator goals. Only the initial input to the greedy policy changes.
- Both layouts counts paired validation rooms solved greedily on both goal sets.
- Distant first moves counts corridor pairs with both optimal first choices.
- Memory 96 reports exact recovery of each object set after 96 random moves.
  The linear probes use known counts and separate fit/test room IDs.
# Blind Sokoban PPO

Run from the repository root with the simulator built and the physics, curriculum and goal-pair datasets installed. Use new run names for a new experiment.

```bash
python -m blind.pretrain --run physics-ppo --attention --seed 41
python -m blind.pretrain --run physics-ppo-300 --attention --seed 42 \
  --init runs/physics-ppo/model.pt --batch 64 --steps 300 --start-steps 64 \
  --iters 800 --eval-every 100 --lr 0.0001
python -m blind.main --ppo --paired --run ponder-1 \
  --init runs/physics-ppo-300/model.pt --iters 20000 --eval-every 200 \
  --depth 8 --budget 4
```

Resume with the same training command plus `--resume` when the metrics end at the checkpoint evaluation. For a comparison, use a new run with `--fixed --depth 4`. The old GRPO options `--think` and `--cuda-graphs` do not control this planner. PPO uses CUDA graphs automatically on the 5090.

## What is learned

* Random moves on separate physics layouts train the world model to predict immediate outcomes. Only the initial 10×10 board enters the encoder. The world memory advances once per game action, even for a blocked move. The rules head is unused during PPO.
* A separate 10×10×64 plan starts at zero. Each shared pass mixes the pretrained spatial features and plan with a gated 3×3 convolution and global attention. Six learned spatial attention maps read out four moves, a stopping logit and a value logit. The selected plan persists across moves. Training truncates gradients every eight moves while retaining both memories.
* Stopping at pass k has probability of continuing through the first k−1 passes times the conditional probability of stopping at k. The last pass forces a stop. Multiplying by the move distribution at k gives a joint distribution over 32 choices. PPO stores and replays the exact pair. Greedy evaluation chooses the most probable pair. GPU batches calculate all eight candidate states, so early stopping changes decisions and memory but saves no GPU work yet.
* The critic reads the first pass before sampling. GAE uses gamma 1, lambda 0.95 and terminal win 1 or failure 0, including timeouts. The critic fits lambda returns. PPO uses two epochs, ratio clipping at 0.2, value loss weight 0.5 and joint entropy weight 0.01. There are no solver labels, push rewards, deadlock penalties or rules loss in RL.
* The actor pays zero compute cost during one-box training. After promotion a coefficient ramps over 2,000 updates, scaled from zero at four average passes to its maximum at six. The moving average uses 5% new data. At full strength the actor subtracts 0.001 per extra pass from the current advantage before normalization. This regularizer never enters critic targets or solve rates.
* Paired goal variants enter at stage two. Groups of eight attempts still support curriculum metrics. PPO trains on every valid transition, including all-loss groups. Promotion requires at least five wins in eight attempts on 60% of the 128 holdout rooms for three consecutive evaluations.

