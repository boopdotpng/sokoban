# Blind Sokoban PPO

Run from the repository root with the simulator built and the physics, curriculum and goal-pair datasets installed. Use new run names for a new experiment.

```bash
python -m zero.pretrain --run physics-ppo --attention --seed 41
python -m zero.pretrain --run physics-ppo-300 --attention --seed 42 \
  --init runs/physics-ppo/model.pt --batch 64 --steps 300 --start-steps 64 \
  --iters 800 --eval-every 100 --lr 0.0001
python -m zero.main --ppo --paired --run ponder-1 \
  --init runs/physics-ppo-300/model.pt --iters 20000 --eval-every 200 \
  --depth 8 --budget 4
./watch.sh ponder-1 local
```

Use `./watch.sh` for the remote run. Resume with the same training command plus `--resume` when the metrics end at the checkpoint evaluation. For a comparison, use a new run with `--fixed --depth 4`. The old GRPO options `--think` and `--cuda-graphs` do not control this planner. PPO uses CUDA graphs automatically on the 5090.

## What is learned

* Random moves on separate physics layouts train the world model to predict immediate outcomes. Only the initial 10×10 board enters the encoder. The world memory advances once per game action, even for a blocked move. The rules head is unused during PPO.
* A separate 10×10×64 plan starts at zero. Each shared pass mixes the pretrained spatial features and plan with a gated 3×3 convolution and global attention. Six learned spatial attention maps read out four moves, a stopping logit and a value logit. The selected plan persists across moves. Training truncates gradients every eight moves while retaining both memories.
* Stopping at pass k has probability of continuing through the first k−1 passes times the conditional probability of stopping at k. The last pass forces a stop. Multiplying by the move distribution at k gives a joint distribution over 32 choices. PPO stores and replays the exact pair. Greedy evaluation chooses the most probable pair. GPU batches calculate all eight candidate states, so early stopping changes decisions and memory but saves no GPU work yet.
* The critic reads the first pass before sampling. GAE uses gamma 1, lambda 0.95 and terminal win 1 or failure 0, including timeouts. The critic fits lambda returns. PPO uses two epochs, ratio clipping at 0.2, value loss weight 0.5 and joint entropy weight 0.01. There are no solver labels, push rewards, deadlock penalties or rules loss in RL.
* The actor pays zero compute cost during one-box training. After promotion a coefficient ramps over 2,000 updates, scaled from zero at four average passes to its maximum at six. The moving average uses 5% new data. At full strength the actor subtracts 0.001 per extra pass from the current advantage before normalization. This regularizer never enters critic targets or solve rates.
* Paired goal variants enter at stage two. Groups of eight attempts still support curriculum metrics. PPO trains on every valid transition, including all-loss groups. Promotion requires at least five wins in eight attempts on 60% of the 128 holdout rooms for three consecutive evaluations.

Run `python -m tests.check_ppo` for stopping, replay, gradient and GAE checks. Use `python -m tests.check_splits` to audit the physics data.
