# SokoLoop Reference & Megakernel Spec

PyTorch reference: `loop/model.py` (`SokoLoop`, `LoopBlock`)
Trainer: `loop/train.py` (exact Boxoban unfiltered -> medium protocol; Hard is strictly held-out eval)
Verification: `python -m loop.check_loop`

## Default ("small", D=64) Architecture

- **Board input:** `obs [B, 10, 10]` uint8 bitmask (`1=wall, 2=goal, 4=box, 8=player`) -> 4 binary planes `[B, 4, 10, 10]`.
- **Tokens:** `N = 112` = `100` spatial cells (row-major `0..99`) + `12` global scratchpad registers (`100..111`).
  - `112 = 7 * 16` (exact Tensor Core tile multiple).
  - `D = 64`, `H = 4`, `d_head = 16`, `D_ff = 192` (`ff_mult = 3`).
- **State:** `h [B, 112, 64]` persistent across game moves; on `first[b] == True`, `h[b, :100] = 0`, `h[b, 100:] = reg_init`.

## Exact Math Per Move

1. **Board Encoder (once per move):**
   ```text
   planes = ((obs[..., None] & [1, 2, 4, 8]) != 0).float()    # [B, 4, 10, 10]
   board  = RMSNorm(SiLU(Conv2d_3x3_pad1(planes)))            # [B, 100, D]
   ```
   `board` stays constant across all `T` thinking ticks of the move.

2. **Fixed Thinking Loop (`T = init_ticks` if `first[b]` else `ticks`, default `8` / `4`):**
   Precomputed attention bias `B_attn [H, 112, 112]` (same for all boards and ticks):
   - Spatial-spatial `(i, j < 100)`: `rel_bias[h, (clamp(y_i - y_j, -9, 9) + 9) * 19 + (clamp(x_i - x_j, -9, 9) + 9)]`
   - Spatial->Reg `(i < 100, r = j - 100)`: `s2r_bias[h, r]`
   - Reg->Spatial `(r = i - 100, j < 100)`: `r2s_bias[h, r]`
   - Reg->Reg `(r1, r2)`: `r2r_bias[h, r1, r2]`

   The encoded board is constant for the move. Each tick computes
   ```text
   # 1. Board injection + local 3x3 depthwise conv (spatial tokens 0..99 only)
   sp = h[:100] + board
   sp = sp + alpha_dw * DWConv3x3_pad1(RMSNorm_dw(sp))
   u  = concat(sp, h[100:])                                   # [112, D]

   # 2. Full 112-token MHA with QK-RMSNorm + 2D relative bias
   q, k, v = split3(RMSNorm_attn(u) @ W_qkv.T)                # [H, 112, 16] each
   q = RMSNorm_q(q);  k = RMSNorm_k(k)
   attn = softmax(q @ k.T / sqrt(16) + B_attn) @ v            # [H, 112, 16] -> [112, D]
   u = u + alpha_attn * (attn @ W_proj.T)

   # 3. ReLU^2 FFN
   ff = relu(RMSNorm_ffn(u) @ W_up.T)^2 @ W_down.T
   u  = u + alpha_ffn * ff

   # 4. Bounded gated state update (keeps ||h|| bounded for any T)
   u_norm = RMSNorm_out(u)
   g = sigmoid(u_norm @ W_gate.T + b_gate)                    # b_gate init = -1.0
   h = h + g * (u_norm - h)
   ```

3. **Readout (once per move, after T ticks):**
   ```text
   player   = h[player_cell]                                  # [D]
   reg_mean = mean(h[100:])                                   # [D]
   cell_max = max(h[:100], dim=0)                             # [D]
   z        = SiLU(Linear(RMSNorm(concat(player, reg_mean, cell_max))))  # [128]
   logits   = Linear_policy(z)                                # [4] (fp32)
   value    = Linear_value(z)                                 # [1] (fp32)
   ```

## RTX 5090 execution

The small BF16 CUDA configuration uses one PPO epoch by default. A checkpoint keeps its original epoch count. The two-stage curriculum starts with unfiltered Boxoban and advances to medium at 95% greedy validation. Hard remains held out.

```bash
# From the sokoban directory on the GPU host
python -m loop.train --run loop-unfiltered --dataset two-stage --device cuda --bf16 \
  --megakernel --gpu-boards --cuda-bptt --epochs 1 --init-ticks 8 --ticks 4 \
  --envs 1360 --minibatches 4 --unroll 20 --iters 8000 --eval-every 100

# From the local sokoban directory using the vast5090 SSH alias
./watch.sh loop-unfiltered
```

- **Rollout.** One CUDA launch plays all 20 moves for each board. Each CTA runs the encoder, tied block, readout, policy sampling and Sokoban transitions. Level loading and checkpoint restoration use the C++ simulator. The GPU uses the same D4 action mapping, static dead squares and frozen-square rule. Final and timeout value bootstraps, GAE and advantage normalization run separately.
- **Training.** Each PPO minibatch uses one fused kernel for replay, clipped policy loss, entropy, value loss and the full reverse pass through time. Episode resets stop the state gradient. CUDA graphs capture packing and gradient computation. Parameter reduction across boards, the adjoint of weight packing, gradient clipping and AdamW are separate operations. The next minibatch sees the updated weights.
- **Storage.** Each 256-thread CTA uses 100,992 bytes of shared memory. The state and residual stream are FP32. The board and saved backward activations live in GPU global memory. One CTA per SM reuses its activation buffer across trajectories. The 5090 has 170 SMs, so 1,360 environments with four minibatches gives each CTA two trajectories. Scratch allocation scales with the unroll length and maximum tick count.
- **Fallbacks.** Use `--no-gpu-boards` for CPU simulation, `--no-cuda-bptt --compile` for compiled PyTorch replay with specialized attention, or `--no-megakernel` for the PyTorch model throughout. The fallback packs extra initial ticks across resets. It preserves the same dependency on the initial registers.
- **Timing.** The monitor reports total training moves per second, collection throughput, and update milliseconds. The rolling rate uses total moves divided by total iteration time. Initial compilation and graph capture affect early readings. Evaluation and checkpoint I/O are excluded from iteration rates.

## Verification

```bash
python -m loop.check_loop
python -m loop.check_replay
# On CUDA
python -m loop.check_megakernel
python -m loop.check_gpu_boards
python -m loop.check_backward
```

The forward check compares policy, value and carried state to FP32 on mixed resets. The GPU board test replays actions in the CPU simulator, including timeouts and checkpoint restoration. The backward checks compare policy losses and every parameter gradient with FP32 autograd. BF16 rounding and changes in which spatial token wins the max reduction can affect individual gradients.

## Interpreting peak throughput

At 112 tokens and width 64 the linear layers use 10,092,544 FLOPs per tick and QK plus PV use 3,211,264. Four ticks use 53,215,232 tensor-core FLOPs. The one-epoch CUDA update saves intermediate activations. Counting rollout, replay, two matrix products per backward matmul and recomputing attention scores gives about 219.3 million tensor-core FLOPs per move before resets. This count omits the convolution, norms, softmax, readout, simulation, reductions and optimizer. Dividing peak dense BF16 throughput by this count gives an optimistic bound, not an achievable end-to-end rate.
