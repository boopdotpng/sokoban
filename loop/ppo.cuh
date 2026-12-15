// Per-board PPO and all model gradients in a single CTA across time.
// Forward sweep saves only 14 KB BF16 h_hist per tick and 14 KB BF16 dh per move.
// Backward sweep recomputes one tick at a time into a single L2-resident Tick buffer per SM.
struct PPO {
    const uint8_t* obs;
    const bool* first;
    const int64_t* action;
    const float *old, *adv, *target, *initial, *params;
    const BF *weights, *transposed;
    float *grad_p, *grad_w, *stats;
    int batch, steps, ticks, init_ticks;
    float entropy;
};

__device__ void loss_grad(const PPO& a, int i, const float* z, float value, float* out, float* dp) {
    int action = a.action[i];
    float mx = fmaxf(fmaxf(z[0],z[1]),fmaxf(z[2],z[3]));
    float lp[ACT], prob[ACT], sum = 0.f, ent = 0.f;
    for (int k = 0; k < ACT; k++) sum += __expf(z[k]-mx);
    for (int k = 0; k < ACT; k++) {
        lp[k] = (z[k]-mx) - __logf(sum);
        prob[k] = __expf(lp[k]);
        ent -= lp[k]*prob[k];
    }
    float norm = 1.f / (a.steps*a.batch);
    float ratio = __expf(lp[action]-a.old[i]);
    float adv = a.adv[i], error = value-a.target[i];
    float clipped = fminf(1.2f,fmaxf(0.8f,ratio));
    bool active = adv >= 0 ? ratio <= 1.2f : ratio >= 0.8f;
    float actor = -fminf(adv*ratio,adv*clipped);
    float* stats = a.stats + 4*i;
    stats[0] = actor + 0.5f*error*error - a.entropy*ent;
    stats[1] = error*error;
    stats[2] = ent;
    stats[3] = fabsf(ratio-1.f) > 0.2f;
    for (int k = 0; k < ACT; k++) {
        out[k] = norm*((active ? -adv*ratio : 0.f)*((k==action)-prob[k])
                       + a.entropy*prob[k]*(lp[k]+ent));
        dp[POL_B+k] += out[k];
    }
    out[ACT] = norm*error;
    dp[VAL_B] += out[ACT];
}

// Consume the readout intermediates while they are still live in shared memory,
// writing the move's dh in BF16 (14 KB/move).
__device__ void head_grad(const PPO& a, int i, unsigned char* smem, const float* logits,
                          float value, float* dp, BF* dh) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* p = a.params;
    auto h = reinterpret_cast<float*>(smem+OFF_H);
    auto feat = reinterpret_cast<float*>(smem+OFF_Q);
    float *z = feat + 3*D, *red = z + HID, *part = red + 4, *raw = part + 2*HID;
    float *d = reinterpret_cast<float*>(smem), *dz = d + 8, *df = dz + HID;
    float* ties = df + 3*D;
    if (!tid) loss_grad(a, i, logits, value, d, dp);
    __syncthreads();
    if (tid < HID) {
        float grad = d[ACT]*p[VAL_W+tid];
        dp[VAL_W+tid] += d[ACT]*z[tid];
        for (int k = 0; k < ACT; k++) {
            grad += d[k]*p[POL_W+k*HID+tid];
            dp[POL_W+k*HID+tid] += d[k]*z[tid];
        }
        float u = part[tid]+part[HID+tid]+p[HEAD_B+tid];
        dz[tid] = grad*sigm(u)*(1.f+u*(1.f-sigm(u)));
        dp[HEAD_B+tid] += dz[tid];
    }
    __syncthreads();
    for (int r = warp; r < 3*D; r += WARPS) {
        float grad = 0;
        for (int k = lane; k < HID; k += 32) {
            grad += dz[k]*p[HEAD_W+r*HID+k];
            dp[HEAD_W+r*HID+k] += dz[k]*feat[r];
        }
        grad = warp_sum(grad);
        if (!lane) {
            dp[HEAD_NORM+r] += grad*raw[r]*red[0];
            df[r] = grad*p[HEAD_NORM+r];
        }
    }
    __syncthreads();
    if (!warp) {
        float dot = 0;
        for (int k = lane; k < 3*D; k += 32) dot += df[k]*raw[k];
        dot = warp_sum(dot)*red[0]*red[0]/(3*D);
        for (int k = lane; k < 3*D; k += 32) df[k] = (df[k]-raw[k]*dot)*red[0];
    }
    if (tid < D) {
        int n = 0;
        for (int r = 0; r < S; r++) n += h[swz(r,tid)] == raw[2*D+tid];
        ties[tid] = 1.f/n;
    }
    __syncthreads();
    for (int j = 2 * tid; j < ND; j += 2 * THREADS) {
        int c = j % D, r = j / D, idx = swz(r, c);
        float v0, v1;
        if (r < S) {
            bool is_pl = (smem[OFF_CELLS + r] & 8) != 0;
            v0 = (is_pl ? df[c] : 0.f) + (h[idx] == raw[2*D + c] ? df[2*D + c] * ties[c] : 0.f);
            v1 = (is_pl ? df[c + 1] : 0.f) + (h[idx + 1] == raw[2*D + c + 1] ? df[2*D + c + 1] * ties[c + 1] : 0.f);
        } else {
            v0 = df[D + c] * (1.f / R);
            v1 = df[D + c + 1] * (1.f / R);
        }
        st_bf2(dh + idx, v0, v1);
    }
    __syncthreads();
}

// Recompute encoder preact inline from obs (saves 25.6 KB/move of tape) and accumulate encoder grads.
__device__ void encoder_grad(const uint8_t* obs, float* dboard, const float* p, float* dp,
                             float* lookup, void* scratch) {
    const int tid = threadIdx.x, lane = tid & 31, c = 2 * lane;
    uint8_t* cells = reinterpret_cast<uint8_t*>(scratch) + 4096;  // safe tail of temp (14 KB)
    if (tid < S) cells[tid] = obs[tid];
    for (int i = tid; i < 9*16*D; i += THREADS) lookup[i] = 0.f;
    __syncthreads();
    const float2 eb = {p[ENC_B + c], p[ENC_B + c + 1]};
    const float2 en = {p[ENC_NORM + c], p[ENC_NORM + c + 1]};
    float2 dn = {}, db = {};
    for (int r = tid >> 5; r < S; r += WARPS) {
        const int y0 = r / 10, x0 = r % 10;
        float2 u = eb;
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int y = y0 + k/3 - 1, x = x0 + k%3 - 1;
            if ((unsigned)y >= 10 || (unsigned)x >= 10) continue;
            int mask = cells[y*10 + x] & 15;
            const float2 wv = *reinterpret_cast<const float2*>(p + ENC_W + (k*16 + mask)*D + c);
            u.x += wv.x; u.y += wv.y;
        }
        int i = r*D + c;
        float2 v = make_float2(silu(u.x), silu(u.y));
        float2 d = *reinterpret_cast<const float2*>(dboard + i);
        float inv = rsqrtf(warp_sum(v.x*v.x + v.y*v.y)/D + EPS);
        dn.x += d.x*v.x*inv;
        dn.y += d.y*v.y*inv;
        d.x *= en.x;
        d.y *= en.y;
        float dot = warp_sum(v.x*d.x + v.y*d.y)*inv*inv/D;
        d.x = (d.x - v.x*dot)*inv*sigm(u.x)*(1.f + u.x*(1.f - sigm(u.x)));
        d.y = (d.y - v.y*dot)*inv*sigm(u.y)*(1.f + u.y*(1.f - sigm(u.y)));
        db.x += d.x;
        db.y += d.y;
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int y = y0 + k/3 - 1, x = x0 + k%3 - 1;
            if ((unsigned)y >= 10 || (unsigned)x >= 10) continue;
            int mask = cells[y*10 + x] & 15;
            if (!mask) continue;
            int slot = (k*16 + mask)*D + c;
            atomicAdd(lookup + slot, d.x);
            atomicAdd(lookup + slot + 1, d.y);
        }
        *reinterpret_cast<float2*>(dboard + i) = make_float2(0.f, 0.f);
    }
    add_chan_grad(dp + ENC_B, db, scratch);
    add_chan_grad(dp + ENC_NORM, dn, scratch);
    for (int i = tid; i < 9*16*D; i += THREADS) dp[ENC_W + i] += lookup[i];
    __syncthreads();
}

template <bool RECOMPUTE>
__device__ __forceinline__ void train_board(PPO a, BF* h_hist, Tick* tape_buf, BF* moves_dh, BF* qkv_scratch,
                                            float* boards, float* dboards, float* carry, float* du_save, int b) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int slot = blockIdx.x, batch = a.batch, tid = threadIdx.x;
    float *dp = a.grad_p + slot*DP_TOTAL, *dw = a.grad_w + slot*W_TOTAL;
    float *next = carry + slot*ND;
    float *board_slot = boards + slot*S*D;
    float *dboard_slot = dboards + slot*S*D;
    float *du_buf = du_save ? du_save + slot*ND : nullptr;
    BF *qbuf = qkv_scratch + (size_t)slot * 4 * ND;
    const size_t max_t = (size_t)a.steps * max(a.ticks, a.init_ticks);
    Tick *tick_slot = RECOMPUTE ? (tape_buf + slot) : (tape_buf + (size_t)slot * max_t);
    // Unused tail of the residual buffer after the last tick.
    float *logits = reinterpret_cast<float*>(smem) + 1024;
    float *value = logits + ACT;
    if constexpr (RECOMPUTE) h_hist += (size_t)slot * max_t * ND;
    moves_dh += (size_t)slot * a.steps * ND;
    int offset = 0;
    for (int t = 0; t < a.steps; t++) {
        int i = t*batch + b;
        run_move(a.obs + (i - slot)*S, nullptr, a.first[i], a.params, a.weights, boards,
                 logits, value, nullptr, a.ticks, a.init_ticks,
                 RECOMPUTE ? nullptr : (tick_slot + offset),
                 t ? next : a.initial + b*ND, next, nullptr,
                 RECOMPUTE ? (h_hist + (size_t)offset * ND) : nullptr);
        __syncthreads();
        head_grad(a, i, smem, logits, *value, dp, moves_dh + (size_t)t * ND);
        offset += a.first[i] ? a.init_ticks : a.ticks;
    }
    float *du = reinterpret_cast<float*>(smem), *dx = du + ND;
    BF *x = reinterpret_cast<BF*>(dx + ND), *dy = x + ND, *temp = dy + ND;
    for (int j = tid; j < ND; j += THREADS) du[j] = 0.f;
    for (int j = tid; j < S*D; j += THREADS) dboard_slot[j] = 0.f;
    __syncthreads();
    for (int t = a.steps - 1; t >= 0; t--) {
        int i = t*batch + b;
        for (int j = 2 * tid; j < ND; j += 2 * THREADS) {
            float2 d = ld_bf2(moves_dh + (size_t)t * ND + j);
            du[j] += d.x; du[j + 1] += d.y;
        }
        __syncthreads();
        if constexpr (RECOMPUTE) {
            encode_board(a.obs + i*S, a.params, board_slot, reinterpret_cast<uint8_t*>(temp));
        }
        const bool reset = a.first[i];
        for (int k = reset ? a.init_ticks : a.ticks; k > 0; k--) {
            --offset;
            if constexpr (RECOMPUTE) {
                copy_f32_vec4(du_buf, du);
                __syncthreads();
                recompute_one_tick(h_hist + (size_t)offset * ND, board_slot, a.params, a.weights, tick_slot);
                copy_f32_vec4(du, du_buf);
                __syncthreads();
                reverse_tick(*tick_slot, a.params, a.transposed, dp, dw, du, dx, x, dy, temp, dboard_slot, qbuf);
            } else {
                reverse_tick(tick_slot[offset], a.params, a.transposed, dp, dw, du, dx, x, dy, temp, dboard_slot, qbuf);
            }
        }
        encoder_grad(a.obs + i*S, dboard_slot, a.params, dp, dx, temp);
        if (reset) {
            for (int j = tid; j < ND; j += THREADS) {
                int idx = swz(j/D, j%D);
                if (j >= S*D) dp[REG_INIT + j - S*D] += du[idx];
                du[idx] = 0.f;
            }
            __syncthreads();
        }
    }
}

template <bool RECOMPUTE>
__global__ void __launch_bounds__(THREADS, 1)
ppo_kernel(PPO a, BF* h_hist, Tick* tape_buf, BF* moves_dh, BF* qkv_scratch,
           float* boards, float* dboards, float* carry, float* du_save) {
    for (int b = blockIdx.x; b < a.batch; b += gridDim.x) {
        train_board<RECOMPUTE>(a, h_hist, tape_buf, moves_dh, qkv_scratch, boards, dboards, carry, du_save, b);
        __syncthreads();
    }
}
