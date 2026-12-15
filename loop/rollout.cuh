// GPU simulator. Directions and history use the same D4 convention as zero/drc.py.
// Build static dead squares once per level by a reverse push search from all goals.
__device__ __forceinline__ int neighbor(int p, int a) {
    if (a == 0) return p < 10 ? -1 : p - 10;
    if (a == 1) return p >= 90 ? -1 : p + 10;
    if (a == 2) return p % 10 == 0 ? -1 : p - 1;
    return p % 10 == 9 ? -1 : p + 1;
}

__global__ void mark_dead(uint8_t* levels, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint8_t* grid = levels + i * S;
    uint8_t queue[S];
    int end = 0;
    for (int p = 0; p < S; ++p) {
        if (grid[p] & 2) queue[end++] = p;
        else if (!(grid[p] & 1)) grid[p] |= 16;
    }
    for (int j = 0; j < end; ++j) {
        for (int a = 0; a < 4; ++a) {
            int y = neighbor(queue[j], a);
            if (y < 0 || !(grid[y] & 16)) continue;
            int z = neighbor(y, a);
            if (z < 0 || (grid[z] & 1)) continue;
            grid[y] &= 15;
            queue[end++] = y;
        }
    }
}

__device__ bool frozen(const uint8_t* cells, int b) {
    for (int y = b / 10 - 1; y <= b / 10; ++y)
        for (int x = b % 10 - 1; x <= b % 10; ++x) {
            if (x < 0 || y < 0 || x >= 9 || y >= 9) continue;
            bool full = true, off = false;
            for (int k = 0; k < 4; ++k) {
                int f = cells[(y + k / 2) * 10 + x + k % 2];
                full &= (f & 5) != 0;
                off |= (f & 6) == 4;
            }
            if (full && off) return true;
        }
    return false;
}

struct Game {
    const uint8_t *levels, *cells_map, *inverse;
    const float* noise;
    const int* draws;
    int *meta;  // [B, 4] level, symmetry, step, deadlocked
    float *returns;
    uint8_t *history, *obs, *final_obs;
    __nv_bfloat16 *final_state;
    float *record;  // [T,B,9] action, logp, reward, first, won, death, timeout, return, terminal
    int steps, limit, count;
    bool stop_dead;
    float penalty;
};

// Use the CTA's finished policy and live board. Only the leader mutates episode metadata.
__device__ void play(Game game, int i, uint8_t* cells, int player, int remaining,
                     const float* logits) {
    const int b = blockIdx.x, batch = gridDim.x;
    int* meta = game.meta + 4 * b;
    int level = meta[0], sym = meta[1], step = meta[2];
    bool dead = meta[3], was_dead = dead;
    int a = 0;
    float best = -INFINITY, mx = -INFINITY;
    for (int k = 0; k < ACT; ++k) {
        float score = logits[k] + game.noise[i * ACT + k];
        if (score > best) best = score, a = k;
        mx = fmaxf(mx, logits[k]);
    }
    float sum = 0;
    for (int k = 0; k < ACT; ++k) sum += __expf(logits[k] - mx);
    game.history[step * batch + b] = game.inverse[4 * sym + a];
    int delta = 0;
    const int next = neighbor(player, a);
    if (next >= 0 && !(cells[next] & 1) && remaining) {
        bool move = !(cells[next] & 4);
        if (!move) {
            int box = neighbor(next, a);
            if (box >= 0 && !(cells[box] & 5)) {
                cells[next] ^= 4;
                cells[box] |= 4;
                delta = ((cells[box] & 2) - (cells[next] & 2)) / 2;
                remaining -= delta;
                if (remaining && ((game.levels[level * S + game.cells_map[sym * S + box]] & 16)
                                  || frozen(cells, box))) dead = true;
                move = true;
            }
        }
        if (move) cells[player] ^= 8, cells[next] |= 8;
    }
    const bool won = remaining == 0;
    const bool done = won || step + 1 >= game.limit || (dead && game.stop_dead);
    const bool timeout = done && !won && !dead;
    float reward = delta - 0.01f + 10.f * won - game.penalty * (dead && !was_dead);
    float ret = game.returns[b] + reward;
    float* r = game.record + 9 * i;
    r[0] = a; r[1] = logits[a] - mx - __logf(sum); r[2] = reward; r[3] = step == 0;
    r[4] = won; r[5] = dead && done; r[6] = timeout; r[7] = done ? ret : 0; r[8] = done && !timeout;
    game.returns[b] = done ? 0.f : ret;
    if (done) {
        int draw = game.draws[i];
        meta[0] = (draw % game.count + game.count) % game.count;
        meta[1] = (draw / game.count) & 7;
    }
    meta[2] = done ? 0 : step + 1;
    meta[3] = dead && !done;
}

__global__ void __launch_bounds__(THREADS, 1)
rollout_kernel(Game game, const __nv_bfloat16* initial, const float* params,
               const __nv_bfloat16* weights, float* board, float* logits,
               float* values, __nv_bfloat16* state, int ticks, int init_ticks) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, b = blockIdx.x, batch = gridDim.x;
    auto cells = smem + OFF_CELLS;
    // These two counters reuse the space left after the 100 cell bytes.
    int* player = reinterpret_cast<int*>(cells + S);
    int* remaining = player + 1;
    for (int t = 0; t < game.steps; ++t) {
        const int i = t * batch + b;
        const bool fresh = game.meta[4 * b + 2] == 0;
        run_move(game.obs + t * batch * S, t ? state : initial, fresh, params, weights,
                 board, logits, values + t * batch, state, ticks, init_ticks);
        if (tid == 0) *remaining = 0;
        __syncthreads();
        if (tid < S) {
            if (cells[tid] & 8) *player = tid;
            if ((cells[tid] & 6) == 4) atomicAdd(remaining, 1);
        }
        __syncthreads();
        if (tid == 0) play(game, i, cells, *player, *remaining, logits + b * ACT);
        __syncthreads();
        if (game.record[i * 9 + 6]) {
            if (tid < S) game.final_obs[i * S + tid] = cells[tid];
            for (int k = tid; k < N * D; k += THREADS)
                game.final_state[(size_t)i * N * D + k] = state[b * N * D + k];
        }
        if (tid < S) {
            int* meta = game.meta + 4 * b;
            game.obs[(i + batch) * S + tid] = meta[2] ? cells[tid] :
                game.levels[meta[0] * S + game.cells_map[meta[1] * S + tid]] & 15;
        }
        __syncthreads();
    }
}
