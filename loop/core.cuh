constexpr int D = 64, NH = 4, DH = 16, FF = 192, R = 12, S = 100, N = 112, HID = 128, ACT = 4;
constexpr int THREADS = 256, WARPS = THREADS / 32;
constexpr float EPS = 1e-5f;
constexpr float LOG2E = 1.4426950408889634f;

// fp32 parameter block (order must match loop/megakernel.py:pack).
// Expanded BIAS sits at the tail of P so all non-bias offsets match compact dp (DP_TOTAL).
constexpr int REL_N = 19 * 19, BIAS_COMPACT_HEAD = REL_N + R + R + R * R, BIAS_COMPACT = NH * BIAS_COMPACT_HEAD;
constexpr int ENC_W = 0, ENC_B = ENC_W + D * 9 * 16, ENC_NORM = ENC_B + D, REG_INIT = ENC_NORM + D,
              NORM_DW = REG_INIT + R * D, DW_W = NORM_DW + D, DW_B = DW_W + D * 9, ALPHA_DW = DW_B + D,
              NORM_ATTN = ALPHA_DW + D, Q_NORM = NORM_ATTN + D, K_NORM = Q_NORM + DH, ALPHA_ATTN = K_NORM + DH,
              NORM_FFN = ALPHA_ATTN + D, ALPHA_FFN = NORM_FFN + D, NORM_OUT = ALPHA_FFN + D,
              B_GATE = NORM_OUT + D, HEAD_NORM = B_GATE + D, HEAD_W = HEAD_NORM + 3 * D,
              HEAD_B = HEAD_W + HID * 3 * D, POL_W = HEAD_B + HID, POL_B = POL_W + ACT * HID,
              VAL_W = POL_B + ACT, VAL_B = VAL_W + HID,
              BIAS = (VAL_B + 4) & ~3, P_TOTAL = BIAS + NH * N * N, DP_TOTAL = BIAS + BIAS_COMPACT;
// bf16 matmul tile offsets. Weight gradients use nn.Linear [out, in] order.
constexpr int W_QKV = 0, W_PROJ = W_QKV + 3 * D * D, W_UP = W_PROJ + D * D, W_DOWN = W_UP + FF * D,
              W_GATE = W_DOWN + D * FF, W_TOTAL = W_GATE + D * D;

// Shared memory map (bytes).
constexpr int OFF_U = 0;                          // fp32 [112][64] residual stream u
constexpr int OFF_H = OFF_U + N * D * 4;          // fp32 [112][64] recurrent state h
constexpr int OFF_XN = OFF_H + N * D * 4;         // bf16 [144][64] padded DW input / attn / FFN
constexpr int OFF_AB = OFF_XN + 144 * D * 2;        // bf16 [112][64] normed GEMM input
constexpr int OFF_Q = OFF_AB + N * D * 2;         // bf16 [112][16] q (one head)
constexpr int OFF_K = OFF_Q + N * DH * 2;         // bf16 [112][16] k
constexpr int OFF_V = OFF_K + N * DH * 2;        // bf16 [112][16] v
constexpr int OFF_RINV = OFF_Q;                     // fp32 [112] norm_out row scales
constexpr int OFF_CELLS = OFF_V + N * DH * 2;       // u8 [100] board bitmask
constexpr int SMEM = OFF_CELLS + 128;

static_assert(SMEM <= 101376, "must fit in the sm_120 opt-in shared memory limit");

// [112][64] tiles are stored with an XOR swizzle on 2-element pairs. It keeps mma A-fragment loads,
// accumulator-pair stores and warp-per-row passes free of bank conflicts.
__device__ __forceinline__ int swz(int r, int c) {
    return r * D + ((((c >> 1) ^ ((r & 7) << 2))) << 1) + (c & 1);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void st_bf2(__nv_bfloat16* p, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}
__device__ __forceinline__ float2 ld_bf2(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t lds32(const __nv_bfloat16* p) { return *reinterpret_cast<const uint32_t*>(p); }
// One lane supplies the address of each 8-bf16 row, in MMA fragment order.
__device__ __forceinline__ void load_a(uint32_t (&a)[4], const __nv_bfloat16* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], const uint32_t b0, const uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// W is prepacked by megakernel.py, in [8x64 tile, lane, k-step, pair] order.
// Warp w < NT owns 8-column tile w: its B fragments are loaded from L1/L2 once, and all 7 row tiles
// are issued back to back as independent accumulator chains (latency hiding with only 8 warps/SM).
template <int NT, class WRow, class Epi>
__device__ __forceinline__ void gemm(const __nv_bfloat16* A, WRow wrow, Epi epi) {
    static_assert(NT <= WARPS, "one column tile per warp");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (warp >= NT) return;
    const uint4* w = reinterpret_cast<const uint4*>(wrow(warp * 8)) + 2 * lane;
    const uint4 lo = w[0], hi = w[1];
    const uint32_t b[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
    float c[7][4];
#pragma unroll
    for (int rt = 0; rt < 7; rt++) c[rt][0] = c[rt][1] = c[rt][2] = c[rt][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        const int offset = swz(lane & 15, kk * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int rt = 0; rt < 7; rt++) {
            uint32_t a[4];
            load_a(a, A + rt * 16 * D + offset);
            mma16816(c[rt], a, b[kk][0], b[kk][1]);
        }
    }
    const int col = warp * 8 + 2 * t;
#pragma unroll
    for (int rt = 0; rt < 7; rt++) {
        epi(rt * 16 + g, col, c[rt][0], c[rt][1]);
        epi(rt * 16 + g + 8, col, c[rt][2], c[rt][3]);
    }
}

// Warp-per-row passes: warp w owns rows w, w+8, ..., lane owns channels (2*lane, 2*lane+1). The 14
// row reductions are issued together so their shuffle latencies overlap.
constexpr int RPW = N / WARPS;
__device__ __forceinline__ void warp_sum_rows(float (&v)[RPW]) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
#pragma unroll
        for (int i = 0; i < RPW; i++) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
    }
}

#ifdef SOKO_PROFILE
__device__ unsigned long long g_prof[16];
#define MARK(i) do { if (blockIdx.x == 0 && threadIdx.x == 0) { const long long now = clock64(); \
    g_prof[i] += now - mark; mark = now; } } while (0)
#else
#define MARK(i) do {} while (0)
#endif

// dst = RMSNorm(src) * w for all 112 rows (optionally recording each row's scale).
__device__ __forceinline__ void norm_rows(const float* src, __nv_bfloat16* dst, float2 w, float* scale) {
    const int warp = threadIdx.x >> 5, c2 = 2 * (threadIdx.x & 31);
    float2 v[RPW];
    float ss[RPW];
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        v[i] = *reinterpret_cast<const float2*>(src + swz(warp + WARPS * i, c2));
        ss[i] = v[i].x * v[i].x + v[i].y * v[i].y;
    }
    warp_sum_rows(ss);
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int r = warp + WARPS * i;
        const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
        st_bf2(dst + swz(r, c2), v[i].x * s * w.x, v[i].y * s * w.y);
        if (scale && c2 == 0) scale[r] = s;
    }
}

using BF = __nv_bfloat16;
constexpr int ND = N * D;

// Saved only during differentiable replay. All BF16 in CTA swizzle order (13 * 14 KB = 182 KB/tick).
// Branch outputs (dw, proj, down) are recovered from (pre[k+1] - pre[k]) / alpha in scale_grad_diff;
// up[ch] stores relu(W_up x)^2 via coalesced 16B bursts (sqrt recovers relu(W_up x) in backward).
struct Tick {
    BF h[ND], pre[4][ND];
    BF qkv[3][ND], attn[ND], up[3][ND], gate[ND];
};

__device__ __forceinline__ void copy_f32_to_bf16(BF* __restrict__ dst, const float* __restrict__ src) {
    for (int i = 4 * threadIdx.x; i < ND; i += 4 * THREADS) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const uint2 out = {pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
        *reinterpret_cast<uint2*>(dst + i) = out;
    }
}

__device__ __forceinline__ void copy_bf16_to_f32(float* __restrict__ dst, const BF* __restrict__ src) {
    for (int i = 2 * threadIdx.x; i < ND; i += 2 * THREADS) {
        *reinterpret_cast<float2*>(dst + i) = ld_bf2(src + i);
    }
}

__device__ __forceinline__ void copy_f32_vec4(float* __restrict__ dst, const float* __restrict__ src) {
    for (int i = 4 * threadIdx.x; i < ND; i += 4 * THREADS) {
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    }
}

__device__ __forceinline__ void copy_bf16_vec8(BF* __restrict__ dst, const BF* __restrict__ src) {
    for (int i = 8 * threadIdx.x; i < ND; i += 8 * THREADS) {
        *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
    }
}

__device__ __forceinline__ void norm_rows_bf(const BF* src, BF* dst, float2 w) {
    const int warp = threadIdx.x >> 5, c2 = 2 * (threadIdx.x & 31);
    float2 v[RPW];
    float ss[RPW];
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        v[i] = ld_bf2(src + swz(warp + WARPS * i, c2));
        ss[i] = v[i].x * v[i].x + v[i].y * v[i].y;
    }
    warp_sum_rows(ss);
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int r = warp + WARPS * i;
        const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
        st_bf2(dst + swz(r, c2), v[i].x * s * w.x, v[i].y * s * w.y);
    }
}

__device__ __forceinline__ void encode_board(const uint8_t* __restrict__ obs, const float* __restrict__ P,
                                             float* __restrict__ board, uint8_t* __restrict__ cells) {
    const int tid = threadIdx.x, warp = tid >> 5, c2 = 2 * (tid & 31);
    if (tid < S) cells[tid] = obs[tid];
    __syncthreads();
    for (int r = warp; r < S; r += WARPS) {
        const int y = r / 10, x = r % 10;
        float a0 = P[ENC_B + c2], a1 = P[ENC_B + c2 + 1];
        for (int dy = 0; dy < 3; dy++) {
            const int yy = y + dy - 1;
            if (yy < 0 || yy > 9) continue;
            for (int dx = 0; dx < 3; dx++) {
                const int xx = x + dx - 1;
                if (xx < 0 || xx > 9) continue;
                const int o = cells[yy * 10 + xx] & 15;
                const float2 v = *reinterpret_cast<const float2*>(
                    P + ENC_W + ((dy * 3 + dx) * 16 + o) * D + c2);
                a0 += v.x;
                a1 += v.y;
            }
        }
        a0 = silu(a0);
        a1 = silu(a1);
        const float s = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / D) + EPS);
        *reinterpret_cast<float2*>(board + r * D + c2) =
            make_float2(a0 * s * P[ENC_NORM + c2], a1 * s * P[ENC_NORM + c2 + 1]);
    }
    __syncthreads();
}

__device__ __forceinline__ void run_move(const uint8_t* __restrict__ obs, const __nv_bfloat16* state_in,
               bool fresh, const float* __restrict__ P, const __nv_bfloat16* __restrict__ W,
               float* __restrict__ board_buf, float* __restrict__ logits, float* __restrict__ value,
               __nv_bfloat16* state_out, int ticks, int init_ticks, Tick* tape = nullptr,
               const float* carry = nullptr, float* result = nullptr, float* preact = nullptr,
               BF* h_hist = nullptr) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* u = reinterpret_cast<float*>(smem + OFF_U);
    float* h = reinterpret_cast<float*>(smem + OFF_H);
    __nv_bfloat16* xn = reinterpret_cast<__nv_bfloat16*>(smem + OFF_XN);
    __nv_bfloat16* ab = reinterpret_cast<__nv_bfloat16*>(smem + OFF_AB);
    __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem + OFF_Q);
    __nv_bfloat16* ks = reinterpret_cast<__nv_bfloat16*>(smem + OFF_K);
    __nv_bfloat16* vs = reinterpret_cast<__nv_bfloat16*>(smem + OFF_V);
    float* rinv = reinterpret_cast<float*>(smem + OFF_RINV);
    uint8_t* cells = smem + OFF_CELLS;

    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int T = fresh ? init_ticks : ticks;
    float* board = board_buf + (size_t)b * S * D;

    if (obs && tid < S) cells[tid] = obs[b * S + tid];
    const bool train_mode = (tape != nullptr) || (h_hist != nullptr);
    const __nv_bfloat16* sin = train_mode ? nullptr : state_in + (size_t)b * N * D;
    for (int i = tid; i < N * D; i += THREADS) {
        const int r = i / D, c = i % D;
        float x;
        if (!fresh) x = train_mode ? carry[i] : __bfloat162float(sin[i]);
        else if (train_mode) x = r < S ? 0.f : P[REG_INIT + (r - S) * D + c];
        else x = r < S ? 0.f : __bfloat162float(__float2bfloat16(P[REG_INIT + (r - S) * D + c]));
        h[swz(r, c)] = x;
    }
    __syncthreads();

    // Warp-per-row passes: lane owns channels (c2, c2 + 1); keep its per-channel constants in registers.
    const int c2 = 2 * lane;
    const float2 n_dw = {P[NORM_DW + c2], P[NORM_DW + c2 + 1]};
    const float2 n_attn = {P[NORM_ATTN + c2], P[NORM_ATTN + c2 + 1]};
    const float2 n_ffn = {P[NORM_FFN + c2], P[NORM_FFN + c2 + 1]};
    const float2 n_out = {P[NORM_OUT + c2], P[NORM_OUT + c2 + 1]};
    const float2 a_dw = {P[ALPHA_DW + c2], P[ALPHA_DW + c2 + 1]};
    const float2 dw_b = {P[DW_B + c2], P[DW_B + c2 + 1]};
    float dw0[9], dw1[9];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        dw0[k] = P[DW_W + c2 * 9 + k];
        dw1[k] = P[DW_W + (c2 + 1) * 9 + k];
    }

    // Encoder, once per move: board = RMSNorm(SiLU(Conv3x3(planes))) -> L2-resident scratch.
    if (obs) for (int r = warp; r < S; r += WARPS) {
        const int y = r / 10, x = r % 10;
        float a0 = P[ENC_B + c2], a1 = P[ENC_B + c2 + 1];
        for (int dy = 0; dy < 3; dy++) {
            const int yy = y + dy - 1;
            if (yy < 0 || yy > 9) continue;
            for (int dx = 0; dx < 3; dx++) {
                const int xx = x + dx - 1;
                if (xx < 0 || xx > 9) continue;
                const int o = cells[yy * 10 + xx] & 15;
                const float2 v = *reinterpret_cast<const float2*>(
                    P + ENC_W + ((dy * 3 + dx) * 16 + o) * D + c2);
                a0 += v.x;
                a1 += v.y;
            }
        }
        if (preact) *reinterpret_cast<float2*>(preact + r*D + c2) = make_float2(a0,a1);
        a0 = silu(a0);
        a1 = silu(a1);
        const float s = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / D) + EPS);
        *reinterpret_cast<float2*>(board + r * D + c2) =
            make_float2(a0 * s * P[ENC_NORM + c2], a1 * s * P[ENC_NORM + c2 + 1]);
    }
    __syncwarp();  // each warp later re-reads only the board rows it wrote itself

#ifdef SOKO_PROFILE
    long long mark = clock64();
#endif
    for (int tick = 0; tick < T; tick++) {
        Tick* save = tape ? tape + tick : nullptr;
        if (save) copy_f32_to_bf16(save->h, h);
        else if (h_hist) copy_f32_to_bf16(h_hist + (size_t)tick * ND, h);
        // A zero halo removes all nine boundary checks in the depthwise stencil.
        // Reinitialize it because attention and FFN later reuse xn.
        for (int i = warp; i < 44; i += WARPS) {
            const int r = i < 12 ? i : i < 24 ? i + 120 : ((i - 24) / 2 + 1) * 12 + (i & 1) * 11;
            st_bf2(xn + r * D + c2, 0.f, 0.f);
        }
        // A. u = h + board on spatial rows; xn = norm_dw(u).
        {
            float2 uv[RPW];
            float ss[RPW];
#pragma unroll
            for (int i = 0; i < RPW; i++) {
                const int r = warp + WARPS * i;
                uv[i] = *reinterpret_cast<const float2*>(h + swz(r, c2));
                if (r < S) {
                    const float2 bv = *reinterpret_cast<const float2*>(board + r * D + c2);
                    uv[i].x += bv.x;
                    uv[i].y += bv.y;
                }
                *reinterpret_cast<float2*>(u + swz(r, c2)) = uv[i];
                ss[i] = uv[i].x * uv[i].x + uv[i].y * uv[i].y;
            }
            warp_sum_rows(ss);
#pragma unroll
            for (int i = 0; i < RPW; i++) {
                const int r = warp + WARPS * i;
                const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
                if (r < S) st_bf2(xn + (r + 2 * (r / 10) + 13) * D + c2, uv[i].x * s * n_dw.x, uv[i].y * s * n_dw.y);
            }
        }
        __syncthreads();
        MARK(0);
        if (save) copy_f32_to_bf16(save->pre[0], u);
        __syncthreads();

        // B. u += alpha_dw * DWConv3x3(xn) on spatial rows; ab = norm_attn(u).
        {
            float2 uv[RPW];
            float ss[RPW];
#pragma unroll
            for (int i = 0; i < RPW; i++) {
            const int r = warp + WARPS * i;
            uv[i] = *reinterpret_cast<const float2*>(u + swz(r, c2));
            if (r < S) {
                const int base = (r + 2 * (r / 10)) * D + c2;
                float d0 = dw_b.x, d1 = dw_b.y;
#pragma unroll
                for (int k = 0; k < 9; k++) {
                    const float2 n = ld_bf2(xn + base + (k / 3 * 12 + k % 3) * D);
                    d0 += dw0[k] * n.x;
                    d1 += dw1[k] * n.y;
                }
                uv[i].x += a_dw.x * d0;
                uv[i].y += a_dw.y * d1;
                *reinterpret_cast<float2*>(u + swz(r, c2)) = uv[i];
            }
            ss[i] = uv[i].x * uv[i].x + uv[i].y * uv[i].y;
            }
            warp_sum_rows(ss);
#pragma unroll
            for (int i = 0; i < RPW; i++) {
                const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
                st_bf2(ab + swz(warp + WARPS * i, c2), uv[i].x * s * n_attn.x, uv[i].y * s * n_attn.y);
            }
        }
        __syncthreads();
        MARK(1);
        if (save) copy_f32_to_bf16(save->pre[1], u);

        // C. Multi-head attention, one head at a time; head outputs land in xn[:, hd*16 : hd*16+16].
        for (int hd = 0; hd < NH; hd++) {
            // Start the coalesced bias reads while the CTA is still computing QKV.
            float4 biases[N / 8];
#pragma unroll
            for (int nt = 0; nt < N / 8; nt++) {
                biases[nt] = *reinterpret_cast<const float4*>(P + BIAS +
                    (((hd * 7 + (warp % 7)) * 14 + nt) * 32 + lane) * 4);
            }
            gemm<6>(ab,
                 [&](int n) { return W + W_QKV + ((n >> 4) * D + hd * DH + (n & 15)) * D; },
                 [&](int r, int col, float v0, float v1) {
                     const int part = col >> 4, d = col & 15;
                     if (save) st_bf2(save->qkv[part] + swz(r, hd * DH + d), v0, v1);
                     st_bf2((part == 2 ? vs : part ? ks : qs) + r * DH + d, v0, v1);
                 });
            __syncthreads();
            MARK(2);
            if (tid < 2 * N) {  // QK-RMSNorm in place
                const int r = tid % N, isk = tid / N;
                __nv_bfloat16* row = (isk ? ks : qs) + r * DH;
                const float* w = P + (isk ? K_NORM : Q_NORM);
                float x[DH], ss = 0.f;
#pragma unroll
                for (int d = 0; d < DH; d += 2) {
                    const float2 p = ld_bf2(row + d);
                    x[d] = p.x;
                    x[d + 1] = p.y;
                    ss += p.x * p.x + p.y * p.y;
                }
                const float s = rsqrtf(ss * (1.f / DH) + EPS);
#pragma unroll
                for (int d = 0; d < DH; d += 2) st_bf2(row + d, x[d] * s * w[d], x[d + 1] * s * w[d + 1]);
            }
            __syncthreads();
            MARK(3);
            if (warp < N / 16) {
                const int r0 = warp * 16 + g, r1 = r0 + 8;
                const uint32_t qa[4] = {lds32(qs + r0 * DH + 2 * t), lds32(qs + r1 * DH + 2 * t),
                                        lds32(qs + r0 * DH + 2 * t + 8), lds32(qs + r1 * DH + 2 * t + 8)};
                float sc[N / 8][4];
                float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < N / 8; nt++) {
                    const __nv_bfloat16* kr = ks + (nt * 8 + g) * DH + 2 * t;
                    sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
                    mma16816(sc[nt], qa, lds32(kr), lds32(kr + 8));
                    const float4 bias = biases[nt];
                    sc[nt][0] = sc[nt][0] * (0.25f * LOG2E) + bias.x;
                    sc[nt][1] = sc[nt][1] * (0.25f * LOG2E) + bias.y;
                    sc[nt][2] = sc[nt][2] * (0.25f * LOG2E) + bias.z;
                    sc[nt][3] = sc[nt][3] * (0.25f * LOG2E) + bias.w;
                    m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                    m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
                }
                m0 = quad_max(m0);
                m1 = quad_max(m1);
                float l0 = 0.f, l1 = 0.f;
#pragma unroll
                for (int nt = 0; nt < N / 8; nt++) {
                    sc[nt][0] = exp2f(sc[nt][0] - m0);
                    sc[nt][1] = exp2f(sc[nt][1] - m0);
                    sc[nt][2] = exp2f(sc[nt][2] - m1);
                    sc[nt][3] = exp2f(sc[nt][3] - m1);
                    l0 += sc[nt][0] + sc[nt][1];
                    l1 += sc[nt][2] + sc[nt][3];
                }
                l0 = 1.f / quad_sum(l0);
                l1 = 1.f / quad_sum(l1);
                float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
                for (int kk = 0; kk < N / 16; kk++) {
                    // Score accumulators of n-tiles (2kk, 2kk+1) are exactly the A fragment of k-step kk.
                    const uint32_t pa[4] = {pack_bf2(sc[2 * kk][0], sc[2 * kk][1]),
                                            pack_bf2(sc[2 * kk][2], sc[2 * kk][3]),
                                            pack_bf2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                                            pack_bf2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
                    for (int n = 0; n < 2; n++) {
                        // Transpose both 8x8 tiles as they enter the MMA B fragment.
                        const __nv_bfloat16* vr = vs + (kk * 16 + (lane & 15)) * DH + n * 8;
                        uint32_t v0, v1;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(v0), "=r"(v1) : "r"((uint32_t)__cvta_generic_to_shared(vr)));
                        mma16816(o[n], pa, v0, v1);
                    }
                }
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    const int col = hd * DH + n * 8 + 2 * t;
                    st_bf2(xn + swz(r0, col), o[n][0] * l0, o[n][1] * l0);
                    st_bf2(xn + swz(r1, col), o[n][2] * l1, o[n][3] * l1);
                }
            }
            __syncthreads();
            MARK(4);
        }

        if (save) copy_bf16_vec8(save->attn, xn);
        // D. u += alpha_attn * proj(attn).
        gemm<8>(xn, [&](int n) { return W + W_PROJ + n * D; },
             [&](int r, int col, float v0, float v1) {
                 float2* p = reinterpret_cast<float2*>(u + swz(r, col));
                 float2 x = *p;
                 x.x += P[ALPHA_ATTN + col] * v0;
                 x.y += P[ALPHA_ATTN + col + 1] * v1;
                 *p = x;
             });
        __syncthreads();
        MARK(5);
        if (save) copy_f32_to_bf16(save->pre[2], u);

        // E. ab = norm_ffn(u).
        norm_rows(u, ab, n_ffn, nullptr);
        __syncthreads();
        MARK(6);

        // F. ReLU^2 FFN in three 64-wide hidden chunks: u += alpha_ffn * W_down[:, c] relu(W_up[c] ab)^2.
        // Hold the running residual in the down-projection owner warp across chunks.
        float2 residual[RPW];
#pragma unroll
        for (int i = 0; i < RPW; i++) {
            residual[i] = *reinterpret_cast<const float2*>(u + swz(i * 8 + g, warp * 8 + 2 * t));
        }
#pragma unroll
        for (int chunk = 0; chunk < FF / D; chunk++) {
            gemm<8>(ab, [&](int n) { return W + W_UP + (chunk * D + n) * D; },
                 [&](int r, int col, float v0, float v1) {
                     v0 = fmaxf(v0, 0.f);
                     v1 = fmaxf(v1, 0.f);
                     st_bf2(xn + swz(r, col), v0 * v0, v1 * v1);
                 });
            __syncthreads();
            if (save) copy_bf16_vec8(save->up[chunk], xn);
            MARK(7);
            gemm<8>(xn, [&](int n) { return W + W_DOWN + n * FF + chunk * 8 * D; },
                 [&](int r, int col, float v0, float v1) {
                     float2& x = residual[r >> 3];
                     x.x += P[ALPHA_FFN + col] * v0;
                     x.y += P[ALPHA_FFN + col + 1] * v1;
                     if (chunk == FF / D - 1) *reinterpret_cast<float2*>(u + swz(r, col)) = x;
                 });
            __syncthreads();
            MARK(8);
        }

        if (save) copy_f32_to_bf16(save->pre[3], u);
        // G. u_norm = norm_out(u); h += sigmoid(W_gate u_norm + b) * (u_norm - h), u_norm kept in fp32.
        norm_rows(u, ab, n_out, rinv);
        __syncthreads();
        MARK(9);
        gemm<8>(ab, [&](int n) { return W + W_GATE + n * D; },
             [&](int r, int col, float v0, float v1) {
                 const float2 uv = *reinterpret_cast<const float2*>(u + swz(r, col));
                 float2* p = reinterpret_cast<float2*>(h + swz(r, col));
                 float2 x = *p;
                 const float n0 = uv.x * rinv[r] * P[NORM_OUT + col];
                 const float n1 = uv.y * rinv[r] * P[NORM_OUT + col + 1];
                 if (save) st_bf2(save->gate + swz(r, col), v0, v1);
                 x.x += sigm(v0 + P[B_GATE + col]) * (n0 - x.x);
                 x.y += sigm(v1 + P[B_GATE + col + 1]) * (n1 - x.y);
                 *p = x;
             });
        __syncthreads();
        MARK(10);
    }

    if (train_mode) {
        for (int i = tid; i < ND; i += THREADS) result[i] = h[swz(i / D, i % D)];
        __syncthreads();
        if (!obs) return;
    }
    // Readout: [player cell, mean(registers), max(cells)] -> RMSNorm -> Linear+SiLU -> policy, value.
    float* feat = reinterpret_cast<float*>(smem + OFF_Q);  // q/k/vs are dead now
    float* z = feat + 3 * D;
    float* red = z + HID;
    float* part = red + 4;  // [4 slices][3][64] partial reductions
    {
        const int c = tid & (D - 1), sl = tid >> 6;  // 4 slices of 25 cells (+3 registers each)
        float pl = 0.f, mx = -INFINITY, rs = 0.f;
#pragma unroll 5
        for (int i = sl * 25; i < sl * 25 + 25; i++) {
            const float x = h[swz(i, c)];
            if (cells[i] & 8) pl += x;
            mx = fmaxf(mx, x);
        }
#pragma unroll
        for (int i = S + 3 * sl; i < S + 3 * sl + 3; i++) rs += h[swz(i, c)];
        part[(sl * 3 + 0) * D + c] = pl;
        part[(sl * 3 + 1) * D + c] = rs;
        part[(sl * 3 + 2) * D + c] = mx;
    }
    __syncthreads();
    if (tid < D) {
        float pl = 0.f, rs = 0.f, mx = -INFINITY;
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            pl += part[(sl * 3 + 0) * D + tid];
            rs += part[(sl * 3 + 1) * D + tid];
            mx = fmaxf(mx, part[(sl * 3 + 2) * D + tid]);
        }
        feat[tid] = pl;
        feat[D + tid] = rs * (1.f / R);
        feat[2 * D + tid] = mx;
    }
    __syncthreads();
    if (warp == 0) {
        float ss = 0.f;
        for (int k = lane; k < 3 * D; k += 32) ss += feat[k] * feat[k];
        ss = warp_sum(ss);
        if (lane == 0) red[0] = rsqrtf(ss * (1.f / (3 * D)) + EPS);
    }
    __syncthreads();
    if (tid < 3 * D) {
        if (train_mode) part[2*HID + tid] = feat[tid];
        feat[tid] *= red[0] * P[HEAD_NORM + tid];
    }
    __syncthreads();
    {   // head_fc: thread (o, half) sums 96 inputs; weights stored transposed [192][128] -> coalesced.
        const int o = tid & (HID - 1), half = tid >> 7;
        float s = 0.f;
#pragma unroll 8
        for (int k = half * 96; k < half * 96 + 96; k++) s += P[HEAD_W + k * HID + o] * feat[k];
        part[half * HID + o] = s;
    }
    __syncthreads();
    if (tid < HID) z[tid] = silu(part[tid] + part[HID + tid] + P[HEAD_B + tid]);
    __syncthreads();
    if (warp <= ACT) {
        const float* w = warp < ACT ? P + POL_W + warp * HID : P + VAL_W;
        float s = 0.f;
        for (int k = lane; k < HID; k += 32) s += w[k] * z[k];
        s = warp_sum(s);
        if (lane == 0) {
            if (warp < ACT) logits[(train_mode ? 0 : b) * ACT + warp] = s + P[POL_B + warp];
            else value[train_mode ? 0 : b] = s + P[VAL_B];
        }
    }
    if (train_mode) return;
    __nv_bfloat16* sout = state_out + (size_t)b * N * D;
    for (int i = 2 * tid; i < N * D; i += 2 * THREADS) {
        const int r = i / D, c = i % D;
        const float2 x = *reinterpret_cast<const float2*>(h + swz(r, c));
        st_bf2(sout + i, x.x, x.y);
    }
    MARK(11);
}

// Recompute a single tick's forward intermediates into L2-resident `save` from swizzled BF16 `h_in`.
__device__ void recompute_one_tick(const BF* __restrict__ h_in, const float* __restrict__ board,
                                   const float* __restrict__ P, const BF* __restrict__ W,
                                   Tick* __restrict__ save) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* u = reinterpret_cast<float*>(smem + OFF_U);
    float* h = reinterpret_cast<float*>(smem + OFF_H);
    BF* xn = reinterpret_cast<BF*>(smem + OFF_XN);
    BF* ab = reinterpret_cast<BF*>(smem + OFF_AB);
    BF* qs = reinterpret_cast<BF*>(smem + OFF_Q);
    BF* ks = reinterpret_cast<BF*>(smem + OFF_K);
    BF* vs = reinterpret_cast<BF*>(smem + OFF_V);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, c2 = 2 * lane;

    copy_bf16_to_f32(h, h_in);
    copy_bf16_vec8(save->h, h_in);
    const float2 n_dw = {P[NORM_DW + c2], P[NORM_DW + c2 + 1]};
    const float2 n_attn = {P[NORM_ATTN + c2], P[NORM_ATTN + c2 + 1]};
    const float2 n_ffn = {P[NORM_FFN + c2], P[NORM_FFN + c2 + 1]};
    const float2 n_out = {P[NORM_OUT + c2], P[NORM_OUT + c2 + 1]};
    const float2 a_dw = {P[ALPHA_DW + c2], P[ALPHA_DW + c2 + 1]};
    const float2 dw_b = {P[DW_B + c2], P[DW_B + c2 + 1]};
    float dw0[9], dw1[9];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        dw0[k] = P[DW_W + c2 * 9 + k];
        dw1[k] = P[DW_W + (c2 + 1) * 9 + k];
    }
    for (int i = warp; i < 44; i += WARPS) {
        const int r = i < 12 ? i : i < 24 ? i + 120 : ((i - 24) / 2 + 1) * 12 + (i & 1) * 11;
        st_bf2(xn + r * D + c2, 0.f, 0.f);
    }
    __syncthreads();

    // A. u = h + board; xn = norm_dw(u).
    {
        float2 uv[RPW];
        float ss[RPW];
#pragma unroll
        for (int i = 0; i < RPW; i++) {
            const int r = warp + WARPS * i;
            uv[i] = *reinterpret_cast<const float2*>(h + swz(r, c2));
            if (r < S) {
                const float2 bv = *reinterpret_cast<const float2*>(board + r * D + c2);
                uv[i].x += bv.x;
                uv[i].y += bv.y;
            }
            *reinterpret_cast<float2*>(u + swz(r, c2)) = uv[i];
            st_bf2(save->pre[0] + swz(r, c2), uv[i].x, uv[i].y);
            ss[i] = uv[i].x * uv[i].x + uv[i].y * uv[i].y;
        }
        warp_sum_rows(ss);
#pragma unroll
        for (int i = 0; i < RPW; i++) {
            const int r = warp + WARPS * i;
            const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
            if (r < S) st_bf2(xn + (r + 2 * (r / 10) + 13) * D + c2, uv[i].x * s * n_dw.x, uv[i].y * s * n_dw.y);
        }
    }
    __syncthreads();

    // B. u += alpha_dw * DWConv3x3(xn); ab = norm_attn(u).
    {
        float2 uv[RPW];
        float ss[RPW];
#pragma unroll
        for (int i = 0; i < RPW; i++) {
            const int r = warp + WARPS * i;
            uv[i] = *reinterpret_cast<const float2*>(u + swz(r, c2));
            if (r < S) {
                const int base = (r + 2 * (r / 10)) * D + c2;
                float d0 = dw_b.x, d1 = dw_b.y;
#pragma unroll
                for (int k = 0; k < 9; k++) {
                    const float2 n = ld_bf2(xn + base + (k / 3 * 12 + k % 3) * D);
                    d0 += dw0[k] * n.x;
                    d1 += dw1[k] * n.y;
                }
                uv[i].x += a_dw.x * d0;
                uv[i].y += a_dw.y * d1;
                *reinterpret_cast<float2*>(u + swz(r, c2)) = uv[i];
            }
            st_bf2(save->pre[1] + swz(r, c2), uv[i].x, uv[i].y);
            ss[i] = uv[i].x * uv[i].x + uv[i].y * uv[i].y;
        }
        warp_sum_rows(ss);
#pragma unroll
        for (int i = 0; i < RPW; i++) {
            const float s = rsqrtf(ss[i] * (1.f / D) + EPS);
            st_bf2(ab + swz(warp + WARPS * i, c2), uv[i].x * s * n_attn.x, uv[i].y * s * n_attn.y);
        }
    }
    __syncthreads();

    // C. Multi-head attention.
    for (int hd = 0; hd < NH; hd++) {
        float4 biases[N / 8];
#pragma unroll
        for (int nt = 0; nt < N / 8; nt++) {
            biases[nt] = *reinterpret_cast<const float4*>(P + BIAS +
                (((hd * 7 + (warp % 7)) * 14 + nt) * 32 + lane) * 4);
        }
        gemm<6>(ab,
             [&](int n) { return W + W_QKV + ((n >> 4) * D + hd * DH + (n & 15)) * D; },
             [&](int r, int col, float v0, float v1) {
                 const int part = col >> 4, d = col & 15;
                 st_bf2(save->qkv[part] + swz(r, hd * DH + d), v0, v1);
                 st_bf2((part == 2 ? vs : part ? ks : qs) + r * DH + d, v0, v1);
             });
        __syncthreads();
        if (tid < 2 * N) {
            const int r = tid % N, isk = tid / N;
            BF* row = (isk ? ks : qs) + r * DH;
            const float* w = P + (isk ? K_NORM : Q_NORM);
            float x[DH], ss = 0.f;
#pragma unroll
            for (int d = 0; d < DH; d += 2) {
                const float2 p = ld_bf2(row + d);
                x[d] = p.x; x[d + 1] = p.y;
                ss += p.x * p.x + p.y * p.y;
            }
            const float s = rsqrtf(ss * (1.f / DH) + EPS);
#pragma unroll
            for (int d = 0; d < DH; d += 2) st_bf2(row + d, x[d] * s * w[d], x[d + 1] * s * w[d + 1]);
        }
        __syncthreads();
        if (warp < N / 16) {
            const int r0 = warp * 16 + g, r1 = r0 + 8;
            const uint32_t qa[4] = {lds32(qs + r0 * DH + 2 * t), lds32(qs + r1 * DH + 2 * t),
                                    lds32(qs + r0 * DH + 2 * t + 8), lds32(qs + r1 * DH + 2 * t + 8)};
            float sc[N / 8][4];
            float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < N / 8; nt++) {
                const BF* kr = ks + (nt * 8 + g) * DH + 2 * t;
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
                mma16816(sc[nt], qa, lds32(kr), lds32(kr + 8));
                const float4 bias = biases[nt];
                sc[nt][0] = sc[nt][0] * (0.25f * LOG2E) + bias.x;
                sc[nt][1] = sc[nt][1] * (0.25f * LOG2E) + bias.y;
                sc[nt][2] = sc[nt][2] * (0.25f * LOG2E) + bias.z;
                sc[nt][3] = sc[nt][3] * (0.25f * LOG2E) + bias.w;
                m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            m0 = quad_max(m0); m1 = quad_max(m1);
            float l0 = 0.f, l1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < N / 8; nt++) {
                sc[nt][0] = exp2f(sc[nt][0] - m0); sc[nt][1] = exp2f(sc[nt][1] - m0);
                sc[nt][2] = exp2f(sc[nt][2] - m1); sc[nt][3] = exp2f(sc[nt][3] - m1);
                l0 += sc[nt][0] + sc[nt][1]; l1 += sc[nt][2] + sc[nt][3];
            }
            l0 = 1.f / quad_sum(l0); l1 = 1.f / quad_sum(l1);
            float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (int kk = 0; kk < N / 16; kk++) {
                const uint32_t pa[4] = {pack_bf2(sc[2 * kk][0], sc[2 * kk][1]),
                                        pack_bf2(sc[2 * kk][2], sc[2 * kk][3]),
                                        pack_bf2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                                        pack_bf2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    const BF* vr = vs + (kk * 16 + (lane & 15)) * DH + n * 8;
                    uint32_t v0, v1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(v0), "=r"(v1) : "r"((uint32_t)__cvta_generic_to_shared(vr)));
                    mma16816(o[n], pa, v0, v1);
                }
            }
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const int col = hd * DH + n * 8 + 2 * t;
                st_bf2(xn + swz(r0, col), o[n][0] * l0, o[n][1] * l0);
                st_bf2(xn + swz(r1, col), o[n][2] * l1, o[n][3] * l1);
            }
        }
        __syncthreads();
    }
    copy_bf16_vec8(save->attn, xn);

    // D. u += alpha_attn * proj(attn).
    gemm<8>(xn, [&](int n) { return W + W_PROJ + n * D; },
         [&](int r, int col, float v0, float v1) {
             float2* p = reinterpret_cast<float2*>(u + swz(r, col));
             float2 x = *p;
             x.x += P[ALPHA_ATTN + col] * v0;
             x.y += P[ALPHA_ATTN + col + 1] * v1;
             *p = x;
             st_bf2(save->pre[2] + swz(r, col), x.x, x.y);
         });
    __syncthreads();

    // E. ab = norm_ffn(u).
    norm_rows(u, ab, n_ffn, nullptr);
    __syncthreads();

    // F. ReLU^2 FFN.
    float2 residual[RPW];
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        residual[i] = *reinterpret_cast<const float2*>(u + swz(i * 8 + g, warp * 8 + 2 * t));
    }
#pragma unroll
    for (int chunk = 0; chunk < FF / D; chunk++) {
        gemm<8>(ab, [&](int n) { return W + W_UP + (chunk * D + n) * D; },
             [&](int r, int col, float v0, float v1) {
                 v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f);
                 st_bf2(xn + swz(r, col), v0 * v0, v1 * v1);
             });
        __syncthreads();
        copy_bf16_vec8(save->up[chunk], xn);
        gemm<8>(xn, [&](int n) { return W + W_DOWN + n * FF + chunk * 8 * D; },
             [&](int r, int col, float v0, float v1) {
                 float2& x = residual[r >> 3];
                 x.x += P[ALPHA_FFN + col] * v0;
                 x.y += P[ALPHA_FFN + col + 1] * v1;
                 if (chunk == FF / D - 1) {
                     *reinterpret_cast<float2*>(u + swz(r, col)) = x;
                     st_bf2(save->pre[3] + swz(r, col), x.x, x.y);
                 }
             });
        __syncthreads();
    }

    // G. gate pre-activation only (reverse_tick doesn't need h_next).
    norm_rows(u, ab, n_out, nullptr);
    __syncthreads();
    gemm<8>(ab, [&](int n) { return W + W_GATE + n * D; },
         [&](int r, int col, float v0, float v1) {
             st_bf2(save->gate + swz(r, col), v0, v1);
         });
    __syncthreads();
}

