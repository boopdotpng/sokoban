// Reverse mode for one board. Each CTA accumulates one private set of parameter
// gradients over every move and tick. The only cross-CTA sum is after BPTT.
__device__ __forceinline__ void trans2(uint32_t (&v)[2], const BF* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(v[0]), "=r"(v[1]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

// Reduce 8 warps' float2[32] channel partials in SMEM (2 KB) and apply one non-atomic float2 add.
__device__ __forceinline__ void add_chan_grad(float* dst, float2 v, void* scratch) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float2* s = reinterpret_cast<float2*>(scratch);
    s[warp * 32 + lane] = v;
    __syncthreads();
    if (warp == 0) {
        float2 sum = s[lane];
#pragma unroll
        for (int w = 1; w < WARPS; w++) {
            float2 x = s[w * 32 + lane];
            sum.x += x.x;
            sum.y += x.y;
        }
        float2* out = reinterpret_cast<float2*>(dst + 2 * lane);
        float2 cur = *out;
        *out = make_float2(cur.x + sum.x, cur.y + sum.y);
    }
    __syncthreads();
}

// dW[64,64] += dy.T @ x. Each warp owns eight input columns; float2 vectorized global RMW.
__device__ void weight_grad(const BF* dy, const BF* x, float* dw, int stride = D) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float acc[4][4] = {};
#pragma unroll
    for (int k = 0; k < N; k += 16) {
        uint32_t b[2];
        trans2(b, x + swz(k + (lane & 15), warp * 8));
#pragma unroll
        for (int m = 0; m < 4; m++) {
            uint32_t a[4];
            const BF* p = dy + swz(k + (lane & 7) + (lane >> 4) * 8, m * 16 + (lane & 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"((uint32_t)__cvta_generic_to_shared(p)));
            mma16816(acc[m], a, b[0], b[1]);
        }
    }
    const int col = warp * 8 + (lane & 3) * 2;
    const int r_off = lane >> 2;
#pragma unroll
    for (int m = 0; m < 4; m++) {
        float2* p0 = reinterpret_cast<float2*>(dw + (16 * m + r_off) * stride + col);
        float2* p1 = reinterpret_cast<float2*>(dw + (16 * m + r_off + 8) * stride + col);
        float2 a0 = *p0, a1 = *p1;
        *p0 = make_float2(a0.x + acc[m][0], a0.y + acc[m][1]);
        *p1 = make_float2(a1.x + acc[m][2], a1.y + acc[m][3]);
    }
}

__device__ void input_grad(const BF* dy, const BF* wt, float* dx, bool add = false) {
    gemm<8>(dy, [&](int n) { return wt + n * D; },
        [&](int r, int col, float v0, float v1) {
            float2* dst = reinterpret_cast<float2*>(dx + swz(r, col));
            float2 a = add ? *dst : make_float2(0.f, 0.f);
            *dst = make_float2(a.x + v0, a.y + v1);
        });
    __syncthreads();
}

// Warp owns 16 query rows. Recompute softmax, pad prob/ds to STR=120 and q/k to STR_DH=24
// for conflict-free ldmatrix, compute compact tied bias grads with zero atomics from SMEM ds.
// Reads s.qkv (read-only) and d_attn_in (L2), writes dq/dk/dv into dqkv_out (L2, never HBM tape).
__device__ void attention_grad(const Tick& s, const BF* d_attn_in, BF* dqkv_out, BF* tmp, const float* p, float* dp) {
    constexpr int STR = 120;   // 240 B/row = 60 banks -> 0 bank conflicts on ldmatrix(.trans)
    constexpr int STR_QK = 24; // 48 B/row  = 12 banks -> 0 bank conflicts on q/k loads
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    BF *q = tmp, *k = q + N*STR_QK, *v = k + N*STR_QK, *dout = v + N*DH;
    BF *prob = dout + N*DH, *ds = prob + N*STR;
    float* qk_red = reinterpret_cast<float*>(v);  // v is dead before dQ/dK/dV writes qk_red (896 B <= 3584 B)
    for (int head = 0; head < NH; head++) {
        const int off = head * DH;
        // Q/K RMS normalization, two rows per quad at a time.
        for (int r = tid / 4; r < N; r += THREADS/4) {
            float2 a[2][2];
            for (int j = 0; j < 2; j++) {
                int d = 2*t + 8*j, i = swz(r, off + d);
                a[0][j] = ld_bf2(s.qkv[0] + i);
                a[1][j] = ld_bf2(s.qkv[1] + i);
                auto idx = r*DH + d;
                *reinterpret_cast<uint32_t*>(v + idx) = lds32(s.qkv[2] + i);
                *reinterpret_cast<uint32_t*>(dout + idx) = lds32(d_attn_in + i);
            }
            for (int z = 0; z < 2; z++) {
                float ss = 0;
                for (auto x : a[z]) ss += x.x*x.x + x.y*x.y;
                float inv = rsqrtf(quad_sum(ss)/DH + EPS);
                for (int j = 0; j < 2; j++) {
                    int d = 2*t + 8*j, w = (z ? K_NORM : Q_NORM) + d;
                    st_bf2((z ? k : q) + r*STR_QK + d, a[z][j].x*inv*p[w], a[z][j].y*inv*p[w+1]);
                }
            }
        }
        __syncthreads();
        const int row = warp*16 + g;
        if (warp < 7) {
            uint32_t qa[4], da[4];
            load_a(qa, q + (warp * 16 + (lane & 15))*STR_QK + (lane >> 4)*8);
            load_a(da, dout + (warp * 16 + (lane & 15))*DH + (lane >> 4)*8);
            float score[14][4] = {}, grad[14][4] = {};
            float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {}, dot[2] = {};
#pragma unroll
            for (int n = 0; n < 14; n++) {
                int jk = (n*8 + g)*STR_QK + 2*t;
                int jv = (n*8 + g)*DH + 2*t;
                mma16816(score[n], qa, lds32(k+jk), lds32(k+jk+8));
                mma16816(grad[n], da, lds32(v+jv), lds32(v+jv+8));
                const float4 bv = *reinterpret_cast<const float4*>(
                    p + BIAS + (((head*7 + warp)*14 + n)*32 + lane)*4);
                float z0 = score[n][0] * (0.25f*LOG2E) + bv.x;
                float z1 = score[n][1] * (0.25f*LOG2E) + bv.y;
                float z2 = score[n][2] * (0.25f*LOG2E) + bv.z;
                float z3 = score[n][3] * (0.25f*LOG2E) + bv.w;
                score[n][0] = z0; score[n][1] = z1; score[n][2] = z2; score[n][3] = z3;
                mx[0] = fmaxf(mx[0], fmaxf(z0, z1));
                mx[1] = fmaxf(mx[1], fmaxf(z2, z3));
            }
            mx[0] = quad_max(mx[0]);
            mx[1] = quad_max(mx[1]);
#pragma unroll
            for (int n = 0; n < 14; n++)
                for (int a = 0; a < 4; a++) {
                    float e = exp2f(score[n][a] - mx[a >> 1]);
                    score[n][a] = e;
                    sum[a >> 1] += e;
                    dot[a >> 1] += e*grad[n][a];
                }
            for (int a = 0; a < 2; a++) {
                sum[a] = 1.f / quad_sum(sum[a]);
                dot[a] = quad_sum(dot[a])*sum[a];
            }
            const int r0 = row, r1 = row + 8;
#pragma unroll
            for (int n = 0; n < 14; n++) {
                const int c0 = n*8 + 2*t;
                float pr0 = score[n][0]*sum[0], pr1 = score[n][1]*sum[0];
                float pr2 = score[n][2]*sum[1], pr3 = score[n][3]*sum[1];
                float dz0 = pr0*(grad[n][0] - dot[0]), dz1 = pr1*(grad[n][1] - dot[0]);
                float dz2 = pr2*(grad[n][2] - dot[1]), dz3 = pr3*(grad[n][3] - dot[1]);
                st_bf2(prob + r0*STR + c0, pr0, pr1);
                st_bf2(prob + r1*STR + c0, pr2, pr3);
                st_bf2(ds + r0*STR + c0, dz0*0.25f, dz1*0.25f);
                st_bf2(ds + r1*STR + c0, dz2*0.25f, dz3*0.25f);
            }
        }
        __syncthreads();
        // Zero-atomic compact bias gradient reduction directly from SMEM ds (all 256 threads!).
        float* dp_bias = dp + BIAS + head * BIAS_COMPACT_HEAD;
        for (int bi = tid; bi < BIAS_COMPACT_HEAD; bi += THREADS) {
            float acc = 0.f;
            if (bi < REL_N) {
                int dy = bi / 19 - 9, dx = bi % 19 - 9;
                int y0 = dy > 0 ? dy : 0, y1 = dy < 0 ? 9 + dy : 9;
                int x0 = dx > 0 ? dx : 0, x1 = dx < 0 ? 9 + dx : 9;
                for (int y = y0; y <= y1; y++) {
                    int rbase = y * 10, cbase = (y - dy) * 10 - dx;
                    for (int x = x0; x <= x1; x++)
                        acc += __bfloat162float(ds[(rbase + x)*STR + (cbase + x)]);
                }
            } else if (bi < REL_N + R) {
                int c = S + (bi - REL_N);
                for (int r = 0; r < S; r++) acc += __bfloat162float(ds[r*STR + c]);
            } else if (bi < REL_N + 2*R) {
                int r = S + (bi - REL_N - R);
                const BF* rowp = ds + r*STR;
                for (int c = 0; c < S; c += 2) {
                    float2 v2 = ld_bf2(rowp + c);
                    acc += v2.x + v2.y;
                }
            } else {
                int rem = bi - (REL_N + 2*R);
                acc = __bfloat162float(ds[(S + rem/R)*STR + (S + rem%R)]);
            }
            dp_bias[bi] += 4.f * acc;
        }
        if (warp < 7) {
            float c[3][2][4] = {};
#pragma unroll
            for (int j = 0; j < N; j += 16) {
                uint32_t a[3][4];
                load_a(a[0], ds + (warp*16 + (lane&15))*STR + j + (lane >> 4)*8);
                int idx = (j + (lane&7) + (lane >> 4)*8)*STR + warp*16 + (lane & 8);
                for (int z = 1; z < 3; z++) {
                    BF* src = (z == 1 ? ds : prob) + idx;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a[z][0]), "=r"(a[z][1]), "=r"(a[z][2]), "=r"(a[z][3])
                                 : "r"((uint32_t)__cvta_generic_to_shared(src)));
                }
                for (int m = 0; m < 2; m++) {
                    uint32_t b0[2], b1[2], b2[2];
                    int r_b = j + (lane & 15);
                    trans2(b0, k + r_b*STR_QK + m*8);
                    trans2(b1, q + r_b*STR_QK + m*8);
                    trans2(b2, dout + r_b*DH + m*8);
                    mma16816(c[0][m], a[0], b0[0], b0[1]);
                    mma16816(c[1][m], a[1], b1[0], b1[1]);
                    mma16816(c[2][m], a[2], b2[0], b2[1]);
                }
            }
            for (int z = 0; z < 3; z++) {
                float dg[4] = {};
                const float2 nw0 = z < 2 ? make_float2(p[(z ? K_NORM : Q_NORM) + 2*t], p[(z ? K_NORM : Q_NORM) + 2*t + 1]) : make_float2(0.f, 0.f);
                const float2 nw1 = z < 2 ? make_float2(p[(z ? K_NORM : Q_NORM) + 2*t + 8], p[(z ? K_NORM : Q_NORM) + 2*t + 9]) : make_float2(0.f, 0.f);
                for (int a = 0; a < 2; a++) {
                    int r = row + 8*a;
                    float dx0 = c[z][0][2*a], dx1 = c[z][0][2*a + 1];
                    float dx2 = c[z][1][2*a], dx3 = c[z][1][2*a + 1];
                    if (z < 2) {
                        float2 xv0 = ld_bf2(s.qkv[z] + swz(r, off + 2*t));
                        float2 xv1 = ld_bf2(s.qkv[z] + swz(r, off + 2*t + 8));
                        float ss = xv0.x*xv0.x + xv0.y*xv0.y + xv1.x*xv1.x + xv1.y*xv1.y;
                        float inv = rsqrtf(quad_sum(ss)/DH + EPS);
                        dg[0] += dx0*xv0.x*inv; dg[1] += dx1*xv0.y*inv;
                        dg[2] += dx2*xv1.x*inv; dg[3] += dx3*xv1.y*inv;
                        float wdx0 = dx0*nw0.x, wdx1 = dx1*nw0.y, wdx2 = dx2*nw1.x, wdx3 = dx3*nw1.y;
                        float dot = quad_sum(wdx0*xv0.x + wdx1*xv0.y + wdx2*xv1.x + wdx3*xv1.y)*inv*inv/DH;
                        dx0 = inv*(wdx0 - xv0.x*dot); dx1 = inv*(wdx1 - xv0.y*dot);
                        dx2 = inv*(wdx2 - xv1.x*dot); dx3 = inv*(wdx3 - xv1.y*dot);
                    }
                    st_bf2(dqkv_out + z * ND + swz(r, off + 2*t), dx0, dx1);
                    st_bf2(dqkv_out + z * ND + swz(r, off + 2*t + 8), dx2, dx3);
                }
                if (z < 2) for (int j = 0; j < 4; j++) {
                    float a = dg[j];
                    for (int o = 16; o >= 4; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (!g) qk_red[warp * 2*DH + z*DH + 2*t + (j/2)*8 + (j&1)] = a;
                }
            }
        }
        __syncthreads();
        if (tid < 2 * DH) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 7; w++) sum += qk_red[w * 2*DH + tid];
            if (tid < DH) dp[Q_NORM + tid] += sum;
            else dp[K_NORM + tid - DH] += sum;
        }
        __syncthreads();
    }
}

__device__ void normalize(const BF* u, const float* w, BF* x) {
    norm_rows_bf(u, x, make_float2(w[2*(threadIdx.x&31)], w[2*(threadIdx.x&31)+1]));
    __syncthreads();
}

// Backprop through RMSNorm with overlapped warp_sum_rows across all 14 rows (zero global atomics).
__device__ void norm_grad(const BF* u, const float* w, float* dw, const float* dx,
                          float* du, bool add, void* scratch, int rows = N) {
    const int warp = threadIdx.x >> 5, c = (threadIdx.x & 31)*2;
    const float2 wv = {w[c], w[c+1]};
    float2 av[RPW], dv[RPW];
    float ss[RPW], dt[RPW];
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        int r = warp + j * WARPS;
        if (r < rows) {
            int i = swz(r, c);
            av[j] = ld_bf2(u + i);
            dv[j] = *reinterpret_cast<const float2*>(dx + i);
            ss[j] = av[j].x*av[j].x + av[j].y*av[j].y;
            dt[j] = av[j].x*(dv[j].x*wv.x) + av[j].y*(dv[j].y*wv.y);
        } else {
            av[j] = make_float2(0.f, 0.f);
            dv[j] = make_float2(0.f, 0.f);
            ss[j] = 0.f; dt[j] = 0.f;
        }
    }
    warp_sum_rows(ss);
    warp_sum_rows(dt);
    float2 grad = {};
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        int r = warp + j * WARPS;
        if (r >= rows) continue;
        int i = swz(r, c);
        float inv = rsqrtf(ss[j]*(1.f/D) + EPS);
        grad.x += dv[j].x*av[j].x*inv;
        grad.y += dv[j].y*av[j].y*inv;
        float dot = dt[j]*inv*inv*(1.f/D);
        float gx = inv*(dv[j].x*wv.x - av[j].x*dot);
        float gy = inv*(dv[j].y*wv.y - av[j].y*dot);
        float2* out = reinterpret_cast<float2*>(du + i);
        if (add) {
            float2 cur = *out;
            *out = make_float2(cur.x + gx, cur.y + gy);
        } else {
            *out = make_float2(gx, gy);
        }
    }
    add_chan_grad(dw, grad, scratch);
}

__device__ void scale_grad_diff(const float* du, const BF* pre_before, const BF* pre_after,
                                const float* alpha, float* dalpha, BF* dy, void* scratch, int rows = N) {
    const int c = 2*(threadIdx.x & 31);
    const float2 av = {alpha[c], alpha[c+1]};
    const float inv0 = fabsf(av.x) > 1e-6f ? (1.f / av.x) : 0.f;
    const float inv1 = fabsf(av.y) > 1e-6f ? (1.f / av.y) : 0.f;
    float2 d = {};
    for (int r = threadIdx.x >> 5; r < rows; r += WARPS) {
        int i = swz(r, c);
        float2 b0 = ld_bf2(pre_before + i), b1 = ld_bf2(pre_after + i);
        d.x += du[i] * (b1.x - b0.x) * inv0;
        d.y += du[i+1] * (b1.y - b0.y) * inv1;
        st_bf2(dy + i, du[i] * av.x, du[i+1] * av.y);
    }
    add_chan_grad(dalpha, d, scratch);
}

__device__ void depth_grad(const BF* x, const BF* dy, float* dx, const float* p, float* dp, void* scratch) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = 2*lane;
    float dw0[9], dw1[9];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        dw0[k] = p[DW_W + c*9 + k];
        dw1[k] = p[DW_W + (c+1)*9 + k];
    }
    float2 gw[9] = {}, db = {};
    for (int r = warp; r < S; r += WARPS) {
        int i = swz(r,c);
        float2 a = ld_bf2(x+i), sum = {}, d = ld_bf2(dy+i);
        db.x += d.x; db.y += d.y;
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int row = r/10 + 1 - k/3, col = r%10 + 1 - k%3;
            if ((unsigned)row >= 10 || (unsigned)col >= 10) continue;
            float2 b = ld_bf2(dy + swz(row*10+col,c));
            gw[k].x += b.x*a.x;
            gw[k].y += b.y*a.y;
            sum.x += b.x*dw0[k];
            sum.y += b.y*dw1[k];
        }
        *reinterpret_cast<float2*>(dx+i) = sum;
    }
    // Batch-reduce db + gw[0..3] (5 * 2 KB = 10 KB in scratch), then gw[4..8] (5 * 2 KB = 10 KB).
    float2* red = reinterpret_cast<float2*>(scratch);
    red[(0 * WARPS + warp) * 32 + lane] = db;
#pragma unroll
    for (int k = 0; k < 4; k++) red[((k + 1) * WARPS + warp) * 32 + lane] = gw[k];
    __syncthreads();
    if (warp < 5) {
        float2 sum = red[(warp * WARPS) * 32 + lane];
#pragma unroll
        for (int w = 1; w < WARPS; w++) {
            float2 v = red[(warp * WARPS + w) * 32 + lane];
            sum.x += v.x; sum.y += v.y;
        }
        if (warp == 0) {
            float2* out = reinterpret_cast<float2*>(dp + DW_B + c);
            float2 cur = *out;
            *out = make_float2(cur.x + sum.x, cur.y + sum.y);
        } else {
            int k = warp - 1;
            dp[DW_W + c*9 + k] += sum.x;
            dp[DW_W + (c+1)*9 + k] += sum.y;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 5; k++) red[(k * WARPS + warp) * 32 + lane] = gw[k + 4];
    __syncthreads();
    if (warp < 5) {
        float2 sum = red[(warp * WARPS) * 32 + lane];
#pragma unroll
        for (int w = 1; w < WARPS; w++) {
            float2 v = red[(warp * WARPS + w) * 32 + lane];
            sum.x += v.x; sum.y += v.y;
        }
        int k = warp + 4;
        dp[DW_W + c*9 + k] += sum.x;
        dp[DW_W + (c+1)*9 + k] += sum.y;
    }
    __syncthreads();
}

// Iterate in reverse time. `s` is strictly read-only; L2-resident `qkv_scratch` ([4][ND] BF16)
// holds d_attn and dq/dk/dv so zero writes ever bounce back to the HBM tape.
__device__ void reverse_tick(const Tick& s, const float* p, const BF* wt, float* dp, float* dw,
                             float* du, float* dx, BF* x, BF* dy, BF* temp, float* dboard, BF* qkv_scratch) {
    const int tid = threadIdx.x, warp = tid >> 5, c = (tid & 31)*2;
    float2 skip[RPW], db = {};
    // Fused norm_out(s.pre[3]) -> x + gate backward (single read of s.pre[3], overlapped warp_sum_rows).
    {
        const float2 n_out = {p[NORM_OUT + c], p[NORM_OUT + c + 1]};
        const float2 bg = {p[B_GATE + c], p[B_GATE + c + 1]};
        float2 uv[RPW];
        float ss[RPW];
#pragma unroll
        for (int j = 0; j < RPW; j++) {
            int i = swz(warp + j*WARPS, c);
            uv[j] = ld_bf2(s.pre[3] + i);
            ss[j] = uv[j].x*uv[j].x + uv[j].y*uv[j].y;
        }
        warp_sum_rows(ss);
#pragma unroll
        for (int j = 0; j < RPW; j++) {
            int i = swz(warp + j*WARPS, c);
            float inv = rsqrtf(ss[j]*(1.f/D) + EPS);
            float x0 = uv[j].x*inv*n_out.x, x1 = uv[j].y*inv*n_out.y;
            st_bf2(x + i, x0, x1);
            float2 v = ld_bf2(s.gate + i);
            float2 hv = ld_bf2(s.h + i);
            float g0 = sigm(v.x + bg.x), g1 = sigm(v.y + bg.y);
            float d0 = du[i], d1 = du[i+1];
            skip[j] = make_float2(d0*(1.f - g0), d1*(1.f - g1));
            du[i] = d0*g0; du[i+1] = d1*g1;
            d0 *= (x0 - hv.x)*g0*(1.f - g0);
            d1 *= (x1 - hv.y)*g1*(1.f - g1);
            st_bf2(dy + i, d0, d1);
            db.x += d0; db.y += d1;
        }
    }
    add_chan_grad(dp + B_GATE, db, temp);
    weight_grad(dy, x, dw + W_GATE);
    input_grad(dy, wt + W_GATE, dx);
    for (int i = tid; i < ND; i += THREADS) dx[i] += du[i];
    __syncthreads();
    norm_grad(s.pre[3], p + NORM_OUT, dp + NORM_OUT, dx, du, false, temp);

    scale_grad_diff(du, s.pre[2], s.pre[3], p + ALPHA_FFN, dp + ALPHA_FFN, dy, temp);
    // Hoist norm_ffn(s.pre[2]) -> x ONCE across all 3 FFN chunks.
    normalize(s.pre[2], p + NORM_FFN, x);
    for (int ch = 0; ch < 3; ch++) {
        copy_bf16_vec8(temp, s.up[ch]);  // s.up[ch] already holds relu(W_up x)^2!
        __syncthreads();
        weight_grad(dy, temp, dw + W_DOWN + ch*D, FF);
        __syncthreads();
        gemm<8>(dy, [&](int n) { return wt + W_DOWN + ch*D*D + n*D; },
            [&](int r, int col, float a, float b) {
                int i = swz(r, col);
                float2 h2 = ld_bf2(s.up[ch] + i);
                st_bf2(temp + i, 2.f * sqrtf(fmaxf(h2.x, 0.f)) * a, 2.f * sqrtf(fmaxf(h2.y, 0.f)) * b);
            });
        __syncthreads();
        weight_grad(temp, x, dw + W_UP + ch*D*D);
        input_grad(temp, wt + W_UP + ch*D*D, dx, ch != 0);
    }
    norm_grad(s.pre[2], p + NORM_FFN, dp + NORM_FFN, dx, du, true, temp);

    scale_grad_diff(du, s.pre[1], s.pre[2], p + ALPHA_ATTN, dp + ALPHA_ATTN, dy, temp);
    copy_bf16_vec8(x, s.attn);
    __syncthreads();
    weight_grad(dy, x, dw + W_PROJ);
    input_grad(dy, wt + W_PROJ, dx);
    BF* d_attn = qkv_scratch;
    BF* dqkv = qkv_scratch + ND;
    copy_f32_to_bf16(d_attn, dx);
    __syncthreads();
    attention_grad(s, d_attn, dqkv, reinterpret_cast<BF*>(dx), p, dp);
    normalize(s.pre[1], p + NORM_ATTN, x);
    for (int j = 0; j < 3; j++) {
        copy_bf16_vec8(dy, dqkv + j * ND);
        __syncthreads();
        weight_grad(dy, x, dw + W_QKV + j*D*D);
        input_grad(dy, wt + W_QKV + j*D*D, dx, j != 0);
    }
    norm_grad(s.pre[1], p + NORM_ATTN, dp + NORM_ATTN, dx, du, true, temp);
    scale_grad_diff(du, s.pre[0], s.pre[1], p + ALPHA_DW, dp + ALPHA_DW, dy, temp, S);
    normalize(s.pre[0], p + NORM_DW, x);
    depth_grad(x, dy, dx, p, dp, temp);
    norm_grad(s.pre[0], p + NORM_DW, dp + NORM_DW, dx, du, true, temp, S);
#pragma unroll
    for (int j = 0; j < RPW; j++) {
        int r = warp + j*WARPS, i = swz(r,c);
        if (r < S) {
            dboard[r*D+c] += du[i];
            dboard[r*D+c+1] += du[i+1];
        }
        du[i] += skip[j].x;
        du[i+1] += skip[j].y;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(THREADS, 1)
recurrent_forward(const float* state, float* boards, const bool* first, const float* p, const BF* w,
                  Tick* tape, float* outputs, int steps, int ticks, int init_ticks) {
    const int b = blockIdx.x, batch = gridDim.x;
    const float* carry = state + b*ND;
    for (int t = 0; t < steps; t++) {
        int i = t*batch + b;
        float* next = outputs + i*ND;
        run_move(nullptr, nullptr, first[i], p, w, boards+t*batch*S*D, nullptr, nullptr, nullptr,
                 ticks, init_ticks, tape+(size_t)i*max(ticks,init_ticks), carry, next);
        carry = next;
    }
}

__global__ void __launch_bounds__(THREADS, 1)
recurrent_backward(const float* grad, const bool* first, const float* p, const BF* wt, const Tick* tape,
                   BF* qkv_scratch, float* grad_p, float* grad_w, float* dboard, float* dstate, int steps, int ticks, int init_ticks) {
    extern __shared__ __align__(16) unsigned char smem[];
    float *du = reinterpret_cast<float*>(smem), *dx = du+ND;
    BF *x = reinterpret_cast<BF*>(dx+ND), *dy = x+ND, *temp = dy+ND;
    static_assert(14*ND <= SMEM && 4*ND + 2*(2*N*24 + 2*N*DH + 2*N*120) <= SMEM);
    const int tid = threadIdx.x, b = blockIdx.x, batch = gridDim.x;
    float* dp = grad_p + b*DP_TOTAL;
    float* dw = grad_w + b*W_TOTAL;
    BF* qbuf = qkv_scratch + (size_t)b * 4 * ND;
    for (int j = tid; j < ND; j += THREADS) du[j] = 0.f;
    __syncthreads();
    for (int t = steps - 1; t >= 0; t--) {
        int i = t*batch+b;
        for (int j = tid; j < ND; j += THREADS) du[swz(j/D,j%D)] += grad[i*ND+j];
        __syncthreads();
        const bool reset = first[i];
        for (int k = (reset ? init_ticks : ticks) - 1; k >= 0; k--)
            reverse_tick(tape[(size_t)i*max(ticks,init_ticks)+k], p, wt, dp, dw,
                         du, dx, x, dy, temp, dboard+i*S*D, qbuf);
        if (reset) {
            for (int j = tid; j < ND; j += THREADS) {
                int a = swz(j/D,j%D);
                if (j >= S*D) dp[REG_INIT + j-S*D] += du[a];
                du[a] = 0.f;
            }
            __syncthreads();
        }
    }
    for (int j = tid; j < ND; j += THREADS) dstate[b*ND+j] = du[swz(j/D,j%D)];
}
