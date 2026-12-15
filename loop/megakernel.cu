// SokoLoop "small" (D=64, H=4, ff=3, R=12, head=128) rollout megakernels.
//
// One CTA = one board. A single launch runs, per board:
//   encoder -> state reset (first[b]) -> T = first ? init_ticks : ticks weight-tied ticks -> readout,
// with the whole [112, 64] recurrent state held in shared memory as fp32 across every tick.
// All matmuls - QKV, QK^T, PV, proj, FFN up/down, gate - are bf16 mma.sync.m16n8k16 tensor-core ops
// with fp32 accumulation. Attention is FlashAttention-2 style: one warp owns 16 query rows, the
// [16, 112] score tile lives in registers, softmax runs on the accumulators, and the probabilities are
// re-used in place as the A operand of PV. Norms, depthwise conv and the readout run on CUDA cores.
//
// Consumer Blackwell (sm_120) allows 99 KB of shared memory per CTA, so the encoded board (constant
// across ticks) lives in an L2-resident global scratch buffer instead of shared memory.
//
// Reference: loop/model.py (SokoLoop.step_static). Parity + speed: loop/check_megakernel.py.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

#include "core.cuh"

__global__ void __launch_bounds__(THREADS, 1)
soko_loop_step(const uint8_t* __restrict__ obs, const __nv_bfloat16* __restrict__ state_in,
               const bool* __restrict__ first, const float* __restrict__ P, const __nv_bfloat16* __restrict__ W,
               float* __restrict__ board_buf, float* __restrict__ logits, float* __restrict__ value,
               __nv_bfloat16* __restrict__ state_out, int ticks, int init_ticks) {
    run_move(obs, state_in, first[blockIdx.x], P, W, board_buf, logits, value, state_out, ticks, init_ticks);
}

#include "rollout.cuh"

void prepare_levels(torch::Tensor levels) {
    TORCH_CHECK(levels.is_cuda() && levels.scalar_type() == torch::kUInt8 && levels.is_contiguous() &&
                levels.dim() == 2 && levels.size(1) == S && levels.size(0) > 0, "invalid level bank");
    const int count = levels.size(0);
    mark_dead<<<(count + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(levels.data_ptr<uint8_t>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rollout(std::vector<torch::Tensor> buffers, int ticks, int init_ticks, bool stop_dead, double penalty) {
    TORCH_CHECK(buffers.size() == 19, "invalid rollout buffers");
    const int B = buffers[5].size(0), T = buffers[4].size(0);
    const int limit = buffers[7].size(0), count = buffers[0].size(0);
    TORCH_CHECK(B > 0 && T > 0 && count > 0 && limit > 0 && ticks > 0 && init_ticks > 0, "invalid rollout size");
    const int64_t M = (int64_t)B * T;
    auto device = buffers[0].device();
    auto ptr = [&](int i, int64_t size, auto type) {
        const auto& x = buffers[i];
        TORCH_CHECK(x.is_cuda() && x.device() == device && x.is_contiguous() && x.numel() == size,
                    "invalid rollout buffer ", i);
        return x.data_ptr<decltype(type)>();
    };
    auto bf = [&](int i, int64_t size) {
        return reinterpret_cast<__nv_bfloat16*>(ptr(i, size, at::BFloat16{}));
    };
    Game game{ptr(0, count * S, uint8_t{}), ptr(1, 8*S, uint8_t{}), ptr(2, 8*ACT, uint8_t{}),
              ptr(3, M*ACT, 0.f), ptr(4, M, 0), ptr(5, 4*B, 0), ptr(6, B, 0.f), ptr(7, limit*B, uint8_t{}),
              ptr(8, (M+B)*S, uint8_t{}), ptr(9, M*S, uint8_t{}), bf(10, M*N*D), ptr(11, M*9, 0.f),
              T, limit, count, stop_dead, (float)penalty};
    C10_CUDA_CHECK(cudaFuncSetAttribute(rollout_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    rollout_kernel<<<B, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        game, bf(12, B*N*D), ptr(13, P_TOTAL, 0.f), bf(14, W_TOTAL), ptr(15, B*S*D, 0.f),
        ptr(16, B*ACT, 0.f), ptr(17, M, 0.f), bf(18, B*N*D), ticks, init_ticks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> step(torch::Tensor obs, torch::Tensor state, torch::Tensor first,
                                torch::Tensor params, torch::Tensor weights, int64_t ticks, int64_t init_ticks) {
    TORCH_CHECK(obs.is_cuda() && obs.scalar_type() == torch::kUInt8 && obs.is_contiguous(), "obs: contiguous cuda uint8");
    TORCH_CHECK(obs.dim() == 3 && obs.size(1) == 10 && obs.size(2) == 10, "obs must be [B, 10, 10]");
    const int64_t B = obs.size(0);
    TORCH_CHECK(state.is_cuda() && state.scalar_type() == torch::kBFloat16 && state.is_contiguous() &&
                state.dim() == 3 && state.size(0) == B && state.size(1) == N && state.size(2) == D,
                "state: contiguous cuda bf16 [B, 112, 64]");
    TORCH_CHECK(first.is_cuda() && first.scalar_type() == torch::kBool && first.numel() == B && first.is_contiguous(),
                "first: contiguous cuda bool [B]");
    TORCH_CHECK(params.is_cuda() && params.scalar_type() == torch::kFloat32 && params.numel() == P_TOTAL &&
                params.is_contiguous(), "params: packed fp32 block");
    TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == torch::kBFloat16 && weights.numel() == W_TOTAL &&
                weights.is_contiguous(), "weights: packed bf16 block");
    TORCH_CHECK(ticks >= 1 && init_ticks >= 1, "each move needs at least one tick");
    auto f32 = obs.options().dtype(torch::kFloat32);
    auto logits = torch::empty({B, ACT}, f32);
    auto value = torch::empty({B}, f32);
    auto state_out = torch::empty_like(state);
    auto board = torch::empty({B, S, D}, f32);
    if (B == 0) return {logits, value, state_out};
    static bool configured = false;
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(soko_loop_step, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        configured = true;
    }
    soko_loop_step<<<B, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        obs.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(state.data_ptr<at::BFloat16>()),
        first.data_ptr<bool>(), params.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()), board.data_ptr<float>(),
        logits.data_ptr<float>(), value.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(state_out.data_ptr<at::BFloat16>()), (int)ticks, (int)init_ticks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {logits, value, state_out};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef SOKO_PROFILE
    m.def("profile", []() {
        unsigned long long host[16];
        C10_CUDA_CHECK(cudaMemcpyFromSymbol(host, g_prof, sizeof(host)));
        const unsigned long long zero[16] = {};
        C10_CUDA_CHECK(cudaMemcpyToSymbol(g_prof, zero, sizeof(zero)));
        return std::vector<unsigned long long>(host, host + 16);
    });
#endif
    m.def("prepare_levels", &prepare_levels);
    m.def("rollout", &rollout);
    m.def("step", &step, "SokoLoop single-move megakernel: (logits, value, state_out)");
    m.attr("P_TOTAL") = P_TOTAL;
    m.attr("W_TOTAL") = W_TOTAL;
    m.attr("SMEM") = SMEM;
}
