// One fused PPO launch, plus separate forward/backward entry points for testing.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
#include "core.cuh"
#include "backward.cuh"
#include "ppo.cuh"

using Tensor = torch::Tensor;
std::vector<Tensor> run(Tensor data, Tensor boards, Tensor first, Tensor params, Tensor weights,
                        Tensor saved, int ticks, int init_ticks, bool backward) {
    TORCH_CHECK(first.dim() == 2 && first.size(0) && first.size(1) && ticks > 0 && init_ticks > 0);
    const int T = first.size(0), B = first.size(1);
    auto check = [&](const Tensor& a, int64_t n, torch::ScalarType dtype) {
        TORCH_CHECK(a.is_cuda() && a.device() == first.device() && a.scalar_type() == dtype &&
                    a.is_contiguous() && a.numel() == n, "invalid recurrent kernel input");
    };
    const int64_t M = (int64_t)T*B;
    check(first, M, torch::kBool);
    check(data, (backward ? M : B)*ND, torch::kFloat32);
    check(boards, M*S*D, torch::kFloat32);
    check(params, P_TOTAL, torch::kFloat32);
    check(weights, W_TOTAL, torch::kBFloat16);
    const int64_t bytes = M*std::max(ticks, init_ticks)*sizeof(Tick);
    auto opts = boards.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = reinterpret_cast<BF*>(weights.data_ptr<at::BFloat16>());
    if (!backward) {
        auto tape = torch::empty({bytes}, opts.dtype(torch::kUInt8));
        auto out = torch::empty({T, B, N, D}, opts);
        C10_CUDA_CHECK(cudaFuncSetAttribute(recurrent_forward, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        recurrent_forward<<<B, THREADS, SMEM, stream>>>(
            data.data_ptr<float>(), boards.data_ptr<float>(), first.data_ptr<bool>(), params.data_ptr<float>(), w,
            reinterpret_cast<Tick*>(tape.data_ptr<uint8_t>()), out.data_ptr<float>(), T, ticks, init_ticks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {out, tape};
    }
    check(saved, bytes, torch::kUInt8);
    auto dp = torch::zeros({B, DP_TOTAL}, opts), dw = torch::zeros({B, W_TOTAL}, opts);
    auto db = torch::zeros_like(boards), ds = torch::empty({B, N, D}, opts);
    auto qbuf = torch::empty({(int64_t)B * 4 * ND}, opts.dtype(torch::kBFloat16));
    C10_CUDA_CHECK(cudaFuncSetAttribute(recurrent_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    recurrent_backward<<<B, THREADS, SMEM, stream>>>(
        data.data_ptr<float>(), first.data_ptr<bool>(), params.data_ptr<float>(), w,
        reinterpret_cast<const Tick*>(saved.data_ptr<uint8_t>()),
        reinterpret_cast<BF*>(qbuf.data_ptr<at::BFloat16>()),
        dp.data_ptr<float>(), dw.data_ptr<float>(), db.data_ptr<float>(), ds.data_ptr<float>(), T, ticks, init_ticks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ds, db, dp.sum(0), dw.sum(0)};
}

std::vector<Tensor> ppo(std::vector<Tensor> inputs, int ticks, int init_ticks, double entropy, bool recompute = false) {
    TORCH_CHECK(inputs.size() == 10 && inputs[1].dim() == 2);
    int T = inputs[1].size(0), B = inputs[1].size(1);
    TORCH_CHECK(T > 0 && B > 0 && ticks > 0 && init_ticks > 0);
    int64_t M = (int64_t)T*B;
    auto ptr = [&](int i, int64_t n, auto type) {
        auto& x = inputs[i];
        TORCH_CHECK(x.is_cuda() && x.device() == inputs[0].device() && x.numel() == n && x.is_contiguous(),
                    "invalid PPO buffer ", i);
        return x.data_ptr<decltype(type)>();
    };
    auto opts = inputs[0].options().dtype(torch::kFloat32);
    int slots = std::min(B, at::cuda::getCurrentDeviceProperties()->multiProcessorCount);
    auto dp = torch::zeros({slots,DP_TOTAL}, opts), dw = torch::zeros({slots,W_TOTAL}, opts);
    auto stats = torch::empty({M,4}, opts), boards = torch::empty({slots,S,D}, opts), dboards = torch::empty({slots,S,D}, opts);
    auto carry = torch::empty({slots,ND}, opts);
    auto bf_opts = inputs[0].options().dtype(torch::kBFloat16);
    auto moves_dh = torch::empty({(int64_t)slots*T*ND}, bf_opts);
    auto qbuf = torch::empty({(int64_t)slots*4*ND}, bf_opts);
    PPO a{ptr(0,M*S,uint8_t{}), ptr(1,M,false), ptr(2,M,int64_t{}), ptr(3,M,0.f), ptr(4,M,0.f), ptr(5,M,0.f),
          ptr(6,B*ND,0.f), ptr(7,P_TOTAL,0.f),
          reinterpret_cast<BF*>(ptr(8,W_TOTAL,at::BFloat16{})), reinterpret_cast<BF*>(ptr(9,W_TOTAL,at::BFloat16{})),
          dp.data_ptr<float>(), dw.data_ptr<float>(), stats.data_ptr<float>(), B, T, ticks, init_ticks, (float)entropy};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (recompute) {
        auto du_save = torch::empty({slots,ND}, opts);
        auto h_hist = torch::empty({(int64_t)slots*T*std::max(ticks,init_ticks)*ND}, bf_opts);
        auto one_tick = torch::empty({(int64_t)slots*(int64_t)sizeof(Tick)}, inputs[0].options());
        C10_CUDA_CHECK(cudaFuncSetAttribute(ppo_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        ppo_kernel<true><<<slots,THREADS,SMEM,stream>>>(
            a, reinterpret_cast<BF*>(h_hist.data_ptr<at::BFloat16>()),
            reinterpret_cast<Tick*>(one_tick.data_ptr<uint8_t>()),
            reinterpret_cast<BF*>(moves_dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<BF*>(qbuf.data_ptr<at::BFloat16>()),
            boards.data_ptr<float>(), dboards.data_ptr<float>(), carry.data_ptr<float>(), du_save.data_ptr<float>());
    } else {
        auto tape = torch::empty({(int64_t)slots*T*std::max(ticks,init_ticks)*(int64_t)sizeof(Tick)}, inputs[0].options());
        C10_CUDA_CHECK(cudaFuncSetAttribute(ppo_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        ppo_kernel<false><<<slots,THREADS,SMEM,stream>>>(
            a, nullptr, reinterpret_cast<Tick*>(tape.data_ptr<uint8_t>()),
            reinterpret_cast<BF*>(moves_dh.data_ptr<at::BFloat16>()),
            reinterpret_cast<BF*>(qbuf.data_ptr<at::BFloat16>()),
            boards.data_ptr<float>(), dboards.data_ptr<float>(), carry.data_ptr<float>(), nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {stats.mean(0), dp.sum(0), dw.sum(0)};
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
    m.def("ppo", &ppo, py::arg("inputs"), py::arg("ticks"), py::arg("init_ticks"),
          py::arg("entropy"), py::arg("recompute") = false);
}
