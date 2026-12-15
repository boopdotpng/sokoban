"""CUDA SokoLoop rollout kernels and shared parameter packing.

Megakernel is inference-only. The fused PPO backward lives in recurrent.py. The trainer
re-packs its weights at the start of every rollout. Supports the default "small" config
(width 64, 4 heads, ff_mult 3, 12 registers, head_dim 128, 4 actions) on 10x10 boards.
"""
from pathlib import Path

import torch

SOURCE = Path(__file__).with_name("megakernel.cu")
SMALL = dict(width=64, heads=4, ff_mult=3, registers=12, head_dim=128, actions=4)
_ext = None


def extension():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}{'a' if major >= 9 else ''}"
        _ext = load(name=f"sokoloop_megakernel_sm{arch}", sources=[str(SOURCE)],
                    extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                    extra_cflags=["-O3"], verbose=False)
    return _ext


def supported(model):
    return all(getattr(model, k) == v for k, v in SMALL.items() if k != "actions") and model.actions == 4


def pack(model, device=None, training=False):
    """Flatten the model into (fp32 params, bf16 matmul weights) in the kernel's fixed layout."""
    b = model.block
    f = lambda t: (t if training else t.detach()).float().reshape(-1)
    # Cache each of the 16 possible cell contributions for every kernel position.
    masks = torch.arange(16, device=model.bits.device)[:, None].bitwise_and(model.bits).ne(0)
    enc = model.enc_conv.weight.float().reshape(64, 4, 9)
    lookup = (enc[None] * masks[:, None, :, None]).sum(2).permute(2, 0, 1)
    # Bias in score-fragment order [head, query tile, key tile, lane, accumulator].
    bias = b.attention_bias(10, 10, enc.device, torch.float32)
    bias = bias.view(4, 7, 2, 8, 14, 4, 2).permute(0, 1, 4, 3, 5, 2, 6)
    params = torch.cat([
        f(lookup), f(model.enc_conv.bias), f(model.enc_norm.weight), f(model.reg_init),
        f(b.norm_dw.weight), f(b.dw.weight), f(b.dw.bias), f(b.alpha_dw),
        f(b.norm_attn.weight), f(b.q_norm.weight), f(b.k_norm.weight), f(b.alpha_attn),
        f(b.norm_ffn.weight), f(b.alpha_ffn), f(b.norm_out.weight), f(b.gate.bias),
        f(model.head_norm.weight), f(model.head_fc.weight.t()), f(model.head_fc.bias),
        f(model.policy.weight), f(model.policy.bias), f(model.value.weight), f(model.value.bias),
        torch.zeros(3, device=enc.device, dtype=torch.float32),
        f(bias) * 1.4426950408889634,
    ])
    # Each lane loads its eight bf16 pairs for a 64x8 MMA tile in two uint4 reads.
    def tiles(w):
        return (w.detach().view(-1, 8, w.shape[1] // 64, 4, 2, 4, 2)
                .permute(0, 2, 1, 5, 3, 4, 6).reshape(-1))
    layers = (b.qkv, b.proj, b.w_up, b.w_down, b.gate)
    if training:
        compact_bias = torch.cat([
            torch.cat([f(b.rel_bias[h]), f(b.s2r_bias[h]), f(b.r2s_bias[h]), f(b.r2r_bias[h])])
            for h in range(4)
        ])
        params_grad_target = torch.cat([params[: -4 * 112 * 112], compact_bias])
        return params.detach().contiguous(), params_grad_target, torch.cat([f(layer.weight) for layer in layers])
    weights = torch.cat([tiles(layer.weight) for layer in layers])
    device = device or params.device
    return params.to(device).contiguous(), weights.to(device, torch.bfloat16).contiguous()


class Megakernel:
    """Callable twin of SokoLoop.step_static for inference: (obs, state, first) -> (logits, value, state)."""

    def __init__(self, model):
        if not supported(model):
            raise ValueError("megakernel supports only the default small SokoLoop (D=64, H=4, ff=3, R=12)")
        self.model = model
        self.ext = extension()
        self.refresh()

    def refresh(self):
        """Re-pack weights; call after every optimizer step that should be visible to rollouts."""
        with torch.no_grad():
            self.params, self.weights = pack(self.model)
        if self.params.numel() != self.ext.P_TOTAL or self.weights.numel() != self.ext.W_TOTAL:
            raise RuntimeError(f"parameter layout mismatch: {self.params.numel()} vs {self.ext.P_TOTAL}, "
                               f"{self.weights.numel()} vs {self.ext.W_TOTAL}")

    def __call__(self, obs, state=None, first=None, ticks=None, init_ticks=None):
        m = self.model
        b = obs.shape[0]
        if state is None:
            state = torch.empty(b, 100 + m.registers, m.width, device=obs.device, dtype=torch.bfloat16)
            first = torch.ones(b, device=obs.device, dtype=torch.bool)
        elif first is None:
            first = torch.zeros(b, device=obs.device, dtype=torch.bool)
        first = torch.as_tensor(first, device=obs.device, dtype=torch.bool)
        return self.ext.step(obs.contiguous(), state.to(torch.bfloat16).contiguous(), first.contiguous(),
                             self.params, self.weights,
                             m.ticks if ticks is None else ticks, m.init_ticks if init_ticks is None else init_ticks)
