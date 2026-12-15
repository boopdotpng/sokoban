"""Training attention for SokoLoop small. Each program handles one complete board/head."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attention(Q, K, V, Bias, Out, DO, DQ, DK, DV, DB,
               stride_q: tl.constexpr, stride_k: tl.constexpr, stride_v: tl.constexpr,
               backward: tl.constexpr):
    bh = tl.program_id(0)
    head = bh % 4
    i = tl.arange(0, 128)
    d = tl.arange(0, 16)
    valid = i[:, None] < 112
    rows = (bh // 4 * 112 + i)[:, None]
    cols = head * 16 + d[None, :]
    q = tl.load(Q + rows * stride_q + cols, valid, 0.)
    k = tl.load(K + rows * stride_k + cols, valid, 0.)
    v = tl.load(V + rows * stride_v + cols, valid, 0.)
    ij = i[:, None] * 112 + i[None, :]
    mask = valid & (i[None, :] < 112)
    bias = tl.load(Bias + head * 112 * 112 + ij, mask, 0.)
    scores = tl.dot(q, tl.trans(k)) * 0.25 + bias.to(tl.float32)
    scores = tl.where(i[None, :] < 112, scores, -float("inf"))
    e = tl.exp2((scores - tl.max(scores, 1)[:, None]) * 1.4426950408889634)
    p = e / tl.sum(e, 1)[:, None]
    offset = rows * 64 + cols
    if backward:
        do = tl.load(DO + offset, valid, 0.)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - tl.sum(dp * p, 1)[:, None])
        tl.store(DB + bh * 112 * 112 + ij, ds, mask)
        ds = ds.to(tl.bfloat16)
        tl.store(DQ + offset, tl.dot(ds, k) * 0.25, valid)
        tl.store(DK + offset, tl.dot(tl.trans(ds), q) * 0.25, valid)
        tl.store(DV + offset, tl.dot(tl.trans(p.to(tl.bfloat16)), do), valid)
    else:
        tl.store(Out + offset, tl.dot(p.to(tl.bfloat16), v), valid)


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias):
        ctx.save_for_backward(q, k, v, bias)
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        _attention[(q.shape[0] * 4,)](q, k, v, bias, out, None, None, None, None, None,
                                       q.stride(1), k.stride(1), v.stride(1), False, num_warps=4)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, bias = ctx.saved_tensors
        grad = grad.contiguous()
        dq, dk, dv = (torch.empty_like(grad) for _ in range(3))
        db = grad.new_empty((q.shape[0], 4, 112, 112))
        _attention[(q.shape[0] * 4,)](q, k, v, bias, None, grad, dq, dk, dv, db,
                                       q.stride(1), k.stride(1), v.stride(1), True, num_warps=8)
        return dq, dk, dv, db.sum(0, keepdim=True, dtype=bias.dtype)
