# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""FP16x2 tensor-core router GEMM for MAGI-2 Multi-Head MoE on MUSA.

``x_heads`` arrives in BF16 (8 mantissa+sign bits), which converts losslessly
to FP16 across the entire finite BF16 normal exponent range ``[2**-14, 2**15]``.
Splitting the FP32 router ``gate`` once off the hot path into ``g_hi = fp16(g)``
and ``g_lo = fp16(g - float(g_hi))`` (~22 bits of weight precision) and running
two FP16 tensor-core dots into an FP32 accumulator reproduces the FP32 SGEMM
router logits to ``~3e-6`` max abs error (zero top-k route flips on 44,424 rows)
while eliminating the 91 MB FP32 transpose+cast copy per MoE layer.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from .fp8_block128 import _env_bool

__all__ = [
    "DEFAULT_CFG",
    "can_use_router_fp16x2",
    "router_logits_fp16x2",
    "router_logits_from_fp8_fp16x2",
    "split_gate_fp16",
]

DEFAULT_CFG: dict[str, int] = {
    "BLOCK_M": 32,
    "BLOCK_K": 64,
    "num_warps": 8,
    "num_stages": 1,
}


@triton.jit
def _router_logits_from_fp8_kernel(
    x_fp8_ptr,
    x_scale_ptr,
    gh_ptr,
    gl_ptr,
    out_ptr,
    num_tokens,
    stride_xt,
    stride_xh,
    stride_xst,
    stride_xsh,
    H: tl.constexpr,
    D: tl.constexpr,
    K_GROUPS: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    EVEN_K: tl.constexpr,
    TWO_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, E_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < num_tokens
    n_mask = offs_n < E

    x_base = x_fp8_ptr + pid_h.to(tl.int64) * stride_xh
    xs_base = x_scale_ptr + pid_h.to(tl.int64) * stride_xsh
    g_base = pid_h * D * E
    acc = tl.zeros((BLOCK_M, E_PAD), dtype=tl.float32)
    for k0 in range(0, D, BLOCK_K):
        kk = k0 + offs_k
        kg = k0 // 128
        sc = tl.load(xs_base + offs_m.to(tl.int64) * stride_xst + kg, mask=m_mask, other=0.0).to(tl.float32)
        if EVEN_K:
            a_q = tl.load(
                x_base + offs_m[:, None].to(tl.int64) * stride_xt + kk[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
        else:
            k_mask = kk < D
            a_q = tl.load(
                x_base + offs_m[:, None].to(tl.int64) * stride_xt + kk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
        a16 = (a_q.to(tl.float32) * sc[:, None]).to(tl.float16)
        g_offs = g_base + kk[:, None] * E + offs_n[None, :]
        if EVEN_E and EVEN_K:
            gh = tl.load(gh_ptr + g_offs)
        elif EVEN_K:
            gh = tl.load(gh_ptr + g_offs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = kk < D
            gh = tl.load(gh_ptr + g_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a16, gh, acc)
        if TWO_DOT:
            if EVEN_E and EVEN_K:
                gl = tl.load(gl_ptr + g_offs)
            elif EVEN_K:
                gl = tl.load(gl_ptr + g_offs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = kk < D
                gl = tl.load(gl_ptr + g_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a16, gl, acc)

    out_offs = pid_h.to(tl.int64) * num_tokens * E + offs_m[:, None].to(tl.int64) * E + offs_n[None, :]
    if EVEN_E:
        tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None])
    else:
        tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _router_logits_kernel(
    x_ptr,
    gh_ptr,
    gl_ptr,
    out_ptr,
    num_tokens,
    stride_xt,
    H: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    EVEN_E: tl.constexpr,
    EVEN_K: tl.constexpr,
    TWO_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, E_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < num_tokens
    n_mask = offs_n < E

    x_base = x_ptr + pid_h * D
    g_base = pid_h * D * E
    acc = tl.zeros((BLOCK_M, E_PAD), dtype=tl.float32)
    for k0 in range(0, D, BLOCK_K):
        kk = k0 + offs_k
        if EVEN_K:
            a = tl.load(x_base + offs_m[:, None] * stride_xt + kk[None, :], mask=m_mask[:, None], other=0.0)
        else:
            k_mask = kk < D
            a = tl.load(
                x_base + offs_m[:, None] * stride_xt + kk[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
        a16 = a.to(tl.float16)
        g_offs = g_base + kk[:, None] * E + offs_n[None, :]
        if EVEN_E and EVEN_K:
            gh = tl.load(gh_ptr + g_offs)
        elif EVEN_K:
            gh = tl.load(gh_ptr + g_offs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = kk < D
            gh = tl.load(gh_ptr + g_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a16, gh, acc)
        if TWO_DOT:
            if EVEN_E and EVEN_K:
                gl = tl.load(gl_ptr + g_offs)
            elif EVEN_K:
                gl = tl.load(gl_ptr + g_offs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = kk < D
                gl = tl.load(gl_ptr + g_offs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a16, gl, acc)

    out_offs = pid_h.to(tl.int64) * num_tokens * E + offs_m[:, None].to(tl.int64) * E + offs_n[None, :]
    if EVEN_E:
        tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None])
    else:
        tl.store(out_ptr + out_offs, acc, mask=m_mask[:, None] & n_mask[None, :])


def split_gate_fp16(gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an FP32 router gate ``[H, E, D]`` into K-major FP16 ``(hi, lo)`` planes ``[H, D, E]``."""

    g_f32 = gate if gate.dtype == torch.float32 else gate.float()
    g_hi = g_f32.to(torch.float16)
    g_lo = (g_f32 - g_hi.float()).to(torch.float16)
    return g_hi.transpose(1, 2).contiguous(), g_lo.transpose(1, 2).contiguous()


def can_use_router_fp16x2(x_heads: torch.Tensor, num_experts: int) -> bool:
    """Return whether ``x_heads`` is eligible for the MUSA FP16x2 Triton router GEMM."""

    if not HAS_TRITON:
        return False
    if not (current_omni_platform.is_musa() and x_heads.device.type == "musa"):
        return False
    if x_heads.dtype != torch.bfloat16 or x_heads.ndim != 3 or x_heads.shape[0] <= 0:
        return False
    if x_heads.stride(-1) != 1 or x_heads.stride(1) != x_heads.shape[2]:
        return False
    d_head = x_heads.shape[2]
    if d_head < 16 or d_head % 16 != 0 or num_experts <= 0 or num_experts > 512:
        return False
    if os.environ.get("MAGI2_DETERMINISTIC", "0") == "1":
        return False
    return _env_bool("MAGI2_ROUTER_FP16X2", True)


def router_logits_fp16x2(
    x_heads: torch.Tensor,
    g_hi: torch.Tensor,
    g_lo: torch.Tensor | None,
    *,
    cfg: dict[str, Any] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``[H, T, E]`` FP32 router logits from ``[T, H, D]`` BF16 activations and FP16x2 gate planes."""

    if x_heads.dtype != torch.bfloat16:
        raise TypeError(f"x_heads must be bfloat16, got {x_heads.dtype}")
    if g_hi.dtype != torch.float16 or (g_lo is not None and g_lo.dtype != torch.float16):
        raise TypeError("gate planes must be float16 (use split_gate_fp16)")
    if x_heads.ndim != 3 or g_hi.ndim != 3 or g_hi.shape[1] != x_heads.shape[2]:
        raise ValueError("expected x_heads [T, H, D] and gate planes [H, D, E]")

    two_dot = g_lo is not None
    num_tokens, num_heads, d_head = x_heads.shape
    num_experts = g_hi.shape[2]
    experts_pad = max(16, triton.next_power_of_2(num_experts))

    resolved = {**DEFAULT_CFG, **(cfg or {})}
    block_m = int(resolved["BLOCK_M"])
    block_k = int(resolved["BLOCK_K"])
    if cfg is None or "BLOCK_K" not in cfg:
        if d_head < 64 or d_head % 64 != 0:
            block_k = 32 if d_head >= 32 else 16

    if out is None:
        out = torch.empty((num_heads, num_tokens, num_experts), device=x_heads.device, dtype=torch.float32)
    grid = (triton.cdiv(num_tokens, block_m), num_heads)
    _router_logits_kernel[grid](
        x_heads,
        g_hi,
        g_lo if two_dot else g_hi,
        out,
        num_tokens,
        x_heads.stride(0),
        H=num_heads,
        D=d_head,
        E=num_experts,
        E_PAD=experts_pad,
        EVEN_E=(num_experts == experts_pad),
        EVEN_K=(d_head % block_k == 0),
        TWO_DOT=two_dot,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_warps=int(resolved["num_warps"]),
        num_stages=int(resolved["num_stages"]),
    )
    return out


def router_logits_from_fp8_fp16x2(
    x_fp8_heads: torch.Tensor,
    x_scale_heads: torch.Tensor,
    g_hi: torch.Tensor,
    g_lo: torch.Tensor | None,
    *,
    cfg: dict[str, Any] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``[H, T, E]`` FP32 router logits directly from pre-quantized group-128 FP8 ``[T, H, D]`` inputs."""

    if x_fp8_heads.dtype != torch.float8_e4m3fn:
        raise TypeError(f"x_fp8_heads must be float8_e4m3fn, got {x_fp8_heads.dtype}")
    if x_scale_heads.dtype != torch.float32:
        raise TypeError(f"x_scale_heads must be float32, got {x_scale_heads.dtype}")
    if g_hi.dtype != torch.float16 or (g_lo is not None and g_lo.dtype != torch.float16):
        raise TypeError("gate planes must be float16 (use split_gate_fp16)")
    if x_fp8_heads.ndim != 3 or x_scale_heads.ndim != 3 or g_hi.ndim != 3 or g_hi.shape[1] != x_fp8_heads.shape[2]:
        raise ValueError("expected x_fp8_heads [T, H, D], x_scale_heads [T, H, D//128], and gate planes [H, D, E]")

    num_tokens, num_heads, d_head = x_fp8_heads.shape
    if d_head % 128 != 0 or x_scale_heads.shape != (num_tokens, num_heads, d_head // 128):
        expected_shape = (num_tokens, num_heads, d_head // 128)
        raise ValueError(f"expected group-128 x_scale_heads {expected_shape}, got {tuple(x_scale_heads.shape)}")
    if x_fp8_heads.stride(-1) != 1:
        x_fp8_heads = x_fp8_heads.view(torch.uint8).contiguous().view(torch.float8_e4m3fn)
    if x_scale_heads.stride(-1) != 1:
        x_scale_heads = x_scale_heads.contiguous()

    two_dot = g_lo is not None
    num_experts = g_hi.shape[2]
    experts_pad = max(16, triton.next_power_of_2(num_experts))

    resolved = {**DEFAULT_CFG, **(cfg or {})}
    block_m = int(resolved["BLOCK_M"])
    block_k = min(int(resolved["BLOCK_K"]), 128)
    if 128 % block_k != 0:
        block_k = 64

    if out is None:
        out = torch.empty((num_heads, num_tokens, num_experts), device=x_fp8_heads.device, dtype=torch.float32)
    grid = (triton.cdiv(num_tokens, block_m), num_heads)
    _router_logits_from_fp8_kernel[grid](
        x_fp8_heads,
        x_scale_heads,
        g_hi,
        g_lo if two_dot else g_hi,
        out,
        num_tokens,
        x_fp8_heads.stride(0),
        x_fp8_heads.stride(1),
        x_scale_heads.stride(0),
        x_scale_heads.stride(1),
        H=num_heads,
        D=d_head,
        K_GROUPS=d_head // 128,
        E=num_experts,
        E_PAD=experts_pad,
        EVEN_E=(num_experts == experts_pad),
        EVEN_K=(d_head % block_k == 0),
        TWO_DOT=two_dot,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_warps=int(resolved["num_warps"]),
        num_stages=int(resolved["num_stages"]),
    )
    return out
