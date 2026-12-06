# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""MUSA FlashAttention-3 with FP32 sink correction and exact short-sequence fallback."""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.attention.backends.utils.fa import (
    flash_attn_3_varlen,
    flash_attn_3_varlen_unsupported,
)
from vllm_omni.platforms import current_omni_platform

from ..native.attention_ops import _sink_lse, correct_out_lse_with_sink, torch_varlen_attention_with_sink

try:
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-GPU Triton builds
    _tl_libdevice = None

_HAS_PRECISE_MATH = (
    _tl_libdevice is not None and hasattr(_tl_libdevice, "exp") and hasattr(_tl_libdevice, "log1p")
)

logger = init_logger(__name__)

# MATE's Mubin kernel truncates BF16 probabilities for short packed sequences.
_MUSA_FA3_MIN_TOKENS = 32


@triton.jit
def _sink_scale_kernel(
    inp_ptr,
    out_ptr,
    lse_ptr,
    sink_lse_ptr,
    num_tokens,
    stride_lse_h,
    stride_lse_t,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    PRECISE_MATH: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    toks = pid_t * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    t_mask = toks < num_tokens

    old = tl.load(
        lse_ptr + pid_h.to(tl.int64) * stride_lse_h + toks.to(tl.int64) * stride_lse_t,
        mask=t_mask,
        other=float("-inf"),
    ).to(tl.float32)
    sl = tl.load(sink_lse_ptr + pid_h).to(tl.float32)

    old_finite = (old == old) & (tl.abs(old) <= 3.4028234663852886e38)
    sl_valid = (sl == sl) & (sl <= 3.4028234663852886e38)
    valid = old_finite & sl_valid

    safe_old = tl.where(valid, old, 0.0)
    safe_sl = tl.where(valid & (sl >= -3.4028234663852886e38), sl, float("-inf"))
    m = tl.maximum(safe_old, safe_sl)
    neg_abs = tl.where(safe_sl == float("-inf"), float("-inf"), -tl.abs(safe_old - safe_sl))
    if PRECISE_MATH:
        new_lse = m + _tl_libdevice.log1p(_tl_libdevice.exp(neg_abs))
        scale = tl.where(valid, _tl_libdevice.exp(safe_old - new_lse), 0.0)
    else:
        new_lse = m + tl.log(1.0 + tl.exp(neg_abs))
        scale = tl.where(valid, tl.exp(safe_old - new_lse), 0.0)

    cols = tl.arange(0, D)
    row_base = (toks.to(tl.int64) * H + pid_h.to(tl.int64)) * D
    offs = row_base[:, None] + cols[None, :]
    vals = tl.load(inp_ptr + offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    scaled = (vals * scale[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, scaled, mask=t_mask[:, None])


def _can_use_fused_sink_scale(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor | None,
    sink_lse: torch.Tensor | None = None,
) -> bool:
    if sink is None or sink.numel() == 0 or not HAS_TRITON:
        return False
    if out.device.type not in ("cuda", "musa") or lse.device != out.device or sink.device != out.device:
        return False
    if sink_lse is not None and sink_lse.device != out.device:
        return False
    if out.requires_grad or lse.requires_grad or sink.requires_grad or torch.compiler.is_compiling():
        return False
    if not out.is_contiguous() or out.dtype not in (torch.bfloat16, torch.float16) or lse.dtype != torch.float32:
        return False
    d = out.shape[-1]
    return d in (64, 128, 256) and (out.shape[0] * out.shape[1] * d) > 0


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    sink_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Preserve MUSA eligibility, provider-failure propagation and sink precision."""

    if max_seqlen_q is None:
        max_seqlen_q = int(torch.diff(cu_seqlens_q).max().item()) if cu_seqlens_q.numel() > 1 else 0
    if max_seqlen_k is None:
        max_seqlen_k = int(torch.diff(cu_seqlens_k).max().item()) if cu_seqlens_k.numel() > 1 else 0
    if (
        current_omni_platform.is_musa()
        and q.device.type == current_omni_platform.device_type
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[0] > 0
        and k.shape[0] > 0
        and max_seqlen_q >= _MUSA_FA3_MIN_TOKENS
    ):
        unsupported = flash_attn_3_varlen_unsupported(softcap > 0, True)
        if unsupported is None:
            cu_q = (
                cu_seqlens_q
                if (
                    cu_seqlens_q.device == q.device
                    and cu_seqlens_q.dtype == torch.int32
                    and cu_seqlens_q.is_contiguous()
                )
                else cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous()
            )
            cu_k = (
                cu_seqlens_k
                if (
                    cu_seqlens_k.device == q.device
                    and cu_seqlens_k.dtype == torch.int32
                    and cu_seqlens_k.is_contiguous()
                )
                else cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous()
            )
            out, lse = flash_attn_3_varlen(
                q,
                k,
                v,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=q.shape[-1] ** -0.5,
                softcap=softcap,
                return_softmax_lse=True,
            )
            if sink is None or sink.numel() == 0:
                return out if out.dtype == q.dtype else out.to(q.dtype)
            if _can_use_fused_sink_scale(out, lse, sink, sink_lse):
                resolved_sink_lse = (sink_lse if sink_lse is not None else _sink_lse(sink)).reshape(-1).contiguous()
                if resolved_sink_lse.numel() == out.shape[1]:
                    rows_per_cta = 8
                    scaled_out = torch.empty(out.shape, device=out.device, dtype=q.dtype)
                    _sink_scale_kernel[(triton.cdiv(out.shape[0], rows_per_cta), out.shape[1])](
                        out,
                        scaled_out,
                        lse,
                        resolved_sink_lse,
                        out.shape[0],
                        lse.stride(0),
                        lse.stride(1),
                        H=out.shape[1],
                        D=out.shape[2],
                        ROWS_PER_CTA=rows_per_cta,
                        PRECISE_MATH=_HAS_PRECISE_MATH,
                        num_warps=4,
                    )
                    return scaled_out
            corrected = correct_out_lse_with_sink(
                out,
                lse,
                sink,
                sink_lse=sink_lse,
                scale_in_fp32=True,
                return_lse=False,
            )[0]
            return corrected if corrected.dtype == q.dtype else corrected.to(q.dtype)
        logger.warning_once(
            "MAGI-2 FlashAttention-3 is unavailable on MUSA; using Torch reference attention: %s", unsupported
        )
    return torch_varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q.cpu(),
        cu_seqlens_k=cu_seqlens_k.cpu(),
        softcap=softcap,
        sink=sink,
    )


__all__ = ["varlen_attention_with_sink"]
