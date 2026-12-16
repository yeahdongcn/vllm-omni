# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

"""W8A8 FP8 E4M3 block-128 quantization support for MAGI-2 Preview.

Supports offline-quantized checkpoints containing ``float8_e4m3fn`` weights and
``float32`` ``*_scale_inv`` block scales (tile ``[128, 128]``), executing:
* ``Magi2GroupedLinear`` via ``magi2::fp8_block128_linear`` (MUSA DeepGEMM
  ``fp8_gemm_nt`` + ``per_token_group_quant_8bit_vec``; graph/compile-safe);
* ``Magi2MultiHeadMoE`` via Triton split-gate/up W8A8 block-128 grouped GEMMs
  with fused FP32 SwiGLU7 (or optional DeepGEMM ``m_grouped_fp8_gemm_nt_contiguous``).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from .tilelang_kernels import (
    try_tl_interleaved_swiglu7_and_fp8_128,
    try_tl_moe_assign_ranks,
    try_tl_moe_unpermute_weighted_sum,
    try_tl_multimodal_rmsnorm_and_fp8_128,
    try_tl_quant_and_pack_fp8_ep_send,
    try_tl_route_topk_token_major_fused,
)

try:
    from magi_compiler.api import magi_register_custom_op as _magi_register_custom_op
except Exception:
    _magi_register_custom_op = None

try:
    from mate.gemm import ragged_m_moe_gemm_8bit as _mate_ragged_m_moe_gemm_8bit
except Exception:
    _mate_ragged_m_moe_gemm_8bit = None

try:
    from mate.gemm import (
        ragged_m_moe_gemm_swiglu_8bit as _mate_ragged_m_moe_gemm_swiglu_8bit,
    )
except Exception:
    _mate_ragged_m_moe_gemm_swiglu_8bit = None

try:
    from triton.language.extra import libdevice as _tl_libdevice
except Exception:
    _tl_libdevice = None

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")


FP8_BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0
# One routing counter per 128 B cache sector so histogram/scatter atomics on hot experts
# never contend on adjacent 4 B words in the same cache line.
ROUTING_PAD = 32

_MOE_GEMM_BACKEND = os.environ.get("MAGI2_FP8_MOE_GEMM_BACKEND", "mubin").strip().lower()
if _MOE_GEMM_BACKEND not in ("mubin", "mutlass", "auto"):
    raise ValueError(f"unsupported MAGI2_FP8_MOE_GEMM_BACKEND={_MOE_GEMM_BACKEND!r}")
_ALIGN_ENV = os.environ.get("MAGI2_FP8_MOE_ALIGNMENT_M")
_NUM_MP_ENV = os.environ.get("MAGI2_FP8_MOE_NUM_MP")
_MOE_GEMM_ALIGNMENT_M = int(_ALIGN_ENV) if _ALIGN_ENV else None
_MOE_GEMM_NUM_MP = int(_NUM_MP_ENV) if _NUM_MP_ENV else None
_MAX_FUSED_MOE_W13_EXPERTS = 4096
_MUSA_MP31_CACHE: dict[int, bool] = {}


@dataclass(frozen=True)
class Magi2Fp8Block128Config:
    """Resolved W8A8 FP8 block-128 runtime configuration for MAGI-2 Preview."""

    enabled: bool = False
    block_size: int = FP8_BLOCK_SIZE
    quantize_moe: bool = True
    # Checkpoint stores FP8 GroupedLinear weights; runtime can keep FP8 (default)
    # or dequantize GroupedLinear to BF16 at load time via MAGI2_FP8_GROUPED_LINEAR=0.
    checkpoint_has_fp8_grouped_linear: bool = True
    runtime_fp8_grouped_linear: bool = True


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def resolve_magi2_fp8_config(
    checkpoint_root: str | Path | None,
    od_config: Any | None = None,
) -> Magi2Fp8Block128Config:
    """Detect and validate MAGI-2 FP8 block-128 configuration from disk and CLI."""

    requested_quant = None
    if od_config is not None:
        qcfg = getattr(od_config, "quantization_config", None)
        if qcfg is not None:
            get_name = getattr(qcfg, "get_name", None)
            requested_quant = get_name() if callable(get_name) else str(qcfg)
        elif getattr(od_config, "quantization", None) is not None:
            requested_quant = str(od_config.quantization)

    if requested_quant is not None and requested_quant not in ("fp8", "fp8_block128"):
        raise ValueError(f"MAGI-2 Preview only supports W8A8 'fp8' (block-128) quantization; got {requested_quant!r}.")

    disk_cfg: dict[str, Any] | None = None
    if checkpoint_root is not None:
        qpath = Path(checkpoint_root) / "preview" / "quantization_config.json"
        if qpath.is_file():
            with open(qpath, encoding="utf-8") as fp:
                disk_cfg = json.load(fp)
        else:
            idx_path = Path(checkpoint_root) / "preview" / "model.safetensors.index.json"
            if idx_path.is_file() and idx_path.stat().st_size > 0:
                with open(idx_path, encoding="utf-8") as fp:
                    meta = json.load(fp).get("metadata") or {}
                raw_qcfg = meta.get("quantization_config")
                if isinstance(raw_qcfg, str):
                    disk_cfg = json.loads(raw_qcfg)
                elif isinstance(raw_qcfg, dict):
                    disk_cfg = raw_qcfg

    if disk_cfg is None:
        if requested_quant is not None:
            raise ValueError(
                "MAGI-2 '--quantization fp8' requires a pre-quantized FP8 block-128 checkpoint "
                "(missing preview/quantization_config.json)."
            )
        return Magi2Fp8Block128Config(enabled=False)

    quant_method = disk_cfg.get("quant_method")
    fmt = disk_cfg.get("fmt", "e4m3")
    block_size = disk_cfg.get("weight_block_size")
    if quant_method != "fp8" or fmt != "e4m3" or list(block_size or []) != [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]:
        raise ValueError(
            f"Unsupported MAGI-2 preview/quantization_config.json: expected quant_method='fp8', "
            f"fmt='e4m3', weight_block_size=[128, 128]; got {disk_cfg!r}."
        )

    ckpt_moe = bool(disk_cfg.get("quantized_moe", True))
    ckpt_linear = bool(disk_cfg.get("quantized_grouped_linear", True))
    runtime_linear = ckpt_linear and _env_bool("MAGI2_FP8_GROUPED_LINEAR", True)
    return Magi2Fp8Block128Config(
        enabled=True,
        block_size=FP8_BLOCK_SIZE,
        quantize_moe=ckpt_moe,
        checkpoint_has_fp8_grouped_linear=ckpt_linear,
        runtime_fp8_grouped_linear=runtime_linear,
    )


def empty_fp8_like_shape(
    shape: tuple[int, ...],
    *,
    device: torch.device | str | None = None,
    zero: bool = False,
) -> torch.Tensor:
    """Allocate an FP8 E4M3 tensor safely on MUSA (avoiding muDNN FP8 fill)."""

    if device is not None and str(device) == "meta":
        return torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta")
    buf = (
        torch.zeros(shape, dtype=torch.uint8, device=device)
        if zero
        else torch.empty(shape, dtype=torch.uint8, device=device)
    )
    return buf.view(torch.float8_e4m3fn)


def copy_fp8_bytes_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy FP8 E4M3 tensors byte-for-byte via uint8 views (strided-safe on MUSA)."""

    dst.view(torch.uint8).copy_(src.view(torch.uint8))
    return dst


def dequantize_fp8_block128(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = FP8_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize a 2D ``[R, C]`` or 3D ``[E, R, C]`` FP8 block-128 weight tensor."""

    if weight_fp8.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D FP8 weight, got shape {tuple(weight_fp8.shape)}")
    rows, cols = weight_fp8.shape[-2], weight_fp8.shape[-1]
    if rows % block_size or cols % block_size:
        raise ValueError(
            f"FP8 block-{block_size} weight dimensions {tuple(weight_fp8.shape)} must be multiples of {block_size}"
        )
    expected_scale = (*weight_fp8.shape[:-2], rows // block_size, cols // block_size)
    if tuple(scale_inv.shape) != expected_scale:
        raise ValueError(f"FP8 scale_inv shape {tuple(scale_inv.shape)} != expected {expected_scale}")

    w_f32 = weight_fp8.to(torch.float32).reshape(
        *weight_fp8.shape[:-2],
        rows // block_size,
        block_size,
        cols // block_size,
        block_size,
    )
    deq = w_f32 * scale_inv.to(device=w_f32.device, dtype=torch.float32).unsqueeze(-1).unsqueeze(-3)
    return deq.reshape_as(weight_fp8).to(out_dtype)


def quantize_activation_per_token_group128_torch(
    x_2d: torch.Tensor,
    group_size: int = FP8_BLOCK_SIZE,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable FP32 reference for dynamic per-token-group-128 FP8 E4M3 quantization."""

    if x_2d.ndim != 2 or x_2d.shape[1] % group_size != 0:
        raise ValueError(f"Expected 2D input with K divisible by {group_size}, got {tuple(x_2d.shape)}")
    m, k = x_2d.shape
    if m == 0:
        return (
            empty_fp8_like_shape((0, k), device=x_2d.device),
            torch.empty((0, k // group_size), dtype=torch.float32, device=x_2d.device),
        )
    grouped = x_2d.to(torch.float32).view(m, k // group_size, group_size)
    amax = grouped.abs().amax(dim=-1).clamp(min=eps)
    scale = (amax / FP8_E4M3_MAX).contiguous()
    q = (grouped / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(m, k).contiguous(), scale


def per_token_group_quant_fp8_128(
    x_2d: torch.Tensor,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D activations into FP8 E4M3 + contiguous FP32 ``[M, K//128]`` scales."""

    if x_2d.shape[0] == 0:
        return (
            empty_fp8_like_shape(tuple(x_2d.shape), device=x_2d.device),
            torch.empty((0, x_2d.shape[1] // FP8_BLOCK_SIZE), dtype=torch.float32, device=x_2d.device),
        )
    if current_omni_platform.is_musa() and x_2d.device.type == "musa":
        from vllm_musa.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8 as _musa_per_token_group_quant_fp8,
        )

        x_contig = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        if x_contig.dtype not in (torch.bfloat16, torch.float16):
            x_contig = x_contig.to(torch.bfloat16)
        return _musa_per_token_group_quant_fp8(
            x_contig,
            group_size=FP8_BLOCK_SIZE,
            eps=eps,
            column_major_scales=False,
            use_ue8m0=False,
        )
    return quantize_activation_per_token_group128_torch(x_2d, group_size=FP8_BLOCK_SIZE, eps=eps)


@triton.jit
def _quant_and_pack_fp8_ep_send_kernel(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    num_tokens,
    part_tokens,
    stride_xt,
    stride_xh,
    stride_oq_row,
    stride_os_row,
    eps,
    BLOCK_T: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    SHARDS: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    PRE_PERM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUPS_PAD: tl.constexpr,
    SCALE_WORDS_ALIGNED: tl.constexpr,
    PAD_WORDS_POW2: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    tok = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = tok < num_tokens
    g_ids = tl.arange(0, GROUPS_PAD)
    g_mask = g_ids < NUM_GROUPS
    g_cols = tl.arange(0, 128)
    col_2d = g_ids[:, None] * 128 + g_cols[None, :]
    m_3d = t_mask[:, None, None] & g_mask[None, :, None]

    x_ptrs = x_ptr + tok[:, None, None].to(tl.int64) * stride_xt + pid_h.to(tl.int64) * stride_xh + col_2d[None, :, :]
    x_3d = tl.load(x_ptrs, mask=m_3d, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x_3d), axis=2), eps)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(x_3d / scale[:, :, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

    if PRE_PERM:
        rep = tok // part_tokens
        pt = tok - rep * part_tokens
        shard = pid_h // LOCAL_HEADS
        lh = pid_h - shard * LOCAL_HEADS
        dst_row = ((((rep * SHARDS + shard) * part_tokens + pt) * LOCAL_HEADS) + lh).to(tl.int64)
    else:
        dst_row = (tok * TOTAL_HEADS + pid_h).to(tl.int64)

    oq_ptrs = out_q_ptr + dst_row[:, None, None] * stride_oq_row + col_2d[None, :, :]
    tl.store(oq_ptrs, q, mask=m_3d)
    os_ptrs = out_s_ptr + dst_row[:, None] * stride_os_row + g_ids[None, :]
    tl.store(os_ptrs, scale, mask=t_mask[:, None] & g_mask[None, :])
    if SCALE_WORDS_ALIGNED > NUM_GROUPS:
        pad_ids = NUM_GROUPS + tl.arange(0, PAD_WORDS_POW2)
        pad_mask = t_mask[:, None] & (pad_ids[None, :] < SCALE_WORDS_ALIGNED)
        tl.store(out_s_ptr + dst_row[:, None] * stride_os_row + pad_ids[None, :], 0.0, mask=pad_mask)


def fp8_ep_packed_dim(d_head: int) -> tuple[int, int]:
    """Return ``(packed_row_bytes, raw_scale_bytes)`` with 16-byte row alignment for MCCL & LDG.128."""

    scale_bytes = (d_head // FP8_BLOCK_SIZE) * 4
    scale_bytes_aligned = ((scale_bytes + 15) // 16) * 16
    return d_head + scale_bytes_aligned, scale_bytes


def quant_and_pack_fp8_ep_send(
    x_heads: torch.Tensor,
    *,
    pad_heads: int = 0,
    replicas: int = 1,
    shards: int = 1,
    local_parts: tuple[int, ...] | None = None,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, bool]:
    """Quantize ``[T_local, H, D]`` into 16B-aligned ``[T_local, H_pad, packed_dim]`` uint8 for Head-EP All-to-All.

    Rounding the per-head scale tail up to 16 bytes (``272 B`` vs ``512 B`` BF16 for ``D=256``, ``-46.9%`` traffic)
    guarantees every MCCL ``all_to_all_single`` split and every receiver FP8 row pointer is 16-byte aligned.
    When ``shards > 1`` and the token partition is uniform across replicas, writes directly in
    destination-rank-first order so ``all_to_all_single`` sends with zero intermediate permute copy.
    Returns ``(send_buf_u8, pre_permuted)``.
    """

    if x_heads.ndim != 3 or x_heads.shape[2] % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"Expected 3D [T, H, D] with D % {FP8_BLOCK_SIZE} == 0, got {tuple(x_heads.shape)}")
    num_tokens, num_heads, d_head = x_heads.shape
    total_heads = num_heads + int(pad_heads)
    scale_groups = d_head // FP8_BLOCK_SIZE
    packed_dim, scale_bytes = fp8_ep_packed_dim(d_head)
    scale_words_aligned = (packed_dim - d_head) // 4
    if num_tokens == 0:
        return torch.empty((0, total_heads, packed_dim), dtype=torch.uint8, device=x_heads.device), False

    can_pre_permute = (
        shards > 1
        and total_heads % shards == 0
        and (
            replicas == 1
            or (
                local_parts is not None
                and len(local_parts) == replicas
                and len(set(local_parts)) == 1
                and sum(local_parts) == num_tokens
            )
        )
    )
    if (
        HAS_TRITON
        and current_omni_platform.is_musa()
        and x_heads.device.type == "musa"
        and x_heads.stride(-1) == 1
        and d_head <= 2048
    ):
        m_rows = num_tokens * total_heads
        send_2d = (
            torch.zeros((m_rows, packed_dim), dtype=torch.uint8, device=x_heads.device)
            if pad_heads > 0
            else torch.empty((m_rows, packed_dim), dtype=torch.uint8, device=x_heads.device)
        )
        local_heads = total_heads // shards if can_pre_permute else total_heads
        part_tokens = num_tokens if (not can_pre_permute or replicas == 1) else int(local_parts[0])  # type: ignore[index]
        out_q = send_2d[:, :d_head].view(torch.float8_e4m3fn)
        out_s = send_2d[:, d_head:].view(torch.float32)
        if not try_tl_quant_and_pack_fp8_ep_send(
            x_heads,
            out_q,
            out_s,
            total_heads=total_heads,
            shards=shards,
            can_pre_permute=can_pre_permute,
            part_tokens=part_tokens,
            eps=float(eps),
        ):
            groups_pad = max(1, triton.next_power_of_2(scale_groups))
            pad_words_pow2 = max(1, triton.next_power_of_2(max(1, scale_words_aligned - scale_groups)))
            block_t = 8 if d_head <= 256 else (4 if d_head <= 512 else 1)
            num_warps = 8 if (block_t * groups_pad * 128) >= 1024 else 4
            _quant_and_pack_fp8_ep_send_kernel[(triton.cdiv(num_tokens, block_t), num_heads)](
                x_heads,
                out_q,
                out_s,
                num_tokens,
                part_tokens,
                x_heads.stride(0),
                x_heads.stride(1),
                out_q.stride(0),
                out_s.stride(0),
                float(eps),
                BLOCK_T=block_t,
                TOTAL_HEADS=total_heads,
                SHARDS=shards if can_pre_permute else 1,
                LOCAL_HEADS=local_heads,
                PRE_PERM=can_pre_permute,
                NUM_GROUPS=scale_groups,
                GROUPS_PAD=groups_pad,
                SCALE_WORDS_ALIGNED=scale_words_aligned,
                PAD_WORDS_POW2=pad_words_pow2,
                num_warps=num_warps,
            )
        return send_2d.view(num_tokens, total_heads, packed_dim), can_pre_permute

    x_padded = (
        torch.cat((x_heads, x_heads.new_zeros((num_tokens, pad_heads, d_head))), dim=1) if pad_heads > 0 else x_heads
    )
    q_2d, s_2d = per_token_group_quant_fp8_128(x_padded.reshape(num_tokens * total_heads, d_head), eps=eps)
    q_u8 = q_2d.view(torch.uint8).view(num_tokens, total_heads, d_head)
    s_u8 = s_2d.view(torch.uint8).view(num_tokens, total_heads, scale_bytes)
    pad_bytes = packed_dim - d_head - scale_bytes
    if pad_bytes > 0:
        z_u8 = torch.zeros((num_tokens, total_heads, pad_bytes), dtype=torch.uint8, device=x_heads.device)
        return torch.cat((q_u8, s_u8, z_u8), dim=-1), False
    return torch.cat((q_u8, s_u8), dim=-1), False


def _fp8_block128_linear_op_fake(
    x_2d: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
) -> torch.Tensor:
    del weight_scale_inv
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return x_2d.new_empty((x_2d.shape[0], weight_fp8.shape[0]), dtype=out_dtype)


def _fp8_block128_linear_impl(
    x_2d: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
) -> torch.Tensor:
    m, k = x_2d.shape
    n = weight_fp8.shape[0]
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x_2d.device)

    if current_omni_platform.is_musa() and x_2d.device.type == "musa":
        x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
        if not x_bf16.is_contiguous():
            x_bf16 = x_bf16.contiguous()
        w_contig = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        ws_contig = weight_scale_inv if weight_scale_inv.is_contiguous() else weight_scale_inv.contiguous()
        if hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "musa_deepgemm_fp8_op"):
            out = torch.ops.vllm.musa_deepgemm_fp8_op(
                x_bf16,
                w_contig,
                ws_contig,
                FP8_BLOCK_SIZE,
                False,
            )
            return out if out.dtype == out_dtype else out.to(out_dtype)

        import deep_gemm

        x_q, x_s = per_token_group_quant_fp8_128(x_bf16)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
        deep_gemm.fp8_gemm_nt((x_q, x_s), (w_contig, ws_contig), out, disable_ue8m0_cast=True)
        return out if out.dtype == out_dtype else out.to(out_dtype)

    # Portable W8A8 dynamic-128 reference for CPU / non-MUSA tests.
    x_q, x_s = quantize_activation_per_token_group128_torch(x_2d, group_size=FP8_BLOCK_SIZE)
    x_deq = x_q.to(torch.float32).view(m, k // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE).mul(x_s.unsqueeze(-1)).reshape(m, k)
    w_deq = dequantize_fp8_block128(weight_fp8, weight_scale_inv, out_dtype=torch.float32)
    return F.linear(x_deq, w_deq).to(out_dtype)


if _magi_register_custom_op is not None:
    _fp8_block128_linear_op = _magi_register_custom_op(
        name="magi2::fp8_block128_linear",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_linear_op_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_linear_impl)
else:
    _fp8_block128_linear_op = torch.library.custom_op(
        "magi2::fp8_block128_linear",
        mutates_args=(),
    )(_fp8_block128_linear_impl)
    _fp8_block128_linear_op.register_fake(_fp8_block128_linear_op_fake)


def fp8_block128_linear(
    tensor: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply W8A8 FP8 block-128 linear projection preserving leading batch/token dims."""

    orig_shape = tensor.shape
    x_2d = tensor.reshape(-1, orig_shape[-1])
    out = _fp8_block128_linear_op(x_2d, weight_fp8, weight_scale_inv)
    if bias is not None:
        out = out + bias.to(dtype=out.dtype)
    return out.reshape(*orig_shape[:-1], weight_fp8.shape[0])


def _fp8_block128_grouped_linear_op_fake(
    x_2d: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> torch.Tensor:
    del weight_scale_inv_3d, group_size_i32
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return x_2d.new_empty((x_2d.shape[0], weight_fp8_3d.shape[1]), dtype=out_dtype)


def _fp8_block128_grouped_linear_impl(
    x_2d: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> torch.Tensor:
    m, _ = x_2d.shape
    num_groups, n, _ = weight_fp8_3d.shape
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x_2d.device)

    if (
        current_omni_platform.is_musa()
        and x_2d.device.type == "musa"
        and _mate_ragged_m_moe_gemm_8bit is not None
        and _env_bool("MAGI2_FP8_MUBIN_GROUPED_LINEAR", True)
    ):
        x_act = x_2d if x_2d.dtype in (torch.bfloat16, torch.float16) else x_2d.to(torch.bfloat16)
        if not x_act.is_contiguous():
            x_act = x_act.contiguous()
        w_contig = weight_fp8_3d if weight_fp8_3d.is_contiguous() else weight_fp8_3d.contiguous()
        ws_contig = weight_scale_inv_3d if weight_scale_inv_3d.is_contiguous() else weight_scale_inv_3d.contiguous()
        gs_contig = (
            group_size_i32
            if (group_size_i32.dtype == torch.int32 and group_size_i32.is_contiguous())
            else group_size_i32.to(dtype=torch.int32).contiguous()
        )
        x_q, x_s = per_token_group_quant_fp8_128(x_act)
        out = torch.empty((m, n), dtype=x_act.dtype, device=x_2d.device)
        _mate_ragged_m_moe_gemm_8bit(
            (x_q, x_s),
            (w_contig, ws_contig),
            gs_contig,
            out,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
            scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
            backend="mubin",
        )
        return out if out.dtype == out_dtype else out.to(out_dtype)

    splits = [int(v) for v in group_size_i32.tolist()]
    if len(splits) != num_groups:
        raise ValueError(f"Expected {num_groups} group sizes, got {len(splits)}")
    parts = torch.split(x_2d, splits, dim=0)
    outs = [
        _fp8_block128_linear_impl(parts[idx], weight_fp8_3d[idx], weight_scale_inv_3d[idx]) for idx in range(num_groups)
    ]
    return torch.cat(outs, dim=0)


if _magi_register_custom_op is not None:
    _fp8_block128_grouped_linear_op = _magi_register_custom_op(
        name="magi2::fp8_block128_grouped_linear",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_grouped_linear_op_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_grouped_linear_impl)
else:
    _fp8_block128_grouped_linear_op = torch.library.custom_op(
        "magi2::fp8_block128_grouped_linear",
        mutates_args=(),
    )(_fp8_block128_grouped_linear_impl)
    _fp8_block128_grouped_linear_op.register_fake(_fp8_block128_grouped_linear_op_fake)


def fp8_block128_grouped_linear(
    tensor: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    bias_2d: torch.Tensor | None = None,
    *,
    permuted_modality_mapping: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply W8A8 FP8 block-128 modality-grouped linear with zero split/cat on MUSA."""

    orig_shape = tensor.shape
    rows_per_token = math.prod(orig_shape[1:-1]) if tensor.ndim > 2 else 1
    x_2d = tensor.reshape(-1, orig_shape[-1])
    eff_group_size = group_size_i32 if rows_per_token == 1 else (group_size_i32 * rows_per_token)
    out = _fp8_block128_grouped_linear_op(x_2d, weight_fp8_3d, weight_scale_inv_3d, eff_group_size)
    out_nd = out.reshape(*orig_shape[:-1], weight_fp8_3d.shape[1])
    if bias_2d is not None:
        if permuted_modality_mapping is not None and permuted_modality_mapping.shape[0] == orig_shape[0]:
            tok_bias = bias_2d.to(dtype=out_nd.dtype).index_select(0, permuted_modality_mapping)
            while tok_bias.ndim < out_nd.ndim:
                tok_bias = tok_bias.unsqueeze(1)
            out_nd = out_nd + tok_bias
        else:
            splits = [int(v) for v in group_size_i32.tolist()]
            parts = torch.split(out_nd, splits, dim=0)
            out_nd = torch.cat(
                [part + bias_2d[idx].to(dtype=out_nd.dtype) for idx, part in enumerate(parts)],
                dim=0,
            )
    return out_nd


def _fp8_dense_gemm_nt_prequant(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m, k = x_q.shape
    n = weight_fp8.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x_q.device)
    if current_omni_platform.is_musa() and x_q.device.type == "musa":
        import deep_gemm

        w_contig = weight_fp8 if weight_fp8.is_contiguous() else weight_fp8.contiguous()
        ws_contig = weight_scale_inv if weight_scale_inv.is_contiguous() else weight_scale_inv.contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_q.device)
        deep_gemm.fp8_gemm_nt((x_q, x_s), (w_contig, ws_contig), out, disable_ue8m0_cast=True)
        return out if out.dtype == out_dtype else out.to(out_dtype)

    x_deq = x_q.to(torch.float32).view(m, k // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE).mul(x_s.unsqueeze(-1)).reshape(m, k)
    w_deq = dequantize_fp8_block128(weight_fp8, weight_scale_inv, out_dtype=torch.float32)
    return F.linear(x_deq, w_deq).to(out_dtype)


def _fp8_grouped_gemm_prequant(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m, _ = x_q.shape
    num_groups, n, _ = weight_fp8_3d.shape
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x_q.device)
    if (
        current_omni_platform.is_musa()
        and x_q.device.type == "musa"
        and _mate_ragged_m_moe_gemm_8bit is not None
        and _env_bool("MAGI2_FP8_MUBIN_GROUPED_LINEAR", True)
    ):
        w_contig = weight_fp8_3d if weight_fp8_3d.is_contiguous() else weight_fp8_3d.contiguous()
        ws_contig = weight_scale_inv_3d if weight_scale_inv_3d.is_contiguous() else weight_scale_inv_3d.contiguous()
        gs_contig = (
            group_size_i32
            if (group_size_i32.dtype == torch.int32 and group_size_i32.is_contiguous())
            else group_size_i32.to(dtype=torch.int32).contiguous()
        )
        gemm_dtype = out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        out = torch.empty((m, n), dtype=gemm_dtype, device=x_q.device)
        _mate_ragged_m_moe_gemm_8bit(
            (x_q, x_s),
            (w_contig, ws_contig),
            gs_contig,
            out,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
            scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
            backend="mubin",
        )
        return out if out.dtype == out_dtype else out.to(out_dtype)

    splits = [int(v) for v in group_size_i32.tolist()]
    if len(splits) != num_groups:
        raise ValueError(f"Expected {num_groups} group sizes, got {len(splits)}")
    q_parts = torch.split(x_q.view(torch.uint8), splits, dim=0)
    s_parts = torch.split(x_s, splits, dim=0)
    outs = [
        _fp8_dense_gemm_nt_prequant(
            q_parts[idx].view(torch.float8_e4m3fn),
            s_parts[idx],
            weight_fp8_3d[idx],
            weight_scale_inv_3d[idx],
            out_dtype,
        )
        for idx in range(num_groups)
    ]
    return torch.cat(outs, dim=0)


@triton.jit
def _interleaved_swiglu7_and_fp8_group128_quant_kernel(
    x_ptr,
    out_q_ptr,
    out_s_ptr,
    num_rows,
    half_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    USE_I32_INDEX: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < num_rows
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)

    stride_in = 2 * half_N
    row_idx = rows if USE_I32_INDEX else rows.to(tl.int64)
    base = x_ptr + row_idx[:, None] * stride_in + 2 * cols[None, :]
    gate = tl.load(base, mask=row_mask[:, None], other=0.0).to(tl.float32)
    up = tl.load(base + 1, mask=row_mask[:, None], other=0.0).to(tl.float32)

    gate = tl.where(gate > SWIGLU_LIMIT, SWIGLU_LIMIT, gate)
    up = tl.where(up < -SWIGLU_LIMIT, -SWIGLU_LIMIT, up)
    up = tl.where(up > SWIGLU_LIMIT, SWIGLU_LIMIT, up)
    act = gate * tl.sigmoid(SWIGLU_ALPHA * gate) * (up + 1.0)

    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(act / scale[:, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

    tl.store(out_q_ptr + row_idx[:, None] * half_N + cols[None, :], q, mask=row_mask[:, None])
    num_groups = half_N // GROUP_SIZE
    tl.store(out_s_ptr + row_idx * num_groups + pid_g, scale, mask=row_mask)


def interleaved_swiglu7_and_fp8_128(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse interleaved ``SwiGLU7`` activation and dynamic group-128 FP8 quantization."""

    if x_2d.ndim != 2 or x_2d.shape[1] % (2 * FP8_BLOCK_SIZE) != 0:
        raise ValueError(f"Expected 2D input with width divisible by {2 * FP8_BLOCK_SIZE}, got {tuple(x_2d.shape)}")
    m, width = x_2d.shape
    half_n = width // 2
    if m == 0:
        return (
            empty_fp8_like_shape((0, half_n), device=x_2d.device),
            torch.empty((0, half_n // FP8_BLOCK_SIZE), dtype=torch.float32, device=x_2d.device),
        )
    if (
        HAS_TRITON
        and current_omni_platform.is_musa()
        and x_2d.device.type == "musa"
        and x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        out_q = torch.empty((m, half_n), dtype=torch.float8_e4m3fn, device=x_2d.device)
        out_s = torch.empty((m, half_n // FP8_BLOCK_SIZE), dtype=torch.float32, device=x_2d.device)
        if try_tl_interleaved_swiglu7_and_fp8_128(x_2d, out_q, out_s):
            return out_q, out_s
        x_contig = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        use_i32_index = (m * width) < (1 << 31)
        _interleaved_swiglu7_and_fp8_group128_quant_kernel[(triton.cdiv(m, 4), half_n // FP8_BLOCK_SIZE)](
            x_contig,
            out_q,
            out_s,
            m,
            half_N=half_n,
            GROUP_SIZE=FP8_BLOCK_SIZE,
            SWIGLU_ALPHA=1.702,
            SWIGLU_LIMIT=7.0,
            ROWS_PER_CTA=4,
            USE_I32_INDEX=use_i32_index,
            num_warps=4,
        )
        return out_q, out_s

    x_f32 = x_2d.to(torch.float32)
    gate = x_f32[:, ::2].clamp(max=7.0)
    up = x_f32[:, 1::2].clamp(min=-7.0, max=7.0)
    act = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).to(x_2d.dtype)
    return quantize_activation_per_token_group128_torch(act, group_size=FP8_BLOCK_SIZE)


def _fp8_block128_shared_experts_tail_fake(
    shared_fc1_2d: torch.Tensor,
    mod_fc1_2d: torch.Tensor,
    shared_fc2_w: torch.Tensor,
    shared_fc2_ws: torch.Tensor,
    mod_fc2_w_3d: torch.Tensor,
    mod_fc2_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del mod_fc1_2d, shared_fc2_ws, mod_fc2_ws_3d, group_size_i32
    out_dtype = (
        shared_fc1_2d.dtype if shared_fc1_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    )
    m = shared_fc1_2d.shape[0]
    return (
        shared_fc1_2d.new_empty((m, shared_fc2_w.shape[0]), dtype=out_dtype),
        shared_fc1_2d.new_empty((m, mod_fc2_w_3d.shape[1]), dtype=out_dtype),
    )


def _fp8_block128_shared_experts_tail_impl(
    shared_fc1_2d: torch.Tensor,
    mod_fc1_2d: torch.Tensor,
    shared_fc2_w: torch.Tensor,
    shared_fc2_ws: torch.Tensor,
    mod_fc2_w_3d: torch.Tensor,
    mod_fc2_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = shared_fc1_2d.shape[0]
    out_dtype = (
        shared_fc1_2d.dtype if shared_fc1_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    )
    if m == 0:
        return (
            torch.empty((0, shared_fc2_w.shape[0]), dtype=out_dtype, device=shared_fc1_2d.device),
            torch.empty((0, mod_fc2_w_3d.shape[1]), dtype=out_dtype, device=shared_fc1_2d.device),
        )
    s_q, s_s = interleaved_swiglu7_and_fp8_128(shared_fc1_2d)
    m_q, m_s = interleaved_swiglu7_and_fp8_128(mod_fc1_2d)
    shared_down = _fp8_dense_gemm_nt_prequant(s_q, s_s, shared_fc2_w, shared_fc2_ws, out_dtype)
    mod_down = _fp8_grouped_gemm_prequant(m_q, m_s, mod_fc2_w_3d, mod_fc2_ws_3d, group_size_i32, out_dtype)
    return shared_down, mod_down


if _magi_register_custom_op is not None:
    _fp8_block128_shared_experts_tail_op = _magi_register_custom_op(
        name="magi2::fp8_block128_shared_experts_tail",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_shared_experts_tail_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_shared_experts_tail_impl)
else:
    _fp8_block128_shared_experts_tail_op = torch.library.custom_op(
        "magi2::fp8_block128_shared_experts_tail",
        mutates_args=(),
    )(_fp8_block128_shared_experts_tail_impl)
    _fp8_block128_shared_experts_tail_op.register_fake(_fp8_block128_shared_experts_tail_fake)


def fp8_block128_shared_experts_tail(
    shared_fc1_out: torch.Tensor,
    mod_fc1_out: torch.Tensor,
    shared_fc2_w: torch.Tensor,
    shared_fc2_ws: torch.Tensor,
    mod_fc2_w_3d: torch.Tensor,
    mod_fc2_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused ``SwiGLU7 + FP8 quant`` + ``shared_fc2`` + ``modality_fc2`` down-projections."""

    orig_shape = shared_fc1_out.shape
    rows_per_token = math.prod(orig_shape[1:-1]) if shared_fc1_out.ndim > 2 else 1
    s_2d = shared_fc1_out.reshape(-1, orig_shape[-1])
    m_2d = mod_fc1_out.reshape(-1, mod_fc1_out.shape[-1])
    eff_group_size = group_size_i32 if rows_per_token == 1 else (group_size_i32 * rows_per_token)
    s_down, m_down = _fp8_block128_shared_experts_tail_op(
        s_2d,
        m_2d,
        shared_fc2_w,
        shared_fc2_ws,
        mod_fc2_w_3d,
        mod_fc2_ws_3d,
        eff_group_size,
    )
    return (
        s_down.reshape(*orig_shape[:-1], shared_fc2_w.shape[0]),
        m_down.reshape(*orig_shape[:-1], mod_fc2_w_3d.shape[1]),
    )


def _fp8_block128_moe_input_proj_fake(
    x_2d: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del split_ws, shared_ws, mod_ws_3d, group_size_i32
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    m = x_2d.shape[0]
    return (
        x_2d.new_empty((m, split_w.shape[0]), dtype=out_dtype),
        x_2d.new_empty((m, shared_w.shape[0]), dtype=out_dtype),
        x_2d.new_empty((m, mod_w_3d.shape[1]), dtype=out_dtype),
    )


def _fp8_block128_moe_input_proj_impl(
    x_2d: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, _ = x_2d.shape
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    n_split = split_w.shape[0]
    n_shared = shared_w.shape[0]
    n_mod = mod_w_3d.shape[1]
    if m == 0:
        return (
            torch.empty((0, n_split), dtype=out_dtype, device=x_2d.device),
            torch.empty((0, n_shared), dtype=out_dtype, device=x_2d.device),
            torch.empty((0, n_mod), dtype=out_dtype, device=x_2d.device),
        )

    x_act = (
        x_2d
        if (
            current_omni_platform.is_musa()
            and x_2d.device.type == "musa"
            and x_2d.dtype in (torch.bfloat16, torch.float16)
        )
        else (x_2d.to(torch.bfloat16) if (current_omni_platform.is_musa() and x_2d.device.type == "musa") else x_2d)
    )
    if not x_act.is_contiguous():
        x_act = x_act.contiguous()
    x_q, x_s = per_token_group_quant_fp8_128(x_act)
    routed_out = _fp8_dense_gemm_nt_prequant(x_q, x_s, split_w, split_ws, out_dtype)
    shared_fc1_out = _fp8_dense_gemm_nt_prequant(x_q, x_s, shared_w, shared_ws, out_dtype)
    mod_fc1_out = _fp8_grouped_gemm_prequant(x_q, x_s, mod_w_3d, mod_ws_3d, group_size_i32, out_dtype)
    return routed_out, shared_fc1_out, mod_fc1_out


if _magi_register_custom_op is not None:
    _fp8_block128_moe_input_proj_op = _magi_register_custom_op(
        name="magi2::fp8_block128_moe_input_proj",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_moe_input_proj_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_moe_input_proj_impl)
else:
    _fp8_block128_moe_input_proj_op = torch.library.custom_op(
        "magi2::fp8_block128_moe_input_proj",
        mutates_args=(),
    )(_fp8_block128_moe_input_proj_impl)
    _fp8_block128_moe_input_proj_op.register_fake(_fp8_block128_moe_input_proj_fake)


def fp8_block128_moe_input_proj(
    tensor: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``tensor`` once and project ``split_linear``, ``shared_expert_fc1``, and ``modality_shared_fc1``."""

    orig_shape = tensor.shape
    rows_per_token = math.prod(orig_shape[1:-1]) if tensor.ndim > 2 else 1
    x_2d = tensor.reshape(-1, orig_shape[-1])
    eff_group_size = group_size_i32 if rows_per_token == 1 else (group_size_i32 * rows_per_token)
    routed, shared_fc1, mod_fc1 = _fp8_block128_moe_input_proj_op(
        x_2d,
        split_w,
        split_ws,
        shared_w,
        shared_ws,
        mod_w_3d,
        mod_ws_3d,
        eff_group_size,
    )
    return (
        routed.reshape(*orig_shape[:-1], split_w.shape[0]),
        shared_fc1.reshape(*orig_shape[:-1], shared_w.shape[0]),
        mod_fc1.reshape(*orig_shape[:-1], mod_w_3d.shape[1]),
    )


@triton.jit
def _multimodal_rmsnorm_and_fp8_group128_quant_kernel(  # noqa: N803
    x_ptr,
    norm_w_ptr,
    perm_mod_ptr,
    out_q_ptr,
    out_s_ptr,
    num_rows,
    stride_xt,
    eps,
    H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUPS_PAD: tl.constexpr,
    MULTI_MOD: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= num_rows:
        return
    row_i64 = pid.to(tl.int64)
    g_ids = tl.arange(0, GROUPS_PAD)
    g_mask = g_ids < NUM_GROUPS
    g_cols = tl.arange(0, 128)
    col_2d = g_ids[:, None] * 128 + g_cols[None, :]
    m_2d = g_mask[:, None]

    x_2d = tl.load(x_ptr + row_i64 * stride_xt + col_2d, mask=m_2d, other=0.0).to(tl.float32)
    ss = tl.sum(x_2d * x_2d)
    inv_rms = tl.rsqrt(ss * (1.0 / H) + eps)

    if MULTI_MOD:
        mod = tl.load(perm_mod_ptr + row_i64).to(tl.int64)
        w_base = norm_w_ptr + mod * H
    else:
        w_base = norm_w_ptr
    w_2d = tl.load(w_base + col_2d, mask=m_2d, other=0.0).to(tl.float32)
    normed = (x_2d * inv_rms * (w_2d + 1.0)).to(x_ptr.dtype.element_ty).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(normed), axis=1), 1e-10)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(normed / scale[:, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

    tl.store(out_q_ptr + row_i64 * H + col_2d, q, mask=m_2d)
    tl.store(out_s_ptr + row_i64 * NUM_GROUPS + g_ids, scale, mask=g_mask)


def multimodal_rmsnorm_and_fp8_128(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse 1- or N-modality ``(weight + 1)`` RMSNorm with dynamic group-128 FP8 quantization."""
    if x_2d.ndim != 2 or x_2d.shape[1] % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"Expected 2D input with H divisible by {FP8_BLOCK_SIZE}, got {tuple(x_2d.shape)}")
    m, h = x_2d.shape
    num_groups = h // FP8_BLOCK_SIZE
    if m == 0:
        return (
            empty_fp8_like_shape((0, h), device=x_2d.device),
            torch.empty((0, num_groups), dtype=torch.float32, device=x_2d.device),
        )
    if (
        HAS_TRITON
        and current_omni_platform.is_musa()
        and x_2d.device.type == "musa"
        and x_2d.stride(-1) == 1
        and h <= 8192
    ):
        w_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        pm_c = (
            permuted_modality_mapping
            if permuted_modality_mapping.is_contiguous()
            else permuted_modality_mapping.contiguous()
        )
        out_q = empty_fp8_like_shape((m, h), device=x_2d.device)
        out_s = torch.empty((m, num_groups), dtype=torch.float32, device=x_2d.device)
        if try_tl_multimodal_rmsnorm_and_fp8_128(
            x_2d,
            w_c,
            pm_c,
            out_q,
            out_s,
            num_modality=num_modality,
            eps=float(eps),
        ):
            return out_q, out_s
        groups_pad = max(1, triton.next_power_of_2(num_groups))
        num_warps = 8 if groups_pad >= 16 else 4
        _multimodal_rmsnorm_and_fp8_group128_quant_kernel[(m,)](
            x_2d,
            w_c,
            pm_c,
            out_q,
            out_s,
            m,
            x_2d.stride(0),
            float(eps),
            H=h,
            NUM_GROUPS=num_groups,
            GROUPS_PAD=groups_pad,
            MULTI_MOD=(num_modality > 1),
            num_warps=num_warps,
        )
        return out_q, out_s

    x_f32 = x_2d.float()
    normed = x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + float(eps))
    if num_modality == 1:
        normed = normed * (norm_weight.view(1, h).float() + 1.0)
    else:
        w_mod = (norm_weight.view(num_modality, h).float() + 1.0).index_select(0, permuted_modality_mapping)
        normed = normed * w_mod
    return quantize_activation_per_token_group128_torch(normed.to(x_2d.dtype), group_size=FP8_BLOCK_SIZE)


def _fp8_block128_moe_norm_input_proj_fake(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    num_modality: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del norm_weight, permuted_modality_mapping, split_ws, shared_ws, mod_ws_3d, group_size_i32, num_modality, eps
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    m = x_2d.shape[0]
    return (
        x_2d.new_empty((m, split_w.shape[0]), dtype=out_dtype),
        x_2d.new_empty((m, shared_w.shape[0]), dtype=out_dtype),
        x_2d.new_empty((m, mod_w_3d.shape[1]), dtype=out_dtype),
    )


def _fp8_block128_moe_norm_input_proj_impl(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    num_modality: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, _ = x_2d.shape
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if m == 0:
        return (
            torch.empty((0, split_w.shape[0]), dtype=out_dtype, device=x_2d.device),
            torch.empty((0, shared_w.shape[0]), dtype=out_dtype, device=x_2d.device),
            torch.empty((0, mod_w_3d.shape[1]), dtype=out_dtype, device=x_2d.device),
        )
    x_q, x_s = multimodal_rmsnorm_and_fp8_128(
        x_2d,
        norm_weight,
        permuted_modality_mapping,
        num_modality=int(num_modality),
        eps=float(eps),
    )
    routed_out = _fp8_dense_gemm_nt_prequant(x_q, x_s, split_w, split_ws, out_dtype)
    shared_fc1_out = _fp8_dense_gemm_nt_prequant(x_q, x_s, shared_w, shared_ws, out_dtype)
    mod_fc1_out = _fp8_grouped_gemm_prequant(x_q, x_s, mod_w_3d, mod_ws_3d, group_size_i32, out_dtype)
    return routed_out, shared_fc1_out, mod_fc1_out


if _magi_register_custom_op is not None:
    _fp8_block128_moe_norm_input_proj_op = _magi_register_custom_op(
        name="magi2::fp8_block128_moe_norm_input_proj",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_moe_norm_input_proj_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_moe_norm_input_proj_impl)
else:
    _fp8_block128_moe_norm_input_proj_op = torch.library.custom_op(
        "magi2::fp8_block128_moe_norm_input_proj",
        mutates_args=(),
    )(_fp8_block128_moe_norm_input_proj_impl)
    _fp8_block128_moe_norm_input_proj_op.register_fake(_fp8_block128_moe_norm_input_proj_fake)


def fp8_block128_moe_norm_input_proj(
    tensor: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    split_w: torch.Tensor,
    split_ws: torch.Tensor,
    shared_w: torch.Tensor,
    shared_ws: torch.Tensor,
    mod_w_3d: torch.Tensor,
    mod_ws_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse ``pre_norm`` + single-quant group-128 FP8 + ``(split_linear, shared_fc1, mod_shared_fc1)``."""
    orig_shape = tensor.shape
    rows_per_token = math.prod(orig_shape[1:-1]) if tensor.ndim > 2 else 1
    x_2d = tensor.reshape(-1, orig_shape[-1])
    eff_group_size = group_size_i32 if rows_per_token == 1 else (group_size_i32 * rows_per_token)
    eff_perm_mod = (
        permuted_modality_mapping
        if rows_per_token == 1
        else permuted_modality_mapping.repeat_interleave(rows_per_token)
    )
    routed, shared_fc1, mod_fc1 = _fp8_block128_moe_norm_input_proj_op(
        x_2d,
        norm_weight,
        eff_perm_mod,
        split_w,
        split_ws,
        shared_w,
        shared_ws,
        mod_w_3d,
        mod_ws_3d,
        eff_group_size,
        int(num_modality),
        float(eps),
    )
    return (
        routed.reshape(*orig_shape[:-1], split_w.shape[0]),
        shared_fc1.reshape(*orig_shape[:-1], shared_w.shape[0]),
        mod_fc1.reshape(*orig_shape[:-1], mod_w_3d.shape[1]),
    )


def _fp8_block128_dense_mlp_single_fake(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    up_w: torch.Tensor,
    up_ws: torch.Tensor,
    down_w: torch.Tensor,
    down_ws: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del norm_weight, up_w, up_ws, down_ws, eps
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return x_2d.new_empty((x_2d.shape[0], down_w.shape[0]), dtype=out_dtype)


def _fp8_block128_dense_mlp_single_impl(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    up_w: torch.Tensor,
    up_ws: torch.Tensor,
    down_w: torch.Tensor,
    down_ws: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if x_2d.shape[0] == 0:
        return torch.empty((0, down_w.shape[0]), dtype=out_dtype, device=x_2d.device)
    x_q, x_s = multimodal_rmsnorm_and_fp8_128(
        x_2d,
        norm_weight,
        norm_weight,
        num_modality=1,
        eps=float(eps),
    )
    up_out = _fp8_dense_gemm_nt_prequant(x_q, x_s, up_w, up_ws, out_dtype)
    h_q, h_s = interleaved_swiglu7_and_fp8_128(up_out)
    return _fp8_dense_gemm_nt_prequant(h_q, h_s, down_w, down_ws, out_dtype)


def _fp8_block128_dense_mlp_grouped_fake(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    group_size_i32: torch.Tensor,
    up_w_3d: torch.Tensor,
    up_ws_3d: torch.Tensor,
    down_w_3d: torch.Tensor,
    down_ws_3d: torch.Tensor,
    num_modality: int,
    eps: float,
) -> torch.Tensor:
    del norm_weight, permuted_modality_mapping, group_size_i32, up_w_3d, up_ws_3d, down_ws_3d, num_modality, eps
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return x_2d.new_empty((x_2d.shape[0], down_w_3d.shape[1]), dtype=out_dtype)


def _fp8_block128_dense_mlp_grouped_impl(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    group_size_i32: torch.Tensor,
    up_w_3d: torch.Tensor,
    up_ws_3d: torch.Tensor,
    down_w_3d: torch.Tensor,
    down_ws_3d: torch.Tensor,
    num_modality: int,
    eps: float,
) -> torch.Tensor:
    out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if x_2d.shape[0] == 0:
        return torch.empty((0, down_w_3d.shape[1]), dtype=out_dtype, device=x_2d.device)
    x_q, x_s = multimodal_rmsnorm_and_fp8_128(
        x_2d,
        norm_weight,
        permuted_modality_mapping,
        num_modality=int(num_modality),
        eps=float(eps),
    )
    up_out = _fp8_grouped_gemm_prequant(x_q, x_s, up_w_3d, up_ws_3d, group_size_i32, out_dtype)
    h_q, h_s = interleaved_swiglu7_and_fp8_128(up_out)
    return _fp8_grouped_gemm_prequant(h_q, h_s, down_w_3d, down_ws_3d, group_size_i32, out_dtype)


if _magi_register_custom_op is not None:
    _fp8_block128_dense_mlp_single_op = _magi_register_custom_op(
        name="magi2::fp8_block128_dense_mlp_single",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_dense_mlp_single_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_dense_mlp_single_impl)
    _fp8_block128_dense_mlp_grouped_op = _magi_register_custom_op(
        name="magi2::fp8_block128_dense_mlp_grouped",
        mutates_args=(),
        infer_output_meta_fn=_fp8_block128_dense_mlp_grouped_fake,
        is_compute_sensitive=True,
    )(_fp8_block128_dense_mlp_grouped_impl)
else:
    _fp8_block128_dense_mlp_single_op = torch.library.custom_op(
        "magi2::fp8_block128_dense_mlp_single",
        mutates_args=(),
    )(_fp8_block128_dense_mlp_single_impl)
    _fp8_block128_dense_mlp_single_op.register_fake(_fp8_block128_dense_mlp_single_fake)
    _fp8_block128_dense_mlp_grouped_op = torch.library.custom_op(
        "magi2::fp8_block128_dense_mlp_grouped",
        mutates_args=(),
    )(_fp8_block128_dense_mlp_grouped_impl)
    _fp8_block128_dense_mlp_grouped_op.register_fake(_fp8_block128_dense_mlp_grouped_fake)


def fp8_block128_dense_mlp_single(
    tensor: torch.Tensor,
    norm_weight: torch.Tensor,
    up_w: torch.Tensor,
    up_ws: torch.Tensor,
    down_w: torch.Tensor,
    down_ws: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run fused 1-modality ``RMSNorm + FP8 quant + up_gate_proj + SwiGLU7 + FP8 quant + down_proj``."""
    orig_shape = tensor.shape
    x_2d = tensor.reshape(-1, orig_shape[-1])
    out = _fp8_block128_dense_mlp_single_op(x_2d, norm_weight, up_w, up_ws, down_w, down_ws, float(eps))
    return out.reshape(*orig_shape[:-1], down_w.shape[0])


def fp8_block128_dense_mlp_grouped(
    tensor: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    group_size_i32: torch.Tensor,
    up_w_3d: torch.Tensor,
    up_ws_3d: torch.Tensor,
    down_w_3d: torch.Tensor,
    down_ws_3d: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run fused N-modality ``RMSNorm + FP8 quant + up_gate_proj + SwiGLU7 + FP8 quant + down_proj``."""
    orig_shape = tensor.shape
    rows_per_token = math.prod(orig_shape[1:-1]) if tensor.ndim > 2 else 1
    x_2d = tensor.reshape(-1, orig_shape[-1])
    eff_group_size = group_size_i32 if rows_per_token == 1 else (group_size_i32 * rows_per_token)
    eff_perm_mod = (
        permuted_modality_mapping
        if rows_per_token == 1
        else permuted_modality_mapping.repeat_interleave(rows_per_token)
    )
    out = _fp8_block128_dense_mlp_grouped_op(
        x_2d,
        norm_weight,
        eff_perm_mod,
        eff_group_size,
        up_w_3d,
        up_ws_3d,
        down_w_3d,
        down_ws_3d,
        int(num_modality),
        float(eps),
    )
    return out.reshape(*orig_shape[:-1], down_w_3d.shape[1])


@triton.jit
def _fused_moe_fp8_gate_up_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    half_N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_asm,
    stride_ask,
    stride_be,
    stride_bk,
    stride_bn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_HALF_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    even_Ks: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
):
    """W8A8 FP8 block-128 grouped gate+up GEMM with fused FP32 SwiGLU7 epilogue.

    ``b_ptr`` holds ``[E, 2 * half_N, K]`` where ``[0:half_N]`` is ``W_gate^T``
    and ``[half_N:2*half_N]`` is ``W_up^T``; ``b_scale_ptr`` holds matching
    ``[E, 2 * (half_N // group_n), K // group_k]`` FP32 block scales.
    """

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(half_N, BLOCK_HALF_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        return

    offs_n = (pid_n * BLOCK_HALF_N + tl.arange(0, BLOCK_HALF_N).to(tl.int64)) % half_N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    src_row = offs_token // top_k

    a_ptrs = a_ptr + (src_row[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_gate_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
    b_up_ptrs = b_gate_ptrs + half_N * stride_bn

    a_scale_base = a_scale_ptr + src_row * stride_asm
    offs_bsn_gate = offs_n // group_n
    offs_bsn_up = (half_N + offs_n) // group_n
    bg_scale_base = b_scale_ptr + off_experts * stride_bse + offs_bsn_gate * stride_bsn
    bu_scale_base = b_scale_ptr + off_experts * stride_bse + offs_bsn_up * stride_bsn

    gate = tl.zeros((BLOCK_SIZE_M, BLOCK_HALF_N), dtype=tl.float32)
    up = tl.zeros((BLOCK_SIZE_M, BLOCK_HALF_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE_K):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b_gate = tl.load(b_gate_ptrs)
            b_up = tl.load(b_up_ptrs)
        else:
            k_mask = offs_k < K - k_start
            a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            b_gate = tl.load(b_gate_ptrs, mask=k_mask[:, None], other=0.0)
            b_up = tl.load(b_up_ptrs, mask=k_mask[:, None], other=0.0)
        ks = k_start // group_k
        a_s = tl.load(a_scale_base + ks * stride_ask, mask=token_mask, other=0.0)
        bg_s = tl.load(bg_scale_base + ks * stride_bsk)
        bu_s = tl.load(bu_scale_base + ks * stride_bsk)
        gate += tl.dot(a, b_gate) * a_s[:, None] * bg_s[None, :]
        up += tl.dot(a, b_up) * a_s[:, None] * bu_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_gate_ptrs += BLOCK_SIZE_K * stride_bk
        b_up_ptrs += BLOCK_SIZE_K * stride_bk

    gate_c = tl.minimum(gate, SWIGLU_LIMIT)
    up_c = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
    out_act = (gate_c * tl.sigmoid(SWIGLU_ALPHA * gate_c) * (up_c + 1.0)).to(compute_type)
    offs_out = pid_n * BLOCK_HALF_N + tl.arange(0, BLOCK_HALF_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_out[None, :]
    tl.store(c_ptrs, out_act, mask=token_mask[:, None] & (offs_out[None, :] < half_N))


@triton.jit
def _fused_moe_fp8_down_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_asm,
    stride_ask,
    stride_be,
    stride_bk,
    stride_bn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    compute_type: tl.constexpr,
    even_Ks: tl.constexpr,
):
    """W8A8 FP8 block-128 grouped down-projection GEMM with routed-weight scaling."""

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
        zeros = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type)
        tl.store(c_ptrs, zeros, mask=token_mask[:, None] & (offs_cn[None, :] < N))
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    a_scale_base = a_scale_ptr + offs_token * stride_asm
    offs_bsn = offs_bn // group_n
    bd_scale_base = b_scale_ptr + off_experts * stride_bse + offs_bsn * stride_bsn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_SIZE_K):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            b = tl.load(b_ptrs)
        else:
            k_mask = offs_k < K - k_start
            a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
        ks = k_start // group_k
        a_s = tl.load(a_scale_base + ks * stride_ask, mask=token_mask, other=0.0)
        b_s = tl.load(bd_scale_base + ks * stride_bsk)
        acc += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
    acc = acc * moe_weight[:, None]
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, acc.to(compute_type), mask=token_mask[:, None] & (offs_cn[None, :] < N))


@triton.jit
def _fused_moe_fp8_gate_up_quant_kernel(
    a_ptr,
    a_scale_ptr,
    w13_ptr,
    w13_scale_ptr,
    out_q_ptr,
    out_s_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    half_N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_asm,
    stride_ask,
    stride_we,
    stride_wk,
    stride_wn,
    stride_wse,
    stride_wsk,
    stride_wsn,
    stride_om,
    stride_on,
    stride_osm,
    stride_osn,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_HALF_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    even_Ks: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
):
    """Fused W8A8 gate/up grouped GEMM + SwiGLU7 + in-register FP8 group-128 quant."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(half_N, BLOCK_HALF_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        return

    offs_hn = (pid_n * BLOCK_HALF_N + tl.arange(0, BLOCK_HALF_N).to(tl.int64)) % half_N
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_rows = offs_token // top_k
    a_ptrs = a_ptr + (a_rows[:, None] * stride_am + offs_k[None, :] * stride_ak)
    wg_ptrs = w13_ptr + off_experts * stride_we + (offs_k[:, None] * stride_wk + offs_hn[None, :] * stride_wn)
    wu_ptrs = (
        w13_ptr + off_experts * stride_we + (offs_k[:, None] * stride_wk + (half_N + offs_hn[None, :]) * stride_wn)
    )

    n_block_idx = (pid_n * BLOCK_HALF_N) // group_n
    up_n_block_idx = (half_N + pid_n * BLOCK_HALF_N) // group_n
    wgs_base = w13_scale_ptr + off_experts * stride_wse + n_block_idx * stride_wsn
    wus_base = w13_scale_ptr + off_experts * stride_wse + up_n_block_idx * stride_wsn

    acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_HALF_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_HALF_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if even_Ks:
            a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            wg = tl.load(wg_ptrs)
            wu = tl.load(wu_ptrs)
        else:
            k_mask = offs_k < K - k * BLOCK_SIZE_K
            a = tl.load(a_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            wg = tl.load(wg_ptrs, mask=k_mask[:, None], other=0.0)
            wu = tl.load(wu_ptrs, mask=k_mask[:, None], other=0.0)
        ks = (k * BLOCK_SIZE_K) // group_k
        a_s = tl.load(a_scale_ptr + a_rows * stride_asm + ks * stride_ask, mask=token_mask, other=0.0)
        wg_s = tl.load(wgs_base + ks * stride_wsk)
        wu_s = tl.load(wus_base + ks * stride_wsk)
        acc_gate += tl.dot(a, wg) * (a_s[:, None] * wg_s)
        acc_up += tl.dot(a, wu) * (a_s[:, None] * wu_s)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        wg_ptrs += BLOCK_SIZE_K * stride_wk
        wu_ptrs += BLOCK_SIZE_K * stride_wk

    gate_c = tl.minimum(acc_gate, SWIGLU_LIMIT)
    up_c = tl.minimum(tl.maximum(acc_up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = gate_c * tl.sigmoid(SWIGLU_ALPHA * gate_c) * (up_c + 1.0)

    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(act / scale[:, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

    offs_cn = (pid_n * BLOCK_HALF_N + tl.arange(0, BLOCK_HALF_N)).to(tl.int64)
    c_mask = token_mask[:, None] & (offs_cn[None, :] < half_N)
    tl.store(out_q_ptr + stride_om * offs_token[:, None] + stride_on * offs_cn[None, :], q, mask=c_mask)
    tl.store(out_s_ptr + stride_osm * offs_token + stride_osn * pid_n, scale, mask=token_mask)


def select_fp8_moe_block_m(num_routes: int, num_experts: int) -> int:
    """Choose Triton route-alignment block_m to stay within S5000 register budget."""

    del num_routes, num_experts
    forced = os.environ.get("MAGI2_FP8_MOE_BLOCK_M")
    if forced:
        value = int(forced)
        if value <= 0:
            raise ValueError(f"MAGI2_FP8_MOE_BLOCK_M must be positive, got {forced}")
        return value
    if current_omni_platform.is_musa():
        return 64
    return 128


def fp8_triton_moe_forward(
    x_heads: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    packed_w13: torch.Tensor,
    packed_w13_scale: torch.Tensor,
    w2_nt: torch.Tensor,
    w2_nt_scale: torch.Tensor,
    align_routes_fn: Any,
    route_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    block_m: int | None = None,
) -> torch.Tensor:
    """Run MAGI-2 Multi-Head MoE via W8A8 FP8 block-128 Triton grouped GEMMs."""

    if not HAS_TRITON:
        raise RuntimeError("Triton is required for fp8_triton_moe_forward")

    num_tokens, num_heads, hidden_size = x_heads.shape
    top_k = probabilities.shape[-1]
    num_experts = packed_w13.shape[0]
    if num_experts % num_heads:
        raise ValueError("expert bank must be divisible by local MoE heads")
    if num_tokens == 0:
        return torch.zeros_like(x_heads)

    num_routes = num_tokens * num_heads * top_k
    if block_m is None:
        block_m = select_fp8_moe_block_m(num_routes, num_experts)

    experts_per_head = num_experts // num_heads
    head_offsets = torch.arange(0, num_experts, experts_per_head, device=x_heads.device, dtype=torch.int32)
    token_major_ids = indices.transpose(0, 1).to(torch.int32, memory_format=torch.contiguous_format)
    route_ids = (token_major_ids + head_offsets.view(1, num_heads, 1)).view(num_tokens * num_heads, top_k)
    route_weights = probabilities.transpose(0, 1).reshape(num_tokens * num_heads, top_k).contiguous()
    sorted_ids, expert_ids, num_padded = align_routes_fn(route_ids, num_experts, block_m, route_buffers)

    hidden = x_heads.reshape(num_tokens * num_heads, hidden_size).contiguous()
    a1_fp8, a1_scale = per_token_group_quant_fp8_128(hidden)

    half_n = packed_w13.shape[1] // 2
    use_fused_epilogue_quant = (
        current_omni_platform.is_musa()
        and block_m == 64
        and half_n >= FP8_BLOCK_SIZE
        and half_n % FP8_BLOCK_SIZE == 0
        and hidden_size % FP8_BLOCK_SIZE == 0
    )

    if current_omni_platform.is_musa():
        block_half_n = (
            FP8_BLOCK_SIZE
            if use_fused_epilogue_quant
            else ((128 if block_m >= 128 else 64) if half_n >= 64 else triton.next_power_of_2(half_n))
        )
        block_n_down = (
            (256 if (block_m >= 128 and hidden_size >= 256) else 128)
            if hidden_size >= 128
            else triton.next_power_of_2(hidden_size)
        )
        num_warps = 16
        num_stages = 1
    else:
        block_half_n = 64 if half_n >= 64 else triton.next_power_of_2(half_n)
        block_n_down = 128 if hidden_size >= 128 else triton.next_power_of_2(hidden_size)
        num_warps = 4
        num_stages = 2
    block_k = 128 if (hidden_size >= 128 and half_n >= 128) else 64
    compute_type = tl.bfloat16 if x_heads.dtype == torch.bfloat16 else tl.float16

    grid_w13 = (triton.cdiv(sorted_ids.shape[0], block_m) * triton.cdiv(half_n, block_half_n),)
    if use_fused_epilogue_quant:
        a2_fp8 = empty_fp8_like_shape((num_routes, half_n), device=x_heads.device)
        a2_scale = torch.empty((num_routes, half_n // FP8_BLOCK_SIZE), device=x_heads.device, dtype=torch.float32)
        _fused_moe_fp8_gate_up_quant_kernel[grid_w13](
            a1_fp8,
            a1_scale,
            packed_w13,
            packed_w13_scale,
            a2_fp8,
            a2_scale,
            sorted_ids,
            expert_ids,
            num_padded,
            half_n,
            hidden_size,
            sorted_ids.shape[0],
            num_routes,
            a1_fp8.stride(0),
            a1_fp8.stride(1),
            a1_scale.stride(0),
            a1_scale.stride(1),
            packed_w13.stride(0),
            packed_w13.stride(2),
            packed_w13.stride(1),
            packed_w13_scale.stride(0),
            packed_w13_scale.stride(2),
            packed_w13_scale.stride(1),
            a2_fp8.stride(0),
            a2_fp8.stride(1),
            a2_scale.stride(0),
            a2_scale.stride(1),
            group_n=FP8_BLOCK_SIZE,
            group_k=FP8_BLOCK_SIZE,
            BLOCK_SIZE_M=block_m,
            BLOCK_HALF_N=block_half_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=16,
            top_k=top_k,
            even_Ks=(hidden_size % block_k == 0),
            SWIGLU_ALPHA=1.702,
            SWIGLU_LIMIT=7.0,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        intermediate = torch.empty((num_routes, half_n), device=x_heads.device, dtype=x_heads.dtype)
        _fused_moe_fp8_gate_up_kernel[grid_w13](
            a1_fp8,
            a1_scale,
            packed_w13,
            packed_w13_scale,
            intermediate,
            sorted_ids,
            expert_ids,
            num_padded,
            half_n,
            hidden_size,
            sorted_ids.shape[0],
            num_routes,
            a1_fp8.stride(0),
            a1_fp8.stride(1),
            a1_scale.stride(0),
            a1_scale.stride(1),
            packed_w13.stride(0),
            packed_w13.stride(2),
            packed_w13.stride(1),
            packed_w13_scale.stride(0),
            packed_w13_scale.stride(2),
            packed_w13_scale.stride(1),
            intermediate.stride(0),
            intermediate.stride(1),
            group_n=FP8_BLOCK_SIZE,
            group_k=FP8_BLOCK_SIZE,
            BLOCK_SIZE_M=block_m,
            BLOCK_HALF_N=block_half_n,
            BLOCK_SIZE_K=block_k,
            GROUP_SIZE_M=16,
            top_k=top_k,
            compute_type=compute_type,
            even_Ks=(hidden_size % block_k == 0),
            SWIGLU_ALPHA=1.702,
            SWIGLU_LIMIT=7.0,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        a2_fp8, a2_scale = per_token_group_quant_fp8_128(intermediate)
    route_output = torch.empty((num_tokens * num_heads, top_k, hidden_size), device=x_heads.device, dtype=x_heads.dtype)
    grid_w2 = (triton.cdiv(sorted_ids.shape[0], block_m) * triton.cdiv(hidden_size, block_n_down),)
    _fused_moe_fp8_down_kernel[grid_w2](
        a2_fp8,
        a2_scale,
        w2_nt,
        w2_nt_scale,
        route_output,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        hidden_size,
        half_n,
        sorted_ids.shape[0],
        num_routes,
        a2_fp8.stride(0),
        a2_fp8.stride(1),
        a2_scale.stride(0),
        a2_scale.stride(1),
        w2_nt.stride(0),
        w2_nt.stride(2),
        w2_nt.stride(1),
        w2_nt_scale.stride(0),
        w2_nt_scale.stride(2),
        w2_nt_scale.stride(1),
        route_output.stride(-2),
        route_output.stride(-1),
        group_n=FP8_BLOCK_SIZE,
        group_k=FP8_BLOCK_SIZE,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n_down,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=16,
        compute_type=compute_type,
        even_Ks=(half_n % block_k == 0),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return route_output.sum(dim=1).view(num_tokens, num_heads, hidden_size)


@triton.jit
def _routing_topk_token_major_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    route_ids_ptr,
    counts_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    stride_h,
    stride_t,
    tiles_per_head,
    route_scale,
    top_k: tl.constexpr,
    top_k_pad: tl.constexpr,
    num_experts: tl.constexpr,
    experts_pad: tl.constexpr,
    block_t: tl.constexpr,
    has_bias: tl.constexpr,
    route_norm: tl.constexpr,
    norm_eps: tl.constexpr,
    precise_exp: tl.constexpr,
    fuse_counts: tl.constexpr,
    counts_stride: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid // tiles_per_head
    tile = pid - head * tiles_per_head

    tok = tile * block_t + tl.arange(0, block_t)
    tmask = tok < num_tokens
    eoff = tl.arange(0, experts_pad)
    eofff = eoff.to(tl.float32)
    emask = eoff < num_experts
    live = tmask[:, None] & emask[None, :]

    base = logits_ptr + head.to(tl.int64) * stride_h
    row_base = base + tok.to(tl.int64) * stride_t
    logits = tl.load(row_base[:, None] + eoff[None, :], mask=live, other=0.0)
    if precise_exp:
        scores = 1.0 / (1.0 + _tl_libdevice.exp(-logits))
    else:
        scores = 1.0 / (1.0 + tl.exp(-logits))
    sel = scores
    if has_bias:
        b = tl.load(bias_ptr + head * num_experts + eoff, mask=emask, other=0.0)
        bcl = tl.minimum(tl.maximum(b, -3.4028234663852886e38), 3.4028234663852886e38)
        sel = sel + tl.where(b == b, bcl, b)[None, :]

    sel = tl.where(sel == sel, sel, float("inf"))
    m = tl.where(live, sel, float("-inf"))

    route_offsets = tl.arange(0, top_k_pad)
    probs = tl.zeros((block_t, top_k_pad), dtype=tl.float32)
    inds = tl.zeros((block_t, top_k_pad), dtype=tl.int32)
    l1 = tl.zeros((block_t,), dtype=tl.float32)
    hbase = head.to(tl.int32) * num_experts

    for k in tl.static_range(0, top_k):
        v = tl.max(m, axis=1)
        hit = m == v[:, None]
        idxf = tl.min(tl.where(hit, eofff[None, :], 1e30), axis=1)
        bidx = idxf.to(tl.int32)
        p = tl.sum(tl.where(eoff[None, :] == bidx[:, None], scores, 0.0), axis=1)
        is_r = route_offsets == k
        probs = tl.where(is_r[None, :], p[:, None], probs)
        inds = tl.where(is_r[None, :], (bidx + hbase)[:, None], inds)
        l1 += tl.abs(p)
        m = tl.where(eofff[None, :] == idxf[:, None], float("-inf"), m)

    if route_norm:
        probs = probs / tl.maximum(l1, norm_eps, propagate_nan=tl.PropagateNan.ALL)[:, None]
    probs = probs * route_scale

    store_mask = tmask[:, None] & (route_offsets[None, :] < top_k)
    tm_row = tok.to(tl.int64) * num_heads + head.to(tl.int64)
    store_offsets = tm_row[:, None] * top_k + route_offsets[None, :]
    tl.store(weights_ptr + store_offsets, probs, mask=store_mask)
    tl.store(route_ids_ptr + store_offsets, inds, mask=store_mask)
    if fuse_counts:
        tl.atomic_add(
            counts_ptr + inds.to(tl.int64) * counts_stride,
            tl.where(store_mask, 1, 0),
            mask=store_mask,
            sem="relaxed",
        )


def can_route_topk_token_major_fused(
    router_logits: torch.Tensor,
    top_k: int,
    score_func: str,
) -> bool:
    if not HAS_TRITON or router_logits.device.type not in ("cuda", "musa"):
        return False
    if score_func != "sigmoid" or router_logits.dtype != torch.float32:
        return False
    if router_logits.ndim != 3 or router_logits.stride(-1) != 1 or router_logits.shape[1] == 0:
        return False
    if top_k <= 0 or top_k > 32:
        return False
    return triton.next_power_of_2(max(16, router_logits.shape[-1])) <= 1024


def route_topk_token_major_fused(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    expert_bias: torch.Tensor | None = None,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
    route_scale: float = 1.0,
    hist_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid top-k routing producing token-major ``(weights, flat_expert_ids)`` (+ optional count)."""

    heads, num_tokens, num_experts = router_logits.shape
    experts_pad = max(16, triton.next_power_of_2(num_experts))
    top_k_pad = max(2, triton.next_power_of_2(top_k))
    # 1 warp per [1, <=256] expert row (block_t == num_warps == 8) keeps every max/min/sum inside 32-lane warp shuffles
    # with zero cross-warp shared-memory synchronization and zero global re-reads while maximizing MP wave occupancy.
    if experts_pad <= 256:
        block_t, num_warps = 8, 8
    elif experts_pad == 512:
        block_t, num_warps = 4, 8
    else:
        block_t, num_warps = 2, 8
    tiles_per_head = triton.cdiv(num_tokens, block_t)
    dense_bias = None
    if expert_bias is not None:
        dense_bias = (
            expert_bias.view(heads, num_experts)
            if (
                expert_bias.dtype == torch.float32
                and expert_bias.is_contiguous()
                and expert_bias.numel() == heads * num_experts
            )
            else expert_bias.view(heads, -1).expand(heads, num_experts).to(torch.float32).contiguous()
        )
    weights = torch.empty((num_tokens * heads, top_k), device=router_logits.device, dtype=torch.float32)
    route_ids = torch.empty((num_tokens * heads, top_k), device=router_logits.device, dtype=torch.int32)
    fuse_counts = hist_buf is not None
    if try_tl_route_topk_token_major_fused(
        router_logits,
        top_k,
        dense_bias=dense_bias,
        weights_out=weights,
        route_ids_out=route_ids,
        hist_buf=hist_buf,
        route_norm=route_norm,
        norm_eps=float(norm_eps),
        route_scale=float(route_scale),
    ):
        return weights, route_ids
    _routing_topk_token_major_kernel[(heads * tiles_per_head,)](
        router_logits,
        dense_bias if dense_bias is not None else router_logits,
        weights,
        route_ids,
        hist_buf if fuse_counts else route_ids,
        num_tokens,
        num_heads=heads,
        stride_h=router_logits.stride(0),
        stride_t=router_logits.stride(1),
        tiles_per_head=tiles_per_head,
        route_scale=float(route_scale),
        top_k=top_k,
        top_k_pad=top_k_pad,
        num_experts=num_experts,
        experts_pad=experts_pad,
        block_t=block_t,
        has_bias=dense_bias is not None,
        route_norm=route_norm,
        norm_eps=norm_eps,
        precise_exp=_HAS_PRECISE_EXP,
        fuse_counts=fuse_counts,
        counts_stride=ROUTING_PAD,
        num_warps=num_warps,
        num_stages=1,
    )
    return weights, route_ids


@triton.jit
def _moe_count_experts_kernel(
    route_ids_ptr,
    counts_ptr,
    num_routes,
    BLOCK: tl.constexpr,
    counts_stride: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    e = tl.load(route_ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(counts_ptr + e.to(tl.int64) * counts_stride, tl.where(mask, 1, 0), mask=mask, sem="relaxed")


@triton.jit
def _moe_excl_cumsum_kernel(
    counts_pad_ptr,
    counts_ptr,
    offsets_ptr,
    write_cursor_ptr,
    num_experts: tl.constexpr,
    experts_pad: tl.constexpr,
    counts_stride: tl.constexpr,
    cursor_stride: tl.constexpr,
):
    offs = tl.arange(0, experts_pad)
    m = offs < num_experts
    c = tl.load(counts_pad_ptr + offs * counts_stride, mask=m, other=0)
    incl = tl.cumsum(c, axis=0)
    excl = incl - c
    tl.store(offsets_ptr + offs, excl, mask=m)
    tl.store(write_cursor_ptr + offs * cursor_stride, excl, mask=m)
    tl.store(counts_ptr + offs, c, mask=m)
    tl.store(counts_pad_ptr + offs * counts_stride, tl.zeros((experts_pad,), dtype=tl.int32), mask=m)


@triton.jit
def _moe_assign_ranks_kernel(
    route_ids_ptr,
    write_offsets_ptr,
    sorted_src_row_ptr,
    inv_perm_ptr,
    num_routes,
    top_k: tl.constexpr,
    BLOCK: tl.constexpr,
    wstride: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    e = tl.load(route_ids_ptr + offs, mask=mask, other=0)
    dst = tl.atomic_add(write_offsets_ptr + e.to(tl.int64) * wstride, tl.where(mask, 1, 0), sem="relaxed")
    tl.store(inv_perm_ptr + offs, dst, mask=mask)
    tl.store(sorted_src_row_ptr + dst, offs // top_k, mask=mask)


@triton.jit
def _moe_gather_a1_coalesced_kernel(
    a1_ptr,
    a1s_ptr,
    sorted_src_row_ptr,
    a1_perm_ptr,
    a1s_perm_ptr,
    num_routes,
    stride_am,
    stride_asm,
    K: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SCALE_BLOCKS_PER_TILE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < num_routes
    src_rows = tl.load(sorted_src_row_ptr + rows, mask=row_mask, other=0).to(tl.int64)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    vals = tl.load(a1_ptr + src_rows[:, None] * stride_am + offs_d[None, :], mask=row_mask[:, None], other=0.0)
    tl.store(a1_perm_ptr + rows[:, None].to(tl.int64) * K + offs_d[None, :], vals, mask=row_mask[:, None])

    offs_kb = pid_d * SCALE_BLOCKS_PER_TILE + tl.arange(0, SCALE_BLOCKS_PER_TILE)
    svals = tl.load(a1s_ptr + src_rows[:, None] * stride_asm + offs_kb[None, :], mask=row_mask[:, None], other=0.0)
    tl.store(a1s_perm_ptr + rows[:, None].to(tl.int64) * K_BLOCKS + offs_kb[None, :], svals, mask=row_mask[:, None])


@triton.jit
def _swiglu7_and_fp8_group128_quant_kernel(
    mm1_ptr,
    out_q_ptr,
    out_s_ptr,
    num_rows,
    half_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SWIGLU_ALPHA: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    USE_I32_INDEX: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < num_rows
    cols = pid_g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)

    stride_in = 2 * half_N
    row_idx = rows if USE_I32_INDEX else rows.to(tl.int64)
    gate_ptrs = mm1_ptr + row_idx[:, None] * stride_in + cols[None, :]
    up_ptrs = gate_ptrs + half_N
    gate = tl.load(gate_ptrs, mask=row_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
    up = tl.load(up_ptrs, mask=row_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

    gate_c = tl.minimum(gate, SWIGLU_LIMIT)
    up_c = tl.minimum(tl.maximum(up, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = gate_c * tl.sigmoid(SWIGLU_ALPHA * gate_c) * (up_c + 1.0)

    amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1e-10)
    scale = amax / 448.0
    q = tl.minimum(tl.maximum(act / scale[:, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

    tl.store(out_q_ptr + row_idx[:, None] * half_N + cols[None, :], q, mask=row_mask[:, None])
    num_groups = half_N // GROUP_SIZE
    tl.store(out_s_ptr + row_idx * num_groups + pid_g, scale, mask=row_mask)


@triton.jit
def _moe_unpermute_weighted_sum_kernel(
    mm2_ptr,
    inv_perm_ptr,
    weights_ptr,
    out_ptr,
    num_rows,
    top_k: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < num_rows
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    acc = tl.zeros((ROWS_PER_CTA, BLOCK_D), dtype=tl.float32)
    for k in tl.static_range(0, top_k):
        r_idx = rows.to(tl.int64) * top_k + k
        src_row = tl.load(inv_perm_ptr + r_idx, mask=row_mask, other=0).to(tl.int64)
        w = tl.load(weights_ptr + r_idx, mask=row_mask, other=0.0).to(tl.float32)
        val = tl.load(mm2_ptr + src_row[:, None] * D + offs_d[None, :], mask=row_mask[:, None], other=0.0).to(
            tl.float32
        )
        acc += val * w[:, None]

    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * D + offs_d[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )


def _is_musa_mp31_or_newer(device: torch.device) -> bool:
    if device.type != "musa":
        return False
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return False
    idx = musa.current_device() if device.index is None else int(device.index)
    cached = _MUSA_MP31_CACHE.get(idx)
    if cached is None:
        major, minor = musa.get_device_capability(idx)
        cached = (int(major) * 10 + int(minor)) >= 31
        _MUSA_MP31_CACHE[idx] = cached
    return cached


def can_use_fp8_mubin_moe(
    x_heads: torch.Tensor,
    packed_w13: torch.Tensor,
) -> bool:
    if not HAS_TRITON or _mate_ragged_m_moe_gemm_8bit is None:
        return False
    if not (current_omni_platform.is_musa() and x_heads.device.type == "musa"):
        return False
    if x_heads.dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
        return False
    hidden_size = x_heads.shape[-1]
    half_n = packed_w13.shape[1] // 2
    return (
        hidden_size >= FP8_BLOCK_SIZE
        and hidden_size % FP8_BLOCK_SIZE == 0
        and half_n >= FP8_BLOCK_SIZE
        and half_n % FP8_BLOCK_SIZE == 0
    )


def can_use_fused_moe_w13_swiglu(
    x_heads: torch.Tensor,
    packed_w13: torch.Tensor,
) -> bool:
    if _mate_ragged_m_moe_gemm_swiglu_8bit is None:
        return False
    if not _env_bool("MAGI2_FUSED_MOE_W13", True):
        return False
    if not can_use_fp8_mubin_moe(x_heads, packed_w13):
        return False
    num_experts = packed_w13.shape[0]
    if not (0 < num_experts <= _MAX_FUSED_MOE_W13_EXPERTS):
        return False
    return _is_musa_mp31_or_newer(x_heads.device)


def fp8_mubin_moe_forward(
    x_heads: torch.Tensor,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
    packed_w13: torch.Tensor,
    packed_w13_scale: torch.Tensor,
    w2_nt: torch.Tensor,
    w2_nt_scale: torch.Tensor,
    mubin_buffers: tuple[torch.Tensor, ...] | None = None,
    *,
    prequant_a1: tuple[torch.Tensor, torch.Tensor] | None = None,
    counts_prepopulated: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run MAGI-2 Multi-Head MoE via MUSA MATE ``mubin`` W8A8 block-128 grouped GEMMs."""

    if _mate_ragged_m_moe_gemm_8bit is None:
        raise RuntimeError("mate.gemm.ragged_m_moe_gemm_8bit is required for fp8_mubin_moe_forward")

    num_tokens, num_heads, hidden_size = x_heads.shape
    resolved_out_dtype = (
        out_dtype
        if out_dtype is not None
        else (x_heads.dtype if x_heads.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16)
    )
    if num_tokens == 0:
        return torch.zeros((0, num_heads, hidden_size), dtype=resolved_out_dtype, device=x_heads.device)

    m_rows = num_tokens * num_heads
    top_k = route_weights.shape[-1]
    num_routes = m_rows * top_k
    num_experts = packed_w13.shape[0]
    half_n = packed_w13.shape[1] // 2
    device = x_heads.device

    if prequant_a1 is not None:
        a1_fp8, a1_scale = prequant_a1
        a1_fp8 = a1_fp8.reshape(m_rows, hidden_size)
        if a1_fp8.stride(-1) != 1:
            a1_fp8 = copy_fp8_bytes_(empty_fp8_like_shape((m_rows, hidden_size), device=device), a1_fp8)
        a1_scale = a1_scale.reshape(m_rows, hidden_size // FP8_BLOCK_SIZE)
        if a1_scale.stride(-1) != 1:
            a1_scale = a1_scale.contiguous()
    else:
        hidden = x_heads.reshape(m_rows, hidden_size)
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()
        a1_fp8, a1_scale = per_token_group_quant_fp8_128(hidden)

    if (
        mubin_buffers is not None
        and len(mubin_buffers) == 4
        and mubin_buffers[0].numel() == num_experts
        and mubin_buffers[2].numel() == num_experts * ROUTING_PAD
        and mubin_buffers[0].device == device
    ):
        counts_buf, offsets_buf, hist_buf, cursor_buf = mubin_buffers
    else:
        counts_prepopulated = False
        counts_buf = torch.empty((num_experts,), device=device, dtype=torch.int32)
        offsets_buf = torch.empty((num_experts,), device=device, dtype=torch.int32)
        hist_buf = torch.zeros((num_experts * ROUTING_PAD,), device=device, dtype=torch.int32)
        cursor_buf = torch.zeros((num_experts * ROUTING_PAD,), device=device, dtype=torch.int32)

    if not counts_prepopulated:
        _moe_count_experts_kernel[(triton.cdiv(num_routes, 1024),)](
            route_ids, hist_buf, num_routes, BLOCK=1024, counts_stride=ROUTING_PAD, num_warps=4
        )
    experts_pad = max(16, triton.next_power_of_2(num_experts))
    if experts_pad <= 4096:
        _moe_excl_cumsum_kernel[(1,)](
            hist_buf,
            counts_buf,
            offsets_buf,
            cursor_buf,
            num_experts=num_experts,
            experts_pad=experts_pad,
            counts_stride=ROUTING_PAD,
            cursor_stride=ROUTING_PAD,
            num_warps=8,
        )
    else:
        counts_view = hist_buf[::ROUTING_PAD]
        counts_buf.copy_(counts_view)
        torch.cumsum(counts_buf, dim=0, dtype=torch.int32, out=offsets_buf)
        offsets_buf.sub_(counts_buf)
        cursor_buf[::ROUTING_PAD].copy_(offsets_buf)
        counts_view.zero_()

    sorted_src_row = torch.empty((num_routes,), device=device, dtype=torch.int32)
    inv_perm = torch.empty((num_routes,), device=device, dtype=torch.int32)
    if not try_tl_moe_assign_ranks(
        route_ids,
        cursor_buf,
        sorted_src_row,
        inv_perm,
        num_experts=num_experts,
        top_k=top_k,
    ):
        _moe_assign_ranks_kernel[(triton.cdiv(num_routes, 256),)](
            route_ids,
            cursor_buf,
            sorted_src_row,
            inv_perm,
            num_routes,
            top_k=top_k,
            BLOCK=256,
            wstride=ROUTING_PAD,
            num_warps=4,
        )

    block_d = 256 if (hidden_size % 256 == 0) else 128
    d_tiles = hidden_size // block_d
    a1_perm = empty_fp8_like_shape((num_routes, hidden_size), device=device)
    a1s_perm = torch.empty((num_routes, hidden_size // FP8_BLOCK_SIZE), device=device, dtype=torch.float32)
    _moe_gather_a1_coalesced_kernel[(triton.cdiv(num_routes, 16), d_tiles)](
        a1_fp8,
        a1_scale,
        sorted_src_row,
        a1_perm,
        a1s_perm,
        num_routes,
        a1_fp8.stride(0),
        a1_scale.stride(0),
        K=hidden_size,
        K_BLOCKS=hidden_size // FP8_BLOCK_SIZE,
        BLOCK_D=block_d,
        SCALE_BLOCKS_PER_TILE=block_d // FP8_BLOCK_SIZE,
        ROWS_PER_CTA=16,
        num_warps=4,
    )

    a2_fp8 = empty_fp8_like_shape((num_routes, half_n), device=device)
    a2_scale = torch.empty((num_routes, half_n // FP8_BLOCK_SIZE), device=device, dtype=torch.float32)
    if can_use_fused_moe_w13_swiglu(x_heads, packed_w13):
        _mate_ragged_m_moe_gemm_swiglu_8bit(
            (a1_perm, a1s_perm),
            (packed_w13, packed_w13_scale),
            counts_buf,
            (a2_fp8, a2_scale),
            gemm_mode="per_expert",
            scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            num_mp=_MOE_GEMM_NUM_MP,
        )
    else:
        mm1_out = torch.empty((num_routes, 2 * half_n), device=device, dtype=resolved_out_dtype)
        _mate_ragged_m_moe_gemm_8bit(
            (a1_perm, a1s_perm),
            (packed_w13, packed_w13_scale),
            counts_buf,
            mm1_out,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
            scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
            backend=_MOE_GEMM_BACKEND,
            alignment_m=_MOE_GEMM_ALIGNMENT_M,
            num_mp=_MOE_GEMM_NUM_MP,
        )
        use_i32_index = (num_routes * 2 * half_n) < (1 << 31)
        _swiglu7_and_fp8_group128_quant_kernel[(triton.cdiv(num_routes, 8), half_n // FP8_BLOCK_SIZE)](
            mm1_out,
            a2_fp8,
            a2_scale,
            num_routes,
            half_N=half_n,
            GROUP_SIZE=FP8_BLOCK_SIZE,
            SWIGLU_ALPHA=1.702,
            SWIGLU_LIMIT=7.0,
            ROWS_PER_CTA=8,
            USE_I32_INDEX=use_i32_index,
            num_warps=4,
        )

    mm2_out = torch.empty((num_routes, hidden_size), device=device, dtype=resolved_out_dtype)
    _mate_ragged_m_moe_gemm_8bit(
        (a2_fp8, a2_scale),
        (w2_nt, w2_nt_scale),
        counts_buf,
        mm2_out,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
        backend=_MOE_GEMM_BACKEND,
        alignment_m=_MOE_GEMM_ALIGNMENT_M,
        num_mp=_MOE_GEMM_NUM_MP,
    )

    out_flat = torch.empty((m_rows, hidden_size), device=device, dtype=resolved_out_dtype)
    if not try_tl_moe_unpermute_weighted_sum(
        mm2_out,
        inv_perm,
        route_weights,
        out_flat,
    ):
        _moe_unpermute_weighted_sum_kernel[(triton.cdiv(m_rows, 8), d_tiles)](
            mm2_out,
            inv_perm,
            route_weights,
            out_flat,
            m_rows,
            top_k=top_k,
            D=hidden_size,
            BLOCK_D=block_d,
            ROWS_PER_CTA=8,
            num_warps=4,
        )
    return out_flat.view(num_tokens, num_heads, hidden_size)


def fp8_deepgemm_moe_forward(
    x_heads: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    packed_w13: torch.Tensor,
    packed_w13_scale: torch.Tensor,
    w2_nt: torch.Tensor,
    w2_nt_scale: torch.Tensor,
    swiglu7_pair_fn: Any,
) -> torch.Tensor:
    """Optional DeepGEMM ``m_grouped_fp8_gemm_nt_contiguous`` MoE backend."""

    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        compute_aligned_M_and_alignment,
        deepgemm_moe_permute,
        deepgemm_unpermute_and_reduce,
    )
    from vllm.utils.deep_gemm import (
        get_mk_alignment_for_contiguous_layout,
        m_grouped_fp8_gemm_nt_contiguous,
        mk_alignment_scope,
    )

    num_tokens, num_heads, hidden_size = x_heads.shape
    if num_tokens == 0:
        return torch.zeros_like(x_heads)
    top_k = probabilities.shape[-1]
    num_experts = packed_w13.shape[0]
    experts_per_head = num_experts // num_heads

    head_offsets = torch.arange(0, num_experts, experts_per_head, device=x_heads.device, dtype=torch.int32)
    token_major_ids = indices.transpose(0, 1).to(torch.int32, memory_format=torch.contiguous_format)
    topk_ids = (token_major_ids + head_offsets.view(1, num_heads, 1)).view(num_tokens * num_heads, top_k)
    topk_weights = probabilities.transpose(0, 1).reshape(num_tokens * num_heads, top_k).contiguous()

    hidden = x_heads.reshape(num_tokens * num_heads, hidden_size).contiguous()
    a1q, a1q_scale = per_token_group_quant_fp8_128(hidden)
    m_rows = topk_ids.size(0)
    align = get_mk_alignment_for_contiguous_layout()[0]
    m_sum, _ = compute_aligned_M_and_alignment(
        M=m_rows,
        num_topk=top_k,
        local_num_experts=num_experts,
        alignment=align,
        expert_tokens_meta=None,
    )
    a1q_perm = empty_fp8_like_shape((m_sum, hidden_size), device=x_heads.device)
    a1q_p, a1q_s_p, expert_ids, inv_perm, align_used = deepgemm_moe_permute(
        aq=a1q,
        aq_scale=a1q_scale,
        topk_ids=topk_ids,
        local_num_experts=num_experts,
        expert_map=None,
        expert_tokens_meta=None,
        aq_out=a1q_perm,
    )
    n_w13 = packed_w13.size(1)
    half_n = n_w13 // 2
    with mk_alignment_scope(align_used):
        mm1_out = torch.empty((m_sum, n_w13), dtype=torch.bfloat16, device=x_heads.device)
        m_grouped_fp8_gemm_nt_contiguous(
            (a1q_p, a1q_s_p.contiguous()),
            (packed_w13, packed_w13_scale.contiguous()),
            mm1_out,
            expert_ids,
        )
        act = swiglu7_pair_fn(mm1_out[:, :half_n], mm1_out[:, half_n:])
        a2q, a2q_scale = per_token_group_quant_fp8_128(act.contiguous())
        mm2_out = torch.empty((m_sum, hidden_size), dtype=torch.bfloat16, device=x_heads.device)
        m_grouped_fp8_gemm_nt_contiguous(
            (a2q, a2q_scale.contiguous()),
            (w2_nt, w2_nt_scale.contiguous()),
            mm2_out,
            expert_ids,
        )
    out = torch.empty((m_rows, hidden_size), dtype=torch.bfloat16, device=x_heads.device)
    deepgemm_unpermute_and_reduce(
        a=mm2_out,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        inv_perm=inv_perm,
        expert_map=None,
        output=out,
    )
    return out.to(x_heads.dtype).view(num_tokens, num_heads, hidden_size)


def torch_fp8_mh_moe_forward(
    x_heads: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    swiglu7_pair_fn: Any,
) -> torch.Tensor:
    """Exact W8A8 block-128 dynamic-quant CPU/device reference for Multi-Head MoE."""

    output = torch.zeros_like(x_heads)
    experts_per_head = (expert_offsets.numel() - 1) // x_heads.shape[1]
    for flat_expert in range(expert_offsets.numel() - 1):
        begin = int(expert_offsets[flat_expert].item())
        end = int(expert_offsets[flat_expert + 1].item())
        if begin == end:
            continue
        head = flat_expert // experts_per_head
        token_ids = gather_ids[begin:end].long()
        expert_input = x_heads.index_select(0, token_ids)[:, head].contiguous()
        xq, xs = quantize_activation_per_token_group128_torch(expert_input)
        x_deq = (
            xq.to(torch.float32)
            .view(expert_input.shape[0], -1, FP8_BLOCK_SIZE)
            .mul(xs.unsqueeze(-1))
            .reshape_as(expert_input)
        )
        wg = dequantize_fp8_block128(w_gate[flat_expert], w_gate_scale[flat_expert], out_dtype=torch.float32)
        wu = dequantize_fp8_block128(w_up[flat_expert], w_up_scale[flat_expert], out_dtype=torch.float32)
        gate = (x_deq @ wg).to(x_heads.dtype)
        up = (x_deq @ wu).to(x_heads.dtype)
        hidden = swiglu7_pair_fn(gate, up).contiguous()
        hq, hs = quantize_activation_per_token_group128_torch(hidden)
        h_deq = hq.to(torch.float32).view(hidden.shape[0], -1, FP8_BLOCK_SIZE).mul(hs.unsqueeze(-1)).reshape_as(hidden)
        wd = dequantize_fp8_block128(w_down[flat_expert], w_down_scale[flat_expert], out_dtype=torch.float32)
        expert_output = (h_deq @ wd).mul(probs[begin:end, None].float()).to(output.dtype)
        output[:, head].index_add_(0, token_ids, expert_output)
    return output


def round_up_to_multiple(n: int, mult: int) -> int:
    return math.ceil(n / mult) * mult
