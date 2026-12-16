# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803, N806

"""Fused QKV Norm+RoPE+Ulysses Pack (+ single-quant FP8 SP), block-128 FP8 SageAttention, and fused Attn Output Proj."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ...fp8_block128 import (
    FP8_BLOCK_SIZE,
    FP8_E4M3_MAX,
    _fp8_dense_gemm_nt_prequant,
    _fp8_grouped_gemm_prequant,
    empty_fp8_like_shape,
    quantize_activation_per_token_group128_torch,
)
from ...tilelang_kernels import (
    try_tl_pack_ulysses_bf16_to_fp8_subblocks,
    try_tl_permute_gate_fp8_quant_2d,
    try_tl_qkv_norm_rope_ulysses_pack,
)

try:
    from magi_compiler.api import magi_register_custom_op as _magi_register_custom_op
except (ImportError, ModuleNotFoundError):
    _magi_register_custom_op = None

try:
    from mate import sage_attn_quantized_varlen as _mate_sage_attn_quantized_varlen
except (ImportError, ModuleNotFoundError):
    _mate_sage_attn_quantized_varlen = None

_MP31_CACHE: dict[int, bool] = {}
_MAX_PLAN_CACHE = 32


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _is_musa_mp31_or_newer(device: torch.device | None = None) -> bool:
    if not current_omni_platform.is_musa():
        return False
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        return False
    idx = int(musa.current_device() if device is None or device.index is None else device.index)
    hit = _MP31_CACHE.get(idx)
    if hit is not None:
        return hit
    major, minor = musa.get_device_capability(idx)
    ok = (major, minor) >= (3, 1)
    _MP31_CACHE[idx] = ok
    return ok


def has_mate_fp8_sage_varlen() -> bool:
    """Return ``True`` when MATE exposes ``sage_attn_quantized_varlen``."""
    return callable(_mate_sage_attn_quantized_varlen)


def is_musa_fp8_attention_enabled(
    *,
    fp8_enabled: bool,
    softcap: float = -1.0,
    head_dim: int = 128,
    device: torch.device | None = None,
) -> bool:
    """Return ``True`` when MAGI-2 MUSA block-128 FP8 SageAttention + FP8 Ulysses SP is active."""
    return (
        bool(fp8_enabled)
        and HAS_TRITON
        and softcap <= 0.0
        and head_dim == 128
        and has_mate_fp8_sage_varlen()
        and _is_musa_mp31_or_newer(device)
        and _env_bool("MAGI2_FP8_ATTENTION", True)
    )


def is_musa_fused_qkv_pack_enabled(
    *,
    head_dim: int = 128,
    device: torch.device | None = None,
) -> bool:
    """Return ``True`` when fused MUSA ``QK-RMSNorm + inverse_permute + RoPE + Ulysses Pack`` is active."""
    return (
        HAS_TRITON
        and head_dim == 128
        and current_omni_platform.is_musa()
        and (device is None or device.type == "musa")
        and _env_bool("MAGI2_FUSED_QKV_NORM_ROPE_PACK", True)
    )


def is_musa_fused_attn_output_proj_enabled(
    *,
    fp8_block128: bool,
    head_dim: int = 128,
    device: torch.device | None = None,
) -> bool:
    """Return ``True`` when fused MUSA ``permute + sigmoid(gate) + group-128 FP8 quant + linear_proj`` is active."""
    return (
        bool(fp8_block128)
        and HAS_TRITON
        and head_dim == 128
        and current_omni_platform.is_musa()
        and (device is None or device.type == "musa")
        and _env_bool("MAGI2_FUSED_ATTN_OUTPUT_PROJ", True)
    )


def _register_op(name: str, impl_fn: Any, fake_fn: Any) -> Any:
    if _magi_register_custom_op is not None:
        return _magi_register_custom_op(
            name=name,
            mutates_args=(),
            infer_output_meta_fn=fake_fn,
            is_subgraph_boundary=False,
            is_compute_sensitive=True,
        )(impl_fn)
    op = torch.library.custom_op(name, mutates_args=())(impl_fn)
    op.register_fake(fake_fn)
    return op


@dataclass(frozen=True)
class Fp8UlyssesBlockPlan:
    """Cached rank-local and global block-128 topology for zero-double-quantization FP8 Ulysses SP."""

    seqlens: tuple[int, ...]
    split_sizes: tuple[int, ...]
    rank: int
    world_size: int
    total_tokens: int
    total_blocks: int
    local_num_subblocks: int
    local_starts: torch.Tensor
    local_lens: torch.Tensor
    subblock_counts_by_rank: tuple[int, ...]
    subblock_global_block_id: torch.Tensor
    block_first_sub: torch.Tensor
    block_num_subs: torch.Tensor
    straddled_block_ids: torch.Tensor
    straddled_tok_starts: torch.Tensor
    straddled_tok_ends: torch.Tensor
    token_subblock_id: torch.Tensor
    token_block_id: torch.Tensor
    block_is_straddled: torch.Tensor


_PLAN_CACHE: OrderedDict[tuple[Any, ...], Fp8UlyssesBlockPlan] = OrderedDict()


def resolve_seqlens_from_cu(cu_seqlens: torch.Tensor, total_tokens: int) -> tuple[int, ...]:
    """Extract and cache host segment lengths on a ``cu_seqlens`` tensor without repeat D2H syncs."""
    cached = getattr(cu_seqlens, "_magi2_cached_seqlens", None)
    if isinstance(cached, tuple) and sum(cached) == total_tokens:
        return cached
    cu_list = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
    seqlens = tuple(cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1))
    try:
        object.__setattr__(cu_seqlens, "_magi2_cached_seqlens", seqlens)
    except Exception:
        pass
    return seqlens


def get_fp8_ulysses_block_plan(
    seqlens: tuple[int, ...],
    split_sizes: Sequence[int],
    rank: int,
    world_size: int,
    device: torch.device,
) -> Fp8UlyssesBlockPlan:
    """Build or fetch the cached block-128 sub-block plan for ``(seqlens, split_sizes, rank)``."""
    split_tuple = tuple(int(v) for v in split_sizes)
    key = (seqlens, split_tuple, int(rank), int(world_size), device)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        _PLAN_CACHE.move_to_end(key)
        return hit

    total_tokens = sum(seqlens)
    if sum(split_tuple) != total_tokens:
        raise ValueError(f"split_sizes sum {sum(split_tuple)} != total_tokens {total_tokens}")

    # Global 128-token block spans: [(tok_start, tok_end), ...] across all varlen sequences
    block_spans: list[tuple[int, int]] = []
    seq_off = 0
    for s in seqlens:
        for lb in range(0, s, FP8_BLOCK_SIZE):
            block_spans.append((seq_off + lb, seq_off + min(lb + FP8_BLOCK_SIZE, s)))
        seq_off += s
    total_blocks = len(block_spans)

    # Map every global token -> global block id
    tok_to_blk = [0] * total_tokens
    for b_id, (t0, t1) in enumerate(block_spans):
        for t in range(t0, t1):
            tok_to_blk[t] = b_id

    # Intersect each SP rank's contiguous token slice with global blocks -> ordered sub-blocks!
    # Because both rank slices and global blocks are contiguous and monotonic, all sub-blocks
    # across ranks 0..world_size-1 are strictly monotonic in global block id!
    rank_sub_starts: list[list[int]] = []
    rank_sub_lens: list[list[int]] = []
    all_sub_blk_ids: list[int] = []
    all_sub_tok_ranges: list[tuple[int, int]] = []
    tok_to_sub = [0] * total_tokens

    r_off = 0
    for r_idx, r_len in enumerate(split_tuple):
        starts_r: list[int] = []
        lens_r: list[int] = []
        pos = 0
        while pos < r_len:
            g_pos = r_off + pos
            b_id = tok_to_blk[g_pos]
            _, b_end = block_spans[b_id]
            seg_end_global = min(b_end, r_off + r_len)
            seg_len = seg_end_global - g_pos
            sub_id = len(all_sub_blk_ids)
            starts_r.append(pos)
            lens_r.append(seg_len)
            all_sub_blk_ids.append(b_id)
            all_sub_tok_ranges.append((g_pos, seg_end_global))
            for gt in range(g_pos, seg_end_global):
                tok_to_sub[gt] = sub_id
            pos += seg_len
        rank_sub_starts.append(starts_r)
        rank_sub_lens.append(lens_r)
        r_off += r_len

    block_first_sub = [0] * total_blocks
    block_num_subs = [0] * total_blocks
    for sub_id, b_id in enumerate(all_sub_blk_ids):
        if block_num_subs[b_id] == 0:
            block_first_sub[b_id] = sub_id
        block_num_subs[b_id] += 1

    strad_ids: list[int] = []
    strad_t0: list[int] = []
    strad_t1: list[int] = []
    for b_id, count in enumerate(block_num_subs):
        if count > 1:
            t0, t1 = block_spans[b_id]
            strad_ids.append(b_id)
            strad_t0.append(t0)
            strad_t1.append(t1)

    local_starts = rank_sub_starts[rank]
    local_lens = rank_sub_lens[rank]
    plan = Fp8UlyssesBlockPlan(
        seqlens=seqlens,
        split_sizes=split_tuple,
        rank=int(rank),
        world_size=int(world_size),
        total_tokens=total_tokens,
        total_blocks=total_blocks,
        local_num_subblocks=len(local_starts),
        local_starts=torch.tensor(local_starts, dtype=torch.int32, device=device),
        local_lens=torch.tensor(local_lens, dtype=torch.int32, device=device),
        subblock_counts_by_rank=tuple(len(s) for s in rank_sub_starts),
        subblock_global_block_id=torch.tensor(all_sub_blk_ids, dtype=torch.int32, device=device),
        block_first_sub=torch.tensor(block_first_sub, dtype=torch.int32, device=device),
        block_num_subs=torch.tensor(block_num_subs, dtype=torch.int32, device=device),
        straddled_block_ids=torch.tensor(strad_ids, dtype=torch.int32, device=device),
        straddled_tok_starts=torch.tensor(strad_t0, dtype=torch.int32, device=device),
        straddled_tok_ends=torch.tensor(strad_t1, dtype=torch.int32, device=device),
        token_subblock_id=torch.tensor(tok_to_sub, dtype=torch.int32, device=device),
        token_block_id=torch.tensor(tok_to_blk, dtype=torch.int32, device=device),
        block_is_straddled=torch.tensor([1 if c > 1 else 0 for c in block_num_subs], dtype=torch.int8, device=device),
    )
    _PLAN_CACHE[key] = plan
    while len(_PLAN_CACHE) > _MAX_PLAN_CACHE:
        _PLAN_CACHE.popitem(last=False)
    return plan


if HAS_TRITON:

    @triton.jit
    def _qkv_norm_rope_ulysses_pack_bf16_kernel(  # noqa: N803
        qkv_ptr,
        q_norm_w_ptr,
        k_norm_w_ptr,
        inv_perm_ptr,
        perm_mod_ptr,
        rope_ptr,
        packed_out_ptr,
        num_tokens,
        stride_qkv_t,
        stride_rope_t,
        eps,
        WORLD_SIZE: tl.constexpr,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        MULTI_MOD: tl.constexpr,
        ROPE_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_wh = tl.program_id(2)

        HQ_TOTAL: tl.constexpr = WORLD_SIZE * HQ_LOCAL
        HKV_TOTAL: tl.constexpr = WORLD_SIZE * HKV_LOCAL
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        tok_u = pid_b * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = tok_u < num_tokens
        src_tok = tl.load(inv_perm_ptr + tok_u, mask=t_mask, other=0).to(tl.int64)

        q_flag = pid_wh < HQ_LOCAL
        k_flag = (pid_wh >= HQ_LOCAL) & (pid_wh < (HQ_LOCAL + HKV_LOCAL))
        local_h = tl.where(q_flag, pid_wh, tl.where(k_flag, pid_wh - HQ_LOCAL, pid_wh - HQ_LOCAL - HKV_LOCAL))
        col_head_off = tl.where(
            q_flag,
            pid_r * HQ_LOCAL + local_h,
            tl.where(
                k_flag,
                HQ_TOTAL + pid_r * HKV_LOCAL + local_h,
                HQ_TOTAL + HKV_TOTAL + pid_r * HKV_LOCAL + local_h,
            ),
        )

        half_cols = tl.arange(0, 64)
        base_in = qkv_ptr + src_tok[:, None] * stride_qkv_t + (col_head_off * 128)
        if pid_wh < (HQ_LOCAL + HKV_LOCAL):
            x_lo = tl.load(base_in + half_cols[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            x_hi = tl.load(base_in + 64 + half_cols[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            ss = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=1)
            inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
            w_ptr = q_norm_w_ptr if pid_wh < HQ_LOCAL else k_norm_w_ptr
            if MULTI_MOD:
                mod = tl.load(perm_mod_ptr + src_tok, mask=t_mask, other=0).to(tl.int64)
                w_lo = tl.load(w_ptr + mod[:, None] * 128 + half_cols[None, :], mask=t_mask[:, None], other=0.0).to(
                    tl.float32
                )
                w_hi = tl.load(
                    w_ptr + mod[:, None] * 128 + 64 + half_cols[None, :], mask=t_mask[:, None], other=0.0
                ).to(tl.float32)
            else:
                w_lo = tl.load(w_ptr + half_cols).to(tl.float32)[None, :]
                w_hi = tl.load(w_ptr + 64 + half_cols).to(tl.float32)[None, :]
            x_lo = x_lo * inv_rms[:, None] * (w_lo + 1.0)
            x_hi = x_hi * inv_rms[:, None] * (w_hi + 1.0)

            out_row = (pid_r.to(tl.int64) * num_tokens + tok_u.to(tl.int64)) * FUSED_LOCAL + pid_wh.to(tl.int64)
            base_out = packed_out_ptr + out_row[:, None] * 128
            if ROPE_HALF == 64:
                rope_base = rope_ptr + tok_u[:, None].to(tl.int64) * stride_rope_t
                sin = tl.load(rope_base + half_cols[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
                cos = tl.load(rope_base + 64 + half_cols[None, :], mask=t_mask[:, None], other=1.0).to(tl.float32)
                r1 = x_lo * cos - x_hi * sin
                r2 = x_hi * cos + x_lo * sin
                tl.store(base_out + half_cols[None, :], r1.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None])
                tl.store(
                    base_out + 64 + half_cols[None, :], r2.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None]
                )
            elif ROPE_HALF == 0:
                tl.store(base_out + half_cols[None, :], x_lo.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None])
                tl.store(
                    base_out + 64 + half_cols[None, :], x_hi.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None]
                )
            else:
                # General partial NeoX RoPE (e.g. MAGI-2 3D axial RoPE with rotary_dim=96, ROPE_HALF=48):
                # first store normalized passthrough channels, then overwrite [0:ROPE_HALF] and [ROPE_HALF:2*ROPE_HALF].
                tl.store(base_out + half_cols[None, :], x_lo.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None])
                tl.store(
                    base_out + 64 + half_cols[None, :], x_hi.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None]
                )
                r_mask = half_cols < ROPE_HALF
                rm_2d = t_mask[:, None] & r_mask[None, :]
                # Gather normalized x1 = x[0:ROPE_HALF] and x2 = x[ROPE_HALF:2*ROPE_HALF] without HBM re-read
                x1 = x_lo
                c2_idx = ROPE_HALF + half_cols
                in_lo = c2_idx < 64
                # Use base_out (just written in L1) or reload from base_in + re-normalize: re-normalizing from base_in
                # keeps exact FP32 precision prior to BF16 rounding!
                raw2 = tl.load(base_in + c2_idx[None, :], mask=rm_2d, other=0.0).to(tl.float32)
                if MULTI_MOD:
                    mod = tl.load(perm_mod_ptr + src_tok, mask=t_mask, other=0).to(tl.int64)
                    rw2 = tl.load(w_ptr + mod[:, None] * 128 + c2_idx[None, :], mask=rm_2d, other=0.0).to(tl.float32)
                else:
                    rw2 = tl.load(w_ptr + c2_idx, mask=r_mask, other=0.0).to(tl.float32)[None, :]
                _ = in_lo
                x2 = raw2 * inv_rms[:, None] * (rw2 + 1.0)
                rope_base = rope_ptr + tok_u[:, None].to(tl.int64) * stride_rope_t
                sin = tl.load(rope_base + half_cols[None, :], mask=rm_2d, other=0.0).to(tl.float32)
                cos = tl.load(rope_base + ROPE_HALF + half_cols[None, :], mask=rm_2d, other=1.0).to(tl.float32)
                r1 = x1 * cos - x2 * sin
                r2 = x2 * cos + x1 * sin
                tl.store(base_out + half_cols[None, :], r1.to(packed_out_ptr.dtype.element_ty), mask=rm_2d)
                tl.store(base_out + c2_idx[None, :], r2.to(packed_out_ptr.dtype.element_ty), mask=rm_2d)
        else:
            v_lo = tl.load(base_in + half_cols[None, :], mask=t_mask[:, None], other=0.0)
            v_hi = tl.load(base_in + 64 + half_cols[None, :], mask=t_mask[:, None], other=0.0)
            out_row = (pid_r.to(tl.int64) * num_tokens + tok_u.to(tl.int64)) * FUSED_LOCAL + pid_wh.to(tl.int64)
            base_out = packed_out_ptr + out_row[:, None] * 128
            tl.store(base_out + half_cols[None, :], v_lo.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None])
            tl.store(base_out + 64 + half_cols[None, :], v_hi.to(packed_out_ptr.dtype.element_ty), mask=t_mask[:, None])

    @triton.jit
    def _pack_ulysses_bf16_to_fp8_subblocks_kernel(  # noqa: N803
        q_ptr,
        k_ptr,
        v_ptr,
        sub_starts_ptr,
        sub_lens_ptr,
        packed_fp8_ptr,
        packed_scales_ptr,
        local_tokens,
        num_subblocks,
        stride_qt,
        stride_qr,
        stride_qh,
        stride_kt,
        stride_kr,
        stride_kh,
        stride_vt,
        stride_vr,
        stride_vh,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        CHUNK_T: tl.constexpr,
    ):
        """Quantize ``(q, k, v)`` into destination-rank-major ``[W, T_local, F, 128]`` FP8 + sub-block scales."""
        pid_sb = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_wh = tl.program_id(2)
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        sb_start = tl.load(sub_starts_ptr + pid_sb).to(tl.int64)
        sb_len = tl.load(sub_lens_ptr + pid_sb).to(tl.int64)

        is_q = pid_wh < HQ_LOCAL
        is_k = (pid_wh >= HQ_LOCAL) & (pid_wh < (HQ_LOCAL + HKV_LOCAL))
        local_h = tl.where(is_q, pid_wh, tl.where(is_k, pid_wh - HQ_LOCAL, pid_wh - HQ_LOCAL - HKV_LOCAL)).to(tl.int64)

        cols = tl.arange(0, 128)
        offs = tl.arange(0, CHUNK_T).to(tl.int64)

        # Pass 1: exact sub-block amax across all valid tokens in [sb_start, sb_start + sb_len) (<= 128 tokens)
        amax = 1e-12
        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < sb_len
            tok = sb_start + rel_t
            if is_q:
                ptrs = q_ptr + tok[:, None] * stride_qt + pid_r * stride_qr + local_h * stride_qh + cols[None, :]
            elif is_k:
                ptrs = k_ptr + tok[:, None] * stride_kt + pid_r * stride_kr + local_h * stride_kh + cols[None, :]
            else:
                ptrs = v_ptr + tok[:, None] * stride_vt + pid_r * stride_vr + local_h * stride_vh + cols[None, :]
            vals = tl.load(ptrs, mask=m[:, None], other=0.0).to(tl.float32)
            chunk_max = tl.max(tl.abs(vals))
            amax = tl.maximum(amax, chunk_max)

        scale = amax / 448.0
        inv_scale = 448.0 / amax
        sc_idx = (pid_r.to(tl.int64) * num_subblocks + pid_sb.to(tl.int64)) * FUSED_LOCAL + pid_wh.to(tl.int64)
        tl.store(packed_scales_ptr + sc_idx, scale)

        # Pass 2: quantize and store into destination-rank-major packed FP8 send buffer
        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < sb_len
            tok = sb_start + rel_t
            if is_q:
                ptrs = q_ptr + tok[:, None] * stride_qt + pid_r * stride_qr + local_h * stride_qh + cols[None, :]
            elif is_k:
                ptrs = k_ptr + tok[:, None] * stride_kt + pid_r * stride_kr + local_h * stride_kh + cols[None, :]
            else:
                ptrs = v_ptr + tok[:, None] * stride_vt + pid_r * stride_vr + local_h * stride_vh + cols[None, :]
            vals = tl.load(ptrs, mask=m[:, None], other=0.0).to(tl.float32)
            q_fp8 = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(packed_fp8_ptr.dtype.element_ty)
            out_row = (pid_r.to(tl.int64) * local_tokens + tok) * FUSED_LOCAL + pid_wh.to(tl.int64)
            tl.store(packed_fp8_ptr + out_row[:, None] * 128 + cols[None, :], q_fp8, mask=m[:, None])

    @triton.jit
    def _reduce_subblock_scales_kernel(  # noqa: N803
        recv_scales_ptr,
        block_first_sub_ptr,
        block_num_subs_ptr,
        q_scale_out_ptr,
        k_scale_out_ptr,
        v_scale_out_ptr,
        total_blocks,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_wh = tl.program_id(1)
        if pid_b >= total_blocks:
            return
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL
        first_sub = tl.load(block_first_sub_ptr + pid_b)
        num_subs = tl.load(block_num_subs_ptr + pid_b)

        max_sc = tl.load(recv_scales_ptr + first_sub.to(tl.int64) * FUSED_LOCAL + pid_wh)
        for s_idx in range(1, 8):
            if s_idx < num_subs:
                sc = tl.load(recv_scales_ptr + (first_sub + s_idx).to(tl.int64) * FUSED_LOCAL + pid_wh)
                max_sc = tl.maximum(max_sc, sc)

        if pid_wh < HQ_LOCAL:
            tl.store(q_scale_out_ptr + pid_b.to(tl.int64) * HQ_LOCAL + pid_wh, max_sc)
        elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
            tl.store(k_scale_out_ptr + pid_b.to(tl.int64) * HKV_LOCAL + (pid_wh - HQ_LOCAL), max_sc)
        else:
            tl.store(v_scale_out_ptr + pid_b.to(tl.int64) * HKV_LOCAL + (pid_wh - HQ_LOCAL - HKV_LOCAL), max_sc)

    @triton.jit
    def _rescale_straddled_fp8_blocks_kernel(  # noqa: N803
        recv_fp8_ptr,
        recv_scales_ptr,
        q_scale_ptr,
        k_scale_ptr,
        v_scale_ptr,
        strad_blk_ids_ptr,
        strad_t0_ptr,
        strad_t1_ptr,
        tok_sub_id_ptr,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        CHUNK_T: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_wh = tl.program_id(1)
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        b_id = tl.load(strad_blk_ids_ptr + pid_s).to(tl.int64)
        t0 = tl.load(strad_t0_ptr + pid_s).to(tl.int64)
        t1 = tl.load(strad_t1_ptr + pid_s).to(tl.int64)
        blk_len = t1 - t0

        if pid_wh < HQ_LOCAL:
            max_sc = tl.load(q_scale_ptr + b_id * HQ_LOCAL + pid_wh)
        elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
            max_sc = tl.load(k_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL))
        else:
            max_sc = tl.load(v_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL - HKV_LOCAL))

        cols = tl.arange(0, 128)
        offs = tl.arange(0, CHUNK_T).to(tl.int64)
        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < blk_len
            tok = t0 + rel_t
            sub_id = tl.load(tok_sub_id_ptr + tok, mask=m, other=0).to(tl.int64)
            sub_sc = tl.load(recv_scales_ptr + sub_id * FUSED_LOCAL + pid_wh, mask=m, other=max_sc)
            ratio = sub_sc / max_sc
            row_base = recv_fp8_ptr + (tok * FUSED_LOCAL + pid_wh)[:, None] * 128 + cols[None, :]
            vals = tl.load(row_base, mask=m[:, None], other=0.0).to(tl.float32)
            rescaled = tl.minimum(tl.maximum(vals * ratio[:, None], -448.0), 448.0).to(recv_fp8_ptr.dtype.element_ty)
            tl.store(row_base, rescaled, mask=m[:, None])

    @triton.jit
    def _unpack_and_rescale_fp8_qkv_kernel(  # noqa: N803
        recv_fp8_ptr,
        recv_scales_ptr,
        q_scale_ptr,
        k_scale_ptr,
        v_scale_ptr,
        tok_blk_id_ptr,
        tok_sub_id_ptr,
        blk_is_strad_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        total_tokens,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_wh = tl.program_id(1)
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        toks = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        t_mask = toks < total_tokens
        cols = tl.arange(0, 128)

        in_ptrs = recv_fp8_ptr + (toks * FUSED_LOCAL + pid_wh)[:, None] * 128 + cols[None, :]
        raw = tl.load(in_ptrs, mask=t_mask[:, None], other=0.0)

        b_id = tl.load(tok_blk_id_ptr + toks, mask=t_mask, other=0).to(tl.int64)
        is_strad = tl.load(blk_is_strad_ptr + b_id, mask=t_mask, other=0) != 0

        if tl.max(is_strad.to(tl.int32), axis=0) != 0:
            sub_id = tl.load(tok_sub_id_ptr + toks, mask=t_mask, other=0).to(tl.int64)
            sub_sc = tl.load(recv_scales_ptr + sub_id * FUSED_LOCAL + pid_wh, mask=t_mask, other=1.0)
            if pid_wh < HQ_LOCAL:
                max_sc = tl.load(q_scale_ptr + b_id * HQ_LOCAL + pid_wh, mask=t_mask, other=1.0)
            elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
                max_sc = tl.load(k_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL), mask=t_mask, other=1.0)
            else:
                max_sc = tl.load(
                    v_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL - HKV_LOCAL), mask=t_mask, other=1.0
                )
            ratio = tl.where(is_strad, sub_sc / max_sc, 1.0)
            vals = raw.to(tl.float32) * ratio[:, None]
            rescaled = tl.minimum(tl.maximum(vals, -448.0), 448.0).to(q_out_ptr.dtype.element_ty)
            out_vals = tl.where(is_strad[:, None], rescaled, raw)
        else:
            out_vals = raw

        if pid_wh < HQ_LOCAL:
            out_ptrs = q_out_ptr + (toks * HQ_LOCAL + pid_wh)[:, None] * 128 + cols[None, :]
            tl.store(out_ptrs, out_vals, mask=t_mask[:, None])
        elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
            kh = pid_wh - HQ_LOCAL
            out_ptrs = k_out_ptr + (toks * HKV_LOCAL + kh)[:, None] * 128 + cols[None, :]
            tl.store(out_ptrs, out_vals, mask=t_mask[:, None])
        else:
            vh = pid_wh - HQ_LOCAL - HKV_LOCAL
            out_ptrs = v_out_ptr + (toks * HKV_LOCAL + vh)[:, None] * 128 + cols[None, :]
            tl.store(out_ptrs, out_vals, mask=t_mask[:, None])

    @triton.jit
    def _permute_gate_and_fp8_group128_quant_kernel(  # noqa: N803
        attn_ptr,
        gates_ptr,
        perm_ptr,
        out_q_ptr,
        out_s_ptr,
        num_tokens,
        stride_at,
        stride_aw,
        stride_ah,
        stride_gt,
        WORLD_SIZE: tl.constexpr,
        HQ_LOCAL: tl.constexpr,
        HEAD_SHARD_4D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        NUM_HEADS: tl.constexpr = WORLD_SIZE * HQ_LOCAL

        rows = pid_m * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        r_mask = rows < num_tokens
        src_tok = tl.load(perm_ptr + rows, mask=r_mask, other=0).to(tl.int64)

        cols = tl.arange(0, 128)
        if HEAD_SHARD_4D:
            w_idx = pid_g // HQ_LOCAL
            h_idx = pid_g % HQ_LOCAL
            a_ptrs = attn_ptr + src_tok[:, None] * stride_at + w_idx * stride_aw + h_idx * stride_ah + cols[None, :]
        else:
            a_ptrs = attn_ptr + src_tok[:, None] * stride_at + pid_g * stride_ah + cols[None, :]

        vals = tl.load(a_ptrs, mask=r_mask[:, None], other=0.0).to(tl.float32)
        g_val = tl.load(gates_ptr + rows.to(tl.int64) * stride_gt + pid_g, mask=r_mask, other=0.0).to(tl.float32)
        sig_g = tl.sigmoid(g_val)
        gated = vals * sig_g[:, None]

        amax = tl.maximum(tl.max(tl.abs(gated), axis=1), 1e-10)
        scale = amax / 448.0
        q = tl.minimum(tl.maximum(gated / scale[:, None], -448.0), 448.0).to(out_q_ptr.dtype.element_ty)

        out_row = rows.to(tl.int64)
        tl.store(out_q_ptr + (out_row * NUM_HEADS + pid_g)[:, None] * 128 + cols[None, :], q, mask=r_mask[:, None])
        tl.store(out_s_ptr + out_row * NUM_HEADS + pid_g, scale, mask=r_mask)


def _qkv_norm_rope_ulysses_pack_fake(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    world_size: int,
    num_heads_q: int,
    num_heads_kv: int,
    num_modality: int,
    eps: float,
) -> torch.Tensor:
    del q_norm_w, k_norm_w, inv_permute_mapping, permuted_modality_mapping, rope, num_modality, eps
    tokens = qkv.shape[0]
    hq_local = num_heads_q // world_size
    hkv_local = num_heads_kv // world_size
    fused_local = hq_local + 2 * hkv_local
    out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return qkv.new_empty((world_size, tokens, fused_local, 128), dtype=out_dtype)


def _qkv_norm_rope_ulysses_pack_impl(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    world_size: int,
    num_heads_q: int,
    num_heads_kv: int,
    num_modality: int,
    eps: float,
) -> torch.Tensor:
    tokens = qkv.shape[0]
    hq_local = num_heads_q // world_size
    hkv_local = num_heads_kv // world_size
    fused_local = hq_local + 2 * hkv_local
    out_dtype = qkv.dtype if qkv.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    if tokens == 0:
        return torch.empty((world_size, 0, fused_local, 128), dtype=out_dtype, device=qkv.device)

    rope_dim = int(rope.shape[-1])
    if (
        HAS_TRITON
        and current_omni_platform.is_musa()
        and qkv.device.type == "musa"
        and qkv.stride(-1) == 1
        and rope.stride(-1) == 1
        and 0 <= rope_dim <= 128
        and rope_dim % 2 == 0
    ):
        q_w = q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()
        k_w = k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()
        inv_p = inv_permute_mapping if inv_permute_mapping.is_contiguous() else inv_permute_mapping.contiguous()
        perm_m = (
            permuted_modality_mapping
            if permuted_modality_mapping.is_contiguous()
            else permuted_modality_mapping.contiguous()
        )
        packed = torch.empty((world_size, tokens, fused_local, 128), dtype=out_dtype, device=qkv.device)
        if try_tl_qkv_norm_rope_ulysses_pack(
            qkv,
            q_w,
            k_w,
            inv_p,
            perm_m,
            rope,
            packed,
            world_size=world_size,
            hq_local=hq_local,
            hkv_local=hkv_local,
            num_modality=num_modality,
            eps=float(eps),
        ):
            return packed
        block_t = 16
        _qkv_norm_rope_ulysses_pack_bf16_kernel[(triton.cdiv(tokens, block_t), world_size, fused_local)](
            qkv,
            q_w,
            k_w,
            inv_p,
            perm_m,
            rope,
            packed,
            tokens,
            qkv.stride(0),
            rope.stride(0),
            float(eps),
            WORLD_SIZE=world_size,
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            MULTI_MOD=(num_modality > 1),
            ROPE_HALF=rope_dim // 2,
            BLOCK_T=block_t,
            num_warps=4,
        )
        return packed

    # Exact PyTorch fallback for CPU / non-Triton environments
    from ..native.rope import apply_rotary_emb

    q_size = num_heads_q * 128
    kv_size = num_heads_kv * 128
    q, k, v = torch.split(qkv, (q_size, kv_size, kv_size), dim=-1)
    qf = q.view(tokens, num_heads_q, 128).float()
    kf = k.view(tokens, num_heads_kv, 128).float()
    vf = v.view(tokens, num_heads_kv, 128)
    qf = qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps)
    kf = kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + eps)
    if num_modality == 1:
        qf = qf * (q_norm_w.view(1, 1, 128).float() + 1.0)
        kf = kf * (k_norm_w.view(1, 1, 128).float() + 1.0)
    else:
        qw = (q_norm_w.view(num_modality, 1, 128).float() + 1.0).index_select(0, permuted_modality_mapping)
        kw = (k_norm_w.view(num_modality, 1, 128).float() + 1.0).index_select(0, permuted_modality_mapping)
        qf = qf * qw
        kf = kf * kw
    q_u = qf.index_select(0, inv_permute_mapping).unsqueeze(0)
    k_u = kf.index_select(0, inv_permute_mapping).unsqueeze(0)
    v_u = vf.index_select(0, inv_permute_mapping).to(out_dtype)
    sin, cos = rope.tensor_split(2, dim=-1)
    q_u = apply_rotary_emb(q_u, cos, sin).squeeze(0).to(out_dtype)
    k_u = apply_rotary_emb(k_u, cos, sin).squeeze(0).to(out_dtype)
    shards = [
        q_u.view(tokens, world_size, hq_local, 128).transpose(0, 1),
        k_u.view(tokens, world_size, hkv_local, 128).transpose(0, 1),
        v_u.view(tokens, world_size, hkv_local, 128).transpose(0, 1),
    ]
    return torch.cat(shards, dim=2).contiguous()


qkv_norm_rope_ulysses_pack_op = _register_op(
    "magi2::qkv_norm_rope_ulysses_pack",
    _qkv_norm_rope_ulysses_pack_impl,
    _qkv_norm_rope_ulysses_pack_fake,
)


def fused_qkv_norm_rope_ulysses_pack(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    *,
    world_size: int,
    num_heads_q: int,
    num_heads_kv: int,
    num_modality: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused QK-RMSNorm + inverse_permute + NeoX RoPE + Ulysses pack and return ``(q, k, v)`` views."""
    packed = qkv_norm_rope_ulysses_pack_op(
        qkv,
        q_norm_w,
        k_norm_w,
        inv_permute_mapping,
        permuted_modality_mapping,
        rope,
        int(world_size),
        int(num_heads_q),
        int(num_heads_kv),
        int(num_modality),
        float(eps),
    )
    hq_local = num_heads_q // world_size
    hkv_local = num_heads_kv // world_size
    if world_size == 1:
        s0 = packed.squeeze(0)
        return (
            s0[:, :hq_local],
            s0[:, hq_local : hq_local + hkv_local],
            s0[:, hq_local + hkv_local :],
        )
    q_view = packed[:, :, :hq_local].transpose(0, 1)
    k_view = packed[:, :, hq_local : hq_local + hkv_local].transpose(0, 1)
    v_view = packed[:, :, hq_local + hkv_local :].transpose(0, 1)
    return q_view, k_view, v_view


def _permute_gate_fp8_quant_2d(
    attention: torch.Tensor,
    gates: torch.Tensor,
    permute_mapping: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = permute_mapping.shape[0]
    head_shard_4d = attention.ndim == 4 and attention.shape[1] == world_size
    if head_shard_4d:
        hq_local = attention.shape[2]
        num_heads = world_size * hq_local
        stride_aw = attention.stride(1)
        stride_ah = attention.stride(2)
    else:
        attn_3d = attention.reshape(attention.shape[0], -1, 128)
        hq_local = attn_3d.shape[1]
        num_heads = hq_local
        world_size = 1
        attention = attn_3d
        stride_aw = 0
        stride_ah = attention.stride(1)

    width = num_heads * 128
    if tokens == 0:
        return (
            empty_fp8_like_shape((0, width), device=attention.device),
            torch.empty((0, num_heads), dtype=torch.float32, device=attention.device),
        )

    if HAS_TRITON and current_omni_platform.is_musa() and attention.device.type == "musa" and attention.stride(-1) == 1:
        gates_2d = gates.reshape(tokens, num_heads)
        if gates_2d.stride(-1) != 1:
            gates_2d = gates_2d.contiguous()
        perm_c = permute_mapping if permute_mapping.is_contiguous() else permute_mapping.contiguous()
        out_q = empty_fp8_like_shape((tokens, width), device=attention.device)
        out_s = torch.empty((tokens, num_heads), dtype=torch.float32, device=attention.device)
        if try_tl_permute_gate_fp8_quant_2d(
            attention,
            gates_2d,
            perm_c,
            out_q,
            out_s,
            world_size=world_size,
            hq_local=hq_local,
            head_shard_4d=head_shard_4d,
        ):
            return out_q, out_s
        rows_per_cta = 4
        _permute_gate_and_fp8_group128_quant_kernel[(triton.cdiv(tokens, rows_per_cta), num_heads)](
            attention,
            gates_2d,
            perm_c,
            out_q,
            out_s,
            tokens,
            attention.stride(0),
            stride_aw,
            stride_ah,
            gates_2d.stride(0),
            WORLD_SIZE=world_size,
            HQ_LOCAL=hq_local,
            HEAD_SHARD_4D=head_shard_4d,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        return out_q, out_s

    perm_attn = attention.index_select(0, permute_mapping)
    if perm_attn.ndim == 4:
        perm_attn = perm_attn.flatten(1, 2)
    gated = (perm_attn.float() * torch.sigmoid(gates.reshape(tokens, num_heads, 1).float())).reshape(tokens, width)
    return quantize_activation_per_token_group128_torch(gated, group_size=FP8_BLOCK_SIZE)


def _fp8_attn_output_proj_single_fake(
    attention: torch.Tensor,
    gates: torch.Tensor,
    permute_mapping: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    world_size: int,
) -> torch.Tensor:
    del gates, weight_scale_inv, world_size
    out_dtype = attention.dtype if attention.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return attention.new_empty((permute_mapping.shape[0], weight_fp8.shape[0]), dtype=out_dtype)


def _fp8_attn_output_proj_single_impl(
    attention: torch.Tensor,
    gates: torch.Tensor,
    permute_mapping: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    world_size: int,
) -> torch.Tensor:
    out_dtype = attention.dtype if attention.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    x_q, x_s = _permute_gate_fp8_quant_2d(attention, gates, permute_mapping, world_size)
    return _fp8_dense_gemm_nt_prequant(x_q, x_s, weight_fp8, weight_scale_inv, out_dtype)


def _fp8_attn_output_proj_grouped_fake(
    attention: torch.Tensor,
    gates: torch.Tensor,
    permute_mapping: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    world_size: int,
) -> torch.Tensor:
    del gates, weight_scale_inv_3d, group_size_i32, world_size
    out_dtype = attention.dtype if attention.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    return attention.new_empty((permute_mapping.shape[0], weight_fp8_3d.shape[1]), dtype=out_dtype)


def _fp8_attn_output_proj_grouped_impl(
    attention: torch.Tensor,
    gates: torch.Tensor,
    permute_mapping: torch.Tensor,
    weight_fp8_3d: torch.Tensor,
    weight_scale_inv_3d: torch.Tensor,
    group_size_i32: torch.Tensor,
    world_size: int,
) -> torch.Tensor:
    out_dtype = attention.dtype if attention.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    x_q, x_s = _permute_gate_fp8_quant_2d(attention, gates, permute_mapping, world_size)
    return _fp8_grouped_gemm_prequant(x_q, x_s, weight_fp8_3d, weight_scale_inv_3d, group_size_i32, out_dtype)


fp8_attn_output_proj_single_op = _register_op(
    "magi2::fp8_block128_attn_output_proj_single",
    _fp8_attn_output_proj_single_impl,
    _fp8_attn_output_proj_single_fake,
)
fp8_attn_output_proj_grouped_op = _register_op(
    "magi2::fp8_block128_attn_output_proj_grouped",
    _fp8_attn_output_proj_grouped_impl,
    _fp8_attn_output_proj_grouped_fake,
)


def _quantize_local_thd_block128(
    x_thd: torch.Tensor,
    seqlens: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a local ``[T, H, 128]`` tensor into packed block-128 FP8 + ``[total_blocks, H, 1]`` scales."""
    total_tokens, heads, dim = x_thd.shape
    total_blocks = sum((s + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE for s in seqlens)
    if total_tokens == 0 or total_blocks == 0:
        return (
            empty_fp8_like_shape((total_tokens, heads, dim), device=x_thd.device),
            torch.empty((total_blocks, heads, 1), dtype=torch.float32, device=x_thd.device),
        )
    q_parts: list[torch.Tensor] = []
    s_parts: list[torch.Tensor] = []
    off = 0
    for s in seqlens:
        if s == 0:
            continue
        seg = x_thd[off : off + s]
        n_blk = (s + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE
        pad = n_blk * FP8_BLOCK_SIZE - s
        seg_pad = torch.nn.functional.pad(seg, (0, 0, 0, 0, 0, pad)) if pad > 0 else seg
        blks = seg_pad.float().view(n_blk, FP8_BLOCK_SIZE, heads, dim)
        amax = blks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
        sc = amax / FP8_E4M3_MAX
        q_pad = (
            (blks / sc)
            .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .view(n_blk * FP8_BLOCK_SIZE, heads, dim)
        )
        q_parts.append(q_pad[:s] if pad > 0 else q_pad)
        s_parts.append(sc.view(n_blk, heads, 1))
        off += s
    return torch.cat(q_parts, dim=0).contiguous(), torch.cat(s_parts, dim=0).contiguous()


def ulysses_fp8_sage_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    split_sizes: list[int],
    group: Any,
    sink_lse: torch.Tensor | None = None,
    head_shard_output: bool = False,
) -> torch.Tensor:
    """Execute zero-double-quantization FP8 Ulysses QKV All-to-All + MP31 block-128 ``sage_attn_quantized_varlen``."""
    if _mate_sage_attn_quantized_varlen is None:
        raise RuntimeError("mate.sage_attn_quantized_varlen is unavailable")

    world_size = int(group.world_size)
    if world_size == 1:
        q_3d = q.flatten(1, 2) if q.ndim == 4 else q
        k_3d = k.flatten(1, 2) if k.ndim == 4 else k
        v_3d = v.flatten(1, 2) if v.ndim == 4 else v
        seqlens_q = resolve_seqlens_from_cu(cu_seqlens_q, q_3d.shape[0])
        seqlens_k = resolve_seqlens_from_cu(cu_seqlens_k, k_3d.shape[0])
        q_fp8, qs = _quantize_local_thd_block128(q_3d, seqlens_q)
        k_fp8, ks = _quantize_local_thd_block128(k_3d, seqlens_k)
        v_fp8, vs = _quantize_local_thd_block128(v_3d, seqlens_k)
        cu_q_i32 = (
            cu_seqlens_q
            if (cu_seqlens_q.device == q.device and cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.is_contiguous())
            else cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous()
        )
        cu_k_i32 = (
            cu_seqlens_k
            if (cu_seqlens_k.device == q.device and cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.is_contiguous())
            else cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous()
        )
        out = _mate_sage_attn_quantized_varlen(
            q_fp8,
            k_fp8,
            v_fp8,
            cu_q_i32,
            cu_k_i32,
            qs,
            ks,
            vs,
            seqlens_q=seqlens_q,
            seqlens_k=seqlens_k,
            quant_recipe=(128, 128, -1, 128),
            sink_lse=sink_lse,
            return_lse=False,
        )
        return out.unsqueeze(1) if head_shard_output else out

    # Multi-rank Ulysses SP: single-quantization FP8 QKV All-to-All (50% communication payload!)
    total_tokens = sum(split_sizes)
    local_tokens = split_sizes[group.rank]
    seqlens = resolve_seqlens_from_cu(cu_seqlens_q, total_tokens)
    plan = get_fp8_ulysses_block_plan(seqlens, split_sizes, group.rank, world_size, q.device)

    q_4d = q if q.ndim == 4 else q.view(local_tokens, world_size, q.shape[1] // world_size, 128)
    k_4d = k if k.ndim == 4 else k.view(local_tokens, world_size, k.shape[1] // world_size, 128)
    v_4d = v if v.ndim == 4 else v.view(local_tokens, world_size, v.shape[1] // world_size, 128)
    hq_local = q_4d.shape[2]
    hkv_local = k_4d.shape[2]
    fused_local = hq_local + 2 * hkv_local

    num_sb_local = plan.local_num_subblocks
    send_fp8 = empty_fp8_like_shape((world_size * local_tokens, fused_local, 128), device=q.device)
    send_scales = torch.empty((world_size * num_sb_local, fused_local), dtype=torch.float32, device=q.device)

    if local_tokens > 0 and num_sb_local > 0:
        if not try_tl_pack_ulysses_bf16_to_fp8_subblocks(
            q_4d,
            k_4d,
            v_4d,
            plan.local_starts,
            plan.local_lens,
            send_fp8,
            send_scales,
        ):
            _pack_ulysses_bf16_to_fp8_subblocks_kernel[(num_sb_local, world_size, fused_local)](
                q_4d,
                k_4d,
                v_4d,
                plan.local_starts,
                plan.local_lens,
                send_fp8,
                send_scales,
                local_tokens,
                num_sb_local,
                q_4d.stride(0),
                q_4d.stride(1),
                q_4d.stride(2),
                k_4d.stride(0),
                k_4d.stride(1),
                k_4d.stride(2),
                v_4d.stride(0),
                v_4d.stride(1),
                v_4d.stride(2),
                HQ_LOCAL=hq_local,
                HKV_LOCAL=hkv_local,
                CHUNK_T=32,
                num_warps=4,
            )

    recv_fp8 = empty_fp8_like_shape((total_tokens, fused_local, 128), device=q.device)
    dist.all_to_all_single(
        recv_fp8.view(torch.uint8),
        send_fp8.view(torch.uint8),
        output_split_sizes=split_sizes,
        input_split_sizes=[local_tokens] * world_size,
        group=group.group,
    )

    total_subblocks = sum(plan.subblock_counts_by_rank)
    recv_scales = torch.empty((total_subblocks, fused_local), dtype=torch.float32, device=q.device)
    dist.all_to_all_single(
        recv_scales,
        send_scales,
        output_split_sizes=list(plan.subblock_counts_by_rank),
        input_split_sizes=[num_sb_local] * world_size,
        group=group.group,
    )

    total_blocks = plan.total_blocks
    q_scale = torch.empty((total_blocks, hq_local, 1), dtype=torch.float32, device=q.device)
    k_scale = torch.empty((total_blocks, hkv_local, 1), dtype=torch.float32, device=q.device)
    v_scale = torch.empty((total_blocks, hkv_local, 1), dtype=torch.float32, device=q.device)
    if total_blocks > 0:
        _reduce_subblock_scales_kernel[(total_blocks, fused_local)](
            recv_scales,
            plan.block_first_sub,
            plan.block_num_subs,
            q_scale,
            k_scale,
            v_scale,
            total_blocks,
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            num_warps=1,
        )

    q_fp8 = empty_fp8_like_shape((total_tokens, hq_local, 128), device=q.device)
    k_fp8 = empty_fp8_like_shape((total_tokens, hkv_local, 128), device=q.device)
    v_fp8 = empty_fp8_like_shape((total_tokens, hkv_local, 128), device=q.device)
    if total_tokens > 0:
        block_t_unpack = 32
        _unpack_and_rescale_fp8_qkv_kernel[(triton.cdiv(total_tokens, block_t_unpack), fused_local)](
            recv_fp8,
            recv_scales,
            q_scale,
            k_scale,
            v_scale,
            plan.token_block_id,
            plan.token_subblock_id,
            plan.block_is_straddled,
            q_fp8,
            k_fp8,
            v_fp8,
            total_tokens,
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            BLOCK_T=block_t_unpack,
            num_warps=4,
        )

    cu_q_i32 = (
        cu_seqlens_q
        if (cu_seqlens_q.device == q.device and cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.is_contiguous())
        else cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous()
    )
    cu_k_i32 = (
        cu_seqlens_k
        if (cu_seqlens_k.device == q.device and cu_seqlens_k.dtype == torch.int32 and cu_seqlens_k.is_contiguous())
        else cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous()
    )

    attn_out = _mate_sage_attn_quantized_varlen(
        q_fp8,
        k_fp8,
        v_fp8,
        cu_q_i32,
        cu_k_i32,
        q_scale,
        k_scale,
        v_scale,
        seqlens_q=seqlens,
        seqlens_k=seqlens,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sink_lse,
        return_lse=False,
    )

    from ...parallel import scatter_seqlen_gather_head_shards, scatter_seqlen_gather_heads

    gather = scatter_seqlen_gather_head_shards if head_shard_output else scatter_seqlen_gather_heads
    return gather(attn_out.contiguous(), split_sizes, group)


__all__ = [
    "Fp8UlyssesBlockPlan",
    "fp8_attn_output_proj_grouped_op",
    "fp8_attn_output_proj_single_op",
    "fused_qkv_norm_rope_ulysses_pack",
    "get_fp8_ulysses_block_plan",
    "has_mate_fp8_sage_varlen",
    "is_musa_fp8_attention_enabled",
    "is_musa_fused_attn_output_proj_enabled",
    "is_musa_fused_qkv_pack_enabled",
    "qkv_norm_rope_ulysses_pack_op",
    "resolve_seqlens_from_cu",
    "ulysses_fp8_sage_attention_with_sink",
]
