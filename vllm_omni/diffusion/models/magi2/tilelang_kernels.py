# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""TileLang MUSA (mp_31+) kernels for MAGI-2 W8A8 block-128 & Ulysses/MoE hot paths.

Replaces the 9 Triton kernels in ``fp8_block128.py`` and
``layers/musa/fp8_attention_ops.py`` where TileLang outperforms Triton on
cold-L2 MTT S5000 (``mp_31``) benchmarks while keeping Triton for
``router_fp16x2.py`` (where Triton's register-operand ``tl.dot`` beats
shared-memory ``T.gemm``) and ``_moe_gather_a1_coalesced_kernel``:

1. ``try_tl_route_topk_token_major_fused``: ``1.75x-2.34x`` faster (``-4.51 ms/step``)
   via 1-warp-per-row register array + packed-``uint64`` warp-shuffle argmax.
2. ``try_tl_pack_ulysses_bf16_to_fp8_subblocks``: ``1.30x`` faster (``-1.46 ms/step``)
   via single-pass register staging of ``[<=128, 128]`` BF16 sub-blocks.
3. ``try_tl_interleaved_swiglu7_and_fp8_128``: ``1.17x-1.19x`` faster (``-0.78 ms/step``)
   via two contiguous ``LDG.128`` ``vec=8`` BF16 loads + register de-interleaving.
4. ``try_tl_permute_gate_fp8_quant_2d``: ``1.19x`` faster (``-0.41 ms/step``)
   via 16-lane sub-warp ``shfl_xor`` group-128 quantization.
5. ``try_tl_qkv_norm_rope_ulysses_pack``: ``1.05x-1.06x`` faster (``-0.26 ms/step``)
   via zero-shared-memory 16-lane sub-warp ``shfl_sync`` partner RoPE exchange.
6. ``try_tl_multimodal_rmsnorm_and_fp8_128``: ``1.09x-1.21x`` faster (``-0.19 ms/step``)
   via exact ``H=3072`` (``3 x 1024``) tiling with zero ``4096`` padding waste.
7. ``try_tl_quant_and_pack_fp8_ep_send``: ``1.10x`` faster (``-0.19 ms/step``)
   for 16B-aligned ``272 B/head`` Head-EP All-to-All packing.
8. ``try_tl_moe_assign_ranks``: ``1.18x`` faster (``-0.17 ms/step``)
   via CTA shared-memory histogram atomic aggregation.
9. ``try_tl_moe_unpermute_weighted_sum``: ``1.01x-1.02x`` faster (``-0.08 ms/step``)
   via warp-broadcast ``shfl_sync`` metadata loads.

Every wrapper enforces a strict 1-kernel-launch budget (zero intermediate dtype
casts or host-to-device copies), validates ``T.assume`` stride/offset alignment
before launch, refuses uncached JIT compilation during ``MUSAGraph`` stream
capture, and can be toggled via ``MAGI2_TILELANG_KERNELS=0|1`` (default ``1``).
"""

import functools
import os
from pathlib import Path

import torch

try:
    import tilelang
    import tilelang.language as T

    _HAS_TILELANG = True
except Exception:  # pragma: no cover
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _HAS_TILELANG = False

FP8_BLOCK_SIZE = 128
ROUTING_PAD = 32
_HELPER_H = str((Path(__file__).resolve().parent / "tl_atomic_helper.h").resolve())
_MUSA_MP31_CACHE: dict[int, bool] = {}
_COMPILED_KEYS: set[tuple[object, ...]] = set()


def _env_enabled() -> bool:
    raw = os.environ.get("MAGI2_TILELANG_KERNELS")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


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


def _is_stream_capturing() -> bool:
    musa = getattr(torch, "musa", None)
    if musa is not None:
        fn = getattr(musa, "is_current_stream_capturing", None)
        if callable(fn):
            return bool(fn())
    return False


def is_magi2_tilelang_enabled(device: torch.device) -> bool:
    return _HAS_TILELANG and _env_enabled() and _is_musa_mp31_or_newer(device)


def _check_aligned_last_contig(tensor: torch.Tensor, align_elems: int) -> bool:
    if tensor.ndim < 2 or tensor.stride(-1) != 1:
        return False
    if tensor.storage_offset() % align_elems != 0:
        return False
    return all((s % align_elems) == 0 for s in tensor.stride()[:-1])


def _tl_fp8_dtype():
    return getattr(T, "float8_e4m3fn", None) or getattr(T, "float8_e4m3")


def _tl_float_dtype(dtype: torch.dtype):
    if dtype == torch.float32:
        return T.float32
    if dtype == torch.bfloat16:
        return T.bfloat16
    if dtype == torch.float16:
        return T.float16
    return None


def _tl_index_dtype(dtype: torch.dtype):
    if dtype == torch.int32:
        return T.int32
    if dtype == torch.int64:
        return T.int64
    return None


def _tl_jit_kwargs(*, fast_math: bool = False, include_helper: bool = False) -> dict:
    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
    for key, val in (
        ("TL_ENABLE_FAST_MATH", fast_math),
        ("TL_ENABLE_LOWER_LDGSTG", True),
        ("TL_DISABLE_THREAD_STORAGE_SYNC", True),
        ("TL_ENABLE_MUSA_BURST", True),
        ("TL_ENABLE_REDUCE_BURST", True),
        ("TL_DISABLE_SAFE_MEMORY_ACCESS", True),
        ("TL_DISABLE_INDEX_TYPE_PROMOTION", True),
        ("TL_DISABLE_DATA_RACE_CHECK", True),
    ):
        if hasattr(tilelang.PassConfigKey, key):
            pass_configs[getattr(tilelang.PassConfigKey, key)] = val
    compile_flags = [
        "-O3",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
    ]
    if include_helper:
        compile_flags.extend(["-include", _HELPER_H])
    return {"pass_configs": pass_configs, "compile_flags": compile_flags}


# ---------------------------------------------------------------------------
# 1. Fused sigmoid Top-K token-major routing + optional expert histogram
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _build_tl_routing_topk_token_major(
    num_heads: int,
    num_experts: int,
    top_k: int,
    has_bias: bool,
    route_norm: bool,
    fuse_counts: bool,
    counts_stride: int = ROUTING_PAD,
    rows_per_cta: int = 8,
):
    elems_per_lane = num_experts // 32
    vec = 4 if (elems_per_lane % 4 == 0) else (2 if (elems_per_lane % 2 == 0) else 1)
    num_vecs = elems_per_lane // vec
    threads = rows_per_cta * 32
    num_tokens = T.dynamic("num_tokens")
    counts_numel = T.dynamic("counts_numel")

    @T.macro
    def _topk_body(logits, bias, weights, route_ids, counts, route_scale, norm_eps, blk_t, head):
        tid = T.get_thread_binding()
        warp_id = tid // 32
        lane = tid % 32
        tok = blk_t * rows_per_cta + warp_id

        bias_sh = T.alloc_shared((num_experts,), T.float32)
        if has_bias:
            for i in T.serial(T.ceildiv(num_experts, threads)):
                e_idx = i * threads + tid
                if e_idx < num_experts:
                    bias_sh[e_idx] = bias[head, e_idx]
            T.sync_threads()

        if tok < num_tokens:
            lg_vec = T.alloc_local((vec,), T.float32)
            sc_loc = T.alloc_local((elems_per_lane,), T.float32)
            cur_loc = T.alloc_local((elems_per_lane,), T.float32)
            sel_p = T.alloc_local((top_k,), T.float32)
            sel_i = T.alloc_local((top_k,), T.int32)

            col_base = lane * elems_per_lane
            for g in T.unroll(num_vecs):
                if vec > 1:
                    for v in T.vectorized(vec):
                        lg_vec[v] = logits[head, tok, col_base + g * vec + v]
                else:
                    lg_vec[0] = logits[head, tok, col_base + g]
                for v in T.unroll(vec):
                    idx_l = g * vec + v
                    sc = 1.0 / (1.0 + T.exp(-lg_vec[v]))
                    sc_loc[idx_l] = sc
                    bv = bias_sh[col_base + idx_l] if has_bias else 0.0
                    sv = sc + bv
                    cur_loc[idx_l] = T.if_then_else(sv == sv, sv, 3.4028234663852886e38)

            l1 = T.alloc_local((1,), T.float32)
            l1[0] = 0.0
            hbase = head * num_experts

            best_val = T.alloc_local((1,), T.float32)
            best_e = T.alloc_local((1,), T.int32)
            lane_p = T.alloc_local((1,), T.float32)

            for k in T.unroll(top_k):
                best_val[0] = cur_loc[0]
                best_e[0] = col_base
                for i in T.unroll(elems_per_lane - 1):
                    cand_v = cur_loc[i + 1]
                    is_better = cand_v > best_val[0]
                    best_val[0] = T.if_then_else(is_better, cand_v, best_val[0])
                    best_e[0] = T.if_then_else(is_better, col_base + i + 1, best_e[0])

                my_key = T.call_extern(
                    "uint64",
                    "magi2_tl_pack_f32_idx",
                    best_val[0],
                    best_e[0],
                    num_experts,
                )
                win_key = T.call_extern("uint64", "magi2_tl_warp_argmax_key", my_key)
                win_e = T.call_extern("int32", "magi2_tl_unpack_idx", win_key, num_experts)
                win_lane = win_e // elems_per_lane

                lane_p[0] = 0.0
                for i in T.unroll(elems_per_lane):
                    is_win = (col_base + i) == win_e
                    lane_p[0] = T.if_then_else(is_win, sc_loc[i], lane_p[0])
                    cur_loc[i] = T.if_then_else(is_win, -3.4028234663852886e38, cur_loc[i])
                win_p = T.shfl_sync(lane_p[0], win_lane, 32)
                sel_p[k] = win_p
                sel_i[k] = win_e + hbase
                l1[0] += T.abs(win_p)

            inv_denom = T.alloc_local((1,), T.float32)
            if route_norm:
                inv_denom[0] = route_scale / T.max(l1[0], norm_eps)
            else:
                inv_denom[0] = route_scale

            for k in T.unroll(top_k):
                if lane == k:
                    ind_k = sel_i[k]
                    weights[tok, head, k] = sel_p[k] * inv_denom[0]
                    route_ids[tok, head, k] = ind_k
                    if fuse_counts:
                        T.atomic_add(counts[ind_k * counts_stride], T.int32(1))

    if has_bias:

        @tilelang.jit(**_tl_jit_kwargs(include_helper=True))
        def routing_topk_bias_tl_kernel(
            logits: T.Tensor((num_heads, num_tokens, num_experts), T.float32),
            bias: T.Tensor((num_heads, num_experts), T.float32),
            weights: T.Tensor((num_tokens, num_heads, top_k), T.float32),
            route_ids: T.Tensor((num_tokens, num_heads, top_k), T.int32),
            counts: T.Tensor((counts_numel,), T.int32),
            route_scale: T.float32,
            norm_eps: T.float32,
        ):
            with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (blk_t, head):
                _topk_body(logits, bias, weights, route_ids, counts, route_scale, norm_eps, blk_t, head)

        return routing_topk_bias_tl_kernel

    @tilelang.jit(**_tl_jit_kwargs(include_helper=True))
    def routing_topk_nobias_tl_kernel(
        logits: T.Tensor((num_heads, num_tokens, num_experts), T.float32),
        weights: T.Tensor((num_tokens, num_heads, top_k), T.float32),
        route_ids: T.Tensor((num_tokens, num_heads, top_k), T.int32),
        counts: T.Tensor((counts_numel,), T.int32),
        route_scale: T.float32,
        norm_eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (blk_t, head):
            _topk_body(logits, logits, weights, route_ids, counts, route_scale, norm_eps, blk_t, head)

    return routing_topk_nobias_tl_kernel


def try_tl_route_topk_token_major_fused(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    dense_bias: torch.Tensor | None,
    weights_out: torch.Tensor,
    route_ids_out: torch.Tensor,
    hist_buf: torch.Tensor | None,
    route_norm: bool,
    norm_eps: float,
    route_scale: float,
) -> bool:
    if not is_magi2_tilelang_enabled(router_logits.device):
        return False
    heads, num_tokens, num_experts = router_logits.shape
    if (
        num_tokens <= 0
        or num_experts < 32
        or num_experts > 512
        or num_experts % 32 != 0
        or not (1 <= top_k <= 32)
        or router_logits.dtype != torch.float32
        or not router_logits.is_contiguous()
    ):
        return False
    has_bias = dense_bias is not None
    if has_bias and (
        dense_bias.dtype != torch.float32  # type: ignore[union-attr]
        or not dense_bias.is_contiguous()  # type: ignore[union-attr]
        or dense_bias.shape != (heads, num_experts)  # type: ignore[union-attr]
    ):
        return False
    fuse_counts = hist_buf is not None
    if fuse_counts and (
        hist_buf.dtype != torch.int32  # type: ignore[union-attr]
        or not hist_buf.is_contiguous()  # type: ignore[union-attr]
    ):
        return False

    key = ("route_topk", heads, num_experts, top_k, has_bias, bool(route_norm), fuse_counts)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    counts_arg = hist_buf.view(-1) if fuse_counts else route_ids_out.view(-1)  # type: ignore[union-attr]
    kern = _build_tl_routing_topk_token_major(
        num_heads=heads,
        num_experts=num_experts,
        top_k=top_k,
        has_bias=has_bias,
        route_norm=bool(route_norm),
        fuse_counts=fuse_counts,
    )
    if has_bias:
        kern(
            router_logits,
            dense_bias,
            weights_out.view(num_tokens, heads, top_k),
            route_ids_out.view(num_tokens, heads, top_k),
            counts_arg,
            float(route_scale),
            float(norm_eps),
        )
    else:
        kern(
            router_logits,
            weights_out.view(num_tokens, heads, top_k),
            route_ids_out.view(num_tokens, heads, top_k),
            counts_arg,
            float(route_scale),
            float(norm_eps),
        )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 2. Single-read Ulysses BF16 -> block-128 FP8 sub-block packer
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_pack_ulysses_bf16_to_fp8_subblocks(world_size: int, hq_local: int, hkv_local: int):
    fp8_ty = _tl_fp8_dtype()
    fused_local = hq_local + 2 * hkv_local
    rows_per_iter = 16
    lanes_per_row = 16
    vec = 8
    num_iters = 128 // rows_per_iter
    threads = rows_per_iter * lanes_per_row
    num_warps = threads // 32

    local_tokens = T.dynamic("local_tokens")
    num_subblocks = T.dynamic("num_subblocks")
    stride_qt = T.dynamic("stride_qt")
    stride_qr = T.dynamic("stride_qr")
    stride_qh = T.dynamic("stride_qh")
    stride_kt = T.dynamic("stride_kt")
    stride_kr = T.dynamic("stride_kr")
    stride_kh = T.dynamic("stride_kh")
    stride_vt = T.dynamic("stride_vt")
    stride_vr = T.dynamic("stride_vr")
    stride_vh = T.dynamic("stride_vh")

    @tilelang.jit(**_tl_jit_kwargs(fast_math=False))
    def pack_ulysses_fp8_tl_kernel(
        q: T.StridedTensor((local_tokens, world_size, hq_local, 128), (stride_qt, stride_qr, stride_qh, 1), T.bfloat16),
        k: T.StridedTensor(
            (local_tokens, world_size, hkv_local, 128), (stride_kt, stride_kr, stride_kh, 1), T.bfloat16
        ),
        v: T.StridedTensor(
            (local_tokens, world_size, hkv_local, 128), (stride_vt, stride_vr, stride_vh, 1), T.bfloat16
        ),
        sub_starts: T.Tensor((num_subblocks,), T.int32),
        sub_lens: T.Tensor((num_subblocks,), T.int32),
        packed_fp8: T.Tensor((world_size, local_tokens, fused_local, 128), fp8_ty),
        packed_scales: T.Tensor((world_size, num_subblocks, fused_local), T.float32),
    ):
        with T.Kernel(num_subblocks, world_size, fused_local, threads=threads) as (pid_sb, pid_r, pid_wh):
            T.assume(stride_qt % vec == 0)
            T.assume(stride_qr % vec == 0)
            T.assume(stride_qh % vec == 0)
            T.assume(stride_kt % vec == 0)
            T.assume(stride_kr % vec == 0)
            T.assume(stride_kh % vec == 0)
            T.assume(stride_vt % vec == 0)
            T.assume(stride_vr % vec == 0)
            T.assume(stride_vh % vec == 0)
            tid = T.get_thread_binding()
            r_in_tile = tid // lanes_per_row
            c_lane = tid % lanes_per_row
            col_base = c_lane * vec
            warp_id = tid // 32
            warp_lane = tid % 32

            sb_start = T.alloc_var(T.int32, sub_starts[pid_sb])
            sb_len = T.alloc_var(T.int32, sub_lens[pid_sb])

            buf = T.alloc_local((num_iters, vec), T.bfloat16)
            out_vec = T.alloc_local((vec,), fp8_ty)
            amax_loc = T.alloc_local((1,), T.float32)
            warp_sh = T.alloc_shared((num_warps,), T.float32)
            amax_loc[0] = 1e-12

            for it in T.unroll(num_iters):
                rel_t = it * rows_per_iter + r_in_tile
                if rel_t < sb_len:
                    tok = T.alloc_var(T.int32, sb_start + rel_t)
                    if pid_wh < hq_local:
                        for vi in T.vectorized(vec):
                            buf[it, vi] = q[tok, pid_r, pid_wh, col_base + vi]
                    elif pid_wh < hq_local + hkv_local:
                        kh = T.alloc_var(T.int32, pid_wh - hq_local)
                        for vi in T.vectorized(vec):
                            buf[it, vi] = k[tok, pid_r, kh, col_base + vi]
                    else:
                        vh = T.alloc_var(T.int32, pid_wh - hq_local - hkv_local)
                        for vi in T.vectorized(vec):
                            buf[it, vi] = v[tok, pid_r, vh, col_base + vi]
                    for vi in T.unroll(vec):
                        amax_loc[0] = T.max(amax_loc[0], T.abs(T.cast(buf[it, vi], T.float32)))

            for offset in T.unroll(5):
                amax_loc[0] = T.max(amax_loc[0], T.shfl_xor(amax_loc[0], 16 >> offset))
            if warp_lane == 0:
                warp_sh[warp_id] = amax_loc[0]
            T.sync_threads()

            if warp_id == 0:
                wmax = T.alloc_local((1,), T.float32)
                wmax[0] = T.if_then_else(warp_lane < num_warps, warp_sh[warp_lane], 1e-12)
                for offset in T.unroll(3):
                    wmax[0] = T.max(wmax[0], T.shfl_xor(wmax[0], 4 >> offset))
                if warp_lane == 0:
                    sc = wmax[0] * (1.0 / 448.0)
                    packed_scales[pid_r, pid_sb, pid_wh] = sc
                    warp_sh[0] = sc
            T.sync_threads()

            scale = warp_sh[0]
            for it in T.unroll(num_iters):
                rel_t = it * rows_per_iter + r_in_tile
                if rel_t < sb_len:
                    tok_w = T.alloc_var(T.int32, sb_start + rel_t)
                    for vi in T.unroll(vec):
                        qf = T.min(T.max(T.cast(buf[it, vi], T.float32) / scale, -448.0), 448.0)
                        out_vec[vi] = T.cast(qf, fp8_ty)
                    for vi in T.vectorized(vec):
                        packed_fp8[pid_r, tok_w, pid_wh, col_base + vi] = out_vec[vi]

    return pack_ulysses_fp8_tl_kernel


def try_tl_pack_ulysses_bf16_to_fp8_subblocks(
    q_4d: torch.Tensor,
    k_4d: torch.Tensor,
    v_4d: torch.Tensor,
    sub_starts: torch.Tensor,
    sub_lens: torch.Tensor,
    send_fp8: torch.Tensor,
    send_scales: torch.Tensor,
) -> bool:
    if not is_magi2_tilelang_enabled(q_4d.device):
        return False
    local_tokens, world_size, hq_local, d_q = q_4d.shape
    hkv_local = k_4d.shape[2]
    num_sb = sub_starts.numel()
    if (
        local_tokens <= 0
        or num_sb <= 0
        or d_q != 128
        or q_4d.dtype != torch.bfloat16
        or k_4d.dtype != torch.bfloat16
        or v_4d.dtype != torch.bfloat16
        or sub_starts.dtype != torch.int32
        or sub_lens.dtype != torch.int32
        or not sub_starts.is_contiguous()
        or not sub_lens.is_contiguous()
        or not _check_aligned_last_contig(q_4d, 8)
        or not _check_aligned_last_contig(k_4d, 8)
        or not _check_aligned_last_contig(v_4d, 8)
        or not send_fp8.is_contiguous()
        or not send_scales.is_contiguous()
    ):
        return False

    key = ("pack_ulysses_fp8", world_size, hq_local, hkv_local)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    fused_local = hq_local + 2 * hkv_local
    kern = _build_tl_pack_ulysses_bf16_to_fp8_subblocks(world_size, hq_local, hkv_local)
    kern(
        q_4d,
        k_4d,
        v_4d,
        sub_starts,
        sub_lens,
        send_fp8.view(world_size, local_tokens, fused_local, 128),
        send_scales.view(world_size, num_sb, fused_local),
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 3. Fused QK-RMSNorm + inverse_permute + NeoX RoPE + Ulysses shard pack
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _build_tl_qkv_norm_rope_ulysses_pack_bf16(
    world_size: int,
    hq_local: int,
    hkv_local: int,
    num_modality: int,
    rope_half: int,
    norm_w_dtype: torch.dtype,
    inv_dtype: torch.dtype,
    mod_dtype: torch.dtype,
    rows_per_cta: int = 16,
):
    hq_total = world_size * hq_local
    hkv_total = world_size * hkv_local
    fused_local = hq_local + 2 * hkv_local
    total_qkv_cols = (hq_total + 2 * hkv_total) * 128
    rope_dim = max(2 * rope_half, 2)
    multi_mod = num_modality > 1
    w_rows = max(num_modality, 1)
    nw_ty = _tl_float_dtype(norm_w_dtype)
    nw_vec = 4 if norm_w_dtype == torch.float32 else 8
    nw_groups = 8 // nw_vec
    inv_ty = _tl_index_dtype(inv_dtype)
    mod_ty = _tl_index_dtype(mod_dtype)

    lanes_per_row = 16
    vec = 8
    threads = rows_per_cta * lanes_per_row

    num_tokens = T.dynamic("num_tokens")
    stride_qkv_t = T.dynamic("stride_qkv_t")
    stride_rope_t = T.dynamic("stride_rope_t")

    @tilelang.jit(**_tl_jit_kwargs())
    def qkv_norm_rope_pack_tl_kernel(
        qkv: T.StridedTensor((num_tokens, total_qkv_cols), (stride_qkv_t, 1), T.bfloat16),
        q_norm_w: T.Tensor((w_rows, 128), nw_ty),
        k_norm_w: T.Tensor((w_rows, 128), nw_ty),
        inv_perm: T.Tensor((num_tokens,), inv_ty),
        perm_mod: T.Tensor((num_tokens,), mod_ty),
        rope: T.StridedTensor((num_tokens, rope_dim), (stride_rope_t, 1), T.float32),
        packed_out: T.Tensor((world_size, num_tokens, fused_local, 128), T.bfloat16),
        eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), world_size, fused_local, threads=threads) as (
            pid_b,
            pid_r,
            pid_wh,
        ):
            T.assume(stride_qkv_t % vec == 0)
            tid = T.get_thread_binding()
            r_in_blk = tid // lanes_per_row
            lane = tid % lanes_per_row
            warp_lane = tid % 32
            col_base = lane * vec
            tok_u = pid_b * rows_per_cta + r_in_blk

            x_loc = T.alloc_local((vec,), T.bfloat16)
            w_loc = T.alloc_local((vec,), nw_ty)
            o_loc = T.alloc_local((vec,), T.bfloat16)
            xf_loc = T.alloc_local((vec,), T.float32)
            pf_loc = T.alloc_local((vec,), T.float32)

            if pid_wh >= hq_local + hkv_local:
                if tok_u < num_tokens:
                    src_tok_v = T.alloc_var(T.int32, T.cast(inv_perm[tok_u], T.int32))
                    vh = pid_wh - hq_local - hkv_local
                    head_col_v = T.alloc_var(
                        T.int32, (hq_total + hkv_total + pid_r * hkv_local + vh) * 128 + col_base
                    )
                    for vi in T.vectorized(vec):
                        x_loc[vi] = qkv[src_tok_v, head_col_v + vi]
                    for vi in T.vectorized(vec):
                        packed_out[pid_r, tok_u, pid_wh, col_base + vi] = x_loc[vi]
            else:
                for vi in T.unroll(vec):
                    xf_loc[vi] = 0.0
                if tok_u < num_tokens:
                    src_tok = T.alloc_var(T.int32, T.cast(inv_perm[tok_u], T.int32))
                    head_off = T.alloc_var(
                        T.int32,
                        T.if_then_else(
                            pid_wh < hq_local,
                            pid_r * hq_local + pid_wh,
                            hq_total + pid_r * hkv_local + (pid_wh - hq_local),
                        ),
                    )
                    head_col = T.alloc_var(T.int32, head_off * 128 + col_base)
                    for vi in T.vectorized(vec):
                        x_loc[vi] = qkv[src_tok, head_col + vi]

                    sq = T.alloc_local((1,), T.float32)
                    sq[0] = 0.0
                    for vi in T.unroll(vec):
                        fv = T.cast(x_loc[vi], T.float32)
                        xf_loc[vi] = fv
                        sq[0] += fv * fv
                    for offset in T.unroll(4):
                        sq[0] += T.shfl_xor(sq[0], 8 >> offset)
                    inv_rms = T.rsqrt(sq[0] * (1.0 / 128.0) + eps)

                    mod_id = T.alloc_var(T.int32, T.cast(perm_mod[src_tok], T.int32) if multi_mod else 0)
                    if pid_wh < hq_local:
                        for g in T.unroll(nw_groups):
                            for vi in T.vectorized(nw_vec):
                                w_loc[g * nw_vec + vi] = q_norm_w[mod_id, col_base + g * nw_vec + vi]
                    else:
                        for g in T.unroll(nw_groups):
                            for vi in T.vectorized(nw_vec):
                                w_loc[g * nw_vec + vi] = k_norm_w[mod_id, col_base + g * nw_vec + vi]

                    for vi in T.unroll(vec):
                        xf_loc[vi] = xf_loc[vi] * inv_rms * (T.cast(w_loc[vi], T.float32) + 1.0)

                if rope_half == 0:
                    if tok_u < num_tokens:
                        for vi in T.unroll(vec):
                            o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]
                elif rope_half % vec == 0:
                    delta_lane = rope_half // vec
                    partner_sub = T.if_then_else(
                        lane < delta_lane,
                        lane + delta_lane,
                        T.if_then_else(lane < 2 * delta_lane, lane - delta_lane, lane),
                    )
                    partner_wlane = (warp_lane // 16) * 16 + partner_sub
                    for vi in T.unroll(vec):
                        pf_loc[vi] = T.shfl_sync(xf_loc[vi], partner_wlane, 32)
                    if tok_u < num_tokens:
                        if lane < delta_lane:
                            for vi in T.unroll(vec):
                                c = col_base + vi
                                s_v = rope[tok_u, c]
                                c_v = rope[tok_u, rope_half + c]
                                o_loc[vi] = T.cast(xf_loc[vi] * c_v - pf_loc[vi] * s_v, T.bfloat16)
                        elif lane < 2 * delta_lane:
                            for vi in T.unroll(vec):
                                j = col_base + vi - rope_half
                                s_v = rope[tok_u, j]
                                c_v = rope[tok_u, rope_half + j]
                                o_loc[vi] = T.cast(xf_loc[vi] * c_v + pf_loc[vi] * s_v, T.bfloat16)
                        else:
                            for vi in T.unroll(vec):
                                o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]
                else:
                    x_sh = T.alloc_shared((rows_per_cta, 128), T.float32)
                    if tok_u < num_tokens:
                        for vi in T.vectorized(vec):
                            x_sh[r_in_blk, col_base + vi] = xf_loc[vi]
                    T.sync_threads()
                    if tok_u < num_tokens:
                        for vi in T.unroll(vec):
                            c = col_base + vi
                            if c < rope_half:
                                o_loc[vi] = T.cast(
                                    xf_loc[vi] * rope[tok_u, rope_half + c]
                                    - x_sh[r_in_blk, c + rope_half] * rope[tok_u, c],
                                    T.bfloat16,
                                )
                            elif c < 2 * rope_half:
                                j = c - rope_half
                                o_loc[vi] = T.cast(
                                    xf_loc[vi] * rope[tok_u, rope_half + j] + x_sh[r_in_blk, j] * rope[tok_u, j],
                                    T.bfloat16,
                                )
                            else:
                                o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]

    return qkv_norm_rope_pack_tl_kernel


def try_tl_qkv_norm_rope_ulysses_pack(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    world_size: int,
    hq_local: int,
    hkv_local: int,
    num_modality: int,
    eps: float,
) -> bool:
    if not is_magi2_tilelang_enabled(qkv.device):
        return False
    rope_dim = int(rope.shape[-1])
    w_rows = max(num_modality, 1)
    if (
        qkv.dtype != torch.bfloat16
        or packed_out.dtype != torch.bfloat16
        or q_norm_w.dtype != k_norm_w.dtype
        or _tl_float_dtype(q_norm_w.dtype) is None
        or _tl_index_dtype(inv_permute_mapping.dtype) is None
        or _tl_index_dtype(permuted_modality_mapping.dtype) is None
        or rope.dtype != torch.float32
        or rope_dim <= 0
        or rope_dim > 128
        or rope_dim % 2 != 0
        or q_norm_w.numel() != w_rows * 128
        or k_norm_w.numel() != w_rows * 128
        or not _check_aligned_last_contig(qkv, 8)
        or rope.stride(-1) != 1
        or not (
            q_norm_w.is_contiguous()
            and k_norm_w.is_contiguous()
            and inv_permute_mapping.is_contiguous()
            and permuted_modality_mapping.is_contiguous()
            and packed_out.is_contiguous()
        )
    ):
        return False

    rope_half = rope_dim // 2
    key = (
        "qkv_norm_rope_pack",
        world_size,
        hq_local,
        hkv_local,
        num_modality,
        rope_half,
        q_norm_w.dtype,
        inv_permute_mapping.dtype,
        permuted_modality_mapping.dtype,
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    kern = _build_tl_qkv_norm_rope_ulysses_pack_bf16(
        world_size=world_size,
        hq_local=hq_local,
        hkv_local=hkv_local,
        num_modality=num_modality,
        rope_half=rope_half,
        norm_w_dtype=q_norm_w.dtype,
        inv_dtype=inv_permute_mapping.dtype,
        mod_dtype=permuted_modality_mapping.dtype,
    )
    kern(
        qkv,
        q_norm_w.view(w_rows, 128),
        k_norm_w.view(w_rows, 128),
        inv_permute_mapping,
        permuted_modality_mapping,
        rope,
        packed_out,
        float(eps),
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 4. Contiguous-LDG.128 interleaved SwiGLU7 + group-128 FP8 quantization
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_interleaved_swiglu7_and_fp8_128(half_n: int, in_dtype: torch.dtype, rows_per_cta: int = 8):
    num_groups = half_n // FP8_BLOCK_SIZE
    fp8_ty = _tl_fp8_dtype()
    in_ty = _tl_float_dtype(in_dtype)
    lanes_per_group = 16
    threads = rows_per_cta * lanes_per_group
    in_width = 2 * half_n
    num_rows = T.dynamic("num_rows")
    stride_xm = T.dynamic("stride_xm")

    @tilelang.jit(**_tl_jit_kwargs(fast_math=False))
    def interleaved_swiglu7_fp8_tl_kernel(
        x: T.StridedTensor((num_rows, in_width), (stride_xm, 1), in_ty),
        out_q: T.Tensor((num_rows, half_n), fp8_ty),
        out_s: T.Tensor((num_rows, num_groups), T.float32),
    ):
        with T.Kernel(T.ceildiv(num_rows, rows_per_cta), num_groups, threads=threads) as (pid_m, pid_g):
            T.assume(stride_xm % 8 == 0)
            tid = T.get_thread_binding()
            r_in_blk = tid // lanes_per_group
            lane = tid % lanes_per_group
            row = pid_m * rows_per_cta + r_in_blk

            if row < num_rows:
                in0 = T.alloc_local((8,), in_ty)
                in1 = T.alloc_local((8,), in_ty)
                act = T.alloc_local((8,), T.float32)
                q_loc = T.alloc_local((8,), fp8_ty)
                amax_loc = T.alloc_local((1,), T.float32)

                in_col = pid_g * 256 + lane * 16
                out_col = pid_g * 128 + lane * 8

                for v in T.vectorized(8):
                    in0[v] = x[row, in_col + v]
                    in1[v] = x[row, in_col + 8 + v]

                amax_loc[0] = 1e-10
                for p in T.unroll(4):
                    g0 = T.min(T.cast(in0[2 * p], T.float32), 7.0)
                    u0 = T.min(T.max(T.cast(in0[2 * p + 1], T.float32), -7.0), 7.0)
                    a0 = g0 * T.sigmoid(1.702 * g0) * (u0 + 1.0)
                    act[p] = a0
                    amax_loc[0] = T.max(amax_loc[0], T.abs(a0))

                for p in T.unroll(4):
                    g1 = T.min(T.cast(in1[2 * p], T.float32), 7.0)
                    u1 = T.min(T.max(T.cast(in1[2 * p + 1], T.float32), -7.0), 7.0)
                    a1 = g1 * T.sigmoid(1.702 * g1) * (u1 + 1.0)
                    act[4 + p] = a1
                    amax_loc[0] = T.max(amax_loc[0], T.abs(a1))

                for offset in T.unroll(4):
                    amax_loc[0] = T.max(amax_loc[0], T.shfl_xor(amax_loc[0], 8 >> offset))

                scale = amax_loc[0] * (1.0 / 448.0)
                if lane == 0:
                    out_s[row, pid_g] = scale

                for v in T.unroll(8):
                    q_loc[v] = T.cast(T.min(T.max(act[v] / scale, -448.0), 448.0), fp8_ty)
                for v in T.vectorized(8):
                    out_q[row, out_col + v] = q_loc[v]

    return interleaved_swiglu7_fp8_tl_kernel


def try_tl_interleaved_swiglu7_and_fp8_128(
    x_2d: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
) -> bool:
    if not is_magi2_tilelang_enabled(x_2d.device):
        return False
    half_n = out_q.shape[1]
    if (
        x_2d.dtype not in (torch.bfloat16, torch.float16)
        or half_n <= 0
        or half_n % FP8_BLOCK_SIZE != 0
        or not _check_aligned_last_contig(x_2d, 8)
        or not out_q.is_contiguous()
        or not out_s.is_contiguous()
    ):
        return False

    key = ("interleaved_swiglu7_fp8", half_n, x_2d.dtype)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_interleaved_swiglu7_and_fp8_128(half_n, x_2d.dtype)(x_2d, out_q, out_s)
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 5. MoE weighted unpermute reduction
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_moe_unpermute_weighted_sum(d_head: int, top_k: int, out_dtype: torch.dtype, rows_per_cta: int = 8):
    d_tiles = d_head // 256
    vec = 8
    threads = rows_per_cta * 32
    out_ty = _tl_float_dtype(out_dtype)
    num_rows = T.dynamic("num_rows")
    num_routes = T.dynamic("num_routes")

    @tilelang.jit(**_tl_jit_kwargs())
    def moe_unpermute_tl_kernel(
        mm2: T.Tensor((num_routes, d_head), out_ty),
        inv_perm: T.Tensor((num_rows, top_k), T.int32),
        weights: T.Tensor((num_rows, top_k), T.float32),
        out: T.Tensor((num_rows, d_head), out_ty),
    ):
        with T.Kernel(T.ceildiv(num_rows, rows_per_cta), d_tiles, threads=threads) as (pid_m, pid_d):
            tid = T.get_thread_binding()
            warp_id = tid // 32
            lane = tid % 32
            row = pid_m * rows_per_cta + warp_id
            col_base = pid_d * 256 + lane * vec

            if row < num_rows:
                my_src = T.alloc_local((1,), T.int32)
                my_w = T.alloc_local((1,), T.float32)
                my_src[0] = 0
                my_w[0] = 0.0
                if lane < top_k:
                    my_src[0] = inv_perm[row, lane]
                    my_w[0] = weights[row, lane]

                acc = T.alloc_local((vec,), T.float32)
                v_loc = T.alloc_local((vec,), out_ty)
                o_loc = T.alloc_local((vec,), out_ty)
                for v in T.unroll(vec):
                    acc[v] = 0.0

                for k in T.unroll(top_k):
                    s_row = T.shfl_sync(my_src[0], k, 32)
                    wk = T.shfl_sync(my_w[0], k, 32)
                    for v in T.vectorized(vec):
                        v_loc[v] = mm2[s_row, col_base + v]
                    for v in T.unroll(vec):
                        acc[v] += T.cast(v_loc[v], T.float32) * wk

                for v in T.unroll(vec):
                    o_loc[v] = T.cast(acc[v], out_ty)
                for v in T.vectorized(vec):
                    out[row, col_base + v] = o_loc[v]

    return moe_unpermute_tl_kernel


def try_tl_moe_unpermute_weighted_sum(
    mm2_out: torch.Tensor,
    inv_perm: torch.Tensor,
    route_weights: torch.Tensor,
    out_flat: torch.Tensor,
) -> bool:
    if not is_magi2_tilelang_enabled(mm2_out.device):
        return False
    m_rows, top_k = route_weights.shape
    d_head = mm2_out.shape[1]
    if (
        d_head <= 0
        or d_head % 256 != 0
        or not (1 <= top_k <= 32)
        or mm2_out.dtype not in (torch.bfloat16, torch.float16)
        or out_flat.dtype != mm2_out.dtype
        or inv_perm.dtype != torch.int32
        or route_weights.dtype != torch.float32
        or not (
            mm2_out.is_contiguous()
            and inv_perm.is_contiguous()
            and route_weights.is_contiguous()
            and out_flat.is_contiguous()
        )
    ):
        return False

    key = ("moe_unpermute", d_head, top_k, mm2_out.dtype)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_moe_unpermute_weighted_sum(d_head, top_k, mm2_out.dtype)(
        mm2_out, inv_perm.view(m_rows, top_k), route_weights.view(m_rows, top_k), out_flat
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 6. CTA shared-memory histogram MoE rank assignment
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_moe_assign_ranks_shared(
    num_experts: int,
    top_k: int,
    wstride: int = ROUTING_PAD,
    threads: int = 256,
    items_per_thread: int = 4,
):
    block_items = threads * items_per_thread
    cursor_numel = num_experts * wstride
    num_routes = T.dynamic("num_routes")
    src_numel = T.dynamic("src_numel")

    @tilelang.jit(**_tl_jit_kwargs())
    def moe_assign_ranks_sh_tl_kernel(
        route_ids: T.Tensor((num_routes,), T.int32),
        write_offsets: T.Tensor((cursor_numel,), T.int32),
        sorted_src_row: T.Tensor((src_numel,), T.int32),
        inv_perm: T.Tensor((num_routes,), T.int32),
    ):
        with T.Kernel(T.ceildiv(num_routes, block_items), threads=threads) as (bid,):
            tid = T.get_thread_binding()
            sh_cnt = T.alloc_shared((num_experts,), T.int32)
            sh_base = T.alloc_shared((num_experts,), T.int32)

            e_loc = T.alloc_local((items_per_thread,), T.int32)
            off_loc = T.alloc_local((items_per_thread,), T.int32)

            for i in T.unroll((num_experts + threads - 1) // threads):
                ei = i * threads + tid
                if ei < num_experts:
                    sh_cnt[ei] = 0
            T.sync_threads()

            base_idx = bid * block_items
            for it in T.unroll(items_per_thread):
                idx = base_idx + it * threads + tid
                if idx < num_routes:
                    e = T.alloc_var(T.int32, route_ids[idx])
                    e_loc[it] = e
                    off_loc[it] = T.atomic_add(sh_cnt[e], T.int32(1), return_prev=True)
                else:
                    e_loc[it] = -1
                    off_loc[it] = 0
            T.sync_threads()

            for i in T.unroll((num_experts + threads - 1) // threads):
                ei = i * threads + tid
                if ei < num_experts:
                    cnt = T.alloc_var(T.int32, sh_cnt[ei])
                    if cnt > 0:
                        sh_base[ei] = T.atomic_add(write_offsets[ei * wstride], cnt, return_prev=True)
            T.sync_threads()

            for it in T.unroll(items_per_thread):
                idx = base_idx + it * threads + tid
                if idx < num_routes:
                    dst = sh_base[e_loc[it]] + off_loc[it]
                    inv_perm[idx] = dst
                    sorted_src_row[dst] = idx // top_k

    return moe_assign_ranks_sh_tl_kernel


def try_tl_moe_assign_ranks(
    route_ids: torch.Tensor,
    cursor_buf: torch.Tensor,
    sorted_src_row: torch.Tensor,
    inv_perm: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
) -> bool:
    if not is_magi2_tilelang_enabled(route_ids.device):
        return False
    if (
        not (0 < num_experts <= 2048)
        or top_k <= 0
        or route_ids.dtype != torch.int32
        or cursor_buf.dtype != torch.int32
        or sorted_src_row.dtype != torch.int32
        or inv_perm.dtype != torch.int32
        or cursor_buf.numel() != num_experts * ROUTING_PAD
        or not (
            route_ids.is_contiguous()
            and cursor_buf.is_contiguous()
            and sorted_src_row.is_contiguous()
            and inv_perm.is_contiguous()
        )
    ):
        return False

    key = ("moe_assign_ranks", num_experts, top_k)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_moe_assign_ranks_shared(num_experts, top_k)(
        route_ids.view(-1), cursor_buf, sorted_src_row, inv_perm
    )
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 7. Fused permute + sigmoid attention gate + group-128 FP8 quantization
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_permute_gate_and_fp8_128(
    world_size: int,
    hq_local: int,
    head_shard_4d: bool,
    attn_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    perm_dtype: torch.dtype,
    rows_per_cta: int = 8,
):
    num_heads = world_size * hq_local
    width = num_heads * 128
    fp8_ty = _tl_fp8_dtype()
    attn_ty = _tl_float_dtype(attn_dtype)
    gate_ty = _tl_float_dtype(gate_dtype)
    perm_ty = _tl_index_dtype(perm_dtype)
    lanes_per_head = 16
    vec = 8
    threads = rows_per_cta * lanes_per_head

    num_tokens = T.dynamic("num_tokens")
    stride_at = T.dynamic("stride_at")
    stride_aw = T.dynamic("stride_aw")
    stride_ah = T.dynamic("stride_ah")
    stride_gt = T.dynamic("stride_gt")

    @tilelang.jit(**_tl_jit_kwargs(fast_math=False))
    def permute_gate_fp8_tl_kernel(
        attn: T.StridedTensor(
            (num_tokens, world_size, hq_local, 128),
            (stride_at, stride_aw, stride_ah, 1),
            attn_ty,
        ),
        gates: T.StridedTensor((num_tokens, num_heads), (stride_gt, 1), gate_ty),
        perm: T.Tensor((num_tokens,), perm_ty),
        out_q: T.Tensor((num_tokens, width), fp8_ty),
        out_s: T.Tensor((num_tokens, num_heads), T.float32),
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (pid_m, pid_g):
            T.assume(stride_at % vec == 0)
            T.assume(stride_aw % vec == 0)
            T.assume(stride_ah % vec == 0)
            tid = T.get_thread_binding()
            r_in_blk = tid // lanes_per_head
            lane = tid % lanes_per_head
            row = pid_m * rows_per_cta + r_in_blk
            col_base = lane * vec

            if row < num_tokens:
                src_tok = T.alloc_var(T.int32, T.cast(perm[row], T.int32))
                w_idx = (pid_g // hq_local) if head_shard_4d else 0
                h_idx = (pid_g % hq_local) if head_shard_4d else pid_g

                a_loc = T.alloc_local((vec,), attn_ty)
                gf_loc = T.alloc_local((vec,), T.float32)
                q_loc = T.alloc_local((vec,), fp8_ty)
                amax_loc = T.alloc_local((1,), T.float32)

                for v in T.vectorized(vec):
                    a_loc[v] = attn[src_tok, w_idx, h_idx, col_base + v]
                sig_g = T.sigmoid(T.cast(gates[row, pid_g], T.float32))

                amax_loc[0] = 1e-10
                for v in T.unroll(vec):
                    gv = T.cast(a_loc[v], T.float32) * sig_g
                    gf_loc[v] = gv
                    amax_loc[0] = T.max(amax_loc[0], T.abs(gv))

                for offset in T.unroll(4):
                    amax_loc[0] = T.max(amax_loc[0], T.shfl_xor(amax_loc[0], 8 >> offset))

                scale = amax_loc[0] * (1.0 / 448.0)
                if lane == 0:
                    out_s[row, pid_g] = scale
                out_col = pid_g * 128 + col_base
                for v in T.unroll(vec):
                    q_loc[v] = T.cast(T.min(T.max(gf_loc[v] / scale, -448.0), 448.0), fp8_ty)
                for v in T.vectorized(vec):
                    out_q[row, out_col + v] = q_loc[v]

    return permute_gate_fp8_tl_kernel


def try_tl_permute_gate_fp8_quant_2d(
    attention_4d_or_3d: torch.Tensor,
    gates_2d: torch.Tensor,
    permute_mapping: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    *,
    world_size: int,
    hq_local: int,
    head_shard_4d: bool,
) -> bool:
    if not is_magi2_tilelang_enabled(attention_4d_or_3d.device):
        return False
    attn_4d = attention_4d_or_3d if head_shard_4d else attention_4d_or_3d.unsqueeze(1)
    if (
        attn_4d.dtype not in (torch.bfloat16, torch.float16)
        or _tl_float_dtype(gates_2d.dtype) is None
        or _tl_index_dtype(permute_mapping.dtype) is None
        or gates_2d.stride(-1) != 1
        or not permute_mapping.is_contiguous()
        or not _check_aligned_last_contig(attn_4d, 8)
        or not out_q.is_contiguous()
        or not out_s.is_contiguous()
    ):
        return False

    eff_world = world_size if head_shard_4d else 1
    key = (
        "permute_gate_fp8",
        eff_world,
        hq_local,
        bool(head_shard_4d),
        attn_4d.dtype,
        gates_2d.dtype,
        permute_mapping.dtype,
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_permute_gate_and_fp8_128(
        eff_world,
        hq_local,
        bool(head_shard_4d),
        attn_4d.dtype,
        gates_2d.dtype,
        permute_mapping.dtype,
    )(attn_4d, gates_2d, permute_mapping, out_q, out_s)
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 8. Exact-tiled multimodal (weight + 1) RMSNorm + group-128 FP8 quantization
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _build_tl_multimodal_rmsnorm_and_fp8_128(
    hidden_size: int,
    num_modality: int,
    x_dtype: torch.dtype,
    norm_w_dtype: torch.dtype,
    mod_dtype: torch.dtype,
    threads: int = 128,
    vec: int = 8,
):
    tile_w = threads * vec
    full_groups = hidden_size // tile_w
    cached_groups = max(full_groups - 1, 0)
    cache_width = max(cached_groups * tile_w, 1)
    num_quant_groups = hidden_size // FP8_BLOCK_SIZE
    scale_blocks_per_tile = tile_w // FP8_BLOCK_SIZE
    lanes_per_qblock = FP8_BLOCK_SIZE // vec
    num_warps = threads // 32
    warp_shuffles = num_warps.bit_length() - 1
    multi_mod = num_modality > 1
    w_rows = max(num_modality, 1)
    fp8_ty = _tl_fp8_dtype()
    x_ty = _tl_float_dtype(x_dtype)
    nw_ty = _tl_float_dtype(norm_w_dtype)
    nw_vec = 4 if norm_w_dtype == torch.float32 else 8
    nw_groups = vec // nw_vec
    mod_ty = _tl_index_dtype(mod_dtype)

    num_rows = T.dynamic("num_rows")
    stride_xt = T.dynamic("stride_xt")

    @tilelang.jit(**_tl_jit_kwargs(fast_math=False))
    def multimodal_rmsnorm_fp8_tl_kernel(
        x: T.StridedTensor((num_rows, hidden_size), (stride_xt, 1), x_ty),
        norm_w: T.Tensor((w_rows, hidden_size), nw_ty),
        perm_mod: T.Tensor((num_rows,), mod_ty),
        out_q: T.Tensor((num_rows, hidden_size), fp8_ty),
        out_s: T.Tensor((num_rows, num_quant_groups), T.float32),
        eps: T.float32,
    ):
        with T.Kernel(num_rows, threads=threads) as (row,):
            T.assume(stride_xt % vec == 0)
            tid = T.get_thread_binding()
            warp_id = tid // 32
            warp_lane = tid % 32

            x_loc = T.alloc_local((vec,), T.float32)
            xb_loc = T.alloc_local((vec,), x_ty)
            w_loc = T.alloc_local((vec,), nw_ty)
            nf_loc = T.alloc_local((vec,), T.float32)
            q_loc = T.alloc_local((vec,), fp8_ty)
            sum_sq = T.alloc_local((1,), T.float32)
            amax_loc = T.alloc_local((1,), T.float32)

            x_cache = T.alloc_shared((cache_width,), T.float32)
            warp_sh = T.alloc_shared((num_warps,), T.float32)

            sum_sq[0] = 0.0
            for g in T.serial(full_groups):
                base = g * tile_w + tid * vec
                for v in T.vectorized(vec):
                    xb_loc[v] = x[row, base + v]
                for v in T.unroll(vec):
                    fv = T.cast(xb_loc[v], T.float32)
                    x_loc[v] = fv
                    sum_sq[0] += fv * fv
                if g < cached_groups:
                    for v in T.vectorized(vec):
                        x_cache[base + v] = x_loc[v]

            for offset in T.unroll(5):
                sum_sq[0] += T.shfl_xor(sum_sq[0], 16 >> offset)
            if warp_lane == 0:
                warp_sh[warp_id] = sum_sq[0]
            T.sync_threads()

            if warp_id == 0:
                val = T.alloc_local((1,), T.float32)
                val[0] = T.if_then_else(warp_lane < num_warps, warp_sh[warp_lane], 0.0)
                for offset in T.unroll(warp_shuffles):
                    val[0] += T.shfl_xor(val[0], (num_warps // 2) >> offset)
                if warp_lane == 0:
                    warp_sh[0] = T.rsqrt(val[0] * (1.0 / hidden_size) + eps)
            T.sync_threads()

            inv_rms = warp_sh[0]
            mod_id = T.alloc_var(T.int32, T.cast(perm_mod[row], T.int32) if multi_mod else 0)

            for rev_g in T.serial(full_groups):
                g = full_groups - 1 - rev_g
                base = g * tile_w + tid * vec
                if g < cached_groups:
                    for v in T.vectorized(vec):
                        x_loc[v] = x_cache[base + v]
                for wg in T.unroll(nw_groups):
                    for v in T.vectorized(nw_vec):
                        w_loc[wg * nw_vec + v] = norm_w[mod_id, base + wg * nw_vec + v]

                amax_loc[0] = 1e-10
                for v in T.unroll(vec):
                    nb = T.cast(x_loc[v] * inv_rms * (T.cast(w_loc[v], T.float32) + 1.0), x_ty)
                    nf = T.cast(nb, T.float32)
                    nf_loc[v] = nf
                    amax_loc[0] = T.max(amax_loc[0], T.abs(nf))

                for offset in T.unroll(4):
                    amax_loc[0] = T.max(amax_loc[0], T.shfl_xor(amax_loc[0], 8 >> offset))

                scale = amax_loc[0] * (1.0 / 448.0)
                if tid % lanes_per_qblock == 0:
                    qcol = g * scale_blocks_per_tile + (tid // lanes_per_qblock)
                    out_s[row, qcol] = scale

                for v in T.unroll(vec):
                    q_loc[v] = T.cast(T.min(T.max(nf_loc[v] / scale, -448.0), 448.0), fp8_ty)
                for v in T.vectorized(vec):
                    out_q[row, base + v] = q_loc[v]

    return multimodal_rmsnorm_fp8_tl_kernel


def try_tl_multimodal_rmsnorm_and_fp8_128(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    *,
    num_modality: int,
    eps: float,
) -> bool:
    if not is_magi2_tilelang_enabled(x_2d.device):
        return False
    _, h = x_2d.shape
    w_rows = max(num_modality, 1)
    if (
        h <= 0
        or h > 8192
        or h % 512 != 0
        or x_2d.dtype not in (torch.bfloat16, torch.float16)
        or _tl_float_dtype(norm_weight.dtype) is None
        or _tl_index_dtype(permuted_modality_mapping.dtype) is None
        or norm_weight.numel() != w_rows * h
        or not _check_aligned_last_contig(x_2d, 8)
        or not (
            norm_weight.is_contiguous()
            and permuted_modality_mapping.is_contiguous()
            and out_q.is_contiguous()
            and out_s.is_contiguous()
        )
    ):
        return False

    threads = 128 if h % 1024 == 0 else 64
    key = (
        "mm_rmsnorm_fp8",
        h,
        num_modality,
        x_2d.dtype,
        norm_weight.dtype,
        permuted_modality_mapping.dtype,
        threads,
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_multimodal_rmsnorm_and_fp8_128(
        h,
        num_modality,
        x_2d.dtype,
        norm_weight.dtype,
        permuted_modality_mapping.dtype,
        threads=threads,
        vec=8,
    )(x_2d, norm_weight.view(w_rows, h), permuted_modality_mapping, out_q, out_s, float(eps))
    _COMPILED_KEYS.add(key)
    return True


# ---------------------------------------------------------------------------
# 9. 16B-aligned 272 B/head FP8 Head-EP All-to-All quantizer + pre-permuter
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _build_tl_quant_and_pack_fp8_ep_send(
    num_heads: int,
    total_heads: int,
    d_head: int,
    shards: int,
    pre_perm: bool,
    x_dtype: torch.dtype,
    rows_per_cta: int = 8,
):
    fp8_ty = _tl_fp8_dtype()
    x_ty = _tl_float_dtype(x_dtype)
    local_heads = total_heads // shards if pre_perm else total_heads
    lanes_per_row = 32
    vec = 8
    threads = rows_per_cta * lanes_per_row

    num_tokens = T.dynamic("num_tokens")
    m_rows = T.dynamic("m_rows")
    stride_xt = T.dynamic("stride_xt")
    stride_xh = T.dynamic("stride_xh")
    stride_oq = T.dynamic("stride_oq")
    stride_os = T.dynamic("stride_os")

    @tilelang.jit(**_tl_jit_kwargs(fast_math=False))
    def quant_pack_ep_tl_kernel(
        x: T.StridedTensor((num_tokens, num_heads, d_head), (stride_xt, stride_xh, 1), x_ty),
        out_q: T.StridedTensor((m_rows, d_head), (stride_oq, 1), fp8_ty),
        out_s: T.StridedTensor((m_rows, 4), (stride_os, 1), T.float32),
        part_tokens: T.int32,
        eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (pid_t, pid_h):
            T.assume(stride_xt % vec == 0)
            T.assume(stride_xh % vec == 0)
            T.assume(stride_oq % vec == 0)
            tid = T.get_thread_binding()
            r_in_blk = tid // lanes_per_row
            lane = tid % lanes_per_row
            sub_group = lane // 16
            sub_lane = lane % 16
            tok = pid_t * rows_per_cta + r_in_blk
            col_base = lane * vec

            if tok < num_tokens:
                xb = T.alloc_local((vec,), x_ty)
                xf = T.alloc_local((vec,), T.float32)
                ql = T.alloc_local((vec,), fp8_ty)
                amax_loc = T.alloc_local((1,), T.float32)

                for v in T.vectorized(vec):
                    xb[v] = x[tok, pid_h, col_base + v]
                amax_loc[0] = eps
                for v in T.unroll(vec):
                    fv = T.cast(xb[v], T.float32)
                    xf[v] = fv
                    amax_loc[0] = T.max(amax_loc[0], T.abs(fv))

                for offset in T.unroll(4):
                    amax_loc[0] = T.max(amax_loc[0], T.shfl_xor(amax_loc[0], 8 >> offset))

                dst_row = T.alloc_var(
                    T.int32,
                    (
                        (
                            ((tok // part_tokens) * shards + (pid_h // local_heads)) * part_tokens
                            + (tok % part_tokens)
                        )
                        * local_heads
                        + (pid_h % local_heads)
                    )
                    if pre_perm
                    else (tok * total_heads + pid_h),
                )

                scale = amax_loc[0] * (1.0 / 448.0)
                for v in T.unroll(vec):
                    ql[v] = T.cast(T.min(T.max(xf[v] / scale, -448.0), 448.0), fp8_ty)
                for v in T.vectorized(vec):
                    out_q[dst_row, col_base + v] = ql[v]

                if sub_lane == 0:
                    out_s[dst_row, sub_group] = scale
                    out_s[dst_row, 2 + sub_group] = 0.0

    return quant_pack_ep_tl_kernel


def try_tl_quant_and_pack_fp8_ep_send(
    x_heads: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    *,
    total_heads: int,
    shards: int,
    can_pre_permute: bool,
    part_tokens: int,
    eps: float,
) -> bool:
    if not is_magi2_tilelang_enabled(x_heads.device):
        return False
    _, num_heads, d_head = x_heads.shape
    if (
        d_head != 256
        or x_heads.dtype not in (torch.bfloat16, torch.float16)
        or out_s.shape[-1] != 4
        or not _check_aligned_last_contig(x_heads, 8)
        or not _check_aligned_last_contig(out_q, 8)
        or out_s.stride(-1) != 1
    ):
        return False

    eff_shards = shards if can_pre_permute else 1
    key = ("quant_pack_ep", num_heads, total_heads, d_head, eff_shards, bool(can_pre_permute), x_heads.dtype)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    _build_tl_quant_and_pack_fp8_ep_send(
        num_heads=num_heads,
        total_heads=total_heads,
        d_head=d_head,
        shards=eff_shards,
        pre_perm=bool(can_pre_permute),
        x_dtype=x_heads.dtype,
    )(x_heads, out_q, out_s, int(part_tokens), float(eps))
    _COMPILED_KEYS.add(key)
    return True


def prewarm_magi2_tilelang_kernels(
    *,
    device: torch.device | str | None = None,
    hidden_size: int = 3072,
    ulysses_world_size: int = 8,
    num_heads_q: int = 24,
    num_heads_kv: int = 24,
    moe_total_heads: int = 12,
    moe_local_heads: int = 3,
    moe_head_dim: int = 256,
    moe_experts_per_head: int = 256,
    moe_top_k: int = 6,
    moe_ep_shards: int = 4,
    rope_dim: int = 96,
) -> None:
    """Pre-compile MAGI-2 production TileLang kernels outside ``MUSAGraph`` capture."""
    resolved = torch.device("musa") if device is None else torch.device(device)
    if not is_magi2_tilelang_enabled(resolved) or _is_stream_capturing():
        return

    try:
        from mate.mega_mhc_kernel import prewarm_mega_tilelang

        prewarm_mega_tilelang(hidden_size=hidden_size, num_modalities=3, device=resolved)
    except Exception:
        pass

    t_warm = 64
    # 1. MoE routing Top-K (with and without fused counts)
    logits = torch.zeros((moe_local_heads, t_warm, moe_experts_per_head), dtype=torch.float32, device=resolved)
    bias = torch.zeros((moe_local_heads, moe_experts_per_head), dtype=torch.float32, device=resolved)
    w_out = torch.empty((t_warm * moe_local_heads, moe_top_k), dtype=torch.float32, device=resolved)
    id_out = torch.zeros((t_warm * moe_local_heads, moe_top_k), dtype=torch.int32, device=resolved)
    total_loc_experts = moe_local_heads * moe_experts_per_head
    hist = torch.zeros((total_loc_experts * ROUTING_PAD,), dtype=torch.int32, device=resolved)
    for hb in (hist, None):
        try_tl_route_topk_token_major_fused(
            logits,
            moe_top_k,
            dense_bias=bias,
            weights_out=w_out,
            route_ids_out=id_out,
            hist_buf=hb,
            route_norm=True,
            norm_eps=1e-12,
            route_scale=4.9,
        )

    # 2. MoE rank assignment & weighted unpermute
    n_routes = t_warm * moe_local_heads * moe_top_k
    cursor = torch.zeros((total_loc_experts * ROUTING_PAD,), dtype=torch.int32, device=resolved)
    src_row = torch.zeros((n_routes,), dtype=torch.int32, device=resolved)
    inv_p = torch.zeros((n_routes,), dtype=torch.int32, device=resolved)
    try_tl_moe_assign_ranks(
        id_out.view(-1),
        cursor,
        src_row,
        inv_p,
        num_experts=total_loc_experts,
        top_k=moe_top_k,
    )
    mm2 = torch.zeros((n_routes, moe_head_dim), dtype=torch.bfloat16, device=resolved)
    unp_out = torch.empty((t_warm * moe_local_heads, moe_head_dim), dtype=torch.bfloat16, device=resolved)
    try_tl_moe_unpermute_weighted_sum(mm2, inv_p, w_out, unp_out)

    # 3. Head-EP send quant & pack (pre-permuted and plain)
    x_ep = torch.zeros((t_warm, moe_total_heads, moe_head_dim), dtype=torch.bfloat16, device=resolved)
    send_2d = torch.empty((t_warm * moe_total_heads, 272), dtype=torch.uint8, device=resolved)
    oq_ep = send_2d[:, :moe_head_dim].view(torch.float8_e4m3fn)
    os_ep = send_2d[:, moe_head_dim:].view(torch.float32)
    if moe_ep_shards > 1 and moe_total_heads % moe_ep_shards == 0:
        try_tl_quant_and_pack_fp8_ep_send(
            x_ep,
            oq_ep,
            os_ep,
            total_heads=moe_total_heads,
            shards=moe_ep_shards,
            can_pre_permute=True,
            part_tokens=t_warm // 2,
            eps=1e-10,
        )
    try_tl_quant_and_pack_fp8_ep_send(
        x_ep,
        oq_ep,
        os_ep,
        total_heads=moe_total_heads,
        shards=1,
        can_pre_permute=False,
        part_tokens=t_warm,
        eps=1e-10,
    )

    # 4. Interleaved SwiGLU7 + FP8 (shared experts half_n=1280 & dense MLP half_n=12288)
    for half_n in (1280, 4 * hidden_size):
        x_sw = torch.zeros((t_warm, 2 * half_n), dtype=torch.bfloat16, device=resolved)
        q_sw = torch.empty((t_warm, half_n), dtype=torch.float8_e4m3fn, device=resolved)
        s_sw = torch.empty((t_warm, half_n // FP8_BLOCK_SIZE), dtype=torch.float32, device=resolved)
        try_tl_interleaved_swiglu7_and_fp8_128(x_sw, q_sw, s_sw)

    # 5. Multimodal RMSNorm + FP8 (1-mod and 3-mod, int64 and int32 mapping)
    x_nm = torch.zeros((t_warm, hidden_size), dtype=torch.bfloat16, device=resolved)
    q_nm = torch.empty((t_warm, hidden_size), dtype=torch.float8_e4m3fn, device=resolved)
    s_nm = torch.empty((t_warm, hidden_size // FP8_BLOCK_SIZE), dtype=torch.float32, device=resolved)
    for n_mod in (1, 3):
        nw = torch.zeros((n_mod * hidden_size,), dtype=torch.float32, device=resolved)
        for idx_dt in (torch.int64, torch.int32):
            pm = torch.zeros((t_warm,), dtype=idx_dt, device=resolved)
            try_tl_multimodal_rmsnorm_and_fp8_128(x_nm, nw, pm, q_nm, s_nm, num_modality=n_mod, eps=1e-6)

    # 6. Attention QKV norm + RoPE + Ulysses pack, sub-block FP8 pack, and output permute+gate+FP8
    if ulysses_world_size >= 1 and num_heads_q % ulysses_world_size == 0 and num_heads_kv % ulysses_world_size == 0:
        hq_l = num_heads_q // ulysses_world_size
        hkv_l = num_heads_kv // ulysses_world_size
        f_l = hq_l + 2 * hkv_l
        qkv = torch.zeros((t_warm, (num_heads_q + 2 * num_heads_kv) * 128), dtype=torch.bfloat16, device=resolved)
        rope = torch.zeros((t_warm, rope_dim), dtype=torch.float32, device=resolved)
        packed = torch.empty((ulysses_world_size, t_warm, f_l, 128), dtype=torch.bfloat16, device=resolved)
        inv_i64 = torch.zeros((t_warm,), dtype=torch.int64, device=resolved)
        for n_mod in (1, 3):
            qw = torch.zeros((n_mod * 128,), dtype=torch.float32, device=resolved)
            kw = torch.zeros((n_mod * 128,), dtype=torch.float32, device=resolved)
            for mod_dt in (torch.int64, torch.int32):
                pm = torch.zeros((t_warm,), dtype=mod_dt, device=resolved)
                try_tl_qkv_norm_rope_ulysses_pack(
                    qkv,
                    qw,
                    kw,
                    inv_i64,
                    pm,
                    rope,
                    packed,
                    world_size=ulysses_world_size,
                    hq_local=hq_l,
                    hkv_local=hkv_l,
                    num_modality=n_mod,
                    eps=1e-6,
                )
        if ulysses_world_size > 1:
            q_v = packed[:, :, :hq_l].transpose(0, 1)
            k_v = packed[:, :, hq_l : hq_l + hkv_l].transpose(0, 1)
            v_v = packed[:, :, hq_l + hkv_l :].transpose(0, 1)
            sb_starts = torch.tensor([0], dtype=torch.int32, device=resolved)
            sb_lens = torch.tensor([t_warm], dtype=torch.int32, device=resolved)
            send_q = torch.empty((ulysses_world_size * t_warm, f_l, 128), dtype=torch.float8_e4m3fn, device=resolved)
            send_s = torch.empty((ulysses_world_size, f_l), dtype=torch.float32, device=resolved)
            try_tl_pack_ulysses_bf16_to_fp8_subblocks(q_v, k_v, v_v, sb_starts, sb_lens, send_q, send_s)

        attn_4d = torch.zeros((t_warm, ulysses_world_size, hq_l, 128), dtype=torch.bfloat16, device=resolved)
        gates_2d = torch.zeros((t_warm, num_heads_q), dtype=torch.bfloat16, device=resolved)
        oq_at = torch.empty((t_warm, num_heads_q * 128), dtype=torch.float8_e4m3fn, device=resolved)
        os_at = torch.empty((t_warm, num_heads_q), dtype=torch.float32, device=resolved)
        try_tl_permute_gate_fp8_quant_2d(
            attn_4d,
            gates_2d,
            inv_i64,
            oq_at,
            os_at,
            world_size=ulysses_world_size,
            hq_local=hq_l,
            head_shard_4d=(ulysses_world_size > 1),
        )
