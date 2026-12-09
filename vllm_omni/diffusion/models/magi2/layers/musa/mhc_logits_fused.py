# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Graph- and compile-safe fused mHC RMSNorm + FP32-equivalent logits kernels for MUSA.

Replaces the ``MultiModalityRMSNorm(fp32) -> [streams, T, hidden] fp32 transpose/copy -> bmm -> sum``
chain (182 MB FP32 intermediate per call, 80 calls/step) with a single streaming Triton pass over
the contiguous BF16 stream state ``[T, streams * hidden]``:

    rms(t)   = rsqrt(mean_e x[t, e]^2 + eps)
    out[t,j] = rms(t) * sum_e x[t, e] * (w[m(t), e] + 1) * phi[e, j]

Because ``x`` is already BF16, folding ``(w + 1) * phi`` into a cached BF16 ``(hi, lo)`` split
(~18 mantissa bits) and accumulating two BF16 tensor-core dots in FP32 matches the FP32 reference
within ``~1e-4`` max error while running ~2.5x faster and preserving bit-exact ``streams`` state.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Sequence

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from .mega_mhc_ops import (
    is_mate_mega_mhc_enabled,
    mate_mhc_logits_multi_mod,
    mate_mhc_logits_single_mod,
)

try:
    from magi_compiler.api import magi_register_custom_op as _magi_register_custom_op
except Exception:
    _magi_register_custom_op = None

MHC_BLOCK_T = 64
_MAX_PREP_CACHE = 256
_MAX_TABLE_CACHE = 64


def _tensor_version(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


@triton.jit
def _mhc_logits_single_mod_kernel(
    x_ptr,
    ei_ptr,
    el_ptr,
    out_ptr,
    num_tokens,
    stride_xt,
    K: tl.constexpr,
    J: tl.constexpr,
    JP: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    toff = pid * BT + tl.arange(0, BT)
    tmask = toff < num_tokens
    joff = tl.arange(0, JP)
    jmask = joff < J

    ss = tl.zeros((BT,), tl.float32)
    acc = tl.zeros((BT, JP), tl.float32)
    row_ptrs = x_ptr + toff[:, None].to(tl.int64) * stride_xt
    for k0 in range(0, K, BK):
        koff = k0 + tl.arange(0, BK)
        if EVEN_K:
            x = tl.load(row_ptrs + koff[None, :], mask=tmask[:, None], other=0.0)
            off = koff[:, None] * JP + joff[None, :]
            ei = tl.load(ei_ptr + off)
            el = tl.load(el_ptr + off)
        else:
            kmask = koff < K
            x = tl.load(row_ptrs + koff[None, :], mask=tmask[:, None] & kmask[None, :], other=0.0)
            off = koff[:, None] * JP + joff[None, :]
            ei = tl.load(ei_ptr + off, mask=kmask[:, None], other=0.0)
            el = tl.load(el_ptr + off, mask=kmask[:, None], other=0.0)
        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, 1)
        acc = tl.dot(x, ei, acc)
        acc = tl.dot(x, el, acc)

    inv_rms = tl.rsqrt(ss * (1.0 / K) + EPS)
    out = acc * inv_rms[:, None]
    tl.store(
        out_ptr + toff[:, None].to(tl.int64) * J + joff[None, :],
        out,
        mask=tmask[:, None] & jmask[None, :],
    )


@triton.jit
def _mhc_logits_multi_mod_kernel(
    x_ptr,
    ei_ptr,
    el_ptr,
    out_ptr,
    starts_ptr,
    ends_ptr,
    mods_ptr,
    stride_xt,
    K: tl.constexpr,
    J: tl.constexpr,
    JP: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    toff = tl.load(starts_ptr + pid) + tl.arange(0, BT)
    tmask = toff < tl.load(ends_ptr + pid)
    joff = tl.arange(0, JP)
    jmask = joff < J
    base = tl.load(mods_ptr + pid).to(tl.int64) * K * JP

    ss = tl.zeros((BT,), tl.float32)
    acc = tl.zeros((BT, JP), tl.float32)
    row_ptrs = x_ptr + toff[:, None].to(tl.int64) * stride_xt
    for k0 in range(0, K, BK):
        koff = k0 + tl.arange(0, BK)
        if EVEN_K:
            x = tl.load(row_ptrs + koff[None, :], mask=tmask[:, None], other=0.0)
            off = base + koff[:, None] * JP + joff[None, :]
            ei = tl.load(ei_ptr + off)
            el = tl.load(el_ptr + off)
        else:
            kmask = koff < K
            x = tl.load(row_ptrs + koff[None, :], mask=tmask[:, None] & kmask[None, :], other=0.0)
            off = base + koff[:, None] * JP + joff[None, :]
            ei = tl.load(ei_ptr + off, mask=kmask[:, None], other=0.0)
            el = tl.load(el_ptr + off, mask=kmask[:, None], other=0.0)
        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, 1)
        acc = tl.dot(x, ei, acc)
        acc = tl.dot(x, el, acc)

    inv_rms = tl.rsqrt(ss * (1.0 / K) + EPS)
    out = acc * inv_rms[:, None]
    tl.store(
        out_ptr + toff[:, None].to(tl.int64) * J + joff[None, :],
        out,
        mask=tmask[:, None] & jmask[None, :],
    )


_PREP_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[
        weakref.ReferenceType[torch.Tensor],
        weakref.ReferenceType[torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, int, int],
    ],
] = OrderedDict()

_TABLE_CACHE: OrderedDict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()


def prepare_mhc_logits_params(
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    num_modality: int,
    num_streams: int = 4,
    hidden: int = 3072,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Build and cache the BF16 ``(hi, lo)`` split of ``(weight + 1) * phi_fused``."""

    k_dim = num_streams * hidden
    j_cols = 2 * num_streams + num_streams * num_streams
    if phi_fused.shape[-1] != j_cols:
        raise ValueError(f"phi_fused has {phi_fused.shape[-1]} columns, expected {j_cols}")

    key = (
        id(weight),
        weight.data_ptr(),
        _tensor_version(weight),
        id(phi_fused),
        phi_fused.data_ptr(),
        _tensor_version(phi_fused),
        weight.device,
        num_modality,
        k_dim,
        j_cols,
    )
    hit = _PREP_CACHE.get(key)
    if hit is not None:
        w_ref, p_ref, state = hit
        if w_ref() is weight and p_ref() is phi_fused:
            _PREP_CACHE.move_to_end(key)
            return state
        _PREP_CACHE.pop(key, None)

    jp = max(16, triton.next_power_of_2(j_cols))
    with torch.no_grad():
        phi_pad = phi_fused.float().new_zeros((k_dim, jp))
        phi_pad[:, :j_cols] = phi_fused.float()
        w1 = weight.reshape(num_modality, k_dim).float() + 1.0
        eff = w1[:, :, None] * phi_pad[None, :, :]
        eff_hi = eff.to(torch.bfloat16).contiguous()
        eff_lo = (eff - eff_hi.float()).to(torch.bfloat16).contiguous()

    state = (eff_hi, eff_lo, j_cols, jp)
    stale_keys = [k for k, (wr, pr, _) in _PREP_CACHE.items() if wr() is None or pr() is None]
    for stale in stale_keys:
        _PREP_CACHE.pop(stale, None)
    _PREP_CACHE[key] = (weakref.ref(weight), weakref.ref(phi_fused), state)
    while len(_PREP_CACHE) > _MAX_PREP_CACHE:
        _PREP_CACHE.popitem(last=False)
    return state


def build_mhc_block_table(
    group_sizes: Sequence[int],
    *,
    block_t: int = MHC_BLOCK_T,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-CTA ``(starts, ends, mods)`` int32 tables where no CTA straddles a modality."""

    resolved_device = torch.device(device) if device is not None else torch.device("cpu")
    group_tuple = tuple(int(v) for v in group_sizes)
    key = (group_tuple, int(block_t), resolved_device)
    hit = _TABLE_CACHE.get(key)
    if hit is not None:
        _TABLE_CACHE.move_to_end(key)
        return hit

    starts: list[int] = []
    ends: list[int] = []
    mods: list[int] = []
    t0 = 0
    for modality, count in enumerate(group_tuple):
        for off in range(0, count, block_t):
            starts.append(t0 + off)
            ends.append(t0 + min(off + block_t, count))
            mods.append(modality)
        t0 += count
    while len(starts) < 2:
        # Ensure dim 0 has size >= 2 so dynamic-shape Dynamo never 0/1-specializes the block table;
        # start == end == 0 masks out every lane as a zero-work CTA.
        starts.append(0)
        ends.append(0)
        mods.append(0)

    table = (
        torch.tensor(starts, dtype=torch.int32, device=resolved_device),
        torch.tensor(ends, dtype=torch.int32, device=resolved_device),
        torch.tensor(mods, dtype=torch.int32, device=resolved_device),
    )
    _TABLE_CACHE[key] = table
    while len(_TABLE_CACHE) > _MAX_TABLE_CACHE:
        _TABLE_CACHE.popitem(last=False)
    return table


def _select_mhc_launch_cfg(k_dim: int) -> tuple[int, int, int]:
    if k_dim >= 256 and k_dim % 256 == 0:
        return 256, 8, 2
    if k_dim >= 128 and k_dim % 128 == 0:
        return 128, 4, 2
    block_k = max(16, min(128, triton.next_power_of_2(k_dim)))
    return block_k, 4, 1


def _mhc_logits_single_mod_fake(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    num_streams: int,
    hidden: int,
    eps: float,
) -> torch.Tensor:
    del weight, phi_fused, hidden, eps
    j_cols = 2 * num_streams + num_streams * num_streams
    return flattened.new_empty((flattened.shape[0], j_cols), dtype=torch.float32)


def _mhc_logits_single_mod_impl(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    num_streams: int,
    hidden: int,
    eps: float,
) -> torch.Tensor:
    num_tokens = flattened.shape[0]
    k_dim = num_streams * hidden
    j_cols = 2 * num_streams + num_streams * num_streams
    if num_tokens == 0:
        return torch.empty((0, j_cols), device=flattened.device, dtype=torch.float32)
    if (
        is_mate_mega_mhc_enabled()
        and flattened.device.type == "musa"
        and flattened.dtype is torch.bfloat16
        and k_dim >= 64
        and k_dim % 16 == 0
    ):
        return mate_mhc_logits_single_mod(flattened, weight, phi_fused, eps=eps)
    out = torch.empty((num_tokens, j_cols), device=flattened.device, dtype=torch.float32)
    x = flattened if flattened.stride(-1) == 1 else flattened.contiguous()
    eff_hi, eff_lo, _, jp = prepare_mhc_logits_params(weight, phi_fused, 1, num_streams, hidden)
    block_k, num_warps, num_stages = _select_mhc_launch_cfg(k_dim)
    _mhc_logits_single_mod_kernel[(triton.cdiv(num_tokens, MHC_BLOCK_T),)](
        x,
        eff_hi[0],
        eff_lo[0],
        out,
        num_tokens,
        x.stride(0),
        K=k_dim,
        J=j_cols,
        JP=jp,
        BT=MHC_BLOCK_T,
        BK=block_k,
        EVEN_K=(k_dim % block_k == 0),
        EPS=eps,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _mhc_logits_multi_mod_fake(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    num_modality: int,
    num_streams: int,
    hidden: int,
    eps: float,
) -> torch.Tensor:
    del weight, phi_fused, starts, ends, mods, num_modality, hidden, eps
    j_cols = 2 * num_streams + num_streams * num_streams
    return flattened.new_empty((flattened.shape[0], j_cols), dtype=torch.float32)


def _mhc_logits_multi_mod_impl(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    num_modality: int,
    num_streams: int,
    hidden: int,
    eps: float,
) -> torch.Tensor:
    num_tokens = flattened.shape[0]
    k_dim = num_streams * hidden
    j_cols = 2 * num_streams + num_streams * num_streams
    if num_tokens == 0 or starts.numel() == 0:
        return torch.empty((num_tokens, j_cols), device=flattened.device, dtype=torch.float32)
    if (
        is_mate_mega_mhc_enabled()
        and flattened.device.type == "musa"
        and flattened.dtype is torch.bfloat16
        and k_dim >= 64
        and k_dim % 16 == 0
    ):
        return mate_mhc_logits_multi_mod(flattened, weight, phi_fused, starts, ends, mods, eps=eps)
    out = torch.empty((num_tokens, j_cols), device=flattened.device, dtype=torch.float32)
    x = flattened if flattened.stride(-1) == 1 else flattened.contiguous()
    eff_hi, eff_lo, _, jp = prepare_mhc_logits_params(weight, phi_fused, num_modality, num_streams, hidden)
    block_k, num_warps, num_stages = _select_mhc_launch_cfg(k_dim)
    _mhc_logits_multi_mod_kernel[(starts.numel(),)](
        x,
        eff_hi,
        eff_lo,
        out,
        starts,
        ends,
        mods,
        x.stride(0),
        K=k_dim,
        J=j_cols,
        JP=jp,
        BT=MHC_BLOCK_T,
        BK=block_k,
        EVEN_K=(k_dim % block_k == 0),
        EPS=eps,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


if _magi_register_custom_op is not None:
    _mhc_logits_single_mod_op = _magi_register_custom_op(
        name="magi2::mhc_logits_single_mod",
        mutates_args=(),
        infer_output_meta_fn=_mhc_logits_single_mod_fake,
        is_subgraph_boundary=False,
        is_compute_sensitive=True,
    )(_mhc_logits_single_mod_impl)
    _mhc_logits_multi_mod_op = _magi_register_custom_op(
        name="magi2::mhc_logits_multi_mod",
        mutates_args=(),
        infer_output_meta_fn=_mhc_logits_multi_mod_fake,
        is_subgraph_boundary=False,
        is_compute_sensitive=True,
    )(_mhc_logits_multi_mod_impl)
else:
    _mhc_logits_single_mod_op = torch.library.custom_op(
        "magi2::mhc_logits_single_mod",
        mutates_args=(),
    )(_mhc_logits_single_mod_impl)
    _mhc_logits_single_mod_op.register_fake(_mhc_logits_single_mod_fake)
    _mhc_logits_multi_mod_op = torch.library.custom_op(
        "magi2::mhc_logits_multi_mod",
        mutates_args=(),
    )(_mhc_logits_multi_mod_impl)
    _mhc_logits_multi_mod_op.register_fake(_mhc_logits_multi_mod_fake)


def _split_mhc_logits(
    fused: torch.Tensor,
    num_streams: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if out_dtype != torch.float32:
        fused = fused.to(out_dtype)
    pre, post, residual = torch.split(fused, (num_streams, num_streams, num_streams * num_streams), dim=-1)
    return pre, post, residual.view(-1, num_streams, num_streams)


def mhc_logits_fused_single_mod_split(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    *,
    num_streams: int,
    hidden: int,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for mhc_logits_fused_single_mod_split")
    fused = _mhc_logits_single_mod_op(flattened, weight, phi_fused, int(num_streams), int(hidden), float(eps))
    return _split_mhc_logits(fused, num_streams, out_dtype)


def mhc_logits_fused_multi_mod_split(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    *,
    num_modality: int,
    num_streams: int,
    hidden: int,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for mhc_logits_fused_multi_mod_split")
    fused = _mhc_logits_multi_mod_op(
        flattened,
        weight,
        phi_fused,
        starts,
        ends,
        mods,
        int(num_modality),
        int(num_streams),
        int(hidden),
        float(eps),
    )
    return _split_mhc_logits(fused, num_streams, out_dtype)


__all__ = [
    "MHC_BLOCK_T",
    "build_mhc_block_table",
    "mhc_logits_fused_multi_mod_split",
    "mhc_logits_fused_single_mod_split",
    "prepare_mhc_logits_params",
]
