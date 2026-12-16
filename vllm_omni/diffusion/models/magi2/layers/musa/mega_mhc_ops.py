# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Graph-safe MATE ``mega_mhc`` custom operators for MAGI-2 on MUSA."""

from __future__ import annotations

import os
import weakref
from collections import OrderedDict
from typing import Any

import torch

try:
    from magi_compiler.api import magi_register_custom_op as _magi_register_custom_op
except (ImportError, ModuleNotFoundError):
    _magi_register_custom_op = None

try:
    from mate import mega_mhc as _mate_mega_mhc
    from mate import mega_mhc_kernel as _mate_mega_mhc_kernel
except (ImportError, ModuleNotFoundError):
    _mate_mega_mhc = None
    _mate_mega_mhc_kernel = None

_MAX_PACK_CACHE = 256
_MAX_NORM_CACHE = 128

_PACK_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[
        tuple[weakref.ReferenceType[torch.Tensor], ...],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ],
] = OrderedDict()

_NORM_WEIGHT_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor],
] = OrderedDict()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _tensor_version(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


def _is_stream_capturing() -> bool:
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        is_capturing = getattr(musa, "is_current_stream_capturing", None)
        if callable(is_capturing):
            return bool(is_capturing())
    return False


def has_mate_mega_mhc() -> bool:
    """Return ``True`` when MATE exposes the fused MP31 ``mega_mhc`` kernels."""
    return (
        _mate_mega_mhc is not None
        and _mate_mega_mhc_kernel is not None
        and hasattr(_mate_mega_mhc, "mhc_fused_post_pre")
        and hasattr(_mate_mega_mhc, "mhc_logits_fused")
        and hasattr(_mate_mega_mhc_kernel, "mhc_pre_fused")
        and hasattr(_mate_mega_mhc_kernel, "mhc_post_mix_fused")
    )


def is_mate_mega_mhc_enabled() -> bool:
    """Return ``True`` when MATE ``mega_mhc`` is importable and enabled."""
    return has_mate_mega_mhc() and _env_bool("MAGI2_MEGA_MHC", True)


def mate_mhc_logits_single_mod(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Compute single-modality ``[T, 24]`` mHC logits via ``mate.mega_mhc.mhc_logits_fused``."""
    if _mate_mega_mhc is None:
        raise RuntimeError("mate.mega_mhc is not available")
    phi_t = _prepare_phi_transposed(phi_fused)
    return _mate_mega_mhc.mhc_logits_fused(
        flattened,
        phi_t,
        rms_eps=float(eps),
        prenorm_weight=weight,
        prenorm_weight_offset=1.0,
    )


def mate_mhc_logits_multi_mod(
    flattened: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Compute multi-modality ``[T, 24]`` mHC logits via ``mate.mega_mhc.mhc_logits_fused``."""
    if _mate_mega_mhc is None:
        raise RuntimeError("mate.mega_mhc is not available")
    phi_t = _prepare_phi_transposed(phi_fused)
    return _mate_mega_mhc.mhc_logits_fused(
        flattened,
        phi_t,
        rms_eps=float(eps),
        prenorm_weight=weight,
        prenorm_weight_offset=1.0,
        modality_table=(starts, ends, mods),
    )


def _prepare_phi_transposed(phi_fused: torch.Tensor) -> torch.Tensor:
    key = ("phi_t", id(phi_fused), phi_fused.data_ptr(), _tensor_version(phi_fused), phi_fused.device)
    hit = _NORM_WEIGHT_CACHE.get(key)
    if hit is not None:
        ref, cached = hit
        if ref() is phi_fused:
            _NORM_WEIGHT_CACHE.move_to_end(key)
            return cached
        _NORM_WEIGHT_CACHE.pop(key, None)

    with torch.no_grad():
        phi_t = phi_fused.float().t().contiguous()
    if not _is_stream_capturing():
        _evict_dead_norm_cache()
        _NORM_WEIGHT_CACHE[key] = (weakref.ref(phi_fused), phi_t)
        while len(_NORM_WEIGHT_CACHE) > _MAX_NORM_CACHE:
            _NORM_WEIGHT_CACHE.popitem(last=False)
    return phi_t


def _prepare_rms_weight_plus_one(weight: torch.Tensor) -> torch.Tensor:
    key = ("rms_w1", id(weight), weight.data_ptr(), _tensor_version(weight), weight.device)
    hit = _NORM_WEIGHT_CACHE.get(key)
    if hit is not None:
        ref, cached = hit
        if ref() is weight:
            _NORM_WEIGHT_CACHE.move_to_end(key)
            return cached
        _NORM_WEIGHT_CACHE.pop(key, None)

    with torch.no_grad():
        w_plus_one = (weight.float() + 1.0).contiguous()
    if not _is_stream_capturing():
        _evict_dead_norm_cache()
        _NORM_WEIGHT_CACHE[key] = (weakref.ref(weight), w_plus_one)
        while len(_NORM_WEIGHT_CACHE) > _MAX_NORM_CACHE:
            _NORM_WEIGHT_CACHE.popitem(last=False)
    return w_plus_one


def _evict_dead_norm_cache() -> None:
    stale = [k for k, (ref, _) in _NORM_WEIGHT_CACHE.items() if ref() is None]
    for k in stale:
        _NORM_WEIGHT_CACHE.pop(k, None)


def prepare_mega_mhc_branch_pack(
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack and cache ``(phi_t, hc_scale, hc_base)`` outside stream capture."""
    params = (phi_fused, alpha_pre, bias_pre, alpha_post, bias_post, alpha_res, bias_res)
    key = (
        *(item for t in params for item in (id(t), t.data_ptr(), _tensor_version(t))),
        phi_fused.device,
        float(scale),
    )
    hit = _PACK_CACHE.get(key)
    if hit is not None:
        refs, pack = hit
        if all(ref() is tensor for ref, tensor in zip(refs, params, strict=True)):
            _PACK_CACHE.move_to_end(key)
            return pack
        _PACK_CACHE.pop(key, None)

    with torch.no_grad():
        phi_t = phi_fused.float().t().contiguous()
        hc_scale = (
            torch.cat((alpha_pre.reshape(1), alpha_post.reshape(1), alpha_res.reshape(1))).float() * float(scale)
        ).contiguous()
        hc_base = torch.cat((bias_pre.reshape(4), bias_post.reshape(4), bias_res.reshape(16))).float().contiguous()
    pack = (phi_t, hc_scale, hc_base)

    if not _is_stream_capturing():
        stale = [k for k, (refs, _) in _PACK_CACHE.items() if any(r() is None for r in refs)]
        for k in stale:
            _PACK_CACHE.pop(k, None)
        _PACK_CACHE[key] = (tuple(weakref.ref(t) for t in params), pack)
        while len(_PACK_CACHE) > _MAX_PACK_CACHE:
            _PACK_CACHE.popitem(last=False)
    return pack


def _mega_mhc_pre_single_mod_fake(
    streams: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    branch_norm_weight: torch.Tensor,
    rms_eps: float,
    branch_norm_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    fuse_branch_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        prenorm_weight,
        phi_fused,
        alpha_pre,
        bias_pre,
        alpha_post,
        bias_post,
        alpha_res,
        bias_res,
        branch_norm_weight,
        rms_eps,
        branch_norm_eps,
        scale,
        sinkhorn_iters,
        sinkhorn_eps,
        fuse_branch_norm,
    )
    tokens, num_streams, hidden = streams.shape
    return (
        streams.new_empty((tokens, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, num_streams, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, hidden), dtype=streams.dtype),
    )


def _mega_mhc_pre_single_mod_impl(
    streams: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    branch_norm_weight: torch.Tensor,
    rms_eps: float,
    branch_norm_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    fuse_branch_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _mate_mega_mhc_kernel is None:
        raise RuntimeError("mate.mega_mhc_kernel is not available")
    tokens, num_streams, _ = streams.shape
    phi_t, hc_scale, hc_base = prepare_mega_mhc_branch_pack(
        phi_fused, alpha_pre, bias_pre, alpha_post, bias_post, alpha_res, bias_res, scale
    )
    norm_w = _prepare_rms_weight_plus_one(branch_norm_weight) if fuse_branch_norm else None
    post_mix, comb_mix, branch_in = _mate_mega_mhc_kernel.mhc_pre_fused(
        streams,
        phi_t,
        hc_scale,
        hc_base,
        float(rms_eps),
        0.0,
        float(sinkhorn_eps),
        2.0,
        int(sinkhorn_iters),
        norm_weight=norm_w,
        norm_eps=float(branch_norm_eps),
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=1.0,
        sinkhorn_mode="matrix_exp",
    )
    return (
        post_mix.reshape(tokens, num_streams),
        comb_mix.transpose(-1, -2).contiguous(),
        branch_in,
    )


def _mega_mhc_pre_multi_mod_fake(
    streams: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        prenorm_weight,
        phi_fused,
        starts,
        ends,
        mods,
        alpha_pre,
        bias_pre,
        alpha_post,
        bias_post,
        alpha_res,
        bias_res,
        rms_eps,
        scale,
        sinkhorn_iters,
        sinkhorn_eps,
    )
    tokens, num_streams, hidden = streams.shape
    return (
        streams.new_empty((tokens, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, num_streams, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, hidden), dtype=streams.dtype),
    )


def _mega_mhc_pre_multi_mod_impl(
    streams: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _mate_mega_mhc_kernel is None:
        raise RuntimeError("mate.mega_mhc_kernel is not available")
    tokens, num_streams, _ = streams.shape
    phi_t, hc_scale, hc_base = prepare_mega_mhc_branch_pack(
        phi_fused, alpha_pre, bias_pre, alpha_post, bias_post, alpha_res, bias_res, scale
    )
    post_mix, comb_mix, branch_in = _mate_mega_mhc_kernel.mhc_pre_fused(
        streams,
        phi_t,
        hc_scale,
        hc_base,
        float(rms_eps),
        0.0,
        float(sinkhorn_eps),
        2.0,
        int(sinkhorn_iters),
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=1.0,
        modality_table=(starts, ends, mods),
        sinkhorn_mode="matrix_exp",
    )
    return (
        post_mix.reshape(tokens, num_streams),
        comb_mix.transpose(-1, -2).contiguous(),
        branch_in,
    )


def _mega_mhc_fused_post_pre_single_mod_fake(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    prev_post_mix: torch.Tensor,
    prev_comb_mix_t: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        branch_output,
        prev_post_mix,
        prev_comb_mix_t,
        prenorm_weight,
        phi_fused,
        alpha_pre,
        bias_pre,
        alpha_post,
        bias_post,
        alpha_res,
        bias_res,
        rms_eps,
        scale,
        sinkhorn_iters,
        sinkhorn_eps,
    )
    tokens, num_streams, hidden = streams.shape
    return (
        streams.new_empty(streams.shape, dtype=streams.dtype),
        streams.new_empty((tokens, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, num_streams, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, hidden), dtype=streams.dtype),
    )


def _mega_mhc_fused_post_pre_single_mod_impl(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    prev_post_mix: torch.Tensor,
    prev_comb_mix_t: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _mate_mega_mhc is None:
        raise RuntimeError("mate.mega_mhc is not available")
    tokens, num_streams, _ = streams.shape
    phi_t, hc_scale, hc_base = prepare_mega_mhc_branch_pack(
        phi_fused, alpha_pre, bias_pre, alpha_post, bias_post, alpha_res, bias_res, scale
    )
    new_streams, post_mix, comb_mix, branch_in = _mate_mega_mhc.mhc_fused_post_pre(
        branch_output,
        streams,
        prev_post_mix,
        prev_comb_mix_t,
        phi_t,
        hc_scale,
        hc_base,
        num_streams=int(num_streams),
        rms_eps=float(rms_eps),
        hc_pre_eps=0.0,
        hc_sinkhorn_eps=float(sinkhorn_eps),
        hc_post_mult_value=2.0,
        sinkhorn_repeat=int(sinkhorn_iters),
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=1.0,
        sinkhorn_mode="matrix_exp",
    )
    return (
        new_streams,
        post_mix.reshape(tokens, num_streams),
        comb_mix.transpose(-1, -2).contiguous(),
        branch_in,
    )


def _mega_mhc_fused_post_pre_multi_mod_fake(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    prev_post_mix: torch.Tensor,
    prev_comb_mix_t: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        branch_output,
        prev_post_mix,
        prev_comb_mix_t,
        prenorm_weight,
        phi_fused,
        starts,
        ends,
        mods,
        alpha_pre,
        bias_pre,
        alpha_post,
        bias_post,
        alpha_res,
        bias_res,
        rms_eps,
        scale,
        sinkhorn_iters,
        sinkhorn_eps,
    )
    tokens, num_streams, hidden = streams.shape
    return (
        streams.new_empty(streams.shape, dtype=streams.dtype),
        streams.new_empty((tokens, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, num_streams, num_streams), dtype=torch.float32),
        streams.new_empty((tokens, hidden), dtype=streams.dtype),
    )


def _mega_mhc_fused_post_pre_multi_mod_impl(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    prev_post_mix: torch.Tensor,
    prev_comb_mix_t: torch.Tensor,
    prenorm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    mods: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    rms_eps: float,
    scale: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _mate_mega_mhc is None:
        raise RuntimeError("mate.mega_mhc is not available")
    tokens, num_streams, _ = streams.shape
    phi_t, hc_scale, hc_base = prepare_mega_mhc_branch_pack(
        phi_fused, alpha_pre, bias_pre, alpha_post, bias_post, alpha_res, bias_res, scale
    )
    new_streams, post_mix, comb_mix, branch_in = _mate_mega_mhc.mhc_fused_post_pre(
        branch_output,
        streams,
        prev_post_mix,
        prev_comb_mix_t,
        phi_t,
        hc_scale,
        hc_base,
        num_streams=int(num_streams),
        rms_eps=float(rms_eps),
        hc_pre_eps=0.0,
        hc_sinkhorn_eps=float(sinkhorn_eps),
        hc_post_mult_value=2.0,
        sinkhorn_repeat=int(sinkhorn_iters),
        prenorm_weight=prenorm_weight,
        prenorm_weight_offset=1.0,
        modality_table=(starts, ends, mods),
        sinkhorn_mode="matrix_exp",
    )
    return (
        new_streams,
        post_mix.reshape(tokens, num_streams),
        comb_mix.transpose(-1, -2).contiguous(),
        branch_in,
    )


def _mega_mhc_post_mix_fake(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix_t: torch.Tensor,
) -> torch.Tensor:
    del branch_output, post_mix, comb_mix_t
    return streams.new_empty(streams.shape, dtype=streams.dtype)


def _mega_mhc_post_mix_impl(
    branch_output: torch.Tensor,
    streams: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix_t: torch.Tensor,
) -> torch.Tensor:
    if _mate_mega_mhc_kernel is None:
        raise RuntimeError("mate.mega_mhc_kernel is not available")
    hidden = streams.shape[-1]
    block = 1024 if (streams.shape[0] > 32 and hidden >= 1024 and hidden % 1024 == 0) else None
    return _mate_mega_mhc_kernel.mhc_post_mix_fused(
        branch_output,
        streams,
        post_mix,
        comb_mix_t,
        num_streams=int(streams.shape[-2]),
        block=block,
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


mega_mhc_pre_single_mod_op = _register_op(
    "magi2::mega_mhc_pre_single_mod",
    _mega_mhc_pre_single_mod_impl,
    _mega_mhc_pre_single_mod_fake,
)
mega_mhc_pre_multi_mod_op = _register_op(
    "magi2::mega_mhc_pre_multi_mod",
    _mega_mhc_pre_multi_mod_impl,
    _mega_mhc_pre_multi_mod_fake,
)
mega_mhc_fused_post_pre_single_mod_op = _register_op(
    "magi2::mega_mhc_fused_post_pre_single_mod",
    _mega_mhc_fused_post_pre_single_mod_impl,
    _mega_mhc_fused_post_pre_single_mod_fake,
)
mega_mhc_fused_post_pre_multi_mod_op = _register_op(
    "magi2::mega_mhc_fused_post_pre_multi_mod",
    _mega_mhc_fused_post_pre_multi_mod_impl,
    _mega_mhc_fused_post_pre_multi_mod_fake,
)
mega_mhc_post_mix_op = _register_op(
    "magi2::mega_mhc_post_mix",
    _mega_mhc_post_mix_impl,
    _mega_mhc_post_mix_fake,
)


__all__ = [
    "has_mate_mega_mhc",
    "is_mate_mega_mhc_enabled",
    "mate_mhc_logits_multi_mod",
    "mate_mhc_logits_single_mod",
    "mega_mhc_fused_post_pre_multi_mod_op",
    "mega_mhc_fused_post_pre_single_mod_op",
    "mega_mhc_post_mix_op",
    "mega_mhc_pre_multi_mod_op",
    "mega_mhc_pre_single_mod_op",
    "prepare_mega_mhc_branch_pack",
]
