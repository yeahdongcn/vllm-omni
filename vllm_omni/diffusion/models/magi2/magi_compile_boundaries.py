# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Subgraph-boundary custom ops for MAGI-2 whole-block MagiCompiler tracing."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from .attention import VarlenHandler

if TYPE_CHECKING:
    from .modeling_magi2 import Magi2TransformerLayer

ATTEND_BOUNDARY_OP = "magi2_compile::attend_boundary"
MOE_BOUNDARY_OP = "magi2_compile::moe_boundary"
MOE_RESIDENT_BOUNDARY_OP = "magi2_compile::moe_resident_boundary"
MOE_RESIDENT_OVERLAP_BOUNDARY_OP = "magi2_compile::moe_resident_overlap_boundary"
MAGI2_SPLITTING_OPS: tuple[str, ...] = (
    ATTEND_BOUNDARY_OP,
    MOE_BOUNDARY_OP,
    MOE_RESIDENT_BOUNDARY_OP,
    MOE_RESIDENT_OVERLAP_BOUNDARY_OP,
)


class _BlockExecutionContext(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.varlen_handler: VarlenHandler | None = None
        self.cp_split_sizes: list[int] | torch.Tensor | None = None
        self.modality_dispatcher: Any | None = None


_BLOCK_EXEC_CTX = _BlockExecutionContext()


@contextmanager
def bind_block_exec_context(
    varlen_handler: VarlenHandler,
    cp_split_sizes: list[int] | torch.Tensor,
    modality_dispatcher: Any | None = None,
):
    """Bind per-call varlen, CP/EP split, and modality metadata outside Dynamo's traced arguments."""

    prev_varlen = _BLOCK_EXEC_CTX.varlen_handler
    prev_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    prev_disp = _BLOCK_EXEC_CTX.modality_dispatcher
    _BLOCK_EXEC_CTX.varlen_handler = varlen_handler
    _BLOCK_EXEC_CTX.cp_split_sizes = cp_split_sizes
    _BLOCK_EXEC_CTX.modality_dispatcher = modality_dispatcher
    try:
        yield
    finally:
        _BLOCK_EXEC_CTX.varlen_handler = prev_varlen
        _BLOCK_EXEC_CTX.cp_split_sizes = prev_splits
        _BLOCK_EXEC_CTX.modality_dispatcher = prev_disp


@dataclass
class _AttnBoundaryEntry:
    attn_ref: weakref.ReferenceType[nn.Module]
    orig_attend: Callable[..., torch.Tensor]


@dataclass
class _MoeBoundaryEntry:
    moe_ref: weakref.ReferenceType[nn.Module]
    orig_forward: Callable[..., torch.Tensor]
    ep_split_fn: Callable[[list[int] | torch.Tensor], list[int] | None]
    slots: tuple[tuple[weakref.ReferenceType[nn.Module], str, bool], ...]
    mlp_ref: weakref.ReferenceType[nn.Module] | None = None
    orig_overlap: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None


_BOUNDARY_LOCK = threading.Lock()
_NEXT_BOUNDARY_ID = 0
_ATTN_BOUNDARY_REGISTRY: dict[int, _AttnBoundaryEntry] = {}
_MOE_BOUNDARY_REGISTRY: dict[int, _MoeBoundaryEntry] = {}
_CUSTOM_OPS_REGISTERED = False


def _allocate_boundary_id() -> int:
    global _NEXT_BOUNDARY_ID
    with _BOUNDARY_LOCK:
        _NEXT_BOUNDARY_ID += 1
        return _NEXT_BOUNDARY_ID


def _run_attend_boundary_impl(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, attn_id: int
) -> torch.Tensor:
    entry = _ATTN_BOUNDARY_REGISTRY.get(attn_id)
    attn_mod = None if entry is None else entry.attn_ref()
    if entry is None or attn_mod is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 attention boundary id={attn_id}")
    varlen, cp_splits = _BLOCK_EXEC_CTX.varlen_handler, _BLOCK_EXEC_CTX.cp_split_sizes
    if varlen is None or cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for attend_boundary")
    orig_sinks = attn_mod._parameters.get("sinks")
    swapped = orig_sinks is not sinks
    if swapped:
        attn_mod._parameters["sinks"] = sinks  # type: ignore[assignment]
    try:
        return entry.orig_attend(q, k, v, varlen, cp_splits)
    finally:
        if swapped:
            attn_mod._parameters["sinks"] = orig_sinks


def _run_moe_boundary_impl(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
    entry = _MOE_BOUNDARY_REGISTRY.get(moe_id)
    moe_mod = None if entry is None else entry.moe_ref()
    if entry is None or moe_mod is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 MoE boundary id={moe_id}")
    cp_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    if cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for moe_boundary")
    if len(tensors) != len(entry.slots):
        raise RuntimeError(f"MAGI-2 MoE boundary expected {len(entry.slots)} tensors, got {len(tensors)}")

    saved: list[tuple[nn.Module, str, bool, Any]] = []
    swapped_from_cpu = False
    try:
        for tensor, (owner_ref, attr_name, is_param) in zip(tensors, entry.slots, strict=True):
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("Expired submodule in MAGI-2 MoE boundary")
            table = owner._parameters if is_param else owner._buffers
            orig_val = table.get(attr_name)
            if orig_val is not tensor:
                if isinstance(orig_val, torch.Tensor) and orig_val.device.type == "cpu":
                    swapped_from_cpu = True
                saved.append((owner, attr_name, is_param, orig_val))
                table[attr_name] = tensor  # type: ignore[assignment]
        return entry.orig_forward(routed, entry.ep_split_fn(cp_splits)).contiguous()
    finally:
        for owner, attr_name, is_param, orig_val in reversed(saved):
            (owner._parameters if is_param else owner._buffers)[attr_name] = orig_val
        if swapped_from_cpu:
            if hasattr(moe_mod, "_bf16_packed_w13"):
                moe_mod._bf16_packed_w13 = None  # type: ignore[attr-defined]
                moe_mod._bf16_packed_w13_key = None  # type: ignore[attr-defined]
            if hasattr(moe_mod, "_owned_fp8_w13"):
                moe_mod._owned_fp8_w13 = None  # type: ignore[attr-defined]
                moe_mod._packed_fp8_w13_scale = None  # type: ignore[attr-defined]
                moe_mod._owned_fp8_w2_nt = None  # type: ignore[attr-defined]
                moe_mod._fp8_w2_nt_scale = None  # type: ignore[attr-defined]
                moe_mod._owns_fp8_layout = False  # type: ignore[attr-defined]
            if hasattr(moe_mod, "_router_gate_planes"):
                moe_mod._router_gate_planes = None  # type: ignore[attr-defined]
                moe_mod._router_gate_key = None  # type: ignore[attr-defined]


def _run_moe_resident_boundary_impl(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
    entry = _MOE_BOUNDARY_REGISTRY.get(moe_id)
    if entry is None or entry.moe_ref() is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 MoE boundary id={moe_id}")
    cp_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    if cp_splits is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for moe_resident_boundary")
    return entry.orig_forward(routed, entry.ep_split_fn(cp_splits)).contiguous()


def _run_moe_resident_overlap_boundary_impl(
    routed: torch.Tensor,
    shared_fc1_out: torch.Tensor,
    mod_fc1_out: torch.Tensor,
    moe_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    entry = _MOE_BOUNDARY_REGISTRY.get(moe_id)
    mlp_mod = None if entry is None or entry.mlp_ref is None else entry.mlp_ref()
    if entry is None or entry.moe_ref() is None or mlp_mod is None or entry.orig_overlap is None:
        raise RuntimeError(f"Invalid or expired MAGI-2 MoE overlap boundary id={moe_id}")
    cp_splits = _BLOCK_EXEC_CTX.cp_split_sizes
    dispatcher = _BLOCK_EXEC_CTX.modality_dispatcher
    if cp_splits is None or dispatcher is None:
        raise RuntimeError("MAGI-2 block execution context is not bound for moe_resident_overlap_boundary")
    routed_out, shared_out = entry.orig_overlap(
        routed,
        shared_fc1_out,
        mod_fc1_out,
        dispatcher,
        entry.ep_split_fn(cp_splits),
    )
    return routed_out.contiguous(), shared_out.contiguous()


def ensure_boundary_custom_ops_registered() -> None:
    """Idempotently register attention and MoE subgraph-boundary custom ops."""

    global _CUSTOM_OPS_REGISTERED
    with _BOUNDARY_LOCK:
        if not _CUSTOM_OPS_REGISTERED:

            @torch.library.custom_op(ATTEND_BOUNDARY_OP, mutates_args=())
            def attend_boundary(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, attn_id: int
            ) -> torch.Tensor:
                return _run_attend_boundary_impl(q, k, v, sinks, attn_id)

            @attend_boundary.register_fake
            def _attend_fake(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, attn_id: int
            ) -> torch.Tensor:
                del k, v, sinks, attn_id
                if q.ndim == 4:
                    return torch.empty(
                        (q.shape[1], q.shape[0], q.shape[2], q.shape[3]), dtype=q.dtype, device=q.device
                    ).permute(1, 0, 2, 3)
                return torch.empty_like(q, memory_format=torch.contiguous_format)

            @torch.library.custom_op(MOE_BOUNDARY_OP, mutates_args=())
            def moe_boundary(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
                return _run_moe_boundary_impl(routed, tensors, moe_id)

            @moe_boundary.register_fake
            def _moe_fake(routed: torch.Tensor, tensors: list[torch.Tensor], moe_id: int) -> torch.Tensor:
                del tensors, moe_id
                return torch.empty_like(routed, memory_format=torch.contiguous_format)

            @torch.library.custom_op(MOE_RESIDENT_BOUNDARY_OP, mutates_args=())
            def moe_resident_boundary(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
                return _run_moe_resident_boundary_impl(routed, moe_id)

            @moe_resident_boundary.register_fake
            def _moe_resident_fake(routed: torch.Tensor, moe_id: int) -> torch.Tensor:
                del moe_id
                return torch.empty_like(routed, memory_format=torch.contiguous_format)

            @torch.library.custom_op(MOE_RESIDENT_OVERLAP_BOUNDARY_OP, mutates_args=())
            def moe_resident_overlap_boundary(
                routed: torch.Tensor,
                shared_fc1_out: torch.Tensor,
                mod_fc1_out: torch.Tensor,
                moe_id: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return _run_moe_resident_overlap_boundary_impl(routed, shared_fc1_out, mod_fc1_out, moe_id)

            @moe_resident_overlap_boundary.register_fake
            def _moe_resident_overlap_fake(
                routed: torch.Tensor,
                shared_fc1_out: torch.Tensor,
                mod_fc1_out: torch.Tensor,
                moe_id: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                del shared_fc1_out, mod_fc1_out, moe_id
                return (
                    torch.empty_like(routed, memory_format=torch.contiguous_format),
                    torch.empty_like(routed, memory_format=torch.contiguous_format),
                )

            _CUSTOM_OPS_REGISTERED = True

    try:
        from magi_compiler.config import get_compile_config

        global_cfg = get_compile_config()
        for op_name in MAGI2_SPLITTING_OPS:
            if op_name not in global_cfg.splitting_ops:
                global_cfg.splitting_ops.append(op_name)
    except (ImportError, ModuleNotFoundError):
        pass


class LightweightModalityDispatcher:
    """View-only modality dispatcher safe to construct inside Dynamo-traced blocks."""

    def __init__(
        self,
        permute_mapping: torch.Tensor,
        inv_permute_mapping: torch.Tensor,
        group_size_cpu: list[int],
        num_modalities: int,
        group_size: torch.Tensor | None = None,
        permuted_modality_mapping: torch.Tensor | None = None,
        mhc_starts: torch.Tensor | None = None,
        mhc_ends: torch.Tensor | None = None,
        mhc_mods: torch.Tensor | None = None,
    ) -> None:
        self.permute_mapping = permute_mapping
        self.inv_permute_mapping = inv_permute_mapping
        self.group_size_cpu = group_size_cpu
        self.num_modalities = num_modalities
        self.group_size = group_size
        self.permuted_modality_mapping = permuted_modality_mapping
        self.mhc_starts = mhc_starts
        self.mhc_ends = mhc_ends
        self.mhc_mods = mhc_mods

    def dispatch(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(tensor, self.group_size_cpu, dim=0))

    @staticmethod
    def undispatch(*groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(groups, dim=0)

    def permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.permute_mapping)

    def inverse_permute(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.inv_permute_mapping)


def install_layer_boundary_ops(layer: Magi2TransformerLayer, *, pass_moe_weights: bool = True) -> None:
    """Replace ``attend`` and ``moe_mlp.forward`` on *layer* with splitting custom-op boundaries."""

    ensure_boundary_custom_ops_registered()
    attn_mod = layer.attention
    if not getattr(attn_mod, "_magi2_boundary_installed", False):
        attn_id = _allocate_boundary_id()
        orig_attend = attn_mod.attend
        with _BOUNDARY_LOCK:
            _ATTN_BOUNDARY_REGISTRY[attn_id] = _AttnBoundaryEntry(weakref.ref(attn_mod), orig_attend)

        def _wrapped_attend(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            varlen_handler: VarlenHandler,
            cp_split_sizes: list[int] | torch.Tensor,
            _attn_mod: nn.Module = attn_mod,
            _attn_id: int = attn_id,
            _orig: Callable[..., torch.Tensor] = orig_attend,
        ) -> torch.Tensor:
            if _BLOCK_EXEC_CTX.varlen_handler is None:
                return _orig(q, k, v, varlen_handler, cp_split_sizes)
            return torch.ops.magi2_compile.attend_boundary(q, k, v, _attn_mod.sinks, _attn_id)

        attn_mod.attend = _wrapped_attend  # type: ignore[method-assign]
        attn_mod._magi2_boundary_installed = True  # type: ignore[attr-defined]

    mlp_mod = layer.mlp
    moe_mod = getattr(mlp_mod, "moe_mlp", None)
    if isinstance(moe_mod, nn.Module) and not getattr(moe_mod, "_magi2_boundary_installed", False):
        moe_id = _allocate_boundary_id()
        orig_moe_forward = moe_mod.forward
        ep_split_fn = mlp_mod.ep_sequence_split_sizes  # type: ignore[attr-defined]
        slots: list[tuple[weakref.ReferenceType[nn.Module], str, bool]] = []
        for _, submod in moe_mod.named_modules():
            for p_name, param in submod._parameters.items():
                if param is not None:
                    slots.append((weakref.ref(submod), p_name, True))
            for b_name, buf in submod._buffers.items():
                if buf is not None:
                    slots.append((weakref.ref(submod), b_name, False))
        slot_tuple = tuple(slots)
        orig_overlap = getattr(mlp_mod, "run_routed_and_shared", None)
        with _BOUNDARY_LOCK:
            _MOE_BOUNDARY_REGISTRY[moe_id] = _MoeBoundaryEntry(
                weakref.ref(moe_mod),
                orig_moe_forward,
                ep_split_fn,
                slot_tuple,
                mlp_ref=weakref.ref(mlp_mod),
                orig_overlap=orig_overlap if callable(orig_overlap) else None,
            )

        def _wrapped_moe_forward(
            routed: torch.Tensor,
            sequence_split_sizes: list[int] | None = None,
            _slots: tuple[tuple[weakref.ReferenceType[nn.Module], str, bool], ...] = slot_tuple,
            _moe_id: int = moe_id,
            _orig: Callable[..., torch.Tensor] = orig_moe_forward,
            _pass_weights: bool = pass_moe_weights,
        ) -> torch.Tensor:
            if _BLOCK_EXEC_CTX.cp_split_sizes is None:
                return _orig(routed, sequence_split_sizes)
            if not _pass_weights:
                return torch.ops.magi2_compile.moe_resident_boundary(routed, _moe_id)
            current_tensors: list[torch.Tensor] = []
            for owner_ref, attr_name, is_param in _slots:
                owner = owner_ref()
                if owner is None:
                    raise RuntimeError("Expired submodule in MAGI-2 MoE wrapper")
                tensor = (owner._parameters if is_param else owner._buffers)[attr_name]
                if tensor is None:
                    raise RuntimeError(f"Expected materialized tensor at {attr_name!r}")
                current_tensors.append(tensor)
            return torch.ops.magi2_compile.moe_boundary(routed, current_tensors, _moe_id)

        moe_mod.forward = _wrapped_moe_forward  # type: ignore[method-assign]
        moe_mod._magi2_boundary_installed = True  # type: ignore[attr-defined]
        if not pass_moe_weights and callable(orig_overlap) and not getattr(mlp_mod, "_magi2_overlap_installed", False):

            def _wrapped_run_routed_and_shared(
                routed: torch.Tensor,
                shared_fc1_out: torch.Tensor,
                mod_fc1_out: torch.Tensor,
                dispatcher: Any,
                ep_split_sizes: list[int] | None,
                _moe_id: int = moe_id,
                _orig_ov: Callable[..., tuple[torch.Tensor, torch.Tensor]] = orig_overlap,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if _BLOCK_EXEC_CTX.cp_split_sizes is None or _BLOCK_EXEC_CTX.modality_dispatcher is None:
                    return _orig_ov(routed, shared_fc1_out, mod_fc1_out, dispatcher, ep_split_sizes)
                return torch.ops.magi2_compile.moe_resident_overlap_boundary(
                    routed, shared_fc1_out, mod_fc1_out, _moe_id
                )

            mlp_mod.run_routed_and_shared = _wrapped_run_routed_and_shared  # type: ignore[method-assign]
            mlp_mod._magi2_overlap_installed = True  # type: ignore[attr-defined]
