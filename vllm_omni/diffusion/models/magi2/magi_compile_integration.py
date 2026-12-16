# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MagiCompiler regional compilation and CPU weight offload integration for MAGI-2."""

from __future__ import annotations

import importlib.util
import itertools
import logging
import math
import os
import sys
import types
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn

from .attention import VarlenHandler
from .magi_compile_boundaries import (
    ATTEND_BOUNDARY_OP,
    MAGI2_SPLITTING_OPS,
    MOE_BOUNDARY_OP,
    LightweightModalityDispatcher,
    bind_block_exec_context,
    install_layer_boundary_ops,
)

if TYPE_CHECKING:
    from .common_layers import ModalityDispatcher
    from .modeling_magi2 import Magi2PreviewTransformer, Magi2TransformerBlock, Magi2TransformerLayer

logger = logging.getLogger(__name__)

CompilerBackendName = Literal["torch", "magi", "none"]
CudaGraphModeName = Literal["NONE", "PIECEWISE", "FULL"]
OffloadPolicyName = Literal["BASE", "COST_EFFECTIVE", "HEURISTIC"]
InductorBackendName = Literal["inductor", "eager"]

_VALID_BACKENDS: frozenset[str] = frozenset({"torch", "magi", "none"})
_VALID_CUDAGRAPH_MODES: frozenset[str] = frozenset({"NONE", "PIECEWISE", "FULL"})
_VALID_OFFLOAD_POLICIES: frozenset[str] = frozenset({"BASE", "COST_EFFECTIVE", "HEURISTIC"})
_VALID_INDUCTOR_BACKENDS: frozenset[str] = frozenset({"inductor", "eager"})


@dataclass(frozen=True)
class Magi2CompilerSettings:
    """Resolved compiler and offload configuration for MAGI-2 Preview."""

    backend: CompilerBackendName = "torch"
    cudagraph_mode: CudaGraphModeName = "NONE"
    aot: bool = False
    cpu_offload: bool = False
    resident_ratio: float = 0.3
    offload_policy: OffloadPolicyName = "COST_EFFECTIVE"
    keep_on_device_mib: int = 0
    cache_root_dir: str | None = None
    inductor_backend: InductorBackendName | None = None


def _lookup_config_value(od_config: Any | None, key: str, env_key: str) -> tuple[Any, bool]:
    if od_config is not None:
        for attr in ("custom_pipeline_args", "additional_config"):
            mapping = getattr(od_config, attr, None) or {}
            if isinstance(mapping, Mapping) and key in mapping and mapping[key] is not None:
                return mapping[key], True
    if env_key in os.environ and os.environ[env_key] != "":
        return os.environ[env_key], True
    return None, False


def _parse_bool(value: Any, *, default: bool, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {value!r}")


def _parse_choice(value: Any, *, default: str, valid: frozenset[str], upper: bool, name: str) -> str:
    resolved = default if value is None else (str(value).strip().upper() if upper else str(value).strip().lower())
    if resolved not in valid:
        raise ValueError(f"Unsupported {name}={value!r}; choose from {sorted(valid)}.")
    return resolved


def resolve_magi2_compiler_settings(od_config: Any | None = None) -> Magi2CompilerSettings:
    """Resolve MAGI-2 compiler backend and MagiCompiler knobs from config or environment."""

    raw_backend, backend_explicit = _lookup_config_value(od_config, "magi2_compiler_backend", "MAGI2_COMPILER_BACKEND")
    backend_str = _parse_choice(
        raw_backend, default="torch", valid=_VALID_BACKENDS, upper=False, name="MAGI2_COMPILER_BACKEND"
    )
    raw_cg, _ = _lookup_config_value(od_config, "magi2_magi_cudagraph", "MAGI2_MAGI_CUDAGRAPH")
    if raw_cg is None:
        raw_cg = os.environ.get("MAGI2_MAGI_CUDAGRAPH_MODE")
    cudagraph_str = _parse_choice(
        raw_cg, default="NONE", valid=_VALID_CUDAGRAPH_MODES, upper=True, name="MAGI2_MAGI_CUDAGRAPH"
    )
    raw_aot, _ = _lookup_config_value(od_config, "magi2_magi_aot", "MAGI2_MAGI_AOT")
    aot = _parse_bool(raw_aot, default=False, name="MAGI2_MAGI_AOT")
    raw_offload, _ = _lookup_config_value(od_config, "magi2_magi_cpu_offload", "MAGI2_MAGI_CPU_OFFLOAD")
    cpu_offload = _parse_bool(raw_offload, default=False, name="MAGI2_MAGI_CPU_OFFLOAD")

    raw_ratio, _ = _lookup_config_value(od_config, "magi2_magi_resident_ratio", "MAGI2_MAGI_RESIDENT_RATIO")
    try:
        resident_ratio = 0.3 if raw_ratio is None else float(raw_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MAGI2_MAGI_RESIDENT_RATIO must be a float in [0.0, 1.0], got {raw_ratio!r}") from exc
    if not math.isfinite(resident_ratio) or not (0.0 <= resident_ratio <= 1.0):
        raise ValueError(f"MAGI2_MAGI_RESIDENT_RATIO must be in [0.0, 1.0], got {resident_ratio!r}")

    raw_policy, _ = _lookup_config_value(od_config, "magi2_magi_offload_policy", "MAGI2_MAGI_OFFLOAD_POLICY")
    policy_str = _parse_choice(
        raw_policy,
        default="COST_EFFECTIVE",
        valid=_VALID_OFFLOAD_POLICIES,
        upper=True,
        name="MAGI2_MAGI_OFFLOAD_POLICY",
    )

    raw_keep_mib, _ = _lookup_config_value(od_config, "magi2_magi_keep_on_device_mib", "MAGI2_MAGI_KEEP_ON_DEVICE_MIB")
    try:
        keep_on_device_mib = 0 if raw_keep_mib is None else int(raw_keep_mib)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MAGI2_MAGI_KEEP_ON_DEVICE_MIB must be a non-negative integer, got {raw_keep_mib!r}") from exc
    if keep_on_device_mib < 0:
        raise ValueError(f"MAGI2_MAGI_KEEP_ON_DEVICE_MIB must be non-negative, got {keep_on_device_mib!r}")

    raw_cache_dir, _ = _lookup_config_value(od_config, "magi2_magi_cache_dir", "MAGI_COMPILE_CACHE_ROOT_DIR")
    cache_root_dir = None if raw_cache_dir is None else str(raw_cache_dir)

    raw_ind_backend, _ = _lookup_config_value(od_config, "magi2_magi_inductor_backend", "MAGI_COMPILE_BACKEND")
    inductor_backend: InductorBackendName | None = None
    if raw_ind_backend is not None:
        inductor_backend = _parse_choice(  # type: ignore[assignment]
            raw_ind_backend,
            default="inductor",
            valid=_VALID_INDUCTOR_BACKENDS,
            upper=False,
            name="MAGI_COMPILE_BACKEND",
        )

    if cpu_offload:
        if not backend_explicit:
            backend_str = "magi"
        elif backend_str != "magi":
            raise ValueError(f"MAGI2_MAGI_CPU_OFFLOAD=1 requires MAGI2_COMPILER_BACKEND='magi', got {backend_str!r}.")
        if od_config is not None and bool(getattr(od_config, "enforce_eager", False)):
            raise ValueError("MAGI2_MAGI_CPU_OFFLOAD=1 cannot be combined with enforce_eager=True.")

    return Magi2CompilerSettings(
        backend=backend_str,  # type: ignore[arg-type]
        cudagraph_mode=cudagraph_str,  # type: ignore[arg-type]
        aot=aot,
        cpu_offload=cpu_offload,
        resident_ratio=resident_ratio,
        offload_policy=policy_str,  # type: ignore[arg-type]
        keep_on_device_mib=keep_on_device_mib,
        cache_root_dir=cache_root_dir,
        inductor_backend=inductor_backend,
    )


def is_magi2_cpu_offload_enabled(od_config: Any | None = None) -> bool:
    """Return whether MagiCompiler CPU weight offload is enabled."""

    return resolve_magi2_compiler_settings(od_config).cpu_offload


def _ensure_optional_graphviz_stub() -> None:
    if "graphviz" in sys.modules or importlib.util.find_spec("graphviz") is not None:
        return
    if _parse_bool(os.environ.get("MAGI_ENABLE_FX_GRAPH_VIZ"), default=False, name="MAGI_ENABLE_FX_GRAPH_VIZ"):
        return
    stub = types.ModuleType("graphviz")

    class _MissingDigraph:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise ModuleNotFoundError("Install 'graphviz' to enable MAGI_ENABLE_FX_GRAPH_VIZ graph rendering.")

    stub.Digraph = _MissingDigraph  # type: ignore[attr-defined]
    sys.modules["graphviz"] = stub


def _import_magi_compiler() -> tuple[Any, Any, Any, Any, Any, Any]:
    _ensure_optional_graphviz_stub()
    try:
        from magi_compiler import magi_compile
        from magi_compiler.config import CompileConfig, CompileMode, CudaGraphMode, OffloadConfig, OffloadPolicy
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "MagiCompiler is required when MAGI2_COMPILER_BACKEND='magi' or MAGI2_MAGI_CPU_OFFLOAD=1, "
            "but package 'magi_compiler' could not be imported."
        ) from exc
    return magi_compile, CompileConfig, CompileMode, CudaGraphMode, OffloadConfig, OffloadPolicy


def _make_model_tag(base_tag: str) -> Callable[[object], str]:
    """Return a deterministic tag for production and a unique suffix when multiple models coexist."""

    def _resolve(compile_obj: object) -> str:
        from magi_compiler._api import _TAG_OWNERS

        owner = _TAG_OWNERS.get(base_tag)
        if owner is None or owner is compile_obj:
            return base_tag
        suffix = 1
        while True:
            candidate = f"{base_tag}_{suffix}"
            cand_owner = _TAG_OWNERS.get(candidate)
            if cand_owner is None or cand_owner is compile_obj:
                return candidate
            suffix += 1

    return _resolve


def _make_config_patch(
    settings: Magi2CompilerSettings,
    *,
    enable_cpu_offload: bool,
    with_splitting_ops: bool,
    allow_cudagraph: bool = True,
) -> Callable[[Any], Any]:
    _, _, CompileMode, CudaGraphMode, OffloadConfig, OffloadPolicy = _import_magi_compiler()

    def _patch(conf: Any) -> Any:
        conf.compile_mode = CompileMode.MAGI_COMPILE
        if settings.inductor_backend is not None:
            conf.backend = settings.inductor_backend
        conf.aot = settings.aot
        if not allow_cudagraph:
            conf.cudagraph_mode = CudaGraphMode.NONE
        elif enable_cpu_offload and settings.cudagraph_mode != "NONE":
            logger.warning(
                "Disabling cudagraph_mode=%s on CPU-offloaded MAGI-2 block; OffloadExecutor streams weights per step.",
                settings.cudagraph_mode,
            )
            conf.cudagraph_mode = CudaGraphMode.NONE
        else:
            conf.cudagraph_mode = CudaGraphMode[settings.cudagraph_mode]
        if settings.cache_root_dir is not None:
            conf.cache_root_dir = settings.cache_root_dir
        if with_splitting_ops:
            splitting = list(conf.splitting_ops or [])
            for op_name in MAGI2_SPLITTING_OPS:
                if op_name not in splitting:
                    splitting.append(op_name)
            conf.splitting_ops = splitting
        if enable_cpu_offload:
            conf.offload_config = OffloadConfig(
                model_cpu_offload=True,
                gpu_resident_weight_ratio=settings.resident_ratio,
                offload_policy=OffloadPolicy[settings.offload_policy],
                offload_keep_on_device_mib=settings.keep_on_device_mib,
            )
        else:
            conf.offload_config = conf.offload_config.model_copy(update={"model_cpu_offload": False})
        return conf

    return _patch


def _configure_emulate_precision_casts(options: Mapping[str, Any] | None) -> None:
    import torch._inductor.config as inductor_config

    if options and options.get("emulate_precision_casts"):
        inductor_config.emulate_precision_casts = True
    if hasattr(torch, "musa") and torch.musa.is_available() and "MAGI_MUSA_POINTWISE_AUTOTUNE" not in os.environ:
        os.environ["MAGI_MUSA_POINTWISE_AUTOTUNE"] = "1"
        inductor_config.triton.autotune_pointwise = True
        try:
            from magi_compiler.platforms import get_current_platform

            plat = get_current_platform()
            if plat.is_musa():
                plat.runtime_pointwise_autotune = True
        except Exception:
            pass


class _RegionModule(nn.Module):
    """Thin ``nn.Module`` carrier so MagiCompiler marks owner parameters static."""

    def __init__(self, owner: nn.Module, orig_fn: Callable[..., Any]) -> None:
        super().__init__()
        self.owner = owner
        self._forward_impl = orig_fn


def _make_region_module(owner: nn.Module, orig_fn: Callable[..., Any], forward_impl: Callable[..., Any]) -> nn.Module:
    class _BoundRegion(_RegionModule):
        pass

    _BoundRegion.forward = forward_impl  # type: ignore[method-assign]
    return _BoundRegion(owner, orig_fn)


def _select_dynamic_dims(named_tensors: Mapping[str, torch.Tensor]) -> dict[str, int] | None:
    dims = {name: 0 for name, tensor in named_tensors.items() if tensor.ndim >= 1 and tensor.shape[0] >= 2}
    return dims if dims else None


def _dispatcher_tensor_map(dispatcher: ModalityDispatcher) -> dict[str, torch.Tensor]:
    mapping = {
        "modality_dispatcher.modality_mapping": dispatcher.modality_mapping,
        "modality_dispatcher.permute_mapping": dispatcher.permute_mapping,
        "modality_dispatcher.inv_permute_mapping": dispatcher.inv_permute_mapping,
        "modality_dispatcher.permuted_modality_mapping": dispatcher.permuted_modality_mapping,
    }
    for attr in ("mhc_starts", "mhc_ends", "mhc_mods"):
        val = getattr(dispatcher, attr, None)
        if isinstance(val, torch.Tensor):
            mapping[f"modality_dispatcher.{attr}"] = val
    return mapping


@contextmanager
def _scoped_magi_topology_key(suffix: str | None):
    if not suffix:
        yield
        return
    prev = os.environ.get("MAGI_COMPILE_TOPOLOGY_KEY")
    combined = f"{prev}__{suffix}" if prev else suffix
    os.environ["MAGI_COMPILE_TOPOLOGY_KEY"] = combined
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MAGI_COMPILE_TOPOLOGY_KEY", None)
        else:
            os.environ["MAGI_COMPILE_TOPOLOGY_KEY"] = prev


def _shape_topology_suffix(tensors: Mapping[str, torch.Tensor]) -> str:
    import hashlib

    raw = "_".join(f"{k}:{tuple(t.shape)}" for k, t in sorted(tensors.items()))
    return "st_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _wrap_lazy_region(
    region: nn.Module,
    *,
    tag_name: str,
    config_patch: Callable[[Any], Any],
    fallback_fn: Callable[..., Any],
    extract_dyn_tensors: Callable[..., Mapping[str, torch.Tensor]],
    flatten_args: Callable[..., tuple[Any, ...]] | None = None,
    repack_output: Callable[[Any], Any] | None = None,
    dynamic: bool = True,
) -> Callable[..., Any]:
    magi_compile, *_ = _import_magi_compiler()
    tag_fn = _make_model_tag(tag_name)
    holder: list[Any] = []
    warm_ready = False
    cached_topo_suffix: str | None = None

    def _invoker(*args: Any) -> Any:
        nonlocal warm_ready, cached_topo_suffix
        if warm_ready:
            call_args = flatten_args(*args) if flatten_args is not None else args
            with _scoped_magi_topology_key(cached_topo_suffix):
                result = holder[0](*call_args)
            return repack_output(result) if repack_output is not None else result
        dyn_tensors = extract_dyn_tensors(*args)
        if any(t.ndim >= 1 and t.shape[0] == 0 for t in dyn_tensors.values()):
            return fallback_fn(*args)
        if not holder:
            if dynamic:
                dyn_dims = _select_dynamic_dims(dyn_tensors)
                if dyn_dims is None:
                    return fallback_fn(*args)
            else:
                dyn_dims = {}
            holder.append(magi_compile(region, model_tag=tag_fn, dynamic_arg_dims=dyn_dims, config_patch=config_patch))
        call_args = flatten_args(*args) if flatten_args is not None else args
        topo_suffix = None if dynamic else _shape_topology_suffix(dyn_tensors)
        with _scoped_magi_topology_key(topo_suffix):
            result = holder[0](*call_args)
        if not dynamic:
            cached_topo_suffix = topo_suffix
            warm_ready = True
        return repack_output(result) if repack_output is not None else result

    return _invoker


def _wrap_pre_adapter_region(pre_adapter: nn.Module, settings: Magi2CompilerSettings, *, dynamic: bool = True) -> None:
    orig = pre_adapter.forward
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False, allow_cudagraph=False)

    def _fwd(self: _RegionModule, packed: torch.Tensor, v_idx: torch.Tensor, a_idx: torch.Tensor, t_idx: torch.Tensor):
        return self._forward_impl(packed, v_idx, a_idx, t_idx)

    pre_adapter.forward = _wrap_lazy_region(  # type: ignore[method-assign]
        _make_region_module(pre_adapter, orig, _fwd),
        tag_name="magi2_pre_adapter",
        config_patch=patch,
        fallback_fn=orig,
        extract_dyn_tensors=lambda p, v, a, t: {"packed": p, "v_idx": v, "a_idx": a, "t_idx": t},
        dynamic=dynamic,
    )


def _wrap_post_adapter_region(
    post_adapter: nn.Module, settings: Magi2CompilerSettings, *, dynamic: bool = True
) -> None:
    orig = post_adapter.forward
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False, allow_cudagraph=False)

    def _fwd(self: _RegionModule, hidden_states: torch.Tensor, v_idx: torch.Tensor, a_idx: torch.Tensor):
        return self._forward_impl(hidden_states, v_idx, a_idx)

    post_adapter.forward = _wrap_lazy_region(  # type: ignore[method-assign]
        _make_region_module(post_adapter, orig, _fwd),
        tag_name="magi2_post_adapter",
        config_patch=patch,
        fallback_fn=orig,
        extract_dyn_tensors=lambda h, v, a: {"hidden_states": h, "v_idx": v, "a_idx": a},
        dynamic=dynamic,
    )


def _unpack_attn_in(
    self: _RegionModule, hidden_states: torch.Tensor, rope: torch.Tensor, modality_dispatcher: ModalityDispatcher
):
    s, (pre, post, res), q, k, v, g = self._forward_impl(hidden_states, rope, modality_dispatcher)
    return s, pre, post, res, q, k, v, g


def _unpack_dense_out(
    self: _RegionModule,
    streams: torch.Tensor,
    attention: torch.Tensor,
    gates: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    return self._forward_impl(streams, attention, gates, (pre_l, post_l, res_l), modality_dispatcher)


def _unpack_moe_in(
    self: _RegionModule,
    streams: torch.Tensor,
    attention: torch.Tensor,
    gates: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    s_out, (m_pre, m_post, m_res), routed, shared_fc1, mod_fc1 = self._forward_impl(
        streams, attention, gates, (pre_l, post_l, res_l), modality_dispatcher
    )
    return s_out, m_pre, m_post, m_res, routed, shared_fc1, mod_fc1


def _unpack_moe_out(
    self: _RegionModule,
    streams: torch.Tensor,
    pre_l: torch.Tensor,
    post_l: torch.Tensor,
    res_l: torch.Tensor,
    routed: torch.Tensor,
    shared_out: torch.Tensor,
    modality_dispatcher: ModalityDispatcher,
):
    return self._forward_impl(streams, (pre_l, post_l, res_l), routed, shared_out, modality_dispatcher)


def _dyn_post_attn(
    s: torch.Tensor, a: torch.Tensor, g: torch.Tensor, al: tuple[torch.Tensor, ...], d: ModalityDispatcher
) -> dict[str, torch.Tensor]:
    return {
        "streams": s,
        "attention": a,
        "gates": g,
        "pre_l": al[0],
        "post_l": al[1],
        "res_l": al[2],
        **_dispatcher_tensor_map(d),
    }


RegionSpec = tuple[
    Callable[..., Any],
    Callable[..., Mapping[str, torch.Tensor]],
    Callable[..., tuple[Any, ...]] | None,
    Callable[[Any], Any] | None,
]

_LAYER_REGION_SPECS: dict[str, RegionSpec] = {
    "_attention_input": (
        _unpack_attn_in,
        lambda h, r, d: {"hidden_states": h, "rope": r, **_dispatcher_tensor_map(d)},
        None,
        lambda out: (out[0], (out[1], out[2], out[3]), out[4], out[5], out[6], out[7]),
    ),
    "_dense_output": (
        _unpack_dense_out,
        _dyn_post_attn,
        lambda s, a, g, al, d: (s, a, g, al[0], al[1], al[2], d),
        None,
    ),
    "_moe_input": (
        _unpack_moe_in,
        _dyn_post_attn,
        lambda s, a, g, al, d: (s, a, g, al[0], al[1], al[2], d),
        lambda out: (out[0], (out[1], out[2], out[3]), out[4], out[5], out[6]),
    ),
    "_moe_output": (
        _unpack_moe_out,
        lambda s, ml, r, sh, d: {
            "streams": s,
            "pre_l": ml[0],
            "post_l": ml[1],
            "res_l": ml[2],
            "routed": r,
            "shared_out": sh,
            **_dispatcher_tensor_map(d),
        },
        lambda s, ml, r, sh, d: (s, ml[0], ml[1], ml[2], r, sh, d),
        None,
    ),
}


def _compile_layer_regions(
    layer: Magi2TransformerLayer, layer_index: int, settings: Magi2CompilerSettings, *, dynamic: bool = True
) -> None:
    patch = _make_config_patch(settings, enable_cpu_offload=False, with_splitting_ops=False)
    for method_name in layer.region_methods:
        orig = getattr(layer, method_name)
        fwd_fn, extract_fn, flatten_fn, repack_fn = _LAYER_REGION_SPECS[method_name]
        wrapped = _wrap_lazy_region(
            _make_region_module(layer, orig, fwd_fn),
            tag_name=f"magi2_layer_{layer_index}_{method_name.lstrip('_')}",
            config_patch=patch,
            fallback_fn=orig,
            extract_dyn_tensors=extract_fn,
            flatten_args=flatten_fn,
            repack_output=repack_fn,
            dynamic=dynamic,
        )
        setattr(layer, method_name, wrapped)


def _probe_is_host_to_accelerator_move(fn: Callable[[torch.Tensor], Any]) -> bool:
    try:
        probe = torch.empty(0, dtype=torch.float32, device="cpu")
        moved = fn(probe)
    except Exception:
        return False
    return isinstance(moved, torch.Tensor) and moved.dtype == probe.dtype and moved.device.type != "cpu"


def install_magi2_preload_cpu_guard(transformer: Magi2PreviewTransformer) -> None:
    """Keep ``transformer.block`` on CPU during pre-load ``.to(device)`` calls."""

    block = transformer.block
    if getattr(block, "_magi2_preload_guard_installed", False):
        return
    orig_class_apply = type(block)._apply

    def _guarded_apply(self: nn.Module, fn: Callable[[torch.Tensor], Any], recurse: bool = True):
        if _probe_is_host_to_accelerator_move(fn):
            return self
        return orig_class_apply(self, fn, recurse=recurse)

    block._apply = _guarded_apply.__get__(block, type(block))  # type: ignore[method-assign]
    block._magi2_preload_guard_installed = True  # type: ignore[attr-defined]


def _remove_preload_cpu_guard(block: nn.Module) -> None:
    if getattr(block, "_magi2_preload_guard_installed", False):
        block.__dict__.pop("_apply", None)
        block.__dict__.pop("_magi2_preload_guard_installed", None)


def _count_prefix_resident_layers(layers: nn.ModuleList, keep_on_device_mib: int) -> int:
    if keep_on_device_mib <= 0:
        return 0
    budget_bytes = keep_on_device_mib * 1024 * 1024
    count = 0
    for layer in layers:
        seen: set[int] = set()
        nbytes = 0
        for tensor in itertools.chain(layer.parameters(), layer.buffers()):
            if tensor is not None and id(tensor) not in seen:
                seen.add(id(tensor))
                nbytes += tensor.numel() * tensor.element_size()
        if nbytes > budget_bytes:
            break
        budget_bytes -= nbytes
        count += 1
    return count


def _patch_apply_recurse_kwarg(cls: type[nn.Module]) -> None:
    magi_apply = cls._apply

    def _compat_apply(self: nn.Module, fn: Callable[[torch.Tensor], Any], recurse: bool = True):
        del recurse
        return magi_apply(self, fn)  # type: ignore[call-arg]

    cls._apply = _compat_apply  # type: ignore[method-assign]


def _disable_triton_sinkhorn_if_cpu_only(layers: list[nn.Module] | nn.ModuleList) -> None:
    first_param = next((p for layer in layers for p in layer.parameters()), None)
    if first_param is None or first_param.device.type != "cpu":
        return
    for layer in layers:
        handler = getattr(layer, "mhc_handler", None)
        if handler is not None and getattr(handler, "fused_sinkhorn", False):
            handler.fused_sinkhorn = False


def _build_offloaded_layer_slice(
    layers: list[nn.Module],
    settings: Magi2CompilerSettings,
    *,
    permute_io: bool,
    enable_cpu_offload: bool = True,
    dynamic: bool = True,
) -> nn.Module:
    if not enable_cpu_offload:
        _disable_triton_sinkhorn_if_cpu_only(layers)
    magi_compile, *_ = _import_magi_compiler()
    use_static_topology = not dynamic and not enable_cpu_offload
    dyn_dims = (
        {}
        if use_static_topology
        else {
            "hidden_states": 0,
            "rope": 0,
            "permute_mapping": 0,
            "inv_permute_mapping": 0,
            "permuted_modality_mapping": 0,
            "mhc_starts": 0,
            "mhc_ends": 0,
            "mhc_mods": 0,
        }
    )
    config_patch = _make_config_patch(settings, enable_cpu_offload=enable_cpu_offload, with_splitting_ops=True)
    tag_fn = _make_model_tag("magi2_offload_block" if permute_io else "magi2_offload_layer_slice")

    @magi_compile(
        model_tag=tag_fn, dynamic_arg_dims=dyn_dims, config_patch=config_patch, method_name="_compiled_forward"
    )
    class _OffloadedLayerSlice(nn.Module):
        def __init__(self, slice_layers: list[nn.Module]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(slice_layers)

        def _compiled_forward(
            self,
            hidden_states: torch.Tensor,
            rope: torch.Tensor,
            permute_mapping: torch.Tensor,
            inv_permute_mapping: torch.Tensor,
            permuted_modality_mapping: torch.Tensor,
            group_size: torch.Tensor,
            mhc_starts: torch.Tensor,
            mhc_ends: torch.Tensor,
            mhc_mods: torch.Tensor,
            group_size_cpu: list[int],
            num_modalities: int,
        ) -> torch.Tensor:
            light = LightweightModalityDispatcher(
                permute_mapping,
                inv_permute_mapping,
                group_size_cpu,
                num_modalities,
                group_size=group_size,
                permuted_modality_mapping=permuted_modality_mapping,
                mhc_starts=mhc_starts,
                mhc_ends=mhc_ends,
                mhc_mods=mhc_mods,
            )
            if permute_io:
                hidden_states = light.permute(hidden_states)
            for layer in self.layers:
                hidden_states = layer(hidden_states, rope, None, light, None)  # type: ignore[arg-type]
            return light.inverse_permute(hidden_states) if permute_io else hidden_states

        def forward(
            self,
            hidden_states: torch.Tensor,
            rope: torch.Tensor,
            varlen_handler: VarlenHandler,
            modality_dispatcher: ModalityDispatcher,
            cp_split_sizes: list[int] | torch.Tensor,
        ) -> torch.Tensor:
            groups = list(modality_dispatcher.group_size_cpu)
            mhc_starts = getattr(modality_dispatcher, "mhc_starts", None)
            mhc_ends = getattr(modality_dispatcher, "mhc_ends", None)
            mhc_mods = getattr(modality_dispatcher, "mhc_mods", None)
            if mhc_starts is None or mhc_ends is None or mhc_mods is None:
                from .layers.musa.mhc_logits_fused import MHC_BLOCK_T, build_mhc_block_table

                mhc_starts, mhc_ends, mhc_mods = build_mhc_block_table(
                    groups,
                    block_t=MHC_BLOCK_T,
                    device=hidden_states.device,
                )
            topo_suffix = f"s{hidden_states.shape[0]}_g{'_'.join(map(str, groups))}" if use_static_topology else None
            with (
                bind_block_exec_context(varlen_handler, cp_split_sizes, modality_dispatcher),
                _scoped_magi_topology_key(topo_suffix),
            ):
                return self._compiled_forward(
                    hidden_states,
                    rope,
                    modality_dispatcher.permute_mapping,
                    modality_dispatcher.inv_permute_mapping,
                    modality_dispatcher.permuted_modality_mapping,
                    modality_dispatcher.group_size,
                    mhc_starts,
                    mhc_ends,
                    mhc_mods,
                    groups,
                    int(modality_dispatcher.num_modalities),
                )

    if enable_cpu_offload:
        _patch_apply_recurse_kwarg(_OffloadedLayerSlice)
    return _OffloadedLayerSlice(layers)


def _install_offloaded_block_layers(
    block: Magi2TransformerBlock, resident_count: int, settings: Magi2CompilerSettings
) -> None:
    resident_layers = list(block.layers[:resident_count])
    offloaded_layers = list(block.layers[resident_count:])
    permute_inside_slice = resident_count == 0
    for idx, layer in enumerate(resident_layers):
        _compile_layer_regions(layer, idx, settings)
    for layer in offloaded_layers:
        install_layer_boundary_ops(layer)

    offloaded_slice = _build_offloaded_layer_slice(
        offloaded_layers, settings, permute_io=permute_inside_slice, enable_cpu_offload=True
    )
    object.__setattr__(block, "_magi2_offloaded_slice", offloaded_slice)

    def _split_apply(self: Magi2TransformerBlock, fn: Callable[[torch.Tensor], Any], recurse: bool = True):
        if not recurse:
            return self
        for layer in resident_layers:
            layer._apply(fn, recurse=True)
        offloaded_slice._apply(fn)
        if getattr(offloaded_slice, "_magi_offloaded_once", False):
            object.__setattr__(self, "_magi_offloaded_once", True)
        return self

    def _split_forward(
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        if permute_inside_slice:
            return offloaded_slice(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        hidden_states = modality_dispatcher.permute(hidden_states)
        for layer in resident_layers:
            hidden_states = layer(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        hidden_states = offloaded_slice(hidden_states, rope, varlen_handler, modality_dispatcher, cp_split_sizes)
        return modality_dispatcher.inverse_permute(hidden_states)

    block._apply = _split_apply.__get__(block, type(block))  # type: ignore[method-assign]
    block.forward = _split_forward  # type: ignore[method-assign]


def _compile_magi2_cpu_offload(
    transformer: Magi2PreviewTransformer,
    settings: Magi2CompilerSettings,
    *,
    target_device: str | torch.device | None = None,
) -> None:
    block = transformer.block
    _remove_preload_cpu_guard(block)
    if getattr(block, "_magi2_cpu_offload_compiled", False):
        if target_device is not None:
            transformer.to(target_device)
        return

    inferred_device = target_device
    if inferred_device is None:
        first_param = next(transformer.parameters(), None)
        if first_param is not None and first_param.device.type != "cpu":
            inferred_device = first_param.device

    _wrap_pre_adapter_region(transformer.pre_adapter, settings)
    _wrap_post_adapter_region(transformer.post_adapter, settings)

    resident_count = _count_prefix_resident_layers(block.layers, settings.keep_on_device_mib)
    if resident_count >= len(block.layers):
        for idx, layer in enumerate(block.layers):
            _compile_layer_regions(layer, idx, settings)
    else:
        _install_offloaded_block_layers(block, resident_count, settings)

    block._magi2_cpu_offload_compiled = True  # type: ignore[attr-defined]
    if inferred_device is not None:
        transformer.to(inferred_device)


def maybe_compile_magi2_transformer(
    transformer: Magi2PreviewTransformer,
    *,
    settings: Magi2CompilerSettings | None = None,
    od_config: Any | None = None,
    target_device: str | torch.device | None = None,
    **compile_kwargs: Any,
) -> bool:
    """Apply ``none`` or ``magi`` compilation when configured; return ``False`` for ``torch``."""

    resolved = settings or resolve_magi2_compiler_settings(od_config)
    if resolved.backend == "torch" and not resolved.cpu_offload:
        return False
    if resolved.backend == "none":
        logger.info("MAGI-2 compiler backend set to 'none'; running transformer in eager mode.")
        return True

    _configure_emulate_precision_casts(compile_kwargs.get("options"))
    if resolved.cpu_offload:
        logger.info(
            "Compiling MAGI-2 Preview with MagiCompiler CPU offload "
            "(policy=%s, resident_ratio=%.2f, keep_on_device_mib=%d, aot=%s).",
            resolved.offload_policy,
            resolved.resident_ratio,
            resolved.keep_on_device_mib,
            resolved.aot,
        )
        _compile_magi2_cpu_offload(transformer, resolved, target_device=target_device)
        return True

    dynamic = bool(compile_kwargs.get("dynamic", True))
    whole_block_mode = _parse_bool(
        os.environ.get("MAGI2_MAGI_WHOLE_BLOCK"),
        default=(resolved.cudagraph_mode != "NONE"),
        name="MAGI2_MAGI_WHOLE_BLOCK",
    )
    if whole_block_mode:
        logger.info(
            "Compiling MAGI-2 Preview whole-block piecewise graph with MagiCompiler "
            "(cudagraph_mode=%s, aot=%s, dynamic=%s).",
            resolved.cudagraph_mode,
            resolved.aot,
            dynamic,
        )
        _disable_triton_sinkhorn_if_cpu_only(transformer.block.layers)
        _wrap_pre_adapter_region(transformer.pre_adapter, resolved, dynamic=dynamic)
        _wrap_post_adapter_region(transformer.post_adapter, resolved, dynamic=dynamic)
        for module in transformer.block.modules():
            if hasattr(module, "prepare_bf16_weights") and callable(module.prepare_bf16_weights):
                module.prepare_bf16_weights()
        for layer in transformer.block.layers:
            install_layer_boundary_ops(layer, pass_moe_weights=False)
        whole_block = _build_offloaded_layer_slice(
            list(transformer.block.layers), resolved, permute_io=True, enable_cpu_offload=False, dynamic=dynamic
        )
        object.__setattr__(transformer.block, "_magi2_whole_block", whole_block)
        transformer.block.forward = whole_block.forward  # type: ignore[method-assign]
        return True

    logger.info(
        "Compiling MAGI-2 Preview regions with MagiCompiler (cudagraph_mode=%s, aot=%s, dynamic=%s).",
        resolved.cudagraph_mode,
        resolved.aot,
        dynamic,
    )
    _disable_triton_sinkhorn_if_cpu_only(transformer.block.layers)
    _wrap_pre_adapter_region(transformer.pre_adapter, resolved, dynamic=dynamic)
    _wrap_post_adapter_region(transformer.post_adapter, resolved, dynamic=dynamic)
    for layer_index, layer in enumerate(transformer.block.layers):
        _compile_layer_regions(layer, layer_index, resolved, dynamic=dynamic)
    return True


__all__ = [
    "ATTEND_BOUNDARY_OP",
    "MOE_BOUNDARY_OP",
    "Magi2CompilerSettings",
    "install_magi2_preload_cpu_guard",
    "is_magi2_cpu_offload_enabled",
    "maybe_compile_magi2_transformer",
    "resolve_magi2_compiler_settings",
]
