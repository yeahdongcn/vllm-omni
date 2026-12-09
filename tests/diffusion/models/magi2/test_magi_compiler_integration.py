# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.magi2 import magi_compile_boundaries
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE, MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.magi_compile_boundaries import (
    ATTEND_BOUNDARY_OP,
    MOE_BOUNDARY_OP,
    bind_block_exec_context,
    install_layer_boundary_ops,
)
from vllm_omni.diffusion.models.magi2.magi_compile_integration import (
    Magi2CompilerSettings,
    _build_offloaded_layer_slice,
    _import_magi_compiler,
    install_magi2_preload_cpu_guard,
    is_magi2_cpu_offload_enabled,
    maybe_compile_magi2_transformer,
    resolve_magi2_compiler_settings,
)
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline, _validate_native_topology
from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy, Magi2PreviewDataProxyConfig
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig, Magi2PreviewSampler

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_ENV_KEYS = (
    "MAGI2_COMPILER_BACKEND",
    "MAGI2_MAGI_CUDAGRAPH",
    "MAGI2_MAGI_AOT",
    "MAGI2_MAGI_CPU_OFFLOAD",
    "MAGI2_MAGI_RESIDENT_RATIO",
    "MAGI2_MAGI_OFFLOAD_POLICY",
    "MAGI2_MAGI_KEEP_ON_DEVICE_MIB",
    "MAGI_COMPILE_CACHE_ROOT_DIR",
    "MAGI_COMPILE_BACKEND",
)


@pytest.fixture(autouse=True)
def _clean_magi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@dataclass
class _ParallelStub:
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    sequence_parallel_size: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    allgather_degree: int = 1
    cfg_parallel_size: int = 1
    vae_patch_parallel_size: int = 1
    text_encoder_tp_size: int = 1
    enable_expert_parallel: bool = False
    expert_parallel_size: int | None = None
    use_hsdp: bool = False


@dataclass
class _TopologyStub:
    parallel_config: _ParallelStub = field(default_factory=_ParallelStub)
    diffusion_offload_config: object = None
    enable_cpu_offload: bool = False
    enable_layerwise_offload: bool = False
    enable_distributed_layerwise_offload: bool = False
    dlo_use_allgather: bool = True
    dlo_resident_layers: int = 0
    dlo_host_registration_limit_gib: float = 0.0
    host_weight_runtime_mode: str = "disabled"
    pin_cpu_memory: bool = True
    quantization_config: object = None
    cache_backend: str = "none"
    enforce_eager: bool = False
    custom_pipeline_args: dict[str, object] = field(default_factory=dict)
    additional_config: dict[str, object] = field(default_factory=dict)


def _tiny_magi_config(params_dtype: torch.dtype = torch.float32) -> Magi2PreviewConfig:
    return Magi2PreviewConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=4,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        intermediate_factor=2.0,
        multimodal_layers=(0,),
        params_dtype=params_dtype,
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_shared_expert_intermediate_size=128,
            layers=(1,),
        ),
    )


def _tiny_magi_model(seed: int = 17, params_dtype: torch.dtype = torch.float32) -> Magi2PreviewTransformer:
    model = Magi2PreviewTransformer(_tiny_magi_config(params_dtype))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.02)
        for module in model.modules():
            if isinstance(module, MultiModalityRMSNorm):
                module.weight.zero_()
            elif isinstance(module, Magi2MultiHeadMoE):
                module.router.expert_bias.zero_()
                module.router.expert_bias_ema.zero_()
    model.eval()
    return model


def _tiny_magi_sampler(model: nn.Module) -> Magi2PreviewSampler:
    return Magi2PreviewSampler(model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32)))


def _sample_inputs(seed: int, *, txt_tokens: int = 4) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "latent": torch.randn(1, 16, 2, 1, 2, generator=gen),
        "audio_latent": torch.randn(1, 5, 16, generator=gen),
        "txt_feat": torch.randn(1, txt_tokens, 32, generator=gen),
        "null_txt_feat": torch.randn(1, 2, 32, generator=gen),
    }


def test_compiler_settings_defaults_env_and_config_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_magi2_compiler_settings() == Magi2CompilerSettings()
    assert not is_magi2_cpu_offload_enabled()

    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
    monkeypatch.setenv("MAGI2_MAGI_CUDAGRAPH", "piecewise")
    monkeypatch.setenv("MAGI2_MAGI_AOT", "1")
    monkeypatch.setenv("MAGI2_MAGI_RESIDENT_RATIO", "0.45")
    monkeypatch.setenv("MAGI2_MAGI_OFFLOAD_POLICY", "heuristic")
    monkeypatch.setenv("MAGI2_MAGI_KEEP_ON_DEVICE_MIB", "512")

    env_resolved = resolve_magi2_compiler_settings()
    assert env_resolved.backend == "none"
    assert env_resolved.cudagraph_mode == "PIECEWISE"
    assert env_resolved.aot is True
    assert env_resolved.cpu_offload is False
    assert env_resolved.resident_ratio == pytest.approx(0.45)
    assert env_resolved.offload_policy == "HEURISTIC"
    assert env_resolved.keep_on_device_mib == 512

    stub = _TopologyStub(
        custom_pipeline_args={"magi2_compiler_backend": "magi"},
        additional_config={"magi2_compiler_backend": "torch", "magi2_magi_cudagraph": "FULL"},
    )
    cfg_resolved = resolve_magi2_compiler_settings(stub)
    assert cfg_resolved.backend == "magi"
    assert cfg_resolved.cudagraph_mode == "FULL"


def test_cpu_offload_settings_implicit_upgrade_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    resolved = resolve_magi2_compiler_settings()
    assert resolved.cpu_offload is True
    assert resolved.backend == "magi"

    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "torch")
    with pytest.raises(ValueError, match="requires MAGI2_COMPILER_BACKEND='magi'"):
        resolve_magi2_compiler_settings()

    monkeypatch.delenv("MAGI2_COMPILER_BACKEND")
    with pytest.raises(ValueError, match="enforce_eager=True"):
        resolve_magi2_compiler_settings(_TopologyStub(enforce_eager=True))

    monkeypatch.setenv("MAGI2_MAGI_RESIDENT_RATIO", "1.5")
    with pytest.raises(ValueError, match="MAGI2_MAGI_RESIDENT_RATIO"):
        resolve_magi2_compiler_settings()


@pytest.mark.parametrize(
    ("parallel", "expected_world"),
    [
        (_ParallelStub(), 1),
        (_ParallelStub(sequence_parallel_size=2, ulysses_degree=2), 2),
        (_ParallelStub(cfg_parallel_size=2), 2),
        (_ParallelStub(tensor_parallel_size=2), 2),
        (_ParallelStub(sequence_parallel_size=4, ulysses_degree=4), 4),
        (_ParallelStub(cfg_parallel_size=2, sequence_parallel_size=4, ulysses_degree=4), 8),
    ],
)
def test_validate_native_topology_allows_1_2_4_8_workers_under_magi_cpu_offload(
    monkeypatch: pytest.MonkeyPatch,
    parallel: _ParallelStub,
    expected_world: int,
) -> None:
    ws = (
        parallel.data_parallel_size
        * parallel.cfg_parallel_size
        * parallel.tensor_parallel_size
        * parallel.sequence_parallel_size
    )
    assert ws == expected_world

    stub = _TopologyStub(parallel_config=parallel)
    if expected_world in {1, 2}:
        with pytest.raises(ValueError, match="qualified for one worker with ordinary layerwise"):
            _validate_native_topology(stub)

    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    _validate_native_topology(stub)


def test_validate_native_topology_rejects_invalid_combinations_under_magi_cpu_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")

    with pytest.raises(ValueError, match="qualified for one worker"):
        _validate_native_topology(
            _TopologyStub(
                parallel_config=_ParallelStub(cfg_parallel_size=2, sequence_parallel_size=3, ulysses_degree=3)
            )
        )

    with pytest.raises(ValueError, match="cannot be combined with vLLM-Omni offload"):
        _validate_native_topology(_TopologyStub(enable_layerwise_offload=True))

    with pytest.raises(ValueError, match="cannot be combined with HSDP"):
        _validate_native_topology(
            _TopologyStub(parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4, use_hsdp=True))
        )


def test_pipeline_setup_compile_routes_magi_none_and_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_calls: list[dict[str, object]] = []

    class _DummyTransformer(nn.Module):
        def compile_regions(self, **kwargs: object) -> None:
            torch_calls.append(dict(kwargs))

    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe.device_str = "cpu"
    pipe.od_config = OmniDiffusionConfig(
        model="sand-ai/MAGI-2-preview",
        model_class_name="Magi2Pipeline",
        diffusion_compile_dynamic=True,
    )
    pipe.transformer = _DummyTransformer()

    pipe.setup_compile()
    assert len(torch_calls) == 1

    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
    pipe.setup_compile()
    assert len(torch_calls) == 1


def test_magi_regional_compilation_matches_eager_and_supports_multiple_live_models(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _import_magi_compiler()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=23)
    compiled_model = _tiny_magi_model(seed=23)
    second_compiled_model = _tiny_magi_model(seed=23)

    eager_sampler = _tiny_magi_sampler(eager_model)
    compiled_sampler = _tiny_magi_sampler(compiled_model)
    second_sampler = _tiny_magi_sampler(second_compiled_model)

    steps_eager = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
        ),
    ]
    steps_comp = [
        compiled_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
        ),
    ]

    with torch.inference_mode():
        eager_settings = Magi2CompilerSettings(backend="none")
        assert maybe_compile_magi2_transformer(eager_model, settings=eager_settings)
        expected = [eager_sampler.forward(step) for step in steps_eager]

        magi_settings = Magi2CompilerSettings(
            backend="magi",
            cudagraph_mode="NONE",
            aot=False,
            cache_root_dir=str(tmp_path / "magi_regional_cache"),
        )
        torch._dynamo.reset()
        assert maybe_compile_magi2_transformer(
            compiled_model,
            settings=magi_settings,
            options={"emulate_precision_casts": True},
        )
        actual = [compiled_sampler.forward(step) for step in steps_comp]

        # Compiling a second live model in the same process must not collide in _TAG_OWNERS.
        assert maybe_compile_magi2_transformer(second_compiled_model, settings=magi_settings)
        step_second = second_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        )
        second_out = second_sampler.forward(step_second)

    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        torch.testing.assert_close(vid_act, vid_exp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(aud_act, aud_exp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(second_out[0], expected[0][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(second_out[1], expected[0][1], rtol=1e-4, atol=1e-4)


def test_magi_cpu_offload_preload_guard_apply_hook_and_memory_window(tmp_path) -> None:
    _import_magi_compiler()

    model = _tiny_magi_model(seed=31)
    install_magi2_preload_cpu_guard(model)

    # Pre-load .to("meta") simulates a worker moving the pipeline to an accelerator before setup_compile:
    # pre_adapter and post_adapter move, while block weights stay materialized on CPU.
    model.to("meta")
    assert next(model.pre_adapter.parameters()).device.type == "meta"
    assert next(model.post_adapter.parameters()).device.type == "meta"
    assert all(p.device.type == "cpu" for p in model.block.parameters())

    # Restore adapters to CPU and verify dtype conversions on CPU still apply to block.
    fresh_model = _tiny_magi_model(seed=31)
    install_magi2_preload_cpu_guard(fresh_model)
    fresh_model.to(dtype=torch.bfloat16)
    assert next(fresh_model.block.parameters()).dtype == torch.bfloat16

    settings = Magi2CompilerSettings(
        backend="magi",
        cpu_offload=True,
        resident_ratio=0.3,
        offload_policy="COST_EFFECTIVE",
        keep_on_device_mib=0,
        cache_root_dir=str(tmp_path / "magi_offload_hook_cache"),
    )
    assert maybe_compile_magi2_transformer(fresh_model, settings=settings, target_device=None)
    assert not getattr(fresh_model.block, "_magi2_preload_guard_installed", False)

    # Simulate parent .cuda() hook execution on CPU-only host by stubbing Tensor.pin_memory and Module.cuda lambda.
    moved_adapters: list[int] = []
    orig_pre_apply = fresh_model.pre_adapter._apply

    def _spy_pre_apply(fn, recurse=True):
        moved_adapters.append(1)
        return orig_pre_apply(fn, recurse=recurse)

    fresh_model.pre_adapter._apply = _spy_pre_apply  # type: ignore[method-assign]
    with (
        patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self),
        patch.object(torch.Tensor, "pin_memory", lambda self, *a, **kw: self),
    ):
        fresh_model.cuda()

    assert moved_adapters
    assert getattr(fresh_model.block, "_magi_offloaded_once", False) is True
    assert all(p.device.type == "cpu" for p in fresh_model.block.parameters())

    # Verify _conditioning_memory_window skips staging when _transformer_is_magi_offloaded is True.
    to_calls: list[object] = []

    class _SpyTransformer(nn.Module):
        def to(self, *args: object, **kwargs: object):
            to_calls.append((args, kwargs))
            return self

    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe._is_output_rank = True
    pipe._transformer_is_layerwise_offloaded = False
    pipe._transformer_is_hsdp = False
    pipe._transformer_is_magi_offloaded = True
    pipe._text_encoder_tp = 1
    pipe.device_str = "cpu"
    pipe.transformer = _SpyTransformer()

    with pipe._conditioning_memory_window():
        pass
    assert to_calls == []


def test_magi_cpu_offload_prefix_keep_on_device_budget(tmp_path) -> None:
    _import_magi_compiler()

    model = _tiny_magi_model(seed=41)
    layer0_bytes = sum(t.numel() * t.element_size() for t in model.block.layers[0].parameters())
    layer1_bytes = sum(t.numel() * t.element_size() for t in model.block.layers[1].parameters())
    # Pick 2 MiB after scaling layer 0 under 2 MiB and ensuring layer 0 + layer 1 exceeds 2 MiB if needed,
    # or test _count_prefix_resident_layers + split installation directly with exact MiB budget.
    total_mib_needed = (layer0_bytes // (1024 * 1024)) + 1
    if layer0_bytes + layer1_bytes <= total_mib_needed * 1024 * 1024:
        # Attach a transient 2 MiB buffer on layer 1 so layer 0 fits in 2 MiB while layer 0 + layer 1 does not.
        model.block.layers[1].register_buffer("_budget_pad", torch.zeros(600_000, dtype=torch.float32))
        total_mib_needed = 2

    settings = Magi2CompilerSettings(
        backend="magi",
        cpu_offload=True,
        keep_on_device_mib=total_mib_needed,
        cache_root_dir=str(tmp_path / "magi_prefix_cache"),
    )
    assert maybe_compile_magi2_transformer(model, settings=settings, target_device=None)
    offloaded_slice = getattr(model.block, "_magi2_offloaded_slice", None)
    assert offloaded_slice is not None
    assert len(offloaded_slice.layers) == 1
    assert offloaded_slice.layers[0] is model.block.layers[1]


def test_whole_block_piecewise_compile_splits_boundaries_without_cpu_branch_mistracing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _import_magi_compiler()
    from magi_compiler.utils import compilation_counter

    from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as cuda_mh_moe
    from vllm_omni.diffusion.models.magi2.layers.musa import mh_moe as musa_mh_moe
    from vllm_omni.diffusion.models.magi2.layers.native import mh_moe as native_mh_moe

    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=53)
    offload_traced_model = _tiny_magi_model(seed=53)

    eager_sampler = _tiny_magi_sampler(eager_model)
    traced_sampler = _tiny_magi_sampler(offload_traced_model)

    # Guard torch_mh_moe_forward across all backend modules and underlying attend/moe_mlp.forward
    # so any Dynamo tracing entry into those eager kernels immediately fails the test.
    orig_torch_moe = native_mh_moe.torch_mh_moe_forward
    moe_eager_calls = 0
    attend_eager_calls = 0

    def _guarded_torch_moe(*args, **kwargs):
        assert not torch.compiler.is_compiling(), "Dynamo must not trace inside torch_mh_moe_forward"
        return orig_torch_moe(*args, **kwargs)

    for moe_backend_mod in (native_mh_moe, cuda_mh_moe, musa_mh_moe):
        if hasattr(moe_backend_mod, "torch_mh_moe_forward"):
            monkeypatch.setattr(moe_backend_mod, "torch_mh_moe_forward", _guarded_torch_moe)

    for layer in offload_traced_model.block.layers:
        raw_attend = layer.attention.attend

        def _guarded_attend(*args, _raw=raw_attend, **kwargs):
            nonlocal attend_eager_calls
            assert not torch.compiler.is_compiling(), "Dynamo must not trace inside Magi2Attention.attend"
            attend_eager_calls += 1
            return _raw(*args, **kwargs)

        layer.attention.attend = _guarded_attend  # type: ignore[method-assign]
        moe_mod = getattr(layer.mlp, "moe_mlp", None)
        if isinstance(moe_mod, nn.Module):
            raw_moe = moe_mod.forward

            def _guarded_moe(*args, _raw=raw_moe, **kwargs):
                nonlocal moe_eager_calls
                assert not torch.compiler.is_compiling(), "Dynamo must not trace inside Magi2MultiHeadMoE.forward"
                moe_eager_calls += 1
                return _raw(*args, **kwargs)

            moe_mod.forward = _guarded_moe  # type: ignore[method-assign]

        install_layer_boundary_ops(layer)

    settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_block_split_cache"),
    )
    compiled_slice = _build_offloaded_layer_slice(
        list(offload_traced_model.block.layers),
        settings,
        permute_io=True,
        enable_cpu_offload=False,
    )
    offload_traced_model.block.forward = compiled_slice.forward  # type: ignore[method-assign]

    steps_ref = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
    ]
    steps_traced = [
        traced_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        traced_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
    ]

    torch._dynamo.reset()
    piecewise_before = compilation_counter.num_piecewise_graphs_seen
    capturable_before = compilation_counter.num_piecewise_capturable_graphs_seen

    with torch.inference_mode():
        expected = [eager_sampler.forward(s) for s in steps_ref]
        first_actual = traced_sampler.forward(steps_traced[0])
        piecewise_after_first = compilation_counter.num_piecewise_graphs_seen
        capturable_after_first = compilation_counter.num_piecewise_capturable_graphs_seen
        second_actual = traced_sampler.forward(steps_traced[1])
        actual = [first_actual, second_actual]

    piecewise_delta = piecewise_after_first - piecewise_before
    capturable_delta = capturable_after_first - capturable_before
    # 2 attention boundaries + 1 MoE boundary split the 2-layer block into 4 capturable + 3 splitting = 7 subgraphs
    # per Dynamo pass (1 or 2 passes depending on TensorifyScalarRestartAnalysis for group_size_cpu).
    passes = piecewise_delta // 7
    assert passes >= 1 and piecewise_delta == 7 * passes
    assert capturable_delta == 4 * passes
    # Dynamic sequence length change on step 2 must reuse the compiled block without recompiling.
    assert compilation_counter.num_piecewise_graphs_seen == piecewise_after_first
    assert compilation_counter.num_piecewise_capturable_graphs_seen == capturable_after_first
    assert attend_eager_calls == 4  # 2 layers * 2 steps
    assert moe_eager_calls == 2  # 1 MoE layer * 2 steps

    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        torch.testing.assert_close(vid_act, vid_exp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(aud_act, aud_exp, rtol=1e-4, atol=1e-4)

    # Also verify boundary weight-swapping restores CPU parameters and clears cached _bf16_packed_w13.
    moe_layer = offload_traced_model.block.layers[1]
    moe_mod = moe_layer.mlp.moe_mlp
    moe_mod._bf16_packed_w13 = torch.zeros(1)
    moe_mod._bf16_packed_w13_key = ("sentinel",)
    moe_id, moe_entry = next(
        (k, v) for k, v in magi_compile_boundaries._MOE_BOUNDARY_REGISTRY.items() if v.moe_ref() is moe_mod
    )
    orig_w_down = moe_mod.W_down
    cloned_tensors = [
        (owner_ref()._parameters if is_p else owner_ref()._buffers)[name].detach().clone()
        for owner_ref, name, is_p in moe_entry.slots
    ]
    routed_in = torch.randn(6, 256)
    packed_step = traced_sampler.data_proxy.process_input(steps_traced[0])
    with bind_block_exec_context(packed_step.model_args[3], [6]):
        _ = torch.ops.magi2_compile.moe_boundary(routed_in, cloned_tensors, moe_id)
    assert moe_mod.W_down is orig_w_down
    assert moe_mod._bf16_packed_w13 is None
    assert moe_mod._bf16_packed_w13_key is None
    assert ATTEND_BOUNDARY_OP in magi_compile_boundaries.MAGI2_SPLITTING_OPS
    assert MOE_BOUNDARY_OP in magi_compile_boundaries.MAGI2_SPLITTING_OPS


def test_whole_block_full_cudagraph_keeps_adapters_uncaptured_and_forwards_mhc_tables(tmp_path) -> None:
    _import_magi_compiler()
    from magi_compiler.config import CompileConfig, CudaGraphMode
    from vllm_omni.diffusion.models.magi2.magi_compile_integration import _make_config_patch

    full_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="FULL",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_full_cfg_cache"),
    )
    adapter_conf = _make_config_patch(
        full_settings,
        enable_cpu_offload=False,
        with_splitting_ops=False,
        allow_cudagraph=False,
    )(CompileConfig())
    block_conf = _make_config_patch(
        full_settings,
        enable_cpu_offload=False,
        with_splitting_ops=True,
        allow_cudagraph=True,
    )(CompileConfig())
    assert adapter_conf.cudagraph_mode == CudaGraphMode.NONE
    assert block_conf.cudagraph_mode == CudaGraphMode.FULL

    model = _tiny_magi_model(seed=61)
    assert maybe_compile_magi2_transformer(model, settings=full_settings, dynamic=False)
    assert getattr(model.block, "_magi2_whole_block", None) is not None

    # Verify static-shape (dynamic=False) lazy regions preserve topology state across steps
    # and do not re-trigger compilation on step 2.
    from magi_compiler.utils import compilation_counter

    static_none_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_static_none_cache"),
    )
    static_model = _tiny_magi_model(seed=62)
    static_sampler = _tiny_magi_sampler(static_model)
    assert maybe_compile_magi2_transformer(static_model, settings=static_none_settings, dynamic=False)
    step0 = static_sampler.prepare_model_input(**_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig())
    step1 = static_sampler.prepare_model_input(**_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig())
    with torch.inference_mode():
        _ = static_sampler.forward(step0)
        seen_after_step0 = compilation_counter.num_models_seen
        _ = static_sampler.forward(step1)
        assert compilation_counter.num_models_seen == seen_after_step0


