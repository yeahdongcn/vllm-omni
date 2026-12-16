# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.magi2.test_pipeline_magi2 import _checkpoint_tree, _topology_config
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear, ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import (
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2PreviewConfig,
)
from vllm_omni.diffusion.models.magi2.fp8_block128 import (
    FP8_BLOCK_SIZE,
    FP8_E4M3_MAX,
    Magi2Fp8Block128Config,
    dequantize_fp8_block128,
    fp8_deepgemm_moe_forward,
    fp8_triton_moe_forward,
    quantize_activation_per_token_group128_torch,
    resolve_magi2_fp8_config,
    torch_fp8_mh_moe_forward,
)
from vllm_omni.diffusion.models.magi2.layers import MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.layers.cuda.fused_moe_kernels import (
    global_sort_routes,
)
from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import (
    Magi2MultiHeadMoE as CudaMagi2MultiHeadMoE,
)
from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import (
    _align_bf16_routes,
)
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoEConfig,
    swiglu7_pair,
)
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer, Modality
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _validate_native_topology

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _quantize_weight_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D or 3D weight tensor using the exact block-128 true-division rule."""
    *prefix, r, c = weight.shape
    blk = weight.to(torch.float32).reshape(
        *prefix, r // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE, c // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE
    )
    amax = blk.abs().amax(dim=(-3, -1))
    scale_inv = (amax / FP8_E4M3_MAX).clamp(min=1e-12).contiguous()
    w_fp8 = (
        (blk / scale_inv.unsqueeze(-1).unsqueeze(-3))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape_as(weight)
        .contiguous()
    )
    return w_fp8, scale_inv


def _accelerator_device() -> torch.device | None:
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return None


def _rel_l1(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    diff = (candidate.float() - reference.float()).abs().sum().item()
    denom = reference.float().abs().sum().clamp(min=1e-8).item()
    return float(diff / denom)


def _fp8_tiny_preview_config(fp8_config: Magi2Fp8Block128Config) -> Magi2PreviewConfig:
    # Use 128-aligned dims so both GroupedLinear and MultiHeadMoE exercise true block-128 FP8.
    return Magi2PreviewConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=128,
        num_query_groups=1,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=16,
        intermediate_factor=1.5,
        multimodal_layers=(0, 1),
        params_dtype=torch.bfloat16,
        mhc=Magi2MHCConfig(num_streams=2),
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_shared_expert_intermediate_size=128,
            layers=(1,),
        ),
        fp8_config=fp8_config,
    )


@pytest.mark.cpu
def test_resolve_fp8_config_and_topology(tmp_path, monkeypatch):
    _checkpoint_tree(tmp_path)
    bf16_cfg = resolve_magi2_fp8_config(tmp_path)
    assert not bf16_cfg.enabled

    # Requesting --quantization fp8 on an unquantized BF16 checkpoint fails closed.
    od_req_fp8 = SimpleNamespace(quantization_config=SimpleNamespace(get_name=lambda: "fp8"))
    with pytest.raises(ValueError, match="pre-quantized FP8 block-128"):
        resolve_magi2_fp8_config(tmp_path, od_req_fp8)

    # Write valid preview/quantization_config.json.
    qcfg_path = tmp_path / "preview" / "quantization_config.json"
    qcfg_path.write_text(
        json.dumps(
            {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "quantized_moe": True,
                "quantized_grouped_linear": True,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("MAGI2_FP8_GROUPED_LINEAR", raising=False)
    opt1_cfg = resolve_magi2_fp8_config(tmp_path)
    assert opt1_cfg.enabled
    assert opt1_cfg.quantize_moe
    assert opt1_cfg.checkpoint_has_fp8_grouped_linear
    assert opt1_cfg.runtime_fp8_grouped_linear

    monkeypatch.setenv("MAGI2_FP8_GROUPED_LINEAR", "0")
    opt2_cfg = resolve_magi2_fp8_config(tmp_path)
    assert opt2_cfg.enabled
    assert opt2_cfg.checkpoint_has_fp8_grouped_linear
    assert not opt2_cfg.runtime_fp8_grouped_linear

    # 2-worker resident layout is rejected for BF16 but accepted for FP8 block-128.
    two_gpu_topo = _topology_config(
        sequence_parallel_size=2,
        ulysses_degree=2,
        additional_config={},
    )
    with pytest.raises(ValueError, match="world_size=2"):
        _validate_native_topology(two_gpu_topo, fp8_config=bf16_cfg)
    _validate_native_topology(two_gpu_topo, fp8_config=opt1_cfg)


@pytest.mark.cpu
def test_dequantize_and_dynamic_act_quant_roundtrip():
    torch.manual_seed(0)
    w2d = torch.randn(256, 384, dtype=torch.bfloat16) * 2.5
    w2d_q, w2d_s = _quantize_weight_block128(w2d)
    w2d_deq = dequantize_fp8_block128(w2d_q, w2d_s, out_dtype=torch.bfloat16)
    assert _rel_l1(w2d_deq, w2d) < 0.03

    w3d = torch.randn(3, 128, 256, dtype=torch.bfloat16) * 1.7
    w3d_q, w3d_s = _quantize_weight_block128(w3d)
    w3d_deq = dequantize_fp8_block128(w3d_q, w3d_s, out_dtype=torch.bfloat16)
    assert _rel_l1(w3d_deq, w3d) < 0.03

    act = torch.randn(17, 256, dtype=torch.bfloat16) * 3.0
    aq, a_scale = quantize_activation_per_token_group128_torch(act)
    assert aq.dtype == torch.float8_e4m3fn
    assert a_scale.dtype == torch.float32
    assert a_scale.shape == (17, 2)
    act_deq = (aq.float().view(17, 2, 128) * a_scale.unsqueeze(-1)).reshape(17, 256)
    assert _rel_l1(act_deq, act) < 0.03


@pytest.mark.cpu
def test_grouped_linear_fp8_tp_sharding_and_dtype_safety():
    torch.manual_seed(42)
    # Non-128-divisible out_features (e.g. linear_g out=24) must stay BF16.
    linear_g = Magi2GroupedLinear(256, 24, num_experts=3, bias=False, dtype=torch.bfloat16, fp8_block128=True)
    assert not linear_g.fp8_block128
    assert linear_g.weight.dtype == torch.bfloat16
    assert linear_g.weight_scale_inv is None

    # Non-block-aligned QKV split under TP=2 (128 // 2 = 64) falls back cleanly to BF16.
    unaligned_tp = Magi2GroupedLinear(
        256,
        512,
        num_experts=3,
        bias=False,
        dtype=torch.bfloat16,
        parallel_mode="column",
        qkv_splits=(256, 128, 128),
        tp_group=Magi2ParallelGroup(None, 2, 0),
        fp8_block128=True,
    )
    assert not unaligned_tp.fp8_block128

    # Column-parallel QKV split sharding across TP=2 with 128-aligned local splits (256, 128, 128).
    w_full = torch.randn(3 * 1024, 256, dtype=torch.bfloat16) * 0.5
    wq_full, ws_full = _quantize_weight_block128(w_full)

    full_layer = Magi2GroupedLinear(
        256,
        1024,
        num_experts=3,
        bias=False,
        dtype=torch.bfloat16,
        parallel_mode="column",
        qkv_splits=(512, 256, 256),
        tp_group=Magi2ParallelGroup(None, 1, 0),
        fp8_block128=True,
    )
    with torch.no_grad():
        full_layer.weight.view(torch.uint8).copy_(wq_full.view(torch.uint8))
        full_layer.weight_scale_inv.copy_(ws_full)

    # Calling .to(dtype=torch.bfloat16) must NOT corrupt FP8 weights or FP32 scales.
    full_layer.to(dtype=torch.bfloat16)
    assert full_layer.weight.dtype == torch.float8_e4m3fn
    assert full_layer.weight_scale_inv.dtype == torch.float32

    shards_out = []
    modalities = torch.tensor([0, 0, 1, 2, 1, 2])
    disp = ModalityDispatcher(modalities, 3)
    x = torch.randn(6, 256, dtype=torch.bfloat16)
    ref_full = full_layer(x, disp).view(6, 1024)

    for rank in (0, 1):
        tp_layer = Magi2GroupedLinear(
            256,
            1024,
            num_experts=3,
            bias=False,
            dtype=torch.bfloat16,
            parallel_mode="column",
            qkv_splits=(512, 256, 256),
            tp_group=Magi2ParallelGroup(None, 2, rank),
            fp8_block128=True,
        )
        w_sh = tp_layer.shard_checkpoint_weight(wq_full)
        s_sh = tp_layer.shard_checkpoint_weight_scale(ws_full)
        with torch.no_grad():
            tp_layer.weight.view(torch.uint8).copy_(w_sh.view(torch.uint8))
            tp_layer.weight_scale_inv.copy_(s_sh)
        shards_out.append(tp_layer(x, disp))

    # Reconstruct Q, K, V from the two column-TP shards.
    q = torch.cat((shards_out[0][:, :256], shards_out[1][:, :256]), dim=-1)
    k = torch.cat((shards_out[0][:, 256:384], shards_out[1][:, 256:384]), dim=-1)
    v = torch.cat((shards_out[0][:, 384:], shards_out[1][:, 384:]), dim=-1)
    torch.testing.assert_close(torch.cat((q, k, v), dim=-1), ref_full, rtol=0, atol=0)


@pytest.mark.cpu
def test_tiny_preview_load_weights_option1_and_option2():
    torch.manual_seed(7)
    bf16_model = Magi2PreviewTransformer(_fp8_tiny_preview_config(Magi2Fp8Block128Config(enabled=False)))
    with torch.no_grad():
        for p in bf16_model.parameters():
            p.uniform_(-0.05, 0.05)
        for mod in bf16_model.modules():
            if isinstance(mod, MultiModalityRMSNorm):
                mod.weight.zero_()

    # Synthesize a pre-quantized FP8 block-128 checkpoint state dict from bf16_model.
    fp8_ckpt: list[tuple[str, torch.Tensor]] = []
    for name, tensor in bf16_model.state_dict().items():
        is_moe_3d = tensor.ndim == 3 and ".moe_mlp.W_" in name
        is_gl_2d = (
            tensor.ndim == 2
            and name.startswith("block.layers.")
            and name.endswith(".weight")
            and not name.endswith(".linear_g.weight")
            and "norm" not in name
            and tensor.shape[0] % 128 == 0
            and tensor.shape[1] % 128 == 0
        )
        if is_moe_3d or is_gl_2d:
            wq, ws = _quantize_weight_block128(tensor)
            fp8_ckpt.append((name, wq))
            fp8_ckpt.append((f"{name}_scale_inv", ws))
        else:
            fp8_ckpt.append((name, tensor.clone()))

    packed = torch.randn(6, 16, dtype=torch.bfloat16)
    coords = torch.ones(6, 9, dtype=torch.float32)
    modalities = torch.tensor(
        [Modality.VIDEO, Modality.VIDEO, Modality.AUDIO, Modality.AUDIO, Modality.TEXT, Modality.TEXT]
    )
    cu = torch.tensor([0, 6], dtype=torch.int32)
    varlen = VarlenHandler(cu, cu, 6, 6)

    with torch.inference_mode():
        ref_out = bf16_model(packed, coords, modalities, varlen)

    # Option 1: FP8 MoE + FP8 GroupedLinear.
    opt1_cfg = Magi2Fp8Block128Config(
        enabled=True,
        quantize_moe=True,
        checkpoint_has_fp8_grouped_linear=True,
        runtime_fp8_grouped_linear=True,
    )
    opt1_model = Magi2PreviewTransformer(_fp8_tiny_preview_config(opt1_cfg))
    loaded_opt1 = opt1_model.load_weights(fp8_ckpt)
    assert set(opt1_model.state_dict()) == loaded_opt1
    assert opt1_model.block.layers[0].attention.linear_qkv.weight.dtype == torch.float8_e4m3fn
    assert opt1_model.block.layers[0].attention.linear_g.weight.dtype == torch.bfloat16
    assert opt1_model.block.layers[1].mlp.moe_mlp.W_gate.dtype == torch.float8_e4m3fn

    with torch.inference_mode():
        out_opt1 = opt1_model(packed, coords, modalities, varlen)

    # Option 2 (MAGI2_FP8_GROUPED_LINEAR=0): FP8 MoE + load-time BF16 dequantized GroupedLinear.
    opt2_cfg = replace(opt1_cfg, runtime_fp8_grouped_linear=False)
    opt2_model = Magi2PreviewTransformer(_fp8_tiny_preview_config(opt2_cfg))
    loaded_opt2 = opt2_model.load_weights(list(reversed(fp8_ckpt)))  # reverse order exercises scale-before-weight too!
    assert set(opt2_model.state_dict()) == loaded_opt2
    assert opt2_model.block.layers[0].attention.linear_qkv.weight.dtype == torch.bfloat16
    assert opt2_model.block.layers[0].attention.linear_qkv.weight_scale_inv is None
    assert opt2_model.block.layers[1].mlp.moe_mlp.W_gate.dtype == torch.float8_e4m3fn

    with torch.inference_mode():
        out_opt2 = opt2_model(packed, coords, modalities, varlen)

    assert not torch.isnan(out_opt1).any()
    assert not torch.isnan(out_opt2).any()
    assert _rel_l1(out_opt1, ref_out) < 0.12
    assert _rel_l1(out_opt2, ref_out) < 0.12


def test_accelerator_fp8_grouped_linear_and_moe_kernels():
    device = _accelerator_device()
    if device is None:
        pytest.skip("requires MUSA or CUDA accelerator")

    torch.manual_seed(123)
    # 1. Magi2GroupedLinear GPU kernel + .to('cpu')->.to(device) + torch.compile(fullgraph=True).
    w_bf16 = torch.randn(3 * 256, 256, dtype=torch.bfloat16) * 0.4
    wq, ws = _quantize_weight_block128(w_bf16)

    cpu_ref_layer = Magi2GroupedLinear(256, 256, num_experts=3, bias=False, dtype=torch.bfloat16, fp8_block128=True)
    with torch.no_grad():
        cpu_ref_layer.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
        cpu_ref_layer.weight_scale_inv.copy_(ws)

    modalities_cpu = torch.tensor([0] * 16 + [1] * 8 + [2] * 8)
    x_cpu = torch.randn(32, 256, dtype=torch.bfloat16)
    ref_linear = cpu_ref_layer(x_cpu, ModalityDispatcher(modalities_cpu, 3))

    gpu_layer = cpu_ref_layer.to(device)
    gpu_layer = gpu_layer.to("cpu").to(device)
    x_gpu = x_cpu.to(device)
    disp_gpu = ModalityDispatcher(modalities_cpu.to(device), 3)
    out_eager = gpu_layer(x_gpu, disp_gpu)
    assert _rel_l1(out_eager.cpu(), ref_linear) < 0.01

    compiled_fn = torch.compile(lambda inp: gpu_layer(inp, disp_gpu), fullgraph=True, dynamic=False)
    out_compiled = compiled_fn(x_gpu)
    torch.testing.assert_close(out_compiled, out_eager, rtol=1e-3, atol=1e-3)

    # 2. Magi2MultiHeadMoE zero-duplicate FP8 owned layout + Triton/DeepGEMM vs Torch FP8 oracle.
    moe_cfg = Magi2MultiHeadMoEConfig(
        hidden_size=3 * 256,
        num_heads=3,
        num_experts=8,
        top_k=2,
        expert_intermediate_size=256,
        params_dtype=torch.bfloat16,
        fp8_block128=True,
    )
    moe = CudaMagi2MultiHeadMoE(moe_cfg, ep_group=Magi2ParallelGroup(None, 1, 0))
    total_e = moe.local_flatten_num_experts
    wg_q, wg_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    wu_q, wu_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    wd_q, wd_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    with torch.no_grad():
        moe.gate.normal_(0, 0.2)
        moe.router.expert_bias.zero_()
        moe.router.expert_bias_ema.zero_()
        moe.W_gate.view(torch.uint8).copy_(wg_q.view(torch.uint8))
        moe.W_up.view(torch.uint8).copy_(wu_q.view(torch.uint8))
        moe.W_down.view(torch.uint8).copy_(wd_q.view(torch.uint8))
        moe.W_gate_scale_inv.copy_(wg_s)
        moe.W_up_scale_inv.copy_(wu_s)
        moe.W_down_scale_inv.copy_(wd_s)

    moe = moe.to(device)
    moe.prepare_fp8_owned_layout()
    banks = moe._get_owned_fp8_banks()
    assert banks is not None
    packed_w13, packed_w13_s, w2_nt, w2_nt_s = banks
    assert moe.W_gate.untyped_storage().data_ptr() == moe.W_up.untyped_storage().data_ptr()
    assert packed_w13.untyped_storage().nbytes() == moe.W_gate.numel() + moe.W_up.numel()
    assert w2_nt.untyped_storage().nbytes() == moe.W_down.numel()

    # Round-trip .to("cpu") -> .to(device) drops host bank and rebuilds device bank cleanly.
    moe = moe.to("cpu")
    assert moe._owned_fp8_w13 is None
    moe = moe.to(device)
    banks = moe._get_owned_fp8_banks()
    assert banks is not None
    packed_w13, packed_w13_s, w2_nt, w2_nt_s = banks

    x_heads = torch.randn(48, 3, 256, device=device, dtype=torch.bfloat16)
    probs, indices = moe._route(x_heads)
    gather_ids, sorted_probs, offsets = global_sort_routes(probs, indices, moe.num_experts)
    ref_moe = torch_fp8_mh_moe_forward(
        x_heads,
        gather_ids,
        sorted_probs,
        offsets,
        moe.W_gate,
        moe.W_gate_scale_inv,
        moe.W_up,
        moe.W_up_scale_inv,
        moe.W_down,
        moe.W_down_scale_inv,
        swiglu7_pair,
    )
    out_local = moe._local_forward(x_heads)
    assert _rel_l1(out_local, ref_moe) < 0.015

    out_triton_128 = fp8_triton_moe_forward(
        x_heads,
        probs,
        indices,
        packed_w13,
        packed_w13_s,
        w2_nt,
        w2_nt_s,
        _align_bf16_routes,
        moe._get_fp8_route_buffers(x_heads.shape[0] * 3 * 2, 128, device),
        block_m=128,
    )
    assert _rel_l1(out_triton_128, ref_moe) < 0.015

    if device.type == "musa":
        from vllm_omni.diffusion.models.magi2.fp8_block128 import fp8_mubin_moe_forward

        rw, rids = moe._route_token_major_fp8(x_heads)
        out_mubin = fp8_mubin_moe_forward(
            x_heads,
            rw,
            rids,
            packed_w13,
            packed_w13_s,
            w2_nt,
            w2_nt_s,
            moe._get_fp8_mubin_buffers(device),
        )
        assert _rel_l1(out_mubin, ref_moe) < 0.015

        # Also test non-power-of-2 d_head=384 (128-tile path) and biased GroupedLinear.
        biased_cpu = Magi2GroupedLinear(256, 256, num_experts=3, bias=True, dtype=torch.bfloat16, fp8_block128=True)
        with torch.no_grad():
            biased_cpu.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
            biased_cpu.weight_scale_inv.copy_(ws)
            biased_cpu.bias.uniform_(-0.1, 0.1)
        ref_biased = biased_cpu(x_cpu, ModalityDispatcher(modalities_cpu, 3))
        out_biased_gpu = biased_cpu.to(device)(x_gpu, disp_gpu)
        assert _rel_l1(out_biased_gpu.cpu(), ref_biased) < 0.01

        out_deepgemm = fp8_deepgemm_moe_forward(
            x_heads,
            probs,
            indices,
            packed_w13,
            packed_w13_s,
            w2_nt,
            w2_nt_s,
            swiglu7_pair,
        )
        assert _rel_l1(out_deepgemm, ref_moe) < 0.015

        # Verify FP16x2 router parity vs FP32 SGEMM and fused sink-scale epilogue parity.
        from vllm_omni.diffusion.models.magi2.layers.musa.attention_ops import (
            _HAS_PRECISE_MATH,
            _sink_scale_kernel,
        )
        from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import (
            _sink_lse,
            correct_out_lse_with_sink,
        )
        from vllm_omni.diffusion.models.magi2.router_fp16x2 import router_logits_fp16x2, split_gate_fp16

        x_router = torch.randn(257, 3, 256, device=device, dtype=torch.bfloat16)
        gate_f32 = torch.randn(3, 256, 256, device=device, dtype=torch.float32) * 0.2
        ref_logits = torch.einsum("hsd,hed->hse", x_router.transpose(0, 1).float(), gate_f32)
        gh, gl = split_gate_fp16(gate_f32)
        cand_logits = router_logits_fp16x2(x_router, gh, gl)
        assert (cand_logits - ref_logits).abs().max().item() < 5e-5

        attn_out = torch.randn(129, 8, 128, device=device, dtype=torch.bfloat16)
        lse = torch.randn(8, 129, device=device, dtype=torch.float32)
        lse[0, 0] = float("-inf")
        lse[1, 1] = float("nan")
        sink = torch.randn(2, 8, device=device, dtype=torch.float32)
        ref_sink_out = correct_out_lse_with_sink(attn_out.float(), lse, sink)[0].to(torch.bfloat16)
        cand_sink_out = torch.empty_like(attn_out)
        sl = _sink_lse(sink).reshape(-1).contiguous()
        _sink_scale_kernel[((129 + 7) // 8, 8)](
            attn_out,
            cand_sink_out,
            lse,
            sl,
            129,
            lse.stride(0),
            lse.stride(1),
            H=8,
            D=128,
            ROWS_PER_CTA=8,
            PRECISE_MATH=_HAS_PRECISE_MATH,
            num_warps=4,
        )
        torch.testing.assert_close(cand_sink_out, ref_sink_out, rtol=0, atol=0)

        # Verify fused mHC single-modality and multi-modality custom ops vs native FP32 reference.
        from functools import partial

        from vllm_omni.diffusion.models.magi2.layers.musa.mhc import MHCHandler as MusaMHCHandler
        from vllm_omni.diffusion.models.magi2.layers.native.mhc import MHCHandler as NativeMHCHandler

        flat_mhc = torch.randn(130, 4 * 256, device=device, dtype=torch.bfloat16)
        phi_mhc = torch.randn(4 * 256, 24, device=device, dtype=torch.float32) * 0.05
        mod_map_mhc = torch.tensor([0] * 70 + [1] * 35 + [2] * 25, device=device)
        disp_mhc = ModalityDispatcher(mod_map_mhc, 3)

        for n_mod in (1, 3):
            norm_mhc = MultiModalityRMSNorm(4 * 256, num_modality=n_mod, out_dtype=torch.float32).to(device)
            with torch.no_grad():
                norm_mhc.weight.normal_(0, 0.1)
            ref_h = NativeMHCHandler(4, 256)
            ref_h.fp32_stream_contractions = True
            musa_h = MusaMHCHandler(4, 256)
            assert musa_h.fused_logits
            norm_fn = partial(norm_mhc, modality_dispatcher=disp_mhc)
            with torch.no_grad():
                ref_pre, ref_post, ref_res = ref_h.compute_logits(flat_mhc, norm_fn, phi_mhc)
                cand_pre, cand_post, cand_res = musa_h.compute_logits(flat_mhc, norm_fn, phi_mhc)
            torch.testing.assert_close(cand_pre, ref_pre, rtol=1e-3, atol=5e-4)
            torch.testing.assert_close(cand_post, ref_post, rtol=1e-3, atol=5e-4)
            torch.testing.assert_close(cand_res, ref_res, rtol=1e-3, atol=5e-4)


def test_musa_fused_moe_w13_swiglu_and_musagraph(monkeypatch):
    device = _accelerator_device()
    if device is None or device.type != "musa":
        pytest.skip("requires MUSA accelerator")

    import vllm_omni.diffusion.models.magi2.fp8_block128 as fp8_mod
    from vllm_omni.diffusion.models.magi2.fp8_block128 import (
        can_use_fused_moe_w13_swiglu,
        fp8_mubin_moe_forward,
    )

    if fp8_mod._mate_ragged_m_moe_gemm_swiglu_8bit is None:
        pytest.skip("requires MATE ragged_m_moe_gemm_swiglu_8bit")

    torch.manual_seed(321)
    moe_cfg = Magi2MultiHeadMoEConfig(
        hidden_size=3 * 256,
        num_heads=3,
        num_experts=8,
        top_k=2,
        expert_intermediate_size=256,
        params_dtype=torch.bfloat16,
        fp8_block128=True,
    )
    moe = CudaMagi2MultiHeadMoE(moe_cfg, ep_group=Magi2ParallelGroup(None, 1, 0))
    total_e = moe.local_flatten_num_experts
    wg_q, wg_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    wu_q, wu_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    wd_q, wd_s = _quantize_weight_block128(torch.randn(total_e, 256, 256, dtype=torch.bfloat16) * 0.25)
    with torch.no_grad():
        moe.gate.normal_(0, 0.2)
        moe.router.expert_bias.zero_()
        moe.router.expert_bias_ema.zero_()
        moe.W_gate.view(torch.uint8).copy_(wg_q.view(torch.uint8))
        moe.W_up.view(torch.uint8).copy_(wu_q.view(torch.uint8))
        moe.W_down.view(torch.uint8).copy_(wd_q.view(torch.uint8))
        moe.W_gate_scale_inv.copy_(wg_s)
        moe.W_up_scale_inv.copy_(wu_s)
        moe.W_down_scale_inv.copy_(wd_s)

    moe = moe.to(device)
    moe.prepare_fp8_owned_layout()
    banks = moe._get_owned_fp8_banks()
    assert banks is not None
    packed_w13, packed_w13_s, w2_nt, w2_nt_s = banks

    x_heads = torch.randn(48, 3, 256, device=device, dtype=torch.bfloat16)
    probs, indices = moe._route(x_heads)
    gather_ids, sorted_probs, offsets = global_sort_routes(probs, indices, moe.num_experts)
    ref_moe = torch_fp8_mh_moe_forward(
        x_heads,
        gather_ids,
        sorted_probs,
        offsets,
        moe.W_gate,
        moe.W_gate_scale_inv,
        moe.W_up,
        moe.W_up_scale_inv,
        moe.W_down,
        moe.W_down_scale_inv,
        swiglu7_pair,
    )
    rw, rids = moe._route_token_major_fp8(x_heads)

    monkeypatch.setenv("MAGI2_FUSED_MOE_W13", "1")
    assert can_use_fused_moe_w13_swiglu(x_heads, packed_w13)
    out_fused = fp8_mubin_moe_forward(
        x_heads, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, moe._get_fp8_mubin_buffers(device)
    )

    monkeypatch.setenv("MAGI2_FUSED_MOE_W13", "0")
    assert not can_use_fused_moe_w13_swiglu(x_heads, packed_w13)
    out_unfused = fp8_mubin_moe_forward(
        x_heads, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, moe._get_fp8_mubin_buffers(device)
    )

    assert _rel_l1(out_fused, ref_moe) < 0.015
    assert _rel_l1(out_unfused, ref_moe) < 0.015
    assert _rel_l1(out_fused, out_unfused) < 0.015
    cos_ab = torch.nn.functional.cosine_similarity(
        out_fused.float().flatten(), out_unfused.float().flatten(), dim=0
    ).item()
    assert cos_ab > 0.9995

    # Older MATE builds without ragged_m_moe_gemm_swiglu_8bit fall back cleanly.
    monkeypatch.setenv("MAGI2_FUSED_MOE_W13", "1")
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(fp8_mod, "_mate_ragged_m_moe_gemm_swiglu_8bit", None)
        assert not can_use_fused_moe_w13_swiglu(x_heads, packed_w13)
        out_fallback = fp8_mubin_moe_forward(
            x_heads, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, moe._get_fp8_mubin_buffers(device)
        )
        torch.testing.assert_close(out_fallback, out_unfused, rtol=1e-3, atol=1e-3)

    # MUSAGraph stream capture and replay on the fused Stage-1 path.
    static_x = x_heads.clone()
    mubin_bufs = moe._get_fp8_mubin_buffers(device)
    _ = fp8_mubin_moe_forward(static_x, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, mubin_bufs)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        graph_out = fp8_mubin_moe_forward(static_x, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, mubin_bufs)
    static_x.copy_(torch.randn_like(static_x))
    g.replay()
    torch.musa.synchronize()
    eager_replay = fp8_mubin_moe_forward(static_x, rw, rids, packed_w13, packed_w13_s, w2_nt, w2_nt_s, mubin_bufs)
    torch.testing.assert_close(graph_out, eager_replay, rtol=1e-3, atol=1e-3)


@pytest.mark.cpu
def test_fused_fp8_moe_input_proj_single_quant_parity(monkeypatch):
    import vllm_omni.diffusion.models.magi2.fp8_block128 as fp8_mod
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MultiHeadMoELayer

    torch.manual_seed(109)
    fp8_cfg = Magi2Fp8Block128Config(
        enabled=True,
        quantize_moe=True,
        checkpoint_has_fp8_grouped_linear=True,
        runtime_fp8_grouped_linear=True,
    )
    cfg = _fp8_tiny_preview_config(fp8_cfg)
    layer = Magi2MultiHeadMoELayer(cfg)
    for mod in (layer.split_linear, layer.shared_expert_fc1, layer.modality_specific_shared_expert_fc1):
        wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.25)
        with torch.no_grad():
            mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
            mod.weight_scale_inv.copy_(ws)

    modalities = torch.tensor([0, 0, 1, 2, 1, 2, 0])
    disp = ModalityDispatcher(modalities, 3)
    hidden = torch.randn(7, cfg.hidden_size, dtype=torch.bfloat16)

    quant_calls = 0
    orig_quant = fp8_mod.per_token_group_quant_fp8_128

    def _counting_quant(*args, **kwargs):
        nonlocal quant_calls
        quant_calls += 1
        return orig_quant(*args, **kwargs)

    monkeypatch.setattr(fp8_mod, "per_token_group_quant_fp8_128", _counting_quant)

    monkeypatch.setenv("MAGI2_FUSED_MOE_INPUT_PROJ", "0")
    quant_calls = 0
    with torch.no_grad():
        ref_r, ref_s, ref_m = layer.route_input_and_shared_fc1(hidden, disp)

    monkeypatch.setenv("MAGI2_FUSED_MOE_INPUT_PROJ", "1")
    quant_calls = 0
    with torch.no_grad():
        act_r, act_s, act_m = layer.route_input_and_shared_fc1(hidden, disp)

    assert quant_calls == 1
    torch.testing.assert_close(act_r, ref_r, rtol=0, atol=0)
    torch.testing.assert_close(act_s, ref_s, rtol=0, atol=0)
    torch.testing.assert_close(act_m, ref_m, rtol=0, atol=0)

    # Fullgraph compile trace over route_input_and_shared_fc1.
    compiled_proj = torch.compile(layer.route_input_and_shared_fc1, fullgraph=True, backend="eager")
    with torch.no_grad():
        comp_r, comp_s, comp_m = compiled_proj(hidden, disp)
    torch.testing.assert_close(comp_r, ref_r, rtol=0, atol=0)
    torch.testing.assert_close(comp_s, ref_s, rtol=0, atol=0)
    torch.testing.assert_close(comp_m, ref_m, rtol=0, atol=0)


def test_musa_fused_moe_input_proj_and_shared_expert_overlap(monkeypatch):
    device = _accelerator_device()
    if device is None or device.type != "musa":
        pytest.skip("requires MUSA accelerator")

    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MultiHeadMoELayer

    torch.manual_seed(2026)
    fp8_cfg = Magi2Fp8Block128Config(
        enabled=True,
        quantize_moe=True,
        checkpoint_has_fp8_grouped_linear=True,
        runtime_fp8_grouped_linear=True,
    )
    cfg = _fp8_tiny_preview_config(fp8_cfg)
    layer = Magi2MultiHeadMoELayer(cfg)
    for mod in (
        layer.split_linear,
        layer.merge_linear,
        layer.shared_expert_fc1,
        layer.shared_expert_fc2,
        layer.modality_specific_shared_expert_fc1,
        layer.modality_specific_shared_expert_fc2,
    ):
        wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.2)
        with torch.no_grad():
            mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
            mod.weight_scale_inv.copy_(ws)
    for param_w, param_s in (
        (layer.moe_mlp.W_gate, layer.moe_mlp.W_gate_scale_inv),
        (layer.moe_mlp.W_up, layer.moe_mlp.W_up_scale_inv),
        (layer.moe_mlp.W_down, layer.moe_mlp.W_down_scale_inv),
    ):
        wq, ws = _quantize_weight_block128(torch.randn(param_w.shape, dtype=torch.bfloat16) * 0.2)
        with torch.no_grad():
            param_w.view(torch.uint8).copy_(wq.view(torch.uint8))
            param_s.copy_(ws)
    with torch.no_grad():
        layer.moe_mlp.gate.normal_(0, 0.2)
        layer.moe_mlp.router.expert_bias.zero_()
        layer.moe_mlp.router.expert_bias_ema.zero_()

    layer = layer.to(device)
    layer.moe_mlp.prepare_bf16_weights()

    modalities = torch.tensor([0] * 24 + [1] * 12 + [2] * 12, device=device)
    disp = ModalityDispatcher(modalities, 3)
    hidden = torch.randn(48, cfg.hidden_size, device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("MAGI2_FUSED_MOE_INPUT_PROJ", "0")
    with torch.inference_mode():
        ref_r, ref_s, ref_m = layer.route_input_and_shared_fc1(hidden, disp)
        monkeypatch.setenv("MAGI2_FUSED_MOE_INPUT_PROJ", "1")
        act_r, act_s, act_m = layer.route_input_and_shared_fc1(hidden, disp)

    torch.testing.assert_close(act_r, ref_r, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(act_s, ref_s, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(act_m, ref_m, rtol=1e-2, atol=1e-2)

    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_FUSED_SHARED_EXPERT_ACT_QUANT", "0")
        unfused_tail = layer._shared_experts_from_fc1(act_s, act_m, disp)
        monkeypatch.setenv("MAGI2_FUSED_SHARED_EXPERT_ACT_QUANT", "1")
        assert layer._can_fuse_fp8_shared_tail(act_s, disp)
        fused_tail = layer._shared_experts_from_fc1(act_s, act_m, disp)
    assert _rel_l1(fused_tail, unfused_tail) < 0.015
    cos_tail = torch.nn.functional.cosine_similarity(
        fused_tail.float().flatten(), unfused_tail.float().flatten(), dim=0
    ).item()
    assert cos_tail > 0.9995

    # Simulate active head-EP (world_size > 1) and verify dual-stream overlap + MUSAGraph capture/replay.
    monkeypatch.setattr(layer.moe_mlp, "ep_group", Magi2ParallelGroup(None, 2, 0, replicated_sequence=False))
    monkeypatch.setattr(
        layer.moe_mlp,
        "forward",
        lambda x, _splits=None: layer.moe_mlp._local_forward(
            x.view(-1, layer.moe_mlp.local_num_heads, layer.moe_mlp.d_head)
        ).reshape_as(x),
    )

    with torch.inference_mode():
        # Default auto-mode: serial in eager execution, overlapped during MUSAGraph capture.
        monkeypatch.delenv("MAGI2_OVERLAP_SHARED_EXPERTS", raising=False)
        assert not layer._can_overlap_shared_experts(act_r)

        monkeypatch.setenv("MAGI2_OVERLAP_SHARED_EXPERTS", "0")
        serial_r, serial_sh = layer.run_routed_and_shared(act_r, act_s, act_m, disp, None)
        serial_out = layer.combine_with_shared(serial_r, serial_sh)

        monkeypatch.setenv("MAGI2_OVERLAP_SHARED_EXPERTS", "1")
        assert layer._can_overlap_shared_experts(act_r)
        ov_r, ov_sh = layer.run_routed_and_shared(act_r, act_s, act_m, disp, None)
        ov_out = layer.combine_with_shared(ov_r, ov_sh)
        torch.testing.assert_close(ov_out, serial_out, rtol=0, atol=0)

        # Fork-join dual-stream MUSAGraph capture and replay (auto-enabled without env override).
        monkeypatch.delenv("MAGI2_OVERLAP_SHARED_EXPERTS", raising=False)
        static_r = act_r.clone()
        static_s = act_s.clone()
        static_m = act_m.clone()
        _ = layer.run_routed_and_shared(static_r, static_s, static_m, disp, None)
        torch.musa.synchronize()
        captured_overlap = False
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            captured_overlap = layer._can_overlap_shared_experts(static_r)
            g_r, g_sh = layer.run_routed_and_shared(static_r, static_s, static_m, disp, None)
            g_out = layer.combine_with_shared(g_r, g_sh)
        assert captured_overlap
        static_r.copy_(torch.randn_like(static_r))
        static_s.copy_(torch.randn_like(static_s))
        static_m.copy_(torch.randn_like(static_m))
        g.replay()
        torch.musa.synchronize()
        eager_r, eager_sh = layer.run_routed_and_shared(static_r, static_s, static_m, disp, None)
        eager_out = layer.combine_with_shared(eager_r, eager_sh)
        torch.testing.assert_close(g_out, eager_out, rtol=1e-3, atol=1e-3)


@pytest.mark.cpu
@pytest.mark.parametrize("num_modality", [1, 3])
def test_fused_fp8_dense_mlp_and_moe_prenorm_cpu_parity(monkeypatch, num_modality: int):
    from vllm_omni.diffusion.models.magi2.fp8_block128 import (
        fp8_block128_dense_mlp_grouped,
        fp8_block128_dense_mlp_single,
        fp8_block128_moe_norm_input_proj,
    )
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MLP, Magi2MultiHeadMoELayer

    torch.manual_seed(303 + num_modality)
    fp8_cfg = Magi2Fp8Block128Config(
        enabled=True,
        quantize_moe=True,
        checkpoint_has_fp8_grouped_linear=True,
        runtime_fp8_grouped_linear=True,
    )
    cfg = _fp8_tiny_preview_config(fp8_cfg)
    mlp = Magi2MLP(cfg, num_modality=num_modality)
    for mod in (mlp.up_gate_proj, mlp.down_proj):
        wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.25)
        with torch.no_grad():
            mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
            mod.weight_scale_inv.copy_(ws)
    with torch.no_grad():
        mlp.pre_norm.weight.normal_(0, 0.1)

    modalities = torch.zeros(12, dtype=torch.int32) if num_modality == 1 else torch.tensor([0] * 5 + [1] * 4 + [2] * 3)
    disp = ModalityDispatcher(modalities, num_modality)
    hidden = torch.randn(12, cfg.hidden_size, dtype=torch.bfloat16)

    with torch.no_grad():
        ref_mlp = mlp(hidden, disp)
        up_u8 = mlp.up_gate_proj.weight.view(torch.uint8).view(
            num_modality, mlp.up_gate_proj.local_out_features, mlp.up_gate_proj.local_in_features
        )
        up_ws = mlp.up_gate_proj.weight_scale_inv.view(
            num_modality,
            mlp.up_gate_proj.local_out_features // 128,
            mlp.up_gate_proj.local_in_features // 128,
        )
        down_u8 = mlp.down_proj.weight.view(torch.uint8).view(
            num_modality, mlp.down_proj.local_out_features, mlp.down_proj.local_in_features
        )
        down_ws = mlp.down_proj.weight_scale_inv.view(
            num_modality,
            mlp.down_proj.local_out_features // 128,
            mlp.down_proj.local_in_features // 128,
        )
        if num_modality == 1:
            act_mlp = fp8_block128_dense_mlp_single(
                hidden,
                mlp.pre_norm.weight,
                up_u8[0].view(torch.float8_e4m3fn),
                up_ws[0],
                down_u8[0].view(torch.float8_e4m3fn),
                down_ws[0],
                eps=mlp.pre_norm.eps,
            )
        else:
            act_mlp = fp8_block128_dense_mlp_grouped(
                hidden,
                mlp.pre_norm.weight,
                disp.permuted_modality_mapping,
                disp.group_size,
                up_u8.view(torch.float8_e4m3fn),
                up_ws,
                down_u8.view(torch.float8_e4m3fn),
                down_ws,
                num_modality=num_modality,
                eps=mlp.pre_norm.eps,
            )
    torch.testing.assert_close(act_mlp, ref_mlp, rtol=0, atol=0)

    if num_modality == 3:
        moe_layer = Magi2MultiHeadMoELayer(cfg)
        for mod in (moe_layer.split_linear, moe_layer.shared_expert_fc1, moe_layer.modality_specific_shared_expert_fc1):
            wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.25)
            with torch.no_grad():
                mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
                mod.weight_scale_inv.copy_(ws)
        with torch.no_grad():
            moe_layer.pre_norm.weight.normal_(0, 0.1)
            ref_r, ref_s, ref_m = moe_layer.route_input_and_shared_fc1(hidden, disp)
            mod_l = moe_layer.modality_specific_shared_expert_fc1
            mod_u8 = mod_l.weight.view(torch.uint8).view(3, mod_l.local_out_features, mod_l.local_in_features)
            mod_ws = mod_l.weight_scale_inv.view(3, mod_l.local_out_features // 128, mod_l.local_in_features // 128)
            act_r, act_s, act_m = fp8_block128_moe_norm_input_proj(
                hidden,
                moe_layer.pre_norm.weight,
                disp.permuted_modality_mapping,
                moe_layer.split_linear.weight,
                moe_layer.split_linear.weight_scale_inv,
                moe_layer.shared_expert_fc1.weight,
                moe_layer.shared_expert_fc1.weight_scale_inv,
                mod_u8.view(torch.float8_e4m3fn),
                mod_ws,
                disp.group_size,
                num_modality=3,
                eps=moe_layer.pre_norm.eps,
            )
        torch.testing.assert_close(act_r, ref_r, rtol=0, atol=0)
        torch.testing.assert_close(act_s, ref_s, rtol=0, atol=0)
        torch.testing.assert_close(act_m, ref_m, rtol=0, atol=0)


def test_musa_fused_dense_mlp_and_moe_prenorm_parity(monkeypatch):
    device = _accelerator_device()
    if device is None or device.type != "musa":
        pytest.skip("requires MUSA accelerator")

    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MLP, Magi2MultiHeadMoELayer

    torch.manual_seed(404)
    fp8_cfg = Magi2Fp8Block128Config(
        enabled=True,
        quantize_moe=True,
        checkpoint_has_fp8_grouped_linear=True,
        runtime_fp8_grouped_linear=True,
    )
    cfg = _fp8_tiny_preview_config(fp8_cfg)
    for num_mod in (1, 3):
        mlp = Magi2MLP(cfg, num_modality=num_mod)
        for mod in (mlp.up_gate_proj, mlp.down_proj):
            wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.25)
            with torch.no_grad():
                mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
                mod.weight_scale_inv.copy_(ws)
        with torch.no_grad():
            mlp.pre_norm.weight.normal_(0, 0.1)
        mlp = mlp.to(device)
        mods = (
            torch.zeros(48, device=device, dtype=torch.int32)
            if num_mod == 1
            else torch.tensor([0] * 24 + [1] * 12 + [2] * 12, device=device, dtype=torch.int32)
        )
        disp = ModalityDispatcher(mods, num_mod)
        hidden = torch.randn(48, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            monkeypatch.setenv("MAGI2_FUSED_DENSE_MLP", "0")
            ref_out = mlp(hidden, disp)
            monkeypatch.setenv("MAGI2_FUSED_DENSE_MLP", "1")
            act_out = mlp(hidden, disp)
        assert _rel_l1(act_out, ref_out) < 0.015

    moe_layer = Magi2MultiHeadMoELayer(cfg)
    for mod in (moe_layer.split_linear, moe_layer.shared_expert_fc1, moe_layer.modality_specific_shared_expert_fc1):
        wq, ws = _quantize_weight_block128(torch.randn(mod.weight.shape, dtype=torch.bfloat16) * 0.25)
        with torch.no_grad():
            mod.weight.view(torch.uint8).copy_(wq.view(torch.uint8))
            mod.weight_scale_inv.copy_(ws)
    with torch.no_grad():
        moe_layer.pre_norm.weight.normal_(0, 0.1)
    moe_layer = moe_layer.to(device)
    disp3 = ModalityDispatcher(torch.tensor([0] * 24 + [1] * 12 + [2] * 12, device=device, dtype=torch.int32), 3)
    hidden3 = torch.randn(48, cfg.hidden_size, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_FUSED_MOE_PRENORM_QUANT", "0")
        ref_r, ref_s, ref_m = moe_layer.route_input_and_shared_fc1(hidden3, disp3)
        monkeypatch.setenv("MAGI2_FUSED_MOE_PRENORM_QUANT", "1")
        act_r, act_s, act_m = moe_layer.route_input_and_shared_fc1(hidden3, disp3)
    assert _rel_l1(act_r, ref_r) < 0.01
    assert _rel_l1(act_s, ref_s) < 0.01
    assert _rel_l1(act_m, ref_m) < 0.01


def _ep2_fp8_moe_dispatch_worker(rank: int, port: int, splits: tuple[int, ...], out_path: str) -> None:
    import os

    import torch.distributed as dist

    from vllm_omni.diffusion.models.magi2.layers.musa.mh_moe import Magi2MultiHeadMoE as MusaMagi2MultiHeadMoE

    torch.musa.set_device(rank)
    dist.init_process_group(
        backend="mccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        device = torch.device(f"musa:{rank}")
        moe_cfg = Magi2MultiHeadMoEConfig(
            hidden_size=4 * 256,
            num_heads=4,
            num_experts=16,
            top_k=4,
            expert_intermediate_size=256,
            params_dtype=torch.bfloat16,
            route_norm=True,
            route_scale=4.9,
            fp8_block128=True,
        )
        ep_group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
        moe = MusaMagi2MultiHeadMoE(moe_cfg, ep_group=ep_group)
        gen = torch.Generator().manual_seed(515 + rank)
        total_e = moe.local_flatten_num_experts
        wg_q, wg_s = _quantize_weight_block128(
            torch.randn(total_e, 256, 256, generator=gen, dtype=torch.bfloat16) * 0.25
        )
        wu_q, wu_s = _quantize_weight_block128(
            torch.randn(total_e, 256, 256, generator=gen, dtype=torch.bfloat16) * 0.25
        )
        wd_q, wd_s = _quantize_weight_block128(
            torch.randn(total_e, 256, 256, generator=gen, dtype=torch.bfloat16) * 0.25
        )
        with torch.no_grad():
            moe.gate.copy_(torch.randn(moe.gate.shape, generator=gen, dtype=torch.float32) * 0.2)
            moe.router.expert_bias_ema.copy_(
                torch.randn(moe.router.expert_bias_ema.shape, generator=gen, dtype=torch.float32) * 0.05
            )
            moe.W_gate.view(torch.uint8).copy_(wg_q.view(torch.uint8))
            moe.W_up.view(torch.uint8).copy_(wu_q.view(torch.uint8))
            moe.W_down.view(torch.uint8).copy_(wd_q.view(torch.uint8))
            moe.W_gate_scale_inv.copy_(wg_s)
            moe.W_up_scale_inv.copy_(wu_s)
            moe.W_down_scale_inv.copy_(wd_s)
        moe = moe.to(device)
        moe.prepare_bf16_weights()

        x_local = torch.randn(splits[rank], 4 * 256, generator=gen, dtype=torch.bfloat16).to(device)
        split_list = list(splits)

        with torch.inference_mode():
            os.environ["MAGI2_FP8_MOE_EP_DISPATCH"] = "0"
            os.environ["MAGI2_FUSED_MOE_TOPK_COUNT"] = "0"
            ref_out = moe(x_local, split_list)

            # Exact single-rank-equivalent FP8 reference: gather x_local across ranks, slice owned heads,
            # run contiguous FP8 router + unfused expert count + fp8_mubin_moe_forward, and gather heads back.
            from vllm_omni.diffusion.models.magi2.fp8_block128 import (
                fp8_mubin_moe_forward,
                quant_and_pack_fp8_ep_send,
                route_topk_token_major_fused,
            )
            from vllm_omni.diffusion.models.magi2.router_fp16x2 import router_logits_from_fp8_fp16x2

            total_t = sum(split_list)
            x_global = torch.empty((total_t, 4 * 256), dtype=torch.bfloat16, device=device)
            dist.all_gather(list(torch.split(x_global, split_list, dim=0)), x_local)
            x_owned = x_global.view(total_t, 4, 256)[:, rank * 2 : (rank + 1) * 2, :].contiguous()
            packed_ref, _ = quant_and_pack_fp8_ep_send(x_owned, shards=1, replicas=1)
            q_ref = packed_ref[:, :, :256].contiguous().view(torch.float8_e4m3fn)
            s_ref = packed_ref[:, :, 256:264].contiguous().view(torch.float32)
            gh, gl = moe._router_gate()
            logits_ref = router_logits_from_fp8_fp16x2(q_ref, s_ref, gh, gl)
            rw_ref, rids_ref = route_topk_token_major_fused(
                logits_ref,
                moe.top_k,
                expert_bias=moe.router.expert_bias_ema.view(2, 16),
                route_norm=True,
                route_scale=4.9,
                hist_buf=None,
            )
            banks = moe._get_owned_fp8_banks()
            assert banks is not None
            local_ref = fp8_mubin_moe_forward(
                q_ref,
                rw_ref,
                rids_ref,
                *banks,
                moe._get_fp8_mubin_buffers(device),
                prequant_a1=(q_ref, s_ref),
                counts_prepopulated=False,
                out_dtype=torch.bfloat16,
            )
            head_chunks = [torch.empty_like(local_ref) for _ in range(2)]
            dist.all_gather(head_chunks, local_ref.contiguous())
            t_start = sum(split_list[:rank])
            ref_q_out = torch.cat(head_chunks, dim=1)[t_start : t_start + split_list[rank]].reshape(
                split_list[rank], 4 * 256
            )

            os.environ["MAGI2_FP8_MOE_EP_DISPATCH"] = "1"
            os.environ["MAGI2_FUSED_MOE_TOPK_COUNT"] = "1"
            assert moe._can_use_fp8_ep_dispatch(x_local)
            act_out = moe(x_local, split_list)

            # Verify MUSAGraph stream capture & replay of _forward_fp8_ep_dispatch over MCCL All-to-All.
            static_x = x_local.clone()
            _ = moe(static_x, split_list)
            torch.musa.synchronize()
            dist.barrier()
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g):
                graph_out = moe(static_x, split_list)
            static_x.copy_(torch.randn(splits[rank], 4 * 256, generator=gen, dtype=torch.bfloat16).to(device))
            g.replay()
            torch.musa.synchronize()
            eager_after = moe(static_x, split_list)
            torch.testing.assert_close(graph_out, eager_after, rtol=1e-3, atol=1e-3)

        cos_exact = float(
            torch.nn.functional.cosine_similarity(act_out.float().flatten(), ref_q_out.float().flatten(), dim=0)
        )
        rl1_exact = _rel_l1(act_out, ref_q_out)
        cos = float(torch.nn.functional.cosine_similarity(act_out.float().flatten(), ref_out.float().flatten(), dim=0))
        rl1 = _rel_l1(act_out, ref_out)
        if rank == 0:
            torch.save({"cos": cos, "rel_l1": rl1, "cos_exact": cos_exact, "rel_l1_exact": rl1_exact}, out_path)
        assert cos_exact > 0.9999, f"rank {rank} exact-FP8 cosine {cos_exact} <= 0.9999"
        assert rl1_exact < 0.005, f"rank {rank} exact-FP8 rel_l1 {rl1_exact} >= 0.005"
        assert cos > 0.98, f"rank {rank} vs-BF16-router cosine {cos} <= 0.98"
        assert rl1 < 0.08, f"rank {rank} vs-BF16-router rel_l1 {rl1} >= 0.08"
    finally:
        dist.destroy_process_group()


def test_musa_fused_topk_count_and_fp8_router_parity(monkeypatch):
    device = _accelerator_device()
    if device is None or device.type != "musa":
        pytest.skip("requires MUSA accelerator")

    from vllm_omni.diffusion.models.magi2.fp8_block128 import (
        ROUTING_PAD,
        per_token_group_quant_fp8_128,
        quant_and_pack_fp8_ep_send,
        route_topk_token_major_fused,
    )
    from vllm_omni.diffusion.models.magi2.router_fp16x2 import (
        router_logits_fp16x2,
        router_logits_from_fp8_fp16x2,
        split_gate_fp16,
    )

    torch.manual_seed(606)
    x_heads = torch.randn(97, 3, 256, device=device, dtype=torch.bfloat16)
    gate = torch.randn(3, 256, 256, device=device, dtype=torch.float32) * 0.15
    bias = torch.randn(3, 256, device=device, dtype=torch.float32) * 0.03
    g_hi, g_lo = split_gate_fp16(gate)

    logits_bf16 = router_logits_fp16x2(x_heads, g_hi, g_lo)
    q_2d, s_2d = per_token_group_quant_fp8_128(x_heads.reshape(97 * 3, 256))
    logits_fp8 = router_logits_from_fp8_fp16x2(q_2d.view(97, 3, 256), s_2d.view(97, 3, 2), g_hi, g_lo)
    cos_logits = float(torch.nn.functional.cosine_similarity(logits_bf16.flatten(), logits_fp8.flatten(), dim=0).item())
    assert cos_logits > 0.999

    # Zero-copy 16B-aligned strided recv_packed views ([T, H, 272] uint8) must match contiguous FP8 router inputs.
    packed_recv, pre_perm = quant_and_pack_fp8_ep_send(x_heads, shards=1, replicas=1)
    assert not pre_perm and packed_recv.shape == (97, 3, 272)
    strided_q = packed_recv[:, :, :256].view(torch.float8_e4m3fn)
    strided_s = packed_recv[:, :, 256:264].view(torch.float32)
    assert not strided_q.is_contiguous() and not strided_s.is_contiguous()
    logits_strided = router_logits_from_fp8_fp16x2(strided_q, strided_s, g_hi, g_lo)
    torch.testing.assert_close(logits_strided, logits_fp8, rtol=1e-5, atol=1e-5)

    # Pre-permuted send buffer for (shards=4, replicas=2) with uniform local_parts=(48, 48).
    x_rep = torch.randn(96, 12, 256, device=device, dtype=torch.bfloat16)
    send_rep, pre_perm_rep = quant_and_pack_fp8_ep_send(x_rep, shards=4, replicas=2, local_parts=(48, 48))
    assert pre_perm_rep and send_rep.shape == (96, 12, 272)
    send_plain, _ = quant_and_pack_fp8_ep_send(x_rep, shards=1, replicas=1)
    expected_rep = send_plain.reshape(2, 48, 4, 3, 272).permute(0, 2, 1, 3, 4).contiguous().view(96, 12, 272)
    assert torch.equal(send_rep, expected_rep)

    hist_buf = torch.zeros((3 * 256 * ROUTING_PAD,), device=device, dtype=torch.int32)
    w_ref, ids_ref = route_topk_token_major_fused(
        logits_bf16, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=None
    )
    w_act, ids_act = route_topk_token_major_fused(
        logits_bf16, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=hist_buf
    )
    assert torch.equal(ids_act, ids_ref)
    torch.testing.assert_close(w_act, w_ref, rtol=1e-6, atol=1e-6)
    ref_counts = torch.bincount(ids_ref.reshape(-1), minlength=3 * 256).to(torch.int32)
    assert torch.equal(hist_buf[::ROUTING_PAD], ref_counts)


def test_musa_tilelang_vs_triton_parity_and_musa_graph(monkeypatch):
    device = _accelerator_device()
    if device is None or device.type != "musa":
        pytest.skip("requires MUSA accelerator")
    pytest.importorskip("tilelang")

    from vllm_omni.diffusion.models.magi2.fp8_block128 import (
        ROUTING_PAD,
        interleaved_swiglu7_and_fp8_128,
        multimodal_rmsnorm_and_fp8_128,
        quant_and_pack_fp8_ep_send,
        route_topk_token_major_fused,
    )
    from vllm_omni.diffusion.models.magi2.layers.musa import fp8_attention_ops as fp8_attn
    from vllm_omni.diffusion.models.magi2.tilelang_kernels import is_magi2_tilelang_enabled

    monkeypatch.setenv("MAGI2_TILELANG_KERNELS", "1")
    assert is_magi2_tilelang_enabled(device)
    torch.manual_seed(2027)

    # 1. Bit-exact Top-K IDs + histogram counts between TileLang and Triton
    logits = torch.randn(3, 193, 256, device=device, dtype=torch.float32)
    bias = torch.randn(3, 256, device=device, dtype=torch.float32) * 0.03
    hist_tr = torch.zeros((3 * 256 * ROUTING_PAD,), device=device, dtype=torch.int32)
    hist_tl = torch.zeros_like(hist_tr)

    monkeypatch.setenv("MAGI2_TILELANG_KERNELS", "0")
    w_tr, ids_tr = route_topk_token_major_fused(
        logits, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=hist_tr
    )
    monkeypatch.setenv("MAGI2_TILELANG_KERNELS", "1")
    w_tl, ids_tl = route_topk_token_major_fused(
        logits, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=hist_tl
    )
    assert torch.equal(ids_tl, ids_tr)
    assert torch.equal(hist_tl[::ROUTING_PAD], hist_tr[::ROUTING_PAD])
    torch.testing.assert_close(w_tl, w_tr, rtol=1e-5, atol=1e-6)

    # 2. Interleaved SwiGLU7 + FP8, Multimodal RMSNorm + FP8, and Head-EP send pack
    x_sw = torch.randn(193, 2560, device=device, dtype=torch.bfloat16)
    x_nm = torch.randn(193, 3072, device=device, dtype=torch.bfloat16)
    nw_f32 = torch.randn(3 * 3072, device=device, dtype=torch.float32) * 0.1
    pm_i64 = torch.randint(0, 3, (193,), device=device, dtype=torch.int64)
    x_ep = torch.randn(96, 12, 256, device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("MAGI2_TILELANG_KERNELS", "0")
    q_sw_tr, s_sw_tr = interleaved_swiglu7_and_fp8_128(x_sw)
    q_nm_tr, s_nm_tr = multimodal_rmsnorm_and_fp8_128(x_nm, nw_f32, pm_i64, num_modality=3)
    ep_tr, perm_tr = quant_and_pack_fp8_ep_send(x_ep, shards=4, replicas=2, local_parts=(48, 48))

    monkeypatch.setenv("MAGI2_TILELANG_KERNELS", "1")
    q_sw_tl, s_sw_tl = interleaved_swiglu7_and_fp8_128(x_sw)
    q_nm_tl, s_nm_tl = multimodal_rmsnorm_and_fp8_128(x_nm, nw_f32, pm_i64, num_modality=3)
    ep_tl, perm_tl = quant_and_pack_fp8_ep_send(x_ep, shards=4, replicas=2, local_parts=(48, 48))

    assert perm_tl == perm_tr
    torch.testing.assert_close(s_sw_tl, s_sw_tr, rtol=1e-5, atol=1e-6)
    sw_delta = (q_sw_tl.view(torch.uint8).to(torch.int32) - q_sw_tr.view(torch.uint8).to(torch.int32)).abs()
    assert sw_delta.max().item() <= 1
    assert (sw_delta == 0).float().mean().item() > 0.998

    torch.testing.assert_close(s_nm_tl, s_nm_tr, rtol=1e-5, atol=1e-6)
    nm_delta = (q_nm_tl.view(torch.uint8).to(torch.int32) - q_nm_tr.view(torch.uint8).to(torch.int32)).abs()
    assert nm_delta.max().item() <= 1
    assert (nm_delta == 0).float().mean().item() > 0.998

    assert torch.equal(ep_tl, ep_tr)

    # 3. Ulysses sub-block FP8 packer parity + MUSAGraph capture/replay
    q_4d = torch.randn(193, 8, 3, 128, device=device, dtype=torch.bfloat16)
    k_4d = torch.randn(193, 8, 3, 128, device=device, dtype=torch.bfloat16)
    v_4d = torch.randn(193, 8, 3, 128, device=device, dtype=torch.bfloat16)
    starts = torch.tensor([0, 128], device=device, dtype=torch.int32)
    lens = torch.tensor([128, 65], device=device, dtype=torch.int32)
    send_q_tl = torch.empty((8 * 193, 9, 128), device=device, dtype=torch.float8_e4m3fn)
    send_s_tl = torch.empty((8 * 2, 9), device=device, dtype=torch.float32)
    assert fp8_attn.try_tl_pack_ulysses_bf16_to_fp8_subblocks(
        q_4d, k_4d, v_4d, starts, lens, send_q_tl, send_s_tl
    )

    # Prewarm hist_buf=None specialization outside stream capture, then capture & replay MUSAGraph
    _ = route_topk_token_major_fused(
        logits, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=None
    )
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        w_g, id_g = route_topk_token_major_fused(
            logits, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=None
        )
    logits.mul_(0.9)
    g.replay()
    torch.musa.synchronize()
    w_e, id_e = route_topk_token_major_fused(
        logits, 6, expert_bias=bias, route_norm=True, route_scale=4.9, hist_buf=None
    )
    assert torch.equal(id_g, id_e)
    assert torch.equal(w_g, w_e)


@pytest.mark.parametrize("splits", [(64, 64), (73, 55)])
def test_real_musa_ep2_fp8_moe_dispatch_matches_bf16(tmp_path, splits: tuple[int, ...]):
    if not hasattr(torch, "musa") or not torch.musa.is_available() or torch.musa.device_count() < 2:
        pytest.skip("requires >= 2 MUSA devices")

    import os
    import socket
    import subprocess
    import sys

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    out_file = str(tmp_path / "ep2_moe_res.pt")
    env = dict(os.environ)
    env.pop("VLLM_TARGET_DEVICE", None)
    split_arg = ",".join(str(x) for x in splits)
    proc = subprocess.run(
        [sys.executable, __file__, str(port), split_arg, out_file],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"EP2 subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    res = torch.load(out_file, weights_only=False)
    assert res["cos_exact"] > 0.9999
    assert res["rel_l1_exact"] < 0.005
    assert res["cos"] > 0.98
    assert res["rel_l1"] < 0.08


if __name__ == "__main__":
    import sys

    import torch.multiprocessing as mp

    _port = int(sys.argv[1])
    _splits = tuple(int(x) for x in sys.argv[2].split(","))
    _out_file = sys.argv[3]
    mp.spawn(_ep2_fp8_moe_dispatch_worker, args=(_port, _splits, _out_file), nprocs=2, join=True)
