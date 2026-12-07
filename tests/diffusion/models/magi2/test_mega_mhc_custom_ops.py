# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Contract, compiler-tracing, and MUSA hardware parity tests for MAGI-2 MATE ``mega_mhc`` custom ops."""

from __future__ import annotations

import types
from collections import Counter

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers.mhc import sinkhorn_knopp
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE, MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.layers.musa import mega_mhc_ops
from vllm_omni.diffusion.models.magi2.layers.musa import mhc as musa_mhc_mod
from vllm_omni.diffusion.models.magi2.layers.musa.mhc import MHCHandler as MusaMHCHandler
from vllm_omni.diffusion.models.magi2.layers.musa.mhc_logits_fused import MHC_BLOCK_T, build_mhc_block_table
from vllm_omni.diffusion.models.magi2.layers.native.mhc import MHCHandler as NativeMHCHandler
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy, Magi2PreviewDataProxyConfig
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig, Magi2PreviewSampler
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _install_reference_mate_stubs(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Install pure-PyTorch reference implementations of MATE ``mega_mhc`` for CPU contract tests."""
    calls: Counter[str] = Counter()

    def _apply_pw(
        source: torch.Tensor,
        pw: torch.Tensor | None,
        offset: float,
        table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        if pw is None:
            return source
        k_dim = source.shape[-1]
        if table is None:
            return source * (pw.reshape(1, k_dim).float() + offset)
        starts, ends, mods = table
        w_all = pw.reshape(-1, k_dim).float() + offset
        out = torch.empty_like(source)
        for s, e, m in zip(starts.tolist(), ends.tolist(), mods.tolist(), strict=True):
            if e > s:
                out[s:e] = source[s:e] * w_all[m]
        return out

    def _mixes(
        source: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        sink_eps: float,
        post_mult: float,
        repeat: int,
        pw: torch.Tensor | None,
        pw_off: float,
        table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_dim = source.shape[-1]
        fn_mat = fn.t() if (fn.shape[1] != k_dim and fn.shape[0] == k_dim) else fn
        weighted = _apply_pw(source, pw, pw_off, table)
        rms = torch.rsqrt(source.square().mean(dim=-1, keepdim=True) + rms_eps)
        mixes = (weighted @ fn_mat.float().t()) * rms
        pre = torch.sigmoid(mixes[:, :4] * hc_scale[0] + hc_base[:4]) + hc_pre_eps
        post = torch.sigmoid(mixes[:, 4:8] * hc_scale[1] + hc_base[4:8]) * post_mult
        comb_logits = mixes[:, 8:].reshape(-1, 4, 4) * hc_scale[2] + hc_base[8:].reshape(4, 4)
        comb = sinkhorn_knopp(comb_logits, repeat, sink_eps)
        return pre, post, comb

    def mhc_pre_fused(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        prenorm_weight: torch.Tensor | None = None,
        prenorm_weight_offset: float = 0.0,
        modality_table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        sinkhorn_mode: str = "matrix_exp",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert sinkhorn_mode == "matrix_exp"
        calls["pre_norm_fused" if norm_weight is not None else "pre_plain"] += 1
        calls["pre_multi" if modality_table is not None else "pre_single"] += 1
        tokens, streams, hidden = residual.shape
        pre, post, comb = _mixes(
            residual.reshape(tokens, streams * hidden).float(),
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            prenorm_weight,
            prenorm_weight_offset,
            modality_table,
        )
        lin = torch.einsum("tm,tmh->th", pre, residual.float()).to(residual.dtype)
        if norm_weight is not None:
            lf = lin.float()
            rstd = torch.rsqrt(lf.square().mean(dim=-1, keepdim=True) + norm_eps)
            lin = (lf * rstd * norm_weight.float()).to(residual.dtype)
        return post.reshape(tokens, streams, 1), comb, lin

    def mhc_post_mix_fused(
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        *,
        num_streams: int = 4,
        block: int | None = None,
    ) -> torch.Tensor:
        del block
        calls["post_mix"] += 1
        acc = torch.einsum("tij,tih->tjh", comb_res_mix.float(), residual.float())
        acc = acc + post_layer_mix.reshape(-1, num_streams, 1).float() * x.float().unsqueeze(1)
        return acc.to(residual.dtype)

    def mhc_fused_post_pre(
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        *,
        num_streams: int = 4,
        rms_eps: float = 0.0,
        hc_pre_eps: float = 0.0,
        hc_sinkhorn_eps: float = 0.0,
        hc_post_mult_value: float = 2.0,
        sinkhorn_repeat: int = 20,
        prenorm_weight: torch.Tensor | None = None,
        prenorm_weight_offset: float = 0.0,
        modality_table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        sinkhorn_mode: str = "matrix_exp",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        calls["post_pre_multi" if modality_table is not None else "post_pre_single"] += 1
        acc = torch.einsum("tij,tih->tjh", comb_res_mix.float(), residual.float())
        acc = acc + post_layer_mix.reshape(-1, num_streams, 1).float() * x.float().unsqueeze(1)
        new_res = acc.to(residual.dtype)
        tokens, streams, hidden = new_res.shape
        pre, post, comb = _mixes(
            new_res.reshape(tokens, streams * hidden).float(),
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            prenorm_weight,
            prenorm_weight_offset,
            modality_table,
        )
        lin = torch.einsum("tm,tmh->th", pre, new_res.float()).to(new_res.dtype)
        return new_res, post.reshape(tokens, streams, 1), comb, lin

    def mhc_logits_fused(
        flattened: torch.Tensor,
        fn: torch.Tensor,
        *,
        rms_eps: float = 1e-6,
        prenorm_weight: torch.Tensor | None = None,
        prenorm_weight_offset: float = 0.0,
        modality_table: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        calls["logits_multi" if modality_table is not None else "logits_single"] += 1
        k_dim = flattened.shape[-1]
        fn_mat = fn.t() if (fn.shape[1] != k_dim and fn.shape[0] == k_dim) else fn
        src = flattened.float()
        weighted = _apply_pw(src, prenorm_weight, prenorm_weight_offset, modality_table)
        rms = torch.rsqrt(src.square().mean(dim=-1, keepdim=True) + rms_eps)
        return (weighted @ fn_mat.float().t()) * rms

    fake_mega = types.SimpleNamespace(
        mhc_fused_post_pre=mhc_fused_post_pre,
        mhc_logits_fused=mhc_logits_fused,
    )
    fake_kern = types.SimpleNamespace(
        mhc_pre_fused=mhc_pre_fused,
        mhc_post_mix_fused=mhc_post_mix_fused,
    )
    monkeypatch.setattr(mega_mhc_ops, "_mate_mega_mhc", fake_mega)
    monkeypatch.setattr(mega_mhc_ops, "_mate_mega_mhc_kernel", fake_kern)
    return calls


@pytest.mark.cpu
def test_mega_mhc_custom_ops_match_asymmetric_native_math_and_trace_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_reference_mate_stubs(monkeypatch)
    assert mega_mhc_ops.has_mate_mega_mhc()
    assert mega_mhc_ops.is_mate_mega_mhc_enabled()

    gen = torch.Generator().manual_seed(42)
    tokens, streams_n, hidden = 18, 4, 128
    streams = (torch.randn(tokens, streams_n, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    branch_out = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    mlp_out = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)

    mhc_norm = MultiModalityRMSNorm(streams_n * hidden, num_modality=1, out_dtype=torch.float32)
    branch_norm = MultiModalityRMSNorm(hidden, num_modality=1)
    with torch.no_grad():
        mhc_norm.weight.copy_(torch.randn(mhc_norm.weight.shape, generator=gen) * 0.1)
        branch_norm.weight.copy_(torch.randn(branch_norm.weight.shape, generator=gen) * 0.1)

    # Deliberately asymmetric residual bias and projection weights to catch any transpose mismatch.
    phi_attn = torch.randn(streams_n * hidden, 24, generator=gen) * 0.05
    phi_mlp = torch.randn(streams_n * hidden, 24, generator=gen) * 0.05
    alpha_pre_a, alpha_post_a, alpha_res_a = torch.tensor([0.8]), torch.tensor([1.1]), torch.tensor([0.9])
    bias_pre_a = torch.randn(4, generator=gen)
    bias_post_a = torch.randn(4, generator=gen)
    bias_res_a = torch.tensor(
        [[2.0, -1.0, 0.5, -0.5], [0.1, 1.5, -0.8, 0.2], [-0.7, 0.4, 1.8, -0.3], [0.3, -0.6, -0.2, 1.4]]
    )
    alpha_pre_m, alpha_post_m, alpha_res_m = torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.85])
    bias_pre_m = torch.randn(4, generator=gen)
    bias_post_m = torch.randn(4, generator=gen)
    bias_res_m = bias_res_a.t().contiguous() * 0.9

    native = NativeMHCHandler(streams_n, hidden)
    native.fp32_stream_contractions = True
    scale = native.matmul_scale

    with torch.no_grad():
        ref_logits_a = native.compute_logits(native.flatten(streams), mhc_norm, phi_attn)
        ref_attn_in = branch_norm(native.apply_pre(streams, (alpha_pre_a, bias_pre_a, ref_logits_a[0])))
        ref_post_a, ref_res_a = native.compute_post_residual(
            (alpha_post_a, bias_post_a, ref_logits_a[1]),
            (alpha_res_a, bias_res_a, ref_logits_a[2]),
            out_dtype=streams.dtype,
        )
        ref_streams_mid = native.hyper_connect(streams, branch_out, ref_post_a, ref_res_a)
        ref_logits_m = native.compute_logits(native.flatten(ref_streams_mid), mhc_norm, phi_mlp)
        ref_mlp_in = native.apply_pre(ref_streams_mid, (alpha_pre_m, bias_pre_m, ref_logits_m[0]))
        ref_post_m, ref_res_m = native.compute_post_residual(
            (alpha_post_m, bias_post_m, ref_logits_m[1]),
            (alpha_res_m, bias_res_m, ref_logits_m[2]),
            out_dtype=streams.dtype,
        )
        ref_streams_out = native.hyper_connect(ref_streams_mid, mlp_out, ref_post_m, ref_res_m)

    def _chain(s: torch.Tensor, b_out: torch.Tensor, m_out: torch.Tensor):
        p_a, c_a_t, a_in = mega_mhc_ops.mega_mhc_pre_single_mod_op(
            s,
            mhc_norm.weight,
            phi_attn,
            alpha_pre_a,
            bias_pre_a,
            alpha_post_a,
            bias_post_a,
            alpha_res_a,
            bias_res_a,
            branch_norm.weight,
            float(mhc_norm.eps),
            float(branch_norm.eps),
            float(scale),
            20,
            1e-12,
            True,
        )
        s_mid, p_m, c_m_t, m_in = mega_mhc_ops.mega_mhc_fused_post_pre_single_mod_op(
            b_out,
            s,
            p_a,
            c_a_t,
            mhc_norm.weight,
            phi_mlp,
            alpha_pre_m,
            bias_pre_m,
            alpha_post_m,
            bias_post_m,
            alpha_res_m,
            bias_res_m,
            float(mhc_norm.eps),
            float(scale),
            20,
            1e-12,
        )
        s_out = mega_mhc_ops.mega_mhc_post_mix_op(m_out, s_mid, p_m, c_m_t)
        return a_in, m_in, s_out

    with torch.no_grad():
        eager_a_in, eager_m_in, eager_s_out = _chain(streams, branch_out, mlp_out)
        compiled_a_in, compiled_m_in, compiled_s_out = torch.compile(_chain, fullgraph=True)(
            streams, branch_out, mlp_out
        )

    torch.testing.assert_close(eager_a_in, ref_attn_in, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(eager_m_in, ref_mlp_in, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(eager_s_out, ref_streams_out, rtol=1e-2, atol=2e-2)
    assert torch.equal(compiled_a_in, eager_a_in)
    assert torch.equal(compiled_m_in, eager_m_in)
    assert torch.equal(compiled_s_out, eager_s_out)

    monkeypatch.setenv("MAGI2_MEGA_MHC", "0")
    assert not mega_mhc_ops.is_mate_mega_mhc_enabled()


@pytest.mark.cpu
def test_branch_pack_cache_skips_storage_during_stream_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    mega_mhc_ops._PACK_CACHE.clear()
    gen = torch.Generator().manual_seed(7)
    phi = torch.randn(256, 24, generator=gen)
    ap, bp = torch.tensor([1.0]), torch.randn(4, generator=gen)
    ao, bo = torch.tensor([1.0]), torch.randn(4, generator=gen)
    ar, br = torch.tensor([1.0]), torch.randn(4, 4, generator=gen)

    monkeypatch.setattr(mega_mhc_ops, "_is_stream_capturing", lambda: True)
    _ = mega_mhc_ops.prepare_mega_mhc_branch_pack(phi, ap, bp, ao, bo, ar, br, 0.0625)
    assert len(mega_mhc_ops._PACK_CACHE) == 0

    monkeypatch.setattr(mega_mhc_ops, "_is_stream_capturing", lambda: False)
    pack1 = mega_mhc_ops.prepare_mega_mhc_branch_pack(phi, ap, bp, ao, bo, ar, br, 0.0625)
    pack2 = mega_mhc_ops.prepare_mega_mhc_branch_pack(phi, ap, bp, ao, bo, ar, br, 0.0625)
    assert len(mega_mhc_ops._PACK_CACHE) == 1
    assert pack1[0] is pack2[0]


@pytest.mark.cpu
def test_mega_mhc_multi_mod_ops_match_asymmetric_native_math_and_trace_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_reference_mate_stubs(monkeypatch)
    gen = torch.Generator().manual_seed(108)
    group_sizes = (19, 0, 14)
    tokens = sum(group_sizes)
    streams_n, hidden = 4, 128

    modality_ids = torch.cat([torch.full((count,), mod, dtype=torch.int32) for mod, count in enumerate(group_sizes)])
    dispatcher = ModalityDispatcher(modality_ids, len(group_sizes))
    starts, ends, mods = build_mhc_block_table(group_sizes, block_t=MHC_BLOCK_T, device=torch.device("cpu"))

    streams = (torch.randn(tokens, streams_n, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    branch_out = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)
    mlp_out = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)

    mhc_norm = MultiModalityRMSNorm(streams_n * hidden, num_modality=3, out_dtype=torch.float32)
    with torch.no_grad():
        mhc_norm.weight.copy_(torch.randn(mhc_norm.weight.shape, generator=gen) * 0.15)

    phi_attn = torch.randn(streams_n * hidden, 24, generator=gen) * 0.05
    phi_mlp = torch.randn(streams_n * hidden, 24, generator=gen) * 0.05
    alpha_pre_a, alpha_post_a, alpha_res_a = torch.tensor([0.85]), torch.tensor([1.05]), torch.tensor([0.95])
    bias_pre_a = torch.randn(4, generator=gen)
    bias_post_a = torch.randn(4, generator=gen)
    bias_res_a = torch.tensor(
        [[1.8, -0.9, 0.4, -0.3], [0.2, 1.4, -0.7, 0.1], [-0.6, 0.3, 1.7, -0.2], [0.4, -0.5, -0.1, 1.3]]
    )
    alpha_pre_m, alpha_post_m, alpha_res_m = torch.tensor([0.75]), torch.tensor([1.15]), torch.tensor([0.9])
    bias_pre_m = torch.randn(4, generator=gen)
    bias_post_m = torch.randn(4, generator=gen)
    bias_res_m = bias_res_a.t().contiguous() * 0.85

    native = NativeMHCHandler(streams_n, hidden)
    native.fp32_stream_contractions = True
    scale = native.matmul_scale

    with torch.no_grad():
        flat0 = native.flatten(streams)
        ref_logits_a = native.compute_logits(flat0, lambda t: mhc_norm(t, dispatcher), phi_attn)
        mate_logits_mm = mega_mhc_ops.mate_mhc_logits_multi_mod(
            flat0, mhc_norm.weight, phi_attn, starts, ends, mods, eps=float(mhc_norm.eps)
        )
        torch.testing.assert_close(
            mate_logits_mm,
            torch.cat((ref_logits_a[0], ref_logits_a[1], ref_logits_a[2].flatten(1)), dim=-1),
            rtol=1e-4,
            atol=1e-4,
        )

        ref_attn_in = native.apply_pre(streams, (alpha_pre_a, bias_pre_a, ref_logits_a[0]))
        ref_post_a, ref_res_a = native.compute_post_residual(
            (alpha_post_a, bias_post_a, ref_logits_a[1]),
            (alpha_res_a, bias_res_a, ref_logits_a[2]),
            out_dtype=streams.dtype,
        )
        ref_streams_mid = native.hyper_connect(streams, branch_out, ref_post_a, ref_res_a)
        ref_logits_m = native.compute_logits(
            native.flatten(ref_streams_mid), lambda t: mhc_norm(t, dispatcher), phi_mlp
        )
        ref_mlp_in = native.apply_pre(ref_streams_mid, (alpha_pre_m, bias_pre_m, ref_logits_m[0]))
        ref_post_m, ref_res_m = native.compute_post_residual(
            (alpha_post_m, bias_post_m, ref_logits_m[1]),
            (alpha_res_m, bias_res_m, ref_logits_m[2]),
            out_dtype=streams.dtype,
        )
        ref_streams_out = native.hyper_connect(ref_streams_mid, mlp_out, ref_post_m, ref_res_m)

    def _chain_mm(
        s: torch.Tensor,
        b_out: torch.Tensor,
        m_out: torch.Tensor,
        st: torch.Tensor,
        en: torch.Tensor,
        md: torch.Tensor,
    ):
        p_a, c_a_t, a_in = mega_mhc_ops.mega_mhc_pre_multi_mod_op(
            s,
            mhc_norm.weight,
            phi_attn,
            st,
            en,
            md,
            alpha_pre_a,
            bias_pre_a,
            alpha_post_a,
            bias_post_a,
            alpha_res_a,
            bias_res_a,
            float(mhc_norm.eps),
            float(scale),
            20,
            1e-12,
        )
        s_mid, p_m, c_m_t, m_in = mega_mhc_ops.mega_mhc_fused_post_pre_multi_mod_op(
            b_out,
            s,
            p_a,
            c_a_t,
            mhc_norm.weight,
            phi_mlp,
            st,
            en,
            md,
            alpha_pre_m,
            bias_pre_m,
            alpha_post_m,
            bias_post_m,
            alpha_res_m,
            bias_res_m,
            float(mhc_norm.eps),
            float(scale),
            20,
            1e-12,
        )
        s_out = mega_mhc_ops.mega_mhc_post_mix_op(m_out, s_mid, p_m, c_m_t)
        return a_in, m_in, s_out

    with torch.no_grad():
        eager_a, eager_m, eager_s = _chain_mm(streams, branch_out, mlp_out, starts, ends, mods)
        comp_a, comp_m, comp_s = torch.compile(_chain_mm, fullgraph=True)(
            streams, branch_out, mlp_out, starts, ends, mods
        )

    assert calls["logits_multi"] == 1
    assert calls["pre_multi"] >= 2
    assert calls["post_pre_multi"] >= 2
    torch.testing.assert_close(eager_a, ref_attn_in, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(eager_m, ref_mlp_in, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(eager_s, ref_streams_out, rtol=1e-2, atol=2e-2)
    assert torch.equal(comp_a, eager_a)
    assert torch.equal(comp_m, eager_m)
    assert torch.equal(comp_s, eager_s)


@pytest.mark.cpu
def test_magi2_transformer_layer_and_magi_compiler_wire_mega_mhc_without_extra_splits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    calls = _install_reference_mate_stubs(monkeypatch)
    monkeypatch.setattr(current_omni_platform, "is_musa", lambda: True)
    monkeypatch.setattr(musa_mhc_mod, "_is_mega_mhc_device", lambda _dev: True)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)

    def _build_musa_stub_model(seed: int = 71) -> Magi2PreviewTransformer:
        cfg = Magi2PreviewConfig(
            num_layers=2,
            hidden_size=256,
            head_dim=64,
            num_query_groups=4,
            video_in_channels=16,
            audio_in_channels=16,
            text_in_channels=32,
            intermediate_factor=2.0,
            multimodal_layers=(0,),
            params_dtype=torch.bfloat16,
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
        model = Magi2PreviewTransformer(cfg)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for param in model.parameters():
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.03)
            for module in model.modules():
                if isinstance(module, MultiModalityRMSNorm):
                    module.weight.copy_(torch.randn(module.weight.shape, generator=gen) * 0.05)
                elif isinstance(module, Magi2MultiHeadMoE):
                    spread = (
                        torch.arange(
                            module.router.expert_bias.numel(),
                            device=module.router.expert_bias.device,
                            dtype=module.router.expert_bias.dtype,
                        ).reshape_as(module.router.expert_bias)
                        * 0.25
                    )
                    module.router.expert_bias.copy_(spread)
                    module.router.expert_bias_ema.copy_(spread)
        for layer in model.block.layers:
            layer.mhc_handler = MusaMHCHandler(
                cfg.mhc.num_streams,
                cfg.hidden_size,
                sinkhorn_iterations=cfg.mhc.sinkhorn_iterations,
                sinkhorn_epsilon=cfg.mhc.sinkhorn_epsilon,
            )
        model.eval()
        return model

    def _sample(seed: int, txt_tokens: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return {
            "latent": torch.randn(1, 16, 2, 1, 2, generator=gen, dtype=torch.bfloat16),
            "audio_latent": torch.randn(1, 5, 16, generator=gen, dtype=torch.bfloat16),
            "txt_feat": torch.randn(1, txt_tokens, 32, generator=gen, dtype=torch.bfloat16),
            "null_txt_feat": torch.randn(1, 2, 32, generator=gen, dtype=torch.bfloat16),
        }

    eager_model = _build_musa_stub_model()
    eager_sampler = Magi2PreviewSampler(eager_model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32)))

    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_MEGA_MHC", "0")
        calls.clear()
        step_ref_0 = eager_sampler.prepare_model_input(
            **_sample(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        )
        step_ref_1 = eager_sampler.prepare_model_input(
            **_sample(1, txt_tokens=7), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        )
        out_ref_0 = eager_sampler.forward(step_ref_0)
        out_ref_1 = eager_sampler.forward(step_ref_1)
        assert sum(calls.values()) == 0

        monkeypatch.setenv("MAGI2_MEGA_MHC", "1")
        monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
        _ = eager_sampler.forward(step_ref_0)
        assert sum(calls.values()) == 0
        monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)

        calls.clear()
        out_mega_0 = eager_sampler.forward(step_ref_0)
        assert calls["pre_multi"] == 1
        assert calls["pre_single"] == 1
        assert calls["pre_norm_fused"] == 1
        assert calls["pre_plain"] == 1
        assert calls["post_pre_multi"] == 1
        assert calls["post_pre_single"] == 1
        assert calls["post_mix"] == 2
        out_mega_1 = eager_sampler.forward(step_ref_1)

    # Default CFGConfig amplifies (cond - uncond) by 5x on video and 7x on audio.
    torch.testing.assert_close(out_mega_0[0], out_ref_0[0], rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_mega_0[1], out_ref_0[1], rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_mega_1[0], out_ref_1[0], rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_mega_1[1], out_ref_1[1], rtol=3e-2, atol=3e-2)

    try:
        import magi_compiler  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return

    from magi_compiler.utils import compilation_counter

    from vllm_omni.diffusion.models.magi2.magi_compile_boundaries import install_layer_boundary_ops
    from vllm_omni.diffusion.models.magi2.magi_compile_integration import (
        Magi2CompilerSettings,
        _build_offloaded_layer_slice,
        maybe_compile_magi2_transformer,
    )

    regional_model = _build_musa_stub_model()
    regional_sampler = Magi2PreviewSampler(
        regional_model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32))
    )
    regional_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_mega_regional"),
    )
    torch._dynamo.reset()
    assert maybe_compile_magi2_transformer(regional_model, settings=regional_settings, dynamic=True)
    step_reg_0 = regional_sampler.prepare_model_input(
        **_sample(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
    )
    step_reg_1 = regional_sampler.prepare_model_input(
        **_sample(1, txt_tokens=7), t=torch.tensor([450.0]), cfg_config=CFGConfig()
    )
    calls.clear()
    with torch.inference_mode():
        reg_out_0 = regional_sampler.forward(step_reg_0)
        reg_out_1 = regional_sampler.forward(step_reg_1)
    assert calls["pre_multi"] >= 2 and calls["pre_single"] >= 2
    assert calls["post_pre_multi"] >= 2 and calls["post_pre_single"] >= 2
    assert calls["post_mix"] >= 4
    torch.testing.assert_close(reg_out_0[0], out_mega_0[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(reg_out_0[1], out_mega_0[1], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(reg_out_1[0], out_mega_1[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(reg_out_1[1], out_mega_1[1], rtol=1e-2, atol=1e-2)

    block_model = _build_musa_stub_model()
    block_sampler = Magi2PreviewSampler(block_model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32)))
    for layer in block_model.block.layers:
        install_layer_boundary_ops(layer)
    block_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_mega_whole_block"),
    )
    compiled_slice = _build_offloaded_layer_slice(
        list(block_model.block.layers),
        block_settings,
        permute_io=True,
        enable_cpu_offload=False,
    )
    block_model.block.forward = compiled_slice.forward  # type: ignore[method-assign]
    step_blk_0 = block_sampler.prepare_model_input(
        **_sample(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
    )
    step_blk_1 = block_sampler.prepare_model_input(
        **_sample(1, txt_tokens=7), t=torch.tensor([450.0]), cfg_config=CFGConfig()
    )
    torch._dynamo.reset()
    pw_before = compilation_counter.num_piecewise_graphs_seen
    cap_before = compilation_counter.num_piecewise_capturable_graphs_seen
    with torch.inference_mode():
        blk_out_0 = block_sampler.forward(step_blk_0)
        pw_after_first = compilation_counter.num_piecewise_graphs_seen
        cap_after_first = compilation_counter.num_piecewise_capturable_graphs_seen
        blk_out_1 = block_sampler.forward(step_blk_1)

    pw_delta = pw_after_first - pw_before
    cap_delta = cap_after_first - cap_before
    passes = pw_delta // 7
    assert passes >= 1 and pw_delta == 7 * passes
    assert cap_delta == 4 * passes
    assert compilation_counter.num_piecewise_graphs_seen == pw_after_first
    assert compilation_counter.num_piecewise_capturable_graphs_seen == cap_after_first
    torch.testing.assert_close(blk_out_0[0], out_mega_0[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(blk_out_0[1], out_mega_0[1], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(blk_out_1[0], out_mega_1[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(blk_out_1[1], out_mega_1[1], rtol=1e-2, atol=1e-2)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_magi2_mega_mhc_layer_and_compiler_parity(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        pytest.skip("requires a MUSA device")
    if not mega_mhc_ops.has_mate_mega_mhc():
        pytest.skip("requires mate.mega_mhc")

    cfg = Magi2PreviewConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=4,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        intermediate_factor=2.0,
        multimodal_layers=(0,),
        params_dtype=torch.bfloat16,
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
    model = Magi2PreviewTransformer(cfg).to("musa")
    gen = torch.Generator(device="cpu").manual_seed(29)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen).to(device="musa", dtype=param.dtype) * 0.03)
        for module in model.modules():
            if isinstance(module, MultiModalityRMSNorm):
                module.weight.copy_(torch.randn(module.weight.shape, generator=gen).to("musa") * 0.05)
            elif isinstance(module, Magi2MultiHeadMoE):
                spread = (
                    torch.arange(
                        module.router.expert_bias.numel(),
                        device=module.router.expert_bias.device,
                        dtype=module.router.expert_bias.dtype,
                    ).reshape_as(module.router.expert_bias)
                    * 0.25
                )
                module.router.expert_bias.copy_(spread)
                module.router.expert_bias_ema.copy_(spread)
    model.eval()
    assert isinstance(model.block.layers[0].mhc_handler, MusaMHCHandler)

    sampler = Magi2PreviewSampler(model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32)))
    sample = {
        "latent": torch.randn(1, 16, 2, 1, 2, generator=gen, device="cpu").to("musa", dtype=torch.bfloat16),
        "audio_latent": torch.randn(1, 5, 16, generator=gen, device="cpu").to("musa", dtype=torch.bfloat16),
        "txt_feat": torch.randn(1, 4, 32, generator=gen, device="cpu").to("musa", dtype=torch.bfloat16),
        "null_txt_feat": torch.randn(1, 2, 32, generator=gen, device="cpu").to("musa", dtype=torch.bfloat16),
    }

    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_MEGA_MHC", "0")
        step_ref = sampler.prepare_model_input(**sample, t=torch.tensor([900.0], device="musa"), cfg_config=CFGConfig())
        out_ref = sampler.forward(step_ref)

        monkeypatch.setenv("MAGI2_MEGA_MHC", "1")
        step_mega = sampler.prepare_model_input(
            **sample, t=torch.tensor([900.0], device="musa"), cfg_config=CFGConfig()
        )
        out_mega_eager = sampler.forward(step_mega)

    torch.testing.assert_close(out_mega_eager[0], out_ref[0], rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_mega_eager[1], out_ref[1], rtol=3e-2, atol=3e-2)

    from vllm_omni.diffusion.models.magi2.magi_compile_integration import (
        Magi2CompilerSettings,
        maybe_compile_magi2_transformer,
    )

    try:
        import magi_compiler  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return

    monkeypatch.setenv("MAGI2_MEGA_MHC", "1")
    full_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="FULL",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_mega_mhc_full"),
    )
    assert maybe_compile_magi2_transformer(model, settings=full_settings, dynamic=False)
    with torch.inference_mode():
        # Warmup + capture + replay
        _ = sampler.forward(step_mega)
        out_full_1 = sampler.forward(step_mega)
        out_full_2 = sampler.forward(step_mega)
    assert torch.equal(out_full_1[0], out_full_2[0])
    assert torch.equal(out_full_1[1], out_full_2[1])
    torch.testing.assert_close(out_full_2[0], out_mega_eager[0], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out_full_2[1], out_mega_eager[1], rtol=2e-2, atol=2e-2)
