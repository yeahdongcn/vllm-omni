# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit, compiler-tracing, MUSAGraph, and hardware parity tests for MAGI-2 FP8 Ulysses attention & fused ops."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler, ulysses_packed_attention_with_sink
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.fp8_block128 import Magi2Fp8Block128Config
from vllm_omni.diffusion.models.magi2.layers.musa import fp8_attention_ops as fp8_attn
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2Attention
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup, _packed_head_shards, balanced_split_sizes

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _make_modality_dispatcher(tokens: int, num_modality: int, seed: int, device: str = "cpu") -> ModalityDispatcher:
    gen = torch.Generator().manual_seed(seed)
    if num_modality == 1:
        mapping = torch.zeros(tokens, dtype=torch.int32)
    else:
        mapping = torch.randint(0, num_modality, (tokens,), generator=gen, dtype=torch.int32)
    return ModalityDispatcher(mapping.to(device), num_modality)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("seqlens", "world_size"),
    [
        ((14808, 14808), 8),
        ((14825, 14791), 8),
        ((385, 271), 4),
        ((128, 256, 130), 2),
    ],
)
def test_fp8_ulysses_block_plan_partitions_tokens_and_subblocks_monotonically(
    seqlens: tuple[int, ...],
    world_size: int,
) -> None:
    total_tokens = sum(seqlens)
    splits = balanced_split_sizes(total_tokens, world_size)
    plans = [
        fp8_attn.get_fp8_ulysses_block_plan(seqlens, splits, r, world_size, torch.device("cpu"))
        for r in range(world_size)
    ]

    expected_blocks = sum((s + 127) // 128 for s in seqlens)
    for r, plan in enumerate(plans):
        assert plan.total_blocks == expected_blocks
        assert int(plan.local_lens.sum().item()) == splits[r]
        starts = plan.local_starts.tolist()
        lens = plan.local_lens.tolist()
        pos = 0
        for st, ln in zip(starts, lens, strict=True):
            assert st == pos and ln > 0 and ln <= 128
            pos += ln
        assert pos == splits[r]

    p0 = plans[0]
    blk_ids = p0.subblock_global_block_id.tolist()
    assert blk_ids == sorted(blk_ids)
    assert len(blk_ids) == sum(p0.subblock_counts_by_rank)
    assert set(blk_ids) == set(range(expected_blocks))
    for b_id in range(expected_blocks):
        first = int(p0.block_first_sub[b_id].item())
        cnt = int(p0.block_num_subs[b_id].item())
        assert cnt >= 1
        assert blk_ids[first : first + cnt] == [b_id] * cnt


@pytest.mark.cpu
@pytest.mark.parametrize("world_size", [1, 4, 8])
@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("rope_dim", [96, 128])
def test_fused_qkv_norm_rope_pack_cpu_fallback_matches_reference(
    world_size: int,
    num_modality: int,
    rope_dim: int,
) -> None:
    gen = torch.Generator().manual_seed(41 + world_size + num_modality + rope_dim)
    tokens = 29
    hq, hkv, d = 8, 8, 128
    qkv = torch.randn(tokens, (hq + 2 * hkv) * d, generator=gen, dtype=torch.bfloat16)
    qw = torch.randn(num_modality * d, generator=gen, dtype=torch.float32) * 0.2
    kw = torch.randn(num_modality * d, generator=gen, dtype=torch.float32) * 0.2
    rope = torch.randn(tokens, rope_dim, generator=gen, dtype=torch.float32)
    disp = _make_modality_dispatcher(tokens, num_modality, seed=77)

    q_v, k_v, v_v = fp8_attn.fused_qkv_norm_rope_ulysses_pack(
        qkv,
        qw,
        kw,
        disp.inv_permute_mapping,
        disp.permuted_modality_mapping,
        rope,
        world_size=world_size,
        num_heads_q=hq,
        num_heads_kv=hkv,
        num_modality=num_modality,
    )
    if world_size > 1:
        assert _packed_head_shards([q_v, k_v, v_v], world_size) is not None
        q_flat, k_flat, v_flat = q_v.flatten(1, 2), k_v.flatten(1, 2), v_v.flatten(1, 2)
    else:
        q_flat, k_flat, v_flat = q_v, k_v, v_v

    q1, q1_k, q1_v = fp8_attn.fused_qkv_norm_rope_ulysses_pack(
        qkv,
        qw,
        kw,
        disp.inv_permute_mapping,
        disp.permuted_modality_mapping,
        rope,
        world_size=1,
        num_heads_q=hq,
        num_heads_kv=hkv,
        num_modality=num_modality,
    )
    assert torch.equal(q_flat, q1)
    assert torch.equal(k_flat, q1_k)
    assert torch.equal(v_flat, q1_v)


@pytest.mark.cpu
@pytest.mark.parametrize("num_modality", [1, 3])
def test_fp8_attn_output_proj_cpu_compiled_matches_eager(num_modality: int) -> None:
    gen = torch.Generator().manual_seed(103 + num_modality)
    tokens = 23
    world_size, hq_local, d = 4, 2, 128
    num_heads = world_size * hq_local
    width = num_heads * d
    attn_4d = torch.randn(tokens, world_size, hq_local, d, generator=gen, dtype=torch.bfloat16)
    gates = torch.randn(tokens, num_heads, 1, generator=gen, dtype=torch.bfloat16)
    disp = _make_modality_dispatcher(tokens, num_modality, seed=88)

    if num_modality == 1:
        w = torch.randn(256, width, generator=gen).clamp(-400, 400).to(torch.float8_e4m3fn)
        ws = torch.rand(256 // 128, width // 128, generator=gen, dtype=torch.float32) * 0.05 + 0.01

        def fn(a: torch.Tensor, g: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
            return fp8_attn.fp8_attn_output_proj_single_op(a, g, pm, w, ws, world_size)

        eager = fn(attn_4d, gates, disp.permute_mapping)
        compiled = torch.compile(fn, fullgraph=True)(attn_4d, gates, disp.permute_mapping)
    else:
        w3 = torch.randn(num_modality, 256, width, generator=gen).clamp(-400, 400).to(torch.float8_e4m3fn)
        ws3 = torch.rand(num_modality, 256 // 128, width // 128, generator=gen, dtype=torch.float32) * 0.05 + 0.01

        def fn_g(a: torch.Tensor, g: torch.Tensor, pm: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
            return fp8_attn.fp8_attn_output_proj_grouped_op(a, g, pm, w3, ws3, gs, world_size)

        eager = fn_g(attn_4d, gates, disp.permute_mapping, disp.group_size)
        compiled = torch.compile(fn_g, fullgraph=True)(attn_4d, gates, disp.permute_mapping, disp.group_size)

    torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("world_size", [1, 8])
@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("rope_dim", [96, 128])
def test_real_musa_fused_project_and_output_match_unfused_and_replay_musa_graph(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    num_modality: int,
    rope_dim: int,
) -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")

    cfg = Magi2PreviewConfig(
        num_layers=1,
        hidden_size=3072,
        head_dim=128,
        num_query_groups=24,
        multimodal_layers=(0,) if num_modality == 3 else (),
        fp8_config=Magi2Fp8Block128Config(enabled=True),
    )
    gen = torch.Generator().manual_seed(2026 + world_size + num_modality + rope_dim)
    module = Magi2Attention(cfg, num_modality=num_modality).to("musa")
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.dtype == torch.float8_e4m3fn:
                rnd = (torch.randn(param.shape, generator=gen) * 40.0).clamp(-400, 400).to(torch.float8_e4m3fn)
                param.view(torch.uint8).copy_(rnd.to("musa").view(torch.uint8))
            elif "scale_inv" in name:
                param.copy_((torch.rand(param.shape, generator=gen, dtype=torch.float32) * 0.02 + 0.005).to("musa"))
            else:
                param.copy_(
                    (torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1).to(
                        device="musa", dtype=param.dtype
                    )
                )
    module.ulysses_head_shards = world_size

    tokens = 259
    hidden = torch.randn(tokens, cfg.hidden_size, generator=gen, dtype=torch.bfloat16).to("musa")
    rope = torch.randn(tokens, rope_dim, generator=gen, dtype=torch.float32).to("musa")
    disp = _make_modality_dispatcher(tokens, num_modality, seed=313, device="musa")

    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_FUSED_QKV_NORM_ROPE_PACK", "0")
        q_ref, k_ref, v_ref, g_ref = module.project(hidden, rope, disp)

        monkeypatch.setenv("MAGI2_FUSED_QKV_NORM_ROPE_PACK", "1")
        q_act, k_act, v_act, g_act = module.project(hidden, rope, disp)

        if world_size > 1:
            assert _packed_head_shards([q_act, k_act, v_act], world_size) is not None
        torch.testing.assert_close(q_act, q_ref, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(k_act, k_ref, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(v_act, v_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_act, g_ref, rtol=0, atol=0)

        attn_in = (
            torch.randn(tokens, world_size, cfg.num_heads_q // world_size, 128, generator=gen, dtype=torch.bfloat16).to(
                "musa"
            )
            if world_size > 1
            else torch.randn(tokens, cfg.num_heads_q, 128, generator=gen, dtype=torch.bfloat16).to("musa")
        )
        monkeypatch.setenv("MAGI2_FUSED_ATTN_OUTPUT_PROJ", "0")
        out_ref = module.output(attn_in, g_ref, disp)

        monkeypatch.setenv("MAGI2_FUSED_ATTN_OUTPUT_PROJ", "1")
        out_act = module.output(attn_in, g_act, disp)
        cos = torch.nn.functional.cosine_similarity(out_act.float().flatten(), out_ref.float().flatten(), dim=0).item()
        rel_l1 = ((out_act.float() - out_ref.float()).abs().sum() / out_ref.float().abs().sum().clamp_min(1e-8)).item()
        assert cos > 0.9995, f"cosine {cos} <= 0.9995"
        assert rel_l1 < 0.015, f"rel_l1 {rel_l1} >= 0.015"

        # Verify MUSAGraph capture & replay on fused output projection
        static_out = torch.empty_like(out_act)
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            static_out.copy_(module.output(attn_in, g_act, disp))
        static_out.zero_()
        g.replay()
        torch.musa.synchronize()
        assert torch.equal(static_out, out_act)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("seqlens", [(512, 512), (385, 271)])
def test_real_musa_fp8_sage_varlen_ulysses_w1_matches_bf16_fa3(
    monkeypatch: pytest.MonkeyPatch,
    seqlens: tuple[int, ...],
) -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires a MUSA device")
    if not fp8_attn.has_mate_fp8_sage_varlen():
        pytest.skip("requires mate.sage_attn_quantized_varlen")

    total = sum(seqlens)
    heads, dim = 4, 128
    gen = torch.Generator().manual_seed(909 + total)
    q = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to("musa")
    k = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to("musa")
    v = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to("musa")
    sink = torch.randn(1, heads, generator=gen, dtype=torch.float32).to("musa")
    cu = torch.tensor([0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))], device="musa", dtype=torch.int32)
    varlen = VarlenHandler(cu, cu, max(seqlens), max(seqlens))
    group = Magi2ParallelGroup(None, 1, 0)

    with torch.inference_mode():
        monkeypatch.setenv("MAGI2_FP8_ATTENTION", "0")
        ref = ulysses_packed_attention_with_sink(q, k, v, varlen, [total], sink=sink, group=group, fp8_enabled=True)
        monkeypatch.setenv("MAGI2_FP8_ATTENTION", "1")
        got = ulysses_packed_attention_with_sink(q, k, v, varlen, [total], sink=sink, group=group, fp8_enabled=True)

    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.996


def _sp2_fp8_ulysses_worker(rank: int, port: int, seqlens: tuple[int, ...], out_path: str) -> None:
    import os

    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.musa.set_device(rank)
    dist.init_process_group(backend="mccl", rank=rank, world_size=2)
    try:
        total = sum(seqlens)
        heads, dim = 4, 128
        gen = torch.Generator().manual_seed(777)
        q_all = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to(f"musa:{rank}")
        k_all = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to(f"musa:{rank}")
        v_all = torch.randn(total, heads, dim, generator=gen, dtype=torch.bfloat16).to(f"musa:{rank}")
        sink = torch.randn(1, heads, generator=gen, dtype=torch.float32).to(f"musa:{rank}")

        splits = balanced_split_sizes(total, 2)
        start = sum(splits[:rank])
        end = start + splits[rank]
        q_loc = q_all[start:end].contiguous()
        k_loc = k_all[start:end].contiguous()
        v_loc = v_all[start:end].contiguous()

        cu = torch.tensor(
            [0] + [sum(seqlens[: i + 1]) for i in range(len(seqlens))],
            device=f"musa:{rank}",
            dtype=torch.int32,
        )
        varlen = VarlenHandler(cu, cu, max(seqlens), max(seqlens))
        group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)

        os.environ["MAGI2_FP8_ATTENTION"] = "0"
        ref = ulysses_packed_attention_with_sink(
            q_loc,
            k_loc,
            v_loc,
            varlen,
            splits,
            sink=sink,
            group=group,
            head_shard_output=True,
            fp8_enabled=True,
        )
        os.environ["MAGI2_FP8_ATTENTION"] = "1"
        got = ulysses_packed_attention_with_sink(
            q_loc,
            k_loc,
            v_loc,
            varlen,
            splits,
            sink=sink,
            group=group,
            head_shard_output=True,
            fp8_enabled=True,
        )
        cos = float(torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item())
        if rank == 0:
            torch.save({"cos": cos, "shape": tuple(got.shape)}, out_path)
        assert cos > 0.996, f"rank {rank} cosine {cos} <= 0.996"
    finally:
        dist.destroy_process_group()


@hardware_test(res={"musa": "S5000"}, num_cards=2)
@pytest.mark.parametrize("seqlens", [(512, 512), (385, 271)])
def test_real_musa_sp2_fp8_ulysses_all_to_all_matches_bf16(
    tmp_path,
    seqlens: tuple[int, ...],
) -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available() or torch.musa.device_count() < 2:
        pytest.skip("requires >= 2 MUSA devices")
    if not fp8_attn.has_mate_fp8_sage_varlen():
        pytest.skip("requires mate.sage_attn_quantized_varlen")

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    out_file = str(tmp_path / "sp2_res.pt")
    env = dict(os.environ)
    env.pop("VLLM_TARGET_DEVICE", None)
    seq_arg = ",".join(str(x) for x in seqlens)
    proc = subprocess.run(
        [sys.executable, __file__, str(port), seq_arg, out_file],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"SP2 subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    res = torch.load(out_file, weights_only=False)
    assert res["cos"] > 0.996


if __name__ == "__main__":
    import torch.multiprocessing as mp

    _port = int(sys.argv[1])
    _seqlens = tuple(int(x) for x in sys.argv[2].split(","))
    _out_file = sys.argv[3]
    mp.spawn(_sp2_fp8_ulysses_worker, args=(_port, _seqlens, _out_file), nprocs=2, join=True)
