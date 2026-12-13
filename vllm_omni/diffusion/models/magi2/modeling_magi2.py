# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native MAGI-2 Preview diffusion transformer.

The architecture and mHC/MoE equations are adapted from SandAI's Apache-2.0
MAGI-2 Preview implementation.  This modified vLLM-Omni version removes the
external ``inference`` package, MagiCompiler, and SandAI process manager while
preserving the released checkpoint module names and tensor layouts.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable
from enum import IntEnum
from functools import partial
from typing import Any, NamedTuple

import torch
import torch.nn as nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.utils.torch_utils import add_stored_gemm_outputs
from vllm_omni.platforms import current_omni_platform

from .attention import Magi2PackedAttentionKernel, VarlenHandler
from .common_layers import (
    ElementWiseFourierEmbed,
    Magi2GroupedLinear,
    MHCTensorTuple,
    ModalityDispatcher,
    make_grouped_linear,
    swiglu7,
)
from .configuration_magi2 import Magi2PreviewConfig
from .fp8_block128 import (
    FP8_BLOCK_SIZE,
    copy_fp8_bytes_,
    dequantize_fp8_block128,
    fp8_block128_dense_mlp_grouped,
    fp8_block128_dense_mlp_single,
    fp8_block128_moe_input_proj,
    fp8_block128_moe_norm_input_proj,
    fp8_block128_shared_experts_tail,
)
from .layers import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
    MHCHandler,
    MultiModalityRMSNorm,
    apply_rotary_emb,
)
from .parallel import (
    Magi2SequenceDispatcher,
    get_magi2_ep_replicas,
    get_magi2_ep_split_indices,
    get_magi2_expert_parallel_config,
    get_magi2_ulysses_group,
    pack_ulysses_head_shards,
)


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


class Magi2Attention(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        num_modality: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_modality = num_modality
        self.head_dim = config.head_dim
        global_q_size = config.num_heads_q * self.head_dim
        global_kv_size = config.num_heads_kv * self.head_dim

        fp8_linear = config.fp8_config.enabled and config.fp8_config.runtime_fp8_grouped_linear
        self.pre_norm = MultiModalityRMSNorm(
            config.hidden_size,
            num_modality=num_modality,
        )
        self.linear_g = make_grouped_linear(
            config.hidden_size,
            config.num_heads_q,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            fp8_block128=False,
        )
        self.linear_qkv = make_grouped_linear(
            config.hidden_size,
            global_q_size + 2 * global_kv_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            qkv_splits=(global_q_size, global_kv_size, global_kv_size),
            fp8_block128=fp8_linear,
        )
        self.linear_proj = make_grouped_linear(
            global_q_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            fp8_block128=fp8_linear,
        )
        self.tp_group = self.linear_qkv.tp_group
        self.num_heads_q = config.num_heads_q // self.tp_group.world_size
        self.num_heads_kv = config.num_heads_kv // self.tp_group.world_size
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim
        # On MUSA project() returns Q/K/V as head-shard views of one Ulysses
        # send buffer, so the compiled projection stores them in send order,
        # and output() receives the attention output in the same head shards.
        ulysses_size = get_magi2_ulysses_group().world_size if current_omni_platform.is_musa() else 1
        # ``_validate_native_topology`` and ``scatter_heads_gather_seqlen`` both
        # require the head counts to divide, so no fallback is needed here; a
        # clamped degree would also desync ``head_shard_output`` from ``project()``.
        self.ulysses_head_shards = ulysses_size
        self.sinks = nn.Parameter(torch.empty(config.attention_sink_tokens, self.num_heads_q, dtype=torch.float32))
        if self.tp_group.world_size > 1:
            self.sinks.checkpoint_weight_transform = self._shard_sinks
        self.q_norm = MultiModalityRMSNorm(
            self.head_dim,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        self.k_norm = MultiModalityRMSNorm(
            self.head_dim,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        # MAGI-2's packed CFG sequences, learned sink logits, softcap, and
        # uneven Ulysses splits require a model kernel. Route it through the
        # framework Attention layer so compile/dispatch ownership remains
        # shared while the model kernel owns its specialized communication.
        # On MUSA the kernel returns its Ulysses output as [T, world, H, D]
        # head shards, which the compiled output() gathers in place.
        self.packed_attention = Attention(
            num_heads=self.num_heads_q,
            num_kv_heads=self.num_heads_kv,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=self.head_dim**-0.5,
            qkv_layout="THD",
            skip_sequence_parallel=True,
            disable_kv_quant=True,
            custom_attention=Magi2PackedAttentionKernel(
                config.attention_softcap,
                head_shard_output=self.ulysses_head_shards > 1,
                fp8_enabled=bool(config.fp8_config.enabled),
            ),
        )

    def _shard_sinks(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if tuple(checkpoint_tensor.shape) == tuple(self.sinks.shape):
            return checkpoint_tensor
        expected = (self.config.attention_sink_tokens, self.config.num_heads_q)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(f"attention sinks have shape {tuple(checkpoint_tensor.shape)}, expected {expected}")
        start = self.tp_group.rank * self.num_heads_q
        return checkpoint_tensor[:, start : start + self.num_heads_q]

    def project(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
        *,
        pre_normalized: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = hidden_states if pre_normalized else self.pre_norm(hidden_states, modality_dispatcher)
        gates = self.linear_g(normalized, modality_dispatcher)
        qkv = self.linear_qkv(normalized, modality_dispatcher)
        gates = gates.view(-1, self.num_heads_q, 1)

        inv_perm = getattr(modality_dispatcher, "inv_permute_mapping", None)
        perm_mod = getattr(modality_dispatcher, "permuted_modality_mapping", None)
        if (
            current_omni_platform.is_musa()
            and qkv.device.type == "musa"
            and self.head_dim == 128
            and self.num_heads_q % self.ulysses_head_shards == 0
            and self.num_heads_kv % self.ulysses_head_shards == 0
            and inv_perm is not None
            and 0 <= rope.shape[-1] <= 128
            and rope.shape[-1] % 2 == 0
            and (self.num_modality == 1 or perm_mod is not None)
        ):
            from .layers.musa.fp8_attention_ops import (
                fused_qkv_norm_rope_ulysses_pack,
                is_musa_fused_qkv_pack_enabled,
            )

            if is_musa_fused_qkv_pack_enabled(head_dim=self.head_dim, device=qkv.device):
                mod_map = perm_mod if perm_mod is not None else inv_perm
                q, k, v = fused_qkv_norm_rope_ulysses_pack(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    inv_perm,
                    mod_map,
                    rope,
                    world_size=self.ulysses_head_shards,
                    num_heads_q=self.num_heads_q,
                    num_heads_kv=self.num_heads_kv,
                    num_modality=self.num_modality,
                    eps=self.q_norm.eps,
                )
                if q.dtype != self.config.params_dtype:
                    q = q.to(self.config.params_dtype)
                    k = k.to(self.config.params_dtype)
                    v = v.to(self.config.params_dtype)
                return q, k, v, gates

        q, k, v = torch.split(qkv, (self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(-1, self.num_heads_q, self.head_dim)
        k = k.view(-1, self.num_heads_kv, self.head_dim)
        v = v.view(-1, self.num_heads_kv, self.head_dim)

        q = self.q_norm(q, modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher)
        q = modality_dispatcher.inverse_permute(q).unsqueeze(0)
        k = modality_dispatcher.inverse_permute(k).unsqueeze(0)
        v = modality_dispatcher.inverse_permute(v).unsqueeze(0)
        sin, cos = rope.tensor_split(2, dim=-1)
        # The released implementation normalizes Q/K in fp32, applies RoPE,
        # then converts Q/K/V to the checkpoint dtype at the attention
        # boundary.  This conversion is also required by FlashAttention.
        q = apply_rotary_emb(q, cos, sin).squeeze(0).to(self.config.params_dtype)
        k = apply_rotary_emb(k, cos, sin).squeeze(0).to(self.config.params_dtype)
        v = v.squeeze(0).to(self.config.params_dtype)
        if self.ulysses_head_shards > 1:
            q, k, v = pack_ulysses_head_shards((q, k, v), self.ulysses_head_shards)
        return q, k, v, gates

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        varlen_handler: VarlenHandler,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        return self.packed_attention(
            q,
            k,
            v,
            AttentionMetadata(
                extra={
                    "magi2_varlen": varlen_handler,
                    "magi2_split_sizes": cp_split_sizes,
                    "magi2_sink": self.sinks,
                }
            ),
        )

    def output(
        self,
        attention: torch.Tensor,
        gates: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        if attention.ndim == 4 and attention.shape[1] == self.ulysses_head_shards:
            # [T, world, H, D] head shards from this module's Ulysses group.
            # Only the token count varies between calls; pinning the head layout
            # lets a dynamic-shape compile index the receive buffer with constants.
            torch._check(attention.shape[2] == self.num_heads_q // self.ulysses_head_shards)
            torch._check(attention.shape[3] == self.head_dim)
        else:
            # Only the token count varies between calls; pinning the head count
            # and head size lets a dynamic-shape compile index the attention output
            # with constants.
            torch._check(attention.shape[1:-1].numel() == self.num_heads_q)
            torch._check(attention.shape[-1] == self.head_dim)

        proj = self.linear_proj
        perm_map = getattr(modality_dispatcher, "permute_mapping", None)
        if (
            current_omni_platform.is_musa()
            and attention.device.type == "musa"
            and self.head_dim == 128
            and proj.fp8_block128
            and proj.weight_scale_inv is not None
            and proj.bias is None
            and perm_map is not None
        ):
            from .fp8_block128 import FP8_BLOCK_SIZE
            from .layers.musa.fp8_attention_ops import (
                fp8_attn_output_proj_grouped_op,
                fp8_attn_output_proj_single_op,
                is_musa_fused_attn_output_proj_enabled,
            )

            group_size_i32 = getattr(modality_dispatcher, "group_size", None)
            can_group = proj.num_experts == 1 or (
                group_size_i32 is not None
                and group_size_i32.device == attention.device
                and modality_dispatcher.num_modalities == proj.num_experts
            )
            if can_group and is_musa_fused_attn_output_proj_enabled(
                fp8_block128=True,
                head_dim=self.head_dim,
                device=attention.device,
            ):
                weight_u8 = proj.weight.view(torch.uint8).view(
                    proj.num_experts, proj.local_out_features, proj.local_in_features
                )
                scale = proj.weight_scale_inv.view(
                    proj.num_experts,
                    proj.local_out_features // FP8_BLOCK_SIZE,
                    proj.local_in_features // FP8_BLOCK_SIZE,
                )
                if proj.num_experts == 1:
                    out = fp8_attn_output_proj_single_op(
                        attention,
                        gates,
                        perm_map,
                        weight_u8[0].view(torch.float8_e4m3fn),
                        scale[0],
                        self.ulysses_head_shards,
                    )
                else:
                    assert group_size_i32 is not None
                    out = fp8_attn_output_proj_grouped_op(
                        attention,
                        gates,
                        perm_map,
                        weight_u8.view(torch.float8_e4m3fn),
                        scale,
                        group_size_i32,
                        self.ulysses_head_shards,
                    )
                if proj.parallel_mode == "row" and proj.tp_group.world_size > 1:
                    import torch.distributed as dist

                    dist.all_reduce(out, group=proj.tp_group.group)
                return out if out.dtype == self.config.params_dtype else out.to(self.config.params_dtype)

        output = modality_dispatcher.permute(attention)
        if output.ndim == 4:
            # [T, world, H, D] Ulysses head shards, in head order.
            output = output.flatten(1, 2)
        output = output * torch.sigmoid(gates)
        output = output.reshape(-1, self.q_size).to(self.config.params_dtype)
        return self.linear_proj(output, modality_dispatcher)


class Magi2MLP(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        *,
        num_modality: int,
    ) -> None:
        super().__init__()
        intermediate_size = int(config.hidden_size * config.intermediate_factor * 2 / 3) // 128 * 128
        # Tiny unit-test configurations can be narrower than the release's
        # 128-channel rounding unit while retaining the same formula family.
        if intermediate_size == 0:
            intermediate_size = max(1, int(config.hidden_size * config.intermediate_factor * 2 / 3))
        fp8_linear = config.fp8_config.enabled and config.fp8_config.runtime_fp8_grouped_linear
        self.intermediate_size = intermediate_size
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)
        self.up_gate_proj = make_grouped_linear(
            config.hidden_size,
            2 * intermediate_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            fp8_block128=fp8_linear,
        )
        self.down_proj = make_grouped_linear(
            intermediate_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            fp8_block128=fp8_linear,
        )

    def forward(self, hidden_states: torch.Tensor, dispatcher: ModalityDispatcher) -> torch.Tensor:
        if (
            current_omni_platform.is_musa()
            and hidden_states.device.type == "musa"
            and _env_flag_enabled("MAGI2_FUSED_DENSE_MLP", True)
            and self.up_gate_proj.fp8_block128
            and self.down_proj.fp8_block128
            and self.up_gate_proj.weight_scale_inv is not None
            and self.down_proj.weight_scale_inv is not None
            and self.up_gate_proj.bias is None
            and self.down_proj.bias is None
            and self.up_gate_proj.tp_group.world_size == 1
            and self.down_proj.tp_group.world_size == 1
            and hidden_states.shape[-1] % FP8_BLOCK_SIZE == 0
            and self.intermediate_size % FP8_BLOCK_SIZE == 0
            and self.pre_norm.num_patterns == 1
        ):
            num_mod = self.pre_norm.num_modality
            up_u8 = self.up_gate_proj.weight.view(torch.uint8).view(
                num_mod, self.up_gate_proj.local_out_features, self.up_gate_proj.local_in_features
            )
            up_ws = self.up_gate_proj.weight_scale_inv.view(
                num_mod,
                self.up_gate_proj.local_out_features // FP8_BLOCK_SIZE,
                self.up_gate_proj.local_in_features // FP8_BLOCK_SIZE,
            )
            down_u8 = self.down_proj.weight.view(torch.uint8).view(
                num_mod, self.down_proj.local_out_features, self.down_proj.local_in_features
            )
            down_ws = self.down_proj.weight_scale_inv.view(
                num_mod,
                self.down_proj.local_out_features // FP8_BLOCK_SIZE,
                self.down_proj.local_in_features // FP8_BLOCK_SIZE,
            )
            if num_mod == 1:
                return fp8_block128_dense_mlp_single(
                    hidden_states,
                    self.pre_norm.weight,
                    up_u8[0].view(torch.float8_e4m3fn),
                    up_ws[0],
                    down_u8[0].view(torch.float8_e4m3fn),
                    down_ws[0],
                    eps=self.pre_norm.eps,
                )
            perm_mod = getattr(dispatcher, "permuted_modality_mapping", None)
            group_size = getattr(dispatcher, "group_size", None)
            if (
                perm_mod is not None
                and group_size is not None
                and group_size.device == hidden_states.device
                and dispatcher.num_modalities == num_mod
            ):
                return fp8_block128_dense_mlp_grouped(
                    hidden_states,
                    self.pre_norm.weight,
                    perm_mod,
                    group_size,
                    up_u8.view(torch.float8_e4m3fn),
                    up_ws,
                    down_u8.view(torch.float8_e4m3fn),
                    down_ws,
                    num_modality=num_mod,
                    eps=self.pre_norm.eps,
                )
        hidden_states = self.pre_norm(hidden_states, dispatcher)
        hidden_states = self.up_gate_proj(hidden_states, dispatcher)
        hidden_states = swiglu7(hidden_states)
        return self.down_proj(hidden_states, dispatcher)


_SHARED_EXPERT_STREAMS: dict[int, Any] = {}
_SHARED_EXPERT_EVENTS: dict[int, tuple[Any, Any]] = {}


def _env_flag_enabled(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _is_musa_stream_capturing() -> bool:
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        is_capturing = getattr(musa, "is_current_stream_capturing", None)
        if callable(is_capturing):
            return bool(is_capturing())
    return False


def _get_musa_shared_expert_stream_and_events(device: torch.device) -> tuple[Any, Any, Any] | None:
    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available() or device.type != "musa":
        return None
    idx = musa.current_device() if device.index is None else int(device.index)
    stream = _SHARED_EXPERT_STREAMS.get(idx)
    events = _SHARED_EXPERT_EVENTS.get(idx)
    if stream is None or events is None:
        with musa.device(idx):
            stream = musa.Stream()
            events = (musa.Event(), musa.Event())
        _SHARED_EXPERT_STREAMS[idx] = stream
        _SHARED_EXPERT_EVENTS[idx] = events
    return stream, events[0], events[1]


class Magi2MultiHeadMoELayer(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        moe = config.moe
        fp8_linear = config.fp8_config.enabled and config.fp8_config.runtime_fp8_grouped_linear
        fp8_moe = config.fp8_config.enabled and config.fp8_config.quantize_moe
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=3)
        self.split_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            fp8_block128=fp8_linear,
        )
        self.moe_mlp = Magi2MultiHeadMoE(
            Magi2MultiHeadMoEConfig(
                hidden_size=config.hidden_size,
                num_heads=moe.num_heads,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                expert_intermediate_size=moe.expert_intermediate_size,
                params_dtype=config.params_dtype,
                score_func=moe.score_function,  # type: ignore[arg-type]
                route_norm=moe.normalize_routing_weights,
                route_scale=moe.routing_scale,
                fp8_block128=fp8_moe,
            )
        )
        # Head-EP may shard the MoE heads across a subgroup of the SP ranks, so
        # the SP-ordered token counts need re-indexing into EP rank order before
        # the head dispatch. Resolving it here keeps the counts on the host and
        # spares every MoE forward a size all-gather.
        self._ep_split_indices: tuple[int, ...] | None = None
        self._sp_world_size = 1
        parallel = get_magi2_expert_parallel_config()
        if parallel is not None:
            sp_group = get_magi2_ulysses_group()
            self._sp_world_size = sp_group.world_size
            # MUSA: every GPU pair has its own link, so exchanging the MoE heads
            # over all SP ranks uses more links than exchanging within one
            # head-EP group.  Each owner still receives the same token count.
            if current_omni_platform.is_musa() and get_magi2_ep_replicas(self.moe_mlp.ep_group, sp_group) > 1:
                self.moe_mlp.set_dispatch_group(sp_group)
            self._ep_split_indices = get_magi2_ep_split_indices(self.moe_mlp.dispatch_group, sp_group)
        self.merge_linear = make_grouped_linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            fp8_block128=fp8_linear,
        )
        self.shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.shared_expert_intermediate_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            fp8_block128=fp8_linear,
        )
        self.shared_expert_fc2 = make_grouped_linear(
            moe.shared_expert_intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            fp8_block128=fp8_linear,
        )
        self.modality_specific_shared_expert_fc1 = make_grouped_linear(
            config.hidden_size,
            2 * moe.modality_shared_expert_intermediate_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            fp8_block128=fp8_linear,
        )
        self.modality_specific_shared_expert_fc2 = make_grouped_linear(
            moe.modality_shared_expert_intermediate_size,
            config.hidden_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            fp8_block128=fp8_linear,
        )

    def ep_sequence_split_sizes(self, cp_split_sizes: list[int] | torch.Tensor) -> list[int] | None:
        """Re-index SP-ordered token counts into EP rank order.

        Returns ``None`` when head-EP is inactive or the counts are not a host
        list, which leaves the MoE to discover its own counts collectively.
        """

        if self._ep_split_indices is None or not isinstance(cp_split_sizes, list):
            return None
        if len(cp_split_sizes) != self._sp_world_size:
            raise ValueError("MAGI-2 token counts must be in SP group rank order")
        return [cp_split_sizes[index] for index in self._ep_split_indices]

    def _can_fuse_fp8_input_proj(self, normalized: torch.Tensor, dispatcher: ModalityDispatcher) -> bool:
        if not _env_flag_enabled("MAGI2_FUSED_MOE_INPUT_PROJ", True):
            return False
        if (
            not self.split_linear.fp8_block128
            or not self.shared_expert_fc1.fp8_block128
            or not self.modality_specific_shared_expert_fc1.fp8_block128
        ):
            return False
        if (
            self.split_linear.weight_scale_inv is None
            or self.shared_expert_fc1.weight_scale_inv is None
            or self.modality_specific_shared_expert_fc1.weight_scale_inv is None
        ):
            return False
        if (
            self.split_linear.bias is not None
            or self.shared_expert_fc1.bias is not None
            or self.modality_specific_shared_expert_fc1.bias is not None
        ):
            return False
        if (
            self.split_linear.num_experts != 1
            or self.shared_expert_fc1.num_experts != 1
            or self.modality_specific_shared_expert_fc1.num_experts != dispatcher.num_modalities
        ):
            return False
        group_size = getattr(dispatcher, "group_size", None)
        return group_size is not None and group_size.device == normalized.device

    def _can_fuse_fp8_shared_tail(self, shared_fc1_out: torch.Tensor, dispatcher: ModalityDispatcher) -> bool:
        if not _env_flag_enabled("MAGI2_FUSED_SHARED_EXPERT_ACT_QUANT", True):
            return False
        if not (self.shared_expert_fc2.fp8_block128 and self.modality_specific_shared_expert_fc2.fp8_block128):
            return False
        if (
            self.shared_expert_fc2.weight_scale_inv is None
            or self.modality_specific_shared_expert_fc2.weight_scale_inv is None
            or self.shared_expert_fc2.bias is not None
            or self.modality_specific_shared_expert_fc2.bias is not None
        ):
            return False
        if (
            self.shared_expert_fc2.num_experts != 1
            or self.modality_specific_shared_expert_fc2.num_experts != dispatcher.num_modalities
            or shared_fc1_out.shape[-1] % (2 * FP8_BLOCK_SIZE) != 0
        ):
            return False
        if (
            self.shared_expert_fc2.tp_group.world_size > 1
            or self.modality_specific_shared_expert_fc2.tp_group.world_size > 1
        ):
            return False
        group_size = getattr(dispatcher, "group_size", None)
        return group_size is not None and group_size.device == shared_fc1_out.device

    def _can_overlap_shared_experts(self, tensor: torch.Tensor) -> bool:
        if torch.compiler.is_compiling() or torch.is_grad_enabled():
            return False
        if not (current_omni_platform.is_musa() and tensor.device.type == "musa"):
            return False
        if not (self.moe_mlp.ep_group.world_size > 1 and not self.moe_mlp.ep_group.replicated_sequence):
            return False
        return _env_flag_enabled("MAGI2_OVERLAP_SHARED_EXPERTS", _is_musa_stream_capturing())

    def _shared_experts_from_fc1(
        self,
        shared_fc1_out: torch.Tensor,
        mod_fc1_out: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        if self._can_fuse_fp8_shared_tail(shared_fc1_out, dispatcher):
            mod_fc2 = self.modality_specific_shared_expert_fc2
            assert self.shared_expert_fc2.weight_scale_inv is not None
            assert mod_fc2.weight_scale_inv is not None
            mod_w_u8 = mod_fc2.weight.view(torch.uint8).view(
                mod_fc2.num_experts,
                mod_fc2.local_out_features,
                mod_fc2.local_in_features,
            )
            mod_ws = mod_fc2.weight_scale_inv.view(
                mod_fc2.num_experts,
                mod_fc2.local_out_features // FP8_BLOCK_SIZE,
                mod_fc2.local_in_features // FP8_BLOCK_SIZE,
            )
            shared_down, mod_down = fp8_block128_shared_experts_tail(
                shared_fc1_out,
                mod_fc1_out,
                self.shared_expert_fc2.weight,
                self.shared_expert_fc2.weight_scale_inv,
                mod_w_u8.view(torch.float8_e4m3fn),
                mod_ws,
                dispatcher.group_size,
            )
            return add_stored_gemm_outputs(shared_down, mod_down)
        shared = swiglu7(shared_fc1_out)
        modality = swiglu7(mod_fc1_out)
        return add_stored_gemm_outputs(
            self.shared_expert_fc2(shared),
            self.modality_specific_shared_expert_fc2(modality, dispatcher),
        )

    def _shared_experts(
        self,
        normalized: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        # SwiGLU7 acts on adjacent column pairs, so activating each projection
        # separately keeps both GEMM outputs and the down-projection inputs dense.
        return self._shared_experts_from_fc1(
            self.shared_expert_fc1(normalized),
            self.modality_specific_shared_expert_fc1(normalized, dispatcher),
            dispatcher,
        )

    def route_input(
        self,
        hidden_states: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self.pre_norm(hidden_states, dispatcher)
        return normalized, self.split_linear(normalized)

    def route_input_and_shared_fc1(
        self,
        hidden_states: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        perm_mod = getattr(dispatcher, "permuted_modality_mapping", None)
        if (
            current_omni_platform.is_musa()
            and hidden_states.device.type == "musa"
            and _env_flag_enabled("MAGI2_FUSED_MOE_PRENORM_QUANT", True)
            and self._can_fuse_fp8_input_proj(hidden_states, dispatcher)
            and perm_mod is not None
            and perm_mod.device == hidden_states.device
            and hidden_states.shape[-1] % FP8_BLOCK_SIZE == 0
            and self.pre_norm.num_patterns == 1
        ):
            mod_linear = self.modality_specific_shared_expert_fc1
            assert self.split_linear.weight_scale_inv is not None
            assert self.shared_expert_fc1.weight_scale_inv is not None
            assert mod_linear.weight_scale_inv is not None
            mod_w_u8 = mod_linear.weight.view(torch.uint8).view(
                mod_linear.num_experts,
                mod_linear.local_out_features,
                mod_linear.local_in_features,
            )
            mod_ws = mod_linear.weight_scale_inv.view(
                mod_linear.num_experts,
                mod_linear.local_out_features // FP8_BLOCK_SIZE,
                mod_linear.local_in_features // FP8_BLOCK_SIZE,
            )
            return fp8_block128_moe_norm_input_proj(
                hidden_states,
                self.pre_norm.weight,
                perm_mod,
                self.split_linear.weight,
                self.split_linear.weight_scale_inv,
                self.shared_expert_fc1.weight,
                self.shared_expert_fc1.weight_scale_inv,
                mod_w_u8.view(torch.float8_e4m3fn),
                mod_ws,
                dispatcher.group_size,
                num_modality=self.pre_norm.num_modality,
                eps=self.pre_norm.eps,
            )

        normalized = self.pre_norm(hidden_states, dispatcher)
        if self._can_fuse_fp8_input_proj(normalized, dispatcher):
            mod_linear = self.modality_specific_shared_expert_fc1
            assert self.split_linear.weight_scale_inv is not None
            assert self.shared_expert_fc1.weight_scale_inv is not None
            assert mod_linear.weight_scale_inv is not None
            mod_w_u8 = mod_linear.weight.view(torch.uint8).view(
                mod_linear.num_experts,
                mod_linear.local_out_features,
                mod_linear.local_in_features,
            )
            mod_ws = mod_linear.weight_scale_inv.view(
                mod_linear.num_experts,
                mod_linear.local_out_features // FP8_BLOCK_SIZE,
                mod_linear.local_in_features // FP8_BLOCK_SIZE,
            )
            return fp8_block128_moe_input_proj(
                normalized,
                self.split_linear.weight,
                self.split_linear.weight_scale_inv,
                self.shared_expert_fc1.weight,
                self.shared_expert_fc1.weight_scale_inv,
                mod_w_u8.view(torch.float8_e4m3fn),
                mod_ws,
                dispatcher.group_size,
            )
        return (
            self.split_linear(normalized),
            self.shared_expert_fc1(normalized),
            self.modality_specific_shared_expert_fc1(normalized, dispatcher),
        )

    def run_routed_and_shared(
        self,
        routed_in: torch.Tensor,
        shared_fc1_out: torch.Tensor,
        mod_fc1_out: torch.Tensor,
        dispatcher: ModalityDispatcher,
        ep_split_sizes: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._can_overlap_shared_experts(routed_in):
            sync_ctx = _get_musa_shared_expert_stream_and_events(routed_in.device)
            if sync_ctx is not None:
                shared_stream, fork_event, join_event = sync_ctx
                main_stream = torch.musa.current_stream(routed_in.device)
                fork_event.record(main_stream)
                shared_stream.wait_event(fork_event)
                with torch.musa.stream(shared_stream):
                    shared_out = self._shared_experts_from_fc1(shared_fc1_out, mod_fc1_out, dispatcher)
                shared_fc1_out.record_stream(shared_stream)
                mod_fc1_out.record_stream(shared_stream)
                join_event.record(shared_stream)
                routed_out = self.moe_mlp(routed_in, ep_split_sizes)
                main_stream.wait_event(join_event)
                shared_out.record_stream(main_stream)
                return routed_out, shared_out
        routed_out = self.moe_mlp(routed_in, ep_split_sizes)
        shared_out = self._shared_experts_from_fc1(shared_fc1_out, mod_fc1_out, dispatcher)
        return routed_out, shared_out

    def combine_with_shared(
        self,
        routed: torch.Tensor,
        shared_out: torch.Tensor,
    ) -> torch.Tensor:
        return add_stored_gemm_outputs(
            self.merge_linear(routed),
            shared_out,
        )

    def combine(
        self,
        normalized: torch.Tensor,
        routed: torch.Tensor,
        dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        return self.combine_with_shared(
            routed,
            self._shared_experts(normalized, dispatcher),
        )


class Magi2PreAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.video_embedder = nn.Linear(
            config.video_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.text_embedder = nn.Linear(
            config.text_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.audio_embedder = nn.Linear(
            config.audio_in_channels,
            self.adapter_dim,
            bias=True,
            dtype=torch.float32,
        )
        self.rope = ElementWiseFourierEmbed(config.head_dim, learnable=False)

    def forward(
        self,
        packed: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Every token belongs to exactly one modality, so the three copies
        # below cover the whole buffer.  Embedding in fp32 and rounding each
        # modality once matches the released cast at the block boundary.
        output = torch.empty(
            packed.shape[0],
            self.adapter_dim,
            dtype=self.config.params_dtype,
            device=packed.device,
        )
        for indices, embedder, in_channels in (
            (text_indices, self.text_embedder, self.config.text_in_channels),
            (audio_indices, self.audio_embedder, self.config.audio_in_channels),
            (video_indices, self.video_embedder, self.config.video_in_channels),
        ):
            if indices.numel():
                tokens = packed[:, :in_channels].index_select(0, indices).float()
                output.index_copy_(0, indices, embedder(tokens).to(output.dtype))
        return output


class Magi2PostAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(
            self.adapter_dim,
            config.video_in_channels,
            bias=False,
            dtype=torch.float32,
        )
        self.final_linear_audio = nn.Linear(
            self.adapter_dim,
            config.audio_in_channels,
            bias=False,
            dtype=torch.float32,
        )
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros(
            hidden_states.shape[0],
            self.final_out_dim,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        if video_indices.numel():
            video = self.final_norm_video(hidden_states.index_select(0, video_indices).float())
            video = self.final_linear_video(video).float()
            output[:, : self.config.video_in_channels].index_copy_(0, video_indices, video)
        if audio_indices.numel():
            audio = self.final_norm_audio(hidden_states.index_select(0, audio_indices).float())
            audio = self.final_linear_audio(audio).float()
            output[:, : self.config.audio_in_channels].index_copy_(0, audio_indices, audio)
        return output


class Magi2TransformerLayer(nn.Module):
    def __init__(self, config: Magi2PreviewConfig, layer_index: int) -> None:
        super().__init__()
        num_modality = 3 if layer_index in config.multimodal_layers else 1
        self.config = config
        self.attention = Magi2Attention(config, num_modality=num_modality)
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MultiHeadMoELayer(config)
            self.region_methods = ("_attention_input", "_moe_input", "_moe_output")
        else:
            self.mlp = Magi2MLP(config, num_modality=num_modality)
            self.region_methods = ("_attention_input", "_dense_output")
        self._init_mhc(num_modality)

    def _init_mhc(self, num_modality: int) -> None:
        streams = self.config.mhc.num_streams
        hidden = self.config.hidden_size
        alpha = self.config.mhc.alpha_init
        for branch in ("attn", "mlp"):
            for coefficient in ("pre", "post", "res"):
                self.register_parameter(
                    f"mhc_alpha_{coefficient}_{branch}",
                    nn.Parameter(torch.full((1,), alpha, dtype=torch.float32)),
                )
            self.register_parameter(
                f"mhc_bias_pre_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_post_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_res_{branch}",
                nn.Parameter(torch.empty(streams, streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_phi_fused_{branch}",
                nn.Parameter(
                    torch.empty(
                        streams * hidden,
                        streams + streams + streams * streams,
                        dtype=torch.float32,
                    )
                ),
            )
        self.mhc_norm = MultiModalityRMSNorm(
            streams * hidden,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        self.mhc_handler = MHCHandler(
            streams,
            hidden,
            sinkhorn_iterations=self.config.mhc.sinkhorn_iterations,
            sinkhorn_epsilon=self.config.mhc.sinkhorn_epsilon,
        )

    def _branch_logits(
        self,
        streams: torch.Tensor,
        branch: str,
        dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.mhc_handler.compute_logits(
            self.mhc_handler.flatten(streams),
            partial(self.mhc_norm, modality_dispatcher=dispatcher),
            getattr(self, f"mhc_phi_fused_{branch}"),
        )

    def _branch_input(
        self,
        streams: torch.Tensor,
        branch: str,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        pre_logits, _, _ = logits
        return self.mhc_handler.apply_pre(
            streams,
            (
                getattr(self, f"mhc_alpha_pre_{branch}"),
                getattr(self, f"mhc_bias_pre_{branch}"),
                pre_logits,
            ),
            out_dtype=streams.dtype,
        )

    def _connect(
        self,
        streams: torch.Tensor,
        output: torch.Tensor,
        branch: str,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if modality_dispatcher is not None:
            mega_post = self.mhc_handler.try_mega_mhc_post_mix(
                output,
                streams,
                logits,
                self.mhc_norm,
                modality_dispatcher,
            )
            if mega_post is not None:
                return mega_post
        if logits[0].ndim == 0:
            _, post_mix, comb_mix_t = logits
            post = post_mix.to(streams.dtype)
            residual = comb_mix_t.transpose(-1, -2).to(streams.dtype)
            return self.mhc_handler.hyper_connect(streams, output, post, residual)
        _, post_logits, residual_logits = logits
        post, residual = self.mhc_handler.compute_post_residual(
            (
                getattr(self, f"mhc_alpha_post_{branch}"),
                getattr(self, f"mhc_bias_post_{branch}"),
                post_logits,
            ),
            (
                getattr(self, f"mhc_alpha_res_{branch}"),
                getattr(self, f"mhc_bias_res_{branch}"),
                residual_logits,
            ),
            out_dtype=streams.dtype,
        )
        return self.mhc_handler.hyper_connect(streams, output, post, residual)

    # The layer forward is split into compile regions around the two eager
    # kernels: packed attention and the multi-head MoE.

    def _attention_input(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        streams = hidden_states.reshape(hidden_states.shape[0], self.config.mhc.num_streams, self.config.hidden_size)
        mega_pre = self.mhc_handler.try_mega_mhc_pre(
            streams,
            self.mhc_norm,
            self.mhc_phi_fused_attn,
            self.mhc_alpha_pre_attn,
            self.mhc_bias_pre_attn,
            self.mhc_alpha_post_attn,
            self.mhc_bias_post_attn,
            self.mhc_alpha_res_attn,
            self.mhc_bias_res_attn,
            modality_dispatcher,
            branch_norm=self.attention.pre_norm,
        )
        if mega_pre is not None:
            attention_state, attention_input, pre_normalized = mega_pre
            q, k, v, gates = self.attention.project(
                attention_input,
                rope,
                modality_dispatcher,
                pre_normalized=pre_normalized,
            )
            return streams, attention_state, q, k, v, gates
        attention_logits = self._branch_logits(streams, "attn", modality_dispatcher)
        attention_input = self._branch_input(streams, "attn", attention_logits)
        q, k, v, gates = self.attention.project(attention_input, rope, modality_dispatcher)
        return streams, attention_logits, q, k, v, gates

    def _mlp_input(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor]:
        attention_output = self.attention.output(attention, gates, modality_dispatcher)
        mega_mid = self.mhc_handler.try_mega_mhc_fused_post_pre(
            attention_output,
            streams,
            attention_logits,
            self.mhc_norm,
            self.mhc_phi_fused_mlp,
            self.mhc_alpha_pre_mlp,
            self.mhc_bias_pre_mlp,
            self.mhc_alpha_post_mlp,
            self.mhc_bias_post_mlp,
            self.mhc_alpha_res_mlp,
            self.mhc_bias_res_mlp,
            modality_dispatcher,
        )
        if mega_mid is not None:
            return mega_mid
        streams = self._connect(streams, attention_output, "attn", attention_logits, modality_dispatcher)
        mlp_logits = self._branch_logits(streams, "mlp", modality_dispatcher)
        return streams, mlp_logits, self._branch_input(streams, "mlp", mlp_logits)

    def _dense_output(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        streams, mlp_logits, mlp_input = self._mlp_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        streams = self._connect(
            streams,
            self.mlp(mlp_input, modality_dispatcher),
            "mlp",
            mlp_logits,
            modality_dispatcher,
        )
        return streams.reshape(streams.shape[0], -1)

    def _moe_input(
        self,
        streams: torch.Tensor,
        attention: torch.Tensor,
        gates: torch.Tensor,
        attention_logits: MHCTensorTuple,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor, torch.Tensor, torch.Tensor]:
        streams, mlp_logits, mlp_input = self._mlp_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        assert isinstance(self.mlp, Magi2MultiHeadMoELayer)
        routed, shared_fc1_out, mod_fc1_out = self.mlp.route_input_and_shared_fc1(mlp_input, modality_dispatcher)
        return streams, mlp_logits, routed, shared_fc1_out, mod_fc1_out

    def _moe_output(
        self,
        streams: torch.Tensor,
        mlp_logits: MHCTensorTuple,
        routed: torch.Tensor,
        shared_out: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        assert isinstance(self.mlp, Magi2MultiHeadMoELayer)
        mlp_output = self.mlp.combine_with_shared(routed, shared_out)
        streams = self._connect(streams, mlp_output, "mlp", mlp_logits, modality_dispatcher)
        return streams.reshape(streams.shape[0], -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        streams, attention_logits, q, k, v, gates = self._attention_input(hidden_states, rope, modality_dispatcher)
        attention = self.attention.attend(q, k, v, varlen_handler, cp_split_sizes)
        if not isinstance(self.mlp, Magi2MultiHeadMoELayer):
            return self._dense_output(streams, attention, gates, attention_logits, modality_dispatcher)
        streams, mlp_logits, routed, shared_fc1_out, mod_fc1_out = self._moe_input(
            streams, attention, gates, attention_logits, modality_dispatcher
        )
        routed, shared_out = self.mlp.run_routed_and_shared(
            routed,
            shared_fc1_out,
            mod_fc1_out,
            modality_dispatcher,
            self.mlp.ep_sequence_split_sizes(cp_split_sizes),
        )
        return self._moe_output(streams, mlp_logits, routed, shared_out, modality_dispatcher)


class Magi2TransformerBlock(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(Magi2TransformerLayer(config, index) for index in range(config.num_layers))

    def __iter__(self):
        """Expose checkpoint-nested layers to the layerwise offload backends."""

        return iter(self.layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = modality_dispatcher.permute(hidden_states)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                rope,
                varlen_handler,
                modality_dispatcher,
                cp_split_sizes,
            )
        return modality_dispatcher.inverse_permute(hidden_states)


class _SequenceLayout(NamedTuple):
    """Rope and modality metadata for one rank's packed token layout."""

    rope: torch.Tensor
    modality_dispatcher: ModalityDispatcher
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor


# A rank runs at most one layout per CFG branch.
_MAX_SEQUENCE_LAYOUTS = 2
_INTEGER_VIEWS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _integer_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(_INTEGER_VIEWS[tensor.element_size()]) if tensor.is_floating_point() else tensor


def _same_bits(current: tuple[torch.Tensor, ...], cached: tuple[torch.Tensor, ...]) -> bool:
    """Compare tensors bit for bit with a single device-to-host read."""

    device = current[0].device
    pairs = tuple(zip(current, cached, strict=True))
    if any(
        new.shape != old.shape or new.dtype != old.dtype or new.device != device or old.device != device
        for new, old in pairs
    ):
        return False
    return bool(torch.stack([(_integer_view(new) == _integer_view(old)).all() for new, old in pairs]).all())


def _is_magi2_transformer_layer(_name: str, module: nn.Module) -> bool:
    """Shard one Preview layer at a time under the shared FSDP2/HSDP path."""

    return isinstance(module, Magi2TransformerLayer)


class Magi2PreviewTransformer(nn.Module):
    """Native preview DiT with the released checkpoint hierarchy."""

    # ``block`` is the registered child module containing the repeated
    # layers, exposed as the streamable blocks container for layerwise offload.
    _layerwise_offload_blocks_attrs = ["block"]
    _hsdp_shard_conditions = [_is_magi2_transformer_layer]
    _hsdp_preserve_parameter_dtypes = True
    _EP_SHARDED_SUFFIXES = (
        ".moe_mlp.gate",
        ".moe_mlp.W_gate",
        ".moe_mlp.W_up",
        ".moe_mlp.W_down",
        ".moe_mlp.W_gate_scale_inv",
        ".moe_mlp.W_up_scale_inv",
        ".moe_mlp.W_down_scale_inv",
        ".moe_mlp.router.expert_bias",
        ".moe_mlp.router.expert_bias_ema",
    )

    def __init__(self, config: Magi2PreviewConfig | None = None) -> None:
        super().__init__()
        self.config = config or Magi2PreviewConfig()
        self.config.validate()
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(self.config)
        # SP doubles as MAGI's MoE-head parallel axis. These modules therefore
        # contain different checkpoint slices on each SP rank and must remain
        # rank-local while HSDP shards the replicated parameters around them.
        self._hsdp_ignored_modules = [
            f"block.layers.{index}.mlp.moe_mlp"
            for index, layer in enumerate(self.block.layers)
            if isinstance(layer.mlp, Magi2MultiHeadMoELayer)
        ]
        self._sequence_layouts: OrderedDict[
            tuple[Any, ...], tuple[tuple[torch.Tensor, ...], tuple[Any, ...] | None, _SequenceLayout]
        ] = OrderedDict()

    @property
    def layers(self) -> nn.ModuleList:
        """Expose Preview layers for direct access and compatibility."""

        return self.block.layers

    def compile_regions(self, **compile_kwargs: Any) -> None:
        """Compile the dense compute between the eager attention and MoE kernels."""
        from .magi_compile_integration import maybe_compile_magi2_transformer

        if maybe_compile_magi2_transformer(self, **compile_kwargs):
            return
        self.pre_adapter.forward = torch.compile(self.pre_adapter.forward, **compile_kwargs)
        self.post_adapter.forward = torch.compile(self.post_adapter.forward, **compile_kwargs)
        for layer in self.block.layers:
            for name in layer.region_methods:
                setattr(layer, name, torch.compile(getattr(layer, name), **compile_kwargs))

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dispatcher = Magi2SequenceDispatcher()
        raw_coords, raw_modality = coords_mapping, modality_mapping
        x = dispatcher.dispatch(x)
        coords_mapping = dispatcher.dispatch(coords_mapping)
        modality_mapping = dispatcher.dispatch(modality_mapping)
        if time_token_sequence is not None:
            time_token_sequence = dispatcher.dispatch(time_token_sequence)
        assert dispatcher.split_sizes is not None
        cp_split_sizes = dispatcher.split_sizes

        rope, modality_dispatcher, video_indices, audio_indices, text_indices = self._sequence_layout(
            coords_mapping,
            modality_mapping,
            raw_inputs=(raw_coords, raw_modality, dispatcher.group.rank, tuple(cp_split_sizes)),
        )

        hidden_states = self.pre_adapter(x, video_indices, audio_indices, text_indices)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            hidden_states[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(hidden_states.dtype)
        hidden_states = self.block(
            hidden_states,
            rope,
            varlen_handler,
            modality_dispatcher,
            cp_split_sizes,
        )
        output = self.post_adapter(hidden_states, video_indices, audio_indices)
        return dispatcher.undispatch(output)

    def _sequence_layout(
        self,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        *,
        raw_inputs: tuple[torch.Tensor, torch.Tensor, int, tuple[int, ...]] | None = None,
    ) -> _SequenceLayout:
        """Return the rope and modality metadata for this rank's tokens.

        The packed coordinates and modalities stay fixed within a request, so
        forwards without autograd reuse the metadata while this rank's
        coordinates, modalities and rope bands are unchanged.
        """
        import weakref

        if torch.is_grad_enabled():
            return self._build_sequence_layout(coords_mapping, modality_mapping)
        bands = self.pre_adapter.rope.bands
        inputs = (coords_mapping, modality_mapping, bands)
        # Inference-mode tensors are only handed back to inference-mode forwards.
        key = (
            torch.is_inference_mode_enabled(),
            coords_mapping.device,
            coords_mapping.dtype,
            tuple(coords_mapping.shape),
            modality_mapping.dtype,
            tuple(modality_mapping.shape),
        )

        def _make_identity_guard() -> tuple[Any, ...] | None:
            if raw_inputs is None:
                return None
            raw_c, raw_m, sp_rank, split_tuple = raw_inputs
            pack_tok_c = getattr(raw_c, "_magi2_static_pack_token", None)
            pack_tok_m = getattr(raw_m, "_magi2_static_pack_token", None)
            has_pack_tok = pack_tok_c is not None and pack_tok_c is pack_tok_m
            if (raw_c.is_inference() or raw_m.is_inference()) and not has_pack_tok:
                return None
            ver_c = None if raw_c.is_inference() else raw_c._version
            ver_m = None if raw_m.is_inference() else raw_m._version
            ver_b = None if bands.is_inference() else bands._version
            return (
                weakref.ref(raw_c),
                ver_c,
                weakref.ref(raw_m),
                ver_m,
                weakref.ref(bands),
                ver_b,
                pack_tok_c,
                sp_rank,
                split_tuple,
            )

        def _matches_identity_guard(guard: tuple[Any, ...] | None) -> bool:
            if guard is None or raw_inputs is None:
                return False
            raw_c, raw_m, sp_rank, split_tuple = raw_inputs
            c_ref, ver_c, m_ref, ver_m, b_ref, ver_b, pack_tok, g_rank, g_splits = guard
            if c_ref() is not raw_c or m_ref() is not raw_m or b_ref() is not bands:
                return False
            if g_rank != sp_rank or g_splits != split_tuple:
                return False
            if getattr(raw_c, "_magi2_static_pack_token", None) is not pack_tok:
                return False
            cur_vc = None if raw_c.is_inference() else raw_c._version
            cur_vm = None if raw_m.is_inference() else raw_m._version
            cur_vb = None if bands.is_inference() else bands._version
            return cur_vc == ver_c and cur_vm == ver_m and cur_vb == ver_b

        cached = self._sequence_layouts.get(key)
        if cached is not None:
            cached_clones, cached_guard, cached_layout = cached
            if _matches_identity_guard(cached_guard):
                self._sequence_layouts.move_to_end(key)
                return cached_layout
            if _same_bits(inputs, cached_clones):
                self._sequence_layouts[key] = (cached_clones, _make_identity_guard(), cached_layout)
                self._sequence_layouts.move_to_end(key)
                return cached_layout
        layout = self._build_sequence_layout(coords_mapping, modality_mapping)
        self._sequence_layouts[key] = (
            tuple(tensor.detach().clone() for tensor in inputs),
            _make_identity_guard(),
            layout,
        )
        self._sequence_layouts.move_to_end(key)
        while len(self._sequence_layouts) > _MAX_SEQUENCE_LAYOUTS:
            self._sequence_layouts.popitem(last=False)
        return layout

    def _apply(self, fn, recurse: bool = True):
        # ``.to()`` does not walk the cached layouts, so drop them rather than
        # keep them on the device the parameters are leaving.
        self._sequence_layouts.clear()
        return super()._apply(fn, recurse=recurse)

    def _build_sequence_layout(self, coords_mapping: torch.Tensor, modality_mapping: torch.Tensor) -> _SequenceLayout:
        rope = self.pre_adapter.rope(coords_mapping)
        time_mask = modality_mapping == int(Modality.TIME)
        modality_mapping = torch.where(time_mask, int(Modality.TEXT), modality_mapping)
        return _SequenceLayout(
            rope=rope,
            modality_dispatcher=ModalityDispatcher(modality_mapping, 3),
            video_indices=torch.nonzero(modality_mapping == int(Modality.VIDEO)).flatten(),
            audio_indices=torch.nonzero(modality_mapping == int(Modality.AUDIO)).flatten(),
            text_indices=torch.nonzero(modality_mapping == int(Modality.TEXT)).flatten(),
        )

    def _moe_for_weight(
        self,
        name: str,
        modules_by_name: dict[str, nn.Module] | None = None,
    ) -> Magi2MultiHeadMoE | None:
        if ".moe_mlp." not in name:
            return None
        module_name = name.split(".moe_mlp.", 1)[0] + ".moe_mlp"
        lookup = modules_by_name if modules_by_name is not None else dict(self.named_modules())
        module = lookup.get(module_name)
        return module if isinstance(module, Magi2MultiHeadMoE) else None

    def validate_loaded_weights(self, loaded_names: set[str]) -> None:
        """Fail closed when the mmap loader misses a Preview tensor."""

        loaded_names = {name.removeprefix("transformer.") for name in loaded_names}
        loaded_names = {f"block.{name}" if name.startswith("layers.") else name for name in loaded_names}
        expected = {name for name, _ in self.named_parameters()}
        missing = expected - loaded_names
        if missing:
            raise ValueError(f"MAGI-2 Preview mmap loading is missing {len(missing)} weights: {sorted(missing)[:8]}")

    def _grouped_linear_for_weight(
        self,
        name: str,
        modules_by_name: dict[str, nn.Module] | None = None,
    ) -> tuple[Magi2GroupedLinear, str] | None:
        lookup = modules_by_name if modules_by_name is not None else dict(self.named_modules())
        for suffix in (".weight_scale_inv", ".weight"):
            if name.endswith(suffix):
                module_name = name[: -len(suffix)]
                module = lookup.get(module_name)
                if isinstance(module, Magi2GroupedLinear):
                    return module, suffix
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Strictly load and TP/MoE-slice the released or FP8 block-128 Preview checkpoint.

        This is the ordinary loader used by resident and rank-local DLO
        deployments.  DLO+AllGather uses the pipeline's mmap mapping and the
        same per-parameter transforms before orthogonal DP sharding.
        """

        targets = self.state_dict(keep_vars=True)
        modules_by_name = dict(self.named_modules())
        loaded: set[str] = set()
        dequant_linear_on_load = (
            self.config.fp8_config.enabled
            and self.config.fp8_config.checkpoint_has_fp8_grouped_linear
            and not self.config.fp8_config.runtime_fp8_grouped_linear
        )
        pending_dequant_weights: dict[str, torch.Tensor] = {}
        pending_dequant_scales: dict[str, torch.Tensor] = {}

        def _try_finish_dequant_linear(mod_name: str, gl_mod: Magi2GroupedLinear) -> None:
            if mod_name not in pending_dequant_weights or mod_name not in pending_dequant_scales:
                return
            w_fp8 = pending_dequant_weights.pop(mod_name)
            w_scale = pending_dequant_scales.pop(mod_name)
            w_shard = gl_mod.shard_checkpoint_weight(w_fp8)
            s_shard = gl_mod.shard_checkpoint_weight_scale(w_scale)
            target_param = targets[f"{mod_name}.weight"]
            deq = dequantize_fp8_block128(w_shard, s_shard, out_dtype=target_param.dtype)
            if tuple(target_param.shape) != tuple(deq.shape):
                raise ValueError(
                    f"MAGI-2 dequantized weight {mod_name!r} has shape {tuple(deq.shape)}, "
                    f"expected {tuple(target_param.shape)}"
                )
            with torch.no_grad():
                target_param.copy_(deq.to(device=target_param.device, dtype=target_param.dtype))
            loaded.add(f"{mod_name}.weight")

        for raw_name, checkpoint_tensor in weights:
            name = raw_name.removeprefix("transformer.")
            if dequant_linear_on_load:
                gl_info = self._grouped_linear_for_weight(name, modules_by_name)
                if gl_info is not None:
                    gl_mod, suffix = gl_info
                    mod_name = name[: -len(suffix)]
                    if suffix == ".weight" and checkpoint_tensor.dtype == torch.float8_e4m3fn:
                        pending_dequant_weights[mod_name] = checkpoint_tensor
                        _try_finish_dequant_linear(mod_name, gl_mod)
                        continue
                    if suffix == ".weight_scale_inv":
                        pending_dequant_scales[mod_name] = checkpoint_tensor
                        _try_finish_dequant_linear(mod_name, gl_mod)
                        continue

            if name not in targets:
                raise ValueError(f"unexpected MAGI-2 preview checkpoint weight {raw_name!r}")
            target = targets[name]
            checkpoint_transform = getattr(target, "checkpoint_weight_transform", None)
            moe = self._moe_for_weight(name, modules_by_name)
            if callable(checkpoint_transform):
                checkpoint_tensor = checkpoint_transform(checkpoint_tensor)
            elif moe is not None and name.endswith(self._EP_SHARDED_SUFFIXES):
                checkpoint_tensor = moe.ep_slice(checkpoint_tensor)
            if tuple(target.shape) != tuple(checkpoint_tensor.shape):
                raise ValueError(
                    f"MAGI-2 weight {name!r} has shape {tuple(checkpoint_tensor.shape)}, expected {tuple(target.shape)}"
                )
            with torch.no_grad():
                if target.dtype == torch.float8_e4m3fn and checkpoint_tensor.dtype == torch.float8_e4m3fn:
                    src_u8 = checkpoint_tensor.view(torch.uint8).to(device=target.device)
                    copy_fp8_bytes_(target, src_u8.view(torch.float8_e4m3fn))
                else:
                    target.copy_(checkpoint_tensor.to(device=target.device, dtype=target.dtype))
            loaded.add(name)

        if pending_dequant_weights or pending_dequant_scales:
            unpaired = sorted(set(pending_dequant_weights) ^ set(pending_dequant_scales))
            raise ValueError(f"MAGI-2 FP8 GroupedLinear dequantization has unpaired tensors: {unpaired[:8]}")

        if (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower() != "main":
            for module_name, module in self.named_modules():
                if not isinstance(module, Magi2MultiHeadMoE):
                    continue
                module.router.expert_bias.copy_(module.router.expert_bias_ema)
                loaded.add(f"{module_name}.router.expert_bias")

        for module in self.modules():
            if isinstance(module, Magi2MultiHeadMoE):
                module.prepare_bf16_weights()

        missing = set(targets) - loaded
        if missing:
            raise ValueError(f"MAGI-2 preview checkpoint is missing {len(missing)} weights: {sorted(missing)[:8]}")
        return loaded


__all__ = [
    "Magi2PreviewTransformer",
    "Modality",
    "VarlenHandler",
]
