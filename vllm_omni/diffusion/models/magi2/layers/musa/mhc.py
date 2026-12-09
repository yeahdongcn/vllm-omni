# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Select the MUSA FP32 stream-contraction and fused mHC logits policy for MAGI-2."""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.platforms import current_omni_platform

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler
from ..native.normalization import MultiModalityRMSNorm
from .mega_mhc_ops import (
    is_mate_mega_mhc_enabled,
    mega_mhc_fused_post_pre_multi_mod_op,
    mega_mhc_fused_post_pre_single_mod_op,
    mega_mhc_post_mix_op,
    mega_mhc_pre_multi_mod_op,
    mega_mhc_pre_single_mod_op,
)
from .mhc_logits_fused import (
    MHC_BLOCK_T,
    build_mhc_block_table,
    mhc_logits_fused_multi_mod_split,
    mhc_logits_fused_single_mod_split,
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _is_deterministic_mode() -> bool:
    if os.environ.get("MAGI2_DETERMINISTIC", "0") == "1":
        return True
    inductor = getattr(torch, "_inductor", None)
    cfg = getattr(inductor, "config", None)
    return bool(getattr(cfg, "deterministic", False))


def _is_mega_mhc_device(device: torch.device) -> bool:
    return device.type == "musa"


class MHCHandler(NativeMHCHandler):
    """MUSA mHC handler with fused Sinkhorn and graph-safe fused logits custom ops."""

    def __init__(
        self,
        num_streams: int,
        hidden_size: int,
        *,
        sinkhorn_iterations: int = 20,
        sinkhorn_epsilon: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            num_streams,
            hidden_size,
            sinkhorn_iterations=sinkhorn_iterations,
            sinkhorn_epsilon=sinkhorn_epsilon,
            dtype=dtype,
        )
        self.fp32_stream_contractions = True
        self.fused_sinkhorn = num_streams == 4 and HAS_TRITON
        self.fused_logits = HAS_TRITON and _env_bool("MAGI2_MHC_FUSED_LOGITS", True)

    def compute_logits(
        self,
        flattened: torch.Tensor,
        norm: Any,
        phi_fused: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if flattened.ndim != 2 or flattened.shape[-1] != self.num_streams * self.hidden_size:
            raise ValueError("invalid flattened mHC shape")
        if self.fused_logits:
            fused = self._try_fused_logits(flattened, norm, phi_fused)
            if fused is not None:
                return fused
        return super().compute_logits(flattened, norm, phi_fused)

    def _try_fused_logits(
        self,
        flattened: torch.Tensor,
        norm: Any,
        phi_fused: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (
            not current_omni_platform.is_musa()
            or flattened.device.type != "musa"
            or flattened.dtype is not torch.bfloat16
            or torch.is_grad_enabled()
            or _is_deterministic_mode()
            or (self.num_streams * self.hidden_size) < 16
            or (self.num_streams * self.hidden_size) % 16 != 0
        ):
            return None

        module = getattr(norm, "func", norm)
        if not isinstance(module, MultiModalityRMSNorm) or module.num_patterns != 1:
            return None

        if module.num_modality == 1:
            return mhc_logits_fused_single_mod_split(
                flattened,
                module.weight,
                phi_fused,
                num_streams=self.num_streams,
                hidden=self.hidden_size,
                eps=module.eps,
                out_dtype=self.dtype,
            )

        dispatcher = getattr(norm, "keywords", {}).get("modality_dispatcher", None)
        if dispatcher is None or module.num_modality != getattr(dispatcher, "num_modalities", None):
            return None

        starts = getattr(dispatcher, "mhc_starts", None)
        ends = getattr(dispatcher, "mhc_ends", None)
        mods = getattr(dispatcher, "mhc_mods", None)
        if starts is None or ends is None or mods is None or starts.device != flattened.device:
            if torch.compiler.is_compiling():
                return None
            group_sizes = getattr(dispatcher, "group_size_cpu", None)
            if group_sizes is None or sum(int(v) for v in group_sizes) != flattened.shape[0]:
                return None
            starts, ends, mods = build_mhc_block_table(
                group_sizes,
                block_t=MHC_BLOCK_T,
                device=flattened.device,
            )

        return mhc_logits_fused_multi_mod_split(
            flattened,
            module.weight,
            phi_fused,
            starts,
            ends,
            mods,
            num_modality=module.num_modality,
            num_streams=self.num_streams,
            hidden=self.hidden_size,
            eps=module.eps,
            out_dtype=self.dtype,
        )

    def _resolve_mega_mhc_gate(
        self,
        streams: torch.Tensor,
        mhc_norm: Any,
        modality_dispatcher: Any,
    ) -> tuple[bool, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        if (
            not is_mate_mega_mhc_enabled()
            or not current_omni_platform.is_musa()
            or not _is_mega_mhc_device(streams.device)
            or streams.dtype is not torch.bfloat16
            or torch.is_grad_enabled()
            or _is_deterministic_mode()
            or self.num_streams != 4
            or self.hidden_size < 64
            or self.hidden_size % 64 != 0
            or not isinstance(mhc_norm, MultiModalityRMSNorm)
            or mhc_norm.num_patterns != 1
        ):
            return False, None

        if mhc_norm.num_modality == 1:
            return True, None

        if modality_dispatcher is None or mhc_norm.num_modality != getattr(modality_dispatcher, "num_modalities", None):
            return False, None
        starts = getattr(modality_dispatcher, "mhc_starts", None)
        ends = getattr(modality_dispatcher, "mhc_ends", None)
        mods = getattr(modality_dispatcher, "mhc_mods", None)
        if starts is None or ends is None or mods is None or starts.device != streams.device:
            if torch.compiler.is_compiling():
                return False, None
            group_sizes = getattr(modality_dispatcher, "group_size_cpu", None)
            if group_sizes is None or sum(int(v) for v in group_sizes) != streams.shape[0]:
                return False, None
            starts, ends, mods = build_mhc_block_table(
                group_sizes,
                block_t=MHC_BLOCK_T,
                device=streams.device,
            )
        return True, (starts, ends, mods)

    def try_mega_mhc_pre(
        self,
        streams: torch.Tensor,
        mhc_norm: Any,
        phi_fused: torch.Tensor,
        alpha_pre: torch.Tensor,
        bias_pre: torch.Tensor,
        alpha_post: torch.Tensor,
        bias_post: torch.Tensor,
        alpha_res: torch.Tensor,
        bias_res: torch.Tensor,
        modality_dispatcher: Any,
        *,
        branch_norm: Any | None = None,
    ) -> tuple[MHCTensorTuple, torch.Tensor, bool] | None:
        ok, table = self._resolve_mega_mhc_gate(streams, mhc_norm, modality_dispatcher)
        if not ok:
            return None

        can_fuse_branch_norm = (
            table is None
            and isinstance(branch_norm, MultiModalityRMSNorm)
            and branch_norm.num_modality == 1
            and branch_norm.num_patterns == 1
            and branch_norm.dim == self.hidden_size
            and branch_norm.out_dtype in (None, streams.dtype)
            and self.hidden_size % 128 == 0
        )
        if table is None:
            norm_w_arg = branch_norm.weight if can_fuse_branch_norm else mhc_norm.weight
            branch_eps = float(branch_norm.eps) if can_fuse_branch_norm else 0.0
            post_mix, comb_mix_t, branch_input = mega_mhc_pre_single_mod_op(
                streams,
                mhc_norm.weight,
                phi_fused,
                alpha_pre,
                bias_pre,
                alpha_post,
                bias_post,
                alpha_res,
                bias_res,
                norm_w_arg,
                float(mhc_norm.eps),
                branch_eps,
                float(self.matmul_scale),
                int(self.sinkhorn_iterations),
                float(self.sinkhorn_epsilon),
                bool(can_fuse_branch_norm),
            )
            mega_tag = streams.new_empty((), dtype=torch.float32)
            return (mega_tag, post_mix, comb_mix_t), branch_input, bool(can_fuse_branch_norm)

        starts, ends, mods = table
        post_mix, comb_mix_t, branch_input = mega_mhc_pre_multi_mod_op(
            streams,
            mhc_norm.weight,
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
            float(mhc_norm.eps),
            float(self.matmul_scale),
            int(self.sinkhorn_iterations),
            float(self.sinkhorn_epsilon),
        )
        mega_tag = streams.new_empty((), dtype=torch.float32)
        return (mega_tag, post_mix, comb_mix_t), branch_input, False

    def try_mega_mhc_fused_post_pre(
        self,
        branch_output: torch.Tensor,
        streams: torch.Tensor,
        prev_state: MHCTensorTuple,
        mhc_norm: Any,
        phi_fused: torch.Tensor,
        alpha_pre: torch.Tensor,
        bias_pre: torch.Tensor,
        alpha_post: torch.Tensor,
        bias_post: torch.Tensor,
        alpha_res: torch.Tensor,
        bias_res: torch.Tensor,
        modality_dispatcher: Any,
    ) -> tuple[torch.Tensor, MHCTensorTuple, torch.Tensor] | None:
        if prev_state[0].ndim != 0 or branch_output.dtype is not streams.dtype:
            return None
        ok, table = self._resolve_mega_mhc_gate(streams, mhc_norm, modality_dispatcher)
        if not ok:
            return None
        _, prev_post_mix, prev_comb_mix_t = prev_state
        if table is None:
            new_streams, post_mix, comb_mix_t, branch_input = mega_mhc_fused_post_pre_single_mod_op(
                branch_output,
                streams,
                prev_post_mix,
                prev_comb_mix_t,
                mhc_norm.weight,
                phi_fused,
                alpha_pre,
                bias_pre,
                alpha_post,
                bias_post,
                alpha_res,
                bias_res,
                float(mhc_norm.eps),
                float(self.matmul_scale),
                int(self.sinkhorn_iterations),
                float(self.sinkhorn_epsilon),
            )
        else:
            starts, ends, mods = table
            new_streams, post_mix, comb_mix_t, branch_input = mega_mhc_fused_post_pre_multi_mod_op(
                branch_output,
                streams,
                prev_post_mix,
                prev_comb_mix_t,
                mhc_norm.weight,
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
                float(mhc_norm.eps),
                float(self.matmul_scale),
                int(self.sinkhorn_iterations),
                float(self.sinkhorn_epsilon),
            )
        mega_tag = streams.new_empty((), dtype=torch.float32)
        return new_streams, (mega_tag, post_mix, comb_mix_t), branch_input

    def try_mega_mhc_post_mix(
        self,
        branch_output: torch.Tensor,
        streams: torch.Tensor,
        prev_state: MHCTensorTuple,
        mhc_norm: Any,
        modality_dispatcher: Any,
    ) -> torch.Tensor | None:
        if prev_state[0].ndim != 0 or branch_output.dtype is not streams.dtype:
            return None
        ok, _ = self._resolve_mega_mhc_gate(streams, mhc_norm, modality_dispatcher)
        if not ok:
            return None
        _, post_mix, comb_mix_t = prev_state
        return mega_mhc_post_mix_op(branch_output, streams, post_mix, comb_mix_t)


__all__ = ["MHCHandler"]
