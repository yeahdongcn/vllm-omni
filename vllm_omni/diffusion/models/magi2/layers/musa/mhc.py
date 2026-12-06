# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Select the MUSA FP32 stream-contraction and fused mHC logits policy for MAGI-2."""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.platforms import current_omni_platform

from ..native.mhc import MHCHandler as NativeMHCHandler
from ..native.normalization import MultiModalityRMSNorm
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
            or os.environ.get("MAGI2_DETERMINISTIC", "0") == "1"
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


__all__ = ["MHCHandler"]
