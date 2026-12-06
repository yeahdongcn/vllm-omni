# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Checkpoint-compatible MAGI-2 rotary layout."""

from __future__ import annotations

import torch


def rotate_half(x: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
) -> torch.Tensor:
    """Apply the released element-wise RoPE layout to ``[...,H,D]``."""

    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"RoPE dimension {rotary_dim} exceeds head dimension {x.shape[-1]}")
    if interleaved:
        cos_e = cos.unsqueeze(-2).repeat_interleave(2, dim=-1)
        sin_e = sin.unsqueeze(-2).repeat_interleave(2, dim=-1)
        rotated = x[..., :rotary_dim] * cos_e + rotate_half(x[..., :rotary_dim], interleaved) * sin_e
    else:
        x1, x2 = x[..., :rotary_dim].chunk(2, dim=-1)
        c = cos.unsqueeze(-2)
        s = sin.unsqueeze(-2)
        rotated = torch.cat((x1 * c + (-x2) * s, x2 * c + x1 * s), dim=-1)
    if rotary_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)
