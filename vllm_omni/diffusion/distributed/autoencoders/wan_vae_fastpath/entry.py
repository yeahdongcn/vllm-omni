# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Wan-family fast path as a :class:`vllm_omni.diffusion.vae_fast_path.VaeFastPath`."""

from __future__ import annotations

import importlib

import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.vae_fast_path import VaeFastPathContext

from .families import find_family
from .install import SPATIAL_LEVEL_ATTR

logger = init_logger(__name__)


def _musa_host_resident_reason(vae: nn.Module, ctx: VaeFastPathContext) -> str | None:
    """Decline a VAE whose parameters are still on the host while the platform is MUSA.

    The installers key their MUSA scope on the parameter device, which is what decides the
    arithmetic, so they behave identically on every platform when called directly. Only the
    engine can see a VAE that is about to run on MUSA with its parameters elsewhere, which is
    the shape a deferred HSDP load leaves them in, and only that configuration is declined here.
    Spatial-shard decode re-enters the installer later, through
    :func:`wan_spatial_shard._bind_pending_spatial_fast_path`, where MUSA declines it anyway.
    """
    platform = ctx.platform
    if platform is None or not platform.is_musa():
        return None
    device = next((p.device for p in vae.parameters()), None)
    if device is None or device.type == "musa":
        return None
    return f"MUSA is validated for device-resident parameters only, not {device.type}"


class WanFamilyVaeFastPath:
    """Every VAE with a registered :class:`~.families.WanVaeFamily`, on CUDA and XPU.

    MUSA installs the single-GPU decoder of a single-frame Conv2d VAE; its other components
    and families decline at install time.
    """

    name = "wan_family"

    def matches(self, vae: nn.Module) -> bool:
        return find_family(vae) is not None

    def supported(self, ctx: VaeFastPathContext) -> bool:
        platform = ctx.platform
        return platform is not None and bool(platform.is_cuda() or platform.is_xpu() or platform.is_musa())

    def install(self, vae: nn.Module, component: str, level: str, ctx: VaeFastPathContext):
        # Resolved through the package at call time, so the installers stay patchable there.
        package = importlib.import_module(__package__)
        musa_reason = _musa_host_resident_reason(vae, ctx)
        if musa_reason is not None:
            logger.info("Wan VAE %s fast path (%s) not installed: %s", component, level, musa_reason)
            return package.WanVaeFastPathReport(level=level, installed=False, reason=musa_reason)
        if component == "decoder":
            # LingBot-World installs its own spatial decoder before registry discovery.
            if (
                getattr(vae, "_vllm_omni_wan_spatial_shard_installed", False)
                and getattr(vae, SPATIAL_LEVEL_ATTR, None) is None
                and not package.is_installed(vae)
            ):
                return package.WanVaeFastPathReport(
                    level=level, installed=False, reason="pipeline owns spatial decoder"
                )
            return package.install_wan_vae_fastpath(vae, level=level)
        if component == "encoder":
            return package.install_wan_vae_encoder_fastpath(vae, level=level)
        raise ValueError(f"unknown VAE component {component!r}")


WAN_FAMILY_FAST_PATH = WanFamilyVaeFastPath()

__all__ = ["WAN_FAMILY_FAST_PATH", "WanFamilyVaeFastPath"]
