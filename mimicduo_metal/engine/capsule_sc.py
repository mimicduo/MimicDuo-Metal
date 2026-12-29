"""Thin adapter re-exporting MotrixGrad Metal <-> MLX analytic capsule self-collision engine."""

from __future__ import annotations

from motrixgrad.g1.capsule_sc import DEFAULT_CAPSULE_BIN, G1MetalCapsuleSC

__all__ = [
    "DEFAULT_CAPSULE_BIN",
    "G1MetalCapsuleSC",
]
