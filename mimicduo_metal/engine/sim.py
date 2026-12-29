"""Thin adapter re-exporting MotrixGrad Metal <-> MLX physics engine APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from motrixgrad.g1.sim import (
    DEFAULT_BAKED,
    G1_FLAG_CON_OVERFLOW,
    G1_FLAG_FAILED,
    G1_FLAG_NONCONV,
    G1_TAPE_BYTES,
    G1ForwardResult,
    G1Kinematics,
    G1MetalSim as _MotrixGradG1MetalSim,
    get_shared_context,
)

from mimicduo_metal.data.constants import DEFAULT_BAKED_MODEL, G1RobotConst


class G1MetalSim(_MotrixGradG1MetalSim):
    """Thin adapter around ``motrixgrad.g1.G1MetalSim`` preserving ``G1RobotConst`` default."""

    def __init__(
        self,
        num_worlds: int | None = None,
        *,
        model_path: str | Path | None = None,
        robot_const: G1RobotConst | None = None,
        **kwargs: Any,
    ):
        resolved_model = Path(model_path).resolve() if model_path is not None else Path(DEFAULT_BAKED_MODEL).resolve()
        rc = robot_const if robot_const is not None else G1RobotConst(resolved_model)
        super().__init__(
            num_worlds,
            model_path=resolved_model,
            robot_const=rc,
            **kwargs,
        )


__all__ = [
    "DEFAULT_BAKED",
    "G1_TAPE_BYTES",
    "G1_FLAG_NONCONV",
    "G1_FLAG_FAILED",
    "G1_FLAG_CON_OVERFLOW",
    "G1Kinematics",
    "G1ForwardResult",
    "G1MetalSim",
    "get_shared_context",
]
