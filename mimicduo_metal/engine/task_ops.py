"""Thin adapter re-exporting MotrixGrad Metal <-> MLX task, FK, PiBody, step-fuse & exam ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from motrixgrad.g1.task_ops import (
    BMObsRewFwdResult,
    BMObsRewVjpResult,
    BonesMaterializeResult,
    BonesStepPrepResult,
    BwdCtrlRmsResult,
    BwdPropCotangentsResult,
    ExamStepResult,
    G1MetalTaskOps as _MotrixGradG1MetalTaskOps,
    KinBMFwdResult,
    KinBMVjpResult,
    MegaBwdPhysCtrlResult,
    MegaBwdPropPiResult,
    MegaRolloutStepFwdResult,
    PackPostObsMuxResult,
    StepCheckMuxStateResult,
    StepKinBMBwdResult,
    StepKinBMFwdResult,
    StepMuxDrRiskResult,
)

from mimicduo_metal.data.constants import DEFAULT_BAKED_MODEL, G1RobotConst
from mimicduo_metal.engine.sim import G1MetalSim


class G1MetalTaskOps(_MotrixGradG1MetalTaskOps):
    """Thin adapter around ``motrixgrad.g1.G1MetalTaskOps`` preserving ``G1RobotConst`` default."""

    def __init__(
        self,
        *,
        sim: G1MetalSim | None = None,
        ctx: Any | None = None,
        model_path: str | Path | None = None,
        robot_const: G1RobotConst | None = None,
        shader_dir: str | Path | None = None,
        include_dir: str | Path | None = None,
        isolated: bool = False,
    ):
        if sim is not None:
            super().__init__(
                sim=sim,
                ctx=ctx,
                model_path=model_path,
                robot_const=robot_const,
                shader_dir=shader_dir,
                include_dir=include_dir,
                isolated=isolated,
            )
            if self.robot_const is None:
                mpath = getattr(sim, "model_path", None) or DEFAULT_BAKED_MODEL
                self.robot_const = G1RobotConst(mpath)
        else:
            resolved_model = (
                Path(model_path).resolve() if model_path is not None else Path(DEFAULT_BAKED_MODEL).resolve()
            )
            rc = robot_const if robot_const is not None else G1RobotConst(resolved_model)
            super().__init__(
                sim=None,
                ctx=ctx,
                model_path=resolved_model,
                robot_const=rc,
                shader_dir=shader_dir,
                include_dir=include_dir,
                isolated=isolated,
            )


__all__ = [
    "BonesMaterializeResult",
    "BonesStepPrepResult",
    "KinBMFwdResult",
    "KinBMVjpResult",
    "BMObsRewFwdResult",
    "BMObsRewVjpResult",
    "StepKinBMFwdResult",
    "StepKinBMBwdResult",
    "StepCheckMuxStateResult",
    "StepMuxDrRiskResult",
    "PackPostObsMuxResult",
    "BwdCtrlRmsResult",
    "BwdPropCotangentsResult",
    "ExamStepResult",
    "MegaRolloutStepFwdResult",
    "MegaBwdPhysCtrlResult",
    "MegaBwdPropPiResult",
    "G1MetalTaskOps",
]
