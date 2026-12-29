"""Failure-driven BONES curriculum, incremental real-physics exam, OracleBranch & EMA stream (MLX + NumPy)."""

from __future__ import annotations

from mimicduo_metal.curriculum.ema_stream import (
    DEFAULT_GOAL_OFFSETS,
    EMAStreamEngineProtocol,
    RealPhysicsEMAStream,
)
from mimicduo_metal.curriculum.exam import (
    BonesFastExam,
    ExamEngineProtocol,
)
from mimicduo_metal.curriculum.failure_curriculum import (
    CARRY_SLOTS,
    COS_HALF_STRICT_ORI,
    FALLS_TO_JOIN,
    KD_OVER_KP_G1,
    NEAR_MISS_START,
    PREDECESSOR_PROB,
    STRICT_ORI_MAX_BAD_STEPS,
    STRICT_ORI_RAD,
    TERM_HEIGHT,
    TERM_TILT,
    BonesFailureCurriculum,
    RealPhysicsCarryBank,
    build_mirror_bin_map,
    build_mirror_clip_groups,
    compute_bones_reference_clusters_mlx,
    save_curriculum_cache_npz,
)
from mimicduo_metal.curriculum.oracle_branch import (
    OracleBranchManager,
    OracleStatePool,
    PreFailureTrail,
)
from mimicduo_metal.curriculum.startup_align import (
    FreshMode,
    StartupAlignConfig,
    StartupGateActionMapper,
    apply_startup_reset_alignment,
    compute_setpoint_action_change,
    fill_mid_hist_from_ref,
    inject_frame0_resets,
    inject_frame0_resets_inplace,
    recommended_action_range_hparams,
)

__all__ = [
    "BonesFailureCurriculum",
    "BonesFastExam",
    "CARRY_SLOTS",
    "COS_HALF_STRICT_ORI",
    "DEFAULT_GOAL_OFFSETS",
    "EMAStreamEngineProtocol",
    "ExamEngineProtocol",
    "FALLS_TO_JOIN",
    "FreshMode",
    "KD_OVER_KP_G1",
    "NEAR_MISS_START",
    "OracleBranchManager",
    "OracleStatePool",
    "PREDECESSOR_PROB",
    "PreFailureTrail",
    "RealPhysicsCarryBank",
    "RealPhysicsEMAStream",
    "STRICT_ORI_MAX_BAD_STEPS",
    "STRICT_ORI_RAD",
    "StartupAlignConfig",
    "StartupGateActionMapper",
    "TERM_HEIGHT",
    "TERM_TILT",
    "apply_startup_reset_alignment",
    "build_mirror_bin_map",
    "build_mirror_clip_groups",
    "compute_bones_reference_clusters_mlx",
    "compute_setpoint_action_change",
    "fill_mid_hist_from_ref",
    "inject_frame0_resets",
    "inject_frame0_resets_inplace",
    "recommended_action_range_hparams",
    "save_curriculum_cache_npz",
]
