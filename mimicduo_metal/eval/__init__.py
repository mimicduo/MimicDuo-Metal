"""MimicDuo-Only Evaluation: Native Metal MotrixGrad, CPU MuJoCo 4.2.0, Sim2Sim Auditor, & Torch Export."""

from mimicduo_metal.eval import eval_motrixgrad
from mimicduo_metal.eval.eval_motrixgrad import (
    evaluate_checkpoint_motrixgrad,
    evaluate_in_memory_motrixgrad,
    run_motrixgrad_evaluation,
)
from mimicduo_metal.eval.eval_mujoco_cpu import (
    DEFAULT_SCENE_XML,
    build_mujoco_eval_models,
    evaluate_checkpoint_mujoco_cpu,
    evaluate_in_memory_mujoco_cpu,
    rollout_single_clip_mujoco_cpu,
    select_clip_indices,
)
from mimicduo_metal.eval.eval_sim2sim import (
    DELTA_KEYS,
    compare_sim2sim_jsons,
    compare_sim2sim_results,
)
from mimicduo_metal.eval.export_torch_ckpt import (
    export_checkpoint_to_torch_bundle,
    export_models_to_torch_bundle,
)
from mimicduo_metal.eval.metrics import (
    CONTROL_DT,
    MAX_STEP_REWARD,
    STRICT_ORI_DEG,
    STRICT_ORI_MAX_BAD_STEPS,
    STRICT_ORI_RAD,
    ClipEvalRecord,
    aggregate_eval_metrics,
    atomic_write_json,
    check_standard_termination_np,
    compute_beyondmimic_reward_np,
    compute_step_kinematic_metrics_np,
    load_hard_tail_clip_ids,
    stratified_subset_indices,
    summarize_subset_from_per_clip,
)
from mimicduo_metal.eval.policy_runner import (
    MIMICDUO_ACTION_RANGE,
    MIMICDUO_GOAL_OFFSETS,
    MIMICDUO_GOAL_SKIP_DIM,
    MIMICDUO_GOAL_STEPS,
    MIMICDUO_INPUT_DIM,
    MIMICDUO_OBS_HIST,
    G1LocalPiBodyNumPy,
    MimicDuoEvalPolicy,
    build_actor_arch_meta,
    load_mlx_checkpoint,
    resolve_mlx_checkpoint_paths,
    save_mlx_checkpoint,
)

__all__ = [
    # metrics
    "CONTROL_DT",
    "MAX_STEP_REWARD",
    "STRICT_ORI_DEG",
    "STRICT_ORI_MAX_BAD_STEPS",
    "STRICT_ORI_RAD",
    "ClipEvalRecord",
    "aggregate_eval_metrics",
    "atomic_write_json",
    "check_standard_termination_np",
    "compute_beyondmimic_reward_np",
    "compute_step_kinematic_metrics_np",
    "load_hard_tail_clip_ids",
    "stratified_subset_indices",
    "summarize_subset_from_per_clip",
    # policy_runner
    "MIMICDUO_ACTION_RANGE",
    "MIMICDUO_GOAL_OFFSETS",
    "MIMICDUO_GOAL_SKIP_DIM",
    "MIMICDUO_GOAL_STEPS",
    "MIMICDUO_INPUT_DIM",
    "MIMICDUO_OBS_HIST",
    "G1LocalPiBodyNumPy",
    "MimicDuoEvalPolicy",
    "build_actor_arch_meta",
    "load_mlx_checkpoint",
    "resolve_mlx_checkpoint_paths",
    "save_mlx_checkpoint",
    # eval_motrixgrad
    "eval_motrixgrad",
    "evaluate_checkpoint_motrixgrad",
    "evaluate_in_memory_motrixgrad",
    "run_motrixgrad_evaluation",
    # eval_mujoco_cpu
    "DEFAULT_SCENE_XML",
    "build_mujoco_eval_models",
    "evaluate_checkpoint_mujoco_cpu",
    "evaluate_in_memory_mujoco_cpu",
    "rollout_single_clip_mujoco_cpu",
    "select_clip_indices",
    # eval_sim2sim
    "DELTA_KEYS",
    "compare_sim2sim_jsons",
    "compare_sim2sim_results",
    # export_torch_ckpt
    "export_checkpoint_to_torch_bundle",
    "export_models_to_torch_bundle",
]
