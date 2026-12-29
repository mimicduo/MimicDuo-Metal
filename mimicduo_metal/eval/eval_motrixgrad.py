"""Native Apple Silicon Metal MotrixGrad Full-Library Evaluator for MimicDuo (BONES-SEED 129,514 clips).

Evaluates ONLY the MimicDuo deployable policy (ZERO other baselines) under strict deterministic
Metal Primal-Newton physics on Apple Silicon GPU:
  - ``G1MetalSim``: 4 x 5 ms = 20 ms (50 Hz), ``max_iterations=12``, ``floor_friction=1.0``,
    ``use_implicit_stiffness=True``, ``warm_start=True``, zero noise, zero DR, raw frame 0
  - Zero-copy ``BonesMotionLibMLX`` (``data/bones_mmap_v1``) bound via ``sim.bind_bones_ref_mmap``
  - Longest-first clip scheduling with dynamic slot recycling across ``num_envs`` (default ``16384``,
    auto-capped to ``min(num_envs, len(clip_ids))``)
  - Exact 1,704-D deployable observation computed on Metal GPU:
      ``10 x 93`` proprio hist + ``6D`` pelvis ori error + ``224D`` ``pi_body_fwd`` + ``8 x 68`` future ref
      at offsets ``(0, 1, 2, 3, 8, 16, 28, 44)``
  - Deterministic mean action ``a_nm = 2.0 * a_raw`` -> ``u = clip(q_ref_next + action_scale * a_nm, ctrl_lo, ctrl_hi)``
  - Passive self-contact rate probe via ``G1MetalCapsuleSC.pair_dists(q_next, q_stride=36, q_offset=7)``
  - Solver health stats (``nonconv, failed, con_overflow, total_substeps``)
  - Stateless SplitMix64 push robustness (``--push-profile clean|light_push|strong_push`` every 125 steps)
  - Reserved ``--dataset lafan1 --lafan-dir <path>`` OOD entrypoint via ``LAFANMotionLib``
  - Exact same JSON schema as ``eval_mujoco_cpu.py`` so ``eval_sim2sim.py`` works seamlessly.

Usage:
    uv run python -m mimicduo_metal.eval.eval_motrixgrad \
        --ckpt runs/mimicduo_s0/ckpt_035000 \
        --bones-dir data/bones_mmap_v1 \
        --save-per-clip \
        --out eval_out/bones_seed_motrixgrad.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mimicduo_metal.data.bones_motion import (
    BonesMotionLibMLX,
    LAFANMotionLib,
    compute_names_sha256,
)
from mimicduo_metal.data.constants import (
    BM_LINK_IDX,
    BM_PI_BODY_DIM,
    DEFAULT_BAKED_CAPSULES,
    DEFAULT_BAKED_MODEL,
    DEFAULT_BONES_MMAP_DIR,
    G1_NQ,
    G1_NU,
    G1_NV,
    GOAL_FRAME_DIM,
    PROPRIO_DIM,
    SCALE_AVEL,
    SCALE_JVEL,
    G1RobotConst,
)
from mimicduo_metal.data.push_table import (
    PUSH_PROFILES,
    generate_clip_push_table,
)
from mimicduo_metal.engine.capsule_sc import G1MetalCapsuleSC
from mimicduo_metal.engine.sim import G1MetalSim
from mimicduo_metal.engine.task_ops import G1MetalTaskOps
from mimicduo_metal.eval.eval_mujoco_cpu import select_clip_indices
from mimicduo_metal.eval.metrics import (
    CONTROL_DT,
    STRICT_ORI_RAD,
    ClipEvalRecord,
    aggregate_eval_metrics,
    atomic_write_json,
)
from mimicduo_metal.eval.policy_runner import MimicDuoEvalPolicy

_INV_SQRT_NU: float = 1.0 / math.sqrt(float(G1_NU))
_INV_DT: float = 1.0 / CONTROL_DT


# ============================================================================
# Pure-MLX GPU Geometry & Per-Step Metrics Helpers (FP32, zero host sync)
# ============================================================================


def _quat_wxyz_to_mat_mx(q_wxyz: mx.array) -> mx.array:
    """Convert wxyz quaternion(s) ``[..., 4]`` to rotation matrix ``[..., 3, 3]`` in FP32."""
    n = mx.maximum(mx.sqrt(mx.sum(q_wxyz * q_wxyz, axis=-1, keepdims=True)), 1e-8)
    qn = q_wxyz / n
    w = qn[..., 0]
    x = qn[..., 1]
    y = qn[..., 2]
    z = qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    row0 = mx.stack([r00, r01, r02], axis=-1)
    row1 = mx.stack([r10, r11, r12], axis=-1)
    row2 = mx.stack([r20, r21, r22], axis=-1)
    return mx.stack([row0, row1, row2], axis=-2)


def _quat_xyzw_to_mat_mx(q_xyzw: mx.array) -> mx.array:
    """Convert xyzw quaternion(s) ``[..., 4]`` to rotation matrix ``[..., 3, 3]`` in FP32."""
    q_wxyz = mx.stack([q_xyzw[..., 3], q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2]], axis=-1)
    return _quat_wxyz_to_mat_mx(q_wxyz)


def _gravity_b_from_quat_xyzw_mx(q_xyzw: mx.array) -> mx.array:
    """Body-frame projected gravity ``R^T @ [0, 0, -1]`` from xyzw quaternion ``[..., 4]``."""
    n = mx.maximum(mx.sqrt(mx.sum(q_xyzw * q_xyzw, axis=-1, keepdims=True)), 1e-8)
    qn = q_xyzw / n
    x, y, z, w = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return mx.stack([gx, gy, gz], axis=-1)


def _yaw_mat_mx(R: mx.array, eps: float = 1e-9) -> mx.array:
    """Heading (yaw-only) rotation matrix matching ``metrics.yaw_mat_np``."""
    fx = R[..., 0, 0]
    fy = R[..., 1, 0]
    n = mx.sqrt(fx * fx + fy * fy + eps)
    c = fx / n
    s = fy / n
    z = mx.zeros_like(c)
    one = mx.ones_like(c)
    row0 = mx.stack([c, -s, z], axis=-1)
    row1 = mx.stack([s, c, z], axis=-1)
    row2 = mx.stack([z, z, one], axis=-1)
    return mx.stack([row0, row1, row2], axis=-2)


def _rot_angle_mx(Ra: mx.array, Rb: mx.array) -> mx.array:
    """Exact geodesic rotation angle in radians in ``[0, pi]`` between rotation matrices."""
    tr = mx.sum(Ra * Rb, axis=(-2, -1))
    cos = mx.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return mx.arccos(cos)


def _compute_ori6_mx(
    q_xyzw: mx.array,
    ref_q_xyzw: mx.array,
    *,
    ori_mode: str = "full6d",
) -> mx.array:
    """Column-major 6D relative pelvis orientation error ``[W, 6]`` FP32."""
    R_p = _quat_xyzw_to_mat_mx(q_xyzw)
    R_ref = _quat_xyzw_to_mat_mx(ref_q_xyzw)
    if ori_mode == "tilt_only":
        R_tilt = mx.matmul(mx.swapaxes(_yaw_mat_mx(R_p), -1, -2), R_p)
        ref_tilt = mx.matmul(mx.swapaxes(_yaw_mat_mx(R_ref), -1, -2), R_ref)
        R_rel = mx.matmul(mx.swapaxes(R_tilt, -1, -2), ref_tilt)
    else:
        R_rel = mx.matmul(mx.swapaxes(R_p, -1, -2), R_ref)
    return mx.concatenate([R_rel[:, :, 0], R_rel[:, :, 1]], axis=-1)


def _compute_step_kinematic_metrics_mx(
    xpos_32: mx.array,
    xquat_wxyz_32: mx.array,
    cvel_32: mx.array,
    q_safe: mx.array,
    v_safe: mx.array,
    ctrl: mx.array,
    env_action: mx.array,
    prev_env_action: mx.array,
    ref_qpos_next: mx.array,
    ref_bpos: mx.array,
    ref_bquat: mx.array,
    ref_blin: mx.array,
    prev_body_v: mx.array,
    prev_ref_body_v: mx.array,
    bm_link_idx: mx.array,
    kp: mx.array,
    kd: mx.array,
    effort_thr: mx.array,
    soft_lo: mx.array,
    soft_hi: mx.array,
) -> tuple[mx.array, ...]:
    """Compute all 14-body kinematic and smoothness metrics for ``W`` envs on Metal GPU."""
    body_p = xpos_32[:, bm_link_idx, :]           # [W, 14, 3]
    body_q = xquat_wxyz_32[:, bm_link_idx, :]     # [W, 14, 4] wxyz
    body_v = cvel_32[:, bm_link_idx, 3:6]         # [W, 14, 3] link-origin world lin vel

    body_R = _quat_wxyz_to_mat_mx(body_q)         # [W, 14, 3, 3]
    ref_body_R = _quat_wxyz_to_mat_mx(ref_bquat)  # [W, 14, 3, 3]

    p1 = body_p[:, 0, :]
    R1 = body_R[:, 0, :, :]
    ref_p1 = ref_bpos[:, 0, :]
    ref_R1 = ref_body_R[:, 0, :, :]

    delta_R = _yaw_mat_mx(mx.matmul(R1, mx.swapaxes(ref_R1, -1, -2)))
    anchor = mx.concatenate([p1[:, :2], ref_p1[:, 2:3]], axis=-1)
    ref_bp_re = anchor[:, None, :] + mx.matmul(
        ref_bpos - ref_p1[:, None, :], mx.swapaxes(delta_R, -1, -2)
    )
    ref_bR_re = mx.matmul(delta_R[:, None, :, :], ref_body_R)

    dp_g = body_p - ref_bpos
    dp_l = body_p - ref_bp_re
    g_mpjpe_m = mx.mean(mx.sqrt(mx.sum(dp_g * dp_g, axis=-1)), axis=-1)
    l_mpjpe_m = mx.mean(mx.sqrt(mx.sum(dp_l * dp_l, axis=-1)), axis=-1)

    q1 = q_safe[:, 7:36]
    qd1 = v_safe[:, 6:35]
    ref_q1 = ref_qpos_next[:, 7:36]
    dq = q1 - ref_q1
    jerr_l1 = mx.mean(mx.abs(dq), axis=-1)
    jerr_l2 = mx.sqrt(mx.sum(dq * dq, axis=-1)) * _INV_SQRT_NU

    ori_body_rad = mx.mean(_rot_angle_mx(ref_bR_re, body_R), axis=-1)
    ori_root_rad = _rot_angle_mx(ref_R1, R1)

    dv_b = body_v - ref_blin
    vel_err = mx.mean(mx.sqrt(mx.sum(dv_b * dv_b, axis=-1)), axis=-1)

    dacc = (body_v - prev_body_v) - (ref_blin - prev_ref_body_v)
    acc_err = mx.mean(mx.sqrt(mx.sum(dacc * dacc, axis=-1)), axis=-1) * _INV_DT

    da = env_action - prev_env_action
    act_rate = mx.sum(da * da, axis=-1)

    jlim_viol = mx.any((q1 < soft_lo[None, :]) | (q1 > soft_hi[None, :]), axis=-1).astype(mx.float32)

    tau = kp[None, :] * (ctrl - q1) - kd[None, :] * qd1
    torque_sat_frac = mx.mean((mx.abs(tau) >= effort_thr[None, :]).astype(mx.float32), axis=-1)

    return (
        body_v,
        g_mpjpe_m,
        l_mpjpe_m,
        jerr_l1,
        jerr_l2,
        ori_body_rad,
        ori_root_rad,
        vel_err,
        acc_err,
        act_rate,
        jlim_viol,
        torque_sat_frac,
    )


def _zero_nonfinite_mx(x: mx.array) -> mx.array:
    return mx.where(mx.isfinite(x), x, mx.zeros_like(x))


# ============================================================================
# Core Batched Metal GPU MotrixGrad Evaluator
# ============================================================================


def run_motrixgrad_evaluation(
    motion_lib: BonesMotionLibMLX | LAFANMotionLib,
    policy: MimicDuoEvalPolicy,
    clip_indices: Sequence[int] | None = None,
    *,
    num_envs: int = 16384,
    baked_model: str | Path = DEFAULT_BAKED_MODEL,
    sc_bin: str | Path = DEFAULT_BAKED_CAPSULES,
    enable_self_contact_probe: bool = True,
    dt: float = 0.005,
    substeps: int = 4,
    max_iterations: int = 12,
    solver_tol: float = 1e-4,
    floor_friction: float = 1.0,
    use_implicit_stiffness: bool = True,
    warm_start: bool = True,
    max_steps: int | None = None,
    refill_every: int = 0,
    push_profile: str = "clean",
    push_seed: int = 0,
    compute_dtype: mx.Dtype | None = None,
    dataset_label: str | None = None,
    ckpt_label: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate all selected clips once from raw frame 0 on Apple Silicon Metal MotrixGrad GPU.

    Returns ``(summary_dict, per_clip_dict)`` with exact schema parity to ``eval_mujoco_cpu.py``.
    """
    t_total = time.perf_counter()
    if push_profile not in PUSH_PROFILES:
        raise ValueError(f"Unknown push_profile={push_profile!r}; choices: {tuple(PUSH_PROFILES)}")
    lin_mag, ang_mag, push_every_cfg = PUSH_PROFILES[push_profile]
    has_push = (lin_mag > 0.0) or (ang_mag > 0.0)
    push_every = int(push_every_cfg) if has_push else 0

    is_bones = bool(getattr(motion_lib, "is_bones", True))
    sel = list(range(motion_lib.n_clips)) if clip_indices is None else [int(i) for i in clip_indices]
    num_clips = len(sel)
    if num_clips == 0:
        raise ValueError("Cannot evaluate 0 clips.")

    W = min(max(int(num_envs), 1), num_clips)
    refill_cadence = (1 if num_clips <= 256 else 10) if int(refill_every) <= 0 else int(refill_every)
    actor_dtype = policy.compute_dtype if compute_dtype is None else compute_dtype

    # Ensure MLX runs on Apple Silicon Metal GPU
    mx.set_default_device(mx.gpu)

    # Longest-first clip ordering while preserving original `sel` position for exact push_table parity
    indexed_pairs = [(cid, pos) for pos, cid in enumerate(sel)]
    indexed_pairs.sort(key=lambda cp: int(motion_lib.lengths_np[cp[0]]), reverse=True)
    ordered_clip_ids = np.array([cp[0] for cp in indexed_pairs], dtype=np.int32)
    ordered_push_pos = np.array([cp[1] for cp in indexed_pairs], dtype=np.int32)
    ordered_starts = np.array([int(motion_lib.starts_np[cid]) for cid in ordered_clip_ids], dtype=np.int32)
    ordered_lens = np.array([int(motion_lib.lengths_np[cid]) for cid in ordered_clip_ids], dtype=np.int32)
    if max_steps is not None and int(max_steps) > 0:
        ordered_max_steps = np.minimum(ordered_lens - 1, int(max_steps)).astype(np.int32)
    else:
        ordered_max_steps = (ordered_lens - 1).astype(np.int32)

    # Stateless SplitMix64 push table keyed strictly by (seed, pos_in_sel, push_idx, profile_name)
    dv_table_mx: mx.array | None = None
    dw_table_mx: mx.array | None = None
    push_sha = ""
    max_pushes = 0
    if has_push:
        max_len = int(ordered_lens.max())
        max_pushes = max((max_len // push_every) + 1, 1)
        dv_tbl, dw_tbl, push_sha = generate_clip_push_table(
            num_clips,
            max_pushes,
            seed=int(push_seed),
            profile_name=push_profile,
            lin_mag=lin_mag,
            ang_mag=ang_mag,
            as_mlx=True,
        )
        assert isinstance(dv_tbl, mx.array) and isinstance(dw_tbl, mx.array)
        dv_table_mx = dv_tbl
        dw_table_mx = dw_tbl

    # Engine setup: G1MetalSim + G1MetalTaskOps + optional G1MetalCapsuleSC passive probe
    model_path = Path(baked_model).resolve()
    rc = G1RobotConst(model_path)
    sim = G1MetalSim(
        W,
        substeps=int(substeps),
        dt=float(dt),
        max_iterations=int(max_iterations),
        solver_tol=float(solver_tol),
        floor_friction=float(floor_friction),
        use_implicit_stiffness=bool(use_implicit_stiffness),
        warm_start=bool(warm_start),
        clamp_mode=1,
        model_path=model_path,
        robot_const=rc,
    )
    task_ops = G1MetalTaskOps(sim=sim)

    sc_probe: G1MetalCapsuleSC | None = None
    if enable_self_contact_probe:
        sc_probe = G1MetalCapsuleSC(bin_path=sc_bin, ctx=sim.ctx)

    # Bind zero-copy BONES-SEED mmap into Metal Unified Memory if evaluating BONES-SEED
    did_bind_bones = False
    if is_bones:
        assert isinstance(motion_lib, BonesMotionLibMLX)
        sim.bind_bones_ref_mmap(motion_lib)
        did_bind_bones = True

    try:
        ref_last_mx = motion_lib.last_i32
        goal_offsets_mx = mx.array(policy.goal_offsets, dtype=mx.int32)
        goal_steps = int(policy.goal_steps)
        obs_hist = int(policy.obs_hist)
        use_pi_body = bool(policy.use_pi_body)
        action_range = float(policy.action_range)
        residual_action = bool(policy.residual_action)
        anchor_pelvis = policy.root_anchor_mode == "pelvis"
        ori_mode = str(policy.ori_mode)
        prop_off = (obs_hist - 1) * PROPRIO_DIM
        pi_off = obs_hist * PROPRIO_DIM + 6

        q0_mx = rc.q0
        action_scale_mx = rc.action_scale
        inv_action_scale_mx = rc.inv_action_scale
        ctrl_lo_mx = rc.ctrl_lo
        ctrl_hi_mx = rc.ctrl_hi
        kp_mx = rc.kp
        kd_mx = rc.kv
        effort_thr_mx = 0.99 * rc.effort
        soft_lo_mx = rc.soft_lo
        soft_hi_mx = rc.soft_hi
        bm_link_idx_mx = rc.bm_link_idx_i32

        # Safe standing park pose for idle / diverged slots so solver converges trivially
        park_q_np = np.zeros((G1_NQ,), dtype=np.float32)
        park_q_np[2] = 0.78
        park_q_np[6] = 1.0  # xyzw identity quaternion
        park_q_np[7:36] = rc.q0_np
        park_q = mx.array(park_q_np, dtype=mx.float32)
        park_v = mx.zeros((G1_NV,), dtype=mx.float32)
        park_ctrl = q0_mx

        zeros_action = mx.zeros((W, G1_NU), dtype=mx.float32)
        zeros_pi = mx.zeros((W, BM_PI_BODY_DIM), dtype=mx.float32) if use_pi_body else None

        def _decode_reset_qpos_qvel(frames_i32: mx.array) -> tuple[mx.array, mx.array]:
            if is_bones:
                res_m = task_ops.bones_materialize_ref(
                    ref_last_mx,
                    frames_i32,
                    out_qpos=True,
                    out_qvel=True,
                    out_bpos=False,
                    out_bquat=False,
                    out_blin=False,
                    out_bang=False,
                )
                return res_m.qpos, res_m.qvel
            assert isinstance(motion_lib, LAFANMotionLib)
            return motion_lib.qpos_xyzw[frames_i32], motion_lib.qvel[frames_i32]

        # Initial slot assignment (first W longest clips)
        slot_clip_id_np = ordered_clip_ids[:W].copy()
        slot_push_pos_np = ordered_push_pos[:W].copy()
        slot_len_np = ordered_lens[:W].copy()
        slot_valid_np = np.ones((W,), dtype=bool)
        next_clip = W

        f_cur = mx.array(ordered_starts[:W], dtype=mx.int32)
        q_sim, v_sim = _decode_reset_qpos_qvel(f_cur)
        ws_sim = mx.zeros((W, G1_NV), dtype=mx.float32)
        prev_a_nm = mx.zeros((W, G1_NU), dtype=mx.float32)
        prev_env_action = mx.zeros((W, G1_NU), dtype=mx.float32)
        proprio_hist = mx.zeros((W, obs_hist, PROPRIO_DIM), dtype=mx.float32)
        is_fresh = mx.ones((W,), dtype=mx.bool_)

        prev_body_v = mx.zeros((W, 14, 3), dtype=mx.float32)
        prev_ref_body_v = mx.zeros((W, 14, 3), dtype=mx.float32)
        has_prev_vel = mx.zeros((W,), dtype=mx.bool_)

        slot_valid = mx.ones((W,), dtype=mx.bool_)
        slot_done = mx.zeros((W,), dtype=mx.bool_)
        slot_steps = mx.zeros((W,), dtype=mx.int32)
        slot_max_steps = mx.array(ordered_max_steps[:W], dtype=mx.int32)
        slot_push_id = mx.array(slot_push_pos_np, dtype=mx.int32)

        # Per-slot GPU accumulators (flushed to FP64 ClipEvalRecord upon clip completion)
        acc_return = mx.zeros((W,), dtype=mx.float32)
        acc_failed = mx.zeros((W,), dtype=mx.int32)
        acc_ori_bad = mx.zeros((W,), dtype=mx.int32)
        acc_g_mpjpe = mx.zeros((W,), dtype=mx.float32)
        acc_l_mpjpe = mx.zeros((W,), dtype=mx.float32)
        acc_jerr_l1 = mx.zeros((W,), dtype=mx.float32)
        acc_jerr_l2 = mx.zeros((W,), dtype=mx.float32)
        acc_ori_body = mx.zeros((W,), dtype=mx.float32)
        acc_ori_root = mx.zeros((W,), dtype=mx.float32)
        acc_vel = mx.zeros((W,), dtype=mx.float32)
        acc_acc = mx.zeros((W,), dtype=mx.float32)
        acc_acc_steps = mx.zeros((W,), dtype=mx.int32)
        acc_act_rate = mx.zeros((W,), dtype=mx.float32)
        acc_jlim_viol = mx.zeros((W,), dtype=mx.float32)
        acc_torque_sat = mx.zeros((W,), dtype=mx.float32)
        acc_sc_steps = mx.zeros((W,), dtype=mx.int32)
        acc_sc_pairs = mx.zeros((W,), dtype=mx.int32)

        stats_acc = mx.zeros((4,), dtype=mx.uint32)
        stat_nonconv = 0
        stat_failed = 0
        stat_con_overflow = 0
        stat_total_substeps = 0

        records_by_pos: list[ClipEvalRecord | None] = [None] * num_clips
        completed_clips = 0

        # Warm up / materialize initial state before timing
        mx.eval(
            q_sim, v_sim, ws_sim, f_cur, prev_a_nm, prev_env_action,
            proprio_hist, is_fresh, slot_valid, slot_done, slot_steps,
            slot_max_steps, slot_push_id, stats_acc,
        )
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        t_eval_start = time.perf_counter()
        vector_steps = 0

        while completed_clips < num_clips:
            active = slot_valid & (~slot_done)

            # ------------------------------------------------------------------
            # 1. Exact 1,704-D deployable observation on Metal GPU
            # ------------------------------------------------------------------
            grav_b = _gravity_b_from_quat_xyzw_mx(q_sim[:, 3:7])
            prop = mx.concatenate(
                [
                    q_sim[:, 7:36] - q0_mx[None, :],
                    v_sim[:, 6:35] * SCALE_JVEL,
                    v_sim[:, 3:6] * SCALE_AVEL,
                    grav_b,
                    prev_a_nm,
                ],
                axis=-1,
            )  # [W, 93]

            shifted = mx.concatenate([proprio_hist[:, 1:, :], prop[:, None, :]], axis=1)
            repeated = mx.broadcast_to(prop[:, None, :], (W, obs_hist, PROPRIO_DIM))
            proprio_hist = mx.where(is_fresh[:, None, None], repeated, shifted)
            is_fresh = mx.zeros((W,), dtype=mx.bool_)
            hist_flat = proprio_hist.reshape(W, obs_hist * PROPRIO_DIM)

            if is_bones:
                ref_cur_m = task_ops.bones_materialize_ref(
                    ref_last_mx,
                    f_cur,
                    goal_offsets=goal_offsets_mx,
                    goal_steps=goal_steps,
                    out_qpos=True,
                    out_qvel=False,
                    out_bpos=False,
                    out_bquat=False,
                    out_blin=False,
                    out_bang=False,
                    out_goal_f32=True,
                )
                ref_qpos_cur = ref_cur_m.qpos
                goal_f32 = ref_cur_m.goal_f32
            else:
                assert isinstance(motion_lib, LAFANMotionLib)
                ref_qpos_cur = motion_lib.qpos_xyzw[f_cur]
                fut_idx = mx.minimum(f_cur[:, None] + goal_offsets_mx[None, :], ref_last_mx[f_cur][:, None])
                goal_f32 = motion_lib.goal_feat[fut_idx].reshape(W, goal_steps * GOAL_FRAME_DIM)

            ori6 = _compute_ori6_mx(q_sim[:, 3:7], ref_qpos_cur[:, 3:7], ori_mode=ori_mode)

            if use_pi_body:
                assert zeros_pi is not None
                aobs = mx.concatenate([hist_flat, ori6, zeros_pi, goal_f32], axis=-1)
                if is_bones:
                    aobs = task_ops.pi_body_fwd(
                        aobs,
                        f_cur,
                        ref_last_mx,
                        prop_off=prop_off,
                        pi_off=pi_off,
                        ref_mode=-1,
                    )
                else:
                    assert isinstance(motion_lib, LAFANMotionLib)
                    aobs = task_ops.pi_body_fwd(
                        aobs,
                        f_cur,
                        ref_last_mx,
                        prop_off=prop_off,
                        pi_off=pi_off,
                        ref_mode=2,
                        ref_primary=motion_lib.qpos_xyzw,
                        ref_qvel_opt=motion_lib.qvel,
                    )
            else:
                aobs = mx.concatenate([hist_flat, ori6, goal_f32], axis=-1)

            # ------------------------------------------------------------------
            # 2. Deterministic MimicDuo EMA Actor Forward & Control Setpoint
            # ------------------------------------------------------------------
            obs_in = policy.obs_norm.normalize(aobs) if policy.obs_norm is not None else aobs
            a_raw, _ = policy.actor(obs_in, deterministic=True, compute_dtype=actor_dtype)
            if a_raw.dtype != mx.float32:
                a_raw = a_raw.astype(mx.float32)

            if is_bones:
                prep = task_ops.bones_step_prep_v5(
                    a_raw,
                    f_cur,
                    ref_last_mx,
                    residual_action=residual_action,
                    action_range=action_range,
                    use_link_origin_vel=True,
                    write_f_next=True,
                )
                a_nm = prep.a_nm
                ctrl = prep.ctrl
                f1 = prep.f_next
                ref_qpos_next = prep.step_qpos_2w[:W]
                ref_bpos = prep.step_bpos
                ref_bquat = prep.step_bquat
                ref_blin = prep.step_blin
                ref_bang = prep.step_bang
            else:
                assert isinstance(motion_lib, LAFANMotionLib)
                f1 = mx.minimum(f_cur + 1, ref_last_mx[f_cur])
                ref_qpos_next = motion_lib.qpos_xyzw[f1]
                a_nm = a_raw * action_range
                base = ref_qpos_next[:, 7:36] if residual_action else mx.broadcast_to(q0_mx[None, :], a_nm.shape)
                ctrl = mx.clip(base + action_scale_mx[None, :] * a_nm, ctrl_lo_mx[None, :], ctrl_hi_mx[None, :])
                ref_bpos = motion_lib.body_pos[f1]
                ref_bquat = motion_lib.body_quat_wxyz[f1]
                ref_blin = motion_lib.body_lin_vel[f1]
                ref_bang = motion_lib.body_ang_vel[f1]

            a_nm = mx.where(active[:, None], a_nm, zeros_action)
            ctrl = mx.where(active[:, None], ctrl, mx.broadcast_to(park_ctrl[None, :], ctrl.shape))
            env_action = (ctrl - q0_mx[None, :]) * inv_action_scale_mx[None, :]

            # ------------------------------------------------------------------
            # 3. Optional Stateless Push Impulse (exact SplitMix64 table, every 125 steps)
            # ------------------------------------------------------------------
            if has_push:
                assert dv_table_mx is not None and dw_table_mx is not None
                due = active & (slot_steps > 0) & ((slot_steps % push_every) == 0)
                p_idx = mx.clip((slot_steps // push_every) - 1, 0, max_pushes - 1)
                dv_due = dv_table_mx[slot_push_id, p_idx]
                dw_due = dw_table_mx[slot_push_id, p_idx]
                zero3 = mx.zeros((W, 3), dtype=mx.float32)
                dv_add = mx.where(due[:, None], dv_due, zero3)
                dw_add = mx.where(due[:, None], dw_due, zero3)
                v_step_in = mx.concatenate(
                    [v_sim[:, 0:3] + dv_add, v_sim[:, 3:6] + dw_add, v_sim[:, 6:35]],
                    axis=-1,
                )
            else:
                v_step_in = v_sim

            # ------------------------------------------------------------------
            # 4. Native Metal MotrixGrad Physics Step (4 x 5 ms, max_iters=12)
            # ------------------------------------------------------------------
            fwd = sim.step_forward_full(
                q_sim,
                v_step_in,
                ctrl,
                ws_v_in=ws_sim,
                stats_in=stats_acc,
                return_ws=True,
                return_failed=True,
                return_stats=True,
            )
            stats_acc = fwd.stats_out
            nonfinite = (
                (fwd.failed_out != 0)
                | mx.any(~mx.isfinite(fwd.q_out), axis=-1)
                | mx.any(~mx.isfinite(fwd.v_out), axis=-1)
            )
            q_safe = mx.where(nonfinite[:, None], park_q[None, :], fwd.q_out)
            v_safe = mx.where(nonfinite[:, None], park_v[None, :], fwd.v_out)
            ws_safe = mx.where(nonfinite[:, None], park_v[None, :], fwd.ws_v_out)

            # ------------------------------------------------------------------
            # 5. 32-Link FK + BeyondMimic Reward/Term + 14-Body Metrics + Passive SC Probe
            # ------------------------------------------------------------------
            kin = sim.kin_fwd(q_safe, v_safe)
            bm = task_ops.bm_obs_rew_fwd(
                q_safe,
                v_safe,
                kin.xpos,
                kin.xquat_wxyz,
                kin.cvel,
                env_action,
                prev_env_action,
                ref_qpos_next,
                ref_bpos,
                ref_bquat,
                ref_blin,
                ref_bang,
                with_term_penalty=False,
                residual_action=False,
                action_rate_setpoint=False,
                dt=CONTROL_DT,
                anchor_pelvis=anchor_pelvis,
            )
            rew = mx.where(nonfinite, mx.zeros_like(bm.reward), _zero_nonfinite_mx(bm.reward))
            term = (bm.terminated > 0.5) | nonfinite

            (
                body_v,
                g_mpjpe_m,
                l_mpjpe_m,
                jerr_l1,
                jerr_l2,
                ori_body_rad,
                ori_root_rad,
                vel_err,
                acc_err,
                act_rate,
                jlim_viol,
                torque_sat_frac,
            ) = _compute_step_kinematic_metrics_mx(
                kin.xpos,
                kin.xquat_wxyz,
                kin.cvel,
                q_safe,
                v_safe,
                ctrl,
                env_action,
                prev_env_action,
                ref_qpos_next,
                ref_bpos,
                ref_bquat,
                ref_blin,
                prev_body_v,
                prev_ref_body_v,
                bm_link_idx_mx,
                kp_mx,
                kd_mx,
                effort_thr_mx,
                soft_lo_mx,
                soft_hi_mx,
            )

            active_i32 = active.astype(mx.int32)
            metric_active = active & (~nonfinite)
            m_f32 = metric_active.astype(mx.float32)
            m_i32 = metric_active.astype(mx.int32)
            acc_active = metric_active & has_prev_vel
            acc_f32 = acc_active.astype(mx.float32)
            acc_i32 = acc_active.astype(mx.int32)

            slot_steps = slot_steps + active_i32
            acc_return = acc_return + rew * m_f32
            acc_failed = acc_failed + (term & active).astype(mx.int32)
            acc_ori_bad = acc_ori_bad + ((ori_root_rad > STRICT_ORI_RAD) & metric_active).astype(mx.int32)
            acc_g_mpjpe = acc_g_mpjpe + _zero_nonfinite_mx(g_mpjpe_m) * m_f32
            acc_l_mpjpe = acc_l_mpjpe + _zero_nonfinite_mx(l_mpjpe_m) * m_f32
            acc_jerr_l1 = acc_jerr_l1 + _zero_nonfinite_mx(jerr_l1) * m_f32
            acc_jerr_l2 = acc_jerr_l2 + _zero_nonfinite_mx(jerr_l2) * m_f32
            acc_ori_body = acc_ori_body + _zero_nonfinite_mx(ori_body_rad) * m_f32
            acc_ori_root = acc_ori_root + _zero_nonfinite_mx(ori_root_rad) * m_f32
            acc_vel = acc_vel + _zero_nonfinite_mx(vel_err) * m_f32
            acc_acc = acc_acc + _zero_nonfinite_mx(acc_err) * acc_f32
            acc_acc_steps = acc_acc_steps + acc_i32
            acc_act_rate = acc_act_rate + _zero_nonfinite_mx(act_rate) * m_f32
            acc_jlim_viol = acc_jlim_viol + jlim_viol * m_f32
            acc_torque_sat = acc_torque_sat + _zero_nonfinite_mx(torque_sat_frac) * m_f32

            if sc_probe is not None:
                sc_dists = sc_probe.pair_dists(q_safe, q_stride=G1_NQ, q_offset=7)
                sc_pairs = mx.sum((sc_dists < 0.0).astype(mx.int32), axis=-1)
                sc_has = (sc_pairs > 0).astype(mx.int32)
                acc_sc_steps = acc_sc_steps + sc_has * m_i32
                acc_sc_pairs = acc_sc_pairs + sc_pairs * m_i32

            # ------------------------------------------------------------------
            # 6. State Advance & Park Done Slots
            # ------------------------------------------------------------------
            clip_end_reached = slot_steps >= slot_max_steps
            done = term | clip_end_reached
            slot_done = slot_done | (done & active)
            inactive_next = (~slot_valid) | slot_done

            q_sim = mx.where(inactive_next[:, None], park_q[None, :], q_safe)
            v_sim = mx.where(inactive_next[:, None], park_v[None, :], v_safe)
            ws_sim = mx.where(inactive_next[:, None], park_v[None, :], ws_safe)
            f_cur = mx.where(done, f_cur, f1)
            prev_a_nm = mx.where(active[:, None], a_nm, prev_a_nm)
            prev_env_action = mx.where(active[:, None], env_action, prev_env_action)
            prev_body_v = mx.where(active[:, None, None], body_v, prev_body_v)
            prev_ref_body_v = mx.where(active[:, None, None], ref_blin, prev_ref_body_v)
            has_prev_vel = has_prev_vel | active
            vector_steps += 1

            # ------------------------------------------------------------------
            # 7. Batched Slot Recycling & Flush (zero per-step host sync!)
            # ------------------------------------------------------------------
            if (vector_steps % refill_cadence) == 0:
                mx.eval(
                    q_sim, v_sim, ws_sim, f_cur, prev_a_nm, prev_env_action,
                    proprio_hist, is_fresh, prev_body_v, prev_ref_body_v, has_prev_vel,
                    slot_valid, slot_done, slot_steps, stats_acc,
                    acc_return, acc_failed, acc_ori_bad, acc_g_mpjpe, acc_l_mpjpe,
                    acc_jerr_l1, acc_jerr_l2, acc_ori_body, acc_ori_root,
                    acc_vel, acc_acc, acc_acc_steps, acc_act_rate, acc_jlim_viol,
                    acc_torque_sat, acc_sc_steps, acc_sc_pairs,
                )

                # Flush 32-bit GPU solver stats into 64-bit Python ints (overflow-proof!)
                st_np = np.asarray(stats_acc, dtype=np.uint64)
                stat_nonconv += int(st_np[0])
                stat_failed += int(st_np[1])
                stat_con_overflow += int(st_np[2])
                stat_total_substeps += int(st_np[3])
                stats_acc = mx.zeros((4,), dtype=mx.uint32)

                done_np = np.asarray(slot_done, dtype=bool)
                if np.any(done_np):
                    fin_ids = np.flatnonzero(done_np)
                    fin_mx = mx.array(fin_ids.astype(np.int32), dtype=mx.int32)

                    # Pull finished slot metrics to CPU and record into FP64 ClipEvalRecord
                    f_steps = np.asarray(slot_steps[fin_mx], dtype=np.int64)
                    f_ret = np.asarray(acc_return[fin_mx], dtype=np.float64)
                    f_fail = np.asarray(acc_failed[fin_mx], dtype=np.int64)
                    f_oribad = np.asarray(acc_ori_bad[fin_mx], dtype=np.int64)
                    f_gmp = np.asarray(acc_g_mpjpe[fin_mx], dtype=np.float64)
                    f_lmp = np.asarray(acc_l_mpjpe[fin_mx], dtype=np.float64)
                    f_jl1 = np.asarray(acc_jerr_l1[fin_mx], dtype=np.float64)
                    f_jl2 = np.asarray(acc_jerr_l2[fin_mx], dtype=np.float64)
                    f_ob = np.asarray(acc_ori_body[fin_mx], dtype=np.float64)
                    f_or = np.asarray(acc_ori_root[fin_mx], dtype=np.float64)
                    f_vel = np.asarray(acc_vel[fin_mx], dtype=np.float64)
                    f_acc = np.asarray(acc_acc[fin_mx], dtype=np.float64)
                    f_accs = np.asarray(acc_acc_steps[fin_mx], dtype=np.int64)
                    f_ar = np.asarray(acc_act_rate[fin_mx], dtype=np.float64)
                    f_jlv = np.asarray(acc_jlim_viol[fin_mx], dtype=np.float64)
                    f_tsat = np.asarray(acc_torque_sat[fin_mx], dtype=np.float64)
                    f_scs = np.asarray(acc_sc_steps[fin_mx], dtype=np.int64)
                    f_scp = np.asarray(acc_sc_pairs[fin_mx], dtype=np.int64)

                    for k_i, slot_idx in enumerate(fin_ids):
                        cid = int(slot_clip_id_np[slot_idx])
                        ppos = int(slot_push_pos_np[slot_idx])
                        clen = int(slot_len_np[slot_idx])
                        records_by_pos[ppos] = ClipEvalRecord(
                            name=str(motion_lib.names[cid]),
                            clip_idx=cid,
                            clip_len=clen,
                            steps=int(f_steps[k_i]),
                            return_sum=float(f_ret[k_i]),
                            failed=bool(f_fail[k_i] > 0),
                            ori_bad_steps=int(f_oribad[k_i]),
                            g_mpjpe_sum=float(f_gmp[k_i]),
                            l_mpjpe_sum=float(f_lmp[k_i]),
                            jerr_l1_sum=float(f_jl1[k_i]),
                            jerr_l2_sum=float(f_jl2[k_i]),
                            ori_body_sum=float(f_ob[k_i]),
                            ori_root_sum=float(f_or[k_i]),
                            vel_sum=float(f_vel[k_i]),
                            acc_sum=float(f_acc[k_i]),
                            acc_steps=int(f_accs[k_i]),
                            act_rate_sum=float(f_ar[k_i]),
                            jlim_viol_sum=float(f_jlv[k_i]),
                            torque_sat_sum=float(f_tsat[k_i]),
                            sc_steps=int(f_scs[k_i]),
                            sc_pairs_sum=int(f_scp[k_i]),
                        )
                    completed_clips += int(fin_ids.size)
                    if completed_clips >= num_clips:
                        break

                    # Zero accumulators & clear done/fresh state on all finished slots
                    n_fin = int(fin_ids.size)
                    z_f32 = mx.zeros((n_fin,), dtype=mx.float32)
                    z_i32 = mx.zeros((n_fin,), dtype=mx.int32)
                    z_bool = mx.zeros((n_fin,), dtype=mx.bool_)
                    slot_steps[fin_mx] = z_i32
                    slot_done[fin_mx] = z_bool
                    has_prev_vel[fin_mx] = z_bool
                    acc_return[fin_mx] = z_f32
                    acc_failed[fin_mx] = z_i32
                    acc_ori_bad[fin_mx] = z_i32
                    acc_g_mpjpe[fin_mx] = z_f32
                    acc_l_mpjpe[fin_mx] = z_f32
                    acc_jerr_l1[fin_mx] = z_f32
                    acc_jerr_l2[fin_mx] = z_f32
                    acc_ori_body[fin_mx] = z_f32
                    acc_ori_root[fin_mx] = z_f32
                    acc_vel[fin_mx] = z_f32
                    acc_acc[fin_mx] = z_f32
                    acc_acc_steps[fin_mx] = z_i32
                    acc_act_rate[fin_mx] = z_f32
                    acc_jlim_viol[fin_mx] = z_f32
                    acc_torque_sat[fin_mx] = z_f32
                    acc_sc_steps[fin_mx] = z_i32
                    acc_sc_pairs[fin_mx] = z_i32
                    prev_a_nm[fin_mx] = mx.zeros((n_fin, G1_NU), dtype=mx.float32)
                    prev_env_action[fin_mx] = mx.zeros((n_fin, G1_NU), dtype=mx.float32)
                    proprio_hist[fin_mx] = mx.zeros((n_fin, obs_hist, PROPRIO_DIM), dtype=mx.float32)
                    ws_sim[fin_mx] = mx.zeros((n_fin, G1_NV), dtype=mx.float32)

                    # Assign new clips to finished slots (up to remaining clips)
                    reset_count = min(n_fin, num_clips - next_clip)
                    if reset_count > 0:
                        rst_slots = fin_ids[:reset_count]
                        rst_mx = mx.array(rst_slots.astype(np.int32), dtype=mx.int32)
                        new_cids = ordered_clip_ids[next_clip : next_clip + reset_count]
                        new_ppos = ordered_push_pos[next_clip : next_clip + reset_count]
                        new_lens = ordered_lens[next_clip : next_clip + reset_count]
                        new_starts = ordered_starts[next_clip : next_clip + reset_count]
                        new_msteps = ordered_max_steps[next_clip : next_clip + reset_count]

                        new_f_mx = mx.array(new_starts, dtype=mx.int32)
                        rq, rv = _decode_reset_qpos_qvel(new_f_mx)
                        q_sim[rst_mx] = rq
                        v_sim[rst_mx] = rv
                        f_cur[rst_mx] = new_f_mx
                        slot_max_steps[rst_mx] = mx.array(new_msteps, dtype=mx.int32)
                        slot_push_id[rst_mx] = mx.array(new_ppos, dtype=mx.int32)
                        is_fresh[rst_mx] = mx.ones((reset_count,), dtype=mx.bool_)

                        slot_clip_id_np[rst_slots] = new_cids
                        slot_push_pos_np[rst_slots] = new_ppos
                        slot_len_np[rst_slots] = new_lens
                        next_clip += reset_count

                    if reset_count < n_fin:
                        idle_slots = fin_ids[reset_count:]
                        idle_mx = mx.array(idle_slots.astype(np.int32), dtype=mx.int32)
                        n_idle = int(idle_slots.size)
                        slot_valid[idle_mx] = mx.zeros((n_idle,), dtype=mx.bool_)
                        slot_valid_np[idle_slots] = False
                        q_sim[idle_mx] = mx.broadcast_to(park_q[None, :], (n_idle, G1_NQ))
                        v_sim[idle_mx] = mx.broadcast_to(park_v[None, :], (n_idle, G1_NV))

        eval_s = time.perf_counter() - t_eval_start
        peak_mlx_gb = (
            float(mx.get_peak_memory()) / (1024.0**3) if hasattr(mx, "get_peak_memory") else 0.0
        )
    finally:
        if did_bind_bones:
            sim.unbind_bones_ref_mmap()

    records: list[ClipEvalRecord] = []
    for pos, rec in enumerate(records_by_pos):
        if rec is None:
            raise RuntimeError(f"Internal error: missing ClipEvalRecord for selection slot {pos}")
        records.append(rec)

    sel_names = [motion_lib.names[i] for i in sel]
    extra_meta: dict[str, Any] = {
        "simulator": "motrixgrad_metal",
        "engine": "g1metal",
        "method": "mimicduo",
        "dataset": dataset_label or ("bones_seed" if is_bones else "lafan1"),
        "policy_type": policy.policy_type,
        "policy_mode": policy.policy_mode,
        "resolved_policy_mode": policy.resolved_policy_mode,
        "actor_key": policy.actor_key,
        "deployable_verified": True,
        "uses_residual_action": bool(policy.residual_action),
        "self_collision_physics": False,
        "sc_mode": "off",
        "self_contact_probe_enabled": bool(enable_self_contact_probe),
        "floor_friction": float(floor_friction),
        "dt": float(dt),
        "substeps": int(substeps),
        "max_iterations": int(max_iterations),
        "g1_model": str(model_path),
        "g1_dt": float(dt),
        "g1_substeps": int(substeps),
        "g1_max_iters": int(max_iterations),
        "g1_stats": {
            "nonconv": int(stat_nonconv),
            "failed": int(stat_failed),
            "con_overflow": int(stat_con_overflow),
            "total_substeps": int(stat_total_substeps),
            "substeps": int(stat_total_substeps),
        },
        "push_profile": push_profile,
        "push_seed": int(push_seed),
        "push_table_sha256": push_sha,
        "clip_names_sha256": compute_names_sha256(sel_names),
        "num_envs": int(W),
        "refill_every": int(refill_cadence),
        "vector_steps": int(vector_steps),
        "peak_mlx_gb": round(peak_mlx_gb, 3),
        "eval_s": round(eval_s, 3),
        "total_s": round(time.perf_counter() - t_total, 3),
    }
    if ckpt_label is not None:
        extra_meta["ckpt"] = ckpt_label

    return aggregate_eval_metrics(records, extra_meta=extra_meta)


def evaluate_in_memory_motrixgrad(
    motion_lib: BonesMotionLibMLX | LAFANMotionLib,
    policy: MimicDuoEvalPolicy,
    clip_indices: Sequence[int] | None = None,
    *,
    num_envs: int = 16384,
    baked_model: str | Path = DEFAULT_BAKED_MODEL,
    sc_bin: str | Path = DEFAULT_BAKED_CAPSULES,
    enable_self_contact_probe: bool = True,
    dt: float = 0.005,
    substeps: int = 4,
    max_iterations: int = 12,
    floor_friction: float = 1.0,
    max_steps: int | None = None,
    refill_every: int = 0,
    push_profile: str = "clean",
    push_seed: int = 0,
    compute_dtype: mx.Dtype | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate a live in-memory ``MimicDuoEvalPolicy`` + motion library on Metal MotrixGrad."""
    return run_motrixgrad_evaluation(
        motion_lib,
        policy,
        clip_indices,
        num_envs=num_envs,
        baked_model=baked_model,
        sc_bin=sc_bin,
        enable_self_contact_probe=enable_self_contact_probe,
        dt=dt,
        substeps=substeps,
        max_iterations=max_iterations,
        floor_friction=floor_friction,
        max_steps=max_steps,
        refill_every=refill_every,
        push_profile=push_profile,
        push_seed=push_seed,
        compute_dtype=compute_dtype,
    )


def evaluate_checkpoint_motrixgrad(
    ckpt_path: str | Path,
    *,
    dataset: str = "bones_seed",
    bones_dir: str | Path = DEFAULT_BONES_MMAP_DIR,
    lafan_dir: str | Path | None = None,
    baked_model: str | Path = DEFAULT_BAKED_MODEL,
    sc_bin: str | Path = DEFAULT_BAKED_CAPSULES,
    enable_self_contact_probe: bool = True,
    policy_mode: str = "ema",
    compute_dtype: str = "fp32",
    num_envs: int = 16384,
    clip_ids: Sequence[int] | None = None,
    hard_tail_json: str | Path | None = None,
    stratified: int = 0,
    max_clips: int = 0,
    max_steps: int | None = None,
    push_profile: str = "clean",
    push_seed: int = 0,
    floor_friction: float = 1.0,
    dt: float = 0.005,
    substeps: int = 4,
    max_iterations: int = 12,
    refill_every: int = 0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load a MimicDuo-Metal MLX checkpoint and evaluate it on Metal MotrixGrad GPU."""
    t_total = time.perf_counter()
    mx.set_default_device(mx.gpu)

    if dataset == "bones_seed":
        motion_lib: BonesMotionLibMLX | LAFANMotionLib = BonesMotionLibMLX(
            bones_dir,
            build_frame_tables=False,
            curr_cache_seed=None,
        )
    elif dataset == "lafan1":
        if lafan_dir is None:
            raise ValueError("Dataset 'lafan1' requires --lafan-dir <path>.")
        motion_lib = LAFANMotionLib(lafan_dir)
    else:
        raise ValueError(f"Unsupported dataset={dataset!r}; expected 'bones_seed' or 'lafan1'")

    selected = select_clip_indices(
        motion_lib.lengths_np,
        motion_lib.names,
        clip_ids=clip_ids,
        hard_tail_json=hard_tail_json,
        stratified=stratified,
        max_clips=max_clips,
    )

    dt_mx = mx.bfloat16 if str(compute_dtype).lower() == "bf16" else mx.float32
    policy = MimicDuoEvalPolicy.from_checkpoint(
        ckpt_path,
        policy_mode=policy_mode,
        compute_dtype=dt_mx,
        baked_model_path=baked_model,
    )

    result, per_clip = run_motrixgrad_evaluation(
        motion_lib,
        policy,
        selected,
        num_envs=num_envs,
        baked_model=baked_model,
        sc_bin=sc_bin,
        enable_self_contact_probe=enable_self_contact_probe,
        dt=dt,
        substeps=substeps,
        max_iterations=max_iterations,
        floor_friction=floor_friction,
        max_steps=max_steps,
        refill_every=refill_every,
        push_profile=push_profile,
        push_seed=push_seed,
        compute_dtype=dt_mx,
        dataset_label=dataset,
        ckpt_label=str(Path(ckpt_path).resolve()),
    )
    result["total_s"] = round(time.perf_counter() - t_total, 3)
    return result, per_clip


# ============================================================================
# CLI Entrypoint
# ============================================================================


def _parse_clip_ids(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        toks = p.read_text(encoding="utf-8").replace(",", " ").split()
    else:
        toks = raw.replace(",", " ").split()
    return [int(t) for t in toks if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Native Apple Silicon Metal MotrixGrad Full-Library Evaluator for MimicDuo."
    )
    ap.add_argument("--ckpt", type=Path, required=True, help="MimicDuo-Metal MLX checkpoint dir or .npz")
    ap.add_argument("--dataset", default="bones_seed", choices=("bones_seed", "lafan1"))
    ap.add_argument("--bones-dir", type=Path, default=DEFAULT_BONES_MMAP_DIR)
    ap.add_argument(
        "--lafan-dir",
        type=Path,
        default=None,
        help="Directory containing 50 Hz LAFAN1 *_{tag}.npz caches (for --dataset lafan1)",
    )
    ap.add_argument("--baked-model", type=Path, default=DEFAULT_BAKED_MODEL)
    ap.add_argument("--sc-bin", type=Path, default=DEFAULT_BAKED_CAPSULES)
    ap.add_argument(
        "--no-self-contact-probe",
        action="store_true",
        default=False,
        help="Disable Metal capsule self-contact passive probe",
    )
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument("--compute-dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument(
        "--num-envs",
        type=int,
        default=16384,
        help="Max parallel Metal MotrixGrad worlds (auto-capped to min(num_envs, len(clip_ids)))",
    )
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--max-iters", type=int, default=12)
    ap.add_argument("--floor-friction", type=float, default=1.0)
    ap.add_argument(
        "--refill-every",
        type=int,
        default=0,
        help="Slot-recycling check cadence in steps (0 = auto: 1 for <=256 clips, 10 for >256)",
    )
    ap.add_argument("--clip-ids", default=None, help="Comma-separated clip indices or file path")
    ap.add_argument("--max-clips", type=int, default=0, help="Cap total clips evaluated (0 = no cap)")
    ap.add_argument("--stratified", type=int, default=0, help="Deterministic length-stratified N clips")
    ap.add_argument("--hard-tail-json", type=Path, default=None, help="Hard-Tail clip list JSON (e.g. 2,446 clips)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional per-clip step cap (0 = full clip)")
    ap.add_argument("--push-profile", default="clean", choices=tuple(PUSH_PROFILES))
    ap.add_argument("--push-seed", type=int, default=0)
    ap.add_argument("--save-per-clip", action="store_true", default=False)
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result, per_clip = evaluate_checkpoint_motrixgrad(
        args.ckpt,
        dataset=args.dataset,
        bones_dir=args.bones_dir,
        lafan_dir=args.lafan_dir,
        baked_model=args.baked_model,
        sc_bin=args.sc_bin,
        enable_self_contact_probe=not args.no_self_contact_probe,
        policy_mode=args.policy_mode,
        compute_dtype=args.compute_dtype,
        num_envs=args.num_envs,
        clip_ids=_parse_clip_ids(args.clip_ids),
        hard_tail_json=args.hard_tail_json,
        stratified=args.stratified,
        max_clips=args.max_clips,
        max_steps=args.max_steps if args.max_steps > 0 else None,
        push_profile=args.push_profile,
        push_seed=args.push_seed,
        floor_friction=args.floor_friction,
        dt=args.dt,
        substeps=args.substeps,
        max_iterations=args.max_iters,
        refill_every=args.refill_every,
    )
    payload = dict(result)
    if args.save_per_clip:
        payload["per_clip"] = per_clip
    if args.out is not None:
        atomic_write_json(args.out, payload)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
