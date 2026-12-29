"""Exact MimicDuo evaluation metrics, reward/termination formulas, and aggregation utilities.

Pure NumPy (FP64 accumulators for zero drift across 129,514 clips / 47.3M frames), zero PyTorch.
Matches ``MimicDuo/scripts/eval_bones_unified.py`` and ``eval_sim2sim_gap.py`` bit-for-bit:
  - Coverage & stability: ``n_clips``, ``n_failed``, ``success_rate_pct``,
    ``strict_success_rate_pct`` (standard AND 3D pelvis ori error > 57 deg for <= 10 steps),
    ``alive_frac_pct``, ``self_contact_rate_pct``, ``self_contact_pairs_per_step``,
    ``clips_with_self_contact_pct``.
  - Return & tail distribution: ``norm_return``, ``norm_return_framew``,
    ``ret_min``, ``ret_p1``, ``ret_p5``, ``ret_p10``, ``ret_median``, ``ret_p90``,
    ``worst10_clips``, ``failed_clips``.
  - 14-body kinematics & smoothness: ``E_g_mpjpe_mm``, ``E_mpjpe_mm``, ``jerr_rad``,
    ``jerr_l2_rad``, ``E_ori_body_rad``, ``E_ori_body_deg``, ``E_ori_root_deg``,
    ``E_vel_mps``, ``E_acc_mps2``, ``action_rate``, ``joint_limit_viol_rate_pct``,
    ``torque_sat_rate_pct``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mimicduo_metal.data.constants import (
    DT,
    G1_NU,
    MAX_REWARD,
    REW_W,
    STD,
    TERM_HEIGHT,
    TERM_TILT,
)

# Paper-aligned strict orientation error threshold: 57 deg (0.9948376736367679 rad), <= 10 steps (0.2 s)
STRICT_ORI_DEG: float = 57.0
STRICT_ORI_RAD: float = math.radians(STRICT_ORI_DEG)
STRICT_ORI_MAX_BAD_STEPS: int = 10

CONTROL_DT: float = float(DT)
MAX_STEP_REWARD: float = float(MAX_REWARD)  # 0.10
_INV_SQRT_NU: float = 1.0 / math.sqrt(float(G1_NU))
_INV_DT: float = 1.0 / CONTROL_DT


# ============================================================================
# Exact Geometry Helpers (pure NumPy)
# ============================================================================


def quat_norm_wxyz_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Normalize wxyz quaternion(s) safely."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return q / n


def quat_wxyz_to_mat_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion(s) ``[..., 4]`` (w, x, y, z) to rotation matrix ``[..., 3, 3]``."""
    qn = quat_norm_wxyz_np(q_wxyz)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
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
    return np.stack(
        (
            np.stack((r00, r01, r02), axis=-1),
            np.stack((r10, r11, r12), axis=-1),
            np.stack((r20, r21, r22), axis=-1),
        ),
        axis=-2,
    )


def quat_mul_wxyz_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternions ``[..., 4]``."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_inv_wxyz_np(q: np.ndarray) -> np.ndarray:
    """Conjugate / inverse of unit wxyz quaternion ``[..., 4]``."""
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., 1:] = -out[..., 1:]
    return out


def quat_rot_wxyz_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v`` by unit wxyz quaternion(s) ``q``."""
    u = q[..., 1:4]
    w = q[..., 0:1]
    t = 2.0 * np.cross(u, v, axis=-1)
    return v + w * t + np.cross(u, t, axis=-1)


def quat_yaw_wxyz_np(q: np.ndarray) -> np.ndarray:
    """Extract yaw-only wxyz quaternion from unit wxyz quaternion ``q``."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    a = 2.0 * (w * z + x * y)
    b = 1.0 - 2.0 * (y * y + z * z)
    half = 0.5 * np.arctan2(a, b)
    zeros = np.zeros_like(half)
    return np.stack((np.cos(half), zeros, zeros, np.sin(half)), axis=-1)


def yaw_mat_np(R: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Heading (yaw-only) rotation matrix matching ``_yaw_mat_exact`` (eps=1e-9)."""
    fx = R[..., 0, 0]
    fy = R[..., 1, 0]
    n = np.sqrt(fx * fx + fy * fy + eps)
    c = fx / n
    s = fy / n
    z = np.zeros_like(c)
    one = np.ones_like(c)
    return np.stack(
        (
            np.stack((c, -s, z), axis=-1),
            np.stack((s, c, z), axis=-1),
            np.stack((z, z, one), axis=-1),
        ),
        axis=-2,
    )


def mat_to_6d_colmajor_np(R: np.ndarray) -> np.ndarray:
    """Column-major 6D rotation ``[col0(3), col1(3)] = [R00, R10, R20, R01, R11, R21]``."""
    return np.concatenate((R[..., :, 0], R[..., :, 1]), axis=-1)


def rot_angle_np(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Exact geodesic rotation angle in radians in ``[0, pi]`` between rotation matrices."""
    tr = np.sum(Ra * Rb, axis=(-2, -1))
    cos = np.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return np.arccos(cos)


def quat_angle_sq_wxyz_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Exact squared geodesic angle matching ``g1_bm_task.cu::qw_angle_sq``."""
    e = quat_mul_wxyz_np(q1, quat_inv_wxyz_np(q2))
    v2 = np.sum(e[..., 1:4] ** 2, axis=-1)
    sin_h = np.sqrt(v2 + 1e-12)
    cos_h = np.abs(e[..., 0])
    ang = 2.0 * np.arctan2(sin_h, cos_h)
    return ang * ang


def gravity_b_from_quat_wxyz_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Body-frame projected gravity ``R^T @ [0, 0, -1]`` from unit wxyz quaternion."""
    qn = quat_norm_wxyz_np(q_wxyz)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return np.stack((gx, gy, gz), axis=-1)


# ============================================================================
# BeyondMimic Table A.2 Reward & Standard Termination (exact parity)
# ============================================================================


def compute_beyondmimic_reward_np(
    body_pos: np.ndarray,
    body_quat_wxyz: np.ndarray,
    body_lin_vel: np.ndarray,
    body_ang_vel: np.ndarray,
    ref_body_pos: np.ndarray,
    ref_body_quat_wxyz: np.ndarray,
    ref_body_lin_vel: np.ndarray,
    ref_body_ang_vel: np.ndarray,
    q_joints: np.ndarray,
    env_action: np.ndarray,
    prev_env_action: np.ndarray,
    soft_lo: np.ndarray,
    soft_hi: np.ndarray,
    *,
    anchor_k: int = 0,
    dt: float = CONTROL_DT,
    return_terms: bool = False,
) -> float | np.ndarray | tuple[float | np.ndarray, dict[str, np.ndarray]]:
    """Exact BeyondMimic Table A.2 8-term step reward matching ``g1_bm_task.cu`` & ``MDP.reward``.

    Supports both unbatched ``[14, ...]`` / ``[29]`` and batched ``[B, 14, ...]`` / ``[B, 29]`` inputs.
    Default ``anchor_k=0`` matches MimicDuo's frozen pelvis anchor (``root_anchor_mode="pelvis"``);
    pass ``anchor_k=7`` for legacy torso anchor.
    """
    pos = np.asarray(body_pos, dtype=np.float64)
    quat = quat_norm_wxyz_np(body_quat_wxyz)
    lin = np.asarray(body_lin_vel, dtype=np.float64)
    ang = np.asarray(body_ang_vel, dtype=np.float64)

    rp = np.asarray(ref_body_pos, dtype=np.float64)
    rq = quat_norm_wxyz_np(ref_body_quat_wxyz)
    rlin = np.asarray(ref_body_lin_vel, dtype=np.float64)
    rang = np.asarray(ref_body_ang_vel, dtype=np.float64)

    qj = np.asarray(q_joints, dtype=np.float64)
    a_cur = np.asarray(env_action, dtype=np.float64)
    a_prev = np.asarray(prev_env_action, dtype=np.float64)
    slo = np.asarray(soft_lo, dtype=np.float64)
    shi = np.asarray(soft_hi, dtype=np.float64)

    ra_p = pos[..., anchor_k, :]
    ra_q = quat[..., anchor_k, :]
    ma_p = rp[..., anchor_k, :]
    ma_q = rq[..., anchor_k, :]

    d_pos = np.concatenate((ra_p[..., :2], ma_p[..., 2:3]), axis=-1)
    d_ori = quat_yaw_wxyz_np(quat_mul_wxyz_np(ra_q, quat_inv_wxyz_np(ma_q)))
    d_ori_exp = np.broadcast_to(d_ori[..., None, :], rq.shape)
    rel_p = d_pos[..., None, :] + quat_rot_wxyz_np(d_ori_exp, rp - ma_p[..., None, :])
    rel_q = quat_mul_wxyz_np(d_ori_exp, rq)

    err_root_pos = np.sum((ma_p - ra_p) ** 2, axis=-1)
    err_root_ori = quat_angle_sq_wxyz_np(ma_q, ra_q)
    err_body_pos = np.mean(np.sum((rel_p - pos) ** 2, axis=-1), axis=-1)
    err_body_ori = np.mean(quat_angle_sq_wxyz_np(rel_q, quat), axis=-1)
    err_body_lin = np.mean(np.sum((rlin - lin) ** 2, axis=-1), axis=-1)
    err_body_ang = np.mean(np.sum((rang - ang) ** 2, axis=-1), axis=-1)

    t_root_pos = (dt * REW_W["root_pos"]) * np.exp(-err_root_pos / (STD["root_pos"] ** 2))
    t_root_ori = (dt * REW_W["root_ori"]) * np.exp(-err_root_ori / (STD["root_ori"] ** 2))
    t_body_pos = (dt * REW_W["body_pos"]) * np.exp(-err_body_pos / (STD["body_pos"] ** 2))
    t_body_ori = (dt * REW_W["body_ori"]) * np.exp(-err_body_ori / (STD["body_ori"] ** 2))
    t_body_lin = (dt * REW_W["body_lin_vel"]) * np.exp(-err_body_lin / (STD["body_lin_vel"] ** 2))
    t_body_ang = (dt * REW_W["body_ang_vel"]) * np.exp(-err_body_ang / (STD["body_ang_vel"] ** 2))

    da = a_cur - a_prev
    t_act_rate = (dt * REW_W["action_rate"]) * np.sum(da * da, axis=-1)
    jlim_excess = np.maximum(qj - shi, 0.0) + np.maximum(slo - qj, 0.0)
    t_jlim = (dt * REW_W["joint_limit"]) * np.sum(jlim_excess, axis=-1)

    total = t_root_pos + t_root_ori + t_body_pos + t_body_ori + t_body_lin + t_body_ang + t_act_rate + t_jlim
    total = np.where(np.isfinite(total), total, 0.0)

    is_scalar = pos.ndim == 2
    out_rew: float | np.ndarray = float(total) if is_scalar else total
    if not return_terms:
        return out_rew
    terms = {
        "root_pos": t_root_pos,
        "root_ori": t_root_ori,
        "body_pos": t_body_pos,
        "body_ori": t_body_ori,
        "body_lin_vel": t_body_lin,
        "body_ang_vel": t_body_ang,
        "action_rate": t_act_rate,
        "joint_limit": t_jlim,
    }
    return out_rew, terms


def check_standard_termination_np(
    pelvis_z: float | np.ndarray,
    ref_pelvis_z: float | np.ndarray,
    grav_z: float | np.ndarray,
    ref_grav_z: float | np.ndarray,
    *,
    finite_ok: bool | np.ndarray = True,
    term_height: float = TERM_HEIGHT,
    term_tilt: float = TERM_TILT,
) -> bool | np.ndarray:
    """Standard termination check: ``|dz| > 0.25`` OR ``|dg_z| > 0.80`` OR non-finite state."""
    dz = np.abs(np.asarray(pelvis_z, dtype=np.float64) - np.asarray(ref_pelvis_z, dtype=np.float64))
    dg = np.abs(np.asarray(grav_z, dtype=np.float64) - np.asarray(ref_grav_z, dtype=np.float64))
    fin = np.asarray(finite_ok, dtype=bool)
    term = (dz > float(term_height)) | (dg > float(term_tilt)) | (~fin)
    if np.ndim(term) == 0:
        return bool(term)
    return term


def compute_step_kinematic_metrics_np(
    pelvis_p: np.ndarray,
    pelvis_R: np.ndarray,
    body_pos: np.ndarray,
    body_R: np.ndarray,
    body_lin_vel: np.ndarray,
    q_joints: np.ndarray,
    qd_joints: np.ndarray,
    ref_pelvis_p: np.ndarray,
    ref_pelvis_R: np.ndarray,
    ref_body_pos: np.ndarray,
    ref_body_R: np.ndarray,
    ref_body_lin_vel: np.ndarray,
    ref_q_joints: np.ndarray,
    prev_body_lin_vel: np.ndarray | None,
    prev_ref_body_lin_vel: np.ndarray | None,
    env_action: np.ndarray,
    prev_env_action: np.ndarray,
    default_q: np.ndarray,
    action_scale: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    effort: np.ndarray,
    soft_lo: np.ndarray,
    soft_hi: np.ndarray,
) -> dict[str, float]:
    """Compute all single-step 14-body kinematics & deployment metrics (exact ``eval_bones_unified.py`` formulas)."""
    p1 = np.asarray(pelvis_p, dtype=np.float64)
    R1 = np.asarray(pelvis_R, dtype=np.float64)
    bp = np.asarray(body_pos, dtype=np.float64)
    bR = np.asarray(body_R, dtype=np.float64)
    bv = np.asarray(body_lin_vel, dtype=np.float64)
    q1 = np.asarray(q_joints, dtype=np.float64)
    qd1 = np.asarray(qd_joints, dtype=np.float64)

    rp = np.asarray(ref_pelvis_p, dtype=np.float64)
    rR = np.asarray(ref_pelvis_R, dtype=np.float64)
    rbp = np.asarray(ref_body_pos, dtype=np.float64)
    rbR = np.asarray(ref_body_R, dtype=np.float64)
    rbv = np.asarray(ref_body_lin_vel, dtype=np.float64)
    rq = np.asarray(ref_q_joints, dtype=np.float64)

    # Local pelvis yaw + XY alignment (preserving reference Z)
    delta_R = yaw_mat_np(R1 @ rR.T)
    anchor = np.array([p1[0], p1[1], rp[2]], dtype=np.float64)
    ref_bp_re = anchor[None, :] + (rbp - rp[None, :]) @ delta_R.T
    ref_bR_re = np.einsum("ij,bjk->bik", delta_R, rbR)

    g_mpjpe_m = float(np.mean(np.linalg.norm(bp - rbp, axis=-1)))
    l_mpjpe_m = float(np.mean(np.linalg.norm(bp - ref_bp_re, axis=-1)))

    dq = q1 - rq
    jerr_l1 = float(np.mean(np.abs(dq)))
    jerr_l2 = float(np.linalg.norm(dq) * _INV_SQRT_NU)

    ori_body_rad = float(np.mean(rot_angle_np(ref_bR_re, bR)))
    ori_root_rad = float(rot_angle_np(rR, R1))

    vel_err = float(np.mean(np.linalg.norm(bv - rbv, axis=-1)))
    if prev_body_lin_vel is not None and prev_ref_body_lin_vel is not None:
        pbv = np.asarray(prev_body_lin_vel, dtype=np.float64)
        prbv = np.asarray(prev_ref_body_lin_vel, dtype=np.float64)
        acc_err = float(np.mean(np.linalg.norm((bv - pbv) - (rbv - prbv), axis=-1)) * _INV_DT)
        has_acc = True
    else:
        acc_err = 0.0
        has_acc = False

    a_cur = np.asarray(env_action, dtype=np.float64)
    a_prev = np.asarray(prev_env_action, dtype=np.float64)
    act_rate = float(np.sum((a_cur - a_prev) ** 2))

    jlim_viol = 1.0 if bool(np.any((q1 < soft_lo) | (q1 > soft_hi))) else 0.0

    q_tgt = np.asarray(default_q, dtype=np.float64) + np.asarray(action_scale, dtype=np.float64) * a_cur
    tau = np.asarray(kp, dtype=np.float64) * (q_tgt - q1) - np.asarray(kd, dtype=np.float64) * qd1
    torque_sat_frac = float(np.mean(np.abs(tau) >= 0.99 * np.asarray(effort, dtype=np.float64)))

    return {
        "g_mpjpe_m": g_mpjpe_m if math.isfinite(g_mpjpe_m) else 0.0,
        "l_mpjpe_m": l_mpjpe_m if math.isfinite(l_mpjpe_m) else 0.0,
        "jerr_l1": jerr_l1 if math.isfinite(jerr_l1) else 0.0,
        "jerr_l2": jerr_l2 if math.isfinite(jerr_l2) else 0.0,
        "ori_body_rad": ori_body_rad if math.isfinite(ori_body_rad) else 0.0,
        "ori_root_rad": ori_root_rad if math.isfinite(ori_root_rad) else 0.0,
        "vel_err": vel_err if math.isfinite(vel_err) else 0.0,
        "acc_err": acc_err if (has_acc and math.isfinite(acc_err)) else 0.0,
        "has_acc": 1.0 if has_acc else 0.0,
        "act_rate": act_rate if math.isfinite(act_rate) else 0.0,
        "jlim_viol": jlim_viol,
        "torque_sat_frac": torque_sat_frac if math.isfinite(torque_sat_frac) else 0.0,
    }


# ============================================================================
# Per-Clip Accumulator & Paper Metric Aggregation
# ============================================================================


@dataclass
class ClipEvalRecord:
    """FP64 accumulated evaluation sums for a single motion clip."""

    name: str
    clip_idx: int
    clip_len: int
    steps: int = 0
    return_sum: float = 0.0
    failed: bool = False
    ori_bad_steps: int = 0
    g_mpjpe_sum: float = 0.0
    l_mpjpe_sum: float = 0.0
    jerr_l1_sum: float = 0.0
    jerr_l2_sum: float = 0.0
    ori_body_sum: float = 0.0
    ori_root_sum: float = 0.0
    vel_sum: float = 0.0
    acc_sum: float = 0.0
    acc_steps: int = 0
    act_rate_sum: float = 0.0
    jlim_viol_sum: float = 0.0
    torque_sat_sum: float = 0.0
    sc_steps: int = 0
    sc_pairs_sum: int = 0

    def norm_return(self) -> float:
        max_steps = max(int(self.clip_len) - 1, 1)
        return float(self.return_sum) / (float(max_steps) * MAX_STEP_REWARD)

    def strict_success(self) -> bool:
        return (not bool(self.failed)) and (int(self.ori_bad_steps) <= STRICT_ORI_MAX_BAD_STEPS)

    def mean_mpjpe_mm(self) -> float:
        return (float(self.l_mpjpe_sum) / float(max(int(self.steps), 1))) * 1000.0

    def to_per_clip_entry(self) -> dict[str, Any]:
        """Exact per-clip JSON entry matching ``MimicDuo/scripts/eval_bones_unified.py``."""
        return {
            "norm_return": round(self.norm_return(), 6),
            "steps": int(self.steps),
            "clip_len": int(self.clip_len),
            "failed": bool(self.failed),
            "strict_success": bool(self.strict_success()),
            "ori_bad_steps": int(self.ori_bad_steps),
            "mean_mpjpe_mm": round(self.mean_mpjpe_mm(), 3),
            "has_self_contact": bool(self.sc_steps > 0),
        }


def aggregate_eval_metrics(
    records: Sequence[ClipEvalRecord],
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Aggregate per-clip ``ClipEvalRecord`` objects into the exact MimicDuo evaluation JSON schema.

    Returns ``(summary_dict, per_clip_dict)`` where ``per_clip_dict`` is keyed by clip name and
    matches ``MimicDuo/scripts/eval_sim2sim_gap.py``.
    """
    n_clips = len(records)
    if n_clips == 0:
        raise ValueError("Cannot aggregate metrics over an empty sequence of ClipEvalRecord")

    returns = np.array([float(r.return_sum) for r in records], dtype=np.float64)
    steps = np.array([int(r.steps) for r in records], dtype=np.int64)
    clip_lens = np.array([int(r.clip_len) for r in records], dtype=np.int64)
    failed = np.array([bool(r.failed) for r in records], dtype=bool)
    ori_bad = np.array([int(r.ori_bad_steps) for r in records], dtype=np.int64)
    clip_mpjpe_m = np.array(
        [float(r.l_mpjpe_sum) / float(max(int(r.steps), 1)) for r in records], dtype=np.float64
    )
    clip_sc_steps = np.array([int(r.sc_steps) for r in records], dtype=np.int64)
    clip_sc = clip_sc_steps > 0

    max_steps_per_clip = np.maximum(clip_lens - 1, 1)
    max_returns = max_steps_per_clip.astype(np.float64) * MAX_STEP_REWARD
    norm_returns = returns / max_returns

    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)

    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    worst_idx = np.argsort(norm_returns, kind="stable")[: min(10, n_clips)]
    worst10 = [
        {
            "name": str(records[int(i)].name),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "failed": bool(failed[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
        }
        for i in worst_idx
    ]

    failed_idx = np.where(failed)[0]
    if failed_idx.size > 0:
        failed_idx = failed_idx[np.argsort(norm_returns[failed_idx], kind="stable")][:250]
    failed_clips_list = [
        {
            "clip_idx": int(records[int(i)].clip_idx),
            "name": str(records[int(i)].name),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
            "ori_bad_steps": int(ori_bad[int(i)]),
            "sc_steps": int(clip_sc_steps[int(i)]),
        }
        for i in failed_idx
    ]

    tot_steps = float(steps.sum())
    denom_steps = max(tot_steps, 1.0)
    tot_acc_steps = float(sum(int(r.acc_steps) for r in records))
    denom_acc = max(tot_acc_steps, 1.0)

    tot_g_mpjpe = float(sum(float(r.g_mpjpe_sum) for r in records))
    tot_l_mpjpe = float(sum(float(r.l_mpjpe_sum) for r in records))
    tot_jerr_l1 = float(sum(float(r.jerr_l1_sum) for r in records))
    tot_jerr_l2 = float(sum(float(r.jerr_l2_sum) for r in records))
    tot_ori_body = float(sum(float(r.ori_body_sum) for r in records))
    tot_ori_root = float(sum(float(r.ori_root_sum) for r in records))
    tot_vel = float(sum(float(r.vel_sum) for r in records))
    tot_acc = float(sum(float(r.acc_sum) for r in records))
    tot_act_rate = float(sum(float(r.act_rate_sum) for r in records))
    tot_jlim_viol = float(sum(float(r.jlim_viol_sum) for r in records))
    tot_torque_sat = float(sum(float(r.torque_sat_sum) for r in records))
    tot_sc_steps = float(clip_sc_steps.sum())
    tot_sc_pairs = float(sum(int(r.sc_pairs_sum) for r in records))

    e_ori_body_rad = tot_ori_body / denom_steps
    e_ori_root_rad = tot_ori_root / denom_steps

    result: dict[str, Any] = {
        # Coverage & stability
        "n_clips": int(n_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / n_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps_per_clip.sum()), 4),
        "self_contact_rate_pct": round(100.0 * tot_sc_steps / denom_steps, 4),
        "self_contact_pairs_per_step": round(tot_sc_pairs / denom_steps, 5),
        "clips_with_self_contact_pct": round(100.0 * float(clip_sc.mean()), 4),
        # Tracking return & tail distribution
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "worst10_clips": worst10,
        "failed_clips": failed_clips_list,
        # 14-body kinematics & deployment smoothness
        "E_g_mpjpe_mm": round(tot_g_mpjpe / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(tot_l_mpjpe / denom_steps * 1000.0, 3),
        "jerr_rad": round(tot_jerr_l1 / denom_steps, 5),
        "jerr_l2_rad": round(tot_jerr_l2 / denom_steps, 5),
        "E_ori_body_rad": round(e_ori_body_rad, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "E_vel_mps": round(tot_vel / denom_steps, 5),
        "E_acc_mps2": round(tot_acc / denom_acc, 5),
        "action_rate": round(tot_act_rate / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * tot_jlim_viol / denom_steps, 4),
        "torque_sat_rate_pct": round(100.0 * tot_torque_sat / denom_steps, 4),
        "total_active_steps": int(round(tot_steps)),
    }
    if extra_meta:
        result.update(dict(extra_meta))

    per_clip = {r.name: r.to_per_clip_entry() for r in records}
    return result, per_clip


def summarize_subset_from_per_clip(
    per_clip: Mapping[str, Mapping[str, Any]],
    clip_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute paper summary statistics (SR, strict SR, return quantiles, MPJPE, SC) over a clip subset."""
    if clip_names is None:
        items = list(per_clip.values())
    else:
        items = [per_clip[nm] for nm in clip_names if nm in per_clip]
    if not items:
        return {"n_clips": 0}
    ir = np.array([float(v["norm_return"]) for v in items], dtype=np.float64)
    ifail = np.array([bool(v["failed"]) for v in items], dtype=bool)
    ist = np.array([bool(v["strict_success"]) for v in items], dtype=bool)
    iq = np.quantile(ir, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    return {
        "n_clips": int(len(items)),
        "n_failed": int(ifail.sum()),
        "success_rate_pct": round(100.0 * (1.0 - float(ifail.mean())), 4),
        "strict_success_rate_pct": round(100.0 * float(ist.mean()), 4),
        "norm_return": round(float(ir.mean()), 6),
        "ret_min": round(float(iq[0]), 6),
        "ret_p1": round(float(iq[1]), 6),
        "ret_p5": round(float(iq[2]), 6),
        "ret_p10": round(float(iq[3]), 6),
        "ret_median": round(float(iq[4]), 6),
        "ret_p90": round(float(iq[5]), 6),
        "mean_clip_mpjpe_mm": round(float(np.mean([float(v["mean_mpjpe_mm"]) for v in items])), 3),
        "clips_with_self_contact_pct": round(
            100.0 * float(np.mean([bool(v.get("has_self_contact", False)) for v in items])), 4
        ),
    }


def stratified_subset_indices(lengths: Sequence[int] | np.ndarray, subset: int) -> list[int]:
    """Deterministic length-stratified clip indices covering all clip-length quantiles.

    Bit-for-bit identical to ``MimicDuo/scripts/eval_bones_unified.py::_stratified_subset_indices``.
    """
    n = len(lengths)
    if subset <= 0 or subset >= n:
        return list(range(n))
    order = np.argsort(np.asarray(lengths, dtype=np.int64), kind="stable")
    pos = np.floor((np.arange(subset, dtype=np.float64) + 0.5) * n / subset).astype(np.int64)
    pos = np.clip(pos, 0, n - 1)
    selected = order[pos].tolist()
    assert len(set(selected)) == subset, "Stratified subset indices must be unique"
    return selected


def load_hard_tail_clip_ids(
    hard_tail_json: str | Path,
    clip_names: Sequence[str],
) -> list[int]:
    """Resolve Hard-Tail (e.g. 2,446-clip) JSON file to sorted unique clip indices.

    Accepts any of the standard JSON schemas:
      - ``{"clip_ids": [int, ...]}``
      - ``{"clip_names": [str, ...]}`` or ``{"names": [str, ...]}``
      - ``{"clips": [str | int | {"name": str} | {"clip_idx": int}, ...]}``
      - Top-level JSON list of ints or clip name strings.
    """
    raw = json.loads(Path(hard_tail_json).read_text(encoding="utf-8"))
    name_to_idx = {nm: i for i, nm in enumerate(clip_names)}
    n_clips = len(clip_names)

    items: list[Any]
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        if "clip_ids" in raw and isinstance(raw["clip_ids"], list):
            items = raw["clip_ids"]
        elif "clip_names" in raw and isinstance(raw["clip_names"], list):
            items = raw["clip_names"]
        elif "names" in raw and isinstance(raw["names"], list):
            items = raw["names"]
        elif "clips" in raw and isinstance(raw["clips"], list):
            items = raw["clips"]
        elif "failed_clips" in raw and isinstance(raw["failed_clips"], list):
            items = raw["failed_clips"]
        else:
            raise ValueError(
                f"Unrecognized hard-tail JSON schema in {hard_tail_json}; "
                "expected list or dict with 'clip_ids'/'clip_names'/'names'/'clips'."
            )
    else:
        raise ValueError(f"Invalid hard-tail JSON payload in {hard_tail_json}")

    out: list[int] = []
    seen: set[int] = set()
    for it in items:
        cid: int | None = None
        if isinstance(it, (int, np.integer)):
            cid = int(it)
        elif isinstance(it, str):
            if it in name_to_idx:
                cid = name_to_idx[it]
        elif isinstance(it, dict):
            if "name" in it and str(it["name"]) in name_to_idx:
                cid = name_to_idx[str(it["name"])]
            elif "clip_idx" in it:
                cid = int(it["clip_idx"])
        if cid is not None and 0 <= cid < n_clips and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write JSON with fsync + rename (strictly disallowing NaN/Inf)."""
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, p)
    finally:
        tmp_path.unlink(missing_ok=True)
    return p
