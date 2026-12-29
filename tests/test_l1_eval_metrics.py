"""Comprehensive L1 tests for MimicDuo-Only evaluation metrics, policy runner, CPU MuJoCo 4.2.0,
Sim2Sim gap auditor, LAFAN1 reserved entrypoint, and PyTorch-compatible checkpoint exporter.
"""

from __future__ import annotations

import json
import math
import py_compile
from pathlib import Path
from typing import Any

import mlx.core as mx
import mujoco
import numpy as np
import pytest

from mimicduo_metal.data.bones_motion import (
    DEFAULT_LAFAN_CACHE_TAG,
    BonesMotionLibMLX,
    LAFANMotionLib,
    compute_names_sha256,
)
from mimicduo_metal.data.constants import (
    BM_BODIES,
    BM_NUM_BODIES,
    BM_PI_BODY_DIM,
    G1_NU,
    Q0_NP_F32,
    G1RobotConst,
)
from mimicduo_metal.eval.eval_mujoco_cpu import (
    DEFAULT_SCENE_XML,
    _count_self_contact_pairs,
    build_mujoco_eval_models,
    evaluate_checkpoint_mujoco_cpu,
    evaluate_in_memory_mujoco_cpu,
    select_clip_indices,
)
from mimicduo_metal.eval.eval_sim2sim import (
    compare_sim2sim_jsons,
    compare_sim2sim_results,
    main as sim2sim_main,
)
from mimicduo_metal.eval.export_torch_ckpt import (
    export_checkpoint_to_torch_bundle,
    export_models_to_torch_bundle,
)
from mimicduo_metal.eval.metrics import (
    MAX_STEP_REWARD,
    STRICT_ORI_MAX_BAD_STEPS,
    STRICT_ORI_RAD,
    ClipEvalRecord,
    aggregate_eval_metrics,
    check_standard_termination_np,
    compute_beyondmimic_reward_np,
    compute_step_kinematic_metrics_np,
    load_hard_tail_clip_ids,
    quat_wxyz_to_mat_np,
    stratified_subset_indices,
    summarize_subset_from_per_clip,
)
from mimicduo_metal.eval.policy_runner import (
    MIMICDUO_ACTION_RANGE,
    MIMICDUO_GOAL_OFFSETS,
    MIMICDUO_INPUT_DIM,
    G1LocalPiBodyNumPy,
    MimicDuoEvalPolicy,
    load_mlx_checkpoint,
    save_mlx_checkpoint,
)
from mimicduo_metal.nn.losses import FastRunningNorm
from mimicduo_metal.nn.networks import FlashSACActor, FlashSACDoubleCritic
from mimicduo_metal.nn.sym import (
    G1_JOINT_PERM,
    G1_JOINT_SIGN,
    PI_BODY_MAP,
    PJ_MAP,
    apply_sym_map,
    build_aobs_map,
)


# ============================================================================
# Shared Fixtures & Synthetic Motion Helpers
# ============================================================================


def _make_standing_bones_clip(n_frames: int = 30, yaw_rad: float = 0.0) -> np.ndarray:
    """Create a physically valid standing BONES-SEED 71-col motion clip at 50 Hz."""
    rows = np.zeros((n_frames, 71), dtype=np.float32)
    rows[:, 2] = 0.754
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    rows[:, 3] = cy
    rows[:, 6] = sy
    rows[:, 7:36] = Q0_NP_F32[None, :]
    # Add gentle smooth arm oscillation so velocities/joints are non-trivial
    t = np.linspace(0.0, 2.0 * math.pi, n_frames, dtype=np.float32)
    amp = 0.05
    rows[:, 7 + 15] = Q0_NP_F32[15] + amp * np.sin(t)
    rows[:, 7 + 22] = Q0_NP_F32[22] + amp * np.sin(t)
    rows[:, 42 + 15] = amp * (2.0 * math.pi / (n_frames * 0.02)) * np.cos(t)
    rows[:, 42 + 22] = amp * (2.0 * math.pi / (n_frames * 0.02)) * np.cos(t)
    return rows


def _write_synthetic_bones_mmap(root_dir: Path, clips: dict[str, np.ndarray]) -> Path:
    """Write a minimal valid `bones_mmap_v1` directory for self-contained tests."""
    root_dir.mkdir(parents=True, exist_ok=True)
    names = list(clips.keys())
    starts = []
    lengths = []
    chunks = []
    cur = 0
    for nm in names:
        arr = np.asarray(clips[nm], dtype=np.float16)
        starts.append(cur)
        lengths.append(int(arr.shape[0]))
        chunks.append(arr)
        cur += int(arr.shape[0])
    ref_all = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float16)
    (root_dir / "ref.bin").write_bytes(ref_all.tobytes())
    (root_dir / "names.json").write_text(json.dumps(names, separators=(",", ":")), encoding="utf-8")
    np.savez(
        root_dir / "clips.npz",
        starts=np.asarray(starts, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int64),
    )
    meta = {
        "format": "bones_mmap_v1",
        "n_frames": int(ref_all.shape[0]),
        "n_clips": len(names),
        "ref_cols": 71,
        "ref_dtype": "float16",
        "names_sha256": compute_names_sha256(names),
        "names_sha256_format": "compact_json_v1",
    }
    (root_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root_dir


def _write_synthetic_lafan_cache(root_dir: Path, clip_name: str, n_frames: int = 20) -> Path:
    """Write a valid 50 Hz LAFAN1 `*_{tag}.npz` cache file for OOD entrypoint testing."""
    root_dir.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    d = mujoco.MjData(m)
    bm_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in BM_BODIES]
    bm_roots = [int(m.body_rootid[b]) for b in bm_ids]

    rows = _make_standing_bones_clip(n_frames=n_frames)
    qpos = np.zeros((n_frames, 36), dtype=np.float32)
    qvel = np.zeros((n_frames, 35), dtype=np.float32)
    bpos = np.zeros((n_frames, BM_NUM_BODIES, 3), dtype=np.float32)
    bquat = np.zeros((n_frames, BM_NUM_BODIES, 4), dtype=np.float32)
    blin = np.zeros((n_frames, BM_NUM_BODIES, 3), dtype=np.float32)
    bang = np.zeros((n_frames, BM_NUM_BODIES, 3), dtype=np.float32)

    for i in range(n_frames):
        qpos[i, 0:3] = rows[i, 0:3]
        qpos[i, 3:7] = rows[i, 3:7]
        qpos[i, 7:36] = rows[i, 7:36]
        qvel[i, 0:3] = rows[i, 36:39]
        qvel[i, 3:6] = rows[i, 39:42]
        qvel[i, 6:35] = rows[i, 42:71]
        d.qpos[:] = qpos[i]
        d.qvel[:] = qvel[i]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        bpos[i] = d.xpos[bm_ids]
        bquat[i] = d.xquat[bm_ids]
        ang = d.cvel[bm_ids, :3]
        bang[i] = ang
        blin[i] = d.cvel[bm_ids, 3:] + np.cross(ang, d.xpos[bm_ids] - d.subtree_com[bm_roots])

    out_npz = root_dir / f"{clip_name}_{DEFAULT_LAFAN_CACHE_TAG}.npz"
    np.savez(
        out_npz,
        qpos=qpos,
        qvel=qvel,
        body_pos=bpos,
        body_quat=bquat,
        body_lin_vel=blin,
        body_ang_vel=bang,
    )
    return out_npz


@pytest.fixture(scope="module")
def small_actor_and_norm() -> tuple[FlashSACActor, FastRunningNorm]:
    """Small-width Z2-equivariant 1,704-D MimicDuo FlashSACActor for fast unit tests."""
    actor = FlashSACActor(
        input_dim=MIMICDUO_INPUT_DIM,
        action_dim=G1_NU,
        goal_dim=544,
        goal_enc_dim=16,
        goal_enc_hidden=(64, 32),
        goal_skip_dim=204,
        hidden_dims=(128, 64, 32),
        seed=42,
    )
    obs_norm = FastRunningNorm(MIMICDUO_INPUT_DIM, sym_map=actor.obs_sym_map)
    rng = np.random.default_rng(7)
    obs_norm.update(mx.array(rng.normal(size=(32, MIMICDUO_INPUT_DIM)).astype(np.float32)))
    mx.eval(actor.parameters(), obs_norm.mean, obs_norm.var, obs_norm.inv_std, obs_norm.count)
    return actor, obs_norm


# ============================================================================
# 1. Evaluation Metrics Formula Tests (`metrics.py`)
# ============================================================================


def test_metrics_return_quantiles_strict_sr_and_self_contact():
    """Verify exact norm_return, frame-weighted return, quantiles, strict SR, and self-contact rates."""
    # Clip 0: length 101 (max_steps=100, max_ret=10.0), alive 100 steps, return 9.0 -> 0.90, ori_bad=10 -> STRICT PASS
    r0 = ClipEvalRecord(
        name="clip_a",
        clip_idx=0,
        clip_len=101,
        steps=100,
        return_sum=9.0,
        failed=False,
        ori_bad_steps=STRICT_ORI_MAX_BAD_STEPS,  # exact boundary <= 10 passes!
        g_mpjpe_sum=5.0,   # 50 mm
        l_mpjpe_sum=3.0,   # 30 mm
        jerr_l1_sum=10.0,
        jerr_l2_sum=12.0,
        ori_body_sum=math.radians(5.0) * 100,
        ori_root_sum=math.radians(3.0) * 100,
        vel_sum=20.0,
        acc_sum=99.0,
        acc_steps=99,
        act_rate_sum=50.0,
        jlim_viol_sum=2.0,
        torque_sat_sum=1.0,
        sc_steps=0,
        sc_pairs_sum=0,
    )
    # Clip 1: length 201 (max_steps=200, max_ret=20.0), alive 200 steps, return 16.0 -> 0.80, ori_bad=11 -> STRICT FAIL!
    r1 = ClipEvalRecord(
        name="clip_b",
        clip_idx=1,
        clip_len=201,
        steps=200,
        return_sum=16.0,
        failed=False,
        ori_bad_steps=STRICT_ORI_MAX_BAD_STEPS + 1,  # 11 > 10 -> fails strict SR!
        g_mpjpe_sum=12.0,
        l_mpjpe_sum=8.0,
        jerr_l1_sum=20.0,
        jerr_l2_sum=24.0,
        ori_body_sum=math.radians(10.0) * 200,
        ori_root_sum=math.radians(6.0) * 200,
        vel_sum=40.0,
        acc_sum=398.0,
        acc_steps=199,
        act_rate_sum=100.0,
        jlim_viol_sum=4.0,
        torque_sat_sum=2.0,
        sc_steps=10,
        sc_pairs_sum=25,
    )
    # Clip 2: length 101 (max_steps=100, max_ret=10.0), failed at step 50, return 3.0 -> 0.30
    r2 = ClipEvalRecord(
        name="clip_c",
        clip_idx=2,
        clip_len=101,
        steps=50,
        return_sum=3.0,
        failed=True,
        ori_bad_steps=2,
        g_mpjpe_sum=4.0,
        l_mpjpe_sum=2.5,
        jerr_l1_sum=5.0,
        jerr_l2_sum=6.0,
        ori_body_sum=math.radians(8.0) * 50,
        ori_root_sum=math.radians(4.0) * 50,
        vel_sum=10.0,
        acc_sum=98.0,
        acc_steps=49,
        act_rate_sum=25.0,
        jlim_viol_sum=1.0,
        torque_sat_sum=0.5,
        sc_steps=5,
        sc_pairs_sum=10,
    )

    res, per_clip = aggregate_eval_metrics([r0, r1, r2])

    # Exact norm_return = mean([0.90, 0.80, 0.30]) = 2.0 / 3
    assert math.isclose(res["norm_return"], 2.0 / 3.0, abs_tol=1e-6)
    # Exact norm_return_framew = (9 + 16 + 3) / (10 + 20 + 10) = 28 / 40 = 0.70
    assert math.isclose(res["norm_return_framew"], 0.70, abs_tol=1e-6)
    # Exact quantiles of [0.30, 0.80, 0.90]
    expected_q = np.quantile([0.90, 0.80, 0.30], [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    assert math.isclose(res["ret_min"], expected_q[0], abs_tol=1e-6)
    assert math.isclose(res["ret_p1"], expected_q[1], abs_tol=1e-6)
    assert math.isclose(res["ret_p5"], expected_q[2], abs_tol=1e-6)
    assert math.isclose(res["ret_p10"], expected_q[3], abs_tol=1e-6)
    assert math.isclose(res["ret_median"], expected_q[4], abs_tol=1e-6)
    assert math.isclose(res["ret_p90"], expected_q[5], abs_tol=1e-6)

    # Coverage & strict SR
    assert res["n_clips"] == 3
    assert res["n_failed"] == 1
    assert math.isclose(res["success_rate_pct"], 100.0 * 2.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(res["strict_success_rate_pct"], 100.0 * 1.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(res["alive_frac_pct"], 100.0 * 350.0 / 400.0, abs_tol=1e-4)

    # Self-contact rates
    assert math.isclose(res["self_contact_rate_pct"], 100.0 * 15.0 / 350.0, abs_tol=1e-4)
    assert math.isclose(res["self_contact_pairs_per_step"], 35.0 / 350.0, abs_tol=1e-5)
    assert math.isclose(res["clips_with_self_contact_pct"], 100.0 * 2.0 / 3.0, abs_tol=1e-4)

    # Kinematics
    assert math.isclose(res["E_g_mpjpe_mm"], (21.0 / 350.0) * 1000.0, abs_tol=1e-3)
    assert math.isclose(res["E_mpjpe_mm"], (13.5 / 350.0) * 1000.0, abs_tol=1e-3)
    assert math.isclose(res["jerr_rad"], 35.0 / 350.0, abs_tol=1e-5)
    assert math.isclose(res["jerr_l2_rad"], 42.0 / 350.0, abs_tol=1e-5)
    assert math.isclose(res["E_vel_mps"], 70.0 / 350.0, abs_tol=1e-5)
    assert math.isclose(res["E_acc_mps2"], (99.0 + 398.0 + 98.0) / (99 + 199 + 49), abs_tol=1e-5)
    assert math.isclose(res["action_rate"], 175.0 / 350.0, abs_tol=1e-5)
    assert math.isclose(res["joint_limit_viol_rate_pct"], 100.0 * 7.0 / 350.0, abs_tol=1e-4)
    assert math.isclose(res["torque_sat_rate_pct"], 100.0 * 3.5 / 350.0, abs_tol=1e-4)

    # Per-clip JSON schema parity
    assert set(per_clip.keys()) == {"clip_a", "clip_b", "clip_c"}
    assert per_clip["clip_a"]["strict_success"] is True
    assert per_clip["clip_b"]["strict_success"] is False
    assert per_clip["clip_b"]["failed"] is False
    assert per_clip["clip_c"]["failed"] is True
    assert per_clip["clip_a"]["has_self_contact"] is False
    assert per_clip["clip_b"]["has_self_contact"] is True

    # Subset summary helper
    sub = summarize_subset_from_per_clip(per_clip, ["clip_a", "clip_c"])
    assert sub["n_clips"] == 2
    assert sub["n_failed"] == 1
    assert math.isclose(sub["norm_return"], 0.60, abs_tol=1e-6)


def test_local_vs_global_mpjpe_and_standard_termination():
    """Verify local MPJPE aligns yaw+XY while preserving Z, and standard termination boundaries."""
    rc = G1RobotConst()
    rng = np.random.default_rng(123)
    ref_bp = rng.normal(scale=0.3, size=(BM_NUM_BODIES, 3))
    ref_bp[0] = np.array([0.0, 0.0, 0.8])
    ref_R = np.eye(3)
    ref_bR = np.broadcast_to(np.eye(3), (BM_NUM_BODIES, 3, 3)).copy()
    ref_bv = np.zeros((BM_NUM_BODIES, 3))
    ref_q = rc.q0_np.astype(np.float64)

    # Case 1: Pure XY shift (+1.5, -0.8) + 90 deg yaw rotation -> E_mpjpe_mm == 0, E_g_mpjpe_mm > 0!
    yaw = math.pi / 2.0
    Ry = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift_xy = np.array([1.5, -0.8, 0.0])
    p1 = ref_bp[0] + shift_xy
    bp_rot = p1[None, :] + (ref_bp - ref_bp[0][None, :]) @ Ry.T
    bR_rot = np.einsum("ij,bjk->bik", Ry, ref_bR)

    km1 = compute_step_kinematic_metrics_np(
        p1, Ry, bp_rot, bR_rot, ref_bv, ref_q, np.zeros(G1_NU),
        ref_bp[0], ref_R, ref_bp, ref_bR, ref_bv, ref_q,
        None, None, np.zeros(G1_NU), np.zeros(G1_NU),
        rc.q0_np, rc.action_scale_np, rc.kp_np, rc.kv_np, rc.effort_np, rc.soft_lo_np, rc.soft_hi_np,
    )
    assert km1["l_mpjpe_m"] < 1e-8  # yaw_mat_np uses exact eps=1e-9 matching _yaw_mat_exact
    assert km1["g_mpjpe_m"] > 1.0
    assert km1["ori_body_rad"] < 2e-3  # body ori is yaw-aligned (arccos(1 - 1e-6) = 0.001414 rad)
    assert math.isclose(km1["ori_root_rad"], yaw, abs_tol=1e-5)  # root ori is 3D unaligned!

    # Case 2: Pure Z shift (+0.12 m) -> BOTH local and global MPJPE equal 0.12 m (Z is preserved!)
    dz = np.array([0.0, 0.0, 0.12])
    km2 = compute_step_kinematic_metrics_np(
        ref_bp[0] + dz, ref_R, ref_bp + dz[None, :], ref_bR, ref_bv, ref_q, np.zeros(G1_NU),
        ref_bp[0], ref_R, ref_bp, ref_bR, ref_bv, ref_q,
        ref_bv, ref_bv, np.zeros(G1_NU), np.zeros(G1_NU),
        rc.q0_np, rc.action_scale_np, rc.kp_np, rc.kv_np, rc.effort_np, rc.soft_lo_np, rc.soft_hi_np,
    )
    assert math.isclose(km2["l_mpjpe_m"], 0.12, abs_tol=1e-12)
    assert math.isclose(km2["g_mpjpe_m"], 0.12, abs_tol=1e-12)
    assert km2["has_acc"] == 1.0

    # Perfect tracking reward == MAX_STEP_REWARD (0.10)
    id_q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (BM_NUM_BODIES, 1))
    rew = compute_beyondmimic_reward_np(
        ref_bp, id_q, ref_bv, ref_bv, ref_bp, id_q, ref_bv, ref_bv,
        ref_q, np.zeros(G1_NU), np.zeros(G1_NU), rc.soft_lo_np, rc.soft_hi_np,
    )
    assert math.isclose(float(rew), MAX_STEP_REWARD, abs_tol=1e-9)

    # Standard termination exact boundary: |dz| <= 0.25 and |dg_z| <= 0.80
    assert check_standard_termination_np(0.80, 0.55, -1.0, -0.20) is False
    assert check_standard_termination_np(0.801, 0.55, -1.0, -0.20) is True
    assert check_standard_termination_np(0.80, 0.80, -1.0, -0.199) is True
    assert check_standard_termination_np(0.80, 0.80, -1.0, -1.0, finite_ok=False) is True


def test_stratified_and_hard_tail_selection(tmp_path: Path):
    lengths = [50, 100, 150, 200, 250, 300, 350, 400]
    names = [f"m_{i}" for i in range(len(lengths))]
    idx = stratified_subset_indices(lengths, 4)
    assert len(idx) == 4 and len(set(idx)) == 4

    ht_path = tmp_path / "hard_tail.json"
    ht_path.write_text(json.dumps({"clip_names": ["m_2", "m_5", "m_7"]}), encoding="utf-8")
    ht_ids = load_hard_tail_clip_ids(ht_path, names)
    assert ht_ids == [2, 5, 7]
    assert select_clip_indices(lengths, names, hard_tail_json=ht_path, max_clips=2) == [2, 5]


# ============================================================================
# 2. `G1LocalPiBodyNumPy` & `MimicDuoEvalPolicy` Tests (`policy_runner.py`)
# ============================================================================


def test_pi_body_matches_mujoco_local_fk_and_is_z2_equivariant():
    """Verify G1LocalPiBodyNumPy matches MuJoCo local-pelvis FK and satisfies exact Z2 symmetry."""
    pi_body = G1LocalPiBodyNumPy()
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    d = mujoco.MjData(m)
    bm_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in BM_BODIES]
    bm_roots = [int(m.body_rootid[b]) for b in bm_ids]

    rng = np.random.default_rng(2026)
    q_j = (Q0_NP_F32 + rng.uniform(-0.3, 0.3, size=G1_NU)).astype(np.float32)
    qd_j = rng.uniform(-1.5, 1.5, size=G1_NU).astype(np.float32)
    w_loc = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)

    # MuJoCo local-pelvis FK: pelvis at origin, identity orientation, angular velocity w_loc
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = 0.0
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:36] = q_j
    d.qvel[0:3] = 0.0
    d.qvel[3:6] = w_loc
    d.qvel[6:35] = qd_j
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_comVel(m, d)
    mj_x14 = d.xpos[bm_ids].astype(np.float32)
    mj_ang = d.cvel[bm_ids, :3]
    mj_v14 = (d.cvel[bm_ids, 3:] + np.cross(mj_ang, d.xpos[bm_ids] - d.subtree_com[bm_roots])).astype(np.float32)

    x14, v14 = pi_body.local_fk_14(q_j, qd_j, w_loc)
    assert np.max(np.abs(x14 - mj_x14)) < 1e-4
    assert np.max(np.abs(v14 - mj_v14)) < 1e-4

    # Exact Z2 sagittal mirror equivariance: pi_body(M * state) == P_pi_body * pi_body(state)
    q_ref = (Q0_NP_F32 + rng.uniform(-0.3, 0.3, size=G1_NU)).astype(np.float32)
    qd_ref = rng.uniform(-1.5, 1.5, size=G1_NU).astype(np.float32)
    w_ref = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
    up_rob = np.array([0.1, -0.15, 0.98], dtype=np.float32)
    up_rob /= np.linalg.norm(up_rob)
    up_ref = np.array([-0.05, 0.12, 0.99], dtype=np.float32)
    up_ref /= np.linalg.norm(up_ref)

    f_orig = pi_body.compute(q_j, qd_j, w_loc, up_rob, q_ref, qd_ref, w_ref, up_ref)
    assert f_orig.shape == (BM_PI_BODY_DIM,)

    jperm = np.asarray(G1_JOINT_PERM, dtype=np.int64)
    jsign = np.asarray(G1_JOINT_SIGN, dtype=np.float32)
    v_sign = np.array([1.0, -1.0, 1.0], dtype=np.float32)
    w_sign = np.array([-1.0, 1.0, -1.0], dtype=np.float32)

    f_mirr = pi_body.compute(
        q_j[jperm] * jsign,
        qd_j[jperm] * jsign,
        w_loc * w_sign,
        up_rob * v_sign,
        q_ref[jperm] * jsign,
        qd_ref[jperm] * jsign,
        w_ref * w_sign,
        up_ref * v_sign,
    )
    p_pi, s_pi = PI_BODY_MAP
    f_expected = f_orig[p_pi] * s_pi
    assert np.max(np.abs(f_mirr - f_expected)) < 2e-4


def test_eval_policy_determinism_checkpoint_roundtrip_and_z2_equivariance(
    small_actor_and_norm: tuple[FlashSACActor, FastRunningNorm],
    tmp_path: Path,
):
    """Test MimicDuoEvalPolicy deterministic inference, checkpoint save/load, and exact Z2 equivariance."""
    actor, obs_norm = small_actor_and_norm
    ckpt_dir = tmp_path / "ckpt_test"
    save_mlx_checkpoint(ckpt_dir, eval_actor=actor, actor=actor, actor_obs_norm=obs_norm, log_temp=-2.5)

    pol_a = MimicDuoEvalPolicy.from_checkpoint(ckpt_dir, policy_mode="ema", compute_dtype=mx.float32)
    pol_b = MimicDuoEvalPolicy.from_checkpoint(ckpt_dir, policy_mode="ema", compute_dtype=mx.float32)

    rows = _make_standing_bones_clip(n_frames=60)
    R_p = quat_wxyz_to_mat_np(rows[0, 3:7])
    w_w = rows[0, 39:42]
    q_j = rows[0, 7:36]
    qd_j = rows[0, 42:71]
    fut_idx = np.minimum(np.asarray(MIMICDUO_GOAL_OFFSETS, dtype=np.int64), len(rows) - 1)

    obs1 = pol_a.build_observation(R_p, w_w, q_j, qd_j, rows[0], rows[1], rows[fut_idx], update_history=False)
    assert obs1.shape == (MIMICDUO_INPUT_DIM,)

    ctrl_a, a_nm_a, env_a = pol_a.act(R_p, w_w, q_j, qd_j, rows[0], rows[1], rows[fut_idx])
    ctrl_b, a_nm_b, env_b = pol_b.act(R_p, w_w, q_j, qd_j, rows[0], rows[1], rows[fut_idx])

    # Exact determinism across reloads
    assert np.allclose(ctrl_a, ctrl_b, atol=1e-6)
    assert np.allclose(a_nm_a, a_nm_b, atol=1e-6)
    assert np.allclose(env_a, env_b, atol=1e-6)

    # Verify PD setpoint clipping formula u = clip(q_ref_next + action_scale * a_nm, ctrl_lo, ctrl_hi)
    rc = pol_a.robot_const
    u_expected = np.clip(rows[1, 7:36] + rc.action_scale_np * a_nm_a, rc.ctrl_lo_np, rc.ctrl_hi_np)
    assert np.allclose(ctrl_a, u_expected, atol=1e-6)

    # Exact Z2 equivariance of deterministic policy: pi(P_obs x) == P_act pi(x)
    rng = np.random.default_rng(99)
    x_rand = rng.normal(size=(8, MIMICDUO_INPUT_DIM)).astype(np.float32)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    x_mirr = np.asarray(apply_sym_map(mx.array(x_rand), aobs_map), dtype=np.float32)

    a_orig = pol_a.infer_raw_action(x_rand)
    a_mirr = pol_a.infer_raw_action(x_mirr)
    a_orig_mirr = np.asarray(apply_sym_map(mx.array(a_orig), PJ_MAP), dtype=np.float32)
    assert np.max(np.abs(a_mirr - a_orig_mirr)) < 1e-4


# ============================================================================
# 3. CPU MuJoCo 4.2.0 Evaluator Smoke Tests (`scON`, `scOFF`, push, multi-worker, LAFAN1)
# ============================================================================


def test_mujoco_cpu_2clip_smoke_sc_on_and_off_and_self_contact_probe(
    small_actor_and_norm: tuple[FlashSACActor, FastRunningNorm],
    tmp_path: Path,
):
    """Run 2-clip short rollout smoke tests in MuJoCo 4.2.0 for both scON and scOFF + LAFAN1."""
    actor, obs_norm = small_actor_and_norm
    ckpt_dir = tmp_path / "ckpt_mj"
    save_mlx_checkpoint(ckpt_dir, eval_actor=actor, actor=actor, actor_obs_norm=obs_norm)

    clips = {
        "stand_zero": _make_standing_bones_clip(n_frames=25, yaw_rad=0.0),
        "stand_yaw": _make_standing_bones_clip(n_frames=25, yaw_rad=0.4),
    }
    mmap_dir = _write_synthetic_bones_mmap(tmp_path / "bones_mmap", clips)

    # scON (workers=1)
    res_on, pc_on = evaluate_checkpoint_mujoco_cpu(
        ckpt_dir,
        dataset="bones_seed",
        bones_dir=mmap_dir,
        sc_mode="on",
        max_steps=10,
        workers=1,
    )
    # scOFF (workers=1)
    res_off, pc_off = evaluate_checkpoint_mujoco_cpu(
        ckpt_dir,
        dataset="bones_seed",
        bones_dir=mmap_dir,
        sc_mode="off",
        max_steps=10,
        workers=1,
    )
    # scON multi-worker ProcessPoolExecutor (workers=2) must match workers=1 bit-for-bit!
    res_on_mp, pc_on_mp = evaluate_checkpoint_mujoco_cpu(
        ckpt_dir,
        dataset="bones_seed",
        bones_dir=mmap_dir,
        sc_mode="on",
        max_steps=10,
        workers=2,
        mlx_device="cpu",
    )

    for res, pc in ((res_on, pc_on), (res_off, pc_off), (res_on_mp, pc_on_mp)):
        assert res["n_clips"] == 2
        assert res["total_active_steps"] > 0
        assert math.isfinite(res["norm_return"])
        assert math.isfinite(res["E_mpjpe_mm"])
        assert math.isfinite(res["E_g_mpjpe_mm"])
        assert set(pc.keys()) == {"stand_zero", "stand_yaw"}
        assert "self_contact_rate_pct" in res
        assert "self_contact_pairs_per_step" in res
        assert "clips_with_self_contact_pct" in res

    assert res_on["self_collision_physics"] is True
    assert res_off["self_collision_physics"] is False
    assert res_on_mp["workers"] == 2
    assert math.isclose(res_on["norm_return"], res_on_mp["norm_return"], abs_tol=1e-5)
    assert math.isclose(res_on["E_mpjpe_mm"], res_on_mp["E_mpjpe_mm"], abs_tol=1e-3)

    # Push profile test (light_push)
    pol = MimicDuoEvalPolicy.from_checkpoint(ckpt_dir, policy_mode="ema")
    lib = BonesMotionLibMLX(mmap_dir, build_frame_tables=False, curr_cache_seed=None)
    res_push, _ = evaluate_in_memory_mujoco_cpu(
        lib, pol, max_steps=10, sc_mode="off", push_profile="light_push", push_seed=7
    )
    assert res_push["push_profile"] == "light_push"
    assert len(res_push["push_table_sha256"]) == 64

    # Verify self-contact probe matches identically between scON & scOFF and detects penetrating arms!
    sc_counts: dict[str, tuple[int, int]] = {}
    for mode in ("on", "off"):
        ctx = build_mujoco_eval_models(DEFAULT_SCENE_XML, sc_mode=mode)
        m_p, d_p = ctx["m_phys"], ctx["d_phys"]
        mujoco.mj_resetDataKeyframe(m_p, d_p, 0)
        mujoco.mj_kinematics(m_p, d_p)
        n_stand = _count_self_contact_pairs(m_p, d_p, ctx["m_sc"], ctx["d_sc"], ctx["geom_bodyid"], sc_mode=mode)
        assert n_stand == 0, f"Expected 0 self-contacts on standing keyframe in sc_mode={mode}, got {n_stand}"
        # Force both shoulders inward into torso so arm capsules penetrate torso
        d_p.qpos[7 + 15] = 0.0
        d_p.qpos[7 + 16] = -1.4   # left_shoulder_roll strongly inward
        d_p.qpos[7 + 22] = 0.0
        d_p.qpos[7 + 23] = 1.4    # right_shoulder_roll strongly inward
        mujoco.mj_kinematics(m_p, d_p)
        n_cross = _count_self_contact_pairs(m_p, d_p, ctx["m_sc"], ctx["d_sc"], ctx["geom_bodyid"], sc_mode=mode)
        assert n_cross > 0, f"Expected crossed-arms SC pairs > 0 in sc_mode={mode}, got {n_cross}"
        sc_counts[mode] = (n_stand, n_cross)
    assert sc_counts["on"] == sc_counts["off"], f"scON vs scOFF probe mismatch: {sc_counts}"

    # Verify LAFAN1 reserved OOD entrypoint (`--dataset lafan1 --lafan-dir`)
    lafan_dir = tmp_path / "lafan_cache"
    _write_synthetic_lafan_cache(lafan_dir, "walk1_subject1", n_frames=16)
    res_lafan, pc_lafan = evaluate_checkpoint_mujoco_cpu(
        ckpt_dir,
        dataset="lafan1",
        lafan_dir=lafan_dir,
        sc_mode="on",
        max_steps=8,
        workers=1,
    )
    assert res_lafan["n_clips"] == 1
    assert res_lafan["dataset"] == "lafan1"
    assert "walk1_subject1" in pc_lafan


# ============================================================================
# 4. Paired Sim2Sim Gap Auditor Tests (`eval_sim2sim.py`)
# ============================================================================


def test_sim2sim_gap_auditor_stats_and_cli(tmp_path: Path):
    """Verify exact deltas, MAE, RMSE, Pearson r, and 2x2 pass/fail confusion matrices."""
    mg_payload: dict[str, Any] = {
        "method": "mimicduo",
        "policy_mode": "ema",
        "n_clips": 4,
        "n_failed": 1,
        "norm_return": 0.80,
        "success_rate_pct": 75.0,
        "strict_success_rate_pct": 75.0,
        "alive_frac_pct": 90.0,
        "E_mpjpe_mm": 20.0,
        "E_g_mpjpe_mm": 40.0,
        "jerr_rad": 0.05,
        "E_ori_body_deg": 4.0,
        "E_ori_root_deg": 3.0,
        "action_rate": 0.10,
        "per_clip": {
            "c0": {"norm_return": 0.90, "failed": False, "strict_success": True, "mean_mpjpe_mm": 15.0},
            "c1": {"norm_return": 0.85, "failed": False, "strict_success": True, "mean_mpjpe_mm": 18.0},
            "c2": {"norm_return": 0.80, "failed": False, "strict_success": True, "mean_mpjpe_mm": 22.0},
            "c3": {"norm_return": 0.65, "failed": True, "strict_success": False, "mean_mpjpe_mm": 25.0},
        },
    }
    mj_payload: dict[str, Any] = {
        "method": "mimicduo",
        "policy_mode": "ema",
        "self_collision_physics": True,
        "n_clips": 4,
        "n_failed": 2,
        "norm_return": 0.78,
        "success_rate_pct": 50.0,
        "strict_success_rate_pct": 50.0,
        "alive_frac_pct": 88.0,
        "E_mpjpe_mm": 22.5,
        "E_g_mpjpe_mm": 43.0,
        "jerr_rad": 0.055,
        "E_ori_body_deg": 4.5,
        "E_ori_root_deg": 3.2,
        "action_rate": 0.11,
        "per_clip": {
            "c0": {"norm_return": 0.89, "failed": False, "strict_success": True, "mean_mpjpe_mm": 16.0},
            "c1": {"norm_return": 0.83, "failed": False, "strict_success": True, "mean_mpjpe_mm": 20.0},
            "c2": {"norm_return": 0.76, "failed": True, "strict_success": False, "mean_mpjpe_mm": 26.0},
            "c3": {"norm_return": 0.64, "failed": True, "strict_success": False, "mean_mpjpe_mm": 28.0},
        },
    }

    mg_p = tmp_path / "mg.json"
    mj_p = tmp_path / "mj.json"
    out_p = tmp_path / "gap.json"
    mg_p.write_text(json.dumps(mg_payload), encoding="utf-8")
    mj_p.write_text(json.dumps(mj_payload), encoding="utf-8")

    sim2sim_main(["--motrixgrad-json", str(mg_p), "--mujoco-json", str(mj_p), "--out", str(out_p)])
    gap = json.loads(out_p.read_text(encoding="utf-8"))

    d = gap["delta_mujoco_minus_motrixgrad"]
    assert math.isclose(d["norm_return"], -0.02, abs_tol=1e-5)
    assert math.isclose(d["E_mpjpe_mm"], 2.5, abs_tol=1e-5)

    ps = gap["paired_stats"]
    diffs = np.array([-0.01, -0.02, -0.04, -0.01], dtype=np.float64)
    assert ps["n_paired_clips"] == 4
    assert math.isclose(ps["mean_abs_clip_return_diff"], float(np.abs(diffs).mean()), abs_tol=1e-6)
    assert math.isclose(ps["rmse_clip_return_diff"], float(np.sqrt(np.mean(diffs**2))), abs_tol=1e-6)
    assert ps["pearson_r_norm_return"] > 0.95

    cm = ps["confusion_pass_fail"]
    assert cm["both_pass"] == 2
    assert cm["only_mujoco_fail"] == 1
    assert cm["only_motrixgrad_fail"] == 0
    assert cm["both_fail"] == 1
    assert math.isclose(cm["agreement_pct"], 75.0, abs_tol=1e-4)

    # Programmatic helper equivalence
    gap2 = compare_sim2sim_jsons(mg_p, mj_p)
    assert gap2["paired_stats"] == gap["paired_stats"]


# ============================================================================
# 5. PyTorch-Compatible Checkpoint Exporter Roundtrip (`export_torch_ckpt.py`)
# ============================================================================


def test_export_torch_ckpt_bundle_and_roundtrip(
    small_actor_and_norm: tuple[FlashSACActor, FastRunningNorm],
    tmp_path: Path,
):
    """Export MLX checkpoint -> portable bundle (`weights.npz` + `meta.json` + `convert_to_torch.py`) and verify."""
    actor, obs_norm = small_actor_and_norm
    critic = FlashSACDoubleCritic(input_dim=922, hidden_dim=64, num_blocks=2, seed=99)
    critic_norm = FastRunningNorm(922, sym_map=critic.obs_sym_map)
    rng = np.random.default_rng(11)
    critic_norm.update(mx.array(rng.normal(size=(16, 922)).astype(np.float32)))
    mx.eval(critic.parameters(), critic_norm.mean, critic_norm.var, critic_norm.inv_std, critic_norm.count)

    # 1. Direct export from live MLX modules
    bundle_dir = tmp_path / "torch_bundle"
    out = export_models_to_torch_bundle(
        bundle_dir,
        eval_actor=actor,
        actor=actor,
        actor_obs_norm=obs_norm,
        critic=critic,
        critic_obs_norm=critic_norm,
        log_temp=-3.1,
    )
    assert out["weights_npz"].is_file()
    assert out["meta_json"].is_file()
    assert out["convert_script"].is_file()

    # Verify standalone convert_to_torch.py compiles cleanly with zero syntax errors
    py_compile.compile(str(out["convert_script"]), doraise=True)

    meta = json.loads(out["meta_json"].read_text(encoding="utf-8"))
    assert meta["log_temp"] == pytest.approx(-3.1)
    assert meta["actor_arch"]["actor_input_dim"] == MIMICDUO_INPUT_DIM
    assert meta["actor_arch"]["goal_skip_dim"] == 204
    assert meta["actor_arch"]["action_head_beta"] == 1.0
    assert meta["cfg"]["goal_offsets"] == list(MIMICDUO_GOAL_OFFSETS)
    assert meta["cfg"]["root_anchor_mode"] == "pelvis"
    assert meta["cfg"]["use_pi_body"] is True
    assert meta["args"]["actor_obs_mode"] == "deployable"
    assert meta["args"]["action_range"] == MIMICDUO_ACTION_RANGE

    # 2. Verify exact dense state-dict keys match MimicDuo PyTorch FlashSACActor / FlashSACDoubleCritic
    expected_actor_keys = set(actor.export_dense_state_dict().keys())
    expected_critic_keys = set(critic.export_dense_state_dict().keys())
    with np.load(out["weights_npz"], allow_pickle=False) as z:
        eval_keys = {k[len("eval_actor/") :] for k in z.files if k.startswith("eval_actor/")}
        online_keys = {k[len("actor/") :] for k in z.files if k.startswith("actor/")}
        crit_keys = {k[len("critic/") :] for k in z.files if k.startswith("critic/")}
        assert eval_keys == expected_actor_keys
        assert online_keys == expected_actor_keys
        assert crit_keys == expected_critic_keys
        assert {"actor_obs_norm/mean", "actor_obs_norm/var", "actor_obs_norm/inv_std"}.issubset(z.files)
        assert {"critic_obs_norm/mean", "critic_obs_norm/var", "critic_obs_norm/inv_std"}.issubset(z.files)

    # 3. Export from an existing saved checkpoint directory (actor-only bundle) & verify MLX reload parity
    bundle_actor_only = tmp_path / "torch_bundle_actor_only"
    out2 = export_checkpoint_to_torch_bundle(bundle_dir, bundle_actor_only, include_critic=False)
    with np.load(out2["weights_npz"], allow_pickle=False) as z2:
        assert not any(k.startswith("critic/") for k in z2.files)

    reloaded = load_mlx_checkpoint(bundle_dir, policy_mode="ema", load_critic=True)
    x_test = mx.array(rng.normal(size=(4, MIMICDUO_INPUT_DIM)).astype(np.float32))
    a_orig, _ = actor(obs_norm.normalize(x_test), deterministic=True, compute_dtype=mx.float32)
    a_relo, _ = reloaded["actor"](
        reloaded["actor_obs_norm"].normalize(x_test), deterministic=True, compute_dtype=mx.float32
    )
    mx.eval(a_orig, a_relo)
    assert np.max(np.abs(np.asarray(a_orig) - np.asarray(a_relo))) < 1e-5

    c_test = mx.array(rng.normal(size=(4, 922)).astype(np.float32))
    v_orig = critic.forward_values(critic_norm.normalize(c_test), compute_dtype=mx.float32)
    v_relo = reloaded["critic"].forward_values(
        reloaded["critic_obs_norm"].normalize(c_test), compute_dtype=mx.float32
    )
    mx.eval(v_orig, v_relo)
    assert np.max(np.abs(np.asarray(v_orig) - np.asarray(v_relo))) < 1e-5
