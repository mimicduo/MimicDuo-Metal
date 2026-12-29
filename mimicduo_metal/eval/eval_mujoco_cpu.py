"""Native macOS CPU MuJoCo 4.2.0 Cross-Simulator Evaluator for MimicDuo (M5 Max multi-core).

Evaluates ONLY the MimicDuo deployable policy (ZERO other baselines) under strict deterministic
MuJoCo 4.2.0 physics:
  - 50 Hz control (`4 x 5 ms` substeps, `floor_friction = 1.0`, zero noise, zero DR, raw frame 0)
  - Deterministic EMA (or online) `FlashSACActor` + `FastRunningNorm`
  - `--sc-mode on|off`: toggles live robot-vs-robot self-collision contact forces vs passive
    detection-only probe while ALWAYS counting distinct self-contact geom pairs per step!
  - `--clip-ids`, `--max-clips`, `--stratified N`, `--hard-tail-json` clip selection
  - `--push-profile clean|light_push|strong_push` (stateless SplitMix64 table via `push_table.py`)
  - Reserved `--dataset lafan1 --lafan-dir <path>` OOD entrypoint via `LAFANMotionLib`
  - Parallelized across Apple Silicon CPU cores via `ProcessPoolExecutor` (`spawn` context).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import mujoco
import numpy as np

from mimicduo_metal.data.bones_motion import (
    BonesMotionLibMLX,
    LAFANMotionLib,
    compute_names_sha256,
)
from mimicduo_metal.data.constants import (
    BM_BODIES,
    BM_NUM_BODIES,
    DEFAULT_BAKED_MODEL,
    DEFAULT_BONES_MMAP_DIR,
    G1_NU,
    GOAL_FRAME_DIM,
    ROOT,
    G1RobotConst,
)
from mimicduo_metal.data.push_table import (
    PUSH_PROFILES,
    generate_clip_push_table_np,
    lookup_clip_push_np,
)
from mimicduo_metal.eval.metrics import (
    STRICT_ORI_RAD,
    ClipEvalRecord,
    aggregate_eval_metrics,
    atomic_write_json,
    check_standard_termination_np,
    compute_beyondmimic_reward_np,
    compute_step_kinematic_metrics_np,
    gravity_b_from_quat_wxyz_np,
    load_hard_tail_clip_ids,
    quat_norm_wxyz_np,
    quat_wxyz_to_mat_np,
    stratified_subset_indices,
)
from mimicduo_metal.eval.policy_runner import MimicDuoEvalPolicy

DEFAULT_SCENE_XML: Path = ROOT / "assets" / "scene_g1_mode_b.xml"


# ============================================================================
# MuJoCo 4.2.0 Model Setup & Fast Kinematics / Self-Contact Helpers
# ============================================================================


def _detect_structural_exclude_body_pairs(xml_path: str) -> list[tuple[str, str]]:
    """Detect grandparent-grandchild body pairs that overlap structurally in both stand & zero poses.

    Matches the G1 capsule model structural filtering so 2-hop mechanical pivot overlaps
    (e.g. pelvis<->hip_roll_link, elbow_link<->wrist_pitch_link across geom-less intermediate links)
    neither inject spurious internal repulsion forces in ``sc_mode='on'`` nor inflate self-contact counts.
    """
    spec = mujoco.MjSpec.from_file(xml_path)
    for g in spec.geoms:
        if g.name == "floor":
            g.contype = 0
            g.conaffinity = 0
        elif int(g.contype) == 1:
            g.conaffinity = 1
    m = spec.compile()
    d = mujoco.MjData(m)

    def _penetrating_body_pairs(use_keyframe: bool) -> set[tuple[int, int]]:
        mujoco.mj_resetData(m, d)
        if use_keyframe and m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            if m.nq >= 7:
                d.qpos[2] = 0.8
                d.qpos[3] = 1.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        pairs: set[tuple[int, int]] = set()
        for i in range(int(d.ncon)):
            c = d.contact[i]
            if float(c.dist) < 0.0:
                b1 = int(m.geom_bodyid[int(c.geom1)])
                b2 = int(m.geom_bodyid[int(c.geom2)])
                if b1 > 0 and b2 > 0 and b1 != b2:
                    pairs.add((min(b1, b2), max(b1, b2)))
        return pairs

    both = sorted(_penetrating_body_pairs(True) & _penetrating_body_pairs(False))
    out: list[tuple[str, str]] = []
    for b1, b2 in both:
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1)
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)
        if n1 and n2:
            out.append((n1, n2))
    return out


def build_mujoco_eval_models(
    scene_xml: str | Path = DEFAULT_SCENE_XML,
    *,
    sc_mode: str = "on",
    floor_friction: float = 1.0,
    timestep: float = 0.005,
    exclude_structural_pairs: bool = True,
) -> dict[str, Any]:
    """Build primary MuJoCo physics model, reference kinematics model, and passive SC probe model.

    Uses ``mujoco.MjSpec`` so ``contype`` / ``conaffinity`` and structural ``<exclude>`` pairs take
    effect at model compile time (required by MuJoCo 4.x broadphase / collision pair tables).
    """
    if sc_mode not in ("on", "off"):
        raise ValueError(f"sc_mode must be 'on' or 'off', got {sc_mode!r}")

    xml_path = str(Path(scene_xml).resolve())
    structural_excludes = _detect_structural_exclude_body_pairs(xml_path) if exclude_structural_pairs else []

    spec_phys = mujoco.MjSpec.from_file(xml_path)
    for g in spec_phys.geoms:
        if g.name == "floor":
            g.contype = 1
            g.conaffinity = 1
            g.friction[0] = float(floor_friction)
        elif int(g.contype) == 1:
            g.conaffinity = 1 if sc_mode == "on" else 0
    for b1_name, b2_name in structural_excludes:
        spec_phys.add_exclude(bodyname1=b1_name, bodyname2=b2_name)
    m_phys = spec_phys.compile()
    m_phys.opt.timestep = float(timestep)

    floor_gid = mujoco.mj_name2id(m_phys, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_gid < 0:
        raise ValueError(f"Expected 'floor' geom in {xml_path}")
    m_phys.geom_friction[floor_gid, 0] = float(floor_friction)

    # Passive self-collision probe model (used in sc_mode == "off"; floor disabled, robot ca=1)
    m_sc: mujoco.MjModel | None = None
    d_sc: mujoco.MjData | None = None
    if sc_mode == "off":
        spec_sc = mujoco.MjSpec.from_file(xml_path)
        for g in spec_sc.geoms:
            if g.name == "floor":
                g.contype = 0
                g.conaffinity = 0
            elif int(g.contype) == 1:
                g.conaffinity = 1
        for b1_name, b2_name in structural_excludes:
            spec_sc.add_exclude(bodyname1=b1_name, bodyname2=b2_name)
        m_sc = spec_sc.compile()
        d_sc = mujoco.MjData(m_sc)

    bm_body_ids = np.array(
        [mujoco.mj_name2id(m_phys, mujoco.mjtObj.mjOBJ_BODY, name) for name in BM_BODIES],
        dtype=np.int32,
    )
    if np.any(bm_body_ids < 0):
        missing = [BM_BODIES[i] for i, bid in enumerate(bm_body_ids) if bid < 0]
        raise ValueError(f"Missing tracked bodies in {xml_path}: {missing}")
    bm_root_ids = np.array([int(m_phys.body_rootid[bid]) for bid in bm_body_ids], dtype=np.int32)
    pelvis_bid = int(bm_body_ids[0])
    geom_bodyid = np.array(m_phys.geom_bodyid, dtype=np.int32)

    return {
        "m_phys": m_phys,
        "d_phys": mujoco.MjData(m_phys),
        "d_ref": mujoco.MjData(m_phys),
        "m_sc": m_sc,
        "d_sc": d_sc,
        "sc_mode": sc_mode,
        "bm_body_ids": bm_body_ids,
        "bm_root_ids": bm_root_ids,
        "pelvis_bid": pelvis_bid,
        "geom_bodyid": geom_bodyid,
        "floor_gid": int(floor_gid),
    }


def _extract_14_body_state(
    d: mujoco.MjData,
    bm_body_ids: np.ndarray,
    bm_root_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact 14-body ``(pos, quat_wxyz, R, lin_origin_world, ang_world)`` from ``MjData``."""
    pos = np.array(d.xpos[bm_body_ids], dtype=np.float64, copy=True)
    quat = quat_norm_wxyz_np(d.xquat[bm_body_ids])
    rot = np.array(d.xmat[bm_body_ids], dtype=np.float64, copy=True).reshape(BM_NUM_BODIES, 3, 3)
    ang = np.array(d.cvel[bm_body_ids, :3], dtype=np.float64, copy=True)
    lin_com = d.cvel[bm_body_ids, 3:]
    lin = lin_com + np.cross(ang, pos - d.subtree_com[bm_root_ids])
    return pos, quat, rot, lin, ang


def _count_self_contact_pairs(
    m_phys: mujoco.MjModel,
    d_phys: mujoco.MjData,
    m_sc: mujoco.MjModel | None,
    d_sc: mujoco.MjData | None,
    geom_bodyid: np.ndarray,
    *,
    sc_mode: str,
) -> int:
    """Count distinct penetrating robot-vs-robot geom pairs at the post-step pose."""
    if sc_mode == "on":
        mujoco.mj_collision(m_phys, d_phys)
        ncon = int(d_phys.ncon)
        contacts = d_phys.contact
        gbid = geom_bodyid
    else:
        assert m_sc is not None and d_sc is not None
        d_sc.qpos[:] = d_phys.qpos
        mujoco.mj_kinematics(m_sc, d_sc)
        mujoco.mj_collision(m_sc, d_sc)
        ncon = int(d_sc.ncon)
        contacts = d_sc.contact
        gbid = m_sc.geom_bodyid

    if ncon <= 0:
        return 0
    seen: set[tuple[int, int]] = set()
    for i in range(ncon):
        c = contacts[i]
        if float(c.dist) >= 0.0:
            continue
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        b1 = int(gbid[g1])
        b2 = int(gbid[g2])
        if b1 <= 0 or b2 <= 0 or b1 == b2:
            continue
        pair = (g1, g2) if g1 < g2 else (g2, g1)
        seen.add(pair)
    return len(seen)


def _bones_row_to_mj_qpos_qvel(row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Decode BONES-SEED 71-col row -> ``(qpos_wxyz[36], qvel[35], R_pelvis[3,3], ref_grav_z)``."""
    r = np.asarray(row, dtype=np.float64)
    pos = r[0:3]
    q_wxyz = quat_norm_wxyz_np(r[3:7])
    R = quat_wxyz_to_mat_np(q_wxyz)
    q_j = r[7:36]
    v_w = r[36:39]
    w_w = r[39:42]
    w_body = R.T @ w_w
    qd_j = r[42:71]
    qpos = np.concatenate((pos, q_wxyz, q_j), axis=0)
    qvel = np.concatenate((v_w, w_body, qd_j), axis=0)
    ref_grav_z = float(-R[2, 2])
    return qpos, qvel, R, ref_grav_z


def _lafan_frame_to_bones_row(
    qpos_wxyz: np.ndarray,
    qvel: np.ndarray,
) -> np.ndarray:
    """Pack a single LAFAN1 ``(qpos_wxyz[36], qvel[35])`` frame into the 71-col reference layout."""
    qp = np.asarray(qpos_wxyz, dtype=np.float64)
    qv = np.asarray(qvel, dtype=np.float64)
    q_wxyz = quat_norm_wxyz_np(qp[3:7])
    R = quat_wxyz_to_mat_np(q_wxyz)
    w_world = R @ qv[3:6]
    return np.concatenate((qp[0:3], q_wxyz, qp[7:36], qv[0:3], w_world, qv[6:35]), axis=0).astype(np.float32)


# ============================================================================
# Single-Clip MuJoCo 4.2.0 Rollout Engine
# ============================================================================


def rollout_single_clip_mujoco_cpu(
    clip_idx: int,
    motion_lib: BonesMotionLibMLX | LAFANMotionLib,
    policy: MimicDuoEvalPolicy,
    mj_ctx: dict[str, Any],
    *,
    substeps: int = 4,
    max_steps: int | None = None,
    dv_table: np.ndarray | None = None,
    dw_table: np.ndarray | None = None,
    push_every: int = 0,
    push_clip_slot: int | None = None,
) -> ClipEvalRecord:
    """Run one motion clip deterministically from frame 0 in native CPU MuJoCo 4.2.0."""
    m_phys: mujoco.MjModel = mj_ctx["m_phys"]
    d_phys: mujoco.MjData = mj_ctx["d_phys"]
    d_ref: mujoco.MjData = mj_ctx["d_ref"]
    m_sc: mujoco.MjModel | None = mj_ctx["m_sc"]
    d_sc: mujoco.MjData | None = mj_ctx["d_sc"]
    sc_mode: str = mj_ctx["sc_mode"]
    bm_body_ids: np.ndarray = mj_ctx["bm_body_ids"]
    bm_root_ids: np.ndarray = mj_ctx["bm_root_ids"]
    pelvis_bid: int = mj_ctx["pelvis_bid"]
    geom_bodyid: np.ndarray = mj_ctx["geom_bodyid"]

    is_bones = bool(getattr(motion_lib, "is_bones", True))
    clip_name = str(motion_lib.names[clip_idx])
    clip_start = int(motion_lib.starts_np[clip_idx])
    clip_len = int(motion_lib.lengths_np[clip_idx])
    clip_end = clip_start + clip_len - 1
    total_steps = clip_len - 1
    if max_steps is not None and max_steps > 0:
        total_steps = min(total_steps, int(max_steps))

    # Materialize clip reference rows once (tiny: ~L x 71 float32, contiguous in L1/L2 cache!)
    if is_bones:
        assert isinstance(motion_lib, BonesMotionLibMLX)
        clip_rows = np.asarray(motion_lib.ref_mm[clip_start : clip_start + clip_len], dtype=np.float32)
        lafan_goal_feat: np.ndarray | None = None
        lafan_bpos = lafan_bquat = lafan_blin = lafan_bang = None
    else:
        assert isinstance(motion_lib, LAFANMotionLib)
        qp_slice = np.asarray(motion_lib.qpos_wxyz[clip_start : clip_start + clip_len], dtype=np.float32)
        qv_slice = np.asarray(motion_lib.qvel[clip_start : clip_start + clip_len], dtype=np.float32)
        clip_rows = np.stack(
            [_lafan_frame_to_bones_row(qp_slice[i], qv_slice[i]) for i in range(clip_len)],
            axis=0,
        )
        lafan_goal_feat = np.asarray(motion_lib.goal_feat[clip_start : clip_start + clip_len], dtype=np.float32)
        lafan_bpos = np.asarray(motion_lib.body_pos[clip_start : clip_start + clip_len], dtype=np.float64)
        lafan_bquat = np.asarray(motion_lib.body_quat_wxyz[clip_start : clip_start + clip_len], dtype=np.float64)
        lafan_blin = np.asarray(motion_lib.body_lin_vel[clip_start : clip_start + clip_len], dtype=np.float64)
        lafan_bang = np.asarray(motion_lib.body_ang_vel[clip_start : clip_start + clip_len], dtype=np.float64)

    # Reset physics strictly to raw frame 0 (zero noise, zero DR)
    qpos0, qvel0, _, _ = _bones_row_to_mj_qpos_qvel(clip_rows[0])
    mujoco.mj_resetData(m_phys, d_phys)
    d_phys.qpos[:] = qpos0
    d_phys.qvel[:] = qvel0
    mujoco.mj_forward(m_phys, d_phys)

    policy.reset(1)
    rc = policy.robot_const
    goal_offs = np.asarray(policy.goal_offsets, dtype=np.int64)
    anchor_k = 0 if policy.root_anchor_mode == "pelvis" else 7

    rec = ClipEvalRecord(name=clip_name, clip_idx=int(clip_idx), clip_len=int(clip_len))
    prev_env_action = np.zeros((G1_NU,), dtype=np.float32)
    prev_body_v: np.ndarray | None = None
    prev_ref_body_v: np.ndarray | None = None

    has_push = (dv_table is not None) and (dw_table is not None) and (int(push_every) > 0)
    push_slot = int(clip_idx if push_clip_slot is None else push_clip_slot)

    for t in range(total_steps):
        # Current pelvis & joint state
        R_pelvis = np.array(d_phys.xmat[pelvis_bid], dtype=np.float64).reshape(3, 3)
        w_world = np.array(d_phys.cvel[pelvis_bid, :3], dtype=np.float64)
        q_j = np.array(d_phys.qpos[7:36], dtype=np.float64)
        qd_j = np.array(d_phys.qvel[6:35], dtype=np.float64)

        row_cur = clip_rows[t]
        t_next = min(t + 1, clip_len - 1)
        row_next = clip_rows[t_next]
        fut_idx = np.minimum(t + goal_offs, clip_len - 1)

        if lafan_goal_feat is not None:
            g_ov = lafan_goal_feat[fut_idx].reshape(policy.goal_steps * GOAL_FRAME_DIM)
            ctrl, _, env_action = policy.act(
                R_pelvis,
                w_world,
                q_j,
                qd_j,
                row_cur,
                row_next,
                ref_rows_future=None,
                goal_ref_override=g_ov,
            )
        else:
            ctrl, _, env_action = policy.act(
                R_pelvis,
                w_world,
                q_j,
                qd_j,
                row_cur,
                row_next,
                ref_rows_future=clip_rows[fut_idx],
            )

        # Optional deterministic external push impulse right before physics step
        if has_push and t > 0 and (t % int(push_every)) == 0:
            assert dv_table is not None and dw_table is not None
            dv, dw = lookup_clip_push_np(
                dv_table,
                dw_table,
                np.array([push_slot], dtype=np.int64),
                np.array([t], dtype=np.int64),
                int(push_every),
            )
            d_phys.qvel[0:3] += dv[0]
            d_phys.qvel[3:6] += dw[0]

        # 4 x 5 ms physics substeps (50 Hz)
        d_phys.ctrl[:] = ctrl
        for _ in range(int(substeps)):
            mujoco.mj_step(m_phys, d_phys)

        # Refresh exact post-step xpos / xquat / xmat / subtree_com / cvel
        mujoco.mj_kinematics(m_phys, d_phys)
        mujoco.mj_comPos(m_phys, d_phys)
        mujoco.mj_comVel(m_phys, d_phys)

        finite_ok = bool(np.all(np.isfinite(d_phys.qpos)) and np.all(np.isfinite(d_phys.qvel)))
        if not finite_ok:
            rec.steps += 1
            rec.failed = True
            break

        # Extract post-step robot 14-body kinematics
        b_pos, b_quat, b_R, b_lin, b_ang = _extract_14_body_state(d_phys, bm_body_ids, bm_root_ids)
        p1 = b_pos[0]
        R1 = b_R[0]
        q1 = np.array(d_phys.qpos[7:36], dtype=np.float64)
        qd1 = np.array(d_phys.qvel[6:35], dtype=np.float64)
        grav_z = float(-R1[2, 2])

        # Extract post-step reference 14-body kinematics at frame t + 1
        ref_qpos1, ref_qvel1, ref_R1, ref_grav_z1 = _bones_row_to_mj_qpos_qvel(row_next)
        ref_p1 = ref_qpos1[0:3]
        ref_q1 = ref_qpos1[7:36]
        if lafan_bpos is not None:
            assert lafan_bquat is not None and lafan_blin is not None and lafan_bang is not None
            rb_pos = lafan_bpos[t_next]
            rb_quat = quat_norm_wxyz_np(lafan_bquat[t_next])
            rb_R = quat_wxyz_to_mat_np(rb_quat)
            rb_lin = lafan_blin[t_next]
            rb_ang = lafan_bang[t_next]
        else:
            d_ref.qpos[:] = ref_qpos1
            d_ref.qvel[:] = ref_qvel1
            mujoco.mj_kinematics(m_phys, d_ref)
            mujoco.mj_comPos(m_phys, d_ref)
            mujoco.mj_comVel(m_phys, d_ref)
            rb_pos, rb_quat, rb_R, rb_lin, rb_ang = _extract_14_body_state(d_ref, bm_body_ids, bm_root_ids)

        # Reward, termination, kinematics, and self-contact probe
        rew = float(
            compute_beyondmimic_reward_np(
                b_pos,
                b_quat,
                b_lin,
                b_ang,
                rb_pos,
                rb_quat,
                rb_lin,
                rb_ang,
                q1,
                env_action,
                prev_env_action,
                rc.soft_lo_np,
                rc.soft_hi_np,
                anchor_k=anchor_k,
            )
        )
        term = bool(
            check_standard_termination_np(
                float(p1[2]),
                float(ref_p1[2]),
                grav_z,
                ref_grav_z1,
                finite_ok=finite_ok,
            )
        )
        km = compute_step_kinematic_metrics_np(
            p1,
            R1,
            b_pos,
            b_R,
            b_lin,
            q1,
            qd1,
            ref_p1,
            ref_R1,
            rb_pos,
            rb_R,
            rb_lin,
            ref_q1,
            prev_body_v,
            prev_ref_body_v,
            env_action,
            prev_env_action,
            rc.q0_np,
            rc.action_scale_np,
            rc.kp_np,
            rc.kv_np,
            rc.effort_np,
            rc.soft_lo_np,
            rc.soft_hi_np,
        )
        sc_pairs = _count_self_contact_pairs(
            m_phys,
            d_phys,
            m_sc,
            d_sc,
            geom_bodyid,
            sc_mode=sc_mode,
        )

        rec.steps += 1
        rec.return_sum += rew
        if km["ori_root_rad"] > STRICT_ORI_RAD:
            rec.ori_bad_steps += 1
        rec.g_mpjpe_sum += km["g_mpjpe_m"]
        rec.l_mpjpe_sum += km["l_mpjpe_m"]
        rec.jerr_l1_sum += km["jerr_l1"]
        rec.jerr_l2_sum += km["jerr_l2"]
        rec.ori_body_sum += km["ori_body_rad"]
        rec.ori_root_sum += km["ori_root_rad"]
        rec.vel_sum += km["vel_err"]
        if km["has_acc"] > 0.5:
            rec.acc_sum += km["acc_err"]
            rec.acc_steps += 1
        rec.act_rate_sum += km["act_rate"]
        rec.jlim_viol_sum += km["jlim_viol"]
        rec.torque_sat_sum += km["torque_sat_frac"]
        if sc_pairs > 0:
            rec.sc_steps += 1
            rec.sc_pairs_sum += sc_pairs

        prev_env_action = env_action.copy()
        prev_body_v = b_lin
        prev_ref_body_v = rb_lin

        if term:
            rec.failed = True
            break

    return rec


# ============================================================================
# Multi-Core ProcessPoolExecutor Worker Pool (M5 Max 18 CPU Cores)
# ============================================================================

_WORKER_STATE: dict[str, Any] = {}


def _worker_init(cfg: dict[str, Any]) -> None:
    """Initialize per-process MuJoCo models, zero-copy motion mmap, and MimicDuo policy."""
    if cfg.get("mlx_device", "cpu") == "cpu":
        mx.set_default_device(mx.cpu)

    dataset = str(cfg["dataset"])
    if dataset == "bones_seed":
        motion_lib: BonesMotionLibMLX | LAFANMotionLib = BonesMotionLibMLX(
            cfg["bones_dir"],
            build_frame_tables=False,
            curr_cache_seed=None,
        )
    elif dataset == "lafan1":
        motion_lib = LAFANMotionLib(cfg["lafan_dir"])
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    policy = MimicDuoEvalPolicy.from_checkpoint(
        cfg["ckpt_path"],
        policy_mode=str(cfg["policy_mode"]),
        compute_dtype=mx.float32,
        baked_model_path=cfg["baked_model"],
    )
    mj_ctx = build_mujoco_eval_models(
        cfg["scene_xml"],
        sc_mode=str(cfg["sc_mode"]),
        floor_friction=float(cfg["floor_friction"]),
        timestep=float(cfg["dt"]),
    )

    dv_table: np.ndarray | None = None
    dw_table: np.ndarray | None = None
    push_every = int(cfg["push_every"])
    if float(cfg["lin_mag"]) > 0.0 or float(cfg["ang_mag"]) > 0.0:
        dv_table, dw_table, _ = generate_clip_push_table_np(
            int(cfg["push_num_clips"]),
            int(cfg["push_max_pushes"]),
            seed=int(cfg["push_seed"]),
            profile_name=str(cfg["push_profile"]),
            lin_mag=float(cfg["lin_mag"]),
            ang_mag=float(cfg["ang_mag"]),
        )

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "motion_lib": motion_lib,
            "policy": policy,
            "mj_ctx": mj_ctx,
            "substeps": int(cfg["substeps"]),
            "max_steps": cfg["max_steps"],
            "dv_table": dv_table,
            "dw_table": dw_table,
            "push_every": push_every,
        }
    )


def _worker_eval_chunk(clip_pairs: list[tuple[int, int]]) -> list[ClipEvalRecord]:
    """Evaluate a shard of ``(clip_idx, push_slot)`` pairs inside a worker process."""
    st = _WORKER_STATE
    out: list[ClipEvalRecord] = []
    for clip_idx, push_slot in clip_pairs:
        out.append(
            rollout_single_clip_mujoco_cpu(
                clip_idx,
                st["motion_lib"],
                st["policy"],
                st["mj_ctx"],
                substeps=st["substeps"],
                max_steps=st["max_steps"],
                dv_table=st["dv_table"],
                dw_table=st["dw_table"],
                push_every=st["push_every"],
                push_clip_slot=push_slot,
            )
        )
    return out


# ============================================================================
# High-Level Evaluation API (In-Process & Multi-Core)
# ============================================================================


def select_clip_indices(
    lengths: Sequence[int] | np.ndarray,
    names: Sequence[str],
    *,
    clip_ids: Sequence[int] | None = None,
    hard_tail_json: str | Path | None = None,
    stratified: int = 0,
    max_clips: int = 0,
) -> list[int]:
    """Resolve clip selection flags in priority order: clip_ids -> hard_tail_json -> stratified -> all."""
    n = len(names)
    if clip_ids is not None and len(clip_ids) > 0:
        selected = [int(i) for i in clip_ids if 0 <= int(i) < n]
    elif hard_tail_json is not None:
        selected = load_hard_tail_clip_ids(hard_tail_json, names)
    elif int(stratified) > 0:
        selected = stratified_subset_indices(lengths, int(stratified))
    else:
        selected = list(range(n))

    if int(max_clips) > 0:
        selected = selected[: int(max_clips)]
    if not selected:
        raise ValueError("Clip selection produced 0 clips.")
    return selected


def evaluate_in_memory_mujoco_cpu(
    motion_lib: BonesMotionLibMLX | LAFANMotionLib,
    policy: MimicDuoEvalPolicy,
    clip_indices: Sequence[int] | None = None,
    *,
    scene_xml: str | Path = DEFAULT_SCENE_XML,
    sc_mode: str = "on",
    floor_friction: float = 1.0,
    dt: float = 0.005,
    substeps: int = 4,
    max_steps: int | None = None,
    push_profile: str = "clean",
    push_seed: int = 0,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate a live in-memory ``MimicDuoEvalPolicy`` + motion library in CPU MuJoCo 4.2.0."""
    t0 = time.perf_counter()
    if push_profile not in PUSH_PROFILES:
        raise ValueError(f"Unknown push_profile={push_profile!r}; choices: {tuple(PUSH_PROFILES)}")
    lin_mag, ang_mag, push_every = PUSH_PROFILES[push_profile]

    sel = list(range(motion_lib.n_clips)) if clip_indices is None else [int(i) for i in clip_indices]
    mj_ctx = build_mujoco_eval_models(
        scene_xml,
        sc_mode=sc_mode,
        floor_friction=floor_friction,
        timestep=dt,
    )

    dv_table: np.ndarray | None = None
    dw_table: np.ndarray | None = None
    push_sha = ""
    if lin_mag > 0.0 or ang_mag > 0.0:
        max_len = int(max(int(motion_lib.lengths_np[i]) for i in sel))
        max_pushes = max((max_len // int(push_every)) + 1, 1)
        dv_table, dw_table, push_sha = generate_clip_push_table_np(
            len(sel),
            max_pushes,
            seed=int(push_seed),
            profile_name=push_profile,
            lin_mag=lin_mag,
            ang_mag=ang_mag,
        )

    records: list[ClipEvalRecord] = []
    for slot, cid in enumerate(sel):
        records.append(
            rollout_single_clip_mujoco_cpu(
                cid,
                motion_lib,
                policy,
                mj_ctx,
                substeps=substeps,
                max_steps=max_steps,
                dv_table=dv_table,
                dw_table=dw_table,
                push_every=push_every if (lin_mag > 0.0 or ang_mag > 0.0) else 0,
                push_clip_slot=slot,
            )
        )

    eval_s = time.perf_counter() - t0
    sel_names = [motion_lib.names[i] for i in sel]
    extra_meta: dict[str, Any] = {
        "simulator": f"mujoco_cpu_{mujoco.__version__}",
        "method": "mimicduo",
        "policy_type": policy.policy_type,
        "policy_mode": policy.policy_mode,
        "resolved_policy_mode": policy.resolved_policy_mode,
        "actor_key": policy.actor_key,
        "deployable_verified": True,
        "uses_residual_action": bool(policy.residual_action),
        "self_collision_physics": sc_mode == "on",
        "sc_mode": sc_mode,
        "self_contact_probe_enabled": True,
        "floor_friction": float(floor_friction),
        "dt": float(dt),
        "substeps": int(substeps),
        "push_profile": push_profile,
        "push_seed": int(push_seed),
        "push_table_sha256": push_sha,
        "clip_names_sha256": compute_names_sha256(sel_names),
        "workers": 1,
        "eval_s": round(eval_s, 3),
    }
    return aggregate_eval_metrics(records, extra_meta=extra_meta)


def evaluate_checkpoint_mujoco_cpu(
    ckpt_path: str | Path,
    *,
    dataset: str = "bones_seed",
    bones_dir: str | Path = DEFAULT_BONES_MMAP_DIR,
    lafan_dir: str | Path | None = None,
    scene_xml: str | Path = DEFAULT_SCENE_XML,
    baked_model: str | Path = DEFAULT_BAKED_MODEL,
    policy_mode: str = "ema",
    sc_mode: str = "on",
    clip_ids: Sequence[int] | None = None,
    hard_tail_json: str | Path | None = None,
    stratified: int = 0,
    max_clips: int = 0,
    max_steps: int | None = None,
    push_profile: str = "clean",
    push_seed: int = 0,
    workers: int = 0,
    mlx_device: str = "cpu",
    floor_friction: float = 1.0,
    dt: float = 0.005,
    substeps: int = 4,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate a saved MimicDuo-Metal MLX checkpoint across CPU MuJoCo 4.2.0 workers."""
    t_total = time.perf_counter()
    if push_profile not in PUSH_PROFILES:
        raise ValueError(f"Unknown push_profile={push_profile!r}; choices: {tuple(PUSH_PROFILES)}")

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

    n_workers = int(workers) if int(workers) > 0 else min(os.cpu_count() or 1, 18)
    n_workers = max(1, min(n_workers, len(selected)))

    if n_workers == 1:
        policy = MimicDuoEvalPolicy.from_checkpoint(
            ckpt_path,
            policy_mode=policy_mode,
            compute_dtype=mx.float32,
            baked_model_path=baked_model,
        )
        res, per_clip = evaluate_in_memory_mujoco_cpu(
            motion_lib,
            policy,
            selected,
            scene_xml=scene_xml,
            sc_mode=sc_mode,
            floor_friction=floor_friction,
            dt=dt,
            substeps=substeps,
            max_steps=max_steps,
            push_profile=push_profile,
            push_seed=push_seed,
        )
        res["ckpt"] = str(Path(ckpt_path).resolve())
        res["dataset"] = dataset
        res["total_s"] = round(time.perf_counter() - t_total, 3)
        return res, per_clip

    # Longest-first round-robin sharding across CPU workers for balanced wall-clock runtime
    lin_mag, ang_mag, push_every = PUSH_PROFILES[push_profile]
    max_len = int(max(int(motion_lib.lengths_np[i]) for i in selected))
    max_pushes = max((max_len // int(push_every)) + 1, 1) if int(push_every) > 0 else 0
    push_sha = ""
    if lin_mag > 0.0 or ang_mag > 0.0:
        _, _, push_sha = generate_clip_push_table_np(
            len(selected),
            max_pushes,
            seed=int(push_seed),
            profile_name=push_profile,
            lin_mag=lin_mag,
            ang_mag=ang_mag,
        )

    indexed_pairs = [(cid, slot) for slot, cid in enumerate(selected)]
    indexed_pairs.sort(key=lambda cs: int(motion_lib.lengths_np[cs[0]]), reverse=True)
    shards: list[list[tuple[int, int]]] = [[] for _ in range(n_workers)]
    for k, pair in enumerate(indexed_pairs):
        shards[k % n_workers].append(pair)
    shards = [s for s in shards if s]

    worker_cfg = {
        "dataset": dataset,
        "bones_dir": str(Path(bones_dir).resolve()) if dataset == "bones_seed" else "",
        "lafan_dir": str(Path(lafan_dir).resolve()) if lafan_dir is not None else "",
        "ckpt_path": str(Path(ckpt_path).resolve()),
        "policy_mode": policy_mode,
        "baked_model": str(Path(baked_model).resolve()),
        "scene_xml": str(Path(scene_xml).resolve()),
        "sc_mode": sc_mode,
        "floor_friction": float(floor_friction),
        "dt": float(dt),
        "substeps": int(substeps),
        "max_steps": max_steps,
        "push_profile": push_profile,
        "push_seed": int(push_seed),
        "push_num_clips": len(selected),
        "push_max_pushes": max_pushes,
        "lin_mag": float(lin_mag),
        "ang_mag": float(ang_mag),
        "push_every": int(push_every) if (lin_mag > 0.0 or ang_mag > 0.0) else 0,
        "mlx_device": mlx_device,
    }

    t_eval = time.perf_counter()
    ctx = mp.get_context("spawn")
    all_records: list[ClipEvalRecord] = []
    with ProcessPoolExecutor(
        max_workers=len(shards),
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(worker_cfg,),
    ) as pool:
        for chunk_res in pool.map(_worker_eval_chunk, shards):
            all_records.extend(chunk_res)
    eval_s = time.perf_counter() - t_eval

    # Restore original selection order for deterministic reporting
    order_pos = {cid: pos for pos, cid in enumerate(selected)}
    all_records.sort(key=lambda r: order_pos[r.clip_idx])

    # Load lightweight metadata from checkpoint meta.json
    probe_policy = MimicDuoEvalPolicy.from_checkpoint(
        ckpt_path,
        policy_mode=policy_mode,
        compute_dtype=mx.float32,
        baked_model_path=baked_model,
    )
    sel_names = [motion_lib.names[i] for i in selected]
    extra_meta: dict[str, Any] = {
        "simulator": f"mujoco_cpu_{mujoco.__version__}",
        "method": "mimicduo",
        "dataset": dataset,
        "ckpt": str(Path(ckpt_path).resolve()),
        "policy_type": probe_policy.policy_type,
        "policy_mode": probe_policy.policy_mode,
        "resolved_policy_mode": probe_policy.resolved_policy_mode,
        "actor_key": probe_policy.actor_key,
        "deployable_verified": True,
        "uses_residual_action": bool(probe_policy.residual_action),
        "self_collision_physics": sc_mode == "on",
        "sc_mode": sc_mode,
        "self_contact_probe_enabled": True,
        "floor_friction": float(floor_friction),
        "dt": float(dt),
        "substeps": int(substeps),
        "push_profile": push_profile,
        "push_seed": int(push_seed),
        "push_table_sha256": push_sha,
        "clip_names_sha256": compute_names_sha256(sel_names),
        "workers": len(shards),
        "eval_s": round(eval_s, 3),
        "total_s": round(time.perf_counter() - t_total, 3),
    }
    return aggregate_eval_metrics(all_records, extra_meta=extra_meta)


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="MimicDuo-Metal MLX checkpoint dir or .npz")
    ap.add_argument("--dataset", default="bones_seed", choices=("bones_seed", "lafan1"))
    ap.add_argument("--bones-dir", type=Path, default=DEFAULT_BONES_MMAP_DIR)
    ap.add_argument(
        "--lafan-dir",
        type=Path,
        default=None,
        help="Directory containing 50 Hz LAFAN1 *_{tag}.npz caches (for --dataset lafan1)",
    )
    ap.add_argument("--scene-xml", type=Path, default=DEFAULT_SCENE_XML)
    ap.add_argument("--baked-model", type=Path, default=DEFAULT_BAKED_MODEL)
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument("--sc-mode", default="on", choices=("on", "off"))
    ap.add_argument("--clip-ids", default=None, help="Comma-separated clip indices or file path")
    ap.add_argument("--max-clips", type=int, default=0, help="Cap total clips evaluated (0 = no cap)")
    ap.add_argument("--stratified", type=int, default=0, help="Deterministic length-stratified N clips")
    ap.add_argument("--hard-tail-json", type=Path, default=None, help="Hard-Tail clip list JSON (e.g. 2,446 clips)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional per-clip step cap (0 = full clip)")
    ap.add_argument("--push-profile", default="clean", choices=tuple(PUSH_PROFILES))
    ap.add_argument("--push-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="CPU worker processes (0 = auto up to 18)")
    ap.add_argument("--mlx-device", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--save-per-clip", action="store_true", default=False)
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    import json

    args = build_parser().parse_args(argv)
    result, per_clip = evaluate_checkpoint_mujoco_cpu(
        args.ckpt,
        dataset=args.dataset,
        bones_dir=args.bones_dir,
        lafan_dir=args.lafan_dir,
        scene_xml=args.scene_xml,
        baked_model=args.baked_model,
        policy_mode=args.policy_mode,
        sc_mode=args.sc_mode,
        clip_ids=_parse_clip_ids(args.clip_ids),
        hard_tail_json=args.hard_tail_json,
        stratified=args.stratified,
        max_clips=args.max_clips,
        max_steps=args.max_steps if args.max_steps > 0 else None,
        push_profile=args.push_profile,
        push_seed=args.push_seed,
        workers=args.workers,
        mlx_device=args.mlx_device,
    )
    payload = dict(result)
    if args.save_per_clip:
        payload["per_clip"] = per_clip
    if args.out is not None:
        atomic_write_json(args.out, payload)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
