"""L1 Task Ops, BONES-SEED Zero-Copy Mmap FK, PiBody, BeyondMimic VJP, V5 Step-Fuse & Exam Verification Suite.

Covers EVERY task/FK/pi_body/step-fuse/exam Metal kernel on Apple M5 Max GPU:
  1. `bones_materialize_ref` on BOTH synthetic (fp16 & fp32) AND real 6.26 GiB zero-copy mmap
     (`data/bones_mmap_v1/ref.bin`), verified against `BonesMotionLibMLX` + `G1MetalSim.kin_fwd`.
  2. `pi_body_fwd` parity vs `G1LocalPiBodyNumPy` (`< 2e-4`) across all `ref_mode`s (0, 1, 2) &
     bf16/f32, and `pi_body_bwd` vs central FD (`< 2e-3`) + gamma/done_prev/g_prop_in.
  3. `kin_bm_obs_rew_fwd` & `bm_obs_rew_fwd` reward / termination / proprio / anchor_rel /
     root_err / mberr / terms_sum parity vs `compute_beyondmimic_reward_np`, plus
     `kin_bm_obs_rew_vjp`, `bm_obs_rew_vjp`, and fused `step_kin_bm_fwd`/`step_kin_bm_bwd`
     parity & central FD (`< 3e-3`).
  4. `bones_step_prep_v5`, `bones_act_to_ctrl`, `bones_ctrl_vjp` (vs central FD `< 1e-3`).
  5. `step_check_mux_state_v5`, `step_mux_dr_risk_v5`, `pack_post_obs_mux_v5`.
  6. `bwd_ctrl_rms_v5` (exact 3-pass RMS clipping math check!), `bwd_prop_cotangents_v5`, `exam_step`.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mimicduo_metal.data.bones_motion import BonesMotionLibMLX, _compute_goal_features_np
from mimicduo_metal.data.constants import (
    BM_LINK_IDX,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PI_BODY_DIM,
    BONES_REF_COLS,
    DEFAULT_BAKED_MODEL,
    DEFAULT_BONES_MMAP_DIR,
    DT,
    G1_NQ,
    G1_NU,
    G1_NV,
    GOAL_FRAME_DIM,
    PROPRIO_DIM,
    Q0_NP_F32,
    TERM_HEIGHT,
    TERM_TILT,
    G1RobotConst,
    _G1CudaModelStruct,
)
from mimicduo_metal.engine.sim import G1MetalSim
from mimicduo_metal.engine.task_ops import G1MetalTaskOps
from mimicduo_metal.eval.metrics import (
    check_standard_termination_np,
    compute_beyondmimic_reward_np,
    gravity_b_from_quat_wxyz_np,
    quat_inv_wxyz_np,
    quat_mul_wxyz_np,
    quat_rot_wxyz_np,
    quat_wxyz_to_mat_np,
    quat_yaw_wxyz_np,
)
from mimicduo_metal.eval.policy_runner import G1LocalPiBodyNumPy


@pytest.fixture(scope="module")
def robot_const() -> G1RobotConst:
    return G1RobotConst(DEFAULT_BAKED_MODEL)


@pytest.fixture(scope="module")
def sim() -> G1MetalSim:
    return G1MetalSim(
        num_worlds=8,
        substeps=4,
        dt=0.005,
        max_iterations=16,
        solver_tol=1e-5,
        warm_start=False,
        enable_gravity=True,
        clamp_mode=1,
    )


@pytest.fixture(scope="module")
def task_ops(sim: G1MetalSim) -> G1MetalTaskOps:
    return G1MetalTaskOps(sim=sim)


def _rel_err(ana: np.ndarray, fd: np.ndarray) -> float:
    return float(np.linalg.norm(ana.astype(np.float64) - fd.astype(np.float64))) / (
        float(np.linalg.norm(fd.astype(np.float64))) + 1e-8
    )


def _directional_fd_check(
    eval_scalar_fn,
    xs: list[np.ndarray],
    grads_ana: list[np.ndarray],
    *,
    n_dirs: int = 10,
    eps: float = 1e-3,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    ana_projs, fd_projs = [], []
    for _ in range(n_dirs):
        dirs = [rng.choice([-1.0, 1.0], size=x.shape).astype(np.float32) for x in xs]
        xp = [x + np.float32(eps) * d for x, d in zip(xs, dirs)]
        xm = [x - np.float32(eps) * d for x, d in zip(xs, dirs)]
        fd_val = (float(eval_scalar_fn(*xp)) - float(eval_scalar_fn(*xm))) / (2.0 * eps)
        ana_val = sum(float(np.sum(g.astype(np.float64) * d.astype(np.float64))) for g, d in zip(grads_ana, dirs))
        ana_projs.append(ana_val)
        fd_projs.append(fd_val)
    return _rel_err(np.array(ana_projs), np.array(fd_projs))


def _make_synthetic_bones_ref(n_frames: int = 64, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth synthetic [n_frames, 71] BONES-SEED reference rows & ref_last."""
    rng = np.random.default_rng(seed)
    rows = np.zeros((n_frames, BONES_REF_COLS), dtype=np.float32)
    t = np.linspace(0.0, 2.0 * math.pi, n_frames, dtype=np.float32)
    rows[:, 0] = 0.2 * np.sin(t)
    rows[:, 1] = 0.1 * np.cos(t)
    rows[:, 2] = 0.78 + 0.03 * np.sin(2.0 * t)
    # Valid non-trivial wxyz root quaternions
    quats = np.stack([
        np.cos(0.3 * np.sin(t)),
        0.05 * np.sin(t),
        0.08 * np.cos(t),
        np.sin(0.3 * np.sin(t)),
    ], axis=-1).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    rows[:, 3:7] = quats
    rows[:, 7:36] = Q0_NP_F32[None, :] + rng.uniform(-0.25, 0.25, size=(n_frames, G1_NU)).astype(np.float32)
    rows[:, 36:39] = rng.uniform(-0.8, 0.8, size=(n_frames, 3)).astype(np.float32)
    rows[:, 39:42] = rng.uniform(-0.6, 0.6, size=(n_frames, 3)).astype(np.float32)
    rows[:, 42:71] = rng.uniform(-1.2, 1.2, size=(n_frames, G1_NU)).astype(np.float32)

    # Two clips: [0..31], [32..63]
    ref_last = np.empty((n_frames,), dtype=np.int32)
    ref_last[:32] = 31
    ref_last[32:] = n_frames - 1
    return rows, ref_last


# ============================================================================
# 1. `bones_materialize_ref`: Synthetic (fp16 & fp32) AND Real 6.26 GiB Mmap
# ============================================================================


@pytest.mark.parametrize("use_fp16", [False, True])
def test_bones_materialize_ref_synthetic(sim: G1MetalSim, task_ops: G1MetalTaskOps, use_fp16: bool):
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=10 + int(use_fp16))
    ref_np = rows_f32.astype(np.float16) if use_fp16 else rows_f32
    ref_mx = mx.array(ref_np)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)

    W = 6
    frames_np = np.array([0, 5, 29, 31, 35, 62], dtype=np.int32)
    prev_frames_np = np.array([0, 4, 28, 30, 34, 61], dtype=np.int32)
    goal_offs_np = np.array([0, 1, 2, 3, 8, 16, 28, 44], dtype=np.int32)

    mat = task_ops.bones_materialize_ref(
        ref_last_mx,
        mx.array(frames_np, dtype=mx.int32),
        ref_table=ref_mx,
        prev_frames=mx.array(prev_frames_np, dtype=mx.int32),
        goal_offsets=mx.array(goal_offs_np, dtype=mx.int32),
        goal_steps=8,
        goal_out_dim=680,  # padded beyond 8*68=544
        use_link_origin_vel=True,
        out_qpos=True,
        out_qvel=True,
        out_bpos=True,
        out_bquat=True,
        out_blin=True,
        out_bang=True,
        out_goal_f32=True,
        out_goal_bf16=True,
        out_ref_grav_z=True,
    )
    mx.eval(*mat)

    # Verify against BonesMotionLibMLX + G1MetalSim.kin_fwd
    lib = BonesMotionLibMLX(
        {"ref": ref_np, "names": ["c0", "c1"], "starts": [0, 32], "lengths": [32, 32]},
        build_frame_tables=True,
    )
    qp_cur_ref, qv_ref, gz_ref = lib.decode_qpos_qvel(frames_np, need_qvel=True, need_grav_z=True)
    qp_prev_ref, _, _ = lib.decode_qpos_qvel(prev_frames_np, need_qvel=False, need_grav_z=False)
    mx.eval(qp_cur_ref, qv_ref, gz_ref, qp_prev_ref)

    qp_mat = np.asarray(mat.qpos)  # [2*W, 36]
    assert qp_mat.shape == (2 * W, G1_NQ)
    assert float(np.max(np.abs(qp_mat[:W] - np.asarray(qp_cur_ref)))) < 1e-5
    assert float(np.max(np.abs(qp_mat[W:] - np.asarray(qp_prev_ref)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(mat.qvel) - np.asarray(qv_ref)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(mat.ref_grav_z) - np.asarray(gz_ref)))) < 1e-5

    # Verify 14-body FK against G1MetalSim.kin_fwd
    kin = sim.kin_fwd(qp_cur_ref, qv_ref)
    mx.eval(kin.xpos, kin.xquat_wxyz, kin.cvel)
    lids = list(BM_LINK_IDX)
    assert float(np.max(np.abs(np.asarray(mat.bpos) - np.asarray(kin.xpos)[:, lids, :]))) < 1e-5
    assert float(np.max(np.abs(np.asarray(mat.bquat) - np.asarray(kin.xquat_wxyz)[:, lids, :]))) < 1e-5
    assert float(np.max(np.abs(np.asarray(mat.blin) - np.asarray(kin.cvel)[:, lids, 3:6]))) < 1e-5
    assert float(np.max(np.abs(np.asarray(mat.bang) - np.asarray(kin.cvel)[:, lids, 0:3]))) < 1e-5

    # Also test CoM velocity mode (use_link_origin_vel=False)
    mat_com = task_ops.bones_materialize_ref(
        ref_last_mx,
        mx.array(frames_np, dtype=mx.int32),
        ref_table=ref_mx,
        use_link_origin_vel=False,
        out_qpos=False, out_qvel=False, out_bpos=False, out_bquat=False, out_blin=True, out_bang=False,
    )
    mx.eval(mat_com.blin)
    cm = _G1CudaModelStruct.from_buffer_copy(DEFAULT_BAKED_MODEL.read_bytes())
    v_origin = np.asarray(kin.cvel)[:, lids, 3:6]
    w_world = np.asarray(kin.cvel)[:, lids, 0:3]
    q_wxyz = np.asarray(kin.xquat_wxyz)[:, lids, :]
    com_local_14 = np.array(
        [[cm.com_local[lid - 2].x, cm.com_local[lid - 2].y, cm.com_local[lid - 2].z] for lid in lids],
        dtype=np.float64,
    )
    r_com = quat_rot_wxyz_np(q_wxyz, np.broadcast_to(com_local_14[None, :, :], (W, BM_NUM_BODIES, 3)))
    v_com_exp = v_origin + np.cross(w_world, r_com, axis=-1)
    assert float(np.max(np.abs(np.asarray(mat_com.blin) - v_com_exp))) < 1e-4

    # Verify goal_f32 (active 544D + zero-padded tail 544..680) and goal_bf16
    gf32 = np.asarray(mat.goal_f32)
    gbf16 = np.asarray(mat.goal_bf16.astype(mx.float32))
    assert gf32.shape == (W, 680)
    assert float(np.max(np.abs(gf32[:, 544:]))) == 0.0
    assert float(np.max(np.abs(gbf16[:, 544:]))) == 0.0
    # Compare active goal features against _compute_goal_features_np
    ref_f32_all = ref_np.astype(np.float32)
    qp_wxyz_all = ref_f32_all[:, :36].copy()
    qv_all = np.zeros((ref_np.shape[0], G1_NV), dtype=np.float32)
    # Build body-frame qvel for _compute_goal_features_np
    _, qv_all_mx, _ = lib.decode_qpos_qvel(np.arange(ref_np.shape[0], dtype=np.int32), need_qvel=True)
    mx.eval(qv_all_mx)
    qv_all = np.asarray(qv_all_mx)
    # Normalize root quat in qp_wxyz_all
    qn = qp_wxyz_all[:, 3:7]
    qp_wxyz_all[:, 3:7] = qn / np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-8)
    gfeat_all = _compute_goal_features_np(qp_wxyz_all, qv_all, Q0_NP_F32)
    for w in range(W):
        f0 = int(frames_np[w])
        fl = int(ref_last_np[f0])
        for g, off in enumerate(goal_offs_np):
            fk = min(f0 + int(off), fl)
            got = gf32[w, g * 68 : (g + 1) * 68]
            exp = gfeat_all[fk]
            err = float(np.max(np.abs(got - exp)))
            assert err < 2e-4, f"goal_f32 mismatch w={w}, g={g}: err={err:.6e}"
    # bf16 rounding tolerance
    assert float(np.max(np.abs(gbf16[:, :544] - gf32[:, :544]))) < 5e-2


def test_bones_materialize_ref_real_6gb_mmap(sim: G1MetalSim):
    """Test zero-copy Metal binding on the real 6.26 GiB BONES-SEED `data/bones_mmap_v1/ref.bin`."""
    assert (DEFAULT_BONES_MMAP_DIR / "ref.bin").is_file(), "Real BONES mmap ref.bin missing"
    # Use isolated context so we cleanly bind & unbind the 6.26 GiB zero-copy mmap
    iso_sim = G1MetalSim(num_worlds=8, isolated=True)
    iso_ops = G1MetalTaskOps(sim=iso_sim)

    lib = BonesMotionLibMLX(DEFAULT_BONES_MMAP_DIR, build_frame_tables=False, curr_cache_seed=None)
    iso_sim.bind_bones_ref_mmap(lib)
    try:
        assert iso_sim.has_bones_ref_mmap
        # Sample frames across beginning, middle, and far end of the 47.3M-frame (6.26 GiB) mmap!
        # Pick 8 diverse clips spanning the entire 6.26 GiB file
        clip_ids = np.array([0, 1, 1000, 25000, 64000, 95000, 120000, lib.n_clips - 1], dtype=np.int64)
        frames_np = (lib.starts_np[clip_ids] + np.minimum(5, lib.lengths_np[clip_ids] - 2)).astype(np.int32)
        clip_ends = lib.clip_end_i32_np[clip_ids]

        # Build compact per-frame ref_last covering only max(frames_np)+1? No, ref_last is indexed by frame!
        # Use lib.last_i32 (full 47.3M int32 table, ~180 MB) — fast on unified memory
        ref_last_mx = lib.last_i32
        frames_mx = mx.array(frames_np, dtype=mx.int32)

        mat = iso_ops.bones_materialize_ref(
            ref_last_mx,
            frames_mx,
            ref_table=None,  # reads directly from bound 6.26 GiB zero-copy mmap!
            goal_steps=8,
            use_link_origin_vel=True,
            out_qpos=True,
            out_qvel=True,
            out_bpos=True,
            out_bquat=True,
            out_blin=True,
            out_bang=True,
            out_goal_f32=True,
            out_ref_grav_z=True,
        )
        mx.eval(*mat)

        qp_ref, qv_ref, gz_ref = lib.decode_qpos_qvel(frames_np, need_qvel=True, need_grav_z=True)
        kin = iso_sim.kin_fwd(qp_ref, qv_ref)
        mx.eval(qp_ref, qv_ref, gz_ref, kin.xpos, kin.xquat_wxyz, kin.cvel)

        lids = list(BM_LINK_IDX)
        qpos_err = float(np.max(np.abs(np.asarray(mat.qpos) - np.asarray(qp_ref))))
        qvel_err = float(np.max(np.abs(np.asarray(mat.qvel) - np.asarray(qv_ref))))
        gz_err = float(np.max(np.abs(np.asarray(mat.ref_grav_z) - np.asarray(gz_ref))))
        bpos_err = float(np.max(np.abs(np.asarray(mat.bpos) - np.asarray(kin.xpos)[:, lids, :])))
        bquat_err = float(np.max(np.abs(np.asarray(mat.bquat) - np.asarray(kin.xquat_wxyz)[:, lids, :])))
        blin_err = float(np.max(np.abs(np.asarray(mat.blin) - np.asarray(kin.cvel)[:, lids, 3:6])))
        bang_err = float(np.max(np.abs(np.asarray(mat.bang) - np.asarray(kin.cvel)[:, lids, 0:3])))

        assert qpos_err < 1e-5, f"Real mmap qpos err={qpos_err:.6e}"
        assert qvel_err < 1e-5, f"Real mmap qvel err={qvel_err:.6e}"
        assert gz_err < 1e-5, f"Real mmap grav_z err={gz_err:.6e}"
        assert bpos_err < 1e-5, f"Real mmap bpos err={bpos_err:.6e}"
        assert bquat_err < 1e-5, f"Real mmap bquat err={bquat_err:.6e}"
        assert blin_err < 1e-5, f"Real mmap blin err={blin_err:.6e}"
        assert bang_err < 1e-5, f"Real mmap bang err={bang_err:.6e}"
        assert np.all(np.isfinite(np.asarray(mat.goal_f32)))
        assert np.all(frames_np <= clip_ends)
    finally:
        iso_sim.unbind_bones_ref_mmap()
        assert not iso_sim.has_bones_ref_mmap


# ============================================================================
# 2. `pi_body_fwd` Parity vs `G1LocalPiBodyNumPy` & `pi_body_bwd` vs Central FD
# ============================================================================


@pytest.mark.parametrize("ref_mode", [0, 1, 2])
def test_pi_body_fwd_parity_and_bwd_fd(task_ops: G1MetalTaskOps, ref_mode: int):
    W = 6
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=101 + ref_mode)
    rng = np.random.default_rng(105 + ref_mode)

    # Construct aobs [W, 1704] float32 with proprio at prop_off=9*93=837, pi_body at pi_off=936
    aobs_dim = 1704
    prop_off = 9 * PROPRIO_DIM
    pi_off = 10 * PROPRIO_DIM + 6
    aobs_np = rng.uniform(-0.3, 0.3, size=(W, aobs_dim)).astype(np.float32)
    # Set valid unit gravity vector at prop[61:64] (tilted slightly so min_h is unique!)
    grav = np.tile(np.array([[0.12, -0.08, -0.989]], dtype=np.float32), (W, 1))
    grav += rng.uniform(-0.05, 0.05, size=(W, 3)).astype(np.float32)
    grav /= np.linalg.norm(grav, axis=-1, keepdims=True)
    aobs_np[:, prop_off + 61 : prop_off + 64] = grav

    frames_np = np.array([2, 10, 25, 31, 40, 63], dtype=np.int32)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)
    frames_mx = mx.array(frames_np, dtype=mx.int32)

    if ref_mode == 0:
        ref_primary = mx.array(rows_f32, dtype=mx.float32)
        ref_qvel_opt = None
        ref_used = rows_f32
    elif ref_mode == 1:
        rows_f16 = rows_f32.astype(np.float16)
        ref_primary = mx.array(rows_f16, dtype=mx.float16)
        ref_qvel_opt = None
        ref_used = rows_f16.astype(np.float32)
    else:
        lib = BonesMotionLibMLX(
            {"ref": rows_f32, "names": ["c0", "c1"], "starts": [0, 32], "lengths": [32, 32]},
            build_frame_tables=True,
        )
        qp_all, qv_all, _ = lib.decode_qpos_qvel(np.arange(64, dtype=np.int32), need_qvel=True)
        mx.eval(qp_all, qv_all)
        ref_primary = qp_all
        ref_qvel_opt = qv_all
        ref_used = rows_f32

    out_f32 = task_ops.pi_body_fwd(
        mx.array(aobs_np),
        frames_mx,
        ref_last_mx,
        prop_off=prop_off,
        pi_off=pi_off,
        ref_mode=ref_mode,
        ref_primary=ref_primary,
        ref_qvel_opt=ref_qvel_opt,
    )
    mx.eval(out_f32)
    out_np = np.asarray(out_f32)

    # Non-pi slices untouched
    assert float(np.max(np.abs(out_np[:, :pi_off] - aobs_np[:, :pi_off]))) == 0.0
    assert float(np.max(np.abs(out_np[:, pi_off + BM_PI_BODY_DIM :] - aobs_np[:, pi_off + BM_PI_BODY_DIM :]))) == 0.0

    # Compare against G1LocalPiBodyNumPy
    pi_np = G1LocalPiBodyNumPy(DEFAULT_BAKED_MODEL)
    prop = aobs_np[:, prop_off : prop_off + 64]
    q_rob = prop[:, 0:29] + Q0_NP_F32[None, :]
    qd_rob = prop[:, 29:58] * 5.0
    w_rob = prop[:, 58:61] * 2.0
    up_rob = -prop[:, 61:64]

    f1 = np.minimum(frames_np + 1, ref_last_np[frames_np])
    r_rows = ref_used[f1]
    q_ref = r_rows[:, 7:36]
    qd_ref = r_rows[:, 42:71]
    rq_wxyz = r_rows[:, 3:7].astype(np.float64)
    rq_wxyz /= np.maximum(np.linalg.norm(rq_wxyz, axis=-1, keepdims=True), 1e-12)
    w_ref = quat_rot_wxyz_np(quat_inv_wxyz_np(rq_wxyz), r_rows[:, 39:42].astype(np.float64)).astype(np.float32)
    up_ref = (-gravity_b_from_quat_wxyz_np(rq_wxyz)).astype(np.float32)

    exp_pi = pi_np.compute(q_rob, qd_rob, w_rob, up_rob, q_ref, qd_ref, w_ref, up_ref)
    got_pi = out_np[:, pi_off : pi_off + BM_PI_BODY_DIM]
    max_err = float(np.max(np.abs(got_pi - exp_pi)))
    assert max_err < 2e-4, f"pi_body_fwd (ref_mode={ref_mode}) vs G1LocalPiBodyNumPy err={max_err:.6e}"

    # Verify skip_mask skips masked worlds cleanly
    skip_mask = np.array([0, 1, 0, 1, 0, 0], dtype=np.uint8)
    out_skip = task_ops.pi_body_fwd(
        mx.array(aobs_np),
        frames_mx,
        ref_last_mx,
        prop_off=prop_off,
        pi_off=pi_off,
        ref_mode=ref_mode,
        ref_primary=ref_primary,
        ref_qvel_opt=ref_qvel_opt,
        skip_mask=mx.array(skip_mask),
    )
    mx.eval(out_skip)
    os_np = np.asarray(out_skip)
    assert float(np.max(np.abs(os_np[[1, 3], pi_off : pi_off + BM_PI_BODY_DIM] - aobs_np[[1, 3], pi_off : pi_off + BM_PI_BODY_DIM]))) == 0.0
    assert float(np.max(np.abs(os_np[[0, 2, 4, 5]] - out_np[[0, 2, 4, 5]]))) == 0.0

    # Test pi_body_bwd vs central FD on ref_mode == 0 (all 64 robot proprio inputs)
    if ref_mode == 0:
        # Use small errors so e_pos and e_vel are strictly inside (-5, 5) clip bounds!
        aobs_fd = aobs_np.copy()
        aobs_fd[:, prop_off : prop_off + 29] = q_ref - Q0_NP_F32[None, :] + rng.uniform(-0.03, 0.03, size=(W, 29)).astype(np.float32)
        aobs_fd[:, prop_off + 29 : prop_off + 58] = qd_ref * 0.2 + rng.uniform(-0.05, 0.05, size=(W, 29)).astype(np.float32)
        aobs_fd[:, prop_off + 58 : prop_off + 61] = w_ref * 0.5 + rng.uniform(-0.05, 0.05, size=(W, 3)).astype(np.float32)
        aobs_fd[:, prop_off + 61 : prop_off + 64] = -up_ref + rng.uniform(-0.03, 0.03, size=(W, 3)).astype(np.float32)

        # Forward pass populates aobs[:, pi_off:pi_off+224] (which pi_body_bwd reads for clamp masks!)
        aobs_filled = task_ops.pi_body_fwd(
            mx.array(aobs_fd), frames_mx, ref_last_mx,
            prop_off=prop_off, pi_off=pi_off, ref_mode=0, ref_primary=ref_primary,
        )
        d_aobs_np = rng.normal(size=(W, aobs_dim)).astype(np.float32)
        gamma = 0.85
        done_prev_np = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
        g_prop_init_np = rng.normal(size=(W, PROPRIO_DIM)).astype(np.float32)

        g_prop_out = task_ops.pi_body_bwd(
            aobs_filled,
            mx.array(d_aobs_np),
            prop_off=prop_off,
            pi_off=pi_off,
            gamma=gamma,
            done_prev=mx.array(done_prev_np),
            g_prop_in=mx.array(g_prop_init_np),
        )
        mx.eval(g_prop_out)
        gp_np = np.asarray(g_prop_out)

        # World 2 (done_prev=1) and dims 64..93 must stay equal to g_prop_init_np
        assert float(np.max(np.abs(gp_np[2] - g_prop_init_np[2]))) == 0.0
        assert float(np.max(np.abs(gp_np[:, 64:] - g_prop_init_np[:, 64:]))) == 0.0

        # Pure VJP gradient for alive worlds
        g_pi_pure = task_ops.pi_body_bwd(
            aobs_filled, mx.array(d_aobs_np), prop_off=prop_off, pi_off=pi_off, gamma=1.0
        )
        mx.eval(g_pi_pure)
        g_pure_np = np.asarray(g_pi_pure)
        # Verify gamma accumulation on alive worlds
        alive = np.array([0, 1, 3, 4, 5])
        assert float(np.max(np.abs(gp_np[alive] - (g_prop_init_np[alive] + gamma * g_pure_np[alive])))) < 1e-5

        # Central FD over prop_in [W, 64]
        prop0 = aobs_fd[:, prop_off : prop_off + 64].copy()
        w_pi = d_aobs_np[:, pi_off : pi_off + BM_PI_BODY_DIM]

        def eval_pi_scalar(p64: np.ndarray) -> float:
            ao = aobs_fd.copy()
            ao[:, prop_off : prop_off + 64] = p64
            out = task_ops.pi_body_fwd(
                mx.array(ao), frames_mx, ref_last_mx,
                prop_off=prop_off, pi_off=pi_off, ref_mode=0, ref_primary=ref_primary,
            )
            mx.eval(out)
            return float(np.sum(np.asarray(out)[:, pi_off : pi_off + BM_PI_BODY_DIM].astype(np.float64) * w_pi.astype(np.float64)))

        rel = _directional_fd_check(eval_pi_scalar, [prop0], [g_pure_np[:, :64]], n_dirs=10, eps=1e-3, seed=111)
        assert rel < 2e-3, f"pi_body_bwd directional FD rel_err={rel:.6e} (limit 2e-3)"

        # Also verify BF16 aobs forward parity
        out_bf16 = task_ops.pi_body_fwd(
            mx.array(aobs_np).astype(mx.bfloat16), frames_mx, ref_last_mx,
            prop_off=prop_off, pi_off=pi_off, ref_mode=0, ref_primary=ref_primary,
        )
        mx.eval(out_bf16)
        assert out_bf16.dtype == mx.bfloat16
        assert float(np.max(np.abs(np.asarray(out_bf16.astype(mx.float32))[:, pi_off : pi_off + BM_PI_BODY_DIM] - exp_pi))) < 8e-2


# ============================================================================
# 3. `kin_bm_obs_rew_fwd` / `bm_obs_rew_fwd` / VJP & Fused `step_kin_bm_fwd/bwd`
# ============================================================================


@pytest.mark.parametrize("anchor_pelvis", [True, False])
def test_kin_bm_and_bm_fwd_parity_and_vjp_fd(
    sim: G1MetalSim, task_ops: G1MetalTaskOps, robot_const: G1RobotConst, anchor_pelvis: bool
):
    W = 4
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=201 + int(anchor_pelvis))
    ref_mx = mx.array(rows_f32, dtype=mx.float32)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)
    frames_cur = mx.array([5, 12, 35, 48], dtype=mx.int32)
    frames_prev = mx.array([4, 11, 34, 47], dtype=mx.int32)

    mat_cur = task_ops.bones_materialize_ref(
        ref_last_mx, frames_cur, ref_table=ref_mx, prev_frames=frames_prev,
        use_link_origin_vel=True,
        out_qpos=True, out_qvel=True, out_bpos=True, out_bquat=True, out_blin=True, out_bang=True,
    )
    mx.eval(*mat_cur)
    ref_qpos_cur = mat_cur.qpos[:W]
    ref_qpos_prev = mat_cur.qpos[W:]
    ref_bpos, ref_bquat, ref_blin, ref_bang = mat_cur.bpos, mat_cur.bquat, mat_cur.blin, mat_cur.bang

    # Create slightly perturbed robot state (inside termination bounds for worlds 0..2, outside for world 3?
    # Keep all inside bounds for smooth FD, test termination explicitly below!)
    rng = np.random.default_rng(205 + int(anchor_pelvis))
    q_next_np = np.asarray(ref_qpos_cur).copy()
    q_next_np[:, 0:3] += rng.uniform(-0.08, 0.08, size=(W, 3)).astype(np.float32)
    q_next_np[:, 3:7] += rng.uniform(-0.04, 0.04, size=(W, 4)).astype(np.float32)
    q_next_np[:, 3:7] /= np.linalg.norm(q_next_np[:, 3:7], axis=-1, keepdims=True)
    q_next_np[:, 7:] += rng.uniform(-0.10, 0.10, size=(W, G1_NU)).astype(np.float32)
    # Deliberately exceed one joint's soft limit on world 0 so joint_limit penalty & gradient are exercised
    q_next_np[0, 7 + 3] = float(robot_const.soft_hi_np[3]) + 0.04

    v_next_np = np.asarray(mat_cur.qvel).copy() + rng.uniform(-0.15, 0.15, size=(W, G1_NV)).astype(np.float32)
    act_np = rng.uniform(-0.4, 0.4, size=(W, G1_NU)).astype(np.float32)
    pact_np = rng.uniform(-0.4, 0.4, size=(W, G1_NU)).astype(np.float32)
    p2act_np = rng.uniform(-0.4, 0.4, size=(W, G1_NU)).astype(np.float32)
    enc_bias_np = rng.uniform(-0.02, 0.02, size=(W, G1_NU)).astype(np.float32)

    q_mx, v_mx = mx.array(q_next_np), mx.array(v_next_np)
    a_mx, pa_mx, p2a_mx = mx.array(act_np), mx.array(pact_np), mx.array(p2act_np)
    eb_mx = mx.array(enc_bias_np)

    # 1) Fused kin_bm_obs_rew_fwd
    res_kin_bm = task_ops.kin_bm_obs_rew_fwd(
        q_mx, v_mx, a_mx, pa_mx,
        ref_qpos_cur, ref_bpos, ref_bquat, ref_blin, ref_bang,
        with_term_penalty=False,
        anchor_pelvis=anchor_pelvis,
        compute_mberr=True,
        accumulate_terms_sum=True,
        enc_bias=eb_mx,
    )
    # 2) Standalone kin_fwd + bm_obs_rew_fwd
    kin = sim.kin_fwd(q_mx, v_mx)
    res_bm = task_ops.bm_obs_rew_fwd(
        q_mx, v_mx, kin.xpos, kin.xquat_wxyz, kin.cvel, a_mx, pa_mx,
        ref_qpos_cur, ref_bpos, ref_bquat, ref_blin, ref_bang,
        with_term_penalty=False,
        anchor_pelvis=anchor_pelvis,
        compute_terms=True,
        compute_mberr=True,
        accumulate_terms_sum=True,
        enc_bias=eb_mx,
    )
    mx.eval(*res_kin_bm, *res_bm, *kin)

    # Exact parity between kin_bm_obs_rew_fwd and kin_fwd + bm_obs_rew_fwd
    assert float(np.max(np.abs(np.asarray(res_kin_bm.reward) - np.asarray(res_bm.reward)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res_kin_bm.terminated) - np.asarray(res_bm.terminated)))) == 0.0
    assert float(np.max(np.abs(np.asarray(res_kin_bm.proprio) - np.asarray(res_bm.proprio)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res_kin_bm.anchor_rel) - np.asarray(res_bm.anchor_rel)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res_kin_bm.root_err) - np.asarray(res_bm.root_err)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res_kin_bm.mberr) - np.asarray(res_bm.mberr)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res_kin_bm.terms_sum) - np.asarray(res_bm.terms_sum)))) < 1e-5

    # 3) Parity against `compute_beyondmimic_reward_np` & exact NumPy formulas
    lids = list(BM_LINK_IDX)
    bpos_np = np.asarray(kin.xpos)[:, lids, :]
    bquat_np = np.asarray(kin.xquat_wxyz)[:, lids, :]
    blin_np = np.asarray(kin.cvel)[:, lids, 3:6]
    bang_np = np.asarray(kin.cvel)[:, lids, 0:3]

    rew_np, terms_dict = compute_beyondmimic_reward_np(
        bpos_np, bquat_np, blin_np, bang_np,
        np.asarray(ref_bpos), np.asarray(ref_bquat), np.asarray(ref_blin), np.asarray(ref_bang),
        q_next_np[:, 7:], act_np, pact_np,
        robot_const.soft_lo_np, robot_const.soft_hi_np,
        anchor_k=(0 if anchor_pelvis else 7),
        dt=DT,
        return_terms=True,
    )
    rew_err = float(np.max(np.abs(np.asarray(res_kin_bm.reward) - rew_np)))
    assert rew_err < 1e-5, f"kin_bm reward vs NumPy err={rew_err:.6e} (anchor_pelvis={anchor_pelvis})"

    # Check all 8 individual terms & terms_sum
    term_names = ("root_pos", "root_ori", "body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "action_rate", "joint_limit")
    bm_terms = np.asarray(res_bm.terms)  # [W, 8]
    bm_tsum = np.asarray(res_kin_bm.terms_sum)  # [9]
    for k, tn in enumerate(term_names):
        assert float(np.max(np.abs(bm_terms[:, k] - terms_dict[tn]))) < 1e-5
        assert abs(float(bm_tsum[k]) - float(np.mean(terms_dict[tn]))) < 1e-5

    # Check proprio (93D), anchor_rel (9D), root_err (4D), termination
    q_root_wxyz = np.stack([q_next_np[:, 6], q_next_np[:, 3], q_next_np[:, 4], q_next_np[:, 5]], axis=-1)
    rq_xyzw = np.asarray(ref_qpos_cur)[:, 3:7]
    rq_root_wxyz = np.stack([rq_xyzw[:, 3], rq_xyzw[:, 0], rq_xyzw[:, 1], rq_xyzw[:, 2]], axis=-1)
    grav_b = gravity_b_from_quat_wxyz_np(q_root_wxyz)
    ref_gz = gravity_b_from_quat_wxyz_np(rq_root_wxyz)[:, 2]
    exp_term = check_standard_termination_np(q_next_np[:, 2], np.asarray(ref_qpos_cur)[:, 2], grav_b[:, 2], ref_gz).astype(np.float32)
    assert float(np.max(np.abs(np.asarray(res_kin_bm.terminated) - exp_term))) == 0.0

    exp_prop = np.concatenate([
        q_next_np[:, 7:] - Q0_NP_F32[None, :] + enc_bias_np,
        v_next_np[:, 6:] * 0.2,
        v_next_np[:, 3:6] * 0.5,
        grav_b,
        act_np,
    ], axis=-1)
    assert float(np.max(np.abs(np.asarray(res_kin_bm.proprio) - exp_prop))) < 1e-5

    anc_k = 0 if anchor_pelvis else 7
    ra_p, ra_q = bpos_np[:, anc_k, :], bquat_np[:, anc_k, :]
    ma_p, ma_q = np.asarray(ref_bpos)[:, anc_k, :], np.asarray(ref_bquat)[:, anc_k, :]
    exp_anc_pos = quat_rot_wxyz_np(quat_inv_wxyz_np(ra_q), ma_p - ra_p)
    anc_R = quat_wxyz_to_mat_np(quat_mul_wxyz_np(quat_inv_wxyz_np(ra_q), ma_q))
    exp_anc_6d = np.concatenate([anc_R[:, :, 0], anc_R[:, :, 1]], axis=-1)
    exp_anc = np.concatenate([exp_anc_pos, exp_anc_6d], axis=-1)
    assert float(np.max(np.abs(np.asarray(res_kin_bm.anchor_rel) - exp_anc))) < 1e-5

    qy_inv = quat_inv_wxyz_np(quat_yaw_wxyz_np(q_root_wxyz))
    v_loc = quat_rot_wxyz_np(qy_inv, v_next_np[:, 0:3])
    exp_rerr = np.concatenate([(q_next_np[:, 2] - np.asarray(ref_qpos_cur)[:, 2])[:, None], v_loc], axis=-1)
    assert float(np.max(np.abs(np.asarray(res_kin_bm.root_err) - exp_rerr))) < 1e-5

    # Verify termination triggers when pelvis drops > TERM_HEIGHT
    q_drop = q_next_np.copy()
    q_drop[1, 2] -= (TERM_HEIGHT + 0.10)
    res_drop = task_ops.kin_bm_obs_rew_fwd(
        mx.array(q_drop), v_mx, a_mx, pa_mx,
        ref_qpos_cur, ref_bpos, ref_bquat, ref_blin, ref_bang,
        with_term_penalty=True, tp_w=1.5, anchor_pelvis=anchor_pelvis,
    )
    mx.eval(res_drop.terminated, res_drop.reward)
    assert float(np.asarray(res_drop.terminated)[1]) == 1.0

    # 4) `kin_bm_obs_rew_vjp` vs central FD (including tp_w, w_action_acc, residual_action, all cotangents!)
    w_rew = rng.normal(size=(W,)).astype(np.float32)
    w_prop = rng.normal(size=(W, PROPRIO_DIM)).astype(np.float32)
    w_anc = rng.normal(size=(W, 9)).astype(np.float32)
    w_rerr = rng.normal(size=(W, 4)).astype(np.float32)
    w_mb = rng.normal(size=(W, BM_MBERR_DIM)).astype(np.float32)

    # Ensure dz > tp_dz0 on world 2 to exercise soft term penalty derivative too
    q_vjp_np = q_next_np.copy()
    q_vjp_np[2, 2] += 0.20  # > tp_dz0=0.15, < term_height=0.25

    vjp_res = task_ops.kin_bm_obs_rew_vjp(
        mx.array(q_vjp_np), v_mx, a_mx, pa_mx,
        ref_qpos_cur, ref_bpos, ref_bquat, ref_blin, ref_bang,
        with_term_penalty=True,
        residual_action=True,
        action_rate_setpoint=True,
        tp_w=0.8,
        w_action_rate=-0.1,
        w_action_acc=-0.05,
        anchor_pelvis=anchor_pelvis,
        prev2_action=p2a_mx,
        ref_qpos_prev_dense=ref_qpos_prev,
        g_reward=mx.array(w_rew),
        g_proprio=mx.array(w_prop),
        g_anchor_rel=mx.array(w_anc),
        g_root_err=mx.array(w_rerr),
        g_mberr=mx.array(w_mb),
    )
    mx.eval(*vjp_res)

    def eval_kin_bm_loss(qn, vn, an, pan, p2n) -> float:
        r = task_ops.kin_bm_obs_rew_fwd(
            mx.array(qn), mx.array(vn), mx.array(an), mx.array(pan),
            ref_qpos_cur, ref_bpos, ref_bquat, ref_blin, ref_bang,
            with_term_penalty=True,
            residual_action=True,
            action_rate_setpoint=True,
            tp_w=0.8,
            w_action_rate=-0.1,
            w_action_acc=-0.05,
            anchor_pelvis=anchor_pelvis,
            compute_mberr=True,
            prev2_action=mx.array(p2n),
            ref_qpos_prev_dense=ref_qpos_prev,
        )
        mx.eval(r.reward, r.proprio, r.anchor_rel, r.root_err, r.mberr)
        return float(
            np.sum(np.asarray(r.reward, dtype=np.float64) * w_rew)
            + np.sum(np.asarray(r.proprio, dtype=np.float64) * w_prop)
            + np.sum(np.asarray(r.anchor_rel, dtype=np.float64) * w_anc)
            + np.sum(np.asarray(r.root_err, dtype=np.float64) * w_rerr)
            + np.sum(np.asarray(r.mberr, dtype=np.float64) * w_mb)
        )

    rel_vjp = _directional_fd_check(
        eval_kin_bm_loss,
        [q_vjp_np, v_next_np, act_np, pact_np, p2act_np],
        [
            np.asarray(vjp_res.gq_tot),
            np.asarray(vjp_res.gv_tot),
            np.asarray(vjp_res.gaction),
            np.asarray(vjp_res.gprev_action),
            np.asarray(vjp_res.gprev2_action),
        ],
        n_dirs=10,
        eps=1e-3,
        seed=211 + int(anchor_pelvis),
    )
    assert rel_vjp < 3e-3, f"kin_bm_obs_rew_vjp FD rel_err={rel_vjp:.6e} (anchor_pelvis={anchor_pelvis})"


def test_fused_step_kin_bm_fwd_bwd_parity_and_fd(sim: G1MetalSim, task_ops: G1MetalTaskOps):
    """Verify fused `step_kin_bm_fwd` / `step_kin_bm_bwd` against unfused ops AND central FD (< 3e-3)."""
    W = 4
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=301)
    ref_mx = mx.array(rows_f32, dtype=mx.float32)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)
    frames = mx.array([5, 10, 35, 45], dtype=mx.int32)
    mat = task_ops.bones_materialize_ref(
        ref_last_mx, frames, ref_table=ref_mx,
        use_link_origin_vel=True,
        out_qpos=True, out_qvel=True, out_bpos=True, out_bquat=True, out_blin=True, out_bang=True,
    )
    mx.eval(*mat)

    rng = np.random.default_rng(305)
    # Free-floating height so Newton converges tightly and FD is smooth
    q_in_np = np.asarray(mat.qpos).copy()
    q_in_np[:, 2] = 2.0
    v_in_np = np.asarray(mat.qvel).copy() * 0.5
    ctrl_np = (Q0_NP_F32[None, :] + rng.uniform(-0.15, 0.15, size=(W, G1_NU))).astype(np.float32)
    act_np = rng.uniform(-0.3, 0.3, size=(W, G1_NU)).astype(np.float32)
    pact_np = rng.uniform(-0.3, 0.3, size=(W, G1_NU)).astype(np.float32)

    w_rew = rng.normal(size=(W,)).astype(np.float32)
    w_prop = rng.normal(size=(W, PROPRIO_DIM)).astype(np.float32)
    w_anc = rng.normal(size=(W, 9)).astype(np.float32)
    w_rerr = rng.normal(size=(W, 4)).astype(np.float32)
    w_mb = rng.normal(size=(W, BM_MBERR_DIM)).astype(np.float32)
    w_q = rng.normal(size=(W, G1_NQ)).astype(np.float32)
    w_v = rng.normal(size=(W, G1_NV)).astype(np.float32)

    # Fused forward
    fused_f = task_ops.step_kin_bm_fwd(
        mx.array(q_in_np), mx.array(v_in_np), mx.array(ctrl_np), mx.array(act_np), mx.array(pact_np),
        mat.qpos, mat.bpos, mat.bquat, mat.blin, mat.bang,
        substeps=4, max_iterations=16, solver_tol=1e-5, warm_start=False,
        record_tape=True, clear_ws=True, anchor_pelvis=True, compute_mberr=True,
    )
    # Unfused forward
    qo_u, vo_u, tape_u = sim.step_forward(
        mx.array(q_in_np), mx.array(v_in_np), mx.array(ctrl_np),
        substeps=4, max_iterations=16, solver_tol=1e-5, warm_start=False,
        record_tape=True, clear_ws=True,
    )
    bm_u = task_ops.kin_bm_obs_rew_fwd(
        qo_u, vo_u, mx.array(act_np), mx.array(pact_np),
        mat.qpos, mat.bpos, mat.bquat, mat.blin, mat.bang,
        anchor_pelvis=True, compute_mberr=True,
    )
    mx.eval(*fused_f, qo_u, vo_u, tape_u, *bm_u)

    # Exact parity between fused & unfused forward
    assert float(np.max(np.abs(np.asarray(fused_f.q_out) - np.asarray(qo_u)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_f.v_out) - np.asarray(vo_u)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_f.reward) - np.asarray(bm_u.reward)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_f.proprio) - np.asarray(bm_u.proprio)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_f.mberr) - np.asarray(bm_u.mberr)))) == 0.0

    # Fused backward
    fused_b = task_ops.step_kin_bm_bwd(
        fused_f.q_out, fused_f.v_out, mx.array(ctrl_np), mx.array(act_np), mx.array(pact_np),
        mat.qpos, mat.bpos, mat.bquat, mat.blin, mat.bang,
        substeps=4, anchor_pelvis=True, tape_u8=fused_f.tape_u8,
        g_q_in=mx.array(w_q), g_v_in=mx.array(w_v),
        g_reward=mx.array(w_rew), g_proprio=mx.array(w_prop),
        g_anchor_rel=mx.array(w_anc), g_root_err=mx.array(w_rerr), g_mberr=mx.array(w_mb),
    )
    # Unfused backward
    vjp_u = task_ops.kin_bm_obs_rew_vjp(
        qo_u, vo_u, mx.array(act_np), mx.array(pact_np),
        mat.qpos, mat.bpos, mat.bquat, mat.blin, mat.bang,
        anchor_pelvis=True,
        g_q_in=mx.array(w_q), g_v_in=mx.array(w_v),
        g_reward=mx.array(w_rew), g_proprio=mx.array(w_prop),
        g_anchor_rel=mx.array(w_anc), g_root_err=mx.array(w_rerr), g_mberr=mx.array(w_mb),
    )
    gq_u, gv_u, gu_u = sim.step_adjoint(tape_u, mx.array(ctrl_np), vjp_u.gq_tot, vjp_u.gv_tot, substeps=4)
    mx.eval(*fused_b, gq_u, gv_u, gu_u, vjp_u.gaction, vjp_u.gprev_action)

    # Bit-exact parity between fused & unfused backward
    assert float(np.max(np.abs(np.asarray(fused_b.gq_in) - np.asarray(gq_u)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_b.gv_in) - np.asarray(gv_u)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_b.gctrl) - np.asarray(gu_u)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_b.gaction) - np.asarray(vjp_u.gaction)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fused_b.gprev_action) - np.asarray(vjp_u.gprev_action)))) == 0.0
    assert np.all(np.asarray(fused_b.adj_failed) == 0)

    # End-to-end central FD over (q_in, v_in, ctrl, action, prev_action)
    def eval_e2e(qn, vn, un, an, pan) -> float:
        r = task_ops.step_kin_bm_fwd(
            mx.array(qn), mx.array(vn), mx.array(un), mx.array(an), mx.array(pan),
            mat.qpos, mat.bpos, mat.bquat, mat.blin, mat.bang,
            substeps=4, max_iterations=16, solver_tol=1e-5, warm_start=False,
            record_tape=False, clear_ws=True, anchor_pelvis=True, compute_mberr=True,
        )
        mx.eval(r.q_out, r.v_out, r.reward, r.proprio, r.anchor_rel, r.root_err, r.mberr)
        return float(
            np.sum(np.asarray(r.q_out, dtype=np.float64) * w_q)
            + np.sum(np.asarray(r.v_out, dtype=np.float64) * w_v)
            + np.sum(np.asarray(r.reward, dtype=np.float64) * w_rew)
            + np.sum(np.asarray(r.proprio, dtype=np.float64) * w_prop)
            + np.sum(np.asarray(r.anchor_rel, dtype=np.float64) * w_anc)
            + np.sum(np.asarray(r.root_err, dtype=np.float64) * w_rerr)
            + np.sum(np.asarray(r.mberr, dtype=np.float64) * w_mb)
        )

    rel_e2e = _directional_fd_check(
        eval_e2e,
        [q_in_np, v_in_np, ctrl_np, act_np, pact_np],
        [
            np.asarray(fused_b.gq_in),
            np.asarray(fused_b.gv_in),
            np.asarray(fused_b.gctrl),
            np.asarray(fused_b.gaction),
            np.asarray(fused_b.gprev_action),
        ],
        n_dirs=10,
        eps=1e-3,
        seed=309,
    )
    assert rel_e2e < 3e-3, f"step_kin_bm_bwd E2E FD rel_err={rel_e2e:.6e} (limit 3e-3)"


# ============================================================================
# 4. `bones_step_prep_v5`, `bones_act_to_ctrl`, and `bones_ctrl_vjp` (vs FD)
# ============================================================================


@pytest.mark.parametrize("residual_action", [False, True])
def test_bones_step_prep_act_to_ctrl_and_ctrl_vjp(
    task_ops: G1MetalTaskOps, robot_const: G1RobotConst, residual_action: bool
):
    W = 6
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=401)
    ref_mx = mx.array(rows_f32, dtype=mx.float32)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)
    frames_np = np.array([0, 5, 30, 31, 40, 63], dtype=np.int32)
    frames_mx = mx.array(frames_np, dtype=mx.int32)

    rng = np.random.default_rng(402 + int(residual_action))
    act_raw_np = rng.uniform(-0.8, 0.8, size=(W, G1_NU)).astype(np.float32)
    # Force a couple of joints into ctrl clamping to test clamp VJP mask too!
    act_raw_np[0, 3] = 25.0
    act_raw_np[1, 18] = -25.0
    action_range = 2.0

    prep = task_ops.bones_step_prep_v5(
        mx.array(act_raw_np), frames_mx, ref_last_mx,
        ref_table=ref_mx, residual_action=residual_action, action_range=action_range,
        use_link_origin_vel=True, write_f_next=True,
    )
    a_nm2, ctrl2, fn2 = task_ops.bones_act_to_ctrl(
        mx.array(act_raw_np), frames_mx, ref_last_mx,
        ref_table=ref_mx, residual_action=residual_action, action_range=action_range,
        write_f_next=True, use_bones=True,
    )
    mx.eval(*prep, a_nm2, ctrl2, fn2)

    # Parity between bones_step_prep_v5 and bones_act_to_ctrl
    assert float(np.max(np.abs(np.asarray(prep.a_nm) - np.asarray(a_nm2)))) == 0.0
    assert float(np.max(np.abs(np.asarray(prep.ctrl) - np.asarray(ctrl2)))) == 0.0
    assert np.array_equal(np.asarray(prep.f_next), np.asarray(fn2))

    # Exact formula check
    exp_fn = np.minimum(frames_np + 1, ref_last_np[frames_np])
    assert np.array_equal(np.asarray(prep.f_next), exp_fn)
    exp_anm = act_raw_np * action_range
    base = rows_f32[exp_fn, 7:36] if residual_action else Q0_NP_F32[None, :]
    exp_ctrl = np.clip(base + robot_const.action_scale_np[None, :] * exp_anm, robot_const.ctrl_lo_np[None, :], robot_const.ctrl_hi_np[None, :])
    assert float(np.max(np.abs(np.asarray(prep.a_nm) - exp_anm))) < 1e-6
    assert float(np.max(np.abs(np.asarray(prep.ctrl) - exp_ctrl))) < 1e-5

    # Compare step_qpos_2w & 14-body FK against bones_materialize_ref
    mat_ref = task_ops.bones_materialize_ref(
        ref_last_mx, mx.array(exp_fn, dtype=mx.int32),
        ref_table=ref_mx, prev_frames=frames_mx, use_link_origin_vel=True,
        out_qpos=True, out_bpos=True, out_bquat=True, out_blin=True, out_bang=True,
    )
    mx.eval(*mat_ref)
    assert float(np.max(np.abs(np.asarray(prep.step_qpos_2w) - np.asarray(mat_ref.qpos)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(prep.step_bpos) - np.asarray(mat_ref.bpos)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(prep.step_bquat) - np.asarray(mat_ref.bquat)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(prep.step_blin) - np.asarray(mat_ref.blin)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(prep.step_bang) - np.asarray(mat_ref.bang)))) < 1e-5

    # `bones_ctrl_vjp` takes the scaled action `a_nm = act_raw * action_range` and computes
    # exact `d(ctrl)/d(a_nm)` = `in_range ? g_ctrl * action_scale : 0`.
    g_ctrl_np = rng.normal(size=(W, G1_NU)).astype(np.float32)
    a_nm_np = np.asarray(prep.a_nm)
    g_act_mx = task_ops.bones_ctrl_vjp(
        mx.array(a_nm_np), mx.array(exp_fn, dtype=mx.int32), mx.array(g_ctrl_np),
        ref_table=ref_mx, residual_action=residual_action, action_range=action_range,
    )
    mx.eval(g_act_mx)
    g_act_np = np.asarray(g_act_mx)

    def eval_ctrl_loss(anm_in: np.ndarray) -> float:
        _, c, _ = task_ops.bones_act_to_ctrl(
            mx.array(anm_in), frames_mx, ref_last_mx,
            ref_table=ref_mx, residual_action=residual_action, action_range=1.0,
            use_bones=True,
        )
        mx.eval(c)
        return float(np.sum(np.asarray(c, dtype=np.float64) * g_ctrl_np))

    rel = _directional_fd_check(eval_ctrl_loss, [a_nm_np], [g_act_np], n_dirs=8, eps=1e-3, seed=409)
    assert rel < 1e-3, f"bones_ctrl_vjp FD rel_err={rel:.6e} (residual={residual_action})"
    # Clamped entries must have exact 0 gradient
    assert g_act_np[0, 3] == 0.0 and g_act_np[1, 18] == 0.0


# ============================================================================
# 5. V5 Step-Fuse: `step_check_mux_state_v5`, `step_mux_dr_risk_v5`, `pack_post_obs_mux_v5`
# ============================================================================


def test_step_check_mux_state_and_dr_risk_v5(task_ops: G1MetalTaskOps):
    W = 6
    rng = np.random.default_rng(501)
    q_post = rng.normal(size=(W, G1_NQ)).astype(np.float32)
    q_post[:, 3:7] /= np.linalg.norm(q_post[:, 3:7], axis=-1, keepdims=True)
    v_post = rng.normal(size=(W, G1_NV)).astype(np.float32)
    ws_post = rng.normal(size=(W, G1_NV)).astype(np.float32)
    a_nm = rng.normal(size=(W, G1_NU)).astype(np.float32)
    rew_raw = rng.uniform(0.0, 0.1, size=(W,)).astype(np.float32)

    # World scenarios:
    # 0: alive normal
    # 1: term_f = 1.0 (terminated -> done=1, term=1, trunc=0, bad=0)
    # 2: frame_post == ref_last (clip end -> done=1, term=0, trunc=1, bad=0)
    # 3: ep_k + 1 >= max_ep (timeout -> done=1, term=0, trunc=1, bad=0)
    # 4: NaN in q_post (bad=1 -> term=1, done=1, trunc=0, rew=0.0)
    # 5: NaN in rew_raw only (bad=0 -> alive, rew=0.0)
    q_post[4, 2] = np.nan
    rew_raw[5] = np.nan

    term_f = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    frame_post = np.array([5, 10, 31, 15, 20, 25], dtype=np.int32)
    ref_last = np.full((64,), 31, dtype=np.int32)
    ep_k = np.array([3, 3, 3, 9, 3, 3], dtype=np.int32)
    max_ep = np.full((W,), 10, dtype=np.int32)

    rst_q = rng.normal(size=(W, G1_NQ)).astype(np.float32)
    rst_v = rng.normal(size=(W, G1_NV)).astype(np.float32)
    rst_pa = rng.normal(size=(W, G1_NU)).astype(np.float32)
    rst_frame = np.array([100, 101, 102, 103, 104, 105], dtype=np.int32)
    rst_ep = np.zeros((W,), dtype=np.int32)
    rst_fresh = np.ones((W,), dtype=np.uint8)

    res = task_ops.step_check_mux_state_v5(
        mx.array(q_post), mx.array(v_post), mx.array(ws_post), mx.array(a_nm),
        mx.array(rew_raw), mx.array(term_f), mx.array(frame_post), mx.array(ep_k),
        mx.array(max_ep), mx.array(ref_last),
        mx.array(rst_q), mx.array(rst_v), mx.array(rst_pa),
        mx.array(rst_frame), mx.array(rst_ep), mx.array(rst_fresh),
        write_rew_pure=True,
    )
    mx.eval(*res)

    assert list(np.asarray(res.out_term)) == [0, 1, 0, 0, 1, 0]
    assert list(np.asarray(res.out_done)) == [0, 1, 1, 1, 1, 0]
    assert list(np.asarray(res.out_trunc)) == [0, 0, 1, 1, 0, 0]
    assert list(np.asarray(res.out_bad)) == [0, 0, 0, 0, 1, 0]
    # Rewards: world 4 (bad) and world 5 (NaN rew) zeroed; others preserved
    out_rew = np.asarray(res.out_rew)
    assert out_rew[4] == 0.0 and out_rew[5] == 0.0
    assert float(np.max(np.abs(out_rew[:4] - rew_raw[:4]))) == 0.0
    assert float(np.max(np.abs(np.asarray(res.out_rew_pure) - out_rew))) == 0.0

    # Alive worlds (0, 5) advance; done worlds (1, 2, 3, 4) reset & zero ws
    for w in (0, 5):
        assert float(np.max(np.abs(np.asarray(res.next_q)[w] - q_post[w]))) == 0.0
        assert float(np.max(np.abs(np.asarray(res.next_v)[w] - v_post[w]))) == 0.0
        assert float(np.max(np.abs(np.asarray(res.next_ws)[w] - ws_post[w]))) == 0.0
        assert float(np.max(np.abs(np.asarray(res.next_pa)[w] - a_nm[w]))) == 0.0
        assert int(np.asarray(res.next_frame)[w]) == int(frame_post[w])
        assert int(np.asarray(res.next_ep)[w]) == int(ep_k[w]) + 1
        assert int(np.asarray(res.next_fresh)[w]) == 0
    for w in (1, 2, 3, 4):
        assert float(np.max(np.abs(np.asarray(res.next_q)[w] - rst_q[w]))) == 0.0
        assert float(np.max(np.abs(np.asarray(res.next_v)[w] - rst_v[w]))) == 0.0
        assert np.all(np.asarray(res.next_ws)[w] == 0.0)
        assert float(np.max(np.abs(np.asarray(res.next_pa)[w] - rst_pa[w]))) == 0.0
        assert int(np.asarray(res.next_frame)[w]) == int(rst_frame[w])
        assert int(np.asarray(res.next_ep)[w]) == int(rst_ep[w])
        assert int(np.asarray(res.next_fresh)[w]) == 1

    # --- `step_mux_dr_risk_v5` across risk_ref_mode = 0 (dense qpos), 1 (bones16), 2 (bones32) ---
    done_k = np.asarray(res.out_done)
    fric_k = rng.uniform(0.3, 1.2, size=(W,)).astype(np.float32)
    enc_k = rng.uniform(-0.02, 0.02, size=(W, G1_NU)).astype(np.float32)
    com_k = rng.uniform(-0.03, 0.03, size=(W, 3)).astype(np.float32)
    rst_fric = rng.uniform(0.3, 1.2, size=(W,)).astype(np.float32)
    rst_enc = rng.uniform(-0.02, 0.02, size=(W, G1_NU)).astype(np.float32)
    rst_com = rng.uniform(-0.03, 0.03, size=(W, 3)).astype(np.float32)

    q_clean = np.where(np.isfinite(q_post), q_post, 0.5).astype(np.float32)
    rows_f32, _ = _make_synthetic_bones_ref(64, seed=505)
    # Dense ref_qpos [W, 36] (xyzw)
    ref_q_dense = np.zeros((W, G1_NQ), dtype=np.float32)
    for w in range(W):
        r = rows_f32[frame_post[w]]
        ref_q_dense[w, 0:3] = r[0:3]
        ref_q_dense[w, 3:6] = r[4:7]
        ref_q_dense[w, 6] = r[3]

    z_dead, inv_z = 0.05, 5.0
    g_dead, inv_g = 0.15, 1.0 / 0.65

    for rmode in (0, 1, 2):
        dr_res = task_ops.step_mux_dr_risk_v5(
            mx.array(done_k), mx.array(frame_post),
            mx.array(fric_k), mx.array(enc_k), mx.array(com_k),
            mx.array(rst_fric), mx.array(rst_enc), mx.array(rst_com),
            compute_risk=True,
            risk_ref_mode=rmode,
            risk_z_dead=z_dead, risk_inv_z_span=inv_z,
            risk_g_dead=g_dead, risk_inv_g_span=inv_g,
            q_post=mx.array(q_clean),
            ref_q_post=mx.array(ref_q_dense if rmode == 0 else rows_f32),
            bones_ref16=(mx.array(rows_f32.astype(np.float16)) if rmode == 1 else None),
        )
        mx.eval(*dr_res)

        # Check DR mux
        exp_fric = np.where(done_k != 0, rst_fric, fric_k)
        exp_enc = np.where(done_k[:, None] != 0, rst_enc, enc_k)
        exp_com = np.where(done_k[:, None] != 0, rst_com, com_k)
        assert float(np.max(np.abs(np.asarray(dr_res.next_fric) - exp_fric))) == 0.0
        assert float(np.max(np.abs(np.asarray(dr_res.next_enc) - exp_enc))) == 0.0
        assert float(np.max(np.abs(np.asarray(dr_res.next_com) - exp_com))) == 0.0

        # Check exact risk formula
        src = rows_f32.astype(np.float16).astype(np.float32) if rmode == 1 else rows_f32
        exp_risk = np.zeros((W,), dtype=np.float32)
        for w in range(W):
            qz_s, qx_s, qy_s = q_clean[w, 2], q_clean[w, 3], q_clean[w, 4]
            if rmode == 0:
                qz_r, qx_r, qy_r = ref_q_dense[w, 2], ref_q_dense[w, 3], ref_q_dense[w, 4]
            else:
                r = src[frame_post[w]]
                qz_r, qx_r, qy_r = r[2], r[4], r[5]
            z_diff = abs(qz_s - qz_r)
            g_sim = 2.0 * (qx_s * qx_s + qy_s * qy_s) - 1.0
            g_ref = 2.0 * (qx_r * qx_r + qy_r * qy_r) - 1.0
            uz = max((z_diff - z_dead) * inv_z, 0.0)
            ug = max((abs(g_sim - g_ref) - g_dead) * inv_g, 0.0)
            exp_risk[w] = max(uz, ug)
        assert float(np.max(np.abs(np.asarray(dr_res.out_risk) - exp_risk))) < 1e-5


def test_pack_post_obs_mux_v5(task_ops: G1MetalTaskOps):
    W = 4
    obs_hist = 10
    goal_steps = 8
    anc_a_dim = 6
    aobs_dim = obs_hist * PROPRIO_DIM + anc_a_dim + BM_PI_BODY_DIM + goal_steps * GOAL_FRAME_DIM  # 1704
    cobs_dim = PROPRIO_DIM + 9 + 4 + BM_MBERR_DIM + goal_steps * GOAL_FRAME_DIM + 33  # 922

    rng = np.random.default_rng(601)
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=602)
    done_k = np.array([0, 1, 0, 0], dtype=np.uint8)
    prop_post = rng.uniform(-1.0, 1.0, size=(W, PROPRIO_DIM)).astype(np.float32)
    anc_post = rng.uniform(-1.0, 1.0, size=(W, 9)).astype(np.float32)
    rerr_post = rng.uniform(-1.0, 1.0, size=(W, 4)).astype(np.float32)
    mberr_post = rng.uniform(-1.0, 1.0, size=(W, BM_MBERR_DIM)).astype(np.float32)
    frame_post = np.array([5, 10, 20, 30], dtype=np.int32)
    fric_k = np.array([0.75, 0.30, 1.20, 0.50], dtype=np.float32)
    enc_k = rng.uniform(-0.01, 0.01, size=(W, G1_NU)).astype(np.float32)
    com_k = rng.uniform(-0.02, 0.02, size=(W, 3)).astype(np.float32)

    hist_k = mx.array(rng.uniform(-1.0, 1.0, size=(W, obs_hist * PROPRIO_DIM)).astype(np.float32)).astype(mx.bfloat16)
    rst_hist = mx.array(rng.uniform(-1.0, 1.0, size=(W, obs_hist * PROPRIO_DIM)).astype(np.float32)).astype(mx.bfloat16)
    rst_aobs = mx.array(rng.uniform(-1.0, 1.0, size=(W, aobs_dim)).astype(np.float32)).astype(mx.bfloat16)
    rst_cobs = mx.array(rng.uniform(-1.0, 1.0, size=(W, cobs_dim)).astype(np.float32)).astype(mx.bfloat16)
    goal_offs = mx.array([0, 1, 2, 3, 8, 16, 28, 44], dtype=mx.int32)
    rng_cnt = mx.array([42], dtype=mx.uint32)
    p_nlim = mx.full((PROPRIO_DIM,), 0.05, dtype=mx.float32)
    a_nlim = mx.full((anc_a_dim,), 0.05, dtype=mx.float32)

    # Run twice with obs_noise=True, obs_noise_start_env=2 (world 0 clean, worlds 2 & 3 noisy!)
    res_a = task_ops.pack_post_obs_mux_v5(
        mx.array(done_k), mx.array(prop_post), mx.array(anc_post), mx.array(rerr_post),
        mx.array(frame_post), mx.array(ref_last_np),
        mx.array(fric_k), mx.array(enc_k), mx.array(com_k),
        hist_k, rst_hist, rst_aobs, rst_cobs,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=anc_a_dim, deployable=True, obs_noise=True, step_salt=7, obs_noise_start_env=2,
        goal_mode=2, write_apost=True, write_cpost=True,
        rng_counter=rng_cnt, prop_noise_lim=p_nlim, anc_noise_lim=a_nlim,
        mberr_post=mx.array(mberr_post), goal_src=mx.array(rows_f32), goal_offsets=goal_offs,
    )
    res_b = task_ops.pack_post_obs_mux_v5(
        mx.array(done_k), mx.array(prop_post), mx.array(anc_post), mx.array(rerr_post),
        mx.array(frame_post), mx.array(ref_last_np),
        mx.array(fric_k), mx.array(enc_k), mx.array(com_k),
        hist_k, rst_hist, rst_aobs, rst_cobs,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=anc_a_dim, deployable=True, obs_noise=True, step_salt=7, obs_noise_start_env=2,
        goal_mode=2, write_apost=True, write_cpost=True,
        rng_counter=rng_cnt, prop_noise_lim=p_nlim, anc_noise_lim=a_nlim,
        mberr_post=mx.array(mberr_post), goal_src=mx.array(rows_f32), goal_offsets=goal_offs,
    )
    mx.eval(*res_a, *res_b)

    # Stateless SplitMix32 determinism
    for ta, tb in zip(res_a, res_b):
        assert float(np.max(np.abs(np.asarray(ta.astype(mx.float32)) - np.asarray(tb.astype(mx.float32))))) == 0.0

    hist_in = np.asarray(hist_k.astype(mx.float32))
    nh = np.asarray(res_a.next_hist.astype(mx.float32))
    na = np.asarray(res_a.next_aobs.astype(mx.float32))
    nc = np.asarray(res_a.next_cobs.astype(mx.float32))
    ap = np.asarray(res_a.out_aobs_post.astype(mx.float32))
    cp = np.asarray(res_a.out_cobs_post.astype(mx.float32))

    # World 1 (done=1): next_hist/aobs/cobs match rst_* bit-for-bit, while out_aobs_post/out_cobs_post contain pre-reset post obs!
    assert float(np.max(np.abs(nh[1] - np.asarray(rst_hist.astype(mx.float32))[1]))) == 0.0
    assert float(np.max(np.abs(na[1] - np.asarray(rst_aobs.astype(mx.float32))[1]))) == 0.0
    assert float(np.max(np.abs(nc[1] - np.asarray(rst_cobs.astype(mx.float32))[1]))) == 0.0
    assert float(np.max(np.abs(cp[1, :93] - prop_post[1]))) < 1e-2

    # World 0 (alive, clean: w < obs_noise_start_env=2): history shifted, newest slot matches prop_post, anc_a matches anc_post[3:9]
    assert float(np.max(np.abs(nh[0, :-93] - hist_in[0, 93:]))) == 0.0
    assert float(np.max(np.abs(nh[0, -93:] - prop_post[0]))) < 1e-2
    assert float(np.max(np.abs(na[0, 930:936] - anc_post[0, 3:9]))) < 1e-2
    # Critic layout: [0..93) prop, [93..102) anc, [102..106) rerr, [106..345) mberr, [345..889) goal, [889..922) xi_n
    assert float(np.max(np.abs(nc[0, 93:102] - anc_post[0]))) < 1e-2
    assert float(np.max(np.abs(nc[0, 102:106] - rerr_post[0]))) < 1e-2
    assert float(np.max(np.abs(nc[0, 106:345] - mberr_post[0]))) < 1e-2
    # DR xi_n check: fric_n = (fric - 0.75)/0.45, enc_n = enc*100, com_n = com*20
    xi_off = 106 + BM_MBERR_DIM + goal_steps * GOAL_FRAME_DIM
    assert abs(float(nc[0, xi_off]) - (fric_k[0] - 0.75) / 0.45) < 1e-2
    assert float(np.max(np.abs(nc[0, xi_off + 1 : xi_off + 30] - enc_k[0] * 100.0))) < 2e-2
    assert float(np.max(np.abs(nc[0, xi_off + 30 : xi_off + 33] - com_k[0] * 20.0))) < 2e-2

    # World 2 (alive, noisy: w >= 2): bounded noise added within ±0.05 (plus bf16 rounding), non-zero perturbation
    noise_diff = np.abs(na[2, -93 - (aobs_dim - 930) : 930] - prop_post[2])
    assert float(np.max(noise_diff)) > 1e-3 and float(np.max(noise_diff)) < 0.06
    # World 2 critic proprio stays clean (noise only applied to actor)
    assert float(np.max(np.abs(nc[2, :93] - prop_post[2]))) < 1e-2


# ============================================================================
# 6. `bwd_ctrl_rms_v5` (Exact 3-Pass RMS Clipping Math Check),
#    `bwd_prop_cotangents_v5`, and `exam_step`
# ============================================================================


def test_bwd_ctrl_rms_v5_exact_math(task_ops: G1MetalTaskOps, robot_const: G1RobotConst):
    W = 8
    rng = np.random.default_rng(701)
    rows_f32, _ = _make_synthetic_bones_ref(64, seed=702)
    ref_qpos_table = np.zeros((64, G1_NQ), dtype=np.float32)
    ref_qpos_table[:, 7:] = rows_f32[:, 7:36]

    a_nm = rng.uniform(-0.8, 0.8, size=(W, G1_NU)).astype(np.float32)
    a_nm[0, 5] = 30.0  # clamped joint -> gctrl contribution masked to 0
    frame_post = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    gctrl = rng.normal(size=(W, G1_NU)).astype(np.float32)
    ga_bm = rng.normal(size=(W, G1_NU)).astype(np.float32)
    gpa_next = rng.normal(size=(W, G1_NU)).astype(np.float32)

    # Make world 2 an extreme outlier (norm >> kappa * RMS) so RMS clipping triggers cleanly!
    gctrl[2] *= 25.0
    # Make world 6 have NaN (non-finite fail-closed) and world 7 have adj_failed=1
    ga_bm[6, 0] = np.nan
    adj_failed = np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)

    term_k = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
    done_k = np.array([0, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8)
    trunc_k = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.uint8)
    bad_k = np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint8)
    ok_phys_in = np.array([1, 0, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
    ok_suffix_in = np.array([1, 1, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
    alpha_val = 0.015
    phys_w_prev = 10.0
    action_range = 2.0
    kappa = 1.5
    gamma = 0.99

    res = task_ops.bwd_ctrl_rms_v5(
        mx.array(a_nm), mx.array(frame_post), mx.array(ref_qpos_table),
        mx.array(gctrl), mx.array(ga_bm),
        mx.array(term_k), mx.array(done_k), mx.array(trunc_k), mx.array(bad_k),
        mx.array([alpha_val], dtype=mx.float32),
        residual_action=True,
        is_last_step=False,
        do_sob_out=True,
        do_phys_out=True,
        action_range=action_range,
        kappa=kappa,
        gamma=gamma,
        return_d_logp=True,
        write_clip_stats=True,
        gpa_next=mx.array(gpa_next),
        adj_failed=mx.array(adj_failed),
        ok_phys_in=mx.array(ok_phys_in),
        ok_suffix_in=mx.array(ok_suffix_in),
        phys_w_sum_in=mx.array([phys_w_prev], dtype=mx.float32),
    )
    mx.eval(*res)

    # Exact NumPy reference matching k_bwd_ctrl_combine_rms_accum_v5 + k_bwd_apply_rms_clip_v5
    sc = robot_const.action_scale_np[None, :]
    b = ref_qpos_table[frame_post, 7:36]
    raw = sc * a_nm + b
    in_rng = (raw >= robot_const.ctrl_lo_np[None, :]) & (raw <= robot_const.ctrl_hi_np[None, :])
    g_raw = (np.where(in_rng, gctrl * sc, 0.0) + ga_bm + gpa_next) * action_range

    all_fin = np.all(np.isfinite(g_raw), axis=1)
    af = adj_failed != 0
    bk = (bad_k != 0) | af
    tk = term_k != 0
    dk = done_k != 0
    trk = trunc_k != 0

    fin_all = all_fin & (~af)
    ok_p = (~bk) & (~trk) & (tk | (ok_phys_in != 0))
    ok_s = (ok_suffix_in != 0) & (~dk) & (~bk)
    fin_p = ok_p & all_fin
    fin_s = ok_s & all_fin

    nsq = np.where(fin_all, np.sum(np.where(np.isfinite(g_raw), g_raw * g_raw, 0.0), axis=1), 0.0)
    sumsq_all = float(np.sum(nsq[fin_all]))
    cnt_all = max(float(np.sum(fin_all)), 1.0)
    sumsq_sob = float(np.sum(nsq[fin_s]))
    cnt_sob = float(W)  # note shader: s_acc[warp][3] = (do_sob_out != 0) ? 1.0f : 0.0f
    cnt_fin_p = float(np.sum(fin_p))

    rms_all = math.sqrt(sumsq_all / cnt_all + 1e-12)
    cap_all = rms_all * kappa
    rms_sob = math.sqrt(sumsq_sob / cnt_sob + 1e-12)
    cap_sob = rms_sob * kappa

    nrm = np.sqrt(nsq + 1e-12)
    s_all = np.where(fin_all, np.where(nrm > cap_all, cap_all / nrm, 1.0), 0.0)
    s_sob = np.where(fin_s, np.where(nrm > cap_sob, cap_sob / nrm, 1.0), 0.0)

    exp_ga = np.where(fin_all[:, None], g_raw * s_all[:, None], 0.0)
    exp_ga_phys = np.where(fin_p[:, None], exp_ga, 0.0)
    exp_sob_ga = np.where(fin_s[:, None], g_raw * s_sob[:, None], 0.0)
    exp_d_logp = np.where(fin_p, -alpha_val, 0.0)
    exp_phys_w_sum = phys_w_prev * gamma + cnt_fin_p
    exp_clip_frac = float(np.sum(fin_s & (nrm > cap_sob))) / float(W)

    assert np.array_equal(np.asarray(res.ok_phys), ok_p.astype(np.uint8))
    assert np.array_equal(np.asarray(res.ok_suffix), ok_s.astype(np.uint8))
    assert np.array_equal(np.asarray(res.sob_valid_out), fin_s.astype(np.uint8))
    assert float(np.max(np.abs(np.asarray(res.ga_out) - exp_ga))) < 1e-4
    assert float(np.max(np.abs(np.asarray(res.ga_phys_out) - exp_ga_phys))) < 1e-4
    assert float(np.max(np.abs(np.asarray(res.sob_ga_out) - exp_sob_ga))) < 1e-4
    assert float(np.max(np.abs(np.asarray(res.d_logp_out) - exp_d_logp))) < 1e-6
    assert abs(float(np.asarray(res.phys_w_sum)[0]) - exp_phys_w_sum) < 1e-5
    cs = np.asarray(res.clip_stats)
    assert abs(float(cs[0]) - exp_clip_frac) < 1e-6, f"clip_frac mismatch: {cs[0]} vs {exp_clip_frac}"
    assert abs(float(cs[1]) - rms_sob) < 1e-4, f"clip_rms mismatch: {cs[1]} vs {rms_sob}"
    # Confirm outlier world 2 actually got clipped and NaN/adj_failed worlds 6,7 got zeroed!
    assert exp_clip_frac > 0.0
    assert np.all(np.asarray(res.ga_out)[6] == 0.0) and np.all(np.asarray(res.ga_out)[7] == 0.0)


@pytest.mark.parametrize("obs_hist,deployable", [(10, True), (4, False)])
def test_bwd_prop_cotangents_v5(task_ops: G1MetalTaskOps, obs_hist: int, deployable: bool):
    W = 4
    gamma = 0.95
    h_off = obs_hist * PROPRIO_DIM
    aobs_dim = h_off + (6 if deployable else 13) + 64
    rng = np.random.default_rng(750 + obs_hist)

    done_prev = np.array([0, 1, 0, 0], dtype=np.uint8)
    gq_in = rng.normal(size=(W, G1_NQ)).astype(np.float32)
    gv_in = rng.normal(size=(W, G1_NV)).astype(np.float32)
    gpa_bm = rng.normal(size=(W, G1_NU)).astype(np.float32)
    d_aobs_k = rng.normal(size=(W, aobs_dim)).astype(np.float32)
    d_hist_in = rng.normal(size=(W, h_off)).astype(np.float32)

    res = task_ops.bwd_prop_cotangents_v5(
        mx.array(done_prev), mx.array(gq_in), mx.array(gv_in), mx.array(gpa_bm), mx.array(d_aobs_k),
        obs_hist=obs_hist, deployable=deployable, use_mberr=True, gamma=gamma,
        d_hist_in=mx.array(d_hist_in),
    )
    mx.eval(*res)

    # World 1 (done_prev=1) must be exact 0.0 everywhere
    for arr in (res.gq, res.gv, res.gpa_next, res.d_hist, res.g_prop, res.g_anc, res.g_rerr, res.g_mberr):
        assert np.all(np.asarray(arr)[1] == 0.0)

    # Alive worlds (0, 2, 3)
    alive = [0, 2, 3]
    assert float(np.max(np.abs(np.asarray(res.gq)[alive] - gq_in[alive] * gamma))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res.gv)[alive] - gv_in[alive] * gamma))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res.gpa_next)[alive] - gpa_bm[alive] * gamma))) < 1e-5
    assert np.all(np.asarray(res.g_mberr) == 0.0)

    # Exact history shift check:
    # g_prop = (d_hist_in[:, (H-1)*93:] + d_aobs_k[:, (H-1)*93:H*93]) * gamma
    # d_hist_out[:, 93:] = (d_hist_in[:, :-93] + d_aobs_k[:, :(H-1)*93]) * gamma
    # d_hist_out[:, :93] = 0
    exp_gprop = (d_hist_in[alive, -93:] + d_aobs_k[alive, h_off - 93 : h_off]) * gamma
    exp_dh_hi = (d_hist_in[alive, :-93] + d_aobs_k[alive, : h_off - 93]) * gamma
    assert float(np.max(np.abs(np.asarray(res.g_prop)[alive] - exp_gprop))) < 1e-5
    assert float(np.max(np.abs(np.asarray(res.d_hist)[alive, 93:] - exp_dh_hi))) < 1e-5
    assert np.all(np.asarray(res.d_hist)[alive, :93] == 0.0)

    if deployable:
        assert np.all(np.asarray(res.g_anc)[alive, :3] == 0.0)
        assert float(np.max(np.abs(np.asarray(res.g_anc)[alive, 3:9] - d_aobs_k[alive, h_off : h_off + 6] * gamma))) < 1e-5
        assert np.all(np.asarray(res.g_rerr)[alive] == 0.0)
    else:
        assert float(np.max(np.abs(np.asarray(res.g_anc)[alive] - d_aobs_k[alive, h_off : h_off + 9] * gamma))) < 1e-5
        assert float(np.max(np.abs(np.asarray(res.g_rerr)[alive] - d_aobs_k[alive, h_off + 9 : h_off + 13] * gamma))) < 1e-5


@pytest.mark.parametrize("use_bf16", [True, False])
def test_exam_step_bookkeeping(sim: G1MetalSim, task_ops: G1MetalTaskOps, use_bf16: bool):
    W = 5
    obs_hist = 4
    goal_dim = 68
    aobs_dim = obs_hist * PROPRIO_DIM + 6 + goal_dim
    rng = np.random.default_rng(801 + int(use_bf16))

    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=802)
    frames = mx.array([5, 10, 15, 20, 25], dtype=mx.int32)
    mat = task_ops.bones_materialize_ref(
        mx.array(ref_last_np), frames, ref_table=mx.array(rows_f32),
        out_qpos=True, out_qvel=True, out_bpos=True, out_bquat=False, out_blin=False, out_bang=False,
    )
    mx.eval(*mat)
    ref_qpos = np.asarray(mat.qpos)
    ref_bpos = np.asarray(mat.bpos)

    q_n = ref_qpos.copy()
    v_n = np.asarray(mat.qvel).copy()
    # World 0: clean small error (stays alive)
    q_n[0, 2] += 0.05
    # World 1: height failure dz=0.30 > 0.25 -> risk=1.20, done=1, sff=f_next
    q_n[1, 2] -= 0.30
    # World 2: NaN state -> risk=10.0, done=1, q_cur sanitized to ref_qpos, v_cur=0
    q_n[2, 2] = np.nan
    # World 3: clip end (f_next >= end_cur) -> done=1, not failed (sff stays -1)
    # World 4: already done=1 -> stats untouched!

    kin = sim.kin_fwd(mx.array(np.where(np.isfinite(q_n), q_n, ref_qpos)), mx.array(v_n))
    mx.eval(kin.xpos)
    xpos_32 = np.asarray(kin.xpos)

    a_nm = rng.uniform(-0.5, 0.5, size=(W, G1_NU)).astype(np.float32)
    ws_n = rng.uniform(-0.5, 0.5, size=(W, G1_NV)).astype(np.float32)
    prop_n = rng.uniform(-1.0, 1.0, size=(W, PROPRIO_DIM)).astype(np.float32)
    anc_n = rng.uniform(-1.0, 1.0, size=(W, 9)).astype(np.float32)
    goal_n = rng.uniform(-1.0, 1.0, size=(W, goal_dim)).astype(np.float32)
    f_next = np.array([6, 11, 16, 21, 26], dtype=np.int32)
    end_cur = np.array([31, 31, 31, 21, 31], dtype=np.int32)
    bin_idx = np.array([0, 1, 1, 2, 0], dtype=np.int32)  # worlds 1 & 2 share bin 1 -> atomicMax picks 10.0!
    aobs_in_f32 = rng.uniform(-1.0, 1.0, size=(W, aobs_dim)).astype(np.float32)
    aobs_in_mx = mx.array(aobs_in_f32).astype(mx.bfloat16 if use_bf16 else mx.float32)
    speak_in = np.array([0.05, 0.10, 0.0, 0.0, 0.42], dtype=np.float32)
    sdanger_in = np.zeros((W,), dtype=np.float32)
    sbody_in = np.zeros((W,), dtype=np.float32)
    spf_in = np.full((W,), -1, dtype=np.int32)
    sff_in = np.full((W,), -1, dtype=np.int32)
    done_in = np.array([0, 0, 0, 0, 1], dtype=np.uint8)
    bin_peak_in = np.zeros((4,), dtype=np.int32)

    res = task_ops.exam_step(
        mx.array(q_n), mx.array(v_n), mx.array(a_nm), mx.array(xpos_32),
        mx.array(prop_n), mx.array(anc_n), mx.array(ref_qpos), mx.array(ref_bpos),
        mx.array(f_next), mx.array(end_cur), mx.array(bin_idx),
        aobs_in_mx, mx.array(speak_in), mx.array(done_in),
        obs_hist=obs_hist, eval_body=True, return_body_err=True,
        ws_n=mx.array(ws_n), goal_n=mx.array(goal_n),
        sdanger_in=mx.array(sdanger_in), sbody_in=mx.array(sbody_in),
        spf_in=mx.array(spf_in), sff_in=mx.array(sff_in),
        bin_peak_in=mx.array(bin_peak_in),
    )
    mx.eval(*res)

    assert list(np.asarray(res.done)) == [0, 1, 1, 1, 1]
    assert list(np.asarray(res.sff)) == [-1, 11, 16, -1, -1]
    assert np.array_equal(np.asarray(res.f_cur), f_next)

    # World 0: dz=0.05 -> risk = 0.05 * 4 = 0.20 > speak_in=0.05
    speak_out = np.asarray(res.speak)
    assert abs(float(speak_out[0]) - 0.20) < 1e-4
    assert abs(float(speak_out[1]) - 1.20) < 1e-4
    assert abs(float(speak_out[2]) - 10.0) < 1e-4
    assert abs(float(speak_out[4]) - 0.42) < 1e-6  # already done -> untouched

    # World 2 NaN sanitized to ref_qpos, v_cur=0, ws_cur=0
    assert float(np.max(np.abs(np.asarray(res.q_cur)[2] - ref_qpos[2]))) == 0.0
    assert np.all(np.asarray(res.v_cur)[2] == 0.0)
    assert np.all(np.asarray(res.ws_cur)[2] == 0.0)

    # bin_peak stores IEEE-754 float bits via atomicMax: bin 0 = 0.20, bin 1 = max(1.20, 10.0) = 10.0
    bp_f32 = np.frombuffer(np.asarray(res.bin_peak, dtype=np.int32).tobytes(), dtype=np.float32)
    assert abs(float(bp_f32[0]) - 0.20) < 1e-4
    assert abs(float(bp_f32[1]) - 10.0) < 1e-4

    # History shift + prop_n + anc_n[3:9] + goal_n check
    tol = 2e-2 if use_bf16 else 1e-5
    ao_out = np.asarray(res.aobs_out.astype(mx.float32))
    ao_prev = np.asarray(aobs_in_mx.astype(mx.float32))
    h_off = obs_hist * PROPRIO_DIM
    assert float(np.max(np.abs(ao_out[:, : h_off - 93] - ao_prev[:, 93:h_off]))) == 0.0
    assert float(np.max(np.abs(ao_out[:, h_off - 93 : h_off] - prop_n))) < tol
    assert float(np.max(np.abs(ao_out[:, h_off : h_off + 6] - anc_n[:, 3:9]))) < tol
    assert float(np.max(np.abs(ao_out[:, h_off + 6 : h_off + 6 + goal_dim] - goal_n))) < tol
    # Anchored 14-body RMS error is ~0 for world 3 (unperturbed q_n == ref_qpos) and ~0.05 for world 0 (dz=0.05)
    berr = np.asarray(res.out_body_err)
    assert float(berr[3]) < 1e-5
    assert abs(float(berr[0]) - 0.05) < 1e-4


def test_bm_obs_rew_vjp_and_indexed_kin_bm_and_extra_variants(
    sim: G1MetalSim, task_ops: G1MetalTaskOps, robot_const: G1RobotConst
):
    """Cover standalone `bm_obs_rew_vjp` (vs central FD), indexed `kin_bm_obs_rew_fwd/vjp`,
    non-bones `bones_act_to_ctrl(use_bones=False)`, and `pack_post_obs_mux_v5` goal_mode=0/1.
    """
    W = 4
    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=901)
    ref_mx = mx.array(rows_f32, dtype=mx.float32)
    ref_last_mx = mx.array(ref_last_np, dtype=mx.int32)

    # Materialize a 16-row reference table and index into it
    all_idx = mx.array(np.arange(16, dtype=np.int32))
    mat_tbl = task_ops.bones_materialize_ref(
        ref_last_mx, all_idx, ref_table=ref_mx, use_link_origin_vel=True,
        out_qpos=True, out_qvel=True, out_bpos=True, out_bquat=True, out_blin=True, out_bang=True,
    )
    mx.eval(*mat_tbl)

    idx_cur_np = np.array([3, 7, 11, 14], dtype=np.int32)
    idx_prev_np = np.array([2, 6, 10, 13], dtype=np.int32)
    idx_cur_mx = mx.array(idx_cur_np)
    idx_prev_mx = mx.array(idx_prev_np)

    rng = np.random.default_rng(902)
    q_np = np.asarray(mat_tbl.qpos)[idx_cur_np].copy()
    q_np[:, 0:3] += rng.uniform(-0.06, 0.06, size=(W, 3)).astype(np.float32)
    q_np[:, 7:] += rng.uniform(-0.08, 0.08, size=(W, G1_NU)).astype(np.float32)
    v_np = np.asarray(mat_tbl.qvel)[idx_cur_np].copy() + rng.uniform(-0.1, 0.1, size=(W, G1_NV)).astype(np.float32)
    act_np = rng.uniform(-0.3, 0.3, size=(W, G1_NU)).astype(np.float32)
    pact_np = rng.uniform(-0.3, 0.3, size=(W, G1_NU)).astype(np.float32)

    # 1) Standalone `bm_obs_rew_vjp` vs central FD w.r.t. (q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action)
    kin = sim.kin_fwd(mx.array(q_np), mx.array(v_np))
    mx.eval(*kin)
    xp_np, xq_np, cv_np = np.asarray(kin.xpos).copy(), np.asarray(kin.xquat_wxyz).copy(), np.asarray(kin.cvel).copy()
    w_rew = rng.normal(size=(W,)).astype(np.float32)
    w_tp = rng.normal(size=(W,)).astype(np.float32)
    w_prop = rng.normal(size=(W, PROPRIO_DIM)).astype(np.float32)
    w_anc = rng.normal(size=(W, 9)).astype(np.float32)
    w_rerr = rng.normal(size=(W, 4)).astype(np.float32)

    # Trigger soft term penalty on world 1
    q_np[1, 2] += 0.20

    bm_vjp = task_ops.bm_obs_rew_vjp(
        mx.array(q_np), mx.array(v_np), mx.array(xp_np), mx.array(xq_np), mx.array(cv_np),
        mx.array(act_np), mx.array(pact_np),
        mat_tbl.qpos, mat_tbl.bpos, mat_tbl.bquat, mat_tbl.blin, mat_tbl.bang,
        with_term_penalty=True, tp_w=0.6, anchor_pelvis=True,
        ref_idx_cur=idx_cur_mx, ref_idx_prev=idx_prev_mx,
        g_reward=mx.array(w_rew), g_term_pen=mx.array(w_tp),
        g_proprio=mx.array(w_prop), g_anchor_rel=mx.array(w_anc), g_root_err=mx.array(w_rerr),
    )
    mx.eval(*bm_vjp)

    def eval_bm_standalone(qn, vn, xpn, xqn, cvn, an, pan) -> float:
        r = task_ops.bm_obs_rew_fwd(
            mx.array(qn), mx.array(vn), mx.array(xpn), mx.array(xqn), mx.array(cvn),
            mx.array(an), mx.array(pan),
            mat_tbl.qpos, mat_tbl.bpos, mat_tbl.bquat, mat_tbl.blin, mat_tbl.bang,
            with_term_penalty=True, tp_w=0.6, anchor_pelvis=True,
            ref_idx_cur=idx_cur_mx, ref_idx_prev=idx_prev_mx,
        )
        mx.eval(r.reward, r.term_pen, r.proprio, r.anchor_rel, r.root_err)
        return float(
            np.sum(np.asarray(r.reward, dtype=np.float64) * w_rew)
            + np.sum(np.asarray(r.term_pen, dtype=np.float64) * w_tp)
            + np.sum(np.asarray(r.proprio, dtype=np.float64) * w_prop)
            + np.sum(np.asarray(r.anchor_rel, dtype=np.float64) * w_anc)
            + np.sum(np.asarray(r.root_err, dtype=np.float64) * w_rerr)
        )

    rel_bm = _directional_fd_check(
        eval_bm_standalone,
        [q_np, v_np, xp_np, xq_np, cv_np, act_np, pact_np],
        [
            np.asarray(bm_vjp.gq_next), np.asarray(bm_vjp.gv_next),
            np.asarray(bm_vjp.gxpos), np.asarray(bm_vjp.gxquat_wxyz), np.asarray(bm_vjp.gcvel),
            np.asarray(bm_vjp.gaction), np.asarray(bm_vjp.gprev_action),
        ],
        n_dirs=10, eps=1e-3, seed=903,
    )
    assert rel_bm < 2e-3, f"bm_obs_rew_vjp FD rel_err={rel_bm:.6e}"

    # 2) Indexed kin_bm_obs_rew_fwd matches dense gathered kin_bm_obs_rew_fwd bit-for-bit
    fwd_idx = task_ops.kin_bm_obs_rew_fwd(
        mx.array(q_np), mx.array(v_np), mx.array(act_np), mx.array(pact_np),
        mat_tbl.qpos, mat_tbl.bpos, mat_tbl.bquat, mat_tbl.blin, mat_tbl.bang,
        residual_action=True, action_rate_setpoint=True, anchor_pelvis=True,
        ref_idx_cur=idx_cur_mx, ref_idx_prev=idx_prev_mx,
    )
    fwd_den = task_ops.kin_bm_obs_rew_fwd(
        mx.array(q_np), mx.array(v_np), mx.array(act_np), mx.array(pact_np),
        mat_tbl.qpos[idx_cur_mx], mat_tbl.bpos[idx_cur_mx], mat_tbl.bquat[idx_cur_mx],
        mat_tbl.blin[idx_cur_mx], mat_tbl.bang[idx_cur_mx],
        residual_action=True, action_rate_setpoint=True, anchor_pelvis=True,
        ref_qpos_prev_dense=mat_tbl.qpos[idx_prev_mx],
    )
    mx.eval(*fwd_idx, *fwd_den)
    assert float(np.max(np.abs(np.asarray(fwd_idx.reward) - np.asarray(fwd_den.reward)))) == 0.0
    assert float(np.max(np.abs(np.asarray(fwd_idx.proprio) - np.asarray(fwd_den.proprio)))) == 0.0

    # 3) Non-bones `bones_act_to_ctrl(..., use_bones=False)` using pre-decoded `ref_qpos_table [16, 36]`
    ref_last_16 = mx.full((16,), 15, dtype=mx.int32)
    anm_nb, ctrl_nb, fn_nb = task_ops.bones_act_to_ctrl(
        mx.array(act_np), idx_prev_mx, ref_last_16,
        ref_table=mat_tbl.qpos, residual_action=True, action_range=2.0,
        write_f_next=True, use_bones=False,
    )
    anm_b, ctrl_b, fn_b = task_ops.bones_act_to_ctrl(
        mx.array(act_np), idx_prev_mx, ref_last_16,
        ref_table=ref_mx, residual_action=True, action_range=2.0,
        write_f_next=True, use_bones=True,
    )
    mx.eval(anm_nb, ctrl_nb, fn_nb, anm_b, ctrl_b, fn_b)
    assert float(np.max(np.abs(np.asarray(ctrl_nb) - np.asarray(ctrl_b)))) < 1e-6
    assert np.array_equal(np.asarray(fn_nb), np.asarray(fn_b))

    # 4) `pack_post_obs_mux_v5` goal_mode=0 (gfeat) and goal_mode=1 (bones16)
    obs_hist = 10
    goal_steps = 8
    aobs_dim = obs_hist * PROPRIO_DIM + 6 + goal_steps * GOAL_FRAME_DIM
    cobs_dim = PROPRIO_DIM + 9 + 4 + goal_steps * GOAL_FRAME_DIM + 33
    zeros_done = mx.zeros((W,), dtype=mx.uint8)
    prop_p = mx.zeros((W, PROPRIO_DIM), dtype=mx.float32)
    anc_p = mx.zeros((W, 9), dtype=mx.float32)
    rerr_p = mx.zeros((W, 4), dtype=mx.float32)
    fric = mx.full((W,), 0.75, dtype=mx.float32)
    enc = mx.zeros((W, G1_NU), dtype=mx.float32)
    com = mx.zeros((W, 3), dtype=mx.float32)
    hist = mx.zeros((W, obs_hist * PROPRIO_DIM), dtype=mx.bfloat16)
    rst_a = mx.zeros((W, aobs_dim), dtype=mx.bfloat16)
    rst_c = mx.zeros((W, cobs_dim), dtype=mx.bfloat16)
    gfeat_tbl = mx.array(rng.uniform(-1.0, 1.0, size=(64, GOAL_FRAME_DIM)).astype(np.float32))

    res_g0 = task_ops.pack_post_obs_mux_v5(
        zeros_done, prop_p, anc_p, rerr_p, idx_cur_mx, ref_last_mx,
        fric, enc, com, hist, hist, rst_a, rst_c,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=6, deployable=True, goal_mode=0, goal_src=gfeat_tbl,
    )
    res_g1 = task_ops.pack_post_obs_mux_v5(
        zeros_done, prop_p, anc_p, rerr_p, idx_cur_mx, ref_last_mx,
        fric, enc, com, hist, hist, rst_a, rst_c,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=6, deployable=True, goal_mode=1, goal_src=mx.array(rows_f32.astype(np.float16)),
    )
    mx.eval(*res_g0, *res_g1)
    assert np.all(np.isfinite(np.asarray(res_g0.next_aobs.astype(mx.float32))))
    assert np.all(np.isfinite(np.asarray(res_g1.next_aobs.astype(mx.float32))))
    # Verify goal_mode=0 copied exact gfeat_tbl rows into next_aobs tail
    a_gref_off = aobs_dim - goal_steps * GOAL_FRAME_DIM
    na0 = np.asarray(res_g0.next_aobs.astype(mx.float32))
    gf_np = np.asarray(gfeat_tbl)
    for w in range(W):
        f0 = int(idx_cur_np[w])
        assert float(np.max(np.abs(na0[w, a_gref_off : a_gref_off + GOAL_FRAME_DIM] - gf_np[f0]))) < 2e-2


# ============================================================================
# 7. Mega-Fused Single-Encoder Primitives Parity vs Unfused Sequence (< 1e-6)
# ============================================================================


@pytest.mark.parametrize("use_pi_body,write_cpost,obs_noise", [(True, True, True), (False, False, False)])
def test_mega_fused_rollout_and_bwd_parity(
    use_pi_body: bool,
    write_cpost: bool,
    obs_noise: bool,
):
    """Verify `mega_rollout_step_fwd`, `mega_bwd_phys_ctrl`, and `mega_bwd_prop_pi` match the
    exact unfused multi-primitive sequence to `< 1e-6` max abs error across alive & reset worlds."""
    W = 8
    obs_hist = 10
    goal_steps = 8
    anc_a_dim = 6
    pi_dim = BM_PI_BODY_DIM if use_pi_body else 0
    hist_dim = obs_hist * PROPRIO_DIM
    goal_dim = goal_steps * GOAL_FRAME_DIM
    aobs_dim = hist_dim + anc_a_dim + pi_dim + goal_dim
    cobs_dim = PROPRIO_DIM + 9 + 4 + BM_MBERR_DIM + goal_dim + 33
    pi_prop_off = (obs_hist - 1) * PROPRIO_DIM
    pi_body_off = hist_dim + anc_a_dim

    # Two isolated sims with independent tape rings so unfused & mega cannot alias ring memory
    sim_u = G1MetalSim(
        num_worlds=W, substeps=4, dt=0.005, max_iterations=12, solver_tol=1e-4,
        floor_friction=0.3, use_implicit_stiffness=True, warm_start=True, clamp_mode=1,
        fwd_wpb=1, adj_wpb=1, isolated=True,
    )
    sim_m = G1MetalSim(
        num_worlds=W, substeps=4, dt=0.005, max_iterations=12, solver_tol=1e-4,
        floor_friction=0.3, use_implicit_stiffness=True, warm_start=True, clamp_mode=1,
        fwd_wpb=1, adj_wpb=1, isolated=True,
    )
    sim_u.alloc_tape_ring(max_slots=2, substeps=4, num_worlds=W)
    sim_m.alloc_tape_ring(max_slots=2, substeps=4, num_worlds=W)
    ops_u = G1MetalTaskOps(sim=sim_u)
    ops_m = G1MetalTaskOps(sim=sim_m)

    rows_f32, ref_last_np = _make_synthetic_bones_ref(64, seed=1001)
    ref_f16 = mx.array(rows_f32.astype(np.float16), dtype=mx.float16)
    ref_last = mx.array(ref_last_np, dtype=mx.int32)
    goal_offsets = mx.array([0, 1, 2, 3, 8, 16, 28, 44], dtype=mx.int32)

    rng = np.random.default_rng(1002 + int(use_pi_body))
    # Include clip-end (30 -> 31 == ref_last) and timeout worlds so both done=0 and done=1 paths run!
    frame_in_np = np.array([2, 8, 15, 30, 35, 42, 50, 62], dtype=np.int32)
    ep_in_np = np.array([0, 10, 499, 5, 2, 124, 7, 1], dtype=np.int32)
    max_ep_np = np.array([500, 500, 500, 500, 500, 125, 500, 500], dtype=np.int32)
    fresh_in_np = np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint8)

    mat_init = ops_u.bones_materialize_ref(
        ref_last, mx.array(frame_in_np), ref_table=ref_f16,
        out_qpos=True, out_qvel=True, out_bpos=False, out_bquat=False, out_blin=False, out_bang=False,
    )
    mx.eval(*mat_init)
    q_in_np = np.asarray(mat_init.qpos).copy()
    v_in_np = np.asarray(mat_init.qvel).copy()
    # Force world 4 to drop below height threshold so termination path is also exercised
    q_in_np[4, 2] -= 0.45

    q_in = mx.array(q_in_np, dtype=mx.float32)
    v_in = mx.array(v_in_np, dtype=mx.float32)
    ws_in = mx.array(rng.uniform(-0.2, 0.2, size=(W, G1_NV)).astype(np.float32))
    pa_in = mx.array(rng.uniform(-0.3, 0.3, size=(W, G1_NU)).astype(np.float32))
    act_raw = mx.array(rng.uniform(-0.5, 0.5, size=(W, G1_NU)).astype(np.float32))
    frame_in = mx.array(frame_in_np, dtype=mx.int32)
    ep_in = mx.array(ep_in_np, dtype=mx.int32)
    fresh_in = mx.array(fresh_in_np, dtype=mx.uint8)
    fric_in = mx.array(rng.uniform(0.4, 1.1, size=(W,)).astype(np.float32))
    enc_in = mx.array(rng.uniform(-0.02, 0.02, size=(W, G1_NU)).astype(np.float32))
    com_in = mx.array(rng.uniform(-0.03, 0.03, size=(W, 3)).astype(np.float32))
    hist_in = mx.array(rng.uniform(-0.4, 0.4, size=(W, hist_dim)).astype(np.float32)).astype(mx.bfloat16)
    max_ep = mx.array(max_ep_np, dtype=mx.int32)

    rst_q = mx.array(np.asarray(mat_init.qpos).copy(), dtype=mx.float32)
    rst_v = mx.array(np.asarray(mat_init.qvel).copy(), dtype=mx.float32)
    rst_pa = mx.array(rng.uniform(-0.1, 0.1, size=(W, G1_NU)).astype(np.float32))
    rst_frame = mx.array([0, 3, 6, 9, 32, 36, 40, 44], dtype=mx.int32)
    rst_ep = mx.zeros((W,), dtype=mx.int32)
    rst_fresh = mx.ones((W,), dtype=mx.uint8)
    rst_fric = mx.array(rng.uniform(0.5, 1.0, size=(W,)).astype(np.float32))
    rst_enc = mx.array(rng.uniform(-0.01, 0.01, size=(W, G1_NU)).astype(np.float32))
    rst_com = mx.array(rng.uniform(-0.02, 0.02, size=(W, 3)).astype(np.float32))
    rst_hist = mx.array(rng.uniform(-0.3, 0.3, size=(W, hist_dim)).astype(np.float32)).astype(mx.bfloat16)
    rst_aobs = mx.array(rng.uniform(-0.3, 0.3, size=(W, aobs_dim)).astype(np.float32)).astype(mx.bfloat16)
    rst_cobs = mx.array(rng.uniform(-0.3, 0.3, size=(W, cobs_dim)).astype(np.float32)).astype(mx.bfloat16)

    rng_cnt = mx.array([7], dtype=mx.uint32)
    idx_cur = mx.arange(W, dtype=mx.int32)
    idx_prev = mx.arange(W, 2 * W, dtype=mx.int32)
    prop_nlim = sim_u.robot_const.proprio_noise_lim
    anc_nlim = sim_u.robot_const.anchor_noise_lim

    # ---- 1. Forward: Unfused 6-primitive sequence vs Mega 1-encoder primitive ----
    prep_u = ops_u.bones_step_prep_v5(
        act_raw, frame_in, ref_last, ref_table=ref_f16,
        residual_action=True, action_range=2.0, write_f_next=True,
    )
    step_u = ops_u.step_kin_bm_fwd(
        q_in, v_in, prep_u.ctrl, prep_u.a_nm, pa_in,
        prep_u.step_qpos_2w, prep_u.step_bpos, prep_u.step_bquat, prep_u.step_blin, prep_u.step_bang,
        substeps=4, max_iterations=12, use_implicit_stiffness=True, warm_start=True,
        enable_gravity=True, record_tape=True, clear_ws=False, sim_dt=0.005, solver_tol=1e-4,
        floor_friction=0.3, wpb=1, tape_slot=1,
        with_term_penalty=True, residual_action=True, action_rate_setpoint=True,
        tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10, w_action_rate=-0.10,
        anchor_pelvis=True, compute_mberr=True,
        mu_robot=fric_in, com_off=com_in, ws_v_in=ws_in, enc_bias=enc_in,
        ref_idx_cur=idx_cur, ref_idx_prev=idx_prev, is_fresh=fresh_in, return_ws=True,
    )
    mux_st_u = ops_u.step_check_mux_state_v5(
        step_u.q_out, step_u.v_out, step_u.ws_v_out, prep_u.a_nm,
        step_u.reward, step_u.terminated, prep_u.f_next, ep_in, max_ep, ref_last,
        rst_q, rst_v, rst_pa, rst_frame, rst_ep, rst_fresh, write_rew_pure=True,
    )
    mux_dr_u = ops_u.step_mux_dr_risk_v5(
        mux_st_u.out_done, prep_u.f_next, fric_in, enc_in, com_in,
        rst_fric, rst_enc, rst_com, compute_risk=False,
    )
    obs_u = ops_u.pack_post_obs_mux_v5(
        mux_st_u.out_done, step_u.proprio, step_u.anchor_rel, step_u.root_err,
        prep_u.f_next, ref_last, fric_in, enc_in, com_in,
        hist_in, rst_hist, rst_aobs, rst_cobs,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=anc_a_dim, deployable=True, obs_noise=obs_noise, step_salt=7936,
        goal_mode=-1, write_apost=False, write_cpost=write_cpost,
        rng_counter=rng_cnt, prop_noise_lim=prop_nlim, anc_noise_lim=anc_nlim,
        mberr_post=step_u.mberr, goal_src=ref_f16, goal_offsets=goal_offsets,
    )
    next_aobs_u = obs_u.next_aobs
    if use_pi_body:
        next_aobs_u = ops_u.pi_body_fwd(
            next_aobs_u, mux_st_u.next_frame, ref_last,
            prop_off=pi_prop_off, pi_off=pi_body_off,
            ref_mode=1, ref_primary=ref_f16, skip_mask=mux_st_u.out_done,
        )

    mega_f = ops_m.mega_rollout_step_fwd(
        act_raw, q_in, v_in, ws_in, pa_in,
        frame_in, ep_in, fresh_in,
        fric_in, enc_in, com_in, hist_in,
        max_ep, ref_last,
        rst_q, rst_v, rst_pa, rst_frame, rst_ep, rst_fresh,
        rst_fric, rst_enc, rst_com, rst_hist, rst_aobs, rst_cobs,
        substeps=4, max_iterations=12, use_implicit_stiffness=True, warm_start=True,
        enable_gravity=True, record_tape=True, clear_ws=False, sim_dt=0.005, solver_tol=1e-4,
        floor_friction=0.3, wpb=1, tape_slot=1,
        residual_action=True, action_range=2.0,
        with_term_penalty=True, action_rate_setpoint=True,
        tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10, w_action_rate=-0.10,
        anchor_pelvis=True, compute_mberr=True, write_rew_pure=True,
        obs_hist=obs_hist, goal_steps=goal_steps, aobs_dim=aobs_dim, cobs_dim=cobs_dim,
        anc_a_dim=anc_a_dim, deployable=True, obs_noise=obs_noise, step_salt=7936,
        goal_mode=-1, write_cpost=write_cpost, use_pi_body=use_pi_body,
        pi_prop_off=pi_prop_off, pi_body_off=pi_body_off,
        ref_table=ref_f16, goal_offsets=goal_offsets,
        rng_counter=rng_cnt, prop_noise_lim=prop_nlim, anc_noise_lim=anc_nlim,
    )
    mx.eval(*prep_u, *step_u, *mux_st_u, *mux_dr_u, *obs_u, next_aobs_u, *mega_f)

    # Confirm both alive & reset worlds were actually exercised
    done_np = np.asarray(mux_st_u.out_done)
    assert np.any(done_np == 0) and np.any(done_np == 1)

    fwd_pairs = [
        ("a_nm", mega_f.a_nm, prep_u.a_nm),
        ("ctrl", mega_f.ctrl, prep_u.ctrl),
        ("f_next", mega_f.f_next, prep_u.f_next),
        ("step_qpos_2w", mega_f.step_qpos_2w, prep_u.step_qpos_2w),
        ("step_bpos", mega_f.step_bpos, prep_u.step_bpos),
        ("step_bquat", mega_f.step_bquat, prep_u.step_bquat),
        ("step_blin", mega_f.step_blin, prep_u.step_blin),
        ("step_bang", mega_f.step_bang, prep_u.step_bang),
        ("q_post", mega_f.q_post, step_u.q_out),
        ("v_post", mega_f.v_post, step_u.v_out),
        ("out_rew", mega_f.out_rew, mux_st_u.out_rew),
        ("out_rew_pure", mega_f.out_rew_pure, mux_st_u.out_rew_pure),
        ("out_term", mega_f.out_term, mux_st_u.out_term),
        ("out_done", mega_f.out_done, mux_st_u.out_done),
        ("out_trunc", mega_f.out_trunc, mux_st_u.out_trunc),
        ("out_bad", mega_f.out_bad, mux_st_u.out_bad),
        ("next_q", mega_f.next_q, mux_st_u.next_q),
        ("next_v", mega_f.next_v, mux_st_u.next_v),
        ("next_ws", mega_f.next_ws, mux_st_u.next_ws),
        ("next_pa", mega_f.next_pa, mux_st_u.next_pa),
        ("next_frame", mega_f.next_frame, mux_st_u.next_frame),
        ("next_ep", mega_f.next_ep, mux_st_u.next_ep),
        ("next_fresh", mega_f.next_fresh, mux_st_u.next_fresh),
        ("next_fric", mega_f.next_fric, mux_dr_u.next_fric),
        ("next_enc", mega_f.next_enc, mux_dr_u.next_enc),
        ("next_com", mega_f.next_com, mux_dr_u.next_com),
        ("next_hist", mega_f.next_hist, obs_u.next_hist),
        ("next_aobs", mega_f.next_aobs, next_aobs_u),
        ("next_cobs", mega_f.next_cobs, obs_u.next_cobs),
    ]
    if write_cpost:
        fwd_pairs.append(("out_cobs_post", mega_f.out_cobs_post, obs_u.out_cobs_post))

    for name, got, exp in fwd_pairs:
        g_np = np.asarray(got.astype(mx.float32) if got.dtype == mx.bfloat16 else got)
        e_np = np.asarray(exp.astype(mx.float32) if exp.dtype == mx.bfloat16 else exp)
        err = float(np.max(np.abs(g_np.astype(np.float64) - e_np.astype(np.float64))))
        assert err < 1e-6, f"mega_rollout_step_fwd mismatch on {name}: max_abs={err:.3e}"

    # ---- 2. Backward Phys + Ctrl RMS: Unfused 2 primitives vs Mega 1-encoder primitive ----
    gq_in_0 = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32) * 0.1)
    gv_in_0 = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32) * 0.1)
    gr_k = mx.array(rng.uniform(0.5, 1.5, size=(W,)).astype(np.float32))
    g_prop_0 = mx.array(rng.normal(size=(W, PROPRIO_DIM)).astype(np.float32) * 0.1)
    g_anc_0 = mx.array(rng.normal(size=(W, 9)).astype(np.float32) * 0.1)
    g_rerr_0 = mx.array(rng.normal(size=(W, 4)).astype(np.float32) * 0.1)
    g_mberr_0 = mx.array(rng.normal(size=(W, BM_MBERR_DIM)).astype(np.float32) * 0.1) if write_cpost else None
    gpa_next_0 = mx.array(rng.normal(size=(W, G1_NU)).astype(np.float32) * 0.1)
    ok_phys_0 = mx.array(np.array([1, 1, 0, 1, 1, 0, 1, 1], dtype=np.uint8))
    phys_w_0 = mx.array([12.5], dtype=mx.float32)
    alpha_1d = mx.array([0.005], dtype=mx.float32)
    is_last = write_cpost

    bwd_u = ops_u.step_kin_bm_bwd(
        step_u.q_out, step_u.v_out, prep_u.ctrl, prep_u.a_nm, pa_in,
        prep_u.step_qpos_2w, prep_u.step_bpos, prep_u.step_bquat, prep_u.step_blin, prep_u.step_bang,
        substeps=4, clamp_mode=1, use_implicit_stiffness=True, sim_dt=0.005,
        floor_friction=0.3, enable_gravity=True, wpb=1, tape_slot=1,
        with_term_penalty=True, residual_action=True, action_rate_setpoint=True,
        tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10, w_action_rate=-0.10, anchor_pelvis=True,
        mu_robot=fric_in, com_off=com_in, dep=step_u.q_out,
        ref_idx_cur=idx_cur, ref_idx_prev=idx_prev, is_fresh=fresh_in,
        g_q_in=gq_in_0, g_v_in=gv_in_0, g_reward=gr_k,
        g_proprio=g_prop_0, g_anchor_rel=g_anc_0, g_root_err=g_rerr_0, g_mberr=g_mberr_0,
        return_adj_failed=True,
    )
    rms_u = ops_u.bwd_ctrl_rms_v5(
        prep_u.a_nm, idx_cur, prep_u.step_qpos_2w,
        bwd_u.gctrl, bwd_u.gaction,
        mux_st_u.out_term, mux_st_u.out_done, mux_st_u.out_trunc, mux_st_u.out_bad,
        alpha_1d,
        residual_action=True, is_last_step=is_last, do_sob_out=False, do_phys_out=True,
        action_range=2.0, kappa=3.0, gamma=0.99,
        return_d_logp=True, write_clip_stats=False,
        gpa_next=gpa_next_0, adj_failed=bwd_u.adj_failed,
        ok_phys_in=ok_phys_0, phys_w_sum_in=phys_w_0,
    )

    mega_b = ops_m.mega_bwd_phys_ctrl(
        mega_f.q_post, mega_f.v_post, mega_f.ctrl, mega_f.a_nm, pa_in,
        mega_f.step_qpos_2w, mega_f.step_bpos, mega_f.step_bquat, mega_f.step_blin, mega_f.step_bang,
        mega_f.out_term, mega_f.out_done, mega_f.out_trunc, mega_f.out_bad, alpha_1d,
        substeps=4, clamp_mode=1, use_implicit_stiffness=True, sim_dt=0.005,
        floor_friction=0.3, enable_gravity=True, wpb=1, tape_slot=1,
        with_term_penalty=True, residual_action=True, action_rate_setpoint=True,
        tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10, w_action_rate=-0.10, anchor_pelvis=True,
        is_last_step=is_last, action_range=2.0, kappa=3.0, gamma=0.99,
        mu_robot=fric_in, com_off=com_in, dep=mega_f.q_post, is_fresh=fresh_in,
        g_q_in=gq_in_0, g_v_in=gv_in_0, g_reward=gr_k,
        g_proprio=g_prop_0, g_anchor_rel=g_anc_0, g_root_err=g_rerr_0, g_mberr=g_mberr_0,
        gpa_next=gpa_next_0, ok_phys_in=ok_phys_0, phys_w_sum_in=phys_w_0,
    )
    mx.eval(*bwd_u, *rms_u, *mega_b)

    for name, got, exp in [
        ("gq_in", mega_b.gq_in, bwd_u.gq_in),
        ("gv_in", mega_b.gv_in, bwd_u.gv_in),
        ("gprev_action", mega_b.gprev_action, bwd_u.gprev_action),
        ("ok_phys", mega_b.ok_phys, rms_u.ok_phys),
        ("phys_w_sum", mega_b.phys_w_sum, rms_u.phys_w_sum),
        ("ga_phys_out", mega_b.ga_phys_out, rms_u.ga_phys_out),
        ("d_logp_out", mega_b.d_logp_out, rms_u.d_logp_out),
    ]:
        err = float(np.max(np.abs(np.asarray(got, dtype=np.float64) - np.asarray(exp, dtype=np.float64))))
        assert err < 1e-6, f"mega_bwd_phys_ctrl mismatch on {name}: max_abs={err:.3e}"

    # ---- 3. Backward Prop Cotangents + PiBody VJP: Unfused 2 primitives vs Mega 1-encoder primitive ----
    d_aobs_k = mx.array(rng.normal(size=(W, aobs_dim)).astype(np.float32) * 0.1)
    d_hist_0 = mx.array(rng.normal(size=(W, hist_dim)).astype(np.float32) * 0.1)
    done_prev = mx.array(np.array([0, 1, 0, 0, 1, 0, 0, 0], dtype=np.uint8))

    prop_u = ops_u.bwd_prop_cotangents_v5(
        done_prev, bwd_u.gq_in, bwd_u.gv_in, bwd_u.gprev_action, d_aobs_k,
        obs_hist=obs_hist, deployable=True, use_mberr=False, gamma=0.99, d_hist_in=d_hist_0,
    )
    g_prop_u = prop_u.g_prop
    if use_pi_body:
        g_prop_u = ops_u.pi_body_bwd(
            next_aobs_u, d_aobs_k,
            prop_off=pi_prop_off, pi_off=pi_body_off, gamma=0.99,
            done_prev=done_prev, g_prop_in=g_prop_u,
        )

    mega_p = ops_m.mega_bwd_prop_pi(
        done_prev, mega_b.gq_in, mega_b.gv_in, mega_b.gprev_action, d_aobs_k,
        obs_hist=obs_hist, deployable=True, gamma=0.99,
        use_pi_body=use_pi_body, pi_prop_off=pi_prop_off, pi_body_off=pi_body_off,
        aobs_k=(mega_f.next_aobs if use_pi_body else None),
        d_hist_in=d_hist_0,
    )
    mx.eval(*prop_u, g_prop_u, *mega_p)

    for name, got, exp in [
        ("gq", mega_p.gq, prop_u.gq),
        ("gv", mega_p.gv, prop_u.gv),
        ("gpa_next", mega_p.gpa_next, prop_u.gpa_next),
        ("d_hist", mega_p.d_hist, prop_u.d_hist),
        ("g_prop", mega_p.g_prop, g_prop_u),
        ("g_anc", mega_p.g_anc, prop_u.g_anc),
        ("g_rerr", mega_p.g_rerr, prop_u.g_rerr),
    ]:
        err = float(np.max(np.abs(np.asarray(got, dtype=np.float64) - np.asarray(exp, dtype=np.float64))))
        assert err < 1e-6, f"mega_bwd_prop_pi mismatch on {name}: max_abs={err:.3e}"


# ============================================================================
# 7. 1-Launch `fill_mid_hist_bones` (Zero CPU Copy, Zero `mx.eval` Barrier!)
# ============================================================================


@pytest.mark.parametrize("use_fp16", [False, True])
def test_fill_mid_hist_bones_synthetic(task_ops: G1MetalTaskOps, use_fp16: bool):
    """Verify `fill_mid_hist_bones` (fp16 & fp32 explicit ref_table) matches `fill_mid_hist_from_ref`."""
    from mimicduo_metal.curriculum.startup_align import fill_mid_hist_from_ref
    from mimicduo_metal.data.constants import HIST

    rows_f32, _ = _make_synthetic_bones_ref(64, seed=701 + int(use_fp16))
    ref_np = rows_f32.astype(np.float16) if use_fp16 else rows_f32
    ref_mx = mx.array(ref_np)
    lib = BonesMotionLibMLX(
        {"ref": ref_np, "names": ["c0", "c1"], "starts": [0, 32], "lengths": [32, 32]},
        build_frame_tables=True,
    )

    N = 12
    rng = np.random.default_rng(705 + int(use_fp16))
    # Mix of clip-0 starts, near-start clamped frames, deep mid-clip, clip-1 clamped & deep
    frames_np = np.array([0, 2, 5, 15, 25, 31, 32, 34, 38, 45, 55, 63], dtype=np.int32)
    c_starts_np = lib.starts_i32_np[lib.clip_id_i32_np[frames_np]].astype(np.int32)
    mid_mask_np = np.array([False, True, True, True, False, True, False, True, True, False, True, True], dtype=bool)
    enc_bias_np = rng.uniform(-0.03, 0.03, size=(N, G1_NU)).astype(np.float32)
    in_prop_bf16 = mx.array(rng.uniform(-1.0, 1.0, size=(N, PROPRIO_DIM)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(in_prop_bf16)

    # NumPy reference
    in_prop_rt = np.asarray(in_prop_bf16.astype(mx.float32))
    hist_ref = np.broadcast_to(in_prop_rt[:, None, :], (N, HIST, PROPRIO_DIM)).copy()
    fill_mid_hist_from_ref(
        frames_np, enc_bias_np, mid_mask_np, lib, hist_ref,
        q0_np=task_ops.robot_const.q0_np, obs_noise=False, inplace=True,
    )
    hist_ref_bf16 = mx.array(hist_ref.reshape(N, HIST * PROPRIO_DIM), dtype=mx.bfloat16)
    mx.eval(hist_ref_bf16)

    out_gpu = task_ops.fill_mid_hist_bones(
        in_prop_bf16,
        mx.array(frames_np, dtype=mx.int32),
        mx.array(c_starts_np, dtype=mx.int32),
        mx.array(mid_mask_np.astype(np.uint8), dtype=mx.uint8),
        enc_bias=mx.array(enc_bias_np, dtype=mx.float32),
        ref_table=ref_mx,
        obs_hist=HIST,
        obs_noise=False,
    )
    mx.eval(out_gpu)

    assert out_gpu.shape == (N, HIST * PROPRIO_DIM)
    assert out_gpu.dtype == mx.bfloat16
    max_diff = float(np.max(np.abs(np.asarray(out_gpu.astype(mx.float32)) - np.asarray(hist_ref_bf16.astype(mx.float32)))))
    assert max_diff < 1e-2, f"fill_mid_hist_bones (fp16={use_fp16}) max_diff={max_diff:.6e}"

    # Verify masked-out rows & latest slot (h == HIST - 1) are BIT-EXACT copies of in_prop_bf16
    u16_gpu = np.asarray(out_gpu.view(mx.uint16)).reshape(N, HIST, PROPRIO_DIM)
    u16_in = np.asarray(in_prop_bf16.view(mx.uint16))
    for e in range(N):
        assert np.array_equal(u16_gpu[e, HIST - 1], u16_in[e])
        if not mid_mask_np[e]:
            for h in range(HIST):
                assert np.array_equal(u16_gpu[e, h], u16_in[e])

    # Verify enc_bias=None works cleanly (zero bias)
    hist_nobias = np.broadcast_to(in_prop_rt[:, None, :], (N, HIST, PROPRIO_DIM)).copy()
    fill_mid_hist_from_ref(
        frames_np, np.zeros_like(enc_bias_np), mid_mask_np, lib, hist_nobias,
        q0_np=task_ops.robot_const.q0_np, obs_noise=False, inplace=True,
    )
    out_nb = task_ops.fill_mid_hist_bones(
        in_prop_bf16,
        mx.array(frames_np, dtype=mx.int32),
        mx.array(c_starts_np, dtype=mx.int32),
        mx.array(mid_mask_np.astype(np.uint8), dtype=mx.uint8),
        enc_bias=None,
        ref_table=ref_mx,
        obs_hist=HIST,
        obs_noise=False,
    )
    mx.eval(out_nb)
    nb_diff = float(np.max(np.abs(np.asarray(out_nb.astype(mx.float32)) - hist_nobias.reshape(N, -1))))
    assert nb_diff < 1e-2


def test_fill_mid_hist_bones_real_6gb_mmap_parity_and_perf():
    """Verify `fill_mid_hist_bones` on real 6.26 GiB `data/bones_mmap_v1` matches NumPy & runs < 0.3 ms (N=2048)."""
    import os
    import time

    from mimicduo_metal.curriculum.startup_align import fill_mid_hist_from_ref
    from mimicduo_metal.data.constants import HIST

    assert (DEFAULT_BONES_MMAP_DIR / "ref.bin").is_file(), "Real BONES mmap ref.bin missing"

    iso_sim = G1MetalSim(num_worlds=2048, isolated=True)
    iso_ops = G1MetalTaskOps(sim=iso_sim)
    lib = BonesMotionLibMLX(DEFAULT_BONES_MMAP_DIR, build_frame_tables=True, curr_cache_seed=None)
    iso_sim.bind_bones_ref_mmap(lib)
    try:
        N = 2048
        rng = np.random.default_rng(2026)
        cids = rng.integers(0, lib.n_clips, size=N)
        c_starts = lib.starts_i32_np[cids].astype(np.int32)
        lens = lib.lengths_i32_np[cids]
        offsets = rng.integers(0, np.maximum(lens - 1, 1), size=N)
        offsets[:100] = 0
        offsets[100:250] = rng.integers(1, np.minimum(9, np.maximum(lens[100:250], 2)))
        frames_np = (c_starts + offsets).astype(np.int32)
        mid_mask_np = (offsets > 0) & (rng.random(N) < 0.7)
        enc_bias_np = rng.uniform(-0.02, 0.02, size=(N, G1_NU)).astype(np.float32)

        in_prop_bf16 = mx.array(rng.uniform(-1.0, 1.0, size=(N, PROPRIO_DIM)).astype(np.float32), dtype=mx.bfloat16)
        frames_mx = mx.array(frames_np, dtype=mx.int32)
        c_starts_mx = mx.array(c_starts, dtype=mx.int32)
        mid_mask_mx = mx.array(mid_mask_np.astype(np.uint8), dtype=mx.uint8)
        enc_bias_mx = mx.array(enc_bias_np, dtype=mx.float32)
        mx.eval(in_prop_bf16, frames_mx, c_starts_mx, mid_mask_mx, enc_bias_mx)

        # 1. Exact BF16 parity vs NumPy `fill_mid_hist_from_ref` (obs_noise=False)
        in_prop_rt = np.asarray(in_prop_bf16.astype(mx.float32))
        hist_ref = np.broadcast_to(in_prop_rt[:, None, :], (N, HIST, PROPRIO_DIM)).copy()
        fill_mid_hist_from_ref(
            frames_np, enc_bias_np, mid_mask_np, lib, hist_ref,
            q0_np=iso_sim.robot_const.q0_np, obs_noise=False, inplace=True,
        )
        hist_ref_bf16 = mx.array(hist_ref.reshape(N, HIST * PROPRIO_DIM), dtype=mx.bfloat16)
        mx.eval(hist_ref_bf16)

        out_gpu = iso_ops.fill_mid_hist_bones(
            in_prop_bf16, frames_mx, c_starts_mx, mid_mask_mx,
            enc_bias=enc_bias_mx, ref_table=None, obs_hist=HIST, obs_noise=False,
        )
        mx.eval(out_gpu)

        diff = np.abs(np.asarray(out_gpu.astype(mx.float32)) - np.asarray(hist_ref_bf16.astype(mx.float32)))
        assert float(diff.max()) < 1e-2, f"Real mmap fill_mid_hist_bones max_diff={float(diff.max()):.6e}"
        exact_frac = float(np.mean(
            np.asarray(out_gpu.view(mx.uint16)) == np.asarray(hist_ref_bf16.view(mx.uint16))
        ))
        assert exact_frac > 0.999, f"Expected >99.9% exact BF16 match, got {exact_frac:.6f}"

        # 2. Verify obs_noise=True with obs_noise_start_env=1024
        rng_cnt = mx.array([17], dtype=mx.uint32)
        p_nlim = iso_sim.robot_const.proprio_noise_lim
        out_noisy = iso_ops.fill_mid_hist_bones(
            in_prop_bf16, frames_mx, c_starts_mx, mid_mask_mx,
            enc_bias=enc_bias_mx, ref_table=None, obs_hist=HIST, obs_noise=True,
            step_salt=7936, obs_noise_start_env=1024,
            rng_counter=rng_cnt, prop_noise_lim=p_nlim,
        )
        mx.eval(out_noisy)
        u16_clean = np.asarray(out_gpu.view(mx.uint16))
        u16_noisy = np.asarray(out_noisy.view(mx.uint16))
        assert np.array_equal(u16_noisy[:1024], u16_clean[:1024])
        d_noisy = np.abs(
            np.asarray(out_noisy[1024:].astype(mx.float32)) - np.asarray(out_gpu[1024:].astype(mx.float32))
        ).reshape(1024, HIST, PROPRIO_DIM)
        assert float(d_noisy[:, -1, :].max()) == 0.0
        assert float(d_noisy[:, :-1, 64:].max()) == 0.0
        assert float(d_noisy[:, :-1, :64].max()) > 0.005

        # 3. Latency check (< 0.3 ms synced on M5 Max when MTL_DEBUG_LAYER is not enabled)
        if os.environ.get("MTL_DEBUG_LAYER", "0") != "1":
            for _ in range(5):
                o = iso_ops.fill_mid_hist_bones(
                    in_prop_bf16, frames_mx, c_starts_mx, mid_mask_mx,
                    enc_bias=enc_bias_mx, obs_hist=HIST, obs_noise=True,
                    step_salt=7936, rng_counter=rng_cnt, prop_noise_lim=p_nlim,
                )
                mx.eval(o)
            ts = []
            for _ in range(25):
                t0 = time.perf_counter()
                o = iso_ops.fill_mid_hist_bones(
                    in_prop_bf16, frames_mx, c_starts_mx, mid_mask_mx,
                    enc_bias=enc_bias_mx, obs_hist=HIST, obs_noise=True,
                    step_salt=7936, rng_counter=rng_cnt, prop_noise_lim=p_nlim,
                )
                mx.eval(o)
                ts.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(ts))
            assert med_ms < 0.35, f"fill_mid_hist_bones N=2048 median={med_ms:.3f} ms (expected < 0.35 ms)"
    finally:
        iso_sim.unbind_bones_ref_mmap()


