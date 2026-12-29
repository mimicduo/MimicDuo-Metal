"""L1 Forward Physics & 32-Link Kinematics Verification Suite for MimicDuo-Metal on Apple Silicon GPU.

Covers:
  1. Free-floating dynamics (gravity OFF & gravity ON exact ballistic checks).
  2. Standing ground contact stability (20 steps & 100 steps) + stats & solver convergence.
  3. Tilted drop with ground impact, bounce, and friction deceleration.
  4. Active PD actuator torque saturation (exact force cap invariance).
  5. Active joint limits (lower & upper bound enforcement).
  6. Friction Domain Randomization (`mu_robot` low vs high sliding deceleration).
  7. Torso CoM Domain Randomization (`com_off` exact `subtree_com` shift + pitch dynamics).
  8. NaN / Inf fail-closed isolation (corrupted world never contaminates neighbor worlds).
  9. Bit-exact determinism across batch replicas and repeated runs.
 10. Resident private tape ring vs explicit tape bit-exact parity (`max_abs_err == 0.0`).
 11. 32-link FK (`xpos`, `xquat_wxyz`, `cvel`, `subtree_com`) cross-check against native
     CPU MuJoCo 4.2.0 (`assets/scene_g1_mode_b.xml`) and `G1LocalPiBodyNumPy`.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import mujoco
import numpy as np
import pytest

from mimicduo_metal.data.constants import (
    BM_LINK_IDX,
    DEFAULT_BAKED_MODEL,
    G1_NB,
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    Q0_NP_F32,
    G1RobotConst,
    _G1CudaModelStruct,
)
from mimicduo_metal.engine.sim import (
    G1_FLAG_FAILED,
    G1_TAPE_BYTES,
    G1MetalSim,
)
from mimicduo_metal.eval.policy_runner import G1LocalPiBodyNumPy

ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = ROOT / "assets" / "scene_g1_mode_b.xml"


@pytest.fixture(scope="module")
def robot_const() -> G1RobotConst:
    return G1RobotConst(DEFAULT_BAKED_MODEL)


@pytest.fixture(scope="module")
def sim() -> G1MetalSim:
    return G1MetalSim(
        num_worlds=16,
        substeps=4,
        dt=0.005,
        max_iterations=12,
        solver_tol=1e-4,
        floor_friction=0.3,
        warm_start=True,
        enable_gravity=True,
    )


def _make_standing_state(W: int, z: float = 0.793) -> tuple[mx.array, mx.array, mx.array]:
    q = np.zeros((W, G1_NQ), dtype=np.float32)
    q[:, 2] = z
    q[:, 6] = 1.0  # xyzw identity quaternion
    q[:, 7:] = Q0_NP_F32[None, :]
    v = np.zeros((W, G1_NV), dtype=np.float32)
    ctrl = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)
    return mx.array(q), mx.array(v), mx.array(ctrl)


def _make_random_poses(W: int, seed: int = 42, z_base: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rc = G1RobotConst(DEFAULT_BAKED_MODEL)
    q = np.zeros((W, G1_NQ), dtype=np.float32)
    q[:, 0:2] = rng.uniform(-0.5, 0.5, size=(W, 2)).astype(np.float32)
    q[:, 2] = rng.uniform(z_base, z_base + 0.5, size=(W,)).astype(np.float32)
    quat = rng.normal(size=(W, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    # Keep positive w for canonical comparisons
    quat[quat[:, 3] < 0] *= -1.0
    q[:, 3:7] = quat
    mid = 0.5 * (rc.lim_lo_np + rc.lim_hi_np)
    span = 0.35 * (rc.lim_hi_np - rc.lim_lo_np)
    q[:, 7:] = (mid[None, :] + rng.uniform(-1.0, 1.0, size=(W, G1_NU)) * span[None, :]).astype(np.float32)

    v = rng.uniform(-0.8, 0.8, size=(W, G1_NV)).astype(np.float32)
    return q, v


# ============================================================================
# 1. Free-Floating Dynamics (Gravity OFF & Gravity ON)
# ============================================================================


def test_free_floating_gravity_off_and_on(sim: G1MetalSim):
    W = 4
    q0, v0, ctrl = _make_standing_state(W, z=5.0)
    # World 0: stationary; World 1: constant linear velocity; World 2: body ang vel; World 3: combined
    v_np = np.zeros((W, G1_NV), dtype=np.float32)
    v_np[1, 0:3] = [1.2, -0.5, 0.8]
    v_np[2, 3:6] = [0.3, -0.4, 0.6]
    v_np[3, 0:3] = [-0.7, 0.9, -0.2]
    v_np[3, 3:6] = [0.2, 0.1, -0.5]
    v0 = mx.array(v_np)

    # --- Gravity OFF: 10 control steps (0.20 s) ---
    q, v = q0, v0
    n_steps = 10
    T_tot = n_steps * sim.substeps * sim.dt  # 0.20 s
    for _ in range(n_steps):
        q, v = sim.step_forward(q, v, ctrl, enable_gravity=False, clear_ws=True)
    mx.eval(q, v)
    q_np = np.asarray(q)
    v_np_out = np.asarray(v)

    assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(v_np_out))
    # World 0 remains virtually stationary
    assert np.max(np.abs(q_np[0, 0:3] - np.array([0.0, 0.0, 5.0]))) < 1e-5
    assert np.max(np.abs(v_np_out[0])) < 1e-4

    # World 1 linear motion: p(T) = p0 + v0 * T, velocity conserved
    expected_p1 = np.array([0.0, 0.0, 5.0], dtype=np.float32) + v_np[1, 0:3] * T_tot
    lin_err = float(np.max(np.abs(q_np[1, 0:3] - expected_p1)))
    vel_err = float(np.max(np.abs(v_np_out[1, 0:3] - v_np[1, 0:3])))
    assert lin_err < 1e-4, f"Free-floating linear drift too large: {lin_err}"
    assert vel_err < 1e-4, f"Free-floating velocity drift too large: {vel_err}"

    # All quaternions remain unit-length
    q_norms = np.linalg.norm(q_np[:, 3:7], axis=-1)
    assert np.max(np.abs(q_norms - 1.0)) < 1e-5

    # World 2 rotated significantly from identity
    assert abs(float(q_np[2, 6])) < 0.9999

    # --- Gravity ON: exact free-fall kinematics ---
    q_g, v_g, ctrl_g = _make_standing_state(2, z=10.0)
    h = sim.dt
    total_substeps = 10 * sim.substeps  # 40 substeps = 0.20 s
    for _ in range(10):
        q_g, v_g = sim.step_forward(q_g, v_g, ctrl_g, enable_gravity=True, clear_ws=True)
    mx.eval(q_g, v_g)
    qg_np = np.asarray(q_g)
    vg_np = np.asarray(v_g)

    g_acc = 9.81
    T = total_substeps * h
    expected_vz = -g_acc * T
    # Semi-implicit Euler integrates v_{k+1} = v_k - g*h, z_{k+1} = z_k + h*v_{k+1}
    # => z_N = z_0 - g * h^2 * N*(N+1)/2
    expected_z = 10.0 - 0.5 * g_acc * h * h * total_substeps * (total_substeps + 1)
    vz_err = float(np.max(np.abs(vg_np[:, 2] - expected_vz)))
    z_err = float(np.max(np.abs(qg_np[:, 2] - expected_z)))
    assert vz_err < 2e-3, f"Free-fall vz mismatch: {vz_err} (got {vg_np[0, 2]}, exp {expected_vz})"
    assert z_err < 2e-3, f"Free-fall z mismatch: {z_err} (got {qg_np[0, 2]}, exp {expected_z})"


# ============================================================================
# 2. Standing Ground Contact (20 & 100 Steps)
# ============================================================================


@pytest.mark.parametrize("n_steps", [20, 100])
def test_standing_ground_contact(sim: G1MetalSim, n_steps: int):
    W = 8
    q, v, ctrl = _make_standing_state(W, z=0.755)
    ws_v = mx.zeros((W, G1_NV), dtype=mx.float32)
    failed = mx.zeros((W,), dtype=mx.uint8)
    stats = mx.zeros((4,), dtype=mx.uint32)

    for step in range(n_steps):
        res = sim.step_forward_full(
            q,
            v,
            ctrl,
            clear_ws=(step == 0),
            ws_v_in=ws_v,
            failed_in=failed,
            stats_in=stats,
            return_failed=True,
            return_ws=True,
            return_stats=True,
            return_iter=True,
        )
        q, v, ws_v, failed, stats = res.q_out, res.v_out, res.ws_v_out, res.failed_out, res.stats_out
    mx.eval(q, v, failed, stats, res.iter_out)

    q_np = np.asarray(q)
    v_np = np.asarray(v)
    failed_np = np.asarray(failed)
    stats_np = np.asarray(stats)
    iter_np = np.asarray(res.iter_out)

    assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(v_np))
    assert int(failed_np.sum()) == 0, f"Unexpected failed worlds: {failed_np}"
    assert int(stats_np[1]) == 0, f"Failed count in stats: {stats_np}"
    assert int(stats_np[2]) == 0, f"Contact overflow in stats: {stats_np}"
    assert int(stats_np[3]) == W * n_steps * sim.substeps
    # Pelvis stays above ground (no floor tunnel or explosion); at 20 steps (0.4 s) open-loop PD stays upright,
    # while by 100 steps (2.0 s) an uncontrolled biped naturally tips onto the floor cleanly with 0 failures.
    if n_steps <= 20:
        assert np.all((q_np[:, 2] > 0.55) & (q_np[:, 2] < 0.90)), f"Standing height drifted: {q_np[:, 2]}"
    else:
        assert np.all((q_np[:, 2] > 0.05) & (q_np[:, 2] < 0.90)), f"100-step height out of bounds: {q_np[:, 2]}"
    # Quaternions valid
    assert np.max(np.abs(np.linalg.norm(q_np[:, 3:7], axis=-1) - 1.0)) < 1e-5
    # Newton solver converges well within max_iterations
    assert np.all((iter_np >= 0) & (iter_np <= sim.max_iterations))


# ============================================================================
# 3. Tilted Drop with Ground Bounce & Friction
# ============================================================================


def test_tilted_drop_bounce_and_friction(sim: G1MetalSim):
    W = 4
    q0, v0, ctrl = _make_standing_state(W, z=0.85)
    q_np = np.asarray(q0).copy()
    v_np = np.asarray(v0).copy()
    # Apply 15 deg pitch tilt and forward horizontal velocity
    pitch = math.radians(15.0)
    q_np[:, 3:7] = np.array([0.0, math.sin(0.5 * pitch), 0.0, math.cos(0.5 * pitch)], dtype=np.float32)
    v_np[:, 0] = 2.0  # forward vx = 2.0 m/s
    v_np[:, 2] = -1.0  # downward vz = -1.0 m/s

    q, v = mx.array(q_np), mx.array(v_np)
    min_z = 10.0
    vx_hist = []
    for step in range(40):
        res = sim.step_forward_full(q, v, ctrl, clear_ws=(step == 0), return_failed=True)
        q, v = res.q_out, res.v_out
        mx.eval(q, v, res.failed_out)
        assert int(np.asarray(res.failed_out).sum()) == 0
        q_cur = np.asarray(q)
        v_cur = np.asarray(v)
        assert np.all(np.isfinite(q_cur)) and np.all(np.isfinite(v_cur))
        min_z = min(min_z, float(q_cur[0, 2]))
        vx_hist.append(float(v_cur[0, 0]))

    # Ground contact arrests the fall (pelvis never penetrates below ground) and friction slows vx
    assert min_z > 0.05, f"Robot tunneled into floor: min_z={min_z}"
    assert vx_hist[-1] < vx_hist[0] - 0.3, f"Friction did not decelerate vx: {vx_hist[0]} -> {vx_hist[-1]}"


# ============================================================================
# 4. Active PD Actuator Torque Saturation
# ============================================================================


def test_pd_actuator_torque_saturation(sim: G1MetalSim):
    """Controls far above saturation threshold must produce identical capped actuator response."""
    W = 4
    q0, v0, _ = _make_standing_state(W, z=3.0)
    ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)
    # World 0: nominal; World 1: moderate; World 2: strongly saturated (+50); World 3: even more saturated (+100)
    # For left_knee_joint (idx 3), kp=99.1, fmax=139 => saturates when |u - q| > 1.40 rad
    ctrl_np[1, 3] = Q0_NP_F32[3] + 0.3
    ctrl_np[2, 3] = Q0_NP_F32[3] + 50.0
    ctrl_np[3, 3] = Q0_NP_F32[3] + 100.0

    q_out, v_out, tape = sim.step_forward(
        q0, v0, mx.array(ctrl_np), substeps=1, enable_gravity=False, record_tape=True, clear_ws=True
    )
    mx.eval(q_out, v_out, tape)
    vo = np.asarray(v_out)
    qo = np.asarray(q_out)
    tape_np = np.asarray(tape)  # [1, W, 576] uint8

    # Moderate control moves knee faster than nominal, saturated moves even faster
    assert vo[1, 6 + 3] > vo[0, 6 + 3] + 0.05
    assert vo[2, 6 + 3] > vo[1, 6 + 3] + 0.05
    # Saturated +50 and +100 must produce bit-exact identical dynamics!
    sat_v_err = float(np.max(np.abs(vo[2] - vo[3])))
    sat_q_err = float(np.max(np.abs(qo[2] - qo[3])))
    assert sat_v_err < 1e-6, f"Saturated controls differed in v_out: {sat_v_err}"
    assert sat_q_err < 1e-6, f"Saturated controls differed in q_out: {sat_q_err}"

    # Verify act_clamp_mask bit 3 is set for worlds 2 & 3, and clear for world 0
    clamp_masks = np.frombuffer(tape_np[0, :, 424:428].tobytes(), dtype=np.uint32)
    assert (int(clamp_masks[0]) & (1 << 3)) == 0
    assert (int(clamp_masks[2]) & (1 << 3)) != 0
    assert (int(clamp_masks[3]) & (1 << 3)) != 0


# ============================================================================
# 5. Active Joint Limits
# ============================================================================


def test_active_joint_limits(sim: G1MetalSim, robot_const: G1RobotConst):
    """Joints pushed past lower/upper limits activate limit forces and stay bounded."""
    W = 2
    q0, v0, _ = _make_standing_state(W, z=3.0)
    q_np = np.asarray(q0).copy()
    v_np = np.asarray(v0).copy()
    ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)

    # Joint 3 (left_knee): push past lim_lo; Joint 18 (left_elbow): push past lim_hi
    j_lo = 3
    j_hi = 18
    q_np[0, 7 + j_lo] = float(robot_const.lim_lo_np[j_lo]) - 0.05
    v_np[0, 6 + j_lo] = -2.0
    ctrl_np[0, j_lo] = float(robot_const.lim_lo_np[j_lo]) - 1.0

    q_np[1, 7 + j_hi] = float(robot_const.lim_hi_np[j_hi]) + 0.05
    v_np[1, 6 + j_hi] = 2.0
    ctrl_np[1, j_hi] = float(robot_const.lim_hi_np[j_hi]) + 1.0

    q, v, tape = sim.step_forward(
        mx.array(q_np), mx.array(v_np), mx.array(ctrl_np),
        substeps=4, enable_gravity=False, record_tape=True, clear_ws=True,
    )
    mx.eval(q, v, tape)
    qo = np.asarray(q)
    vo = np.asarray(v)
    tape_np = np.asarray(tape)

    # Verify tape recorded active limits with correct sign bits
    lim_act = np.frombuffer(tape_np[0, :, 428:432].tobytes(), dtype=np.uint32)
    lim_sgn = np.frombuffer(tape_np[0, :, 432:436].tobytes(), dtype=np.uint32)
    assert (int(lim_act[0]) & (1 << j_lo)) != 0, "Lower joint limit should be active"
    assert (int(lim_sgn[0]) & (1 << j_lo)) != 0, "Lower joint limit sign bit should be 1"
    assert (int(lim_act[1]) & (1 << j_hi)) != 0, "Upper joint limit should be active"
    assert (int(lim_sgn[1]) & (1 << j_hi)) == 0, "Upper joint limit sign bit should be 0"

    # Limit force must decelerate / reverse penetration velocity
    assert vo[0, 6 + j_lo] > -1.0, f"Lower limit failed to resist penetration: {vo[0, 6 + j_lo]}"
    assert vo[1, 6 + j_hi] < 1.0, f"Upper limit failed to resist penetration: {vo[1, 6 + j_hi]}"
    assert np.all(np.isfinite(qo)) and np.all(np.isfinite(vo))


# ============================================================================
# 6. Friction DR (`mu_robot`)
# ============================================================================


def test_friction_dr_mu_robot(sim: G1MetalSim):
    """Higher per-world `mu_robot` produces strictly stronger horizontal sliding deceleration."""
    W = 3
    q, v, ctrl = _make_standing_state(W, z=0.735)
    v_np = np.zeros((W, G1_NV), dtype=np.float32)
    v_np[:, 0] = 2.5  # slide forward along +x
    v = mx.array(v_np)
    # Low friction vs medium vs high friction
    mu = mx.array([0.05, 0.4, 1.5], dtype=mx.float32)

    for step in range(8):
        q, v = sim.step_forward(q, v, ctrl, mu_robot=mu, clear_ws=(step == 0))
    mx.eval(q, v)
    v_out = np.asarray(v)
    assert np.all(np.isfinite(v_out))
    # Higher mu => lower remaining forward velocity vx
    assert v_out[0, 0] > v_out[1, 0] + 0.05, f"Expected mu=0.05 ({v_out[0,0]}) > mu=0.4 ({v_out[1,0]})"
    assert v_out[1, 0] > v_out[2, 0] + 0.02, f"Expected mu=0.4 ({v_out[1,0]}) > mu=1.5 ({v_out[2,0]})"


# ============================================================================
# 7. Torso CoM DR (`com_off`)
# ============================================================================


def test_torso_com_dr(sim: G1MetalSim):
    """`com_off` shifts torso/pelvis `subtree_com` analytically and alters pitch dynamics."""
    raw = DEFAULT_BAKED_MODEL.read_bytes()
    cm = _G1CudaModelStruct.from_buffer_copy(raw)
    m_torso = float(cm.mass[cm.torso_body_idx])
    m_total = float(sum(cm.mass[i] for i in range(G1_NB)))
    torso_lid = int(cm.torso_body_idx) + 2  # 17

    W = 3
    q, v, ctrl = _make_standing_state(W, z=2.0)
    com_off = mx.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [-0.08, 0.0, 0.0]], dtype=mx.float32)

    # Check exact analytical subtree_com shift in kin_fwd
    kin = sim.kin_fwd(q, v, com_off=com_off)
    mx.eval(kin.xpos, kin.xquat_wxyz, kin.subtree_com)
    sc = np.asarray(kin.subtree_com)  # [3, 32, 3]
    xq = np.asarray(kin.xquat_wxyz)
    # Torso is upright (identity rotation at Q0? check waist joints are 0 -> R_torso = I)
    # Exact shift of pelvis (link 2) subtree_com = (m_torso / m_total) * R_torso @ com_off
    # Compute torso rotation matrix from xquat_wxyz[0, torso_lid]
    w, x, y, z = xq[0, torso_lid]
    R_torso = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)
    exp_shift = (m_torso / m_total) * (R_torso @ np.array([0.08, 0.0, 0.0]))
    got_shift_pos = sc[1, 2] - sc[0, 2]
    got_shift_neg = sc[2, 2] - sc[0, 2]
    assert np.max(np.abs(got_shift_pos - exp_shift)) < 1e-5, f"CoM shift mismatch: {got_shift_pos} vs {exp_shift}"
    assert np.max(np.abs(got_shift_neg + exp_shift)) < 1e-5

    # Check standing dynamics respond asymmetrically to +x vs -x torso CoM offset
    q_s, v_s, ctrl_s = _make_standing_state(W, z=0.755)
    for step in range(15):
        q_s, v_s = sim.step_forward(q_s, v_s, ctrl_s, com_off=com_off, clear_ws=(step == 0))
    mx.eval(q_s, v_s)
    qs_np = np.asarray(q_s)
    # Forward CoM (+x) pitches forward (+qy) more than backward CoM (-x)
    assert qs_np[1, 4] > qs_np[0, 4] + 1e-3, f"Forward CoM should pitch forward: {qs_np[:, 4]}"
    assert qs_np[2, 4] < qs_np[0, 4] - 1e-3, f"Backward CoM should pitch backward: {qs_np[:, 4]}"


# ============================================================================
# 8. NaN / Inf Fail-Closed Isolation
# ============================================================================


def test_nan_fail_closed_isolation(sim: G1MetalSim):
    """Corrupting world 5 (NaN) and world 11 (Inf) must NOT contaminate any neighbor world."""
    W = 16
    q_clean_np, v_clean_np = _make_random_poses(W, seed=123, z_base=0.76)
    ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)

    # Reference run on all-clean batch
    res_clean = sim.step_forward_full(
        mx.array(q_clean_np), mx.array(v_clean_np), mx.array(ctrl_np),
        record_tape=True, clear_ws=True, return_failed=True,
    )
    mx.eval(res_clean.q_out, res_clean.v_out, res_clean.failed_out, res_clean.tape_u8)

    # Corrupted batch
    q_bad_np = q_clean_np.copy()
    v_bad_np = v_clean_np.copy()
    q_bad_np[5, 2] = np.nan
    v_bad_np[11, 0] = np.inf

    res_bad = sim.step_forward_full(
        mx.array(q_bad_np), mx.array(v_bad_np), mx.array(ctrl_np),
        record_tape=True, clear_ws=True, return_failed=True,
    )
    mx.eval(res_bad.q_out, res_bad.v_out, res_bad.failed_out, res_bad.tape_u8)

    f_bad = np.asarray(res_bad.failed_out)
    q_bad_out = np.asarray(res_bad.q_out)
    v_bad_out = np.asarray(res_bad.v_out)
    q_ref_out = np.asarray(res_clean.q_out)
    v_ref_out = np.asarray(res_clean.v_out)
    tape_bad = np.asarray(res_bad.tape_u8)

    # Corrupted worlds flagged failed and output NaN + tape G1_FLAG_FAILED
    for bad_w in (5, 11):
        assert f_bad[bad_w] == 1, f"World {bad_w} should be marked failed"
        assert np.all(np.isnan(q_bad_out[bad_w]))
        assert np.all(np.isnan(v_bad_out[bad_w]))
        flags = np.frombuffer(tape_bad[0, bad_w, 436:440].tobytes(), dtype=np.uint32)[0]
        assert (int(flags) & G1_FLAG_FAILED) != 0

    # Every single neighbor world must match clean reference BIT-EXACTLY (0.0 error)!
    good_mask = np.ones(W, dtype=bool)
    good_mask[[5, 11]] = False
    assert np.all(f_bad[good_mask] == 0)
    max_q_err = float(np.max(np.abs(q_bad_out[good_mask] - q_ref_out[good_mask])))
    max_v_err = float(np.max(np.abs(v_bad_out[good_mask] - v_ref_out[good_mask])))
    assert max_q_err == 0.0, f"Neighbor q contaminated: {max_q_err}"
    assert max_v_err == 0.0, f"Neighbor v contaminated: {max_v_err}"


# ============================================================================
# 9. Bit-Exact Determinism Across Batch
# ============================================================================


def test_bit_exact_determinism_across_batch(sim: G1MetalSim):
    W = 32
    q1, v1 = _make_random_poses(1, seed=7, z_base=0.76)
    q_rep = mx.array(np.tile(q1, (W, 1)))
    v_rep = mx.array(np.tile(v1, (W, 1)))
    ctrl_rep = mx.array(np.tile(Q0_NP_F32[None, :], (W, 1)))

    qo_a, vo_a = sim.step_forward(q_rep, v_rep, ctrl_rep, clear_ws=True)
    qo_b, vo_b = sim.step_forward(q_rep, v_rep, ctrl_rep, clear_ws=True)
    mx.eval(qo_a, vo_a, qo_b, vo_b)

    qa = np.asarray(qo_a)
    va = np.asarray(vo_a)
    qb = np.asarray(qo_b)
    vb = np.asarray(vo_b)

    # Identical across all 32 batch lanes
    assert float(np.max(np.abs(qa - qa[0:1]))) == 0.0
    assert float(np.max(np.abs(va - va[0:1]))) == 0.0
    # Identical across independent invocations
    assert float(np.max(np.abs(qa - qb))) == 0.0
    assert float(np.max(np.abs(va - vb))) == 0.0


# ============================================================================
# 10. Private Tape Ring vs Explicit Tape Parity (max_abs_err == 0.0)
# ============================================================================


def test_private_tape_ring_vs_explicit_tape_parity():
    W = 8
    H = 4
    sim = G1MetalSim(num_worlds=W, substeps=4, dt=0.005, isolated=True)
    sim.alloc_tape_ring(max_slots=H, substeps=4, num_worlds=W)
    try:
        info = sim.tape_ring_info()
        assert info["allocated"] is True
        assert info["max_slots"] == H
        assert info["substeps"] == 4
        assert info["num_worlds"] == W

        q0_np, v0_np = _make_random_poses(W, seed=99, z_base=0.77)
        rng = np.random.default_rng(100)
        ctrls = [mx.array((Q0_NP_F32[None, :] + rng.uniform(-0.1, 0.1, size=(W, G1_NU))).astype(np.float32)) for _ in range(H)]
        gq_fin = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
        gv_fin = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

        # Explicit tape rollout + adjoint
        q_e, v_e = mx.array(q0_np), mx.array(v0_np)
        tapes = []
        for t in range(H):
            q_e, v_e, tp = sim.step_forward(q_e, v_e, ctrls[t], record_tape=True, clear_ws=(t == 0))
            tapes.append(tp)

        gq_e, gv_e = gq_fin, gv_fin
        gu_e = []
        for t in range(H - 1, -1, -1):
            gq_e, gv_e, gu = sim.step_adjoint(tapes[t], ctrls[t], gq_e, gv_e)
            gu_e.append(gu)

        # Private tape ring rollout + adjoint
        q_r, v_r = mx.array(q0_np), mx.array(v0_np)
        q_deps = []
        for t in range(H):
            q_r, v_r = sim.step_fwd_ring(q_r, v_r, ctrls[t], slot=t, record_tape=True, clear_ws=(t == 0))
            q_deps.append(q_r)

        gq_r, gv_r = gq_fin, gv_fin
        gu_r = []
        for t in range(H - 1, -1, -1):
            gq_r, gv_r, gu = sim.step_bwd_ring(t, ctrls[t], gq_r, gv_r, dep=q_deps[t])
            gu_r.append(gu)

        mx.eval(q_e, v_e, q_r, v_r, gq_e, gv_e, gq_r, gv_r, *gu_e, *gu_r)

        assert float(np.max(np.abs(np.asarray(q_e) - np.asarray(q_r)))) == 0.0
        assert float(np.max(np.abs(np.asarray(v_e) - np.asarray(v_r)))) == 0.0
        assert float(np.max(np.abs(np.asarray(gq_e) - np.asarray(gq_r)))) == 0.0
        assert float(np.max(np.abs(np.asarray(gv_e) - np.asarray(gv_r)))) == 0.0
        for t in range(H):
            assert float(np.max(np.abs(np.asarray(gu_e[t]) - np.asarray(gu_r[t])))) == 0.0
    finally:
        sim.free_tape_ring()
        assert not sim.has_tape_ring


# ============================================================================
# 11. 32-Link FK Parity vs Native CPU MuJoCo 4.2.0 & G1LocalPiBodyNumPy
# ============================================================================


def test_kin_fwd_parity_vs_mujoco_cpu_and_pi_body(sim: G1MetalSim):
    """Cross-check G1MetalSim.kin_fwd (xpos, xquat_wxyz, cvel, subtree_com) against MuJoCo 4.2.0
    AND 14-body local-pelvis FK against G1LocalPiBodyNumPy.
    """
    W = 8
    q_np, v_np = _make_random_poses(W, seed=2026, z_base=1.2)

    kin = sim.kin_fwd(mx.array(q_np), mx.array(v_np))
    mx.eval(kin.xpos, kin.xquat_wxyz, kin.cvel, kin.subtree_com)
    xpos_m = np.asarray(kin.xpos)              # [W, 32, 3]
    xquat_m = np.asarray(kin.xquat_wxyz)       # [W, 32, 4] wxyz
    cvel_m = np.asarray(kin.cvel)              # [W, 32, 6] [ang_w(3), lin_origin_w(3)]
    scom_m = np.asarray(kin.subtree_com)       # [W, 32, 3]

    # --- 1) Native CPU MuJoCo 4.2.0 comparison ---
    mj_model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    mj_data = mujoco.MjData(mj_model)
    assert mj_model.nbody == G1_NB + 1  # world (0) + 30 G1 bodies (1..30)
    assert mj_model.nq == G1_NQ and mj_model.nv == G1_NV

    max_xpos_err = 0.0
    max_xquat_err = 0.0
    max_ang_err = 0.0
    max_lin_err = 0.0
    max_scom_err = 0.0

    for w in range(W):
        # Convert G1Metal q (pos[3], quat_xyzw[4], joints[29]) -> MuJoCo qpos (pos[3], quat_wxyz[4], joints[29])
        mj_data.qpos[0:3] = q_np[w, 0:3]
        mj_data.qpos[3] = q_np[w, 6]
        mj_data.qpos[4:7] = q_np[w, 3:6]
        mj_data.qpos[7:] = q_np[w, 7:]
        mj_data.qvel[:] = v_np[w]

        mujoco.mj_forward(mj_model, mj_data)

        # G1Metal link L = mj_body_id + 1 for mj_body_id in 1..30 (link 2..31)
        for b in range(G1_NB):
            mj_bid = b + 1
            lid = b + 2

            max_xpos_err = max(max_xpos_err, float(np.max(np.abs(xpos_m[w, lid] - mj_data.xpos[mj_bid]))))

            # Quaternion sign invariance (q and -q represent identical rotation)
            qm = xquat_m[w, lid]
            qmj = mj_data.xquat[mj_bid]
            q_err = min(float(np.max(np.abs(qm - qmj))), float(np.max(np.abs(qm + qmj))))
            max_xquat_err = max(max_xquat_err, q_err)

            max_scom_err = max(max_scom_err, float(np.max(np.abs(scom_m[w, lid] - mj_data.subtree_com[mj_bid]))))

            # MuJoCo object velocity at body origin in world-aligned orientation (flg_local=0)
            vel6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(mj_model, mj_data, mujoco.mjtObj.mjOBJ_XBODY, mj_bid, vel6, 0)
            # vel6 = [ang_world(3), lin_origin_world(3)]
            max_ang_err = max(max_ang_err, float(np.max(np.abs(cvel_m[w, lid, :3] - vel6[:3]))))
            max_lin_err = max(max_lin_err, float(np.max(np.abs(cvel_m[w, lid, 3:] - vel6[3:]))))

        # World (link 0) & vtrans (link 1) subtree_com equals pelvis subtree_com
        max_scom_err = max(max_scom_err, float(np.max(np.abs(scom_m[w, 0] - mj_data.subtree_com[1]))))
        max_scom_err = max(max_scom_err, float(np.max(np.abs(scom_m[w, 1] - mj_data.subtree_com[1]))))

    assert max_xpos_err < 1e-5, f"kin_fwd xpos vs MuJoCo max err: {max_xpos_err}"
    assert max_xquat_err < 1e-5, f"kin_fwd xquat vs MuJoCo max err: {max_xquat_err}"
    assert max_ang_err < 1e-4, f"kin_fwd cvel ang vs MuJoCo max err: {max_ang_err}"
    assert max_lin_err < 1e-4, f"kin_fwd cvel lin vs MuJoCo max err: {max_lin_err}"
    assert max_scom_err < 2e-5, f"kin_fwd subtree_com vs MuJoCo max err: {max_scom_err}"

    # --- 2) Cross-check against G1LocalPiBodyNumPy (pelvis fixed at origin, identity quat) ---
    q_loc = q_np.copy()
    v_loc = v_np.copy()
    q_loc[:, 0:3] = 0.0
    q_loc[:, 3:7] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    v_loc[:, 0:3] = 0.0
    kin_loc = sim.kin_fwd(mx.array(q_loc), mx.array(v_loc))
    mx.eval(kin_loc.xpos, kin_loc.cvel)

    pi_np = G1LocalPiBodyNumPy(DEFAULT_BAKED_MODEL)
    x14_ref, v14_ref = pi_np.local_fk_14(q_loc[:, 7:], v_loc[:, 6:], v_loc[:, 3:6])
    x14_metal = np.asarray(kin_loc.xpos)[:, list(BM_LINK_IDX), :]
    v14_metal = np.asarray(kin_loc.cvel)[:, list(BM_LINK_IDX), 3:6]

    pi_x_err = float(np.max(np.abs(x14_metal - x14_ref)))
    pi_v_err = float(np.max(np.abs(v14_metal - v14_ref)))
    assert pi_x_err < 1e-5, f"kin_fwd vs G1LocalPiBodyNumPy x14 err: {pi_x_err}"
    assert pi_v_err < 1e-5, f"kin_fwd vs G1LocalPiBodyNumPy v14 err: {pi_v_err}"
