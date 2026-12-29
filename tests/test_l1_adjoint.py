"""L1 Analytical Adjoint & Differentiable Kinematics VJP Verification Suite on Apple M5 Max GPU.

Directional & full-coordinate central finite-difference VJP checks:
  1. `kin_vjp` (and `mx.grad(kin_diff)`) w.r.t. `(q, v)` (including `com_off` and `gq_in`/`gv_in`
     accumulation): rel err `< 2e-3`.
  2. `step_adjoint` (and `mx.grad(step_diff)`) across ALL physical regimes:
     a) Free-floating with PD actuators (`clamp_mode=1` unsaturated & saturated, explicit & implicit stiffness),
     b) Active joint limits (lower & upper limits),
     c) Ground contact (standing/sticking & tilted/sliding),
     d) Multi-step BPTT (`H=4` control steps, both explicit tape and resident private tape ring),
     e) `grad_decay`, `impulse_clip`, and `adj_failed` fail-closed zeroing on NaN / `G1_FLAG_NONCONV`.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mimicduo_metal.data.constants import (
    DEFAULT_BAKED_MODEL,
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    Q0_NP_F32,
    G1RobotConst,
)
from mimicduo_metal.engine.sim import (
    G1_FLAG_FAILED,
    G1_FLAG_NONCONV,
    G1MetalSim,
)


@pytest.fixture(scope="module")
def robot_const() -> G1RobotConst:
    return G1RobotConst(DEFAULT_BAKED_MODEL)


@pytest.fixture(scope="module")
def sim() -> G1MetalSim:
    return G1MetalSim(
        num_worlds=4,
        substeps=4,
        dt=0.005,
        max_iterations=16,
        solver_tol=1e-5,
        floor_friction=0.3,
        warm_start=False,  # clean deterministic Newton convergence for FD parity
        enable_gravity=True,
        clamp_mode=1,
    )


def _rel_err(ana: np.ndarray, fd: np.ndarray) -> float:
    num = float(np.linalg.norm(ana.astype(np.float64) - fd.astype(np.float64)))
    den = float(np.linalg.norm(fd.astype(np.float64))) + 1e-8
    return num / den


def _directional_fd_check(
    eval_scalar_fn,
    xs: list[np.ndarray],
    grads_ana: list[np.ndarray],
    *,
    n_dirs: int = 10,
    eps: float = 1e-3,
    seed: int = 0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compare `<g_ana, d>` against `(L(x + eps*d) - L(x - eps*d)) / (2*eps)` over Rademacher +-1 directions.

    Using Rademacher +-1 directions avoids 1/sqrt(N) coordinate attenuation so every entry perturbs by exact +-eps,
    preventing FP32 catastrophic cancellation in `(L+ - L-) / (2*eps)`.
    """
    rng = np.random.default_rng(seed)
    ana_projs = []
    fd_projs = []
    for _ in range(n_dirs):
        dirs = [rng.choice([-1.0, 1.0], size=x.shape).astype(np.float32) for x in xs]
        xp = [x + np.float32(eps) * d for x, d in zip(xs, dirs)]
        xm = [x - np.float32(eps) * d for x, d in zip(xs, dirs)]
        lp = float(eval_scalar_fn(*xp))
        lm = float(eval_scalar_fn(*xm))
        fd_val = (lp - lm) / (2.0 * eps)
        ana_val = sum(float(np.sum(g.astype(np.float64) * d.astype(np.float64))) for g, d in zip(grads_ana, dirs))
        ana_projs.append(ana_val)
        fd_projs.append(fd_val)

    ana_arr = np.array(ana_projs, dtype=np.float64)
    fd_arr = np.array(fd_projs, dtype=np.float64)
    return _rel_err(ana_arr, fd_arr), ana_arr, fd_arr


def _make_pose(W: int, z: float, seed: int, pitch_rad: float = 0.0, vx: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = np.zeros((W, G1_NQ), dtype=np.float32)
    q[:, 0:2] = rng.uniform(-0.2, 0.2, size=(W, 2)).astype(np.float32)
    q[:, 2] = z
    # Base pitch + slight yaw/roll perturbation
    q[:, 3] = rng.uniform(-0.04, 0.04, size=(W,)).astype(np.float32)
    q[:, 4] = math.sin(0.5 * pitch_rad) + rng.uniform(-0.03, 0.03, size=(W,)).astype(np.float32)
    q[:, 5] = rng.uniform(-0.15, 0.15, size=(W,)).astype(np.float32)
    q[:, 6] = math.cos(0.5 * pitch_rad)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=-1, keepdims=True)
    q[:, 7:] = (Q0_NP_F32[None, :] + rng.uniform(-0.12, 0.12, size=(W, G1_NU))).astype(np.float32)

    v = rng.uniform(-0.25, 0.25, size=(W, G1_NV)).astype(np.float32)
    v[:, 0] += vx
    ctrl = (Q0_NP_F32[None, :] + rng.uniform(-0.15, 0.15, size=(W, G1_NU))).astype(np.float32)
    return q, v, ctrl


# ============================================================================
# 1. `kin_vjp` and `mx.grad(kin_diff)` w.r.t. `(q, v)`
# ============================================================================


@pytest.mark.parametrize("with_com_off", [False, True])
def test_kin_vjp_and_kin_diff_vs_fd(sim: G1MetalSim, with_com_off: bool):
    W = 4
    q_np, v_np, _ = _make_pose(W, z=1.5, seed=11 if not with_com_off else 12)
    rng = np.random.default_rng(77)
    com_off = mx.array(rng.uniform(-0.04, 0.04, size=(W, 3)).astype(np.float32)) if with_com_off else None

    w_xp = mx.array(rng.normal(size=(W, G1_NUM_LINKS, 3)).astype(np.float32))
    w_xq = mx.array(rng.normal(size=(W, G1_NUM_LINKS, 4)).astype(np.float32))
    w_cv = mx.array(rng.normal(size=(W, G1_NUM_LINKS, 6)).astype(np.float32))
    w_sc = mx.array(rng.normal(size=(W, G1_NUM_LINKS, 3)).astype(np.float32))

    # 1) Direct kin_vjp
    gq_dir, gv_dir = sim.kin_vjp(mx.array(q_np), mx.array(v_np), w_xp, w_xq, w_cv, w_sc, com_off=com_off)
    mx.eval(gq_dir, gv_dir)

    # 2) mx.grad(kin_diff)
    def loss_fn(q_arr: mx.array, v_arr: mx.array) -> mx.array:
        k = sim.kin_diff(q_arr, v_arr, com_off=com_off)
        return (
            mx.sum(k.xpos * w_xp)
            + mx.sum(k.xquat_wxyz * w_xq)
            + mx.sum(k.cvel * w_cv)
            + mx.sum(k.subtree_com * w_sc)
        )

    gq_mx, gv_mx = mx.grad(loss_fn, argnums=(0, 1))(mx.array(q_np), mx.array(v_np))
    mx.eval(gq_mx, gv_mx)

    assert float(np.max(np.abs(np.asarray(gq_dir) - np.asarray(gq_mx)))) == 0.0
    assert float(np.max(np.abs(np.asarray(gv_dir) - np.asarray(gv_mx)))) == 0.0

    # 3) Accumulation check: gq_in / gv_in
    gq_init = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
    gv_init = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))
    gq_acc, gv_acc = sim.kin_vjp(
        mx.array(q_np), mx.array(v_np), w_xp, w_xq, w_cv, w_sc,
        com_off=com_off, gq_in=gq_init, gv_in=gv_init,
    )
    mx.eval(gq_acc, gv_acc)
    assert float(np.max(np.abs(np.asarray(gq_acc) - (np.asarray(gq_init) + np.asarray(gq_dir))))) < 1e-5
    assert float(np.max(np.abs(np.asarray(gv_acc) - (np.asarray(gv_init) + np.asarray(gv_dir))))) < 1e-5

    # 4) Directional central FD (FP64 scalar reduction avoids FP32 sum rounding noise)
    w_xp_np, w_xq_np, w_cv_np, w_sc_np = np.asarray(w_xp), np.asarray(w_xq), np.asarray(w_cv), np.asarray(w_sc)

    def eval_l(qn, vn):
        k = sim.kin_fwd(mx.array(qn), mx.array(vn), com_off=com_off)
        mx.eval(k.xpos, k.xquat_wxyz, k.cvel, k.subtree_com)
        return float(
            np.sum(np.asarray(k.xpos, dtype=np.float64) * w_xp_np)
            + np.sum(np.asarray(k.xquat_wxyz, dtype=np.float64) * w_xq_np)
            + np.sum(np.asarray(k.cvel, dtype=np.float64) * w_cv_np)
            + np.sum(np.asarray(k.subtree_com, dtype=np.float64) * w_sc_np)
        )

    rel, _, _ = _directional_fd_check(
        eval_l, [q_np, v_np], [np.asarray(gq_mx), np.asarray(gv_mx)],
        n_dirs=10, eps=1e-3, seed=5,
    )
    assert rel < 2e-3, f"kin_vjp directional FD rel err={rel:.6e} (with_com_off={with_com_off})"


# ============================================================================
# 2a. `step_adjoint` & `mx.grad(step_diff)`: Free-Floating PD Actuators
#     (clamp_mode=1 unsaturated & saturated, explicit & implicit stiffness)
# ============================================================================


@pytest.mark.parametrize(
    "saturated,use_implicit",
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_step_adjoint_free_floating_pd(sim: G1MetalSim, saturated: bool, use_implicit: bool):
    W = 3
    q_np, v_np, ctrl_np = _make_pose(W, z=3.5, seed=21)
    if saturated:
        # Push a few joints deep into actuator torque saturation (clamp_mode=1)
        ctrl_np[:, 3] = q_np[:, 7 + 3] + 20.0
        ctrl_np[:, 9] = q_np[:, 7 + 9] - 20.0
        ctrl_np[:, 18] = q_np[:, 7 + 18] + 15.0

    rng = np.random.default_rng(31)
    wq = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
    wv = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

    local_sim = G1MetalSim(
        num_worlds=W,
        substeps=4,
        dt=0.005,
        max_iterations=16,
        solver_tol=1e-5,
        use_implicit_stiffness=use_implicit,
        warm_start=False,
        enable_gravity=True,
        clamp_mode=1,
    )

    def loss_fn(qa, va, ua):
        qo, vo = local_sim.step_diff(qa, va, ua, clear_ws=True)
        return mx.sum(qo * wq) + mx.sum(vo * wv)

    gq, gv, gu = mx.grad(loss_fn, argnums=(0, 1, 2))(mx.array(q_np), mx.array(v_np), mx.array(ctrl_np))
    mx.eval(gq, gv, gu)
    gq_np, gv_np, gu_np = np.asarray(gq), np.asarray(gv), np.asarray(gu)

    if saturated:
        # Saturated joints have exact zero d(tau)/du under hard torque clamp (clamp_mode=1)
        for j in (3, 9, 18):
            assert np.max(np.abs(gu_np[:, j])) < 1e-6, f"Saturated joint {j} should have ~0 gctrl, got {gu_np[:, j]}"

    wq_np, wv_np = np.asarray(wq), np.asarray(wv)

    def eval_l(qn, vn, un):
        qo, vo = local_sim.step_forward(mx.array(qn), mx.array(vn), mx.array(un), clear_ws=True)
        mx.eval(qo, vo)
        return float(np.sum(np.asarray(qo, dtype=np.float64) * wq_np) + np.sum(np.asarray(vo, dtype=np.float64) * wv_np))

    rel, _, _ = _directional_fd_check(
        eval_l, [q_np, v_np, ctrl_np], [gq_np, gv_np, gu_np],
        n_dirs=10, eps=1e-3, seed=41,
    )
    assert rel < 2e-3, f"Free-floating PD adjoint FD rel err={rel:.6e} (sat={saturated}, imp={use_implicit})"


# ============================================================================
# 2b. `step_adjoint`: Active Joint Limits
# ============================================================================


def test_step_adjoint_active_joint_limits(sim: G1MetalSim, robot_const: G1RobotConst):
    W = 3
    q_np, v_np, ctrl_np = _make_pose(W, z=3.5, seed=51)
    # Place joints decisively past limits so limit forces stay strictly active across ±eps FD perturbation
    j_lo, j_hi = 3, 18
    q_np[:, 7 + j_lo] = float(robot_const.lim_lo_np[j_lo]) - 0.06
    v_np[:, 6 + j_lo] = -0.8
    ctrl_np[:, j_lo] = float(robot_const.lim_lo_np[j_lo]) - 0.4

    q_np[:, 7 + j_hi] = float(robot_const.lim_hi_np[j_hi]) + 0.06
    v_np[:, 6 + j_hi] = 0.8
    ctrl_np[:, j_hi] = float(robot_const.lim_hi_np[j_hi]) + 0.4

    # Confirm limits are active in tape
    _, _, tape = sim.step_forward(mx.array(q_np), mx.array(v_np), mx.array(ctrl_np), substeps=2, record_tape=True, clear_ws=True)
    mx.eval(tape)
    lim_act = np.frombuffer(np.asarray(tape)[0, :, 428:432].tobytes(), dtype=np.uint32)
    assert all((int(m) & (1 << j_lo)) != 0 and (int(m) & (1 << j_hi)) != 0 for m in lim_act)

    rng = np.random.default_rng(52)
    wq = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
    wv = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

    def loss_fn(qa, va, ua):
        qo, vo = sim.step_diff(qa, va, ua, substeps=2, clear_ws=True)
        return mx.sum(qo * wq) + mx.sum(vo * wv)

    gq, gv, gu = mx.grad(loss_fn, argnums=(0, 1, 2))(mx.array(q_np), mx.array(v_np), mx.array(ctrl_np))
    mx.eval(gq, gv, gu)

    wq_np, wv_np = np.asarray(wq), np.asarray(wv)

    def eval_l(qn, vn, un):
        qo, vo = sim.step_forward(mx.array(qn), mx.array(vn), mx.array(un), substeps=2, clear_ws=True)
        mx.eval(qo, vo)
        return float(np.sum(np.asarray(qo, dtype=np.float64) * wq_np) + np.sum(np.asarray(vo, dtype=np.float64) * wv_np))

    rel, _, _ = _directional_fd_check(
        eval_l, [q_np, v_np, ctrl_np], [np.asarray(gq), np.asarray(gv), np.asarray(gu)],
        n_dirs=10, eps=1e-3, seed=53,
    )
    assert rel < 2e-3, f"Active joint limits adjoint FD rel err={rel:.6e}"


# ============================================================================
# 2c. `step_adjoint`: Ground Contact (Standing/Sticking & Tilted/Sliding)
# ============================================================================


@pytest.mark.parametrize("regime", ["standing_sticking", "tilted_sliding"])
def test_step_adjoint_ground_contact(regime: str):
    W = 3
    # Use tight solver tolerance so primal Newton hits exact optimality (required for smooth IFT)
    contact_sim = G1MetalSim(
        num_worlds=W,
        substeps=2,
        dt=0.005,
        max_iterations=24,
        solver_tol=1e-6,
        floor_friction=0.4,
        warm_start=False,
        enable_gravity=True,
        clamp_mode=1,
    )

    if regime == "standing_sticking":
        # Settle slightly into firm standing contact first so contact active set is interior (no switching at ±eps)
        q_np = np.zeros((W, G1_NQ), dtype=np.float32)
        q_np[:, 2] = 0.742
        q_np[:, 6] = 1.0
        q_np[:, 7:] = Q0_NP_F32[None, :]
        v_np = np.zeros((W, G1_NV), dtype=np.float32)
        ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)
        q_s, v_s = mx.array(q_np), mx.array(v_np)
        for s in range(6):
            q_s, v_s = contact_sim.step_forward(q_s, v_s, mx.array(ctrl_np), clear_ws=(s == 0))
        mx.eval(q_s, v_s)
        q_np, v_np = np.asarray(q_s).copy(), np.asarray(v_s).copy()
    else:
        # Tilted sliding: firmly planted feet with strong horizontal velocity
        q_np = np.zeros((W, G1_NQ), dtype=np.float32)
        q_np[:, 2] = 0.730
        pitch = math.radians(6.0)
        q_np[:, 4] = math.sin(0.5 * pitch)
        q_np[:, 6] = math.cos(0.5 * pitch)
        q_np[:, 7:] = Q0_NP_F32[None, :]
        v_np = np.zeros((W, G1_NV), dtype=np.float32)
        v_np[:, 0] = 2.0  # sliding along +x
        v_np[:, 1] = 0.4  # and slight +y
        ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)
        # Advance 1 step to establish active sliding contacts
        q_s, v_s = contact_sim.step_forward(mx.array(q_np), mx.array(v_np), mx.array(ctrl_np), clear_ws=True)
        mx.eval(q_s, v_s)
        q_np, v_np = np.asarray(q_s).copy(), np.asarray(v_s).copy()

    # Verify contacts are genuinely active in tape
    _, _, tape = contact_sim.step_forward(
        mx.array(q_np), mx.array(v_np), mx.array(ctrl_np), record_tape=True, clear_ws=True
    )
    mx.eval(tape)
    nc_flags = np.frombuffer(np.asarray(tape)[0, :, 436:440].tobytes(), dtype=np.uint32)
    n_contacts = nc_flags & 255
    assert np.all(n_contacts > 0), f"Expected active floor contacts in {regime}, got {n_contacts}"

    rng = np.random.default_rng(61 if regime == "standing_sticking" else 62)
    wq = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
    wv = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

    def loss_fn(qa, va, ua):
        qo, vo = contact_sim.step_diff(qa, va, ua, clear_ws=True)
        return mx.sum(qo * wq) + mx.sum(vo * wv)

    gq, gv, gu = mx.grad(loss_fn, argnums=(0, 1, 2))(mx.array(q_np), mx.array(v_np), mx.array(ctrl_np))
    mx.eval(gq, gv, gu)

    wq_np, wv_np = np.asarray(wq), np.asarray(wv)

    def eval_l(qn, vn, un):
        qo, vo = contact_sim.step_forward(mx.array(qn), mx.array(vn), mx.array(un), clear_ws=True)
        mx.eval(qo, vo)
        return float(np.sum(np.asarray(qo, dtype=np.float64) * wq_np) + np.sum(np.asarray(vo, dtype=np.float64) * wv_np))

    rel, _, _ = _directional_fd_check(
        eval_l, [q_np, v_np, ctrl_np], [np.asarray(gq), np.asarray(gv), np.asarray(gu)],
        n_dirs=10, eps=3e-4, seed=63,
    )
    assert rel < 2e-3, f"Ground contact ({regime}) adjoint FD rel err={rel:.6e} (n_contacts={n_contacts})"


# ============================================================================
# 2d. Multi-Step BPTT (`H=4`, Explicit Tape & Resident Private Tape Ring)
# ============================================================================


def test_multistep_bptt_h4_explicit_and_ring_vs_fd():
    W = 3
    H = 4
    bptt_sim = G1MetalSim(
        num_worlds=W,
        substeps=4,
        dt=0.005,
        max_iterations=20,
        solver_tol=1e-6,
        warm_start=False,
        enable_gravity=True,
        clamp_mode=1,
        isolated=True,
    )
    bptt_sim.alloc_tape_ring(max_slots=H, substeps=4, num_worlds=W)
    try:
        q0_np, v0_np, _ = _make_pose(W, z=2.5, seed=81)
        rng = np.random.default_rng(82)
        u_seq_np = [
            (Q0_NP_F32[None, :] + rng.uniform(-0.12, 0.12, size=(W, G1_NU))).astype(np.float32)
            for _ in range(H)
        ]
        wq = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
        wv = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

        def rollout_loss(use_ring: bool):
            def _fn(q_init, v_init, u0, u1, u2, u3):
                q, v = q_init, v_init
                for t, ut in enumerate((u0, u1, u2, u3)):
                    q, v = bptt_sim.step_diff(
                        q, v, ut, clear_ws=(t == 0), slot=(t if use_ring else None)
                    )
                return mx.sum(q * wq) + mx.sum(v * wv)
            return _fn

        args = [mx.array(q0_np), mx.array(v0_np)] + [mx.array(u) for u in u_seq_np]
        grads_exp = mx.grad(rollout_loss(False), argnums=(0, 1, 2, 3, 4, 5))(*args)
        grads_ring = mx.grad(rollout_loss(True), argnums=(0, 1, 2, 3, 4, 5))(*args)
        mx.eval(*grads_exp, *grads_ring)

        # Explicit tape vs private tape ring must be BIT-EXACT (0.0 error)
        for idx, (ge, gr) in enumerate(zip(grads_exp, grads_ring)):
            diff = float(np.max(np.abs(np.asarray(ge) - np.asarray(gr))))
            assert diff == 0.0, f"BPTT arg {idx} explicit vs ring mismatch: {diff}"

        # Central FD over full H=4 rollout (16 substeps)
        wq_np, wv_np = np.asarray(wq), np.asarray(wv)

        def eval_l(qn, vn, u0, u1, u2, u3):
            q, v = mx.array(qn), mx.array(vn)
            for t, un in enumerate((u0, u1, u2, u3)):
                q, v = bptt_sim.step_forward(q, v, mx.array(un), clear_ws=(t == 0))
            mx.eval(q, v)
            return float(np.sum(np.asarray(q, dtype=np.float64) * wq_np) + np.sum(np.asarray(v, dtype=np.float64) * wv_np))

        rel, _, _ = _directional_fd_check(
            eval_l,
            [q0_np, v0_np, *u_seq_np],
            [np.asarray(g) for g in grads_exp],
            n_dirs=10,
            eps=1e-3,
            seed=83,
        )
        assert rel < 2e-3, f"Multi-step BPTT (H=4) FD rel err={rel:.6e}"
    finally:
        bptt_sim.free_tape_ring()


# ============================================================================
# 2e. `grad_decay`, `impulse_clip`, and `adj_failed` Fail-Closed Zeroing
# ============================================================================


def test_grad_decay_impulse_clip_and_adj_failed_zeroing(sim: G1MetalSim):
    W = 4
    q_np = np.zeros((W, G1_NQ), dtype=np.float32)
    q_np[:, 2] = 0.720  # firm ground contact for impulse_clip test
    q_np[:, 6] = 1.0
    q_np[:, 7:] = Q0_NP_F32[None, :]
    v_np = np.zeros((W, G1_NV), dtype=np.float32)
    v_np[:, 2] = -2.0  # downward impact to generate large contact impulses
    ctrl_np = np.tile(Q0_NP_F32[None, :], (W, 1)).astype(np.float32)

    q_out, v_out, tape = sim.step_forward(
        mx.array(q_np), mx.array(v_np), mx.array(ctrl_np), record_tape=True, clear_ws=True
    )
    mx.eval(q_out, v_out, tape)

    rng = np.random.default_rng(91)
    gq_o = mx.array(rng.normal(size=(W, G1_NQ)).astype(np.float32))
    gv_o = mx.array(rng.normal(size=(W, G1_NV)).astype(np.float32))

    # --- 1) grad_decay exact scaling on (gq_in, gv_in), leaving gctrl unscaled ---
    gq1, gv1, gu1, af1 = sim.step_adjoint(
        tape, mx.array(ctrl_np), gq_o, gv_o, grad_decay=1.0, return_adj_failed=True
    )
    gq_d, gv_d, gu_d, af_d = sim.step_adjoint(
        tape, mx.array(ctrl_np), gq_o, gv_o, grad_decay=0.5, return_adj_failed=True
    )
    mx.eval(gq1, gv1, gu1, af1, gq_d, gv_d, gu_d, af_d)

    assert np.all(np.asarray(af1) == 0)
    assert np.all(np.asarray(af_d) == 0)
    assert float(np.max(np.abs(np.asarray(gq_d) - 0.5 * np.asarray(gq1)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(gv_d) - 0.5 * np.asarray(gv1)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(gu_d) - np.asarray(gu1)))) < 1e-6

    # --- 2) impulse_clip changes contact-impulse backward contribution cleanly & remains finite ---
    gq_clip, gv_clip, gu_clip, af_clip = sim.step_adjoint(
        tape, mx.array(ctrl_np), gq_o, gv_o, impulse_clip=0.05, return_adj_failed=True
    )
    mx.eval(gq_clip, gv_clip, gu_clip, af_clip)
    assert np.all(np.asarray(af_clip) == 0)
    assert np.all(np.isfinite(np.asarray(gq_clip)))
    assert np.all(np.isfinite(np.asarray(gv_clip)))
    # With very tight impulse_clip=0.05 on a -2 m/s impact, clipped gradient must differ from unclipped
    diff_clip = float(np.linalg.norm(np.asarray(gq_clip) - np.asarray(gq1)))
    assert diff_clip > 1e-3, f"impulse_clip=0.05 had no effect on contact adjoint: diff={diff_clip}"

    # --- 3) adj_failed fail-closed zeroing on NaN cotangent AND G1_FLAG_NONCONV / G1_FLAG_FAILED ---
    # Inject: world 0 = clean, world 1 = NaN in gq_o, world 2 = G1_FLAG_NONCONV in tape, world 3 = G1_FLAG_FAILED in tape
    gq_bad = np.asarray(gq_o).copy()
    gq_bad[1, 0] = np.nan

    tape_mod = np.asarray(tape).copy()
    # Set G1_FLAG_NONCONV on world 2 substep 0
    f2 = np.frombuffer(tape_mod[0, 2, 436:440].tobytes(), dtype=np.uint32)[0]
    tape_mod[0, 2, 436:440] = np.frombuffer(np.uint32(int(f2) | G1_FLAG_NONCONV).tobytes(), dtype=np.uint8)
    # Set G1_FLAG_FAILED on world 3 substep 0
    f3 = np.frombuffer(tape_mod[0, 3, 436:440].tobytes(), dtype=np.uint32)[0]
    tape_mod[0, 3, 436:440] = np.frombuffer(np.uint32(int(f3) | G1_FLAG_FAILED).tobytes(), dtype=np.uint8)

    # allow_nonconv=False -> worlds 1, 2, 3 all fail closed and output exact 0.0; world 0 matches clean!
    gq_nc0, gv_nc0, gu_nc0, af_nc0 = sim.step_adjoint(
        mx.array(tape_mod), mx.array(ctrl_np), mx.array(gq_bad), gv_o,
        allow_nonconv=False, return_adj_failed=True,
    )
    # allow_nonconv=True -> world 2 passes (matches clean!), worlds 1 & 3 still fail closed!
    gq_nc1, gv_nc1, gu_nc1, af_nc1 = sim.step_adjoint(
        mx.array(tape_mod), mx.array(ctrl_np), mx.array(gq_bad), gv_o,
        allow_nonconv=True, return_adj_failed=True,
    )
    mx.eval(gq_nc0, gv_nc0, gu_nc0, af_nc0, gq_nc1, gv_nc1, gu_nc1, af_nc1)

    af0 = np.asarray(af_nc0)
    af1_allow = np.asarray(af_nc1)
    assert list(af0) == [0, 1, 1, 1], f"Unexpected adj_failed (allow_nonconv=False): {af0}"
    assert list(af1_allow) == [0, 1, 0, 1], f"Unexpected adj_failed (allow_nonconv=True): {af1_allow}"

    for bad_w in (1, 2, 3):
        assert np.all(np.asarray(gq_nc0)[bad_w] == 0.0)
        assert np.all(np.asarray(gv_nc0)[bad_w] == 0.0)
        assert np.all(np.asarray(gu_nc0)[bad_w] == 0.0)

    # World 0 untouched & bit-exact
    assert float(np.max(np.abs(np.asarray(gq_nc0)[0] - np.asarray(gq1)[0]))) == 0.0
    assert float(np.max(np.abs(np.asarray(gv_nc0)[0] - np.asarray(gv1)[0]))) == 0.0
    assert float(np.max(np.abs(np.asarray(gu_nc0)[0] - np.asarray(gu1)[0]))) == 0.0

    # Under allow_nonconv=True, world 2 matches clean bit-exact while worlds 1 & 3 are exact 0.0
    assert float(np.max(np.abs(np.asarray(gq_nc1)[2] - np.asarray(gq1)[2]))) == 0.0
    for bad_w in (1, 3):
        assert np.all(np.asarray(gq_nc1)[bad_w] == 0.0)
        assert np.all(np.asarray(gv_nc1)[bad_w] == 0.0)
        assert np.all(np.asarray(gu_nc1)[bad_w] == 0.0)
