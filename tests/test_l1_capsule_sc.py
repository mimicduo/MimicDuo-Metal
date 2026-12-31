"""L1 Analytic Capsule-Capsule Self-Collision & VJP Verification Suite on Apple M5 Max GPU.

Covers:
  1. `G1MetalCapsuleSC.pair_dists` vs baked `default_gap` across all 743 pairs (`< 1e-5`)
     + strided `[B, 36]` (`q_offset=7`) exact bit parity.
  2. `leg_gap_grad` vs central FD across all 29 DoFs (`< 2e-3`), plus zero gradient on non-leg DoFs.
  3. `q_fwd_bwd` (and differentiable `sc.cost()` via `mx.grad`):
     - Contiguous `[B, 29]` and strided `[B, 36]` (`q_stride=36, q_offset=7`),
     - With & without `q_ref` / `qr_idx` (both direct and indexed),
     - `quad_barrier=0/1`,
     - `project_soft_limits=0/1` (including exact C^1 smoothstep attenuation check),
     - Exact left-right symmetry tie splitting on symmetric poses,
     - Central FD across all 29 DoFs (`< 2e-3`).
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mimicduo_metal.data.constants import DEFAULT_BAKED_CAPSULES, G1_NQ, G1_NU
from mimicduo_metal.engine.capsule_sc import G1MetalCapsuleSC
from mimicduo_metal.nn.sym import G1_JOINT_PERM, G1_JOINT_SIGN


# ============================================================================
# Exact ctypes mirror of `MotrixGrad CapsuleSCModel binary layout` (49,312 bytes)
# ============================================================================

_CAP_SC_MAX_BODIES = 64
_CAP_SC_MAX_DOFS = 64
_CAP_SC_MAX_LAYERS = 32
_CAP_SC_MAX_CAPSULES = 128
_CAP_SC_MAX_PAIRS = 2048
_CAP_SC_MAX_FK_CHAINS = 32
_CAP_SC_MAX_FK_CHAIN_BODIES = 256
_CAP_SC_MAX_LEG_CHAINS = 16
_CAP_SC_MAX_LEG_CHAIN_BODIES = 128
_CAP_SC_MAX_ADJ_STAGES = 16


class _BodyFKNode(ctypes.Structure):
    _fields_ = [
        ("local_pos", ctypes.c_float * 3),
        ("_pad_p", ctypes.c_float),
        ("local_quat", ctypes.c_float * 4),
        ("joint_axis", ctypes.c_float * 3),
        ("_pad_a", ctypes.c_float),
    ]


class _CapsuleBodyTree(ctypes.Structure):
    _fields_ = [
        ("num_bodies", ctypes.c_int32),
        ("num_dofs", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("leg_body_count", ctypes.c_int32),
        ("leg_dof_count", ctypes.c_int32),
        ("leg_num_layers", ctypes.c_int32),
        ("num_fk_chains", ctypes.c_int32),
        ("num_leg_chains", ctypes.c_int32),
        ("num_adj_stages", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("_pad2", ctypes.c_int32),
        ("parent", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("joint_dof", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("axis_type", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("child_start", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("child_count", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("children", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("layer_offsets", ctypes.c_int32 * _CAP_SC_MAX_LAYERS),
        ("layer_bodies", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_layer_offsets", ctypes.c_int32 * _CAP_SC_MAX_LAYERS),
        ("leg_layer_bodies", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_child_start", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_child_count", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_children", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_dofs", ctypes.c_int32 * _CAP_SC_MAX_DOFS),
        ("fk_chain_off", ctypes.c_int32 * (_CAP_SC_MAX_FK_CHAINS + 1)),
        ("fk_chain_write", ctypes.c_int32 * _CAP_SC_MAX_FK_CHAINS),
        ("fk_chain_bodies", ctypes.c_uint8 * _CAP_SC_MAX_FK_CHAIN_BODIES),
        ("leg_chain_off", ctypes.c_int32 * (_CAP_SC_MAX_LEG_CHAINS + 1)),
        ("leg_chain_bodies", ctypes.c_uint8 * _CAP_SC_MAX_LEG_CHAIN_BODIES),
        ("adj_stage_off", ctypes.c_int32 * (_CAP_SC_MAX_ADJ_STAGES + 1)),
        ("adj_seg_off", ctypes.c_int32 * (_CAP_SC_MAX_BODIES + 1)),
        ("adj_seg_bodies", ctypes.c_uint8 * _CAP_SC_MAX_BODIES),
        ("nodes", _BodyFKNode * _CAP_SC_MAX_BODIES),
        ("joint_lo", ctypes.c_float * _CAP_SC_MAX_DOFS),
        ("joint_hi", ctypes.c_float * _CAP_SC_MAX_DOFS),
        ("default_q", ctypes.c_float * _CAP_SC_MAX_DOFS),
    ]


class _CapsuleGeom(ctypes.Structure):
    _fields_ = [
        ("p0_local", ctypes.c_float * 3),
        ("radius", ctypes.c_float),
        ("p1_local", ctypes.c_float * 3),
        ("len2", ctypes.c_float),
        ("u_local", ctypes.c_float * 3),
        ("inv_len2", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("group_id", ctypes.c_int32),
        ("orig_geom_id", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
    ]


class _CapsulePair(ctypes.Structure):
    _fields_ = [
        ("cap_a", ctypes.c_uint16),
        ("cap_b", ctypes.c_uint16),
        ("pair_type", ctypes.c_uint16),
        ("_pad0", ctypes.c_uint16),
        ("r_sum", ctypes.c_float),
        ("default_gap", ctypes.c_float),
    ]


class _CapsuleSCModel(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_capsules", ctypes.c_int32),
        ("num_pairs", ctypes.c_int32),
        ("num_leg_pairs", ctypes.c_int32),
        ("num_body_pairs", ctypes.c_int32),
        ("num_leg_capsules", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("tree", _CapsuleBodyTree),
        ("capsules", _CapsuleGeom * _CAP_SC_MAX_CAPSULES),
        ("pairs", _CapsulePair * _CAP_SC_MAX_PAIRS),
    ]


assert ctypes.sizeof(_CapsuleSCModel) == 49312, f"Expected 49312 B, got {ctypes.sizeof(_CapsuleSCModel)}"


@pytest.fixture(scope="module")
def baked_caps() -> _CapsuleSCModel:
    raw = Path(DEFAULT_BAKED_CAPSULES).read_bytes()
    assert len(raw) == 49312
    m = _CapsuleSCModel.from_buffer_copy(raw)
    assert m.magic == 0x43415053 and m.version == 2
    assert m.num_pairs == 743
    return m


def _rel_err(ana: np.ndarray, fd: np.ndarray) -> float:
    return float(np.linalg.norm(ana.astype(np.float64) - fd.astype(np.float64))) / (
        float(np.linalg.norm(fd.astype(np.float64))) + 1e-8
    )


def _central_fd_all_dofs(eval_batch_fn, q_np: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Compute central finite-difference Jacobian [B, 29] across all 29 DoFs in one batched GPU call."""
    B, D = q_np.shape
    assert D == G1_NU
    # Stack all 2*D perturbations per row: [B * 2 * D, D]
    eye = np.eye(D, dtype=np.float32) * np.float32(eps)
    qp = q_np[:, None, :] + eye[None, :, :]  # [B, D, D]
    qm = q_np[:, None, :] - eye[None, :, :]  # [B, D, D]
    q_all = np.concatenate([qp.reshape(B * D, D), qm.reshape(B * D, D)], axis=0)
    vals = np.asarray(eval_batch_fn(mx.array(q_all)), dtype=np.float64)
    vp = vals[: B * D].reshape(B, D)
    vm = vals[B * D :].reshape(B, D)
    return ((vp - vm) / (2.0 * eps)).astype(np.float32)


def _make_close_poses(baked_caps: _CapsuleSCModel, B: int = 4, seed: int = 7) -> np.ndarray:
    """Generate poses with both close legs (active leg clearance) AND close arms-to-torso (active body cost)."""
    rng = np.random.default_rng(seed)
    dq0 = np.array([baked_caps.tree.default_q[i] for i in range(G1_NU)], dtype=np.float32)
    q = np.tile(dq0[None, :], (B, 1))
    # Adduct hips inward so legs are closer than leg_margin=0.05 (distinct non-tie distances!)
    # left_hip_roll=1 (neg adducts inward), right_hip_roll=7 (pos adducts inward)
    q[:, 1] = -0.18 + rng.uniform(-0.03, 0.03, size=(B,))
    q[:, 7] = 0.16 + rng.uniform(-0.03, 0.03, size=(B,))
    q[:, 0] += rng.uniform(-0.15, 0.15, size=(B,))  # left hip pitch
    q[:, 6] += rng.uniform(-0.15, 0.15, size=(B,))  # right hip pitch
    q[:, 3] += rng.uniform(-0.10, 0.25, size=(B,))  # left knee
    q[:, 9] += rng.uniform(-0.10, 0.25, size=(B,))  # right knee
    # Pull arms close to torso so body-body capsule pairs violate body_margin
    # left_shoulder_roll=16 (neg inward), right_shoulder_roll=23 (pos inward)
    q[:, 15] = 0.35 + rng.uniform(-0.05, 0.05, size=(B,))
    q[:, 16] = -0.35 + rng.uniform(-0.05, 0.05, size=(B,))
    q[:, 18] = 0.95 + rng.uniform(-0.05, 0.05, size=(B,))
    q[:, 22] = 0.30 + rng.uniform(-0.05, 0.05, size=(B,))
    q[:, 23] = 0.35 + rng.uniform(-0.05, 0.05, size=(B,))
    q[:, 25] = 0.90 + rng.uniform(-0.05, 0.05, size=(B,))
    # Small perturbations on waist/wrists
    q[:, 12:15] += rng.uniform(-0.05, 0.05, size=(B, 3))
    return q.astype(np.float32)


# ============================================================================
# 1. `pair_dists` vs Baked `default_gap` Across All 743 Pairs
# ============================================================================


def test_pair_dists_vs_baked_default_gap(baked_caps: _CapsuleSCModel):
    sc = G1MetalCapsuleSC()
    assert sc.num_pairs == 743
    assert sc.num_dofs == G1_NU

    default_q = np.array([baked_caps.tree.default_q[i] for i in range(G1_NU)], dtype=np.float32)
    default_gap = np.array([baked_caps.pairs[p].default_gap for p in range(baked_caps.num_pairs)], dtype=np.float32)

    q_contig = mx.array(default_q[None, :])  # [1, 29]
    dists = sc.pair_dists(q_contig)
    mx.eval(dists)
    dists_np = np.asarray(dists)[0]

    max_err = float(np.max(np.abs(dists_np - default_gap)))
    assert max_err < 1e-5, f"pair_dists vs baked default_gap max_abs_err={max_err:.6e} (limit 1e-5)"

    # Strided [B, 36] with q_offset=7 must match bit-for-bit
    q_full = np.zeros((3, G1_NQ), dtype=np.float32)
    q_full[:, 0:3] = [1.0, -2.0, 0.8]
    q_full[:, 6] = 1.0
    q_full[:, 7:] = default_q[None, :]
    dists_strided = sc.pair_dists(mx.array(q_full), q_stride=G1_NQ, q_offset=7)
    mx.eval(dists_strided)
    assert float(np.max(np.abs(np.asarray(dists_strided) - dists_np[None, :]))) == 0.0


# ============================================================================
# 2. `leg_gap_grad` vs Central FD Across All 29 DoFs
# ============================================================================


def test_leg_gap_grad_vs_fd(baked_caps: _CapsuleSCModel):
    sc = G1MetalCapsuleSC()
    q_np = _make_close_poses(baked_caps, B=6, seed=17)

    gap, dg = sc.leg_gap_grad(mx.array(q_np))
    mx.eval(gap, dg)
    gap_np = np.asarray(gap)
    dg_np = np.asarray(dg)

    # Check gap matches min over first num_leg_pairs of pair_dists
    all_d = np.asarray(sc.pair_dists(mx.array(q_np)))
    min_leg_d = np.min(all_d[:, : sc.num_leg_pairs], axis=1)
    assert float(np.max(np.abs(gap_np - min_leg_d))) < 1e-5

    # Non-leg DoFs (waist + arms: indices 12..28) must have exact 0.0 gradient
    assert float(np.max(np.abs(dg_np[:, 12:]))) == 0.0

    # Central FD across all 29 DoFs
    def eval_gap(q_batch: mx.array) -> mx.array:
        g, _ = sc.leg_gap_grad(q_batch)
        mx.eval(g)
        return g

    fd = _central_fd_all_dofs(eval_gap, q_np, eps=1e-4)
    rel = _rel_err(dg_np, fd)
    assert rel < 2e-3, f"leg_gap_grad vs central FD rel_err={rel:.6e} (limit 2e-3)"

    # Strided [B, 36] parity
    q_full = np.zeros((q_np.shape[0], G1_NQ), dtype=np.float32)
    q_full[:, 7:] = q_np
    gap_s, dg_s = sc.leg_gap_grad(mx.array(q_full), q_stride=G1_NQ, q_offset=7)
    mx.eval(gap_s, dg_s)
    assert float(np.max(np.abs(np.asarray(gap_s) - gap_np))) == 0.0
    assert float(np.max(np.abs(np.asarray(dg_s) - dg_np))) == 0.0


# ============================================================================
# 3. `q_fwd_bwd` & `mx.grad(sc.cost)`: Contiguous, Strided, q_ref/qr_idx,
#    quad_barrier=0/1, project_soft_limits=0/1
# ============================================================================


@pytest.mark.parametrize("quad_barrier", [False, True])
@pytest.mark.parametrize("use_q_ref", [False, True])
def test_q_fwd_bwd_and_strided_vs_fd(baked_caps: _CapsuleSCModel, quad_barrier: bool, use_q_ref: bool):
    sc = G1MetalCapsuleSC(
        leg_weight=1.0,
        leg_margin=0.10,     # generous margin so leg barrier is active & non-saturated
        body_weight=0.5,
        body_margin=0.06,    # active body pairs without hitting cap_clamp
        body_floor=0.01,
        skip_leg_pairs=True,
        quad_barrier=quad_barrier,
        project_soft_limits=False,
        cap_clamp=5.0,
    )
    B = 4
    q_np = _make_close_poses(baked_caps, B=B, seed=23 + int(quad_barrier) * 10 + int(use_q_ref))

    # Optional indexed reference table [N_ref, 36] with qr_idx
    if use_q_ref:
        default_q = np.array([baked_caps.tree.default_q[i] for i in range(G1_NU)], dtype=np.float32)
        N_ref = 10
        rng = np.random.default_rng(29)
        q_ref_29 = np.tile(default_q[None, :], (N_ref, 1)) + rng.uniform(-0.08, 0.08, size=(N_ref, G1_NU)).astype(np.float32)
        q_ref_36 = np.zeros((N_ref, G1_NQ), dtype=np.float32)
        q_ref_36[:, 6] = 1.0
        q_ref_36[:, 7:] = q_ref_29
        qr_idx_np = np.array([7, 2, 9, 0], dtype=np.int32)
        q_ref_mx = mx.array(q_ref_36)
        qr_idx_mx = mx.array(qr_idx_np)
        qr_stride, qr_offset = G1_NQ, 7
    else:
        q_ref_mx = None
        qr_idx_mx = None
        qr_stride, qr_offset = 0, 0

    # Contiguous [B, 29]
    c_con, dq_con = sc.q_fwd_bwd(
        mx.array(q_np),
        q_ref=q_ref_mx,
        qr_idx=qr_idx_mx,
        qr_stride=qr_stride,
        qr_offset=qr_offset,
    )
    mx.eval(c_con, dq_con)
    c_np = np.asarray(c_con)
    dq_np = np.asarray(dq_con)

    assert np.all(c_np > 0.0), f"Expected positive self-collision cost, got {c_np}"
    assert np.all(np.isfinite(c_np)) and np.all(np.isfinite(dq_np))

    # Strided [B, 36] with q_offset=7 -> bit-exact parity!
    q_full = np.zeros((B, G1_NQ), dtype=np.float32)
    q_full[:, 0:3] = 0.5
    q_full[:, 6] = 1.0
    q_full[:, 7:] = q_np
    c_str, dq_str = sc.q_fwd_bwd(
        mx.array(q_full),
        q_ref=q_ref_mx,
        qr_idx=qr_idx_mx,
        q_stride=G1_NQ,
        q_offset=7,
        qr_stride=qr_stride,
        qr_offset=qr_offset,
    )
    mx.eval(c_str, dq_str)
    assert float(np.max(np.abs(np.asarray(c_str) - c_np))) == 0.0
    assert float(np.max(np.abs(np.asarray(dq_str) - dq_np))) == 0.0

    # Differentiable sc.cost() via mx.grad on strided [B, 36]
    grad_full = mx.grad(
        lambda qf: mx.sum(
            sc.cost(
                qf,
                q_ref=q_ref_mx,
                qr_idx=qr_idx_mx,
                q_stride=G1_NQ,
                q_offset=7,
                qr_stride=qr_stride,
                qr_offset=qr_offset,
            )
        )
    )(mx.array(q_full))
    mx.eval(grad_full)
    gf_np = np.asarray(grad_full)
    assert float(np.max(np.abs(gf_np[:, :7]))) == 0.0
    assert float(np.max(np.abs(gf_np[:, 7:] - dq_np))) == 0.0

    # Central FD across all 29 DoFs
    def eval_cost_batch(q_batch: mx.array) -> mx.array:
        if use_q_ref:
            # Replicate qr_idx for all 2*D perturbations per row
            # q_batch order: [qp (B*D), qm (B*D)] where each block is row-major [B, D]
            idx_block = np.repeat(qr_idx_np, G1_NU).astype(np.int32)
            idx_all = mx.array(np.concatenate([idx_block, idx_block], axis=0))
            c, _ = sc.q_fwd_bwd(
                q_batch,
                q_ref=q_ref_mx,
                qr_idx=idx_all,
                qr_stride=qr_stride,
                qr_offset=qr_offset,
                compute_dq=False,
            )
        else:
            c, _ = sc.q_fwd_bwd(q_batch, compute_dq=False)
        mx.eval(c)
        return c

    fd = _central_fd_all_dofs(eval_cost_batch, q_np, eps=1e-4)
    rel = _rel_err(dq_np, fd)
    assert rel < 2e-3, f"q_fwd_bwd FD rel_err={rel:.6e} (quad={quad_barrier}, q_ref={use_q_ref})"


def test_project_soft_limits_exact_smoothstep(baked_caps: _CapsuleSCModel):
    """Verify `project_soft_limits=True` applies the exact C^1 smoothstep attenuation near soft_lo/soft_hi."""
    ratio = 0.90
    sc_raw = G1MetalCapsuleSC(
        leg_weight=1.0, leg_margin=0.12, body_weight=0.5, body_margin=0.06,
        quad_barrier=False, project_soft_limits=False, soft_limit_ratio=ratio,
    )
    sc_proj = G1MetalCapsuleSC(
        leg_weight=1.0, leg_margin=0.12, body_weight=0.5, body_margin=0.06,
        quad_barrier=False, project_soft_limits=True, soft_limit_ratio=ratio,
    )

    q_np = _make_close_poses(baked_caps, B=3, seed=37)
    lo = np.array([baked_caps.tree.joint_lo[i] for i in range(G1_NU)], dtype=np.float32)
    hi = np.array([baked_caps.tree.joint_hi[i] for i in range(G1_NU)], dtype=np.float32)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * ratio
    soft_lo = mid - half
    soft_hi = mid + half

    # First inspect unprojected gradients to pick joints with non-zero g, then place them at the
    # outward boundary corresponding to descent direction -g (soft_hi if g < 0, soft_lo if g > 0)!
    _, g_probe = sc_raw.q_fwd_bwd(mx.array(q_np))
    mx.eval(g_probe)
    gp = np.asarray(g_probe)
    # Row 0: place joint 0 (left_hip_pitch) & joint 1 (left_hip_roll) right at/beyond their outward soft limits
    # while keeping legs close (e.g. via knee/hip roll): use hip_yaw (idx 2) or elbow (idx 18) which have strong grad
    # Better: directly place soft_limit_ratio small enough (0.05) OR shift a joint with non-zero grad near its soft limit!
    # Here we use soft_limit_ratio=0.10 so default/close poses sit right in the soft-limit boundary zone!
    ratio = 0.08
    sc_raw = G1MetalCapsuleSC(
        leg_weight=1.0, leg_margin=0.12, body_weight=0.5, body_margin=0.06,
        quad_barrier=False, project_soft_limits=False, soft_limit_ratio=ratio,
    )
    sc_proj = G1MetalCapsuleSC(
        leg_weight=1.0, leg_margin=0.12, body_weight=0.5, body_margin=0.06,
        quad_barrier=False, project_soft_limits=True, soft_limit_ratio=ratio,
    )
    half = 0.5 * (hi - lo) * ratio
    soft_lo = mid - half
    soft_hi = mid + half
    # Also ensure row 1 sits in the smoothstep interior buffer (dist_in = 0.015) on left_hip_roll (g < 0 -> near soft_hi)
    # Actually place row 1 left_hip_pitch (idx 0, g < 0) at soft_hi - 0.015!
    if gp[1, 0] < 0.0:
        q_np[1, 0] = soft_hi[0] - 0.015
    elif gp[1, 0] > 0.0:
        q_np[1, 0] = soft_lo[0] + 0.015

    c0, g0 = sc_raw.q_fwd_bwd(mx.array(q_np))
    c1, g1 = sc_proj.q_fwd_bwd(mx.array(q_np))
    mx.eval(c0, g0, c1, g1)

    # Cost itself is identical
    assert float(np.max(np.abs(np.asarray(c0) - np.asarray(c1)))) == 0.0

    # Check exact analytical smoothstep formula against g0
    g0_np = np.asarray(g0)
    g1_np = np.asarray(g1)
    expected = g0_np.copy()
    for b in range(q_np.shape[0]):
        for d in range(G1_NU):
            g = float(g0_np[b, d])
            if g != 0.0:
                dist_in = (float(soft_hi[d]) - float(q_np[b, d])) if (g < 0.0) else (float(q_np[b, d]) - float(soft_lo[d]))
                t = min(max(dist_in / 0.03, 0.0), 1.0)
                expected[b, d] = g * (t * t * (3.0 - 2.0 * t)) if t > 0.0 else 0.0

    max_err = float(np.max(np.abs(g1_np - expected)))
    assert max_err < 1e-5, f"project_soft_limits mismatch: {max_err:.6e}"
    # Ensure attenuation actually triggered on at least one joint
    assert float(np.max(np.abs(g1_np - g0_np))) > 1e-4, "Expected soft-limit projection to attenuate at least one gradient"


# ============================================================================
# 4. Exact Left-Right Symmetry Tie Splitting
# ============================================================================


def test_exact_left_right_symmetry_tie_splitting(baked_caps: _CapsuleSCModel):
    """On a strictly Z2-symmetric pose with tied minimum L-R leg pairs, `dq` must be strictly symmetric."""
    sc = G1MetalCapsuleSC(
        leg_weight=1.0,
        leg_margin=0.15,
        body_weight=0.0,
        quad_barrier=False,
        project_soft_limits=False,
    )
    perm = np.array(G1_JOINT_PERM, dtype=np.int64)
    sign = np.array(G1_JOINT_SIGN, dtype=np.float32)

    # Construct strictly Z2-symmetric pose: q_sym = 0.5 * (q + sign * q[perm])
    dq0 = np.array([baked_caps.tree.default_q[i] for i in range(G1_NU)], dtype=np.float32)
    q_base = dq0.copy()
    q_base[1] = -0.15  # left hip roll adducted
    q_base[7] = +0.15  # right hip roll adducted identically
    q_base[0] = -0.25
    q_base[6] = -0.25
    q_base[3] = 0.55
    q_base[9] = 0.55
    q_sym = 0.5 * (q_base + sign * q_base[perm])
    # Verify input is strictly Z2-symmetric
    assert float(np.max(np.abs(q_sym - sign * q_sym[perm]))) < 1e-7

    # Also test a pose with slight asymmetric leg pitch where symmetric mirror pair ties:
    # e.g. left shin vs right ankle == right shin vs left ankle!
    q_sym2 = q_sym.copy()
    q_sym2[5] = -0.10  # left ankle roll
    q_sym2[11] = +0.10  # right ankle roll
    q_batch = np.stack([q_sym, q_sym2], axis=0).astype(np.float32)

    cost, dq = sc.q_fwd_bwd(mx.array(q_batch))
    gap, dg = sc.leg_gap_grad(mx.array(q_batch))
    mx.eval(cost, dq, gap, dg)

    c_np = np.asarray(cost)
    dq_np = np.asarray(dq)
    dg_np = np.asarray(dg)

    assert np.all(c_np > 0.0), f"Expected active leg cost for symmetric tie pose, got {c_np}"
    assert np.all(np.linalg.norm(dq_np, axis=1) > 1e-3)

    # Check exact Z2 gradient equivariance: dq[perm] * sign == dq
    dq_mirror = dq_np[:, perm] * sign[None, :]
    dg_mirror = dg_np[:, perm] * sign[None, :]
    sym_err_dq = float(np.max(np.abs(dq_np - dq_mirror)))
    sym_err_dg = float(np.max(np.abs(dg_np - dg_mirror)))
    assert sym_err_dq < 1e-5, f"q_fwd_bwd broke L-R symmetry tie splitting: max_err={sym_err_dq:.6e}"
    assert sym_err_dg < 1e-5, f"leg_gap_grad broke L-R symmetry tie splitting: max_err={sym_err_dg:.6e}"


def test_deadzone_huber_qtrack_dq_and_symmetry():
    """Verify MLX deadzone-Huber joint tracking gradient, saturation cap, Z2 symmetry, and bare_sim override."""
    from mimicduo_metal.train.config import MimicDuoConfig
    from mimicduo_metal.train.runner import compute_deadzone_huber_qtrack_dq

    perm = np.array(G1_JOINT_PERM, dtype=np.int64)
    sign = np.array(G1_JOINT_SIGN, dtype=np.float32)

    dz = 0.15
    q_scale = 0.10
    cap = 0.35
    errs0 = np.linspace(-1.2, 1.2, G1_NU, dtype=np.float32)
    errs0[0] = 0.10
    errs0[1] = -0.14
    errs0[2] = 0.30
    errs0[3] = -0.40
    errs0[4] = 1.80
    errs0[5] = -2.50

    q_ref = np.zeros((3, G1_NQ), dtype=np.float32)
    q_post = np.zeros((3, G1_NQ), dtype=np.float32)
    q_post[0, 7:36] = errs0
    q_post[1, 7:36] = errs0[perm] * sign
    q_ref[2, 7:36] = 0.4
    q_post[2, 7:36] = 0.65

    dq = compute_deadzone_huber_qtrack_dq(mx.array(q_post), mx.array(q_ref), q_scale, dz)
    mx.eval(dq)
    dq_np = np.asarray(dq)

    err_all = q_post[:, 7:36] - q_ref[:, 7:36]
    excess_exp = np.clip(np.abs(err_all) - dz, 0.0, cap)
    dq_exp = q_scale * np.where(err_all >= 0.0, excess_exp, -excess_exp)

    assert np.allclose(dq_np, dq_exp, atol=1e-6)
    assert np.allclose(dq_np[0, :2], 0.0, atol=1e-7)
    assert np.allclose(dq_np[1], dq_np[0, perm] * sign, atol=1e-6)

    # Strict SC priority: opposing sc_dq zeroes q_dq, aligned/zero sc_dq keeps q_dq
    sc_conflict = np.zeros((3, G1_NU), dtype=np.float32)
    sc_conflict[0, 2] = -0.5  # opposes dq_exp[0, 2] > 0 -> zeroed
    sc_conflict[0, 3] = -0.5  # aligns with dq_exp[0, 3] < 0 -> kept
    dq_gated = compute_deadzone_huber_qtrack_dq(
        mx.array(q_post), mx.array(q_ref), q_scale, dz, sc_dq_hw=mx.array(sc_conflict)
    )
    mx.eval(dq_gated)
    dq_gated_np = np.asarray(dq_gated)
    assert abs(float(dq_gated_np[0, 2])) < 1e-7
    assert np.allclose(dq_gated_np[0, 3], dq_exp[0, 3], atol=1e-6)

    cfg_def = MimicDuoConfig()
    assert cfg_def.sc_leg_margin == 0.024
    assert cfg_def.w_q_track == 0.20
    assert cfg_def.q_track_deadzone == 0.18

    cfg = MimicDuoConfig(bare_sim=True, w_q_track=1.0).apply_overrides()
    assert cfg.w_q_track == 0.0
