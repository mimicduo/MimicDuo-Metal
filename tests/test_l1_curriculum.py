"""L1 Unit Tests for MimicDuo-Metal Curriculum, Screening, OracleBranch & EMA Stream (pure MLX + NumPy)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mimicduo_metal.curriculum import (
    CARRY_SLOTS,
    BonesFailureCurriculum,
    BonesFastExam,
    EMAStreamEngineProtocol,
    ExamEngineProtocol,
    OracleBranchManager,
    OracleStatePool,
    PreFailureTrail,
    RealPhysicsCarryBank,
    RealPhysicsEMAStream,
    StartupAlignConfig,
    apply_startup_reset_alignment,
    compute_setpoint_action_change,
    fill_mid_hist_from_ref,
    inject_frame0_resets,
    inject_frame0_resets_inplace,
)
from mimicduo_metal.data.bones_motion import BonesMotionLibMLX, compute_names_sha256
from mimicduo_metal.data.constants import (
    ANCHOR_DIM,
    BIN_SIZE,
    BM_GOAL_STEPS,
    BM_NUM_BODIES,
    BM_PI_BODY_DIM,
    BM_ROOT_ERR_DIM,
    BONES_REF_COLS,
    G1_NQ,
    G1_NU,
    G1_NV,
    G1_NUM_LINKS,
    GOAL_FRAME_DIM,
    HIST,
    MAX_REWARD,
    PROPRIO_DIM,
    Q0_NP_F32,
    SCALE_AVEL,
    SCALE_JVEL,
    G1RobotConst,
)
from mimicduo_metal.nn.losses import FastRunningNorm
from mimicduo_metal.nn.networks import FlashSACActor


# ============================================================================
# Helpers: Synthetic BonesMotionLibMLX, Tier-1 Tables, and Mock Metal Engine
# ============================================================================


def _make_synthetic_bones_lib(
    n_pairs: int = 16,
    n_singletons: int = 4,
    clip_len: int = 120,
    seed: int = 0,
) -> BonesMotionLibMLX:
    """Create a realistic in-memory BonesMotionLibMLX with `_M` mirror pairs & singletons."""
    rng = np.random.default_rng(seed)
    names: list[str] = []
    lengths: list[int] = []
    for i in range(n_pairs):
        L = int(clip_len + (i % 3) * 25)
        names.append(f"clip_{i:04d}")
        lengths.append(L)
        names.append(f"clip_{i:04d}_M")
        lengths.append(L)
    for j in range(n_singletons):
        names.append(f"solo_{j:04d}")
        lengths.append(int(clip_len + 10))

    lengths_np = np.asarray(lengths, dtype=np.int64)
    starts_np = np.cumsum(lengths_np) - lengths_np
    total_frames = int(np.sum(lengths_np))

    ref = np.zeros((total_frames, BONES_REF_COLS), dtype=np.float16)
    # Upright standing root height 0.78m, identity wxyz quaternion [1, 0, 0, 0]
    ref[:, 2] = 0.78
    ref[:, 3] = 1.0
    # Smooth varying joint poses so k-means produces distinct clusters
    t_lin = np.linspace(0.0, 2.0 * np.pi, total_frames, dtype=np.float32)
    for c_idx in range(len(names)):
        s, l = int(starts_np[c_idx]), int(lengths_np[c_idx])
        base_j = rng.uniform(-0.3, 0.3, size=(1, G1_NU)).astype(np.float32)
        wave = 0.1 * np.sin(t_lin[s : s + l, None] + np.arange(G1_NU, dtype=np.float32)[None, :] * 0.2)
        ref[s : s + l, 7:36] = (Q0_NP_F32[None, :] + base_j + wave).astype(np.float16)
        ref[s : s + l, 42:71] = (0.05 * np.cos(t_lin[s : s + l, None])).astype(np.float16)
        ref[s : s + l, 39:42] = np.array([0.1, -0.2, 0.3], dtype=np.float16)

    return BonesMotionLibMLX(
        {
            "ref": ref,
            "names": names,
            "starts": starts_np,
            "lengths": lengths_np,
        }
    )


def _make_synthetic_tier1_tables(lib: BonesMotionLibMLX) -> dict[str, Any]:
    """Create valid CSR Tier-1 risky moments (7 kinds, 3 active) & rare postures (4 classes)."""
    n_clips = lib.n_clips
    # 7 kinds (0..6); populate kinds 0, 3 (ON_FLOOR), 5
    mom_off = np.array([0, 4, 4, 4, 8, 8, 12, 12], dtype=np.int32)
    mom_clip = np.array([i % n_clips for i in range(12)], dtype=np.int32)
    mom_first = np.full((12,), 60, dtype=np.int32)
    mom_last = np.full((12,), 110, dtype=np.int32)
    mom_active_kinds = np.array([0, 3, 5], dtype=np.int32)

    # 4 posture classes
    post_off = np.array([0, 3, 6, 9, 12], dtype=np.int32)
    post_clip = np.array([(i * 2) % n_clips for i in range(12)], dtype=np.int32)
    post_first = np.full((12,), 40, dtype=np.int32)
    post_last = np.full((12,), 100, dtype=np.int32)

    return {
        "format": "mimicduo_tier1_tables_v1",
        "n_clips": n_clips,
        "names_sha256": compute_names_sha256(lib.names),
        "mom_off_np": mom_off,
        "mom_clip_np": mom_clip,
        "mom_first_np": mom_first,
        "mom_last_np": mom_last,
        "mom_active_kinds_np": mom_active_kinds,
        "post_off_np": post_off,
        "post_clip_np": post_clip,
        "post_first_np": post_first,
        "post_last_np": post_last,
    }


class MockMetalEngine:
    """Lightweight pure-MLX mock engine conforming to ``ExamEngineProtocol`` & ``EMAStreamEngineProtocol``.

    Simulates deterministic kinematic tracking with configurable failing clips (which drop pelvis z
    below termination threshold after `fail_step` steps) and near-miss clips (elevated dz margin).
    """

    def __init__(
        self,
        bones_lib: BonesMotionLibMLX,
        *,
        failing_clips: set[int] | None = None,
        near_miss_clips: set[int] | None = None,
        fail_after_frames: int = 20,
    ) -> None:
        self.lib = bones_lib
        self.robot = G1RobotConst()
        self.failing_clips = set(failing_clips or set())
        self.near_miss_clips = set(near_miss_clips or set())
        self.fail_after_frames = int(fail_after_frames)
        self.step_calls = 0
        self.pi_body_calls = 0

    def bones_materialize(
        self,
        frames: mx.array,
        *,
        goal_steps: int = BM_GOAL_STEPS,
        goal_offsets: Sequence[int] | None = None,
    ) -> dict[str, mx.array]:
        f_np = np.asarray(frames, dtype=np.int32)
        W = int(f_np.shape[0])
        qpos, qvel, _ = self.lib.decode_qpos_qvel(f_np, need_qvel=True)
        assert qvel is not None
        # Synthetic body poses anchored around root pos
        root_p = qpos[:, 0:3]
        bpos = mx.broadcast_to(root_p[:, None, :], (W, BM_NUM_BODIES, 3))
        bquat = mx.zeros((W, BM_NUM_BODIES, 4), dtype=mx.float32)
        blin = mx.zeros((W, BM_NUM_BODIES, 3), dtype=mx.float32)
        bang = mx.zeros((W, BM_NUM_BODIES, 3), dtype=mx.float32)
        goal = mx.zeros((W, int(goal_steps) * GOAL_FRAME_DIM), dtype=mx.float32)
        return {
            "qpos": qpos,
            "qvel": qvel,
            "body_pos": bpos,
            "body_quat": bquat,
            "body_lin_vel": blin,
            "body_ang_vel": bang,
            "goal": goal,
        }

    def forward_step(
        self,
        q: mx.array,
        v: mx.array,
        ws: mx.array,
        ctrl: mx.array,
        *,
        floor_friction: mx.array | float | None = None,
        com_offset: mx.array | None = None,
        record_tape: bool = False,
    ) -> dict[str, mx.array]:
        self.step_calls += 1
        q_np = np.asarray(q, dtype=np.float32).copy()
        v_np = np.asarray(v, dtype=np.float32).copy()
        ctrl_np = np.asarray(ctrl, dtype=np.float32)
        W = int(q_np.shape[0])
        # Gently move joints toward ctrl
        q_np[:, 7:36] = 0.5 * q_np[:, 7:36] + 0.5 * ctrl_np
        # Track step count in q[:, 0] lightly? Better: encode height drop via bm_obs_rew_fwd or root z!
        # Keep q_np valid; perturb z deterministically using x-coord counter stored in ws[:, 0]
        step_cnt = np.asarray(ws, dtype=np.float32)[:, 0] + 1.0
        ws_next = np.zeros((W, G1_NV), dtype=np.float32)
        ws_next[:, 0] = step_cnt
        # Encode clip failure trigger via ctrl/q? We'll apply per-clip perturbation inside a thin
        # override OR right here using q_np[:, 0] = clip_id tag? No, keep q_np clean & perturb in
        # forward_step via current frame lookup? Even cleaner: store clip_id in self._last_frames!
        if hasattr(self, "_last_mat_frames") and self._last_mat_frames.shape[0] == W:
            cids = self.lib.clip_id_i32_np[self._last_mat_frames]
            local_f = self._last_mat_frames - self.lib.starts_i32_np[cids]
            for i in range(W):
                c = int(cids[i])
                if c in self.failing_clips and int(local_f[i]) >= self.fail_after_frames:
                    q_np[i, 2] = 0.20  # dz = |0.78 - 0.20| = 0.58 > 0.25 -> real fall!
                elif c in self.near_miss_clips and int(local_f[i]) >= 5:
                    q_np[i, 2] = 0.65  # dz = 0.13 -> margin = 0.52 >= 0.35 near_thresh (no fall!)
                else:
                    q_np[i, 2] = 0.78

        xpos = np.broadcast_to(q_np[:, None, 0:3], (W, G1_NUM_LINKS, 3)).copy()
        return {
            "q_next": mx.array(q_np, dtype=mx.float32),
            "v_next": mx.array(v_np, dtype=mx.float32),
            "ws_next": mx.array(ws_next, dtype=mx.float32),
            "xpos": mx.array(xpos, dtype=mx.float32),
        }

    def bm_obs_rew_fwd(
        self,
        q: mx.array,
        v: mx.array,
        a_nm: mx.array,
        prev_a: mx.array,
        ref_qpos: mx.array,
        ref_bpos: mx.array,
        ref_bquat: mx.array,
        ref_blin: mx.array,
        ref_bang: mx.array,
        *,
        is_fresh: mx.array | None = None,
        enc_bias: mx.array | None = None,
        xpos: mx.array | None = None,
        xquat: mx.array | None = None,
        cvel: mx.array | None = None,
    ) -> dict[str, mx.array]:
        q_np = np.asarray(q, dtype=np.float32)
        rq_np = np.asarray(ref_qpos, dtype=np.float32)
        a_np = np.asarray(a_nm, dtype=np.float32)
        W = int(q_np.shape[0])
        dz = np.abs(q_np[:, 2] - rq_np[:, 2])
        term = (dz > 0.25).astype(np.float32)
        rew = np.where(term > 0.5, 0.0, float(MAX_REWARD)).astype(np.float32)
        prop = np.zeros((W, PROPRIO_DIM), dtype=np.float32)
        prop[:, :29] = q_np[:, 7:36] - Q0_NP_F32[None, :]
        prop[:, 63] = -1.0  # upright gravity z
        prop[:, 64:93] = a_np
        anc = np.zeros((W, ANCHOR_DIM), dtype=np.float32)
        anc[:, 3] = 1.0
        anc[:, 7] = 1.0
        rerr = np.zeros((W, BM_ROOT_ERR_DIM), dtype=np.float32)
        return {
            "reward": mx.array(rew, dtype=mx.float32),
            "term": mx.array(term, dtype=mx.float32),
            "proprio": mx.array(prop, dtype=mx.float32),
            "anchor_rel": mx.array(anc, dtype=mx.float32),
            "root_err": mx.array(rerr, dtype=mx.float32),
        }

    def pi_body_fwd(
        self,
        aobs: mx.array,
        frames: mx.array,
        *,
        prop_off: int,
        pi_off: int,
        skip_mask: mx.array | None = None,
    ) -> mx.array:
        self.pi_body_calls += 1
        W = int(aobs.shape[0])
        return mx.full((W, BM_PI_BODY_DIM), 0.125, dtype=mx.float32)


class FrameTrackingMockEngine(MockMetalEngine):
    """Stores last materialized frames so `forward_step` can trigger exact per-clip falls/near-misses."""

    def bones_materialize(
        self,
        frames: mx.array,
        *,
        goal_steps: int = BM_GOAL_STEPS,
        goal_offsets: Sequence[int] | None = None,
    ) -> dict[str, mx.array]:
        self._last_mat_frames = np.asarray(frames, dtype=np.int32).copy()
        return super().bones_materialize(frames, goal_steps=goal_steps, goal_offsets=goal_offsets)


# ============================================================================
# 0. Zero PyTorch / Triton Dependency Check
# ============================================================================


def test_zero_torch_or_triton_imports() -> None:
    """Curriculum package must have ZERO PyTorch or Triton dependencies."""
    for mod_name in (
        "mimicduo_metal.curriculum",
        "mimicduo_metal.curriculum.startup_align",
        "mimicduo_metal.curriculum.failure_curriculum",
        "mimicduo_metal.curriculum.oracle_branch",
        "mimicduo_metal.curriculum.ema_stream",
        "mimicduo_metal.curriculum.exam",
    ):
        assert mod_name in sys.modules
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules


# ============================================================================
# 1. Startup Alignment Tests
# ============================================================================


def test_startup_align_defaults_and_modes() -> None:
    cfg = StartupAlignConfig()
    assert cfg.fresh_mode == "at_start_unaliased"
    assert cfg.frame0_align_frac == pytest.approx(0.35)
    assert cfg.mid_pa_jitter == pytest.approx(0.35)
    assert cfg.mid_hist_from_ref is True

    rng = np.random.default_rng(42)
    W = 4000
    at_start = np.zeros((W,), dtype=bool)
    at_start[:1000] = True
    used_carry = np.zeros((W,), dtype=bool)
    used_carry[1000:2000] = True
    # 0..999: true frame-0 start
    # 1000..1999: carried mid-clip reset
    # 2000..3999: uncarried mid-clip reset

    pa_init = np.full((W, G1_NU), 1.25, dtype=np.float32)
    pa_out, fresh_u8 = apply_startup_reset_alignment(
        at_start, used_carry, pa_init.copy(), cfg, rng=rng
    )

    # True starts: is_fresh == 1 and exact zero prev_a
    assert np.all(fresh_u8[:1000] == 1)
    assert np.all(pa_out[:1000] == 0.0)

    # Carried mid-clip: is_fresh == 0 and prev_a preserved untouched!
    assert np.all(fresh_u8[1000:2000] == 0)
    assert np.allclose(pa_out[1000:2000], 1.25)

    # Uncarried mid-clip: is_fresh == 0 and symmetric uniform jitter U[-0.35, +0.35]
    assert np.all(fresh_u8[2000:] == 0)
    mid_pa = pa_out[2000:]
    assert float(np.max(np.abs(mid_pa))) <= 0.35 + 1e-6
    assert abs(float(np.mean(mid_pa))) < 0.02
    assert np.all(np.linalg.norm(mid_pa, axis=-1) > 0.05)

    # Check non_carried and off modes
    _, fresh_nc = apply_startup_reset_alignment(
        at_start, used_carry, pa_init.copy(), StartupAlignConfig(fresh_mode="non_carried")
    )
    assert np.all(fresh_nc[:1000] == 1)
    assert np.all(fresh_nc[1000:2000] == 0)
    assert np.all(fresh_nc[2000:] == 1)

    _, fresh_off = apply_startup_reset_alignment(
        at_start, used_carry, pa_init.copy(), StartupAlignConfig(fresh_mode="off"), legacy_fresh_val=False
    )
    assert np.all(fresh_off == 0)


def test_inject_frame0_resets_and_mid_hist_from_ref() -> None:
    lib = _make_synthetic_bones_lib(n_pairs=8, n_singletons=2, clip_len=100, seed=1)
    rng = np.random.default_rng(7)
    W = 5000
    # Start all envs mid-clip at local frame 55
    c_ids = rng.integers(0, lib.n_clips, size=W)
    rst_frames = (lib.starts_i32_np[c_ids] + 55).astype(np.int32)
    rst_bins = (lib.clip_bin_offset_i32_np[c_ids] + 1).astype(np.int32)
    rst_at_start = np.zeros((W,), dtype=bool)

    snap = inject_frame0_resets_inplace(
        rst_frames,
        rst_at_start,
        lib.starts_i32_np,
        lib.clip_id_i32_np,
        frame0_align_frac=0.35,
        rst_bins=rst_bins,
        clip_bin_offset=lib.clip_bin_offset_i32_np,
        rng=np.random.default_rng(99),
    )
    snap_rate = float(np.mean(snap))
    assert 0.32 <= snap_rate <= 0.38
    assert np.all(rst_frames[snap] == lib.starts_i32_np[c_ids[snap]])
    assert np.all(rst_bins[snap] == lib.clip_bin_offset_i32_np[c_ids[snap]])
    assert np.all(rst_at_start == snap)

    # Functional MLX wrapper works identically
    f_mx, ats_mx, b_mx, snap_mx = inject_frame0_resets(
        mx.array(lib.starts_i32_np[c_ids] + 55),
        mx.zeros((W,), dtype=mx.bool_),
        lib.starts_i32,
        lib.clip_id_i32,
        0.35,
        rst_bins=mx.array(lib.clip_bin_offset_i32_np[c_ids] + 1),
        clip_bin_offset=lib.clip_bin_offset_i32,
        rng=np.random.default_rng(99),
    )
    assert isinstance(f_mx, mx.array) and isinstance(ats_mx, mx.array) and b_mx is not None
    assert np.array_equal(np.asarray(snap_mx), snap)

    # Verify fill_mid_hist_from_ref exact reference proprioception & clip-start clamping
    N = 4
    fr = np.array(
        [
            lib.starts_i32_np[0],        # at start (masked out)
            lib.starts_i32_np[0] + 3,    # mid-clip near start -> clamps early lags to clip_start
            lib.starts_i32_np[1] + 40,   # deep mid-clip -> distinct lag frames
            lib.starts_i32_np[2] + 20,   # carried (masked out)
        ],
        dtype=np.int32,
    )
    mid_mask = np.array([False, True, True, False], dtype=bool)
    eb = np.zeros((N, G1_NU), dtype=np.float32)
    eb[2, 0] = 0.05  # encoder bias check
    obs_hist = np.full((N, HIST, PROPRIO_DIM), -9.0, dtype=np.float32)
    aobs = np.full((N, HIST * PROPRIO_DIM + 16), -9.0, dtype=np.float32)

    fill_mid_hist_from_ref(fr, eb, mid_mask, lib, obs_hist, aobs=aobs)

    # Masked-out rows remain untouched
    assert np.all(obs_hist[0] == -9.0)
    assert np.all(obs_hist[3] == -9.0)
    # Current slot (HIST - 1) remains untouched on active rows
    assert np.all(obs_hist[1, HIST - 1] == -9.0)
    assert np.all(obs_hist[2, HIST - 1] == -9.0)

    # Row 1 at local frame 3: lag 9..3 all clamp to clip_start[0]; lag 1 -> frame + 2
    assert np.allclose(obs_hist[1, 0], obs_hist[1, 5], atol=1e-5)
    # Gravity z for identity quat [1,0,0,0] is -1.0 (at index 63)
    assert np.allclose(obs_hist[1, : HIST - 1, 61:64], np.array([0.0, 0.0, -1.0]), atol=1e-5)
    # Angular vel scaled by 0.5
    assert np.allclose(obs_hist[1, 0, 58:61], np.array([0.1, -0.2, 0.3]) * SCALE_AVEL, atol=1e-3)
    # Row 2 lag 1 (h_idx = HIST - 2) checks ref_q[fr-1] - q0 + eb and ref_qd * 0.2
    ref_row = np.asarray(lib.ref_mm[fr[2] - 1], dtype=np.float32)
    expected_q = ref_row[7:36] - Q0_NP_F32 + eb[2]
    expected_qd = ref_row[42:71] * SCALE_JVEL
    assert np.allclose(obs_hist[2, HIST - 2, :29], expected_q, atol=1e-5)
    assert np.allclose(obs_hist[2, HIST - 2, 29:58], expected_qd, atol=1e-5)
    assert np.all(obs_hist[2, : HIST - 1, 64:93] == 0.0)
    # Mirror into aobs matches identically
    assert np.allclose(aobs[2, : (HIST - 1) * PROPRIO_DIM], obs_hist[2, : HIST - 1].reshape(-1))

    # Setpoint action change exact check
    q0_mx = mx.array(Q0_NP_F32)
    sc_mx = mx.full((G1_NU,), 0.5, dtype=mx.float32)
    a_nm = mx.ones((2, G1_NU), dtype=mx.float32)
    prev_a = mx.full((2, G1_NU), 0.4, dtype=mx.float32)
    rq_n = q0_mx[None, :] + 0.25
    rq_p = q0_mx[None, :] + 0.10
    chg = compute_setpoint_action_change(a_nm, prev_a, rq_n, rq_p, q0_mx, sc_mx, mx.array([1, 0], dtype=mx.uint8))
    mx.eval(chg)
    chg_np = np.asarray(chg)
    assert np.allclose(chg_np[0], 1.0 + 0.25 / 0.5)
    assert np.allclose(chg_np[1], (1.0 - 0.4) + (0.25 - 0.10) / 0.5)


# ============================================================================
# 2. BonesFailureCurriculum & RealPhysicsCarryBank Tests
# ============================================================================


def test_curriculum_canonical_defaults_tier1_first_and_stage2_schedule() -> None:
    lib = _make_synthetic_bones_lib(n_pairs=16, n_singletons=4, clip_len=120, seed=2)
    t1 = _make_synthetic_tier1_tables(lib)

    curr = BonesFailureCurriculum(
        lib,
        num_envs=2048,
        max_episode_steps=500,
        tier1_tables=t1,
        clusters=32,
        kmeans_iters=4,
        seed=0,
    )

    # Verify frozen `train.sh` default settings
    assert curr.rv_capacity == 4096
    assert curr.review_share_init == pytest.approx(0.15)
    assert curr.review_share_end == pytest.approx(0.30)
    assert curr.reverse_share_init == pytest.approx(0.05)
    assert curr.reverse_share_end == pytest.approx(0.10)
    assert curr.reverse_max_lead == 8
    assert curr.reverse_top_k == 512
    assert curr.frontier_share_init == pytest.approx(0.25)
    assert curr.frontier_share_end == pytest.approx(0.45)
    assert curr.frontier_win_frames == 50
    assert curr.hard_floor_q == pytest.approx(0.001)
    assert curr.stage2_real_falls_only is True
    assert curr.stage2_real_falls_thresh == 200
    assert curr.real_fall_fallback_top_k == 2048
    assert curr.stage2_start_iter == 3000
    assert curr.stage2_ramp_iters == 1400
    assert curr.tier1_moments_share_init == pytest.approx(0.30)
    assert curr.tier1_moments_share_end == pytest.approx(0.20)
    assert curr.tier1_postures_share_init == pytest.approx(0.15)
    assert curr.tier1_postures_share_end == pytest.approx(0.10)
    assert curr.tier1_stage2_scale == pytest.approx(1.0)
    assert curr.tier1_after_hard is False
    assert curr.carry_bank is not None and curr.carry_bank.slots == CARRY_SLOTS == 131072
    assert curr.has_tier1 is True

    # Activate review, reverse, and frontier via synthetic exam in Stage 1 (iter=500 < 3000)
    clip_risk = np.zeros((lib.n_clips,), dtype=np.float32)
    clip_risk[:6] = 1.0  # 6 failing clips
    clip_body = np.zeros((lib.n_clips,), dtype=np.float32)
    peak_frame = lib.starts_i32_np.astype(np.int64) + 60
    bin_peak = np.zeros((lib.n_bins,), dtype=np.float32)
    bin_peak[lib.clip_bin_offset_i32_np[:6] + 1] = 1.0
    curr.observe_exam(bin_peak, clip_risk, clip_body, peak_frame, auto_trigger_stage2=False)
    curr.refresh_caches(current_iter=500)
    assert curr.in_stage2 is False
    assert curr.frontier_active is True
    assert curr.review_active is True
    assert curr.reverse_len > 0

    # Sample 30,000 draws in Stage 1 and check EXACT share hierarchy (Tier-1 BEFORE hard!)
    out_s1 = curr.sample_reset_pool(num_envs=30000, rng=np.random.default_rng(123))
    f_mom = float(np.mean(out_s1["sel_mom"]))
    f_post = float(np.mean(out_s1["sel_post"]))
    f_fr = float(np.mean(out_s1["sel_frontier"]))
    f_rv = float(np.mean(out_s1["sel_review"]))
    f_rev = float(np.mean(out_s1["sel_reverse"]))
    f_base = float(np.mean(out_s1["sel_base"]))

    # Expected Stage 1 probabilities:
    # P(mom) = 0.30, P(post) = 0.15, remaining = 0.55
    # P(frontier) = 0.55 * 0.25 = 0.1375
    # P(review) = 0.55 * 0.75 * 0.15 = 0.061875
    # P(reverse) = 0.55 * 0.75 * 0.05 = 0.020625
    # P(base) = 0.55 * 0.75 * 0.80 = 0.33
    assert f_mom == pytest.approx(0.30, abs=0.015)
    assert f_post == pytest.approx(0.15, abs=0.015)
    assert f_fr == pytest.approx(0.55 * 0.25, abs=0.015)
    assert f_rv == pytest.approx(0.55 * 0.75 * 0.15, abs=0.012)
    assert f_rev == pytest.approx(0.55 * 0.75 * 0.05, abs=0.008)
    assert f_base == pytest.approx(0.55 * 0.75 * 0.80, abs=0.015)
    assert f_mom + f_post + f_fr + f_rv + f_rev + f_base == pytest.approx(1.0)

    # Check Stage-2 schedule midpoint (iter = 3700 -> alpha = 0.5) & end (iter = 4400 -> alpha = 1.0)
    st_mid = curr.update_schedule(current_iter=3700)
    assert st_mid["in_stage2"] is True
    assert st_mid["stage2_alpha"] == pytest.approx(0.5)
    assert st_mid["review_share"] == pytest.approx(0.225)
    assert st_mid["reverse_share"] == pytest.approx(0.075)
    assert st_mid["frontier_share"] == pytest.approx(0.35)
    assert st_mid["tier1_moments_share"] == pytest.approx(0.25)
    assert st_mid["tier1_postures_share"] == pytest.approx(0.125)
    assert st_mid["real_falls_only_active"] is True

    st_end = curr.update_schedule(current_iter=4400)
    assert st_end["stage2_alpha"] == pytest.approx(1.0)
    assert st_end["review_share"] == pytest.approx(0.30)
    assert st_end["reverse_share"] == pytest.approx(0.10)
    assert st_end["frontier_share"] == pytest.approx(0.45)
    assert st_end["tier1_moments_share"] == pytest.approx(0.20)
    assert st_end["tier1_postures_share"] == pytest.approx(0.10)

    curr.refresh_caches(current_iter=4400)
    out_s2 = curr.sample_reset_pool(num_envs=30000, rng=np.random.default_rng(456))
    # Stage 2 end: P(mom)=0.20, P(post)=0.10, rem=0.70
    # P(frontier)=0.70*0.45=0.315, P(review)=0.70*0.55*0.30=0.1155, P(reverse)=0.70*0.55*0.10=0.0385
    assert float(np.mean(out_s2["sel_mom"])) == pytest.approx(0.20, abs=0.015)
    assert float(np.mean(out_s2["sel_post"])) == pytest.approx(0.10, abs=0.012)
    assert float(np.mean(out_s2["sel_frontier"])) == pytest.approx(0.70 * 0.45, abs=0.015)
    assert float(np.mean(out_s2["sel_review"])) == pytest.approx(0.70 * 0.55 * 0.30, abs=0.012)
    assert float(np.mean(out_s2["sel_reverse"])) == pytest.approx(0.70 * 0.55 * 0.10, abs=0.008)


def test_curriculum_mirror_pooling_early_stage2_and_antistarvation_fallback() -> None:
    # Build library with 120 pairs (240 clips) to test threshold & anti-starvation cleanly
    lib = _make_synthetic_bones_lib(n_pairs=120, n_singletons=0, clip_len=100, seed=5)
    curr = BonesFailureCurriculum(
        lib,
        num_envs=128,
        max_episode_steps=500,
        clusters=32,
        kmeans_iters=3,
        stage2_start_iter=3000,
        stage2_real_falls_thresh=20,   # small threshold for fast test
        real_fall_fallback_top_k=100,  # wide fallback top-K
        seed=0,
    )

    # 1. Mirror-twin pooling check: only clip 0 (not its twin clip 1 = clip_0000_M) falls in exam
    clip_risk = np.full((lib.n_clips,), 0.2, dtype=np.float32)
    clip_risk[0] = 1.0  # clip 0 falls; clip 1 is its `_M` mirror twin
    clip_body = np.full((lib.n_clips,), 0.05, dtype=np.float32)
    peak_frame = lib.starts_i32_np.astype(np.int64) + 55  # bin 1 of each clip
    bin_peak = np.zeros((lib.n_bins,), dtype=np.float32)

    # Early Stage-2 trigger @ iter=2100 (< 3000) because n_real_falls=1 <= thresh=20!
    ex_st = curr.observe_exam(
        bin_peak,
        clip_risk,
        clip_body,
        peak_frame,
        current_iter=2100,
        auto_trigger_stage2=True,
    )
    assert ex_st["stage2_triggered"] is True
    assert curr.in_stage2 is True
    assert curr.stage2_start_iter == 2100
    assert ex_st["real_falls_only_active"] is True

    # Mirror twin bin of clip 0's bin 1 must be flagged in exam_real_fall_flag!
    b0 = int(lib.clip_bin_offset_i32_np[0] + 1)
    b1 = int(lib.clip_bin_offset_i32_np[1] + 1)
    assert curr.mirror_bin[b0] == b1
    assert curr.exam_real_fall_flag[b0] and curr.exam_real_fall_flag[b1]

    # Anti-starvation wide fallback MUST activate because n_real_falls=1 < thresh=20!
    assert ex_st["used_wide_fallback"] is True
    assert ex_st["n_active_rf_bins"] >= 100  # expanded via wide fallback top-K
    curr.refresh_caches(current_iter=2100)
    assert curr.review_active is True
    assert curr.review_len >= 100

    # When n_real_falls >= stage2_real_falls_thresh (e.g. 30 >= 20), wide fallback turns OFF!
    clip_risk2 = np.full((lib.n_clips,), 0.2, dtype=np.float32)
    clip_risk2[:30] = 1.0  # 15 pairs = 30 clips >= 20
    ex_st2 = curr.observe_exam(bin_peak, clip_risk2, clip_body, peak_frame, current_iter=2200)
    assert ex_st2["used_wide_fallback"] is False
    assert ex_st2["n_active_rf_bins"] == 30


def test_curriculum_loads_from_bones_curr_cache_and_reverse_bisection() -> None:
    lib = _make_synthetic_bones_lib(n_pairs=6, n_singletons=2, clip_len=150, seed=3)
    # Manually populate lib.curr_cache to verify direct cache loading without recomputing k-means
    valid_bins = np.flatnonzero(lib.bin_valid_len_i32_np > 0).astype(np.int32)
    lib.curr_cache = {
        "cluster_offset_np": np.array([0], dtype=np.int64),
        "cluster_size_np": np.array([valid_bins.size], dtype=np.int64),
        "cluster_order_np": valid_bins,
        "mirror_bin_np": np.arange(lib.n_bins, dtype=np.int32),
        "mirror_has_np": np.zeros((lib.n_bins,), dtype=np.float32),
        "n_mirror_pairs": 0,
    }
    curr = BonesFailureCurriculum(lib, num_envs=4, max_episode_steps=200, seed=0)
    assert curr.n_clusters == 1
    assert np.array_equal(curr.cluster_order, valid_bins)

    # Test reverse bisection lo/hi update inside observe_rollout
    target_bin = int(lib.clip_bin_offset_i32_np[0] + 2)  # 3rd bin of clip 0 (frames 100..149)
    curr.env_rev_target[:] = np.array([target_bin, target_bin, -1, -1], dtype=np.int32)
    curr.env_rev_lead[:] = np.array([2, 1, 0, 0], dtype=np.int32)
    # Env 0 passes target_bin (fk_post >= clip_end); Env 1 fails (term=True)
    f_pass = int(lib.clip_end_i32_np[0])
    f_mid = int(lib.bin_start_i32_np[target_bin] + 10)
    f_pre = np.array([[f_mid, f_mid, 0, 0]], dtype=np.int32)
    f_post = np.array([[f_pass, f_mid + 1, 1, 1]], dtype=np.int32)
    q_post = np.zeros((1, 4, G1_NQ), dtype=np.float32)
    q_post[..., 2] = 0.78
    q_post[..., 6] = 1.0
    v_post = np.zeros((1, 4, G1_NV), dtype=np.float32)
    pa_post = np.zeros((1, 4, G1_NU), dtype=np.float32)
    rq = q_post.copy()
    rew = np.full((1, 4), float(MAX_REWARD), dtype=np.float32)
    term = np.array([[False, True, False, False]], dtype=bool)
    done = np.array([[False, True, False, False]], dtype=bool)
    max_ep = np.full((4,), 200, dtype=np.int32)

    curr.observe_rollout(
        f_pre, f_post, q_post, v_post, pa_post, rq, rew, term, done, max_ep,
        rst_from_start=np.ones((4,), dtype=bool),
        rst_rv_target=np.full((4,), -1, dtype=np.int32),
        rst_rev_target=np.full((4,), -1, dtype=np.int32),
        rst_rev_lead=np.zeros((4,), dtype=np.int32),
        rst_max_ep=np.full((4,), 200, dtype=np.int32),
    )
    # Env 0 passed at lead=2 -> lo=2; then Env 1 failed at lead=1 -> hi=1, lo clamped to hi-1=0
    assert curr.hi[target_bin] == 1
    assert curr.lo[target_bin] == 0


def test_real_physics_carry_bank_insert_lookup_overwrite() -> None:
    bank = RealPhysicsCarryBank(slots=CARRY_SLOTS, obs_hist_len=HIST, proprio_dim=PROPRIO_DIM)
    assert bank.slots == 131072

    q_in = np.zeros((3, G1_NQ), dtype=np.float32)
    q_in[0, :3] = [1.0, 2.0, 0.78]
    q_in[0, 7] = 0.5
    q_in[1, :3] = [3.0, 4.0, 0.79]
    q_in[2, :3] = [9.0, 9.0, 0.80]  # collides with bin 10 (10 + 131072) -> overwrites!
    v_in = np.arange(3 * G1_NV, dtype=np.float32).reshape(3, G1_NV) * 0.01
    pa_in = np.ones((3, G1_NU), dtype=np.float32) * 0.25
    hist_in = np.full((3, HIST, PROPRIO_DIM), 0.75, dtype=np.float16)
    hist_in[2] = 1.5
    frames_in = np.array([100, 200, 300], dtype=np.int32)
    bins_in = np.array([10, 20, 10 + CARRY_SLOTS], dtype=np.int32)

    # First insert bin 10 and bin 20
    n_w = bank.write_batch(q_in[:2], v_in[:2], pa_in[:2], frames_in[:2], bins_in[:2], obs_hist=hist_in[:2])
    assert n_w == 2
    assert bank.count_occupied() == 2

    # Lookup 4 slots:
    # 0: mid-clip bin 10 with rf=120 >= cf=100 -> HIT!
    # 1: at_start=True bin 10 -> MISS (never carry on frame 0!)
    # 2: mid-clip bin 20 with rf=150 < cf=200 -> MISS (carried frame > requested frame!)
    # 3: mid-clip bin 99 (empty) -> MISS
    rst_f = np.array([120, 120, 150, 50], dtype=np.int32)
    rst_b = np.array([10, 10, 20, 99], dtype=np.int32)
    at_s = np.array([False, True, False, False], dtype=bool)
    rst_q = np.zeros((4, G1_NQ), dtype=np.float32)
    rst_v = np.zeros((4, G1_NV), dtype=np.float32)
    rst_pa = np.zeros((4, G1_NU), dtype=np.float32)
    rst_h = np.zeros((4, HIST, PROPRIO_DIM), dtype=np.float32)

    used = bank.lookup_and_apply(rst_f, rst_b, at_s, rst_q, rst_v, rst_pa, rst_hist=rst_h)
    assert np.array_equal(used, np.array([True, False, False, False]))
    assert rst_f[0] == 100
    assert np.allclose(rst_q[0, :3], [1.0, 2.0, 0.78])
    assert np.allclose(rst_q[0, 7], 0.5, atol=1e-2)
    assert np.allclose(rst_v[0], v_in[0], atol=1e-2)
    assert np.allclose(rst_pa[0], 0.25, atol=1e-2)
    assert np.allclose(rst_h[0], 0.75, atol=1e-2)

    # Hash collision overwrite: bin (10 + CARRY_SLOTS) overwrites slot 10!
    bank.write_batch(q_in[2:3], v_in[2:3], pa_in[2:3], frames_in[2:3], bins_in[2:3], obs_hist=hist_in[2:3])
    rst_f2 = np.array([120, 350], dtype=np.int32)
    rst_b2 = np.array([10, 10 + CARRY_SLOTS], dtype=np.int32)
    used2 = bank.lookup_and_apply(
        rst_f2, rst_b2, np.array([False, False]), np.zeros((2, G1_NQ), dtype=np.float32),
        np.zeros((2, G1_NV), dtype=np.float32), np.zeros((2, G1_NU), dtype=np.float32),
        rst_hist=np.zeros((2, HIST, PROPRIO_DIM), dtype=np.float32),
    )
    # Old bin 10 misses (tag mismatch), new bin (10 + CARRY_SLOTS) hits!
    assert np.array_equal(used2, np.array([False, True]))
    assert rst_f2[1] == 300


# ============================================================================
# 3. OracleBranchManager + PreFailureTrail + OracleStatePool Tests
# ============================================================================


def test_oracle_branch_trail_recording_and_35pct_branching() -> None:
    total_envs = 200
    mgr = OracleBranchManager(
        total_envs,
        branch_frac=0.35,
        capacity=1024,
        obs_hist=HIST,
        proprio_dim=PROPRIO_DIM,
        hard_frac=0.50,
        hard_frac_end=0.65,
        lead_min=5,
        lead_max=15,
        trail_len=32,
        seed=0,
    )
    assert mgr.w_branch == 70
    assert mgr.w_online == 130
    assert mgr.trail is not None
    # trail_len automatically rounded to next power of 2 >= lead_max + obs_hist = 25 -> 32
    assert mgr.trail.trail_len == 32

    # Schedule annealing check: 0.50 -> 0.65 across iters 3000..4400
    assert mgr.update_schedule(current_iter=2000) == pytest.approx(0.50)
    assert mgr.update_schedule(current_iter=3700) == pytest.approx(0.575)
    assert mgr.update_schedule(current_iter=4400) == pytest.approx(0.65)
    mgr.pool.set_hard_frac(0.50)

    # Empty pool injection is a strict no-op
    q_0 = np.full((total_envs, G1_NQ), 1.0, dtype=np.float32)
    v_0 = np.full((total_envs, G1_NV), 2.0, dtype=np.float32)
    ws_0 = np.full((total_envs, G1_NV), 3.0, dtype=np.float32)
    pa_0 = np.full((total_envs, G1_NU), 4.0, dtype=np.float32)
    frame_0 = np.full((total_envs,), 99, dtype=np.int32)
    valid_empty = mgr.inject_branch_starts_inplace(q_0, v_0, ws_0, pa_0, frame_0)
    assert not np.any(valid_empty)
    assert np.all(frame_0 == 99)

    # Run a 25-step online rollout where online lanes [0..19] terminate at step 20
    H = 25
    q_pre_h = np.zeros((H, total_envs, G1_NQ), dtype=np.float32)
    v_pre_h = np.zeros((H, total_envs, G1_NV), dtype=np.float32)
    pa_pre_h = np.zeros((H, total_envs, G1_NU), dtype=np.float32)
    f_pre_h = np.zeros((H, total_envs), dtype=np.int32)
    prop_pre_h = np.zeros((H, total_envs, PROPRIO_DIM), dtype=np.float32)
    term_h = np.zeros((H, total_envs), dtype=bool)
    done_h = np.zeros((H, total_envs), dtype=bool)

    for k in range(H):
        f_pre_h[k, :] = 1000 + k
        q_pre_h[k, :, 2] = 0.78 + 0.001 * k
        pa_pre_h[k, :, :] = 0.1 * k
        prop_pre_h[k, :, :] = float(k)  # encodes exact step k for history verification!
    # Online lanes 0..19 fall at k=20; also put a fake fall in branch lane 150 (must be ignored!)
    term_h[20, :20] = True
    done_h[20, :20] = True
    term_h[20, 150] = True
    done_h[20, 150] = True

    counts = mgr.observe_online_rollout(
        q_pre_h, v_pre_h, pa_pre_h, f_pre_h, term_h, done_h, prop_pre_h=prop_pre_h
    )
    assert counts["hard_pushed"] == 20  # branch lane 150 was strictly ignored!
    assert counts["easy_pushed"] > 0    # strided carried capture populated easy partition
    assert mgr.pool.hard_count == 20

    # Verify exact pre-failure window lead [5..15] & exact episode-clamped obs_hist in hard partition!
    hard_sl = slice(mgr.pool.easy_capacity, mgr.pool.easy_capacity + 20)
    hard_frames = mgr.pool.frame_idx[hard_sl]
    # Failure occurred at step 20 (frame 1020), write_pos was 21, lead_d in [5..15] -> frame in [1006..1016]
    assert np.all((hard_frames >= 1006) & (hard_frames <= 1016))
    for i in range(20):
        step_picked = int(hard_frames[i] - 1000)
        rec_hist = mgr.pool.obs_hist[mgr.pool.easy_capacity + i, :, 0].astype(np.float32)
        expected_steps = np.maximum(step_picked - np.arange(HIST - 1, -1, -1), 0).astype(np.float32)
        assert np.allclose(rec_hist, expected_steps, atol=1e-2)

    # Inject into the 35% branch lanes [130..199] and verify online lanes [0..129] stay untouched!
    ep_0 = np.full((total_envs,), 7, dtype=np.int32)
    fresh_0 = np.ones((total_envs,), dtype=np.uint8)
    fric_0 = np.full((total_envs,), 0.3, dtype=np.float32)
    hist_0 = np.full((total_envs, HIST, PROPRIO_DIM), -1.0, dtype=np.float32)
    aobs_0 = np.full((total_envs, HIST * PROPRIO_DIM + 32), -1.0, dtype=np.float32)

    valid_br = mgr.inject_branch_starts_inplace(
        q_0, v_0, ws_0, pa_0, frame_0,
        ep_0=ep_0, fresh_0=fresh_0, hist_0=hist_0, fric_0=fric_0,
        rng=np.random.default_rng(9),
    )
    assert valid_br.shape == (70,) and np.all(valid_br)
    # Online lanes [0..129] completely untouched
    assert np.all(frame_0[:130] == 99)
    assert np.all(fresh_0[:130] == 1)
    assert np.all(fric_0[:130] == pytest.approx(0.3))
    # Branch lanes [130..199] updated cleanly
    assert np.all(frame_0[130:] >= 1000)
    assert np.all(ws_0[130:] == 0.0)
    assert np.all(ep_0[130:] == 0)
    assert np.all(fresh_0[130:] == 0)
    assert np.all(fric_0[130:] == pytest.approx(1.0))

    # Restore obs_hist into aobs_0 after reset recomputation
    aobs_0[:, : HIST * PROPRIO_DIM] = -5.0
    mgr.restore_branch_obs_hist_inplace(hist_0, aobs_0)
    assert np.all(aobs_0[:130, : HIST * PROPRIO_DIM] == -5.0)
    # Hard states had has_obs_hist=True -> restored into aobs_0 (>= 0.0)
    assert np.any(aobs_0[130:, : HIST * PROPRIO_DIM] >= 0.0)

    # Verify easy partition overflow never evicts hard partition
    pool_small = OracleStatePool(capacity=16, obs_hist=4, proprio_dim=PROPRIO_DIM, hard_capacity_frac=0.5)
    pool_small.push_states(
        np.ones((4, G1_NQ), dtype=np.float32),
        np.zeros((4, G1_NV), dtype=np.float32),
        np.array([10, 11, 12, 13], dtype=np.int32),
        np.zeros((4, G1_NU), dtype=np.float32),
        is_hard=True,
    )
    pool_small.push_states(
        np.ones((50, G1_NQ), dtype=np.float32),
        np.zeros((50, G1_NV), dtype=np.float32),
        np.arange(50, dtype=np.int32),
        np.zeros((50, G1_NU), dtype=np.float32),
        is_hard=False,
    )
    assert pool_small.easy_count == 8
    assert pool_small.hard_count == 4
    assert np.array_equal(pool_small.frame_idx[8:12], np.array([10, 11, 12, 13]))


# ============================================================================
# 4. BonesFastExam Sharding, Incremental Recheck & End-to-End Mock Engine Tests
# ============================================================================


def test_bones_fast_exam_sharding_incremental_recheck_and_run() -> None:
    # 16 mirror pairs (32 clips) + 4 singletons = 36 clips -> 20 mirror groups
    lib = _make_synthetic_bones_lib(n_pairs=16, n_singletons=4, clip_len=65, seed=11)
    # Clip 0 fails at frame 20 (twin is clip 1); clip 6 is near-miss (margin=0.52 >= 0.35, twin is clip 7)
    engine = FrameTrackingMockEngine(lib, failing_clips={0}, near_miss_clips={6}, fail_after_frames=20)
    assert isinstance(engine, ExamEngineProtocol)

    exam = BonesFastExam(
        lib,
        engine,
        width=64,
        incremental=True,
        first_frac=0.25,
        near_thresh=0.35,
        rot_period=8,
        exam_start_iter=2000,
        exam_every_iters=1800,
        exam_every_iters_stage2=1500,
        refill_every=4,
        body_every=2,
    )

    # Check frozen exam cadence logic
    assert exam.first_k_slices == 4
    assert exam.is_exam_due(1999, in_stage2=False, last_exam_iter=None) is False
    assert exam.is_exam_due(2000, in_stage2=False, last_exam_iter=None) is True
    assert exam.is_exam_due(3799, in_stage2=False, last_exam_iter=2000) is False
    assert exam.is_exam_due(3800, in_stage2=False, last_exam_iter=2000) is True
    assert exam.is_exam_due(3499, in_stage2=True, last_exam_iter=2000) is False
    assert exam.is_exam_due(3500, in_stage2=True, last_exam_iter=2000) is True

    # Real FlashSACActor + FastRunningNorm in pure MLX!
    actor = FlashSACActor(input_dim=exam.aobs_dim, action_dim=G1_NU, seed=0)
    obs_norm = FastRunningNorm(exam.aobs_dim)
    carry_bank = RealPhysicsCarryBank(slots=1024, obs_hist_len=HIST, proprio_dim=PROPRIO_DIM)
    oracle_pool = OracleStatePool(capacity=256, obs_hist=HIST, proprio_dim=PROPRIO_DIM)

    # Verify ZERO split mirror pairs across all 4 initial shards!
    twin = exam._clip_twin
    seen_union: set[int] = set()
    for r in range(4):
        todo_r, is_inc = exam.select_clips_for_round(r)
        todo_set = set(int(x) for x in todo_r)
        for c in todo_set:
            assert int(twin[c]) in todo_set, f"Mirror pair ({c}, {twin[c]}) split across shard {r}!"
        seen_union |= todo_set
        assert is_inc == (r > 0)
    assert len(seen_union) == lib.n_clips

    # Run all 4 initial incremental exam rounds (reaches 100% coverage!)
    for r in range(4):
        res = exam.run_exam(
            actor,
            obs_norm,
            carry_bank=carry_bank,
            oracle_pool=oracle_pool,
        )
        assert res["exam_round"] == r
        assert res["steps"] > 0
        # Every swept mirror pair stays intact
        swept_set = set(int(x) for x in np.flatnonzero(res["swept_this_round"]))
        for c in swept_set:
            assert int(twin[c]) in swept_set

    assert res["cumulative_unique_coverage"] == lib.n_clips
    assert res["clip_risk"][0] >= 1.0  # clip 0 detected as real fall
    assert res["fail_frame"][0] == lib.starts_i32_np[0] + 20
    assert res["clip_danger_ratio"][6] >= 0.35  # clip 6 detected as near-miss
    assert res["clip_risk"][6] < 1.0            # clip 6 did NOT fall
    assert res["fail_frame"][6] == -1
    assert engine.pi_body_calls > 0
    assert carry_bank.count_occupied() > 0
    assert oracle_pool.hard_count > 0
    assert oracle_pool.easy_count > 0

    # Round 4 (post-full-coverage incremental): MUST recheck dangerous clips 0 & 6 AND their twins 1 & 7
    # PLUS the rotating rot_period=8 shard!
    todo_r4, is_inc_r4 = exam.select_clips_for_round(4)
    assert is_inc_r4 is True
    todo_r4_set = set(int(x) for x in todo_r4)
    assert {0, 1, 6, 7}.issubset(todo_r4_set)
    # Rotating shard (group_id % 8 == 4 % 8) is also included
    rot4_clips = set(int(x) for x in np.flatnonzero((exam._clip_group_id % 8) == 4))
    assert rot4_clips.issubset(todo_r4_set)
    assert len(todo_r4_set) < lib.n_clips  # strictly incremental (does not resweep entire library)

    # Seamless integration into BonesFailureCurriculum.observe_exam
    curr = BonesFailureCurriculum(lib, num_envs=32, max_episode_steps=200, clusters=16, kmeans_iters=3)
    ex_obs = curr.observe_exam(
        res["bin_peak"],
        res["clip_risk"],
        res["clip_body_peak"],
        res["peak_frame"],
        fail_frame=res["fail_frame"],
        swept_this_round=res["swept_this_round"],
        auto_trigger_stage2=False,
    )
    assert ex_obs["n_real_falls"] == 1
    assert ex_obs["n_frontier_clips"] == 1


# ============================================================================
# 5. RealPhysicsEMAStream Burn-In & 25% BPTT Overwrite Tests
# ============================================================================


def test_real_physics_ema_stream_burn_in_and_25pct_overwrite() -> None:
    lib = _make_synthetic_bones_lib(n_pairs=8, n_singletons=2, clip_len=120, seed=19)
    engine = FrameTrackingMockEngine(lib, failing_clips={0, 1}, fail_after_frames=10)
    assert isinstance(engine, EMAStreamEngineProtocol)

    stream = RealPhysicsEMAStream(
        lib,
        engine=engine,
        width=64,
        steps_per_iter=2,
        burn_in_steps=15,  # fast burn-in for unit test; verify canonical defaults separately
        start_iter=1800,
        frac=0.25,
        seed=0,
    )
    assert stream.active is False
    assert stream.should_activate(1799) is False
    assert stream.should_activate(1800) is True
    assert stream.aobs_dim == 1704

    # Verify frozen defaults when constructed with defaults (small mock width override not needed for check)
    stream_defaults = RealPhysicsEMAStream(lib, engine=engine, width=2048)
    assert stream_defaults.width == 2048
    assert stream_defaults.steps_per_iter == 2
    assert stream_defaults.burn_in_steps == 150
    assert stream_defaults.start_iter == 1800
    assert stream_defaults.frac == pytest.approx(0.25)

    actor = FlashSACActor(input_dim=stream.aobs_dim, action_dim=G1_NU, seed=1)
    obs_norm = FastRunningNorm(stream.aobs_dim)

    # Before burn-in, require_active=True must overwrite 0 slots
    W_bptt = 80
    rst_q = np.full((W_bptt, G1_NQ), -2.0, dtype=np.float32)
    rst_qd = np.full((W_bptt, G1_NV), -2.0, dtype=np.float32)
    rst_f = np.full((W_bptt,), -1, dtype=np.int32)
    rst_pa = np.full((W_bptt, G1_NU), -2.0, dtype=np.float32)
    rst_hist = np.full((W_bptt, HIST, PROPRIO_DIM), -2.0, dtype=np.float32)
    rst_fresh = np.full((W_bptt,), 9, dtype=np.uint8)
    rst_fric = np.full((W_bptt,), 0.3, dtype=np.float32)
    rst_ep = np.full((W_bptt,), 5, dtype=np.int32)

    ov0 = stream.overwrite_bptt_starts(
        0.25, rst_q, rst_qd, rst_f, rst_pa, rst_hist, rst_fresh,
        horizon=24, rst_fric=rst_fric, rst_ep=rst_ep, require_active=True,
    )
    assert not np.any(ov0)
    assert np.all(rst_f == -1)

    # Burn in 15 steps -> activates stream and advances surviving worlds past frame 0
    elapsed = stream.burn_in(actor, obs_norm)
    assert elapsed >= 0.0
    assert stream.active is True
    assert stream.should_activate(1800) is False
    assert stream.total_steps == 15
    assert np.any(stream.frame > lib.starts_i32_np[stream.clip_id])
    assert np.any(stream.is_fresh == 0)

    # Step 2 more iterations
    stream.step(actor, obs_norm)
    assert stream.total_steps == 17
    counts = stream.take_counts()
    assert counts["done"] >= counts["fail"] >= 0

    # Overwrite last 25% (= 20 of 80) BPTT start slots!
    ov1 = stream.overwrite_bptt_starts(
        0.25, rst_q, rst_qd, rst_f, rst_pa, rst_hist, rst_fresh,
        horizon=24, rst_fric=rst_fric, rst_ep=rst_ep, require_active=True,
    )
    assert int(np.sum(ov1)) == 20
    assert not np.any(ov1[:60])
    assert np.all(ov1[60:])
    # First 75% untouched
    assert np.all(rst_f[:60] == -1)
    assert np.all(rst_fric[:60] == pytest.approx(0.3))
    assert np.all(rst_ep[:60] == 5)
    # Last 25% received valid live stream states with horizon headroom & clean physics
    c_ov = lib.clip_id_i32_np[rst_f[60:]]
    assert np.all(rst_f[60:] + 24 + 1 < lib.clip_end_i32_np[c_ov])
    assert np.all(rst_fric[60:] == pytest.approx(1.0))
    assert np.all(rst_ep[60:] == 0)
    assert np.all(np.isfinite(rst_q[60:]))

    # Graceful partial overwrite when fewer than k valid states exist (no duplication!)
    stream.frame[:] = stream.clip_end - 5  # invalidate all
    stream.frame[:3] = lib.starts_i32_np[stream.clip_id[:3]] + 2  # only 3 valid states
    rst_f_p = np.full((W_bptt,), -1, dtype=np.int32)
    ov_partial = stream.overwrite_bptt_starts(
        0.25, rst_q.copy(), rst_qd.copy(), rst_f_p, rst_pa.copy(), rst_hist.copy(), rst_fresh.copy(),
        horizon=24, require_active=True,
    )
    assert int(np.sum(ov_partial)) == 3
    assert np.all(ov_partial[60:63])
    assert not np.any(ov_partial[63:])
    assert np.all(rst_f_p[63:] == -1)


def test_ema_stream_step_fn_interface() -> None:
    """Verify `RealPhysicsEMAStream` also works cleanly with a custom `step_fn` callback."""
    lib = _make_synthetic_bones_lib(n_pairs=4, n_singletons=0, clip_len=80, seed=29)
    calls = {"n": 0}

    def _custom_step_fn(
        q: mx.array,
        v: mx.array,
        ws: mx.array,
        a_nm: mx.array,
        prev_a: mx.array,
        frame: mx.array,
        is_fresh: mx.array,
    ) -> dict[str, mx.array]:
        calls["n"] += 1
        W = int(q.shape[0])
        return {
            "q_next": q,
            "v_next": v,
            "ws_next": ws,
            "term": mx.zeros((W,), dtype=mx.float32),
            "proprio": mx.zeros((W, PROPRIO_DIM), dtype=mx.float32),
            "anchor_rel": mx.zeros((W, ANCHOR_DIM), dtype=mx.float32),
            "goal": mx.zeros((W, BM_GOAL_STEPS * GOAL_FRAME_DIM), dtype=mx.float32),
        }

    stream = RealPhysicsEMAStream(lib, step_fn=_custom_step_fn, width=16, use_pi_body=False, burn_in_steps=3)
    dummy_actor = lambda x, deterministic=True: mx.zeros((int(x.shape[0]), G1_NU), dtype=mx.float32)
    stream.burn_in(dummy_actor)
    assert calls["n"] == 3
    assert stream.active is True
    assert np.all(stream.frame == lib.starts_i32_np[stream.clip_id] + 3)


# ============================================================================
# 6. GPU-Direct MLX APIs & Real Metal Fast-Path Tests
# ============================================================================


def test_oracle_branch_mx_apis_parity_and_gpu_splicing() -> None:
    """Verify `observe_online_rollout_mx`, `inject_branch_starts_mx`, and `restore_branch_obs_hist_mx`."""
    lib = _make_synthetic_bones_lib(n_pairs=4, n_singletons=0, clip_len=120, seed=41)
    total_envs = 64
    H = 24

    mgr_np = OracleBranchManager(
        total_envs,
        branch_frac=0.35,
        capacity=1024,
        obs_hist=HIST,
        proprio_dim=PROPRIO_DIM,
        lead_min=5,
        lead_max=15,
        trail_len=32,
        carry_stride_prob=0.0,
        seed=7,
    )
    mgr_mx = OracleBranchManager(
        total_envs,
        branch_frac=0.35,
        capacity=1024,
        obs_hist=HIST,
        proprio_dim=PROPRIO_DIM,
        lead_min=5,
        lead_max=15,
        trail_len=32,
        carry_stride_prob=0.0,
        seed=7,
    )

    # Construct synthetic H=24 rollout in exact runner.py format (list of [W, ...] MLX arrays, bf16 flat hist)
    q_pre_l, v_pre_l, pa_pre_l, f_pre_l, f_post_l, hist_pre_l, hist_post_l = [], [], [], [], [], [], []
    term_np = np.zeros((H, total_envs), dtype=bool)
    done_np = np.zeros((H, total_envs), dtype=bool)

    base_f = int(lib.starts_i32_np[0])
    for k in range(H):
        qk = np.zeros((total_envs, G1_NQ), dtype=np.float32)
        qk[:, 2] = 0.78 + 0.001 * k
        qk[:, 6] = 1.0
        vk = np.full((total_envs, G1_NV), 0.01 * k, dtype=np.float32)
        pak = np.full((total_envs, G1_NU), 0.05 * k, dtype=np.float32)
        # Advance across a 50-frame bin boundary on step 10 for online lanes [20..25]
        fk = np.full((total_envs,), base_f + k, dtype=np.int32)
        fk_post = fk + 1
        fk[20:26] = base_f + 40 + k
        fk_post[20:26] = fk[20:26] + 1

        hk = np.zeros((total_envs, HIST, PROPRIO_DIM), dtype=np.float32)
        hk[:, -1, :] = float(k)  # last proprio encodes exact step k
        q_pre_l.append(mx.array(qk, dtype=mx.float32))
        v_pre_l.append(mx.array(vk, dtype=mx.float32))
        pa_pre_l.append(mx.array(pak, dtype=mx.float32))
        f_pre_l.append(mx.array(fk, dtype=mx.int32))
        f_post_l.append(mx.array(fk_post, dtype=mx.int32))
        hist_pre_l.append(mx.array(hk.reshape(total_envs, HIST * PROPRIO_DIM), dtype=mx.bfloat16))
        hist_post_l.append(mx.array(hk.reshape(total_envs, HIST * PROPRIO_DIM), dtype=mx.bfloat16))

    # Online lanes [0..7] fail at step 20; branch lane (w_online + 2) also fails (must be ignored!)
    term_np[20, :8] = True
    done_np[20, :8] = True
    term_np[20, mgr_mx.w_online + 2] = True
    done_np[20, mgr_mx.w_online + 2] = True
    term_mx = mx.array(term_np, dtype=mx.bool_)
    done_mx = mx.array(done_np, dtype=mx.bool_)

    # Empty pool inject_branch_starts_mx is a strict no-op
    q0_mx = mx.full((total_envs, G1_NQ), 1.0, dtype=mx.float32)
    v0_mx = mx.full((total_envs, G1_NV), 2.0, dtype=mx.float32)
    ws0_mx = mx.full((total_envs, G1_NV), 3.0, dtype=mx.float32)
    pa0_mx = mx.full((total_envs, G1_NU), 4.0, dtype=mx.float32)
    fr0_mx = mx.full((total_envs,), 99, dtype=mx.int32)
    ep0_mx = mx.full((total_envs,), 7, dtype=mx.int32)
    fresh0_mx = mx.ones((total_envs,), dtype=mx.uint8)
    hist0_mx = mx.full((total_envs, HIST * PROPRIO_DIM), -1.0, dtype=mx.bfloat16)
    fric0_mx = mx.full((total_envs,), 0.3, dtype=mx.float32)
    enc0_mx = mx.full((total_envs, G1_NU), 0.01, dtype=mx.float32)
    com0_mx = mx.full((total_envs, 3), 0.02, dtype=mx.float32)

    o_empty = mgr_mx.inject_branch_starts_mx(
        q0_mx, v0_mx, ws0_mx, pa0_mx, fr0_mx,
        ep_0=ep0_mx, fresh_0=fresh0_mx, hist_0=hist0_mx,
        fric_0=fric0_mx, enc_0=enc0_mx, com_0=com0_mx,
    )
    mx.eval(o_empty[4], o_empty[-1])
    assert not np.any(np.asarray(o_empty[-1], dtype=bool))
    assert np.all(np.asarray(o_empty[4], dtype=np.int32) == 99)

    # Compare observe_online_rollout_mx vs observe_online_rollout (exact parity!)
    c_mx = mgr_mx.observe_online_rollout_mx(
        q_pre_l, v_pre_l, pa_pre_l, f_pre_l, term_mx, done_mx,
        hist_pre_h=hist_pre_l,
        frame_post_h=f_post_l, q_post_h=q_pre_l, v_post_h=v_pre_l, pa_post_h=pa_pre_l,
        hist_post_h=hist_post_l, bones_lib=lib,
    )
    c_np = mgr_np.observe_online_rollout(
        [np.asarray(x, dtype=np.float32) for x in q_pre_l],
        [np.asarray(x, dtype=np.float32) for x in v_pre_l],
        [np.asarray(x, dtype=np.float32) for x in pa_pre_l],
        [np.asarray(x, dtype=np.int32) for x in f_pre_l],
        term_np, done_np,
        hist_pre_h=[np.asarray(x.astype(mx.float16)).reshape(total_envs, HIST, PROPRIO_DIM) for x in hist_pre_l],
        frame_post_h=[np.asarray(x, dtype=np.int32) for x in f_post_l],
        q_post_h=[np.asarray(x, dtype=np.float32) for x in q_pre_l],
        v_post_h=[np.asarray(x, dtype=np.float32) for x in v_pre_l],
        pa_post_h=[np.asarray(x, dtype=np.float32) for x in pa_pre_l],
        hist_post_h=[np.asarray(x.astype(mx.float16)).reshape(total_envs, HIST, PROPRIO_DIM) for x in hist_post_l],
        bones_lib=lib,
    )
    assert c_mx == c_np
    assert c_mx["hard_pushed"] == 8
    assert c_mx["easy_pushed"] == 6  # 6 online lanes crossed bin boundary at frame 50!

    # Exact bit-for-bit parity of hard partition frames & episode-clamped obs_hist!
    h_sl = slice(mgr_mx.pool.easy_capacity, mgr_mx.pool.easy_capacity + 8)
    assert np.array_equal(mgr_mx.pool.frame_idx[h_sl], mgr_np.pool.frame_idx[h_sl])
    assert np.allclose(
        mgr_mx.pool.obs_hist[h_sl].astype(np.float32),
        mgr_np.pool.obs_hist[h_sl].astype(np.float32),
        atol=1e-2,
    )

    # GPU-direct inject_branch_starts_mx + restore_branch_obs_hist_mx
    (
        q_o, v_o, ws_o, pa_o, fr_o,
        ep_o, fresh_o, hist_o, fric_o, enc_o, com_o, valid_br_mx,
    ) = mgr_mx.inject_branch_starts_mx(
        q0_mx, v0_mx, ws0_mx, pa0_mx, fr0_mx,
        ep_0=ep0_mx, fresh_0=fresh0_mx, hist_0=hist0_mx,
        fric_0=fric0_mx, enc_0=enc0_mx, com_0=com0_mx,
        rng=np.random.default_rng(13),
    )
    assert ep_o is not None and fresh_o is not None and hist_o is not None
    assert fric_o is not None and enc_o is not None and com_o is not None
    mx.eval(q_o, v_o, ws_o, pa_o, fr_o, ep_o, fresh_o, hist_o, fric_o, enc_o, com_o, valid_br_mx)
    w_on = mgr_mx.w_online
    assert valid_br_mx.shape == (mgr_mx.w_branch,) and np.all(np.asarray(valid_br_mx, dtype=bool))
    # Untouched online lanes [0..w_on-1]
    assert np.all(np.asarray(fr_o[:w_on], dtype=np.int32) == 99)
    assert np.all(np.asarray(fresh_o[:w_on], dtype=np.uint8) == 1)
    assert np.allclose(np.asarray(fric_o[:w_on], dtype=np.float32), 0.3)
    # Spliced branch lanes [w_on..]
    assert np.all(np.asarray(ws_o[w_on:], dtype=np.float32) == 0.0)
    assert np.all(np.asarray(ep_o[w_on:], dtype=np.int32) == 0)
    assert np.all(np.asarray(fresh_o[w_on:], dtype=np.uint8) == 0)
    assert np.allclose(np.asarray(fric_o[w_on:], dtype=np.float32), 1.0)
    assert np.all(np.asarray(enc_o[w_on:], dtype=np.float32) == 0.0)
    assert np.all(np.asarray(com_o[w_on:], dtype=np.float32) == 0.0)

    # Restore obs_hist into 2D bfloat16 hist_0 and aobs_0
    aobs0_mx = mx.full((total_envs, HIST * PROPRIO_DIM + 32), -5.0, dtype=mx.bfloat16)
    hist_r, aobs_r = mgr_mx.restore_branch_obs_hist_mx(mx.full_like(hist_o, -5.0), aobs0_mx)
    assert aobs_r is not None
    mx.eval(hist_r, aobs_r)
    ao_r_np = np.asarray(aobs_r.astype(mx.float32), dtype=np.float32)
    assert np.all(ao_r_np[:w_on, : HIST * PROPRIO_DIM] == -5.0)
    assert np.all(ao_r_np[w_on:, : HIST * PROPRIO_DIM] >= 0.0)
    assert np.all(ao_r_np[:, HIST * PROPRIO_DIM :] == -5.0)


def test_ema_stream_overwrite_bptt_starts_mx_and_gpu_metal_path() -> None:
    """Verify `RealPhysicsEMAStream` GPU-resident Metal mode & `overwrite_bptt_starts_mx`."""
    from mimicduo_metal.engine.sim import G1MetalSim
    from mimicduo_metal.engine.task_ops import G1MetalTaskOps
    from mimicduo_metal.train.runner import MetalExamEngineAdapter

    robot = G1RobotConst()
    lib = _make_synthetic_bones_lib(n_pairs=6, n_singletons=2, clip_len=120, seed=53)
    sim = G1MetalSim(
        num_worlds=32,
        substeps=4,
        dt=0.005,
        max_iterations=12,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        robot_const=robot,
    )
    task_ops = G1MetalTaskOps(sim=sim)
    adapter = MetalExamEngineAdapter(sim, task_ops, lib, floor_friction=1.0)

    stream = RealPhysicsEMAStream(
        lib,
        engine=adapter,
        robot=robot,
        width=32,
        steps_per_iter=2,
        burn_in_steps=6,
        start_iter=1800,
        frac=0.25,
        seed=0,
    )
    assert stream._gpu_mode is True

    actor = FlashSACActor(input_dim=stream.aobs_dim, action_dim=G1_NU, seed=3)
    obs_norm = FastRunningNorm(stream.aobs_dim)
    mx.eval(actor.parameters(), obs_norm.mean, obs_norm.inv_std)

    # Burn-in & step 100% on GPU
    elapsed = stream.burn_in(actor, obs_norm)
    assert elapsed >= 0.0
    assert stream.active is True
    assert stream.total_steps == 6
    stream.step(actor, obs_norm)
    assert stream.total_steps == 8

    # Lazy NumPy sync properties stay consistent
    assert np.all(np.isfinite(stream.q))
    assert np.all(np.isfinite(stream.qd))

    # GPU-direct overwrite_bptt_starts_mx with 2D bfloat16 hist & aobs (matching runner.py)
    W_bptt = 40
    rst_q = mx.full((W_bptt, G1_NQ), -2.0, dtype=mx.float32)
    rst_qd = mx.full((W_bptt, G1_NV), -2.0, dtype=mx.float32)
    rst_f = mx.full((W_bptt,), -1, dtype=mx.int32)
    rst_pa = mx.full((W_bptt, G1_NU), -2.0, dtype=mx.float32)
    rst_hist = mx.full((W_bptt, HIST * PROPRIO_DIM), -2.0, dtype=mx.bfloat16)
    rst_fresh = mx.full((W_bptt,), 9, dtype=mx.uint8)
    rst_ws = mx.full((W_bptt, G1_NV), -2.0, dtype=mx.float32)
    rst_ep = mx.full((W_bptt,), 5, dtype=mx.int32)
    rst_fric = mx.full((W_bptt,), 0.3, dtype=mx.float32)
    rst_enc = mx.full((W_bptt, G1_NU), 0.01, dtype=mx.float32)
    rst_com = mx.full((W_bptt, 3), 0.02, dtype=mx.float32)
    rst_aobs = mx.full((W_bptt, stream.aobs_dim), -2.0, dtype=mx.bfloat16)

    (
        oq, oqd, ofr, opa, oh, ofresh,
        ows, oep, ofric, oenc, ocom, oao, ema_mask,
    ) = stream.overwrite_bptt_starts_mx(
        0.25, rst_q, rst_qd, rst_f, rst_pa, rst_hist, rst_fresh,
        horizon=24, rst_ws=rst_ws, rst_ep=rst_ep, rst_fric=rst_fric,
        rst_enc=rst_enc, rst_com=rst_com, rst_aobs=rst_aobs,
        require_active=True, rng=np.random.default_rng(11),
    )
    assert ows is not None and oep is not None and ofric is not None
    assert oenc is not None and ocom is not None and oao is not None
    mx.eval(oq, oqd, ofr, opa, oh, ofresh, ows, oep, ofric, oenc, ocom, oao, ema_mask)

    m_np = np.asarray(ema_mask, dtype=bool)
    assert int(np.sum(m_np)) == 10
    assert not np.any(m_np[:30]) and np.all(m_np[30:])
    assert oh.shape == (W_bptt, HIST * PROPRIO_DIM) and oh.dtype == mx.bfloat16
    assert oao.shape == (W_bptt, stream.aobs_dim) and oao.dtype == mx.bfloat16
    assert np.all(np.asarray(ofr[:30], dtype=np.int32) == -1)
    assert np.all(np.asarray(oep[:30], dtype=np.int32) == 5)
    assert np.all(np.asarray(oep[30:], dtype=np.int32) == 0)
    assert np.allclose(np.asarray(ofric[30:], dtype=np.float32), 1.0)
    assert np.all(np.asarray(oenc[30:], dtype=np.float32) == 0.0)
    assert np.all(np.asarray(ocom[30:], dtype=np.float32) == 0.0)
    assert np.all(np.isfinite(np.asarray(oq[30:], dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(oao[30:].astype(mx.float32), dtype=np.float32)))

    # Snapshot / restore round-trip on GPU mode
    snap = stream.snapshot_state()
    stream.reset_all()
    stream.restore_state(snap)
    assert stream.total_steps == 8
    assert np.array_equal(stream.frame, snap["frame"])


def test_bones_fast_exam_gpu_metal_fast_path() -> None:
    """Verify GPU-resident `BonesFastExam` with real Metal `k_exam_step_bf16` + carry/oracle harvesting."""
    from mimicduo_metal.engine.sim import G1MetalSim
    from mimicduo_metal.engine.task_ops import G1MetalTaskOps
    from mimicduo_metal.train.runner import MetalExamEngineAdapter

    robot = G1RobotConst()
    lib = _make_synthetic_bones_lib(n_pairs=6, n_singletons=2, clip_len=65, seed=67)
    sim = G1MetalSim(
        num_worlds=32,
        substeps=4,
        dt=0.005,
        max_iterations=12,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        robot_const=robot,
    )
    task_ops = G1MetalTaskOps(sim=sim)
    adapter = MetalExamEngineAdapter(sim, task_ops, lib, floor_friction=1.0)

    actor = FlashSACActor(input_dim=1704, action_dim=G1_NU, seed=5)
    obs_norm = FastRunningNorm(1704)
    mx.eval(actor.parameters(), obs_norm.mean, obs_norm.inv_std)

    carry_bank = RealPhysicsCarryBank(slots=1024, obs_hist_len=HIST, proprio_dim=PROPRIO_DIM)
    oracle_pool = OracleStatePool(capacity=512, obs_hist=HIST, proprio_dim=PROPRIO_DIM)

    exam_gpu = BonesFastExam(
        lib,
        adapter,
        robot=robot,
        width=16,
        incremental=True,
        first_frac=0.5,
        refill_every=4,
        body_every=2,
        track_ori_bad=True,
        compute_dtype=mx.bfloat16,
        seed=0,
    )
    assert exam_gpu._gpu_mode is True

    # Run 2 rounds to hit 100% coverage with carry_bank + oracle_pool + track_ori_bad
    for r in range(2):
        res = exam_gpu.run_exam(actor, obs_norm, carry_bank=carry_bank, oracle_pool=oracle_pool)
        assert res["exam_round"] == r
        assert res["steps"] > 0
        assert np.all(np.isfinite(res["bin_peak"]))
        assert np.all((res["bin_peak"] >= 0.0) & (res["bin_peak"] <= 1.0))
        assert np.all((res["clip_risk"] >= 0.0) & (res["clip_risk"] <= 1.0))
        assert np.all(res["clip_body_peak"] >= 0.0)
        assert np.all(res["clip_ori_bad_steps"] >= 0)

    assert res["cumulative_unique_coverage"] == lib.n_clips

    # Verify numerical parity between GPU-resident FP32 fast path and generic protocol fallback
    ref_tbl_mx = mx.array(lib.ref_mm)

    class _InMemMetalAdapter(MetalExamEngineAdapter):
        def bones_materialize(self, frames, *, goal_steps=8, goal_offsets=None):
            goffs = self._get_goal_offsets_mx(goal_offsets)
            res = self.task_ops.bones_materialize_ref(
                self.ref_last, frames.astype(mx.int32), ref_table=ref_tbl_mx,
                goal_offsets=goffs, goal_steps=int(goal_steps),
                out_qpos=True, out_qvel=True, out_bpos=True, out_bquat=True,
                out_blin=True, out_bang=True, out_goal_f32=(int(goal_steps) > 0),
            )
            return {
                "qpos": res.qpos, "qvel": res.qvel, "body_pos": res.bpos,
                "body_quat": res.bquat, "body_lin_vel": res.blin,
                "body_ang_vel": res.bang, "goal": res.goal_f32,
            }

        def pi_body_fwd(self, aobs, frames, *, prop_off, pi_off, skip_mask=None):
            skip_u8 = skip_mask.astype(mx.uint8) if skip_mask is not None else None
            return self.task_ops.pi_body_fwd(
                aobs, frames.astype(mx.int32), self.ref_last,
                prop_off=int(prop_off), pi_off=int(pi_off),
                ref_primary=ref_tbl_mx, skip_mask=skip_u8,
            )

    inmem_adapter = _InMemMetalAdapter(sim, task_ops, lib, floor_friction=1.0)
    exam_gpu_f32 = BonesFastExam(
        lib, inmem_adapter, robot=robot, width=16, incremental=False, refill_every=4, body_every=2,
        compute_dtype=mx.float32, seed=0,
    )
    exam_cpu_f32 = BonesFastExam(
        lib, inmem_adapter, robot=robot, width=16, incremental=False, refill_every=4, body_every=2,
        compute_dtype=mx.float32, seed=0,
    )
    exam_cpu_f32._gpu_mode = False

    r_gpu = exam_gpu_f32.run_exam(actor, obs_norm)
    r_cpu = exam_cpu_f32.run_exam(actor, obs_norm)
    ff_diff = np.abs(r_gpu["fail_frame"] - r_cpu["fail_frame"])
    assert np.all(ff_diff <= 1), f"fail_frame diff > 1: {ff_diff}"
    assert int(np.sum(ff_diff == 0)) >= lib.n_clips - 1
    assert np.allclose(r_gpu["clip_risk"], r_cpu["clip_risk"], atol=1e-3)
    same_ff = ff_diff == 0
    assert np.allclose(r_gpu["clip_body_peak"][same_ff], r_cpu["clip_body_peak"][same_ff], atol=1e-3)
    assert np.allclose(r_gpu["bin_peak"], r_cpu["bin_peak"], atol=1e-3)


def test_failure_curriculum_lazy_gpu_hist_and_near_miss_parity() -> None:
    """Verify `observe_rollout` with GPU `hist_post_mx_list` + `near_v_h` matches eager NumPy bit-for-bit."""
    from mimicduo_metal.curriculum.failure_curriculum import NEAR_MISS_START
    from mimicduo_metal.data.constants import TERM_HEIGHT, TERM_TILT

    lib = _make_synthetic_bones_lib(n_pairs=4, n_singletons=0, clip_len=120, seed=99)
    H, W = 6, 16
    rng = np.random.default_rng(1234)

    f_pre = np.zeros((H, W), dtype=np.int32)
    f_post = np.zeros((H, W), dtype=np.int32)
    for e in range(W):
        c = e % lib.n_clips
        base_f = int(lib.starts_i32_np[c]) + 47  # crosses bin boundary at +50!
        for k in range(H):
            f_pre[k, e] = base_f + k
            f_post[k, e] = base_f + k + 1

    q_post = rng.normal(size=(H, W, G1_NQ)).astype(np.float32) * 0.1
    q_post[:, :, 2] = 0.79 + rng.uniform(-0.2, 0.2, size=(H, W)).astype(np.float32)
    q_post[:, :, 6] = 1.0
    v_post = rng.normal(size=(H, W, G1_NV)).astype(np.float32) * 0.1
    pa_post = rng.normal(size=(H, W, G1_NU)).astype(np.float32) * 0.1
    ref_q = q_post.copy()
    ref_q[:, :, 2] += rng.uniform(-0.18, 0.18, size=(H, W)).astype(np.float32)
    rew_pure = rng.uniform(0.0, 0.1, size=(H, W)).astype(np.float32)
    term = np.zeros((H, W), dtype=bool)
    term[4, 2] = True
    done = term.copy()
    hist_post = rng.normal(size=(H, W, HIST, PROPRIO_DIM)).astype(np.float16)

    rst_fs = np.ones((W,), dtype=bool)
    rst_rv = np.full((W,), -1, dtype=np.int32)
    rst_rev = np.full((W,), -1, dtype=np.int32)
    rst_rev_l = np.zeros((W,), dtype=np.int32)
    rst_mep = np.full((W,), 100, dtype=np.int32)

    fc_eager = BonesFailureCurriculum(lib, W, 100, use_carried_states=True, carry_obs_hist_len=HIST, seed=7)
    fc_lazy = BonesFailureCurriculum(lib, W, 100, use_carried_states=True, carry_obs_hist_len=HIST, seed=7)
    mep_e = np.full((W,), 100, dtype=np.int32)
    mep_l = np.full((W,), 100, dtype=np.int32)

    fc_eager.observe_rollout(
        f_pre, f_post, q_post, v_post, pa_post, ref_q, rew_pure, term, done,
        mep_e, rst_fs, rst_rv, rst_rev, rst_rev_l, rst_mep, hist_post_h=hist_post,
    )

    dz = np.abs(ref_q[:, :, 2] - q_post[:, :, 2])
    rzz_sim = 1.0 - 2.0 * (q_post[:, :, 3] ** 2 + q_post[:, :, 4] ** 2)
    rzz_ref = 1.0 - 2.0 * (ref_q[:, :, 3] ** 2 + ref_q[:, :, 4] ** 2)
    margin = np.maximum(dz * (1.0 / TERM_HEIGHT), np.abs(rzz_ref - rzz_sim) * (1.0 / TERM_TILT))
    near_v = np.clip((margin - NEAR_MISS_START) / (1.0 - NEAR_MISS_START), 0.0, 1.0).astype(np.float32)

    q_list = [mx.array(q_post[k]) for k in range(H)]
    v_list = [mx.array(v_post[k]) for k in range(H)]
    pa_list = [mx.array(pa_post[k]) for k in range(H)]
    h_list = [mx.array(hist_post[k].reshape(W, HIST * PROPRIO_DIM), dtype=mx.float16) for k in range(H)]
    mx.eval(*q_list, *v_list, *pa_list, *h_list)

    fc_lazy.observe_rollout(
        f_pre, f_post, q_list, v_list, pa_list, None, rew_pure, term, done,
        mep_l, rst_fs, rst_rv, rst_rev, rst_rev_l, rst_mep,
        hist_post_mx_list=h_list, near_v_h=near_v,
    )

    assert fc_eager.carry_bank is not None and fc_lazy.carry_bank is not None
    assert fc_eager.carry_bank.count_occupied() > 0
    assert fc_eager.carry_bank.count_occupied() == fc_lazy.carry_bank.count_occupied()
    assert np.array_equal(fc_eager.carry_bank.frame_i32, fc_lazy.carry_bank.frame_i32)
    assert np.array_equal(fc_eager.carry_bank.bin_i32, fc_lazy.carry_bank.bin_i32)
    assert np.array_equal(fc_eager.carry_bank.p_f32, fc_lazy.carry_bank.p_f32)
    assert np.array_equal(fc_eager.carry_bank.state_f16, fc_lazy.carry_bank.state_f16)
    assert fc_eager.carry_bank.obs_hist_f16 is not None and fc_lazy.carry_bank.obs_hist_f16 is not None
    assert np.array_equal(fc_eager.carry_bank.obs_hist_f16, fc_lazy.carry_bank.obs_hist_f16)
    assert np.allclose(fc_eager.near, fc_lazy.near, atol=1e-6)
    assert np.allclose(fc_eager.visits, fc_lazy.visits, atol=1e-6)
    assert np.allclose(fc_eager.failures, fc_lazy.failures, atol=1e-6)


def test_observe_rollout_vectorized_exact_parity_vs_sequential() -> None:
    """Verify vectorized `observe_rollout` matches exact step-by-step sequential semantics across multi-rollout edge cases."""
    from mimicduo_metal.curriculum.failure_curriculum import FALLS_TO_JOIN

    lib = _make_synthetic_bones_lib(n_pairs=12, n_singletons=2, clip_len=150, seed=314)
    W, H = 64, 24
    rng = np.random.default_rng(2027)

    fc_vec = BonesFailureCurriculum(lib, W, 500, use_carried_states=True, carry_obs_hist_len=HIST, clusters=16, kmeans_iters=3, seed=5)
    fc_ref = BonesFailureCurriculum(lib, W, 500, use_carried_states=True, carry_obs_hist_len=HIST, clusters=16, kmeans_iters=3, seed=5)

    # Seed identical non-trivial initial per-env states (including active reverse bisection targets!)
    init_fs = rng.random(W) < 0.6
    init_rev_t = np.full((W,), -1, dtype=np.int32)
    init_rev_l = np.zeros((W,), dtype=np.int32)
    # Assign 12 envs to reverse bisection (with duplicate target bins to test ordering!)
    rev_targets = (lib.clip_bin_offset_i32_np[np.arange(6)] + 2).astype(np.int32)
    init_rev_t[:12] = np.repeat(rev_targets, 2)
    init_rev_l[:12] = np.tile(np.array([2, 1], dtype=np.int32), 6)

    for fc in (fc_vec, fc_ref):
        fc.env_from_start[:] = init_fs
        fc.env_rev_target[:] = init_rev_t
        fc.env_rev_lead[:] = init_rev_l

    mep_vec = np.full((W,), 500, dtype=np.int32)
    mep_ref = np.full((W,), 500, dtype=np.int32)

    def _ref_observe_rollout_seq(
        fc: BonesFailureCurriculum,
        f_pre: np.ndarray,
        f_post: np.ndarray,
        q_post: np.ndarray,
        v_post: np.ndarray,
        pa_post: np.ndarray,
        hist_post_bf16_f32: np.ndarray,
        rew_pure: np.ndarray,
        term: np.ndarray,
        done: np.ndarray,
        near_v: np.ndarray,
        max_ep_per_env: np.ndarray,
        rst_fs: np.ndarray,
        rst_rv: np.ndarray,
        rst_rev: np.ndarray,
        rst_rev_l: np.ndarray,
        rst_mep: np.ndarray,
    ) -> None:
        dec_h = float(fc.decay_per_step ** H)
        fc.failures *= dec_h
        fc.visits *= dec_h
        fc.deficits *= dec_h
        fc.near *= dec_h
        fc.sim_failures *= dec_h
        fc.fs_visits *= dec_h
        fc.fs_failures *= dec_h
        ret_sum = np.zeros((fc.n_bins,), dtype=np.float32)
        ret_cnt = np.zeros((fc.n_bins,), dtype=np.float32)
        fell_cnt = np.zeros((fc.n_bins,), dtype=np.float32)
        cid_tbl = lib.clip_id_i32_np
        starts_tbl = lib.starts_i32_np
        cend_tbl = lib.clip_end_i32_np
        cboff_tbl = lib.clip_bin_offset_i32_np
        last_tbl = lib.last_i32_np
        top_lead = fc.reverse_max_lead + 1
        inv_bin = 1.0 / float(BIN_SIZE)
        inv_max_rew = 1.0 / float(MAX_REWARD)
        ck_l, ce_l, cf_l, cb_l = [], [], [], []
        for k in range(H):
            fk_pre, fk_post = f_pre[k], f_post[k]
            tk, dk, rew_k = term[k], done[k], rew_pure[k]
            c_pre = cid_tbl[fk_pre]
            c_post = cid_tbl[fk_post]
            b_pre = cboff_tbl[c_pre] + (fk_pre - starts_tbl[c_pre]) // BIN_SIZE
            b_post = cboff_tbl[c_post] + (fk_post - starts_tbl[c_post]) // BIN_SIZE
            rev_act = fc.env_rev_target >= 0
            if np.any(rev_act):
                idx_ra = np.flatnonzero(rev_act)
                t_c = fc.env_rev_target[idx_ra]
                t_clip = fc.bin_clip[t_c]
                t_pass_f = np.minimum(fc.bin_start[t_c] + BIN_SIZE, cend_tbl[t_clip])
                passed = (fk_post[idx_ra] >= t_pass_f) & (~tk[idx_ra])
                failed = tk[idx_ra] & (~passed)
                if np.any(passed):
                    p_ids = idx_ra[passed]
                    tp = fc.env_rev_target[p_ids]
                    lp = fc.env_rev_lead[p_ids]
                    room = tp - cboff_tbl[fc.bin_clip[tp]]
                    lo_p = np.maximum(fc.lo[tp], lp)
                    hi_cur = np.minimum(fc.hi[tp], top_lead)
                    hi_p = np.where(hi_cur <= lo_p, np.where(lp >= room, lo_p + 1, top_lead), hi_cur)
                    fc.lo[tp] = lo_p
                    fc.hi[tp] = hi_p
                    fc.env_rev_target[p_ids] = -1
                if np.any(failed):
                    f_ids = idx_ra[failed]
                    tf = fc.env_rev_target[f_ids]
                    lf = fc.env_rev_lead[f_ids]
                    hi_f = np.minimum(np.minimum(fc.hi[tf], top_lead), lf)
                    lo_cur = fc.lo[tf]
                    lo_f = np.where(lo_cur >= hi_f, hi_f - 1, lo_cur)
                    fc.lo[tf] = lo_f
                    fc.hi[tf] = hi_f
                    fc.env_rev_target[f_ids] = -1
            cap = fc.env_from_start & (b_post != b_pre) & (~tk) & (~dk) & (fk_post < last_tbl[fk_post])
            if np.any(cap):
                cap_e = np.flatnonzero(cap).astype(np.int64)
                ck_l.append(np.full((cap_e.size,), k, dtype=np.int64))
                ce_l.append(cap_e)
                cf_l.append(fk_post[cap_e])
                cb_l.append(b_post[cap_e])
            norm_r = np.clip(rew_k * inv_max_rew, 0.0, 1.0)
            def_v = np.clip(1.0 - rew_k * inv_max_rew, 0.0, 1.0)
            np.add.at(fc.visits, b_post, 1.0)
            np.add.at(fc.flag_visits, b_post, 1.0)
            np.add.at(fc.deficits, b_post, def_v)
            np.add.at(ret_cnt, b_post, 1.0)
            not_hard = ~tk
            if np.any(not_hard):
                b_nh = b_post[not_hard]
                np.add.at(ret_sum, b_nh, norm_r[not_hard])
                np.add.at(fc.rv_safe, b_nh, inv_bin)
                m_near = not_hard & (near_v[k] > 0.0)
                if np.any(m_near):
                    np.add.at(fc.near, b_post[m_near], near_v[k][m_near])
            if np.any(tk):
                b_h = b_post[tk]
                np.add.at(fc.failures, b_h, 1.0)
                np.add.at(fc.sim_failures, b_h, 1.0)
                np.add.at(fc.rv_falls, b_h, 1.0)
                np.add.at(fell_cnt, b_h, 1.0)
            if np.any(fc.env_from_start):
                np.add.at(fc.fs_visits, b_post[fc.env_from_start], 1.0)
                fs_hard = tk & fc.env_from_start
                if np.any(fs_hard):
                    np.add.at(fc.fs_failures, b_post[fs_hard], 1.0)
            if np.any(dk):
                fc.env_from_start[dk] = rst_fs[dk]
                fc.env_rv_target[dk] = rst_rv[dk]
                fc.env_rev_target[dk] = rst_rev[dk]
                fc.env_rev_lead[dk] = rst_rev_l[dk]
                max_ep_per_env[dk] = rst_mep[dk]
        if fc.carry_bank is not None and ck_l:
            ak = np.concatenate(ck_l); ae = np.concatenate(ce_l)
            af = np.concatenate(cf_l); ab = np.concatenate(cb_l)
            fc.carry_bank.write_batch(q_post[ak, ae], v_post[ak, ae], pa_post[ak, ae], af, ab, None, obs_hist=hist_post_bf16_f32[ak, ae])
        has_r = ret_cnt > 0.0
        if np.any(has_r):
            fc.bin_return_stat[has_r] = 0.9 * fc.bin_return_stat[has_r] + 0.1 * (ret_sum[has_r] / ret_cnt[has_r])
        fell = fell_cnt > 0.0
        fc.rv_safe[fell] = 0.0
        falls_tw = fc.rv_falls[fc.mirror_bin]
        join = (((fc.rv_falls >= FALLS_TO_JOIN) | ((fc.mirror_has > 0.0) & (falls_tw >= FALLS_TO_JOIN))) & (~fc.rv_member) & fc.nonempty)
        if np.any(join):
            fc.rv_member[join] = True; fc.rv_safe[join] = 0.0; fc.rv_level[join] = 1.0
        fc.rv_level[fell & fc.rv_member] = 1.0
        up = fc.rv_member & (fc.rv_safe >= (1.0 - 1.0e-4))
        if np.any(up):
            fc.rv_level[up] = np.minimum(fc.rv_level[up] + 1.0, float(fc.rv_levels))
            fc.rv_safe[up] = np.maximum(fc.rv_safe[up] - 1.0, 0.0)

    # Run 4 consecutive H=24 rollouts exercising multi-reset, bin crossings, twin joins, & pending-up promotion
    for r_i in range(4):
        cids = rng.integers(0, lib.n_clips, size=W)
        # Force many envs near bin boundaries (offset 42..55 and 92..105) + some in the exact same bin for high rv_safe!
        base_off = rng.integers(38, 115, size=W)
        base_off[:10] = 45
        cids[:10] = 0  # 10 envs in same bin -> >200 safe visits in 1 rollout -> tests pending_up!
        f_pre = np.zeros((H, W), dtype=np.int32)
        f_post = np.zeros((H, W), dtype=np.int32)
        term = rng.random((H, W)) < 0.05
        done = term | (rng.random((H, W)) < 0.05)  # multiple resets per env!
        rst_fs = rng.random(W) < 0.5
        rst_rv = np.where(rng.random(W) < 0.2, rng.integers(0, lib.n_bins, size=W), -1).astype(np.int32)
        rst_rev = np.where(rng.random(W) < 0.15, rng.choice(rev_targets, size=W), -1).astype(np.int32)
        rst_rev_l = rng.integers(0, 4, size=W, dtype=np.int32)
        rst_mep = rng.integers(100, 500, size=W, dtype=np.int32)
        rst_f = (lib.starts_i32_np[rng.integers(0, lib.n_clips, size=W)] + rng.integers(0, 80, size=W)).astype(np.int32)

        cur_f = (lib.starts_i32_np[cids] + base_off).astype(np.int32)
        for k in range(H):
            f_pre[k] = cur_f
            f_post[k] = np.minimum(cur_f + 1, lib.last_i32_np[cur_f])
            cur_f = np.where(done[k], rst_f, f_post[k])

        rew_pure = rng.uniform(-0.02, 0.30, size=(H, W)).astype(np.float32)
        near_v = np.where(rng.random((H, W)) < 0.3, rng.uniform(0.0, 1.0, size=(H, W)), 0.0).astype(np.float32)
        q_post = rng.normal(size=(H, W, G1_NQ)).astype(np.float32) * 0.2
        v_post = rng.normal(size=(H, W, G1_NV)).astype(np.float32) * 0.2
        pa_post = rng.normal(size=(H, W, G1_NU)).astype(np.float32) * 0.2
        h_bf16_list = [mx.array(rng.normal(size=(W, HIST * PROPRIO_DIM)).astype(np.float32), dtype=mx.bfloat16) for _ in range(H)]
        q_mx_list = [mx.array(q_post[k]) for k in range(H)]
        v_mx_list = [mx.array(v_post[k]) for k in range(H)]
        pa_mx_list = [mx.array(pa_post[k]) for k in range(H)]
        mx.eval(*h_bf16_list, *q_mx_list, *v_mx_list, *pa_mx_list)
        h_bf16_as_f32 = np.stack([np.asarray(x.astype(mx.float32)) for x in h_bf16_list], axis=0)

        fc_vec.observe_rollout(
            f_pre, f_post, q_mx_list, v_mx_list, pa_mx_list, None,
            rew_pure, term, done, mep_vec,
            rst_fs, rst_rv, rst_rev, rst_rev_l, rst_mep,
            hist_post_mx_list=h_bf16_list, near_v_h=near_v,
        )
        _ref_observe_rollout_seq(
            fc_ref, f_pre, f_post, q_post, v_post, pa_post, h_bf16_as_f32,
            rew_pure, term, done, near_v, mep_ref,
            rst_fs, rst_rv, rst_rev, rst_rev_l, rst_mep,
        )

        # Also exercise observe_exam graduation after rollout 1 to test _rv_dirty_full_scan!
        if r_i == 1:
            bp = np.zeros((lib.n_bins,), dtype=np.float32)
            cr = np.zeros((lib.n_clips,), dtype=np.float32)
            cb = np.zeros((lib.n_clips,), dtype=np.float32)
            pf = lib.starts_i32_np.astype(np.int64) + 10
            swept = np.zeros((lib.n_clips,), dtype=bool)
            swept[::2] = True  # only sweep half of mirror pairs!
            fc_vec.observe_exam(bp, cr, cb, pf, swept_this_round=swept, auto_trigger_stage2=False)
            fc_ref.observe_exam(bp, cr, cb, pf, swept_this_round=swept, auto_trigger_stage2=False)

        for attr in ("failures", "visits", "flag_visits", "deficits", "near", "sim_failures",
                     "fs_visits", "fs_failures", "bin_return_stat", "rv_falls", "rv_safe", "rv_level"):
            a_v = getattr(fc_vec, attr)
            a_r = getattr(fc_ref, attr)
            assert np.allclose(a_v, a_r, atol=1e-5, rtol=1e-5), f"rollout {r_i} mismatch on {attr}: max_abs={np.max(np.abs(a_v - a_r)):.3e}"
        for attr in ("rv_member", "lo", "hi", "env_from_start", "env_rv_target", "env_rev_target", "env_rev_lead"):
            assert np.array_equal(getattr(fc_vec, attr), getattr(fc_ref, attr)), f"rollout {r_i} exact mismatch on {attr}"
        assert np.array_equal(mep_vec, mep_ref)
        assert fc_vec.carry_bank is not None and fc_ref.carry_bank is not None
        assert np.array_equal(fc_vec.carry_bank.frame_i32, fc_ref.carry_bank.frame_i32)
        assert np.array_equal(fc_vec.carry_bank.bin_i32, fc_ref.carry_bank.bin_i32)
        assert np.array_equal(fc_vec.carry_bank.p_f32, fc_ref.carry_bank.p_f32)
        assert np.array_equal(fc_vec.carry_bank.state_f16, fc_ref.carry_bank.state_f16)
        assert fc_vec.carry_bank.obs_hist_f16 is not None and fc_ref.carry_bank.obs_hist_f16 is not None
        assert np.array_equal(fc_vec.carry_bank.obs_hist_f16, fc_ref.carry_bank.obs_hist_f16)
