"""Real-Physics Incremental Full-Library Exam (``BonesFastExam``) in Pure Apple MLX + NumPy.

Sweeps BONES-SEED clips in real rigid-body physics (4x5ms, zero noise, nominal friction, frame 0)
using mirror-paired shard groups (``build_mirror_clip_groups`` — zero split ``_M`` pairs!),
incremental margin-filtered re-examination, exact ``swept_this_round`` coverage masks, anchored
14-body RMS error tracking, opt-in SO(3) root orientation exceedance tracking, and direct
harvesting into ``RealPhysicsCarryBank`` & ``OracleStatePool``.

When backed by a Metal GPU engine (``G1MetalSim`` + ``G1MetalTaskOps``), all active exam state
buffers (``q_cur, v_cur, ws_cur, pa_cur, f_cur, end_cur, b_cur, active, aobs_bf16, speak,
sdanger, sbody, spf, sff, bin_peak``) stay 100% resident on MLX GPU, the deterministic actor +
``FastRunningNorm`` forward pass is compiled with ``mx.compile``, physics + bookkeeping dispatch
to ``bones_act_to_ctrl`` + ``step_kin_bm_fwd``/``forward_step`` + ``k_exam_step_{bf16,f32}`` +
``pi_body_fwd`` with ZERO per-step ``[W, 1704]`` CPU copies, and ``carry_bank`` / ``oracle_pool``
harvesting reads back only the tiny subset of crossing/failing slots every ``refill_every`` steps.

Canonical frozen MimicDuo paper recipe defaults (``configs/train.sh``):
  - ``exam_width = 16384``
  - ``exam_incremental = True``
  - ``exam_first_frac = 0.25`` (4 initial mirror-paired shards -> 100% coverage in 4 rounds)
  - ``exam_near_thresh = 0.35``
  - ``exam_rot_period = 8``
  - ``exam_start_iter = 2000``
  - ``exam_every_iters = 1800``
  - ``exam_every_iters_stage2 = 1500``

Engine-agnostic via ``ExamEngineProtocol`` matching Metal kernels (``forward_step``,
``bones_materialize``, ``bm_obs_rew_fwd``, ``pi_body_fwd``, and optional fused ``exam_step``).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import mlx.core as mx
import numpy as np

from mimicduo_metal.curriculum.ema_stream import (
    DEFAULT_GOAL_OFFSETS,
    EMAStreamEngineProtocol,
    _apply_pi_body_into,
    _make_compiled_det_actor,
    _mx_to_np_safe,
    _resolve_metal_backend,
)
from mimicduo_metal.curriculum.failure_curriculum import (
    COS_HALF_STRICT_ORI,
    KD_OVER_KP_G1,
    RealPhysicsCarryBank,
)
from mimicduo_metal.curriculum.oracle_branch import OracleStatePool
from mimicduo_metal.data.bones_motion import build_mirror_clip_groups
from mimicduo_metal.data.constants import (
    BIN_SIZE,
    BM_GOAL_STEPS,
    BM_LINK_IDX,
    BM_NUM_BODIES,
    BM_PI_BODY_DIM,
    G1_NQ,
    G1_NU,
    G1_NV,
    GOAL_FRAME_DIM,
    HIST,
    PROPRIO_DIM,
    TERM_HEIGHT,
    TERM_TILT,
    G1RobotConst,
)

__all__ = [
    "BonesFastExam",
    "ExamEngineProtocol",
]


@runtime_checkable
class ExamEngineProtocol(EMAStreamEngineProtocol, Protocol):
    """Duck-typed Metal physics engine interface required by ``BonesFastExam``.

    Extends ``EMAStreamEngineProtocol`` (``bones_materialize``, ``forward_step``,
    ``bm_obs_rew_fwd``, ``pi_body_fwd``). When an implementation also exposes a Metal GPU
    backend (``sim`` + ``task_ops`` with ``exam_step``), ``BonesFastExam`` automatically runs
    its 100% GPU-resident fast path.
    """

    pass


def _anchored_body_rms_err_np(
    q_sim: np.ndarray,
    xpos_14: np.ndarray,
    ref_qpos: np.ndarray,
    ref_bpos_14: np.ndarray,
) -> np.ndarray:
    """Exact anchored 14-body RMS position error [m] matching ``k_exam_step`` & MimicDuo."""
    p = q_sim[:, 0:3]
    rp = ref_qpos[:, 0:3]

    qx, qy, qz, qw = q_sim[:, 3], q_sim[:, 4], q_sim[:, 5], q_sim[:, 6]
    fx = 1.0 - 2.0 * (qy * qy + qz * qz)
    fy = 2.0 * (qx * qy + qw * qz)
    inv_n1 = 1.0 / np.sqrt(fx * fx + fy * fy + 1.0e-9)
    c1, s1 = fx * inv_n1, fy * inv_n1

    rqx, rqy, rqz, rqw = ref_qpos[:, 3], ref_qpos[:, 4], ref_qpos[:, 5], ref_qpos[:, 6]
    rfx = 1.0 - 2.0 * (rqy * rqy + rqz * rqz)
    rfy = 2.0 * (rqx * rqy + rqw * rqz)
    inv_n2 = 1.0 / np.sqrt(rfx * rfx + rfy * rfy + 1.0e-9)
    c2, s2 = rfx * inv_n2, rfy * inv_n2

    cd = c1 * c2 + s1 * s2
    sd = s1 * c2 - c1 * s2

    rel = ref_bpos_14 - rp[:, None, :]  # [W, 14, 3]
    rx = cd[:, None] * rel[..., 0] - sd[:, None] * rel[..., 1] + p[:, 0:1]
    ry = sd[:, None] * rel[..., 0] + cd[:, None] * rel[..., 1] + p[:, 1:2]
    rz = rel[..., 2] + rp[:, 2:3]
    ex = rx - xpos_14[..., 0]
    ey = ry - xpos_14[..., 1]
    ez = rz - xpos_14[..., 2]
    return np.sqrt(np.mean(ex * ex + ey * ey + ez * ez, axis=-1)).astype(np.float32)


class BonesFastExam:
    """Real-physics incremental full-library exam for MimicDuo-Metal (pure MLX + NumPy)."""

    def __init__(
        self,
        bones_lib: Any,
        engine: ExamEngineProtocol | Any,
        *,
        robot: G1RobotConst | None = None,
        # Canonical frozen `train.sh` settings
        width: int = 16384,
        incremental: bool = True,
        first_frac: float = 0.25,
        near_thresh: float = 0.35,
        rot_period: int = 8,
        exam_start_iter: int = 2000,
        exam_every_iters: int = 1800,
        exam_every_iters_stage2: int = 1500,
        reexam_include_mirror: bool = True,
        # Physics & observation config
        floor_friction: float = 1.0,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_prior_rho: float = 0.0,
        obs_hist: int = HIST,
        goal_steps: int = BM_GOAL_STEPS,
        goal_offsets: Sequence[int] | None = DEFAULT_GOAL_OFFSETS,
        use_pi_body: bool = True,
        refill_every: int = 8,
        body_every: int = 4,
        segment: int = 0,
        runup: int = 0,
        track_ori_bad: bool = False,
        compute_dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
    ) -> None:
        self.lib = bones_lib
        self.engine = engine
        self.robot = robot if robot is not None else (getattr(engine, "robot", None) or G1RobotConst())

        self.width = max(int(width), 1)
        self.incremental = bool(incremental)
        self.first_frac = float(min(max(first_frac, 0.05), 1.0))
        self.first_k_slices = 1 if self.first_frac >= 0.999 else max(2, int(round(1.0 / self.first_frac)))
        self.near_thresh = float(near_thresh)
        self.rot_period = max(int(rot_period), 1)
        self.exam_start_iter = int(exam_start_iter)
        self.exam_every_iters = int(exam_every_iters)
        self.exam_every_iters_stage2 = int(exam_every_iters_stage2)
        self.reexam_include_mirror = bool(reexam_include_mirror)

        self.floor_friction = float(floor_friction)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_prior_rho = float(action_prior_rho)
        self.obs_hist = int(obs_hist)
        self.goal_steps = int(goal_steps)
        self.goal_offsets: tuple[int, ...] | None = tuple(int(o) for o in goal_offsets) if goal_offsets is not None else None
        self.use_pi_body = bool(use_pi_body)
        self.refill_every = max(int(refill_every), 1)
        self.body_every = max(int(body_every), 1)
        self.segment = max(int(segment), 0)
        self.runup = max(int(runup), 0)
        self.track_ori_bad = bool(track_ori_bad)
        self.compute_dtype = compute_dtype
        self._aobs_dtype = mx.bfloat16 if compute_dtype == mx.bfloat16 else mx.float32
        self._rng = np.random.default_rng(int(seed))

        self.hist_frame_dim = PROPRIO_DIM
        self.pi_body_dim = BM_PI_BODY_DIM if self.use_pi_body else 0
        self.prop_off = (self.obs_hist - 1) * self.hist_frame_dim
        self.pi_off = self.obs_hist * self.hist_frame_dim + 6
        self.goal_dim = self.goal_steps * GOAL_FRAME_DIM
        self.aobs_dim = int(self.obs_hist * self.hist_frame_dim + 6 + self.pi_body_dim + self.goal_dim)

        self.alpha_np = np.asarray(self.robot.action_scale_np, dtype=np.float32)
        self.q0_np = np.asarray(self.robot.q0_np, dtype=np.float32)
        self.ctrl_lo_np = np.asarray(self.robot.ctrl_lo_np, dtype=np.float32)
        self.ctrl_hi_np = np.asarray(self.robot.ctrl_hi_np, dtype=np.float32)
        self.bm_link_ids = np.asarray(BM_LINK_IDX, dtype=np.int64)
        self.prior_vel_coeff = ((self.action_prior_rho * KD_OVER_KP_G1) / self.alpha_np).astype(np.float32)
        self._prior_vel_coeff_mx = mx.array(self.prior_vel_coeff, dtype=mx.float32)

        # Auto-detect Metal GPU backend (`sim` + `task_ops` with `exam_step`)
        backend = _resolve_metal_backend(engine)
        if backend is not None and hasattr(backend[1], "exam_step"):
            self._metal_backend: tuple[Any, Any] | None = backend
        else:
            self._metal_backend = None
        self._gpu_mode: bool = self._metal_backend is not None

        n_clips = int(bones_lib.n_clips)
        n_bins = int(bones_lib.n_bins)

        # Persistent per-clip state for incremental sweeps
        self.exam_round: int = 0
        self.clip_danger_ratio = np.full((n_clips,), -1.0, dtype=np.float32)
        self.clip_seen = np.zeros((n_clips,), dtype=bool)
        self.fail_frame = np.full((n_clips,), -1, dtype=np.int32)
        self._pers_clip_risk = np.zeros((n_clips,), dtype=np.float32)
        self._pers_clip_body_peak = np.zeros((n_clips,), dtype=np.float32)
        self._pers_peak_frame = np.asarray(bones_lib.starts_i32_np, dtype=np.int64).copy()
        self._pers_bin_peak = np.zeros((n_bins,), dtype=np.float32)
        self._pers_clip_ori_bad = np.zeros((n_clips,), dtype=np.int32)

        # Mirror-paired shard groups (0 split `_M` pairs!)
        names = getattr(bones_lib, "names", None)
        if names is not None and len(names) == n_clips:
            groups, gid_np, twin_np = build_mirror_clip_groups(names)
            self._n_mirror_groups = len(groups)
            self._clip_group_id = gid_np
            self._clip_twin = twin_np
        else:
            all_c = np.arange(n_clips, dtype=np.int64)
            self._clip_group_id = all_c // 2
            self._clip_twin = np.minimum(all_c ^ 1, max(n_clips - 1, 0))
            self._n_mirror_groups = int(self._clip_group_id.max()) + 1 if n_clips > 0 else 0

    @property
    def n_mirror_groups(self) -> int:
        return self._n_mirror_groups

    def is_exam_due(
        self,
        current_iter: int,
        *,
        in_stage2: bool = False,
        last_exam_iter: int | None = None,
    ) -> bool:
        """Return True if an exam should run at ``current_iter`` under frozen ``train.sh`` cadence."""
        if self.exam_every_iters <= 0:
            return False
        it = int(current_iter)
        ex_s0 = max(self.exam_start_iter, 1)
        period = (
            self.exam_every_iters_stage2
            if (in_stage2 and self.exam_every_iters_stage2 > 0)
            else self.exam_every_iters
        )
        if last_exam_iter is None:
            return it >= ex_s0
        return it >= int(last_exam_iter) + int(period)

    def reset_exam_state(self) -> None:
        self.exam_round = 0
        self.clip_danger_ratio.fill(-1.0)
        self.clip_seen.fill(False)
        self.fail_frame.fill(-1)
        self._pers_clip_risk.fill(0.0)
        self._pers_clip_body_peak.fill(0.0)
        self._pers_peak_frame[:] = np.asarray(self.lib.starts_i32_np, dtype=np.int64)
        self._pers_bin_peak.fill(0.0)
        self._pers_clip_ori_bad.fill(0)

    def select_clips_for_round(
        self,
        round_idx: int | None = None,
        *,
        incremental: bool | None = None,
        force_full: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Select clip indices to sweep for ``round_idx`` using zero-split mirror-paired shard groups.

        Returns ``(todo_clips [int64], is_incremental_sweep [bool])``.
        """
        n_clips = int(self.lib.n_clips)
        r = self.exam_round if round_idx is None else int(round_idx)
        use_inc = self.incremental if incremental is None else bool(incremental)
        all_clips = np.arange(n_clips, dtype=np.int64)
        if (not use_inc) or force_full or n_clips == 0:
            return all_clips, False

        group_id = self._clip_group_id
        twin = self._clip_twin
        danger_mask = self.clip_danger_ratio >= self.near_thresh
        if self.reexam_include_mirror and np.any(danger_mask):
            danger_mask = danger_mask | danger_mask[twin]

        all_seen = bool(np.all(self.clip_seen))
        if self.first_k_slices > 1 and (r == 0 or (not all_seen)):
            k_sl = self.first_k_slices
            slice_mask = (group_id % k_sl) == (r % k_sl)
            if r == 0:
                todo = all_clips[slice_mask]
                return (todo, False) if todo.size > 0 else (all_clips, False)
            todo = all_clips[slice_mask | danger_mask]
            return (todo, True) if todo.size > 0 else (all_clips, True)

        if r == 0 or (not all_seen):
            return all_clips, False

        todo_mask = danger_mask | ((group_id % self.rot_period) == (r % self.rot_period))
        todo = all_clips[todo_mask]
        if todo.size == 0:
            return all_clips, False
        return todo, True

    # ------------------------------------------------------------------
    # GPU-Resident Slot Initialization & Metal Exam Fast Path
    # ------------------------------------------------------------------
    def _init_segment_slots_gpu(
        self,
        task_ops: Any,
        ref_last_mx: mx.array,
        ref_table_mx: mx.array | None,
        goal_offsets_mx: mx.array | None,
        f0_np: np.ndarray,
        e0_np: np.ndarray,
        c0_np: np.ndarray,
        b0_np: np.ndarray,
        *,
        tp_w: float,
        tp_dz0: float,
        tp_dtilt0: float,
        w_action_rate: float,
    ) -> dict[str, mx.array]:
        """Materialize frame-0 states & step-0 BF16/FP32 observations 100% on MLX GPU."""
        n = int(f0_np.shape[0])
        aobs_dtype = self._aobs_dtype
        f0_mx = mx.array(f0_np, dtype=mx.int32)
        e0_mx = mx.array(e0_np, dtype=mx.int32)
        c0_mx = mx.array(c0_np, dtype=mx.int32)
        b0_mx = mx.array(b0_np, dtype=mx.int32)

        mat = task_ops.bones_materialize_ref(
            ref_last_mx,
            f0_mx,
            ref_table=ref_table_mx,
            goal_offsets=goal_offsets_mx,
            goal_steps=self.goal_steps,
            out_qpos=True,
            out_qvel=True,
            out_bpos=True,
            out_bquat=True,
            out_blin=True,
            out_bang=True,
            out_goal_f32=(self.goal_steps > 0 and aobs_dtype == mx.float32),
            out_goal_bf16=(self.goal_steps > 0 and aobs_dtype == mx.bfloat16),
        )
        z_pa = mx.zeros((n, G1_NU), dtype=mx.float32)
        z_fr = mx.zeros((n,), dtype=mx.uint8)
        ob = task_ops.kin_bm_obs_rew_fwd(
            mat.qpos,
            mat.qvel,
            z_pa,
            z_pa,
            mat.qpos,
            mat.bpos,
            mat.bquat,
            mat.blin,
            mat.bang,
            with_term_penalty=True,
            residual_action=self.residual_action,
            action_rate_setpoint=True,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dtilt0,
            w_action_rate=w_action_rate,
            anchor_pelvis=True,
            is_fresh=z_fr,
        )

        h_off = self.obs_hist * self.hist_frame_dim
        prop_t = ob.proprio.astype(aobs_dtype)
        hist_flat = mx.broadcast_to(prop_t[:, None, :], (n, self.obs_hist, self.hist_frame_dim)).reshape(n, h_off)
        anc6_t = ob.anchor_rel[:, 3:9].astype(aobs_dtype)

        parts: list[mx.array] = [hist_flat, anc6_t]
        if self.use_pi_body:
            parts.append(mx.zeros((n, self.pi_body_dim), dtype=aobs_dtype))
        if self.goal_steps > 0:
            parts.append(mat.goal_bf16 if aobs_dtype == mx.bfloat16 else mat.goal_f32)
        aobs_mx = mx.concatenate(parts, axis=-1)

        if self.use_pi_body:
            aobs_mx = task_ops.pi_body_fwd(
                aobs_mx,
                f0_mx,
                ref_last_mx,
                prop_off=self.prop_off,
                pi_off=self.pi_off,
                ref_primary=ref_table_mx,
            )

        return {
            "f_cur": f0_mx,
            "end_cur": e0_mx,
            "slot_clip": c0_mx,
            "b_cur": b0_mx,
            "q_cur": mat.qpos,
            "v_cur": mat.qvel,
            "aobs": aobs_mx,
        }

    def _run_exam_gpu(
        self,
        actor: Any,
        obs_norm: Any | None,
        *,
        carry_bank: RealPhysicsCarryBank | None,
        oracle_pool: OracleStatePool | None,
        oracle_lead_min: int,
        oracle_lead_max: int,
        oracle_carry_target: int,
        seg_clip: np.ndarray,
        seg_start: np.ndarray,
        seg_end: np.ndarray,
        order: np.ndarray,
        clip_risk: np.ndarray,
        clip_body_peak: np.ndarray,
        peak_frame: np.ndarray,
        bin_peak: np.ndarray,
        clip_danger: np.ndarray,
        clip_ori_bad: np.ndarray,
        ff_min_tmp: np.ndarray,
    ) -> tuple[np.ndarray, int, int, int]:
        """100% GPU-resident exam sweep using ``mx.compile`` actor + ``k_exam_step_{bf16,f32}``."""
        assert self._metal_backend is not None
        sim, task_ops = self._metal_backend
        lib = self.lib
        n_bins = int(lib.n_bins)
        total_segs = int(order.size)
        W = min(self.width, total_segs)
        h_off = self.obs_hist * self.hist_frame_dim
        g_off = self.aobs_dim - self.goal_dim
        aobs_dtype = self._aobs_dtype

        # Compile deterministic EMA actor + obs_norm ONCE for the entire sweep!
        det_actor_fn = _make_compiled_det_actor(actor, obs_norm, compute_dtype=self.compute_dtype)

        ref_last_mx: mx.array = getattr(self.engine, "ref_last", None)
        if ref_last_mx is None:
            ref_last_mx = lib.last_i32
        ref_table_mx: mx.array | None = (
            None if getattr(sim, "has_bones_ref_mmap", False) else mx.array(lib.ref_mm)
        )
        goal_offsets_mx: mx.array | None = (
            mx.array(self.goal_offsets, dtype=mx.int32) if self.goal_offsets is not None else None
        )
        cid_tbl_mx: mx.array = lib.clip_id_i32
        starts_tbl_mx: mx.array = lib.starts_i32
        cboff_tbl_mx: mx.array = lib.clip_bin_offset_i32

        cid_tbl_np = np.asarray(lib.clip_id_i32_np, dtype=np.int32)
        starts_tbl_np = np.asarray(lib.starts_i32_np, dtype=np.int32)
        cboff_tbl_np = np.asarray(lib.clip_bin_offset_i32_np, dtype=np.int32)

        tp_w = float(getattr(self.engine, "tp_w", 2.0))
        tp_dz0 = float(getattr(self.engine, "tp_dz0", 0.08))
        tp_dtilt0 = float(getattr(self.engine, "tp_dtilt0", 0.10))
        w_action_rate = float(getattr(self.engine, "w_action_rate", -0.10))

        inv_z_term = 1.0 / float(TERM_HEIGHT)
        inv_g_term = 1.0 / float(TERM_TILT)
        dummy_xpos = mx.zeros((1,), dtype=mx.float32)

        # GPU atomicMax bin_peak buffer (non-negative float32 bits stored as int32)
        bin_peak_f32_init = np.ascontiguousarray(np.maximum(bin_peak, 0.0), dtype=np.float32)
        bin_peak_i32_mx = mx.array(bin_peak_f32_init.view(np.int32), dtype=mx.int32)

        # Harvesting config
        has_carry = carry_bank is not None
        has_oracle = oracle_pool is not None
        do_harvest_bins = has_carry or has_oracle
        use_oracle_hist = (
            oracle_pool is not None
            and oracle_pool.hist_len == self.obs_hist
            and oracle_pool.proprio_dim == self.hist_frame_dim
        )
        ck_stride = 5
        ck_slots = max(2, ((int(oracle_lead_max) + self.refill_every) // ck_stride) + 2)
        oracle_carry_prob = min(1.0, float(max(oracle_carry_target, 0)) / max(float(n_bins), 1.0))
        oracle_hard_pushed = 0
        oracle_carry_pushed = 0

        # Helper to compute initial bin IDs on CPU for tiny segment arrays
        def _seg_bins_np(sg_ids: np.ndarray) -> np.ndarray:
            f0 = seg_start[sg_ids]
            c0 = cid_tbl_np[f0]
            return (cboff_tbl_np[c0] + (f0 - starts_tbl_np[c0]) // BIN_SIZE).astype(np.int32)

        # Initial fill directly on GPU (ZERO CPU copies!)
        n_w = W
        sg0 = order[:n_w]
        f0_0 = seg_start[sg0].astype(np.int32, copy=False)
        e0_0 = seg_end[sg0].astype(np.int32, copy=False)
        c0_0 = seg_clip[sg0].astype(np.int32, copy=False)
        b0_0 = _seg_bins_np(sg0)
        init0 = self._init_segment_slots_gpu(
            task_ops, ref_last_mx, ref_table_mx, goal_offsets_mx,
            f0_0, e0_0, c0_0, b0_0,
            tp_w=tp_w, tp_dz0=tp_dz0, tp_dtilt0=tp_dtilt0, w_action_rate=w_action_rate,
        )

        q_cur = init0["q_cur"]
        v_cur = init0["v_cur"]
        ws_cur = mx.zeros((n_w, G1_NV), dtype=mx.float32)
        pa_cur = mx.zeros((n_w, G1_NU), dtype=mx.float32)
        f_cur = init0["f_cur"]
        end_cur = init0["end_cur"]
        b_cur = init0["b_cur"]
        aobs_mx = init0["aobs"]
        speak_mx = mx.zeros((n_w,), dtype=mx.float32)
        sdanger_mx = mx.zeros((n_w,), dtype=mx.float32)
        sbody_mx = mx.zeros((n_w,), dtype=mx.float32)
        spf_mx = init0["f_cur"]
        sff_mx = mx.full((n_w,), -1, dtype=mx.int32)
        done_mx = mx.zeros((n_w,), dtype=mx.uint8)
        active_mx = mx.ones((n_w,), dtype=mx.uint8)
        sori_mx: mx.array | None = mx.zeros((n_w,), dtype=mx.int32) if self.track_ori_bad else None

        # Lightweight CPU mirrors (64 KB total — updated only on refill/compact!)
        slot_clip_np = c0_0.copy()
        slot_seg_np = np.arange(n_w, dtype=np.int32)
        active_np = np.ones((n_w,), dtype=bool)
        next_seg_uid = n_w

        # GPU-resident oracle checkpoint ring (zero-copy Python list of GPU slot snapshots + init snapshot)
        if has_oracle:
            slot_clip_mx = init0["slot_clip"]
            slot_seg_mx = mx.array(slot_seg_np, dtype=mx.int32)
            init_q_mx = init0["q_cur"]
            init_v_mx = init0["v_cur"]
            init_f_mx = init0["f_cur"]
            init_clip_mx = init0["slot_clip"]
            init_seg_mx = slot_seg_mx
            init_hist_mx: mx.array | None = init0["aobs"][:, :h_off] if use_oracle_hist else None
            # Each entry: (q, v, pa, f, clip, seg, valid_u8, hist_or_None)
            ck_ring: list[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None] | None] = [
                None
            ] * ck_slots
        else:
            slot_clip_mx = slot_seg_mx = None
            init_q_mx = init_v_mx = init_f_mx = init_clip_mx = init_seg_mx = init_hist_mx = None
            ck_ring = []

        zero_fr_cache: dict[int, mx.array] = {n_w: mx.zeros((n_w,), dtype=mx.uint8)}
        nxt = n_w
        steps = 0

        # Evaluate initial GPU state once
        mx.eval(q_cur, v_cur, ws_cur, pa_cur, f_cur, end_cur, b_cur, aobs_mx, bin_peak_i32_mx)

        use_fast_act_ctrl = (self.action_prior_rho == 0.0) and (self.segment == 0)

        while True:
            zero_fr = zero_fr_cache.get(n_w)
            if zero_fr is None:
                zero_fr = mx.zeros((n_w,), dtype=mx.uint8)
                zero_fr_cache[n_w] = zero_fr

            # Deferred per-chunk bin-crossing records (evaluated ONCE per refill_every steps!)
            chunk_caps: list[
                tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]
            ] = []

            for _ in range(self.refill_every):
                # 1. Compiled deterministic EMA actor forward directly on BF16 aobs
                act_raw_mx = det_actor_fn(aobs_mx)

                # 2. Action -> ctrl + next reference materialization (100% GPU!)
                if use_fast_act_ctrl:
                    a_nm_mx, ctrl_mx, f_next_mx = task_ops.bones_act_to_ctrl(
                        act_raw_mx,
                        f_cur,
                        ref_last_mx,
                        ref_table=ref_table_mx,
                        residual_action=self.residual_action,
                        action_range=self.action_range,
                        write_f_next=True,
                    )
                    mat = task_ops.bones_materialize_ref(
                        ref_last_mx,
                        f_next_mx,
                        ref_table=ref_table_mx,
                        goal_offsets=goal_offsets_mx,
                        goal_steps=self.goal_steps,
                        out_qpos=True,
                        out_qvel=False,
                        out_bpos=True,
                        out_bquat=True,
                        out_blin=True,
                        out_bang=True,
                        out_goal_f32=(self.goal_steps > 0),
                    )
                else:
                    f_next_mx = mx.minimum(f_cur + 1, end_cur)
                    mat = task_ops.bones_materialize_ref(
                        ref_last_mx,
                        f_next_mx,
                        ref_table=ref_table_mx,
                        goal_offsets=goal_offsets_mx,
                        goal_steps=self.goal_steps,
                        out_qpos=True,
                        out_qvel=(self.action_prior_rho != 0.0),
                        out_bpos=True,
                        out_bquat=True,
                        out_blin=True,
                        out_bang=True,
                        out_goal_f32=(self.goal_steps > 0),
                    )
                    a_nm_mx = act_raw_mx * self.action_range
                    if self.action_prior_rho != 0.0:
                        a_nm_mx = a_nm_mx + mat.qvel[:, 6:35] * self._prior_vel_coeff_mx[None, :]
                    base_q = mat.qpos[:, 7:36] if self.residual_action else self.robot.q0[None, :]
                    ctrl_mx = mx.clip(
                        base_q + self.robot.action_scale[None, :] * a_nm_mx,
                        self.robot.ctrl_lo,
                        self.robot.ctrl_hi,
                    )

                # 3. Physics + Kinematics + BM Obs:
                #    - Every body_every steps: forward_step + kin_fwd + bm_obs_rew_fwd (provides xpos_32 for 14-body RMS!)
                #    - Other 75% of steps: single-encoder fused step_kin_bm_fwd!
                eval_body = (steps % self.body_every) == 0
                if eval_body:
                    phys = sim.step_forward_full(
                        q_cur,
                        v_cur,
                        ctrl_mx,
                        ws_v_in=ws_cur,
                        floor_friction=self.floor_friction,
                        record_tape=False,
                        return_ws=True,
                    )
                    kin = sim.kin_fwd(phys.q_out, phys.v_out)
                    ob = task_ops.bm_obs_rew_fwd(
                        phys.q_out,
                        phys.v_out,
                        kin.xpos,
                        kin.xquat_wxyz,
                        kin.cvel,
                        a_nm_mx,
                        pa_cur,
                        mat.qpos,
                        mat.bpos,
                        mat.bquat,
                        mat.blin,
                        mat.bang,
                        with_term_penalty=True,
                        residual_action=self.residual_action,
                        action_rate_setpoint=True,
                        tp_w=tp_w,
                        tp_dz0=tp_dz0,
                        tp_dtilt0=tp_dtilt0,
                        w_action_rate=w_action_rate,
                        anchor_pelvis=True,
                        is_fresh=zero_fr,
                    )
                    q_n, v_n, ws_n = phys.q_out, phys.v_out, phys.ws_v_out
                    xpos_in = kin.xpos
                    prop_n, anc_n = ob.proprio, ob.anchor_rel
                else:
                    sr = task_ops.step_kin_bm_fwd(
                        q_cur,
                        v_cur,
                        ctrl_mx,
                        a_nm_mx,
                        pa_cur,
                        mat.qpos,
                        mat.bpos,
                        mat.bquat,
                        mat.blin,
                        mat.bang,
                        substeps=sim.substeps,
                        max_iterations=sim.max_iterations,
                        use_implicit_stiffness=sim.use_implicit_stiffness,
                        warm_start=sim.warm_start,
                        enable_gravity=sim.enable_gravity,
                        record_tape=False,
                        clear_ws=False,
                        sim_dt=sim.dt,
                        solver_tol=sim.solver_tol,
                        floor_friction=self.floor_friction,
                        wpb=sim.fwd_wpb,
                        tape_slot=-1,
                        with_term_penalty=True,
                        residual_action=self.residual_action,
                        action_rate_setpoint=True,
                        tp_w=tp_w,
                        tp_dz0=tp_dz0,
                        tp_dtilt0=tp_dtilt0,
                        w_action_rate=w_action_rate,
                        anchor_pelvis=True,
                        compute_mberr=False,
                        ws_v_in=ws_cur,
                        is_fresh=zero_fr,
                        return_ws=True,
                    )
                    q_n, v_n, ws_n = sr.q_out, sr.v_out, sr.ws_v_out
                    xpos_in = dummy_xpos
                    prop_n, anc_n = sr.proprio, sr.anchor_rel

                # 4. Next bin index on GPU + 1-launch fused Metal k_exam_step_{bf16,f32}!
                c_n_mx = cid_tbl_mx[f_next_mx]
                b_next_mx = cboff_tbl_mx[c_n_mx] + (f_next_mx - starts_tbl_mx[c_n_mx]) // BIN_SIZE

                done_prev_mx = done_mx
                res_es = task_ops.exam_step(
                    q_n,
                    v_n,
                    a_nm_mx,
                    xpos_in,
                    prop_n,
                    anc_n,
                    mat.qpos,
                    mat.bpos,
                    f_next_mx,
                    end_cur,
                    b_next_mx,
                    aobs_mx,
                    speak_mx,
                    done_mx,
                    obs_hist=self.obs_hist,
                    goal_off=g_off,
                    eval_body=eval_body,
                    inv_z_term=inv_z_term,
                    inv_g_term=inv_g_term,
                    inv_body_term=0.0,
                    return_body_err=False,
                    ws_n=ws_n,
                    goal_n=(mat.goal_f32 if self.goal_steps > 0 else None),
                    active=active_mx,
                    sdanger_in=sdanger_mx,
                    sbody_in=sbody_mx,
                    spf_in=spf_mx,
                    sff_in=sff_mx,
                    bin_peak_in=bin_peak_i32_mx,
                )

                q_cur = res_es.q_cur
                v_cur = res_es.v_cur
                ws_cur = res_es.ws_cur
                pa_cur = res_es.pa_cur
                f_cur = res_es.f_cur
                aobs_mx = res_es.aobs_out
                speak_mx = res_es.speak
                sdanger_mx = res_es.sdanger
                sbody_mx = res_es.sbody
                spf_mx = res_es.spf
                sff_mx = res_es.sff
                done_mx = res_es.done
                bin_peak_i32_mx = res_es.bin_peak

                # Optional SO(3) orientation exceedance tracking on GPU (zero CPU sync!)
                if self.track_ori_bad and sori_mx is not None:
                    q_quat = q_n[:, 3:7]
                    rq_quat = mat.qpos[:, 3:7]
                    q_dot = mx.abs(mx.sum(q_quat * rq_quat, axis=-1))
                    nq = mx.sqrt(mx.maximum(mx.sum(q_quat * q_quat, axis=-1), 1.0e-12))
                    nrq = mx.sqrt(mx.maximum(mx.sum(rq_quat * rq_quat, axis=-1), 1.0e-12))
                    nonfin_q = mx.any(~mx.isfinite(q_n), axis=-1) | mx.any(~mx.isfinite(v_n), axis=-1)
                    ori_bad = nonfin_q | ((q_dot / (nq * nrq)) < float(COS_HALF_STRICT_ORI))
                    live_b = (active_mx != 0) & (done_prev_mx == 0)
                    sori_mx = sori_mx + mx.where(live_b & ori_bad, mx.array(1, dtype=mx.int32), mx.array(0, dtype=mx.int32))

                # Record lightweight GPU refs for deferred carry/oracle harvesting (zero sync inside inner loop!)
                if do_harvest_bins:
                    cap_bin_u8 = (
                        (active_mx != 0)
                        & (done_prev_mx == 0)
                        & (done_mx == 0)
                        & (b_next_mx != b_cur)
                    ).astype(mx.uint8)
                    need_cap_h = has_carry or use_oracle_hist
                    chunk_caps.append(
                        (cap_bin_u8, q_cur, v_cur, pa_cur, f_cur, b_next_mx, aobs_mx[:, :h_off] if need_cap_h else None)
                    )

                if has_oracle and ((steps + 1) % ck_stride) == 0:
                    assert slot_clip_mx is not None and slot_seg_mx is not None
                    ck_s = ((steps + 1) // ck_stride) % ck_slots
                    surv_u8 = ((active_mx != 0) & (done_mx == 0)).astype(mx.uint8)
                    ck_ring[ck_s] = (
                        q_cur,
                        v_cur,
                        pa_cur,
                        f_cur,
                        slot_clip_mx,
                        slot_seg_mx,
                        surv_u8,
                        aobs_mx[:, :h_off] if use_oracle_hist else None,
                    )

                # 5. PiBody 224-D FK directly into BF16 aobs on GPU (skipping done slots!)
                if self.use_pi_body:
                    aobs_mx = task_ops.pi_body_fwd(
                        aobs_mx,
                        f_cur,
                        ref_last_mx,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        ref_primary=ref_table_mx,
                        skip_mask=done_mx,
                    )

                b_cur = b_next_mx
                steps += 1

            # --- End of `refill_every` (8-step) chunk: ONE lightweight sync! ---
            eval_chunk: list[mx.array] = [
                q_cur, v_cur, ws_cur, pa_cur, f_cur, b_cur, aobs_mx,
                speak_mx, sdanger_mx, sbody_mx, spf_mx, sff_mx, done_mx, bin_peak_i32_mx,
            ]
            if sori_mx is not None:
                eval_chunk.append(sori_mx)
            for cap_rec in chunk_caps:
                eval_chunk.append(cap_rec[0])
            mx.eval(*eval_chunk)

            # A. Deferred carry_bank & carried oracle_pool harvesting (reads back ONLY ~1-2% crossing slots!)
            if chunk_caps:
                for cap_u8, q_s, v_s, pa_s, f_s, b_s, h_s in chunk_caps:
                    c_slots = np.flatnonzero(np.asarray(cap_u8, dtype=bool))
                    if c_slots.size == 0:
                        continue
                    cs_mx = mx.array(c_slots, dtype=mx.int32)
                    gq = q_s[cs_mx]
                    gv = v_s[cs_mx]
                    gpa = pa_s[cs_mx]
                    gf = f_s[cs_mx]
                    gb = b_s[cs_mx]
                    gh = h_s[cs_mx].astype(mx.float16) if h_s is not None else None
                    g_ev = [gq, gv, gpa, gf, gb] + ([gh] if gh is not None else [])
                    mx.eval(*g_ev)

                    q_c = np.asarray(gq, dtype=np.float32)
                    v_c = np.asarray(gv, dtype=np.float32)
                    pa_c = np.asarray(gpa, dtype=np.float32)
                    f_c = np.asarray(gf, dtype=np.int32)
                    b_c = np.asarray(gb, dtype=np.int32)
                    h_c = (
                        np.asarray(gh, dtype=np.float16).reshape(c_slots.size, self.obs_hist, self.hist_frame_dim)
                        if gh is not None
                        else None
                    )

                    if carry_bank is not None:
                        carry_bank.write_batch(q_c, v_c, pa_c, f_c, b_c, obs_hist=h_c)

                    if oracle_pool is not None:
                        keep = self._rng.random(c_slots.size) < oracle_carry_prob
                        if np.any(keep):
                            k_i = np.flatnonzero(keep)
                            oracle_carry_pushed += oracle_pool.push_states(
                                q_c[k_i],
                                v_c[k_i],
                                f_c[k_i],
                                pa_c[k_i],
                                h_c[k_i] if (use_oracle_hist and h_c is not None) else None,
                                is_hard=False,
                                clip_id=slot_clip_np[c_slots[k_i]],
                                check_finite=False,
                            )

            # B. Harvest finished slots & refill on GPU
            done_np = np.asarray(done_mx, dtype=bool)
            fin = np.flatnonzero(done_np & active_np)
            if fin.size > 0:
                fin_mx = mx.array(fin, dtype=mx.int32)
                g_sp = speak_mx[fin_mx]
                g_sd = sdanger_mx[fin_mx]
                g_sb = sbody_mx[fin_mx]
                g_spf = spf_mx[fin_mx]
                g_sff = sff_mx[fin_mx]
                fin_ev = [g_sp, g_sd, g_sb, g_spf, g_sff]
                g_sori = sori_mx[fin_mx] if sori_mx is not None else None
                if g_sori is not None:
                    fin_ev.append(g_sori)
                mx.eval(*fin_ev)

                fc = slot_clip_np[fin].astype(np.int64)
                sp_f = np.clip(np.asarray(g_sp, dtype=np.float32), 0.0, 1.0)
                sd_f = np.maximum(np.asarray(g_sd, dtype=np.float32), 0.0)
                sb_f = np.maximum(np.asarray(g_sb, dtype=np.float32), 0.0)
                spf_f = np.asarray(g_spf, dtype=np.int64)
                ff_f = np.asarray(g_sff, dtype=np.int32)

                np.maximum.at(clip_risk, fc, sp_f)
                np.maximum.at(clip_danger, fc, sd_f)
                np.maximum.at(clip_body_peak, fc, sb_f)
                has_ff = ff_f >= 0
                if np.any(has_ff):
                    np.minimum.at(ff_min_tmp, fc[has_ff], ff_f[has_ff])
                if self.track_ori_bad and g_sori is not None:
                    np.add.at(clip_ori_bad, fc, np.asarray(g_sori, dtype=np.int32))
                at_pk = sp_f >= clip_risk[fc]
                if np.any(at_pk):
                    peak_frame[fc[at_pk]] = spf_f[at_pk]

                # Harvest pre-failure checkpoints into OracleStatePool ONLY for falling slots!
                if has_oracle and oracle_pool is not None and np.any(has_ff):
                    assert init_q_mx is not None and init_v_mx is not None and init_f_mx is not None
                    assert init_clip_mx is not None and init_seg_mx is not None
                    fell_local = np.flatnonzero(has_ff)
                    fell_slots = fin[fell_local]
                    fell_fn = ff_f[fell_local]
                    fell_segs = slot_seg_np[fell_slots]
                    fell_mx = mx.array(fell_slots, dtype=mx.int32)

                    # Build list of available checkpoint sources: index 0 = init_*, 1..K = populated ck_ring entries
                    ck_sources: list[
                        tuple[mx.array, mx.array, mx.array | None, mx.array, mx.array, mx.array, mx.array | None, mx.array | None]
                    ] = [
                        (init_q_mx, init_v_mx, None, init_f_mx, init_clip_mx, init_seg_mx, None, init_hist_mx)
                    ]
                    for entry in ck_ring:
                        if entry is not None:
                            ck_sources.append(entry)

                    # Read back ONLY metadata (f, seg, valid) for the tiny `fell_slots` subset!
                    meta_f_list = [src[3][fell_mx] for src in ck_sources]
                    meta_seg_list = [src[5][fell_mx] for src in ck_sources]
                    meta_val_list = [src[6][fell_mx] if src[6] is not None else None for src in ck_sources]
                    meta_eval = meta_f_list + meta_seg_list + [v for v in meta_val_list if v is not None]
                    mx.eval(*meta_eval)

                    n_src = len(ck_sources)
                    n_fell = int(fell_slots.size)
                    ck_f_arr = np.stack([np.asarray(x, dtype=np.int32) for x in meta_f_list], axis=1)        # [n_fell, n_src]
                    ck_seg_arr = np.stack([np.asarray(x, dtype=np.int32) for x in meta_seg_list], axis=1)    # [n_fell, n_src]
                    ck_val_arr = np.stack(
                        [
                            np.asarray(v, dtype=bool) if v is not None else np.ones((n_fell,), dtype=bool)
                            for v in meta_val_list
                        ],
                        axis=1,
                    )

                    # Group picked (src_idx, slot) pairs to gather from GPU
                    picks_by_src: dict[int, list[int]] = {}
                    for i_f in range(n_fell):
                        ages = int(fell_fn[i_f]) - ck_f_arr[i_f]
                        ok = ck_val_arr[i_f] & (ck_seg_arr[i_f] == int(fell_segs[i_f])) & (ages >= 1)
                        in_w = ok & (ages >= oracle_lead_min) & (ages <= oracle_lead_max)
                        picks = np.flatnonzero(in_w)
                        if picks.size == 0 and np.any(ok):
                            ok_s = np.flatnonzero(ok)
                            best = int(ok_s[int(np.argmax(ages[ok_s]))])
                            picks = np.array([best], dtype=np.int64)
                        for p_src in picks:
                            picks_by_src.setdefault(int(p_src), []).append(int(fell_slots[i_f]))

                    if picks_by_src:
                        gq_l, gv_l, gpa_l, gf_l, gc_l, gh_l = [], [], [], [], [], []
                        for p_src, slot_list in picks_by_src.items():
                            s_mx = mx.array(slot_list, dtype=mx.int32)
                            sq, sv, spa, sf, sc, _sseg, _sval, sh = ck_sources[p_src]
                            gq_l.append(sq[s_mx])
                            gv_l.append(sv[s_mx])
                            gpa_l.append(spa[s_mx] if spa is not None else mx.zeros((len(slot_list), G1_NU), dtype=mx.float32))
                            gf_l.append(sf[s_mx])
                            gc_l.append(sc[s_mx])
                            if use_oracle_hist and sh is not None:
                                gh_l.append(sh[s_mx].astype(mx.float16))
                        q_cat = gq_l[0] if len(gq_l) == 1 else mx.concatenate(gq_l, axis=0)
                        v_cat = gv_l[0] if len(gv_l) == 1 else mx.concatenate(gv_l, axis=0)
                        pa_cat = gpa_l[0] if len(gpa_l) == 1 else mx.concatenate(gpa_l, axis=0)
                        f_cat = gf_l[0] if len(gf_l) == 1 else mx.concatenate(gf_l, axis=0)
                        c_cat = gc_l[0] if len(gc_l) == 1 else mx.concatenate(gc_l, axis=0)
                        h_cat = (
                            (gh_l[0] if len(gh_l) == 1 else mx.concatenate(gh_l, axis=0))
                            if (use_oracle_hist and len(gh_l) == len(gq_l))
                            else None
                        )
                        p_ev = [q_cat, v_cat, pa_cat, f_cat, c_cat] + ([h_cat] if h_cat is not None else [])
                        mx.eval(*p_ev)
                        h_push = (
                            np.asarray(h_cat, dtype=np.float16).reshape(-1, self.obs_hist, self.hist_frame_dim)
                            if h_cat is not None
                            else None
                        )
                        oracle_hard_pushed += oracle_pool.push_states(
                            np.asarray(q_cat, dtype=np.float32),
                            np.asarray(v_cat, dtype=np.float32),
                            np.asarray(f_cat, dtype=np.int32),
                            np.asarray(pa_cat, dtype=np.float32),
                            h_push,
                            is_hard=True,
                            clip_id=np.asarray(c_cat, dtype=np.int32),
                            check_finite=False,
                        )

                # Refill finished slots directly on GPU!
                take = min(int(fin.size), total_segs - nxt)
                if take > 0:
                    ids = fin[:take]
                    sg = order[nxt : nxt + take]
                    nxt += take
                    f_new = seg_start[sg].astype(np.int32, copy=False)
                    e_new = seg_end[sg].astype(np.int32, copy=False)
                    c_new = seg_clip[sg].astype(np.int32, copy=False)
                    b_new = _seg_bins_np(sg)
                    init_n = self._init_segment_slots_gpu(
                        task_ops, ref_last_mx, ref_table_mx, goal_offsets_mx,
                        f_new, e_new, c_new, b_new,
                        tp_w=tp_w, tp_dz0=tp_dz0, tp_dtilt0=tp_dtilt0, w_action_rate=w_action_rate,
                    )

                    ids_mx = mx.array(ids, dtype=mx.int32)
                    q_cur[ids_mx] = init_n["q_cur"]
                    v_cur[ids_mx] = init_n["v_cur"]
                    ws_cur[ids_mx] = mx.zeros((take, G1_NV), dtype=mx.float32)
                    pa_cur[ids_mx] = mx.zeros((take, G1_NU), dtype=mx.float32)
                    f_cur[ids_mx] = init_n["f_cur"]
                    end_cur[ids_mx] = init_n["end_cur"]
                    b_cur[ids_mx] = init_n["b_cur"]
                    aobs_mx[ids_mx] = init_n["aobs"]
                    speak_mx[ids_mx] = mx.zeros((take,), dtype=mx.float32)
                    sdanger_mx[ids_mx] = mx.zeros((take,), dtype=mx.float32)
                    sbody_mx[ids_mx] = mx.zeros((take,), dtype=mx.float32)
                    spf_mx[ids_mx] = init_n["f_cur"]
                    sff_mx[ids_mx] = mx.full((take,), -1, dtype=mx.int32)
                    done_mx[ids_mx] = mx.zeros((take,), dtype=mx.uint8)
                    active_mx[ids_mx] = mx.ones((take,), dtype=mx.uint8)
                    if sori_mx is not None:
                        sori_mx[ids_mx] = mx.zeros((take,), dtype=mx.int32)

                    new_uids = np.arange(next_seg_uid, next_seg_uid + take, dtype=np.int32)
                    next_seg_uid += take
                    slot_clip_np[ids] = c_new
                    slot_seg_np[ids] = new_uids
                    active_np[ids] = True

                    if has_oracle:
                        assert slot_clip_mx is not None and slot_seg_mx is not None
                        assert init_q_mx is not None and init_v_mx is not None and init_f_mx is not None
                        assert init_clip_mx is not None and init_seg_mx is not None
                        new_uids_mx = mx.array(new_uids, dtype=mx.int32)
                        slot_clip_mx[ids_mx] = init_n["slot_clip"]
                        slot_seg_mx[ids_mx] = new_uids_mx
                        init_q_mx[ids_mx] = init_n["q_cur"]
                        init_v_mx[ids_mx] = init_n["v_cur"]
                        init_f_mx[ids_mx] = init_n["f_cur"]
                        init_clip_mx[ids_mx] = init_n["slot_clip"]
                        init_seg_mx[ids_mx] = new_uids_mx
                        if init_hist_mx is not None:
                            init_hist_mx[ids_mx] = init_n["aobs"][:, :h_off]

                if take < fin.size:
                    deact = fin[take:]
                    active_np[deact] = False
                    active_mx[mx.array(deact, dtype=mx.int32)] = mx.zeros((deact.size,), dtype=mx.uint8)

            # C. Tail compaction on GPU once queue is drained
            if nxt >= total_segs:
                alive_rem = np.flatnonzero(active_np[:n_w])
                n_al = int(alive_rem.size)
                if n_al == 0:
                    break
                if n_al <= max(n_w // 2, 1):
                    al_mx = mx.array(alive_rem, dtype=mx.int32)
                    q_cur = q_cur[al_mx]
                    v_cur = v_cur[al_mx]
                    ws_cur = ws_cur[al_mx]
                    pa_cur = pa_cur[al_mx]
                    f_cur = f_cur[al_mx]
                    end_cur = end_cur[al_mx]
                    b_cur = b_cur[al_mx]
                    aobs_mx = aobs_mx[al_mx]
                    speak_mx = speak_mx[al_mx]
                    sdanger_mx = sdanger_mx[al_mx]
                    sbody_mx = sbody_mx[al_mx]
                    spf_mx = spf_mx[al_mx]
                    sff_mx = sff_mx[al_mx]
                    done_mx = done_mx[al_mx]
                    active_mx = active_mx[al_mx]
                    if sori_mx is not None:
                        sori_mx = sori_mx[al_mx]
                    slot_clip_np = slot_clip_np[alive_rem]
                    slot_seg_np = slot_seg_np[alive_rem]
                    active_np = active_np[alive_rem]
                    if has_oracle:
                        assert slot_clip_mx is not None and slot_seg_mx is not None
                        assert init_q_mx is not None and init_v_mx is not None and init_f_mx is not None
                        assert init_clip_mx is not None and init_seg_mx is not None
                        slot_clip_mx = slot_clip_mx[al_mx]
                        slot_seg_mx = slot_seg_mx[al_mx]
                        init_q_mx = init_q_mx[al_mx]
                        init_v_mx = init_v_mx[al_mx]
                        init_f_mx = init_f_mx[al_mx]
                        init_clip_mx = init_clip_mx[al_mx]
                        init_seg_mx = init_seg_mx[al_mx]
                        if init_hist_mx is not None:
                            init_hist_mx = init_hist_mx[al_mx]
                        for ci, entry in enumerate(ck_ring):
                            if entry is not None:
                                eq, ev, epa, ef, ec, eseg, eval_u8, eh = entry
                                ck_ring[ci] = (
                                    eq[al_mx], ev[al_mx], epa[al_mx], ef[al_mx],
                                    ec[al_mx], eseg[al_mx], eval_u8[al_mx],
                                    eh[al_mx] if eh is not None else None,
                                )
                    n_w = n_al

        # Final single readback of GPU atomicMax bin_peak [n_bins]
        mx.eval(bin_peak_i32_mx)
        bp_i32 = np.ascontiguousarray(np.asarray(bin_peak_i32_mx, dtype=np.int32))
        bin_peak_out = np.clip(bp_i32.view(np.float32), 0.0, 1.0).copy()
        return bin_peak_out, steps, oracle_hard_pushed, oracle_carry_pushed

    # ------------------------------------------------------------------
    # Generic Protocol Fallback (Mock Engines / Custom Protocol Engines)
    # ------------------------------------------------------------------
    def _init_segment_slots(
        self,
        f0: np.ndarray,
        e0: np.ndarray,
        c0: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Materialize frame-0 states & step-0 observations for a batch of segments (generic fallback)."""
        n = int(f0.shape[0])
        f0_mx = mx.array(f0, dtype=mx.int32)
        mat = self.engine.bones_materialize(f0_mx, goal_steps=self.goal_steps, goal_offsets=self.goal_offsets)
        q0_mx = mat["qpos"]
        v0_mx = mat["qvel"]
        z_pa = mx.zeros((n, G1_NU), dtype=mx.float32)
        z_fr = mx.zeros((n,), dtype=mx.uint8)
        ob = self.engine.bm_obs_rew_fwd(
            q0_mx,
            v0_mx,
            z_pa,
            z_pa,
            mat["qpos"],
            mat["body_pos"],
            mat["body_quat"],
            mat["body_lin_vel"],
            mat["body_ang_vel"],
            is_fresh=z_fr,
        )
        mx.eval(q0_mx, v0_mx, ob["proprio"], ob["anchor_rel"], mat["goal"])
        q0 = np.asarray(q0_mx, dtype=np.float32)
        v0 = np.asarray(v0_mx, dtype=np.float32)
        prop0 = np.asarray(ob["proprio"], dtype=np.float32)
        anc0 = np.asarray(ob["anchor_rel"], dtype=np.float32)
        goal0 = np.asarray(mat["goal"], dtype=np.float32)

        h_off = self.obs_hist * self.hist_frame_dim
        aobs = np.zeros((n, self.aobs_dim), dtype=np.float32)
        aobs[:, :h_off] = np.broadcast_to(prop0[:, None, :], (n, self.obs_hist, self.hist_frame_dim)).reshape(n, h_off)
        aobs[:, h_off : h_off + 6] = anc0[:, 3:9]
        aobs[:, self.aobs_dim - self.goal_dim :] = goal0

        if self.use_pi_body:
            _apply_pi_body_into(self.engine, aobs, f0, prop_off=self.prop_off, pi_off=self.pi_off)

        return {
            "f_cur": f0.astype(np.int32, copy=True),
            "end_cur": e0.astype(np.int32, copy=True),
            "slot_clip": c0.astype(np.int32, copy=True),
            "q_cur": q0,
            "v_cur": v0,
            "aobs": aobs,
        }

    def run_exam(
        self,
        actor: Any,
        obs_norm: Any | None = None,
        *,
        carry_bank: RealPhysicsCarryBank | None = None,
        oracle_pool: OracleStatePool | None = None,
        oracle_lead_min: int = 5,
        oracle_lead_max: int = 25,
        oracle_carry_target: int = 16384,
        incremental: bool | None = None,
        force_full: bool = False,
    ) -> dict[str, Any]:
        """Run full or incremental real-physics exam through the provided ``engine`` + deterministic EMA ``actor``."""
        t0 = time.perf_counter()
        lib = self.lib
        n_clips = int(lib.n_clips)
        n_bins = int(lib.n_bins)

        cur_round = self.exam_round
        todo_clips, is_inc_sweep = self.select_clips_for_round(
            cur_round, incremental=incremental, force_full=force_full
        )
        n_swept = int(todo_clips.size)

        starts_tbl = np.asarray(lib.starts_i32_np, dtype=np.int32)
        lengths_tbl = np.asarray(lib.lengths_i32_np, dtype=np.int32)
        cend_tbl = np.asarray(lib.clip_end_i32_np, dtype=np.int32)
        cid_tbl = np.asarray(lib.clip_id_i32_np, dtype=np.int32)
        cboff_tbl = np.asarray(lib.clip_bin_offset_i32_np, dtype=np.int32)
        bin_clip_tbl = np.asarray(lib.bin_clip_i32_np, dtype=np.int32)

        if self.segment > 0:
            pieces = (lengths_tbl[todo_clips].astype(np.int64) + self.segment - 1) // self.segment
            seg_clip = np.repeat(todo_clips, pieces)
            first = np.cumsum(pieces) - pieces
            k_idx = np.arange(seg_clip.size, dtype=np.int64) - np.repeat(first, pieces)
            seg_start = np.maximum(
                starts_tbl[seg_clip].astype(np.int64) + k_idx * self.segment - self.runup,
                starts_tbl[seg_clip].astype(np.int64),
            ).astype(np.int32)
            seg_end = np.minimum(
                cend_tbl[seg_clip].astype(np.int64),
                starts_tbl[seg_clip].astype(np.int64) + (k_idx + 1) * self.segment - 1,
            ).astype(np.int32)
        else:
            seg_clip = todo_clips.astype(np.int64, copy=True)
            seg_start = starts_tbl[todo_clips].copy()
            seg_end = cend_tbl[todo_clips].copy()

        order = np.argsort(-(seg_end - seg_start).astype(np.int64), kind="stable")
        total_segs = int(order.size)

        swept_this_round = np.zeros((n_clips,), dtype=bool)
        swept_this_round[todo_clips] = True
        unique_swept_this_round = int(np.sum(swept_this_round))

        if is_inc_sweep:
            clip_risk = self._pers_clip_risk.copy()
            clip_body_peak = self._pers_clip_body_peak.copy()
            peak_frame = self._pers_peak_frame.copy()
            bin_peak = self._pers_bin_peak.copy()
            clip_danger = self.clip_danger_ratio.copy()
            clip_ori_bad = self._pers_clip_ori_bad.copy()
            clip_risk[todo_clips] = 0.0
            clip_body_peak[todo_clips] = 0.0
            peak_frame[todo_clips] = starts_tbl[todo_clips].astype(np.int64)
            clip_danger[todo_clips] = 0.0
            clip_ori_bad[todo_clips] = 0
            bin_peak[swept_this_round[bin_clip_tbl]] = 0.0
        else:
            clip_risk = np.zeros((n_clips,), dtype=np.float32)
            clip_body_peak = np.zeros((n_clips,), dtype=np.float32)
            peak_frame = starts_tbl.astype(np.int64).copy()
            bin_peak = np.zeros((n_bins,), dtype=np.float32)
            clip_danger = np.zeros((n_clips,), dtype=np.float32)
            clip_ori_bad = np.zeros((n_clips,), dtype=np.int32)

        _INF_FRAME = 2_000_000_000
        ff_min_tmp = np.full((n_clips,), _INF_FRAME, dtype=np.int32)

        if total_segs == 0:
            self.exam_round += 1
            return {
                "bin_peak": bin_peak,
                "clip_risk": clip_risk,
                "clip_body_peak": clip_body_peak,
                "peak_frame": peak_frame,
                "clip_danger_ratio": self.clip_danger_ratio.copy(),
                "fail_frame": self.fail_frame.copy(),
                "clip_ori_bad_steps": clip_ori_bad.copy(),
                "swept_this_round": swept_this_round,
                "unique_swept_this_round": unique_swept_this_round,
                "cumulative_unique_coverage": int(np.sum(self.clip_seen)),
                "reexam_include_mirror": bool(self.reexam_include_mirror),
                "exam_round": cur_round,
                "n_swept_clips": n_swept,
                "incremental": is_inc_sweep,
                "exam_s": time.perf_counter() - t0,
                "steps": 0,
                "oracle_hard_pushed": 0,
                "oracle_carry_pushed": 0,
            }

        # Fast path: 100% GPU-resident Metal exam when engine exposes Metal sim + task_ops.exam_step
        if self._gpu_mode:
            bin_peak, steps, oracle_hard_pushed, oracle_carry_pushed = self._run_exam_gpu(
                actor,
                obs_norm,
                carry_bank=carry_bank,
                oracle_pool=oracle_pool,
                oracle_lead_min=oracle_lead_min,
                oracle_lead_max=oracle_lead_max,
                oracle_carry_target=oracle_carry_target,
                seg_clip=seg_clip,
                seg_start=seg_start,
                seg_end=seg_end,
                order=order,
                clip_risk=clip_risk,
                clip_body_peak=clip_body_peak,
                peak_frame=peak_frame,
                bin_peak=bin_peak,
                clip_danger=clip_danger,
                clip_ori_bad=clip_ori_bad,
                ff_min_tmp=ff_min_tmp,
            )
        else:
            # Generic protocol fallback (mock engines / custom ExamEngineProtocol implementations)
            det_actor_fn = _make_compiled_det_actor(actor, obs_norm, compute_dtype=self.compute_dtype)
            W = min(self.width, total_segs)
            h_off = self.obs_hist * self.hist_frame_dim
            g_off = self.aobs_dim - self.goal_dim

            q_cur = np.zeros((W, G1_NQ), dtype=np.float32)
            v_cur = np.zeros((W, G1_NV), dtype=np.float32)
            ws_cur = np.zeros((W, G1_NV), dtype=np.float32)
            pa_cur = np.zeros((W, G1_NU), dtype=np.float32)
            f_cur = np.zeros((W,), dtype=np.int32)
            end_cur = np.zeros((W,), dtype=np.int32)
            slot_clip = np.zeros((W,), dtype=np.int32)
            aobs_buf = np.zeros((W, self.aobs_dim), dtype=np.float32)
            speak = np.zeros((W,), dtype=np.float32)
            sdanger = np.zeros((W,), dtype=np.float32)
            sbody = np.zeros((W,), dtype=np.float32)
            spf = np.zeros((W,), dtype=np.int64)
            sff = np.full((W,), -1, dtype=np.int32)
            sori = np.zeros((W,), dtype=np.int32)
            done = np.zeros((W,), dtype=bool)
            active = np.zeros((W,), dtype=bool)

            has_oracle = oracle_pool is not None
            use_oracle_hist = (
                oracle_pool is not None
                and oracle_pool.hist_len == self.obs_hist
                and oracle_pool.proprio_dim == self.hist_frame_dim
            )
            ck_stride = 5
            ck_slots = max(2, (int(oracle_lead_max) // ck_stride) + 2)
            oracle_carry_prob = min(1.0, float(max(oracle_carry_target, 0)) / max(float(n_bins), 1.0))
            oracle_hard_pushed = 0
            oracle_carry_pushed = 0

            if has_oracle:
                ck_q = np.zeros((W, ck_slots, G1_NQ), dtype=np.float32)
                ck_v = np.zeros((W, ck_slots, G1_NV), dtype=np.float32)
                ck_pa = np.zeros((W, ck_slots, G1_NU), dtype=np.float32)
                ck_f = np.zeros((W, ck_slots), dtype=np.int32)
                ck_clip = np.full((W, ck_slots), -1, dtype=np.int32)
                ck_valid = np.zeros((W, ck_slots), dtype=bool)
                ck_hist = (
                    np.zeros((W, ck_slots, self.obs_hist, self.hist_frame_dim), dtype=np.float16)
                    if use_oracle_hist
                    else None
                )
            else:
                ck_q = ck_v = ck_pa = ck_f = ck_clip = ck_valid = ck_hist = None

            def _fill_slots(sg_ids: np.ndarray, dst_ids: np.ndarray) -> None:
                init = self._init_segment_slots(seg_start[sg_ids], seg_end[sg_ids], seg_clip[sg_ids].astype(np.int32))
                f_cur[dst_ids] = init["f_cur"]
                end_cur[dst_ids] = init["end_cur"]
                slot_clip[dst_ids] = init["slot_clip"]
                q_cur[dst_ids] = init["q_cur"]
                v_cur[dst_ids] = init["v_cur"]
                ws_cur[dst_ids] = 0.0
                pa_cur[dst_ids] = 0.0
                aobs_buf[dst_ids] = init["aobs"]
                speak[dst_ids] = 0.0
                sdanger[dst_ids] = 0.0
                sbody[dst_ids] = 0.0
                spf[dst_ids] = init["f_cur"].astype(np.int64)
                sff[dst_ids] = -1
                sori[dst_ids] = 0
                done[dst_ids] = False
                active[dst_ids] = True
                if has_oracle and ck_valid is not None:
                    ck_valid[dst_ids] = False
                    assert ck_q is not None and ck_v is not None and ck_pa is not None and ck_f is not None and ck_clip is not None
                    ck_q[dst_ids, 0] = init["q_cur"]
                    ck_v[dst_ids, 0] = init["v_cur"]
                    ck_pa[dst_ids, 0] = 0.0
                    ck_f[dst_ids, 0] = init["f_cur"]
                    ck_clip[dst_ids, 0] = init["slot_clip"]
                    ck_valid[dst_ids, 0] = True
                    if ck_hist is not None:
                        ck_hist[dst_ids, 0] = np.clip(init["aobs"][:, :h_off], -65000.0, 65000.0).astype(np.float16).reshape(
                            dst_ids.size, self.obs_hist, self.hist_frame_dim
                        )

            n_w = W
            _fill_slots(order[:n_w], np.arange(n_w, dtype=np.int64))
            nxt = n_w
            steps = 0

            while True:
                for _ in range(self.refill_every):
                    aobs_in = mx.array(aobs_buf[:n_w], dtype=mx.float32)
                    act_mx = det_actor_fn(aobs_in)
                    mx.eval(act_mx)
                    a_nm = np.asarray(act_mx, dtype=np.float32) * self.action_range

                    f_next = np.minimum(f_cur[:n_w] + 1, end_cur[:n_w]).astype(np.int32)
                    if self.action_prior_rho != 0.0:
                        ref_qd = np.asarray(lib.ref_mm[f_next, 42:71], dtype=np.float32)
                        a_nm = a_nm + ref_qd * self.prior_vel_coeff[None, :]

                    f_next_mx = mx.array(f_next, dtype=mx.int32)
                    mat = self.engine.bones_materialize(f_next_mx, goal_steps=self.goal_steps, goal_offsets=self.goal_offsets)
                    base_q_mx = mat["qpos"][:, 7:36] if self.residual_action else self.robot.q0[None, :]
                    a_nm_mx = mx.array(a_nm, dtype=mx.float32)
                    ctrl_mx = mx.clip(base_q_mx + self.robot.action_scale[None, :] * a_nm_mx, self.robot.ctrl_lo, self.robot.ctrl_hi)

                    phys = self.engine.forward_step(
                        mx.array(q_cur[:n_w]),
                        mx.array(v_cur[:n_w]),
                        mx.array(ws_cur[:n_w]),
                        ctrl_mx,
                        floor_friction=self.floor_friction,
                        record_tape=False,
                    )
                    ob = self.engine.bm_obs_rew_fwd(
                        phys["q_next"],
                        phys["v_next"],
                        a_nm_mx,
                        mx.array(pa_cur[:n_w]),
                        mat["qpos"],
                        mat["body_pos"],
                        mat["body_quat"],
                        mat["body_lin_vel"],
                        mat["body_ang_vel"],
                        is_fresh=mx.zeros((n_w,), dtype=mx.uint8),
                        xpos=phys.get("xpos"),
                        xquat=phys.get("xquat"),
                        cvel=phys.get("cvel"),
                    )
                    mx.eval(
                        phys["q_next"],
                        phys["v_next"],
                        phys["ws_next"],
                        ob["proprio"],
                        ob["anchor_rel"],
                        mat["qpos"],
                        mat["body_pos"],
                        mat["goal"],
                    )

                    q_n = np.asarray(phys["q_next"], dtype=np.float32)
                    v_n = np.asarray(phys["v_next"], dtype=np.float32)
                    ws_n = np.asarray(phys["ws_next"], dtype=np.float32)
                    prop_n = np.asarray(ob["proprio"], dtype=np.float32)
                    anc_n = np.asarray(ob["anchor_rel"], dtype=np.float32)
                    ref_qp_n = np.asarray(mat["qpos"], dtype=np.float32)
                    ref_bp_n = np.asarray(mat["body_pos"], dtype=np.float32)
                    goal_n = np.asarray(mat["goal"], dtype=np.float32)
                    xpos_n = np.asarray(phys["xpos"], dtype=np.float32) if "xpos" in phys else None

                    live = active[:n_w] & (~done[:n_w])
                    live_ids = np.flatnonzero(live)
                    if live_ids.size > 0:
                        qn_l = q_n[live_ids]
                        vn_l = v_n[live_ids]
                        wsn_l = ws_n[live_ids]
                        anm_l = a_nm[live_ids]
                        rq_l = ref_qp_n[live_ids]

                        nonfin = (~np.all(np.isfinite(qn_l) & (np.abs(qn_l) < 1.0e38), axis=-1)) | (
                            ~np.all(np.isfinite(vn_l) & (np.abs(vn_l) < 1.0e38), axis=-1)
                        )
                        dz = np.abs(rq_l[:, 2] - qn_l[:, 2])
                        rzz_sim = 1.0 - 2.0 * (qn_l[:, 3] ** 2 + qn_l[:, 4] ** 2)
                        rzz_ref = 1.0 - 2.0 * (rq_l[:, 3] ** 2 + rq_l[:, 4] ** 2)
                        dtilt = np.abs(rzz_ref - rzz_sim)
                        m_raw = np.maximum(dz * (1.0 / TERM_HEIGHT), dtilt * (1.0 / TERM_TILT))
                        m = np.where(nonfin, 1.0, m_raw).astype(np.float32)
                        m_c = np.clip(m, 0.0, 1.0)
                        fell_now = (m > 1.0) | nonfin
                        m_danger = np.where(fell_now, np.maximum(m, 1.0), m)

                        fn_l = f_next[live_ids]
                        fc_l = f_cur[live_ids]
                        ec_l = end_cur[live_ids]

                        better_pk = m_c > speak[live_ids]
                        if np.any(better_pk):
                            b_ids = live_ids[better_pk]
                            speak[b_ids] = m_c[better_pk]
                            spf[b_ids] = fn_l[better_pk].astype(np.int64)
                        sdanger[live_ids] = np.maximum(sdanger[live_ids], m_danger)
                        first_fall = fell_now & (sff[live_ids] < 0)
                        if np.any(first_fall):
                            sff[live_ids[first_fall]] = fn_l[first_fall]

                        if self.track_ori_bad:
                            q_dot = np.abs(np.sum(qn_l[:, 3:7] * rq_l[:, 3:7], axis=-1))
                            nq = np.sqrt(np.maximum(np.sum(qn_l[:, 3:7] ** 2, axis=-1), 1.0e-12))
                            nrq = np.sqrt(np.maximum(np.sum(rq_l[:, 3:7] ** 2, axis=-1), 1.0e-12))
                            ori_bad = nonfin | ((q_dot / (nq * nrq)) < COS_HALF_STRICT_ORI)
                            sori[live_ids] += ori_bad.astype(np.int32)

                        if (steps % self.body_every) == 0 and xpos_n is not None:
                            xp14 = (
                                xpos_n[live_ids][:, self.bm_link_ids, :]
                                if xpos_n.shape[1] > BM_NUM_BODIES
                                else xpos_n[live_ids]
                            )
                            berr = _anchored_body_rms_err_np(qn_l, xp14, rq_l, ref_bp_n[live_ids])
                            berr = np.where(nonfin, 1.0, berr).astype(np.float32)
                            sbody[live_ids] = np.maximum(sbody[live_ids], berr)

                        c_c = cid_tbl[fc_l]
                        c_n = cid_tbl[fn_l]
                        b_c = cboff_tbl[c_c] + (fc_l - starts_tbl[c_c]) // BIN_SIZE
                        b_n = cboff_tbl[c_n] + (fn_l - starts_tbl[c_n]) // BIN_SIZE
                        np.maximum.at(bin_peak, b_n, m_c)

                        end_now = fn_l >= ec_l
                        cap_bin = (b_n != b_c) & (~fell_now) & (~end_now)

                        if has_oracle and oracle_pool is not None and np.any(fell_now):
                            assert ck_q is not None and ck_v is not None and ck_pa is not None
                            assert ck_f is not None and ck_clip is not None and ck_valid is not None
                            fell_slots = live_ids[fell_now]
                            fell_fn = fn_l[fell_now]
                            for idx_f, w_slot in enumerate(fell_slots):
                                clip_w = int(slot_clip[w_slot])
                                fn_w = int(fell_fn[idx_f])
                                ages = fn_w - ck_f[w_slot]
                                ok = ck_valid[w_slot] & (ck_clip[w_slot] == clip_w) & (ages >= 1)
                                in_w = ok & (ages >= oracle_lead_min) & (ages <= oracle_lead_max)
                                picks = np.flatnonzero(in_w)
                                if picks.size == 0 and np.any(ok):
                                    ok_s = np.flatnonzero(ok)
                                    picks = ok_s[np.argmax(ages[ok_s]) : np.argmax(ages[ok_s]) + 1]
                                if picks.size > 0:
                                    h_push = ck_hist[w_slot, picks] if ck_hist is not None else None
                                    oracle_hard_pushed += oracle_pool.push_states(
                                        ck_q[w_slot, picks],
                                        ck_v[w_slot, picks],
                                        ck_f[w_slot, picks],
                                        ck_pa[w_slot, picks],
                                        h_push,
                                        is_hard=True,
                                        clip_id=ck_clip[w_slot, picks],
                                        check_finite=False,
                                    )

                        done_new = fell_now | end_now
                        done[live_ids] = done_new

                        q_save = np.where(nonfin[:, None], rq_l, qn_l)
                        v_save = np.where(nonfin[:, None], 0.0, vn_l)
                        ws_save = np.where(nonfin[:, None], 0.0, wsn_l)
                        q_cur[live_ids] = q_save
                        v_cur[live_ids] = v_save
                        ws_cur[live_ids] = ws_save
                        pa_cur[live_ids] = anm_l
                        f_cur[live_ids] = fn_l

                        if self.obs_hist > 1:
                            aobs_buf[live_ids, : h_off - self.hist_frame_dim] = aobs_buf[
                                live_ids, self.hist_frame_dim : h_off
                            ]
                        aobs_buf[live_ids, h_off - self.hist_frame_dim : h_off] = prop_n[live_ids]
                        aobs_buf[live_ids, h_off : h_off + 6] = anc_n[live_ids, 3:9]
                        aobs_buf[live_ids, g_off : g_off + self.goal_dim] = goal_n[live_ids]

                        if carry_bank is not None and np.any(cap_bin):
                            c_sel = np.flatnonzero(cap_bin)
                            c_slots = live_ids[c_sel]
                            hist_c = aobs_buf[c_slots, :h_off].reshape(c_slots.size, self.obs_hist, self.hist_frame_dim)
                            carry_bank.write_batch(
                                q_save[c_sel],
                                v_save[c_sel],
                                anm_l[c_sel],
                                fn_l[c_sel],
                                b_n[c_sel],
                                obs_hist=hist_c,
                            )

                        if has_oracle and oracle_pool is not None:
                            if np.any(cap_bin):
                                c_keep = cap_bin & (self._rng.random(live_ids.size) < oracle_carry_prob)
                                if np.any(c_keep):
                                    ck_sel = np.flatnonzero(c_keep)
                                    ck_w = live_ids[ck_sel]
                                    h_carry = (
                                        aobs_buf[ck_w, :h_off].reshape(ck_w.size, self.obs_hist, self.hist_frame_dim)
                                        if use_oracle_hist
                                        else None
                                    )
                                    oracle_carry_pushed += oracle_pool.push_states(
                                        q_save[ck_sel],
                                        v_save[ck_sel],
                                        fn_l[ck_sel],
                                        anm_l[ck_sel],
                                        h_carry,
                                        is_hard=False,
                                        clip_id=slot_clip[ck_w],
                                        check_finite=False,
                                    )
                            if ((steps + 1) % ck_stride) == 0:
                                ck_s = ((steps + 1) // ck_stride) % ck_slots
                                surv = np.flatnonzero(~done_new)
                                if surv.size > 0:
                                    s_w = live_ids[surv]
                                    assert ck_q is not None and ck_v is not None and ck_pa is not None
                                    assert ck_f is not None and ck_clip is not None and ck_valid is not None
                                    ck_q[s_w, ck_s] = q_save[surv]
                                    ck_v[s_w, ck_s] = v_save[surv]
                                    ck_pa[s_w, ck_s] = anm_l[surv]
                                    ck_f[s_w, ck_s] = fn_l[surv]
                                    ck_clip[s_w, ck_s] = slot_clip[s_w]
                                    ck_valid[s_w, ck_s] = True
                                    if ck_hist is not None:
                                        ck_hist[s_w, ck_s] = np.clip(aobs_buf[s_w, :h_off], -65000.0, 65000.0).astype(
                                            np.float16
                                        ).reshape(s_w.size, self.obs_hist, self.hist_frame_dim)

                    if self.use_pi_body:
                        _apply_pi_body_into(
                            self.engine,
                            aobs_buf[:n_w],
                            f_cur[:n_w],
                            prop_off=self.prop_off,
                            pi_off=self.pi_off,
                            skip_mask_np=done[:n_w],
                        )
                    steps += 1

                fin = np.flatnonzero(done[:n_w] & active[:n_w])
                if fin.size > 0:
                    fc = slot_clip[fin].astype(np.int64)
                    sp_f = np.maximum(speak[fin], 0.0)
                    sd_f = np.maximum(sdanger[fin], 0.0)
                    sb_f = np.maximum(sbody[fin], 0.0)
                    ff_f = sff[fin]
                    np.maximum.at(clip_risk, fc, sp_f)
                    np.maximum.at(clip_danger, fc, sd_f)
                    np.maximum.at(clip_body_peak, fc, sb_f)
                    has_ff = ff_f >= 0
                    if np.any(has_ff):
                        np.minimum.at(ff_min_tmp, fc[has_ff], ff_f[has_ff])
                    if self.track_ori_bad:
                        np.add.at(clip_ori_bad, fc, sori[fin])
                    at_pk = sp_f >= clip_risk[fc]
                    if np.any(at_pk):
                        peak_frame[fc[at_pk]] = spf[fin[at_pk]]

                    take = min(int(fin.size), total_segs - nxt)
                    if take > 0:
                        ids = fin[:take]
                        sg = order[nxt : nxt + take]
                        nxt += take
                        _fill_slots(sg, ids)
                    if take < fin.size:
                        active[fin[take:]] = False

                if nxt >= total_segs:
                    alive_rem = np.flatnonzero(active[:n_w])
                    n_al = int(alive_rem.size)
                    if n_al == 0:
                        break
                    if n_al <= max(n_w // 2, 1):
                        f_cur[:n_al] = f_cur[alive_rem]
                        end_cur[:n_al] = end_cur[alive_rem]
                        slot_clip[:n_al] = slot_clip[alive_rem]
                        q_cur[:n_al] = q_cur[alive_rem]
                        v_cur[:n_al] = v_cur[alive_rem]
                        ws_cur[:n_al] = ws_cur[alive_rem]
                        pa_cur[:n_al] = pa_cur[alive_rem]
                        aobs_buf[:n_al] = aobs_buf[alive_rem]
                        speak[:n_al] = speak[alive_rem]
                        sdanger[:n_al] = sdanger[alive_rem]
                        sbody[:n_al] = sbody[alive_rem]
                        spf[:n_al] = spf[alive_rem]
                        sff[:n_al] = sff[alive_rem]
                        sori[:n_al] = sori[alive_rem]
                        done[:n_al] = done[alive_rem]
                        active[:n_al] = active[alive_rem]
                        if has_oracle and ck_q is not None and ck_v is not None and ck_pa is not None and ck_f is not None and ck_clip is not None and ck_valid is not None:
                            ck_q[:n_al] = ck_q[alive_rem]
                            ck_v[:n_al] = ck_v[alive_rem]
                            ck_pa[:n_al] = ck_pa[alive_rem]
                            ck_f[:n_al] = ck_f[alive_rem]
                            ck_clip[:n_al] = ck_clip[alive_rem]
                            ck_valid[:n_al] = ck_valid[alive_rem]
                            if ck_hist is not None:
                                ck_hist[:n_al] = ck_hist[alive_rem]
                        n_w = n_al

        ff_swept = np.where(ff_min_tmp[todo_clips] < _INF_FRAME, ff_min_tmp[todo_clips], -1).astype(np.int32)
        self.fail_frame[todo_clips] = ff_swept
        self.clip_danger_ratio[:] = clip_danger
        self.clip_seen[todo_clips] = True
        self._pers_clip_risk[:] = clip_risk
        self._pers_clip_body_peak[:] = clip_body_peak
        self._pers_peak_frame[:] = peak_frame
        self._pers_bin_peak[:] = bin_peak
        self._pers_clip_ori_bad[:] = clip_ori_bad
        cumulative_unique_coverage = int(np.sum(self.clip_seen))
        self.exam_round += 1

        return {
            "bin_peak": bin_peak,
            "clip_risk": clip_risk,
            "clip_body_peak": clip_body_peak,
            "peak_frame": peak_frame,
            "clip_danger_ratio": self.clip_danger_ratio.copy(),
            "fail_frame": self.fail_frame.copy(),
            "clip_ori_bad_steps": clip_ori_bad.copy(),
            "swept_this_round": swept_this_round,
            "unique_swept_this_round": unique_swept_this_round,
            "cumulative_unique_coverage": cumulative_unique_coverage,
            "reexam_include_mirror": bool(self.reexam_include_mirror),
            "exam_round": cur_round,
            "n_swept_clips": n_swept,
            "incremental": is_inc_sweep,
            "exam_s": time.perf_counter() - t0,
            "steps": steps,
            "oracle_hard_pushed": oracle_hard_pushed,
            "oracle_carry_pushed": oracle_carry_pushed,
        }
