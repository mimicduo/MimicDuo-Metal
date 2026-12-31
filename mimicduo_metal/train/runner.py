"""MimicDuo Two-Horizon Differentiable Physics Trainer in Pure Metal + MLX.

Implements the exact frozen MimicDuo paper training recipe on Apple Silicon:
  - Pelvis-anchored 1,704-D deployable Z2-equivariant Pyramid Actor (`pi_body` + `pi_skip=3`)
    trained with Polar-3 NorMuon + input-layer Cholesky whitening + decreasing-tau EMA,
  - Privileged 922-D Z2-invariant 32-atom HL-Gauss Double Critic (`2x SimBa`, zero-init head),
  - Two-horizon BPTT (`H=12 -> 24`, `vU=2 -> 3` at iter 2,300) through zero-copy Metal physics
    (`step_kin_bm_fwd` / `step_kin_bm_bwd` + resident private tape ring + V5 fused kernels),
  - Actor-only analytic Capsule Self-Collision + delayed Smooth Survival Boundary,
  - Failure Curriculum + Tier-1 offline priors + `BonesFastExam` + `OracleBranchManager` +
    `RealPhysicsEMAStream` + Startup Alignment + delayed Reset Push,
  - Always-on lightweight per-phase timing profiler (`TimingRecorder` -> `metrics.jsonl`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from mimicduo_metal.curriculum.ema_stream import RealPhysicsEMAStream
from mimicduo_metal.curriculum.exam import BonesFastExam
from mimicduo_metal.curriculum.failure_curriculum import NEAR_MISS_START, BonesFailureCurriculum
from mimicduo_metal.curriculum.oracle_branch import OracleBranchManager
from mimicduo_metal.curriculum.startup_align import (
    StartupAlignConfig,
    apply_startup_reset_alignment,
    fill_mid_hist_from_ref,
    inject_frame0_resets_inplace,
)
from mimicduo_metal.data.bones_motion import BonesMotionLibMLX
from mimicduo_metal.data.constants import (
    ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_PI_BODY_DIM,
    BM_ROOT_ERR_DIM,
    G1_NQ,
    G1_NU,
    G1_NV,
    GOAL_FRAME_DIM,
    MAX_REWARD,
    PROPRIO_DIM,
    TERM_HEIGHT,
    TERM_TILT,
    XI_DIM,
    G1RobotConst,
)
from mimicduo_metal.engine.capsule_sc import G1MetalCapsuleSC
from mimicduo_metal.engine.sim import G1MetalSim
from mimicduo_metal.engine.task_ops import G1MetalTaskOps
from mimicduo_metal.eval.policy_runner import build_actor_arch_meta, save_mlx_checkpoint
from mimicduo_metal.nn.layers import _get_tree_value
from mimicduo_metal.nn.losses import (
    FastRewardNormalizer,
    FastRunningNorm,
    actor_fail_penalty_and_grad,
    hl_gauss_ce_loss,
    soft_td_lambda_targets,
)
from mimicduo_metal.nn.networks import FlashSACActor, FlashSACDoubleCritic
from mimicduo_metal.nn.optim import MimicDuoOptimizer, TemperatureOptimizer
from mimicduo_metal.nn.sym import build_aobs_map, build_cobs_map
from mimicduo_metal.train.config import MimicDuoConfig, resolve_tier1_tables_path


# ============================================================================
# Helpers: Safe MLX <-> NumPy conversion & Quaternion math
# ============================================================================


def _mx_to_np(x: mx.array, dtype: Any = np.float32) -> np.ndarray:
    """Convert MLX array (including bfloat16) safely to contiguous NumPy array."""
    if x.dtype == mx.bfloat16:
        if dtype == np.float16:
            x = x.astype(mx.float16)
        else:
            x = x.astype(mx.float32)
    arr = np.asarray(x)
    return arr if arr.dtype == dtype else arr.astype(dtype, copy=False)


def _axis_angle_to_quat_wxyz_np(vec: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(vec, axis=-1, keepdims=True)
    axis = vec / (ang + 1e-9)
    half = 0.5 * ang
    return np.concatenate((np.cos(half), axis * np.sin(half)), axis=-1).astype(np.float32)


def _quat_mul_wxyz_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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
    ).astype(np.float32)


# ============================================================================
# Always-On Lightweight Per-Phase Profiler
# ============================================================================


class TimingRecorder:
    """Lightweight always-on per-iteration phase profiler writing structured `metrics.jsonl`."""

    PHASE_KEYS: tuple[str, ...] = (
        "reset_prep_ms",
        "rollout_fwd_ms",
        "bptt_bwd_ms",
        "actor_opt_ms",
        "critic_opt_ms",
        "ema_stream_ms",
        "exam_ms",
        "misc_ms",
        "total_iter_ms",
    )

    def __init__(self, metrics_path: Path | None = None):
        self.metrics_path = metrics_path
        self._fp = None
        if self.metrics_path is not None:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.metrics_path.open("a", encoding="utf-8", buffering=1)
        self.records: list[dict[str, Any]] = []

    def record(self, rec: dict[str, Any]) -> None:
        self.records.append(rec)
        if self._fp is not None:
            self._fp.write(json.dumps(rec) + "\n")

    def summary(self, *, skip_first: int = 1) -> dict[str, Any]:
        rows = self.records[skip_first:] if len(self.records) > skip_first else self.records
        if not rows:
            return {"count": 0}
        out: dict[str, Any] = {"count": len(rows), "total_recorded": len(self.records)}
        for k in self.PHASE_KEYS:
            vals = [float(r[k]) for r in rows if k in r]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                out[k] = {
                    "mean": round(float(arr.mean()), 3),
                    "p50": round(float(np.median(arr)), 3),
                    "p95": round(float(np.percentile(arr, 95)), 3),
                    "max": round(float(arr.max()), 3),
                }
        out["peak_mem_mb"] = round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2)
        out["active_mem_mb"] = round(float(mx.get_active_memory()) / (1024.0 * 1024.0), 2)
        return out

    def write_summary(self, path: str | Path, *, skip_first: int = 1) -> Path:
        p = Path(path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(skip_first=skip_first), indent=2) + "\n", encoding="utf-8")
        return p

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


# ============================================================================
# Thin Metal GPU Adapter for BonesFastExam & RealPhysicsEMAStream
# ============================================================================


class MetalExamEngineAdapter:
    """Thin Metal GPU adapter satisfying `ExamEngineProtocol` & `EMAStreamEngineProtocol`."""

    def __init__(
        self,
        sim: G1MetalSim,
        task_ops: G1MetalTaskOps,
        bones_lib: BonesMotionLibMLX,
        *,
        term_penalty: tuple[float, float, float] = (2.0, 0.08, 0.10),
        w_action_rate: float = -0.10,
        floor_friction: float = 1.0,
    ):
        self.sim = sim
        self.task_ops = task_ops
        self.bones_lib = bones_lib
        self.robot = sim.robot_const
        self.ref_last = bones_lib.last_i32
        self.tp_w, self.tp_dz0, self.tp_dtilt0 = (float(term_penalty[0]), float(term_penalty[1]), float(term_penalty[2]))
        self.w_action_rate = float(w_action_rate)
        self.default_floor_friction = float(floor_friction)
        self._goffs_cache: dict[tuple[int, ...], mx.array] = {}

    def _get_goal_offsets_mx(self, goal_offsets: Sequence[int] | None) -> mx.array | None:
        if goal_offsets is None:
            return None
        key = tuple(int(x) for x in goal_offsets)
        arr = self._goffs_cache.get(key)
        if arr is None:
            arr = mx.array(key, dtype=mx.int32)
            self._goffs_cache[key] = arr
        return arr

    def bones_materialize(
        self,
        frames: mx.array,
        *,
        goal_steps: int = 8,
        goal_offsets: Sequence[int] | None = None,
    ) -> dict[str, mx.array]:
        goffs = self._get_goal_offsets_mx(goal_offsets)
        res = self.task_ops.bones_materialize_ref(
            self.ref_last,
            frames.astype(mx.int32),
            goal_offsets=goffs,
            goal_steps=int(goal_steps),
            out_qpos=True,
            out_qvel=True,
            out_bpos=True,
            out_bquat=True,
            out_blin=True,
            out_bang=True,
            out_goal_f32=(int(goal_steps) > 0),
        )
        return {
            "qpos": res.qpos,
            "qvel": res.qvel,
            "body_pos": res.bpos,
            "body_quat": res.bquat,
            "body_lin_vel": res.blin,
            "body_ang_vel": res.bang,
            "goal": res.goal_f32,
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
        mu_robot = None
        ff = self.default_floor_friction
        if isinstance(floor_friction, mx.array):
            mu_robot = floor_friction.astype(mx.float32)
        elif floor_friction is not None:
            ff = float(floor_friction)
        res = self.sim.step_forward_full(
            q.astype(mx.float32),
            v.astype(mx.float32),
            ctrl.astype(mx.float32),
            ws_v_in=ws.astype(mx.float32),
            floor_friction=ff,
            mu_robot=mu_robot,
            com_off=com_offset,
            record_tape=bool(record_tape),
            return_ws=True,
        )
        kin = self.sim.kin_fwd(res.q_out, res.v_out, com_off=com_offset)
        return {
            "q_next": res.q_out,
            "v_next": res.v_out,
            "ws_next": res.ws_v_out,
            "xpos": kin.xpos,
            "xquat": kin.xquat_wxyz,
            "cvel": kin.cvel,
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
        fresh_u8 = is_fresh.astype(mx.uint8) if is_fresh is not None else None
        if xpos is not None and xquat is not None and cvel is not None:
            ob = self.task_ops.bm_obs_rew_fwd(
                q, v, xpos, xquat, cvel, a_nm, prev_a,
                ref_qpos, ref_bpos, ref_bquat, ref_blin, ref_bang,
                with_term_penalty=True,
                residual_action=True,
                action_rate_setpoint=True,
                tp_w=self.tp_w,
                tp_dz0=self.tp_dz0,
                tp_dtilt0=self.tp_dtilt0,
                w_action_rate=self.w_action_rate,
                anchor_pelvis=True,
                enc_bias=enc_bias,
                is_fresh=fresh_u8,
            )
            return {
                "reward": ob.reward,
                "term": ob.terminated,
                "proprio": ob.proprio,
                "anchor_rel": ob.anchor_rel,
                "root_err": ob.root_err,
            }
        ob = self.task_ops.kin_bm_obs_rew_fwd(
            q, v, a_nm, prev_a,
            ref_qpos, ref_bpos, ref_bquat, ref_blin, ref_bang,
            with_term_penalty=True,
            residual_action=True,
            action_rate_setpoint=True,
            tp_w=self.tp_w,
            tp_dz0=self.tp_dz0,
            tp_dtilt0=self.tp_dtilt0,
            w_action_rate=self.w_action_rate,
            anchor_pelvis=True,
            enc_bias=enc_bias,
            is_fresh=fresh_u8,
        )
        return {
            "reward": ob.reward,
            "term": ob.terminated,
            "proprio": ob.proprio,
            "anchor_rel": ob.anchor_rel,
            "root_err": ob.root_err,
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
        skip_u8 = skip_mask.astype(mx.uint8) if skip_mask is not None else None
        return self.task_ops.pi_body_fwd(
            aobs,
            frames.astype(mx.int32),
            self.ref_last,
            prop_off=int(prop_off),
            pi_off=int(pi_off),
            skip_mask=skip_u8,
        )

    def bones_act_to_ctrl(
        self,
        act_raw: mx.array,
        frame_in: mx.array,
        ref_last: mx.array | None = None,
        *,
        ref_table: mx.array | None = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        write_f_next: bool = True,
        use_bones: bool = True,
    ) -> tuple[mx.array, mx.array, mx.array]:
        return self.task_ops.bones_act_to_ctrl(
            act_raw,
            frame_in.astype(mx.int32),
            self.ref_last if ref_last is None else ref_last,
            ref_table=ref_table,
            residual_action=bool(residual_action),
            action_range=float(action_range),
            write_f_next=bool(write_f_next),
            use_bones=bool(use_bones),
        )

    def exam_step(self, *args: Any, **kwargs: Any) -> Any:
        return self.task_ops.exam_step(*args, **kwargs)


# ============================================================================
# MimicDuo Two-Horizon Metal + MLX Trainer
# ============================================================================


def compute_deadzone_huber_qtrack_dq(
    q_post_hw: mx.array,
    ref_q_hw: mx.array,
    q_scale: float,
    q_deadzone: float,
    sc_dq_hw: mx.array | None = None,
    huber_cap: float = 0.35,
) -> mx.array:
    """Actor-only deadzone Huber joint-angle tracking gradient dL/dq [B, 29] with strict SC priority."""
    err = q_post_hw[:, 7:36] - ref_q_hw[:, 7:36]
    excess = mx.minimum(mx.maximum(mx.abs(err) - q_deadzone, 0.0), huber_cap)
    q_dq = q_scale * mx.where(err >= 0.0, excess, -excess)
    if sc_dq_hw is not None:
        q_dq = mx.where((sc_dq_hw * q_dq) < 0.0, 0.0, q_dq)
    return q_dq


class MimicDuoTrainer:
    """Production MimicDuo Two-Horizon Trainer on Apple Silicon (pure Metal + MLX)."""

    def __init__(self, cfg: MimicDuoConfig, *, metrics_path: Path | None = None):
        cfg.apply_overrides()
        self.cfg = cfg
        self.seed = int(cfg.seed)
        self.rng = np.random.default_rng(self.seed)
        mx.random.seed(self.seed)
        self.compute_dtype = mx.bfloat16 if str(cfg.compute_dtype) == "bfloat16" else mx.float32

        # 1. Robot constants & zero-copy mmap BONES-SEED library
        self.robot = G1RobotConst(cfg.g1_model)
        t1_shares_active = (
            float(cfg.tier1_moments_share) > 0.0
            or float(cfg.tier1_moments_late_share) > 0.0
            or float(cfg.tier1_postures_share) > 0.0
            or float(cfg.tier1_postures_late_share) > 0.0
        )
        t1_path = (
            resolve_tier1_tables_path(cfg.tier1_tables or None, cfg.mmap_dir, shares_active=t1_shares_active)
            if (cfg.reset_sampling == "failure_curriculum" and t1_shares_active)
            else None
        )
        self.tier1_tables_path = t1_path
        self.bones_lib = BonesMotionLibMLX(
            cfg.mmap_dir,
            q0_np=self.robot.q0_np,
            build_frame_tables=True,
            tier1_tables_path=t1_path,
            curr_cache_seed=self.seed if not cfg.curriculum_cache else None,
        )
        self.ref_last_i32 = self.bones_lib.last_i32

        # 2. Metal physics engine, zero-copy mmap bind & resident private tape ring
        self.w = int(cfg.num_envs)
        self.h = int(cfg.horizon)
        self.h_max = max(self.h, int(cfg.stage2_horizon) if int(cfg.stage2_horizon) > 0 else self.h)
        self.tp_w, self.tp_dz0, self.tp_dtilt0 = (
            float(cfg.term_penalty[0]),
            float(cfg.term_penalty[1]),
            float(cfg.term_penalty[2]),
        )
        self.sim = G1MetalSim(
            num_worlds=self.w,
            substeps=int(cfg.g1_substeps),
            dt=float(cfg.g1_dt),
            max_iterations=int(cfg.g1_max_iters),
            solver_tol=1e-4,
            floor_friction=float(cfg.train_floor_friction),
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            model_path=cfg.g1_model,
            robot_const=self.robot,
        )
        self.sim.bind_bones_ref_mmap(self.bones_lib)
        self.sim.alloc_tape_ring(max_slots=self.h_max, substeps=int(cfg.g1_substeps), num_worlds=self.w)
        self.task_ops = G1MetalTaskOps(sim=self.sim)

        # 3. Actor-only analytic Capsule Self-Collision & Deadzone Joint-Angle Tracking
        self.w_q_track = float(cfg.w_q_track)
        self.q_track_deadzone = float(cfg.q_track_deadzone)
        _q_scale_f = float(self.w_q_track * MAX_REWARD)
        _q_dz_f = float(self.q_track_deadzone)

        @mx.compile
        def _qtrack_dq_fn(q_post_hw: mx.array, ref_q_hw: mx.array) -> mx.array:
            return compute_deadzone_huber_qtrack_dq(q_post_hw, ref_q_hw, _q_scale_f, _q_dz_f)

        @mx.compile
        def _qtrack_sc_merged_fn(q_post_hw: mx.array, ref_q_hw: mx.array, sc_dq_hw: mx.array) -> mx.array:
            return sc_dq_hw + compute_deadzone_huber_qtrack_dq(
                q_post_hw, ref_q_hw, _q_scale_f, _q_dz_f, sc_dq_hw=sc_dq_hw
            )

        self._compiled_qtrack_dq = _qtrack_dq_fn
        self._compiled_qtrack_sc_merged = _qtrack_sc_merged_fn

        self.sc_cost: G1MetalCapsuleSC | None = (
            G1MetalCapsuleSC(
                leg_weight=float(cfg.sc_leg_weight),
                leg_margin=float(cfg.sc_leg_margin),
                body_weight=float(cfg.sc_body_weight),
                body_margin=float(cfg.sc_body_margin),
                body_floor=float(cfg.sc_body_floor),
                skip_leg_pairs=True,
                quad_barrier=False,
                project_soft_limits=bool(cfg.sc_project_soft_limits),
                soft_limit_ratio=float(cfg.sc_soft_limit_ratio),
                bin_path=cfg.sc_bin,
                ctx=self.sim.ctx,
            )
            if (float(cfg.sc_leg_weight) > 0.0 or float(cfg.sc_body_weight) > 0.0)
            else None
        )

        # 4. Observation geometry & Z2 mirror-pooled running normalizers
        self.obs_hist = int(cfg.obs_hist)
        self.goal_offsets = tuple(int(x) for x in cfg.goal_offsets)
        self.goal_steps = len(self.goal_offsets)
        self.goal_offsets_mx = mx.array(self.goal_offsets, dtype=mx.int32)
        self.use_pi_body = bool(cfg.actor_pi_body)
        self.pi_body_dim = BM_PI_BODY_DIM if self.use_pi_body else 0
        self.anc_a_dim = 6
        self.hist_dim = self.obs_hist * PROPRIO_DIM
        self.goal_dim = self.goal_steps * GOAL_FRAME_DIM
        self.actor_obs_dim = self.hist_dim + self.anc_a_dim + self.pi_body_dim + self.goal_dim
        self.critic_obs_dim = PROPRIO_DIM + ANCHOR_DIM + BM_ROOT_ERR_DIM + BM_MBERR_DIM + self.goal_dim + XI_DIM
        self._pi_prop_off = (self.obs_hist - 1) * PROPRIO_DIM
        self._pi_body_off = self.hist_dim + self.anc_a_dim
        self._a_gref_off = self.actor_obs_dim - self.goal_dim
        self.action_dim = G1_NU
        self.action_range = float(cfg.action_range)

        self.aobs_sym = build_aobs_map("deployable", self.obs_hist, self.goal_steps, use_pi_body=self.use_pi_body)
        self.cobs_sym = build_cobs_map(self.goal_steps, True)
        self.actor_obs_norm = FastRunningNorm(self.actor_obs_dim, eps=float(cfg.obs_norm_eps), sym_map=self.aobs_sym)
        self.critic_obs_norm = FastRunningNorm(self.critic_obs_dim, eps=float(cfg.obs_norm_eps), sym_map=self.cobs_sym)

        # 5. Actor (+ EMA shadow) & Double Critic (+ Polyak target)
        goal_enc_dim = int(cfg.goal_enc_dim)
        goal_skip_dim = (
            min(max(int(cfg.pi_skip), 0), self.goal_steps) * GOAL_FRAME_DIM if goal_enc_dim > 0 else 0
        )
        actor_kw: dict[str, Any] = dict(
            input_dim=self.actor_obs_dim,
            action_dim=self.action_dim,
            goal_dim=self.goal_dim if goal_enc_dim > 0 else 0,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=tuple(int(x) for x in cfg.goal_enc_hidden),
            goal_skip_dim=goal_skip_dim,
            hidden_dims=tuple(int(x) for x in cfg.actor_hidden_dims),
            mean_scale=float(cfg.actor_mean_scale),
            std_scale=float(cfg.actor_mean_scale),
            log_std_min=float(cfg.log_std_min),
            log_std_max=float(cfg.log_std_max),
            std_bias_init=float(cfg.std_bias_init),
            action_head_beta=float(cfg.action_head_beta),
            obs_sym_map=self.aobs_sym,
            seed=self.seed,
        )
        self.actor = FlashSACActor(**actor_kw)
        self.eval_actor = FlashSACActor(**actor_kw)
        self.eval_actor.update(tree_map(lambda a: mx.array(a), self.actor.parameters()))

        critic_kw: dict[str, Any] = dict(
            input_dim=self.critic_obs_dim,
            hidden_dim=int(cfg.critic_hidden),
            num_blocks=int(cfg.critic_blocks),
            num_qs=2,
            num_atoms=int(cfg.num_atoms),
            v_min=float(cfg.v_min),
            v_max=float(cfg.v_max),
            zero_init_head=bool(cfg.zero_init_critic_head),
            obs_sym_map=self.cobs_sym,
            seed=self.seed + 777,
        )
        self.critic = FlashSACDoubleCritic(**critic_kw)
        self.target_critic = FlashSACDoubleCritic(**critic_kw)
        self.target_critic.update(tree_map(lambda a: mx.array(a), self.critic.parameters()))

        # 6. Optimizers & Schedules (Polar-3 NorMuon + Input Whitening + Temperature Adam)
        self.v_updates_target = max(int(cfg.v_updates), 1)
        self.v_updates = max(int(cfg.early_v_updates), 1) if int(cfg.early_v_updates) > 0 else self.v_updates_target
        self.v_batch_size = int(cfg.v_batch_size)
        self.v_buf_iters = max(int(cfg.v_buf_iters), 1)
        self.v_bound = max(abs(float(cfg.v_min)), abs(float(cfg.v_max)))
        self.gamma = float(cfg.gamma)
        self.td_lambda = float(cfg.td_lambda)
        self.grad_clip = float(cfg.grad_clip)
        self.rms_clip_kappa = float(cfg.rms_clip_kappa)

        self.actor_opt = MimicDuoOptimizer(
            self.actor,
            lr_init=float(cfg.lr_actor),
            lr_peak=float(cfg.lr_actor),
            lr_mid=float(cfg.lr_actor_mid),
            lr_end=float(cfg.lr_actor_end),
            warmup_steps=int(cfg.lr_warmup_iters),
            lr_mid_step=int(cfg.lr_mid_iters),
            decay_steps=max(int(cfg.lr_decay_iters), 1),
            weight_decay=float(cfg.actor_wd),
            max_norm=0.0,  # Explicit finite-guarded grad_clip applied before actor step
            muon_steps=int(cfg.muon_steps),
            muon_lr_mult=float(cfg.muon_lr_mult),
            pi_muon_in=bool(cfg.pi_muon_in),
            pi_white=float(cfg.pi_white),
            pi_white_every=int(cfg.pi_white_every),
            pi_white_in_only=bool(cfg.pi_white_in_only),
            ema_tau=float(cfg.actor_ema_tau),
            ema_tau_start=float(cfg.ema_tau_start),
            ema_tau_mid=float(cfg.ema_tau_mid),
            ema_mid_steps=int(cfg.ema_mid_steps),
            ema_end_steps=int(cfg.ema_end_steps),
            ema_ramp_steps=int(cfg.ema_ramp_steps),
            compute_dtype=self.compute_dtype,
        )

        crit_mult = self.v_updates_target
        self.critic_opt = MimicDuoOptimizer(
            self.critic,
            lr_init=float(cfg.lr_critic),
            lr_peak=float(cfg.lr_critic),
            lr_mid=float(cfg.lr_critic_mid),
            lr_end=float(cfg.lr_critic_end),
            warmup_steps=int(cfg.lr_warmup_iters) * crit_mult,
            lr_mid_step=int(cfg.lr_mid_iters) * crit_mult,
            decay_steps=max(int(cfg.lr_decay_iters) * crit_mult, 1),
            max_norm=self.grad_clip,
            muon_steps=int(cfg.muon_steps),
            muon_lr_mult=float(cfg.muon_lr_mult),
            ema_tau=float(cfg.tau),
            ema_tau_start=None,
            compute_dtype=self.compute_dtype,
        )

        temp_decay = int(cfg.temp_lr_decay_iters) if int(cfg.temp_lr_decay_iters) > 0 else int(cfg.lr_decay_iters)
        self.temp_opt = TemperatureOptimizer(
            action_dim=self.action_dim,
            target_sigma=float(cfg.target_sigma),
            temp_init=float(cfg.temp_init),
            lr_init=float(cfg.lr_actor),
            lr_peak=float(cfg.lr_actor),
            lr_end=float(cfg.lr_actor_end),
            warmup_steps=int(cfg.lr_warmup_iters),
            decay_steps=max(temp_decay, 1),
        )
        self.reward_norm = FastRewardNormalizer(gamma=self.gamma, g_max=5.0)
        self.reward_norm._ensure_g_r(self.w)

        # 7. Curriculum, OracleBranch, Exam & RealPhysicsEMAStream
        self.startup_cfg = StartupAlignConfig(
            fresh_mode=str(cfg.fresh_mode),  # type: ignore[arg-type]
            frame0_align_frac=float(cfg.frame0_align_frac),
            mid_pa_jitter=float(cfg.mid_pa_jitter),
            mid_hist_from_ref=bool(cfg.mid_hist_from_ref),
        )
        self.failure_curr: BonesFailureCurriculum | None = None
        if cfg.reset_sampling == "failure_curriculum":
            self.failure_curr = BonesFailureCurriculum(
                self.bones_lib,
                self.w,
                int(cfg.max_episode_steps),
                review_share=float(cfg.review_share),
                review_share_end=float(cfg.review_share_end),
                reverse_share=float(cfg.reverse_share),
                reverse_share_end=float(cfg.reverse_share_end),
                start_iters=int(cfg.review_start_iters),
                review_capacity=int(cfg.review_capacity),
                review_levels=int(cfg.review_levels),
                review_recent=int(cfg.review_recent),
                reverse_max_lead=int(cfg.reverse_max_lead),
                reverse_top_k=int(cfg.reverse_top_k),
                use_carried_states=True,
                carry_obs_hist_len=self.obs_hist,
                seed=self.seed,
                stage2_start_iter=int(cfg.stage2_start_iter),
                stage2_ramp_iters=int(cfg.stage2_ramp_iters),
                stage2_real_falls_only=bool(cfg.stage2_real_falls_only),
                stage2_real_falls_thresh=int(cfg.stage2_real_falls_thresh),
                real_fall_fallback_top_k=int(cfg.real_fall_fallback_top_k),
                frontier_share=float(cfg.frontier_share),
                frontier_share_end=float(cfg.frontier_share_end),
                frontier_win_frames=int(cfg.frontier_win_frames),
                hard_floor_q=float(cfg.hard_floor_q),
                tier1_tables=t1_path,
                tier1_moments_share=float(cfg.tier1_moments_share),
                tier1_moments_late_share=float(cfg.tier1_moments_late_share),
                tier1_postures_share=float(cfg.tier1_postures_share),
                tier1_postures_late_share=float(cfg.tier1_postures_late_share),
                tier1_after_hard=False,
                tier1_stage2_scale=float(cfg.tier1_stage2_scale),
                curriculum_cache=cfg.curriculum_cache or None,
            )

        self.oracle_mgr: OracleBranchManager | None = None
        if float(cfg.oracle_branch_frac) > 0.0 and self.w >= 2:
            w_online = max(1, min(self.w - 1, int(self.w * (1.0 - float(cfg.oracle_branch_frac)))))
            self.oracle_mgr = OracleBranchManager(
                total_envs=self.w,
                w_online=w_online,
                branch_frac=float(cfg.oracle_branch_frac),
                branch_start=w_online,
                branch_count=self.w - w_online,
                obs_hist=self.obs_hist,
                proprio_dim=PROPRIO_DIM,
                hard_frac=float(cfg.oracle_hard_frac),
                hard_frac_end=float(cfg.oracle_hard_frac_end),
                branch_clean_physics=False,
                seed=self.seed,
            )
            if self.failure_curr is not None:
                self.failure_curr.attach_oracle_pool(self.oracle_mgr.pool, online_envs=0)

        self.exam_adapter = MetalExamEngineAdapter(
            self.sim,
            self.task_ops,
            self.bones_lib,
            term_penalty=cfg.term_penalty,
            w_action_rate=float(cfg.w_action_rate),
            floor_friction=1.0,
        )
        self.exam_runner: BonesFastExam | None = (
            BonesFastExam(
                self.bones_lib,
                self.exam_adapter,
                robot=self.robot,
                width=int(cfg.exam_width),
                incremental=bool(cfg.exam_incremental),
                first_frac=float(cfg.exam_first_frac),
                near_thresh=float(cfg.exam_near_thresh),
                rot_period=int(cfg.exam_rot_period),
                exam_start_iter=int(cfg.exam_start_iter),
                exam_every_iters=int(cfg.exam_every_iters),
                exam_every_iters_stage2=int(cfg.exam_every_iters_stage2),
                reexam_include_mirror=bool(cfg.exam_reexam_mirror),
                floor_friction=1.0,
                residual_action=True,
                action_range=self.action_range,
                obs_hist=self.obs_hist,
                goal_steps=self.goal_steps,
                goal_offsets=self.goal_offsets,
                use_pi_body=self.use_pi_body,
                segment=int(cfg.exam_segment),
                runup=int(cfg.exam_runup),
                track_ori_bad=bool(cfg.exam_track_ori_bad),
                compute_dtype=self.compute_dtype,
                seed=self.seed,
            )
            if int(cfg.exam_every_iters) > 0
            else None
        )

        self.ema_stream: RealPhysicsEMAStream | None = (
            RealPhysicsEMAStream(
                self.bones_lib,
                engine=self.exam_adapter,
                robot=self.robot,
                width=int(cfg.ema_stream_width),
                steps_per_iter=int(cfg.ema_stream_steps),
                burn_in_steps=int(cfg.ema_stream_burn_in),
                start_iter=int(cfg.ema_stream_start_iter),
                frac=float(cfg.ema_stream_frac),
                floor_friction=1.0,
                residual_action=True,
                action_range=self.action_range,
                obs_hist=self.obs_hist,
                goal_steps=self.goal_steps,
                goal_offsets=self.goal_offsets,
                deployable=True,
                use_pi_body=self.use_pi_body,
                priority_mix=float(cfg.ema_stream_priority_mix),
                compute_dtype=self.compute_dtype,
                seed=self.seed + 31,
            )
            if float(cfg.ema_stream_frac) > 0.0
            else None
        )

        # 8. Activation flags, reset_push ramp, survival barrier, static constants
        self.actor_fail_penalty = float(cfg.actor_fail_penalty)
        self.actor_fail_activated: bool = (self.actor_fail_penalty > 0.0) and (int(cfg.actor_fail_start_iter) <= 1)
        self.ema_stream_activated: bool = False
        self.stage2_horizon_switched: bool = False
        self.last_exam_iter: int | None = None
        self.exam_round: int = 0

        self.reset_push = float(cfg.reset_push)
        self.reset_push_size = float(cfg.reset_push_size)
        self.reset_push_no_start = bool(cfg.reset_push_no_start)
        self.reset_push_start_iter = int(cfg.reset_push_start_iter)
        self.reset_push_init_scale = float(min(max(float(cfg.reset_push_init_scale), 0.0), 1.0))
        self.reset_push_ramp_iters = max(int(cfg.reset_push_ramp_iters), 0)
        self.reset_push_activated = not (self.reset_push > 0.0 and self.reset_push_start_iter > 1)
        self.reset_push_act_iter: int | None = 1 if self.reset_push_activated else None
        self.reset_push_scale: float = (
            0.0
            if not self.reset_push_activated
            else (self.reset_push_init_scale if self.reset_push_ramp_iters > 0 else 1.0)
        )
        rpl = np.empty((1, G1_NV), dtype=np.float32)
        rpl[0, 0:3] = 0.6 * self.reset_push_size
        rpl[0, 3:6] = 1.2 * self.reset_push_size
        rpl[0, 6:35] = 1.5 * self.reset_push_size
        self._reset_push_lim_np = rpl

        # Per-env max episode steps
        if int(cfg.max_episode_steps) > 125:
            mep = np.full((self.w,), int(cfg.max_episode_steps), dtype=np.int32)
            mep[: (3 * self.w) // 4] = 125
            self.max_ep_per_env_np = mep
        else:
            self.max_ep_per_env_np = np.full((self.w,), int(cfg.max_episode_steps), dtype=np.int32)
        self.max_ep_per_env_mx = mx.array(self.max_ep_per_env_np, dtype=mx.int32)

        # Static GPU index buffers & counters
        self._idx_cur = mx.arange(self.w, dtype=mx.int32)
        self._idx_prev = mx.arange(self.w, 2 * self.w, dtype=mx.int32)
        self._zero_u8 = mx.zeros((self.w,), dtype=mx.uint8)
        self._rng_counter_val: int = 0
        self.norm_stride = max(self.h // 4, 1)
        self.use_saved_actor_cache: bool = bool(cfg.use_saved_actor_cache)
        self._gamma_weights_cache: dict[tuple[int, ...], mx.array] = {}

        # Critic 2-iteration ring buffer (list of up to v_buf_iters entries)
        self._v_ring_cobs: list[mx.array] = []
        self._v_ring_targ: list[mx.array] = []
        self._v_ring_valid: list[mx.array] = []
        self._v_ring_ptr: int = 0

        # Counters & last metrics
        self.env_steps: int = 0
        self.actor_updates: int = 0
        self.critic_updates: int = 0
        self.last_metrics: dict[str, float | int] = {}
        self.profiler = TimingRecorder(metrics_path=metrics_path)

        # Compile core MLX neural kernels once
        self._build_compiled_kernels()

        # Live environment state arrays (initialized via reset_all())
        self.q_cur: mx.array
        self.v_cur: mx.array
        self.ws_cur: mx.array
        self.pa_cur: mx.array
        self.frame_cur: mx.array
        self.ep_cur: mx.array
        self.fresh_cur: mx.array
        self.fric_cur: mx.array
        self.enc_cur: mx.array
        self.com_cur: mx.array
        self.hist_cur: mx.array  # [W, obs_hist * 93] bfloat16
        self.aobs_cur: mx.array  # [W, 1704] bfloat16
        self.cobs_cur: mx.array  # [W, 922] bfloat16

        mx.eval(
            self.actor.parameters(),
            self.eval_actor.parameters(),
            self.critic.parameters(),
            self.target_critic.parameters(),
        )
        self.reset_all()

    # ------------------------------------------------------------------
    # Compiled MLX Functions (Actor Fwd, Actor VJP, Critic Bootstrap & Train)
    # ------------------------------------------------------------------
    def _build_compiled_kernels(self) -> None:
        actor = self.actor
        critic = self.critic
        target_critic = self.target_critic
        actor_opt = self.actor_opt
        critic_opt = self.critic_opt
        compute_dtype = self.compute_dtype
        a_clip = float(self.actor_obs_norm.clip)
        c_clip = float(self.critic_obs_norm.clip)
        num_atoms = int(self.cfg.num_atoms)
        v_min = float(self.cfg.v_min)
        v_max = float(self.cfg.v_max)
        hlg_sigma_ratio = float(self.cfg.hlg_sigma_ratio)
        grad_clip = float(self.grad_clip)

        def _norm_clip(x: mx.array, mean: mx.array, inv_std: mx.array, clip_v: float) -> mx.array:
            return mx.clip((x.astype(mx.float32) - mean) * inv_std, -clip_v, clip_v)

        def _actor_fwd_core(
            params: dict[str, Any],
            aobs_raw: mx.array,
            a_mean: mx.array,
            a_istd: mx.array,
            eps: mx.array,
        ) -> tuple[mx.array, mx.array]:
            orig = actor.trainable_parameters()
            try:
                actor.update(params)
                x = _norm_clip(aobs_raw, a_mean, a_istd, a_clip)
                act, info = actor.sample_with_eps(x, eps, compute_dtype=compute_dtype)
                return act, info["log_prob"]
            finally:
                actor.update(orig)

        self._compiled_actor_fwd = mx.compile(_actor_fwd_core)

        def _actor_vjp_core(
            params: dict[str, Any],
            aobs_raw: mx.array,
            a_mean: mx.array,
            a_istd: mx.array,
            eps: mx.array,
            ga_phys: mx.array,
            d_logp: mx.array,
        ) -> tuple[dict[str, Any], mx.array]:
            flat_p = tree_flatten(params)
            p_keys = [k for k, _ in flat_p]
            p_vals = [v for _, v in flat_p]

            def _fn(*primals: mx.array) -> tuple[mx.array, mx.array]:
                p_tree = tree_unflatten(list(zip(p_keys, primals[:-1])))
                obs_f32 = primals[-1]
                orig = actor.trainable_parameters()
                try:
                    actor.update(p_tree)
                    x = _norm_clip(obs_f32, a_mean, a_istd, a_clip)
                    act, info = actor.sample_with_eps(x, eps, compute_dtype=compute_dtype)
                    return act, info["log_prob"]
                finally:
                    actor.update(orig)

            _, vjps = mx.vjp(_fn, [*p_vals, aobs_raw.astype(mx.float32)], [ga_phys, d_logp])
            d_params = tree_unflatten(list(zip(p_keys, vjps[:-1])))
            return d_params, vjps[-1]

        self._compiled_actor_vjp = mx.compile(_actor_vjp_core)

        def _actor_fwd_cache_core(
            params: dict[str, Any],
            aobs_raw: mx.array,
            a_mean: mx.array,
            a_istd: mx.array,
            eps: mx.array,
        ) -> tuple[mx.array, mx.array, tuple[mx.array, ...]]:
            orig = actor.trainable_parameters()
            try:
                actor.update(params)
                x = FlashSACActor.norm_clip_obs(aobs_raw, a_mean, a_istd, a_clip)
                return actor.sample_with_eps_cache(x, eps, compute_dtype=compute_dtype, save_obs=False)
            finally:
                actor.update(orig)

        self._compiled_actor_fwd_cache = mx.compile(_actor_fwd_cache_core)

        def _actor_bwd_dx_core(
            params: dict[str, Any],
            cache: tuple[mx.array, ...],
            aobs_raw: mx.array,
            a_mean: mx.array,
            a_istd: mx.array,
            ga_phys: mx.array,
            d_logp: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, ...]]:
            orig = actor.trainable_parameters()
            try:
                actor.update(params)
                x = FlashSACActor.norm_clip_obs(aobs_raw, a_mean, a_istd, a_clip)
                d_obs_n, dz = actor.backward_dx_from_cache(
                    cache, ga_phys, d_logp, observations=x, compute_dtype=compute_dtype
                )
                d_aobs_raw = FlashSACActor.norm_clip_obs_bwd(d_obs_n, aobs_raw, a_mean, a_istd, a_clip)
                return d_aobs_raw, dz
            finally:
                actor.update(orig)

        self._compiled_actor_bwd_dx = mx.compile(_actor_bwd_dx_core)

        def _actor_bwd_dw_core(
            params: dict[str, Any],
            caches: list[list[mx.array | None]],
            dzs: list[tuple[mx.array, ...]],
            weights_k_mx: mx.array,
        ) -> dict[str, Any]:
            orig = actor.trainable_parameters()
            try:
                actor.update(params)
                return actor.backward_dw_batched(
                    caches, dzs, weights_k_mx, has_obs=False, compute_dtype=compute_dtype
                )
            finally:
                actor.update(orig)

        self._compiled_actor_bwd_dw = mx.compile(_actor_bwd_dw_core)

        def _v_term_val_grad_core(
            t_params: dict[str, Any],
            cobs_raw: mx.array,
            c_mean: mx.array,
            c_istd: mx.array,
            boot_scale: mx.array,
        ) -> tuple[mx.array, mx.array]:
            def _fn(obs_f32: mx.array) -> mx.array:
                orig = target_critic.trainable_parameters()
                try:
                    target_critic.update(t_params)
                    x = _norm_clip(obs_f32, c_mean, c_istd, c_clip)
                    return target_critic.forward_values(x, compute_dtype=compute_dtype)
                finally:
                    target_critic.update(orig)

            outs, vjps = mx.vjp(_fn, [cobs_raw.astype(mx.float32)], [boot_scale])
            return outs[0], vjps[0]

        self._compiled_v_term_vg = mx.compile(_v_term_val_grad_core)

        def _v_mid_fwd_core(
            t_params: dict[str, Any],
            cobs_raw: mx.array,
            c_mean: mx.array,
            c_istd: mx.array,
        ) -> mx.array:
            orig = target_critic.trainable_parameters()
            try:
                target_critic.update(t_params)
                x = _norm_clip(cobs_raw, c_mean, c_istd, c_clip)
                return target_critic.forward_values(x, compute_dtype=compute_dtype)
            finally:
                target_critic.update(orig)

        self._compiled_v_mid_fwd = mx.compile(_v_mid_fwd_core)

        def _critic_step_core(
            c_params: dict[str, Any],
            t_params: dict[str, Any],
            c_state: dict[str, Any],
            cobs_mb: mx.array,
            targ_mb: mx.array,
            valid_mb: mx.array,
            c_mean: mx.array,
            c_istd: mx.array,
        ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], mx.array, mx.array]:
            def _loss_fn(p: dict[str, Any]) -> tuple[mx.array, mx.array]:
                orig = critic.trainable_parameters()
                try:
                    critic.update(p)
                    x = _norm_clip(cobs_mb, c_mean, c_istd, c_clip)
                    vals, logits = critic(x, compute_dtype=compute_dtype)
                    loss = hl_gauss_ce_loss(
                        logits,
                        targ_mb,
                        valid_mb,
                        num_atoms=num_atoms,
                        v_min=v_min,
                        v_max=v_max,
                        sigma_ratio=hlg_sigma_ratio,
                    )
                    return loss, mx.mean(vals)
                finally:
                    critic.update(orig)

            (loss_v, v_mean), grads = mx.value_and_grad(_loss_fn)(c_params)
            bad = ~mx.isfinite(loss_v)
            new_p, new_s, new_t = critic_opt.step_functional(
                c_params,
                grads,
                c_state,
                target_params=t_params,
                do_renorm=True,
                do_polyak=True,
            )
            assert new_t is not None
            out_p = tree_map(lambda o, n: mx.where(bad, o, n), c_params, new_p)
            out_t = tree_map(lambda o, n: mx.where(bad, o, n), t_params, new_t)
            out_s = tree_map(lambda o, n: mx.where(bad, o, n), c_state, new_s)
            return out_p, out_t, out_s, loss_v, v_mean

        self._compiled_critic_step = mx.compile(_critic_step_core)

        muon_specs = actor_opt._muon_specs
        adam_specs = actor_opt._adam_specs

        def _actor_opt_step_core(
            a_params: dict[str, Any],
            e_params: dict[str, Any],
            a_state: dict[str, Any],
            grads: dict[str, Any],
            phys_w_sum: mx.array,
            w_norm_const: mx.array,
            white_factors: dict[str, tuple[mx.array, mx.array]],
        ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], mx.array]:
            eff_w = mx.maximum(phys_w_sum / w_norm_const, 1.0)
            neg_inv = -1.0 / eff_w
            scaled_grads = tree_map(lambda g: g * neg_inv, grads)

            sq = mx.array(0.0, dtype=mx.float32)
            for spec in muon_specs:
                gp = _get_tree_value(scaled_grads, spec.wp_path).astype(mx.float32)
                gm = _get_tree_value(scaled_grads, spec.wm_path).astype(mx.float32)
                sq = sq + mx.sum(gp * gp) + mx.sum(gm * gm)
            for spec in adam_specs:
                g = _get_tree_value(scaled_grads, spec.path).astype(mx.float32)
                w_fac = 0.5 if spec.half_stored else 1.0
                sq = sq + w_fac * mx.sum(g * g)
            gn_raw = mx.sqrt(sq)

            bad_a = (~mx.isfinite(gn_raw)) | (phys_w_sum < 0.5)
            if grad_clip > 0.0:
                clip_s = mx.minimum(grad_clip / (gn_raw + 1e-8), 1.0)
            else:
                clip_s = mx.array(1.0, dtype=mx.float32)
            g_mult = mx.where(bad_a, 0.0, clip_s)
            clipped_grads = tree_map(lambda g: g * g_mult, scaled_grads)

            new_p, new_s, new_e = actor_opt.step_functional(
                a_params,
                clipped_grads,
                a_state,
                white_factors=white_factors if white_factors else None,
                target_params=e_params,
                do_renorm=True,
                do_polyak=True,
            )
            assert new_e is not None
            out_p = tree_map(lambda o, n: mx.where(bad_a, o, n), a_params, new_p)
            out_e = tree_map(lambda o, n: mx.where(bad_a, o, n), e_params, new_e)
            out_s = tree_map(lambda o, n: mx.where(bad_a, o, n), a_state, new_s)
            return out_p, out_e, out_s, gn_raw

        self._compiled_actor_opt_step = mx.compile(_actor_opt_step_core)

        fail_p = float(self.actor_fail_penalty)
        fail_tz = float(self.cfg.actor_fail_tau_z)
        fail_tg = float(self.cfg.actor_fail_tau_g)

        def _batched_actor_fail_dq_core(q_hw: mx.array, ref_q_hw: mx.array, gr_hw: mx.array) -> mx.array:
            _, _, dq = actor_fail_penalty_and_grad(
                q_hw,
                ref_q_hw,
                P=fail_p,
                z0=TERM_HEIGHT,
                g0=TERM_TILT,
                tau_z=fail_tz,
                tau_g=fail_tg,
                weight=gr_hw,
                quat_order="xyzw",
            )
            return dq

        self._compiled_actor_fail_dq = mx.compile(_batched_actor_fail_dq_core)

        inv_th = 1.0 / float(TERM_HEIGHT)
        inv_tt = 1.0 / float(TERM_TILT)
        inv_nm_span = 1.0 / (1.0 - float(NEAR_MISS_START))
        nm_start = float(NEAR_MISS_START)

        def _batched_near_miss_core(q_hw: mx.array, ref_q_hw: mx.array) -> mx.array:
            dz = mx.abs(ref_q_hw[:, 2] - q_hw[:, 2])
            rzz_sim = 1.0 - 2.0 * (q_hw[:, 3] * q_hw[:, 3] + q_hw[:, 4] * q_hw[:, 4])
            rzz_ref = 1.0 - 2.0 * (ref_q_hw[:, 3] * ref_q_hw[:, 3] + ref_q_hw[:, 4] * ref_q_hw[:, 4])
            dtilt = mx.abs(rzz_ref - rzz_sim)
            margin = mx.maximum(dz * inv_th, dtilt * inv_tt)
            return mx.clip((margin - nm_start) * inv_nm_span, 0.0, 1.0)

        self._compiled_near_miss = mx.compile(_batched_near_miss_core)

    def _get_gamma_weights_mx(self, h: int) -> mx.array:
        return self._get_gamma_weights_for_steps(tuple(range(h)))

    def _get_gamma_weights_for_steps(self, steps: tuple[int, ...]) -> mx.array:
        arr = self._gamma_weights_cache.get(steps)
        if arr is None:
            arr = mx.array([float(self.gamma ** k) for k in steps], dtype=mx.float32)
            mx.eval(arr)
            self._gamma_weights_cache[steps] = arr
        return arr

    # ------------------------------------------------------------------
    # Reset Pool Sampling & GPU Observation Construction
    # ------------------------------------------------------------------
    def _sample_reset_states_np(self, frames_i32: np.ndarray) -> dict[str, np.ndarray]:
        """Generate G1 reset states (`q_xyzw`, `v`, DR, reset noise) matching `G1TrackingTask`."""
        w = int(frames_i32.shape[0])
        q_mx, v_mx, _ = self.bones_lib.decode_qpos_qvel(frames_i32, need_qvel=True)
        assert v_mx is not None
        mx.eval(q_mx, v_mx)
        q_xyzw = np.array(q_mx, dtype=np.float32, copy=True)
        v = np.array(v_mx, dtype=np.float32, copy=True)

        if self.cfg.reset_noise:
            u_pos = self.rng.uniform(-1.0, 1.0, size=(w, 3)).astype(np.float32) * np.array([0.05, 0.05, 0.01], dtype=np.float32)
            q_xyzw[:, :3] += u_pos
            u_rpy = self.rng.uniform(-1.0, 1.0, size=(w, 3)).astype(np.float32) * np.array([0.1, 0.1, 0.2], dtype=np.float32)
            dq = _axis_angle_to_quat_wxyz_np(u_rpy)
            q_w = np.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), axis=-1)
            q_w = _quat_mul_wxyz_np(dq, q_w)
            q_xyzw[:, 3] = q_w[:, 1]
            q_xyzw[:, 4] = q_w[:, 2]
            q_xyzw[:, 5] = q_w[:, 3]
            q_xyzw[:, 6] = q_w[:, 0]
            u_vel = self.rng.uniform(-1.0, 1.0, size=(w, 6)).astype(np.float32) * np.array(
                [0.5, 0.5, 0.2, 0.52, 0.52, 0.78], dtype=np.float32
            )
            v[:, :6] += u_vel
            u_j = self.rng.uniform(-0.1, 0.1, size=(w, G1_NU)).astype(np.float32)
            q_xyzw[:, 7:] = np.clip(q_xyzw[:, 7:] + u_j, self.robot.soft_lo_np[None, :], self.robot.soft_hi_np[None, :])

        if self.cfg.dr:
            friction = (0.3 + 0.9 * self.rng.random(w)).astype(np.float32)
            enc_bias = self.rng.uniform(-0.01, 0.01, size=(w, G1_NU)).astype(np.float32)
            com = self.rng.uniform(-1.0, 1.0, size=(w, 3)).astype(np.float32) * np.array([0.025, 0.05, 0.05], dtype=np.float32)
        else:
            friction = np.ones((w,), dtype=np.float32)
            enc_bias = np.zeros((w, G1_NU), dtype=np.float32)
            com = np.zeros((w, 3), dtype=np.float32)

        return {
            "q": q_xyzw,
            "v": v,
            "prev_a": np.zeros((w, G1_NU), dtype=np.float32),
            "frame": frames_i32.astype(np.int32, copy=True),
            "ep": np.zeros((w,), dtype=np.int32),
            "friction": friction,
            "enc_bias": enc_bias,
            "com": com,
        }

    def _sample_reset_pool(self) -> dict[str, Any]:
        """Sample a fresh W-env reset pool with FailureCurriculum, CarryBank, StartupAlign & reset_push."""
        w = self.w
        if self.failure_curr is not None:
            pool = self.failure_curr.sample_reset_pool(num_envs=w, rng=self.rng)
            rst_frames = pool["frames"]
            rst_bins = pool["bins"]
            rst_max_ep = pool["max_ep"]
            rst_at_start = pool["at_start"]
            rst_rv_target = pool["rv_target"]
            rst_rev_target = pool["rev_target"]
            rst_rev_lead = pool["rev_lead"]
        else:
            # Uniform clip+frame sampling fallback
            c_ids = self.rng.integers(0, self.bones_lib.n_clips, size=w)
            starts = self.bones_lib.starts_i32_np[c_ids]
            lens = np.maximum(self.bones_lib.lengths_i32_np[c_ids] - 1, 1)
            rst_frames = (starts + (self.rng.integers(0, 1 << 31, size=w) % lens)).astype(np.int32)
            rst_bins = (self.bones_lib.clip_bin_offset_i32_np[c_ids] + (rst_frames - starts) // 50).astype(np.int32)
            rst_max_ep = self.max_ep_per_env_np.copy()
            rst_at_start = rst_frames == starts
            rst_rv_target = np.full((w,), -1, dtype=np.int32)
            rst_rev_target = np.full((w,), -1, dtype=np.int32)
            rst_rev_lead = np.zeros((w,), dtype=np.int32)

        if self.startup_cfg.frame0_align_frac > 0.0:
            inject_frame0_resets_inplace(
                rst_frames,
                rst_at_start,
                self.bones_lib.starts_i32_np,
                self.bones_lib.clip_id_i32_np,
                self.startup_cfg.frame0_align_frac,
                rst_bins=rst_bins if self.failure_curr is not None else None,
                clip_bin_offset=self.bones_lib.clip_bin_offset_i32_np if self.failure_curr is not None else None,
                rng=self.rng,
            )

        st = self._sample_reset_states_np(rst_frames)

        used_carry = np.zeros((w,), dtype=bool)
        carry_hist_f16: np.ndarray | None = None
        if self.failure_curr is not None and self.failure_curr.carry_bank is not None:
            carry_hist_f16 = np.zeros((w, self.obs_hist, PROPRIO_DIM), dtype=np.float16)
            used_carry = self.failure_curr.carry_bank.lookup_and_apply(
                rst_frames,
                rst_bins,
                rst_at_start,
                st["q"],
                st["v"],
                st["prev_a"],
                rst_hist=carry_hist_f16,
            )
            st["frame"] = rst_frames.copy()

        mid_hist_mask = (~rst_at_start) & (~used_carry)
        rst_from_start = rst_at_start | used_carry

        if self.reset_push > 0.0 and self.reset_push_scale > 0.0:
            push_m = (self.rng.random(w) < self.reset_push) & (~used_carry)
            if self.reset_push_no_start:
                push_m = push_m & (~rst_at_start)
            if np.any(push_m):
                dv = self.rng.uniform(-1.0, 1.0, size=(w, G1_NV)).astype(np.float32) * (
                    self._reset_push_lim_np * float(self.reset_push_scale)
                )
                st["v"][push_m] += dv[push_m]

        _, rst_fresh = apply_startup_reset_alignment(
            rst_at_start,
            used_carry,
            st["prev_a"],
            self.startup_cfg,
            legacy_fresh_val=not (self.cfg.dr or self.cfg.reset_noise),
            rng=self.rng,
            inplace=True,
        )

        return {
            "q": st["q"],
            "v": st["v"],
            "prev_a": st["prev_a"],
            "frame": rst_frames,
            "ep": st["ep"],
            "is_fresh": rst_fresh,
            "friction": st["friction"],
            "enc_bias": st["enc_bias"],
            "com": st["com"],
            "rst_from_start": rst_from_start,
            "rst_rv_target": rst_rv_target,
            "rst_rev_target": rst_rev_target,
            "rst_rev_lead": rst_rev_lead,
            "rst_max_ep": rst_max_ep,
            "used_carry": used_carry,
            "mid_hist_mask": mid_hist_mask,
            "carry_hist_f16": carry_hist_f16,
        }

    def _obs_from_reset(
        self,
        q_mx: mx.array,
        v_mx: mx.array,
        pa_mx: mx.array,
        fr_mx: mx.array,
        fric_mx: mx.array,
        enc_mx: mx.array,
        com_mx: mx.array,
        *,
        mid_hist_mask_np: np.ndarray | None = None,
        fr_np: np.ndarray | None = None,
        enc_np: np.ndarray | None = None,
        rng_cnt_mx: mx.array | None = None,
        step_salt: int = 1337,
        need_aobs: bool = True,
    ) -> tuple[mx.array | None, mx.array | None, mx.array]:
        """Compute `(hist_bf16 [N, H*93], aobs_bf16 [N, 1704], cobs_bf16 [N, 922])` on Metal GPU."""
        n = int(fr_mx.shape[0])
        mat = self.task_ops.bones_materialize_ref(
            self.ref_last_i32,
            fr_mx,
            goal_offsets=self.goal_offsets_mx,
            goal_steps=self.goal_steps,
            out_qpos=True,
            out_qvel=False,
            out_bpos=True,
            out_bquat=True,
            out_blin=True,
            out_bang=True,
            out_goal_bf16=True,
        )
        z_fresh = self._zero_u8[:n] if n <= self.w else mx.zeros((n,), dtype=mx.uint8)
        ob = self.task_ops.kin_bm_obs_rew_fwd(
            q_mx,
            v_mx,
            pa_mx,
            pa_mx,
            mat.qpos,
            mat.bpos,
            mat.bquat,
            mat.blin,
            mat.bang,
            with_term_penalty=True,
            residual_action=True,
            action_rate_setpoint=True,
            tp_w=self.tp_w,
            tp_dz0=self.tp_dz0,
            tp_dtilt0=self.tp_dtilt0,
            w_action_rate=float(self.cfg.w_action_rate),
            anchor_pelvis=True,
            compute_mberr=True,
            enc_bias=enc_mx,
            is_fresh=z_fresh,
        )

        # Critic obs [N, 922] bfloat16: [prop(93), anc(9), rerr(4), mberr(239), goal(544), xi_n(33)]
        xi_n = mx.concatenate(
            [
                ((fric_mx - 0.75) / 0.45)[:, None],
                enc_mx * 100.0,
                com_mx * 20.0,
            ],
            axis=-1,
        ).astype(mx.bfloat16)
        cobs = mx.concatenate(
            [
                ob.proprio.astype(mx.bfloat16),
                ob.anchor_rel.astype(mx.bfloat16),
                ob.root_err.astype(mx.bfloat16),
                ob.mberr.astype(mx.bfloat16),
                mat.goal_bf16,
                xi_n,
            ],
            axis=-1,
        )
        if not need_aobs:
            return None, None, cobs

        prop_a = ob.proprio
        anc6_a = ob.anchor_rel[:, 3:9]
        if self.cfg.obs_noise:
            u_p = mx.random.uniform(low=-1.0, high=1.0, shape=prop_a.shape, dtype=mx.float32)
            prop_a = prop_a + u_p * self.robot.proprio_noise_lim[None, :]
            u_a = mx.random.uniform(low=-1.0, high=1.0, shape=anc6_a.shape, dtype=mx.float32)
            anc6_a = anc6_a + u_a * self.robot.anchor_noise_lim[None, :]

        prop_bf16 = prop_a.astype(mx.bfloat16)
        anc6_bf16 = anc6_a.astype(mx.bfloat16)

        if mid_hist_mask_np is not None and self.startup_cfg.mid_hist_from_ref and self.obs_hist > 1 and np.any(mid_hist_mask_np):
            if fr_np is not None:
                clip_start_mx = mx.array(
                    self.bones_lib.starts_i32_np[self.bones_lib.clip_id_i32_np[fr_np]],
                    dtype=mx.int32,
                )
            else:
                clip_start_mx = self.bones_lib.starts_i32[self.bones_lib.clip_id_i32[fr_mx]]
            mid_mask_mx = mx.array(mid_hist_mask_np.astype(np.uint8, copy=False), dtype=mx.uint8)
            if rng_cnt_mx is None:
                rng_cnt_mx = mx.array([self._rng_counter_val], dtype=mx.uint32)
            hist_flat = self.task_ops.fill_mid_hist_bones(
                prop_bf16,
                fr_mx,
                clip_start_mx,
                mid_mask_mx,
                enc_bias=enc_mx,
                obs_hist=self.obs_hist,
                obs_noise=bool(self.cfg.obs_noise),
                step_salt=int(step_salt),
                rng_counter=rng_cnt_mx,
                prop_noise_lim=self.robot.proprio_noise_lim,
            )
        else:
            hist_flat = mx.broadcast_to(prop_bf16[:, None, :], (n, self.obs_hist, PROPRIO_DIM)).reshape(
                n, self.hist_dim
            )

        if self.use_pi_body:
            pi_pad = mx.zeros((n, self.pi_body_dim), dtype=mx.bfloat16)
            aobs = mx.concatenate([hist_flat, anc6_bf16, pi_pad, mat.goal_bf16], axis=-1)
            aobs = self.task_ops.pi_body_fwd(
                aobs, fr_mx, self.ref_last_i32, prop_off=self._pi_prop_off, pi_off=self._pi_body_off
            )
        else:
            aobs = mx.concatenate([hist_flat, anc6_bf16, mat.goal_bf16], axis=-1)

        return hist_flat, aobs, cobs

    def reset_all(self) -> None:
        """Initialize all `num_envs` live worlds from a fresh curriculum reset pool."""
        rst = self._sample_reset_pool()
        if self.failure_curr is not None:
            self.failure_curr.env_from_start[:] = rst["rst_from_start"]
            self.failure_curr.env_rv_target[:] = rst["rst_rv_target"]
            self.failure_curr.env_rev_target[:] = rst["rst_rev_target"]
            self.failure_curr.env_rev_lead[:] = rst["rst_rev_lead"]
            self.max_ep_per_env_np[:] = rst["rst_max_ep"]
            self.max_ep_per_env_mx = mx.array(self.max_ep_per_env_np, dtype=mx.int32)

        self.q_cur = mx.array(rst["q"], dtype=mx.float32)
        self.v_cur = mx.array(rst["v"], dtype=mx.float32)
        self.ws_cur = mx.zeros((self.w, G1_NV), dtype=mx.float32)
        self.pa_cur = mx.array(rst["prev_a"], dtype=mx.float32)
        self.frame_cur = mx.array(rst["frame"], dtype=mx.int32)
        self.ep_cur = mx.array(rst["ep"], dtype=mx.int32)
        self.fresh_cur = mx.array(rst["is_fresh"], dtype=mx.uint8)
        self.fric_cur = mx.array(rst["friction"], dtype=mx.float32)
        self.enc_cur = mx.array(rst["enc_bias"], dtype=mx.float32)
        self.com_cur = mx.array(rst["com"], dtype=mx.float32)

        hist_f, aobs_f, cobs_f = self._obs_from_reset(
            self.q_cur, self.v_cur, self.pa_cur, self.frame_cur,
            self.fric_cur, self.enc_cur, self.com_cur,
            mid_hist_mask_np=rst["mid_hist_mask"],
            fr_np=rst["frame"],
            enc_np=rst["enc_bias"],
            need_aobs=True,
        )
        assert hist_f is not None and aobs_f is not None
        self.hist_cur = hist_f
        self.aobs_cur = aobs_f
        self.cobs_cur = cobs_f
        if self.oracle_mgr is not None and self.oracle_mgr.trail is not None:
            self.oracle_mgr.trail.reset()
        mx.eval(
            self.q_cur, self.v_cur, self.ws_cur, self.pa_cur, self.frame_cur,
            self.ep_cur, self.fresh_cur, self.fric_cur, self.enc_cur, self.com_cur,
            self.hist_cur, self.aobs_cur, self.cobs_cur,
        )

    # ------------------------------------------------------------------
    # OracleBranch & EMAStream Start Injection (100% GPU-Resident MLX)
    # ------------------------------------------------------------------
    def _inject_oracle_and_ema_starts(self) -> None:
        has_ora = self.oracle_mgr is not None and (
            self.oracle_mgr.pool.easy_count > 0 or self.oracle_mgr.pool.hard_count > 0
        )
        has_ema = self.ema_stream is not None and self.ema_stream.active
        if not (has_ora or has_ema):
            return

        w = self.w
        br_valid_full = np.zeros((w,), dtype=bool)
        ema_over_full = np.zeros((w,), dtype=bool)

        if has_ora and self.oracle_mgr is not None:
            (
                self.q_cur,
                self.v_cur,
                self.ws_cur,
                self.pa_cur,
                self.frame_cur,
                ep_n,
                fresh_n,
                hist_n,
                fric_n,
                enc_n,
                com_n,
                _,
            ) = self.oracle_mgr.inject_branch_starts_mx(
                self.q_cur,
                self.v_cur,
                self.ws_cur,
                self.pa_cur,
                self.frame_cur,
                ep_0=self.ep_cur,
                fresh_0=self.fresh_cur,
                hist_0=self.hist_cur,
                fric_0=self.fric_cur,
                enc_0=self.enc_cur,
                com_0=self.com_cur,
                rng=self.rng,
            )
            assert ep_n is not None and fresh_n is not None and hist_n is not None
            assert fric_n is not None and enc_n is not None and com_n is not None
            self.ep_cur = ep_n
            self.fresh_cur = fresh_n
            self.hist_cur = hist_n
            self.fric_cur = fric_n
            self.enc_cur = enc_n
            self.com_cur = com_n
            br_valid_full[self.oracle_mgr.branch_slice] = self.oracle_mgr._last_br_valid

        if has_ema and self.ema_stream is not None:
            (
                self.q_cur,
                self.v_cur,
                self.frame_cur,
                self.pa_cur,
                self.hist_cur,
                self.fresh_cur,
                ws_n,
                ep_n,
                fric_n,
                enc_n,
                com_n,
                aobs_n,
                ema_mask_mx,
            ) = self.ema_stream.overwrite_bptt_starts_mx(
                None,
                self.q_cur,
                self.v_cur,
                self.frame_cur,
                self.pa_cur,
                self.hist_cur,
                self.fresh_cur,
                horizon=self.h,
                rst_ws=self.ws_cur,
                rst_ep=self.ep_cur,
                rst_fric=self.fric_cur,
                rst_enc=self.enc_cur,
                rst_com=self.com_cur,
                rst_aobs=self.aobs_cur,
                require_active=True,
                rng=self.rng,
            )
            assert ws_n is not None and ep_n is not None and fric_n is not None
            assert enc_n is not None and com_n is not None and aobs_n is not None
            self.ws_cur = ws_n
            self.ep_cur = ep_n
            self.fric_cur = fric_n
            self.enc_cur = enc_n
            self.com_cur = com_n
            self.aobs_cur = aobs_n
            mx.eval(ema_mask_mx)
            ema_over_full = np.asarray(ema_mask_mx, dtype=bool)

        br_only_full = br_valid_full & (~ema_over_full)
        dirty_mask = ema_over_full | br_only_full
        if not np.any(dirty_mask):
            return

        if self.failure_curr is not None:
            self.failure_curr.env_from_start[dirty_mask] = ema_over_full[dirty_mask]
            self.failure_curr.env_rv_target[dirty_mask] = -1
            self.failure_curr.env_rev_target[dirty_mask] = -1

        dirty_ids = np.flatnonzero(dirty_mask)
        dirty_ids_mx = mx.array(dirty_ids, dtype=mx.int32)
        need_aobs_dirty = bool(np.any(br_only_full))
        d_hist_mx, d_aobs_mx, d_cobs_mx = self._obs_from_reset(
            self.q_cur[dirty_ids_mx],
            self.v_cur[dirty_ids_mx],
            self.pa_cur[dirty_ids_mx],
            self.frame_cur[dirty_ids_mx],
            self.fric_cur[dirty_ids_mx],
            self.enc_cur[dirty_ids_mx],
            self.com_cur[dirty_ids_mx],
            need_aobs=need_aobs_dirty,
        )
        self.cobs_cur[dirty_ids_mx] = d_cobs_mx

        if need_aobs_dirty and d_hist_mx is not None and d_aobs_mx is not None:
            d_is_br = br_only_full[dirty_ids]
            br_dirty_ids = dirty_ids[d_is_br]
            if br_dirty_ids.size > 0:
                br_local_mx = mx.array(np.flatnonzero(d_is_br), dtype=mx.int32)
                br_global_mx = mx.array(br_dirty_ids, dtype=mx.int32)
                self.hist_cur[br_global_mx] = d_hist_mx[br_local_mx]
                self.aobs_cur[br_global_mx] = d_aobs_mx[br_local_mx]
                if self.oracle_mgr is not None:
                    br_only_slice = br_only_full[self.oracle_mgr.branch_slice]
                    self.hist_cur, aobs_restored = self.oracle_mgr.restore_branch_obs_hist_mx(
                        self.hist_cur, self.aobs_cur, valid_mask_override=br_only_slice
                    )
                    assert aobs_restored is not None
                    self.aobs_cur = aobs_restored

            if self.use_pi_body and self.oracle_mgr is not None:
                sl_b = self.oracle_mgr.branch_slice
                skip_br_mx = mx.array(~br_only_full[sl_b], dtype=mx.uint8)
                br_aobs = self.task_ops.pi_body_fwd(
                    self.aobs_cur[sl_b],
                    self.frame_cur[sl_b],
                    self.ref_last_i32,
                    prop_off=self._pi_prop_off,
                    pi_off=self._pi_body_off,
                    skip_mask=skip_br_mx,
                )
                prefix = self.aobs_cur[: sl_b.start]
                suffix = self.aobs_cur[sl_b.stop :]
                parts = [p for p in (prefix, br_aobs, suffix) if int(p.shape[0]) > 0]
                self.aobs_cur = mx.concatenate(parts, axis=0)

    # ------------------------------------------------------------------
    # Critic Ring Buffer & Updates
    # ------------------------------------------------------------------
    def _reset_v_ring(self) -> None:
        self._v_ring_cobs.clear()
        self._v_ring_targ.clear()
        self._v_ring_valid.clear()
        self._v_ring_ptr = 0

    def _push_v_ring(self, cobs_hw: mx.array, targ_hw: mx.array, valid_hw: mx.array) -> None:
        if len(self._v_ring_cobs) < self.v_buf_iters:
            self._v_ring_cobs.append(cobs_hw)
            self._v_ring_targ.append(targ_hw)
            self._v_ring_valid.append(valid_hw)
        else:
            self._v_ring_cobs[self._v_ring_ptr] = cobs_hw
            self._v_ring_targ[self._v_ring_ptr] = targ_hw
            self._v_ring_valid[self._v_ring_ptr] = valid_hw
        self._v_ring_ptr = (self._v_ring_ptr + 1) % self.v_buf_iters

    def _run_critic_updates(self) -> tuple[mx.array, mx.array]:
        src_cobs = mx.concatenate(self._v_ring_cobs, axis=0) if len(self._v_ring_cobs) > 1 else self._v_ring_cobs[0]
        src_targ = mx.concatenate(self._v_ring_targ, axis=0) if len(self._v_ring_targ) > 1 else self._v_ring_targ[0]
        src_valid = mx.concatenate(self._v_ring_valid, axis=0) if len(self._v_ring_valid) > 1 else self._v_ring_valid[0]
        cur_n = int(src_targ.shape[0])
        mb = min(self.v_batch_size, cur_n)

        c_params = self.critic.trainable_parameters()
        t_params = self.target_critic.trainable_parameters()
        c_state = self.critic_opt.state
        c_mean = self.critic_obs_norm.mean
        c_istd = self.critic_obs_norm.inv_std

        v_loss_last = mx.array(0.0, dtype=mx.float32)
        v_mean_last = mx.array(0.0, dtype=mx.float32)

        for _ in range(self.v_updates):
            idx = mx.random.randint(0, cur_n, shape=(mb,), dtype=mx.int32)
            cobs_mb = src_cobs[idx]
            targ_mb = src_targ[idx]
            valid_mb = src_valid[idx]
            c_params, t_params, c_state, v_loss_last, v_mean_last = self._compiled_critic_step(
                c_params, t_params, c_state, cobs_mb, targ_mb, valid_mb, c_mean, c_istd
            )

        self.critic.update(c_params)
        self.target_critic.update(t_params)
        self.critic_opt.state = c_state
        return v_loss_last, v_mean_last

    # ------------------------------------------------------------------
    # Stage-1 -> Stage-2 Horizon / Reset-Push / Activation Helpers
    # ------------------------------------------------------------------
    def switch_stage2_horizon(self) -> None:
        new_h = int(self.cfg.stage2_horizon) if int(self.cfg.stage2_horizon) > 0 else self.h
        assert new_h <= self.h_max, f"stage2_horizon={new_h} > h_max={self.h_max}"
        self.h = new_h
        self.v_updates = self.v_updates_target
        self.norm_stride = max(self.h // 4, 1)
        self._reset_v_ring()
        self.stage2_horizon_switched = True

    def update_reset_push_scale(self, current_iter: int) -> float:
        if not self.reset_push_activated or self.reset_push_act_iter is None:
            self.reset_push_scale = 0.0
            return 0.0
        if self.reset_push_ramp_iters <= 0:
            self.reset_push_scale = 1.0
        else:
            prog = min(max(float(current_iter - self.reset_push_act_iter) / float(self.reset_push_ramp_iters), 0.0), 1.0)
            self.reset_push_scale = self.reset_push_init_scale + (1.0 - self.reset_push_init_scale) * prog
        return self.reset_push_scale

    # ------------------------------------------------------------------
    # Main Training Iteration (Forward BPTT + Backward + Opt + Aux)
    # ------------------------------------------------------------------
    def step_iter(
        self,
        it_num: int,
        *,
        update_norms: bool = True,
        apply_actor_step: bool = True,
        apply_critic_step: bool = True,
        run_aux_schedules: bool = True,
    ) -> dict[str, Any]:
        """Run one complete MimicDuo training iteration and record per-phase timings."""
        t_iter0 = time.perf_counter()
        w, h = self.w, self.h
        vu_run = int(self.v_updates)
        gam = self.gamma
        ema_stream_ms = 0.0
        exam_ms = 0.0

        # 0. Scheduled activations (EMAStream burn-in, Actor-only fail barrier, delayed reset_push)
        if run_aux_schedules:
            if self.ema_stream is not None and (not self.ema_stream_activated):
                if self.ema_stream.should_activate(it_num):
                    t_em0 = time.perf_counter()
                    self.ema_stream.burn_in(self.eval_actor, self.actor_obs_norm)
                    ema_stream_ms += (time.perf_counter() - t_em0) * 1000.0
                    self.ema_stream_activated = True

            if self.actor_fail_penalty > 0.0 and (not self.actor_fail_activated):
                if it_num >= int(self.cfg.actor_fail_start_iter):
                    self.actor_fail_activated = True

            if self.reset_push > 0.0 and (not self.reset_push_activated):
                if it_num >= self.reset_push_start_iter:
                    self.reset_push_activated = True
                    self.reset_push_act_iter = it_num
                    self.update_reset_push_scale(it_num)
            elif self.reset_push > 0.0 and self.reset_push_activated and self.reset_push_ramp_iters > 0:
                self.update_reset_push_scale(it_num)

        # 1. Reset pool preparation + OracleBranch / EMAStream start injection
        sync_phases = bool(self.cfg.sync_phase_timers)
        eval_phase = mx.eval if sync_phases else mx.async_eval

        t_rst0 = time.perf_counter()
        self._inject_oracle_and_ema_starts()

        rst = self._sample_reset_pool()
        rst_q_mx = mx.array(rst["q"], dtype=mx.float32)
        rst_v_mx = mx.array(rst["v"], dtype=mx.float32)
        rst_pa_mx = mx.array(rst["prev_a"], dtype=mx.float32)
        rst_fr_mx = mx.array(rst["frame"], dtype=mx.int32)
        rst_ep_mx = mx.array(rst["ep"], dtype=mx.int32)
        rst_fresh_mx = mx.array(rst["is_fresh"], dtype=mx.uint8)
        rst_fric_mx = mx.array(rst["friction"], dtype=mx.float32)
        rst_enc_mx = mx.array(rst["enc_bias"], dtype=mx.float32)
        rst_com_mx = mx.array(rst["com"], dtype=mx.float32)

        self._rng_counter_val += 1
        rng_cnt_mx = mx.array([self._rng_counter_val], dtype=mx.uint32)
        rst_hist_mx, rst_aobs_mx, rst_cobs_mx = self._obs_from_reset(
            rst_q_mx, rst_v_mx, rst_pa_mx, rst_fr_mx,
            rst_fric_mx, rst_enc_mx, rst_com_mx,
            mid_hist_mask_np=rst["mid_hist_mask"],
            fr_np=rst["frame"],
            enc_np=rst["enc_bias"],
            rng_cnt_mx=rng_cnt_mx,
            step_salt=int(it_num * 7919 + 1337),
            need_aobs=True,
        )
        assert rst_hist_mx is not None and rst_aobs_mx is not None
        eval_phase(rst_hist_mx, rst_aobs_mx, rst_cobs_mx)
        reset_prep_ms = (time.perf_counter() - t_rst0) * 1000.0

        # 2. Forward Differentiable Rollout (k = 0 .. H-1) with 1-encoder mega-fused Metal op
        t_fwd0 = time.perf_counter()
        actor_params = self.actor.trainable_parameters()
        use_cache = self.use_saved_actor_cache

        aobs_list: list[mx.array] = []
        cobs_list: list[mx.array] = []
        a_mean_list: list[mx.array] = []
        a_istd_list: list[mx.array] = []
        eps_list: list[mx.array] = []
        caches_list: list[tuple[mx.array, ...]] = []
        logp_list: list[mx.array] = []
        q_pre_list: list[mx.array] = []
        v_pre_list: list[mx.array] = []
        pa_pre_list: list[mx.array] = []
        hist_pre_list: list[mx.array] = []
        frame_pre_list: list[mx.array] = []
        fresh_pre_list: list[mx.array] = []
        fric_pre_list: list[mx.array] = []
        com_pre_list: list[mx.array] = []

        a_nm_list: list[mx.array] = []
        ctrl_list: list[mx.array] = []
        frame_post_list: list[mx.array] = []
        step_qpos_list: list[mx.array] = []
        step_bpos_list: list[mx.array] = []
        step_bquat_list: list[mx.array] = []
        step_blin_list: list[mx.array] = []
        step_bang_list: list[mx.array] = []

        q_post_list: list[mx.array] = []
        v_post_list: list[mx.array] = []
        rew_list: list[mx.array] = []
        rew_pure_list: list[mx.array] = []
        term_list: list[mx.array] = []
        done_list: list[mx.array] = []
        trunc_list: list[mx.array] = []
        bad_list: list[mx.array] = []
        hist_post_list: list[mx.array] = []

        cobs_H_raw: mx.array | None = None

        for k in range(h):
            if update_norms and (k % self.norm_stride) == 0:
                self.actor_obs_norm.update(self.aobs_cur)
                self.critic_obs_norm.update(self.cobs_cur)

            aobs_k = self.aobs_cur
            cobs_k = self.cobs_cur
            aobs_list.append(aobs_k)
            cobs_list.append(cobs_k)
            q_pre_list.append(self.q_cur)
            v_pre_list.append(self.v_cur)
            pa_pre_list.append(self.pa_cur)
            hist_pre_list.append(self.hist_cur)
            frame_pre_list.append(self.frame_cur)
            fresh_pre_list.append(self.fresh_cur)
            fric_pre_list.append(self.fric_cur)
            com_pre_list.append(self.com_cur)

            eps_k = mx.random.normal((w, G1_NU), dtype=mx.float32)
            a_mean_k = self.actor_obs_norm.mean
            a_istd_k = self.actor_obs_norm.inv_std
            a_mean_list.append(a_mean_k)
            a_istd_list.append(a_istd_k)
            if use_cache:
                act_raw_k, logp_k, cache_k = self._compiled_actor_fwd_cache(
                    actor_params, aobs_k, a_mean_k, a_istd_k, eps_k
                )
                caches_list.append(cache_k)
            else:
                eps_list.append(eps_k)
                act_raw_k, logp_k = self._compiled_actor_fwd(
                    actor_params, aobs_k, a_mean_k, a_istd_k, eps_k
                )
            logp_list.append(logp_k)

            mf = self.task_ops.mega_rollout_step_fwd(
                act_raw_k,
                self.q_cur,
                self.v_cur,
                self.ws_cur,
                self.pa_cur,
                self.frame_cur,
                self.ep_cur,
                self.fresh_cur,
                self.fric_cur,
                self.enc_cur,
                self.com_cur,
                self.hist_cur,
                self.max_ep_per_env_mx,
                self.ref_last_i32,
                rst_q_mx,
                rst_v_mx,
                rst_pa_mx,
                rst_fr_mx,
                rst_ep_mx,
                rst_fresh_mx,
                rst_fric_mx,
                rst_enc_mx,
                rst_com_mx,
                rst_hist_mx,
                rst_aobs_mx,
                rst_cobs_mx,
                substeps=int(self.cfg.g1_substeps),
                max_iterations=int(self.cfg.g1_max_iters),
                use_implicit_stiffness=True,
                warm_start=True,
                enable_gravity=True,
                record_tape=True,
                clear_ws=False,
                sim_dt=float(self.cfg.g1_dt),
                solver_tol=1e-4,
                floor_friction=float(self.cfg.train_floor_friction),
                wpb=self.sim.fwd_wpb,
                tape_slot=k,
                residual_action=True,
                action_range=self.action_range,
                with_term_penalty=True,
                action_rate_setpoint=True,
                tp_w=self.tp_w,
                tp_dz0=self.tp_dz0,
                tp_dtilt0=self.tp_dtilt0,
                w_action_rate=float(self.cfg.w_action_rate),
                anchor_pelvis=True,
                compute_mberr=True,
                write_rew_pure=True,
                obs_hist=self.obs_hist,
                goal_steps=self.goal_steps,
                aobs_dim=self.actor_obs_dim,
                cobs_dim=self.critic_obs_dim,
                anc_a_dim=self.anc_a_dim,
                deployable=True,
                obs_noise=bool(self.cfg.obs_noise),
                step_salt=int(k * 7919 + 17),
                goal_mode=-1,
                write_cpost=(k == h - 1),
                use_pi_body=self.use_pi_body,
                pi_prop_off=self._pi_prop_off,
                pi_body_off=self._pi_body_off,
                goal_offsets=self.goal_offsets_mx,
                rng_counter=rng_cnt_mx,
                prop_noise_lim=self.robot.proprio_noise_lim,
                anc_noise_lim=self.robot.anchor_noise_lim,
                ref_idx_cur=self._idx_cur,
                ref_idx_prev=self._idx_prev,
            )
            a_nm_list.append(mf.a_nm)
            ctrl_list.append(mf.ctrl)
            frame_post_list.append(mf.f_next)
            step_qpos_list.append(mf.step_qpos_2w)
            step_bpos_list.append(mf.step_bpos)
            step_bquat_list.append(mf.step_bquat)
            step_blin_list.append(mf.step_blin)
            step_bang_list.append(mf.step_bang)
            q_post_list.append(mf.q_post)
            v_post_list.append(mf.v_post)
            rew_list.append(mf.out_rew)
            rew_pure_list.append(mf.out_rew_pure)
            term_list.append(mf.out_term)
            done_list.append(mf.out_done)
            trunc_list.append(mf.out_trunc)
            bad_list.append(mf.out_bad)
            if k == h - 1:
                cobs_H_raw = mf.out_cobs_post

            self.q_cur = mf.next_q
            self.v_cur = mf.next_v
            self.ws_cur = mf.next_ws
            self.pa_cur = mf.next_pa
            self.frame_cur = mf.next_frame
            self.ep_cur = mf.next_ep
            self.fresh_cur = mf.next_fresh
            self.fric_cur = mf.next_fric
            self.enc_cur = mf.next_enc
            self.com_cur = mf.next_com
            self.hist_cur = mf.next_hist
            self.aobs_cur = mf.next_aobs
            self.cobs_cur = mf.next_cobs
            hist_post_list.append(self.hist_cur)

        assert cobs_H_raw is not None
        rew_all = mx.stack(rew_list, axis=0)            # [H, W]
        rew_pure_all = mx.stack(rew_pure_list, axis=0)  # [H, W]
        logp_all = mx.stack(logp_list, axis=0)          # [H, W]
        term_all = mx.stack(term_list, axis=0)          # [H, W] uint8
        done_all = mx.stack(done_list, axis=0)          # [H, W] uint8
        trunc_all = mx.stack(trunc_list, axis=0)        # [H, W] uint8
        bad_all = mx.stack(bad_list, axis=0)            # [H, W] uint8

        if update_norms:
            self.reward_norm.update_from_transitions(rew_all, done_all)

        rscale_f = self.reward_norm.get_scale() if update_norms else mx.array(1.0, dtype=mx.float32)
        gr_all = mx.where(bad_all != 0, 0.0, rscale_f).astype(mx.float32)  # [H, W]

        need_fail_pen = self.actor_fail_activated and self.actor_fail_penalty > 0.0
        need_qtrack = self.w_q_track > 0.0
        need_q_hw = (self.sc_cost is not None) or need_qtrack or need_fail_pen or (update_norms and self.failure_curr is not None)
        q_post_hw: mx.array | None = None
        ref_q_hw: mx.array | None = None
        if need_q_hw:
            q_post_hw = mx.concatenate(q_post_list, axis=0)
            ref_q_hw = mx.concatenate([sq[:w] for sq in step_qpos_list], axis=0)

        # Actor-only batched Capsule SC across all H*W post states in ONE Metal dispatch
        sc_cost_mean = mx.array(0.0, dtype=mx.float32)
        sc_dq_all: mx.array | None = None
        if self.sc_cost is not None:
            assert q_post_hw is not None and ref_q_hw is not None
            sc_c_hw, sc_dq_hw = self.sc_cost.q_fwd_bwd(
                q_post_hw,
                ref_q_hw,
                q_stride=G1_NQ,
                q_offset=7,
                qr_stride=G1_NQ,
                qr_offset=7,
                compute_dq=True,
            )
            sc_cost_mean = mx.mean(sc_c_hw) / float(MAX_REWARD)
            sc_dq_all = sc_dq_hw.reshape(h, w, G1_NU)

        # Actor-only deadzone Huber joint-angle tracking barrier with strict SC priority
        if need_qtrack:
            assert q_post_hw is not None and ref_q_hw is not None
            if sc_dq_all is None:
                sc_dq_all = self._compiled_qtrack_dq(q_post_hw, ref_q_hw).reshape(h, w, G1_NU)
            else:
                sc_dq_all = self._compiled_qtrack_sc_merged(
                    q_post_hw, ref_q_hw, sc_dq_all.reshape(h * w, G1_NU)
                ).reshape(h, w, G1_NU)

        # Actor-only batched Smooth Survival Boundary across all H*W post states in ONE compiled dispatch
        fail_dq_all: mx.array | None = None
        if need_fail_pen:
            assert q_post_hw is not None and ref_q_hw is not None
            fail_dq_all = self._compiled_actor_fail_dq(q_post_hw, ref_q_hw, gr_all.reshape(h * w)).reshape(
                h, w, G1_NQ
            )

        # Combine disjoint root ([:7]) fail_dq and joint ([7:]) sc_dq ONCE outside the backward loop
        gq_extra_all: mx.array | None = None
        if sc_dq_all is not None and fail_dq_all is not None:
            gq_extra_all = mx.concatenate([fail_dq_all[:, :, :7], -sc_dq_all * gr_all[:, :, None]], axis=-1)
        elif sc_dq_all is not None:
            gq_extra_all = mx.concatenate(
                [mx.zeros((h, w, 7), dtype=mx.float32), -sc_dq_all * gr_all[:, :, None]], axis=-1
            )
        elif fail_dq_all is not None:
            gq_extra_all = fail_dq_all

        # Prepare lightweight [H, W] curriculum/oracle tensors at end of Phase 2 so CPU
        # can read them as soon as Phase 2 completes while GPU runs Phases 3-5!
        need_curr_obs = bool(update_norms and (self.failure_curr is not None or self.oracle_mgr is not None))
        frame_pre_all: mx.array | None = None
        frame_post_all: mx.array | None = None
        near_v_all: mx.array | None = None
        if need_curr_obs:
            frame_pre_all = mx.stack(frame_pre_list, axis=0)    # [H, W] int32
            frame_post_all = mx.stack(frame_post_list, axis=0)  # [H, W] int32
            if self.failure_curr is not None:
                assert q_post_hw is not None and ref_q_hw is not None
                near_v_all = self._compiled_near_miss(q_post_hw, ref_q_hw).reshape(h, w)

        fwd_eval_items: list[Any] = [
            self.q_cur, self.aobs_cur, self.cobs_cur, cobs_H_raw,
            rew_all, rew_pure_all, logp_all, term_all, done_all, trunc_all, bad_all,
            gr_all, sc_cost_mean,
        ]
        if gq_extra_all is not None:
            fwd_eval_items.append(gq_extra_all)
        if frame_pre_all is not None:
            fwd_eval_items.append(frame_pre_all)
        if frame_post_all is not None:
            fwd_eval_items.append(frame_post_all)
        if near_v_all is not None:
            fwd_eval_items.append(near_v_all)
        eval_phase(*fwd_eval_items)
        rollout_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

        # 3. Terminal Value Bootstrap + Direct First-Order Analytic BPTT Backward (k = H-1 .. 0)
        t_bwd0 = time.perf_counter()
        alpha_f = self.temp_opt.alpha
        alpha_1d = alpha_f.reshape(1)

        t_params = self.target_critic.trainable_parameters()
        c_mean = self.critic_obs_norm.mean
        c_istd = self.critic_obs_norm.inv_std

        boot_H = (term_all[h - 1] == 0) & (bad_all[h - 1] == 0)
        w_b = mx.where(boot_H, 0.5, 0.0).astype(mx.float32)
        boot_scale = mx.stack([w_b, w_b], axis=0)  # [2, W]

        # Actor terminal value: MEAN of twin target critics; Critic bootstrap: MIN clipped to [-5, 5]
        v_H_pair, d_cobs_H = self._compiled_v_term_vg(t_params, cobs_H_raw, c_mean, c_istd, boot_scale)
        v_H_min = mx.clip(mx.minimum(v_H_pair[0], v_H_pair[1]), -self.v_bound, self.v_bound)

        gq = mx.zeros((w, G1_NQ), dtype=mx.float32)
        gv = mx.zeros((w, G1_NV), dtype=mx.float32)
        gpa_next: mx.array | None = None
        d_hist: mx.array | None = None
        ok_phys: mx.array | None = None
        phys_w_sum = mx.zeros((1,), dtype=mx.float32)

        g_prop = d_cobs_H[:, :PROPRIO_DIM] * gam
        g_anc = d_cobs_H[:, PROPRIO_DIM : PROPRIO_DIM + ANCHOR_DIM] * gam
        g_rerr = d_cobs_H[:, PROPRIO_DIM + ANCHOR_DIM : PROPRIO_DIM + ANCHOR_DIM + BM_ROOT_ERR_DIM] * gam
        g_mberr = d_cobs_H[:, 106 : 106 + BM_MBERR_DIM] * gam

        a_mean = self.actor_obs_norm.mean
        a_istd = self.actor_obs_norm.inv_std
        d_params_acc: dict[str, Any] | None = None
        dw_chunk_size = 12
        chunk_caches: list[list[mx.array | None]] = []
        chunk_dzs: list[tuple[mx.array, ...]] = []
        chunk_ks: list[int] = []
        aobs_white_sample_list = aobs_list[:: self.norm_stride]

        for k in range(h - 1, -1, -1):
            if gq_extra_all is not None:
                gq = gq + gq_extra_all[k]

            bwd_res = self.task_ops.mega_bwd_phys_ctrl(
                q_post_list[k],
                v_post_list[k],
                ctrl_list[k],
                a_nm_list[k],
                pa_pre_list[k],
                step_qpos_list[k],
                step_bpos_list[k],
                step_bquat_list[k],
                step_blin_list[k],
                step_bang_list[k],
                term_all[k],
                done_all[k],
                trunc_all[k],
                bad_all[k],
                alpha_1d,
                substeps=int(self.cfg.g1_substeps),
                clamp_mode=1,
                use_implicit_stiffness=True,
                sim_dt=float(self.cfg.g1_dt),
                floor_friction=float(self.cfg.train_floor_friction),
                enable_gravity=True,
                wpb=self.sim.adj_wpb,
                tape_slot=k,
                with_term_penalty=True,
                residual_action=True,
                action_rate_setpoint=True,
                tp_w=self.tp_w,
                tp_dz0=self.tp_dz0,
                tp_dtilt0=self.tp_dtilt0,
                w_action_rate=float(self.cfg.w_action_rate),
                anchor_pelvis=True,
                is_last_step=(k == h - 1),
                action_range=self.action_range,
                kappa=self.rms_clip_kappa,
                gamma=gam,
                mu_robot=fric_pre_list[k],
                com_off=com_pre_list[k],
                dep=q_post_list[k],
                ref_idx_cur=self._idx_cur,
                ref_idx_prev=self._idx_prev,
                is_fresh=fresh_pre_list[k],
                g_q_in=gq,
                g_v_in=gv,
                g_reward=gr_all[k],
                g_proprio=g_prop,
                g_anchor_rel=g_anc,
                g_root_err=g_rerr,
                g_mberr=(g_mberr if k == h - 1 else None),
                gpa_next=gpa_next,
                ok_phys_in=ok_phys,
                phys_w_sum_in=phys_w_sum,
            )
            ok_phys = bwd_res.ok_phys
            phys_w_sum = bwd_res.phys_w_sum

            if use_cache:
                d_aobs_k, dz_k = self._compiled_actor_bwd_dx(
                    actor_params,
                    caches_list[k],
                    aobs_list[k],
                    a_mean_list[k],
                    a_istd_list[k],
                    bwd_res.ga_phys_out,
                    bwd_res.d_logp_out,
                )
                chunk_caches.append(self.actor.trim_cache_for_dw(caches_list[k], has_obs=False))
                caches_list[k] = ()
                chunk_dzs.append(dz_k)
                chunk_ks.append(k)
            else:
                d_params_k, d_aobs_k = self._compiled_actor_vjp(
                    actor_params,
                    aobs_list[k],
                    a_mean_list[k],
                    a_istd_list[k],
                    eps_list[k],
                    bwd_res.ga_phys_out,
                    bwd_res.d_logp_out,
                )
                w_k = float(gam ** k)
                if d_params_acc is None:
                    d_params_acc = tree_map(lambda g: g * w_k, d_params_k)
                else:
                    d_params_acc = tree_map(lambda a, b: a + b * w_k, d_params_acc, d_params_k)

            if k > 0:
                prop_res = self.task_ops.mega_bwd_prop_pi(
                    done_all[k - 1],
                    bwd_res.gq_in,
                    bwd_res.gv_in,
                    bwd_res.gprev_action,
                    d_aobs_k,
                    obs_hist=self.obs_hist,
                    deployable=True,
                    gamma=gam,
                    use_pi_body=self.use_pi_body,
                    pi_prop_off=self._pi_prop_off,
                    pi_body_off=self._pi_body_off,
                    aobs_k=(aobs_list[k] if self.use_pi_body else None),
                    d_hist_in=d_hist,
                )
                gq = prop_res.gq
                gv = prop_res.gv
                gpa_next = prop_res.gpa_next
                d_hist = prop_res.d_hist
                g_prop = prop_res.g_prop
                g_anc = prop_res.g_anc
                g_rerr = prop_res.g_rerr

            # Free per-step physics/obs inputs already consumed at step k
            step_qpos_list[k] = None  # type: ignore[call-overload]
            step_bpos_list[k] = None  # type: ignore[call-overload]
            step_bquat_list[k] = None  # type: ignore[call-overload]
            step_blin_list[k] = None  # type: ignore[call-overload]
            step_bang_list[k] = None  # type: ignore[call-overload]
            ctrl_list[k] = None  # type: ignore[call-overload]
            aobs_list[k] = None  # type: ignore[call-overload]

            if k == 0:
                step_qpos_list.clear()
                step_bpos_list.clear()
                step_bquat_list.clear()
                step_blin_list.clear()
                step_bang_list.clear()
                ctrl_list.clear()
                aobs_list.clear()
                caches_list.clear()
                gq_extra_all = None
                sc_dq_all = None
                fail_dq_all = None
                q_post_hw = None
                ref_q_hw = None

            if use_cache and (len(chunk_caches) >= dw_chunk_size or k == 0):
                w_chunk = self._get_gamma_weights_for_steps(tuple(chunk_ks))
                d_params_chunk = self._compiled_actor_bwd_dw(
                    actor_params,
                    chunk_caches,
                    chunk_dzs,
                    w_chunk,
                )
                if d_params_acc is None:
                    d_params_acc = d_params_chunk
                else:
                    d_params_acc = tree_map(lambda a, b: a + b, d_params_acc, d_params_chunk)
                chunk_caches.clear()
                chunk_dzs.clear()
                chunk_ks.clear()
                # Flush intermediate chunk asynchronously so MLX recycles dead caches without stalling GPU
                if k > 0:
                    eval_phase(d_params_acc, gq, gv, phys_w_sum)

        assert d_params_acc is not None
        eval_phase(d_params_acc, phys_w_sum, v_H_min)
        bptt_bwd_ms = (time.perf_counter() - t_bwd0) * 1000.0

        # 4. Actor NorMuon + Whitening + EMA + Temperature Update
        t_aopt0 = time.perf_counter()
        w_norm_const_f = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8) if gam < 0.999999 else float(h)
        w_norm_const_mx = mx.array(w_norm_const_f, dtype=mx.float32)
        phys_w_scalar = phys_w_sum[0]
        phys_valid_frac = phys_w_scalar / (w_norm_const_f * float(w))
        ent_mean = -mx.mean(logp_all)

        whitener_refreshed = False
        if apply_actor_step:
            wf = self.actor_opt.whitener.factors if self.actor_opt.whitener is not None else {}
            new_ap, new_ep, new_as, gn_raw = self._compiled_actor_opt_step(
                actor_params,
                self.eval_actor.trainable_parameters(),
                self.actor_opt.state,
                d_params_acc,
                phys_w_scalar,
                w_norm_const_mx,
                wf,
            )
            self.actor.update(new_ap)
            self.eval_actor.update(new_ep)
            self.actor_opt.state = new_as
            self.temp_opt.step(ent_mean)
            self.actor_updates += 1

            # Input-layer Cholesky whitening refresh (every iter <= 20, then every pi_white_every)
            if self.actor_opt.whitener is not None and self.actor_opt.whitener.should_refresh(it_num):
                aobs_sample = mx.concatenate(aobs_white_sample_list, axis=0)
                aobs_sample_n = self.actor_obs_norm.normalize(aobs_sample)
                _, _, white_acts = self.actor.encode(
                    aobs_sample_n, compute_dtype=self.compute_dtype, return_white_inputs=True
                )
                self.actor_opt.whitener.refresh(white_acts, it_num=it_num, stride=1)
                whitener_refreshed = True

            aopt_eval: list[Any] = [
                self.actor.parameters(),
                self.eval_actor.parameters(),
                self.actor_opt.state,
                self.temp_opt.state,
                gn_raw,
            ]
            if whitener_refreshed and self.actor_opt.whitener is not None:
                aopt_eval.extend([self.actor_opt.whitener.factors, self.actor_opt.whitener.cov])
            eval_phase(*aopt_eval)
        else:
            gn_raw = mx.array(0.0, dtype=mx.float32)
        actor_opt_ms = (time.perf_counter() - t_aopt0) * 1000.0

        # 5. Soft-TD(lambda) Targets + 2-Iter Ring Buffer + HL-Gauss Critic Updates
        t_copt0 = time.perf_counter()
        v_loss = mx.array(0.0, dtype=mx.float32)
        v_mean = mx.array(0.0, dtype=mx.float32)
        if apply_critic_step:
            if h > 1:
                cobs_mid = mx.concatenate(cobs_list[1:h], axis=0)
                v_mid_pair = self._compiled_v_mid_fwd(t_params, cobs_mid, c_mean, c_istd)
                v_mid_min = mx.clip(mx.minimum(v_mid_pair[0], v_mid_pair[1]), -self.v_bound, self.v_bound).reshape(
                    h - 1, w
                )
                v_next_all = mx.concatenate([v_mid_min, v_H_min[None, :]], axis=0)
            else:
                v_next_all = v_H_min[None, :]

            v_targ_all, v_valid_all = soft_td_lambda_targets(
                rew_all,
                term_all,
                done_all,
                trunc_all,
                bad_all,
                v_next_all,
                rscale=rscale_f,
                alpha=alpha_f,
                logp=logp_all,
                gamma=gam,
                td_lambda=self.td_lambda,
                v_bound=self.v_bound,
            )
            cobs_hw = mx.concatenate(cobs_list, axis=0)
            self._push_v_ring(cobs_hw, v_targ_all.reshape(h * w), v_valid_all.reshape(h * w))
            v_loss, v_mean = self._run_critic_updates()
            self.critic_updates += self.v_updates

        # Pack all 9 scalar metrics into ONE tiny [9] float32 vector (zero per-scalar .item() syncs!)
        metrics_vec = mx.stack(
            [
                mx.mean(rew_pure_all) / float(MAX_REWARD),
                mx.mean(term_all.astype(mx.float32)),
                v_loss.astype(mx.float32),
                v_mean.astype(mx.float32),
                ent_mean.astype(mx.float32),
                self.temp_opt.alpha.astype(mx.float32),
                gn_raw.astype(mx.float32),
                phys_valid_frac.astype(mx.float32),
                sc_cost_mean.astype(mx.float32),
            ],
            axis=0,
        )

        final_state_items: list[Any] = [
            metrics_vec,
            self.q_cur, self.v_cur, self.ws_cur, self.pa_cur, self.frame_cur,
            self.ep_cur, self.fresh_cur, self.fric_cur, self.enc_cur, self.com_cur,
            self.hist_cur, self.aobs_cur, self.cobs_cur,
            self.actor_obs_norm.mean, self.actor_obs_norm.inv_std,
            self.critic_obs_norm.mean, self.critic_obs_norm.inv_std,
        ]
        if apply_actor_step:
            final_state_items.extend([
                self.actor.parameters(),
                self.eval_actor.parameters(),
                self.actor_opt.state,
                self.temp_opt.state,
            ])
            if whitener_refreshed and self.actor_opt.whitener is not None:
                final_state_items.extend([self.actor_opt.whitener.factors, self.actor_opt.whitener.cov])
        if apply_critic_step:
            final_state_items.extend([
                self.critic.parameters(),
                self.target_critic.parameters(),
                self.critic_opt.state,
            ])

        if sync_phases:
            if apply_critic_step:
                mx.eval(
                    self.critic.parameters(),
                    self.target_critic.parameters(),
                    self.critic_opt.state,
                    metrics_vec,
                )
            else:
                mx.eval(metrics_vec)
        else:
            mx.async_eval(*final_state_items)
        critic_opt_ms = (time.perf_counter() - t_copt0) * 1000.0

        # 6. GPU-Resident Curriculum & OracleBranch observation (overlaps with GPU Phases 3-5 when unsynced!)
        t_misc0 = time.perf_counter()
        if need_curr_obs:
            assert frame_pre_all is not None and frame_post_all is not None
            # Wait ONLY for Phase 2's lightweight [H, W] flags so CPU curriculum overlaps
            # with GPU execution of bptt_bwd, actor_opt, and critic_opt!
            eval_p2_flags: list[Any] = [frame_pre_all, frame_post_all, rew_pure_all, term_all, done_all]
            if near_v_all is not None:
                eval_p2_flags.append(near_v_all)
            mx.eval(*eval_p2_flags)

            if self.failure_curr is not None:
                assert near_v_all is not None
                f_pre_hw = np.asarray(frame_pre_all, dtype=np.int32)
                f_post_hw = np.asarray(frame_post_all, dtype=np.int32)
                rew_pure_np = np.asarray(rew_pure_all, dtype=np.float32)
                term_np = np.asarray(term_all, dtype=np.uint8).astype(bool)
                done_np = np.asarray(done_all, dtype=np.uint8).astype(bool)
                near_v_np = np.asarray(near_v_all, dtype=np.float32)

                self.failure_curr.observe_rollout(
                    f_pre_hw,
                    f_post_hw,
                    q_post_list,
                    v_post_list,
                    a_nm_list,
                    None,
                    rew_pure_np,
                    term_np,
                    done_np,
                    self.max_ep_per_env_np,
                    rst["rst_from_start"],
                    rst["rst_rv_target"],
                    rst["rst_rev_target"],
                    rst["rst_rev_lead"],
                    rst["rst_max_ep"],
                    hist_post_mx_list=hist_post_list,
                    near_v_h=near_v_np,
                )
                self.max_ep_per_env_mx = mx.array(self.max_ep_per_env_np, dtype=mx.int32)
                if run_aux_schedules and (it_num == 1 or (it_num % 10 == 0) or it_num == self.cfg.iters):
                    self.failure_curr.refresh_caches(it_num, total_iters=self.cfg.iters, rng=self.rng)

            if self.oracle_mgr is not None:
                self.oracle_mgr.observe_online_rollout_mx(
                    q_pre_list,
                    v_pre_list,
                    pa_pre_list,
                    frame_pre_all,
                    term_all,
                    done_all,
                    hist_pre_h=hist_pre_list,
                    frame_post_h=frame_post_all,
                    q_post_h=q_post_list,
                    v_post_h=v_post_list,
                    pa_post_h=a_nm_list,
                    hist_post_h=hist_post_list,
                    bones_lib=self.bones_lib,
                )
                if run_aux_schedules and (it_num == 1 or (it_num % 10 == 0) or it_num == self.cfg.iters):
                    self.oracle_mgr.update_schedule(
                        current_iter=it_num,
                        total_iters=self.cfg.iters,
                        stage2_start_iter=(
                            self.failure_curr.stage2_start_iter
                            if self.failure_curr is not None
                            else int(self.cfg.stage2_start_iter)
                        ),
                        stage2_ramp_iters=(
                            self.failure_curr.stage2_ramp_iters
                            if self.failure_curr is not None
                            else int(self.cfg.stage2_ramp_iters)
                        ),
                    )
        if not sync_phases:
            mx.eval(*final_state_items)
        misc_ms = (time.perf_counter() - t_misc0) * 1000.0

        # 7. EMA Deployment Stream step (once active)
        if run_aux_schedules and self.ema_stream is not None and self.ema_stream.active:
            t_em1 = time.perf_counter()
            self.ema_stream.step(self.eval_actor, self.actor_obs_norm)
            ema_stream_ms += (time.perf_counter() - t_em1) * 1000.0

        # 8. Periodic Real-Physics Incremental Full-Library Exam
        exam_stats: dict[str, Any] | None = None
        if (
            run_aux_schedules
            and self.exam_runner is not None
            and (self.failure_curr is not None or self.oracle_mgr is not None)
            and it_num < int(self.cfg.iters)
        ):
            in_s2_now = bool(self.failure_curr.in_stage2) if self.failure_curr is not None else False
            if self.exam_runner.is_exam_due(it_num, in_stage2=in_s2_now, last_exam_iter=self.last_exam_iter):
                t_ex0 = time.perf_counter()
                self.exam_round += 1
                ex = self.exam_runner.run_exam(
                    self.eval_actor,
                    self.actor_obs_norm,
                    carry_bank=(self.failure_curr.carry_bank if self.failure_curr is not None else None),
                    oracle_pool=(self.oracle_mgr.pool if self.oracle_mgr is not None else None),
                )
                ex_st = None
                if self.failure_curr is not None:
                    ex_st = self.failure_curr.observe_exam(
                        ex["bin_peak"],
                        ex["clip_risk"],
                        ex["clip_body_peak"],
                        ex["peak_frame"],
                        fail_frame=ex["fail_frame"],
                        swept_this_round=ex.get("swept_this_round"),
                        clip_ori_bad_steps=ex.get("clip_ori_bad_steps"),
                        ori_bad_thresh=int(self.cfg.exam_ori_bad_thresh),
                        track_ori_bad=bool(self.cfg.exam_track_ori_bad),
                        risk_thresh=float(self.cfg.exam_risk_thresh),
                        fall_boost=float(self.cfg.exam_fall_boost),
                        current_iter=it_num,
                        exam_round=int(ex["exam_round"]),
                        auto_trigger_stage2=True,
                    )
                    if ex_st.get("stage2_triggered", False) and self.actor_fail_penalty > 0.0:
                        self.actor_fail_activated = True
                    self.failure_curr.refresh_caches(it_num, total_iters=self.cfg.iters, rng=self.rng)
                if self.ema_stream is not None and float(self.cfg.ema_stream_priority_mix) > 0.0:
                    self.ema_stream.set_clip_priority(ex["clip_risk"], float(self.cfg.ema_stream_priority_mix))
                self.last_exam_iter = it_num
                exam_ms = (time.perf_counter() - t_ex0) * 1000.0
                exam_stats = {"exam": ex, "curr": ex_st}

        # 9. Stage-1 -> Stage-2 Horizon & vU Switch
        if (
            run_aux_schedules
            and (not self.stage2_horizon_switched)
            and int(self.cfg.stage2_switch_iter) > 0
            and it_num >= int(self.cfg.stage2_switch_iter)
        ):
            self.switch_stage2_horizon()

        m_np = np.asarray(metrics_vec, dtype=np.float32)
        self.env_steps += w * h
        total_iter_ms = (time.perf_counter() - t_iter0) * 1000.0

        metrics: dict[str, Any] = {
            "iter": int(it_num),
            "env_steps": int(self.env_steps),
            "actor_updates": int(self.actor_updates),
            "critic_updates": int(self.critic_updates),
            "horizon": int(h),
            "v_updates": int(vu_run),
            "rew_mean": round(float(m_np[0]), 5),
            "term_rate": round(float(m_np[1]), 5),
            "v_loss": round(float(m_np[2]), 5),
            "v_mean": round(float(m_np[3]), 5),
            "entropy": round(float(m_np[4]), 5),
            "alpha": round(float(m_np[5]), 6),
            "phys_gnorm": round(float(m_np[6]), 5),
            "phys_valid_frac": round(float(m_np[7]), 5),
            "sc_cost": round(float(m_np[8]), 5),
            "lr_actor": round(self.actor_opt.current_lr(), 8),
            "lr_critic": round(self.critic_opt.current_lr(), 8),
            "reset_prep_ms": round(reset_prep_ms, 3),
            "rollout_fwd_ms": round(rollout_fwd_ms, 3),
            "bptt_bwd_ms": round(bptt_bwd_ms, 3),
            "actor_opt_ms": round(actor_opt_ms, 3),
            "critic_opt_ms": round(critic_opt_ms, 3),
            "ema_stream_ms": round(ema_stream_ms, 3),
            "exam_ms": round(exam_ms, 3),
            "misc_ms": round(misc_ms, 3),
            "total_iter_ms": round(total_iter_ms, 3),
            "peak_mem_mb": round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2),
            "active_mem_mb": round(float(mx.get_active_memory()) / (1024.0 * 1024.0), 2),
        }
        if exam_stats is not None:
            ex = exam_stats["exam"]
            ex_st = exam_stats["curr"]
            metrics["exam_round"] = int(self.exam_round)
            metrics["exam_swept"] = int(ex.get("unique_swept_this_round", ex["n_swept_clips"]))
            if ex_st is not None:
                metrics["exam_real_falls"] = int(ex_st["n_real_falls"])
                metrics["exam_fail_risk"] = int(ex_st["n_fail_risk"])

        self.last_metrics = metrics
        if run_aux_schedules:
            self.profiler.record(metrics)
        return metrics

    def warmup(self, steps: int = 2) -> float:
        """Warmup running obs/reward normalizers & critic ring buffer (matches CUDA warmup_and_capture)."""
        t0 = time.perf_counter()
        for _ in range(int(steps)):
            self.step_iter(
                0,
                update_norms=True,
                apply_actor_step=False,
                apply_critic_step=True,
                run_aux_schedules=False,
            )
        return time.perf_counter() - t0

    def save_checkpoint(
        self,
        out_path: str | Path,
        *,
        it_num: int,
        train_wall_s: float,
        warmup_s: float = 0.0,
    ) -> tuple[Path, Path]:
        """Save MLX checkpoint (`weights.npz` + `meta.json`) compatible with `MimicDuoEvalPolicy`."""
        actor_arch = build_actor_arch_meta(self.actor)
        cfg_meta: dict[str, Any] = {
            "algo": "symsapo",
            "norm_type": "ln",
            "actor_act": "silu",
            "critic_act": "silu",
            "critic_arch": "simba",
            "actor_num_blocks": 0,
            "critic_num_blocks": int(self.cfg.critic_blocks),
            "actor_hidden": int(self.actor.hidden_dim),
            "critic_hidden": int(self.cfg.critic_hidden),
            "actor_hidden_dims": [int(d) for d in self.actor.hidden_dims],
            "goal_dim": int(self.actor.goal_dim),
            "goal_enc_dim": int(self.actor.goal_enc_dim),
            "goal_enc_hidden": [int(h) for h in self.actor.goal_enc_hidden],
            "goal_skip_dim": int(self.actor.goal_skip_dim),
            "actor_mean_scale": float(self.cfg.actor_mean_scale),
            "log_std_min": float(self.cfg.log_std_min),
            "log_std_max": float(self.cfg.log_std_max),
            "action_head_beta": float(self.cfg.action_head_beta),
            "critic_dist": "hl_gauss",
            "goal_offsets": list(self.goal_offsets),
            "root_anchor_mode": "pelvis",
            "bare_sim": bool(self.cfg.bare_sim),
            "use_pi_body": bool(self.use_pi_body),
            "pi_body_dim": int(self.pi_body_dim),
            "actor_arch": actor_arch,
        }
        extra_meta: dict[str, Any] = {
            "iter": int(it_num),
            "actor_updates": int(self.actor_updates),
            "critic_updates": int(self.critic_updates),
            "env_steps": int(self.env_steps),
            "wall_s": round(float(train_wall_s), 3),
            "warmup_s": round(float(warmup_s), 3),
            "peak_mem_mb": round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2),
        }
        return save_mlx_checkpoint(
            out_path,
            eval_actor=self.eval_actor,
            actor=self.actor,
            actor_obs_norm=self.actor_obs_norm,
            critic=self.critic if self.cfg.save_critic_in_ckpt else None,
            critic_obs_norm=self.critic_obs_norm if self.cfg.save_critic_in_ckpt else None,
            log_temp=float(self.temp_opt.log_temp.item()),
            cfg=cfg_meta,
            args=self.cfg.to_dict(),
            extra_meta=extra_meta,
        )

    def close(self) -> None:
        self.profiler.close()
