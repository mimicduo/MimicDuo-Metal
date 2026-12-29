"""Real-Physics EMA Deployment Stream for MimicDuo-Metal (Pure Apple MLX + NumPy).

Maintains ``width`` (default ``2048``) parallel real-physics worlds stepping deterministic EMA
policy rollouts from clean frame-0 clip starts (zero DR, zero obs noise, ``is_fresh=1, prev_a=0``),
and overwrites the last ``int(W * frac)`` (default ``25%``) BPTT window starts with valid live
deployment states (``frame + horizon + 1 < clip_end``).

When backed by a Metal engine (``G1MetalSim`` + ``G1MetalTaskOps``), all live stream state buffers
(``q, v, ws, pa, frame, hist, aobs``) stay 100% resident on MLX GPU, the deterministic EMA actor
forward pass and post-step mux are compiled with ``mx.compile``, physics + kinematics + task obs
execute via fused ``step_kin_bm_fwd``, and ``overwrite_bptt_starts_mx(...)`` splices live states
onto GPU BPTT start buffers with zero ``[W, 1704]`` CPU copies.

Canonical frozen MimicDuo paper recipe defaults (``configs/train.sh``):
  - ``ema_stream_width = 2048``
  - ``ema_stream_steps = 2``
  - ``ema_stream_burn_in = 150``
  - ``ema_stream_start_iter = 1800``
  - ``ema_stream_frac = 0.25``

Engine-agnostic via ``EMAStreamEngineProtocol`` (matching Metal kernels ``forward_step``,
``bones_materialize``, ``bm_obs_rew_fwd``, ``pi_body_fwd``) or an explicit ``step_fn`` callback.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import mlx.core as mx
import numpy as np

from mimicduo_metal.curriculum.failure_curriculum import KD_OVER_KP_G1
from mimicduo_metal.curriculum.oracle_branch import _to_np
from mimicduo_metal.data.constants import (
    ANCHOR_DIM,
    BM_GOAL_STEPS,
    BM_PI_BODY_DIM,
    BM_ROOT_ERR_DIM,
    G1_NQ,
    G1_NU,
    G1_NV,
    GOAL_FRAME_DIM,
    HIST,
    PROPRIO_DIM,
    G1RobotConst,
)

DEFAULT_GOAL_OFFSETS: tuple[int, ...] = (0, 1, 2, 3, 8, 16, 28, 44)

__all__ = [
    "DEFAULT_GOAL_OFFSETS",
    "EMAStreamEngineProtocol",
    "RealPhysicsEMAStream",
]


@runtime_checkable
class EMAStreamEngineProtocol(Protocol):
    """Duck-typed Metal physics engine interface required by ``RealPhysicsEMAStream``."""

    def bones_materialize(
        self,
        frames: mx.array,
        *,
        goal_steps: int = BM_GOAL_STEPS,
        goal_offsets: Sequence[int] | None = None,
    ) -> dict[str, mx.array]:
        """Materialize reference kinematics & future goal features for ``frames [W]`` int32.

        Expected keys: ``qpos [W,36]``, ``qvel [W,35]``, ``body_pos [W,14,3]``,
        ``body_quat [W,14,4]``, ``body_lin_vel [W,14,3]``, ``body_ang_vel [W,14,3]``,
        and ``goal [W, goal_steps*68]`` when ``goal_steps > 0``.
        """
        ...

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
        """Advance rigid-body physics by 1 control step (e.g. 4x5ms substeps).

        Expected keys: ``q_next [W,36]``, ``v_next [W,35]``, ``ws_next [W,35]``,
        and optionally ``xpos [W,32,3]``, ``xquat [W,32,4]``, ``cvel [W,32,6]``.
        """
        ...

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
        """Compute tracking reward, termination, proprioception ``[W,93]``, anchor_rel ``[W,9]``, root_err ``[W,4]``."""
        ...

    def pi_body_fwd(
        self,
        aobs: mx.array,
        frames: mx.array,
        *,
        prop_off: int,
        pi_off: int,
        skip_mask: mx.array | None = None,
    ) -> mx.array:
        """Compute 224-D local-pelvis 14-body FK features; returns either ``[W, 224]`` or updated ``aobs``."""
        ...


def _resolve_metal_backend(engine: Any) -> tuple[Any, Any] | None:
    """Return ``(sim, task_ops)`` if ``engine`` exposes a Metal GPU backend, else ``None``."""
    if engine is None:
        return None
    sim = getattr(engine, "sim", None)
    task_ops = getattr(engine, "task_ops", None)
    if (
        sim is not None
        and task_ops is not None
        and hasattr(sim, "step_forward_full")
        and hasattr(task_ops, "step_kin_bm_fwd")
        and hasattr(task_ops, "bones_materialize_ref")
        and hasattr(task_ops, "bones_act_to_ctrl")
    ):
        return sim, task_ops
    return None


def _eval_actor_det_mx(
    actor: Any,
    aobs_mx: mx.array,
    obs_norm: Any | None = None,
    *,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Evaluate deterministic EMA actor in MLX (supports ``FlashSACActor`` or generic callables)."""
    x = aobs_mx
    if obs_norm is not None:
        if hasattr(obs_norm, "normalize"):
            x = obs_norm.normalize(x)
        else:
            x = obs_norm(x)

    try:
        out = actor(x, deterministic=True, compute_dtype=compute_dtype)
    except TypeError:
        try:
            out = actor(x, deterministic=True)
        except TypeError:
            out = actor(x)

    if isinstance(out, tuple):
        act = out[0]
    else:
        act = out
    return act.astype(mx.float32)


def _make_compiled_det_actor(
    actor: Any,
    obs_norm: Any | None = None,
    *,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> Callable[[mx.array], mx.array]:
    """Build an ``mx.compile``-d deterministic actor (+ optional ``FastRunningNorm``) forward pass.

    Passes ``actor.trainable_parameters()`` and ``(obs_norm.mean, obs_norm.inv_std)`` as explicit
    compiled arguments so weights and running stats can update across iterations without triggering
    recompilation. Falls back seamlessly for non-module callables.
    """
    is_mlx_mod = hasattr(actor, "trainable_parameters") and hasattr(actor, "update")
    if not is_mlx_mod:
        return lambda aobs_mx: _eval_actor_det_mx(actor, aobs_mx, obs_norm=obs_norm, compute_dtype=compute_dtype)

    has_fast_norm = (
        obs_norm is not None
        and hasattr(obs_norm, "mean")
        and hasattr(obs_norm, "inv_std")
        and hasattr(obs_norm, "clip")
    )

    if has_fast_norm:
        clip_v = float(obs_norm.clip)

        def _core_norm(
            params: dict[str, Any],
            aobs_raw: mx.array,
            mean: mx.array,
            inv_std: mx.array,
        ) -> mx.array:
            orig = actor.trainable_parameters()
            try:
                actor.update(params)
                x = mx.clip((aobs_raw.astype(mx.float32) - mean) * inv_std, -clip_v, clip_v)
                try:
                    out = actor(x, deterministic=True, compute_dtype=compute_dtype)
                except TypeError:
                    out = actor(x, deterministic=True)
                act = out[0] if isinstance(out, tuple) else out
                return act.astype(mx.float32)
            finally:
                actor.update(orig)

        compiled_norm = mx.compile(_core_norm)

        def _call_norm(aobs_mx: mx.array) -> mx.array:
            return compiled_norm(actor.trainable_parameters(), aobs_mx, obs_norm.mean, obs_norm.inv_std)

        return _call_norm

    def _core_raw(params: dict[str, Any], x_in: mx.array) -> mx.array:
        orig = actor.trainable_parameters()
        try:
            actor.update(params)
            try:
                out = actor(x_in, deterministic=True, compute_dtype=compute_dtype)
            except TypeError:
                out = actor(x_in, deterministic=True)
            act = out[0] if isinstance(out, tuple) else out
            return act.astype(mx.float32)
        finally:
            actor.update(orig)

    compiled_raw = mx.compile(_core_raw)

    if obs_norm is None:
        return lambda aobs_mx: compiled_raw(actor.trainable_parameters(), aobs_mx)

    def _call_custom_norm(aobs_mx: mx.array) -> mx.array:
        x = obs_norm.normalize(aobs_mx) if hasattr(obs_norm, "normalize") else obs_norm(aobs_mx)
        return compiled_raw(actor.trainable_parameters(), x)

    return _call_custom_norm


def _apply_pi_body_into(
    engine: Any,
    aobs_np: np.ndarray,
    frames_np: np.ndarray,
    *,
    prop_off: int,
    pi_off: int,
    skip_mask_np: np.ndarray | None = None,
) -> None:
    """Invoke ``engine.pi_body_fwd`` and write 224-D features into ``aobs_np`` in-place."""
    if not hasattr(engine, "pi_body_fwd"):
        return
    aobs_mx = mx.array(aobs_np, dtype=mx.float32)
    fr_mx = mx.array(frames_np, dtype=mx.int32)
    skip_mx = mx.array(skip_mask_np, dtype=mx.bool_) if skip_mask_np is not None else None
    out = engine.pi_body_fwd(aobs_mx, fr_mx, prop_off=prop_off, pi_off=pi_off, skip_mask=skip_mx)
    mx.eval(out)
    out_np = np.asarray(out, dtype=aobs_np.dtype)
    if out_np.shape == aobs_np.shape:
        aobs_np[:] = out_np
    elif out_np.ndim == 2 and out_np.shape[0] == aobs_np.shape[0] and out_np.shape[1] == BM_PI_BODY_DIM:
        aobs_np[:, pi_off : pi_off + BM_PI_BODY_DIM] = out_np
    else:
        raise ValueError(
            f"Unexpected pi_body_fwd output shape {out_np.shape}; expected {aobs_np.shape} or ({aobs_np.shape[0]}, {BM_PI_BODY_DIM})"
        )


def _mx_to_np_safe(x: mx.array, dtype: Any) -> np.ndarray:
    """Convert MLX array (including bfloat16) safely to NumPy with target dtype."""
    if x.dtype == mx.bfloat16:
        x = x.astype(mx.float16 if dtype == np.float16 else mx.float32)
    arr = np.asarray(x)
    return arr if arr.dtype == dtype else arr.astype(dtype, copy=False)


class RealPhysicsEMAStream:
    """Forward-only real-physics EMA deployment stream (pure MLX + NumPy, zero PyTorch/Triton).

    Steps ``width`` parallel worlds under the deterministic EMA actor from clean frame-0 starts
    (nominal friction, zero obs noise, ``is_fresh=1, prev_a=0``) and provides ``burn_in(...)``,
    ``overwrite_bptt_starts(...)`` (NumPy), and ``overwrite_bptt_starts_mx(...)`` (GPU-resident MLX)
    for mixing deployment states into BPTT window starts.
    """

    def __init__(
        self,
        bones_lib: Any,
        *,
        engine: EMAStreamEngineProtocol | Any | None = None,
        step_fn: Callable[..., dict[str, Any]] | None = None,
        reset_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
        robot: G1RobotConst | None = None,
        # Canonical frozen `train.sh` settings
        width: int = 2048,
        steps_per_iter: int = 2,
        burn_in_steps: int = 150,
        start_iter: int = 1800,
        frac: float = 0.25,
        # Physics & observation layout
        floor_friction: float = 1.0,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_prior_rho: float = 0.0,
        obs_applied_action: bool = False,
        obs_hist: int = HIST,
        goal_steps: int = BM_GOAL_STEPS,
        goal_offsets: Sequence[int] | None = DEFAULT_GOAL_OFFSETS,
        deployable: bool = True,
        use_pi_body: bool = True,
        priority_weights: np.ndarray | mx.array | None = None,
        priority_mix: float = 0.0,
        compute_dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
    ) -> None:
        if engine is None and step_fn is None:
            raise ValueError("Provide either `engine` (EMAStreamEngineProtocol) or `step_fn`.")
        if width <= 0:
            raise ValueError(f"width must be > 0, got {width}")

        self.lib = bones_lib
        self.engine = engine
        self.step_fn = step_fn
        self.reset_fn = reset_fn
        self.robot = robot if robot is not None else (getattr(engine, "robot", None) or G1RobotConst())

        self.width = int(width)
        self.steps_per_iter = max(int(steps_per_iter), 1)
        self.burn_in_steps = max(int(burn_in_steps), 0)
        self.start_iter = int(start_iter)
        self.frac = float(min(max(frac, 0.0), 1.0))

        self.floor_friction = float(floor_friction)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_prior_rho = float(action_prior_rho)
        self.obs_applied_action = bool(obs_applied_action)
        self.obs_hist_len = int(obs_hist)
        self.goal_steps = int(goal_steps)
        self.goal_offsets: tuple[int, ...] | None = tuple(int(o) for o in goal_offsets) if goal_offsets is not None else None
        self.deployable = bool(deployable)
        self.use_pi_body = bool(use_pi_body)
        self.compute_dtype = compute_dtype
        self._aobs_dtype = mx.bfloat16 if compute_dtype == mx.bfloat16 else mx.float32
        self._rng = np.random.default_rng(int(seed))

        self.hist_frame_dim = PROPRIO_DIM
        self.anc_a_dim = 6 if self.deployable else (ANCHOR_DIM + BM_ROOT_ERR_DIM)
        self.pi_body_dim = BM_PI_BODY_DIM if self.use_pi_body else 0
        self.prop_off = (self.obs_hist_len - 1) * self.hist_frame_dim
        self.pi_off = self.obs_hist_len * self.hist_frame_dim + self.anc_a_dim
        self.goal_dim = self.goal_steps * GOAL_FRAME_DIM
        self.aobs_dim = int(self.obs_hist_len * self.hist_frame_dim + self.anc_a_dim + self.pi_body_dim + self.goal_dim)

        self.alpha_np = np.asarray(self.robot.action_scale_np, dtype=np.float32)
        self.q0_np = np.asarray(self.robot.q0_np, dtype=np.float32)
        self.ctrl_lo_np = np.asarray(self.robot.ctrl_lo_np, dtype=np.float32)
        self.ctrl_hi_np = np.asarray(self.robot.ctrl_hi_np, dtype=np.float32)
        self._prior_vel_coeff_act = (
            (self.action_prior_rho * KD_OVER_KP_G1) / (self.alpha_np * max(self.action_range, 1e-8))
        ).astype(np.float32)
        self._prior_vel_coeff_nm_mx = mx.array(self._prior_vel_coeff_act * self.action_range, dtype=mx.float32)

        # Clip metadata & 1 / clip_len sampling CDF
        self.n_clips = int(bones_lib.n_clips)
        self.starts_i32 = np.asarray(bones_lib.starts_i32_np, dtype=np.int32)
        self.lengths_i32 = np.asarray(bones_lib.lengths_i32_np, dtype=np.int32)
        self.clip_end_i32 = np.asarray(bones_lib.clip_end_i32_np, dtype=np.int32)

        inv_len = 1.0 / np.maximum(self.lengths_i32.astype(np.float64), 1.0)
        self.base_clip_probs = inv_len / max(float(np.sum(inv_len)), 1e-30)
        self.clip_cdf = np.empty((self.n_clips,), dtype=np.float64)
        self.priority_mix = float(min(max(priority_mix, 0.0), 1.0))

        # Auto-detect Metal GPU backend for 100% GPU-resident execution
        self._metal_backend = _resolve_metal_backend(engine) if (step_fn is None and reset_fn is None) else None
        self._gpu_mode: bool = self._metal_backend is not None

        # Cached compiled deterministic actor forward passes keyed by (id(actor), id(obs_norm))
        self._det_actor_cache: dict[tuple[int, int], Callable[[mx.array], mx.array]] = {}

        # GPU-resident state & rotating reset pool (allocated when _gpu_mode is True)
        self._rst_pool: dict[str, mx.array] | None = None
        self._rst_pool_age: int = 0
        self._rst_pool_period: int = 8
        self._np_dirty: bool = False

        W = self.width
        self._q_np = np.zeros((W, G1_NQ), dtype=np.float32)
        self._qd_np = np.zeros((W, G1_NV), dtype=np.float32)
        self._ws_np = np.zeros((W, G1_NV), dtype=np.float32)
        self._frame_np = np.zeros((W,), dtype=np.int32)
        self._clip_id_np = np.zeros((W,), dtype=np.int32)
        self._clip_end_np = np.zeros((W,), dtype=np.int32)
        self._prev_a_np = np.zeros((W, G1_NU), dtype=np.float32)
        self._obs_hist_np = np.zeros((W, self.obs_hist_len, self.hist_frame_dim), dtype=np.float16)
        self._is_fresh_np = np.ones((W,), dtype=np.uint8)
        self._aobs_np = np.zeros((W, self.aobs_dim), dtype=np.float32)

        if self._gpu_mode:
            assert self._metal_backend is not None
            sim, _ = self._metal_backend
            self._ref_last_mx: mx.array = getattr(engine, "ref_last", None)
            if self._ref_last_mx is None:
                self._ref_last_mx = bones_lib.last_i32
            self._ref_table_mx: mx.array | None = (
                None if getattr(sim, "has_bones_ref_mmap", False) else mx.array(bones_lib.ref_mm)
            )
            self._goal_offsets_mx: mx.array | None = (
                mx.array(self.goal_offsets, dtype=mx.int32) if self.goal_offsets is not None else None
            )
            self._tp_w = float(getattr(engine, "tp_w", 2.0))
            self._tp_dz0 = float(getattr(engine, "tp_dz0", 0.08))
            self._tp_dtilt0 = float(getattr(engine, "tp_dtilt0", 0.10))
            self._w_action_rate = float(getattr(engine, "w_action_rate", -0.10))
            self._build_compiled_gpu_post_mux()

        self.set_clip_priority(priority_weights, self.priority_mix)

        # Status & counters
        self.active: bool = False
        self.done_count: int = 0
        self.fail_count: int = 0
        self.total_steps: int = 0

        # Initialize all stream worlds to clean frame-0 starts
        self.reset_all()

    # ------------------------------------------------------------------
    # Seamless NumPy state properties (zero overhead in CPU mode, lazy sync in GPU mode)
    # ------------------------------------------------------------------
    def _ensure_np_synced(self) -> None:
        if (not self._gpu_mode) or (not self._np_dirty):
            return
        hist_f16_mx = self._hist_mx.astype(mx.float16)
        aobs_f32_mx = self._aobs_mx.astype(mx.float32)
        mx.eval(
            self._q_mx,
            self._v_mx,
            self._ws_mx,
            self._pa_mx,
            self._frame_mx,
            self._clip_id_mx,
            self._clip_end_mx,
            self._fresh_mx,
            hist_f16_mx,
            aobs_f32_mx,
        )
        self._q_np[:] = np.asarray(self._q_mx, dtype=np.float32)
        self._qd_np[:] = np.asarray(self._v_mx, dtype=np.float32)
        self._ws_np[:] = np.asarray(self._ws_mx, dtype=np.float32)
        self._prev_a_np[:] = np.asarray(self._pa_mx, dtype=np.float32)
        self._frame_np[:] = np.asarray(self._frame_mx, dtype=np.int32)
        self._clip_id_np[:] = np.asarray(self._clip_id_mx, dtype=np.int32)
        self._clip_end_np[:] = np.asarray(self._clip_end_mx, dtype=np.int32)
        self._is_fresh_np[:] = np.asarray(self._fresh_mx, dtype=np.uint8)
        self._obs_hist_np[:] = np.asarray(hist_f16_mx, dtype=np.float16).reshape(
            self.width, self.obs_hist_len, self.hist_frame_dim
        )
        self._aobs_np[:] = np.asarray(aobs_f32_mx, dtype=np.float32)
        self._np_dirty = False

    @property
    def q(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._q_np

    @property
    def qd(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._qd_np

    @property
    def v(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._qd_np

    @property
    def ws(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._ws_np

    @property
    def frame(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._frame_np

    @property
    def clip_id(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._clip_id_np

    @property
    def clip_end(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._clip_end_np

    @property
    def prev_a(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._prev_a_np

    @property
    def obs_hist(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._obs_hist_np

    @property
    def is_fresh(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._is_fresh_np

    @property
    def aobs(self) -> np.ndarray:
        self._ensure_np_synced()
        return self._aobs_np

    # ------------------------------------------------------------------
    # Compiled GPU Helpers
    # ------------------------------------------------------------------
    def _get_det_actor_fn(self, actor: Any, obs_norm: Any | None) -> Callable[[mx.array], mx.array]:
        key = (id(actor), id(obs_norm))
        fn = self._det_actor_cache.get(key)
        if fn is None:
            fn = _make_compiled_det_actor(actor, obs_norm, compute_dtype=self.compute_dtype)
            self._det_actor_cache[key] = fn
        return fn

    def _build_compiled_gpu_post_mux(self) -> None:
        obs_hist_len = self.obs_hist_len
        h_dim = self.hist_frame_dim
        deployable = self.deployable
        use_pi_body = self.use_pi_body
        pi_body_dim = self.pi_body_dim
        has_goal = self.goal_steps > 0
        aobs_dtype = self._aobs_dtype
        W = self.width

        def _post_mux_core(
            q_post: mx.array,
            v_post: mx.array,
            ws_post: mx.array,
            pa_post: mx.array,
            f_next: mx.array,
            term: mx.array,
            prop: mx.array,
            anc: mx.array,
            rerr: mx.array,
            goal: mx.array,
            old_cid: mx.array,
            old_cend: mx.array,
            old_hist: mx.array,
            rst_q: mx.array,
            rst_v: mx.array,
            rst_f: mx.array,
            rst_cid: mx.array,
            rst_cend: mx.array,
            rst_hist: mx.array,
            rst_aobs: mx.array,
        ) -> tuple[
            mx.array, mx.array, mx.array, mx.array,
            mx.array, mx.array, mx.array, mx.array,
            mx.array, mx.array, mx.array, mx.array,
        ]:
            nonfin = (~mx.all(mx.isfinite(q_post) & (mx.abs(q_post) < 1.0e38), axis=-1)) | (
                ~mx.all(mx.isfinite(v_post) & (mx.abs(v_post) < 1.0e38), axis=-1)
            )
            fell = (term > 0.5) | nonfin
            ended = f_next >= old_cend
            done = fell | ended
            done_2d = done[:, None]

            prop_t = mx.clip(prop, -65000.0, 65000.0).astype(aobs_dtype)
            if obs_hist_len > 1:
                hist_surv = mx.concatenate([old_hist[:, h_dim:], prop_t], axis=-1)
            else:
                hist_surv = prop_t

            parts: list[mx.array] = [hist_surv]
            if deployable:
                parts.append(anc[:, 3:9].astype(aobs_dtype))
            else:
                parts.append(anc.astype(aobs_dtype))
                parts.append(rerr.astype(aobs_dtype))
            if use_pi_body:
                parts.append(mx.zeros((W, pi_body_dim), dtype=aobs_dtype))
            if has_goal:
                parts.append(goal.astype(aobs_dtype))
            aobs_surv = mx.concatenate(parts, axis=-1)

            next_q = mx.where(done_2d, rst_q, q_post)
            next_v = mx.where(done_2d, rst_v, v_post)
            next_ws = mx.where(done_2d, mx.array(0.0, dtype=mx.float32), ws_post)
            next_pa = mx.where(done_2d, mx.array(0.0, dtype=mx.float32), pa_post)
            next_f = mx.where(done, rst_f, f_next)
            next_cid = mx.where(done, rst_cid, old_cid)
            next_cend = mx.where(done, rst_cend, old_cend)
            next_fresh = mx.where(done, mx.array(1, dtype=mx.uint8), mx.array(0, dtype=mx.uint8))
            next_hist = mx.where(done_2d, rst_hist, hist_surv)
            next_aobs = mx.where(done_2d, rst_aobs, aobs_surv)
            return (
                next_q, next_v, next_ws, next_pa,
                next_f, next_cid, next_cend, next_fresh,
                next_hist, next_aobs,
                done.astype(mx.uint8), fell.astype(mx.uint8),
            )

        self._compiled_post_mux = mx.compile(_post_mux_core)

    def _build_frame0_states_gpu(self, clip_ids: np.ndarray) -> dict[str, mx.array]:
        """Materialize clean frame-0 states & observations 100% on MLX GPU."""
        assert self._metal_backend is not None
        _, task_ops = self._metal_backend
        c_ids = clip_ids.astype(np.int32, copy=False)
        n = int(c_ids.shape[0])
        f0_np = self.starts_i32[c_ids]
        cend_np = self.clip_end_i32[c_ids]

        f0_mx = mx.array(f0_np, dtype=mx.int32)
        cid_mx = mx.array(c_ids, dtype=mx.int32)
        cend_mx = mx.array(cend_np, dtype=mx.int32)
        mat = task_ops.bones_materialize_ref(
            self._ref_last_mx,
            f0_mx,
            ref_table=self._ref_table_mx,
            goal_offsets=self._goal_offsets_mx,
            goal_steps=self.goal_steps,
            out_qpos=True,
            out_qvel=True,
            out_bpos=True,
            out_bquat=True,
            out_blin=True,
            out_bang=True,
            out_goal_f32=(self.goal_steps > 0 and self._aobs_dtype == mx.float32),
            out_goal_bf16=(self.goal_steps > 0 and self._aobs_dtype == mx.bfloat16),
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
            tp_w=self._tp_w,
            tp_dz0=self._tp_dz0,
            tp_dtilt0=self._tp_dtilt0,
            w_action_rate=self._w_action_rate,
            anchor_pelvis=True,
            is_fresh=z_fr,
        )
        h_off = self.obs_hist_len * self.hist_frame_dim
        prop_t = mx.clip(ob.proprio, -65000.0, 65000.0).astype(self._aobs_dtype)
        hist_flat = mx.broadcast_to(prop_t[:, None, :], (n, self.obs_hist_len, self.hist_frame_dim)).reshape(n, h_off)

        parts: list[mx.array] = [hist_flat]
        if self.deployable:
            parts.append(ob.anchor_rel[:, 3:9].astype(self._aobs_dtype))
        else:
            parts.append(ob.anchor_rel.astype(self._aobs_dtype))
            parts.append(ob.root_err.astype(self._aobs_dtype))
        if self.use_pi_body:
            parts.append(mx.zeros((n, self.pi_body_dim), dtype=self._aobs_dtype))
        if self.goal_steps > 0:
            parts.append(mat.goal_bf16 if self._aobs_dtype == mx.bfloat16 else mat.goal_f32)
        aobs_mx = mx.concatenate(parts, axis=-1)

        if self.use_pi_body:
            aobs_mx = task_ops.pi_body_fwd(
                aobs_mx,
                f0_mx,
                self._ref_last_mx,
                prop_off=self.prop_off,
                pi_off=self.pi_off,
                ref_primary=self._ref_table_mx,
            )

        return {
            "q": mat.qpos,
            "v": mat.qvel,
            "frame": f0_mx,
            "clip_id": cid_mx,
            "clip_end": cend_mx,
            "hist": hist_flat,
            "aobs": aobs_mx,
        }

    def _get_gpu_reset_pool_step(self) -> dict[str, mx.array]:
        """Return a rotated W-slot GPU reset pool, refreshing every ``_rst_pool_period`` steps."""
        if self._rst_pool is None or self._rst_pool_age >= self._rst_pool_period:
            c_ids = self._sample_clip_ids(self.width)
            self._rst_pool = self._build_frame0_states_gpu(c_ids)
            self._rst_pool_age = 0
        age = self._rst_pool_age
        self._rst_pool_age += 1
        if age == 0:
            return self._rst_pool
        shift = (age * 137) % self.width
        return {k: mx.roll(v, shift=shift, axis=0) for k, v in self._rst_pool.items()}

    # ------------------------------------------------------------------
    # Schedule, Priority, Reset
    # ------------------------------------------------------------------
    def should_activate(self, current_iter: int) -> bool:
        """Return True when stream is inactive and ``current_iter >= start_iter`` (1800)."""
        return (not self.active) and (self.start_iter >= 0) and (int(current_iter) >= self.start_iter)

    def set_active(self, active: bool) -> None:
        self.active = bool(active)

    def set_clip_priority(
        self,
        priority_weights: np.ndarray | mx.array | None = None,
        priority_mix: float | None = None,
    ) -> None:
        """Update clip sampling CDF: ``(1 - mix) * (1 / clip_len) + mix * priority_probs``."""
        if priority_mix is not None:
            self.priority_mix = float(min(max(priority_mix, 0.0), 1.0))
        if priority_weights is None or self.priority_mix <= 0.0:
            probs = self.base_clip_probs
        else:
            pw = np.maximum(_to_np(priority_weights, np.float64), 0.0)
            if pw.shape != (self.n_clips,):
                raise ValueError(f"priority_weights must have shape ({self.n_clips},), got {pw.shape}")
            s = float(np.sum(pw))
            if s > 0.0:
                probs = (1.0 - self.priority_mix) * self.base_clip_probs + self.priority_mix * (pw / s)
            else:
                probs = self.base_clip_probs
        np.cumsum(probs, out=self.clip_cdf)
        self.clip_cdf /= max(float(self.clip_cdf[-1]), 1e-30)
        self.clip_cdf[-1] = 1.0
        self._rst_pool = None

    def _sample_clip_ids(self, n: int) -> np.ndarray:
        u = self._rng.random(int(n)) * (1.0 - 1.0e-12)
        return np.clip(np.searchsorted(self.clip_cdf, u, side="right"), 0, self.n_clips - 1).astype(np.int32)

    def _build_frame0_states(self, clip_ids: np.ndarray) -> dict[str, np.ndarray]:
        """Build a batch of exact frame-0 clip starts (``is_fresh=1, prev_a=0, ws=0``) in NumPy."""
        c_ids = clip_ids.astype(np.int32, copy=False)
        n = int(c_ids.shape[0])
        f0 = self.starts_i32[c_ids].copy()
        cend = self.clip_end_i32[c_ids].copy()

        if self.reset_fn is not None:
            rst = self.reset_fn(f0)
            q0 = _to_np(rst["q"], np.float32)
            v0 = _to_np(rst["v"], np.float32)
            prop0 = _to_np(rst["proprio"], np.float32)
            anc0 = _to_np(rst["anchor_rel"], np.float32)
            rerr0 = _to_np(rst.get("root_err", np.zeros((n, BM_ROOT_ERR_DIM), dtype=np.float32)), np.float32)
            goal0 = _to_np(rst["goal"], np.float32)
        elif self.engine is not None:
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
            rerr0 = np.asarray(ob.get("root_err", mx.zeros((n, BM_ROOT_ERR_DIM))), dtype=np.float32)
            goal0 = np.asarray(mat["goal"], dtype=np.float32)
        else:
            q0_mx, v0_mx, _ = self.lib.decode_qpos_qvel(f0, need_qvel=True)
            assert v0_mx is not None
            mx.eval(q0_mx, v0_mx)
            q0 = np.asarray(q0_mx, dtype=np.float32)
            v0 = np.asarray(v0_mx, dtype=np.float32)
            prop0 = np.zeros((n, PROPRIO_DIM), dtype=np.float32)
            anc0 = np.zeros((n, ANCHOR_DIM), dtype=np.float32)
            rerr0 = np.zeros((n, BM_ROOT_ERR_DIM), dtype=np.float32)
            goal0 = np.zeros((n, self.goal_dim), dtype=np.float32)

        prop_f16 = np.clip(prop0, -65000.0, 65000.0).astype(np.float16)
        hist = np.broadcast_to(prop_f16[:, None, :], (n, self.obs_hist_len, self.hist_frame_dim)).copy()
        aobs = np.zeros((n, self.aobs_dim), dtype=np.float32)
        h_off = self.obs_hist_len * self.hist_frame_dim
        aobs[:, :h_off] = hist.astype(np.float32).reshape(n, h_off)
        if self.deployable:
            aobs[:, h_off : h_off + 6] = anc0[:, 3:9]
        else:
            aobs[:, h_off : h_off + ANCHOR_DIM] = anc0
            aobs[:, h_off + ANCHOR_DIM : h_off + self.anc_a_dim] = rerr0
        aobs[:, self.aobs_dim - self.goal_dim :] = goal0

        if self.use_pi_body and self.engine is not None:
            _apply_pi_body_into(self.engine, aobs, f0, prop_off=self.prop_off, pi_off=self.pi_off)

        return {
            "q": q0,
            "v": v0,
            "frame": f0,
            "clip_id": c_ids,
            "clip_end": cend,
            "obs_hist": hist,
            "aobs": aobs,
        }

    def reset_all(self, clip_ids: np.ndarray | mx.array | None = None) -> None:
        """Reset all ``width`` worlds to exact frame-0 clip starts."""
        c_ids = (
            self._sample_clip_ids(self.width)
            if clip_ids is None
            else _to_np(clip_ids, np.int32).reshape(self.width)
        )
        if self._gpu_mode:
            st = self._build_frame0_states_gpu(c_ids)
            self._q_mx = st["q"]
            self._v_mx = st["v"]
            self._ws_mx = mx.zeros((self.width, G1_NV), dtype=mx.float32)
            self._pa_mx = mx.zeros((self.width, G1_NU), dtype=mx.float32)
            self._frame_mx = st["frame"]
            self._clip_id_mx = st["clip_id"]
            self._clip_end_mx = st["clip_end"]
            self._fresh_mx = mx.ones((self.width,), dtype=mx.uint8)
            self._hist_mx = st["hist"]
            self._aobs_mx = st["aobs"]
            self._rst_pool = None
            self._np_dirty = True
            mx.eval(
                self._q_mx, self._v_mx, self._ws_mx, self._pa_mx,
                self._frame_mx, self._clip_id_mx, self._clip_end_mx,
                self._fresh_mx, self._hist_mx, self._aobs_mx,
            )
            return

        st_np = self._build_frame0_states(c_ids)
        self._q_np[:] = st_np["q"]
        self._qd_np[:] = st_np["v"]
        self._ws_np.fill(0.0)
        self._prev_a_np.fill(0.0)
        self._frame_np[:] = st_np["frame"]
        self._clip_id_np[:] = st_np["clip_id"]
        self._clip_end_np[:] = st_np["clip_end"]
        self._is_fresh_np.fill(1)
        self._obs_hist_np[:] = st_np["obs_hist"]
        self._aobs_np[:] = st_np["aobs"]

    # ------------------------------------------------------------------
    # Stepping: GPU-Resident Fast Path & Generic Protocol Fallback
    # ------------------------------------------------------------------
    def _step_once_gpu_lazy(
        self,
        det_actor_fn: Callable[[mx.array], mx.array],
    ) -> tuple[mx.array, mx.array]:
        """Enqueue 1 GPU-resident EMA control step without forcing a CPU sync.

        Returns ``(done_u8 [W], fell_u8 [W])`` for deferred counter accumulation.
        """
        assert self._metal_backend is not None
        sim, task_ops = self._metal_backend

        # 1. Compiled deterministic EMA actor forward (BF16)
        act_raw_mx = det_actor_fn(self._aobs_mx)

        # 2. Action -> ctrl + next reference materialization
        if self.action_prior_rho == 0.0:
            a_nm_mx, ctrl_mx, f_next_mx = task_ops.bones_act_to_ctrl(
                act_raw_mx,
                self._frame_mx,
                self._ref_last_mx,
                ref_table=self._ref_table_mx,
                residual_action=self.residual_action,
                action_range=self.action_range,
                write_f_next=True,
            )
            mat = task_ops.bones_materialize_ref(
                self._ref_last_mx,
                f_next_mx,
                ref_table=self._ref_table_mx,
                goal_offsets=self._goal_offsets_mx,
                goal_steps=self.goal_steps,
                out_qpos=True,
                out_qvel=False,
                out_bpos=True,
                out_bquat=True,
                out_blin=True,
                out_bang=True,
                out_goal_f32=(self.goal_steps > 0 and self._aobs_dtype == mx.float32),
                out_goal_bf16=(self.goal_steps > 0 and self._aobs_dtype == mx.bfloat16),
            )
            base_q = mat.qpos[:, 7:36] if self.residual_action else self.robot.q0[None, :]
        else:
            f_next_mx = mx.minimum(self._frame_mx + 1, self._clip_end_mx)
            mat = task_ops.bones_materialize_ref(
                self._ref_last_mx,
                f_next_mx,
                ref_table=self._ref_table_mx,
                goal_offsets=self._goal_offsets_mx,
                goal_steps=self.goal_steps,
                out_qpos=True,
                out_qvel=True,
                out_bpos=True,
                out_bquat=True,
                out_blin=True,
                out_bang=True,
                out_goal_f32=(self.goal_steps > 0 and self._aobs_dtype == mx.float32),
                out_goal_bf16=(self.goal_steps > 0 and self._aobs_dtype == mx.bfloat16),
            )
            a_nm_mx = act_raw_mx * self.action_range + mat.qvel[:, 6:35] * self._prior_vel_coeff_nm_mx[None, :]
            base_q = mat.qpos[:, 7:36] if self.residual_action else self.robot.q0[None, :]
            ctrl_mx = mx.clip(base_q + self.robot.action_scale[None, :] * a_nm_mx, self.robot.ctrl_lo, self.robot.ctrl_hi)

        # 3. Single-encoder fused Physics + 32-link Kin + BM Obs/Rew
        step_res = task_ops.step_kin_bm_fwd(
            self._q_mx,
            self._v_mx,
            ctrl_mx,
            a_nm_mx,
            self._pa_mx,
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
            tp_w=self._tp_w,
            tp_dz0=self._tp_dz0,
            tp_dtilt0=self._tp_dtilt0,
            w_action_rate=self._w_action_rate,
            anchor_pelvis=True,
            compute_mberr=False,
            ws_v_in=self._ws_mx,
            is_fresh=self._fresh_mx,
            return_ws=True,
        )

        prop_mx = step_res.proprio
        pa_post_mx = a_nm_mx
        if self.obs_applied_action:
            pa_post_mx = (ctrl_mx - base_q) / self.robot.action_scale[None, :]
            prop_mx = mx.concatenate([prop_mx[:, :64], pa_post_mx], axis=-1)

        goal_mx = (
            (mat.goal_bf16 if self._aobs_dtype == mx.bfloat16 else mat.goal_f32)
            if self.goal_steps > 0
            else mx.zeros((self.width, 0), dtype=self._aobs_dtype)
        )
        rst = self._get_gpu_reset_pool_step()

        # 4. Compiled GPU post-step update + done reset mux
        (
            next_q, next_v, next_ws, next_pa,
            next_f, next_cid, next_cend, next_fresh,
            next_hist, next_aobs,
            done_u8, fell_u8,
        ) = self._compiled_post_mux(
            step_res.q_out,
            step_res.v_out,
            step_res.ws_v_out,
            pa_post_mx,
            f_next_mx,
            step_res.terminated,
            prop_mx,
            step_res.anchor_rel,
            step_res.root_err,
            goal_mx,
            self._clip_id_mx,
            self._clip_end_mx,
            self._hist_mx,
            rst["q"],
            rst["v"],
            rst["frame"],
            rst["clip_id"],
            rst["clip_end"],
            rst["hist"],
            rst["aobs"],
        )

        # 5. PiBody 224-D FK directly into BF16 aobs on surviving slots
        if self.use_pi_body:
            next_aobs = task_ops.pi_body_fwd(
                next_aobs,
                next_f,
                self._ref_last_mx,
                prop_off=self.prop_off,
                pi_off=self.pi_off,
                ref_primary=self._ref_table_mx,
                skip_mask=done_u8,
            )

        self._q_mx = next_q
        self._v_mx = next_v
        self._ws_mx = next_ws
        self._pa_mx = next_pa
        self._frame_mx = next_f
        self._clip_id_mx = next_cid
        self._clip_end_mx = next_cend
        self._fresh_mx = next_fresh
        self._hist_mx = next_hist
        self._aobs_mx = next_aobs
        self._np_dirty = True
        self.total_steps += 1
        return done_u8, fell_u8

    def _step_many_gpu(
        self,
        actor: Any,
        obs_norm: Any | None,
        n_steps: int,
        *,
        track_counts: bool = True,
        chunk_size: int = 8,
    ) -> None:
        if n_steps <= 0:
            return
        det_actor_fn = self._get_det_actor_fn(actor, obs_norm)
        done_acc = mx.array(0, dtype=mx.int32)
        fail_acc = mx.array(0, dtype=mx.int32)

        rem = n_steps
        while rem > 0:
            c = min(rem, chunk_size)
            for _ in range(c):
                d_u8, f_u8 = self._step_once_gpu_lazy(det_actor_fn)
                if track_counts:
                    done_acc = done_acc + mx.sum(d_u8.astype(mx.int32))
                    fail_acc = fail_acc + mx.sum(f_u8.astype(mx.int32))
            rem -= c
            mx.eval(
                self._q_mx, self._v_mx, self._ws_mx, self._pa_mx,
                self._frame_mx, self._clip_id_mx, self._clip_end_mx,
                self._fresh_mx, self._hist_mx, self._aobs_mx,
                done_acc, fail_acc,
            )

        if track_counts:
            self.done_count += int(done_acc.item())
            self.fail_count += int(fail_acc.item())

    def _step_once(
        self,
        actor: Any,
        obs_norm: Any | None = None,
        *,
        track_counts: bool = True,
    ) -> None:
        """Advance all ``width`` worlds by 1 deterministic real-physics EMA step."""
        if self._gpu_mode:
            self._step_many_gpu(actor, obs_norm, 1, track_counts=track_counts)
            return

        W = self.width
        det_actor_fn = self._get_det_actor_fn(actor, obs_norm)
        aobs_mx = mx.array(self._aobs_np, dtype=mx.float32)
        act_raw_mx = det_actor_fn(aobs_mx)
        mx.eval(act_raw_mx)
        act_raw = np.asarray(act_raw_mx, dtype=np.float32)

        f_next = np.minimum(self._frame_np + 1, self._clip_end_np).astype(np.int32)
        a_nm = act_raw * self.action_range
        if self.action_prior_rho != 0.0:
            ref_qd = np.asarray(self.lib.ref_mm[f_next, 42:71], dtype=np.float32)
            a_nm = a_nm + ref_qd * (self._prior_vel_coeff_act[None, :] * self.action_range)

        if self.step_fn is not None:
            out = self.step_fn(
                mx.array(self._q_np),
                mx.array(self._qd_np),
                mx.array(self._ws_np),
                mx.array(a_nm),
                mx.array(self._prev_a_np),
                mx.array(self._frame_np),
                mx.array(self._is_fresh_np),
            )
            q_post = _to_np(out["q_next"], np.float32)
            v_post = _to_np(out["v_next"], np.float32)
            ws_post = _to_np(out.get("ws_next", np.zeros_like(v_post)), np.float32)
            f_post = _to_np(out.get("f_next", f_next), np.int32)
            term_post = _to_np(out["term"], np.float32)
            prop_post = _to_np(out["proprio"], np.float32)
            anc_post = _to_np(out["anchor_rel"], np.float32)
            rerr_post = _to_np(out.get("root_err", np.zeros((W, BM_ROOT_ERR_DIM), dtype=np.float32)), np.float32)
            goal_post = _to_np(out["goal"], np.float32)
            pa_post = _to_np(out.get("a_nm", a_nm), np.float32)
        else:
            assert self.engine is not None
            f_next_mx = mx.array(f_next, dtype=mx.int32)
            mat = self.engine.bones_materialize(f_next_mx, goal_steps=self.goal_steps, goal_offsets=self.goal_offsets)
            if self.residual_action:
                base_q = mat["qpos"][:, 7:36]
            else:
                base_q = self.robot.q0[None, :]
            a_nm_mx = mx.array(a_nm, dtype=mx.float32)
            ctrl_mx = mx.clip(base_q + self.robot.action_scale[None, :] * a_nm_mx, self.robot.ctrl_lo, self.robot.ctrl_hi)

            phys = self.engine.forward_step(
                mx.array(self._q_np),
                mx.array(self._qd_np),
                mx.array(self._ws_np),
                ctrl_mx,
                floor_friction=self.floor_friction,
                record_tape=False,
            )
            ob = self.engine.bm_obs_rew_fwd(
                phys["q_next"],
                phys["v_next"],
                a_nm_mx,
                mx.array(self._prev_a_np),
                mat["qpos"],
                mat["body_pos"],
                mat["body_quat"],
                mat["body_lin_vel"],
                mat["body_ang_vel"],
                is_fresh=mx.array(self._is_fresh_np),
                xpos=phys.get("xpos"),
                xquat=phys.get("xquat"),
                cvel=phys.get("cvel"),
            )
            mx.eval(
                phys["q_next"],
                phys["v_next"],
                phys["ws_next"],
                ob["term"],
                ob["proprio"],
                ob["anchor_rel"],
                mat["goal"],
            )
            q_post = np.asarray(phys["q_next"], dtype=np.float32)
            v_post = np.asarray(phys["v_next"], dtype=np.float32)
            ws_post = np.asarray(phys["ws_next"], dtype=np.float32)
            f_post = f_next
            term_post = np.asarray(ob["term"], dtype=np.float32)
            prop_post = np.asarray(ob["proprio"], dtype=np.float32)
            anc_post = np.asarray(ob["anchor_rel"], dtype=np.float32)
            rerr_post = np.asarray(ob.get("root_err", mx.zeros((W, BM_ROOT_ERR_DIM))), dtype=np.float32)
            goal_post = np.asarray(mat["goal"], dtype=np.float32)
            if self.obs_applied_action:
                mx.eval(ctrl_mx, base_q)
                pa_post = (np.asarray(ctrl_mx, dtype=np.float32) - np.asarray(base_q, dtype=np.float32)) / self.alpha_np[None, :]
                prop_post = prop_post.copy()
                prop_post[:, 64:93] = pa_post
            else:
                pa_post = a_nm

        nonfin = (~np.all(np.isfinite(q_post) & (np.abs(q_post) < 1.0e38), axis=-1)) | (
            ~np.all(np.isfinite(v_post) & (np.abs(v_post) < 1.0e38), axis=-1)
        )
        fell = (term_post > 0.5) | nonfin
        ended = f_post >= self._clip_end_np
        done = fell | ended

        if track_counts:
            self.done_count += int(np.sum(done))
            self.fail_count += int(np.sum(fell))

        alive = np.flatnonzero(~done)
        if alive.size > 0:
            self._q_np[alive] = q_post[alive]
            self._qd_np[alive] = v_post[alive]
            self._ws_np[alive] = ws_post[alive]
            self._prev_a_np[alive] = pa_post[alive]
            self._frame_np[alive] = f_post[alive]
            self._is_fresh_np[alive] = 0

            if self.obs_hist_len > 1:
                self._obs_hist_np[alive, :-1, :] = self._obs_hist_np[alive, 1:, :]
            p_new_f16 = np.clip(prop_post[alive], -65000.0, 65000.0).astype(np.float16)
            self._obs_hist_np[alive, -1, :] = p_new_f16

            h_off = self.obs_hist_len * self.hist_frame_dim
            self._aobs_np[alive, :h_off] = self._obs_hist_np[alive].astype(np.float32).reshape(alive.size, h_off)
            if self.deployable:
                self._aobs_np[alive, h_off : h_off + 6] = anc_post[alive, 3:9]
            else:
                self._aobs_np[alive, h_off : h_off + ANCHOR_DIM] = anc_post[alive]
                self._aobs_np[alive, h_off + ANCHOR_DIM : h_off + self.anc_a_dim] = rerr_post[alive]
            self._aobs_np[alive, self.aobs_dim - self.goal_dim :] = goal_post[alive]

            if self.use_pi_body and self.engine is not None:
                _apply_pi_body_into(
                    self.engine,
                    self._aobs_np,
                    self._frame_np,
                    prop_off=self.prop_off,
                    pi_off=self.pi_off,
                    skip_mask_np=done,
                )

        done_ids = np.flatnonzero(done)
        if done_ids.size > 0:
            new_clips = self._sample_clip_ids(done_ids.size)
            rst = self._build_frame0_states(new_clips)
            self._q_np[done_ids] = rst["q"]
            self._qd_np[done_ids] = rst["v"]
            self._ws_np[done_ids] = 0.0
            self._prev_a_np[done_ids] = 0.0
            self._frame_np[done_ids] = rst["frame"]
            self._clip_id_np[done_ids] = rst["clip_id"]
            self._clip_end_np[done_ids] = rst["clip_end"]
            self._is_fresh_np[done_ids] = 1
            self._obs_hist_np[done_ids] = rst["obs_hist"]
            self._aobs_np[done_ids] = rst["aobs"]

        self.total_steps += 1

    def step(
        self,
        actor: Any,
        obs_norm: Any | None = None,
        *,
        steps: int | None = None,
        track_counts: bool = True,
    ) -> None:
        """Advance the real-physics EMA deployment stream by ``steps`` (default ``steps_per_iter=2``)."""
        n_steps = max(self.steps_per_iter if steps is None else int(steps), 0)
        if n_steps == 0:
            return
        if self._gpu_mode:
            self._step_many_gpu(actor, obs_norm, n_steps, track_counts=track_counts)
            return
        for _ in range(n_steps):
            self._step_once(actor, obs_norm=obs_norm, track_counts=track_counts)

    def burn_in(
        self,
        actor: Any,
        obs_norm: Any | None = None,
        *,
        steps: int | None = None,
        reset_first: bool = True,
    ) -> float:
        """Activate stream and burn in ``steps`` (default ``burn_in_steps=150``) real-physics EMA steps."""
        t0 = time.perf_counter()
        if reset_first:
            self.reset_all()
        n_steps = self.burn_in_steps if steps is None else max(int(steps), 0)
        if self._gpu_mode:
            self._step_many_gpu(actor, obs_norm, n_steps, track_counts=True)
        else:
            for _ in range(n_steps):
                self._step_once(actor, obs_norm=obs_norm, track_counts=True)
        self.set_active(True)
        return time.perf_counter() - t0

    def valid_mask(self, horizon: int = 24) -> np.ndarray:
        """Boolean mask ``[width]`` of live stream states satisfying ``frame + horizon + 1 < clip_end`` and finite."""
        if self._gpu_mode:
            vm = (
                (self._frame_mx + int(horizon) + 1 < self._clip_end_mx)
                & mx.all(mx.isfinite(self._q_mx), axis=-1)
                & mx.all(mx.isfinite(self._v_mx), axis=-1)
            )
            mx.eval(vm)
            return np.asarray(vm, dtype=bool)
        return (
            (self._frame_np + int(horizon) + 1 < self._clip_end_np)
            & np.all(np.isfinite(self._q_np), axis=-1)
            & np.all(np.isfinite(self._qd_np), axis=-1)
        )

    # ------------------------------------------------------------------
    # BPTT Start Overwrite: GPU-Direct MLX API + Backward-Compatible NumPy API
    # ------------------------------------------------------------------
    def overwrite_bptt_starts_mx(
        self,
        frac: float | None,
        rst_q: mx.array,
        rst_qd: mx.array,
        rst_frames: mx.array,
        rst_pa: mx.array,
        rst_hist: mx.array,
        rst_fresh: mx.array,
        *,
        horizon: int = 24,
        rst_ws: mx.array | None = None,
        rst_ep: mx.array | None = None,
        rst_fric: mx.array | None = None,
        rst_enc: mx.array | None = None,
        rst_com: mx.array | None = None,
        rst_aobs: mx.array | None = None,
        require_active: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array,
        mx.array | None,
        mx.array | None,
        mx.array | None,
        mx.array | None,
        mx.array | None,
        mx.array | None,
        mx.array,
    ]:
        """Overwrite the last ``int(W * frac)`` BPTT start slots directly on MLX GPU (ZERO CPU ``aobs`` copy!).

        Accepts ``rst_hist`` in either 2D flat ``[W, obs_hist * 93]`` or 3D ``[W, obs_hist, 93]`` shape.
        Returns ``(rst_q, rst_qd, rst_frames, rst_pa, rst_hist, rst_fresh, rst_ws, rst_ep,
        rst_fric, rst_enc, rst_com, rst_aobs, ema_mask)``.
        """
        W = int(rst_q.shape[0])
        eff_frac = self.frac if frac is None else float(frac)
        k = min(int(W * eff_frac), W)
        empty_mask = mx.zeros((W,), dtype=mx.bool_)
        if k <= 0 or (require_active and not self.active):
            return (
                rst_q, rst_qd, rst_frames, rst_pa, rst_hist, rst_fresh,
                rst_ws, rst_ep, rst_fric, rst_enc, rst_com, rst_aobs, empty_mask,
            )

        h_flat = self.obs_hist_len * self.hist_frame_dim
        if rst_hist.ndim == 2:
            if int(rst_hist.shape[1]) != h_flat:
                raise ValueError(f"rst_hist shape {rst_hist.shape} incompatible with obs_hist*proprio={h_flat}")
        elif rst_hist.ndim == 3:
            if int(rst_hist.shape[1]) != self.obs_hist_len or int(rst_hist.shape[2]) != self.hist_frame_dim:
                raise ValueError(
                    f"rst_hist shape {rst_hist.shape} incompatible with stream "
                    f"(obs_hist={self.obs_hist_len}, hist_frame_dim={self.hist_frame_dim})"
                )
        else:
            raise ValueError(f"Expected 2D or 3D rst_hist, got shape {rst_hist.shape}")

        valid_ids = np.flatnonzero(self.valid_mask(horizon=horizon))
        n_valid = int(valid_ids.size)
        if n_valid == 0:
            return (
                rst_q, rst_qd, rst_frames, rst_pa, rst_hist, rst_fresh,
                rst_ws, rst_ep, rst_fric, rst_enc, rst_com, rst_aobs, empty_mask,
            )

        gen = rng if rng is not None else self._rng
        if n_valid < k:
            n_write = n_valid
            pick = valid_ids[:n_write]
        else:
            n_write = k
            pick = valid_ids[gen.integers(0, n_valid, size=n_write)]

        start_w = W - k
        end_w = start_w + n_write

        def _splice(dst: mx.array, src_slice: mx.array) -> mx.array:
            s_cast = src_slice.astype(dst.dtype) if src_slice.dtype != dst.dtype else src_slice
            parts: list[mx.array] = []
            if start_w > 0:
                parts.append(dst[:start_w])
            parts.append(s_cast)
            if end_w < W:
                parts.append(dst[end_w:])
            return mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

        if self._gpu_mode:
            pick_mx = mx.array(pick, dtype=mx.int32)
            src_q = self._q_mx[pick_mx]
            src_v = self._v_mx[pick_mx]
            src_f = self._frame_mx[pick_mx]
            src_pa = self._pa_mx[pick_mx]
            src_h = self._hist_mx[pick_mx]
            src_fr = self._fresh_mx[pick_mx]
            src_ws = self._ws_mx[pick_mx] if rst_ws is not None else None
            src_ao = self._aobs_mx[pick_mx] if rst_aobs is not None else None
        else:
            src_q = mx.array(self._q_np[pick], dtype=mx.float32)
            src_v = mx.array(self._qd_np[pick], dtype=mx.float32)
            src_f = mx.array(self._frame_np[pick], dtype=mx.int32)
            src_pa = mx.array(self._prev_a_np[pick], dtype=mx.float32)
            src_h = mx.array(self._obs_hist_np[pick].astype(np.float32, copy=False), dtype=rst_hist.dtype)
            src_fr = mx.array(self._is_fresh_np[pick], dtype=mx.uint8)
            src_ws = mx.array(self._ws_np[pick], dtype=mx.float32) if rst_ws is not None else None
            src_ao = mx.array(self._aobs_np[pick], dtype=rst_aobs.dtype) if rst_aobs is not None else None

        src_h_shaped = src_h.reshape((n_write,) + tuple(int(d) for d in rst_hist.shape[1:]))

        out_q = _splice(rst_q, src_q)
        out_qd = _splice(rst_qd, src_v)
        out_f = _splice(rst_frames, src_f)
        out_pa = _splice(rst_pa, src_pa)
        out_hist = _splice(rst_hist, src_h_shaped)
        out_fresh = _splice(rst_fresh, src_fr)
        out_ws = _splice(rst_ws, src_ws) if (rst_ws is not None and src_ws is not None) else rst_ws
        out_ep = _splice(rst_ep, mx.zeros((n_write,), dtype=rst_ep.dtype)) if rst_ep is not None else None
        out_fric = _splice(rst_fric, mx.ones((n_write,), dtype=rst_fric.dtype)) if rst_fric is not None else None
        out_enc = (
            _splice(rst_enc, mx.zeros((n_write,) + tuple(int(d) for d in rst_enc.shape[1:]), dtype=rst_enc.dtype))
            if rst_enc is not None
            else None
        )
        out_com = (
            _splice(rst_com, mx.zeros((n_write,) + tuple(int(d) for d in rst_com.shape[1:]), dtype=rst_com.dtype))
            if rst_com is not None
            else None
        )
        out_aobs = _splice(rst_aobs, src_ao) if (rst_aobs is not None and src_ao is not None) else rst_aobs

        ema_mask_np = np.zeros((W,), dtype=bool)
        ema_mask_np[start_w:end_w] = True
        ema_mask = mx.array(ema_mask_np, dtype=mx.bool_)

        return (
            out_q, out_qd, out_f, out_pa, out_hist, out_fresh,
            out_ws, out_ep, out_fric, out_enc, out_com, out_aobs, ema_mask,
        )

    def overwrite_bptt_starts(
        self,
        frac: float | None,
        rst_q: np.ndarray,
        rst_qd: np.ndarray,
        rst_frames: np.ndarray,
        rst_pa: np.ndarray,
        rst_hist: np.ndarray,
        rst_fresh: np.ndarray,
        *,
        horizon: int = 24,
        rst_ws: np.ndarray | None = None,
        rst_ep: np.ndarray | None = None,
        rst_fric: np.ndarray | None = None,
        rst_enc: np.ndarray | None = None,
        rst_com: np.ndarray | None = None,
        rst_aobs: np.ndarray | None = None,
        require_active: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Overwrite the last ``int(W * frac)`` BPTT start slots in-place with valid live EMA stream states (NumPy).

        Only selects live states with ``frame + horizon + 1 < clip_end`` and finite ``(q, qd)``.
        If ``0 < n_valid < k``, assigns all ``n_valid`` distinct valid states without duplicating
        and leaves the remaining slots untouched. Returns ``[W]`` bool mask of overwritten slots.
        """
        W = int(rst_q.shape[0])
        overwritten = np.zeros((W,), dtype=bool)
        eff_frac = self.frac if frac is None else float(frac)
        k = min(int(W * eff_frac), W)
        if k <= 0 or (require_active and not self.active):
            return overwritten
        if rst_hist.shape[1] != self.obs_hist_len or rst_hist.shape[2] != self.hist_frame_dim:
            raise ValueError(
                f"rst_hist shape {rst_hist.shape} incompatible with stream "
                f"(obs_hist={self.obs_hist_len}, hist_frame_dim={self.hist_frame_dim})"
            )

        valid_ids = np.flatnonzero(self.valid_mask(horizon=horizon))
        n_valid = int(valid_ids.size)
        if n_valid == 0:
            return overwritten

        gen = rng if rng is not None else self._rng
        if n_valid < k:
            n_write = n_valid
            pick = valid_ids[:n_write]
        else:
            n_write = k
            pick = valid_ids[gen.integers(0, n_valid, size=n_write)]

        start_w = W - k
        sl = slice(start_w, start_w + n_write)

        if self._gpu_mode:
            # Gather ONLY the `n_write` picked rows on GPU instead of syncing the entire stream!
            pick_mx = mx.array(pick, dtype=mx.int32)
            g_q = self._q_mx[pick_mx]
            g_v = self._v_mx[pick_mx]
            g_f = self._frame_mx[pick_mx]
            g_pa = self._pa_mx[pick_mx]
            g_h = self._hist_mx[pick_mx]
            g_fr = self._fresh_mx[pick_mx]
            eval_list = [g_q, g_v, g_f, g_pa, g_h, g_fr]
            g_ws = self._ws_mx[pick_mx] if rst_ws is not None else None
            g_ao = self._aobs_mx[pick_mx] if rst_aobs is not None else None
            if g_ws is not None:
                eval_list.append(g_ws)
            if g_ao is not None:
                eval_list.append(g_ao)
            mx.eval(*eval_list)

            rst_q[sl] = _mx_to_np_safe(g_q, rst_q.dtype)
            rst_qd[sl] = _mx_to_np_safe(g_v, rst_qd.dtype)
            rst_frames[sl] = _mx_to_np_safe(g_f, rst_frames.dtype)
            rst_pa[sl] = _mx_to_np_safe(g_pa, rst_pa.dtype)
            rst_hist[sl] = _mx_to_np_safe(g_h, rst_hist.dtype).reshape(n_write, self.obs_hist_len, self.hist_frame_dim)
            rst_fresh[sl] = _mx_to_np_safe(g_fr, rst_fresh.dtype)
            if rst_ws is not None and g_ws is not None:
                rst_ws[sl] = _mx_to_np_safe(g_ws, rst_ws.dtype)
            if rst_aobs is not None and g_ao is not None:
                rst_aobs[sl] = _mx_to_np_safe(g_ao, rst_aobs.dtype)
        else:
            rst_q[sl] = self._q_np[pick].astype(rst_q.dtype, copy=False)
            rst_qd[sl] = self._qd_np[pick].astype(rst_qd.dtype, copy=False)
            rst_frames[sl] = self._frame_np[pick].astype(rst_frames.dtype, copy=False)
            rst_pa[sl] = self._prev_a_np[pick].astype(rst_pa.dtype, copy=False)
            rst_hist[sl] = self._obs_hist_np[pick].astype(rst_hist.dtype, copy=False)
            rst_fresh[sl] = self._is_fresh_np[pick].astype(rst_fresh.dtype, copy=False)
            if rst_ws is not None:
                rst_ws[sl] = self._ws_np[pick].astype(rst_ws.dtype, copy=False)
            if rst_aobs is not None:
                rst_aobs[sl] = self._aobs_np[pick].astype(rst_aobs.dtype, copy=False)

        if rst_ep is not None:
            rst_ep[sl] = 0
        if rst_fric is not None:
            rst_fric[sl] = 1.0
        if rst_enc is not None:
            rst_enc[sl] = 0.0
        if rst_com is not None:
            rst_com[sl] = 0.0

        overwritten[sl] = True
        return overwritten

    def take_counts(self) -> dict[str, int]:
        d, f = self.done_count, self.fail_count
        self.done_count = 0
        self.fail_count = 0
        return {"done": int(d), "fail": int(f)}

    def snapshot_state(self) -> dict[str, Any]:
        self._ensure_np_synced()
        return {
            "q": self._q_np.copy(),
            "qd": self._qd_np.copy(),
            "ws": self._ws_np.copy(),
            "frame": self._frame_np.copy(),
            "clip_id": self._clip_id_np.copy(),
            "clip_end": self._clip_end_np.copy(),
            "prev_a": self._prev_a_np.copy(),
            "obs_hist": self._obs_hist_np.copy(),
            "is_fresh": self._is_fresh_np.copy(),
            "aobs": self._aobs_np.copy(),
            "active": bool(self.active),
            "done_count": int(self.done_count),
            "fail_count": int(self.fail_count),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self._q_np[:] = snap["q"]
        self._qd_np[:] = snap["qd"]
        self._ws_np[:] = snap["ws"]
        self._frame_np[:] = snap["frame"]
        self._clip_id_np[:] = snap["clip_id"]
        self._clip_end_np[:] = snap["clip_end"]
        self._prev_a_np[:] = snap["prev_a"]
        self._obs_hist_np[:] = snap["obs_hist"]
        self._is_fresh_np[:] = snap["is_fresh"]
        self._aobs_np[:] = snap["aobs"]
        self.active = bool(snap["active"])
        self.done_count = int(snap["done_count"])
        self.fail_count = int(snap["fail_count"])
        self.total_steps = int(snap["total_steps"])
        if self._gpu_mode:
            h_flat = self.obs_hist_len * self.hist_frame_dim
            self._q_mx = mx.array(self._q_np, dtype=mx.float32)
            self._v_mx = mx.array(self._qd_np, dtype=mx.float32)
            self._ws_mx = mx.array(self._ws_np, dtype=mx.float32)
            self._pa_mx = mx.array(self._prev_a_np, dtype=mx.float32)
            self._frame_mx = mx.array(self._frame_np, dtype=mx.int32)
            self._clip_id_mx = mx.array(self._clip_id_np, dtype=mx.int32)
            self._clip_end_mx = mx.array(self._clip_end_np, dtype=mx.int32)
            self._fresh_mx = mx.array(self._is_fresh_np, dtype=mx.uint8)
            self._hist_mx = mx.array(self._obs_hist_np.astype(np.float32).reshape(self.width, h_flat), dtype=self._aobs_dtype)
            self._aobs_mx = mx.array(self._aobs_np, dtype=self._aobs_dtype)
            self._rst_pool = None
            self._np_dirty = False
            mx.eval(
                self._q_mx, self._v_mx, self._ws_mx, self._pa_mx,
                self._frame_mx, self._clip_id_mx, self._clip_end_mx,
                self._fresh_mx, self._hist_mx, self._aobs_mx,
            )

    def memory_bytes(self) -> int:
        arrs = (
            self._q_np,
            self._qd_np,
            self._ws_np,
            self._frame_np,
            self._clip_id_np,
            self._clip_end_np,
            self._prev_a_np,
            self._obs_hist_np,
            self._is_fresh_np,
            self._aobs_np,
            self.clip_cdf,
        )
        return int(sum(a.nbytes for a in arrs))
