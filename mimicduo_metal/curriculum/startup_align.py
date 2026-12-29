"""First-Frame (t = 0) Action-Rate Alignment & Startup Reset Helpers for MimicDuo-Metal.

Pure Apple MLX + NumPy (zero PyTorch/Triton dependencies). Implements the frozen MimicDuo
paper recipe (`train.sh`) startup alignment:
  - ``fresh_mode = "at_start_unaliased"``
  - ``frame0_align_frac = 0.35``
  - ``mid_pa_jitter = 0.35``
  - ``mid_hist_from_ref = True``

Separates true clip starts (``f == clip_start & ~used_carry``, ``is_fresh = 1``, exact ``prev_a = 0``)
from mid-clip resets (``is_fresh = 0``, sagittally-symmetric uniform ``U[-mid_pa_jitter, +mid_pa_jitter]``
on uncarried mid-clip ``prev_a`` so ``prev_a == 0`` uniquely identifies frame-0 starts with zero extra
observation dimensions, plus optional reference-derived mid-clip proprioception history).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from mimicduo_metal.data.constants import (
    G1_NU,
    HIST,
    PROPRIO_DIM,
    Q0_NP_F32,
    SCALE_AVEL,
    SCALE_JVEL,
)

FreshMode = Literal["off", "at_start", "at_start_unaliased", "non_carried"]

__all__ = [
    "FreshMode",
    "StartupAlignConfig",
    "StartupGateActionMapper",
    "apply_startup_reset_alignment",
    "compute_setpoint_action_change",
    "fill_mid_hist_from_ref",
    "inject_frame0_resets",
    "inject_frame0_resets_inplace",
    "recommended_action_range_hparams",
]


@dataclass(frozen=True)
class StartupAlignConfig:
    """Configuration for Step-0 action-rate alignment and mid-clip reset de-aliasing.

    Frozen MimicDuo paper recipe defaults (matching ``configs/train.sh``):
      - ``fresh_mode = "at_start_unaliased"``
      - ``frame0_align_frac = 0.35``
      - ``mid_pa_jitter = 0.35``
      - ``mid_hist_from_ref = True``
      - ``clean_envs_also_unaliased = True``
    """

    fresh_mode: FreshMode = "at_start_unaliased"
    frame0_align_frac: float = 0.35
    mid_pa_jitter: float = 0.35
    mid_hist_from_ref: bool = True
    clean_envs_also_unaliased: bool = True

    def __post_init__(self) -> None:
        if self.fresh_mode not in ("off", "at_start", "at_start_unaliased", "non_carried"):
            raise ValueError(f"Unknown fresh_mode={self.fresh_mode!r}")
        if not (0.0 <= self.frame0_align_frac <= 1.0):
            raise ValueError(f"frame0_align_frac must be in [0, 1], got {self.frame0_align_frac}")
        if self.mid_pa_jitter < 0.0:
            raise ValueError(f"mid_pa_jitter must be >= 0, got {self.mid_pa_jitter}")


def inject_frame0_resets_inplace(
    rst_frames: np.ndarray,
    rst_at_start: np.ndarray,
    clip_starts: np.ndarray,
    clip_id_of_frame: np.ndarray,
    frame0_align_frac: float,
    *,
    rst_bins: np.ndarray | None = None,
    clip_bin_offset: np.ndarray | None = None,
    eligible_mask: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Snap a random fraction of eligible non-start reset slots to clip frame 0 in-place (NumPy).

    Args:
        rst_frames: ``[W]`` int32 reset frame indices (updated in-place).
        rst_at_start: ``[W]`` bool mask of true clip starts (updated in-place).
        clip_starts: ``[N_clips]`` int32 first frame index of each clip.
        clip_id_of_frame: ``[N_frames]`` int32 clip index per frame.
        frame0_align_frac: Probability in ``[0, 1]`` of snapping an eligible non-start slot to frame 0.
        rst_bins: Optional ``[W]`` int32 reset bin indices (updated in-place if provided).
        clip_bin_offset: Optional ``[N_clips]`` int32 first bin index per clip (used with ``rst_bins``).
        eligible_mask: Optional ``[W]`` bool mask restricting which slots may be snapped.
        rng: Optional ``np.random.Generator`` for deterministic sampling.

    Returns:
        ``[W]`` bool mask of slots newly snapped to frame 0.
    """
    w = int(rst_frames.shape[0])
    frac = float(frame0_align_frac)
    if frac <= 0.0 or w == 0:
        return np.zeros((w,), dtype=bool)

    gen = rng if rng is not None else np.random.default_rng()
    c_ids = clip_id_of_frame[rst_frames]
    c_starts = clip_starts[c_ids]
    draw = gen.random(w) < frac
    snap = draw & (~rst_at_start)
    if eligible_mask is not None:
        snap = snap & np.asarray(eligible_mask, dtype=bool)

    if np.any(snap):
        rst_frames[snap] = c_starts[snap]
        rst_at_start[snap] = True
        if rst_bins is not None and clip_bin_offset is not None:
            rst_bins[snap] = clip_bin_offset[c_ids[snap]]
    return snap


def inject_frame0_resets(
    rst_frames: np.ndarray | mx.array,
    rst_at_start: np.ndarray | mx.array,
    clip_starts: np.ndarray | mx.array,
    clip_id_of_frame: np.ndarray | mx.array,
    frame0_align_frac: float,
    *,
    rst_bins: np.ndarray | mx.array | None = None,
    clip_bin_offset: np.ndarray | mx.array | None = None,
    eligible_mask: np.ndarray | mx.array | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[Any, Any, Any | None, Any]:
    """Functional wrapper for frame-0 reset injection supporting both NumPy and MLX arrays.

    Returns ``(rst_frames_out, rst_at_start_out, rst_bins_out, snap_mask)`` matching input array type.
    """
    is_mx = isinstance(rst_frames, mx.array)
    f_np = np.array(rst_frames, dtype=np.int32, copy=True)
    ats_np = np.array(rst_at_start, dtype=bool, copy=True)
    cs_np = np.asarray(clip_starts, dtype=np.int32)
    cid_np = np.asarray(clip_id_of_frame, dtype=np.int32)
    b_np = np.array(rst_bins, dtype=np.int32, copy=True) if rst_bins is not None else None
    cbo_np = np.asarray(clip_bin_offset, dtype=np.int32) if clip_bin_offset is not None else None
    elig_np = np.asarray(eligible_mask, dtype=bool) if eligible_mask is not None else None

    snap = inject_frame0_resets_inplace(
        f_np,
        ats_np,
        cs_np,
        cid_np,
        frame0_align_frac,
        rst_bins=b_np,
        clip_bin_offset=cbo_np,
        eligible_mask=elig_np,
        rng=rng,
    )
    if is_mx:
        return (
            mx.array(f_np, dtype=mx.int32),
            mx.array(ats_np, dtype=mx.bool_),
            mx.array(b_np, dtype=mx.int32) if b_np is not None else None,
            mx.array(snap, dtype=mx.bool_),
        )
    return f_np, ats_np, b_np, snap


def apply_startup_reset_alignment(
    rst_at_start: np.ndarray | mx.array,
    used_carry: np.ndarray | mx.array,
    rst_pa: np.ndarray | mx.array,
    cfg: StartupAlignConfig,
    *,
    out_is_fresh_u8: np.ndarray | None = None,
    legacy_fresh_val: bool = False,
    rng: np.random.Generator | None = None,
    inplace: bool = True,
) -> tuple[Any, Any]:
    """Compute exact per-env ``is_fresh`` uint8 mask and optional mid-clip ``rst_pa`` de-aliasing.

    Exact kernel semantics (``action_rate_setpoint=1, residual_action=1``):
      - ``is_fresh[w] == 1``: ``chg = a_nm_0 + (ref_q[f_next] - q0) / alpha`` (exact eval step-0)
      - ``is_fresh[w] == 0``: ``chg = (a_nm_t - prev_a) + (ref_q[f_next] - ref_q[f_cur]) / alpha``

    On true clip starts (``rst_at_start & ~used_carry``), ``rst_pa`` is ALWAYS zeroed.
    In ``"at_start_unaliased"`` mode, uncarried mid-clip slots receive sagittally-symmetric uniform
    jitter ``U[-mid_pa_jitter, +mid_pa_jitter]`` so ``prev_a == 0`` exclusively signals frame-0 starts.

    Returns:
        ``(rst_pa_out, is_fresh_u8)`` matching input array type (NumPy or MLX). When inputs are
        NumPy arrays and ``inplace=True``, ``rst_pa`` (and ``out_is_fresh_u8`` if given) are mutated
        in-place as well.
    """
    is_mx = isinstance(rst_pa, mx.array) or isinstance(rst_at_start, mx.array)
    ats = np.asarray(rst_at_start, dtype=bool)
    uc = np.asarray(used_carry, dtype=bool)
    pa = rst_pa if (isinstance(rst_pa, np.ndarray) and inplace and not is_mx) else np.array(rst_pa, dtype=np.float32, copy=True)

    w = int(ats.shape[0])
    if out_is_fresh_u8 is not None and not is_mx:
        fresh = out_is_fresh_u8
    else:
        fresh = np.empty((w,), dtype=np.uint8)

    true_start = ats & (~uc)
    uncarried_mid = (~ats) & (~uc)

    # Always guarantee exact zero prev_a on true frame-0 clip starts
    if np.any(true_start):
        pa[true_start] = 0.0

    if cfg.fresh_mode == "off":
        fresh.fill(1 if legacy_fresh_val else 0)
    elif cfg.fresh_mode == "at_start":
        fresh[:] = true_start.astype(np.uint8)
    elif cfg.fresh_mode == "at_start_unaliased":
        fresh[:] = true_start.astype(np.uint8)
        if cfg.mid_pa_jitter > 0.0 and np.any(uncarried_mid):
            gen = rng if rng is not None else np.random.default_rng()
            n_mid = int(np.sum(uncarried_mid))
            jitter = gen.uniform(-float(cfg.mid_pa_jitter), float(cfg.mid_pa_jitter), size=(n_mid, pa.shape[-1])).astype(
                pa.dtype, copy=False
            )
            pa[uncarried_mid] = jitter
    elif cfg.fresh_mode == "non_carried":
        fresh[:] = (~uc).astype(np.uint8)
    else:
        raise ValueError(f"Unhandled fresh_mode={cfg.fresh_mode!r}")

    if is_mx:
        return mx.array(pa, dtype=mx.float32), mx.array(fresh, dtype=mx.uint8)
    return pa, fresh


def fill_mid_hist_from_ref(
    rst_frames: np.ndarray | mx.array,
    enc_bias: np.ndarray | mx.array,
    mid_hist_mask: np.ndarray | mx.array,
    bones_lib: Any,
    obs_hist: np.ndarray | mx.array,
    *,
    q0_np: np.ndarray | None = None,
    prop_noise_lim: np.ndarray | None = None,
    obs_noise: bool = False,
    aobs: np.ndarray | mx.array | None = None,
    rng: np.random.Generator | None = None,
    inplace: bool = True,
) -> tuple[Any, Any | None]:
    """Populate historical proprioception slots ``0 .. H_hist-2`` from reference trajectory on mid-clip resets.

    Exact pure-NumPy/MLX mirror of ``_fill_mid_hist_bones_kernel`` in ``MimicDuo``:
      For each uncarried mid-clip reset slot ``w`` where ``mid_hist_mask[w] == True`` and each
      history index ``h_idx in [0, H_hist - 1)`` (with ``lag = (H_hist - 1) - h_idx``):
        ``f_h = max(clip_start[clip_id[fr[w]]], fr[w] - lag)``
        ``proprio[0:29]  = ref_q[f_h] - q0 + enc_bias[w]``
        ``proprio[29:58] = ref_qd[f_h] * 0.2``
        ``proprio[58:61] = (R^T @ w_world[f_h]) * 0.5``
        ``proprio[61:64] = -R[2, :]`` (body-frame gravity)
        ``proprio[64:93] = 0`` (plus optional uniform noise if ``obs_noise=True``)

    History slot ``H_hist - 1`` (the current reset frame) is left untouched.
    """
    is_mx = isinstance(obs_hist, mx.array)
    hist_np = (
        obs_hist
        if (isinstance(obs_hist, np.ndarray) and inplace and not is_mx)
        else np.array(obs_hist, copy=True)
    )
    aobs_np = (
        None
        if aobs is None
        else (aobs if (isinstance(aobs, np.ndarray) and inplace and not is_mx) else np.array(aobs, copy=True))
    )

    h_len = int(hist_np.shape[1])
    if h_len <= 1:
        if is_mx:
            return mx.array(hist_np), (mx.array(aobs_np) if aobs_np is not None else None)
        return hist_np, aobs_np

    mask_np = np.asarray(mid_hist_mask, dtype=bool)
    active_ids = np.flatnonzero(mask_np)
    if active_ids.size == 0:
        if is_mx:
            return mx.array(hist_np), (mx.array(aobs_np) if aobs_np is not None else None)
        return hist_np, aobs_np

    fr_np = np.asarray(rst_frames, dtype=np.int64)[active_ids]
    eb_np = np.asarray(enc_bias, dtype=np.float32)[active_ids]
    q0 = Q0_NP_F32 if q0_np is None else np.asarray(q0_np, dtype=np.float32)

    cid = bones_lib.clip_id_i32_np[fr_np].astype(np.int64)
    c_start = bones_lib.starts_i32_np[cid].astype(np.int64)

    n_act = int(active_ids.size)
    n_past = h_len - 1
    lags = np.arange(n_past, 0, -1, dtype=np.int64)  # [H_hist-1, ..., 1]
    f_h = np.maximum(c_start[:, None], fr_np[:, None] - lags[None, :])  # [N_act, H_hist-1]

    rows = np.asarray(bones_lib.ref_mm[f_h.reshape(-1)], dtype=np.float32).reshape(n_act, n_past, 71)
    q_j = rows[:, :, 7:36]
    qd_j = rows[:, :, 42:71] * float(SCALE_JVEL)
    p_pos = q_j - q0[None, None, :] + eb_np[:, None, :]

    q_wxyz = rows[:, :, 3:7]
    inv_n = 1.0 / np.maximum(np.linalg.norm(q_wxyz, axis=-1, keepdims=True), 1e-8)
    qn = q_wxyz * inv_n
    qw, qx, qy, qz = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]

    w_world = rows[:, :, 39:42]
    q_conj_xyz = np.stack((-qx, -qy, -qz), axis=-1)
    t_cross = 2.0 * np.cross(q_conj_xyz, w_world, axis=-1)
    w_local = (w_world + qw[..., None] * t_cross + np.cross(q_conj_xyz, t_cross, axis=-1)) * float(SCALE_AVEL)

    gx = -2.0 * (qx * qz - qw * qy)
    gy = -2.0 * (qy * qz + qw * qx)
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    grav_local = np.stack((gx, gy, gz), axis=-1)
    p_act = np.zeros((n_act, n_past, G1_NU), dtype=np.float32)

    prop = np.concatenate([p_pos, qd_j, w_local, grav_local, p_act], axis=-1)  # [N_act, H_hist-1, 93]

    if obs_noise and prop_noise_lim is not None:
        gen = rng if rng is not None else np.random.default_rng()
        nlim = np.asarray(prop_noise_lim, dtype=np.float32)
        noise = gen.uniform(-1.0, 1.0, size=prop.shape).astype(np.float32) * nlim[None, None, :]
        prop = prop + noise

    hist_np[active_ids, :n_past, :PROPRIO_DIM] = prop.astype(hist_np.dtype, copy=False)
    if aobs_np is not None:
        hist_frame_dim = int(hist_np.shape[2])
        if hist_frame_dim == PROPRIO_DIM:
            aobs_np[active_ids, : n_past * PROPRIO_DIM] = prop.reshape(n_act, n_past * PROPRIO_DIM).astype(
                aobs_np.dtype, copy=False
            )
        else:
            for h_i in range(n_past):
                off = h_i * hist_frame_dim
                aobs_np[active_ids, off : off + PROPRIO_DIM] = prop[:, h_i, :].astype(aobs_np.dtype, copy=False)

    if is_mx:
        return mx.array(hist_np), (mx.array(aobs_np) if aobs_np is not None else None)
    return hist_np, aobs_np


def compute_setpoint_action_change(
    a_nm: mx.array,
    prev_a: mx.array,
    ref_q_next: mx.array,
    ref_q_prev: mx.array,
    q0: mx.array,
    action_scale: mx.array,
    is_fresh: mx.array,
    *,
    residual_action: bool = True,
    action_rate_setpoint: bool = True,
) -> mx.array:
    """Exact MLX reference of setpoint action-rate difference ``chg`` (matches ``MotrixGrad BM task kernel``)."""
    if not (residual_action and action_rate_setpoint):
        return a_nm - prev_a
    inv_sc = 1.0 / action_scale
    fresh_chg = a_nm + (ref_q_next - q0) * inv_sc
    cont_chg = (a_nm - prev_a) + (ref_q_next - ref_q_prev) * inv_sc
    mask = is_fresh.astype(mx.bool_)[..., None]
    return mx.where(mask, fresh_chg, cont_chg)


def recommended_action_range_hparams(
    action_range: float,
    *,
    base_range: float = 2.0,
    base_target_sigma: float = 0.15,
    base_mean_scale: float = 0.25,
    base_log_std_min: float = -5.0,
    base_log_std_max: float = 0.5,
) -> dict[str, float]:
    """Scale-invariant exploration & head-gain compensation when widening ``action_range``."""
    r = float(action_range)
    if r <= 0.0:
        raise ValueError(f"action_range must be > 0, got {r}")
    ratio = float(base_range) / r
    target_sigma = float(base_target_sigma) * ratio
    mean_scale = float(base_mean_scale) * ratio
    log_std_min = min(float(base_log_std_min), math.log(max(math.exp(base_log_std_min) * ratio, 1e-4)))
    log_std_max = min(float(base_log_std_max), float(base_log_std_max) + math.log(ratio))
    return {
        "action_range": r,
        "target_sigma": round(target_sigma, 6),
        "actor_mean_scale": round(mean_scale, 6),
        "log_std_min": round(log_std_min, 4),
        "log_std_max": round(log_std_max, 4),
        "physical_target_sigma_nm": round(r * target_sigma, 6),
    }


class StartupGateActionMapper:
    """Deployable ``a_prev == 0`` startup reference gate ``a_0 = g_0 * a_ref + a_res`` (MLX)."""

    def __init__(
        self,
        q0: mx.array | np.ndarray,
        action_scale: mx.array | np.ndarray,
        ctrl_lo: mx.array | np.ndarray,
        ctrl_hi: mx.array | np.ndarray,
        *,
        gate_body: float = 0.5,
        gate_wrist: float | None = None,
        wrist_indices: tuple[int, ...] = (20, 21, 27, 28),
    ) -> None:
        self.q0 = mx.array(np.asarray(q0, dtype=np.float32), dtype=mx.float32)
        self.action_scale = mx.array(np.asarray(action_scale, dtype=np.float32), dtype=mx.float32)
        self.inv_scale = 1.0 / self.action_scale
        self.ctrl_lo = mx.array(np.asarray(ctrl_lo, dtype=np.float32), dtype=mx.float32)
        self.ctrl_hi = mx.array(np.asarray(ctrl_hi, dtype=np.float32), dtype=mx.float32)
        g_np = np.full((int(self.q0.shape[0]),), float(gate_body), dtype=np.float32)
        if gate_wrist is not None:
            for idx in wrist_indices:
                g_np[int(idx)] = float(gate_wrist)
        self.gate = mx.array(g_np, dtype=mx.float32)

    def base_qpos(self, ref_q_next: mx.array, is_start: mx.array) -> mx.array:
        q0 = self.q0[None, :]
        g = self.gate[None, :]
        gated = q0 + g * (ref_q_next - q0)
        return mx.where(is_start.astype(mx.bool_)[..., None], gated, ref_q_next)

    def ctrl_and_env_action(
        self,
        a_nm: mx.array,
        ref_q_next: mx.array,
        is_start: mx.array,
    ) -> tuple[mx.array, mx.array]:
        base = self.base_qpos(ref_q_next, is_start)
        q_tgt = mx.clip(base + self.action_scale[None, :] * a_nm, self.ctrl_lo, self.ctrl_hi)
        a_env = (q_tgt - self.q0[None, :]) * self.inv_scale[None, :]
        return q_tgt, a_env
