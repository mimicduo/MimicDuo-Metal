"""Failure-Driven BONES Curriculum, Tier-1 Priors, Reverse Bisection, Frontier & Carried States.

Pure Apple MLX + NumPy (zero PyTorch/Triton dependencies). Vectorized CPU NumPy operations run
in microseconds on Apple Silicon Unified Memory without MLX graph churn while loading directly
from ``BonesMotionLibMLX.curr_cache`` and ``BonesMotionLibMLX.tier1_tables``.

Implements all canonical frozen MimicDuo paper recipe (``configs/train.sh``) settings:
  - 1,024-cluster k-means base coverage (auto-loaded from ``BonesMotionLibMLX.curr_cache``),
  - Beta-Thompson review pool (``review_capacity=4096``, ``review_share=0.15 -> 0.30``, mirror-twin pooled),
  - Reverse bisection (``reverse_share=0.05 -> 0.10``, ``reverse_max_lead=8``, ``reverse_top_k=512``),
  - Stage-2 Frontier Practice (``frontier_share=0.25 -> 0.45``, ``frontier_win_frames=50``, ``hard_floor_q=0.001``),
  - Stage-2 ``stage2_real_falls_only=True`` with anti-starvation wide fallback
    ``real_fall_fallback_top_k=2048`` whenever failing clips < ``stage2_real_falls_thresh=200``,
  - Stage-2 schedule (``stage2_start_iter=3000``, ``stage2_ramp_iters=1400``, early trigger when
    exam real falls <= ``stage2_real_falls_thresh=200``),
  - Offline Tier-1 priors (``tier1_moments_share: 0.30 -> 0.20``, ``tier1_postures_share: 0.15 -> 0.10``,
    ``tier1_stage2_scale=1.0``, applied BEFORE hard fallback!),
  - ``RealPhysicsCarryBank`` (``131,072`` hashed bin slots storing reached ``(q, v, pa, obs_hist)``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mimicduo_metal.curriculum.oracle_branch import (
    OracleStatePool,
    PreFailureTrail,
    _as_hw_np,
    _gather_hw_pairs_mx,
    _to_np,
)
from mimicduo_metal.data.bones_motion import (
    build_mirror_bin_map,
    build_mirror_clip_groups,
    compute_bones_reference_clusters_mlx,
    load_curriculum_cache_npz,
    load_tier1_tables_npz,
    save_curriculum_cache_npz,
    verify_names_sha256,
)
from mimicduo_metal.data.constants import (
    BIN_SIZE,
    G1_NQ,
    G1_NU,
    G1_NV,
    HIST,
    MAX_REWARD,
    PROPRIO_DIM,
    TERM_HEIGHT,
    TERM_TILT,
)

STRICT_ORI_RAD = math.radians(57.0)
STRICT_ORI_MAX_BAD_STEPS = 10
COS_HALF_STRICT_ORI = math.cos(STRICT_ORI_RAD * 0.5)
NEAR_MISS_START = 0.50
FALLS_TO_JOIN = 2.0
PREDECESSOR_PROB = 0.50
CARRY_SLOTS = 1 << 17  # 131,072 hashed bin slots
KD_OVER_KP_G1 = 2.0 / (10.0 * math.pi)

__all__ = [
    "BonesFailureCurriculum",
    "CARRY_SLOTS",
    "COS_HALF_STRICT_ORI",
    "FALLS_TO_JOIN",
    "KD_OVER_KP_G1",
    "NEAR_MISS_START",
    "PREDECESSOR_PROB",
    "RealPhysicsCarryBank",
    "STRICT_ORI_MAX_BAD_STEPS",
    "STRICT_ORI_RAD",
    "TERM_HEIGHT",
    "TERM_TILT",
    "build_mirror_bin_map",
    "build_mirror_clip_groups",
    "compute_bones_reference_clusters_mlx",
    "save_curriculum_cache_npz",
]


class RealPhysicsCarryBank:
    """Hashed per-bin real-physics carried-state bank (131,072 slots storing ``(q, v, pa, obs_hist)``).

    On macOS Apple Silicon Unified Memory, ``np.zeros`` pages are demand-allocated so even with
    131,072 slots + fp16 ``obs_hist``, initialization takes microseconds and consumes physical RAM
    only for populated bins.
    """

    def __init__(
        self,
        slots: int = CARRY_SLOTS,
        *,
        obs_hist_len: int = HIST,
        proprio_dim: int = PROPRIO_DIM,
        store_obs_hist: bool = True,
    ) -> None:
        if slots <= 0 or (slots & (slots - 1)) != 0:
            raise ValueError(f"slots must be a positive power of two, got {slots}")
        self.slots = int(slots)
        self.mask = self.slots - 1
        self.obs_hist_len = int(obs_hist_len)
        self.proprio_dim = int(proprio_dim)
        self.store_obs_hist = bool(store_obs_hist and self.obs_hist_len > 0 and self.proprio_dim > 0)

        self.p_f32 = np.zeros((self.slots, 3), dtype=np.float32)
        # q_rest(33) + v(35) + pa(29) = 97 fp16 values (exact parity with MimicDuo)
        self.state_f16 = np.zeros((self.slots, 97), dtype=np.float16)
        self.frame_i32 = np.full((self.slots,), -1, dtype=np.int32)
        self.bin_i32 = np.full((self.slots,), -1, dtype=np.int32)
        self.has_obs_hist = np.zeros((self.slots,), dtype=bool)
        self.obs_hist_f16: np.ndarray | None = (
            np.zeros((self.slots, self.obs_hist_len, self.proprio_dim), dtype=np.float16)
            if self.store_obs_hist
            else None
        )

    def clear(self) -> None:
        self.frame_i32.fill(-1)
        self.bin_i32.fill(-1)
        self.has_obs_hist.fill(False)

    def count_occupied(self) -> int:
        return int(np.sum(self.bin_i32 >= 0))

    def write_batch(
        self,
        q36: np.ndarray | mx.array,
        v35: np.ndarray | mx.array,
        pa29: np.ndarray | mx.array,
        frames_i32: np.ndarray | mx.array,
        bins_i32: np.ndarray | mx.array,
        valid_mask: np.ndarray | mx.array | None = None,
        *,
        obs_hist: np.ndarray | mx.array | None = None,
        obs_hist_preclipped: bool = False,
    ) -> int:
        """Insert/overwrite carried states into hashed bin slots (last writer wins cleanly)."""
        q_np = _to_np(q36, np.float32)
        v_np = _to_np(v35, np.float32)
        pa_np = _to_np(pa29, np.float32)
        f_np = _to_np(frames_i32, np.int32)
        b_np = _to_np(bins_i32, np.int32)

        if valid_mask is None:
            all_valid = bool(np.all(b_np >= 0))
            idx = None if all_valid else np.flatnonzero(b_np >= 0)
        else:
            vm = _to_np(valid_mask, bool) & (b_np >= 0)
            all_valid = bool(np.all(vm))
            idx = None if all_valid else np.flatnonzero(vm)

        if idx is None:
            if b_np.size == 0:
                return 0
            q_v, v_v, pa_v, f_v, b_v = q_np, v_np, pa_np, f_np, b_np
        else:
            if idx.size == 0:
                return 0
            q_v = q_np[idx]
            v_v = v_np[idx]
            pa_v = pa_np[idx]
            f_v = f_np[idx]
            b_v = b_np[idx]

        # Guard against non-finite entries
        fin = (
            np.all(np.isfinite(q_v), axis=-1)
            & np.all(np.isfinite(v_v), axis=-1)
            & np.all(np.isfinite(pa_v), axis=-1)
        )
        keep_idx: np.ndarray | None = idx
        if not np.all(fin):
            keep = np.flatnonzero(fin)
            if keep.size == 0:
                return 0
            keep_idx = keep if keep_idx is None else keep_idx[keep]
            q_v, v_v, pa_v, f_v, b_v = q_v[keep], v_v[keep], pa_v[keep], f_v[keep], b_v[keep]

        slots = b_v.astype(np.int64) & self.mask
        self.p_f32[slots] = q_v[:, :3]
        packed = np.concatenate((q_v[:, 3:], v_v, pa_v), axis=-1)
        self.state_f16[slots] = np.clip(packed, -65000.0, 65000.0).astype(np.float16)
        self.frame_i32[slots] = f_v
        self.bin_i32[slots] = b_v

        if obs_hist is not None and self.obs_hist_f16 is not None:
            h_all = _to_np(obs_hist)
            h_np = h_all if keep_idx is None else h_all[keep_idx]
            if h_np.ndim == 2 and h_np.shape[1] == self.obs_hist_len * self.proprio_dim:
                h_np = h_np.reshape(h_np.shape[0], self.obs_hist_len, self.proprio_dim)
            if obs_hist_preclipped and h_np.dtype == np.float16:
                self.obs_hist_f16[slots] = h_np
            else:
                self.obs_hist_f16[slots] = np.clip(
                    h_np.astype(np.float32, copy=False), -65000.0, 65000.0
                ).astype(np.float16)
            self.has_obs_hist[slots] = True
        else:
            self.has_obs_hist[slots] = False

        return int(b_v.size)

    def lookup_and_apply(
        self,
        rst_frames: np.ndarray,
        rst_bins: np.ndarray,
        at_start: np.ndarray,
        rst_q: np.ndarray,
        rst_v: np.ndarray,
        rst_pa: np.ndarray,
        *,
        rst_hist: np.ndarray | None = None,
    ) -> np.ndarray:
        """Overwrite mid-clip reset states in-place where a matching carried bin state exists.

        Matches ``(~at_start) & (cb == rst_bins) & (cf >= 0) & (cf <= rst_frames)``.
        Returns ``[W]`` bool mask of slots where a carried state was applied.
        """
        slots = rst_bins.astype(np.int64) & self.mask
        cb = self.bin_i32[slots]
        cf = self.frame_i32[slots]
        use = (~at_start) & (cb == rst_bins) & (cf >= 0) & (cf <= rst_frames)
        hit = np.flatnonzero(use)
        if hit.size == 0:
            return use

        h_slots = slots[hit]
        p_c = self.p_f32[h_slots]
        rest = self.state_f16[h_slots].astype(np.float32)
        rst_q[hit, :3] = p_c
        rst_q[hit, 3:] = rest[:, :33]
        rst_v[hit] = rest[:, 33:68]
        rst_pa[hit] = rest[:, 68:97]
        rst_frames[hit] = cf[hit]

        if rst_hist is not None and self.obs_hist_f16 is not None:
            has_h = self.has_obs_hist[h_slots]
            if np.any(has_h):
                hit_h = hit[has_h]
                slots_h = h_slots[has_h]
                rst_hist[hit_h] = self.obs_hist_f16[slots_h].astype(rst_hist.dtype, copy=False)
        return use


def _np_topk_desc(vals: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(top_vals, top_idx)`` sorted descending for 1D array ``vals`` in O(N + k log k)."""
    n = int(vals.shape[0])
    k = min(max(int(k), 0), n)
    if k == 0:
        return np.empty((0,), dtype=vals.dtype), np.empty((0,), dtype=np.int64)
    if k >= n:
        order = np.argsort(-vals, kind="stable")
        return vals[order], order
    part = np.argpartition(-vals, k - 1)[:k]
    order = part[np.argsort(-vals[part], kind="stable")]
    return vals[order], order


class BonesFailureCurriculum:
    """Failure Review + Reverse Bisection + Stage-2 Frontier + Tier-1 Priors + Type-Balanced Base Curriculum."""

    def __init__(
        self,
        bones_lib: Any,
        num_envs: int,
        max_episode_steps: int,
        *,
        # Canonical frozen `train.sh` settings!
        review_share: float = 0.15,
        review_share_end: float | None = 0.30,
        reverse_share: float = 0.05,
        reverse_share_end: float | None = 0.10,
        start_iters: int = 40,
        review_capacity: int = 4096,
        review_levels: int = 2,
        review_recent: int = 3,
        reverse_max_lead: int = 8,
        reverse_top_k: int = 512,
        window_bins: int = 1,
        decay_per_step: float = 0.9995,
        deficit_weight: float = 0.5,
        near_miss_weight: float = 1.0,
        severity_power: float = 2.0,
        unverified_steps: float = 100.0,
        use_carried_states: bool = True,
        carry_slots: int = CARRY_SLOTS,
        carry_obs_hist_len: int = HIST,
        carry_store_obs_hist: bool = True,
        seed: int = 0,
        # Stage-2 schedule (frozen `train.sh`: start_iter=3000, ramp_iters=1400, early trigger <=200 falls)
        stage2_start_frac: float = 0.5,
        stage2_start_s: float | None = None,
        total_wall_s: float | None = None,
        stage2_ramp_s: float | None = None,
        stage2_ramp_frac: float | None = None,
        stage2_start_iter: int = 3000,
        stage2_ramp_iters: int = 1400,
        exam_every_s: float = 300.0,
        exam_every_s_stage2: float | None = None,
        # Stage-2 pure real-fall priority + anti-starvation wide fallback
        real_falls_only: bool = False,
        stage2_real_falls_only: bool = True,
        stage2_real_falls_thresh: int = 200,
        real_fall_top_k: int = 0,
        real_fall_fallback_top_k: int = 2048,
        real_fall_mirror_twins: bool = True,
        # Stage-2 Frontier Practice + quantile clamp
        frontier_share: float = 0.25,
        frontier_share_end: float | None = 0.45,
        frontier_win_frames: int = 50,
        hard_floor_q: float = 0.001,
        # Optional OracleStatePool attachment
        enable_oracle_pool: bool = False,
        oracle_pool: OracleStatePool | None = None,
        oracle_pool_capacity: int = 65536,
        oracle_obs_hist: int = HIST,
        oracle_proprio_dim: int = PROPRIO_DIM,
        oracle_lead_min: int = 5,
        oracle_lead_max: int = 25,
        oracle_trail_len: int = 32,
        oracle_online_envs: int | None = None,
        # Offline Tier-1 priors (frozen `train.sh`: moments 0.30->0.20, postures 0.15->0.10, scale 1.0, BEFORE hard!)
        tier1_tables: dict[str, Any] | str | Path | None = None,
        tier1_moments_share: float = 0.30,
        tier1_moments_late_share: float | None = 0.20,
        tier1_postures_share: float = 0.15,
        tier1_postures_late_share: float | None = 0.10,
        tier1_lead_min: int = 75,
        tier1_lead_max: int = 145,
        tier1_after_hard: bool = False,
        tier1_stage2_scale: float = 1.0,
        require_tier1: bool = False,
        # K-means clustering cache override (auto-loads from `bones_lib.curr_cache` by default)
        curriculum_cache: dict[str, Any] | str | Path | None = None,
        clusters: int = 1024,
        kmeans_iters: int = 12,
        verbose: bool = False,
    ) -> None:
        self.lib = bones_lib
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.n_bins = int(bones_lib.n_bins)
        self.n_clips = int(bones_lib.n_clips)
        self._rng = np.random.default_rng(int(seed))

        # Share schedule
        self.review_share_init = float(min(max(review_share, 0.0), 1.0))
        self.reverse_share_init = float(min(max(reverse_share, 0.0), max(0.0, 1.0 - self.review_share_init)))
        self.review_share_end = (
            self.review_share_init if review_share_end is None else float(min(max(review_share_end, 0.0), 1.0))
        )
        self.reverse_share_end = (
            self.reverse_share_init
            if reverse_share_end is None
            else float(min(max(reverse_share_end, 0.0), max(0.0, 1.0 - self.review_share_end)))
        )
        self.frontier_share_init = float(min(max(frontier_share, 0.0), 1.0))
        self.frontier_share_end = (
            self.frontier_share_init if frontier_share_end is None else float(min(max(frontier_share_end, 0.0), 1.0))
        )
        self.frontier_win_frames = max(int(frontier_win_frames), 1)
        if not (0.0 <= float(hard_floor_q) < 0.5):
            raise ValueError(f"hard_floor_q must be in [0.0, 0.5), got {hard_floor_q}")
        self.hard_floor_q = float(hard_floor_q)

        self.stage2_start_frac = float(min(max(stage2_start_frac, 0.0), 1.0))
        self.stage2_start_s = None if stage2_start_s is None else float(stage2_start_s)
        self.total_wall_s = None if total_wall_s is None else float(total_wall_s)
        self.stage2_ramp_s = None if stage2_ramp_s is None else float(max(stage2_ramp_s, 0.0))
        self.stage2_ramp_frac = None if stage2_ramp_frac is None else float(max(stage2_ramp_frac, 0.0))
        self.stage2_start_iter = int(stage2_start_iter)
        self.stage2_ramp_iters = int(stage2_ramp_iters)
        self.exam_every_s_stage1 = float(exam_every_s)
        self.exam_every_s_stage2 = (
            self.exam_every_s_stage1 if exam_every_s_stage2 is None else float(exam_every_s_stage2)
        )
        self.in_stage2: bool = False
        self.stage2_alpha: float = 0.0

        self._review_share = self.review_share_init
        self._reverse_share = self.reverse_share_init
        self._frontier_share = self.frontier_share_init

        self.real_falls_only = bool(real_falls_only)
        self.stage2_real_falls_only = bool(stage2_real_falls_only)
        self.stage2_real_falls_thresh = int(stage2_real_falls_thresh)
        self.real_fall_top_k = int(max(real_fall_top_k, 0))
        self.real_fall_fallback_top_k = int(max(real_fall_fallback_top_k, 0))
        self.real_fall_mirror_twins = bool(real_fall_mirror_twins)
        self.exam_count: int = 0
        self.last_exam_real_falls: int = -1

        self.start_iters = int(start_iters)
        self.rv_capacity = int(review_capacity)
        self.rv_levels = int(review_levels)
        self.review_recent = int(review_recent)
        self.reverse_max_lead = int(reverse_max_lead)
        self.reverse_top_k = int(reverse_top_k)
        self.window_bins = int(window_bins)
        self.decay_per_step = float(decay_per_step)
        self.deficit_weight = float(deficit_weight)
        self.near_miss_weight = float(near_miss_weight)
        self.severity_power = float(severity_power)
        self.unverified_steps = float(unverified_steps)
        self.use_carried_states = bool(use_carried_states)

        # Bin geometry NumPy views from BonesMotionLibMLX
        self.bin_start = np.asarray(bones_lib.bin_start_i32_np, dtype=np.int32)
        self.bin_valid_len = np.asarray(bones_lib.bin_valid_len_i32_np, dtype=np.int32)
        self.bin_clip = np.asarray(bones_lib.bin_clip_i32_np, dtype=np.int32)
        self.nonempty = self.bin_valid_len > 0

        # 1. Load 1024-cluster k-means base coverage & mirror-twin bin map
        t0 = time.perf_counter()
        cc_dict: dict[str, Any] | None = None
        if isinstance(curriculum_cache, dict):
            cc_dict = curriculum_cache
        elif curriculum_cache is not None:
            cc_dict = load_curriculum_cache_npz(
                curriculum_cache,
                expected_n_clips=self.n_clips,
                expected_n_bins=self.n_bins,
                expected_n_frames=int(bones_lib.n_frames),
                names=bones_lib.names,
                expected_names_sha256=getattr(bones_lib, "names_sha256", None),
                as_mlx=False,
            )
        elif getattr(bones_lib, "curr_cache", None) is not None:
            cc_dict = bones_lib.curr_cache

        if cc_dict is not None:
            def _pick_cc(key: str) -> Any:
                return cc_dict[f"{key}_np"] if f"{key}_np" in cc_dict else cc_dict[key]

            self.cluster_offset = np.asarray(_pick_cc("cluster_offset"), dtype=np.int64)
            self.cluster_size = np.asarray(_pick_cc("cluster_size"), dtype=np.int64)
            self.cluster_order = np.asarray(_pick_cc("cluster_order"), dtype=np.int32)
            self.mirror_bin = np.asarray(_pick_cc("mirror_bin"), dtype=np.int32)
            self.mirror_has = np.asarray(_pick_cc("mirror_has"), dtype=np.float32)
            self.n_mirror_pairs = int(cc_dict.get("n_mirror_pairs", int(np.sum(self.mirror_has > 0.0) // 2)))
            self.n_clusters = int(self.cluster_size.shape[0])
            if verbose:
                print(
                    f"[BonesFailureCurriculum] loaded cached {self.n_clusters} clusters & "
                    f"{self.n_mirror_pairs} mirror pairs across {self.n_bins:,} bins in "
                    f"{time.perf_counter() - t0:.3f}s",
                    flush=True,
                )
        else:
            self.cluster_offset, self.cluster_size, self.cluster_order = compute_bones_reference_clusters_mlx(
                bones_lib, clusters=int(clusters), iters=int(kmeans_iters), seed=int(seed)
            )
            self.n_clusters = int(self.cluster_size.shape[0])
            self.mirror_bin, self.mirror_has, self.n_mirror_pairs = build_mirror_bin_map(
                bones_lib.names,
                bones_lib.clip_bin_offset_i32_np,
                bones_lib.bins_per_clip_i32_np,
                bones_lib.bin_clip_i32_np,
                self.n_bins,
            )
            if verbose:
                print(
                    f"[BonesFailureCurriculum] built {self.n_clusters} reference clusters & "
                    f"{self.n_mirror_pairs} mirror pairs across {self.n_bins:,} bins in "
                    f"{time.perf_counter() - t0:.2f}s",
                    flush=True,
                )

        # 2. Per-bin decayed evidence arrays
        nb = self.n_bins
        self.failures = np.zeros((nb,), dtype=np.float32)
        self.visits = np.zeros((nb,), dtype=np.float32)
        self.deficits = np.zeros((nb,), dtype=np.float32)
        self.near = np.zeros((nb,), dtype=np.float32)
        self.sim_failures = np.zeros((nb,), dtype=np.float32)
        self.fs_visits = np.zeros((nb,), dtype=np.float32)
        self.fs_failures = np.zeros((nb,), dtype=np.float32)
        self.flag_visits = np.full((nb,), np.inf, dtype=np.float32)
        self.last_hazard = np.zeros((nb,), dtype=np.float32)

        # Exam flags & review graduation levels
        self.ucb_flag = np.zeros((nb,), dtype=bool)
        self.exam_real_fall_flag = np.zeros((nb,), dtype=bool)
        self.exam_real_fall_severity = np.zeros((nb,), dtype=np.float32)
        self.exam_worst_margin_flag = np.zeros((nb,), dtype=bool)
        self.exam_worst_margin_severity = np.zeros((nb,), dtype=np.float32)
        self.recent_flags: list[np.ndarray] = []
        self.rv_member = np.zeros((nb,), dtype=bool)
        self.rv_level = np.zeros((nb,), dtype=np.float32)
        self.rv_falls = np.zeros((nb,), dtype=np.float32)
        self.rv_safe = np.zeros((nb,), dtype=np.float32)

        # Reverse bisection [lo, hi] per bin
        self.lo = np.full((nb,), -1, dtype=np.int32)
        self.hi = np.full((nb,), self.reverse_max_lead + 1, dtype=np.int32)

        # Compact review CDF & reverse set caches
        self.review_cdf_compact = np.zeros((self.rv_capacity,), dtype=np.float64)
        self.review_bins_compact = np.zeros((self.rv_capacity,), dtype=np.int32)
        self.review_len: int = 0
        self.review_active: bool = False
        self.reverse_set = np.zeros((self.reverse_top_k,), dtype=np.int32)
        self.reverse_len: int = 0

        # Stage-2 Frontier Practice caches + per-bin return EMA (for hard_floor_q softmax)
        self.clip_fail_frame = np.full((self.n_clips,), -1, dtype=np.int32)
        self.frontier_lo_frame = bones_lib.starts_i32_np.copy()
        self.frontier_masses = np.zeros((nb,), dtype=np.float32)
        self.frontier_cdf = np.zeros((nb,), dtype=np.float64)
        self.frontier_active: bool = False
        self.n_frontier_clips: int = 0
        self.bin_return_stat = np.ones((nb,), dtype=np.float32)

        self._exam_real_fall_idx = np.empty((0,), dtype=np.int64)
        self._exam_worst_margin_idx = np.empty((0,), dtype=np.int64)
        self._exam_active_rf_idx = np.empty((0,), dtype=np.int64)
        self._exam_active_rf_flag = np.zeros((nb,), dtype=bool)
        self._exam_active_rf_sev = np.zeros((nb,), dtype=np.float32)
        self._exam_idx_cached: bool = False
        # Reusable O(1) sparse bin -> local-index map for vectorized observe_rollout bincount
        self._bin_to_local = np.empty((nb,), dtype=np.intp)
        self._rv_dirty_full_scan: bool = False
        self._rv_pending_up = np.empty((0,), dtype=np.int32)

        # Per-env live state tracking
        W = self.num_envs
        self.env_from_start = np.ones((W,), dtype=bool)
        self.env_rv_target = np.full((W,), -1, dtype=np.int32)
        self.env_rev_target = np.full((W,), -1, dtype=np.int32)
        self.env_rev_lead = np.zeros((W,), dtype=np.int32)
        self.last_rst_is_hard = np.zeros((W,), dtype=bool)
        self.last_rst_source = np.zeros((W,), dtype=np.int8)  # 0=base, 1=t1_mom, 2=t1_post, 3=frontier, 4=review, 5=reverse

        # Hashed real-physics carried-state bank + optional OracleStatePool
        self.carry_bank: RealPhysicsCarryBank | None = (
            RealPhysicsCarryBank(
                slots=carry_slots,
                obs_hist_len=carry_obs_hist_len,
                proprio_dim=oracle_proprio_dim,
                store_obs_hist=carry_store_obs_hist,
            )
            if self.use_carried_states
            else None
        )
        self.oracle_online_envs = (
            self.num_envs if oracle_online_envs is None else int(min(max(oracle_online_envs, 0), self.num_envs))
        )
        self.oracle_pool: OracleStatePool | None = None
        self.pre_fail_trail: PreFailureTrail | None = None
        if oracle_pool is not None:
            self.attach_oracle_pool(
                oracle_pool,
                online_envs=self.oracle_online_envs,
                lead_min=oracle_lead_min,
                lead_max=oracle_lead_max,
                trail_len=oracle_trail_len,
            )
        elif enable_oracle_pool:
            pool = OracleStatePool(
                capacity=oracle_pool_capacity,
                obs_hist=oracle_obs_hist,
                proprio_dim=oracle_proprio_dim,
                seed=seed,
            )
            self.attach_oracle_pool(
                pool,
                online_envs=self.oracle_online_envs,
                lead_min=oracle_lead_min,
                lead_max=oracle_lead_max,
                trail_len=oracle_trail_len,
            )

        self.iter_count: int = 0

        # 3. Offline Tier-1 risky moments + rare postures CSR tables
        self.tier1_moments_share_init = float(min(max(tier1_moments_share, 0.0), 1.0))
        self.tier1_moments_share_end = (
            self.tier1_moments_share_init
            if (tier1_moments_late_share is None or float(tier1_moments_late_share) < 0.0)
            else float(min(max(tier1_moments_late_share, 0.0), 1.0))
        )
        self.tier1_postures_share_init = float(min(max(tier1_postures_share, 0.0), 1.0))
        self.tier1_postures_share_end = (
            self.tier1_postures_share_init
            if (tier1_postures_late_share is None or float(tier1_postures_late_share) < 0.0)
            else float(min(max(tier1_postures_late_share, 0.0), 1.0))
        )
        self._tier1_mom_share = self.tier1_moments_share_init
        self._tier1_post_share = self.tier1_postures_share_init
        self.tier1_lead_min = max(int(tier1_lead_min), 0)
        self.tier1_lead_max = max(int(tier1_lead_max), self.tier1_lead_min)
        self.tier1_after_hard = bool(tier1_after_hard)
        self.tier1_stage2_scale = float(min(max(tier1_stage2_scale, 0.0), 1.0))

        self.has_tier1: bool = False
        self.t1_mom_nkinds: int = 0
        self.t1_n_postures: int = 0
        self.t1_mom_off = np.zeros((8,), dtype=np.int32)
        self.t1_mom_clip = np.zeros((0,), dtype=np.int32)
        self.t1_mom_first = np.zeros((0,), dtype=np.int32)
        self.t1_mom_last = np.zeros((0,), dtype=np.int32)
        self.t1_mom_kinds = np.zeros((0,), dtype=np.int32)
        self.t1_post_off = np.zeros((1,), dtype=np.int32)
        self.t1_post_clip = np.zeros((0,), dtype=np.int32)
        self.t1_post_first = np.zeros((0,), dtype=np.int32)
        self.t1_post_last = np.zeros((0,), dtype=np.int32)

        need_tier1 = (
            self.tier1_moments_share_init > 0.0
            or self.tier1_moments_share_end > 0.0
            or self.tier1_postures_share_init > 0.0
            or self.tier1_postures_share_end > 0.0
        )

        t1_dict: dict[str, Any] | None = None
        if isinstance(tier1_tables, dict):
            t1_dict = tier1_tables
        elif tier1_tables is not None:
            t1_dict = load_tier1_tables_npz(
                tier1_tables,
                expected_n_clips=self.n_clips,
                names=bones_lib.names,
                expected_names_sha256=getattr(bones_lib, "names_sha256", None),
                as_mlx=False,
            )
        elif getattr(bones_lib, "tier1_tables", None) is not None:
            t1_dict = bones_lib.tier1_tables

        if need_tier1 and t1_dict is None:
            if require_tier1:
                raise ValueError(
                    "Tier-1 moments/postures shares are > 0 and require_tier1=True, "
                    "but no tier1_tables were provided or found on bones_lib."
                )
        elif t1_dict is not None and need_tier1:
            if "n_clips" in t1_dict and int(t1_dict["n_clips"]) != self.n_clips:
                raise ValueError(f"tier1_tables n_clips={t1_dict['n_clips']} != bones_lib.n_clips={self.n_clips}")
            if "names_sha256" in t1_dict and getattr(bones_lib, "names", None) is not None:
                verify_names_sha256(
                    t1_dict["names_sha256"],
                    bones_lib.names,
                    label="tier1_tables",
                    expected_sha=getattr(bones_lib, "names_sha256", None),
                )

            def _get_t1(k: str) -> np.ndarray:
                v = t1_dict.get(f"{k}_np", t1_dict.get(k))
                if v is None:
                    return np.zeros((0,), dtype=np.int32)
                return np.asarray(v, dtype=np.int32)

            self.t1_mom_off = _get_t1("mom_off")
            self.t1_mom_clip = _get_t1("mom_clip")
            self.t1_mom_first = _get_t1("mom_first")
            self.t1_mom_last = _get_t1("mom_last")
            self.t1_mom_kinds = _get_t1("mom_active_kinds")
            self.t1_mom_nkinds = int(self.t1_mom_kinds.size) if self.t1_mom_clip.size > 0 else 0

            self.t1_post_off = _get_t1("post_off")
            self.t1_post_clip = _get_t1("post_clip")
            self.t1_post_first = _get_t1("post_first")
            self.t1_post_last = _get_t1("post_last")
            self.t1_n_postures = (
                max(int(self.t1_post_off.size) - 1, 0) if self.t1_post_clip.size > 0 else 0
            )
            self.has_tier1 = (self.t1_mom_nkinds > 0) or (self.t1_n_postures > 0)
            if verbose:
                print(
                    f"[BonesFailureCurriculum] Tier-1 tables loaded: moments={self.t1_mom_clip.size:,} "
                    f"({self.t1_mom_nkinds} kinds, {self.tier1_moments_share_init:.2f}->{self.tier1_moments_share_end:.2f}), "
                    f"postures={self.t1_n_postures} classes / {self.t1_post_clip.size:,} visits "
                    f"({self.tier1_postures_share_init:.2f}->{self.tier1_postures_share_end:.2f})",
                    flush=True,
                )

    @property
    def review_share(self) -> float:
        return self._review_share

    @review_share.setter
    def review_share(self, val: float) -> None:
        self._review_share = float(min(max(val, 0.0), 1.0))

    @property
    def reverse_share(self) -> float:
        return self._reverse_share

    @reverse_share.setter
    def reverse_share(self, val: float) -> None:
        self._reverse_share = float(min(max(val, 0.0), max(0.0, 1.0 - self._review_share)))

    @property
    def frontier_share(self) -> float:
        return self._frontier_share

    @frontier_share.setter
    def frontier_share(self, val: float) -> None:
        self._frontier_share = float(min(max(val, 0.0), 1.0))

    @property
    def tier1_moments_share(self) -> float:
        return self._tier1_mom_share

    @property
    def tier1_postures_share(self) -> float:
        return self._tier1_post_share

    @property
    def is_real_falls_only_active(self) -> bool:
        return bool(self.real_falls_only or (self.in_stage2 and self.stage2_real_falls_only))

    def attach_oracle_pool(
        self,
        pool: OracleStatePool,
        *,
        online_envs: int | None = None,
        lead_min: int = 5,
        lead_max: int = 25,
        trail_len: int = 32,
        samples_per_fail: int = 1,
    ) -> OracleStatePool:
        self.oracle_pool = pool
        if online_envs is not None:
            self.oracle_online_envs = int(min(max(online_envs, 0), self.num_envs))
        if self.oracle_online_envs > 0:
            self.pre_fail_trail = PreFailureTrail(
                self.oracle_online_envs,
                trail_len=trail_len,
                lead_min=lead_min,
                lead_max=lead_max,
                obs_hist=pool.hist_len,
                proprio_dim=pool.proprio_dim,
                samples_per_fail=samples_per_fail,
                vel_dtype=pool.vel_dtype,
            )
        else:
            self.pre_fail_trail = None
        return pool

    def get_oracle_pool(self) -> OracleStatePool | None:
        return self.oracle_pool

    def trigger_stage2_now(self, current_iter: int) -> bool:
        """Online early convergence trigger: start Stage 2 immediately at ``current_iter``."""
        it_i = int(current_iter)
        if self.stage2_start_iter >= 0 and self.stage2_start_iter <= it_i:
            return False
        self.stage2_start_iter = it_i
        if self.stage2_ramp_iters <= 0:
            self.stage2_ramp_iters = 1400
        return True

    def maybe_trigger_stage2_from_exam(
        self,
        exam_stats: dict[str, Any],
        current_iter: int,
        *,
        n_swept_clips: int | None = None,
        exam_round: int = 0,
    ) -> bool:
        """Trigger Stage 2 early when exam real falls <= ``stage2_real_falls_thresh`` (200)."""
        if self.stage2_real_falls_thresh < 0 or self.in_stage2:
            return False
        est_falls = int(exam_stats.get("n_real_falls", 999999))
        if exam_round == 0 and n_swept_clips is not None and 0 < int(n_swept_clips) < self.n_clips:
            est_falls = int(round(est_falls * (float(self.n_clips) / float(n_swept_clips))))
        if est_falls <= self.stage2_real_falls_thresh:
            triggered = self.trigger_stage2_now(current_iter)
            if triggered:
                self.update_schedule(current_iter=current_iter)
            return triggered
        return False

    def _eval_stage2(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> tuple[bool, float]:
        if current_iter is not None and self.stage2_start_iter >= 0:
            if int(current_iter) < self.stage2_start_iter:
                return False, 0.0
            ramp_i = (
                self.stage2_ramp_iters
                if self.stage2_ramp_iters > 0
                else max(int((total_iters or 1) * (self.stage2_ramp_frac or 0.1)), 1)
            )
            alpha = (
                1.0
                if ramp_i <= 0
                else min(max(float(int(current_iter) - self.stage2_start_iter) / float(ramp_i), 0.0), 1.0)
            )
            return True, alpha

        if wall_s is not None and self.stage2_start_s is not None:
            if float(wall_s) < self.stage2_start_s:
                return False, 0.0
            if self.stage2_ramp_s is not None:
                ramp = self.stage2_ramp_s
            elif self.total_wall_s is not None:
                ramp = max(self.total_wall_s - self.stage2_start_s, 0.0)
            else:
                ramp = max(self.stage2_start_s, 0.0)
            alpha = 1.0 if ramp <= 0.0 else min(max((float(wall_s) - self.stage2_start_s) / ramp, 0.0), 1.0)
            return True, alpha

        p: float | None = None
        if progress is not None:
            p = float(progress)
        elif wall_s is not None and self.total_wall_s is not None and self.total_wall_s > 0.0:
            p = float(wall_s) / self.total_wall_s
        elif current_iter is not None and total_iters is not None and total_iters > 0:
            p = float(current_iter) / float(total_iters)

        if p is None:
            return self.in_stage2, self.stage2_alpha

        if p < self.stage2_start_frac:
            return False, 0.0
        ramp_f = self.stage2_ramp_frac if self.stage2_ramp_frac is not None else max(1.0 - self.stage2_start_frac, 0.0)
        alpha = 1.0 if ramp_f <= 0.0 else min(max((p - self.stage2_start_frac) / ramp_f, 0.0), 1.0)
        return True, alpha

    def current_exam_every_s(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> float:
        in_s2, _ = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        return self.exam_every_s_stage2 if in_s2 else self.exam_every_s_stage1

    def update_schedule(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> dict[str, float | bool]:
        """Update Stage-1 -> Stage-2 shares linearly across the ramp window."""
        in_s2, alpha = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        self.in_stage2 = bool(in_s2)
        self.stage2_alpha = float(alpha)

        cur_rv = self.review_share_init + alpha * (self.review_share_end - self.review_share_init)
        cur_rev = self.reverse_share_init + alpha * (self.reverse_share_end - self.reverse_share_init)
        cur_fr = self.frontier_share_init + alpha * (self.frontier_share_end - self.frontier_share_init)
        cur_rv = float(min(max(cur_rv, 0.0), 1.0))
        cur_rev = float(min(max(cur_rev, 0.0), max(0.0, 1.0 - cur_rv)))
        cur_fr = float(min(max(cur_fr, 0.0), 1.0))

        self._review_share = cur_rv
        self._reverse_share = cur_rev
        self._frontier_share = cur_fr

        t1_s2_mult = 1.0 + alpha * (self.tier1_stage2_scale - 1.0)
        cur_t1_m = float(
            min(
                max(
                    (self.tier1_moments_share_init + alpha * (self.tier1_moments_share_end - self.tier1_moments_share_init))
                    * t1_s2_mult,
                    0.0,
                ),
                1.0,
            )
        )
        cur_t1_p = float(
            min(
                max(
                    (
                        self.tier1_postures_share_init
                        + alpha * (self.tier1_postures_share_end - self.tier1_postures_share_init)
                    )
                    * t1_s2_mult,
                    0.0,
                ),
                max(0.0, 1.0 - cur_t1_m),
            )
        )
        self._tier1_mom_share = cur_t1_m
        self._tier1_post_share = cur_t1_p

        return {
            "in_stage2": self.in_stage2,
            "stage2_alpha": self.stage2_alpha,
            "review_share": self._review_share,
            "reverse_share": self._reverse_share,
            "frontier_share": self._frontier_share,
            "tier1_moments_share": self._tier1_mom_share,
            "tier1_postures_share": self._tier1_post_share,
            "exam_every_s": self.exam_every_s_stage2 if self.in_stage2 else self.exam_every_s_stage1,
            "real_falls_only_active": self.is_real_falls_only_active,
        }

    def compute_return_softmax_weights(
        self,
        stat: np.ndarray | mx.array | None = None,
        *,
        temperature: float = 25.0,
        hard_floor_q: float | None = None,
    ) -> np.ndarray:
        """Return-weighted softmax per bin with optional ``hard_floor_q`` quantile floor clamp."""
        s = self.bin_return_stat.copy() if stat is None else _to_np(stat, np.float32).copy()
        q = self.hard_floor_q if hard_floor_q is None else float(hard_floor_q)
        ne = self.nonempty
        if q > 0.0 and np.any(ne):
            floor_v = float(np.quantile(s[ne], q))
            s = np.maximum(s, floor_v)
        logits = np.where(ne, -float(temperature) * s, -1.0e9)
        m_max = float(np.max(logits[ne])) if np.any(ne) else 0.0
        exp_w = np.where(ne, np.exp(logits - m_max), 0.0)
        tot = float(np.sum(exp_w))
        return (exp_w / max(tot, 1e-30)).astype(np.float32)

    def rebuild_frontier_cdf(self) -> int:
        """Build Stage-2 Frontier Practice CDF: equal mass per failing clip across
        ``[max(clip_start, fail_frame - frontier_win_frames), clip_end)``."""
        ff = self.clip_fail_frame
        is_fail_c = ff >= 0
        n_fail = int(np.sum(is_fail_c))
        self.n_frontier_clips = n_fail
        if n_fail == 0:
            self.frontier_masses.fill(0.0)
            self.frontier_cdf.fill(0.0)
            self.frontier_lo_frame[:] = self.lib.starts_i32_np
            self.frontier_active = False
            return 0

        c_start = self.lib.starts_i32_np
        c_end = self.lib.clip_end_i32_np
        lo_c = np.maximum(c_start, ff - self.frontier_win_frames)
        lo_c = np.minimum(lo_c, np.maximum(c_end - 1, c_start))
        hi_c = np.maximum(c_end, lo_c + 1)
        span_c = np.maximum((hi_c - lo_c).astype(np.float64), 1.0)
        self.frontier_lo_frame[:] = np.where(is_fail_c, lo_c, c_start)

        b_clip = self.bin_clip
        b_fail = is_fail_c[b_clip] & self.nonempty
        b_lo = self.bin_start
        b_hi = self.bin_start + self.bin_valid_len
        ov_lo = np.maximum(b_lo, lo_c[b_clip])
        ov_hi = np.minimum(b_hi, hi_c[b_clip])
        overlap = np.maximum(ov_hi - ov_lo, 0).astype(np.float64)
        mass_b = np.where(b_fail, overlap / span_c[b_clip], 0.0)

        tot = float(np.sum(mass_b))
        if tot <= 0.0:
            self.frontier_masses.fill(0.0)
            self.frontier_cdf.fill(0.0)
            self.frontier_active = False
            self.n_frontier_clips = 0
            return 0

        norm_m = mass_b / tot
        self.frontier_masses[:] = norm_m.astype(np.float32)
        np.cumsum(norm_m, out=self.frontier_cdf)
        self.frontier_cdf /= max(float(self.frontier_cdf[-1]), 1e-30)
        self.frontier_cdf[-1] = 1.0
        self.frontier_active = True
        return n_fail

    def set_frontier_fail_frames(self, fail_frame: np.ndarray | mx.array) -> dict[str, int]:
        self.clip_fail_frame[:] = _to_np(fail_frame, np.int32)
        n_fail = self.rebuild_frontier_cdf()
        return {
            "n_frontier_clips": int(n_fail),
            "n_frontier_bins": int(np.sum(self.frontier_masses > 0.0)),
        }

    def _pool(self, x: np.ndarray) -> np.ndarray:
        return x + self.mirror_has * x[self.mirror_bin]

    def _with_twins(self, mask: np.ndarray) -> np.ndarray:
        return mask | (mask[self.mirror_bin] & (self.mirror_has > 0.0))

    def sample_reset_pool(
        self,
        out_frames: np.ndarray | None = None,
        out_bins: np.ndarray | None = None,
        out_max_ep: np.ndarray | None = None,
        out_at_start: np.ndarray | None = None,
        out_rv_target: np.ndarray | None = None,
        out_rev_target: np.ndarray | None = None,
        out_rev_lead: np.ndarray | None = None,
        *,
        num_envs: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        """Vectorized reset pool sampler (Tier-1 priors -> Frontier -> Review -> Reverse -> 1024-cluster Base).

        By default (``tier1_after_hard=False``), offline Tier-1 priors are applied BEFORE hard
        fallback modes (Frontier / Review / Reverse), matching the frozen paper recipe.

        If ``out_*`` NumPy buffers are provided, fills them in-place; always returns a dict of all outputs.
        """
        W = int(out_frames.shape[0]) if out_frames is not None else int(num_envs if num_envs is not None else self.num_envs)
        gen = rng if rng is not None else self._rng

        frames = out_frames if out_frames is not None else np.empty((W,), dtype=np.int32)
        bins = out_bins if out_bins is not None else np.empty((W,), dtype=np.int32)
        max_ep = out_max_ep if out_max_ep is not None else np.empty((W,), dtype=np.int32)
        at_start = out_at_start if out_at_start is not None else np.empty((W,), dtype=bool)
        rv_tgt = out_rv_target if out_rv_target is not None else np.empty((W,), dtype=np.int32)
        rev_tgt = out_rev_target if out_rev_target is not None else np.empty((W,), dtype=np.int32)
        rev_lead = out_rev_lead if out_rev_lead is not None else np.empty((W,), dtype=np.int32)

        max_ep.fill(self.max_episode_steps)
        rv_tgt.fill(-1)
        rev_tgt.fill(-1)
        rev_lead.fill(0)

        r_fr = gen.random(W)
        r_mode = gen.random(W)
        fr_on = self.frontier_active
        rv_on = self.review_active and self.review_len > 0
        has_rev = self.reverse_len > 0
        fr_s = self._frontier_share
        rv_s = self._review_share
        rv_plus_rev = min(rv_s + self._reverse_share, 1.0)

        sel_mom = np.zeros((W,), dtype=bool)
        sel_post = np.zeros((W,), dtype=bool)
        if self.tier1_after_hard:
            sel_fr = (r_fr < fr_s) if fr_on else np.zeros((W,), dtype=bool)
            sel_rv = (~sel_fr) & (r_mode < rv_s) if rv_on else np.zeros((W,), dtype=bool)
            sel_rev = (
                (~sel_fr) & (r_mode >= rv_s) & (r_mode < rv_plus_rev)
                if (rv_on and has_rev)
                else np.zeros((W,), dtype=bool)
            )
            is_hard = sel_fr | sel_rv | sel_rev
            if self.has_tier1:
                r_t1 = gen.random(W)
                m_s = self._tier1_mom_share
                p_s = self._tier1_post_share
                if self.t1_mom_nkinds > 0 and m_s > 0.0:
                    sel_mom = (~is_hard) & (r_t1 < m_s)
                if self.t1_n_postures > 0 and p_s > 0.0:
                    sel_post = (~is_hard) & (~sel_mom) & (r_t1 < (m_s + p_s))
        else:
            # Canonical frozen recipe: Tier-1 priors applied BEFORE hard fallback!
            if self.has_tier1:
                r_t1 = gen.random(W)
                m_s = self._tier1_mom_share
                p_s = self._tier1_post_share
                if self.t1_mom_nkinds > 0 and m_s > 0.0:
                    sel_mom = r_t1 < m_s
                if self.t1_n_postures > 0 and p_s > 0.0:
                    sel_post = (~sel_mom) & (r_t1 < (m_s + p_s))
            sel_t1 = sel_mom | sel_post
            sel_fr = ((~sel_t1) & (r_fr < fr_s)) if fr_on else np.zeros((W,), dtype=bool)
            sel_rv = ((~sel_t1) & (~sel_fr) & (r_mode < rv_s)) if rv_on else np.zeros((W,), dtype=bool)
            sel_rev = (
                ((~sel_t1) & (~sel_fr) & (r_mode >= rv_s) & (r_mode < rv_plus_rev))
                if (rv_on and has_rev)
                else np.zeros((W,), dtype=bool)
            )
            is_hard = sel_fr | sel_rv | sel_rev

        sel_base = ~(sel_mom | sel_post | is_hard)

        starts_tbl = self.lib.starts_i32_np
        cend_tbl = self.lib.clip_end_i32_np
        cboff_tbl = self.lib.clip_bin_offset_i32_np
        cid_tbl = self.lib.clip_id_i32_np

        # Source 1: Tier-1 Risky Moments
        idx_m = np.flatnonzero(sel_mom)
        if idx_m.size > 0:
            nm = idx_m.size
            ks = gen.integers(0, self.t1_mom_nkinds, size=nm)
            kind = self.t1_mom_kinds[ks]
            k_lo = self.t1_mom_off[kind]
            k_hi = self.t1_mom_off[kind + 1]
            k_cnt = np.maximum(k_hi - k_lo, 1)
            m_idx = k_lo + (gen.integers(0, 1 << 31, size=nm) % k_cnt)
            mc = self.t1_mom_clip[m_idx]
            m_first = self.t1_mom_first[m_idx].copy()
            m_last = self.t1_mom_last[m_idx]
            # XMimic v6 ON_FLOOR (0-indexed kind 3): 50% late-end bias
            on_floor_late = (kind == 3) & (gen.integers(0, 2, size=nm) == 1)
            m_first = np.where(on_floor_late, np.maximum(m_first, m_last - 49), m_first)
            m_span = np.maximum(m_last - m_first + 1, 1)
            m_step = m_first + (gen.integers(0, 1 << 31, size=nm) % m_span)
            lead_span = max(self.tier1_lead_max - self.tier1_lead_min + 1, 1)
            lead = self.tier1_lead_min + gen.integers(0, lead_span, size=nm)
            local_f = np.maximum(m_step - lead, 0)
            cs = starts_tbl[mc]
            ce = cend_tbl[mc]
            f_m = np.minimum(cs + local_f, np.maximum(ce - 1, cs)).astype(np.int32)
            frames[idx_m] = f_m
            bins[idx_m] = (cboff_tbl[mc] + (f_m - cs) // BIN_SIZE).astype(np.int32)

        # Source 2: Tier-1 Rare Postures
        idx_p = np.flatnonzero(sel_post)
        if idx_p.size > 0:
            np_ = idx_p.size
            p_id = gen.integers(0, self.t1_n_postures, size=np_)
            p_lo = self.t1_post_off[p_id]
            p_hi = self.t1_post_off[p_id + 1]
            p_cnt = np.maximum(p_hi - p_lo, 1)
            p_idx = p_lo + (gen.integers(0, 1 << 31, size=np_) % p_cnt)
            pc = self.t1_post_clip[p_idx]
            p_first = self.t1_post_first[p_idx]
            p_last = self.t1_post_last[p_idx]
            p_span = np.maximum(p_last - p_first + 1, 1)
            p_step = p_first + (gen.integers(0, 1 << 31, size=np_) % p_span)
            lead = gen.integers(0, max(self.tier1_lead_max + 1, 1), size=np_)
            local_f = np.maximum(p_step - lead, 0)
            cs = starts_tbl[pc]
            ce = cend_tbl[pc]
            f_p = np.minimum(cs + local_f, np.maximum(ce - 1, cs)).astype(np.int32)
            frames[idx_p] = f_p
            bins[idx_p] = (cboff_tbl[pc] + (f_p - cs) // BIN_SIZE).astype(np.int32)

        # Source 3: Stage-2 Frontier Practice
        idx_fr = np.flatnonzero(sel_fr)
        if idx_fr.size > 0:
            nfr = idx_fr.size
            u_fr = gen.random(nfr) * (1.0 - 1.0e-12)
            fr_bin = np.clip(np.searchsorted(self.frontier_cdf, u_fr, side="right"), 0, self.n_bins - 1).astype(np.int32)
            fr_clip = self.bin_clip[fr_bin]
            b_lo = self.bin_start[fr_bin]
            vlen = np.maximum(self.bin_valid_len[fr_bin], 1)
            b_hi = b_lo + vlen
            fl_c = self.frontier_lo_frame[fr_clip]
            fr_lo = np.minimum(np.maximum(b_lo, fl_c), np.maximum(b_hi - 1, b_lo))
            fr_span = np.maximum(b_hi - fr_lo, 1)
            foff = (gen.integers(0, 1 << 31, size=nfr) % fr_span).astype(np.int32)
            frames[idx_fr] = fr_lo + foff
            bins[idx_fr] = fr_bin

        # Source 4: Beta-Thompson Review Pool (50% head / 50% mid with 50% predecessor bin)
        idx_rv = np.flatnonzero(sel_rv)
        if idx_rv.size > 0:
            nrv = idx_rv.size
            u_rv = gen.random(nrv) * (1.0 - 1.0e-12)
            cdf_sl = self.review_cdf_compact[: self.review_len]
            pos = np.clip(np.searchsorted(cdf_sl, u_rv, side="right"), 0, self.review_len - 1)
            picked = self.review_bins_compact[pos]
            rv_clip = self.bin_clip[picked]

            rv_head = gen.random(nrv) < 0.5
            # Head draws
            h_loc = np.flatnonzero(rv_head)
            if h_loc.size > 0:
                g_ids = idx_rv[h_loc]
                hc = rv_clip[h_loc]
                frames[g_ids] = starts_tbl[hc]
                bins[g_ids] = cboff_tbl[hc]
            # Mid-clip draws
            m_loc = np.flatnonzero(~rv_head)
            if m_loc.size > 0:
                g_ids = idx_rv[m_loc]
                mpicked = picked[m_loc]
                mc = rv_clip[m_loc]
                prev_b = np.maximum(mpicked - 1, 0)
                same_clip = self.bin_clip[prev_b] == mc
                prev_vl = self.bin_valid_len[prev_b]
                go_back = (gen.random(m_loc.size) < PREDECESSOR_PROB) & same_clip & (prev_vl > 0)
                rv_b_mid = np.where(go_back, prev_b, mpicked)
                rv_vl = np.maximum(self.bin_valid_len[rv_b_mid], 1)
                foff = (gen.integers(0, 1 << 31, size=m_loc.size) % rv_vl).astype(np.int32)
                f_mid = self.bin_start[rv_b_mid] + foff
                tgt_end = np.minimum(
                    self.bin_start[mpicked] + BIN_SIZE * (1 + self.window_bins),
                    cend_tbl[mc],
                )
                mid_ep = np.clip(tgt_end - f_mid, BIN_SIZE, self.max_episode_steps).astype(np.int32)
                frames[g_ids] = f_mid
                bins[g_ids] = rv_b_mid
                max_ep[g_ids] = mid_ep
                rv_tgt[g_ids] = mpicked

        # Source 5: Reverse Bisection
        idx_rev = np.flatnonzero(sel_rev)
        if idx_rev.size > 0:
            nrev = idx_rev.size
            r_idx = gen.integers(0, self.reverse_len, size=nrev)
            t_bins = self.reverse_set[r_idx]
            r_clip = self.bin_clip[t_bins]
            first_bin = cboff_tbl[r_clip]
            top = self.reverse_max_lead + 1
            lo = self.lo[t_bins]
            hi = np.minimum(self.hi[t_bins], top)
            lead = np.where((hi - lo) > 1, (lo + hi) >> 1, hi)
            lead = np.clip(lead, 0, self.reverse_max_lead).astype(np.int32)
            rev_sb = np.maximum(t_bins - lead, first_bin)
            f_rev = self.bin_start[rev_sb]
            tgt_end = np.minimum(
                self.bin_start[t_bins] + BIN_SIZE * (1 + self.window_bins),
                cend_tbl[r_clip],
            )
            rev_ep = np.clip(tgt_end - f_rev, BIN_SIZE, self.max_episode_steps).astype(np.int32)
            frames[idx_rev] = f_rev
            bins[idx_rev] = rev_sb
            max_ep[idx_rev] = rev_ep
            rev_tgt[idx_rev] = t_bins
            rev_lead[idx_rev] = (t_bins - rev_sb).astype(np.int32)

        # Source 6: 1024-Cluster Type-Balanced Base Coverage
        idx_base = np.flatnonzero(sel_base)
        if idx_base.size > 0:
            nb_ = idx_base.size
            c_idx = gen.integers(0, max(self.n_clusters, 1), size=nb_)
            c_sz = np.maximum(self.cluster_size[c_idx], 1)
            c_off = self.cluster_offset[c_idx]
            off = gen.integers(0, 1 << 31, size=nb_) % c_sz
            base_bin = self.cluster_order[c_off + off]
            vlen = np.maximum(self.bin_valid_len[base_bin], 1)
            foff = (gen.integers(0, 1 << 31, size=nb_) % vlen).astype(np.int32)
            frames[idx_base] = self.bin_start[base_bin] + foff
            bins[idx_base] = base_bin

        # Clamp strictly non-terminal (< clip_end) and compute at_start
        f_clip = cid_tbl[frames]
        c_end = cend_tbl[f_clip]
        c_start = starts_tbl[f_clip]
        frames[:] = np.minimum(frames, np.maximum(c_end - 1, c_start)).astype(np.int32)
        at_start[:] = frames == c_start

        if W == self.num_envs:
            self.last_rst_is_hard[:] = is_hard
            src = np.zeros((W,), dtype=np.int8)
            src[sel_mom] = 1
            src[sel_post] = 2
            src[sel_fr] = 3
            src[sel_rv] = 4
            src[sel_rev] = 5
            self.last_rst_source[:] = src

        return {
            "frames": frames,
            "bins": bins,
            "max_ep": max_ep,
            "at_start": at_start,
            "rv_target": rv_tgt,
            "rev_target": rev_tgt,
            "rev_lead": rev_lead,
            "is_hard": is_hard,
            "sel_mom": sel_mom,
            "sel_post": sel_post,
            "sel_frontier": sel_fr,
            "sel_review": sel_rv,
            "sel_reverse": sel_rev,
            "sel_base": sel_base,
        }

    def observe_rollout(
        self,
        frames_pre_h: np.ndarray | mx.array,
        frames_post_h: np.ndarray | mx.array,
        q_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        v_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        pa_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        ref_qpos_h: np.ndarray | mx.array | None,
        rew_pure_h: np.ndarray | mx.array,
        term_h: np.ndarray | mx.array,
        done_h: np.ndarray | mx.array,
        max_ep_per_env: np.ndarray,
        rst_from_start: np.ndarray | mx.array,
        rst_rv_target: np.ndarray | mx.array,
        rst_rev_target: np.ndarray | mx.array,
        rst_rev_lead: np.ndarray | mx.array,
        rst_max_ep: np.ndarray | mx.array,
        *,
        q_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        v_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        pa_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        hist_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        hist_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        hist_post_mx_list: Sequence[mx.array] | mx.array | None = None,
        gather_hist_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        near_v_h: np.ndarray | mx.array | None = None,
        online_envs: int | None = None,
    ) -> None:
        """Update per-bin failure/near-miss/deficit/bisection/carry stats from an H-step rollout.

        To avoid copying full ``[H, W, obs_hist * 93]`` (~91 MB) or ``[H, W, 36/35/29]`` tensors
        from GPU to CPU every iteration, callers may pass GPU-resident ``hist_post_mx_list`` (or
        ``gather_hist_fn(t_idx, e_idx) -> np.ndarray``) and/or precomputed GPU ``near_v_h`` (`[H, W]`),
        so only the tiny subset (~1-2%) of bin-crossing carried states is gathered to CPU.
        """
        f_pre = _to_np(frames_pre_h, np.int32)
        f_post = _to_np(frames_post_h, np.int32)
        rew_all = _to_np(rew_pure_h, np.float32)
        term_all = _to_np(term_h, bool)
        done_all = _to_np(done_h, bool)

        H, W = int(f_post.shape[0]), int(f_post.shape[1])

        def _is_gpu_seq(obj: Any) -> bool:
            if isinstance(obj, mx.array):
                return True
            if isinstance(obj, Sequence) and not isinstance(obj, (np.ndarray, bytes, str)):
                return len(obj) > 0 and isinstance(obj[0], mx.array)
            return False

        near_precomp = _to_np(near_v_h, np.float32) if near_v_h is not None else None
        lazy_q = (near_precomp is not None) and _is_gpu_seq(q_post_h)
        lazy_v = _is_gpu_seq(v_post_h)
        lazy_pa = _is_gpu_seq(pa_post_h)
        lazy_hist_src = hist_post_mx_list if hist_post_mx_list is not None else (hist_post_h if _is_gpu_seq(hist_post_h) else None)

        q_post = None if lazy_q else _as_hw_np(q_post_h, np.float32)
        v_post = None if lazy_v else _as_hw_np(v_post_h, np.float32)
        pa_post = None if lazy_pa else _as_hw_np(pa_post_h, np.float32)
        rq_all = None if near_precomp is not None else _to_np(ref_qpos_h, np.float32)
        hist_post = None if (gather_hist_fn is not None or lazy_hist_src is not None) else _as_hw_np(hist_post_h)

        rst_fs = _to_np(rst_from_start, bool)
        rst_rv = _to_np(rst_rv_target, np.int32)
        rst_rev = _to_np(rst_rev_target, np.int32)
        rst_rev_l = _to_np(rst_rev_lead, np.int32)
        rst_mep = _to_np(rst_max_ep, np.int32)

        # 1. Exponential decay across the H-step rollout
        dec_h = np.float32(self.decay_per_step ** H)
        self.failures *= dec_h
        self.visits *= dec_h
        self.deficits *= dec_h
        self.near *= dec_h
        self.sim_failures *= dec_h
        self.fs_visits *= dec_h
        self.fs_failures *= dec_h

        if H == 0 or W == 0:
            return

        cid_tbl = self.lib.clip_id_i32_np
        starts_tbl = self.lib.starts_i32_np
        cend_tbl = self.lib.clip_end_i32_np
        cboff_tbl = self.lib.clip_bin_offset_i32_np
        last_tbl = self.lib.last_i32_np

        top_lead = self.reverse_max_lead + 1
        inv_bin = np.float32(1.0 / float(BIN_SIZE))
        inv_max_rew = np.float32(1.0 / float(MAX_REWARD))

        # 2. Vectorized 2D clip & bin lookup exploiting clip interval contiguity [starts[c], cend[c])
        #    Cuts 189 MB cid_tbl random DRAM lookups by ~35x (2048 vs 98,304) with 100% exactness.
        c_post = np.empty((H, W), dtype=np.int32)
        c0 = cid_tbl[f_post[0]]
        c_post[0] = c0
        if H > 1:
            cs0 = starts_tbl[c0]
            ce0 = cend_tbl[c0]
            in_same = (f_post[1:] >= cs0[None, :]) & (f_post[1:] < ce0[None, :])
            c_post[1:] = c0[None, :]
            if not np.all(in_same):
                miss = ~in_same
                c_post[1:][miss] = cid_tbl[f_post[1:][miss]]
        starts_post = starts_tbl[c_post]
        cboff_post = cboff_tbl[c_post]
        b_post = cboff_post + (f_post - starts_post) // BIN_SIZE

        # 3. Vectorized per-step env_from_start[H, W] & post-rollout reset mask
        #    Since rst_fs[e] is constant across k within an H-step rollout, env_from_start[k, e]
        #    equals initial env_from_start[e] for k <= first_done[e] and rst_fs[e] for k > first_done[e].
        done_so_far = np.zeros((H, W), dtype=bool)
        if H > 1:
            np.logical_or.accumulate(done_all[:-1], axis=0, out=done_so_far[1:])
        fs_hw = np.where(done_so_far, rst_fs[None, :], self.env_from_start[None, :])
        any_done = done_so_far[-1] | done_all[-1]

        # 4. Exact chronological reverse bisection on ONLY active/reset-to-rev env subset (~0..100 of W)
        rev_envs = np.flatnonzero((self.env_rev_target >= 0) | (any_done & (rst_rev >= 0)))
        if rev_envs.size > 0:
            cur_rev_t = self.env_rev_target[rev_envs].copy()
            cur_rev_l = self.env_rev_lead[rev_envs].copy()
            rst_rev_sub = rst_rev[rev_envs]
            rst_rev_l_sub = rst_rev_l[rev_envs]
            f_post_sub = f_post[:, rev_envs]
            tk_sub = term_all[:, rev_envs]
            dk_sub = done_all[:, rev_envs]
            for k in range(H):
                act = cur_rev_t >= 0
                if np.any(act):
                    idx_a = np.flatnonzero(act)
                    t_c = cur_rev_t[idx_a]
                    t_clip = self.bin_clip[t_c]
                    t_pass_f = np.minimum(self.bin_start[t_c] + BIN_SIZE, cend_tbl[t_clip])
                    fk_a = f_post_sub[k, idx_a]
                    tk_a = tk_sub[k, idx_a]
                    passed = (fk_a >= t_pass_f) & (~tk_a)
                    failed = tk_a & (~passed)
                    if np.any(passed):
                        p_ids = idx_a[passed]
                        tp = cur_rev_t[p_ids]
                        lp = cur_rev_l[p_ids]
                        room = tp - cboff_tbl[self.bin_clip[tp]]
                        lo_p = np.maximum(self.lo[tp], lp)
                        hi_cur = np.minimum(self.hi[tp], top_lead)
                        hi_p = np.where(hi_cur <= lo_p, np.where(lp >= room, lo_p + 1, top_lead), hi_cur)
                        self.lo[tp] = lo_p
                        self.hi[tp] = hi_p
                        cur_rev_t[p_ids] = -1
                    if np.any(failed):
                        f_ids = idx_a[failed]
                        tf = cur_rev_t[f_ids]
                        lf = cur_rev_l[f_ids]
                        hi_f = np.minimum(np.minimum(self.hi[tf], top_lead), lf)
                        lo_cur = self.lo[tf]
                        lo_f = np.where(lo_cur >= hi_f, hi_f - 1, lo_cur)
                        self.lo[tf] = lo_f
                        self.hi[tf] = hi_f
                        cur_rev_t[f_ids] = -1
                dk_k = dk_sub[k]
                if np.any(dk_k):
                    cur_rev_t[dk_k] = rst_rev_sub[dk_k]
                    cur_rev_l[dk_k] = rst_rev_l_sub[dk_k]
            self.env_rev_target[rev_envs] = cur_rev_t
            self.env_rev_lead[rev_envs] = cur_rev_l

        # Update remaining per-env states for envs that reset at least once
        if np.any(any_done):
            self.env_from_start[any_done] = rst_fs[any_done]
            self.env_rv_target[any_done] = rst_rv[any_done]
            self.env_rev_lead[any_done] = rst_rev_l[any_done]
            max_ep_per_env[any_done] = rst_mep[any_done]

        # 5. Vectorized near-miss margin (when not precomputed on GPU)
        if near_precomp is not None:
            near_hw = near_precomp
        else:
            assert q_post is not None and rq_all is not None
            rq_w = rq_all[:, :W]
            dz = np.abs(rq_w[..., 2] - q_post[..., 2])
            rzz_sim = 1.0 - 2.0 * (q_post[..., 3] * q_post[..., 3] + q_post[..., 4] * q_post[..., 4])
            rzz_ref = 1.0 - 2.0 * (rq_w[..., 3] * rq_w[..., 3] + rq_w[..., 4] * rq_w[..., 4])
            dtilt = np.abs(rzz_ref - rzz_sim)
            margin = np.maximum(dz * (1.0 / TERM_HEIGHT), dtilt * (1.0 / TERM_TILT))
            near_hw = np.clip((margin - NEAR_MISS_START) / (1.0 - NEAR_MISS_START), 0.0, 1.0)

        # 6. Sparse compact-ID C-speed np.bincount accumulation (L1-resident M ~ 3k unique bins vs 1M!)
        changed = np.empty((H, W), dtype=bool)
        changed[0] = True
        if H > 1:
            np.not_equal(b_post[1:], b_post[:-1], out=changed[1:])
        u_vis = np.unique(b_post[changed])
        M = int(u_vis.size)
        self._bin_to_local[u_vis] = np.arange(M, dtype=np.intp)
        loc = self._bin_to_local[b_post].ravel()

        # Algebraic identity: clip(1 - x, 0, 1) == 1 - clip(x, 0, 1) -> ONE clip & ONE full bincount!
        norm_r = np.clip(rew_all.ravel() * inv_max_rew, np.float32(0.0), np.float32(1.0))
        tk_flat = term_all.ravel()
        nh_flat = ~tk_flat
        fs_flat = fs_hw.ravel()

        cnt_all_i = np.bincount(loc, minlength=M)
        cnt_all = cnt_all_i.astype(np.float32)
        sum_norm_all = np.bincount(loc, weights=norm_r, minlength=M)
        def_sum = (cnt_all_i - sum_norm_all).astype(np.float32)

        self.visits[u_vis] += cnt_all
        self.flag_visits[u_vis] += cnt_all
        self.deficits[u_vis] += def_sum

        has_hard = bool(np.any(tk_flat))
        if has_hard:
            loc_h = loc[tk_flat]
            cnt_h = np.bincount(loc_h, minlength=M).astype(np.float32)
            cnt_nh = cnt_all - cnt_h
            nr_h = norm_r[tk_flat]
            if np.all(np.isfinite(nr_h)):
                ret_sum_u = (sum_norm_all - np.bincount(loc_h, weights=nr_h, minlength=M)).astype(np.float32)
            else:
                norm_r[tk_flat] = 0.0
                ret_sum_u = np.bincount(loc, weights=norm_r, minlength=M).astype(np.float32)
        else:
            cnt_h = None
            cnt_nh = cnt_all
            ret_sum_u = sum_norm_all.astype(np.float32)

        self.rv_safe[u_vis] += cnt_nh * inv_bin
        self.bin_return_stat[u_vis] = 0.9 * self.bin_return_stat[u_vis] + 0.1 * (ret_sum_u / cnt_all)

        near_flat = near_hw.ravel()
        m_near = nh_flat & (near_flat > 0.0)
        if np.any(m_near):
            self.near[u_vis] += np.bincount(loc[m_near], weights=near_flat[m_near], minlength=M).astype(np.float32)

        if np.any(fs_flat):
            cnt_fs = np.bincount(loc[fs_flat], minlength=M).astype(np.float32)
            self.fs_visits[u_vis] += cnt_fs
            if has_hard:
                fs_h = tk_flat & fs_flat
                if np.any(fs_h):
                    self.fs_failures[u_vis] += np.bincount(loc[fs_h], minlength=M).astype(np.float32)

        if has_hard:
            assert cnt_h is not None
            h_mask = cnt_h > 0.0
            u_h = u_vis[h_mask]
            ch_nz = cnt_h[h_mask]
            self.failures[u_h] += ch_nz
            self.sim_failures[u_h] += ch_nz
            self.rv_falls[u_h] += ch_nz
            self.rv_safe[u_h] = 0.0
        else:
            u_h = None

        # 7. Batched chronological carry-bank write on clean 1s bin crossings (ONE unified-mem / GPU gather!)
        if self.carry_bank is not None:
            ce_post = cend_tbl[c_post]
            same_clip_pre = (f_pre >= starts_post) & (f_pre < ce_post)
            if np.all(same_clip_pre):
                b_pre = cboff_post + (f_pre - starts_post) // BIN_SIZE
            else:
                c_pre = c_post.copy()
                miss_pre = ~same_clip_pre
                c_pre[miss_pre] = cid_tbl[f_pre[miss_pre]]
                b_pre = cboff_tbl[c_pre] + (f_pre - starts_tbl[c_pre]) // BIN_SIZE

            # Filter on cheap in-L2 masks first; look up 189 MB last_tbl ONLY on ~1% crossing candidates!
            cap_cand = fs_hw & (b_post != b_pre) & (~term_all) & (~done_all)
            if np.any(cap_cand):
                all_ck, all_ce = np.nonzero(cap_cand)
                all_cf = f_post[all_ck, all_ce]
                not_last = all_cf < last_tbl[all_cf]
                if not np.all(not_last):
                    all_ck = all_ck[not_last]
                    all_ce = all_ce[not_last]
                    all_cf = all_cf[not_last]
            else:
                all_ck = np.empty((0,), dtype=np.intp)
                all_ce = np.empty((0,), dtype=np.intp)
                all_cf = np.empty((0,), dtype=np.int32)

            if all_ck.size > 0:
                all_cb = b_post[all_ck, all_ce]
                n_cap = int(all_ck.size)

                # Fast chronological gather: exploit sorted all_ck + Apple Silicon unified-memory views
                counts_k = np.bincount(all_ck, minlength=H)
                offsets = np.cumsum(counts_k)
                act_ks = np.flatnonzero(counts_k)

                def _gather_f32_um(src: Any, lazy_flag: bool, fallback_np: np.ndarray | None) -> np.ndarray:
                    if not lazy_flag:
                        assert fallback_np is not None
                        return fallback_np[all_ck, all_ce]
                    if isinstance(src, mx.array):
                        arr_np = np.asarray(src, dtype=np.float32)
                        return arr_np[all_ck, all_ce]
                    d_last = int(src[int(act_ks[0])].shape[-1])
                    out = np.empty((n_cap, d_last), dtype=np.float32)
                    prev = 0
                    for k_i in range(H):
                        end = int(offsets[k_i])
                        if end > prev:
                            out[prev:end] = np.asarray(src[k_i], dtype=np.float32)[all_ce[prev:end]]
                        prev = end
                    return out

                def _gather_hist_um(src: Any) -> tuple[np.ndarray, bool]:
                    """Zero-GPU-launch unified-memory gather for bfloat16/float16/float32 history tensors."""
                    if isinstance(src, mx.array):
                        if src.dtype == mx.bfloat16:
                            mv = memoryview(src)
                            if mv.c_contiguous:
                                u16 = np.frombuffer(mv, dtype=np.uint16).reshape(src.shape)[all_ck, all_ce]
                                f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                                return np.clip(f32, -65000.0, 65000.0).astype(np.float16), True
                            g = src[
                                mx.array(all_ck.astype(np.int32), dtype=mx.int32),
                                mx.array(all_ce.astype(np.int32), dtype=mx.int32),
                            ]
                            g = mx.clip(g.astype(mx.float32), -65000.0, 65000.0).astype(mx.float16)
                            mx.eval(g)
                            return np.asarray(g, dtype=np.float16), True
                        return np.asarray(src)[all_ck, all_ce], False

                    first_h = src[int(act_ks[0])]
                    tail_shape = tuple(int(s) for s in first_h.shape[1:])
                    if first_h.dtype == mx.bfloat16:
                        out_u16 = np.empty((n_cap, *tail_shape), dtype=np.uint16)
                        prev = 0
                        for k_i in range(H):
                            end = int(offsets[k_i])
                            if end > prev:
                                hk = src[k_i]
                                mv = memoryview(hk)
                                if not mv.c_contiguous:
                                    hk = mx.contiguous(hk)
                                    mx.eval(hk)
                                    mv = memoryview(hk)
                                arr_u16 = np.frombuffer(mv, dtype=np.uint16).reshape(hk.shape)
                                out_u16[prev:end] = arr_u16[all_ce[prev:end]]
                            prev = end
                        f32 = (out_u16.astype(np.uint32) << 16).view(np.float32)
                        return np.clip(f32, -65000.0, 65000.0).astype(np.float16), True

                    out_dt = np.float16 if first_h.dtype == mx.float16 else np.float32
                    out_h = np.empty((n_cap, *tail_shape), dtype=out_dt)
                    prev = 0
                    for k_i in range(H):
                        end = int(offsets[k_i])
                        if end > prev:
                            out_h[prev:end] = np.asarray(src[k_i], dtype=out_dt)[all_ce[prev:end]]
                        prev = end
                    return out_h, False

                # Ensure active GPU tensors are materialized in one consolidated call (no-op if already eval'd)
                pre_ev: list[mx.array] = []
                if lazy_q:
                    if isinstance(q_post_h, mx.array):
                        pre_ev.append(q_post_h)
                    else:
                        for kv in act_ks:
                            pre_ev.append(q_post_h[int(kv)])  # type: ignore[index]
                if lazy_v:
                    if isinstance(v_post_h, mx.array):
                        pre_ev.append(v_post_h)
                    else:
                        for kv in act_ks:
                            pre_ev.append(v_post_h[int(kv)])  # type: ignore[index]
                if lazy_pa:
                    if isinstance(pa_post_h, mx.array):
                        pre_ev.append(pa_post_h)
                    else:
                        for kv in act_ks:
                            pre_ev.append(pa_post_h[int(kv)])  # type: ignore[index]
                use_lazy_h = (
                    gather_hist_fn is None
                    and lazy_hist_src is not None
                    and self.carry_bank.obs_hist_f16 is not None
                )
                if use_lazy_h:
                    if isinstance(lazy_hist_src, mx.array):
                        pre_ev.append(lazy_hist_src)
                    else:
                        for kv in act_ks:
                            pre_ev.append(lazy_hist_src[int(kv)])  # type: ignore[index]

                if pre_ev:
                    mx.eval(*pre_ev)

                q_c = _gather_f32_um(q_post_h, lazy_q, q_post)
                v_c = _gather_f32_um(v_post_h, lazy_v, v_post)
                pa_c = _gather_f32_um(pa_post_h, lazy_pa, pa_post)
                h_c: np.ndarray | None
                h_preclipped = False
                if gather_hist_fn is not None:
                    h_c = gather_hist_fn(all_ck, all_ce)
                elif use_lazy_h:
                    h_c, h_preclipped = _gather_hist_um(lazy_hist_src)
                elif hist_post is not None:
                    h_c = hist_post[all_ck, all_ce]
                else:
                    h_c = None

                self.carry_bank.write_batch(
                    q_c, v_c, pa_c, all_cf, all_cb, None,
                    obs_hist=h_c, obs_hist_preclipped=h_preclipped,
                )

        # 8. Sparse mirror-pooled review membership/graduation (only touched bins & mirror twins!)
        if self._rv_dirty_full_scan:
            self._rv_dirty_full_scan = False
            falls_tw = self.rv_falls[self.mirror_bin]
            join = (
                ((self.rv_falls >= FALLS_TO_JOIN) | ((self.mirror_has > 0.0) & (falls_tw >= FALLS_TO_JOIN)))
                & (~self.rv_member)
                & self.nonempty
            )
            if np.any(join):
                self.rv_member[join] = True
                self.rv_safe[join] = 0.0
                self.rv_level[join] = 1.0
        elif u_h is not None:
            m_tw = self.mirror_bin[u_h][self.mirror_has[u_h] > 0.0]
            u_chk = np.unique(np.concatenate((u_h, m_tw))) if m_tw.size > 0 else u_h
            ftw = self.rv_falls[self.mirror_bin[u_chk]]
            join = (
                ((self.rv_falls[u_chk] >= FALLS_TO_JOIN) | ((self.mirror_has[u_chk] > 0.0) & (ftw >= FALLS_TO_JOIN)))
                & (~self.rv_member[u_chk])
                & self.nonempty[u_chk]
            )
            if np.any(join):
                uj = u_chk[join]
                self.rv_member[uj] = True
                self.rv_safe[uj] = 0.0
                self.rv_level[uj] = 1.0

        if u_h is not None:
            self.rv_level[u_h[self.rv_member[u_h]]] = 1.0

        u_up_cand = (
            u_vis
            if self._rv_pending_up.size == 0
            else np.unique(np.concatenate((u_vis, self._rv_pending_up)))
        )
        up_m = self.rv_member[u_up_cand] & (self.rv_safe[u_up_cand] >= (1.0 - 1.0e-4))
        if np.any(up_m):
            u_up = u_up_cand[up_m]
            self.rv_level[u_up] = np.minimum(self.rv_level[u_up] + 1.0, float(self.rv_levels))
            self.rv_safe[u_up] = np.maximum(self.rv_safe[u_up] - 1.0, 0.0)
            still_hi = self.rv_safe[u_up] >= (1.0 - 1.0e-4)
            self._rv_pending_up = u_up[still_hi].astype(np.int32, copy=False) if np.any(still_hi) else np.empty((0,), dtype=np.int32)
        else:
            self._rv_pending_up = np.empty((0,), dtype=np.int32)

        # Optional inline OracleStatePool / PreFailureTrail feeding
        if self.oracle_pool is not None and self.pre_fail_trail is not None and q_pre_h is not None and v_pre_h is not None and pa_pre_h is not None:
            w_on = self.oracle_online_envs if online_envs is None else min(int(online_envs), W)
            if w_on > 0:
                q_pre_arr = _as_hw_np(q_pre_h, np.float32)
                v_pre_arr = _as_hw_np(v_pre_h, np.float32)
                pa_pre_arr = _as_hw_np(pa_pre_h, np.float32)
                h_pre_arr = _as_hw_np(hist_pre_h)
                assert q_pre_arr is not None and v_pre_arr is not None and pa_pre_arr is not None
                for k in range(H):
                    fk_pre = f_pre[k, :w_on]
                    self.pre_fail_trail.step_record_and_capture(
                        q_pre_arr[k, :w_on],
                        v_pre_arr[k, :w_on],
                        pa_pre_arr[k, :w_on],
                        fk_pre,
                        term_all[k, :w_on],
                        done_all[k, :w_on],
                        self.oracle_pool,
                        prop_or_hist_pre=h_pre_arr[k, :w_on] if h_pre_arr is not None else None,
                        clip_id_pre=cid_tbl[fk_pre],
                    )

    # Alias matching MimicDuo API name
    observe_rollout_graph = observe_rollout

    def refresh_caches(
        self,
        current_iter: int,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        total_iters: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Refresh schedule, mirror-pooled hazard, Beta-Thompson review CDF & reverse-bisection target set."""
        self.iter_count = int(current_iter)
        if wall_s is not None or progress is not None or total_iters is not None or self.stage2_start_iter >= 0:
            self.update_schedule(
                wall_s=wall_s,
                progress=progress,
                current_iter=current_iter,
                total_iters=total_iters,
            )

        if current_iter < self.start_iters:
            self.review_active = False
            return

        gen = rng if rng is not None else self._rng

        # 1. Per-bin failure hazard (mirror-twin pooled)
        f_p = self._pool(self.failures)
        v_p = self._pool(self.visits)
        d_p = self._pool(self.deficits)
        nr_p = self._pool(self.near)
        mean_def = float(np.sum(self.deficits)) / max(float(np.sum(self.visits)), 1e-30)
        inv_bs = 1.0 / float(BIN_SIZE)
        denom = v_p * inv_bs + 1.0
        h = (
            f_p / denom
            + self.deficit_weight * np.maximum(d_p - mean_def * v_p, 0.0) / (v_p + float(BIN_SIZE))
            + self.near_miss_weight * (nr_p * inv_bs) / denom
        )
        if abs(self.severity_power - 2.0) < 1e-9:
            hp = h * h
        else:
            hp = np.where(h > 0.0, np.power(np.maximum(h, 1e-38), self.severity_power), 0.0)
        hazard = np.where(self.nonempty, hp, 0.0).astype(np.float32)
        if self.hard_floor_q > 0.0 and np.any(self.nonempty):
            cap_h = float(np.quantile(hazard[self.nonempty], 1.0 - self.hard_floor_q))
            np.minimum(hazard, cap_h, out=hazard)
        self.last_hazard[:] = hazard

        rf_mode = self.is_real_falls_only_active
        sf = self.sim_failures

        def _commit_review_cdf(top_idx: np.ndarray, weights_f64: np.ndarray) -> None:
            k = int(top_idx.size)
            self.review_bins_compact[:k] = top_idx.astype(np.int32)
            if k < self.rv_capacity:
                self.review_bins_compact[k:] = int(top_idx[0])
            cdf_k = np.cumsum(weights_f64, dtype=np.float64)
            cdf_k /= max(float(cdf_k[-1]), 1e-30)
            cdf_k[-1] = 1.0
            self.review_cdf_compact[:k] = cdf_k
            if k < self.rv_capacity:
                self.review_cdf_compact[k:] = 1.0
            self.review_len = k
            self.review_active = True

        # 2. Beta-Thompson sampling over review candidates
        rf_idx_cached: np.ndarray | None = None
        rf_sev_cached: np.ndarray | None = None
        rf_cand_mask: np.ndarray | None = None

        if rf_mode:
            if self._exam_idx_cached and self._exam_active_rf_idx.size > 0:
                idx = self._exam_active_rf_idx
                sev_vec = self._exam_active_rf_sev
                rf_cand_mask = self._exam_active_rf_flag
            elif self._exam_idx_cached and self._exam_real_fall_idx.size > 0:
                idx = self._exam_real_fall_idx
                sev_vec = self.exam_real_fall_severity
                rf_cand_mask = self.exam_real_fall_flag
            elif self._exam_idx_cached and self.exam_count > 0 and self._exam_worst_margin_idx.size > 0:
                idx = self._exam_worst_margin_idx
                sev_vec = self.exam_worst_margin_severity
                rf_cand_mask = self.exam_worst_margin_flag
            else:
                cand = (sf >= 1.0) & self.nonempty
                idx = np.flatnonzero(cand)
                sev_vec = sf
                rf_cand_mask = cand

            rf_idx_cached = idx
            rf_sev_cached = sev_vec

            if idx.size > 0:
                f = sf[idx] + 1.0  # +1 real-physics exam fall prior
                n = self.fs_visits[idx] * inv_bs + np.maximum(sf[idx] - self.fs_failures[idx], 0.0) + 1.0
                m = float(np.clip(float(np.sum(f)) / max(float(np.sum(n)), 1e-9), 1e-4, 1.0 - 1e-4))
                a = np.maximum(f + m, 1e-3)
                b = np.maximum(np.maximum(n + 1.0 - f, 0.0) + (1.0 - m), 1e-3)
                draw = gen.beta(a, b)
                k = min(self.rv_capacity, int(idx.size))
                top_vals, top_pos = _np_topk_desc(draw, k)
                top_idx = idx[top_pos]
                sev_mult = 1.0 + 0.25 * np.clip(sev_vec[top_idx], 0.0, 4.0)
                _commit_review_cdf(top_idx, (np.maximum(top_vals, 0.05) * sev_mult).astype(np.float64))
            else:
                self.review_active = False
                self.review_len = 0
        else:
            cand = (self.ucb_flag | (sf >= 0.5)) & self.nonempty
            idx = np.flatnonzero(cand)
            if idx.size > 0:
                f = sf[idx]
                n = self.fs_visits[idx] * inv_bs + np.maximum(f - self.fs_failures[idx], 0.0)
                m = float(np.clip(float(np.sum(f)) / max(float(np.sum(n)), 1e-9), 1e-4, 1.0 - 1e-4))
                a = np.maximum(f + m, 1e-3)
                b = np.maximum(np.maximum(n + 1.0 - f, 0.0) + (1.0 - m), 1e-3)
                draw = gen.beta(a, b)
                k = min(self.rv_capacity, int(idx.size))
                _, top_pos = _np_topk_desc(draw, k)
                top_idx = idx[top_pos]
                _commit_review_cdf(top_idx, np.ones((k,), dtype=np.float64))
            else:
                self.review_active = False
                self.review_len = 0

        # 3. Reverse-bisection target set
        k_rev = min(self.reverse_top_k, self.n_bins)
        if rf_mode:
            assert rf_idx_cached is not None and rf_sev_cached is not None
            n_cand = int(rf_idx_cached.size)
            k_eff = min(k_rev, n_cand)
            if k_eff <= 0:
                self.reverse_len = 0
                return
            if self.reverse_len > 0:
                prev = self.reverse_set[: self.reverse_len].astype(np.int64)
                top = self.reverse_max_lead + 1
                lo_p = self.lo[prev]
                hi_p = np.minimum(self.hi[prev], top)
                started = (lo_p >= 0) | (hi_p < top)
                keep_mask = started & ((hi_p - lo_p) > 1)
                if rf_cand_mask is not None:
                    keep_mask = keep_mask & rf_cand_mask[prev]
                keep = prev[keep_mask][: max(k_eff // 2, 1)]
            else:
                keep = np.empty((0,), dtype=np.int64)
            n_need = k_eff - int(keep.size)
            sc_cand = (
                (rf_sev_cached[rf_idx_cached] + 0.1 * sf[rf_idx_cached] + 1e-6)
                if (rf_sev_cached is not sf)
                else (sf[rf_idx_cached] + 1e-6)
            )
            k_pick = min(k_eff + int(keep.size), n_cand)
            _, top_pos = _np_topk_desc(sc_cand, k_pick)
            cand_r = rf_idx_cached[top_pos]
            if keep.size > 0:
                cand_r = cand_r[~np.isin(cand_r, keep)]
            chosen = np.concatenate((keep, cand_r[:n_need]))
            n_ch = int(chosen.size)
            if n_ch > 0:
                self.reverse_set[:n_ch] = chosen.astype(np.int32)
                if n_ch < self.reverse_top_k:
                    self.reverse_set[n_ch:] = int(chosen[0])
            self.reverse_len = n_ch
            return

        sim = self.sim_failures
        if np.any(sim >= 1.0):
            unver = (self.flag_visits < self.unverified_steps) & (sim < 1.0) & self.nonempty
            h_max = float(np.max(hazard)) if hazard.size > 0 else 0.0
            h_rev = np.where(
                sim >= 1.0,
                sim + h_max + 1.0,
                np.where(unver, np.maximum(hazard, 1e-12), 0.0),
            ).astype(np.float32)
            n_elig = int(np.sum((sim >= 1.0) | unver))
            k_eff = min(k_rev, max(n_elig, 0))
        else:
            h_rev = hazard
            k_eff = min(k_rev, int(np.sum(hazard > 0.0)))

        if k_eff <= 0:
            self.reverse_len = 0
            return

        if self.reverse_len > 0:
            prev = self.reverse_set[: self.reverse_len].astype(np.int64)
            top = self.reverse_max_lead + 1
            lo_p = self.lo[prev]
            hi_p = np.minimum(self.hi[prev], top)
            started = (lo_p >= 0) | (hi_p < top)
            keep_mask = started & ((hi_p - lo_p) > 1)
            keep = prev[keep_mask][: max(k_eff // 2, 1)]
        else:
            keep = np.empty((0,), dtype=np.int64)

        n_need = k_eff - int(keep.size)
        _, cand_r = _np_topk_desc(h_rev, min(k_eff + int(keep.size), self.n_bins))
        if keep.size > 0:
            cand_r = cand_r[~np.isin(cand_r, keep)]
        chosen = np.concatenate((keep, cand_r[:n_need]))
        n_ch = int(chosen.size)
        if n_ch > 0:
            self.reverse_set[:n_ch] = chosen.astype(np.int32)
            if n_ch < self.reverse_top_k:
                self.reverse_set[n_ch:] = int(chosen[0])
        self.reverse_len = n_ch

    def _frame_to_bin_np(self, frames: np.ndarray) -> np.ndarray:
        f = frames.astype(np.int64)
        c = self.lib.clip_id_i32_np[f]
        return (self.lib.clip_bin_offset_i32_np[c] + (f - self.lib.starts_i32_np[c]) // BIN_SIZE).astype(np.int64)

    def observe_exam(
        self,
        bin_peak: np.ndarray | mx.array,
        clip_risk: np.ndarray | mx.array,
        clip_body_peak: np.ndarray | mx.array,
        peak_frame: np.ndarray | mx.array,
        *,
        fail_frame: np.ndarray | mx.array | None = None,
        swept_this_round: np.ndarray | mx.array | None = None,
        clip_ori_bad_steps: np.ndarray | mx.array | None = None,
        ori_bad_thresh: int = STRICT_ORI_MAX_BAD_STEPS,
        track_ori_bad: bool = False,
        risk_thresh: float = 0.60,
        fall_boost: float = 0.0,
        real_falls_only: bool | None = None,
        top_k_worst: int | None = None,
        current_iter: int | None = None,
        exam_round: int | None = None,
        auto_trigger_stage2: bool = True,
    ) -> dict[str, int | bool]:
        """Integrate a real-physics full/incremental exam into failure review, reverse bisection & frontier.

        In Stage-2 ``real_falls_only`` mode, when ``n_real_falls < stage2_real_falls_thresh`` (200),
        activates the anti-starvation wide fallback (``real_fall_fallback_top_k=2048`` worst-margin
        clips unioned with any real falls, with real falls prioritized by higher severity).

        When ``current_iter`` is passed and ``auto_trigger_stage2=True``, also checks the early
        Stage-2 trigger (``est_real_falls <= stage2_real_falls_thresh``).
        """
        cur_ex_round = self.exam_count if exam_round is None else int(exam_round)
        self.exam_count += 1

        bp_np = _to_np(bin_peak, np.float32)
        cr_np = _to_np(clip_risk, np.float32)
        cb_np = _to_np(clip_body_peak, np.float32)
        pf_np = _to_np(peak_frame, np.int64)

        if swept_this_round is None:
            swept_mask = np.ones((self.n_clips,), dtype=bool)
        else:
            swept_mask = _to_np(swept_this_round, bool)

        if track_ori_bad and clip_ori_bad_steps is not None:
            ori_steps = _to_np(clip_ori_bad_steps, np.int32)
            ori_fail_clips = ori_steps > int(ori_bad_thresh)
            ori_sev = np.maximum(ori_steps.astype(np.float32) / float(max(int(ori_bad_thresh), 1)), 1.0)
        else:
            ori_fail_clips = np.zeros((self.n_clips,), dtype=bool)
            ori_sev = np.zeros((self.n_clips,), dtype=np.float32)
        n_ori_bad = int(np.sum(ori_fail_clips))

        score = cr_np + cb_np / float(TERM_HEIGHT)
        real_falls = cr_np >= 1.0
        fail_clips = (score > float(risk_thresh)) | real_falls | ori_fail_clips
        n_real = int(np.sum(real_falls))
        self.last_exam_real_falls = n_real

        # Optional early Stage-2 trigger (exam real falls <= stage2_real_falls_thresh)
        stage2_triggered = False
        if auto_trigger_stage2 and current_iter is not None:
            stage2_triggered = self.maybe_trigger_stage2_from_exam(
                {"n_real_falls": n_real},
                current_iter,
                n_swept_clips=int(np.sum(swept_mask)),
                exam_round=cur_ex_round,
            )

        eff_top_k = self.real_fall_top_k if top_k_worst is None else int(max(top_k_worst, 0))
        if eff_top_k > 0 and n_real > eff_top_k:
            rf_scores = np.where(real_falls, score, -1.0)
            _, top_c = _np_topk_desc(rf_scores, eff_top_k)
            rf_clips = np.zeros((self.n_clips,), dtype=bool)
            rf_clips[top_c] = True
        else:
            rf_clips = real_falls

        # Pure real-fall (+ opt-in SO(3)) bin map + severity
        rf_issue_clips = rf_clips | ori_fail_clips
        rf_issue_score = np.where(ori_fail_clips, np.maximum(score, ori_sev), score)
        rf_flag = np.zeros((self.n_bins,), dtype=bool)
        rf_sev = np.zeros((self.n_bins,), dtype=np.float32)
        if np.any(rf_issue_clips):
            rf_fb = self._frame_to_bin_np(pf_np[rf_issue_clips])
            rf_flag[rf_fb] = True
            np.maximum.at(rf_sev, rf_fb, rf_issue_score[rf_issue_clips].astype(np.float32))
        if self.real_fall_mirror_twins:
            rf_flag = self._with_twins(rf_flag)
            rf_sev = np.maximum(rf_sev, self.mirror_has * rf_sev[self.mirror_bin])
        rf_flag = rf_flag & self.nonempty
        self.exam_real_fall_flag[:] = rf_flag
        self.exam_real_fall_severity[:] = np.where(rf_flag, rf_sev, 0.0)
        self._exam_real_fall_idx = np.flatnonzero(rf_flag)

        # Anti-starvation wide worst-margin top-K fallback (2048 clips by default)
        k_fb = eff_top_k if eff_top_k > 0 else self.real_fall_fallback_top_k
        wm_flag = np.zeros((self.n_bins,), dtype=bool)
        wm_sev = np.zeros((self.n_bins,), dtype=np.float32)
        if k_fb > 0 and self.n_clips > 0:
            n_pos = int(np.sum(score > 0.0))
            k_sel = min(k_fb, n_pos)
            if k_sel > 0:
                _, top_wm = _np_topk_desc(score, k_sel)
                wm_fb = self._frame_to_bin_np(pf_np[top_wm])
                wm_flag[wm_fb] = True
                np.maximum.at(wm_sev, wm_fb, score[top_wm].astype(np.float32))
                if self.real_fall_mirror_twins:
                    wm_flag = self._with_twins(wm_flag)
                    wm_sev = np.maximum(wm_sev, self.mirror_has * wm_sev[self.mirror_bin])
                wm_flag = wm_flag & self.nonempty
        self.exam_worst_margin_flag[:] = wm_flag
        self.exam_worst_margin_severity[:] = np.where(wm_flag, wm_sev, 0.0)
        self._exam_worst_margin_idx = np.flatnonzero(wm_flag)

        # Active real-fall candidate set: engage wide top-K fallback whenever n_real < stage2_real_falls_thresh!
        used_wide_fallback = bool(
            (n_real == 0 or (self.stage2_real_falls_thresh > 0 and n_real < self.stage2_real_falls_thresh))
            and np.any(wm_flag)
        )
        if used_wide_fallback:
            active_rf_flag = (rf_flag | wm_flag) & self.nonempty
            active_rf_sev = np.where(
                rf_flag,
                np.maximum(rf_sev, wm_sev) + 1.0,
                np.where(wm_flag, wm_sev, 0.0),
            ).astype(np.float32)
        else:
            active_rf_flag = rf_flag
            active_rf_sev = self.exam_real_fall_severity.copy()

        self._exam_active_rf_flag[:] = active_rf_flag
        self._exam_active_rf_sev[:] = active_rf_sev
        self._exam_active_rf_idx = np.flatnonzero(active_rf_flag)
        self._exam_idx_cached = True

        rf_mode = self.is_real_falls_only_active if real_falls_only is None else bool(real_falls_only)

        if rf_mode:
            active_flag = active_rf_flag if np.any(active_rf_flag) else wm_flag
            self.ucb_flag[:] = active_flag
            self._burst_join(active_flag)
            eff_boost = float(fall_boost) if float(fall_boost) > 0.0 else 2.0
            if np.any(active_flag):
                self.sim_failures[active_flag] = np.maximum(self.sim_failures[active_flag], eff_boost)
                self.fs_visits[active_flag] *= 0.25

            verified_clean_clips = swept_mask & (~real_falls) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            if np.any(leave):
                self.rv_member[leave] = False
                self.rv_falls[leave] = 0.0
                self.rv_level[leave] = 0.0
                self.rv_safe[leave] = 0.0
                self._rv_dirty_full_scan = True
        else:
            near = np.clip((bp_np - NEAR_MISS_START) / (1.0 - NEAR_MISS_START), 0.0, 1.0)
            self.failures += near
            near_bins = self._with_twins(bp_np > NEAR_MISS_START) & self.nonempty
            self._burst_join(near_bins)

            flag = np.zeros((self.n_bins,), dtype=bool)
            if np.any(fail_clips):
                fb = self._frame_to_bin_np(pf_np[fail_clips])
                flag[fb] = True
            flag = self._with_twins(flag) & self.nonempty

            if float(fall_boost) > 0.0 and np.any(rf_flag):
                self.sim_failures[rf_flag] = np.maximum(self.sim_failures[rf_flag], float(fall_boost))
                self.fs_visits[rf_flag] *= 0.25

            self.recent_flags.append(flag.copy())
            if len(self.recent_flags) > self.review_recent:
                del self.recent_flags[: -self.review_recent]
            union_flag = flag.copy()
            for prev_f in self.recent_flags[:-1]:
                union_flag |= prev_f
            self.ucb_flag[:] = union_flag
            self._burst_join(flag)

            verified_clean_clips = swept_mask & (~fail_clips) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            if np.any(leave):
                self.rv_member[leave] = False
                self.rv_falls[leave] = 0.0
                self.rv_level[leave] = 0.0
                self.rv_safe[leave] = 0.0
                self._rv_dirty_full_scan = True

        # Update per-clip real failure frames (preserving unswept clips) and rebuild Frontier CDF
        if fail_frame is not None:
            ff_in = _to_np(fail_frame, np.int32)
            self.clip_fail_frame[:] = np.where(swept_mask, ff_in, self.clip_fail_frame)
        else:
            ff_in = np.where(real_falls, pf_np.astype(np.int32), -1)
            self.clip_fail_frame[:] = np.where(swept_mask, ff_in, self.clip_fail_frame)
        self.rebuild_frontier_cdf()

        return {
            "n_fail_risk": int(np.sum(fail_clips)),
            "n_real_falls": n_real,
            "n_ori_bad_clips": n_ori_bad,
            "n_swept_clips": int(np.sum(swept_mask)),
            "n_real_fall_bins": int(np.sum(rf_flag)),
            "n_active_rf_bins": int(np.sum(active_rf_flag)),
            "used_wide_fallback": bool(used_wide_fallback and rf_mode),
            "stage2_triggered": bool(stage2_triggered),
            "n_cand_bins": int(np.sum(self.ucb_flag)),
            "n_review_bins": int(np.sum(self.rv_member)),
            "n_graduated": int(np.sum(leave)),
            "n_frontier_clips": int(self.n_frontier_clips),
            "real_falls_only_active": bool(rf_mode),
        }

    def _burst_join(self, j: np.ndarray) -> None:
        self.flag_visits[j] = 0.0
        new_j = j & (~self.rv_member)
        self.rv_member[new_j] = True
        self.rv_safe[new_j] = 0.0
        self.rv_level[new_j] = 1.0
