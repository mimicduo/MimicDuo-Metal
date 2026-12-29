"""Oracle-WM Off-State Parallel Branching: State Pool, Pre-Failure Trail & Hybrid Manager.

Pure Apple MLX + NumPy (zero PyTorch/Triton dependencies). Uses unified memory NumPy ring buffers
for microsecond zero-overhead irregular scatter/gather and returns MLX or NumPy arrays cleanly.

Implements the frozen MimicDuo paper recipe (`configs/train.sh`):
  - ``oracle_branch_frac = 0.35`` (35% of training envs branch fresh each iteration)
  - ``oracle_hard_frac = 0.50 -> 0.65`` (annealed across Stage 2: iter 3000 -> 4400)
  - ``OracleStatePool``: dual-partition ring buffer (`easy` carried + `hard` pre-failure/exam)
  - ``PreFailureTrail``: circular per-env trail over persistent online lanes capturing exact
    ``[t_fail - lead_max .. t_fail - lead_min]`` states with episode-clamped ``obs_hist``
  - ``OracleBranchManager``: hybrid ``W_online + W_branch`` lane orchestrator
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from mimicduo_metal.data.constants import G1_NQ, G1_NU, G1_NV, HIST, PROPRIO_DIM

__all__ = [
    "OracleBranchManager",
    "OracleStatePool",
    "PreFailureTrail",
]


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _to_np(x: np.ndarray | mx.array, dtype: Any | None = None) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x if (dtype is None or x.dtype == dtype) else x.astype(dtype, copy=False)
    if x.dtype == mx.bfloat16:
        x = x.astype(mx.float16 if dtype == np.float16 else mx.float32)
    arr = np.asarray(x)
    return arr if (dtype is None or arr.dtype == dtype) else arr.astype(dtype, copy=False)


def _as_hw_np(seq: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None, dtype: Any | None = None) -> np.ndarray | None:
    if seq is None:
        return None
    if isinstance(seq, (np.ndarray, mx.array)):
        return _to_np(seq, dtype)
    if len(seq) == 0:
        return None
    return np.stack([_to_np(x, dtype) for x in seq], axis=0)


def _as_hw_mx_slice(
    seq: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None,
    w_limit: int,
    *,
    dtype: mx.Dtype | None = None,
) -> mx.array | None:
    """Stack or slice ``seq`` into a contiguous GPU ``mx.array [H, w_limit, ...]``."""
    if seq is None:
        return None
    if isinstance(seq, mx.array):
        arr = seq[:, :w_limit]
        return arr if (dtype is None or arr.dtype == dtype) else arr.astype(dtype)
    if isinstance(seq, np.ndarray):
        arr = mx.array(seq[:, :w_limit])
        return arr if (dtype is None or arr.dtype == dtype) else arr.astype(dtype)
    if len(seq) == 0:
        return None
    parts: list[mx.array] = []
    for x in seq:
        xm = x if isinstance(x, mx.array) else mx.array(x)
        xm = xm[:w_limit]
        if dtype is not None and xm.dtype != dtype:
            xm = xm.astype(dtype)
        parts.append(xm)
    return mx.stack(parts, axis=0)


def _extract_last_proprio_hw_mx(
    seq: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None,
    w_limit: int,
    proprio_dim: int,
) -> mx.array | None:
    """Extract ONLY the current ``[H, w_limit, proprio_dim]`` slice on GPU (never copies full 10-frame hist!)."""
    if seq is None:
        return None

    def _slice_one(x: np.ndarray | mx.array) -> mx.array:
        xm = x if isinstance(x, mx.array) else mx.array(x)
        if xm.ndim == 3:
            # [W, obs_hist, proprio_dim] -> [w_limit, proprio_dim]
            p = xm[:w_limit, -1, :]
        elif xm.ndim == 2 and int(xm.shape[1]) > proprio_dim:
            # [W, obs_hist * proprio_dim] -> [w_limit, proprio_dim]
            p = xm[:w_limit, -proprio_dim:]
        else:
            p = xm[:w_limit]
        if p.dtype in (mx.bfloat16, mx.float16):
            return p
        return mx.clip(p.astype(mx.float32), -65000.0, 65000.0).astype(mx.float16)

    if isinstance(seq, (mx.array, np.ndarray)):
        xm = seq if isinstance(seq, mx.array) else mx.array(seq)
        if xm.ndim == 4:
            p = xm[:, :w_limit, -1, :]
        elif xm.ndim == 3 and int(xm.shape[2]) > proprio_dim:
            p = xm[:, :w_limit, -proprio_dim:]
        else:
            p = xm[:, :w_limit]
        if p.dtype in (mx.bfloat16, mx.float16):
            return p
        return mx.clip(p.astype(mx.float32), -65000.0, 65000.0).astype(mx.float16)

    if len(seq) == 0:
        return None
    return mx.stack([_slice_one(x) for x in seq], axis=0)


@mx.compile
def _fin_check_hw_mx(q_hw: mx.array, v_hw: mx.array, pa_hw: mx.array) -> mx.array:
    return (
        mx.all(mx.isfinite(q_hw) & (mx.abs(q_hw) < 1.0e38), axis=-1)
        & mx.all(mx.isfinite(v_hw) & (mx.abs(v_hw) < 1.0e38), axis=-1)
        & mx.all(mx.isfinite(pa_hw) & (mx.abs(pa_hw) < 1.0e38), axis=-1)
    )


def _gather_hw_pairs_mx(
    seq: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
    k_ids: np.ndarray,
    e_ids: np.ndarray,
    *,
    dtype: mx.Dtype | None = None,
) -> mx.array:
    """Gather ONLY the tiny subset of ``(k_ids[i], e_ids[i])`` rows on MLX GPU without copying untouched rows."""
    if isinstance(seq, (mx.array, np.ndarray)):
        xm = seq if isinstance(seq, mx.array) else mx.array(seq)
        out = xm[mx.array(k_ids, dtype=mx.int32), mx.array(e_ids, dtype=mx.int32)]
        return out if (dtype is None or out.dtype == dtype) else out.astype(dtype)

    # Sequence of [W, ...] arrays: group by step k to avoid stacking the entire [H, W, ...] tensor!
    u_k = np.unique(k_ids)
    chunks: list[mx.array] = []
    pos_list: list[np.ndarray] = []
    for kv in u_k:
        m = np.flatnonzero(k_ids == kv)
        xk = seq[int(kv)]
        xm = xk if isinstance(xk, mx.array) else mx.array(xk)
        g = xm[mx.array(e_ids[m], dtype=mx.int32)]
        if dtype is not None and g.dtype != dtype:
            g = g.astype(dtype)
        chunks.append(g)
        pos_list.append(m)
    cat = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
    # Restore original ordering only if multiple steps were interleaved
    if len(pos_list) > 1:
        order = np.argsort(np.concatenate(pos_list), kind="stable")
        cat = cat[mx.array(order, dtype=mx.int32)]
    return cat


class OracleStatePool:
    """Dual-partition ring buffer of real-physics states (``easy`` carried + ``hard`` pre-failure/exam).

    Partitioning guarantees:
      1. High-rate carried pushes never evict rare high-value pre-failure / exam-fall states.
      2. ``sample_branch_starts(n_branch, hard_frac)`` delivers exact ``hard_frac`` mixing with
         graceful fallback when only one partition is populated (and ``valid=False`` when empty).
    """

    def __init__(
        self,
        capacity: int = 65536,
        *,
        obs_hist: int = HIST,
        proprio_dim: int = PROPRIO_DIM,
        hard_capacity_frac: float = 0.5,
        default_hard_frac: float = 0.5,
        vel_dtype: Any = np.float32,
        seed: int = 0,
    ) -> None:
        if capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {capacity}")
        if not (0.0 < hard_capacity_frac < 1.0):
            raise ValueError(f"hard_capacity_frac must be in (0, 1), got {hard_capacity_frac}")
        if obs_hist < 1 or proprio_dim < 1:
            raise ValueError(f"obs_hist={obs_hist} and proprio_dim={proprio_dim} must be >= 1")

        self.capacity = int(capacity)
        self.hist_len = int(obs_hist)
        self.obs_hist_len = self.hist_len
        self.proprio_dim = int(proprio_dim)
        self.hist_elems = self.hist_len * self.proprio_dim
        self.vel_dtype = np.dtype(vel_dtype)
        self._rng = np.random.default_rng(int(seed))

        hard_cap = max(1, min(self.capacity - 1, int(round(self.capacity * float(hard_capacity_frac)))))
        self.hard_capacity = int(hard_cap)
        self.easy_capacity = int(self.capacity - self.hard_capacity)

        self.q36 = np.zeros((self.capacity, G1_NQ), dtype=np.float32)
        self.v35 = np.zeros((self.capacity, G1_NV), dtype=self.vel_dtype)
        self.frame_idx = np.zeros((self.capacity,), dtype=np.int32)
        self.a_prev = np.zeros((self.capacity, G1_NU), dtype=self.vel_dtype)
        self.obs_hist = np.zeros((self.capacity, self.hist_len, self.proprio_dim), dtype=np.float16)
        self.obs_hist_buf = self.obs_hist
        self.is_hard = np.zeros((self.capacity,), dtype=bool)
        self.clip_id = np.full((self.capacity,), -1, dtype=np.int32)
        self.has_obs_hist = np.zeros((self.capacity,), dtype=bool)

        self.easy_ptr: int = 0
        self.easy_count: int = 0
        self.hard_ptr: int = 0
        self.hard_count: int = 0
        self.total_pushed_easy: int = 0
        self.total_pushed_hard: int = 0
        self._hard_frac_val: float = float(min(max(default_hard_frac, 0.0), 1.0))

    @property
    def default_hard_frac(self) -> float:
        return self._hard_frac_val

    def set_hard_frac(self, hard_frac: float) -> None:
        self._hard_frac_val = float(min(max(hard_frac, 0.0), 1.0))

    def clear(self) -> None:
        self.easy_ptr = 0
        self.easy_count = 0
        self.hard_ptr = 0
        self.hard_count = 0

    def memory_bytes(self) -> int:
        arrs = (
            self.q36,
            self.v35,
            self.frame_idx,
            self.a_prev,
            self.obs_hist,
            self.is_hard,
            self.clip_id,
            self.has_obs_hist,
        )
        return int(sum(a.nbytes for a in arrs))

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def _write_partition(
        self,
        *,
        hard: bool,
        q: np.ndarray,
        v: np.ndarray,
        f: np.ndarray,
        pa: np.ndarray,
        h: np.ndarray | None,
        c: np.ndarray,
    ) -> None:
        n = int(q.shape[0])
        if n == 0:
            return
        cap = self.hard_capacity if hard else self.easy_capacity
        base_off = self.easy_capacity if hard else 0
        ptr = self.hard_ptr if hard else self.easy_ptr

        # If pushing more items than partition capacity, keep only the newest `cap` items
        if n > cap:
            q = q[-cap:]
            v = v[-cap:]
            f = f[-cap:]
            pa = pa[-cap:]
            c = c[-cap:]
            if h is not None:
                h = h[-cap:]
            ptr = (ptr + (n - cap)) % cap
            n_write = cap
        else:
            n_write = n

        slots = base_off + ((ptr + np.arange(n_write, dtype=np.int64)) % cap)
        self.q36[slots] = q
        self.v35[slots] = v.astype(self.vel_dtype, copy=False)
        self.frame_idx[slots] = f
        self.a_prev[slots] = pa.astype(self.vel_dtype, copy=False)
        self.clip_id[slots] = c
        self.is_hard[slots] = hard
        if h is not None:
            h_f16 = np.clip(h.astype(np.float32, copy=False), -65000.0, 65000.0).astype(np.float16)
            self.obs_hist[slots] = h_f16
            self.has_obs_hist[slots] = True
        else:
            self.obs_hist[slots] = 0.0
            self.has_obs_hist[slots] = False

        if hard:
            self.hard_ptr = (self.hard_ptr + n) % self.hard_capacity
            self.hard_count = min(self.hard_count + n, self.hard_capacity)
            self.total_pushed_hard += n
        else:
            self.easy_ptr = (self.easy_ptr + n) % self.easy_capacity
            self.easy_count = min(self.easy_count + n, self.easy_capacity)
            self.total_pushed_easy += n

    def push_states(
        self,
        q36: np.ndarray | mx.array,
        v35: np.ndarray | mx.array,
        frame_idx: np.ndarray | mx.array,
        a_prev: np.ndarray | mx.array,
        obs_hist: np.ndarray | mx.array | None = None,
        *,
        is_hard: np.ndarray | mx.array | bool = False,
        clip_id: np.ndarray | mx.array | None = None,
        valid_mask: np.ndarray | mx.array | None = None,
        check_finite: bool = True,
    ) -> int:
        """Push a batch of real-physics states into the appropriate ring partition(s).

        Returns the number of valid states written.
        """
        q_c = _to_np(q36, np.float32)
        B = int(q_c.shape[0])
        if B == 0:
            return 0
        v_c = _to_np(v35, np.float32)
        pa_c = _to_np(a_prev, np.float32)
        f_c = _to_np(frame_idx, np.int32)
        c_c = np.full((B,), -1, dtype=np.int32) if clip_id is None else _to_np(clip_id, np.int32)
        h_c = _to_np(obs_hist) if obs_hist is not None else None

        if check_finite:
            valid = (
                np.all(np.isfinite(q_c), axis=-1)
                & np.all(np.isfinite(v_c), axis=-1)
                & np.all(np.isfinite(pa_c), axis=-1)
            )
            if valid_mask is not None:
                valid = valid & _to_np(valid_mask, bool)
        else:
            valid = np.ones((B,), dtype=bool) if valid_mask is None else _to_np(valid_mask, bool)

        if not np.any(valid):
            return 0

        if isinstance(is_hard, (bool, np.bool_)):
            idx = np.flatnonzero(valid)
            self._write_partition(
                hard=bool(is_hard),
                q=q_c[idx],
                v=v_c[idx],
                f=f_c[idx],
                pa=pa_c[idx],
                h=h_c[idx] if h_c is not None else None,
                c=c_c[idx],
            )
            return int(idx.size)

        hard_b = _to_np(is_hard, bool)
        idx_e = np.flatnonzero(valid & (~hard_b))
        idx_h = np.flatnonzero(valid & hard_b)
        if idx_e.size > 0:
            self._write_partition(
                hard=False,
                q=q_c[idx_e],
                v=v_c[idx_e],
                f=f_c[idx_e],
                pa=pa_c[idx_e],
                h=h_c[idx_e] if h_c is not None else None,
                c=c_c[idx_e],
            )
        if idx_h.size > 0:
            self._write_partition(
                hard=True,
                q=q_c[idx_h],
                v=v_c[idx_h],
                f=f_c[idx_h],
                pa=pa_c[idx_h],
                h=h_c[idx_h] if h_c is not None else None,
                c=c_c[idx_h],
            )
        return int(idx_e.size + idx_h.size)

    def sample_branch_starts(
        self,
        n_branch: int,
        hard_frac: float | None = None,
        *,
        obs_hist_dtype: Any = np.float16,
        as_mlx: bool = False,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Sample ``n_branch`` starting states mixing ``hard_frac`` hard + ``(1 - hard_frac)`` carried."""
        N = int(n_branch)
        if N <= 0:
            raise ValueError(f"n_branch must be > 0, got {N}")

        has_easy = self.easy_count > 0
        has_hard = self.hard_count > 0
        pool_ready = has_easy or has_hard
        hf = self._hard_frac_val if hard_frac is None else float(min(max(hard_frac, 0.0), 1.0))

        if not pool_ready:
            res: dict[str, Any] = {
                "q36": np.zeros((N, G1_NQ), dtype=np.float32),
                "v35": np.zeros((N, G1_NV), dtype=np.float32),
                "frame_idx": np.zeros((N,), dtype=np.int32),
                "a_prev": np.zeros((N, G1_NU), dtype=np.float32),
                "obs_hist": np.zeros((N, self.hist_len, self.proprio_dim), dtype=obs_hist_dtype),
                "is_hard": np.zeros((N,), dtype=bool),
                "clip_id": np.full((N,), -1, dtype=np.int32),
                "has_obs_hist": np.zeros((N,), dtype=bool),
                "valid": np.zeros((N,), dtype=bool),
            }
            if as_mlx:
                return {k: mx.array(v) for k, v in res.items()}
            return res

        gen = rng if rng is not None else self._rng
        want_hard = gen.random(N) < hf
        use_hard = (want_hard & has_hard) | ((not has_easy) and has_hard)

        idx_e = gen.integers(0, max(self.easy_count, 1), size=N, dtype=np.int64)
        idx_h = self.easy_capacity + gen.integers(0, max(self.hard_count, 1), size=N, dtype=np.int64)
        slot = np.where(use_hard, idx_h, idx_e)

        res = {
            "q36": self.q36[slot].astype(np.float32, copy=True),
            "v35": self.v35[slot].astype(np.float32, copy=True),
            "frame_idx": self.frame_idx[slot].astype(np.int32, copy=True),
            "a_prev": self.a_prev[slot].astype(np.float32, copy=True),
            "obs_hist": self.obs_hist[slot].astype(obs_hist_dtype, copy=True),
            "is_hard": self.is_hard[slot].copy(),
            "clip_id": self.clip_id[slot].astype(np.int32, copy=True),
            "has_obs_hist": self.has_obs_hist[slot].copy(),
            "valid": np.ones((N,), dtype=bool),
        }
        if as_mlx:
            return {k: mx.array(v) for k, v in res.items()}
        return res

    def stats(self) -> dict[str, int | float]:
        return {
            "easy_count": int(self.easy_count),
            "hard_count": int(self.hard_count),
            "total_count": int(self.easy_count + self.hard_count),
            "easy_capacity": int(self.easy_capacity),
            "hard_capacity": int(self.hard_capacity),
            "total_pushed_easy": int(self.total_pushed_easy),
            "total_pushed_hard": int(self.total_pushed_hard),
            "hard_frac": float(self._hard_frac_val),
            "memory_mb": round(self.memory_mb(), 2),
        }


class PreFailureTrail:
    """Per-env circular trail capturing exact ``[t_fail - lead_max .. t_fail - lead_min]`` states.

    Records pre-step ``(q36, v35, a_prev, frame_idx, clip_id, proprio_fp16)`` for ``num_envs``
    persistent online lanes. On termination (``term_k``), reconstructs exact episode-clamped
    ``obs_hist`` proprioception history and pushes ``samples_per_fail`` pre-failure states directly
    into ``OracleStatePool``'s ``hard`` partition.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        trail_len: int = 32,
        lead_min: int = 5,
        lead_max: int = 25,
        obs_hist: int = HIST,
        proprio_dim: int = PROPRIO_DIM,
        min_ep_len: int = 1,
        samples_per_fail: int = 1,
        vel_dtype: Any = np.float32,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if not (1 <= lead_min <= lead_max):
            raise ValueError(f"Require 1 <= lead_min <= lead_max, got ({lead_min}, {lead_max})")
        if obs_hist < 1 or proprio_dim < 1 or samples_per_fail < 1:
            raise ValueError("obs_hist, proprio_dim, samples_per_fail must be >= 1")

        req_len = max(int(trail_len), int(lead_max) + int(obs_hist))
        t_len = _next_pow2(req_len)
        self.num_envs = int(num_envs)
        self.trail_len = int(t_len)
        self.trail_mask = self.trail_len - 1
        self.lead_min = int(lead_min)
        self.lead_max = int(lead_max)
        self.obs_hist = int(obs_hist)
        self.proprio_dim = int(proprio_dim)
        self.min_ep_len = int(max(min_ep_len, 1))
        self.samples_per_fail = int(samples_per_fail)
        self.vel_dtype = np.dtype(vel_dtype)

        W, T = self.num_envs, self.trail_len
        self.q36 = np.zeros((W, T, G1_NQ), dtype=np.float32)
        self.v35 = np.zeros((W, T, G1_NV), dtype=self.vel_dtype)
        self.a_prev = np.zeros((W, T, G1_NU), dtype=self.vel_dtype)
        self.frame_idx = np.zeros((W, T), dtype=np.int32)
        self.clip_id = np.full((W, T), -1, dtype=np.int32)
        self.proprio = np.zeros((W, T, self.proprio_dim), dtype=np.float16)

        self.write_pos = np.zeros((W,), dtype=np.int32)
        self.ep_len = np.zeros((W,), dtype=np.int32)
        self._env_iota = np.arange(W, dtype=np.int64)

        # Lazy GPU-resident circular ring for `observe_rollout_mx` (zero [H, W, 930] CPU copies!)
        self._gpu_q: list[mx.array | None] = [None] * T
        self._gpu_v: list[mx.array | None] = [None] * T
        self._gpu_pa: list[mx.array | None] = [None] * T
        self._gpu_f: list[mx.array | None] = [None] * T
        self._gpu_clip: list[mx.array | None] = [None] * T
        self._gpu_prop: list[mx.array | None] = [None] * T
        self._gpu_head: int = 0

    def memory_bytes(self) -> int:
        arrs = (
            self.q36,
            self.v35,
            self.a_prev,
            self.frame_idx,
            self.clip_id,
            self.proprio,
            self.write_pos,
            self.ep_len,
        )
        return int(sum(a.nbytes for a in arrs))

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def reset(self, env_mask: np.ndarray | mx.array | None = None) -> None:
        if env_mask is None:
            self.ep_len.fill(0)
        else:
            self.ep_len[_to_np(env_mask, bool)] = 0

    def _write_step_impl(
        self,
        q_in: np.ndarray,
        v_in: np.ndarray,
        pa_in: np.ndarray,
        f_in: np.ndarray,
        prop_or_hist_in: np.ndarray | None,
        clip_id_in: np.ndarray | None,
        valid_mask: np.ndarray | None,
    ) -> None:
        fin = (
            np.all(np.isfinite(q_in) & (np.abs(q_in) < 1.0e38), axis=-1)
            & np.all(np.isfinite(v_in) & (np.abs(v_in) < 1.0e38), axis=-1)
            & np.all(np.isfinite(pa_in) & (np.abs(pa_in) < 1.0e38), axis=-1)
        )
        if valid_mask is not None:
            fin = fin & valid_mask

        bad_ids = np.flatnonzero(~fin)
        if bad_ids.size > 0:
            self.ep_len[bad_ids] = 0

        ok_ids = np.flatnonzero(fin)
        if ok_ids.size == 0:
            return

        slot = (self.write_pos[ok_ids] & self.trail_mask).astype(np.int64)
        self.q36[ok_ids, slot] = q_in[ok_ids]
        self.v35[ok_ids, slot] = v_in[ok_ids].astype(self.vel_dtype, copy=False)
        self.a_prev[ok_ids, slot] = pa_in[ok_ids].astype(self.vel_dtype, copy=False)
        self.frame_idx[ok_ids, slot] = f_in[ok_ids]
        if clip_id_in is not None:
            self.clip_id[ok_ids, slot] = clip_id_in[ok_ids]
        else:
            self.clip_id[ok_ids, slot] = -1

        if prop_or_hist_in is not None:
            p_slice = prop_or_hist_in[ok_ids, -1, :] if prop_or_hist_in.ndim == 3 else prop_or_hist_in[ok_ids]
            self.proprio[ok_ids, slot] = np.clip(p_slice.astype(np.float32, copy=False), -65000.0, 65000.0).astype(
                np.float16
            )

        self.write_pos[ok_ids] += 1
        self.ep_len[ok_ids] = np.minimum(self.ep_len[ok_ids] + 1, self.trail_len)

    def _capture_fail_impl(
        self,
        term_b: np.ndarray,
        pool: OracleStatePool,
        *,
        has_prop: bool,
        valid_env_mask: np.ndarray | None,
    ) -> int:
        valid_fail = term_b & (self.ep_len >= self.min_ep_len)
        if valid_env_mask is not None:
            valid_fail = valid_fail & valid_env_mask

        fail_ids = np.flatnonzero(valid_fail)
        if fail_ids.size == 0:
            return 0

        max_safe_d = self.trail_len - (self.obs_hist - 1)
        n_s = self.samples_per_fail
        span_total = max(self.lead_max - self.lead_min + 1, 1)

        wpos_f = self.write_pos[fail_ids].astype(np.int64)
        elen_f = self.ep_len[fail_ids].astype(np.int64)
        ep_start_f = wpos_f - elen_f
        avail_hi = np.clip(elen_f, 1, max_safe_d)
        lags = np.arange(self.obs_hist - 1, -1, -1, dtype=np.int64)  # [H_obs-1, ..., 0]

        total_pushed = 0
        for s_i in range(n_s):
            sub_lo = self.lead_min + (s_i * span_total) // n_s
            sub_hi = max(self.lead_min + ((s_i + 1) * span_total) // n_s - 1, sub_lo)
            salt = int((s_i + 1) * 0x9E3779B1) & 0xFFFFFFFF

            hi_d = np.maximum(np.minimum(avail_hi, sub_hi), 1)
            lo_d = np.maximum(np.minimum(hi_d, sub_lo), 1)
            span = hi_d - lo_d + 1

            # Deterministic 32-bit hash matching MimicDuo Triton kernel
            u = ((fail_ids.astype(np.uint64) * np.uint64(747796405) + wpos_f.astype(np.uint64) * np.uint64(2891336453) + np.uint64(salt)) & np.uint64(0xFFFFFFFF))
            u = (((u >> np.uint64(16)) ^ u) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
            u = (((u >> np.uint64(16)) ^ u) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
            u = ((u >> np.uint64(16)) ^ u) & np.uint64(0xFFFFFFFF)
            lead_d = lo_d + (u.astype(np.int64) % span)

            t_pick = wpos_f - lead_d
            t_slot = (t_pick & self.trail_mask).astype(np.int64)

            q_out = self.q36[fail_ids, t_slot]
            v_out = self.v35[fail_ids, t_slot].astype(np.float32, copy=False)
            pa_out = self.a_prev[fail_ids, t_slot].astype(np.float32, copy=False)
            f_out = self.frame_idx[fail_ids, t_slot]
            c_out = self.clip_id[fail_ids, t_slot]

            if has_prop:
                t_j = np.maximum(t_pick[:, None] - lags[None, :], ep_start_f[:, None])
                slot_j = (t_j & self.trail_mask).astype(np.int64)
                hist_rec = self.proprio[fail_ids[:, None], slot_j]  # [N_fail, obs_hist, proprio_dim]
            else:
                hist_rec = None

            total_pushed += pool.push_states(
                q_out,
                v_out,
                f_out,
                pa_out,
                hist_rec,
                is_hard=True,
                clip_id=c_out,
                check_finite=False,
            )
        return total_pushed

    def step_record_and_capture(
        self,
        q_pre: np.ndarray | mx.array,
        v_pre: np.ndarray | mx.array,
        a_prev_pre: np.ndarray | mx.array,
        frame_pre: np.ndarray | mx.array,
        term_k: np.ndarray | mx.array,
        done_k: np.ndarray | mx.array,
        pool: OracleStatePool,
        *,
        prop_or_hist_pre: np.ndarray | mx.array | None = None,
        clip_id_pre: np.ndarray | mx.array | None = None,
        valid_env_mask: np.ndarray | mx.array | None = None,
    ) -> int:
        """Record pre-step state ``s_k``, capture pre-failure states on ``term_k``, reset ``ep_len`` on ``done_k``."""
        q_np = _to_np(q_pre, np.float32)
        if int(q_np.shape[0]) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} envs, got {int(q_np.shape[0])}")
        v_np = _to_np(v_pre, np.float32)
        pa_np = _to_np(a_prev_pre, np.float32)
        f_np = _to_np(frame_pre, np.int32)
        prop_np = _to_np(prop_or_hist_pre) if prop_or_hist_pre is not None else None
        clip_np = _to_np(clip_id_pre, np.int32) if clip_id_pre is not None else None
        vmask_np = _to_np(valid_env_mask, bool) if valid_env_mask is not None else None
        term_np = _to_np(term_k, bool)
        done_np = _to_np(done_k, bool)

        self._write_step_impl(q_np, v_np, pa_np, f_np, prop_np, clip_np, vmask_np)
        pushed = self._capture_fail_impl(term_np, pool, has_prop=(prop_np is not None), valid_env_mask=vmask_np)
        self.ep_len[done_np] = 0
        return pushed

    def step_capture_then_record_post(
        self,
        q_post: np.ndarray | mx.array,
        v_post: np.ndarray | mx.array,
        a_prev_post: np.ndarray | mx.array,
        frame_post: np.ndarray | mx.array,
        term_k: np.ndarray | mx.array,
        done_k: np.ndarray | mx.array,
        pool: OracleStatePool,
        *,
        prop_or_hist_post: np.ndarray | mx.array | None = None,
        clip_id_post: np.ndarray | mx.array | None = None,
        valid_env_mask: np.ndarray | mx.array | None = None,
    ) -> int:
        """Fallback step when only post-step states are available."""
        q_np = _to_np(q_post, np.float32)
        if int(q_np.shape[0]) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} envs, got {int(q_np.shape[0])}")
        v_np = _to_np(v_post, np.float32)
        pa_np = _to_np(a_prev_post, np.float32)
        f_np = _to_np(frame_post, np.int32)
        prop_np = _to_np(prop_or_hist_post) if prop_or_hist_post is not None else None
        clip_np = _to_np(clip_id_post, np.int32) if clip_id_post is not None else None
        vmask_np = _to_np(valid_env_mask, bool) if valid_env_mask is not None else None
        term_np = _to_np(term_k, bool)
        done_np = _to_np(done_k, bool)

        pushed = self._capture_fail_impl(term_np, pool, has_prop=(prop_np is not None), valid_env_mask=vmask_np)
        self.ep_len[done_np] = 0
        alive = (~done_np) & (~term_np)
        if vmask_np is not None:
            alive = alive & vmask_np
        self._write_step_impl(q_np, v_np, pa_np, f_np, prop_np, clip_np, alive)
        return pushed

    def observe_rollout(
        self,
        q_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        v_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        a_prev_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        frame_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        term_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        done_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        pool: OracleStatePool,
        *,
        prop_or_hist_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        clip_id_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        valid_env_mask: np.ndarray | mx.array | None = None,
    ) -> int:
        H = len(q_pre_h) if isinstance(q_pre_h, Sequence) and not isinstance(q_pre_h, (np.ndarray, mx.array)) else int(q_pre_h.shape[0])
        total = 0
        for k in range(H):
            total += self.step_record_and_capture(
                q_pre_h[k],
                v_pre_h[k],
                a_prev_pre_h[k],
                frame_pre_h[k],
                term_h[k],
                done_h[k],
                pool,
                prop_or_hist_pre=prop_or_hist_pre_h[k] if prop_or_hist_pre_h is not None else None,
                clip_id_pre=clip_id_h[k] if clip_id_h is not None else None,
                valid_env_mask=valid_env_mask,
            )
        return total

    def observe_rollout_mx(
        self,
        q_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        v_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        a_prev_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        frame_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        term_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        done_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        pool: OracleStatePool,
        *,
        prop_or_hist_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        clip_id_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        bones_lib: Any | None = None,
        valid_env_mask: np.ndarray | mx.array | None = None,
        _extra_eval: Sequence[mx.array] | None = None,
    ) -> int:
        """GPU-resident rollout trail update: keeps the ring on MLX GPU and ONLY reads back failing slots.

        Avoids copying ``[H, W, obs_hist * 93]`` to CPU NumPy every iteration (>100x copy reduction!).
        """
        W = self.num_envs
        q_hw = _as_hw_mx_slice(q_pre_h, W, dtype=mx.float32)
        v_hw = _as_hw_mx_slice(v_pre_h, W, dtype=mx.float32)
        pa_hw = _as_hw_mx_slice(a_prev_pre_h, W, dtype=mx.float32)
        f_hw = _as_hw_mx_slice(frame_pre_h, W, dtype=mx.int32)
        term_hw = _as_hw_mx_slice(term_h, W, dtype=mx.bool_)
        done_hw = _as_hw_mx_slice(done_h, W, dtype=mx.bool_)
        if (
            q_hw is None or v_hw is None or pa_hw is None
            or f_hw is None or term_hw is None or done_hw is None
        ):
            return 0
        H = int(q_hw.shape[0])
        if H == 0:
            return 0

        prop_hw = _extract_last_proprio_hw_mx(prop_or_hist_pre_h, W, self.proprio_dim)
        clip_hw = _as_hw_mx_slice(clip_id_h, W, dtype=mx.int32)

        # Compute per-(step, env) finiteness on GPU in one compiled fused Metal kernel
        fin_hw = _fin_check_hw_mx(q_hw, v_hw, pa_hw)

        # Evaluate compact GPU ring tensors + ONLY lightweight [H, W] bool flags to CPU (~95 KB!)
        eval_items: list[mx.array] = [q_hw, v_hw, pa_hw, f_hw, fin_hw, term_hw, done_hw]
        if prop_hw is not None:
            eval_items.append(prop_hw)
        if clip_hw is not None:
            eval_items.append(clip_hw)
        if _extra_eval:
            eval_items.extend(_extra_eval)
        mx.eval(*eval_items)

        fin_np = np.asarray(fin_hw, dtype=bool)
        term_np = np.asarray(term_hw, dtype=bool)
        done_np = np.asarray(done_hw, dtype=bool)
        self._last_mx_f_hw = f_hw
        self._last_mx_term_np = term_np
        self._last_mx_done_np = done_np
        vmask_np = _to_np(valid_env_mask, bool) if valid_env_mask is not None else None

        max_safe_d = self.trail_len - (self.obs_hist - 1)
        n_s = self.samples_per_fail
        span_total = max(self.lead_max - self.lead_min + 1, 1)
        lags = np.arange(self.obs_hist - 1, -1, -1, dtype=np.int64)
        has_prop = prop_hw is not None
        has_clip = clip_hw is not None

        pick_envs_list: list[np.ndarray] = []
        pick_slots_list: list[np.ndarray] = []
        pick_hist_slots_list: list[np.ndarray] = []

        for k in range(H):
            slot_k = self._gpu_head & self.trail_mask
            self._gpu_q[slot_k] = q_hw[k]
            self._gpu_v[slot_k] = v_hw[k]
            self._gpu_pa[slot_k] = pa_hw[k]
            self._gpu_f[slot_k] = f_hw[k]
            self._gpu_clip[slot_k] = clip_hw[k] if has_clip else None
            self._gpu_prop[slot_k] = prop_hw[k] if has_prop else None
            self._gpu_head += 1

            fin_k = fin_np[k] if vmask_np is None else (fin_np[k] & vmask_np)
            bad_ids = np.flatnonzero(~fin_k)
            if bad_ids.size > 0:
                self.ep_len[bad_ids] = 0
            ok_ids = np.flatnonzero(fin_k)
            if ok_ids.size > 0:
                self.write_pos[ok_ids] += 1
                self.ep_len[ok_ids] = np.minimum(self.ep_len[ok_ids] + 1, self.trail_len)

            valid_fail = term_np[k] & (self.ep_len >= self.min_ep_len)
            if vmask_np is not None:
                valid_fail = valid_fail & vmask_np

            fail_ids = np.flatnonzero(valid_fail)
            if fail_ids.size > 0:
                wpos_f = self.write_pos[fail_ids].astype(np.int64)
                elen_f = self.ep_len[fail_ids].astype(np.int64)
                head_now = int(self._gpu_head)
                ep_start_head = head_now - elen_f
                avail_hi = np.clip(elen_f, 1, max_safe_d)

                for s_i in range(n_s):
                    sub_lo = self.lead_min + (s_i * span_total) // n_s
                    sub_hi = max(self.lead_min + ((s_i + 1) * span_total) // n_s - 1, sub_lo)
                    salt = int((s_i + 1) * 0x9E3779B1) & 0xFFFFFFFF

                    hi_d = np.maximum(np.minimum(avail_hi, sub_hi), 1)
                    lo_d = np.maximum(np.minimum(hi_d, sub_lo), 1)
                    span = hi_d - lo_d + 1

                    # Exact deterministic 32-bit hash matching `_capture_fail_impl`
                    u = (
                        (
                            fail_ids.astype(np.uint64) * np.uint64(747796405)
                            + wpos_f.astype(np.uint64) * np.uint64(2891336453)
                            + np.uint64(salt)
                        )
                        & np.uint64(0xFFFFFFFF)
                    )
                    u = (((u >> np.uint64(16)) ^ u) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
                    u = (((u >> np.uint64(16)) ^ u) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
                    u = ((u >> np.uint64(16)) ^ u) & np.uint64(0xFFFFFFFF)
                    lead_d = lo_d + (u.astype(np.int64) % span)

                    t_pick_head = head_now - lead_d
                    t_slot = (t_pick_head & self.trail_mask).astype(np.int64)
                    pick_envs_list.append(fail_ids)
                    pick_slots_list.append(t_slot)
                    if has_prop:
                        t_j = np.maximum(t_pick_head[:, None] - lags[None, :], ep_start_head[:, None])
                        pick_hist_slots_list.append((t_j & self.trail_mask).astype(np.int64))

            self.ep_len[done_np[k]] = 0

        if not pick_envs_list:
            return 0

        all_envs = np.concatenate(pick_envs_list, axis=0)
        all_slots = np.concatenate(pick_slots_list, axis=0)
        envs_mx = mx.array(all_envs, dtype=mx.int32)

        # Gather ONLY the tiny subset of failing rows from referenced GPU ring slots!
        u_slots, u_inv = np.unique(all_slots, return_inverse=True)
        u_inv_mx = mx.array(u_inv, dtype=mx.int32)
        q_stack = mx.stack([self._gpu_q[int(s)] for s in u_slots], axis=0)  # type: ignore[arg-type]
        v_stack = mx.stack([self._gpu_v[int(s)] for s in u_slots], axis=0)  # type: ignore[arg-type]
        pa_stack = mx.stack([self._gpu_pa[int(s)] for s in u_slots], axis=0)  # type: ignore[arg-type]
        f_stack = mx.stack([self._gpu_f[int(s)] for s in u_slots], axis=0)  # type: ignore[arg-type]

        q_g = q_stack[u_inv_mx, envs_mx]
        v_g = v_stack[u_inv_mx, envs_mx]
        pa_g = pa_stack[u_inv_mx, envs_mx]
        f_g = f_stack[u_inv_mx, envs_mx]

        g_eval: list[mx.array] = [q_g, v_g, pa_g, f_g]
        c_g: mx.array | None = None
        if has_clip and all(self._gpu_clip[int(s)] is not None for s in u_slots):
            c_stack = mx.stack([self._gpu_clip[int(s)] for s in u_slots], axis=0)  # type: ignore[arg-type]
            c_g = c_stack[u_inv_mx, envs_mx]
            g_eval.append(c_g)

        h_g: mx.array | None = None
        if has_prop and pick_hist_slots_list:
            all_h_slots = np.concatenate(pick_hist_slots_list, axis=0)  # [N_fail, obs_hist]
            u_hs, u_h_inv = np.unique(all_h_slots, return_inverse=True)
            if all(self._gpu_prop[int(s)] is not None for s in u_hs):
                p_stack = mx.stack([self._gpu_prop[int(s)] for s in u_hs], axis=0)  # type: ignore[arg-type]
                h_inv_mx = mx.array(u_h_inv.reshape(all_h_slots.shape), dtype=mx.int32)
                h_g = p_stack[h_inv_mx, envs_mx[:, None]].astype(mx.float16)
                g_eval.append(h_g)

        mx.eval(*g_eval)

        q_out = np.asarray(q_g, dtype=np.float32)
        v_out = np.asarray(v_g, dtype=np.float32)
        pa_out = np.asarray(pa_g, dtype=np.float32)
        f_out = np.asarray(f_g, dtype=np.int32)
        if c_g is not None:
            c_out: np.ndarray | None = np.asarray(c_g, dtype=np.int32)
        elif bones_lib is not None:
            c_out = bones_lib.clip_id_i32_np[f_out]
        else:
            c_out = None
        hist_out = np.asarray(h_g, dtype=np.float16) if h_g is not None else None

        return pool.push_states(
            q_out,
            v_out,
            f_out,
            pa_out,
            hist_out,
            is_hard=True,
            clip_id=c_out,
            check_finite=False,
        )


class OracleBranchManager:
    """Hybrid ``W_online + W_branch`` Oracle-WM Branching Orchestrator (frozen ``branch_frac=0.35``).

    - Online lanes ``[0 .. w_online - 1]`` run persistent continuous rollouts feeding ``OracleStatePool``
      with both carried states (bin transitions + strided) and pre-failure window states via ``PreFailureTrail``.
    - Branch lanes ``[branch_start .. branch_start + w_branch - 1]`` branch fresh every iteration from
      ``OracleStatePool`` mixing ``oracle_hard_frac: 0.50 -> 0.65``.
    """

    def __init__(
        self,
        total_envs: int,
        w_online: int | None = None,
        *,
        branch_frac: float = 0.35,
        branch_start: int | None = None,
        branch_count: int | None = None,
        pool: OracleStatePool | None = None,
        capacity: int = 65536,
        obs_hist: int = HIST,
        proprio_dim: int = PROPRIO_DIM,
        hard_capacity_frac: float = 0.5,
        hard_frac: float = 0.50,
        hard_frac_end: float | None = 0.65,
        lead_min: int = 5,
        lead_max: int = 25,
        trail_len: int = 32,
        samples_per_fail: int = 1,
        carry_stride_prob: float = 0.25,
        branch_clean_physics: bool = True,
        vel_dtype: Any = np.float32,
        seed: int = 0,
    ) -> None:
        if total_envs < 1:
            raise ValueError(f"total_envs must be >= 1, got {total_envs}")
        self.total_envs = int(total_envs)
        self.branch_frac = float(min(max(branch_frac, 0.0), 1.0))

        if w_online is None:
            w_br_auto = int(round(self.total_envs * self.branch_frac))
            w_online = self.total_envs - w_br_auto
        self.w_online = int(w_online)
        if not (0 <= self.w_online <= self.total_envs):
            raise ValueError(f"w_online={self.w_online} must be in [0, {self.total_envs}]")

        self.branch_start = self.w_online if branch_start is None else int(branch_start)
        self.w_branch = (
            int(self.total_envs - self.branch_start) if branch_count is None else int(branch_count)
        )
        if self.branch_start < self.w_online:
            raise ValueError(f"branch_start={self.branch_start} must be >= w_online={self.w_online}")
        if self.w_branch < 0 or (self.branch_start + self.w_branch) > self.total_envs:
            raise ValueError(
                f"branch range [{self.branch_start}, {self.branch_start + self.w_branch}) "
                f"exceeds total_envs={self.total_envs}"
            )

        self.obs_hist = int(obs_hist)
        self.proprio_dim = int(proprio_dim)
        self.carry_stride_prob = float(min(max(carry_stride_prob, 0.0), 1.0))
        self.branch_clean_physics = bool(branch_clean_physics)
        self.hard_frac_init = float(min(max(hard_frac, 0.0), 1.0))
        self.hard_frac_end = (
            self.hard_frac_init if hard_frac_end is None else float(min(max(hard_frac_end, 0.0), 1.0))
        )
        self._rng = np.random.default_rng(int(seed) + 17)

        if pool is not None:
            self.pool = pool
            self._owns_pool = False
            if self.pool.hist_len != self.obs_hist or self.pool.proprio_dim != self.proprio_dim:
                raise ValueError(
                    f"Provided pool (obs_hist={self.pool.hist_len}, proprio_dim={self.pool.proprio_dim}) "
                    f"!= manager (obs_hist={self.obs_hist}, proprio_dim={self.proprio_dim})"
                )
        else:
            self.pool = OracleStatePool(
                capacity=capacity,
                obs_hist=obs_hist,
                proprio_dim=proprio_dim,
                hard_capacity_frac=hard_capacity_frac,
                default_hard_frac=self.hard_frac_init,
                vel_dtype=vel_dtype,
                seed=seed,
            )
            self._owns_pool = True

        self.trail: PreFailureTrail | None = (
            PreFailureTrail(
                self.w_online,
                trail_len=trail_len,
                lead_min=lead_min,
                lead_max=lead_max,
                obs_hist=obs_hist,
                proprio_dim=proprio_dim,
                samples_per_fail=samples_per_fail,
                vel_dtype=vel_dtype,
            )
            if self.w_online > 0
            else None
        )

        self.online_slice = slice(0, self.w_online)
        self.branch_slice = slice(self.branch_start, self.branch_start + self.w_branch)
        lanes = np.arange(self.total_envs, dtype=np.int64)
        self.online_mask = lanes < self.w_online
        self.branch_mask = (lanes >= self.branch_start) & (lanes < self.branch_start + self.w_branch)

        # Last injected branch batch cached for restore_branch_obs_hist_inplace
        self._last_br_valid: np.ndarray = np.zeros((0,), dtype=bool)
        self._last_br_has_hist: np.ndarray = np.zeros((0,), dtype=bool)
        self._last_br_hist_f16: np.ndarray = np.zeros((0, self.obs_hist, self.proprio_dim), dtype=np.float16)

    def memory_bytes(self) -> int:
        total = self.pool.memory_bytes()
        if self.trail is not None:
            total += self.trail.memory_bytes()
        return total

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    def update_schedule(
        self,
        *,
        progress: float | None = None,
        wall_s: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
        stage2_start_frac: float = 0.5,
        stage2_start_s: float | None = None,
        stage2_start_iter: int = 3000,
        stage2_ramp_iters: int = 1400,
        total_wall_s: float | None = None,
    ) -> float:
        """Linearly anneal ``hard_frac`` (frozen recipe: ``0.50 -> 0.65`` over iters ``3000..4400``)."""
        alpha = 0.0
        if current_iter is not None and stage2_start_iter >= 0:
            if int(current_iter) >= stage2_start_iter:
                ramp_i = (
                    int(stage2_ramp_iters)
                    if int(stage2_ramp_iters) > 0
                    else max(int((total_iters or 1) - stage2_start_iter), 1)
                )
                alpha = (
                    1.0
                    if ramp_i <= 0
                    else min(max(float(int(current_iter) - stage2_start_iter) / float(ramp_i), 0.0), 1.0)
                )
        elif wall_s is not None and stage2_start_s is not None:
            if wall_s >= stage2_start_s:
                ramp = (total_wall_s - stage2_start_s) if total_wall_s is not None else max(stage2_start_s, 0.0)
                alpha = 1.0 if ramp <= 0.0 else min(max((wall_s - stage2_start_s) / ramp, 0.0), 1.0)
        else:
            p = progress
            if p is None and wall_s is not None and total_wall_s is not None and total_wall_s > 0.0:
                p = wall_s / total_wall_s
            elif p is None and current_iter is not None and total_iters is not None and total_iters > 0:
                p = float(current_iter) / float(total_iters)
            if p is not None and p >= stage2_start_frac:
                denom = max(1.0 - stage2_start_frac, 0.0)
                alpha = 1.0 if denom <= 0.0 else min(max((p - stage2_start_frac) / denom, 0.0), 1.0)

        cur_hf = self.hard_frac_init + alpha * (self.hard_frac_end - self.hard_frac_init)
        self.pool.set_hard_frac(cur_hf)
        return cur_hf

    def inject_branch_starts_inplace(
        self,
        q_0: np.ndarray,
        v_0: np.ndarray,
        ws_0: np.ndarray,
        pa_0: np.ndarray,
        frame_0: np.ndarray,
        *,
        ep_0: np.ndarray | None = None,
        fresh_0: np.ndarray | None = None,
        hist_0: np.ndarray | None = None,
        fric_0: np.ndarray | None = None,
        enc_0: np.ndarray | None = None,
        com_0: np.ndarray | None = None,
        hard_frac: float | None = None,
        start_idx: int | None = None,
        count: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Inject fresh Oracle-WM branch starts into ``[start_idx : start_idx + count]`` in-place (NumPy).

        Defaults to ``[branch_start : branch_start + w_branch]``. No-op when the pool is empty.
        Returns ``[count]`` bool mask indicating which branch lanes were overwritten.
        """
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        if n_br <= 0:
            self._last_br_valid = np.zeros((0,), dtype=bool)
            self._last_br_has_hist = np.zeros((0,), dtype=bool)
            self._last_br_hist_f16 = np.zeros((0, self.obs_hist, self.proprio_dim), dtype=np.float16)
            return self._last_br_valid

        br = self.pool.sample_branch_starts(n_br, hard_frac=hard_frac, as_mlx=False, rng=rng)
        v1 = br["valid"]
        self._last_br_valid = v1.copy()
        self._last_br_has_hist = br["has_obs_hist"].copy()
        self._last_br_hist_f16 = br["obs_hist"].copy()

        if not np.any(v1):
            return v1

        sl = slice(s_idx, s_idx + n_br)
        v2 = v1[:, None]
        q_0[sl] = np.where(v2, br["q36"], q_0[sl])
        v_0[sl] = np.where(v2, br["v35"], v_0[sl])
        ws_0[sl] = np.where(v2, 0.0, ws_0[sl])
        pa_0[sl] = np.where(v2, br["a_prev"], pa_0[sl])
        frame_0[sl] = np.where(v1, br["frame_idx"], frame_0[sl])

        if ep_0 is not None:
            ep_0[sl] = np.where(v1, 0, ep_0[sl])
        if fresh_0 is not None:
            # Carried / pre-failure states have real a_prev -> is_fresh = 0
            fresh_0[sl] = np.where(v1, 0, fresh_0[sl])
        if hist_0 is not None:
            use_h = (v1 & br["has_obs_hist"])[:, None, None]
            hist_0[sl] = np.where(use_h, br["obs_hist"].astype(hist_0.dtype, copy=False), hist_0[sl])
        if self.branch_clean_physics:
            if fric_0 is not None:
                fric_0[sl] = np.where(v1, 1.0, fric_0[sl])
            if enc_0 is not None:
                enc_0[sl] = np.where(v2, 0.0, enc_0[sl])
            if com_0 is not None:
                com_0[sl] = np.where(v2, 0.0, com_0[sl])

        return v1

    def inject_branch_starts_mx(
        self,
        q_0: mx.array,
        v_0: mx.array,
        ws_0: mx.array,
        pa_0: mx.array,
        frame_0: mx.array,
        *,
        ep_0: mx.array | None = None,
        fresh_0: mx.array | None = None,
        hist_0: mx.array | None = None,
        fric_0: mx.array | None = None,
        enc_0: mx.array | None = None,
        com_0: mx.array | None = None,
        hard_frac: float | None = None,
        start_idx: int | None = None,
        count: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[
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
        """Splice ``count`` sampled pool rows directly onto MLX GPU arrays without touching online lanes.

        Gathers only the ``count`` (e.g. 717) sampled pool rows into MLX arrays and splices them into
        ``[start_idx : start_idx + count]`` on GPU. Accepts ``hist_0`` in 2D flat ``[W, obs_hist*93]``
        or 3D ``[W, obs_hist, 93]`` layout.
        Returns ``(q_0, v_0, ws_0, pa_0, frame_0, ep_0, fresh_0, hist_0, fric_0, enc_0, com_0, valid_br_mx)``.
        """
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        W = int(q_0.shape[0])
        if n_br <= 0:
            self._last_br_valid = np.zeros((0,), dtype=bool)
            self._last_br_has_hist = np.zeros((0,), dtype=bool)
            self._last_br_hist_f16 = np.zeros((0, self.obs_hist, self.proprio_dim), dtype=np.float16)
            return (
                q_0, v_0, ws_0, pa_0, frame_0,
                ep_0, fresh_0, hist_0, fric_0, enc_0, com_0,
                mx.zeros((0,), dtype=mx.bool_),
            )

        br = self.pool.sample_branch_starts(n_br, hard_frac=hard_frac, as_mlx=False, rng=rng)
        v1 = br["valid"]
        self._last_br_valid = v1.copy()
        self._last_br_has_hist = br["has_obs_hist"].copy()
        self._last_br_hist_f16 = br["obs_hist"].copy()

        if not np.any(v1):
            return (
                q_0, v_0, ws_0, pa_0, frame_0,
                ep_0, fresh_0, hist_0, fric_0, enc_0, com_0,
                mx.zeros((n_br,), dtype=mx.bool_),
            )

        e_idx = s_idx + n_br
        v1_mx = mx.array(v1, dtype=mx.bool_)
        v2_mx = v1_mx[:, None]

        def _splice_where(dst: mx.array, cond: mx.array, src_val: mx.array) -> mx.array:
            sl_old = dst[s_idx:e_idx]
            s_cast = src_val.astype(dst.dtype) if src_val.dtype != dst.dtype else src_val
            sl_new = mx.where(cond, s_cast, sl_old)
            parts: list[mx.array] = []
            if s_idx > 0:
                parts.append(dst[:s_idx])
            parts.append(sl_new)
            if e_idx < W:
                parts.append(dst[e_idx:])
            return mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

        out_q = _splice_where(q_0, v2_mx, mx.array(br["q36"], dtype=mx.float32))
        out_v = _splice_where(v_0, v2_mx, mx.array(br["v35"], dtype=mx.float32))
        out_ws = _splice_where(ws_0, v2_mx, mx.array(0.0, dtype=ws_0.dtype))
        out_pa = _splice_where(pa_0, v2_mx, mx.array(br["a_prev"], dtype=mx.float32))
        out_f = _splice_where(frame_0, v1_mx, mx.array(br["frame_idx"], dtype=mx.int32))

        out_ep = _splice_where(ep_0, v1_mx, mx.array(0, dtype=ep_0.dtype)) if ep_0 is not None else None
        out_fresh = _splice_where(fresh_0, v1_mx, mx.array(0, dtype=fresh_0.dtype)) if fresh_0 is not None else None

        out_hist = hist_0
        if hist_0 is not None:
            use_h = v1 & br["has_obs_hist"]
            if np.any(use_h):
                h_br_mx = mx.array(br["obs_hist"].astype(np.float32, copy=False), dtype=hist_0.dtype)
                if hist_0.ndim == 2:
                    h_br_mx = h_br_mx.reshape(n_br, self.obs_hist * self.proprio_dim)
                    cond_h = mx.array(use_h, dtype=mx.bool_)[:, None]
                else:
                    cond_h = mx.array(use_h, dtype=mx.bool_)[:, None, None]
                out_hist = _splice_where(hist_0, cond_h, h_br_mx)

        out_fric = fric_0
        out_enc = enc_0
        out_com = com_0
        if self.branch_clean_physics:
            if fric_0 is not None:
                out_fric = _splice_where(fric_0, v1_mx, mx.array(1.0, dtype=fric_0.dtype))
            if enc_0 is not None:
                out_enc = _splice_where(enc_0, v2_mx, mx.array(0.0, dtype=enc_0.dtype))
            if com_0 is not None:
                out_com = _splice_where(com_0, v2_mx, mx.array(0.0, dtype=com_0.dtype))

        return (
            out_q, out_v, out_ws, out_pa, out_f,
            out_ep, out_fresh, out_hist, out_fric, out_enc, out_com,
            v1_mx,
        )

    def restore_branch_obs_hist_mx(
        self,
        hist_0: mx.array,
        aobs_0: mx.array | None = None,
        *,
        start_idx: int | None = None,
        count: int | None = None,
        valid_mask_override: np.ndarray | mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """GPU-direct companion to ``restore_branch_obs_hist_inplace`` returning ``(hist_0, aobs_0)``."""
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        if n_br <= 0:
            return hist_0, aobs_0
        if n_br > self._last_br_valid.shape[0]:
            raise ValueError(f"count={n_br} exceeds last injected branch count {self._last_br_valid.shape[0]}")

        base_v = (
            self._last_br_valid[:n_br]
            if valid_mask_override is None
            else _to_np(valid_mask_override, bool)[:n_br]
        )
        use_h = base_v & self._last_br_has_hist[:n_br]
        if not np.any(use_h):
            return hist_0, aobs_0

        W = int(hist_0.shape[0])
        e_idx = s_idx + n_br
        h_off = self.obs_hist * self.proprio_dim
        h_f32_mx = mx.array(self._last_br_hist_f16[:n_br].astype(np.float32, copy=False), dtype=mx.float32)
        use_h_mx = mx.array(use_h, dtype=mx.bool_)

        h_cast = h_f32_mx.astype(hist_0.dtype)
        if hist_0.ndim == 2:
            h_cast = h_cast.reshape(n_br, h_off)
            h_sl = mx.where(use_h_mx[:, None], h_cast, hist_0[s_idx:e_idx])
        else:
            h_sl = mx.where(use_h_mx[:, None, None], h_cast, hist_0[s_idx:e_idx])
        parts_h: list[mx.array] = []
        if s_idx > 0:
            parts_h.append(hist_0[:s_idx])
        parts_h.append(h_sl)
        if e_idx < W:
            parts_h.append(hist_0[e_idx:])
        out_hist = mx.concatenate(parts_h, axis=0) if len(parts_h) > 1 else parts_h[0]

        out_aobs = aobs_0
        if aobs_0 is not None:
            ao_h_cast = h_f32_mx.astype(aobs_0.dtype).reshape(n_br, h_off)
            ao_sl_old = aobs_0[s_idx:e_idx]
            ao_head = mx.where(use_h_mx[:, None], ao_h_cast, ao_sl_old[:, :h_off])
            ao_sl_new = (
                mx.concatenate([ao_head, ao_sl_old[:, h_off:]], axis=-1)
                if int(aobs_0.shape[1]) > h_off
                else ao_head
            )
            parts_a: list[mx.array] = []
            if s_idx > 0:
                parts_a.append(aobs_0[:s_idx])
            parts_a.append(ao_sl_new)
            if e_idx < W:
                parts_a.append(aobs_0[e_idx:])
            out_aobs = mx.concatenate(parts_a, axis=0) if len(parts_a) > 1 else parts_a[0]

        return out_hist, out_aobs

    def restore_branch_obs_hist_inplace(
        self,
        hist_0: np.ndarray,
        aobs_0: np.ndarray | None = None,
        *,
        start_idx: int | None = None,
        count: int | None = None,
        valid_mask_override: np.ndarray | None = None,
    ) -> None:
        """Restore true multi-frame ``obs_hist`` onto branch lanes after recomputing step-0 observations."""
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        if n_br <= 0:
            return
        if n_br > self._last_br_valid.shape[0]:
            raise ValueError(f"count={n_br} exceeds last injected branch count {self._last_br_valid.shape[0]}")

        sl = slice(s_idx, s_idx + n_br)
        base_v = self._last_br_valid[:n_br] if valid_mask_override is None else np.asarray(valid_mask_override[:n_br], dtype=bool)
        use_h = base_v & self._last_br_has_hist[:n_br]
        if not np.any(use_h):
            return

        h_off = self.obs_hist * self.proprio_dim
        h_cast = self._last_br_hist_f16[:n_br].astype(hist_0.dtype, copy=False)
        hist_0[sl] = np.where(use_h[:, None, None], h_cast, hist_0[sl])
        if aobs_0 is not None:
            aobs_0[sl, :h_off] = np.where(
                use_h[:, None],
                h_cast.astype(aobs_0.dtype, copy=False).reshape(n_br, h_off),
                aobs_0[sl, :h_off],
            )

    def observe_online_rollout(
        self,
        q_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        v_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        pa_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        frame_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        term_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        done_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        *,
        hist_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        prop_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        clip_id_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        frame_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        q_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        v_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        pa_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        hist_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        bones_lib: Any | None = None,
        env_from_start_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
    ) -> dict[str, int]:
        """Feed online lanes ``[0..w_online-1]`` into ``PreFailureTrail`` (hard) + carried capture (easy).

        Accepts ``[H, W_total, ...]`` or ``[H, W_online, ...]`` and slices ``[:w_online]`` so branch
        lanes never pollute the pool.
        """
        if self.w_online <= 0 or self.trail is None:
            return {"hard_pushed": 0, "easy_pushed": 0}

        q_pre_arr = _as_hw_np(q_pre_h, np.float32)
        v_pre_arr = _as_hw_np(v_pre_h, np.float32)
        pa_pre_arr = _as_hw_np(pa_pre_h, np.float32)
        f_pre_arr = _as_hw_np(frame_pre_h, np.int32)
        term_arr = _as_hw_np(term_h, bool)
        done_arr = _as_hw_np(done_h, bool)
        assert (
            q_pre_arr is not None
            and v_pre_arr is not None
            and pa_pre_arr is not None
            and f_pre_arr is not None
            and term_arr is not None
            and done_arr is not None
        )

        H = int(q_pre_arr.shape[0])
        if H == 0:
            return {"hard_pushed": 0, "easy_pushed": 0}
        W_on = self.w_online

        hist_pre_arr = _as_hw_np(hist_pre_h)
        prop_pre_arr = _as_hw_np(prop_pre_h)
        clip_arr = _as_hw_np(clip_id_h, np.int32)
        efs_arr = _as_hw_np(env_from_start_h, bool)

        hard_pushed = 0
        easy_pushed = 0

        # 1. Pre-failure trail on persistent online lanes
        for k in range(H):
            fk_pre = f_pre_arr[k, :W_on]
            if clip_arr is not None:
                ck = clip_arr[k, :W_on]
            elif bones_lib is not None:
                ck = bones_lib.clip_id_i32_np[fk_pre]
            else:
                ck = None

            ph_k = None
            if hist_pre_arr is not None:
                ph_k = hist_pre_arr[k, :W_on]
            elif prop_pre_arr is not None:
                ph_k = prop_pre_arr[k, :W_on]

            hard_pushed += self.trail.step_record_and_capture(
                q_pre_arr[k, :W_on],
                v_pre_arr[k, :W_on],
                pa_pre_arr[k, :W_on],
                fk_pre,
                term_arr[k, :W_on],
                done_arr[k, :W_on],
                self.pool,
                prop_or_hist_pre=ph_k,
                clip_id_pre=ck,
            )

        # 2. Clean 1s bin-crossing carried capture
        if (
            frame_post_h is not None
            and q_post_h is not None
            and v_post_h is not None
            and pa_post_h is not None
            and bones_lib is not None
        ):
            f_post_arr = _as_hw_np(frame_post_h, np.int32)
            q_post_arr = _as_hw_np(q_post_h, np.float32)
            v_post_arr = _as_hw_np(v_post_h, np.float32)
            pa_post_arr = _as_hw_np(pa_post_h, np.float32)
            h_post_arr = _as_hw_np(hist_post_h)
            assert (
                f_post_arr is not None
                and q_post_arr is not None
                and v_post_arr is not None
                and pa_post_arr is not None
            )
            c_id_tbl = bones_lib.clip_id_i32_np
            starts_tbl = bones_lib.starts_i32_np
            cboff_tbl = bones_lib.clip_bin_offset_i32_np
            last_tbl = bones_lib.last_i32_np
            for k in range(H):
                fk_pre = f_pre_arr[k, :W_on]
                fk_post = f_post_arr[k, :W_on]
                c_pre = c_id_tbl[fk_pre]
                c_post = c_id_tbl[fk_post]
                b_pre = cboff_tbl[c_pre] + (fk_pre - starts_tbl[c_pre]) // 50
                b_post = cboff_tbl[c_post] + (fk_post - starts_tbl[c_post]) // 50
                cap = (b_post != b_pre) & (~term_arr[k, :W_on]) & (~done_arr[k, :W_on]) & (fk_post < last_tbl[fk_post])
                if efs_arr is not None:
                    cap = cap & efs_arr[k, :W_on]
                if np.any(cap):
                    easy_pushed += self.pool.push_states(
                        q_post_arr[k, :W_on],
                        v_post_arr[k, :W_on],
                        fk_post,
                        pa_post_arr[k, :W_on],
                        h_post_arr[k, :W_on] if h_post_arr is not None else None,
                        is_hard=False,
                        clip_id=c_post,
                        valid_mask=cap,
                    )

        # 3. Strided mid-rollout carried capture (covers short <50-frame clips too)
        if self.carry_stride_prob > 0.0:
            k_pick = H // 2
            fk_s = f_pre_arr[k_pick, :W_on]
            alive_s = (~term_arr[k_pick, :W_on]) & (~done_arr[k_pick, :W_on])
            if bones_lib is not None:
                alive_s = alive_s & (fk_s < bones_lib.last_i32_np[fk_s])
                ck_s = bones_lib.clip_id_i32_np[fk_s]
            elif clip_arr is not None:
                ck_s = clip_arr[k_pick, :W_on]
            else:
                ck_s = None
            keep_s = alive_s & (self._rng.random(W_on) < self.carry_stride_prob)
            if np.any(keep_s):
                easy_pushed += self.pool.push_states(
                    q_pre_arr[k_pick, :W_on],
                    v_pre_arr[k_pick, :W_on],
                    fk_s,
                    pa_pre_arr[k_pick, :W_on],
                    hist_pre_arr[k_pick, :W_on] if hist_pre_arr is not None else None,
                    is_hard=False,
                    clip_id=ck_s,
                    valid_mask=keep_s,
                )

        return {"hard_pushed": int(hard_pushed), "easy_pushed": int(easy_pushed)}

    def observe_online_rollout_mx(
        self,
        q_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        v_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        pa_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        frame_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        term_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        done_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array,
        *,
        hist_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        prop_pre_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        clip_id_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        frame_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        q_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        v_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        pa_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        hist_post_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
        bones_lib: Any | None = None,
        env_from_start_h: Sequence[np.ndarray | mx.array] | np.ndarray | mx.array | None = None,
    ) -> dict[str, int]:
        """GPU-resident online rollout observer: eliminates ``[H, W, 930]`` CPU copies!

        Keeps the ``PreFailureTrail`` ring on MLX GPU and reads back ONLY the tiny subset of
        failing / bin-crossing / strided rows before pushing them into ``OracleStatePool``.
        """
        if self.w_online <= 0 or self.trail is None:
            return {"hard_pushed": 0, "easy_pushed": 0}

        W_on = self.w_online
        ph_src = hist_pre_h if hist_pre_h is not None else prop_pre_h
        f_post_mx = _as_hw_mx_slice(frame_post_h, W_on, dtype=mx.int32) if frame_post_h is not None else None
        efs_mx = _as_hw_mx_slice(env_from_start_h, W_on, dtype=mx.bool_) if env_from_start_h is not None else None
        extra_ev = [x for x in (f_post_mx, efs_mx) if x is not None]

        # 1. Pre-failure trail on GPU (reads back ONLY failing rows; co-evals f_post_mx/efs_mx!)
        hard_pushed = self.trail.observe_rollout_mx(
            q_pre_h,
            v_pre_h,
            pa_pre_h,
            frame_pre_h,
            term_h,
            done_h,
            self.pool,
            prop_or_hist_pre_h=ph_src,
            clip_id_h=clip_id_h,
            bones_lib=bones_lib,
            _extra_eval=extra_ev,
        )

        # Reuse already-evaluated [H, W_on] flags from trail (zero redundant GPU sync!)
        f_pre_mx = getattr(self.trail, "_last_mx_f_hw", None)
        term_np = getattr(self.trail, "_last_mx_term_np", None)
        done_np = getattr(self.trail, "_last_mx_done_np", None)
        if f_pre_mx is None or term_np is None or done_np is None:
            return {"hard_pushed": int(hard_pushed), "easy_pushed": 0}
        H = int(f_pre_mx.shape[0])
        if H == 0:
            return {"hard_pushed": int(hard_pushed), "easy_pushed": 0}

        f_pre_np = np.asarray(f_pre_mx, dtype=np.int32)
        efs_np = np.asarray(efs_mx, dtype=bool) if efs_mx is not None else None

        # 2. Identify tiny subset of bin-crossing carried (k, env) indices
        cap_k_ids = np.empty((0,), dtype=np.int64)
        cap_e_ids = np.empty((0,), dtype=np.int64)
        cap_f_post = np.empty((0,), dtype=np.int32)
        cap_c_post = np.empty((0,), dtype=np.int32)
        do_bin_carry = (
            f_post_mx is not None
            and q_post_h is not None
            and v_post_h is not None
            and pa_post_h is not None
            and bones_lib is not None
        )
        if do_bin_carry:
            f_post_np = np.asarray(f_post_mx, dtype=np.int32)
            c_id_tbl = bones_lib.clip_id_i32_np
            starts_tbl = bones_lib.starts_i32_np
            cboff_tbl = bones_lib.clip_bin_offset_i32_np
            last_tbl = bones_lib.last_i32_np

            c_pre = c_id_tbl[f_pre_np]
            c_post = c_id_tbl[f_post_np]
            b_pre = cboff_tbl[c_pre] + (f_pre_np - starts_tbl[c_pre]) // 50
            b_post = cboff_tbl[c_post] + (f_post_np - starts_tbl[c_post]) // 50
            cap = (b_post != b_pre) & (~term_np) & (~done_np) & (f_post_np < last_tbl[f_post_np])
            if efs_np is not None:
                cap = cap & efs_np
            if np.any(cap):
                cap_k_ids, cap_e_ids = np.nonzero(cap)
                cap_f_post = f_post_np[cap_k_ids, cap_e_ids]
                cap_c_post = c_post[cap_k_ids, cap_e_ids]

        # 3. Identify tiny subset of strided mid-rollout carried indices
        k_pick = H // 2
        stride_e_ids = np.empty((0,), dtype=np.int64)
        stride_f = np.empty((0,), dtype=np.int32)
        stride_c: np.ndarray | None = None
        if self.carry_stride_prob > 0.0:
            fk_s = f_pre_np[k_pick]
            alive_s = (~term_np[k_pick]) & (~done_np[k_pick])
            if bones_lib is not None:
                alive_s = alive_s & (fk_s < bones_lib.last_i32_np[fk_s])
            keep_s = alive_s & (self._rng.random(W_on) < self.carry_stride_prob)
            if np.any(keep_s):
                stride_e_ids = np.flatnonzero(keep_s)
                stride_f = fk_s[stride_e_ids]
                if bones_lib is not None:
                    stride_c = bones_lib.clip_id_i32_np[stride_f]

        # Batch ONE single GPU gather + mx.eval for both bin-crossing and strided carried rows!
        g_eval: list[mx.array] = []
        cap_q_g = cap_v_g = cap_pa_g = cap_h_g = None
        if cap_k_ids.size > 0:
            assert q_post_h is not None and v_post_h is not None and pa_post_h is not None
            cap_q_g = _gather_hw_pairs_mx(q_post_h, cap_k_ids, cap_e_ids, dtype=mx.float32)
            cap_v_g = _gather_hw_pairs_mx(v_post_h, cap_k_ids, cap_e_ids, dtype=mx.float32)
            cap_pa_g = _gather_hw_pairs_mx(pa_post_h, cap_k_ids, cap_e_ids, dtype=mx.float32)
            g_eval.extend([cap_q_g, cap_v_g, cap_pa_g])
            if hist_post_h is not None:
                cap_h_g = _gather_hw_pairs_mx(hist_post_h, cap_k_ids, cap_e_ids, dtype=mx.float16)
                g_eval.append(cap_h_g)

        str_q_g = str_v_g = str_pa_g = str_h_g = str_c_g = None
        if stride_e_ids.size > 0:
            se_mx = mx.array(stride_e_ids, dtype=mx.int32)
            qk = q_pre_h[k_pick]
            vk = v_pre_h[k_pick]
            pak = pa_pre_h[k_pick]
            str_q_g = (qk if isinstance(qk, mx.array) else mx.array(qk))[se_mx].astype(mx.float32)
            str_v_g = (vk if isinstance(vk, mx.array) else mx.array(vk))[se_mx].astype(mx.float32)
            str_pa_g = (pak if isinstance(pak, mx.array) else mx.array(pak))[se_mx].astype(mx.float32)
            g_eval.extend([str_q_g, str_v_g, str_pa_g])
            if hist_pre_h is not None:
                hk = hist_pre_h[k_pick]
                str_h_g = (hk if isinstance(hk, mx.array) else mx.array(hk))[se_mx].astype(mx.float16)
                g_eval.append(str_h_g)
            if stride_c is None and clip_id_h is not None:
                ck = clip_id_h[k_pick]
                str_c_g = (ck if isinstance(ck, mx.array) else mx.array(ck))[se_mx].astype(mx.int32)
                g_eval.append(str_c_g)

        if g_eval:
            mx.eval(*g_eval)

        easy_pushed = 0
        if cap_k_ids.size > 0 and cap_q_g is not None and cap_v_g is not None and cap_pa_g is not None:
            cap_h_np = (
                np.asarray(cap_h_g, dtype=np.float16).reshape(cap_k_ids.size, self.obs_hist, self.proprio_dim)
                if cap_h_g is not None
                else None
            )
            easy_pushed += self.pool.push_states(
                np.asarray(cap_q_g, dtype=np.float32),
                np.asarray(cap_v_g, dtype=np.float32),
                cap_f_post,
                np.asarray(cap_pa_g, dtype=np.float32),
                cap_h_np,
                is_hard=False,
                clip_id=cap_c_post,
            )

        if stride_e_ids.size > 0 and str_q_g is not None and str_v_g is not None and str_pa_g is not None:
            str_h_np = (
                np.asarray(str_h_g, dtype=np.float16).reshape(stride_e_ids.size, self.obs_hist, self.proprio_dim)
                if str_h_g is not None
                else None
            )
            if stride_c is None and str_c_g is not None:
                stride_c = np.asarray(str_c_g, dtype=np.int32)
            easy_pushed += self.pool.push_states(
                np.asarray(str_q_g, dtype=np.float32),
                np.asarray(str_v_g, dtype=np.float32),
                stride_f,
                np.asarray(str_pa_g, dtype=np.float32),
                str_h_np,
                is_hard=False,
                clip_id=stride_c,
            )

        return {"hard_pushed": int(hard_pushed), "easy_pushed": int(easy_pushed)}

    def sample_offstate_batch(
        self,
        n_branch: int | None = None,
        hard_frac: float | None = None,
        *,
        obs_hist_dtype: Any = np.float16,
        as_mlx: bool = False,
    ) -> dict[str, Any]:
        n = self.total_envs if n_branch is None else int(n_branch)
        return self.pool.sample_branch_starts(n, hard_frac=hard_frac, obs_hist_dtype=obs_hist_dtype, as_mlx=as_mlx)

    def stats(self) -> dict[str, Any]:
        st: dict[str, Any] = dict(self.pool.stats())
        st.update(
            {
                "total_envs": self.total_envs,
                "w_online": self.w_online,
                "branch_start": self.branch_start,
                "w_branch": self.w_branch,
                "branch_frac": round(self.w_branch / max(self.total_envs, 1), 4),
                "total_memory_mb": round(self.memory_mb(), 2),
                "trail_memory_mb": round(self.trail.memory_mb(), 2) if self.trail is not None else 0.0,
            }
        )
        return st
