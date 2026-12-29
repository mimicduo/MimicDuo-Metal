"""Stateless deterministic per-clip push perturbation tables for robustness evaluation.

Pure NumPy + MLX (zero PyTorch dependency), bit-for-bit identical to
`MimicDuo/mimicduo/data/push_table.py`.

Perturbations are keyed strictly by `(seed, clip_id, push_idx, profile_name)` via SplitMix64 so
every shared `(clip_id, step)` prefix receives the bit-exact same impulse regardless of `num_envs`,
clip scheduling order, or early terminations.
"""

from __future__ import annotations

import hashlib

import mlx.core as mx
import numpy as np

PUSH_PROFILES: dict[str, tuple[float, float, int]] = {
    "clean": (0.0, 0.0, 125),
    "light_push": (0.5, 1.0, 125),
    "strong_push": (1.0, 2.0, 125),
}


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Stateless vectorized SplitMix64 bijective mixer over uint64 arrays."""
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def generate_clip_push_table_np(
    num_clips: int,
    max_pushes: int,
    *,
    seed: int,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Build deterministic per-(seed, clip_id, push_idx, profile_name) impulse tables as NumPy float32.

    Every entry depends strictly on `(seed, profile_name, clip_id, push_idx, lin_mag, ang_mag)` —
    100% invariant to `num_envs`, scheduling order, and early terminations on shared prefixes.
    Returns `(dv_table [num_clips, max_pushes, 3], dw_table [num_clips, max_pushes, 3], push_table_sha256)`.
    """
    n_c = int(num_clips)
    n_p = max(int(max_pushes), 0)
    if n_c <= 0 or n_p == 0 or (float(lin_mag) == 0.0 and float(ang_mag) == 0.0):
        dv_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        dw_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        sha = hashlib.sha256(
            f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
            + dv_np.tobytes()
            + dw_np.tobytes()
        ).hexdigest()
        return dv_np, dw_np, sha

    key_bytes = hashlib.blake2b(
        f"mimicduo_push_v1:{int(seed)}:{str(profile_name)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    base_key = np.uint64(int.from_bytes(key_bytes, "little", signed=False))

    clip_ids = np.arange(n_c, dtype=np.uint64)[:, None, None]
    push_ids = np.arange(n_p, dtype=np.uint64)[None, :, None]
    axes = np.arange(6, dtype=np.uint64)[None, None, :]

    with np.errstate(over="ignore"):
        state = (
            base_key
            ^ (clip_ids * np.uint64(0xD6E8FEB86659FD93))
            ^ (push_ids * np.uint64(0xA5A3564E27F8862D))
            ^ (axes * np.uint64(0x9E3779B97F4A7C15))
        )
    rnd_u64 = _splitmix64(state)
    u01 = (rnd_u64 >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    u_pm1 = (2.0 * u01 - 1.0).astype(np.float32)
    dv_np = np.ascontiguousarray(u_pm1[:, :, 0:3] * np.float32(lin_mag), dtype=np.float32)
    dw_np = np.ascontiguousarray(u_pm1[:, :, 3:6] * np.float32(ang_mag), dtype=np.float32)
    sha = hashlib.sha256(
        f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
        + dv_np.tobytes()
        + dw_np.tobytes()
    ).hexdigest()
    return dv_np, dw_np, sha


def generate_clip_push_table(
    num_clips: int,
    max_pushes: int,
    *,
    seed: int,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
    as_mlx: bool = True,
) -> tuple[mx.array | np.ndarray, mx.array | np.ndarray, str]:
    """Build deterministic push tables, returning MLX arrays by default (`as_mlx=True`) or NumPy."""
    dv_np, dw_np, sha = generate_clip_push_table_np(
        num_clips,
        max_pushes,
        seed=seed,
        profile_name=profile_name,
        lin_mag=lin_mag,
        ang_mag=ang_mag,
    )
    if as_mlx:
        return mx.array(dv_np, dtype=mx.float32), mx.array(dw_np, dtype=mx.float32), sha
    return dv_np, dw_np, sha


def lookup_clip_push_np(
    dv_table: np.ndarray,
    dw_table: np.ndarray,
    clip_ids: np.ndarray,
    ep_steps: np.ndarray,
    push_every: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Look up deterministic per-clip, per-push-index impulses (NumPy version)."""
    c_i64 = np.asarray(clip_ids, dtype=np.int64)
    push_idx = np.floor_divide(np.asarray(ep_steps, dtype=np.int64), int(push_every)) - 1
    max_p = int(dv_table.shape[1])
    if max_p <= 0:
        z = np.zeros((int(c_i64.size), 3), dtype=np.float32)
        return z, z
    if c_i64.size > 0 and (int(push_idx.min()) < 0 or int(push_idx.max()) >= max_p):
        raise IndexError(
            f"push_idx out of range [0, {max_p - 1}]: min={int(push_idx.min())}, max={int(push_idx.max())}"
        )
    return dv_table[c_i64, push_idx], dw_table[c_i64, push_idx]


def lookup_clip_push(
    dv_table: mx.array | np.ndarray,
    dw_table: mx.array | np.ndarray,
    clip_ids: mx.array | np.ndarray,
    ep_steps: mx.array | np.ndarray,
    push_every: int,
) -> tuple[mx.array, mx.array] | tuple[np.ndarray, np.ndarray]:
    """Look up deterministic per-clip, per-push-index impulses for due environments."""
    if isinstance(dv_table, np.ndarray) and isinstance(dw_table, np.ndarray):
        return lookup_clip_push_np(dv_table, dw_table, clip_ids, ep_steps, push_every)

    c_i64 = clip_ids.astype(mx.int64) if isinstance(clip_ids, mx.array) else mx.array(clip_ids, dtype=mx.int64)
    ep_i64 = ep_steps.astype(mx.int64) if isinstance(ep_steps, mx.array) else mx.array(ep_steps, dtype=mx.int64)
    push_idx = (ep_i64 // int(push_every)) - 1
    max_p = int(dv_table.shape[1])
    if max_p <= 0:
        z = mx.zeros((int(c_i64.size), 3), dtype=mx.float32)
        return z, z
    if int(c_i64.size) > 0:
        lo = int(mx.min(push_idx).item())
        hi = int(mx.max(push_idx).item())
        if lo < 0 or hi >= max_p:
            raise IndexError(f"push_idx out of range [0, {max_p - 1}]: min={lo}, max={hi}")
    dv_mx = dv_table if isinstance(dv_table, mx.array) else mx.array(dv_table, dtype=mx.float32)
    dw_mx = dw_table if isinstance(dw_table, mx.array) else mx.array(dw_table, dtype=mx.float32)
    return dv_mx[c_i64, push_idx], dw_mx[c_i64, push_idx]
