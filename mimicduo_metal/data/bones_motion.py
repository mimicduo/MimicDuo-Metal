"""Zero-Copy Unified Memory mmap BONES-SEED Motion Library & LAFAN1 OOD Interface (pure NumPy + MLX).

Zero PyTorch runtime dependency. Designed for the 129,514-clip / 47,334,592-frame BONES-SEED
dataset (`data/bones_mmap_v1/ref.bin`, 6.26 GiB fp16) on Apple Silicon Unified Memory:
  - Maps `ref.bin` via `np.memmap(..., dtype=np.float16, mode='r')` with zero eager RAM copy.
  - Exposes raw buffer pointer/size for zero-copy Metal `newBufferWithBytesNoCopy` AND fast MLX
    batch gathers (`gather_ref`, `decode_qpos_qvel`, `decode_joints`, `decode_root_z_grav_z`).
  - Validates canonical compact-JSON `motion_names_sha256` (with explicit legacy newline fallback)
    and `results/bones_seed_129514_fingerprint.json`.
  - Provides mirror-twin clip/bin maps, GPU-accelerated MLX 1024-cluster reference-rarity k-means,
    validated Tier-1 offline prior table loading, and a pure-NumPy/MLX `LAFANMotionLib` interface.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from mimicduo_metal.data.constants import (
    BIN_SIZE,
    BONES_REF_COLS,
    DEFAULT_BONES_MMAP_DIR,
    DEFAULT_FINGERPRINT_JSON,
    FPS,
    FUTURE,
    GOAL_FRAME_DIM,
    GOAL_REF_DIM,
    Q0_NP_F64,
    SCALE_AVEL,
    SCALE_JVEL,
)

DEFAULT_LAFAN_CACHE_TAG = "50hz_3696f8c8"


# ============================================================================
# Catalog & Ordering Fingerprint Verification
# ============================================================================
def compute_names_sha256(names: Sequence[str]) -> str:
    """Canonical compact-JSON clip-order SHA-256 (`compact_json_v1`) matching fingerprint JSON."""
    payload = json.dumps(list(names), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_legacy_names_sha256(names: Sequence[str]) -> tuple[str, str]:
    """Legacy newline-delimited SHA-256 digests (without and with trailing newline)."""
    joined = "\n".join(names).encode("utf-8")
    return (
        hashlib.sha256(joined).hexdigest(),
        hashlib.sha256(joined + b"\n").hexdigest(),
    )


def compute_sorted_name_length_tsv_sha256(
    names: Sequence[str],
    lengths: Sequence[int] | np.ndarray,
) -> str:
    """Exact SHA-256 of sorted `name\\tlength\\n` TSV matching `sha256_sorted_name_length_tsv`."""
    pairs = sorted(zip(names, (int(x) for x in lengths)))
    payload = ("\n".join(f"{n}\t{l}" for n, l in pairs) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_names_sha256(
    saved_sha: str | None,
    names: Sequence[str],
    *,
    label: str,
    expected_sha: str | None = None,
    warn_legacy: bool = True,
) -> str:
    """Verify stored clip-order SHA-256 against canonical compact-JSON or legacy newline digest.

    Returns ``"canonical"`` on exact compact-JSON match, ``"legacy"`` if it matches a legacy
    newline-delimited digest of the exact same ordered names, and raises ``ValueError`` on
    missing, stale, or reordered catalog fingerprints.
    """
    canon = expected_sha if expected_sha else compute_names_sha256(names)
    if not saved_sha:
        raise ValueError(f"{label} is missing required 'names_sha256' fingerprint (expected {canon[:12]})")
    s = str(saved_sha)
    if s == canon:
        return "canonical"
    leg_no_nl, leg_nl = compute_legacy_names_sha256(names)
    if s == leg_no_nl or s == leg_nl:
        if warn_legacy:
            warnings.warn(
                f"{label} uses legacy newline-delimited names_sha256 ({s[:12]}); "
                f"canonical compact-JSON fingerprint is {canon[:12]}.",
                DeprecationWarning,
                stacklevel=2,
            )
        return "legacy"
    raise ValueError(
        f"{label} names_sha256 mismatch (stale or reordered catalog!): "
        f"got {s[:16]}, expected canonical {canon[:16]}"
    )


def load_fingerprint(path: str | Path = DEFAULT_FINGERPRINT_JSON) -> dict[str, Any]:
    """Load official BONES-SEED 129,514 fingerprint metadata JSON."""
    p = Path(path).resolve()
    return json.loads(p.read_text(encoding="utf-8"))


def verify_catalog_fingerprint(
    names: Sequence[str],
    lengths: Sequence[int] | np.ndarray,
    n_frames: int,
    *,
    ref_dtype: str = "float16",
    fingerprint_path: str | Path = DEFAULT_FINGERPRINT_JSON,
) -> dict[str, Any]:
    """Verify exact clip count, total frames, ref dtype, `motion_names_sha256`, and TSV digest."""
    fp = load_fingerprint(fingerprint_path)
    n_clips = len(names)
    if int(fp["n_clips"]) != n_clips:
        raise ValueError(f"Clip count mismatch: got {n_clips}, fingerprint expects {fp['n_clips']}")
    if int(fp["total_frames"]) != int(n_frames):
        raise ValueError(f"Total frames mismatch: got {n_frames}, fingerprint expects {fp['total_frames']}")
    if str(fp.get("ref_dtype", "float16")) != str(ref_dtype):
        raise ValueError(f"ref_dtype mismatch: got {ref_dtype}, fingerprint expects {fp.get('ref_dtype')}")

    canon_sha = compute_names_sha256(names)
    exp_names_sha = str(fp["motion_names_sha256"])
    if canon_sha != exp_names_sha:
        raise ValueError(f"motion_names_sha256 mismatch: got {canon_sha}, fingerprint expects {exp_names_sha}")

    tsv_sha = compute_sorted_name_length_tsv_sha256(names, lengths)
    exp_tsv_sha = fp.get("sha256_sorted_name_length_tsv")
    if exp_tsv_sha and tsv_sha != str(exp_tsv_sha):
        raise ValueError(f"sha256_sorted_name_length_tsv mismatch: got {tsv_sha}, fingerprint expects {exp_tsv_sha}")

    return {
        "n_clips": n_clips,
        "total_frames": int(n_frames),
        "motion_names_sha256": canon_sha,
        "sha256_sorted_name_length_tsv": tsv_sha,
        "catalog_sha256": str(fp.get("catalog_sha256", "")),
        "ref_dtype": str(ref_dtype),
    }


# ============================================================================
# Mirror-Twin Maps (pure NumPy, identical to MimicDuo)
# ============================================================================
def build_mirror_clip_groups(names: Sequence[str]) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
    """Group clips by real `_M` suffix mirror pairs; unpaired singletons form 1-clip groups.

    Returns:
      - `groups`: list of clip-index tuples (2-tuples for real mirror pairs, 1-tuples for singletons)
      - `group_id`: `int64 [n_clips]` deterministic group index
      - `twin`: `int64 [n_clips]` mirror-twin clip index (`twin[s] == s` for singletons)
    """
    n_clips = len(names)
    idx_map = {n: i for i, n in enumerate(names)}
    seen = np.zeros((n_clips,), dtype=bool)
    group_id = np.empty((n_clips,), dtype=np.int64)
    twin = np.arange(n_clips, dtype=np.int64)
    groups: list[tuple[int, ...]] = []
    for i, nm in enumerate(names):
        if seen[i]:
            continue
        j = -1
        cand_m = f"{nm}_M"
        if cand_m in idx_map:
            cand_idx = idx_map[cand_m]
            if cand_idx != i and not seen[cand_idx]:
                j = cand_idx
        elif nm.endswith("_M"):
            base_nm = nm[:-2]
            if base_nm in idx_map:
                cand_idx = idx_map[base_nm]
                if cand_idx != i and not seen[cand_idx]:
                    j = cand_idx
        g_idx = len(groups)
        if j >= 0:
            grp = (i, j) if i < j else (j, i)
            groups.append(grp)
            seen[i] = True
            seen[j] = True
            group_id[i] = g_idx
            group_id[j] = g_idx
            twin[i] = j
            twin[j] = i
        else:
            groups.append((i,))
            seen[i] = True
            group_id[i] = g_idx
            twin[i] = i
    return groups, group_id, twin


def build_mirror_bin_map(
    names: Sequence[str],
    clip_bin_offset_i32: np.ndarray,
    bins_per_clip_i32: np.ndarray,
    bin_clip_i32: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build mirror-twin bin mapping for `_M` clip pairs (64,722 pairs on BONES-SEED).

    Returns `(mirror_bin [int32, n_bins], mirror_has [float32, n_bins], n_pairs)`.
    """
    idx_map = {n: i for i, n in enumerate(names)}
    twin = np.arange(len(names), dtype=np.int64)
    pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    if pairs:
        p_arr = np.asarray(pairs, dtype=np.int64)
        twin[p_arr[:, 0]] = p_arr[:, 1]
        twin[p_arr[:, 1]] = p_arr[:, 0]

    first_bin = clip_bin_offset_i32.astype(np.int64)
    last_bin = np.maximum(first_bin + bins_per_clip_i32.astype(np.int64) - 1, 0)
    b_clip = bin_clip_i32.astype(np.int64)
    local = np.arange(int(n_bins), dtype=np.int64) - first_bin[b_clip]
    other = twin[b_clip]
    m_bin = first_bin[other] + np.minimum(local, last_bin[other] - first_bin[other])
    m_has = (other != b_clip).astype(np.float32)
    return np.ascontiguousarray(m_bin, dtype=np.int32), np.ascontiguousarray(m_has, dtype=np.float32), len(pairs)


# ============================================================================
# Quaternion & Reference Kinematics Helpers (pure NumPy + MLX)
# ============================================================================
def _quat_wxyz_to_grav_and_wb_np(q_wxyz: np.ndarray, w_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From unit quat (w, x, y, z) and world angular velocity, return (R[2,:], R^T @ w_world)."""
    norm = np.maximum(np.linalg.norm(q_wxyz, axis=-1, keepdims=True), 1e-8)
    qn = q_wxyz / norm
    qw, qx, qy, qz = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    grav = np.stack((r20, r21, r22), axis=-1)
    q_xyz = np.stack((-qx, -qy, -qz), axis=-1)
    t = 2.0 * np.cross(q_xyz, w_world, axis=-1)
    wb = w_world + qw[..., None] * t + np.cross(q_xyz, t, axis=-1)
    return grav, wb


def _quat_wxyz_to_grav_and_wb_mx(q_wxyz: mx.array, w_world: mx.array) -> tuple[mx.array, mx.array]:
    """MLX GPU version: from unit quat (w, x, y, z) and world ang vel, return (R[2,:], R^T @ w_world)."""
    norm = mx.maximum(mx.sqrt(mx.sum(q_wxyz * q_wxyz, axis=-1, keepdims=True)), 1e-8)
    qn = q_wxyz / norm
    qw, qx, qy, qz = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    grav = mx.stack([r20, r21, r22], axis=-1)
    # Cross product (-q_xyz) x v
    nx, ny, nz = -qx, -qy, -qz
    vx, vy, vz = w_world[..., 0], w_world[..., 1], w_world[..., 2]
    tx = 2.0 * (ny * vz - nz * vy)
    ty = 2.0 * (nz * vx - nx * vz)
    tz = 2.0 * (nx * vy - ny * vx)
    wbx = vx + qw * tx + (ny * tz - nz * ty)
    wby = vy + qw * ty + (nz * tx - nx * tz)
    wbz = vz + qw * tz + (nx * ty - ny * tx)
    wb = mx.stack([wbx, wby, wbz], axis=-1)
    return grav, wb


# ============================================================================
# 1024-Cluster Reference-Rarity K-Means (pure MLX GPU accelerated)
# ============================================================================
def compute_bones_reference_clusters_mlx(
    bones_lib: BonesMotionLibMLX,
    *,
    clusters: int = 1024,
    iters: int = 12,
    seed: int = 0,
    frame_chunk: int = 2_000_000,
    bin_chunk: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MLX GPU k-means over per-bin 38D reference kinematic features (MimicNow reference_rarity).

    Feature layout matches `MimicDuo/mimicduo/curriculum/failure_curriculum.py` exactly:
      `[pz(1), grav(3), vh(1), vz(1), wb(3), q(29)]` (38D), standardized per dimension with
      `x[:, :9] *= 2.0` root feature weighting.

    Returns `(cluster_offset [int64, K], cluster_size [int64, K], cluster_order [int32, N_valid_bins])`.
    """
    n_frames = int(bones_lib.n_frames)
    n_bins = int(bones_lib.n_bins)
    feat_dim = 1 + 3 + 1 + 1 + 3 + 29  # 38D

    sum_x = np.zeros((n_bins, feat_dim), dtype=np.float64)
    cnt_x = np.zeros((n_bins,), dtype=np.float64)

    # Stream chunks from zero-copy mmap, compute 38D features on MLX GPU, accumulate per-bin means
    clip_id_np = bones_lib.clip_id_i32_np
    starts_np = bones_lib.starts_i32_np
    cboff_np = bones_lib.clip_bin_offset_i32_np

    for s in range(0, n_frames, frame_chunk):
        e = min(s + frame_chunk, n_frames)
        f_idx = np.arange(s, e, dtype=np.int64)
        c_idx = clip_id_np[s:e]
        b_idx = cboff_np[c_idx].astype(np.int64) + (f_idx - starts_np[c_idx].astype(np.int64)) // BIN_SIZE

        row_mx = mx.array(bones_lib.ref_mm[s:e]).astype(mx.float32)
        pz = row_mx[:, 2:3]
        grav, wb = _quat_wxyz_to_grav_and_wb_mx(row_mx[:, 3:7], row_mx[:, 39:42])
        vh = mx.sqrt(mx.sum(row_mx[:, 36:38] * row_mx[:, 36:38], axis=-1, keepdims=True))
        vz = row_mx[:, 38:39]
        q = row_mx[:, 7:36]
        feat_mx = mx.concatenate([pz, grav, vh, vz, wb, q], axis=-1)
        mx.eval(feat_mx)
        feat_np = np.asarray(feat_mx, dtype=np.float32)

        # Fast contiguous-segment reduction since b_idx is monotonically non-decreasing within clips!
        # Works identically for arbitrary b_idx via np.add.at or segment boundaries:
        change = np.empty(e - s, dtype=bool)
        change[0] = True
        if e - s > 1:
            change[1:] = b_idx[1:] != b_idx[:-1]
        seg_starts = np.flatnonzero(change)
        seg_bins = b_idx[seg_starts]
        seg_counts = np.diff(np.append(seg_starts, e - s))
        seg_sums = np.add.reduceat(feat_np.astype(np.float64), seg_starts, axis=0)
        np.add.at(sum_x, seg_bins, seg_sums)
        np.add.at(cnt_x, seg_bins, seg_counts)

    valid_bins = np.flatnonzero(bones_lib.bin_valid_len_i32_np > 0).astype(np.int64)
    nv = int(valid_bins.shape[0])
    if nv == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int32),
        )

    x_np = (sum_x[valid_bins] / np.maximum(cnt_x[valid_bins], 1.0)[:, None]).astype(np.float32)
    del sum_x, cnt_x
    mean = x_np.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x_np.std(axis=0, ddof=1 if nv > 1 else 0, dtype=np.float64).astype(np.float32), 1e-6)
    x_np = (x_np - mean) / std
    x_np[:, :9] *= 2.0  # exact MimicNow x2 root feature weight

    k = min(int(clusters), nv)
    rng = np.random.default_rng(int(seed))
    init_idx = rng.choice(nv, size=k, replace=False)

    x_mx = mx.array(x_np, dtype=mx.float32)
    x_sq_mx = mx.sum(x_mx * x_mx, axis=1, keepdims=True)
    c_mx = mx.array(x_np[init_idx], dtype=mx.float32)
    mx.eval(x_mx, x_sq_mx, c_mx)

    lab_np = np.empty((nv,), dtype=np.int64)
    for _ in range(int(iters)):
        c_sq_mx = mx.sum(c_mx * c_mx, axis=1)[None, :]  # [1, k]
        c_t_mx = mx.transpose(c_mx)  # [38, k]
        mx.eval(c_sq_mx, c_t_mx)
        for i in range(0, nv, bin_chunk):
            j = min(i + bin_chunk, nv)
            # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c^T (exact argmin via Metal GEMM)
            d2 = x_sq_mx[i:j] + c_sq_mx - 2.0 * mx.matmul(x_mx[i:j], c_t_mx)
            lbl = mx.argmin(d2, axis=1)
            mx.eval(lbl)
            lab_np[i:j] = np.asarray(lbl, dtype=np.int64)

        counts = np.bincount(lab_np, minlength=k)
        c_new = np.zeros((k, feat_dim), dtype=np.float64)
        for d in range(feat_dim):
            c_new[:, d] = np.bincount(lab_np, weights=x_np[:, d], minlength=k)
        nonempty = counts > 0
        c_new[nonempty] /= counts[nonempty, None]
        empty_ids = np.flatnonzero(~nonempty)
        if empty_ids.size > 0:
            c_new[empty_ids] = x_np[rng.integers(0, nv, size=empty_ids.size)]
        c_mx = mx.array(c_new.astype(np.float32), dtype=mx.float32)
        mx.eval(c_mx)

    order_local = np.argsort(lab_np, kind="stable")
    size = np.bincount(lab_np, minlength=k)
    keep = size > 0
    size_k = np.ascontiguousarray(size[keep], dtype=np.int64)
    offset_k = np.ascontiguousarray(np.cumsum(size_k) - size_k, dtype=np.int64)
    order_bins = np.ascontiguousarray(valid_bins[order_local], dtype=np.int32)
    return offset_k, size_k, order_bins


def save_curriculum_cache_npz(
    bones_lib: BonesMotionLibMLX,
    out_path: str | Path,
    *,
    seed: int = 0,
    clusters: int = 1024,
    iters: int = 12,
) -> Path:
    """Precompute and save reference clusters & mirror-twin bin map as uncompressed `.npz`."""
    c_off, c_size, c_ord = compute_bones_reference_clusters_mlx(
        bones_lib, clusters=clusters, iters=iters, seed=seed
    )
    m_bin, m_has, n_pairs = build_mirror_bin_map(
        bones_lib.names,
        bones_lib.clip_bin_offset_i32_np,
        bones_lib.bins_per_clip_i32_np,
        bones_lib.bin_clip_i32_np,
        bones_lib.n_bins,
    )
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(
        tmp,
        format=np.asarray("bones_curr_cache_v1"),
        n_clips=np.asarray(int(bones_lib.n_clips), dtype=np.int64),
        n_bins=np.asarray(int(bones_lib.n_bins), dtype=np.int64),
        n_frames=np.asarray(int(bones_lib.n_frames), dtype=np.int64),
        names_sha256=np.asarray(str(bones_lib.names_sha256)),
        names_sha256_format=np.asarray("compact_json_v1"),
        seed=np.asarray(int(seed), dtype=np.int64),
        clusters=np.asarray(int(clusters), dtype=np.int64),
        iters=np.asarray(int(iters), dtype=np.int64),
        cluster_offset=c_off,
        cluster_size=c_size,
        cluster_order=c_ord,
        mirror_bin=m_bin,
        mirror_has=m_has,
        n_mirror_pairs=np.asarray(int(n_pairs), dtype=np.int64),
    )
    tmp.replace(p)
    return p


def load_curriculum_cache_npz(
    path: str | Path,
    *,
    expected_n_clips: int | None = None,
    expected_n_bins: int | None = None,
    expected_n_frames: int | None = None,
    expected_seed: int | None = None,
    names: Sequence[str] | None = None,
    expected_names_sha256: str | None = None,
    as_mlx: bool = True,
) -> dict[str, Any]:
    """Load and validate a precomputed `curr_cache_seed{s}.npz` file."""
    p = Path(path).resolve()
    with np.load(p, allow_pickle=False) as z:
        fmt = str(z["format"].item())
        if fmt != "bones_curr_cache_v1":
            raise ValueError(f"Unsupported curriculum cache format in {p}: {fmt}")
        n_clips = int(z["n_clips"].item())
        n_bins = int(z["n_bins"].item())
        n_frames = int(z["n_frames"].item())
        seed = int(z["seed"].item())
        clusters = int(z["clusters"].item())
        iters = int(z["iters"].item())
        saved_sha = str(z["names_sha256"].item())
        n_mirror_pairs = int(z["n_mirror_pairs"].item())

        if expected_n_clips is not None and n_clips != int(expected_n_clips):
            raise ValueError(f"Curriculum cache n_clips={n_clips} != expected {expected_n_clips} ({p})")
        if expected_n_bins is not None and n_bins != int(expected_n_bins):
            raise ValueError(f"Curriculum cache n_bins={n_bins} != expected {expected_n_bins} ({p})")
        if expected_n_frames is not None and n_frames != int(expected_n_frames):
            raise ValueError(f"Curriculum cache n_frames={n_frames} != expected {expected_n_frames} ({p})")
        if expected_seed is not None and seed != int(expected_seed):
            raise ValueError(f"Curriculum cache seed={seed} != expected {expected_seed} ({p})")
        if names is not None:
            verify_names_sha256(saved_sha, names, label=str(p), expected_sha=expected_names_sha256)
        elif expected_names_sha256 and saved_sha != expected_names_sha256:
            raise ValueError(f"Curriculum cache names_sha256={saved_sha} != expected {expected_names_sha256} ({p})")

        c_off = np.ascontiguousarray(z["cluster_offset"], dtype=np.int64)
        c_size = np.ascontiguousarray(z["cluster_size"], dtype=np.int64)
        c_ord = np.ascontiguousarray(z["cluster_order"], dtype=np.int32)
        m_bin = np.ascontiguousarray(z["mirror_bin"], dtype=np.int32)
        m_has = np.ascontiguousarray(z["mirror_has"], dtype=np.float32)

    out: dict[str, Any] = {
        "format": fmt,
        "n_clips": n_clips,
        "n_bins": n_bins,
        "n_frames": n_frames,
        "names_sha256": saved_sha,
        "seed": seed,
        "clusters": clusters,
        "iters": iters,
        "n_mirror_pairs": n_mirror_pairs,
        "cluster_offset_np": c_off,
        "cluster_size_np": c_size,
        "cluster_order_np": c_ord,
        "mirror_bin_np": m_bin,
        "mirror_has_np": m_has,
    }
    if as_mlx:
        out["cluster_offset"] = mx.array(c_off, dtype=mx.int64)
        out["cluster_size"] = mx.array(c_size, dtype=mx.int64)
        out["cluster_order"] = mx.array(c_ord, dtype=mx.int32)
        out["mirror_bin"] = mx.array(m_bin, dtype=mx.int32)
        out["mirror_has"] = mx.array(m_has, dtype=mx.float32)
    else:
        out["cluster_offset"] = c_off
        out["cluster_size"] = c_size
        out["cluster_order"] = c_ord
        out["mirror_bin"] = m_bin
        out["mirror_has"] = m_has
    return out


def load_tier1_tables_npz(
    path: str | Path,
    *,
    expected_n_clips: int | None = None,
    names: Sequence[str] | None = None,
    expected_names_sha256: str | None = None,
    as_mlx: bool = True,
) -> dict[str, Any]:
    """Load and validate offline Tier-1 risky-moment & rare-posture CSR prior tables `.npz`."""
    p = Path(path).resolve()
    with np.load(p, allow_pickle=False) as z:
        fmt = str(z["format"].item()) if "format" in z.files else "mimicduo_tier1_tables_v1"
        n_clips = int(z["n_clips"].item())
        saved_sha = str(z["names_sha256"].item())
        sha_fmt = str(z["names_sha256_format"].item()) if "names_sha256_format" in z.files else "compact_json_v1"

        if expected_n_clips is not None and n_clips != int(expected_n_clips):
            raise ValueError(f"Tier-1 tables n_clips={n_clips} != expected {expected_n_clips} ({p})")
        if names is not None:
            verify_names_sha256(saved_sha, names, label=str(p), expected_sha=expected_names_sha256)
        elif expected_names_sha256 and saved_sha != expected_names_sha256:
            raise ValueError(f"Tier-1 tables names_sha256={saved_sha} != expected {expected_names_sha256} ({p})")

        keys = (
            "mom_off",
            "mom_clip",
            "mom_first",
            "mom_last",
            "mom_active_kinds",
            "post_off",
            "post_clip",
            "post_first",
            "post_last",
            "post_raw_ids",
        )
        np_arrays = {k: np.ascontiguousarray(z[k], dtype=np.int32) for k in keys if k in z.files}

    out: dict[str, Any] = {
        "format": fmt,
        "n_clips": n_clips,
        "names_sha256": saved_sha,
        "names_sha256_format": sha_fmt,
    }
    for k, arr in np_arrays.items():
        out[f"{k}_np"] = arr
        out[k] = mx.array(arr, dtype=mx.int32) if as_mlx else arr
    return out


# ============================================================================
# Zero-Copy Unified Memory mmap BONES-SEED Library (BonesMotionLibMLX)
# ============================================================================
class BonesMotionLibMLX:
    """Zero-copy Unified Memory mmap BONES-SEED motion library for Apple Silicon (Metal + MLX).

    Loads `data/bones_mmap_v1/` created by `scripts/fetch_and_prepare_data.py`:
      - `ref.bin` via `np.memmap(..., dtype=np.float16, mode='r')` (zero eager copy!)
      - `meta.json`, `names.json`, `clips.npz` (clip starts, lengths, mirror-twin map)
      - Optional `tier1_tables.npz` (validated offline prior sampling tables)
      - Optional `curr_cache_seed{s}.npz` (precomputed 1024-cluster k-means & mirror bin map)

    Also accepts an in-memory `dict` (`{"ref", "names", "starts", "lengths"}`) for unit tests.
    """

    def __init__(
        self,
        source: str | Path | dict[str, Any] = DEFAULT_BONES_MMAP_DIR,
        *,
        q0_np: np.ndarray | None = None,
        fps: float = FPS,
        build_frame_tables: bool = True,
        preload_ref_mx: bool = False,
        tier1_tables_path: str | Path | None = None,
        curr_cache_seed: int | None = 0,
        verify_fingerprint_path: str | Path | None = None,
    ):
        self.fps = float(fps)
        self.is_bones = True
        self._q0_np = Q0_NP_F64.astype(np.float32) if q0_np is None else np.asarray(q0_np, dtype=np.float32)
        self.source_dir: Path | None = None
        self.source_path: str | None = None
        self._names_sha256_cache: str | None = None
        self._ref_mx_cache: mx.array | None = None
        self.meta: dict[str, Any] = {}

        if isinstance(source, dict):
            ref_raw = np.asarray(source["ref"])
            names = list(source["names"])
            starts_np = np.asarray(source["starts"], dtype=np.int64)
            lengths_np = np.asarray(source["lengths"], dtype=np.int64)
            mirror_idx_np: np.ndarray | None = (
                np.asarray(source["mirror_idx"], dtype=np.int32) if "mirror_idx" in source else None
            )
            self.ref_mm: np.memmap | np.ndarray = ref_raw
        else:
            p = Path(source).resolve()
            self.source_path = str(p)
            if not p.is_dir():
                raise FileNotFoundError(
                    f"Expected BONES mmap directory (run scripts/fetch_and_prepare_data.py first): {p}"
                )
            meta_p = p / "meta.json"
            names_p = p / "names.json"
            clips_p = p / "clips.npz"
            ref_p = p / "ref.bin"
            for req in (meta_p, names_p, clips_p, ref_p):
                if not req.is_file():
                    raise FileNotFoundError(f"Missing required mmap cache file: {req}")

            self.source_dir = p
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("format") != "bones_mmap_v1":
                raise ValueError(f"Unsupported mmap meta format in {meta_p}: {meta.get('format')}")
            self.meta = meta

            names_bytes = names_p.read_bytes()
            names = json.loads(names_bytes.decode("utf-8"))
            canon_sha = hashlib.sha256(names_bytes).hexdigest()
            # Double-check compact_json_v1 equivalence
            if meta.get("names_sha256"):
                verify_names_sha256(
                    meta["names_sha256"],
                    names,
                    label=str(meta_p),
                    expected_sha=compute_names_sha256(names),
                )
            self._names_sha256_cache = compute_names_sha256(names)

            with np.load(clips_p, allow_pickle=False) as cz:
                starts_np = np.ascontiguousarray(cz["starts"], dtype=np.int64)
                lengths_np = np.ascontiguousarray(cz["lengths"], dtype=np.int64)
                mirror_idx_np = (
                    np.ascontiguousarray(cz["mirror_twin"], dtype=np.int32) if "mirror_twin" in cz.files else None
                )

            n_frames_m = int(meta["n_frames"])
            dt_str = str(meta.get("ref_dtype", "float16"))
            np_dt = np.float16 if dt_str == "float16" else np.float32
            expected_bytes = n_frames_m * BONES_REF_COLS * np.dtype(np_dt).itemsize
            actual_bytes = ref_p.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(f"ref.bin size mismatch: {actual_bytes} != {expected_bytes} ({ref_p})")

            # Zero-copy OS mmap directly over ref.bin
            self.ref_mm = np.memmap(ref_p, dtype=np_dt, mode="r", shape=(n_frames_m, BONES_REF_COLS))

        if self.ref_mm.ndim != 2 or self.ref_mm.shape[1] != BONES_REF_COLS:
            raise ValueError(f"Expected ref shape (N, {BONES_REF_COLS}), got {self.ref_mm.shape}")
        if self.ref_mm.dtype not in (np.float16, np.float32):
            raise ValueError(f"Expected ref dtype float16 or float32, got {self.ref_mm.dtype}")
        if len(names) == 0 or not (len(names) == len(starts_np) == len(lengths_np)):
            raise ValueError("Invalid compact clip metadata (names/starts/lengths mismatch)")
        if int(lengths_np.min()) < 2:
            raise ValueError(f"All clips must have length >= 2, got min={int(lengths_np.min())}")
        if int(lengths_np.sum()) != int(self.ref_mm.shape[0]):
            raise ValueError(
                f"Sum of clip lengths ({int(lengths_np.sum())}) != ref.shape[0] ({int(self.ref_mm.shape[0])})"
            )

        self.names: list[str] = names
        self.n_clips = int(len(names))
        self.n_frames = int(self.ref_mm.shape[0])
        self.is_fp16 = bool(self.ref_mm.dtype == np.float16)
        self.starts_np = np.ascontiguousarray(starts_np, dtype=np.int64)
        self.lengths_np = np.ascontiguousarray(lengths_np, dtype=np.int64)

        if verify_fingerprint_path is not None:
            verify_catalog_fingerprint(
                self.names,
                self.lengths_np,
                self.n_frames,
                ref_dtype="float16" if self.is_fp16 else "float32",
                fingerprint_path=verify_fingerprint_path,
            )

        # Clip-level int32 tables & mirror-twin map
        self.starts_i32_np = np.ascontiguousarray(self.starts_np, dtype=np.int32)
        self.lengths_i32_np = np.ascontiguousarray(self.lengths_np, dtype=np.int32)
        self.clip_end_i32_np = np.ascontiguousarray(self.starts_i32_np + self.lengths_i32_np - 1, dtype=np.int32)

        if mirror_idx_np is None:
            _, _, twin_i64 = build_mirror_clip_groups(self.names)
            mirror_idx_np = np.ascontiguousarray(twin_i64, dtype=np.int32)
        self.mirror_idx_np = mirror_idx_np
        self.n_mirror_pairs = int(np.sum(self.mirror_idx_np != np.arange(self.n_clips, dtype=np.int32)) // 2)

        self.starts_i32 = mx.array(self.starts_i32_np, dtype=mx.int32)
        self.lengths_i32 = mx.array(self.lengths_i32_np, dtype=mx.int32)
        self.clip_end_i32 = mx.array(self.clip_end_i32_np, dtype=mx.int32)
        self.mirror_idx_i32 = mx.array(self.mirror_idx_np, dtype=mx.int32)

        # Convenience aliases matching MimicDuo API
        self.starts = self.starts_i32
        self.lengths = self.lengths_i32
        self.mirror_idx = self.mirror_idx_i32

        # 1-second bin geometry (~12 MB for 1.01M bins)
        clips_i32_np = np.arange(self.n_clips, dtype=np.int32)
        bins_per_clip = ((self.lengths_i32_np + (BIN_SIZE - 1)) // BIN_SIZE).astype(np.int32)
        clip_bin_offset = (np.cumsum(bins_per_clip.astype(np.int64)) - bins_per_clip.astype(np.int64)).astype(np.int32)
        bin_clip = np.repeat(clips_i32_np, bins_per_clip).astype(np.int32)
        n_bins = int(bin_clip.shape[0])
        local_bin = np.arange(n_bins, dtype=np.int32) - clip_bin_offset[bin_clip]
        bin_start = (self.starts_i32_np[bin_clip] + local_bin * BIN_SIZE).astype(np.int32)
        rem_valid = self.clip_end_i32_np[bin_clip] - bin_start
        bin_valid_len = np.clip(rem_valid, 0, BIN_SIZE).astype(np.int32)

        self.n_bins = n_bins
        self.bins_per_clip_i32_np = np.ascontiguousarray(bins_per_clip, dtype=np.int32)
        self.clip_bin_offset_i32_np = np.ascontiguousarray(clip_bin_offset, dtype=np.int32)
        self.bin_clip_i32_np = np.ascontiguousarray(bin_clip, dtype=np.int32)
        self.bin_start_i32_np = np.ascontiguousarray(bin_start, dtype=np.int32)
        self.bin_valid_len_i32_np = np.ascontiguousarray(bin_valid_len, dtype=np.int32)

        self.bins_per_clip_i32 = mx.array(self.bins_per_clip_i32_np, dtype=mx.int32)
        self.clip_bin_offset_i32 = mx.array(self.clip_bin_offset_i32_np, dtype=mx.int32)
        self.bin_clip_i32 = mx.array(self.bin_clip_i32_np, dtype=mx.int32)
        self.bin_start_i32 = mx.array(self.bin_start_i32_np, dtype=mx.int32)
        self.bin_valid_len_i32 = mx.array(self.bin_valid_len_i32_np, dtype=mx.int32)

        # Optional per-frame clip_id & last tables (int32, ~180 MB each for 47.3M frames)
        self._clip_id_i32_np: np.ndarray | None = None
        self._last_i32_np: np.ndarray | None = None
        self._clip_id_i32_mx: mx.array | None = None
        self._last_i32_mx: mx.array | None = None
        if build_frame_tables:
            self._ensure_frame_tables()

        if preload_ref_mx:
            self._ref_mx_cache = mx.array(self.ref_mm)

        # Auto-discover optional Tier-1 offline prior tables & curriculum cache
        self.tier1_tables: dict[str, Any] | None = None
        t1_cand: Path | None = None
        if tier1_tables_path is not None:
            t1_cand = Path(tier1_tables_path).resolve()
        elif self.source_dir is not None and (self.source_dir / "tier1_tables.npz").is_file():
            t1_cand = self.source_dir / "tier1_tables.npz"
        if t1_cand is not None:
            self.tier1_tables = load_tier1_tables_npz(
                t1_cand,
                expected_n_clips=self.n_clips,
                names=self.names,
                expected_names_sha256=self.names_sha256,
                as_mlx=True,
            )

        self.curr_cache: dict[str, Any] | None = None
        if curr_cache_seed is not None and self.source_dir is not None:
            cc_cand = self.source_dir / f"curr_cache_seed{int(curr_cache_seed)}.npz"
            if cc_cand.is_file():
                self.curr_cache = self.load_curriculum_cache(seed=int(curr_cache_seed))

    def _ensure_frame_tables(self) -> None:
        if self._clip_id_i32_np is None:
            clips_i32 = np.arange(self.n_clips, dtype=np.int32)
            self._clip_id_i32_np = np.ascontiguousarray(np.repeat(clips_i32, self.lengths_i32_np), dtype=np.int32)
            self._last_i32_np = np.ascontiguousarray(self.clip_end_i32_np[self._clip_id_i32_np], dtype=np.int32)

    @property
    def clip_id_i32_np(self) -> np.ndarray:
        self._ensure_frame_tables()
        assert self._clip_id_i32_np is not None
        return self._clip_id_i32_np

    @property
    def last_i32_np(self) -> np.ndarray:
        self._ensure_frame_tables()
        assert self._last_i32_np is not None
        return self._last_i32_np

    @property
    def clip_id_i32(self) -> mx.array:
        if self._clip_id_i32_mx is None:
            self._clip_id_i32_mx = mx.array(self.clip_id_i32_np, dtype=mx.int32)
        return self._clip_id_i32_mx

    @property
    def last_i32(self) -> mx.array:
        if self._last_i32_mx is None:
            self._last_i32_mx = mx.array(self.last_i32_np, dtype=mx.int32)
        return self._last_i32_mx

    @property
    def names_sha256(self) -> str:
        if self._names_sha256_cache is None:
            self._names_sha256_cache = compute_names_sha256(self.names)
        return self._names_sha256_cache

    @property
    def ref(self) -> mx.array | np.memmap | np.ndarray:
        """Return preloaded MLX array if `preload_ref_mx=True`, else the zero-copy `np.memmap`."""
        return self._ref_mx_cache if self._ref_mx_cache is not None else self.ref_mm

    def get_ref_mx(self) -> mx.array:
        """Materialize and cache the full `ref` table as an MLX Unified Memory array."""
        if self._ref_mx_cache is None:
            self._ref_mx_cache = mx.array(self.ref_mm)
        return self._ref_mx_cache

    def ref_buffer_info(self) -> tuple[int, int]:
        """Return `(data_ptr, nbytes)` of the contiguous `ref_mm` mapping for zero-copy Metal binding."""
        return int(self.ref_mm.ctypes.data), int(self.ref_mm.nbytes)

    def load_curriculum_cache(
        self,
        seed: int = 0,
        *,
        path: str | Path | None = None,
        as_mlx: bool = True,
    ) -> dict[str, Any]:
        """Load and validate `curr_cache_seed{seed}.npz` (1024-cluster k-means + mirror bin map)."""
        if path is not None:
            p = Path(path).resolve()
        elif self.source_dir is not None:
            p = self.source_dir / f"curr_cache_seed{int(seed)}.npz"
        else:
            raise FileNotFoundError("No `source_dir` or explicit `path` specified for curriculum cache.")
        return load_curriculum_cache_npz(
            p,
            expected_n_clips=self.n_clips,
            expected_n_bins=self.n_bins,
            expected_n_frames=self.n_frames,
            expected_seed=int(seed),
            names=self.names,
            expected_names_sha256=self.names_sha256,
            as_mlx=as_mlx,
        )

    def gather_ref(self, frames: mx.array | np.ndarray | Sequence[int], *, as_float32: bool = False) -> mx.array:
        """Fast batch gather of reference rows `[..., 71]` from mmap (or preloaded MLX array)."""
        if self._ref_mx_cache is not None:
            idx = frames if isinstance(frames, mx.array) else mx.array(np.asarray(frames, dtype=np.int32), dtype=mx.int32)
            out = self._ref_mx_cache[idx]
            return out.astype(mx.float32) if as_float32 else out
        idx_np = np.asarray(frames, dtype=np.int64)
        rows = np.ascontiguousarray(self.ref_mm[idx_np])
        out = mx.array(rows)
        return out.astype(mx.float32) if as_float32 else out

    def frame_to_bin(self, frames: mx.array | np.ndarray) -> mx.array:
        """O(1) frame -> 1s-bin index mapping."""
        f_mx = frames.astype(mx.int32) if isinstance(frames, mx.array) else mx.array(frames, dtype=mx.int32)
        c = self.clip_id_i32[f_mx]
        return self.clip_bin_offset_i32[c] + (f_mx - self.starts_i32[c]) // BIN_SIZE

    def frame_last(self, frames: mx.array | np.ndarray) -> mx.array:
        """Return clip terminal frame index for each frame in `frames`."""
        f_mx = frames.astype(mx.int32) if isinstance(frames, mx.array) else mx.array(frames, dtype=mx.int32)
        return self.last_i32[f_mx]

    def decode_qpos_qvel(
        self,
        frames: mx.array | np.ndarray,
        *,
        need_qvel: bool = True,
        need_grav_z: bool = False,
    ) -> tuple[mx.array, mx.array | None, mx.array | None]:
        """Pure-MLX decode of `qpos_xyzw [..., 36]`, body-frame `qvel [..., 35]`, and optional `ref_grav_z [...]`."""
        row = self.gather_ref(frames, as_float32=True)
        pos = row[..., 0:3]
        q_wxyz = row[..., 3:7]
        q_norm = mx.maximum(mx.sqrt(mx.sum(q_wxyz * q_wxyz, axis=-1, keepdims=True)), 1e-8)
        q_wxyz = q_wxyz / q_norm
        q_xyzw = mx.stack([q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3], q_wxyz[..., 0]], axis=-1)
        joints = row[..., 7:36]
        qpos_xyzw = mx.concatenate([pos, q_xyzw, joints], axis=-1)

        qvel: mx.array | None = None
        grav_z: mx.array | None = None
        if need_qvel or need_grav_z:
            grav, wb = _quat_wxyz_to_grav_and_wb_mx(q_wxyz, row[..., 39:42])
            if need_qvel:
                qvel = mx.concatenate([row[..., 36:39], wb, row[..., 42:71]], axis=-1)
            if need_grav_z:
                # grav_z = (R^T @ [0, 0, -1])[2] = -R[2, 2]
                grav_z = -grav[..., 2]
        return qpos_xyzw, qvel, grav_z

    def decode_joints(self, frames: mx.array | np.ndarray) -> mx.array:
        """Fast decode of reference 29 joint positions `[..., 29]` fp32."""
        return self.gather_ref(frames, as_float32=True)[..., 7:36]

    def decode_root_z_grav_z(self, frames: mx.array | np.ndarray) -> tuple[mx.array, mx.array]:
        """Fast decode of reference pelvis height `[...]` and body-frame gravity z `[...]`."""
        row = self.gather_ref(frames, as_float32=True)
        ref_z = row[..., 2]
        q_wxyz = row[..., 3:7]
        q_norm = mx.maximum(mx.sqrt(mx.sum(q_wxyz * q_wxyz, axis=-1, keepdims=True)), 1e-8)
        qn = q_wxyz / q_norm
        qx, qy = qn[..., 1], qn[..., 2]
        # R[2, 2] = 1 - 2(qx^2 + qy^2); body-frame gravity z = -R[2, 2]
        grav_z = -(1.0 - 2.0 * (qx * qx + qy * qy))
        return ref_z, grav_z

    def memory_bytes(self) -> int:
        """Total byte footprint of mapped `ref` + resident index/bin tables."""
        total = int(self.ref_mm.nbytes)
        for arr in (
            self.starts_i32_np,
            self.lengths_i32_np,
            self.clip_end_i32_np,
            self.mirror_idx_np,
            self.bins_per_clip_i32_np,
            self.clip_bin_offset_i32_np,
            self.bin_clip_i32_np,
            self.bin_start_i32_np,
            self.bin_valid_len_i32_np,
        ):
            total += int(arr.nbytes)
        if self._clip_id_i32_np is not None:
            total += int(self._clip_id_i32_np.nbytes)
        if self._last_i32_np is not None:
            total += int(self._last_i32_np.nbytes)
        return total


# ============================================================================
# LAFAN1 OOD Evaluation Motion Library Interface (pure NumPy + MLX)
# ============================================================================
def _np_rotate_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate `v` by inverse of unit quaternion `q` (wxyz), matching `MimicDuo/mimicduo/data/motion.py`."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    r = np.stack(
        [
            np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1),
            np.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1),
            np.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )
    return np.einsum("...ji,...j->...i", r, v)


def _compute_goal_features_np(qpos_wxyz: np.ndarray, qvel: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Exact mirror of `TrackingEnv._goal_features` -> `[N, 68]` float32."""
    q = qpos_wxyz[:, 3:7].astype(np.float64)
    grav = _np_rotate_inv(q, np.array([0.0, 0.0, -1.0], dtype=np.float64))
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    qy = np.stack([np.cos(0.5 * yaw), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(0.5 * yaw)], axis=-1)
    lin_h = _np_rotate_inv(qy, qvel[:, :3].astype(np.float64))
    feat = np.concatenate(
        [
            qpos_wxyz[:, 7:].astype(np.float64) - q0.astype(np.float64),
            qvel[:, 6:].astype(np.float64) * SCALE_JVEL,
            grav,
            qvel[:, 3:6].astype(np.float64) * SCALE_AVEL,
            lin_h,
            qpos_wxyz[:, 2:3].astype(np.float64),
        ],
        axis=1,
    )
    return feat.astype(np.float32)


def discover_cache_clips(cache_dir: str | Path, tag: str = DEFAULT_LAFAN_CACHE_TAG) -> list[str]:
    """Return sorted LAFAN1 clip names matching `*{tag}.npz`."""
    cdir = Path(cache_dir)
    if not cdir.is_dir():
        return []
    suffix = f"_{tag}.npz"
    names = [p.name[: -len(suffix)] for p in cdir.glob(f"*{suffix}") if p.name.endswith(suffix)]
    names.sort()
    return names


class LAFANMotionLib:
    """Pure-NumPy/MLX 50 Hz LAFAN1 OOD evaluation motion library interface.

    Compatible with `MimicDuo`'s `MotionLibGPU` API for future LAFAN1 OOD evaluation.
    Loads `*{tag}.npz` caches when present (or accepts an explicit `cache_dir` / `clips`).
    """

    def __init__(
        self,
        cache_dir: str | Path,
        clips: Sequence[str] | str = ("all",),
        *,
        q0_np: np.ndarray | None = None,
        tag: str = DEFAULT_LAFAN_CACHE_TAG,
        fps: float = FPS,
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.tag = str(tag)
        self.fps = float(fps)
        self.is_bones = False

        if isinstance(clips, str):
            clip_list = discover_cache_clips(self.cache_dir, self.tag) if clips == "all" else [clips]
        elif list(clips) == ["all"]:
            clip_list = discover_cache_clips(self.cache_dir, self.tag)
        else:
            clip_list = list(clips)
        if not clip_list:
            raise FileNotFoundError(
                f"No *_{self.tag}.npz LAFAN1 cache files found in {self.cache_dir}. "
                "Place pre-retargeted 50 Hz LAFAN1 .npz caches here for OOD evaluation."
            )

        qpos_list, qvel_list = [], []
        bpos_list, bquat_list, blin_list, bang_list = [], [], [], []
        last_list, starts, lengths = [], [], []
        offset = 0

        for name in clip_list:
            npz_path = self.cache_dir / f"{name}_{self.tag}.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Missing LAFAN1 cache file: {npz_path}")
            with np.load(npz_path) as z:
                qp = z["qpos"].astype(np.float32)
                qv = z["qvel"].astype(np.float32)
                bp = z["body_pos"].astype(np.float32)
                bq = z["body_quat"].astype(np.float32)
                bl = z["body_lin_vel"].astype(np.float32)
                ba = z["body_ang_vel"].astype(np.float32)
            n_f = int(qp.shape[0])
            qpos_list.append(qp)
            qvel_list.append(qv)
            bpos_list.append(bp)
            bquat_list.append(bq)
            blin_list.append(bl)
            bang_list.append(ba)
            starts.append(offset)
            lengths.append(n_f)
            last_list.append(np.full(n_f, offset + n_f - 1, dtype=np.int64))
            offset += n_f

        qpos_wxyz_np = np.concatenate(qpos_list, axis=0)
        qpos_xyzw_np = qpos_wxyz_np.copy()
        qpos_xyzw_np[:, 3:7] = qpos_wxyz_np[:, [4, 5, 6, 3]]
        qvel_np = np.concatenate(qvel_list, axis=0)
        bpos_np = np.concatenate(bpos_list, axis=0)
        bquat_np = np.concatenate(bquat_list, axis=0)
        blin_np = np.concatenate(blin_list, axis=0)
        bang_np = np.concatenate(bang_list, axis=0)
        last_np = np.concatenate(last_list, axis=0)

        q0_use = Q0_NP_F64 if q0_np is None else np.asarray(q0_np, dtype=np.float64)
        goal_feat_np = _compute_goal_features_np(qpos_wxyz_np, qvel_np, q0_use)

        self.names: list[str] = list(clip_list)
        self.n_clips = len(self.names)
        self.n_frames = int(offset)
        self.starts_np = np.asarray(starts, dtype=np.int64)
        self.lengths_np = np.asarray(lengths, dtype=np.int64)
        self.last_np = last_np
        valid_np = np.arange(self.n_frames, dtype=np.int64) < last_np

        self.qpos_wxyz = mx.array(qpos_wxyz_np, dtype=mx.float32)
        self.qpos_xyzw = mx.array(qpos_xyzw_np, dtype=mx.float32)
        self.qvel = mx.array(qvel_np, dtype=mx.float32)
        self.body_pos = mx.array(bpos_np, dtype=mx.float32)
        self.body_quat_wxyz = mx.array(bquat_np, dtype=mx.float32)
        self.body_lin_vel = mx.array(blin_np, dtype=mx.float32)
        self.body_ang_vel = mx.array(bang_np, dtype=mx.float32)
        self.goal_feat = mx.array(goal_feat_np, dtype=mx.float32)
        self.ref_grav_z = self.goal_feat[:, 29 + 29 + 2]
        self.last = mx.array(last_np, dtype=mx.int64)
        self.last_i32 = mx.array(last_np.astype(np.int32), dtype=mx.int32)
        self.starts = mx.array(self.starts_np, dtype=mx.int64)
        self.lengths = mx.array(self.lengths_np, dtype=mx.int64)
        self.valid = mx.array(valid_np, dtype=mx.bool_)
        self.future_offsets = mx.arange(FUTURE, dtype=mx.int64)

    def goal_ref(self, frames: mx.array | np.ndarray, *, goal_steps: int = FUTURE) -> mx.array:
        """Gather `goal_steps` future reference goal frames clamped at clip end -> `[..., goal_steps*68]`."""
        f64 = frames.astype(mx.int64) if isinstance(frames, mx.array) else mx.array(frames, dtype=mx.int64)
        offs = self.future_offsets if int(goal_steps) == FUTURE else mx.arange(int(goal_steps), dtype=mx.int64)
        idx = mx.minimum(f64[..., None] + offs, self.last[f64][..., None])
        gdim = int(goal_steps) * GOAL_FRAME_DIM
        return self.goal_feat[idx].reshape(*f64.shape, gdim)
