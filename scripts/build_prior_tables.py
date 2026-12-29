#!/usr/bin/env python3
"""Zero-PyTorch offline risky-moment & rare-posture CSR prior table builder for MimicDuo-Metal.

Computes the 7 kinematic risky-moment classes and Fibonacci-sphere rare-posture visit intervals
directly from EITHER a prepared `bones_mmap_v1` directory (`ref.bin` + `clips.npz` + `names.json`)
OR a compact BONES-SEED `.pt` archive (via pure-Python zip reader, zero PyTorch required), and
writes a validated canonical `tier1_tables.npz` (`compact_json_v1` `names_sha256`) for MLX training.

Usage:
    # From an already-prepared mmap cache directory (recommended on macOS)
    uv run scripts/build_prior_tables.py \
        --mmap-dir data/bones_mmap_v1 \
        --out data/bones_mmap_v1/tier1_tables.npz

    # Or directly from a compact `.pt` archive (zero PyTorch required)
    uv run scripts/build_prior_tables.py \
        --bones-pt data/bones_seed_129514_compact.pt \
        --out data/bones_seed_129514_tier1_tables.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

KINDS = (
    "in the air",
    "pelvis up or down by .25 m",
    "on one foot for .5 s",
    "hands, knees or trunk on the floor",
    "pelvis below .5 m",
    "turning faster than 3 rad/s",
    "the clip starts inside the floor",
)
DEEP = 0.12
NEAR = 0.10
STEP = 5
WINDOW = 9

POSTURE_DIRECTIONS = 32
POSTURE_HEIGHTS = (0.2, 0.4, 0.6)
POSTURE_TOTAL = POSTURE_DIRECTIONS * (len(POSTURE_HEIGHTS) + 1)
POSTURE_FEWEST = 8
POSTURE_MOST_FRAC = 0.04


def compute_names_sha256(names: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode("utf-8")).hexdigest()


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def _quat_wxyz_to_row2_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), axis=-1)


def _fib_directions(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    polar = np.arccos(1.0 - 2.0 * (k + 0.5) / n)
    around = np.pi * (1.0 + 5.0**0.5) * k
    return np.stack((np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)), axis=1)


class _KinTreeNP:
    def __init__(self, body_names, parent, joint_idx, axes, off_p, off_R, surf_body, surf_point, surf_radius, source_desc):
        self.body_names = body_names
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = axes.astype(np.float32)
        self.off_p = off_p.astype(np.float32)
        self.off_R = off_R.astype(np.float32)
        self.surf_body = surf_body.astype(np.int32)
        self.surf_point = surf_point.astype(np.float32)
        self.surf_radius = surf_radius.astype(np.float32)
        self.source_desc = source_desc


def _load_kintree_from_mjcf(mjcf_path: Path, directions: int = 128) -> _KinTreeNP:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    jname_to_idx = {name: i for i, name in enumerate(G1_JOINT_NAMES)}
    bodies, parent, joint_idx = [], [], []
    axes, off_p, off_r = [], [], []
    mj_to_local: dict[int, int] = {}
    for b in range(1, m.nbody):
        if m.body_jntnum[b] == 0:
            continue
        name = m.body(b).name
        jid = int(m.body_jntadr[b])
        mj_to_local[b] = len(bodies)
        bodies.append(name)
        if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            parent.append(-1)
            joint_idx.append(-1)
        else:
            parent.append(mj_to_local[int(m.body_parentid[b])])
            joint_idx.append(jname_to_idx[m.joint(jid).name])
        axes.append(m.jnt_axis[jid].tolist())
        off_p.append(m.body_pos[b].tolist())
        off_r.append(m.body_quat[b].tolist())

    dirs = _fib_directions(directions)
    s_body, s_pts, s_rad = [], [], []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        gtype = int(m.geom_type[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        size = m.geom_size[g]
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[v0 : v0 + vn]
            pts = verts[np.unique((verts @ dirs.T).argmax(0))]
            rad = 0.0
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            pts = np.zeros((1, 3), dtype=np.float64)
            rad = float(size[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            pts = np.array([[0.0, 0.0, float(size[1])], [0.0, 0.0, -float(size[1])]], dtype=np.float64)
            rad = float(size[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            turn = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            rim = np.stack((size[0] * np.cos(turn), size[0] * np.sin(turn), np.zeros(16)), axis=-1)
            pts = np.concatenate((rim + [0.0, 0.0, size[1]], rim - [0.0, 0.0, size[1]]), axis=0)
            rad = 0.0
        else:
            continue

        x = m.geom_pos[g] + pts @ _quat_wxyz_to_mat_np(m.geom_quat[g]).T
        b = int(m.geom_bodyid[g])
        while b > 0 and b not in mj_to_local:
            x = m.body_pos[b] + x @ _quat_wxyz_to_mat_np(m.body_quat[b]).T
            b = int(m.body_parentid[b])
        if b not in mj_to_local:
            continue
        loc_b = mj_to_local[b]
        s_body.extend([loc_b] * len(x))
        s_pts.append(x)
        s_rad.extend([rad] * len(x))

    return _KinTreeNP(
        body_names=bodies,
        parent=parent,
        joint_idx=joint_idx,
        axes=np.asarray(axes, dtype=np.float32),
        off_p=np.asarray(off_p, dtype=np.float32),
        off_R=_quat_wxyz_to_mat_np(np.asarray(off_r, dtype=np.float32)),
        surf_body=np.asarray(s_body, dtype=np.int32),
        surf_point=np.concatenate(s_pts, axis=0).astype(np.float32),
        surf_radius=np.asarray(s_rad, dtype=np.float32),
        source_desc=f"mjcf:{mjcf_path.name}",
    )


def _compute_sides(tree: _KinTreeNP) -> np.ndarray:
    names = [tree.body_names[int(b)] for b in tree.surf_body]
    side = np.array([0 if "left_ankle" in n else 1 if "right_ankle" in n else 2 for n in names], dtype=np.int32)
    is_knee = np.array(["knee" in n for n in names], dtype=bool)
    side[is_knee & (tree.surf_point[:, 2] < -0.15)] = -1
    return side


def _make_lowest_fn(tree: _KinTreeNP, side: np.ndarray):
    parts: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = [[] for _ in tree.parent]
    for b, k in sorted(set(zip(tree.surf_body.tolist(), side.tolist()))):
        if k < 0:
            continue
        own = (tree.surf_body == b) & (side == k)
        x = tree.surf_point[own]
        rad = tree.surf_radius[own]
        centre = 0.5 * (x.min(0) + x.max(0))
        reach = float((np.linalg.norm(x - centre, axis=1) + rad).max())
        parts[b].append((k, x, rad[:, None], centre, reach))

    n_sides = int(side.max()) + 1

    def along(r, v):
        return r[0] * v[0] + r[1] * v[1] + r[2] * v[2]

    def lowest(p: np.ndarray, R_row2: np.ndarray, q: np.ndarray) -> np.ndarray:
        out = np.full((n_sides, len(p)), np.inf, dtype=np.float32)
        rows, heights = [], []
        for b, pid in enumerate(tree.parent):
            if pid < 0:
                r = (R_row2[:, 0].astype(np.float32), R_row2[:, 1].astype(np.float32), R_row2[:, 2].astype(np.float32))
                z = p[:, 2].astype(np.float32)
            else:
                z = heights[pid] + along(rows[pid], tree.off_p[b])
                x0 = along(rows[pid], tree.off_R[b, :, 0])
                y0 = along(rows[pid], tree.off_R[b, :, 1])
                w0 = along(rows[pid], tree.off_R[b, :, 2])
                a = tree.axes[b]
                angle = q[:, tree.joint_idx[b]].astype(np.float32)
                c, s = np.cos(angle), np.sin(angle)
                d = (1.0 - c) * (x0 * a[0] + y0 * a[1] + w0 * a[2])
                r = (
                    c * x0 + s * (y0 * a[2] - w0 * a[1]) + d * a[0],
                    c * y0 + s * (w0 * a[0] - x0 * a[2]) + d * a[1],
                    c * w0 + s * (x0 * a[1] - y0 * a[0]) + d * a[2],
                )
            rows.append(r)
            heights.append(z)
            for k, x, rad, centre, reach in parts[b]:
                near = np.flatnonzero(z + along(r, centre) - reach < NEAR)
                for chunk in np.split(near, range(512, len(near), 512)):
                    if chunk.size == 0:
                        continue
                    r_mat = np.stack((r[0][chunk], r[1][chunk], r[2][chunk]), axis=0)
                    out[k, chunk] = np.minimum(out[k, chunk], z[chunk] + (x @ r_mat - rad).min(0))
        return out.T

    return lowest


def _moment_kinds_chunk(lowest_fn, p, R_row2, turn, q, start, end) -> np.ndarray:
    count = (end - start) // STEP + 1
    first = np.repeat(np.cumsum(count) - count, count)
    i = np.arange(len(first))
    frame = np.repeat(start, count) + STEP * (i - first)
    left, right, rest = lowest_fn(p[frame], R_row2[frame], q[frame]).T
    z = p[frame, 2]

    def seen(y, poses=WINDOW):
        c = np.concatenate(([0], np.cumsum(y)))
        return c[i + 1] > c[np.maximum(i + 1 - poses, first)]

    def lasts(y, poses):
        c = np.concatenate(([0], np.cumsum(y)))
        return seen((i + 1 - poses >= first) & (c[i + 1] - c[np.maximum(i + 1 - poses, 0)] == poses), WINDOW - poses + 1)

    past = np.stack([z[np.maximum(i - k, first)] for k in range(WINDOW)])
    one_foot = (((left < 0.03) & (right > 0.05)) | ((right < 0.03) & (left > 0.05))) & (rest >= 0.03)
    found = (
        lasts(np.minimum(np.minimum(left, right), rest) > 0.05, 2),
        past.max(0) - past.min(0) > 0.25,
        lasts(one_foot, 6),
        seen(rest < 0.03),
        seen(z < 0.5),
        seen(np.abs(turn[frame]) > 3.0),
    )
    kind = np.select(found, range(1, 7), 0).astype(np.uint8)
    n = np.append(np.diff(frame), 0)
    n = np.where(i == np.repeat(np.cumsum(count) - 1, count), np.repeat(end, count) - frame + 1, n)
    return np.repeat(kind, n)


def _stretches(kind, start, end) -> np.ndarray:
    clip = np.repeat(np.arange(len(start)), end - start + 1)
    new = np.flatnonzero(np.r_[True, (np.diff(kind.astype(np.int16)) != 0) | (np.diff(clip) != 0)])
    last = np.append(new[1:], len(kind)) - 1
    rows = np.stack((kind[new], clip[new], new - start[clip[new]], last - start[clip[new]]), axis=1).astype(np.int32)
    rows = rows[rows[:, 0] > 0]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def _starts_inside(depth) -> np.ndarray:
    clip = np.flatnonzero(depth > DEEP)
    return np.stack((np.full_like(clip, len(KINDS)), clip, np.zeros_like(clip), np.zeros_like(clip)), axis=1).astype(
        np.int32
    )


def _postures_from_ref(ref_np: np.ndarray, starts: np.ndarray, ends: np.ndarray, chunk_clips: int = 2000) -> np.ndarray:
    axes = _fib_directions(POSTURE_DIRECTIONS).astype(np.float32)
    count = (ends - starts) // STEP + 1
    clip = np.repeat(np.arange(len(starts), dtype=np.int64), count)
    step = STEP * (np.arange(len(clip), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count))
    frame = starts[clip] + step
    kind = np.empty(len(clip), dtype=np.int64)
    n_heights = len(POSTURE_HEIGHTS) + 1
    for i in range(0, len(starts), chunk_clips):
        lo, hi = np.searchsorted(clip, (i, i + chunk_clips))
        f_sl = frame[lo:hi]
        down = _quat_wxyz_to_row2_np(ref_np[f_sl, 3:7])
        h = ref_np[f_sl, 2].astype(np.float32)
        kind[lo:hi] = 1 + np.argmax(down @ axes.T, axis=1) * n_heights + np.digitize(h, POSTURE_HEIGHTS)

    lengths_minus_1 = ends - starts
    new = np.flatnonzero(np.r_[True, (np.diff(kind) != 0) | (np.diff(clip) != 0)])
    end_idx = np.append(new[1:], len(kind)) - 1
    rows = np.stack(
        (kind[new], clip[new], step[new], np.minimum(step[end_idx] + STEP - 1, lengths_minus_1[clip[new]])),
        axis=1,
    )
    rows = rows[np.lexsort((rows[:, 2] - rows[:, 3], rows[:, 1], rows[:, 0]))]
    rows = rows[np.r_[True, (np.diff(rows[:, 0]) != 0) | (np.diff(rows[:, 1]) != 0)]]
    clips_per_p = np.bincount(rows[:, 0], minlength=POSTURE_TOTAL + 1)
    keep = (clips_per_p >= POSTURE_FEWEST) & (clips_per_p <= POSTURE_MOST_FRAC * len(starts))
    return rows[keep[rows[:, 0]]].astype(np.int32)


def build_prior_tables_npz(
    ref_np: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    names: list[str],
    out_npz: Path,
    *,
    mjcf_path: Path | None = None,
    workers: int = 8,
    clips_per_chunk: int = 500,
) -> Path:
    xml = (mjcf_path.expanduser().resolve() if mjcf_path is not None else (REPO_ROOT / "assets" / "scene_g1_mode_b.xml"))
    tree = _load_kintree_from_mjcf(xml)
    side = _compute_sides(tree)
    lowest_fn = _make_lowest_fn(tree, side)
    lowest_all_fn = _make_lowest_fn(tree, np.zeros_like(side))
    ends = starts + lengths - 1

    t0 = time.perf_counter()
    post_np = _postures_from_ref(ref_np, starts, ends)
    t_post = time.perf_counter() - t0

    t1 = time.perf_counter()
    rows_list: list[np.ndarray] = []
    depths_list: list[np.ndarray] = []
    for clip_i in range(0, len(starts), int(clips_per_chunk)):
        a = starts[clip_i : clip_i + int(clips_per_chunk)]
        b = ends[clip_i : clip_i + int(clips_per_chunk)]
        f0, f1 = int(a[0]), int(b[-1]) + 1
        sl = ref_np[f0:f1]
        a_loc, b_loc = a - f0, b - f0
        p = sl[:, 0:3].astype(np.float32)
        R_row2 = _quat_wxyz_to_row2_np(sl[:, 3:7])
        q = sl[:, 7:36].astype(np.float32)
        turn = sl[:, 41].astype(np.float32)
        own = _stretches(_moment_kinds_chunk(lowest_fn, p, R_row2, turn, q, a_loc, b_loc), a_loc, b_loc)
        own[:, 1] += clip_i
        rows_list.append(own)
        depths_list.append(-lowest_all_fn(p[a_loc], R_row2[a_loc], q[a_loc])[:, 0])

    mom_np = np.concatenate(rows_list + [_starts_inside(np.concatenate(depths_list))], axis=0)
    mom_np = mom_np[np.argsort(mom_np[:, 0], kind="stable")]
    t_mom = time.perf_counter() - t1

    mom_kind0 = mom_np[:, 0].astype(np.int64) - 1
    order_m = np.argsort(mom_kind0, kind="stable")
    mom_s = mom_np[order_m]
    mk = mom_kind0[order_m]
    mom_off = np.zeros((8,), dtype=np.int32)
    active_kinds = []
    for k in range(7):
        cnt = int((mk == k).sum())
        mom_off[k + 1] = mom_off[k] + cnt
        if cnt > 0:
            active_kinds.append(k)

    uniq_p, inv_p = np.unique(post_np[:, 0], return_inverse=True)
    order_p = np.argsort(inv_p, kind="stable")
    post_s = post_np[order_p]
    pi = inv_p[order_p]
    post_off = np.zeros((len(uniq_p) + 1,), dtype=np.int32)
    for p_i in range(len(uniq_p)):
        post_off[p_i + 1] = post_off[p_i] + int((pi == p_i).sum())

    names_sha = compute_names_sha256(names)
    dst = out_npz.expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.npz")
    try:
        np.savez(
            tmp,
            format=np.asarray("mimicduo_tier1_tables_v1"),
            n_clips=np.asarray(int(len(names)), dtype=np.int64),
            names_sha256=np.asarray(names_sha),
            names_sha256_format=np.asarray("compact_json_v1"),
            mom_off=mom_off,
            mom_clip=np.ascontiguousarray(mom_s[:, 1], dtype=np.int32),
            mom_first=np.ascontiguousarray(mom_s[:, 2], dtype=np.int32),
            mom_last=np.ascontiguousarray(mom_s[:, 3], dtype=np.int32),
            mom_active_kinds=np.asarray(active_kinds, dtype=np.int32),
            post_off=post_off,
            post_clip=np.ascontiguousarray(post_s[:, 1], dtype=np.int32),
            post_first=np.ascontiguousarray(post_s[:, 2], dtype=np.int32),
            post_last=np.ascontiguousarray(post_s[:, 3], dtype=np.int32),
            post_raw_ids=np.ascontiguousarray(uniq_p, dtype=np.int32),
        )
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)

    kind_counts = [int(mom_off[k + 1] - mom_off[k]) for k in range(7)]
    print(
        f"[build_prior_tables] wrote {dst} ({tree.source_desc}): n_clips={len(names):,} "
        f"moments={len(mom_s):,} per_kind={kind_counts} postures={len(uniq_p)} visits={len(post_s):,} "
        f"post_s={t_post:.1f}s mom_s={t_mom:.1f}s names_sha256={names_sha[:12]}",
        flush=True,
    )
    return dst


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mmap-dir", type=Path, help="Prepared bones_mmap_v1 directory (ref.bin + clips.npz + names.json)")
    src.add_argument("--bones-pt", type=Path, help="Compact BONES-SEED `.pt` archive (read without PyTorch)")
    ap.add_argument("--mjcf", type=Path, default=None, help="Optional G1 MJCF XML (default: assets/scene_g1_mode_b.xml)")
    ap.add_argument("--out", type=Path, required=True, help="Output `.npz` prior sampling table path")
    args = ap.parse_args(argv)

    if args.mmap_dir is not None:
        d = args.mmap_dir.expanduser().resolve()
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        names = list(json.loads((d / "names.json").read_text(encoding="utf-8")))
        clips = np.load(d / "clips.npz")
        starts = np.asarray(clips["starts"], dtype=np.int64)
        lengths = np.asarray(clips["lengths"], dtype=np.int64)
        dt = np.float16 if meta["ref_dtype"] == "float16" else np.float32
        ref_np = np.memmap(d / "ref.bin", dtype=dt, mode="r", shape=(int(meta["n_frames"]), int(meta["ref_cols"])))
    else:
        from scripts.fetch_and_prepare_data import load_pt_no_torch

        pack = load_pt_no_torch(args.bones_pt.expanduser().resolve(), lazy_min_bytes=None)
        ref_np = np.asarray(pack["ref"])
        names = list(pack["names"])
        starts = np.asarray(pack["starts"], dtype=np.int64)
        lengths = np.asarray(pack["lengths"], dtype=np.int64)

    build_prior_tables_npz(ref_np, starts, lengths, names, args.out, mjcf_path=args.mjcf)


if __name__ == "__main__":
    main()
