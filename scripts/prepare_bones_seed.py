#!/usr/bin/env python3
"""Zero-PyTorch BONES-SEED 129,514 Downloader, Resampler, & Direct MMap Builder for MimicDuo-Metal.

Downloads the pinned HuggingFace `bones-studio/seed` archive (`g1.tar.gz` +
`metadata/seed_metadata_v004.parquet`) and MimicNow's canonical 129,514 clip index, streams and
resamples 120 Hz CSVs -> 50 Hz float16 `[47_334_592, 71]` directly into `data/bones_mmap_v1/`
(`ref.bin`, `meta.json`, `names.json`, `clips.npz`) with ZERO PyTorch dependency, and verifies all
three SHA-256 digests against `results/bones_seed_129514_fingerprint.json`.

Subcommands:
  download       Download pinned `g1.tar.gz`, `seed_metadata_v004.parquet`, and 129,514 clip index.
  pack           Stream `g1.tar.gz` -> 50 Hz fp16 `data/bones_mmap_v1/` directly + fingerprint check.
  from-mimicnow  Convert an existing MimicNow `g1_50hz` store (`states.npy` + `library.json`) -> mmap dir.
  verify         Verify an existing `bones_mmap_v1` directory against `results/bones_seed_129514_fingerprint.json`.

Prerequisites:
  uv sync --extra data
  # Request gated access at https://huggingface.co/datasets/bones-studio/seed and export HF_TOKEN=...

Usage:
  export HF_TOKEN=hf_...
  uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
  uv run scripts/prepare_bones_seed.py pack \
      --data-dir data/raw/bones_seed \
      --out-dir data/bones_mmap_v1 \
      --workers 8
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mimicduo_metal.data.bones_motion import (
    BONES_REF_COLS,
    build_mirror_clip_groups,
    compute_names_sha256,
    verify_catalog_fingerprint,
)
from mimicduo_metal.data.constants import DEFAULT_BONES_MMAP_DIR, DEFAULT_FINGERPRINT_JSON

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

HF_REPO = "bones-studio/seed"
HF_REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
HF_FILES = ("g1.tar.gz", "metadata/seed_metadata_v004.parquet", "LICENSE.md", "README.md")
ARCHIVE_SHA256 = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"
METADATA_SHA256 = "7cbe5624f91ae19af3feee69cff74b2cf553fb26367c8edc4b674c3d8ea97e7d"
INDICES_URL = "https://raw.githubusercontent.com/wangyenjen/MimicNow/main/configs/bones_seed_paper_129514_indices.txt"
INDICES_FILENAME = "bones_seed_paper_129514_indices.txt"

SOURCE_FPS = 120.0
CONTROL_DT = 0.02
REF_DIM = int(BONES_REF_COLS)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(16 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _catalog_sha256(sorted_paths: list[str]) -> str:
    return hashlib.sha256("".join(f"{p}\n" for p in sorted_paths).encode("utf-8")).hexdigest()


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    a = alpha[:, None]
    near = sin_t < 1e-6
    safe_sin = np.where(near, 1.0, sin_t)
    w0 = np.where(near, 1.0 - a, np.sin((1.0 - a) * theta) / safe_sin)
    w1 = np.where(near, a, np.sin(a * theta) / safe_sin)
    q = w0 * q0 + w1 * q1
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def _gradient_fd(x: np.ndarray, dt: float) -> np.ndarray:
    g = np.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def decode_and_resample_csv_bytes(payload: bytes, source_fps: float = SOURCE_FPS) -> tuple[np.ndarray, int]:
    from scipy.spatial.transform import Rotation

    text = payload.decode("utf-8")
    header = next(csv.reader(io.StringIO(text)), [])
    root_cols = ["Frame", "root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ"]
    joint_cols = [f"{name}_dof" for name in G1_JOINT_NAMES]
    if len(header) != 36 or set(header) != set(root_cols + joint_cols):
        raise ValueError(f"Unexpected BONES-SEED CSV header ({len(header)} cols)")
    col_idx = {c: i for i, c in enumerate(header)}

    arr = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_in = int(arr.shape[0])
    if n_in < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid CSV with {n_in} rows or non-finite values")
    if not np.array_equal(arr[:, col_idx["Frame"]], np.arange(n_in, dtype=np.float64)):
        raise ValueError("Non-contiguous Frame column in BONES-SEED CSV")

    p_in = arr[:, [col_idx[c] for c in root_cols[1:4]]] / 100.0
    euler_deg = arr[:, [col_idx[c] for c in root_cols[4:7]]]
    quat_in = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()[:, [3, 0, 1, 2]]
    q_in = np.deg2rad(arr[:, [col_idx[c] for c in joint_cols]])

    n_out = int(np.floor(((n_in - 1) / source_fps) / CONTROL_DT)) + 1
    if n_out < 2:
        raise ValueError(f"Resampled clip has fewer than 2 frames ({n_out})")

    t = np.arange(n_out, dtype=np.float64) * CONTROL_DT * source_fps
    i0 = np.minimum(np.floor(t).astype(np.int64), n_in - 2)
    a = np.clip(t - i0.astype(np.float64), 0.0, 1.0)

    p = p_in[i0] * (1.0 - a[:, None]) + p_in[i0 + 1] * a[:, None]
    q = q_in[i0] * (1.0 - a[:, None]) + q_in[i0 + 1] * a[:, None]
    quat = _quat_slerp_wxyz(quat_in[i0], quat_in[i0 + 1], a)
    quat = np.where(quat[:, :1] < 0.0, -quat, quat)
    R = _quat_wxyz_to_mat(quat)

    v = _gradient_fd(p, CONTROL_DT)
    qd = _gradient_fd(q, CONTROL_DT)
    w = np.zeros_like(p)
    if n_out >= 3:
        w[1:-1] = Rotation.from_matrix(np.matmul(R[2:], np.swapaxes(R[:-2], -1, -2))).as_rotvec() / (2.0 * CONTROL_DT)
    w[0] = Rotation.from_matrix((R[1] @ R[0].T)[None]).as_rotvec()[0] / CONTROL_DT
    w[-1] = Rotation.from_matrix((R[-1] @ R[-2].T)[None]).as_rotvec()[0] / CONTROL_DT

    ref_f16 = np.concatenate((p, quat, q, v, w, qd), axis=-1).astype(np.float16)
    if not np.isfinite(ref_f16).all():
        raise ValueError("Non-finite value after float16 cast")
    return ref_f16, n_in


def _worker_convert_clip(
    payload: bytes,
    filename: str,
    expected_source_frames: int,
    expected_out_frames: int,
    start_row: int,
    ref_bin_path: str,
    total_frames: int,
) -> str:
    ref_f16, src_n = decode_and_resample_csv_bytes(payload)
    if src_n != expected_source_frames:
        raise ValueError(f"{filename}: CSV has {src_n} rows != metadata {expected_source_frames}")
    if ref_f16.shape[0] != expected_out_frames:
        raise ValueError(f"{filename}: resampled len {ref_f16.shape[0]} != expected {expected_out_frames}")
    mm = np.memmap(ref_bin_path, dtype=np.float16, mode="r+", shape=(total_frames, REF_DIM))
    mm[start_row : start_row + expected_out_frames] = ref_f16
    return filename


def _select_indices(indices_path: Path, sorted_catalog: list[str]) -> tuple[list[str], str]:
    cat_sha = _catalog_sha256(sorted_catalog)
    idx_list: list[int] = []
    for raw_line in indices_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].split()
            if len(parts) == 2 and parts[0] == "catalog-sha256" and parts[1] != cat_sha:
                raise ValueError(f"{indices_path} catalog-sha256 mismatch")
            continue
        idx_list.append(int(line))
    if not idx_list or len(set(idx_list)) != len(idx_list):
        raise ValueError(f"Invalid or duplicate indices in {indices_path}")
    return [sorted_catalog[i] for i in idx_list], cat_sha


def _write_mmap_metadata(
    out_dir: Path,
    names: list[str],
    starts: list[int],
    lengths: list[int],
    total_frames: int,
    *,
    fingerprint_json: Path | None,
    source_desc: str,
) -> dict[str, Any]:
    starts_np = np.asarray(starts, dtype=np.int64)
    lengths_np = np.asarray(lengths, dtype=np.int32)
    canon_sha = compute_names_sha256(names)
    fp_info: dict[str, Any] = {}
    if fingerprint_json is not None and fingerprint_json.is_file():
        fp_info = verify_catalog_fingerprint(
            names, lengths_np, total_frames, ref_dtype="float16", fingerprint_path=fingerprint_json
        )

    tmp_names = out_dir / "names.json.tmp"
    tmp_names.write_bytes(json.dumps(names, separators=(",", ":")).encode("utf-8"))
    tmp_names.replace(out_dir / "names.json")

    _, _, twin_i64 = build_mirror_clip_groups(names)
    mirror_twin = np.ascontiguousarray(twin_i64, dtype=np.int32)
    tmp_clips = out_dir / "clips.npz.tmp.npz"
    np.savez(tmp_clips, starts=starts_np, lengths=lengths_np, mirror_twin=mirror_twin)
    tmp_clips.replace(out_dir / "clips.npz")

    meta = {
        "format": "bones_mmap_v1",
        "n_frames": int(total_frames),
        "n_clips": int(len(names)),
        "ref_cols": int(REF_DIM),
        "ref_dtype": "float16",
        "names_sha256": canon_sha,
        "names_sha256_format": "compact_json_v1",
        "catalog_sha256": fp_info.get("catalog_sha256", ""),
        "sha256_sorted_name_length_tsv": fp_info.get("sha256_sorted_name_length_tsv", ""),
        "n_mirror_pairs": int(np.sum(mirror_twin != np.arange(len(names), dtype=np.int32)) // 2),
        "source": source_desc,
    }
    tmp_meta = out_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(out_dir / "meta.json")
    return meta


def cmd_download(args: argparse.Namespace) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("huggingface-hub is required. Install with: uv sync --extra data") from exc

    dest = args.data_dir.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    for fname in HF_FILES:
        print(f"[download] fetching {HF_REPO}@{HF_REVISION[:12]}:{fname} ...", flush=True)
        try:
            local = Path(
                hf_hub_download(
                    repo_id=HF_REPO,
                    filename=fname,
                    repo_type="dataset",
                    revision=HF_REVISION,
                    local_dir=dest,
                    token=token,
                )
            )
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise SystemExit(
                f"Download of {fname} failed ({type(exc).__name__}, HTTP {status}). "
                f"Request access at https://huggingface.co/datasets/{HF_REPO} and export HF_TOKEN."
            ) from None
        if not args.skip_sha_check:
            if fname == "g1.tar.gz":
                got = _file_sha256(local)
                if got != ARCHIVE_SHA256:
                    raise SystemExit(f"g1.tar.gz SHA-256 mismatch: {got}")
            elif fname == "metadata/seed_metadata_v004.parquet":
                got = _file_sha256(local)
                if got != METADATA_SHA256:
                    raise SystemExit(f"seed_metadata_v004.parquet SHA-256 mismatch: {got}")

    idx_dst = dest / INDICES_FILENAME
    print(f"[download] fetching canonical 129,514 index -> {idx_dst} ...", flush=True)
    urllib.request.urlretrieve(INDICES_URL, idx_dst)
    print(f"[download] ready in {dest}", flush=True)


def cmd_pack(args: argparse.Namespace) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pyarrow is required. Install with: uv sync --extra data") from exc

    t0 = time.perf_counter()
    data_dir = args.data_dir.expanduser().resolve()
    archive = data_dir / "g1.tar.gz"
    meta_pq = data_dir / "metadata" / "seed_metadata_v004.parquet"
    indices_file = (
        args.clip_indices.expanduser().resolve() if args.clip_indices is not None else (data_dir / INDICES_FILENAME)
    )
    rows = pq.read_table(meta_pq, columns=["move_g1_path", "move_duration_frames"]).to_pylist()
    source_frames = {str(r["move_g1_path"]): int(r["move_duration_frames"]) for r in rows}
    sorted_catalog = sorted(source_frames.keys())
    selected_paths = sorted_catalog if args.all_clips else _select_indices(indices_file, sorted_catalog)[0]
    if args.limit is not None and args.limit > 0:
        selected_paths = selected_paths[: int(args.limit)]

    names, starts, lengths = [], [], []
    clip_plan: dict[str, tuple[int, int, int]] = {}
    offset = 0
    for p in selected_paths:
        src_n = source_frames[p]
        n_out = int(np.floor(((src_n - 1) / SOURCE_FPS) / CONTROL_DT)) + 1
        names.append(Path(p).stem)
        starts.append(offset)
        lengths.append(n_out)
        clip_plan[p] = (src_n, n_out, offset)
        offset += n_out

    total_frames = offset
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_bin = out_dir / "ref.bin"
    ref_tmp = out_dir / "ref.bin.tmp"
    print(f"[pack] streaming {len(names):,} clips ({total_frames:,} frames) directly to {ref_bin} ...", flush=True)

    mm = np.memmap(ref_tmp, dtype=np.float16, mode="w+", shape=(total_frames, REF_DIM))
    mm.flush()
    del mm

    n_workers = max(1, int(args.workers))
    done_count = 0
    seen: set[str] = set()
    pending = set()
    try:
        with ProcessPoolExecutor(max_workers=n_workers) as pool, tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                mname = member.name.removeprefix("./")
                if mname not in clip_plan:
                    continue
                seen.add(mname)
                src_n, n_out, start_row = clip_plan[mname]
                extracted = tar.extractfile(member)
                assert extracted is not None
                pending.add(
                    pool.submit(
                        _worker_convert_clip,
                        extracted.read(),
                        mname,
                        src_n,
                        n_out,
                        start_row,
                        str(ref_tmp),
                        total_frames,
                    )
                )
                if len(pending) >= 4 * n_workers:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        fut.result()
                        done_count += 1
                        if done_count % 5000 == 0:
                            print(f"  [pack] {done_count:,}/{len(clip_plan):,} clips ({time.perf_counter() - t0:.1f}s)", flush=True)
                if len(seen) == len(clip_plan):
                    break
            for fut in pending:
                fut.result()
                done_count += 1
        if len(seen) != len(clip_plan):
            raise RuntimeError(f"Missing {len(clip_plan) - len(seen)} clips in {archive}")
        ref_tmp.replace(ref_bin)
    finally:
        ref_tmp.unlink(missing_ok=True)

    fp_path = None if (args.all_clips or args.limit is not None or args.no_verify) else args.fingerprint_json
    meta = _write_mmap_metadata(
        out_dir, names, starts, lengths, total_frames, fingerprint_json=fp_path, source_desc=str(archive)
    )
    print(f"[pack] done in {time.perf_counter() - t0:.1f}s: {json.dumps(meta, indent=2)}", flush=True)


def cmd_from_mimicnow(args: argparse.Namespace) -> None:
    from scipy.spatial.transform import Rotation

    t0 = time.perf_counter()
    store = args.mimicnow_store.expanduser().resolve()
    lib = json.loads((store / "library.json").read_text(encoding="utf-8"))
    clips = lib["clips"]
    names = [str(c["name"]) for c in clips]
    starts = [int(c["start"]) for c in clips]
    lengths = [int(c["resampled_frames"]) for c in clips]
    states = np.load(store / "states.npy", mmap_mode="r")
    n_frames = int(states.shape[0])

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_tmp = out_dir / "ref.bin.tmp"
    ref_mm = np.memmap(ref_tmp, dtype=np.float16, mode="w+", shape=(n_frames, REF_DIM))
    chunk = 262_144
    for s in range(0, n_frames, chunk):
        e = min(s + chunk, n_frames)
        blk = np.asarray(states[s:e], dtype=np.float32)
        quat = Rotation.from_matrix(blk[:, 3:12].reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0.0, -quat, quat)
        ref_mm[s:e, 0:3] = blk[:, 0:3]
        ref_mm[s:e, 3:7] = quat
        ref_mm[s:e, 7:36] = blk[:, 18:47]
        ref_mm[s:e, 36:39] = blk[:, 12:15]
        ref_mm[s:e, 39:42] = blk[:, 15:18]
        ref_mm[s:e, 42:71] = blk[:, 47:76]
    ref_mm.flush()
    del ref_mm
    ref_tmp.replace(out_dir / "ref.bin")

    fp_path = None if args.no_verify else args.fingerprint_json
    meta = _write_mmap_metadata(
        out_dir, names, starts, lengths, n_frames, fingerprint_json=fp_path, source_desc=str(store)
    )
    print(f"[from-mimicnow] done in {time.perf_counter() - t0:.1f}s: {json.dumps(meta, indent=2)}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    d = args.mmap_dir.expanduser().resolve()
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    names = list(json.loads((d / "names.json").read_text(encoding="utf-8")))
    clips = np.load(d / "clips.npz")
    info = verify_catalog_fingerprint(
        names,
        np.asarray(clips["lengths"], dtype=np.int32),
        int(meta["n_frames"]),
        ref_dtype=str(meta["ref_dtype"]),
        fingerprint_path=args.fingerprint_json.expanduser().resolve(),
    )
    print(json.dumps(info, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download g1.tar.gz, seed_metadata_v004.parquet, and 129,514 index")
    p_dl.add_argument("--data-dir", type=Path, default=Path("data/raw/bones_seed"))
    p_dl.add_argument("--skip-sha-check", action="store_true", default=False)

    p_pk = sub.add_parser("pack", help="Stream g1.tar.gz -> 50 Hz fp16 bones_mmap_v1 directly (zero PyTorch)")
    p_pk.add_argument("--data-dir", type=Path, default=Path("data/raw/bones_seed"))
    p_pk.add_argument("--clip-indices", type=Path, default=None)
    p_pk.add_argument("--all-clips", action="store_true", default=False)
    p_pk.add_argument("--limit", type=int, default=None)
    p_pk.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p_pk.add_argument("--out-dir", type=Path, default=DEFAULT_BONES_MMAP_DIR)
    p_pk.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    p_pk.add_argument("--no-verify", action="store_true", default=False)

    p_mn = sub.add_parser("from-mimicnow", help="Convert MimicNow g1_50hz store -> bones_mmap_v1 directly")
    p_mn.add_argument("--mimicnow-store", type=Path, required=True)
    p_mn.add_argument("--out-dir", type=Path, default=DEFAULT_BONES_MMAP_DIR)
    p_mn.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    p_mn.add_argument("--no-verify", action="store_true", default=False)

    p_vf = sub.add_parser("verify", help="Verify an existing bones_mmap_v1 directory against fingerprint JSON")
    p_vf.add_argument("--mmap-dir", type=Path, default=DEFAULT_BONES_MMAP_DIR)
    p_vf.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "pack":
        cmd_pack(args)
    elif args.cmd == "from-mimicnow":
        cmd_from_mimicnow(args)
    elif args.cmd == "verify":
        cmd_verify(args)


if __name__ == "__main__":
    main()
