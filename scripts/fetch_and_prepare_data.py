#!/usr/bin/env python3
"""Zero-PyTorch BONES-SEED `.pt` -> mmap cache preparation pipeline for MimicDuo-Metal.

Implements a pure-Python PyTorch ZIP+pickle storage reader (zero `torch` import!) that:
  1. Streams `ref` fp16 `[47_334_592, 71]` (6.26 GiB) directly from `bones_seed_paper_129514_compact.pt`
     to `data/bones_mmap_v1/ref.bin` in 64 MiB chunks (low peak RAM).
  2. Writes `meta.json`, `names.json`, and `clips.npz` (starts, lengths, mirror_twin), verifying
     exact catalog fingerprint against `results/bones_seed_129514_fingerprint.json`.
  3. Validates `bones_seed_129514_tier1_tables.pt` (accepting BOTH legacy newline-joined
     `names_sha256` `40b301ba...` and canonical `compact_json_v1` `331eed69...` against the
     exact 129,514 `names` list) and writes `data/bones_mmap_v1/tier1_tables.npz` with the
     verified canonical `compact_json_v1` SHA-256!
  4. Computes and saves 1024-cluster reference-rarity k-means + mirror-twin bin maps in
     `data/bones_mmap_v1/curr_cache_seed{s}.npz` via MLX GPU.
  5. Verifies bit-exact slice equality between `ref.bin` and the source `.pt` zip archive.

Usage:
  .venv/bin/python scripts/fetch_and_prepare_data.py \
      --bones-pt data/bones_seed_paper_129514_compact.pt \
      --prior-tables data/bones_seed_129514_tier1_tables.pt \
      --out-dir data/bones_mmap_v1 \
      --seeds 0
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mimicduo_metal.data.bones_motion import (
    BONES_REF_COLS,
    BonesMotionLibMLX,
    build_mirror_clip_groups,
    compute_names_sha256,
    save_curriculum_cache_npz,
    verify_catalog_fingerprint,
    verify_names_sha256,
)
from mimicduo_metal.data.constants import DEFAULT_BONES_MMAP_DIR, DEFAULT_FINGERPRINT_JSON

# ============================================================================
# Pure-Python PyTorch ZIP + Pickle Storage Reader (ZERO PyTorch dependency)
# ============================================================================
_TORCH_STORAGE_DTYPES: dict[str, np.dtype] = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": np.dtype("<u2"),  # raw bf16 bits if ever encountered
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"),
    "ByteStorage": np.dtype("<u1"),
    "BoolStorage": np.dtype("?"),
    "QInt8Storage": np.dtype("<i1"),
    "QUInt8Storage": np.dtype("<u1"),
    "UntypedStorage": np.dtype("<u1"),
}

_TORCH_DTYPE_NAMES: dict[str, np.dtype] = {
    "float32": np.dtype("<f4"),
    "float": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "double": np.dtype("<f8"),
    "float16": np.dtype("<f2"),
    "half": np.dtype("<f2"),
    "bfloat16": np.dtype("<u2"),
    "int64": np.dtype("<i8"),
    "long": np.dtype("<i8"),
    "int32": np.dtype("<i4"),
    "int": np.dtype("<i4"),
    "int16": np.dtype("<i2"),
    "short": np.dtype("<i2"),
    "int8": np.dtype("<i1"),
    "uint8": np.dtype("<u1"),
    "bool": np.dtype("?"),
}


@dataclass(frozen=True)
class _PtStorageType:
    name: str
    dtype: np.dtype


@dataclass(frozen=True)
class PtStorageRef:
    """Descriptor for a raw binary storage entry inside a PyTorch ZIP `.pt` archive."""

    zip_path: Path
    member_name: str
    dtype: np.dtype
    numel: int
    byteorder: str = "little"
    storage_name: str = ""

    @property
    def itemsize(self) -> int:
        return int(self.dtype.itemsize)

    @property
    def nbytes(self) -> int:
        return int(self.numel) * self.itemsize


def _expected_c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(int(shape[i]), 1)
    return tuple(strides)


def _is_c_contiguous(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    if not shape:
        return True
    exp = _expected_c_strides(shape)
    return all(int(dim) <= 1 or int(st) == int(es) for dim, st, es in zip(shape, stride, exp))


def _dtype_with_byteorder(dt: np.dtype, byteorder: str) -> np.dtype:
    if dt.itemsize <= 1:
        return dt
    return dt.newbyteorder(">" if byteorder == "big" else "<")


@dataclass(frozen=True)
class LazyPtTensor:
    """Lazy tensor descriptor pointing directly at a ZIP storage member without loading it into RAM."""

    storage: PtStorageRef
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def dtype(self) -> np.dtype:
        return self.storage.dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        return self.size * int(self.dtype.itemsize)

    @property
    def is_contiguous_from_zero(self) -> bool:
        return (
            self.storage_offset == 0
            and _is_c_contiguous(self.shape, self.stride)
            and self.storage.byteorder != "big"
        )

    def to_numpy(self) -> np.ndarray:
        """Materialize full tensor as a contiguous native-endian NumPy array."""
        dt = _dtype_with_byteorder(self.dtype, self.storage.byteorder)
        with zipfile.ZipFile(self.storage.zip_path, "r") as zf:
            raw = zf.read(self.storage.member_name)
        flat = np.frombuffer(raw, dtype=dt)
        arr = _apply_view(flat, self.storage_offset, self.shape, self.stride)
        native_dt = self.dtype.newbyteorder("=")
        return np.ascontiguousarray(arr, dtype=native_dt)

    def stream_to_file(self, out_path: str | Path, *, chunk_bytes: int = 64 * 1024 * 1024) -> Path:
        """Stream tensor bytes directly to `out_path` with bounded peak RAM."""
        dst = Path(out_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")

        if self.is_contiguous_from_zero:
            total_to_write = self.nbytes
            written = 0
            with zipfile.ZipFile(self.storage.zip_path, "r") as zf, zf.open(self.storage.member_name, "r") as src:
                with open(tmp, "wb") as f_out:
                    while written < total_to_write:
                        to_read = min(int(chunk_bytes), total_to_write - written)
                        buf = src.read(to_read)
                        if not buf:
                            raise EOFError(
                                f"Unexpected EOF while streaming {self.storage.member_name}: "
                                f"wrote {written}/{total_to_write} bytes"
                            )
                        f_out.write(buf)
                        written += len(buf)
        else:
            # Fallback for non-zero offset, non-contiguous stride, or big-endian archives
            arr = self.to_numpy()
            arr.tofile(str(tmp))

        tmp.replace(dst)
        return dst

    def read_rows(self, start_row: int, end_row: int) -> np.ndarray:
        """Read a contiguous row slice `[start_row:end_row]` from a 2D contiguous tensor without loading all data."""
        if self.ndim != 2 or not self.is_contiguous_from_zero:
            return self.to_numpy()[start_row:end_row]
        n_rows, n_cols = self.shape
        s = max(0, min(int(start_row), n_rows))
        e = max(s, min(int(end_row), n_rows))
        row_bytes = n_cols * int(self.dtype.itemsize)
        byte_off = s * row_bytes
        byte_len = (e - s) * row_bytes
        with zipfile.ZipFile(self.storage.zip_path, "r") as zf:
            info = zf.getinfo(self.storage.member_name)
            if info.compress_type == zipfile.ZIP_STORED:
                # O(1) seek directly into stored zip member!
                with zf.open(info, "r") as fp:
                    fp.seek(byte_off)
                    raw = fp.read(byte_len)
            else:
                with zf.open(info, "r") as fp:
                    # Skip forward in chunks for deflated archives
                    rem = byte_off
                    while rem > 0:
                        chunk = fp.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF skipping {self.storage.member_name}")
                        rem -= len(chunk)
                    raw = fp.read(byte_len)
        return np.frombuffer(raw, dtype=self.dtype).reshape(e - s, n_cols).copy()


def _apply_view(
    flat: np.ndarray,
    storage_offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> np.ndarray:
    """Reconstruct exact NumPy view given PyTorch `(storage_offset, shape, stride)`."""
    if not shape:
        return np.asarray(flat[int(storage_offset)]).reshape(())
    if any(int(d) == 0 for d in shape):
        return np.empty(shape, dtype=flat.dtype)
    if _is_c_contiguous(shape, stride):
        n = 1
        for d in shape:
            n *= int(d)
        sub = flat[int(storage_offset) : int(storage_offset) + n]
        return sub.reshape(shape)
    itemsize = int(flat.dtype.itemsize)
    byte_strides = tuple(int(st) * itemsize for st in stride)
    base = flat[int(storage_offset) :]
    return np.lib.stride_tricks.as_strided(base, shape=shape, strides=byte_strides)


class _PtUnpickler(pickle.Unpickler):
    """Restricted pure-Python unpickler for PyTorch ZIP `.pt` checkpoints (zero `torch` import)."""

    def __init__(
        self,
        file: io.BytesIO,
        *,
        zf: zipfile.ZipFile,
        zip_path: Path,
        prefix: str,
        byteorder: str,
        lazy_min_bytes: int | None,
    ):
        super().__init__(file)
        self._zf = zf
        self._zip_path = zip_path
        self._prefix = prefix
        self._byteorder = byteorder
        self._lazy_min_bytes = lazy_min_bytes
        self._storage_cache: dict[str, PtStorageRef] = {}

    def _rebuild_tensor_v2(
        self,
        storage: PtStorageRef,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        requires_grad: bool = False,
        backward_hooks: Any = None,
        metadata: Any = None,
    ) -> np.ndarray | LazyPtTensor:
        shape = tuple(int(x) for x in size)
        st = tuple(int(x) for x in stride)
        off = int(storage_offset)
        lazy = LazyPtTensor(storage=storage, storage_offset=off, shape=shape, stride=st)
        if self._lazy_min_bytes is not None and lazy.nbytes >= self._lazy_min_bytes:
            return lazy
        dt = _dtype_with_byteorder(storage.dtype, storage.byteorder)
        raw = self._zf.read(storage.member_name)
        flat = np.frombuffer(raw, dtype=dt)
        arr = _apply_view(flat, off, shape, st)
        return np.ascontiguousarray(arr, dtype=storage.dtype.newbyteorder("="))

    def _rebuild_tensor(
        self,
        storage: PtStorageRef,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
    ) -> np.ndarray | LazyPtTensor:
        return self._rebuild_tensor_v2(storage, storage_offset, size, stride)

    def _rebuild_parameter(self, data: Any, requires_grad: bool = False, backward_hooks: Any = None) -> Any:
        return data

    def _typed_storage_constructor(self, *args: Any, **kwargs: Any) -> Any:
        return args[0] if args else None

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils":
            if name in ("_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                return self._rebuild_tensor_v2
            if name == "_rebuild_tensor":
                return self._rebuild_tensor
            if name == "_rebuild_parameter":
                return self._rebuild_parameter
        if module == "torch":
            if name in _TORCH_STORAGE_DTYPES:
                return _PtStorageType(name=name, dtype=_TORCH_STORAGE_DTYPES[name])
            if name in _TORCH_DTYPE_NAMES:
                return _TORCH_DTYPE_NAMES[name]
        if module == "torch.storage" and name in ("_TypedStorage", "UntypedStorage"):
            return _PtStorageType(name=name, dtype=np.dtype("<u1"))
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name == "_reconstruct":
                return np._core.multiarray._reconstruct
            if name == "scalar":
                return np._core.multiarray.scalar
        if module == "numpy":
            if name == "ndarray":
                return np.ndarray
            if name == "dtype":
                return np.dtype
        if module == "builtins":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported global in .pt archive: {module}.{name}")

    def persistent_load(self, pid: Any) -> PtStorageRef:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_id in .pt archive: {pid!r}")
        storage_type, key, _location, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
        if isinstance(storage_type, _PtStorageType):
            dt = storage_type.dtype
            sname = storage_type.name
        else:
            raise pickle.UnpicklingError(f"Unknown storage_type in persistent_id: {storage_type!r}")
        member_name = f"{self._prefix}data/{key}"
        if member_name not in self._storage_cache:
            self._storage_cache[member_name] = PtStorageRef(
                zip_path=self._zip_path,
                member_name=member_name,
                dtype=dt,
                numel=numel,
                byteorder=self._byteorder,
                storage_name=sname,
            )
        return self._storage_cache[member_name]


def load_pt_no_torch(
    path: str | Path,
    *,
    lazy_min_bytes: int | None = 64 * 1024 * 1024,
) -> Any:
    """Load a PyTorch ZIP-format `.pt` archive using only Python stdlib + NumPy (zero `torch`!).

    Tensors whose byte size is >= `lazy_min_bytes` are returned as `LazyPtTensor` descriptors
    so multi-gigabyte tensors (like BONES-SEED `ref`) can be streamed directly to disk.
    Pass `lazy_min_bytes=None` to load all tensors eagerly as NumPy arrays.
    """
    p = Path(path).resolve()
    if not zipfile.is_zipfile(p):
        raise ValueError(f"Expected PyTorch ZIP-format .pt archive, got non-ZIP file: {p}")
    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()
        pkl_candidates = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
        if not pkl_candidates:
            raise ValueError(f"No data.pkl found in .pt ZIP archive: {p}")
        pkl_member = pkl_candidates[0]
        prefix = pkl_member[: -len("data.pkl")]

        byteorder = "little"
        bo_member = f"{prefix}byteorder"
        if bo_member in names:
            bo_text = zf.read(bo_member).decode("utf-8", errors="ignore").strip().lower()
            if bo_text in ("little", "big"):
                byteorder = bo_text

        pkl_bytes = zf.read(pkl_member)
        unpickler = _PtUnpickler(
            io.BytesIO(pkl_bytes),
            zf=zf,
            zip_path=p,
            prefix=prefix,
            byteorder=byteorder,
            lazy_min_bytes=lazy_min_bytes,
        )
        return unpickler.load()


# ============================================================================
# BONES-SEED mmap + Tier-1 Prior Tables + Curriculum Cache Preparation
# ============================================================================
def export_bones_mmap_no_torch(
    bones_pt: str | Path,
    out_dir: str | Path,
    *,
    fingerprint_json: str | Path | None = DEFAULT_FINGERPRINT_JSON,
    force_ref: bool = False,
) -> tuple[Path, list[str], np.ndarray, np.ndarray, LazyPtTensor | np.ndarray]:
    """Export compact BONES `.pt` to zero-copy `data/bones_mmap_v1/` without importing PyTorch."""
    src = Path(bones_pt).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pack = load_pt_no_torch(src, lazy_min_bytes=64 * 1024 * 1024)
    if not isinstance(pack, dict) or not {"ref", "names", "starts", "lengths"} <= pack.keys():
        raise ValueError(f"Compact BONES .pt must contain keys ref, names, starts, lengths; got {list(pack.keys())}")

    ref = pack["ref"]
    names = list(pack["names"])
    starts_np = np.ascontiguousarray(pack["starts"], dtype=np.int64)
    lengths_np = np.ascontiguousarray(pack["lengths"], dtype=np.int64)

    if ref.ndim != 2 or int(ref.shape[1]) != BONES_REF_COLS:
        raise ValueError(f"Unsupported ref shape: {ref.shape}")
    if ref.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError(f"Unsupported ref dtype: {ref.dtype}")
    n_frames = int(ref.shape[0])
    n_clips = len(names)
    if not (n_clips == len(starts_np) == len(lengths_np)):
        raise ValueError("Mismatch between len(names), len(starts), len(lengths)")
    if int(lengths_np.sum()) != n_frames:
        raise ValueError(f"Sum of clip lengths ({int(lengths_np.sum())}) != ref.shape[0] ({n_frames})")

    dt_str = "float16" if ref.dtype == np.dtype("float16") else "float32"
    canon_sha = compute_names_sha256(names)
    fp_info: dict[str, Any] = {}
    if fingerprint_json is not None and Path(fingerprint_json).is_file():
        fp_info = verify_catalog_fingerprint(
            names,
            lengths_np,
            n_frames,
            ref_dtype=dt_str,
            fingerprint_path=fingerprint_json,
        )
        print(
            f"[prepare] verified catalog fingerprint: n_clips={n_clips:,}, frames={n_frames:,}, "
            f"motion_names_sha256={canon_sha[:12]}, tsv_sha={fp_info['sha256_sorted_name_length_tsv'][:12]}",
            flush=True,
        )

    # Stream ref.bin directly from zip archive (peak RAM ~64 MiB!)
    ref_bin = dst / "ref.bin"
    expected_bytes = n_frames * BONES_REF_COLS * int(ref.dtype.itemsize)
    if (not force_ref) and ref_bin.is_file() and ref_bin.stat().st_size == expected_bytes:
        print(f"[prepare] reusing existing ref.bin ({expected_bytes / (1024**3):.2f} GiB)", flush=True)
    else:
        t_ref = time.perf_counter()
        if isinstance(ref, LazyPtTensor):
            ref.stream_to_file(ref_bin)
        else:
            tmp_bin = dst / "ref.bin.tmp"
            np.ascontiguousarray(ref).tofile(str(tmp_bin))
            tmp_bin.replace(ref_bin)
        print(
            f"[prepare] streamed ref.bin ({expected_bytes / (1024**3):.2f} GiB) in {time.perf_counter() - t_ref:.2f}s",
            flush=True,
        )

    # Write compact JSON names (whose exact UTF-8 bytes hash to compact_json_v1 names_sha256)
    names_json_bytes = json.dumps(names, separators=(",", ":")).encode("utf-8")
    tmp_names = dst / "names.json.tmp"
    tmp_names.write_bytes(names_json_bytes)
    tmp_names.replace(dst / "names.json")

    # Compute mirror twins & write clips.npz
    _, _, twin_i64 = build_mirror_clip_groups(names)
    mirror_twin = np.ascontiguousarray(twin_i64, dtype=np.int32)
    tmp_clips = dst / "clips.npz.tmp.npz"
    np.savez(tmp_clips, starts=starts_np, lengths=lengths_np, mirror_twin=mirror_twin)
    tmp_clips.replace(dst / "clips.npz")

    # Write meta.json
    meta = {
        "format": "bones_mmap_v1",
        "n_frames": n_frames,
        "n_clips": n_clips,
        "ref_cols": int(BONES_REF_COLS),
        "ref_dtype": dt_str,
        "names_sha256": canon_sha,
        "names_sha256_format": "compact_json_v1",
        "catalog_sha256": fp_info.get("catalog_sha256", ""),
        "sha256_sorted_name_length_tsv": fp_info.get("sha256_sorted_name_length_tsv", ""),
        "n_mirror_pairs": int(np.sum(mirror_twin != np.arange(n_clips, dtype=np.int32)) // 2),
        "source_pt": str(src),
    }
    tmp_meta = dst / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(dst / "meta.json")

    print(f"[prepare] wrote meta.json + names.json + clips.npz in {time.perf_counter() - t0:.2f}s", flush=True)
    return dst, names, starts_np, lengths_np, ref


def convert_tier1_tables_no_torch(
    tier1_path: str | Path,
    out_npz: str | Path,
    names: list[str],
    *,
    expected_canonical_sha: str | None = None,
) -> Path:
    """Validate offline prior tables (`.pt` OR `.npz`, legacy newline OR canonical SHA-256) and save canonical `.npz`."""
    src = Path(tier1_path).resolve()
    dst = Path(out_npz).resolve()
    if src.suffix == ".npz":
        with np.load(src, allow_pickle=False) as z:
            t1: dict[str, Any] = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    else:
        t1 = load_pt_no_torch(src, lazy_min_bytes=None)
    if not isinstance(t1, dict):
        raise ValueError(f"Expected dict in Tier-1 tables file, got {type(t1)}")

    t1_n_clips = int(t1.get("n_clips", -1))
    if t1_n_clips != len(names):
        raise ValueError(f"Tier-1 tables n_clips={t1_n_clips} != catalog n_clips={len(names)} ({src})")

    canon_sha = expected_canonical_sha or compute_names_sha256(names)
    saved_sha = t1.get("names_sha256") or t1.get("motion_names_sha256")
    match_kind = verify_names_sha256(
        saved_sha,
        names,
        label=str(src),
        expected_sha=canon_sha,
        warn_legacy=False,
    )
    print(
        f"[prepare] validated tier1_tables ({src.name}): n_clips={t1_n_clips:,}, "
        f"source_sha={str(saved_sha)[:12]} ({match_kind}) -> upgrading to canonical {canon_sha[:12]}",
        flush=True,
    )

    array_keys = (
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
    save_dict: dict[str, Any] = {
        "format": np.asarray(str(t1.get("format", "mimicduo_tier1_tables_v1"))),
        "n_clips": np.asarray(int(len(names)), dtype=np.int64),
        "names_sha256": np.asarray(canon_sha),
        "names_sha256_format": np.asarray("compact_json_v1"),
        "source_names_sha256": np.asarray(str(saved_sha)),
        "source_names_sha256_kind": np.asarray(match_kind),
    }
    for k in array_keys:
        if k in t1:
            save_dict[k] = np.ascontiguousarray(t1[k], dtype=np.int32)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.npz")
    np.savez(tmp, **save_dict)
    tmp.replace(dst)
    print(
        f"[prepare] wrote validated {dst} (moments={len(save_dict.get('mom_clip', [])):,}, "
        f"postures={max(len(save_dict.get('post_off', [])) - 1, 0)}, "
        f"visits={len(save_dict.get('post_clip', [])):,})",
        flush=True,
    )
    return dst


def prepare_bones_cache(
    bones_pt: str | Path,
    out_dir: str | Path,
    *,
    prior_tables: str | Path | None = None,
    fingerprint_json: str | Path | None = DEFAULT_FINGERPRINT_JSON,
    allow_no_priors: bool = False,
    seeds: list[int] = [0],
    skip_clusters: bool = False,
    verify: bool = True,
    force_ref: bool = False,
) -> Path:
    """Full zero-PyTorch BONES-SEED cache preparation pipeline."""
    out_path = Path(out_dir).resolve()
    dst_t1 = out_path / "tier1_tables.npz"

    if allow_no_priors:
        if dst_t1.is_file():
            dst_t1.unlink()
            print(f"[prepare] --allow-no-priors set; removed stale {dst_t1}", flush=True)
        src_t1 = None
    else:
        if prior_tables is None:
            raise FileNotFoundError(
                "Missing --prior-tables! Pass --prior-tables data/bones_seed_129514_tier1_tables.pt "
                "(or --allow-no-priors for ablation mode)."
            )
        src_t1 = Path(prior_tables).resolve()
        if not src_t1.is_file():
            raise FileNotFoundError(f"Prior tables file not found: {src_t1}")

    _, names, _, _, ref_src = export_bones_mmap_no_torch(
        bones_pt,
        out_path,
        fingerprint_json=fingerprint_json,
        force_ref=force_ref,
    )
    canon_sha = compute_names_sha256(names)

    if src_t1 is not None:
        convert_tier1_tables_no_torch(src_t1, dst_t1, names, expected_canonical_sha=canon_sha)

    t_lib = time.perf_counter()
    lib = BonesMotionLibMLX(out_path, curr_cache_seed=None)
    print(
        f"[prepare] loaded BonesMotionLibMLX in {time.perf_counter() - t_lib:.2f}s "
        f"(clips={lib.n_clips:,}, frames={lib.n_frames:,}, bins={lib.n_bins:,}, "
        f"mirror_pairs={lib.n_mirror_pairs:,}, sha={lib.names_sha256[:12]})",
        flush=True,
    )

    if not skip_clusters:
        for s in seeds:
            ts = time.perf_counter()
            cp = save_curriculum_cache_npz(lib, out_path / f"curr_cache_seed{s}.npz", seed=s, clusters=1024, iters=12)
            print(f"[prepare] saved {cp.name} in {time.perf_counter() - ts:.2f}s", flush=True)

    if verify:
        t_v = time.perf_counter()
        n_check = min(10_000, lib.n_frames)
        slices = (
            (0, n_check),
            (max(0, lib.n_frames // 2 - n_check // 2), min(lib.n_frames, lib.n_frames // 2 + n_check // 2)),
            (max(0, lib.n_frames - n_check), lib.n_frames),
        )
        for s_row, e_row in slices:
            if isinstance(ref_src, LazyPtTensor):
                orig = ref_src.read_rows(s_row, e_row)
            else:
                orig = np.asarray(ref_src[s_row:e_row])
            mm_sl = np.asarray(lib.ref_mm[s_row:e_row])
            if orig.dtype != mm_sl.dtype or orig.shape != mm_sl.shape or not np.array_equal(orig.view(np.uint16), mm_sl.view(np.uint16)):
                raise AssertionError(f"Bit-exact mismatch on slice [{s_row}:{e_row}]!")
        # Verify reloaded BonesMotionLibMLX with auto-discovered tier1 + curr_cache
        reload_seed = seeds[0] if (seeds and not skip_clusters) else None
        lib2 = BonesMotionLibMLX(
            out_path,
            curr_cache_seed=reload_seed,
            verify_fingerprint_path=fingerprint_json if (fingerprint_json and Path(fingerprint_json).is_file()) else None,
        )
        if src_t1 is not None:
            assert lib2.tier1_tables is not None and lib2.tier1_tables["names_sha256"] == canon_sha
        if reload_seed is not None:
            assert lib2.curr_cache is not None and lib2.curr_cache["names_sha256"] == canon_sha
        print(f"[prepare] BIT-EXACT VERIFICATION PASSED in {time.perf_counter() - t_v:.2f}s!", flush=True)

    return out_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bones-pt",
        default=str(REPO_ROOT / "data" / "bones_seed_paper_129514_compact.pt"),
        help="Path to compact fp16 BONES-SEED .pt archive",
    )
    ap.add_argument(
        "--prior-tables",
        "--tier1-tables",
        dest="prior_tables",
        default=str(REPO_ROOT / "data" / "bones_seed_129514_tier1_tables.pt"),
        help="Path to offline Tier-1 prior sampling tables .pt archive",
    )
    ap.add_argument(
        "--fingerprint-json",
        default=str(DEFAULT_FINGERPRINT_JSON),
        help="Path to official BONES-SEED 129,514 fingerprint JSON (pass '' to skip)",
    )
    ap.add_argument(
        "--allow-no-priors",
        "--allow-no-tier1",
        dest="allow_no_priors",
        action="store_true",
        default=False,
        help="Explicitly allow building cache without offline prior tables (ablation mode)",
    )
    ap.add_argument("--out-dir", default=str(DEFAULT_BONES_MMAP_DIR), help="Output mmap cache directory")
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds to precompute curriculum caches for")
    ap.add_argument("--skip-clusters", action="store_true", default=False, help="Skip 1024-cluster k-means")
    ap.add_argument("--force-ref", action="store_true", default=False, help="Re-stream ref.bin even if present")
    ap.add_argument("--verify", dest="verify", action="store_true", default=True)
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    args = ap.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    fp = args.fingerprint_json if args.fingerprint_json else None
    prepare_bones_cache(
        args.bones_pt,
        args.out_dir,
        prior_tables=(args.prior_tables or None),
        fingerprint_json=fp,
        allow_no_priors=bool(args.allow_no_priors),
        seeds=seeds,
        skip_clusters=bool(args.skip_clusters),
        verify=bool(args.verify),
        force_ref=bool(args.force_ref),
    )


if __name__ == "__main__":
    main()
