"""Portable PyTorch-Compatible Checkpoint Exporter for MimicDuo-Metal -> PyTorch / MuJoCo-Warp.

Exports a MimicDuo-Metal MLX checkpoint (``eval_actor``, ``actor``, ``actor_obs_norm``,
optional ``critic``, ``critic_obs_norm``, ``log_temp``, ``actor_arch``, ``cfg``, ``args``)
into a self-contained portable bundle directory:
  - ``weights.npz`` (uncompressed FP32 NumPy dense state dicts matching PyTorch ``FlashSACActor``
    / ``FlashSACDoubleCritic`` key names 1-to-1)
  - ``meta.json`` (``actor_arch``, ``cfg``, ``args``, ``log_temp``, normalizer scalars)
  - ``convert_to_torch.py`` (standalone, zero-repo-dependency Python script using ONLY stdlib +
    ``numpy`` + ``torch`` that materializes the exact ``MimicDuo`` ``ckpt_*.pt`` dict format
    so ``MimicDuo/configs/eval.sh`` can evaluate it directly on MuJoCo-Warp!)

Usage:
    python -m mimicduo_metal.eval.export_torch_ckpt \
        --ckpt runs/mimicduo_metal_s0/ckpt_035000 \
        --out-dir exports/mimicduo_metal_s0_35k
"""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path
from typing import Any

import numpy as np

from mimicduo_metal.eval.policy_runner import (
    resolve_mlx_checkpoint_paths,
    save_mlx_checkpoint,
)
from mimicduo_metal.nn.losses import FastRunningNorm
from mimicduo_metal.nn.networks import FlashSACActor, FlashSACDoubleCritic


_CONVERT_TO_TORCH_SCRIPT = '''#!/usr/bin/env python3
"""Standalone zero-dependency converter: MimicDuo-Metal portable bundle -> MimicDuo `ckpt_*.pt`.

Run on a PyTorch / CUDA host to materialize the exact `ckpt_*.pt` dictionary
expected by `MimicDuo/scripts/eval_bones_unified.py` and `MimicDuo/configs/eval.sh`:

    python convert_to_torch.py --out ckpt_mimicduo_metal.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def build_torch_payload(bundle_dir: str | Path) -> dict[str, Any]:
    """Build the exact `MimicDuo` PyTorch checkpoint dict from a portable bundle directory."""
    bdir = Path(bundle_dir).resolve()
    meta_path = bdir / "meta.json"
    npz_path = bdir / "weights.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"Expected meta.json and weights.npz in {bdir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    norms_meta = meta.get("norms", {}) or {}

    actor_sd: dict[str, torch.Tensor] = {}
    eval_actor_sd: dict[str, torch.Tensor] = {}
    critic_sd: dict[str, torch.Tensor] = {}
    a_norm_arrs: dict[str, torch.Tensor] = {}
    c_norm_arrs: dict[str, torch.Tensor] = {}

    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            t = torch.from_numpy(np.ascontiguousarray(z[k], dtype=np.float32))
            if k.startswith("eval_actor/"):
                eval_actor_sd[k[len("eval_actor/") :]] = t
            elif k.startswith("actor/"):
                actor_sd[k[len("actor/") :]] = t
            elif k.startswith("critic/"):
                critic_sd[k[len("critic/") :]] = t
            elif k.startswith("actor_obs_norm/"):
                a_norm_arrs[k[len("actor_obs_norm/") :]] = t
            elif k.startswith("critic_obs_norm/"):
                c_norm_arrs[k[len("critic_obs_norm/") :]] = t

    if not actor_sd and eval_actor_sd:
        actor_sd = {k: v.clone() for k, v in eval_actor_sd.items()}
    if not eval_actor_sd and actor_sd:
        eval_actor_sd = {k: v.clone() for k, v in actor_sd.items()}

    # Populate static FlashSACActor exploration buffer `zeta_cdf` expected by MimicDuo strict=True loader
    cfg_d = meta.get("cfg", {}) or {}
    zeta_mu = float(cfg_d.get("noise_zeta_mu", 2.0))
    zeta_max = int(cfg_d.get("noise_zeta_max", 16))
    ns = torch.arange(1, zeta_max + 1, dtype=torch.float32)
    pmf = ns.pow(-zeta_mu)
    zeta_cdf = torch.cumsum(pmf / pmf.sum(), dim=0)
    if actor_sd and "zeta_cdf" not in actor_sd:
        actor_sd["zeta_cdf"] = zeta_cdf.clone()
    if eval_actor_sd and "zeta_cdf" not in eval_actor_sd:
        eval_actor_sd["zeta_cdf"] = zeta_cdf.clone()

    actor_obs_norm: dict[str, Any] | None = None
    if a_norm_arrs:
        nm = norms_meta.get("actor_obs_norm", {})
        actor_obs_norm = {
            "dim": int(nm.get("dim", a_norm_arrs["mean"].shape[0])),
            "eps": float(nm.get("eps", 1e-2)),
            "clip": float(nm.get("clip", 10.0)),
            "mean": a_norm_arrs["mean"],
            "var": a_norm_arrs["var"],
            "inv_std": a_norm_arrs["inv_std"],
            "count": float(nm.get("count", 0.0)),
        }

    payload: dict[str, Any] = {
        "iter": int(meta.get("iter", 0)),
        "updates": int(meta.get("updates", 0)),
        "actor_updates": int(meta.get("actor_updates", 0)),
        "env_steps": int(meta.get("env_steps", 0)),
        "wall_s": float(meta.get("wall_s", 0.0)),
        "train_wall_s": float(meta.get("train_wall_s", 0.0)),
        "compile_s": float(meta.get("compile_s", 0.0)),
        "peak_vram_gb": float(meta.get("peak_vram_gb", 0.0)),
        "actor_arch": meta.get("actor_arch", {}),
        "cfg": meta.get("cfg", {}),
        "args": meta.get("args", {}),
        "actor": actor_sd,
        "eval_actor": eval_actor_sd if eval_actor_sd else None,
        "actor_obs_norm": actor_obs_norm,
        "log_temp": float(meta.get("log_temp", 0.0)),
        "source_format": str(meta.get("format", "mimicduo_metal_ckpt_v1")),
    }

    if critic_sd:
        payload["critic"] = critic_sd
    if c_norm_arrs:
        cnm = norms_meta.get("critic_obs_norm", {})
        payload["critic_obs_norm"] = {
            "dim": int(cnm.get("dim", c_norm_arrs["mean"].shape[0])),
            "eps": float(cnm.get("eps", 1e-2)),
            "clip": float(cnm.get("clip", 10.0)),
            "mean": c_norm_arrs["mean"],
            "var": c_norm_arrs["var"],
            "inv_std": c_norm_arrs["inv_std"],
            "count": float(cnm.get("count", 0.0)),
        }
    return payload


def convert_bundle_to_pt(bundle_dir: str | Path, out_pt: str | Path) -> Path:
    """Materialize `out_pt` atomically via `torch.save`."""
    payload = build_torch_payload(bundle_dir)
    out = Path(out_pt).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing weights.npz and meta.json (default: script directory)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output PyTorch checkpoint path (e.g. ckpt_035000.pt)")
    args = ap.parse_args()
    out = convert_bundle_to_pt(args.bundle_dir, args.out)
    print(f"[convert_to_torch] wrote PyTorch checkpoint -> {out}")


if __name__ == "__main__":
    main()
'''


def _write_convert_script(out_dir: Path) -> Path:
    script_path = out_dir / "convert_to_torch.py"
    script_path.write_text(_CONVERT_TO_TORCH_SCRIPT, encoding="utf-8")
    try:
        mode = script_path.stat().st_mode
        script_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass
    return script_path


def export_models_to_torch_bundle(
    out_dir: str | Path,
    *,
    eval_actor: FlashSACActor | None = None,
    actor: FlashSACActor | None = None,
    actor_obs_norm: FastRunningNorm | None = None,
    critic: FlashSACDoubleCritic | None = None,
    critic_obs_norm: FastRunningNorm | None = None,
    log_temp: float = 0.0,
    cfg: dict[str, Any] | None = None,
    args: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Export live MLX modules directly into a portable PyTorch conversion bundle."""
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = save_mlx_checkpoint(
        odir,
        eval_actor=eval_actor,
        actor=actor,
        actor_obs_norm=actor_obs_norm,
        critic=critic,
        critic_obs_norm=critic_obs_norm,
        log_temp=log_temp,
        cfg=cfg,
        args=args,
        extra_meta=extra_meta,
    )
    script_path = _write_convert_script(odir)
    return {
        "bundle_dir": odir,
        "weights_npz": npz_path,
        "meta_json": meta_path,
        "convert_script": script_path,
    }


def export_checkpoint_to_torch_bundle(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    include_critic: bool = True,
) -> dict[str, Path]:
    """Export an existing MLX checkpoint (``.npz`` + ``meta.json``) into a portable PyTorch bundle."""
    src_npz, src_meta = resolve_mlx_checkpoint_paths(ckpt_path)
    meta = json.loads(src_meta.read_text(encoding="utf-8"))

    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    dst_npz = odir / "weights.npz"
    dst_meta = odir / "meta.json"

    arrays: dict[str, np.ndarray] = {}
    with np.load(src_npz, allow_pickle=False) as z:
        for k in z.files:
            if (not include_critic) and (k.startswith("critic/") or k.startswith("critic_obs_norm/")):
                continue
            arrays[k] = np.ascontiguousarray(z[k], dtype=np.float32)

    if not include_critic:
        meta["has_critic"] = False
        if isinstance(meta.get("norms"), dict):
            meta["norms"].pop("critic_obs_norm", None)

    meta["export_target"] = "mimicduo_torch_ckpt_v1"

    tmp_npz = dst_npz.with_name(dst_npz.name + ".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(dst_npz)

    tmp_meta = dst_meta.with_name(dst_meta.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_meta.replace(dst_meta)

    script_path = _write_convert_script(odir)
    return {
        "bundle_dir": odir,
        "weights_npz": dst_npz,
        "meta_json": dst_meta,
        "convert_script": script_path,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True, help="MimicDuo-Metal MLX checkpoint dir or .npz")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output portable bundle directory")
    ap.add_argument(
        "--no-critic",
        action="store_true",
        default=False,
        help="Omit critic and critic_obs_norm weights for smaller actor-only eval bundle",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = export_checkpoint_to_torch_bundle(
        args.ckpt,
        args.out_dir,
        include_critic=not args.no_critic,
    )
    print(
        f"[export_torch_ckpt] bundle ready -> {out['bundle_dir']}\n"
        f"  Run on PyTorch/CUDA host: python {out['convert_script'].name} --out ckpt_exported.pt"
    )


if __name__ == "__main__":
    main()
