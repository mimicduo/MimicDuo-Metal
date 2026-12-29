"""Paired MotrixGrad vs MuJoCo Sim2Sim Gap Auditor for MimicDuo-Metal.

Compares two MimicDuo evaluation JSON files (e.g. MotrixGrad Metal vs CPU MuJoCo 4.2.0 or
MuJoCo-Warp) sharing the standard MimicDuo per-clip JSON schema:
  - Aggregate deltas ``(mujoco - motrixgrad)`` across all tracking, kinematics, & SC metrics
  - Per-clip paired return agreement: ``mean_clip_return_diff``, ``mean_abs_clip_return_diff``
    (MAE), ``rmse_clip_return_diff`` (RMSE), and Pearson ``r``
  - Per-clip paired MPJPE agreement (when ``mean_mpjpe_mm`` is present)
  - Standard pass/fail 2x2 confusion matrix + strict pass/fail 2x2 confusion matrix
  - Atomic JSON output matching ``MimicDuo/scripts/eval_sim2sim_gap.py``.

Usage:
    python -m mimicduo_metal.eval.eval_sim2sim \
        --motrixgrad-json eval_out/bones_motrixgrad.json \
        --mujoco-json eval_out/bones_mujoco_cpu_scON.json \
        --out eval_out/sim2sim_gap.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mimicduo_metal.eval.metrics import atomic_write_json

DELTA_KEYS: tuple[str, ...] = (
    "norm_return",
    "norm_return_framew",
    "success_rate_pct",
    "strict_success_rate_pct",
    "alive_frac_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "jerr_rad",
    "E_ori_body_deg",
    "E_ori_root_deg",
    "action_rate",
    "self_contact_rate_pct",
)

SUMMARY_EXTRA_KEYS: tuple[str, ...] = (
    "n_clips",
    "n_failed",
    "eval_s",
    "ret_min",
    "ret_p1",
    "ret_p5",
    "ret_p10",
    "ret_median",
    "ret_p90",
    "self_contact_pairs_per_step",
    "clips_with_self_contact_pct",
)


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 1.0
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 and sy <= 1e-12:
        return 1.0
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return float(np.clip(r, -1.0, 1.0)) if np.isfinite(r) else 0.0


def compare_sim2sim_results(
    motrixgrad_res: Mapping[str, Any],
    mujoco_res: Mapping[str, Any],
    *,
    motrixgrad_label: str = "motrixgrad",
    mujoco_label: str = "mujoco",
) -> dict[str, Any]:
    """Compare two in-memory MimicDuo evaluation result dicts and compute exact Sim2Sim gap stats."""
    present_keys = [k for k in DELTA_KEYS if k in motrixgrad_res and k in mujoco_res]
    delta = {k: round(float(mujoco_res[k]) - float(motrixgrad_res[k]), 5) for k in present_keys}

    mg_pc = motrixgrad_res.get("per_clip")
    mj_pc = mujoco_res.get("per_clip")
    paired_stats: dict[str, Any] = {}
    if isinstance(mg_pc, Mapping) and isinstance(mj_pc, Mapping):
        names = sorted(set(mg_pc.keys()) & set(mj_pc.keys()))
        if names:
            r_mg = np.array([float(mg_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            r_mj = np.array([float(mj_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            f_mg = np.array([bool(mg_pc[k]["failed"]) for k in names], dtype=bool)
            f_mj = np.array([bool(mj_pc[k]["failed"]) for k in names], dtype=bool)

            diff = r_mj - r_mg
            pearson_r = _safe_pearson_r(r_mg, r_mj)
            both_pass = int((~f_mg & ~f_mj).sum())
            only_mj_fail = int((~f_mg & f_mj).sum())
            only_mg_fail = int((f_mg & ~f_mj).sum())
            both_fail = int((f_mg & f_mj).sum())
            agree_pct = 100.0 * float(both_pass + both_fail) / float(len(names))

            paired_stats = {
                "n_paired_clips": int(len(names)),
                "pearson_r_norm_return": round(pearson_r, 5),
                "mean_clip_return_diff_mj_minus_mg": round(float(diff.mean()), 6),
                "mean_abs_clip_return_diff": round(float(np.abs(diff).mean()), 6),
                "rmse_clip_return_diff": round(float(np.sqrt(np.mean(diff * diff))), 6),
                # 2x2 standard pass/fail confusion matrix
                "confusion_pass_fail": {
                    "both_pass": both_pass,
                    "only_mujoco_fail": only_mj_fail,
                    "only_motrixgrad_fail": only_mg_fail,
                    "both_fail": both_fail,
                    "agreement_pct": round(agree_pct, 4),
                },
                # Flat keys compatible with MimicDuo/scripts/eval_sim2sim_gap.py
                "both_pass_clips": both_pass,
                "only_mujoco_fail_clips": only_mj_fail,
                "only_motrixgrad_fail_clips": only_mg_fail,
                "both_fail_clips": both_fail,
            }

            if all("strict_success" in mg_pc[k] and "strict_success" in mj_pc[k] for k in names):
                s_mg = np.array([bool(mg_pc[k]["strict_success"]) for k in names], dtype=bool)
                s_mj = np.array([bool(mj_pc[k]["strict_success"]) for k in names], dtype=bool)
                bs_pass = int((s_mg & s_mj).sum())
                omj_sfail = int((s_mg & ~s_mj).sum())
                omg_sfail = int((~s_mg & s_mj).sum())
                bs_fail = int((~s_mg & ~s_mj).sum())
                paired_stats["confusion_strict_pass_fail"] = {
                    "both_strict_pass": bs_pass,
                    "only_mujoco_strict_nonpass": omj_sfail,
                    "only_motrixgrad_strict_nonpass": omg_sfail,
                    "both_strict_nonpass": bs_fail,
                    "agreement_pct": round(100.0 * float(bs_pass + bs_fail) / float(len(names)), 4),
                }
                paired_stats["both_strict_pass_clips"] = bs_pass
                paired_stats["only_mujoco_strict_nonpass_clips"] = omj_sfail
                paired_stats["only_motrixgrad_strict_nonpass_clips"] = omg_sfail
                paired_stats["both_strict_nonpass_clips"] = bs_fail

            if all("mean_mpjpe_mm" in mg_pc[k] and "mean_mpjpe_mm" in mj_pc[k] for k in names):
                m_mg = np.array([float(mg_pc[k]["mean_mpjpe_mm"]) for k in names], dtype=np.float64)
                m_mj = np.array([float(mj_pc[k]["mean_mpjpe_mm"]) for k in names], dtype=np.float64)
                mdiff = m_mj - m_mg
                paired_stats["pearson_r_mpjpe_mm"] = round(_safe_pearson_r(m_mg, m_mj), 5)
                paired_stats["mean_clip_mpjpe_diff_mm"] = round(float(mdiff.mean()), 4)
                paired_stats["mean_abs_clip_mpjpe_diff_mm"] = round(float(np.abs(mdiff).mean()), 4)
                paired_stats["rmse_clip_mpjpe_diff_mm"] = round(float(np.sqrt(np.mean(mdiff * mdiff))), 4)

    summary_keys = list(present_keys) + [k for k in SUMMARY_EXTRA_KEYS if k not in present_keys]
    return {
        "mode": "paired_sim2sim_audit",
        "method": mujoco_res.get("method", motrixgrad_res.get("method", "mimicduo")),
        "ckpt": mujoco_res.get("ckpt", motrixgrad_res.get("ckpt")),
        "policy_mode": mujoco_res.get("policy_mode", motrixgrad_res.get("policy_mode")),
        "mujoco_self_collision_physics": bool(mujoco_res.get("self_collision_physics", False)),
        motrixgrad_label: {k: motrixgrad_res[k] for k in summary_keys if k in motrixgrad_res},
        mujoco_label: {k: mujoco_res[k] for k in summary_keys if k in mujoco_res},
        "delta_mujoco_minus_motrixgrad": delta,
        "paired_stats": paired_stats,
    }


def compare_sim2sim_jsons(
    motrixgrad_json: str | Path,
    mujoco_json: str | Path,
) -> dict[str, Any]:
    """Load two MimicDuo evaluation JSON files and compute exact Sim2Sim gap statistics."""
    mg_p = Path(motrixgrad_json).resolve()
    mj_p = Path(mujoco_json).resolve()
    mg_res = json.loads(mg_p.read_text(encoding="utf-8"))
    mj_res = json.loads(mj_p.read_text(encoding="utf-8"))
    out = compare_sim2sim_results(mg_res, mj_res)
    out["motrixgrad_json"] = str(mg_p)
    out["mujoco_json"] = str(mj_p)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--motrixgrad-json",
        "--g1cuda-json",
        dest="motrixgrad_json",
        type=Path,
        required=True,
        help="MotrixGrad evaluation JSON (with per_clip for paired stats)",
    )
    ap.add_argument(
        "--mujoco-json",
        "--mjwarp-json",
        dest="mujoco_json",
        type=Path,
        required=True,
        help="MuJoCo CPU / MuJoCo-Warp evaluation JSON (with per_clip for paired stats)",
    )
    ap.add_argument("--out", "--out-json", dest="out", type=Path, required=True, help="Output Sim2Sim JSON path")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = compare_sim2sim_jsons(args.motrixgrad_json, args.mujoco_json)
    atomic_write_json(args.out, payload)
    ps = payload.get("paired_stats", {})
    d = payload["delta_mujoco_minus_motrixgrad"]
    print(
        f"[SIM2SIM] paired={ps.get('n_paired_clips', 'N/A')} "
        f"dRet={d.get('norm_return', 0.0):+.5f} "
        f"dMPJPE={d.get('E_mpjpe_mm', 0.0):+.3f}mm "
        f"RMSE={ps.get('rmse_clip_return_diff', 'N/A')} "
        f"r={ps.get('pearson_r_norm_return', 'N/A')} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
