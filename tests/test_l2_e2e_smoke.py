"""L2 End-to-End Smoke Tests for MimicDuo-Metal Training, Cross-Sim Evaluation & Export.

Verifies the complete MimicDuo-Metal pipeline end-to-end on a real BONES-SEED mmap slice:
  1. `MimicDuoTrainer` full loop (`W=64`, `H=4 -> 8` at iter 5, `vU=2 -> 3`,
     `ema_stream_start_iter=4`, `actor_fail_start_iter=4`, `reset_push_start_iter=4`,
     `exam_start_iter=6` on real `data/bones_mmap_v1` subset + Tier-1 priors, saving `ckpt_000008`).
  2. Reloading `ckpt_000008` with `eval_motrixgrad.py` (16 clips) and `eval_mujoco_cpu.py`
     (`scON` & `scOFF`, 4 clips), plus `eval_sim2sim.py` paired Sim2Sim gap audit.
  3. Exporting `ckpt_000008` with `export_torch_ckpt.py` and validating the portable PyTorch bundle.
"""

from __future__ import annotations

import json
import math
import py_compile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mimicduo_metal.data.bones_motion import BonesMotionLibMLX, compute_names_sha256
from mimicduo_metal.data.constants import DEFAULT_BONES_MMAP_DIR
from mimicduo_metal.eval.eval_motrixgrad import evaluate_checkpoint_motrixgrad
from mimicduo_metal.eval.eval_mujoco_cpu import evaluate_checkpoint_mujoco_cpu
from mimicduo_metal.eval.eval_sim2sim import compare_sim2sim_jsons
from mimicduo_metal.eval.export_torch_ckpt import export_checkpoint_to_torch_bundle
from mimicduo_metal.eval.metrics import atomic_write_json
from mimicduo_metal.train.config import MimicDuoConfig
from mimicduo_metal.train.runner import MimicDuoTrainer


def _slice_real_bones_mmap(
    src_dir: Path,
    dst_dir: Path,
    *,
    n_pairs: int = 32,
    min_len: int = 80,
    max_len: int = 300,
) -> tuple[Path, Path]:
    """Slice `n_pairs` real mirror pairs (= 2 * n_pairs clips) from `data/bones_mmap_v1`.

    Writes a complete valid `bones_mmap_v1` directory plus a valid matching `tier1_tables.npz`.
    """
    src_meta = json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
    src_names: list[str] = json.loads((src_dir / "names.json").read_text(encoding="utf-8"))
    with np.load(src_dir / "clips.npz", allow_pickle=False) as cz:
        src_starts = np.asarray(cz["starts"], dtype=np.int64)
        src_lengths = np.asarray(cz["lengths"], dtype=np.int64)
    src_ref = np.memmap(
        src_dir / "ref.bin",
        dtype=np.float16,
        mode="r",
        shape=(int(src_meta["n_frames"]), int(src_meta["ref_cols"])),
    )

    name_to_idx = {n: i for i, n in enumerate(src_names)}
    chosen: list[int] = []
    seen_base: set[str] = set()
    for i, nm in enumerate(src_names):
        if nm.endswith("_M"):
            continue
        m_nm = nm + "_M"
        j = name_to_idx.get(m_nm)
        if j is None or nm in seen_base:
            continue
        li, lj = int(src_lengths[i]), int(src_lengths[j])
        if min_len <= li <= max_len and min_len <= lj <= max_len:
            chosen.append(i)
            chosen.append(j)
            seen_base.add(nm)
            if len(chosen) >= 2 * n_pairs:
                break

    assert len(chosen) == 2 * n_pairs, f"Could only find {len(chosen)//2} suitable mirror pairs in {src_dir}"

    dst_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    starts: list[int] = []
    lengths: list[int] = []
    chunks: list[np.ndarray] = []
    cur = 0
    for idx in chosen:
        s = int(src_starts[idx])
        l = int(src_lengths[idx])
        names.append(src_names[idx])
        starts.append(cur)
        lengths.append(l)
        chunks.append(np.array(src_ref[s : s + l], dtype=np.float16, copy=True))
        cur += l

    ref_all = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float16)
    (dst_dir / "ref.bin").write_bytes(ref_all.tobytes())
    (dst_dir / "names.json").write_text(json.dumps(names, separators=(",", ":")), encoding="utf-8")
    np.savez(
        dst_dir / "clips.npz",
        starts=np.asarray(starts, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int64),
    )
    names_sha = compute_names_sha256(names)
    meta = {
        "format": "bones_mmap_v1",
        "n_frames": int(ref_all.shape[0]),
        "n_clips": len(names),
        "ref_cols": int(ref_all.shape[1]),
        "ref_dtype": "float16",
        "names_sha256": names_sha,
        "names_sha256_format": "compact_json_v1",
        "n_mirror_pairs": n_pairs,
    }
    (dst_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Build valid subset Tier-1 tables matching `names_sha` and clip frame spans
    n_clips = len(names)
    mom_clips = np.arange(0, min(18, n_clips), dtype=np.int32)
    mom_first = np.array([starts[c] + 10 for c in mom_clips], dtype=np.int32)
    mom_last = np.array([starts[c] + lengths[c] - 5 for c in mom_clips], dtype=np.int32)
    mom_off = np.array([0, 6, 6, 6, 12, 12, len(mom_clips), len(mom_clips)], dtype=np.int32)
    mom_active_kinds = np.array([0, 3, 5], dtype=np.int32)

    post_clips = np.arange(0, min(16, n_clips), dtype=np.int32)
    post_first = np.array([starts[c] + 5 for c in post_clips], dtype=np.int32)
    post_last = np.array([starts[c] + lengths[c] - 5 for c in post_clips], dtype=np.int32)
    post_off = np.array([0, 4, 8, 12, len(post_clips)], dtype=np.int32)

    tier1_path = dst_dir / "tier1_tables.npz"
    np.savez(
        tier1_path,
        format=np.array("mimicduo_tier1_tables_v1"),
        n_clips=np.int64(n_clips),
        names_sha256=np.array(names_sha),
        mom_off=mom_off,
        mom_clip=mom_clips,
        mom_first=mom_first,
        mom_last=mom_last,
        mom_active_kinds=mom_active_kinds,
        post_off=post_off,
        post_clip=post_clips,
        post_first=post_first,
        post_last=post_last,
    )
    return dst_dir, tier1_path


@pytest.fixture(scope="module")
def l2_e2e_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run one end-to-end MimicDuoTrainer smoke run (W=64, 8 iters) on a real BONES-SEED slice."""
    src_dir = Path(DEFAULT_BONES_MMAP_DIR).resolve()
    if not (src_dir / "ref.bin").is_file():
        pytest.skip(f"Real BONES mmap directory not present: {src_dir}")

    root = tmp_path_factory.mktemp("l2_e2e_smoke")
    subset_dir, tier1_path = _slice_real_bones_mmap(src_dir, root / "bones_subset", n_pairs=32)
    run_dir = root / "train_run"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = MimicDuoConfig(
        out=str(run_dir),
        seed=0,
        mmap_dir=str(subset_dir),
        tier1_tables=str(tier1_path),
        iters=8,
        log_every=2,
        ckpt_iters=(8,),
        num_envs=64,
        horizon=4,
        stage2_horizon=8,
        stage2_switch_iter=5,
        early_v_updates=2,
        v_updates=3,
        v_batch_size=128,
        max_episode_steps=100,
        # Smaller networks for fast smoke test while keeping exact 1704D / 922D obs & architecture
        actor_hidden_dims=(256, 128),
        goal_enc_hidden=(128, 64),
        critic_hidden=128,
        critic_blocks=2,
        # Trigger every scheduled subsystem inside 8 iterations
        ema_stream_start_iter=4,
        ema_stream_width=32,
        ema_stream_steps=2,
        ema_stream_burn_in=4,
        actor_fail_start_iter=4,
        reset_push_start_iter=4,
        reset_push_ramp_iters=4,
        exam_start_iter=6,
        exam_every_iters=10,
        exam_every_iters_stage2=10,
        exam_width=32,
        exam_first_frac=0.5,
        exam_segment=200,
        exam_runup=10,
        review_start_iters=2,
    )

    tr = MimicDuoTrainer(cfg, metrics_path=run_dir / "metrics.jsonl")
    iter_metrics: list[dict[str, Any]] = []
    transitions: dict[str, int] = {}
    try:
        warmup_s = tr.warmup(steps=2)
        assert warmup_s > 0.0

        for it in range(1, 9):
            prev_h = tr.h
            prev_vu = tr.v_updates
            prev_ema = tr.ema_stream_activated
            prev_fail = tr.actor_fail_activated
            prev_rp = tr.reset_push_activated

            m = tr.step_iter(it)
            iter_metrics.append(m)

            if (not prev_ema) and tr.ema_stream_activated:
                transitions["ema_stream"] = it
            if (not prev_fail) and tr.actor_fail_activated:
                transitions["actor_fail"] = it
            if (not prev_rp) and tr.reset_push_activated:
                transitions["reset_push"] = it
            if tr.h != prev_h or tr.v_updates != prev_vu:
                transitions["stage2_switch"] = it
            if "exam_round" in m:
                transitions["exam"] = it

        ckpt_dir = run_dir / "ckpt" / "ckpt_000008"
        tr.save_checkpoint(ckpt_dir, it_num=8, train_wall_s=1.0, warmup_s=warmup_s)
        profile_path = tr.profiler.write_summary(run_dir / "profile_summary.json")
    finally:
        tr.close()

    return {
        "root": root,
        "subset_dir": subset_dir,
        "run_dir": run_dir,
        "ckpt_dir": ckpt_dir,
        "profile_path": profile_path,
        "iter_metrics": iter_metrics,
        "transitions": transitions,
        "actor_obs_dim": tr.actor_obs_dim,
        "critic_obs_dim": tr.critic_obs_dim,
    }


def test_l2_trainer_e2e_schedules_and_checkpoint(l2_e2e_artifacts: dict[str, Any]) -> None:
    """Verify W=64 training loop, all scheduled transitions, finite metrics, profiler & checkpoint."""
    assert l2_e2e_artifacts["actor_obs_dim"] == 1704
    assert l2_e2e_artifacts["critic_obs_dim"] == 922

    transitions = l2_e2e_artifacts["transitions"]
    assert transitions.get("ema_stream") == 4, f"Expected EMAStream activation at iter 4, got {transitions}"
    assert transitions.get("actor_fail") == 4, f"Expected actor_fail activation at iter 4, got {transitions}"
    assert transitions.get("reset_push") == 4, f"Expected reset_push activation at iter 4, got {transitions}"
    assert transitions.get("stage2_switch") == 5, f"Expected H=4->8 switch at iter 5, got {transitions}"
    assert transitions.get("exam") == 6, f"Expected BonesFastExam at iter 6, got {transitions}"

    metrics = l2_e2e_artifacts["iter_metrics"]
    assert len(metrics) == 8

    # Check H=4 (vU=2) for iters 1..5, then H=8 (vU=3) for iters 6..8
    for m in metrics[:5]:
        assert m["horizon"] == 4
        assert m["v_updates"] == 2
    for m in metrics[5:]:
        assert m["horizon"] == 8
        assert m["v_updates"] == 3

    # Check exam metrics at iter 6
    m6 = metrics[5]
    assert m6["exam_round"] == 1
    assert m6["exam_swept"] >= 16
    assert m6["exam_ms"] > 0.0

    # Check EMA stream ran at iter 4..8
    for m in metrics[3:]:
        assert m["ema_stream_ms"] > 0.0

    # Strict finiteness across all iterations
    for m in metrics:
        for k in (
            "rew_mean",
            "term_rate",
            "v_loss",
            "v_mean",
            "entropy",
            "alpha",
            "phys_gnorm",
            "phys_valid_frac",
            "sc_cost",
            "total_iter_ms",
            "peak_mem_mb",
        ):
            val = float(m[k])
            assert math.isfinite(val), f"Non-finite metric {k}={val} at iter {m['iter']}"
        assert 0.0 < float(m["phys_valid_frac"]) <= 1.01
        assert float(m["alpha"]) > 0.0

    # Verify metrics.jsonl & profile_summary.json
    metrics_lines = (l2_e2e_artifacts["run_dir"] / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) == 8
    prof = json.loads(l2_e2e_artifacts["profile_path"].read_text(encoding="utf-8"))
    assert prof["total_recorded"] == 8
    assert "rollout_fwd_ms" in prof and "bptt_bwd_ms" in prof and "total_iter_ms" in prof

    # Verify checkpoint files & contents
    ckpt_dir: Path = l2_e2e_artifacts["ckpt_dir"]
    assert (ckpt_dir / "weights.npz").is_file()
    assert (ckpt_dir / "meta.json").is_file()
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["iter"] == 8
    assert meta["has_critic"] is True
    with np.load(ckpt_dir / "weights.npz", allow_pickle=False) as z:
        keys = set(z.files)
        assert any(k.startswith("eval_actor/") for k in keys)
        assert any(k.startswith("actor/") for k in keys)
        assert any(k.startswith("critic/") for k in keys)
        assert "actor_obs_norm/mean" in keys
        assert "critic_obs_norm/mean" in keys
        for k in z.files:
            assert np.all(np.isfinite(z[k])), f"Non-finite weight in checkpoint: {k}"


def test_l2_eval_motrixgrad_16clips(l2_e2e_artifacts: dict[str, Any]) -> None:
    """Reload ckpt_000008 and evaluate 16 clips on Metal MotrixGrad."""
    ckpt_dir: Path = l2_e2e_artifacts["ckpt_dir"]
    subset_dir: Path = l2_e2e_artifacts["subset_dir"]

    res, per_clip = evaluate_checkpoint_motrixgrad(
        ckpt_dir,
        dataset="bones_seed",
        bones_dir=subset_dir,
        policy_mode="ema",
        compute_dtype="fp32",
        num_envs=16,
        stratified=16,
        max_steps=60,
    )
    assert res["n_clips"] == 16
    assert len(per_clip) == 16
    assert res["simulator"] == "motrixgrad_metal"
    assert res["self_contact_probe_enabled"] is True
    for k in (
        "norm_return",
        "norm_return_framew",
        "success_rate_pct",
        "strict_success_rate_pct",
        "alive_frac_pct",
        "E_mpjpe_mm",
        "jerr_rad",
        "action_rate",
        "self_contact_rate_pct",
        "eval_s",
    ):
        assert math.isfinite(float(res[k])), f"Non-finite MotrixGrad eval metric {k}={res[k]}"


def test_l2_paired_mujoco_cpu_and_sim2sim(l2_e2e_artifacts: dict[str, Any]) -> None:
    """Reload ckpt_000008, run MotrixGrad + MuJoCo CPU (scON & scOFF) on 4 clips, and audit Sim2Sim gap."""
    ckpt_dir: Path = l2_e2e_artifacts["ckpt_dir"]
    subset_dir: Path = l2_e2e_artifacts["subset_dir"]
    eval_dir: Path = l2_e2e_artifacts["root"] / "eval_out"
    eval_dir.mkdir(parents=True, exist_ok=True)

    mg_res, mg_pc = evaluate_checkpoint_motrixgrad(
        ckpt_dir,
        dataset="bones_seed",
        bones_dir=subset_dir,
        policy_mode="ema",
        compute_dtype="fp32",
        num_envs=4,
        stratified=4,
        max_steps=60,
    )
    mg_json = eval_dir / "mg_4clips.json"
    atomic_write_json(mg_json, {**mg_res, "per_clip": mg_pc})

    for sc_mode, sc_tag in (("on", "scON"), ("off", "scOFF")):
        mj_res, mj_pc = evaluate_checkpoint_mujoco_cpu(
            ckpt_dir,
            dataset="bones_seed",
            bones_dir=subset_dir,
            policy_mode="ema",
            sc_mode=sc_mode,
            stratified=4,
            max_steps=60,
            workers=2,
            mlx_device="cpu",
        )
        assert mj_res["n_clips"] == 4
        assert mj_res["self_collision_physics"] is (sc_mode == "on")
        assert len(mj_pc) == 4
        assert set(mj_pc.keys()) == set(mg_pc.keys())

        mj_json = eval_dir / f"mj_4clips_{sc_tag}.json"
        atomic_write_json(mj_json, {**mj_res, "per_clip": mj_pc})

        s2s = compare_sim2sim_jsons(mg_json, mj_json)
        s2s_json = eval_dir / f"sim2sim_{sc_tag}.json"
        atomic_write_json(s2s_json, s2s)

        ps = s2s["paired_stats"]
        assert ps["n_paired_clips"] == 4
        cm = ps["confusion_pass_fail"]
        assert cm["both_pass"] + cm["only_mujoco_fail"] + cm["only_motrixgrad_fail"] + cm["both_fail"] == 4
        assert math.isfinite(float(ps["rmse_clip_return_diff"]))
        assert math.isfinite(float(ps["pearson_r_norm_return"]))
        assert math.isfinite(float(s2s["delta_mujoco_minus_motrixgrad"]["norm_return"]))
        assert s2s["mujoco_self_collision_physics"] is (sc_mode == "on")


def test_l2_export_torch_bundle(l2_e2e_artifacts: dict[str, Any]) -> None:
    """Export ckpt_000008 to a portable PyTorch conversion bundle and verify integrity."""
    ckpt_dir: Path = l2_e2e_artifacts["ckpt_dir"]
    bundle_dir: Path = l2_e2e_artifacts["root"] / "torch_bundle_full"
    out = export_checkpoint_to_torch_bundle(ckpt_dir, bundle_dir, include_critic=True)

    assert out["weights_npz"].is_file()
    assert out["meta_json"].is_file()
    assert out["convert_script"].is_file()
    py_compile.compile(str(out["convert_script"]), doraise=True)

    meta = json.loads(out["meta_json"].read_text(encoding="utf-8"))
    assert meta["export_target"] == "mimicduo_torch_ckpt_v1"
    assert meta["has_critic"] is True
    assert meta["iter"] == 8

    with np.load(out["weights_npz"], allow_pickle=False) as z:
        keys = set(z.files)
        assert any(k.startswith("eval_actor/") for k in keys)
        assert any(k.startswith("actor/") for k in keys)
        assert any(k.startswith("critic/") for k in keys)
        assert "actor_obs_norm/mean" in keys
        assert "critic_obs_norm/mean" in keys
        for k in z.files:
            assert z[k].dtype == np.float32
            assert np.all(np.isfinite(z[k]))

    # Also test actor-only export (--no-critic)
    bundle_no_c = l2_e2e_artifacts["root"] / "torch_bundle_actor_only"
    out_nc = export_checkpoint_to_torch_bundle(ckpt_dir, bundle_no_c, include_critic=False)
    meta_nc = json.loads(out_nc["meta_json"].read_text(encoding="utf-8"))
    assert meta_nc["has_critic"] is False
    with np.load(out_nc["weights_npz"], allow_pickle=False) as z:
        assert not any(k.startswith("critic/") or k.startswith("critic_obs_norm/") for k in z.files)
        assert any(k.startswith("eval_actor/") for k in z.files)
