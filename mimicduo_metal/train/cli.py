#!/usr/bin/env python3
"""MimicDuo-Metal training CLI entrypoint (`python -m mimicduo_metal.train.cli`)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx

from mimicduo_metal.eval.policy_runner import build_actor_arch_meta
from mimicduo_metal.train.config import build_argparser, config_from_args
from mimicduo_metal.train.runner import MimicDuoTrainer


def main(argv: list[str] | None = None) -> None:
    process_start = time.perf_counter()
    args = build_argparser().parse_args(argv)
    cfg = config_from_args(args)

    out_dir = Path(cfg.out).resolve()
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr = MimicDuoTrainer(cfg, metrics_path=out_dir / "metrics.jsonl")
    warmup_s = tr.warmup(steps=2)

    run_cfg: dict[str, Any] = {
        "cfg": cfg.to_dict(),
        "actor_arch": build_actor_arch_meta(tr.actor),
        "actor_obs_dim": tr.actor_obs_dim,
        "critic_obs_dim": tr.critic_obs_dim,
        "action_dim": tr.action_dim,
        "n_clips": tr.bones_lib.n_clips,
        "n_frames": tr.bones_lib.n_frames,
        "tier1_tables": tr.tier1_tables_path,
        "warmup_s": round(warmup_s, 3),
        "peak_mem_mb": round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2),
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")

    print(
        f"[MimicDuo-Metal] aobs={tr.actor_obs_dim} cobs={tr.critic_obs_dim} "
        f"dt={cfg.g1_dt}x{cfg.g1_substeps} W={cfg.num_envs} H={cfg.horizon}->{cfg.stage2_horizon or cfg.horizon} "
        f"vU={tr.v_updates}->{cfg.v_updates}x{cfg.v_batch_size} lrA={cfg.lr_actor} "
        f"clips={tr.bones_lib.n_clips} warmup={warmup_s:.2f}s "
        f"peak_mem={mx.get_peak_memory() / (1024.0 * 1024.0):.1f}MB",
        flush=True,
    )

    ckpt_iter_set = set(cfg.ckpt_iters)
    max_wall_s = float(cfg.max_wall_s) if float(cfg.max_wall_s) > 0.0 else None
    train_start = time.perf_counter()
    final_it = 0

    try:
        for it in range(1, int(cfg.iters) + 1):
            prev_h = tr.h
            prev_vu = tr.v_updates
            prev_ema = tr.ema_stream_activated
            prev_fail = tr.actor_fail_activated
            prev_rp = tr.reset_push_activated

            m = tr.step_iter(it)
            final_it = it
            train_wall_s = time.perf_counter() - train_start

            if (not prev_ema) and tr.ema_stream_activated:
                print(
                    f"[MimicDuo-Metal] Activated RealPhysicsEMAStream @ it={it} wall={train_wall_s:.1f}s "
                    f"(burn_in={cfg.ema_stream_burn_in} in {m['ema_stream_ms']:.1f}ms)",
                    flush=True,
                )
            if (not prev_fail) and tr.actor_fail_activated:
                print(
                    f"[MimicDuo-Metal] Activated Actor-Only Survival Boundary P={cfg.actor_fail_penalty:g} "
                    f"@ it={it} wall={train_wall_s:.1f}s",
                    flush=True,
                )
            if (not prev_rp) and tr.reset_push_activated:
                print(
                    f"[MimicDuo-Metal] Activated reset_push={cfg.reset_push:g}x{cfg.reset_push_size:g} "
                    f"@ it={it} wall={train_wall_s:.1f}s (scale={tr.reset_push_scale:g})",
                    flush=True,
                )
            if "exam_round" in m:
                print(
                    f"[MimicDuo-Metal EXAM #{m['exam_round']:2d} @ it={it} wall={train_wall_s:.1f}s "
                    f"({m['exam_ms']/1000.0:.2f}s)] swept={m['exam_swept']}/{tr.bones_lib.n_clips} "
                    f"real_falls={m.get('exam_real_falls', -1)} fail_risk={m.get('exam_fail_risk', -1)}",
                    flush=True,
                )
            if tr.h != prev_h or tr.v_updates != prev_vu:
                print(
                    f"[MimicDuo-Metal] Stage-2 switch @ it={it} wall={train_wall_s:.1f}s "
                    f"-> H={tr.h} vU={tr.v_updates}",
                    flush=True,
                )

            hit_ck_iter = it in ckpt_iter_set
            hit_ck_every = int(cfg.ckpt_every) > 0 and (it % int(cfg.ckpt_every) == 0)
            hit_wall = (max_wall_s is not None) and (train_wall_s >= max_wall_s)
            do_log = (
                (it == 1)
                or (it == int(cfg.iters))
                or (int(cfg.log_every) > 0 and (it % int(cfg.log_every) == 0))
                or hit_ck_iter
                or hit_wall
            )

            if do_log:
                print(
                    f"[mimicduo-metal] it={it:5d} aUpd={tr.actor_updates:5d} vUpd={tr.critic_updates:6d} "
                    f"steps={tr.env_steps/1e6:6.2f}M wall={train_wall_s:6.1f}s "
                    f"({m['total_iter_ms']:6.1f}ms/it: fwd={m['rollout_fwd_ms']:.1f} bwd={m['bptt_bwd_ms']:.1f} "
                    f"aOpt={m['actor_opt_ms']:.1f} cOpt={m['critic_opt_ms']:.1f}) "
                    f"rew={m['rew_mean']:.3f} v={m['v_mean']:.3f} vl={m['v_loss']:.3f} "
                    f"a={m['alpha']:.4f} |g|={m['phys_gnorm']:.3f} pv={m['phys_valid_frac']:.2f} "
                    f"sc={m['sc_cost']:.3f} mem={m['peak_mem_mb']:.0f}MB",
                    flush=True,
                )

            if hit_ck_iter or hit_ck_every:
                ck_path = ckpt_dir / f"ckpt_{it:06d}"
                tr.save_checkpoint(ck_path, it_num=it, train_wall_s=train_wall_s, warmup_s=warmup_s)
                print(
                    f"[MimicDuo-Metal] saved ckpt {ck_path.name} @ it={it} wall={train_wall_s:.1f}s",
                    flush=True,
                )

            if hit_wall:
                break

        train_wall_s = time.perf_counter() - train_start
        fin_dir = ckpt_dir / "final"
        tr.save_checkpoint(fin_dir, it_num=final_it, train_wall_s=train_wall_s, warmup_s=warmup_s)

        if cfg.profile_json:
            tr.profiler.write_summary(cfg.profile_json)
        else:
            tr.profiler.write_summary(out_dir / "profile_summary.json")

        run_cfg["final_iter"] = int(final_it)
        run_cfg["train_wall_s"] = round(train_wall_s, 3)
        run_cfg["total_e2e_s"] = round(time.perf_counter() - process_start, 3)
        run_cfg["peak_mem_mb"] = round(float(mx.get_peak_memory()) / (1024.0 * 1024.0), 2)
        (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")
        (out_dir / "DONE").write_text("done\n", encoding="utf-8")
    finally:
        tr.close()


if __name__ == "__main__":
    main()
