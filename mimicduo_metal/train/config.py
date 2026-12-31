"""Frozen MimicDuo paper training configuration & CLI argument parsing for MimicDuo-Metal.

Every default matches the canonical frozen MimicDuo paper recipe (`configs/train.sh`)
on Apple Silicon Metal + MLX, with ZERO PyTorch/Triton/FP8/C51/Sobolev dead code.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mimicduo_metal.data.constants import (
    DEFAULT_BAKED_CAPSULES,
    DEFAULT_BAKED_MODEL,
    DEFAULT_BONES_MMAP_DIR,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_int_tuple(val: str | tuple[int, ...] | list[int] | None, *, allow_zero: bool = False) -> tuple[int, ...]:
    """Parse a comma-separated string or sequence of ints into a tuple."""
    if val is None:
        return ()
    if isinstance(val, (tuple, list)):
        out = [int(x) for x in val]
    else:
        s = str(val).strip()
        if not s:
            return ()
        out = [int(tok.strip()) for tok in s.split(",") if tok.strip()]
    if not allow_zero:
        out = [x for x in out if x > 0]
    return tuple(out)


def resolve_tier1_tables_path(
    explicit_arg: str | Path | None,
    mmap_dir: str | Path | None,
    *,
    shares_active: bool,
) -> str | None:
    """Resolve offline Tier-1 prior tables `.npz` with strict explicit-path precedence.

    1. If `explicit_arg` is provided, ALWAYS use it and fail fast if missing.
    2. Otherwise, if `shares_active` is True, auto-discover `mmap_dir/tier1_tables.npz`
       (or `mmap_dir/prior_tables.npz`); fail fast if not found.
    3. If `shares_active` is False, return None.
    """
    if explicit_arg is not None and str(explicit_arg).strip():
        p = Path(str(explicit_arg)).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --tier1-tables not found: {p}")
        return str(p)
    if shares_active:
        if mmap_dir is not None and str(mmap_dir).strip():
            mdir = Path(str(mmap_dir)).expanduser().resolve()
            for fname in ("tier1_tables.npz", "prior_tables.npz"):
                cand = mdir / fname
                if cand.is_file():
                    return str(cand)
        raise ValueError(
            "Tier-1 moments/postures shares are > 0, but --tier1-tables was not provided "
            "and no cached tier1_tables.npz exists in --mmap-dir. "
            "Pass --tier1-tables <path>, or pass --allow-no-priors for a no-priors ablation."
        )
    return None


@dataclass
class MimicDuoConfig:
    """Canonical frozen MimicDuo two-horizon training configuration on Metal + MLX."""

    # 1. Run, Data & Checkpointing
    out: str = "runs/mimicduo_metal"
    seed: int = 0
    mmap_dir: str = str(DEFAULT_BONES_MMAP_DIR)
    tier1_tables: str = ""
    curriculum_cache: str = ""
    allow_no_priors: bool = False
    iters: int = 35000
    max_wall_s: float = 0.0
    log_every: int = 200
    ckpt_every: int = 0
    ckpt_iters: tuple[int, ...] = (3950, 4000, 4700, 6500, 15000, 25000, 35000)
    save_critic_in_ckpt: bool = True
    profile_json: str = ""
    sync_phase_timers: bool = False
    use_saved_actor_cache: bool = True
    compute_dtype: str = "bfloat16"

    # 2. Physics, Two-Horizon Schedule & Capsule Self-Collision
    num_envs: int = 2048
    horizon: int = 12
    stage2_horizon: int = 24
    stage2_switch_iter: int = 2300
    max_episode_steps: int = 500
    g1_model: str = str(DEFAULT_BAKED_MODEL)
    g1_dt: float = 0.005
    g1_substeps: int = 4
    g1_max_iters: int = 12
    train_floor_friction: float = 0.3
    bare_sim: bool = False
    dr: bool = True
    obs_noise: bool = True
    reset_noise: bool = True

    sc_bin: str = str(DEFAULT_BAKED_CAPSULES)
    sc_leg_margin: float = 0.024
    sc_leg_weight: float = 0.78
    sc_body_floor: float = 0.0015
    sc_body_margin: float = 0.008
    sc_body_weight: float = 0.102
    sc_project_soft_limits: bool = True
    sc_soft_limit_ratio: float = 0.90
    w_q_track: float = 0.20
    q_track_deadzone: float = 0.18

    # 3. Smooth Survival Boundary (Actor-only) & Delayed Reset Push
    actor_fail_start_iter: int = 2000
    actor_fail_penalty: float = 0.75
    actor_fail_tau_z: float = 0.015
    actor_fail_tau_g: float = 0.03

    reset_push: float = 0.25
    reset_push_size: float = 1.6
    reset_push_no_start: bool = True
    reset_push_start_iter: int = 2000
    reset_push_init_scale: float = 0.25
    reset_push_ramp_iters: int = 2500

    # 4. Reward, TD(lambda) & Critic
    w_action_rate: float = -0.10
    term_penalty: tuple[float, float, float] = (2.0, 0.08, 0.10)
    gamma: float = 0.98
    td_lambda: float = 0.95
    critic_hidden: int = 384
    critic_blocks: int = 2
    num_atoms: int = 32
    v_min: float = -5.0
    v_max: float = 5.0
    hlg_sigma_ratio: float = 0.75
    zero_init_critic_head: bool = True
    early_v_updates: int = 2
    v_updates: int = 3
    v_batch_size: int = 4096
    v_buf_iters: int = 2
    tau: float = 0.05

    # 5. Actor Architecture
    obs_hist: int = 10
    goal_offsets: tuple[int, ...] = (0, 1, 2, 3, 8, 16, 28, 44)
    goal_enc_dim: int = 64
    goal_enc_hidden: tuple[int, ...] = (512, 256)
    pi_skip: int = 3
    actor_pi_body: bool = True
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    action_head_beta: float = 1.0
    action_range: float = 2.0
    actor_mean_scale: float = 0.25
    log_std_min: float = -5.0
    log_std_max: float = 0.5
    std_bias_init: float = 0.0
    obs_norm_eps: float = 1e-2

    # 6. Optimizer, LR, EMA & Entropy Schedules
    muon_steps: int = 3
    muon_lr_mult: float = 1.0
    pi_muon_in: bool = True
    pi_white: float = 0.2
    pi_white_every: int = 10
    pi_white_in_only: bool = True
    actor_wd: float = 0.0
    lr_actor: float = 1.25e-3
    lr_actor_mid: float = 2.1e-4
    lr_actor_end: float = 2.0e-5
    lr_critic: float = 1.3e-3
    lr_critic_mid: float = 3.8e-4
    lr_critic_end: float = 3.0e-5
    lr_mid_iters: int = 3800
    lr_decay_iters: int = 35000
    lr_warmup_iters: int = 0
    temp_lr_decay_iters: int = 0
    ema_tau_start: float = 0.18
    ema_tau_mid: float = 0.007
    actor_ema_tau: float = 0.004
    ema_mid_steps: int = 3200
    ema_end_steps: int = 13000
    ema_ramp_steps: int = 5500
    target_sigma: float = 0.15
    temp_init: float = 0.005
    grad_clip: float = 10.0
    rms_clip_kappa: float = 2.0

    # 7. Failure Curriculum, Tier-1 Priors & Startup Alignment
    reset_sampling: str = "failure_curriculum"
    tier1_moments_share: float = 0.30
    tier1_moments_late_share: float = 0.20
    tier1_postures_share: float = 0.15
    tier1_postures_late_share: float = 0.10
    tier1_stage2_scale: float = 1.0

    review_share: float = 0.15
    review_share_end: float = 0.30
    reverse_share: float = 0.05
    reverse_share_end: float = 0.10
    review_capacity: int = 4096
    review_start_iters: int = 40
    review_levels: int = 2
    review_recent: int = 3
    reverse_max_lead: int = 8
    reverse_top_k: int = 512
    frontier_share: float = 0.25
    frontier_share_end: float = 0.45
    frontier_win_frames: int = 50
    hard_floor_q: float = 0.001
    stage2_start_iter: int = 3000
    stage2_ramp_iters: int = 1400
    stage2_real_falls_only: bool = True
    stage2_real_falls_thresh: int = 200
    real_fall_fallback_top_k: int = 2048

    fresh_mode: str = "at_start_unaliased"
    frame0_align_frac: float = 0.35
    mid_pa_jitter: float = 0.35
    mid_hist_from_ref: bool = True

    # 8. Real-Physics Incremental Exam
    exam_width: int = 16384
    exam_segment: int = 1000
    exam_runup: int = 50
    exam_incremental: bool = True
    exam_near_thresh: float = 0.35
    exam_rot_period: int = 8
    exam_first_frac: float = 0.25
    exam_start_iter: int = 2000
    exam_every_iters: int = 1800
    exam_every_iters_stage2: int = 1500
    exam_risk_thresh: float = 0.60
    exam_fall_boost: float = 0.0
    exam_reexam_mirror: bool = True
    exam_track_ori_bad: bool = False
    exam_ori_bad_thresh: int = 10

    # 9. EMA Deployment Stream & Oracle Branch
    ema_stream_frac: float = 0.25
    ema_stream_width: int = 2048
    ema_stream_steps: int = 2
    ema_stream_burn_in: int = 150
    ema_stream_start_iter: int = 1800
    ema_stream_priority_mix: float = 0.0
    oracle_branch_frac: float = 0.35
    oracle_hard_frac: float = 0.50
    oracle_hard_frac_end: float = 0.65

    def apply_overrides(self) -> "MimicDuoConfig":
        """Apply explicit `--allow-no-priors` and `--bare-sim` overrides in-place."""
        if self.allow_no_priors:
            self.tier1_moments_share = 0.0
            self.tier1_moments_late_share = 0.0
            self.tier1_postures_share = 0.0
            self.tier1_postures_late_share = 0.0
            self.tier1_tables = ""
        if self.bare_sim:
            self.dr = False
            self.obs_noise = False
            self.reset_noise = False
            self.train_floor_friction = 1.0
            self.sc_leg_weight = 0.0
            self.sc_body_weight = 0.0
            self.w_q_track = 0.0
            self.reset_push = 0.0
        env_cache = os.environ.get("MIMICDUO_SAVED_ACTOR_CACHE")
        if env_cache is not None and env_cache.strip() != "":
            self.use_saved_actor_cache = env_cache.strip().lower() not in ("0", "false", "no", "off")
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d


def build_argparser() -> argparse.ArgumentParser:
    """Build MimicDuo-Metal CLI argument parser matching the frozen paper recipe."""
    d = MimicDuoConfig()
    ap = argparse.ArgumentParser(
        prog="mimicduo-metal-train",
        description="MimicDuo-Metal: Frozen Two-Horizon Humanoid Tracking Trainer on Apple Silicon (Metal + MLX)",
    )

    # 1. Run, Data & Checkpointing
    g_run = ap.add_argument_group("Run, Data & Checkpointing")
    g_run.add_argument("--out", default=d.out, help="Output directory for config.json, metrics.jsonl, and ckpt/")
    g_run.add_argument("--seed", type=int, default=d.seed)
    g_run.add_argument("--mmap-dir", "--bones-mmap-dir", dest="mmap_dir", default=d.mmap_dir, help="Zero-copy BONES mmap directory")
    g_run.add_argument("--tier1-tables", default=d.tier1_tables, help="Path to offline Tier-1 priors .npz")
    g_run.add_argument("--curriculum-cache", default=d.curriculum_cache, help="Optional precomputed cluster+mirror .npz")
    g_run.add_argument("--allow-no-priors", action="store_true", default=d.allow_no_priors, help="Explicit no-priors ablation")
    g_run.add_argument("--iters", type=int, default=d.iters)
    g_run.add_argument("--max-wall-s", type=float, default=d.max_wall_s, help="Optional wall-clock limit in seconds (0 = disabled)")
    g_run.add_argument("--log-every", type=int, default=d.log_every)
    g_run.add_argument("--ckpt-every", type=int, default=d.ckpt_every)
    g_run.add_argument(
        "--ckpt-iters",
        type=str,
        default=",".join(str(x) for x in d.ckpt_iters),
        help="Comma-separated iteration milestones to save checkpoints",
    )
    g_run.add_argument("--save-critic-in-ckpt", dest="save_critic_in_ckpt", action="store_true", default=d.save_critic_in_ckpt)
    g_run.add_argument("--no-save-critic-in-ckpt", dest="save_critic_in_ckpt", action="store_false")
    g_run.add_argument("--profile-json", type=str, default=d.profile_json, help="Optional path to write phase-timing summary JSON")
    g_run.add_argument("--sync-phase-timers", dest="sync_phase_timers", action="store_true", default=d.sync_phase_timers, help="Insert per-phase mx.eval() barriers for exact per-phase TimingRecorder ms")
    g_run.add_argument("--no-sync-phase-timers", dest="sync_phase_timers", action="store_false")
    g_run.add_argument("--saved-actor-cache", dest="use_saved_actor_cache", action="store_true", default=d.use_saved_actor_cache, help="Use saved-activation actor forward + split dX / batched dW backward")
    g_run.add_argument("--no-saved-actor-cache", dest="use_saved_actor_cache", action="store_false")
    g_run.add_argument("--compute-dtype", choices=["bfloat16", "float32"], default=d.compute_dtype)

    # 2. Physics, Horizons & Capsule SC
    g_phys = ap.add_argument_group("Physics, Horizons & Capsule Self-Collision")
    g_phys.add_argument("--num-envs", type=int, default=d.num_envs)
    g_phys.add_argument("--horizon", type=int, default=d.horizon)
    g_phys.add_argument("--stage2-horizon", type=int, default=d.stage2_horizon)
    g_phys.add_argument("--stage2-switch-iter", type=int, default=d.stage2_switch_iter)
    g_phys.add_argument("--max-episode-steps", type=int, default=d.max_episode_steps)
    g_phys.add_argument("--g1-model", default=d.g1_model)
    g_phys.add_argument("--g1-dt", type=float, default=d.g1_dt)
    g_phys.add_argument("--g1-substeps", type=int, default=d.g1_substeps)
    g_phys.add_argument("--g1-max-iters", type=int, default=d.g1_max_iters)
    g_phys.add_argument("--train-floor-friction", type=float, default=d.train_floor_friction)
    g_phys.add_argument("--bare-sim", action="store_true", default=d.bare_sim)
    g_phys.add_argument("--sc-bin", default=d.sc_bin)
    g_phys.add_argument("--sc-leg-margin", type=float, default=d.sc_leg_margin)
    g_phys.add_argument("--sc-leg-weight", type=float, default=d.sc_leg_weight)
    g_phys.add_argument("--sc-body-floor", type=float, default=d.sc_body_floor)
    g_phys.add_argument("--sc-body-margin", type=float, default=d.sc_body_margin)
    g_phys.add_argument("--sc-body-weight", type=float, default=d.sc_body_weight)
    g_phys.add_argument("--sc-project-soft-limits", dest="sc_project_soft_limits", action="store_true", default=d.sc_project_soft_limits)
    g_phys.add_argument("--no-sc-project-soft-limits", dest="sc_project_soft_limits", action="store_false")
    g_phys.add_argument("--sc-soft-limit-ratio", type=float, default=d.sc_soft_limit_ratio)
    g_phys.add_argument(
        "--w-q-track",
        type=float,
        default=d.w_q_track,
        help="Actor-only conflict-gated deadzone-Huber joint-angle tracking barrier weight (scaled by max_step_reward)",
    )
    g_phys.add_argument(
        "--q-track-deadzone",
        type=float,
        default=d.q_track_deadzone,
        help="Joint-angle deviation deadzone [rad] below which --w-q-track is inactive",
    )

    # 3. Smooth Survival Boundary & Reset Push
    g_bar = ap.add_argument_group("Survival Boundary & Reset Push")
    g_bar.add_argument("--actor-fail-start-iter", type=int, default=d.actor_fail_start_iter)
    g_bar.add_argument("--actor-fail-penalty", type=float, default=d.actor_fail_penalty)
    g_bar.add_argument("--actor-fail-tau-z", type=float, default=d.actor_fail_tau_z)
    g_bar.add_argument("--actor-fail-tau-g", type=float, default=d.actor_fail_tau_g)
    g_bar.add_argument("--reset-push", type=float, default=d.reset_push)
    g_bar.add_argument("--reset-push-size", type=float, default=d.reset_push_size)
    g_bar.add_argument("--reset-push-no-start", dest="reset_push_no_start", action="store_true", default=d.reset_push_no_start)
    g_bar.add_argument("--no-reset-push-no-start", dest="reset_push_no_start", action="store_false")
    g_bar.add_argument("--reset-push-start-iter", type=int, default=d.reset_push_start_iter)
    g_bar.add_argument("--reset-push-init-scale", type=float, default=d.reset_push_init_scale)
    g_bar.add_argument("--reset-push-ramp-iters", type=int, default=d.reset_push_ramp_iters)

    # 4. Reward, Critic & Actor Architecture
    g_arch = ap.add_argument_group("Reward, Critic & Actor Architecture")
    g_arch.add_argument("--w-action-rate", type=float, default=d.w_action_rate)
    g_arch.add_argument("--gamma", type=float, default=d.gamma)
    g_arch.add_argument("--td-lambda", type=float, default=d.td_lambda)
    g_arch.add_argument("--critic-hidden", type=int, default=d.critic_hidden)
    g_arch.add_argument("--critic-blocks", type=int, default=d.critic_blocks)
    g_arch.add_argument("--num-atoms", type=int, default=d.num_atoms)
    g_arch.add_argument("--v-min", type=float, default=d.v_min)
    g_arch.add_argument("--v-max", type=float, default=d.v_max)
    g_arch.add_argument("--hlg-sigma-ratio", type=float, default=d.hlg_sigma_ratio)
    g_arch.add_argument("--zero-init-critic-head", dest="zero_init_critic_head", action="store_true", default=d.zero_init_critic_head)
    g_arch.add_argument("--no-zero-init-critic-head", dest="zero_init_critic_head", action="store_false")
    g_arch.add_argument("--early-v-updates", type=int, default=d.early_v_updates)
    g_arch.add_argument("--v-updates", type=int, default=d.v_updates)
    g_arch.add_argument("--v-batch-size", type=int, default=d.v_batch_size)
    g_arch.add_argument("--v-buf-iters", type=int, default=d.v_buf_iters)
    g_arch.add_argument("--tau", type=float, default=d.tau)
    g_arch.add_argument("--obs-hist", type=int, default=d.obs_hist)
    g_arch.add_argument("--goal-offsets", type=str, default=",".join(str(x) for x in d.goal_offsets))
    g_arch.add_argument("--goal-enc-dim", type=int, default=d.goal_enc_dim)
    g_arch.add_argument("--goal-enc-hidden", type=str, default=",".join(str(x) for x in d.goal_enc_hidden))
    g_arch.add_argument("--pi-skip", type=int, default=d.pi_skip)
    g_arch.add_argument("--actor-pi-body", dest="actor_pi_body", action="store_true", default=d.actor_pi_body)
    g_arch.add_argument("--no-actor-pi-body", dest="actor_pi_body", action="store_false")
    g_arch.add_argument("--actor-hidden-dims", type=str, default=",".join(str(x) for x in d.actor_hidden_dims))
    g_arch.add_argument("--action-head-beta", type=float, default=d.action_head_beta)
    g_arch.add_argument("--action-range", type=float, default=d.action_range)
    g_arch.add_argument("--actor-mean-scale", type=float, default=d.actor_mean_scale)
    g_arch.add_argument("--log-std-min", type=float, default=d.log_std_min)
    g_arch.add_argument("--log-std-max", type=float, default=d.log_std_max)

    # 5. Optimizer & Schedules
    g_opt = ap.add_argument_group("Optimizer & Schedules")
    g_opt.add_argument("--muon-steps", type=int, default=d.muon_steps)
    g_opt.add_argument("--muon-lr-mult", type=float, default=d.muon_lr_mult)
    g_opt.add_argument("--pi-muon-in", dest="pi_muon_in", action="store_true", default=d.pi_muon_in)
    g_opt.add_argument("--no-pi-muon-in", dest="pi_muon_in", action="store_false")
    g_opt.add_argument("--pi-white", type=float, default=d.pi_white)
    g_opt.add_argument("--pi-white-every", type=int, default=d.pi_white_every)
    g_opt.add_argument("--pi-white-in-only", dest="pi_white_in_only", action="store_true", default=d.pi_white_in_only)
    g_opt.add_argument("--no-pi-white-in-only", dest="pi_white_in_only", action="store_false")
    g_opt.add_argument("--actor-wd", type=float, default=d.actor_wd)
    g_opt.add_argument("--lr-actor", type=float, default=d.lr_actor)
    g_opt.add_argument("--lr-actor-mid", type=float, default=d.lr_actor_mid)
    g_opt.add_argument("--lr-actor-end", type=float, default=d.lr_actor_end)
    g_opt.add_argument("--lr-critic", type=float, default=d.lr_critic)
    g_opt.add_argument("--lr-critic-mid", type=float, default=d.lr_critic_mid)
    g_opt.add_argument("--lr-critic-end", type=float, default=d.lr_critic_end)
    g_opt.add_argument("--lr-mid-iters", type=int, default=d.lr_mid_iters)
    g_opt.add_argument("--lr-decay-iters", type=int, default=d.lr_decay_iters)
    g_opt.add_argument("--lr-warmup-iters", type=int, default=d.lr_warmup_iters)
    g_opt.add_argument("--temp-lr-decay-iters", type=int, default=d.temp_lr_decay_iters)
    g_opt.add_argument("--ema-tau-start", type=float, default=d.ema_tau_start)
    g_opt.add_argument("--ema-tau-mid", type=float, default=d.ema_tau_mid)
    g_opt.add_argument("--actor-ema-tau", type=float, default=d.actor_ema_tau)
    g_opt.add_argument("--ema-mid-steps", type=int, default=d.ema_mid_steps)
    g_opt.add_argument("--ema-end-steps", type=int, default=d.ema_end_steps)
    g_opt.add_argument("--ema-ramp-steps", type=int, default=d.ema_ramp_steps)
    g_opt.add_argument("--target-sigma", type=float, default=d.target_sigma)
    g_opt.add_argument("--temp-init", type=float, default=d.temp_init)
    g_opt.add_argument("--grad-clip", type=float, default=d.grad_clip)
    g_opt.add_argument("--rms-clip-kappa", type=float, default=d.rms_clip_kappa)

    # 6. Curriculum, Exam, EMA Stream & Oracle Branch
    g_curr = ap.add_argument_group("Curriculum, Exam, EMA Stream & Oracle Branch")
    g_curr.add_argument("--reset-sampling", choices=["failure_curriculum", "uniform"], default=d.reset_sampling)
    g_curr.add_argument("--tier1-moments-share", type=float, default=d.tier1_moments_share)
    g_curr.add_argument("--tier1-moments-late-share", type=float, default=d.tier1_moments_late_share)
    g_curr.add_argument("--tier1-postures-share", type=float, default=d.tier1_postures_share)
    g_curr.add_argument("--tier1-postures-late-share", type=float, default=d.tier1_postures_late_share)
    g_curr.add_argument("--tier1-stage2-scale", type=float, default=d.tier1_stage2_scale)
    g_curr.add_argument("--review-share", type=float, default=d.review_share)
    g_curr.add_argument("--review-share-end", type=float, default=d.review_share_end)
    g_curr.add_argument("--reverse-share", type=float, default=d.reverse_share)
    g_curr.add_argument("--reverse-share-end", type=float, default=d.reverse_share_end)
    g_curr.add_argument("--review-capacity", type=int, default=d.review_capacity)
    g_curr.add_argument("--review-start-iters", type=int, default=d.review_start_iters)
    g_curr.add_argument("--review-levels", type=int, default=d.review_levels)
    g_curr.add_argument("--review-recent", type=int, default=d.review_recent)
    g_curr.add_argument("--reverse-max-lead", type=int, default=d.reverse_max_lead)
    g_curr.add_argument("--reverse-top-k", type=int, default=d.reverse_top_k)
    g_curr.add_argument("--frontier-share", type=float, default=d.frontier_share)
    g_curr.add_argument("--frontier-share-end", type=float, default=d.frontier_share_end)
    g_curr.add_argument("--frontier-win-frames", type=int, default=d.frontier_win_frames)
    g_curr.add_argument("--hard-floor-q", type=float, default=d.hard_floor_q)
    g_curr.add_argument("--stage2-start-iter", type=int, default=d.stage2_start_iter)
    g_curr.add_argument("--stage2-ramp-iters", type=int, default=d.stage2_ramp_iters)
    g_curr.add_argument("--stage2-real-falls-only", dest="stage2_real_falls_only", action="store_true", default=d.stage2_real_falls_only)
    g_curr.add_argument("--no-stage2-real-falls-only", dest="stage2_real_falls_only", action="store_false")
    g_curr.add_argument("--stage2-real-falls-thresh", type=int, default=d.stage2_real_falls_thresh)
    g_curr.add_argument("--real-fall-fallback-top-k", type=int, default=d.real_fall_fallback_top_k)
    g_curr.add_argument("--fresh-mode", choices=["off", "at_start", "at_start_unaliased", "non_carried"], default=d.fresh_mode)
    g_curr.add_argument("--frame0-align-frac", type=float, default=d.frame0_align_frac)
    g_curr.add_argument("--mid-pa-jitter", type=float, default=d.mid_pa_jitter)
    g_curr.add_argument("--mid-hist-from-ref", dest="mid_hist_from_ref", action="store_true", default=d.mid_hist_from_ref)
    g_curr.add_argument("--no-mid-hist-from-ref", dest="mid_hist_from_ref", action="store_false")

    g_curr.add_argument("--exam-width", type=int, default=d.exam_width)
    g_curr.add_argument("--exam-segment", type=int, default=d.exam_segment)
    g_curr.add_argument("--exam-runup", type=int, default=d.exam_runup)
    g_curr.add_argument("--exam-incremental", dest="exam_incremental", action="store_true", default=d.exam_incremental)
    g_curr.add_argument("--no-exam-incremental", dest="exam_incremental", action="store_false")
    g_curr.add_argument("--exam-near-thresh", type=float, default=d.exam_near_thresh)
    g_curr.add_argument("--exam-rot-period", type=int, default=d.exam_rot_period)
    g_curr.add_argument("--exam-first-frac", type=float, default=d.exam_first_frac)
    g_curr.add_argument("--exam-start-iter", type=int, default=d.exam_start_iter)
    g_curr.add_argument("--exam-every-iters", type=int, default=d.exam_every_iters)
    g_curr.add_argument("--exam-every-iters-stage2", type=int, default=d.exam_every_iters_stage2)
    g_curr.add_argument("--exam-risk-thresh", type=float, default=d.exam_risk_thresh)
    g_curr.add_argument("--exam-fall-boost", type=float, default=d.exam_fall_boost)
    g_curr.add_argument("--exam-reexam-mirror", dest="exam_reexam_mirror", action="store_true", default=d.exam_reexam_mirror)
    g_curr.add_argument("--no-exam-reexam-mirror", dest="exam_reexam_mirror", action="store_false")
    g_curr.add_argument("--exam-track-ori-bad", action="store_true", default=d.exam_track_ori_bad)
    g_curr.add_argument("--exam-ori-bad-thresh", type=int, default=d.exam_ori_bad_thresh)

    g_curr.add_argument("--ema-stream-frac", type=float, default=d.ema_stream_frac)
    g_curr.add_argument("--ema-stream-width", type=int, default=d.ema_stream_width)
    g_curr.add_argument("--ema-stream-steps", type=int, default=d.ema_stream_steps)
    g_curr.add_argument("--ema-stream-burn-in", type=int, default=d.ema_stream_burn_in)
    g_curr.add_argument("--ema-stream-start-iter", type=int, default=d.ema_stream_start_iter)
    g_curr.add_argument("--ema-stream-priority-mix", type=float, default=d.ema_stream_priority_mix)
    g_curr.add_argument("--oracle-branch-frac", type=float, default=d.oracle_branch_frac)
    g_curr.add_argument("--oracle-hard-frac", type=float, default=d.oracle_hard_frac)
    g_curr.add_argument("--oracle-hard-frac-end", type=float, default=d.oracle_hard_frac_end)

    return ap


def config_from_args(args: argparse.Namespace) -> MimicDuoConfig:
    """Convert parsed argparse Namespace into a validated `MimicDuoConfig`."""
    raw = vars(args).copy()
    raw["ckpt_iters"] = parse_int_tuple(raw.get("ckpt_iters"), allow_zero=False)
    raw["goal_offsets"] = parse_int_tuple(raw.get("goal_offsets"), allow_zero=True)
    raw["goal_enc_hidden"] = parse_int_tuple(raw.get("goal_enc_hidden"), allow_zero=False)
    raw["actor_hidden_dims"] = parse_int_tuple(raw.get("actor_hidden_dims"), allow_zero=False)
    cfg = MimicDuoConfig(**raw)
    cfg.apply_overrides()
    return cfg
