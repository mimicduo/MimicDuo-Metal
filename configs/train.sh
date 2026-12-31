#!/usr/bin/env bash
# MimicDuo-Metal Canonical Frozen Paper Training Launcher (Apple Silicon Metal + MLX)
# Two-horizon training over 35,000 updates on 129,514 BONES-SEED clips:
#   - Horizon switch 12 -> 24 control steps at update 2,300 (critic updates 2 -> 3)
#   - 32-atom HL-Gauss distributional double critic, Z2-equivariant pyramid actor with pi_body + pi_skip=3
#   - Polar-3 NorMuon with input-layer Cholesky whitening, offline Tier-1 priors,
#     mirror-paired incremental BonesFastExam, OracleBranch (35%), and RealPhysicsEMAStream (25%)
#
# Usage:
#   OUT_DIR=runs/mimicduo_metal_s0 SEED=0 bash configs/train.sh
#   MMAP_DIR=data/bones_mmap_v1 OUT_DIR=runs/mimicduo_metal_s0 bash configs/train.sh --iters 500
#   ALLOW_NO_PRIORS=1 OUT_DIR=runs/mimicduo_no_priors bash configs/train.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_RUN="${UV_RUN:-uv run python}"
read -r -a PYTHON_CMD <<< "$UV_RUN"
MMAP_DIR="${MMAP_DIR:-$ROOT/data/bones_mmap_v1}"
PRIOR_TABLES="${PRIOR_TABLES:-${TIER1_TABLES:-}}"
ALLOW_NO_PRIORS="${ALLOW_NO_PRIORS:-0}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_metal_s0}"
SEED="${SEED:-0}"
CKPT_ITERS="${CKPT_ITERS:-3950,4000,4700,6500,15000,25000,35000}"

if [[ ! -d "$MMAP_DIR" ]]; then
  echo "ERROR: MMAP_DIR not found: $MMAP_DIR" >&2
  exit 2
fi

PRIOR_ARGS=()
if [[ "$ALLOW_NO_PRIORS" == "1" ]]; then
  echo "[mimicduo-metal] WARNING: ALLOW_NO_PRIORS=1 set (explicit no-priors ablation)" >&2
  PRIOR_ARGS=(--allow-no-priors)
else
  if [[ -z "$PRIOR_TABLES" ]]; then
    if [[ -f "$MMAP_DIR/tier1_tables.npz" ]]; then
      PRIOR_TABLES="$MMAP_DIR/tier1_tables.npz"
    elif [[ -f "$MMAP_DIR/prior_tables.npz" ]]; then
      PRIOR_TABLES="$MMAP_DIR/prior_tables.npz"
    fi
  fi
  if [[ -z "$PRIOR_TABLES" || ! -f "$PRIOR_TABLES" ]]; then
    echo "ERROR: Tier-1 prior tables (.npz) not found in $MMAP_DIR. Set PRIOR_TABLES=... or ALLOW_NO_PRIORS=1." >&2
    exit 2
  fi
  PRIOR_ARGS=(
    --tier1-tables "$PRIOR_TABLES"
    --tier1-moments-share 0.30
    --tier1-moments-late-share 0.20
    --tier1-postures-share 0.15
    --tier1-postures-late-share 0.10
    --tier1-stage2-scale 1.0
  )
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT_DIR"
cd "$ROOT"

exec "${PYTHON_CMD[@]}" -m mimicduo_metal.train.cli \
  --out "$OUT_DIR" \
  --seed "$SEED" \
  --mmap-dir "$MMAP_DIR" \
  "${PRIOR_ARGS[@]}" \
  --num-envs 2048 \
  --horizon 12 \
  --stage2-horizon 24 \
  --stage2-switch-iter 2300 \
  --early-v-updates 2 \
  --v-updates 3 \
  --iters 35000 \
  --ckpt-iters "$CKPT_ITERS" \
  --g1-dt 0.005 \
  --g1-substeps 4 \
  --g1-max-iters 12 \
  --train-floor-friction 0.3 \
  --sc-leg-margin 0.024 \
  --sc-leg-weight 0.78 \
  --sc-body-floor 0.0015 \
  --sc-body-margin 0.008 \
  --sc-body-weight 0.102 \
  --sc-project-soft-limits \
  --sc-soft-limit-ratio 0.90 \
  --w-q-track 0.20 \
  --q-track-deadzone 0.18 \
  --actor-fail-start-iter 2000 \
  --actor-fail-penalty 0.75 \
  --actor-fail-tau-z 0.015 \
  --actor-fail-tau-g 0.03 \
  --w-action-rate -0.10 \
  --gamma 0.98 \
  --td-lambda 0.95 \
  --critic-hidden 384 \
  --critic-blocks 2 \
  --num-atoms 32 \
  --v-min -5.0 \
  --v-max 5.0 \
  --hlg-sigma-ratio 0.75 \
  --zero-init-critic-head \
  --v-batch-size 4096 \
  --v-buf-iters 2 \
  --tau 0.05 \
  --obs-hist 10 \
  --goal-offsets 0,1,2,3,8,16,28,44 \
  --goal-enc-dim 64 \
  --goal-enc-hidden 512,256 \
  --pi-skip 3 \
  --actor-pi-body \
  --actor-hidden-dims 2048,1024,512,256 \
  --action-head-beta 1.0 \
  --action-range 2.0 \
  --actor-mean-scale 0.25 \
  --log-std-min -5.0 \
  --log-std-max 0.5 \
  --muon-steps 3 \
  --pi-muon-in \
  --pi-white 0.2 \
  --pi-white-every 10 \
  --pi-white-in-only \
  --actor-wd 0.0 \
  --lr-actor 1.25e-3 \
  --lr-actor-mid 2.1e-4 \
  --lr-actor-end 2.0e-5 \
  --lr-critic 1.3e-3 \
  --lr-critic-mid 3.8e-4 \
  --lr-critic-end 3.0e-5 \
  --lr-mid-iters 3800 \
  --lr-decay-iters 35000 \
  --ema-tau-start 0.18 \
  --ema-tau-mid 0.007 \
  --actor-ema-tau 0.004 \
  --ema-mid-steps 3200 \
  --ema-end-steps 13000 \
  --ema-ramp-steps 5500 \
  --target-sigma 0.15 \
  --temp-init 0.005 \
  --grad-clip 10.0 \
  --rms-clip-kappa 2.0 \
  --reset-sampling failure_curriculum \
  --review-share 0.15 \
  --review-share-end 0.30 \
  --reverse-share 0.05 \
  --reverse-share-end 0.10 \
  --review-capacity 4096 \
  --stage2-real-falls-only \
  --real-fall-fallback-top-k 2048 \
  --stage2-start-iter 3000 \
  --stage2-ramp-iters 1400 \
  --stage2-real-falls-thresh 200 \
  --frontier-share 0.25 \
  --frontier-share-end 0.45 \
  --frontier-win-frames 50 \
  --hard-floor-q 0.001 \
  --fresh-mode at_start_unaliased \
  --frame0-align-frac 0.35 \
  --mid-pa-jitter 0.35 \
  --mid-hist-from-ref \
  --exam-width 16384 \
  --exam-segment 1000 \
  --exam-runup 50 \
  --exam-incremental \
  --exam-near-thresh 0.35 \
  --exam-rot-period 8 \
  --exam-first-frac 0.25 \
  --exam-start-iter 2000 \
  --exam-every-iters 1800 \
  --exam-every-iters-stage2 1500 \
  --ema-stream-frac 0.25 \
  --ema-stream-width 2048 \
  --ema-stream-steps 2 \
  --ema-stream-burn-in 150 \
  --ema-stream-start-iter 1800 \
  --oracle-branch-frac 0.35 \
  --oracle-hard-frac 0.50 \
  --oracle-hard-frac-end 0.65 \
  --reset-push 0.25 \
  --reset-push-size 1.6 \
  --reset-push-no-start \
  --reset-push-start-iter 2000 \
  --reset-push-init-scale 0.25 \
  --reset-push-ramp-iters 2500 \
  --log-every 200 \
  --ckpt-every 0 \
  "$@"
