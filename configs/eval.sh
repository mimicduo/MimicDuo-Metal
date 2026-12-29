#!/usr/bin/env bash
# Canonical MimicDuo-Only Evaluation Suite for Apple Silicon (Metal MotrixGrad & CPU MuJoCo 4.2.0)
#
# Suites & Physics Settings (ZERO other baselines — MimicDuo deployable EMA policy only):
#   1. Native Metal MotrixGrad BONES-SEED (129,514 full library or subset, passive capsule SC probe)
#   2. Optional Native CPU MuJoCo 4.2.0 cross-simulator eval (RUN_MUJOCO_CPU=1; scON and/or scOFF)
#   3. Automatic Paired Sim2Sim Gap Audit (eval_sim2sim.py) whenever MotrixGrad + MuJoCo per-clip JSONs exist
#   4. Optional External Push Robustness Suite (RUN_PUSH=1; clean / light_push / strong_push, SplitMix64 table)
#   5. Optional LAFAN1 Zero-Shot OOD Transfer (RUN_LAFAN1=1 LAFAN1_DIR=/path/to/lafan1_50hz)
#   6. Optional Portable PyTorch PyTorch Checkpoint Bundle Export (EXPORT_TORCH_BUNDLE=1)
#
# Usage:
#   CKPT=runs/mimicduo_s0/ckpt_035000 \
#   OUT_DIR=eval_out/mimicduo_s0_35k \
#   RUN_MUJOCO_CPU=1 MUJOCO_STRATIFIED=256 \
#   RUN_PUSH=1 \
#   EXPORT_TORCH_BUNDLE=1 \
#     bash configs/eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_RUN="${UV_RUN:-uv run}"
read -r -a UV_CMD <<< "$UV_RUN"

CKPT="${CKPT:?Set CKPT=/path/to/ckpt_dir_or_npz}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_out}"
BONES_DIR="${BONES_DIR:-$ROOT/data/bones_mmap_v1}"
POLICY_MODE="${POLICY_MODE:-ema}"
COMPUTE_DTYPE="${COMPUTE_DTYPE:-fp32}"

# Primary Metal MotrixGrad settings
NUM_ENVS="${NUM_ENVS:-16384}"
REFILL_EVERY="${REFILL_EVERY:-0}"
CLIP_IDS="${CLIP_IDS:-}"
STRATIFIED="${STRATIFIED:-0}"
MAX_CLIPS="${MAX_CLIPS:-0}"
HARD_TAIL_JSON="${HARD_TAIL_JSON:-}"
MAX_STEPS="${MAX_STEPS:-0}"
SAVE_PER_CLIP="${SAVE_PER_CLIP:-0}"

# Optional Native CPU MuJoCo 4.2.0 cross-simulator eval
RUN_MUJOCO_CPU="${RUN_MUJOCO_CPU:-0}"
MUJOCO_SC_MODES="${MUJOCO_SC_MODES:-on off}"
MUJOCO_CLIP_IDS="${MUJOCO_CLIP_IDS:-$CLIP_IDS}"
MUJOCO_STRATIFIED="${MUJOCO_STRATIFIED:-$STRATIFIED}"
MUJOCO_MAX_CLIPS="${MUJOCO_MAX_CLIPS:-$MAX_CLIPS}"
MUJOCO_HARD_TAIL_JSON="${MUJOCO_HARD_TAIL_JSON:-$HARD_TAIL_JSON}"
MUJOCO_MAX_STEPS="${MUJOCO_MAX_STEPS:-$MAX_STEPS}"
MUJOCO_WORKERS="${MUJOCO_WORKERS:-0}"
MUJOCO_MLX_DEVICE="${MUJOCO_MLX_DEVICE:-cpu}"

# Optional External Push Robustness Suite (clean / light_push / strong_push)
RUN_PUSH="${RUN_PUSH:-0}"
PUSH_PROFILES="${PUSH_PROFILES:-clean light_push strong_push}"
PUSH_STRATIFIED="${PUSH_STRATIFIED:-2048}"
PUSH_MAX_CLIPS="${PUSH_MAX_CLIPS:-0}"
PUSH_CLIP_IDS="${PUSH_CLIP_IDS:-}"
PUSH_HARD_TAIL_JSON="${PUSH_HARD_TAIL_JSON:-}"
PUSH_NUM_ENVS="${PUSH_NUM_ENVS:-2048}"
PUSH_SEED="${PUSH_SEED:-0}"
RUN_PUSH_MUJOCO="${RUN_PUSH_MUJOCO:-0}"

# Optional Zero-Shot LAFAN1 OOD Evaluation
RUN_LAFAN1="${RUN_LAFAN1:-0}"
LAFAN1_DIR="${LAFAN1_DIR:-}"
LAFAN1_SC_MODES="${LAFAN1_SC_MODES:-on off}"

# Optional PyTorch PyTorch Checkpoint Bundle Export
EXPORT_TORCH_BUNDLE="${EXPORT_TORCH_BUNDLE:-0}"
TORCH_BUNDLE_DIR="${TORCH_BUNDLE_DIR:-$OUT_DIR/torch_bundle}"
EXPORT_NO_CRITIC="${EXPORT_NO_CRITIC:-0}"

# Automatically enable per-clip JSON saving when running paired MuJoCo CPU eval for Sim2Sim audit
if [[ "$RUN_MUJOCO_CPU" == "1" ]]; then
  SAVE_PER_CLIP="1"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"
cd "$ROOT"

build_selection_args() {
  local clip_ids="$1"
  local stratified="$2"
  local max_clips="$3"
  local hard_tail="$4"
  local max_steps="$5"
  SEL_ARGS=()
  if [[ -n "$clip_ids" ]]; then
    SEL_ARGS+=(--clip-ids "$clip_ids")
  fi
  if [[ -n "$hard_tail" ]]; then
    SEL_ARGS+=(--hard-tail-json "$hard_tail")
  fi
  if [[ "$stratified" != "0" && -n "$stratified" ]]; then
    SEL_ARGS+=(--stratified "$stratified")
  fi
  if [[ "$max_clips" != "0" && -n "$max_clips" ]]; then
    SEL_ARGS+=(--max-clips "$max_clips")
  fi
  if [[ "$max_steps" != "0" && -n "$max_steps" ]]; then
    SEL_ARGS+=(--max-steps "$max_steps")
  fi
}

PER_CLIP_ARG=()
if [[ "$SAVE_PER_CLIP" == "1" ]]; then
  PER_CLIP_ARG=(--save-per-clip)
fi

# ==============================================================================
# 1. Native Apple Silicon Metal MotrixGrad Evaluation (BONES-SEED)
# ==============================================================================
build_selection_args "$CLIP_IDS" "$STRATIFIED" "$MAX_CLIPS" "$HARD_TAIL_JSON" "$MAX_STEPS"
MG_JSON="$OUT_DIR/bones_seed_motrixgrad.json"

echo "=== [1] Metal MotrixGrad BONES-SEED (policy=$POLICY_MODE, num_envs=$NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_motrixgrad \
  --ckpt "$CKPT" \
  --dataset bones_seed \
  --bones-dir "$BONES_DIR" \
  --policy-mode "$POLICY_MODE" \
  --compute-dtype "$COMPUTE_DTYPE" \
  --num-envs "$NUM_ENVS" \
  --refill-every "$REFILL_EVERY" \
  ${SEL_ARGS[@]+"${SEL_ARGS[@]}"} \
  ${PER_CLIP_ARG[@]+"${PER_CLIP_ARG[@]}"} \
  --out "$MG_JSON"

# ==============================================================================
# 2. Optional Native CPU MuJoCo 4.2.0 Cross-Simulator Eval + Automatic Sim2Sim Audit
# ==============================================================================
if [[ "$RUN_MUJOCO_CPU" == "1" ]]; then
  build_selection_args "$MUJOCO_CLIP_IDS" "$MUJOCO_STRATIFIED" "$MUJOCO_MAX_CLIPS" "$MUJOCO_HARD_TAIL_JSON" "$MUJOCO_MAX_STEPS"
  read -r -a SC_MODE_LIST <<< "$MUJOCO_SC_MODES"
  for sc_mode in "${SC_MODE_LIST[@]}"; do
    if [[ "$sc_mode" == "on" ]]; then
      SC_TAG="scON"
    else
      SC_TAG="scOFF"
    fi
    MJ_JSON="$OUT_DIR/bones_seed_mujoco_cpu_${SC_TAG}.json"
    S2S_JSON="$OUT_DIR/sim2sim_gap_bones_seed_${SC_TAG}.json"

    echo "=== [2] CPU MuJoCo 4.2.0 BONES-SEED ($SC_TAG, workers=$MUJOCO_WORKERS, mlx=$MUJOCO_MLX_DEVICE) ==="
    "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_mujoco_cpu \
      --ckpt "$CKPT" \
      --dataset bones_seed \
      --bones-dir "$BONES_DIR" \
      --policy-mode "$POLICY_MODE" \
      --sc-mode "$sc_mode" \
      --workers "$MUJOCO_WORKERS" \
      --mlx-device "$MUJOCO_MLX_DEVICE" \
      ${SEL_ARGS[@]+"${SEL_ARGS[@]}"} \
      --save-per-clip \
      --out "$MJ_JSON"

    if [[ "$SAVE_PER_CLIP" == "1" && -f "$MG_JSON" && -f "$MJ_JSON" ]]; then
      echo "=== [Sim2Sim Audit] MotrixGrad Metal vs CPU MuJoCo 4.2.0 ($SC_TAG) ==="
      "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_sim2sim \
        --motrixgrad-json "$MG_JSON" \
        --mujoco-json "$MJ_JSON" \
        --out "$S2S_JSON"
    fi
  done
fi

# ==============================================================================
# 3. Optional External Push Robustness Suite (clean / light_push / strong_push)
# ==============================================================================
if [[ "$RUN_PUSH" == "1" ]]; then
  build_selection_args "$PUSH_CLIP_IDS" "$PUSH_STRATIFIED" "$PUSH_MAX_CLIPS" "$PUSH_HARD_TAIL_JSON" "$MAX_STEPS"
  read -r -a PUSH_LIST <<< "$PUSH_PROFILES"
  for prof in "${PUSH_LIST[@]}"; do
    MG_PUSH_JSON="$OUT_DIR/push_${prof}_motrixgrad.json"
    echo "=== [Push] Metal MotrixGrad ($prof, seed=$PUSH_SEED, num_envs=$PUSH_NUM_ENVS) ==="
    "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_motrixgrad \
      --ckpt "$CKPT" \
      --dataset bones_seed \
      --bones-dir "$BONES_DIR" \
      --policy-mode "$POLICY_MODE" \
      --compute-dtype "$COMPUTE_DTYPE" \
      --num-envs "$PUSH_NUM_ENVS" \
      --push-profile "$prof" \
      --push-seed "$PUSH_SEED" \
      ${SEL_ARGS[@]+"${SEL_ARGS[@]}"} \
      ${PER_CLIP_ARG[@]+"${PER_CLIP_ARG[@]}"} \
      --out "$MG_PUSH_JSON"

    if [[ "$RUN_PUSH_MUJOCO" == "1" ]]; then
      MJ_PUSH_JSON="$OUT_DIR/push_${prof}_mujoco_cpu_scOFF.json"
      echo "=== [Push] CPU MuJoCo 4.2.0 scOFF ($prof, seed=$PUSH_SEED) ==="
      "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_mujoco_cpu \
        --ckpt "$CKPT" \
        --dataset bones_seed \
        --bones-dir "$BONES_DIR" \
        --policy-mode "$POLICY_MODE" \
        --sc-mode off \
        --workers "$MUJOCO_WORKERS" \
        --mlx-device "$MUJOCO_MLX_DEVICE" \
        --push-profile "$prof" \
        --push-seed "$PUSH_SEED" \
        ${SEL_ARGS[@]+"${SEL_ARGS[@]}"} \
        --save-per-clip \
        --out "$MJ_PUSH_JSON"

      if [[ "$SAVE_PER_CLIP" == "1" ]]; then
        "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_sim2sim \
          --motrixgrad-json "$MG_PUSH_JSON" \
          --mujoco-json "$MJ_PUSH_JSON" \
          --out "$OUT_DIR/sim2sim_gap_push_${prof}_scOFF.json"
      fi
    fi
  done
fi

# ==============================================================================
# 4. Optional Zero-Shot LAFAN1 OOD Evaluation
# ==============================================================================
if [[ "$RUN_LAFAN1" == "1" ]]; then
  if [[ -z "$LAFAN1_DIR" ]]; then
    echo "ERROR: RUN_LAFAN1=1 requires LAFAN1_DIR=/path/to/lafan1_50hz_caches" >&2
    exit 1
  fi
  MG_LAFAN_JSON="$OUT_DIR/ood_lafan1_motrixgrad.json"
  echo "=== [OOD LAFAN1] Metal MotrixGrad ($LAFAN1_DIR) ==="
  "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_motrixgrad \
    --ckpt "$CKPT" \
    --dataset lafan1 \
    --lafan-dir "$LAFAN1_DIR" \
    --policy-mode "$POLICY_MODE" \
    --compute-dtype "$COMPUTE_DTYPE" \
    --num-envs "$NUM_ENVS" \
    ${PER_CLIP_ARG[@]+"${PER_CLIP_ARG[@]}"} \
    --out "$MG_LAFAN_JSON"

  if [[ "$RUN_MUJOCO_CPU" == "1" ]]; then
    read -r -a L_SC_LIST <<< "$LAFAN1_SC_MODES"
    for sc_mode in "${L_SC_LIST[@]}"; do
      if [[ "$sc_mode" == "on" ]]; then
        SC_TAG="scON"
      else
        SC_TAG="scOFF"
      fi
      MJ_LAFAN_JSON="$OUT_DIR/ood_lafan1_mujoco_cpu_${SC_TAG}.json"
      echo "=== [OOD LAFAN1] CPU MuJoCo 4.2.0 ($SC_TAG) ==="
      "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_mujoco_cpu \
        --ckpt "$CKPT" \
        --dataset lafan1 \
        --lafan-dir "$LAFAN1_DIR" \
        --policy-mode "$POLICY_MODE" \
        --sc-mode "$sc_mode" \
        --workers "$MUJOCO_WORKERS" \
        --mlx-device "$MUJOCO_MLX_DEVICE" \
        --save-per-clip \
        --out "$MJ_LAFAN_JSON"

      if [[ "$SAVE_PER_CLIP" == "1" ]]; then
        "${UV_CMD[@]}" python -m mimicduo_metal.eval.eval_sim2sim \
          --motrixgrad-json "$MG_LAFAN_JSON" \
          --mujoco-json "$MJ_LAFAN_JSON" \
          --out "$OUT_DIR/sim2sim_gap_ood_lafan1_${SC_TAG}.json"
      fi
    done
  fi
fi

# ==============================================================================
# 5. Optional Portable PyTorch PyTorch Checkpoint Bundle Export
# ==============================================================================
if [[ "$EXPORT_TORCH_BUNDLE" == "1" ]]; then
  EXPORT_ARGS=()
  if [[ "$EXPORT_NO_CRITIC" == "1" ]]; then
    EXPORT_ARGS+=(--no-critic)
  fi
  echo "=== [Export] Portable PyTorch Checkpoint Bundle -> $TORCH_BUNDLE_DIR ==="
  "${UV_CMD[@]}" python -m mimicduo_metal.eval.export_torch_ckpt \
    --ckpt "$CKPT" \
    --out-dir "$TORCH_BUNDLE_DIR" \
    ${EXPORT_ARGS[@]+"${EXPORT_ARGS[@]}"}
fi

echo "All MimicDuo-Metal evaluations completed -> $OUT_DIR"
