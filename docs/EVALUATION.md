# Evaluation Guide

`MimicDuo-Metal` includes a **MimicDuo-only** evaluation suite for Apple Silicon: every evaluator loads the deployed MimicDuo EMA (or online) `FlashSACActor` + `FastRunningNorm` deterministically under the common BeyondMimic evaluation reward—without training-specific capsule or survival-boundary shaping terms, with zero observation noise, zero domain randomization, nominal ground friction `1.0`, and raw frame-0 starts with no initial-pose correction.

---

## 1. Included Evaluation Workflows

| Workflow | Module / Entry Point | Scope | Default Parallelism | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Native Metal MotrixGrad** | `mimicduo_metal.eval.eval_motrixgrad` (via `configs/eval.sh`) | All `129,514` BONES-SEED clips, Hard-Tail, or stratified subsets | `16,384` GPU worlds | Full-library deterministic Metal tracking evaluation with longest-first clip slot recycling, passive GPU capsule self-contact probe (`g1_capsules_sm.bin`), and solver health stats. |
| **Native CPU MuJoCo 4.2.0** | `mimicduo_metal.eval.eval_mujoco_cpu` (`RUN_MUJOCO_CPU=1`) | BONES-SEED subsets, Hard-Tail, or LAFAN1 (`scON` and/or `scOFF`) | Auto up to `18` CPU cores | Cross-simulator verification on Apple Silicon CPU with `mujoco.MjSpec` `scON` (live self-collision physics) and `scOFF` (passive collision-probe mode). |
| **Paired Sim2Sim Gap Audit** | `mimicduo_metal.eval.eval_sim2sim` | Paired per-clip JSONs (MotrixGrad vs MuJoCo CPU or MuJoCo-Warp) | Offline CPU | Clip-by-clip return MAE/RMSE, Pearson `r`, MPJPE gap, and standard & strict `2×2` pass/fail confusion matrices. |
| **Push Robustness Suite** | `eval_motrixgrad` / `eval_mujoco_cpu` (`RUN_PUSH=1`) | `clean` / `light_push` / `strong_push` (every 125 steps) | `2,048` GPU worlds | Stateless SplitMix64 per-clip impulse table (`push_table.py`), 100% invariant to `num_envs` and clip scheduling order. |
| **Zero-Shot LAFAN1 OOD** | `eval_motrixgrad` / `eval_mujoco_cpu` (`--dataset lafan1`) | Retargeted 50 Hz LAFAN1 `.npz` caches (`LAFANMotionLib`) | `16,384` GPU / multi-core CPU | Reserved zero-shot out-of-distribution transfer benchmark. |
| **Portable PyTorch Bundle Export** | `mimicduo_metal.eval.export_torch_ckpt` (`EXPORT_TORCH_BUNDLE=1`) | Any MimicDuo-Metal MLX checkpoint | Offline CPU | Exports dense FP32 `weights.npz`, `meta.json`, and standalone `convert_to_torch.py` for optional official MuJoCo-Warp (`scON`/`scOFF`) verification on NVIDIA CUDA hosts. |

---

## 2. Metrics, Failure Criteria, and Solver Diagnostics

All evaluators share the exact same FP64 aggregation kernel (`mimicduo_metal/eval/metrics.py`) and output JSON schema:

- **Normalized return (`norm_return`, `norm_return_framew`)**: Per-step tracking reward summed over surviving steps and divided by `r_max * (L_i - 1)` (`r_max = 0.1`), reported as clip-mean and frame-weighted mean, plus tail quantiles (`ret_min`, `ret_p1`, `ret_p5`, `ret_p10`, `ret_median`, `ret_p90`).
- **14-body kinematics (`E_mpjpe_mm`, `E_g_mpjpe_mm`, `jerr_rad`, `E_ori_body_deg`, `E_ori_root_deg`, `action_rate`)**: Mean Euclidean error across the 14 tracked bodies. Local MPJPE aligns horizontal root position and yaw; global MPJPE applies no alignment and captures accumulated translation and yaw drift.
- **Self-contact metrics (`self_contact_rate_pct`, `self_contact_pairs_per_step`, `clips_with_self_contact_pct`)**:
  - In `eval_motrixgrad.py`, measured via the passive Metal capsule probe (`G1MetalCapsuleSC.pair_dists`) without injecting contact forces.
  - In `eval_mujoco_cpu.py`, counted over distinct penetrating robot-vs-robot geom pairs after excluding structural 2-hop mechanical overlaps in both `scON` (live repulsion forces) and `scOFF` (passive secondary `MjModel` probe).
- **Standard vs. strict failure criteria**:
  - **Standard (`success_rate_pct`)**: A clip fails if pelvis height deviation exceeds `0.25 m` or vertical gravity-direction deviation exceeds `0.80` at any step.
  - **Strict (`strict_success_rate_pct`)**: Additionally requires that full 3D pelvis orientation error exceed `57°` (`0.9948 rad`) for at most `10` steps (`0.2 s`) in total.
- **MotrixGrad solver health stats**: `eval_motrixgrad.py` reports `nonconv`, `failed`, `con_overflow`, and `total_substeps` directly from the GPU atomic counters in `G1MetalSim`.

---

## 3. Unified Launcher (`configs/eval.sh`)

[configs/eval.sh](../configs/eval.sh) orchestrates all MimicDuo-Metal evaluation stages from a single command:

```bash
# 1. Full 129,514-clip native Metal MotrixGrad evaluation (EMA policy, W=16384)
CKPT=runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh

# 2. Metal MotrixGrad + paired CPU MuJoCo 4.2.0 (scON & scOFF) + automatic Sim2Sim audit + Push + Torch bundle
CKPT=runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k_full \
RUN_MUJOCO_CPU=1 MUJOCO_STRATIFIED=256 MUJOCO_SC_MODES="on off" \
RUN_PUSH=1 PUSH_STRATIFIED=2048 \
EXPORT_TORCH_BUNDLE=1 \
  bash configs/eval.sh
```

Setting `RUN_MUJOCO_CPU=1` automatically enables `SAVE_PER_CLIP=1` so `eval_sim2sim.py` can pair MotrixGrad and MuJoCo results clip-by-clip immediately afterward.

---

## 4. Direct Module Invocations

### Native Metal MotrixGrad (`eval_motrixgrad.py`)

```bash
# Full 129,514-clip BONES-SEED sweep with passive capsule SC probe
uv run python -m mimicduo_metal.eval.eval_motrixgrad \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --dataset bones_seed \
  --bones-dir data/bones_mmap_v1 \
  --policy-mode ema \
  --compute-dtype fp32 \
  --num-envs 16384 \
  --save-per-clip \
  --out eval_out/s0_4k/bones_seed_motrixgrad.json

# Hard-Tail subset evaluation (pass any Hard-Tail clip list JSON, e.g. 2,446 clips)
uv run python -m mimicduo_metal.eval.eval_motrixgrad \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --bones-dir data/bones_mmap_v1 \
  --hard-tail-json /path/to/hard_tail_2446.json \
  --save-per-clip \
  --out eval_out/s0_4k/hard_tail_motrixgrad.json
```

### Native macOS CPU MuJoCo 4.2.0 (`eval_mujoco_cpu.py`)

Uses `ProcessPoolExecutor` (`spawn` context, auto-scaling up to 18 Apple Silicon CPU cores) with `--mlx-device cpu` so worker processes avoid Metal context contention:

```bash
# Live self-collision physics (scON) on a deterministic 256-clip length-stratified subset
uv run python -m mimicduo_metal.eval.eval_mujoco_cpu \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --dataset bones_seed \
  --bones-dir data/bones_mmap_v1 \
  --policy-mode ema \
  --sc-mode on \
  --stratified 256 \
  --workers 0 \
  --mlx-device cpu \
  --save-per-clip \
  --out eval_out/s0_4k/bones_seed_mujoco_cpu_scON.json
```

Switch `--sc-mode off` to evaluate with robot-vs-robot contact forces disabled while still passively measuring self-contact pairs per step.

### Paired Sim2Sim Gap Audit (`eval_sim2sim.py`)

Works identically on paired Metal MotrixGrad vs. macOS CPU MuJoCo 4.2.0 JSONs **or** against external NVIDIA MuJoCo-Warp JSONs (`--mjwarp-json` is an alias for `--mujoco-json`):

```bash
uv run python -m mimicduo_metal.eval.eval_sim2sim \
  --motrixgrad-json eval_out/s0_4k/bones_seed_motrixgrad.json \
  --mujoco-json eval_out/s0_4k/bones_seed_mujoco_cpu_scON.json \
  --out eval_out/s0_4k/sim2sim_gap_scON.json
```

### Push Robustness (`push_table.py`)

`mimicduo_metal/data/push_table.py` defines three deterministic SplitMix64 profiles applied every `125` control steps (`2.5 s`):

| Profile | Linear Impulse `dv` (m/s) | Angular Impulse `dw` (rad/s) | Cadence |
| :--- | :---: | :---: | :---: |
| `clean` | `0.0` | `0.0` | `125` steps |
| `light_push` | `±0.5` | `±1.0` | `125` steps |
| `strong_push` | `±1.0` | `±2.0` | `125` steps |

```bash
uv run python -m mimicduo_metal.eval.eval_motrixgrad \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --bones-dir data/bones_mmap_v1 \
  --stratified 2048 \
  --num-envs 2048 \
  --push-profile strong_push \
  --push-seed 0 \
  --out eval_out/s0_4k/push_strong_motrixgrad.json
```

### Reserved LAFAN1 Zero-Shot OOD Entry Point

```bash
uv run python -m mimicduo_metal.eval.eval_motrixgrad \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --dataset lafan1 \
  --lafan-dir /path/to/lafan1_50hz_caches \
  --save-per-clip \
  --out eval_out/s0_4k/ood_lafan1_motrixgrad.json
```

---

## 5. Exporting Checkpoints for Official MuJoCo-Warp (`scON` / `scOFF`) Verification

Because `MimicDuo-Metal` has zero PyTorch dependency on macOS, `export_torch_ckpt.py` exports any MLX checkpoint into a self-contained portable bundle (`weights.npz` with exact dense FP32 PyTorch `FlashSACActor` / `FlashSACDoubleCritic` keys, `meta.json`, and a zero-dependency `convert_to_torch.py` script):

```bash
# 1. On Apple Silicon Mac: export portable bundle
uv run python -m mimicduo_metal.eval.export_torch_ckpt \
  --ckpt runs/mimicduo_metal_s0/ckpt/ckpt_004000 \
  --out-dir eval_out/s0_4k/torch_bundle

# 2. On an NVIDIA CUDA host with PyTorch + MuJoCo-Warp: materialize standard MimicDuo ckpt_*.pt
python convert_to_torch.py --out ckpt_004000.pt
```

The resulting `ckpt_004000.pt` matches the exact checkpoint dictionary expected by the CUDA [MimicDuo](https://github.com/mimicduo/MimicDuo) evaluator for full 129,514-clip MuJoCo-Warp `scON` and `scOFF` cross-simulator verification, whose output JSON can be audited directly with `eval_sim2sim.py`.
