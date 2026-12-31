# Training Configuration

`MimicDuo-Metal` executes the exact canonical frozen MimicDuo paper training algorithm and hyperparameters on Apple Silicon (Metal + MLX), matching Appendix A and Table A1 of the paper with zero PyTorch, zero Triton, and zero FP8 dependencies. Because schedules use a two-segment anytime cosine decay and decreasing-tau EMA, checkpoints can be saved and evaluated at any iteration along a single trajectory (such as the `4,000`-iteration milestone or the full `35,000`-iteration run) without retuning.

On a single Apple M5 Max (`128 GiB` Unified Memory, MLX `0.33.0`), steady-state training achieves **`89.6 ms/iter`** (`274k` env-steps/s, `2.04 GiB` peak MLX memory) in the 12-step window (`H=12, vU=2`) and **`156.9 ms/iter`** (`313k` env-steps/s, `2.78 GiB` peak MLX memory) in the 24-step window (`H=24, vU=3`), with incremental 25%-shard full-library screening (`32,380` clips at `W=16,384`) completing in **`2.66–2.73 s`** (`~1.77 ms/iter` amortized).

---

## 1. Launching Training

Launch the canonical frozen recipe via [configs/train.sh](../configs/train.sh) (which auto-discovers `tier1_tables.npz` inside `MMAP_DIR`):

```bash
# Canonical full 35,000-iteration run (auto-saves checkpoints at 3950, 4000, 4700, 6500, 15000, 25000, 35000)
MMAP_DIR=data/bones_mmap_v1 \
OUT_DIR=runs/mimicduo_metal_s0 \
SEED=0 \
  bash configs/train.sh

# 4,000-iteration milestone run (trailing CLI flags are forwarded directly to mimicduo_metal.train.cli)
MMAP_DIR=data/bones_mmap_v1 \
OUT_DIR=runs/mimicduo_metal_4k_s0 \
SEED=0 \
  bash configs/train.sh --iters 4000

# Explicit no-priors ablation
ALLOW_NO_PRIORS=1 \
OUT_DIR=runs/mimicduo_metal_nopriors \
  bash configs/train.sh --iters 4000
```

Inspect all CLI flags directly via:

```bash
uv run mimicduo-metal-train --help
# Or:
uv run python -m mimicduo_metal.train.cli --help
```

### Environment Variables and Runtime Knobs

| Variable / CLI Flag | Default | Description |
| :--- | :--- | :--- |
| `OUT_DIR` / `--out` | `runs/mimicduo_metal_s0` | Output directory for `config.json`, `metrics.jsonl`, `profile_summary.json`, `ckpt/`, and `DONE`. |
| `MMAP_DIR` / `--mmap-dir` | `data/bones_mmap_v1` | Zero-copy page-aligned BONES-SEED mmap cache directory (`ref.bin` bound via `newBufferWithBytesNoCopy`). |
| `PRIOR_TABLES` / `--tier1-tables` | Auto-discovered in `MMAP_DIR` | Validated offline Tier-1 prior sampling tables (`tier1_tables.npz`; `names_sha256` checked). |
| `ALLOW_NO_PRIORS` / `--allow-no-priors` | `0` (`False`) | Explicitly disables offline Tier-1 priors for ablation runs. |
| `SEED` / `--seed` | `0` | Random seed (also auto-selects `curr_cache_seed{SEED}.npz` if present). |
| `CKPT_ITERS` / `--ckpt-iters` | `3950,4000,4700,6500,15000,25000,35000` | Comma-separated iteration milestones to save portable MLX checkpoints (`weights.npz` + `meta.json`). |
| `--compute-dtype` | `bfloat16` | GEMM compute precision (`bfloat16` or `float32`). Apple Silicon natively executes BF16 matmuls at peak throughput (`34.2 TFLOPS` on M5 Max); no FP8 quantization is needed. |
| `--saved-actor-cache` / `MIMICDUO_SAVED_ACTOR_CACHE` | `True` (`1`) | Enables saved-activation actor forward + split `dX` / 12-step chunked batched `dW` backward (`1.08x` end-to-end speedup with verified parity). Disable with `--no-saved-actor-cache` or `MIMICDUO_SAVED_ACTOR_CACHE=0`. |
| `--sync-phase-timers` | `False` | Inserts per-phase `mx.eval()` barriers so `metrics.jsonl` records exact isolated per-phase GPU milliseconds (off by default to preserve single-barrier async pipelining). |

---

## 2. Physics Simulation and Observation Interfaces

### MotrixGrad-Metal Differentiable Dynamics

- **Solver**: Fixed-topology Unitree G1 29-DoF discrete impulse-balance Newton–Cholesky solver (distributed via prebuilt `motrixgrad-g1-metal` wheels in `wheels/`) compiled natively to Apple Silicon Metal Shading Language (MSL 3.1).
  > **Note on Other Robots:** The bundled MotrixGrad-Metal engine is specialized exclusively for the Unitree G1 topology, and a general-topology version is not publicly available at this time. Users looking to migrate this framework to other robots can contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine).
- **Time step & parallelism**: `50 Hz` control (`20 ms`) composed of `4 × 5 ms` physics substeps (`--g1-dt 0.005 --g1-substeps 4`), up to `12` sparse Cholesky Newton iterations per substep (`--g1-max-iters 12`), and `W = 2,048` parallel training environments (`--num-envs 2048`).
- **Resident Private Tape Ring**: Forward dynamics records a compact `576 B` per-substep `G1SubstepTape` directly into an engine-owned `MTLResourceStorageModePrivate` ring buffer (`H × 4 × 2,048 × 576 B = 108 MiB` at `H=24`), enabling zero-allocation exact SPD implicit adjoint backpropagation independent of Newton iteration count.
- **Action space**: 29-dimensional joint-position residual (`action_range = 2.0`, `action_head_beta = 1.0`, `actor_mean_scale = 0.25`) scaled by `0.25 * (effort / kp)` and added to the next-frame reference joint positions, then clipped to `[ctrl_lo, ctrl_hi]`.

### Deployable Policy Observation (1,704 Dimensions)

The policy receives strictly onboard-deployable quantities (zero privileged simulator state):

| Component | Dim | Description |
| :--- | :---: | :--- |
| Proprioceptive history | `930` | `10` frames × `93` dims: 29 joint positions relative to default pose `q0`, 29 scaled joint velocities, 3 scaled base angular velocity, 3 body-frame projected gravity, and 29 previous action. |
| Pelvis orientation error | `6` | Column-major 6D orientation error of the pelvis relative to the reference. |
| Local rigid-body kinematics (`pi_body`) | `224` | Positions and 6D rotations of the 14 tracked bodies in the pelvis frame via local forward kinematics (`k_pi_body_fwd`), plus deviations from the reference. |
| Future reference look-ahead | `544` | `8` future reference frames at control-step offsets `(0, 1, 2, 3, 8, 16, 28, 44)` (up to `0.88 s` ahead, `68` dims per frame). |

A Z2-equivariant `GoalBottleneckEncoder` (hidden widths `512, 256` -> `tanh` bottleneck `64`) compresses the 8 future frames while `pi_skip = 3` feeds the 3 nearest reference frames (`204` dims) directly into the policy embedder (`1,428`-D input). The actor trunk (`FlashSACActor`) is a 4-layer Z2-equivariant pyramid MLP (`2048 -> 1024 -> 512 -> 256`) with unit-norm weights, `SymUnitLayerNorm` + SiLU, `SymPostRMSNorm`, and a `NormalTanhPolicy` head (`action_head_beta = 1.0`, `log_std in [-5.0, 0.5]`).

### Asymmetric Privileged Value Observation (922 Dimensions)

Used strictly during training, the twin critic (`FlashSACDoubleCritic`) receives `93`-D proprioception, `9`-D anchor-relative state, `4`-D root error, `239`-D multi-body tracking errors, `544`-D future reference, and `33`-D dynamics-randomization parameters (`floor_friction`, `encoder_bias`, `com_offset`). Two independent Z2-invariant ensembles each apply `UnitRMSNorm(922) -> UnitLinear(922, 384) -> 2 × SimBa residual blocks (384 -> 1536 -> 384, LN + SiLU) -> SymPostRMSNorm(384)` and a zero-initialized `32`-bin HL-Gauss distributional head over `[-5.0, 5.0]` (`hlg_sigma_ratio = 0.75`) reading the even subspace alone. Both policy and value inputs use Z2-pooled `FastRunningNorm` (`eps = 1e-2`, `clip = 10.0`).

---

## 3. Short-Horizon Optimization and Schedules

- **Objective**: Maximum-entropy analytic policy gradients backpropagated through closed-loop MotrixGrad-Metal rollouts with discount `gamma = 0.98`, `TD(0.95)` targets computed via a fused Metal kernel (`soft_td_lambda_targets`) from tracking reward only (clipped `min(V1_tgt, V2_tgt)` bootstrap over `[-5, 5]`; terminal policy value uses `mean(V1_tgt, V2_tgt)`; Polyak target update `tau = 0.05`; critic minibatches of `4,096` drawn from the `2` most recent iterations; entropy temperature `temp_init = 0.005`, `target_sigma = 0.15`; per-step RMS gradient clipping `rms_clip_kappa = 2.0` + global norm clip `10.0`).
- **Two-phase short window**: Starts at `H = 12` control steps (`0.24 s`, `early_v_updates = 2`) and switches at iteration `2,300` to `H = 24` control steps (`0.48 s`, `v_updates = 3`).
- **Optimizer & precision**: `MimicDuoOptimizer` runs **Polar-3 NorMuon** (3-step Polar Express quintic Newton–Schulz orthogonalization inside each Z2 even/odd eigenblock with momentum `0.95` and Parseval row-RMS equalization) paired with **block-wise Cholesky input whitening** (`pi_white = 0.2`, refreshed every `10` steps on actor input layers `embedder_w` and `goal_enc.layers[0]`, and every step for `it <= 20`), plus Adam (`wd = 0.0`) for norms, biases, heads, and critic embedder. All GEMMs execute in `bfloat16` while master weights, optimizer states, norms, log-probs, and physics math remain in `float32`.
- **Weight averaging**: Evaluation and deployment use a decreasing-tau anytime EMA of policy weights (`d_wu = t / (t + 7)` warmup cap) so early milestones track rapid learning while late checkpoints stay smooth.

| Parameter | Canonical Schedule (`configs/train.sh`) |
| :--- | :--- |
| Short-horizon window switch | `H = 12 (vU = 2) -> H = 24 (vU = 3)` at iter `2,300` |
| Actor LR (`Init / Mid / End`) | `1.25e-3 -> 2.1e-4` (iter `3,800`) `-> 2.0e-5` (iter `35,000`) |
| Critic LR (`Init / Mid / End`)* | `1.30e-3 -> 3.8e-4` (update `11,400`) `-> 3.0e-5` (update `105,000`) |
| Actor EMA `tau` (`Init / Mid / End`) | `0.18 -> 0.007` (iter `3,200`) `-> 0.004` (iter `13,000`) |
| Incremental `BonesFastExam` | Start iter `2,000` (`25%` mirror-paired shard) / every `1,800` iters / every `1,500` iters after Stage 2 |
| Offline Tier-1 priors (`Moments / Postures`) | `30% -> 20%` / `15% -> 10%` (`stage2_scale = 1.0`) |

*\*Critic LR milestones are counted in cumulative critic updates (`2`/iter before iter `2,300`, `3`/iter thereafter, placing the midpoint near iter `4,570`).*

---

## 4. Actor-Only Decoupling, Curriculum, and Randomization

- **Actor-only Capsule SC & Smooth Survival Boundary decoupling**: Both shaping penalties inject gradients exclusively into the actor's physics backward pass (`gq_extra_all`), leaving the critic's tracking reward and HL-Gauss value scale completely invariant:
  - **Analytical Capsule Self-Collision (`G1MetalCapsuleSC`)**: `24 mm` leg-leg clearance margin (`weight = 0.78`), reference-matched body margin clipped to `1.5–8 mm` (`weight = 0.102`), kinematic-tree socket-pair capsule offsets calibrated against mesh clearances, and soft joint-limit projection at `0.90` of hard limits.
  - **Conflict-Gated Deadzone-Huber Joint-Tracking Barrier**: `weight = 0.20`, `deadzone = 0.18 rad`, Huber slope cap `0.35 rad`; suppresses off-manifold limb drift while yielding whenever an opposing self-collision gradient is active.
  - **Smooth Survival Boundary (`actor_fail_penalty_and_grad`)**: Enabled at iter `2,000` (`weight = 0.75`), applying smooth exponential barriers near the pelvis height (`0.25 m`, `tau_z = 0.015 m`) and vertical gravity (`0.80`, `tau_g = 0.03`) termination limits.
- **FailureCurriculum & Tier-1 Priors (`BonesFailureCurriculum`)**: Combines 1,024-cluster k-means base coverage, offline Tier-1 risky moments & rare postures, Beta-Thompson mirror-pooled review (`review_share: 0.15 -> 0.30`, capacity `4,096`), reverse bisection (`0.05 -> 0.10`), Stage-2 frontier practice (`0.25 -> 0.45`, starting iter `3,000` or earlier when real falls `<= 200`), and anti-starvation top-`2,048` fallback when fewer than `200` clips fail.
- **Incremental `BonesFastExam` + `OracleBranch` + `RealPhysicsEMAStream`**:
  - `BonesFastExam` sweeps `25%` of the 129,514 library per pass at `W = 16,384` (never splitting `_M` mirror pairs) while rechecking failing and near-boundary (`margin < 0.35`) clips, harvesting pre-failure states into `RealPhysicsCarryBank` (`131,072` slots) and `OracleStatePool`.
  - `OracleBranchManager` reserves `35%` of training lanes for branching from carried and pre-failure states (`oracle_hard_frac: 0.50 -> 0.65`).
  - `RealPhysicsEMAStream` starts at iter `1,800` with a `150`-step burn-in, stepping `2,048` continuing EMA worlds `2` control steps per iteration to supply `25%` of rollout start states.
- **Startup alignment, delayed reset push, and DR**: `frame0_align_frac = 0.35`, `mid_pa_jitter = 0.35`, single-launch GPU `mid_hist_from_ref` (`k_fill_mid_hist_bones_f16`); delayed reset push (`prob = 0.25`, `size = 1.6`, omitted at frame 0, enabled at iter `2,000` and ramped from `0.25×` to `1.0×` over `2,500` iters); ground friction `U[0.3, 1.2]`, joint encoder offsets `±0.01 rad`, CoM offset `±[0.025, 0.05, 0.05] m`, proprioceptive noise, and action-rate penalty `-0.10`.

---

## 5. Engine Microbenchmarking (`scripts/bench_engine.py`)

[scripts/bench_engine.py](../scripts/bench_engine.py) measures standalone `MotrixGrad-Metal` forward and full VJP throughput and memory aligned with Table 1 of the paper:

```bash
uv run scripts/bench_engine.py \
  --mmap-dir data/bones_mmap_v1 \
  --worlds 512,1024,2048,4096,8192,16384 \
  --configs 4x5ms,2x10ms \
  --runs 3 \
  --out runs/bench/engine_bench.json
```
