# MimicDuo-Metal

**Native Apple Silicon Metal + MLX Implementation of MimicDuo: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes**

English | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![Metal + MLX](https://img.shields.io/badge/Metal-MLX-1D1D1F.svg)](docs/INSTALL_AND_DATA.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Paper (arXiv)](https://arxiv.org/abs/2612.45358) · [Project Page & Interactive Results](https://mimicduo.github.io) · [Install & Data](docs/INSTALL_AND_DATA.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md)

**Platforms:** [NVIDIA CUDA (`MimicDuo`)](https://github.com/mimicduo/MimicDuo) · [AMD ROCm (`MimicDuo-ROCm`)](https://github.com/mimicduo/MimicDuo-ROCm) · **Apple Silicon Metal (this repo)**

![MimicDuo minute-level convergence, overall profile, and training compute](docs/assets/fig1_teaser_en.png)

---

## Overview

**MimicDuo-Metal** is the native Apple Silicon **Metal + MLX** implementation of the final frozen [MimicDuo](https://github.com/mimicduo/MimicDuo) training and evaluation recipe (zero PyTorch or Triton runtime dependencies), executing both the **MotrixGrad** fixed-topology differentiable rigid-body solver and the full two-horizon policy learning pipeline directly on Apple Silicon GPUs (verified on a single **Apple M5 Max**, 40-core GPU, 128 GB unified memory).

Training a single whole-body humanoid tracking policy on 129,514 motions faces a mismatch between short-horizon pose correction and long-horizon yaw or gait-phase drift. MimicDuo resolves this mismatch without a world model by letting reached states—rather than gradients—cross the long horizon, combining full-library forward screening with short-window maximum-entropy analytic physics gradients.

![Two-horizon training loop on MotrixGrad](docs/assets/fig2_loop_en.png)

- **Native MSL 3.1 MotrixGrad-Metal solver.** Ports the exact discrete impulse-balance 341-NNZ sparse Primal Newton–Cholesky forward solver, 576 B private-ring implicit adjoint backpropagation, 14-body tracking task / `pi_body` FK / V5 step-fuse kernels, and 743-pair analytic capsule self-collision clearance to Metal Shading Language (`1 world = 1 32-lane SIMD-group`, `WPB=1` threadgroup-SRAM occupancy specialization), reaching **2.56M env steps/s** forward / **1.88M env steps/s** full VJP (`W=16,384`, `4 × 5 ms`, paper `bones_seed_dyn` corpus) with only **0.133 GiB** VJP engine memory, and shipping as a precompiled `motrixgrad-g1-metal` binary wheel (`wheels/`) with embedded `.metallib` kernels—no Xcode or compiler toolchain required at runtime.
- **Zero-copy Metal ↔ MLX unified-memory stack.** Shares MLX's `MTLDevice`, `MTLBuffer`, and `MTLCommandBuffer` via custom `nanobind` `mlx::core::Primitive` bindings (`MTLEvent` GPU-to-GPU sync, single-encoder mega-fused rollout/backward primitives, and `newBufferWithBytesNoCopy` binding the 6.26 GiB BONES-SEED `ref.bin` mmap directly on GPU). Pairs $\mathbb{Z}_2$ block-diagonal policy and 32-bin HL-Gauss twin value networks with custom zero-atomic `mx.fast.metal_kernel` symmetry/norm/TD($\lambda$) ops, saved-activation split `dX` + chunked batched `dW` actor backward, Polar-3 NorMuon with input Cholesky whitening, and GPU-resident screening/EMA/Oracle streams.
- **Exact full-library quality parity on Apple M5 Max in 3.83 GiB unified memory.** Trained across all **129,514** BONES-SEED motions for 4,000 updates (`7m 56s` end-to-end, `3.83 GiB` peak unified memory—5× lower than CUDA), the checkpoint achieves **0/129,514 failures** in both native MotrixGrad-Metal (`Return = 0.9664`) and independent MuJoCo-Warp `scOFF` (`Return = 0.9656`), **0/129,514 failures** in independent MuJoCo-Warp `scON` at `it=3,950` (`Return = 0.9653`), and reproduces the paper's RTX 5090 `it=4,000` `scON` metrics (`Return = 0.9655`, `SC Rate = 0.32%`, `Local MPJPE = 18.18 mm`, `P1 = 0.8131`).

Full benchmark tables, interactive convergence curves, ablation analyses, and real-robot Unitree G1 footage are available on the [project page](https://mimicduo.github.io).

---

## Verified Apple M5 Max Results

### Standalone MotrixGrad-Metal Engine Microbenchmark (Aligned with Paper Table 1)

Measured with [scripts/bench_engine.py](scripts/bench_engine.py) under the exact paper Table 1 / Fig. 3 protocol: **`bones_seed_dyn`** active dynamic states (stratified across high linear speed, angular speed, crouches/jumps, and joint velocities, `seed=0`), `50 Hz` control (`4 × 5 ms` substeps; `max_iterations=12`, `floor_friction=1.0`, `use_implicit_stiffness=True`, `warm_start=True`), **3 isolated processes × (10 warm-up + 40 timed steps)**, reporting median of medians (neural networks excluded; one 20 ms control period counts as one env step; backward is not counted again):

#### 16,384 Parallel Environments (`4 × 5 ms`, Side-by-Side with Paper Table 1)

| Engine | Hardware | Fwd Rate ↑ (`M/s`) | VJP Rate ↑ (`M/s`) | Fwd ms ↓ | Bwd ms ↓ | Total VJP ms ↓ | Fwd Mem ↓ (`GiB`) | VJP Mem ↓ (`GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MotrixGrad-Metal** (`4 × 5 ms`) | **Apple M5 Max** | **`2.56`** | **`1.88`** | **`6.408`** | **`2.386`** | **`8.712`** | **`0.019`** (`0.077` RSS) | **`0.133`** (`0.092` RSS) |
| **MotrixGrad-Metal** (`2 × 10 ms`) | **Apple M5 Max** | **`4.66`** | **`3.48`** | **`3.514`** | **`1.323`** | **`4.702`** | **`0.019`** (`0.076` RSS) | **`0.087`** (`0.091` RSS) |
| *MotrixGrad* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *6.67* | *4.42* | *2.458* | *1.227* | *3.706* | *0.656* | *0.742* |
| *MotrixGrad* (`2 × 10 ms`, Paper §5.2) | *RTX 5090* | *12.98* | *8.67* | *1.262* | *0.623* | *1.889* | *0.656* | *0.711* |
| *NablaEngine* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *4.14* | *2.86* | *3.954* | *1.833* | *5.737* | *1.615* | *2.615* |
| *MuJoCo-Warp 4.0.1* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *1.28* | *—* | *12.813* | *—* | *—* | *2.203* | *—* |

*Memory accounting note:* For Apple M5 Max unified memory, `Fwd Mem` / `VJP Mem` report MLX peak GPU allocator memory (`mx.get_peak_memory()`, explicit `576 B`/substep tape; private tape ring uses `0.104 GiB` at `W=16,384`), and `RSS` reports full isolated-process peak resident memory (`ru_maxrss`). Paper CUDA numbers report process peak VRAM including CUDA/PyTorch context overhead.

#### Batch-Size Scaling on Apple M5 Max (`4 × 5 ms`, `bones_seed_dyn`, `0` Non-Convergences / Failures)

| Parallel Envs (`W`) | Fwd ms ↓ | Bwd ms ↓ | Total VJP ms ↓ | Fwd Rate ↑ (`M/s`) | VJP Rate ↑ (`M/s`) | Fwd Mem ↓ (`GiB`) | VJP Mem ↓ (`GiB`) | Mean Newton Iters |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `0.767` | `0.273` | `0.889` | `0.67` | `0.58` | `0.001` | `0.005` | `2.62` |
| `1,024` | `0.873` | `0.348` | `1.074` | `1.17` | `0.95` | `0.001` | `0.009` | `2.67` |
| `2,048` *(train batch)* | `1.257` | `0.491` | `1.618` | `1.63` | `1.27` | `0.002` | `0.018` | `2.67` |
| `4,096` | `2.122` | `0.795` | `2.767` | `1.93` | `1.48` | `0.005` | `0.035` | `2.65` |
| `8,192` | `3.499` | `1.314` | `4.697` | `2.34` | `1.74` | `0.010` | `0.070` | `2.66` |
| **`16,384`** | **`6.408`** | **`2.386`** | **`8.712`** | **`2.56`** | **`1.88`** | **`0.019`** | **`0.133`** | `2.65` |

On `4 × 5 ms`, **MotrixGrad-Metal** on Apple M5 Max reaches **2.00×** the forward throughput of RTX 5090 MuJoCo-Warp (`2.56` vs. `1.28 M env steps/s`) with **`0.37×` backward/forward ratio** (`2.386 ms` vs. `6.408 ms`) and **`0` non-convergences, `0` failures, and `0` contact overflows** across all batch sizes.

### Training Throughput and Hardware Profile (`Apple M5 Max`, 40-Core GPU, 128 GB Unified Memory)

Measured on a single Apple M5 Max (macOS 27.2.1, MLX 0.33.0, 2,048 parallel environments, 129,514 BONES-SEED clips, canonical `configs/train.sh`):

| Stage / Component | Steady Latency | Notes |
| :--- | :---: | :--- |
| **Pure MotrixGrad-Metal (`W=16,384`, `4 × 5 ms`, `bones_seed_dyn`)** | `6.41 ms` fwd / `8.71 ms` VJP | `2.56M` fwd / `1.88M` VJP env steps/s (`0.133 GiB` VJP mem) |
| **Phase 1 (`H=12`, 2 value updates)** | `80.6 ms/it` live / `89.6 ms/it` scan | `2.80×` faster than unoptimized baseline (`250.6 ms/it`), `2.05 GiB` peak |
| **Phase 2 (`H=24`, 3 value updates + EMA stream)** | `151.3 ms/it` live / `156.9 ms/it` scan | `2.88×` faster than unoptimized baseline (`451.4 ms/it`), `-48.4%` peak mem |
| **Incremental 25% library screening (`~32k–34k` clips, `W=16,384`)** | `9.15 s` / `9.52 s` | GPU-resident `BonesFastExam` + `k_exam_step_bf16` (`0` falls at Exam #2) |
| **4,000-update end-to-end training (`SEED=0`)** | `476.4 s` (`7m 56s`) | `140.13M` differentiable env steps, **`3.83 GiB`** (`3,922 MB`) peak unified mem |

### Full-Library 129,514-Clip Acceptance (`it=3,950` & `it=4,000`, `SEED=0`)

Checkpoints trained natively on Apple M5 Max (canonical `configs/train.sh --iters 4000`, `SEED=0`, zero PyTorch) evaluated natively in MotrixGrad-Metal and exported via `export_torch_ckpt.py` for independent MuJoCo-Warp `scON`/`scOFF` verification, compared item-by-item against the paper's RTX 5090 benchmark (`it=3,950` / `it=4,000`, 3-seed mean):

| Evaluator & Configuration | Platform | Return ↑ | Fails ↓ | Strict SR ↑ | Local MPJPE ↓ | Global MPJPE ↓ | SC Rate ↓ | P1 Return ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuJoCo-Warp `scON`** (Paper Table 2) | RTX 5090 (`it=4,000`, `n=3`) | `0.9663` | `0.7` (`1/0/1`) | `99.997%` | `17.99 mm` | `67.63 mm` | `0.32%` | `0.8145` |
| **MuJoCo-Warp `scON`** (This Repo) | **Apple M5 Max** (`it=4,000`, `s0`) | **`0.9655`** | **`2`** (`99.9985%`) | **`99.978%`** | **`18.18 mm`** | **`69.81 mm`** | **`0.32%`** | **`0.8131`** |
| **MuJoCo-Warp `scON`** (Paper Table 4) | RTX 5090 (`it=3,950`, `n=3`) | `0.9662` | `0.0` (`0/0/0`) | — | `18.06 mm` | `67.93 mm` | `0.32%` | — |
| **MuJoCo-Warp `scON`** (This Repo) | **Apple M5 Max** (`it=3,950`, `s0`) | **`0.9653`** | **`0`** (`100.000%`) | **`99.979%`** | **`18.23 mm`** | **`70.44 mm`** | **`0.32%`** | **`0.8128`** |
| **MuJoCo-Warp `scOFF`** (Paper Table 3) | RTX 5090 (`it=4,000`, `n=3`) | `0.9664` | `0.0` (`0/0/0`) | `99.998%` | `17.97 mm` | `67.53 mm` | `0.41%` | `0.8150` |
| **MuJoCo-Warp `scOFF`** (This Repo) | **Apple M5 Max** (`it=4,000`, `s0`) | **`0.9656`** | **`0`** (`100.000%`) | **`99.980%`** | **`18.15 mm`** | **`69.71 mm`** | **`0.40%`** | **`0.8137`** |
| **MotrixGrad-Metal** (Native M5 Max) | **Apple M5 Max** (`it=4,000`, `s0`) | **`0.9664`** | **`0`** (`100.000%`) | **`99.980%`** | **`18.24 mm`** | **`67.77 mm`** | `2.30%` | **`0.8131`** |
| **MotrixGrad-Metal** (Native M5 Max) | **Apple M5 Max** (`it=3,950`, `s0`) | **`0.9663`** | **`0`** (`100.000%`) | **`99.980%`** | **`18.31 mm`** | **`68.51 mm`** | `2.28%` | **`0.8126`** |

Across all **129,514** clips (`it=4,000`, `47,205,078` active control steps, `582,615,040` physics substeps, `0` solver non-convergences/failures/overflows):
- **MotrixGrad-Metal vs. MuJoCo-Warp `scON`**: Pearson **`r = 0.9817`** (return) / **`r = 0.9939`** (MPJPE), mean local MPJPE difference **`-0.060 mm`**, pass/fail agreement **`99.9985%`** (`129,512 / 129,514` both pass, `0` Metal-only fail).
- **MotrixGrad-Metal vs. MuJoCo-Warp `scOFF`**: Pearson **`r = 0.9833`** (return) / **`r = 0.9944`** (MPJPE), mean local MPJPE difference **`-0.081 mm`**, pass/fail and strict pass/fail agreement **`100.000%`** (`129,514 / 129,514` both pass, `0` disagreements).

---

## Quick Start

All dependency management and script execution use [`uv`](https://docs.astral.sh/uv/) on Apple Silicon (macOS 14+ / 15+, Python 3.11–3.13).

### 1. Install Dependencies and Verify MotrixGrad-Metal Wheels

```bash
git clone https://github.com/mimicduo/MimicDuo-Metal.git
cd MimicDuo-Metal

# Install Apple MLX, prebuilt motrixgrad + motrixgrad-g1-metal wheels, NumPy, SciPy, MuJoCo, and dev test dependencies
uv sync --extra dev

# Install/verify prebuilt MotrixGrad Metal binary wheels (reads MOTRIXGRAD_DIST when present)
make build

# Run full L1/L2 test suite with Metal API validation (103 tests)
make test
```

### 2. Prepare Zero-Copy BONES-SEED Unified-Memory Cache

Build `data/bones_mmap_v1/` directly from HuggingFace (`bones-studio/seed`) with zero PyTorch required—or convert an existing compact `.pt` archive—and attach offline Tier-1 prior tables (download `bones_seed_129514_tier1_tables.npz` from the `v0.1.0` Release or build locally via `scripts/build_prior_tables.py`; see [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md)):

```bash
# Option A: Directly from HuggingFace bones-studio/seed (zero PyTorch; requires uv sync --extra data and HF_TOKEN)
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack --data-dir data/raw/bones_seed --out-dir data/bones_mmap_v1
uv run scripts/build_prior_tables.py --mmap-dir data/bones_mmap_v1 --out data/bones_mmap_v1/tier1_tables.npz

# Option B: From an existing compact .pt + prior table (.npz or .pt)
uv run scripts/fetch_and_prepare_data.py \
  --bones-pt /path/to/bones_seed_129514_compact.pt \
  --prior-tables /path/to/bones_seed_129514_tier1_tables.npz \
  --out-dir data/bones_mmap_v1 \
  --seeds 0
```

### 3. Train

Run the exact frozen paper recipe on Apple Silicon:

```bash
# Canonical 35,000-update run (auto-discovers tier1_tables.npz inside MMAP_DIR)
MMAP_DIR=data/bones_mmap_v1 OUT_DIR=runs/mimicduo_metal_s0 SEED=0 \
  bash configs/train.sh

# Run up to the 4,000-update checkpoint milestone (~7m 56s on Apple M5 Max)
MMAP_DIR=data/bones_mmap_v1 OUT_DIR=runs/mimicduo_metal_4k_s0 SEED=0 \
  CKPT_ITERS=3950,4000 bash configs/train.sh --iters 4000
```

To inspect all training options directly:

```bash
uv run mimicduo-metal-train --help
```

### 4. Evaluate and Profile

Run MimicDuo-only evaluation natively in MotrixGrad-Metal (full 129,514 clips), optionally paired with native macOS CPU MuJoCo (`scON`/`scOFF`), SplitMix64 push robustness, LAFAN1 OOD (reserved entry point), and PyTorch-compatible bundle export for independent MuJoCo-Warp checks:

```bash
# Full 129,514-clip native Metal MotrixGrad evaluation
CKPT=runs/mimicduo_metal_4k_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh

# Add local CPU MuJoCo cross-simulator check + Sim2Sim audit + PyTorch export bundle
CKPT=runs/mimicduo_metal_4k_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 RUN_MUJOCO_CPU=1 MUJOCO_STRATIFIED=256 EXPORT_TORCH_BUNDLE=1 \
  bash configs/eval.sh
```

Profile standalone engine microbenchmarks (paper Table 1 protocol):

```bash
uv run scripts/bench_engine.py --mmap-dir data/bones_mmap_v1 --runs 3
```

See [docs/EVALUATION.md](docs/EVALUATION.md) for offline paired Sim2Sim auditing via `python -m mimicduo_metal.eval.eval_sim2sim`.

---

## Repository Layout

```text
MimicDuo-Metal/
├── mimicduo_metal/
│   ├── engine/         # Thin adapters forwarding to prebuilt motrixgrad / motrixgrad-g1-metal wheels
│   ├── data/           # Zero-copy mmap BONES-SEED loader, LAFAN1 entry, fingerprint check, SplitMix64 push table
│   ├── nn/             # Z2 block-diagonal policy/HL-Gauss critic, fused Metal norm/sym kernels, Polar-3 NorMuon, whitening
│   ├── curriculum/     # Failure curriculum, GPU-resident BonesFastExam, OracleBranch, RealPhysicsEMAStream, priors
│   ├── train/          # Frozen recipe config, two-horizon Metal+MLX trainer, CLI (mimicduo-metal-train)
│   └── eval/           # MimicDuo-only MotrixGrad-Metal & CPU MuJoCo evaluators, Sim2Sim audit, PyTorch export bundle
├── assets/             # Unitree G1 MJCF model for native CPU MuJoCo cross-simulator evaluation
├── wheels/             # Bundled prebuilt motrixgrad binary wheels and SHA256SUMS.txt
├── configs/            # Canonical Apple Silicon launchers: train.sh and eval.sh
├── scripts/            # Zero-torch .pt->mmap prep and Table 1 engine microbenchmark
├── results/            # Canonical 129,514-clip BONES-SEED catalog fingerprint
├── tests/              # 103 L1/L2 tests: physics parity, FD adjoint/capsule/task gradients, Z2 symmetry, curriculum, E2E
└── docs/               # Apple Silicon developer guides and paper figures
```

## Documentation

| Guide | Scope |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | Apple Silicon setup with `uv`, native Metal + MLX build, zero-torch BONES-SEED mmap prep, fingerprints, and Tier-1 prior tables. |
| [docs/TRAINING.md](docs/TRAINING.md) | Canonical frozen training specification: MotrixGrad-Metal dynamics, observations, two-phase window schedule, NorMuon + whitening, and tuning knobs. |
| [docs/EVALUATION.md](docs/EVALUATION.md) | MimicDuo-only evaluation protocol: MotrixGrad-Metal 129,514-clip eval, CPU MuJoCo `scON`/`scOFF`, Sim2Sim audit, Push, LAFAN1 entry, and PyTorch bundle export. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Codebase map, MSL 3.1 SIMD-group solver, WPB=1 occupancy & mega-fusion, zero-copy `mx::Primitive` bridge, custom Metal NN ops, and Apple Silicon optimization profile. |

---

## Citation

If you find MimicDuo or MimicDuo-Metal useful in your research, please cite:

```bibtex
@misc{jia2026mimicduo,
  title         = {{MimicDuo}: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes},
  author        = {Yufei Jia and Zhanxiang Cao and Simiao Wang and Zifan Wang and Meng Li and Heng Zhang and Hanqing Cui and Yue Gao and Mingrui Yu},
  year          = {2026},
  eprint        = {2612.45358},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45358}
}
```

## License

This repository is released under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE) for full terms.
