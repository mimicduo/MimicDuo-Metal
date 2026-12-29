# Installation and Data Preparation

`MimicDuo-Metal` is the native Apple Silicon Metal + MLX port of [MimicDuo](https://github.com/mimicduo/MimicDuo), with **zero PyTorch and zero Triton runtime dependencies**. This guide covers macOS Apple Silicon prerequisites, environment setup with `uv` using the bundled prebuilt `motrixgrad` + `motrixgrad-g1-metal` binary wheels in `wheels/`, verifying the test suite under the Metal API validation layer, constructing the canonical 129,514-clip BONES-SEED memory-mapped cache (`data/bones_mmap_v1/`) directly from HuggingFace or from an existing compact `.pt`, obtaining or building offline Tier-1 prior tables (`tier1_tables.npz`), and preparing optional LAFAN1 OOD caches.

> **Robot Topology Scope:** The bundled `MotrixGrad-Metal` engine (`motrixgrad-g1-metal`) is specialized for the Unitree G1 humanoid; a general-topology version is not publicly available at this time. To migrate to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine).

---

## 1. Prerequisites

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon Mac (`arm64`) with 16+ GB Unified Memory | Verified on Apple M5 Max (`applegpu_g17s`, 18 CPU cores, 128 GiB Unified Memory) and Apple M4. Peak full-library training memory is ~2.8–3.8 GiB (`H=24`), plus the 6.26 GiB page-cached `ref.bin` mmap. |
| **Operating System** | macOS 14+ (Sonoma / Sequoia or newer) | Uses precompiled MSL 3.1 `.metallib` kernels embedded inside `motrixgrad-g1-metal`. |
| **Compiler Toolchain** | **Not required at runtime** | Prebuilt `motrixgrad-g1-metal` binary wheels for Python 3.11, 3.12, and 3.13 are bundled in `wheels/` (verified by `wheels/SHA256SUMS.txt`). |
| **Disk Space** | ~35 GB free space | `g1.tar.gz` (23.5 GB) + `data/bones_mmap_v1/ref.bin` (6.26 GiB). |
| **Package Manager & Python** | [`uv`](https://docs.astral.sh/uv/) and Python 3.11–3.13 | Verified with `mlx>=0.30.0` (tested on `0.33.0`), `numpy>=1.26.0`, `scipy>=1.13.0`, and `mujoco>=3.2.0` (tested on `4.2.0`). |

---

## 2. Environment Setup and Wheel Verification

Install all dependencies (including the bundled `motrixgrad` and `motrixgrad-g1-metal` wheels from `wheels/` via `[tool.uv] find-links = ["wheels"]`) with `uv`:

```bash
git clone https://github.com/mimicduo/MimicDuo-Metal.git
cd MimicDuo-Metal

# Create .venv and install MLX, motrixgrad + motrixgrad-g1-metal wheels, NumPy, SciPy, MuJoCo, and pytest
uv sync --extra dev

# Optional: add BONES-SEED dataset download/parquet dependencies (huggingface-hub, pyarrow)
uv sync --extra data

# Reinstall/verify the bundled MotrixGrad Metal binary wheels
make build
```

Verify wheel checksums and run all **103 unit and end-to-end tests** under the Metal API validation layer:

```bash
(cd wheels && shasum -a 256 -c SHA256SUMS.txt)
MTL_DEBUG_LAYER=1 make test
# Or directly via uv:
MTL_DEBUG_LAYER=1 uv run pytest -v tests/
```

Expected result: `103 passed` with zero Metal API validation warnings or errors.

---

## 3. Building the Canonical BONES-SEED 129,514 Dataset (Zero PyTorch)

`MimicDuo-Metal` trains and evaluates on the **129,514** Unitree G1 BONES-SEED motions matching the public MimicNow index (`47,334,592` frames, `262.97` hours at 50 Hz, `64,735` `_M` mirror pairs). You can prepare `data/bones_mmap_v1/` either **directly from HuggingFace** (recommended on macOS — skips any intermediate `.pt` file) or **from an existing `bones_seed_129514_compact.pt`**.

### Path A: Direct from HuggingFace `bones-studio/seed` (Recommended on macOS)

1. Request access and accept the license (*Motion Data by Bones Studio*) at [`bones-studio/seed`](https://huggingface.co/datasets/bones-studio/seed), then export `HF_TOKEN`:

```bash
export HF_TOKEN=hf_your_token_here
```

2. Download the pinned archive (`g1.tar.gz`, 23.5 GB), metadata (`seed_metadata_v004.parquet`), and canonical 129,514 clip index:

```bash
uv run scripts/prepare_bones_seed.py download \
  --data-dir data/raw/bones_seed
```

3. Stream `g1.tar.gz` directly into `data/bones_mmap_v1/` (`ref.bin`, `meta.json`, `names.json`, `clips.npz`) with automatic fingerprint verification against [results/bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json):

```bash
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out-dir data/bones_mmap_v1 \
  --workers 8
```

*(Already have a MimicNow `g1_50hz` store? Run `uv run scripts/prepare_bones_seed.py from-mimicnow --mimicnow-store /path/to/g1_50hz --out-dir data/bones_mmap_v1`.)*

4. Attach offline Tier-1 prior tables (`data/bones_mmap_v1/tier1_tables.npz`, see Section 4 below) and optionally precompute the 1,024-cluster curriculum cache:

```bash
# Option 1: Download canonical bones_seed_129514_tier1_tables.npz from the v0.1.0 Release into data/bones_mmap_v1/tier1_tables.npz
# Option 2: Compute directly from data/bones_mmap_v1/ (~15 s on Apple Silicon, zero PyTorch):
uv run scripts/build_prior_tables.py \
  --mmap-dir data/bones_mmap_v1 \
  --out data/bones_mmap_v1/tier1_tables.npz
```

### Path B: Converting an Existing `bones_seed_129514_compact.pt` (Zero PyTorch)

If you already built `bones_seed_129514_compact.pt` on a Linux workstation, [scripts/fetch_and_prepare_data.py](../scripts/fetch_and_prepare_data.py) streams `ref.bin` directly out of the `.pt` ZIP archive in 64 MiB chunks (**without importing PyTorch**), validates either a `.pt` or `.npz` prior table file, and precomputes the MLX k-means curriculum cache:

```bash
uv run scripts/fetch_and_prepare_data.py \
  --bones-pt data/bones_seed_129514_compact.pt \
  --prior-tables data/bones_seed_129514_tier1_tables.npz \
  --out-dir data/bones_mmap_v1 \
  --seeds 0
```

Pass `--seeds 0,1,2` to precompute 1,024-cluster k-means curriculum caches for multiple random seeds at once. For explicit no-priors ablations, pass `--allow-no-priors` instead of `--prior-tables`.

### Catalog Fingerprints & Generated Cache Layout (`data/bones_mmap_v1/`)

Official reference digests in [results/bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json):

- **Dataset catalog digest (`catalog_sha256`)**: `a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1`
- **Canonical clip-order digest (`motion_names_sha256`, `compact_json_v1`)**: `331eed692d9ff317f0e063a549717f01af8eabbc92613ed389b9774b595c7321`
- **Sorted `name\tlength` TSV digest (`sha256_sorted_name_length_tsv`)**: `6128daf19d403b954d85fada1fb519d52650524d553443a728a61b7e5d102c30`

| File | Size | Purpose |
| :--- | :---: | :--- |
| `ref.bin` | `6.26 GiB` | Raw contiguous `float16` `[47_334_592, 71]` binary array. Mapped via `np.memmap(..., mode="r")` and bound **zero-copy** to Metal GPU via `MTLDevice::newBufferWithBytesNoCopy`. |
| `meta.json` | `~0.6 KiB` | Format tag (`bones_mmap_v1`), dimensions, `names_sha256` (`compact_json_v1`), `catalog_sha256`, `sha256_sorted_name_length_tsv`, and mirror-pair count (`64,735`). |
| `names.json` | `4.5 MiB` | Compact UTF-8 JSON array of all 129,514 motion names (exact bytes hashed for `compact_json_v1`). |
| `clips.npz` | `2.5 MiB` | `starts` (`int64`), `lengths` (`int64`), and `mirror_twin` (`int32`) arrays. |
| `tier1_tables.npz` | `~0.4–1.0 MiB` | Validated offline Tier-1 prior sampling tables (7 risky-moment classes + rare-pose visit intervals), auto-discovered by `configs/train.sh`. |
| `curr_cache_seed{s}.npz` | `11.6 MiB` | Optional MLX GPU-computed 1,024-cluster reference-rarity k-means assignments and mirror-twin bin maps for seed `s`. |

---

## 4. Offline Prior Sampling Tables (`PRIOR_TABLES`)

You can obtain validated offline prior tables (`tier1_tables.npz`) in either of two ways:

1. **Download canonical release asset (recommended for BONES-SEED 129,514):** Download `bones_seed_129514_tier1_tables.npz` directly from the [`v0.1.0` Release](https://github.com/mimicduo/MimicDuo-Metal/releases/tag/v0.1.0), verify its checksum against `SHA256SUMS.txt`, and place it at `data/bones_mmap_v1/tier1_tables.npz` (or pass `--prior-tables` to `scripts/fetch_and_prepare_data.py`).
2. **Build directly on macOS (zero PyTorch):** Run `uv run scripts/build_prior_tables.py --mmap-dir data/bones_mmap_v1 --out data/bones_mmap_v1/tier1_tables.npz` (also accepts `--bones-pt` for any custom G1 compact `.pt` library).

---

## 5. Baked Physics Models (Bundled Inside `motrixgrad-g1-metal`) and `assets/`

The immutable G1 binary models are packaged directly inside the `motrixgrad-g1-metal` wheel and resolved via `motrixgrad.g1.DEFAULT_BAKED` / `DEFAULT_CAPSULES`, while `assets/` ships the MuJoCo XML scene for CPU cross-simulator checks:

- `motrixgrad_g1_metal/_assets/g1_supermimic.bin` (`9,680 B`, magic `"G1CU"` v2) — fixed-topology Unitree G1 29-DoF rigid-body model (`G1CudaModel`, 30 bodies / 32 links, 72 analytical floor contact points).
- `motrixgrad_g1_metal/_assets/g1_capsules_sm.bin` (`49,312 B`, magic `"CAPS"` v2) — analytical capsule self-collision tree (`CapsuleSCModel`) for actor-only differentiable clearance penalties and passive evaluation self-contact probing.
- `assets/scene_g1_mode_b.xml` — MuJoCo XML scene used by the native macOS CPU MuJoCo 4.2.0 cross-simulator evaluator (`eval_mujoco_cpu.py`) and standalone prior table builder.

---

## 6. Reserved LAFAN1 OOD Cache Format

`BonesMotionLibMLX` is paired with a pure-NumPy/MLX `LAFANMotionLib` interface (`mimicduo_metal/data/bones_motion.py`) for zero-shot out-of-distribution evaluation on retargeted 50 Hz LAFAN1 clips. Place per-clip `.npz` files named `<clip_name>_50hz_3696f8c8.npz` in a directory passed to `--lafan-dir` (or `LAFAN1_DIR` in `configs/eval.sh`). Each `.npz` stores six `float32` arrays at 50 Hz:

- `qpos` `[T, 36]` (`pos[3]`, `quat_wxyz[4]`, `joints[29]`)
- `qvel` `[T, 35]` (`lin_vel[3]`, `ang_vel_local[3]`, `joint_vel[29]`)
- `body_pos` `[T, 14, 3]`
- `body_quat` `[T, 14, 4]` (`wxyz`)
- `body_lin_vel` `[T, 14, 3]`
- `body_ang_vel` `[T, 14, 3]`

---

## 7. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `HF_TOKEN` / HTTP 401 or 403 during `prepare_bones_seed.py download` | `bones-studio/seed` is a gated HuggingFace dataset. | Request and accept the license at `https://huggingface.co/datasets/bones-studio/seed` and export `HF_TOKEN`. |
| `No matching distribution found for motrixgrad-g1-metal` | Active Python version is outside `3.11–3.13` or not on `arm64` macOS. | Recreate `.venv` with `uv venv --python 3.13` (or `3.11` / `3.12`) and run `uv sync --extra dev`. |
| `ImportError: motrixgrad` / `motrixgrad_g1_metal` | Bundled wheels in `wheels/` were not installed into the active `.venv`. | Run `make build` or `uv pip install --find-links wheels motrixgrad==0.1.0 motrixgrad-g1-metal==0.1.0`. |
| `bind_bones_ref_mmap: pointer must be page-aligned` | Buffer passed to `bind_bones_ref_mmap` is not aligned to the macOS page size (`16 KiB` on Apple Silicon). | Always load `ref.bin` via `BonesMotionLibMLX` (`np.memmap`), which maps on OS page boundaries automatically. |
| `Tier-1 prior tables (.npz) not found` at training launch | `configs/train.sh` enforces validated offline Tier-1 priors by default. | Download `bones_seed_129514_tier1_tables.npz` from the `v0.1.0` Release, build via `scripts/build_prior_tables.py`, or set `ALLOW_NO_PRIORS=1` for an explicit ablation. |
| `names_sha256 mismatch` error | Prior tables or `curr_cache_seed*.npz` were generated from a differently ordered catalog. | Rebuild `data/bones_mmap_v1/` and prior tables from the same canonical BONES-SEED 129,514 catalog. |
| `MTL_DEBUG_LAYER=1` test failure or assertion | Shader buffer bounds or Metal API contract violated after a local shader edit. | Run `MTL_DEBUG_LAYER=1 uv run pytest -v tests/test_l1_physics.py` to isolate the failing primitive with full Metal validation diagnostics. |
