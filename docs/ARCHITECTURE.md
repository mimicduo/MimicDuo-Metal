# Architecture and Systems Design

`MimicDuo-Metal` co-designs its Apple Silicon Metal differentiable physics engine (`MotrixGrad-Metal`), zero-copy `nanobind` + `mx::Primitive` bridge, custom zero-atomic `mx.fast.metal_kernel` Z2 neural-network operators, and single-barrier two-horizon training loop to exploit Apple Silicon's Unified Memory architecture, SIMD-group hardware shuffles, and 32 KB threadgroup SRAM without any PyTorch or Triton dependency.

![Two-horizon training loop on MotrixGrad](assets/fig2_loop_en.png)

---

## 1. Codebase Map

| Path | Responsibility |
| :--- | :--- |
| `wheels/` | Bundled precompiled `motrixgrad` facade and `motrixgrad-g1-metal` Apple Silicon Metal + MLX binary wheels (`cp311`/`cp312`/`cp313`, `macosx_14_0_arm64`, embedding all 7 precompiled `.metallib` libraries and G1 binary models; verified by `wheels/SHA256SUMS.txt`). |
| `mimicduo_metal/engine/` | Thin Python adapters forwarding to `motrixgrad.g1` for physics & kinematics (`sim.py`), fused task/BONES/V5 ops (`task_ops.py`), and analytical capsule self-collision (`capsule_sc.py`). |
| `mimicduo_metal/data/` | Zero-copy mmap `BonesMotionLibMLX` & `LAFANMotionLib` (`bones_motion.py`), robot/reward constants (`constants.py`), and stateless SplitMix64 push tables (`push_table.py`). |
| `mimicduo_metal/nn/` | Exact Z2 sagittal mirror eigenbasis (`sym.py`), fused Metal Z2/norm/concat kernels & unit-norm layers (`layers.py`), `FlashSACActor` & `FlashSACDoubleCritic` with saved-activation split `dX`/batched `dW` (`networks.py`), HL-Gauss & Metal `soft_td_lambda_targets` (`losses.py`), and Polar-3 NorMuon + blocked Cholesky whitening + anytime EMA (`optim.py`). |
| `mimicduo_metal/curriculum/` | `BonesFailureCurriculum` & `RealPhysicsCarryBank` (`failure_curriculum.py`), GPU-resident incremental `BonesFastExam` (`exam.py`), GPU-resident `RealPhysicsEMAStream` (`ema_stream.py`), `OracleBranchManager` (`oracle_branch.py`), and startup alignment (`startup_align.py`). |
| `mimicduo_metal/train/` | Frozen recipe `MimicDuoConfig` (`config.py`), `MimicDuoTrainer` + `TimingRecorder` (`runner.py`), and `mimicduo-metal-train` CLI (`cli.py`). |
| `mimicduo_metal/eval/` | MimicDuo-only Metal MotrixGrad 129k evaluator (`eval_motrixgrad.py`), multi-core CPU MuJoCo 4.2.0 `scON`/`scOFF` evaluator (`eval_mujoco_cpu.py`), paired Sim2Sim auditor (`eval_sim2sim.py`), FP64 metrics (`metrics.py`), checkpoint runner (`policy_runner.py`), and portable PyTorch bundle exporter (`export_torch_ckpt.py`). |
| `configs/` & `scripts/` | Launchers (`configs/train.sh`, `configs/eval.sh`), zero-PyTorch data preparer (`scripts/fetch_and_prepare_data.py`), and Table 1 engine microbenchmark (`scripts/bench_engine.py`). |
| `tests/` | **103 unit and E2E tests** across 8 modules verifying physics, implicit adjoints, capsule SC, task ops, NN/NorMuon, curriculum, evaluation metrics, and E2E training under `MTL_DEBUG_LAYER=1`. |

---

## 2. MotrixGrad-Metal (MSL 3.1 Architecture)

> **Robot Topology Scope (Unitree G1 Only):** The bundled `MotrixGrad-Metal` engine (`motrixgrad-g1-metal`) is specialized for the fixed 29-DoF Unitree G1 rigid-body topology; a general-topology version is not publicly available at this time. If you wish to migrate this framework to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine) differentiable physics engine.

Every parallel environment simulates the identical 30-body / 29-DoF Unitree G1 kinematic tree (`G1_NNZ = 341` sparse Cholesky non-zeros, `72` analytical floor contact points). MotrixGrad-Metal maps this fixed topology directly onto Apple Silicon GPU execution:

- **1 world = 1 SIMD-group (32 lanes)**: All physics, adjoint, and task kernels map one simulation world to one 32-lane Metal SIMD-group, using native register-level `simd_shuffle`, `simd_shuffle_down`, `simd_shuffle_xor`, and `simd_or` instructions for Kogge–Stone subtree reductions, CRBA/RNEA sweeps, and sparse Cholesky solves—zero atomic contention between worlds.
- **Discrete impulse balance & implicit adjoint**: Each `5 ms` substep solves joint PD actuation (with torque clamping), joint limits, and friction-pyramid ground contacts simultaneously via sparse Cholesky Newton iterations (`max_iterations = 12`). The backward pass differentiates implicitly through the converged equilibrium via a single SPD Cholesky adjoint solve (`k_g1_adjoint_wpb1`), keeping memory strictly constant (`576 B` per substep `G1SubstepTape`) regardless of Newton iteration count.
- **WPB=1 threadgroup SRAM occupancy specialization**: Apple Silicon GPU cores expose `32 KiB` of threadgroup SRAM. `FwdNewtonSmem` (`6,528 B/world`) and `AdjSmem` (`5,376 B/world`) are phase-aliased unions; when dispatched at `WPB=4`, static threadgroup allocation (`26,112 B` forward / `21,504 B` adjoint) caps occupancy to 1 threadgroup/core and causes sibling tail-stalls whenever one of the four worlds takes extra Newton iterations. Compiling specialized `WPB=1` entry points (`k_g1_forward_wpb1`, `k_g1_adjoint_wpb1`, `maxTotalThreadsPerThreadgroup = 32`) cuts per-threadgroup SRAM to `6,528 B` / `5,376 B` (enabling 4–6 independent threadgroups/core with zero sibling tail-stall), more than doubling physics throughput to **`2.56M` env steps/s** forward / **`1.88M` env steps/s** full VJP (`W=16,384`, `4 × 5 ms`, `bones_seed_dyn`) on Apple M5 Max.
- **Three single-encoder mega-fused primitives**: Rather than returning to MLX between every physics/task kernel (which forces `end_encoding()` + `MTLEvent` barriers and allocates transient MLX buffers), the `motrixgrad-g1-metal` native extension encodes entire multi-pass pipelines inside a **single `MTLComputeCommandEncoder`** separated only by lightweight `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` and engine-owned `MTLResourceStorageModePrivate` scratch buffers:
  1. **`MegaRolloutStepFwdPrim` (`G1MegaRolloutStepFwd`)**: 7 fused passes (`bones_step_prep_v5` -> `g1_forward` -> `kin_bm_obs_rew_fwd` -> `step_check_mux_state_v5` -> parallel `step_mux_dr_risk_v5` + `pack_post_obs_mux_v5` -> in-place `pi_body_fwd` with zero blit).
  2. **`MegaBwdPhysCtrlPrim` (`G1MegaBwdPhysCtrl`)**: 3 fused stages (`kin_bm_obs_rew_vjp` -> `g1_adjoint` -> 3-pass `bwd_ctrl_rms_v5` RMS gradient clipping, initialized via `MTLFence` blit).
  3. **`MegaBwdPropPiPrim` (`G1MegaBwdPropPi`)**: 2 fused passes (`bwd_prop_cotangents_v5` -> in-place accumulating `pi_body_bwd` with zero blit).

---

## 3. Zero-Copy `nanobind` + `mx::Primitive` Bridge

The precompiled `motrixgrad-g1-metal` native extension shares MLX's active `MTLDevice` and `MTLCommandBuffer` directly—eliminating all host copies and CPU/GPU stalls:

- **Zero-copy 6.26 GiB BONES-SEED mmap**: `G1MetalEngine::bind_bones_ref_mmap` wraps the page-aligned `np.memmap` pointer of `data/bones_mmap_v1/ref.bin` via `[device newBufferWithBytesNoCopy:ptr length:aligned_len options:MTLResourceStorageModeShared deallocator:nil]`. All BONES FK, `pi_body`, step-prep, observation-packing, and mid-clip history kernels index directly into Unified Memory with zero RAM duplication.
- **Resident Private Tape Ring**: `alloc_tape_ring` allocates a single `MTLResourceStorageModePrivate` buffer (`H × substeps × W × 576 B`) owned by `G1MetalEngine`; forward/adjoint primitives address slots by byte offset (`tape_ring_slot_offset(slot)`) with zero per-step MLX tensor allocation.
- **Functional MLX integration**: Custom `mx::Primitive` subclasses allocate output arrays via `mx::allocator::malloc`, synchronize cleanly with MLX's command stream via `MTLEvent` only at primitive boundaries, and register outputs via `ce.register_output_array(o)` while keeping read-modify-write states 100% functional.

---

## 4. Custom Zero-Atomic Metal NN Kernels & Split Actor Backward

Left–right Z2 reflection symmetry decomposes every hidden linear layer orthogonally into uncoupled even (`W_+`) and odd (`W_-`) half-width blocks—halving FLOPs and parameters with zero approximation. To prevent MLX autograd scatter-atomics and intermediate memory traffic, `mimicduo_metal/nn/` implements custom zero-atomic `mx.fast.metal_kernel` ops with exact analytical VJPs:

| Kernel Family | Module | Role |
| :--- | :--- | :--- |
| `mimicduo_sym_{to,from}_eigen_{both,plus}` | `nn/sym.py` | Orthonormal Hadamard eigenbasis projection (`U_+ x, U_- x`) and exact zero-atomic involution inverse. |
| `mimicduo_rms_to_eigen_{fwd,bwd}` | `nn/layers.py` | Single-pass threadgroup-SRAM RMSNorm + Z2 eigenprojection (Parseval-exact Z2-invariant reduction) + 8-aligned BF16 output packing. |
| `mimicduo_sym_ln_{fwd_nores,fwd_res,bwd}` | `nn/layers.py` | Fused `SymUnitLayerNorm` (+ optional residual add + SiLU) in the `(h_+, h_-)` eigenbasis. |
| `mimicduo_sym_post_rms_{fwd,bwd}_{both,even}` | `nn/layers.py` | Fused post-trunk `SymPostRMSNorm` (critic reads even subspace only). |
| `mimicduo_{cat4,wcat4}_*` | `nn/layers.py` | Fused multi-step concatenation / gamma-weighted concatenation for chunked `dW` GEMMs. |
| `mimicduo_soft_td_lambda`, `mimicduo_rew_norm_scan` | `nn/losses.py` | Single-launch backward temporal scan over `[H, W]` for Soft-TD(`0.95`) targets and reward-return variance tracking. |

### Saved-Activation Split `dX` + Chunked Batched `dW` Actor Backward

In standard reverse-mode BPTT through `H = 12` or `H = 24` steps, calling `mx.vjp` per step recomputes forward activations and issues `H` separate small weight-gradient GEMMs per layer. With `--saved-actor-cache` (default on):

1. **Forward (`forward_with_cache`)**: Saves only compact pre-norm `(zp, zm)` eigenblock activations (skipping post-norm copies to save `14.7 MB/step`).
2. **Per-step backward `dX` (`backward_dx_from_cache`)**: Computes exact input cotangents `d_obs_normed` and per-layer upstream gradients `dZ_k` with zero `dW` GEMMs, feeding immediately into the next reverse physics adjoint step.
3. **12-step chunked batched `dW` (`backward_dw_batched`, `dw_chunk_size = 12`)**: Stacks `(X_k, w_k * dZ_k)` across 12 rollout steps (`[12 × 2048, D]`) into a single high-utilization BF16 GEMM per eigenblock, then flushes the intermediate chunk asynchronously so MLX recycles dead caches while keeping peak memory below `2.8 GiB` at `H = 24`.

---

## 5. GPU-Resident Curriculum, Exam, EMA Stream, and Reset Prep

- **1-launch `k_fill_mid_hist_bones_f16`**: Replaces Python/CPU loops during `reset_prep` by populating all 10 historical proprioception frames from `ref.bin` directly on Metal GPU (`0.20 ms` per iteration), cutting `reset_prep` from `19.1 ms` down to `4.2 ms`.
- **GPU-resident `BonesFastExam` & `RealPhysicsEMAStream`**: Keep active state buffers (`q, v, ws, pa, frame, hist, aobs_bf16`) resident on MLX GPU with `mx.compile`-compiled deterministic actor inference and 1-launch `k_exam_step_bf16` bookkeeping; `RealPhysicsEMAStream` (`W=2048, 2 steps`) runs in `4.2 ms/iter` (down from `19.0 ms`), and a 25% `BonesFastExam` shard (`32,380` clips, `W=16,384`) completes in `2.66–2.73 s`.
- **Single-barrier `step_iter`**: Eliminated 6 intermediate `mx.eval()` sync bubbles (from 7 barriers down to 1 per iteration), allowing MLX and Metal to overlap neural-network GEMMs, physics kernels, and curriculum updates asynchronously.

---

## 6. Apple Silicon Optimization & Verification Summary (Apple M5 Max)

All performance optimizations were guided by hardware-floor attribution (`511 GB/s` unified memory copy bandwidth, `34.2 TFLOPS` BF16 / `28.2 TFLOPS` FP32 GEMM peak, `142.6 us` sync round-trip) and gated by matched-seed `A1 -> B -> A2` timing and calibrated numerical parity checks:

| Milestone | `H=12 (vU=2)` Med | `H=12` Throughput | `H=12` Peak Mem | `H=24 (vU=3)` Med | `H=24` Throughput | `H=24` Peak Mem | Key Changes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | `250.58 ms/it` | `98,076` steps/s | `3,335 MB` | `451.43 ms/it` | `108,881` steps/s | `5,382 MB` | Unfused Metal primitives, WPB=4, 7 `mx.eval` barriers, per-step `mx.vjp`. |
| **Stage 1** | `108.13 ms/it` (`2.32×`) | `227,275` steps/s | `2,101 MB` | `187.37 ms/it` (`2.41×`) | `262,331` steps/s | `3,053 MB` | WPB=1 TG-SRAM specialization, 3 single-encoder mega-fused primitives, zero-atomic Metal Z2/norm/TD-lambda kernels, 1 `mx.eval` barrier, GPU-resident Exam/EMA/Oracle. |
| **Stage 2** | **`89.63 ms/it`** (**`2.80×`**) | **`274,191`** steps/s | **`2,037 MB`** | **`156.94 ms/it`** (**`2.88×`**) | **`313,181`** steps/s | **`2,777 MB`** | Saved-activation actor forward + split `dX` / 12-step chunked batched `dW` backward + 1-launch `k_fill_mid_hist_bones_f16` + vectorized GPU curriculum observe (`-48.4%` peak mem at `H=24`). |

### Authoritative `A1 -> B -> A2` Gate for Saved-Activation Backward

Comparing `MIMICDUO_SAVED_ACTOR_CACHE=0` (`A1`/`A2`) vs. `MIMICDUO_SAVED_ACTOR_CACHE=1` (`B`) on matched seed `42` with perturbed-input anti-cache replay and RMS-scaled numerical parity:

| Regime | `A1` / `B` / `A2` Med (ms) | Speedup | Thermal Drift | Peak Mem Delta | Max Rel L2 | Min Matched Ratio | Anti-Cache | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H=12 (vU=2)`** | `95.11` / `88.41` / `95.95` | `1.081×` | `0.88%` (`<= 5%`) | `+0.83%` (`<= 5%`) | `0.00759` | `0.999999` | PASS | **`accept`** |
| **`H=24 (vU=3)`** | `179.86` / `164.00` / `174.24` | `1.080×` | `3.18%` (`<= 5%`) | `-1.31%` (`<= 5%`) | `0.00376` | `0.999975` | PASS | **`accept`** |
