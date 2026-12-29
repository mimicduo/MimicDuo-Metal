#!/usr/bin/env python3
"""Paper-aligned MotrixGrad-Metal standalone physics engine microbenchmark.

Matches the exact `bones_seed_dyn` corpus, batch sizes (`512..16384`), 4x5ms & 2x10ms
control-step regimes, isolated subprocess protocol (3 independent runs x 10 warmup + 40
timed steps, median-of-medians), and memory metrics of Table 1 / Fig. 3 in the MimicDuo paper.

Usage:
    uv run scripts/bench_engine.py \
        --mmap-dir data/bones_mmap_v1 \
        --worlds 512,1024,2048,4096,8192,16384 \
        --configs 4x5ms,2x10ms \
        --runs 3 \
        --out runs/bench/engine_bench_m5max.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat / np.maximum(norm, 1e-12)


def _wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.array(q_wxyz, copy=True)
    q[..., 3:7] = q_wxyz[..., [4, 5, 6, 3]]
    return q


def _world_to_body_angvel_wxyz(quat_wxyz: np.ndarray, omega_world: np.ndarray) -> np.ndarray:
    q = _normalize_quat_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    wx, wy, wz = omega_world[..., 0], omega_world[..., 1], omega_world[..., 2]
    bx = r00 * wx + r10 * wy + r20 * wz
    by = r01 * wx + r11 * wy + r21 * wz
    bz = r02 * wx + r12 * wy + r22 * wz
    return np.stack([bx, by, bz], axis=-1)


def make_bones_seed_dyn(W: int, mmap_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of paper `bench_engine_paper.py::_make_bones_seed_dyn_wxyz` (seed=0)."""
    from mimicduo_metal.data.bones_motion import BonesMotionLibMLX

    lib = BonesMotionLibMLX(mmap_dir, build_frame_tables=False)
    ref = lib.ref_mm  # [N, 71] float16 memmap
    n_total = int(ref.shape[0])

    rng = np.random.default_rng(0)
    n_scan = min(n_total - 1, max(400_000, W * 12))
    scan_idx = np.linspace(0, n_total - 2, n_scan, dtype=np.int64)
    cand = np.asarray(ref[scan_idx], dtype=np.float32)

    finite = np.isfinite(cand).all(axis=1)
    qnorm = np.linalg.norm(cand[:, 3:7], axis=1)
    z = cand[:, 2]
    valid = finite & (qnorm > 0.9) & (z >= 0.25) & (z <= 1.60)
    valid_pos = np.nonzero(valid)[0]
    cand_v = cand[valid_pos]
    idx_v = scan_idx[valid_pos]

    v_lin = np.linalg.norm(cand_v[:, 36:39], axis=1)
    v_ang = np.linalg.norm(cand_v[:, 39:42], axis=1)
    v_jnt = np.linalg.norm(cand_v[:, 42:71], axis=1)
    z_v = cand_v[:, 2]

    b_lin = np.nonzero(v_lin >= np.percentile(v_lin, 75))[0]
    b_ang = np.nonzero(v_ang >= np.percentile(v_ang, 75))[0]
    b_ext_z = np.nonzero((z_v < 0.68) | (z_v > 0.80))[0]
    b_jnt = np.nonzero(v_jnt >= np.percentile(v_jnt, 75))[0]

    n1 = int(round(0.35 * W))
    n2 = int(round(0.25 * W))
    n3 = int(round(0.20 * W))
    n4 = W - (n1 + n2 + n3)

    picked_parts = []
    for bucket, cnt in ((b_lin, n1), (b_ang, n2), (b_ext_z, n3), (b_jnt, n4)):
        if bucket.size == 0:
            bucket = np.arange(cand_v.shape[0])
        replace = bucket.size < cnt
        picked_parts.append(rng.choice(bucket, size=cnt, replace=replace))

    picked_local = np.concatenate(picked_parts, axis=0)
    rng.shuffle(picked_local)
    sel = cand_v[picked_local].astype(np.float64)
    sel_global_idx = idx_v[picked_local]

    q_wxyz = sel[:, 0:36].copy()
    q_wxyz[:, 3:7] = _normalize_quat_wxyz(q_wxyz[:, 3:7])

    v_body = sel[:, 36:71].copy()
    v_body[:, 3:6] = _world_to_body_angvel_wxyz(q_wxyz[:, 3:7], sel[:, 39:42])

    next_rows = np.asarray(ref[sel_global_idx + 1], dtype=np.float64)
    pos_jump = np.linalg.norm(next_rows[:, 0:3] - sel[:, 0:3], axis=1)
    jnt_jump = np.max(np.abs(next_rows[:, 7:36] - sel[:, 7:36]), axis=1)
    same_clip = np.isfinite(next_rows).all(axis=1) & (pos_jump < 0.25) & (jnt_jump < 0.5)
    u = np.where(same_clip[:, None], next_rows[:, 7:36], q_wxyz[:, 7:36])

    q_xyzw = _wxyz_to_xyzw(q_wxyz).astype(np.float32)
    return q_xyzw, v_body.astype(np.float32), u.astype(np.float32)


def _peak_rss_gib() -> float:
    # macOS ru_maxrss is in bytes
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 ** 3)


def _run_worker(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mimicduo_metal.engine.sim import G1MetalSim

    corpus = np.load(args.corpus_npz)
    W = int(args.worker_worlds)
    q_np = np.ascontiguousarray(corpus["q"][:W], dtype=np.float32)
    v_np = np.ascontiguousarray(corpus["v"][:W], dtype=np.float32)
    u_np = np.ascontiguousarray(corpus["u"][:W], dtype=np.float32)

    if args.worker_config == "4x5ms":
        substeps, dt_step = 4, 0.005
    elif args.worker_config == "2x10ms":
        substeps, dt_step = 2, 0.010
    else:
        raise ValueError(f"Unsupported config: {args.worker_config}")

    warmup = int(args.warmup)
    iters = int(args.iters)

    def time_mlx(fn) -> tuple[float, float]:
        for _ in range(warmup):
            outs = fn()
            mx.eval(outs)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            outs = fn()
            mx.eval(outs)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(ts)), float(np.min(ts))

    mx.reset_peak_memory()
    q0 = mx.array(q_np, dtype=mx.float32)
    v0 = mx.array(v_np, dtype=mx.float32)
    u0 = mx.array(u_np, dtype=mx.float32)
    mx.eval(q0, v0, u0)

    sim = G1MetalSim(
        num_worlds=W,
        substeps=substeps,
        dt=dt_step,
        max_iterations=12,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        fwd_wpb=1,
        adj_wpb=1,
    )

    # Phase 1: Forward-only (record_tape=False)
    stats0 = mx.zeros((4,), dtype=mx.uint32)
    res0 = sim.step_forward_full(q0, v0, u0, record_tape=False, stats_in=stats0, return_stats=True, return_iter=True)
    mx.eval(res0.q_out, res0.v_out, res0.stats_out, res0.iter_out)
    stats_np = np.asarray(res0.stats_out)
    mean_iters = float(np.mean(np.asarray(res0.iter_out, dtype=np.float32)))

    mx.reset_peak_memory()
    fwd_ms, fwd_min_ms = time_mlx(lambda: sim.step_forward(q0, v0, u0, record_tape=False))
    fwd_mlx_peak_gib = float(mx.get_peak_memory()) / (1024.0 ** 3)
    fwd_rss_gib = _peak_rss_gib()

    # Phase 2: Differentiable (record_tape=True -> explicit 576B tape + adjoint + full VJP)
    rng = np.random.default_rng(1)
    gqo = mx.array(rng.standard_normal(q_np.shape).astype(np.float32), dtype=mx.float32)
    gvo = mx.array(rng.standard_normal(v_np.shape).astype(np.float32), dtype=mx.float32)
    mx.eval(gqo, gvo)

    # Seed explicit tape for isolated backward timing
    qo_t, vo_t, tape_t = sim.step_forward(q0, v0, u0, record_tape=True)
    mx.eval(qo_t, vo_t, tape_t)

    mx.reset_peak_memory()
    fwd_tape_ms, _ = time_mlx(lambda: sim.step_forward(q0, v0, u0, record_tape=True))
    bwd_ms, bwd_min_ms = time_mlx(lambda: sim.step_adjoint(tape_t, u0, gqo, gvo))

    def _run_vjp():
        qo, vo, tape = sim.step_forward(q0, v0, u0, record_tape=True)
        gqi, gvi, gu = sim.step_adjoint(tape, u0, gqo, gvo)
        return (qo, vo, gqi, gvi, gu)

    vjp_ms, vjp_min_ms = time_mlx(_run_vjp)
    vjp_mlx_peak_gib = float(mx.get_peak_memory()) / (1024.0 ** 3)
    vjp_rss_gib = _peak_rss_gib()

    # Also measure private tape ring VJP (production training path)
    sim.alloc_tape_ring(max_slots=1, substeps=substeps, num_worlds=W)
    ring_bytes = substeps * W * 576
    mx.reset_peak_memory()

    def _run_vjp_ring():
        qo, vo = sim.step_fwd_ring(q0, v0, u0, slot=0, record_tape=True)
        gqi, gvi, gu = sim.step_bwd_ring(0, u0, gqo, gvo, dep=qo)
        return (qo, vo, gqi, gvi, gu)

    vjp_ring_ms, _ = time_mlx(_run_vjp_ring)
    vjp_ring_mlx_peak_gib = (float(mx.get_peak_memory()) + float(ring_bytes)) / (1024.0 ** 3)

    out = {
        "W": W,
        "config": args.worker_config,
        "substeps": substeps,
        "dt": dt_step,
        "fwd_ms": fwd_ms,
        "fwd_min_ms": fwd_min_ms,
        "fwd_tape_ms": fwd_tape_ms,
        "bwd_ms": bwd_ms,
        "bwd_min_ms": bwd_min_ms,
        "vjp_ms": vjp_ms,
        "vjp_min_ms": vjp_min_ms,
        "vjp_ring_ms": vjp_ring_ms,
        "fwd_Msteps_s": float(W) / (1000.0 * fwd_ms),
        "vjp_Msteps_s": float(W) / (1000.0 * vjp_ms),
        "vjp_ring_Msteps_s": float(W) / (1000.0 * vjp_ring_ms),
        "fwd_mlx_peak_gib": fwd_mlx_peak_gib,
        "vjp_mlx_peak_gib": vjp_mlx_peak_gib,
        "vjp_ring_mlx_peak_gib": vjp_ring_mlx_peak_gib,
        "fwd_rss_gib": fwd_rss_gib,
        "vjp_rss_gib": vjp_rss_gib,
        "mean_newton_iters": mean_iters,
        "nonconv": int(stats_np[0]),
        "failed": int(stats_np[1]),
        "con_overflow": int(stats_np[2]),
    }
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mmap-dir", type=Path, default=ROOT / "data" / "bones_mmap_v1")
    ap.add_argument("--worlds", type=str, default="512,1024,2048,4096,8192,16384")
    ap.add_argument("--configs", type=str, default="4x5ms,2x10ms")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "bench" / "engine_bench_m5max.json")
    # Internal isolated worker flags
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--corpus-npz", type=Path, default=None)
    ap.add_argument("--worker-worlds", type=int, default=0)
    ap.add_argument("--worker-config", type=str, default="4x5ms")
    args = ap.parse_args()

    if args.worker:
        _run_worker(args)
        return

    worlds = [int(x) for x in args.worlds.split(",") if x.strip()]
    configs = [x.strip() for x in args.configs.split(",") if x.strip()]
    max_w = max(worlds)

    print(f"[bench_engine] Building exact paper `bones_seed_dyn` corpus (W_max={max_w}) from {args.mmap_dir} ...")
    q_all, v_all, u_all = make_bones_seed_dyn(max_w, args.mmap_dir)

    results: dict[str, list[dict[str, Any]]] = {cfg: [] for cfg in configs}
    with tempfile.TemporaryDirectory(prefix="mimicduo_eng_bench_") as tmpdir:
        corpus_npz = Path(tmpdir) / "bones_seed_dyn.npz"
        np.savez(corpus_npz, q=q_all, v=v_all, u=u_all)

        for cfg in configs:
            print(f"\n=== MotrixGrad-Metal ({cfg}, bones_seed_dyn, {args.runs} isolated runs x {args.warmup}w+{args.iters}t) ===")
            print(f"{'W':>6} | {'Fwd ms':>8} | {'Bwd ms':>8} | {'VJP ms':>8} | {'Fwd M/s':>8} | {'VJP M/s':>8} | {'Fwd GiB':>8} | {'VJP GiB':>8} | {'RSS GiB':>8} | {'Iters':>5}")
            print("-" * 104)
            for W in worlds:
                run_recs = []
                for r in range(args.runs):
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--corpus-npz", str(corpus_npz),
                        "--worker-worlds", str(W),
                        "--worker-config", cfg,
                        "--warmup", str(args.warmup),
                        "--iters", str(args.iters),
                    ]
                    cp = subprocess.run(cmd, check=True, capture_output=True, text=True)
                    line = [l for l in cp.stdout.splitlines() if l.strip().startswith("{")][-1]
                    run_recs.append(json.loads(line))

                def med(k: str) -> float:
                    return float(np.median([x[k] for x in run_recs]))

                fwd_ms = med("fwd_ms")
                bwd_ms = med("bwd_ms")
                vjp_ms = med("vjp_ms")
                vjp_ring_ms = med("vjp_ring_ms")
                row = {
                    "W": W,
                    "config": cfg,
                    "runs": args.runs,
                    "fwd_ms": fwd_ms,
                    "bwd_ms": bwd_ms,
                    "vjp_ms": vjp_ms,
                    "vjp_ring_ms": vjp_ring_ms,
                    "fwd_Msteps_s": float(W) / (1000.0 * fwd_ms),
                    "vjp_Msteps_s": float(W) / (1000.0 * vjp_ms),
                    "vjp_ring_Msteps_s": float(W) / (1000.0 * vjp_ring_ms),
                    "fwd_mlx_peak_gib": med("fwd_mlx_peak_gib"),
                    "vjp_mlx_peak_gib": med("vjp_mlx_peak_gib"),
                    "vjp_ring_mlx_peak_gib": med("vjp_ring_mlx_peak_gib"),
                    "fwd_rss_gib": med("fwd_rss_gib"),
                    "vjp_rss_gib": med("vjp_rss_gib"),
                    "mean_newton_iters": med("mean_newton_iters"),
                    "nonconv": max(x["nonconv"] for x in run_recs),
                    "failed": max(x["failed"] for x in run_recs),
                    "con_overflow": max(x["con_overflow"] for x in run_recs),
                }
                results[cfg].append(row)
                print(
                    f"{W:6d} | {fwd_ms:8.3f} | {bwd_ms:8.3f} | {vjp_ms:8.3f} | "
                    f"{row['fwd_Msteps_s']:8.2f} | {row['vjp_Msteps_s']:8.2f} | "
                    f"{row['fwd_mlx_peak_gib']:8.3f} | {row['vjp_mlx_peak_gib']:8.3f} | "
                    f"{row['vjp_rss_gib']:8.3f} | {row['mean_newton_iters']:5.2f}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": "bones_seed_dyn",
        "protocol": f"{args.runs} isolated processes x ({args.warmup} warmup + {args.iters} timed), median of medians",
        "control_dt_s": 0.020,
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
