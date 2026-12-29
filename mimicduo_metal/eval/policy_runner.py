"""MimicDuo-Only Deterministic EMA Policy Runner & Pure-NumPy/MLX Local-Pelvis 14-Body FK (`pi_body`).

Strictly implements ONLY the frozen MimicDuo deployable policy (ZERO other baselines):
  - ``G1LocalPiBodyNumPy``: bit-for-bit FP32 match to ``MotrixGrad pi_body FK`` (224-D local-pelvis
    14-body FK strictly from deployable proprioception vs next reference frame ``f + 1``).
  - ``save_mlx_checkpoint`` / ``load_mlx_checkpoint``: portable, pickle-free ``.npz`` + ``meta.json``
    checkpoint I/O for ``FlashSACActor`` (EMA + online), ``FastRunningNorm``, and optional critic.
  - ``MimicDuoEvalPolicy``: exact 1,704-D deployable observation assembly
    (``10 * 93 = 930`` proprio history + ``6`` col-major pelvis ori error + ``224`` ``pi_body`` +
    ``8 * 68 = 544`` future reference frames at offsets ``(0, 1, 2, 3, 8, 16, 28, 44)``),
    deterministic mean action ``a_nm = 2.0 * a_raw``, and residual PD setpoint
    ``u = clip(q_ref_next + action_scale * a_nm, ctrl_lo, ctrl_hi)``.
"""

from __future__ import annotations

import ctypes
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mimicduo_metal.data.constants import (
    BM_LINK_IDX,
    BM_NUM_BODIES,
    BM_PI_BODY_DIM,
    DEFAULT_BAKED_MODEL,
    G1_NB,
    G1_NU,
    GOAL_FRAME_DIM,
    G1RobotConst,
    PROPRIO_DIM,
    SCALE_AVEL,
    SCALE_JVEL,
    _G1CudaModelStruct,
)
from mimicduo_metal.eval.metrics import (
    mat_to_6d_colmajor_np,
    quat_wxyz_to_mat_np,
    yaw_mat_np,
)
from mimicduo_metal.nn.losses import FastRunningNorm
from mimicduo_metal.nn.networks import FlashSACActor, FlashSACDoubleCritic
from mimicduo_metal.nn.sym import build_aobs_map

# Frozen MimicDuo paper recipe defaults
MIMICDUO_OBS_HIST: int = 10
MIMICDUO_GOAL_OFFSETS: tuple[int, ...] = (0, 1, 2, 3, 8, 16, 28, 44)
MIMICDUO_GOAL_STEPS: int = len(MIMICDUO_GOAL_OFFSETS)  # 8
MIMICDUO_GOAL_SKIP_FRAMES: int = 3
MIMICDUO_GOAL_SKIP_DIM: int = MIMICDUO_GOAL_SKIP_FRAMES * GOAL_FRAME_DIM  # 204
MIMICDUO_ACTION_RANGE: float = 2.0
MIMICDUO_INPUT_DIM: int = (
    MIMICDUO_OBS_HIST * PROPRIO_DIM + 6 + BM_PI_BODY_DIM + MIMICDUO_GOAL_STEPS * GOAL_FRAME_DIM
)  # 1704

BM_BODY_INDICES: tuple[int, ...] = tuple(lid - 2 for lid in BM_LINK_IDX)  # 0..29 G1 body indices


# ============================================================================
# 1. Exact Float32 Local-Pelvis 14-Body FK (`pi_body`, matches `g1_pi_body.cu`)
# ============================================================================


def _load_g1_kin_tree_np(baked_path: str | Path = DEFAULT_BAKED_MODEL) -> dict[str, np.ndarray]:
    raw = Path(baked_path).resolve().read_bytes()
    cm = _G1CudaModelStruct.from_buffer_copy(raw)
    parent = np.array([int(cm.parent[i]) for i in range(G1_NB)], dtype=np.int32)
    axis_id = np.array([int(cm.axis_id[i]) for i in range(G1_NB)], dtype=np.int32)
    p2j_pos = np.array(
        [[float(cm.p2j_pos[i].x), float(cm.p2j_pos[i].y), float(cm.p2j_pos[i].z)] for i in range(G1_NB)],
        dtype=np.float32,
    )
    p2j_quat = np.array(
        [
            [
                float(cm.p2j_quat[i].x),
                float(cm.p2j_quat[i].y),
                float(cm.p2j_quat[i].z),
                float(cm.p2j_quat[i].w),
            ]
            for i in range(G1_NB)
        ],
        dtype=np.float32,
    )
    return {
        "parent": parent,
        "axis_id": axis_id,
        "p2j_pos": p2j_pos,
        "p2j_quat": p2j_quat,
    }


def _q4_mul_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """xyzw quaternion multiply in strict FP32 (matching ``g1_pi_body.cu::q4_mul``)."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _q4_mul_cardinal_f32(q0: np.ndarray, axis_id: int, s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Multiply xyzw quaternion ``q0`` on right by cardinal axis rotation ``(s, c)`` in FP32."""
    qx, qy, qz, qw = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    if axis_id == 0:
        sx, sy, sz, sw = qw, qz, -qy, -qx
    elif axis_id == 1:
        sx, sy, sz, sw = -qz, qw, qx, -qy
    else:
        sx, sy, sz, sw = qy, -qx, qw, -qz
    return np.stack((qx * c + sx * s, qy * c + sy * s, qz * c + sz * s, qw * c + sw * s), axis=-1).astype(
        np.float32, copy=False
    )


def _q4_rot_f32(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector ``v`` by xyzw unit quaternion ``q`` in FP32."""
    u = q[..., :3]
    w = q[..., 3:4]
    t = np.float32(2.0) * np.cross(u, v, axis=-1)
    return (v + w * t + np.cross(u, t, axis=-1)).astype(np.float32, copy=False)


def _q4_col_f32(q: np.ndarray, axis_id: int) -> np.ndarray:
    """Extract column ``axis_id`` of rotation matrix ``R(q)`` for xyzw quaternion ``q`` in FP32."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    one = np.float32(1.0)
    two = np.float32(2.0)
    if axis_id == 0:
        return np.stack((one - two * (y * y + z * z), two * (x * y + w * z), two * (x * z - w * y)), axis=-1)
    if axis_id == 1:
        return np.stack((two * (x * y - w * z), one - two * (x * x + z * z), two * (y * z + w * x)), axis=-1)
    return np.stack((two * (x * z + w * y), two * (y * z - w * x), one - two * (x * x + y * y)), axis=-1)


class G1LocalPiBodyNumPy:
    """Pure-NumPy FP32 local-pelvis 14-body FK matching ``g1_pi_body.cu`` bit-for-bit.

    Layout (224 floats):
      ``[  0.. 42): e_pos[14, 3]     = clip((x_rob - x_ref) * 10.0, -5, 5)``
      ``[ 42.. 84): e_vel[14, 3]     = clip(v_rob - v_ref, -5, 5)``
      ``[ 84.. 98): h_rob[14]        = max(h_r - min(h_r), 0) / 0.3``
      ``[ 98..112): close_rob[14]    = exp(-max(h_r - min(h_r), 0) / 0.03)``
      ``[112..154): x_ref[14, 3]     / 0.3``
      ``[154..196): v_ref[14, 3]``
      ``[196..210): h_ref[14]        = max(h_f - min(h_f), 0) / 0.3``
      ``[210..224): close_ref[14]    = exp(-max(h_f - min(h_f), 0) / 0.03)``
    """

    def __init__(self, baked_path: str | Path = DEFAULT_BAKED_MODEL):
        tree = _load_g1_kin_tree_np(baked_path)
        self.parent = [int(x) for x in tree["parent"]]
        self.axis_id = [int(x) for x in tree["axis_id"]]
        self.p2j_pos = tree["p2j_pos"]
        self.p2j_quat = tree["p2j_quat"]
        self.is_ident_quat = [abs(float(self.p2j_quat[b, 3]) - 1.0) < 1e-7 for b in range(G1_NB)]
        self.bm_idx = list(BM_BODY_INDICES)

    def local_fk_14(
        self,
        q_j: np.ndarray,
        qd_j: np.ndarray,
        w_loc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute local-pelvis ``(x_14 [..., 14, 3], v_14 [..., 14, 3])`` in FP32."""
        qj = np.asarray(q_j, dtype=np.float32)
        qdj = np.asarray(qd_j, dtype=np.float32)
        w0 = np.asarray(w_loc, dtype=np.float32)
        single = qj.ndim == 1
        if single:
            qj = qj[None, :]
            qdj = qdj[None, :]
            w0 = w0[None, :]
        B = int(qj.shape[0])

        half = np.float32(0.5) * qj
        s_all = np.sin(half).astype(np.float32)
        c_all = np.cos(half).astype(np.float32)

        q_root = np.zeros((B, 4), dtype=np.float32)
        q_root[:, 3] = np.float32(1.0)
        Q: list[np.ndarray] = [q_root]
        X: list[np.ndarray] = [np.zeros((B, 3), dtype=np.float32)]
        V: list[np.ndarray] = [np.zeros((B, 3), dtype=np.float32)]
        W: list[np.ndarray] = [w0]

        for b in range(1, G1_NB):
            p = self.parent[b]
            Qp, Xp, Vp, Wp = Q[p], X[p], V[p], W[p]
            p2jp = np.broadcast_to(self.p2j_pos[b], (B, 3))
            if self.is_ident_quat[b]:
                Qj = Qp
            else:
                Qj = _q4_mul_f32(Qp, np.broadcast_to(self.p2j_quat[b], (B, 4)))
            ax = self.axis_id[b]
            Qb = _q4_mul_cardinal_f32(Qj, ax, s_all[:, b - 1], c_all[:, b - 1])
            r = _q4_rot_f32(Qp, p2jp)
            Xb = (Xp + r).astype(np.float32)
            zw = _q4_col_f32(Qb, ax)
            Wb = (Wp + zw * qdj[:, b - 1 : b]).astype(np.float32)
            Vb = (Vp + np.cross(Wp, r, axis=-1)).astype(np.float32)
            Q.append(Qb)
            X.append(Xb)
            V.append(Vb)
            W.append(Wb)

        x14 = np.stack([X[b] for b in self.bm_idx], axis=1)
        v14 = np.stack([V[b] for b in self.bm_idx], axis=1)
        if single:
            return x14[0], v14[0]
        return x14, v14

    def compute(
        self,
        q_rob: np.ndarray,
        qd_rob: np.ndarray,
        w_rob: np.ndarray,
        up_rob: np.ndarray,
        q_ref: np.ndarray,
        qd_ref: np.ndarray,
        w_ref: np.ndarray,
        up_ref: np.ndarray,
    ) -> np.ndarray:
        """Compute exact 224-D deployable ``pi_body`` features (``[224]`` or ``[B, 224]`` FP32)."""
        qr = np.asarray(q_rob, dtype=np.float32)
        single = qr.ndim == 1
        if single:
            qr = qr[None, :]
            qdr = np.asarray(qd_rob, dtype=np.float32)[None, :]
            wr = np.asarray(w_rob, dtype=np.float32)[None, :]
            upr = np.asarray(up_rob, dtype=np.float32)[None, :]
            qf = np.asarray(q_ref, dtype=np.float32)[None, :]
            qdf = np.asarray(qd_ref, dtype=np.float32)[None, :]
            wf = np.asarray(w_ref, dtype=np.float32)[None, :]
            upf = np.asarray(up_ref, dtype=np.float32)[None, :]
        else:
            qdr = np.asarray(qd_rob, dtype=np.float32)
            wr = np.asarray(w_rob, dtype=np.float32)
            upr = np.asarray(up_rob, dtype=np.float32)
            qf = np.asarray(q_ref, dtype=np.float32)
            qdf = np.asarray(qd_ref, dtype=np.float32)
            wf = np.asarray(w_ref, dtype=np.float32)
            upf = np.asarray(up_ref, dtype=np.float32)

        xr, vr = self.local_fk_14(qr, qdr, wr)
        xf, vf = self.local_fk_14(qf, qdf, wf)

        inv03 = np.float32(1.0 / 0.3)
        inv003 = np.float32(1.0 / 0.03)

        hr_raw = np.sum(xr * upr[:, None, :], axis=-1, dtype=np.float32)
        hr = np.maximum(hr_raw - np.min(hr_raw, axis=-1, keepdims=True), np.float32(0.0))
        hf_raw = np.sum(xf * upf[:, None, :], axis=-1, dtype=np.float32)
        hf = np.maximum(hf_raw - np.min(hf_raw, axis=-1, keepdims=True), np.float32(0.0))

        B = int(qr.shape[0])
        e_pos = np.clip((xr - xf) * np.float32(10.0), np.float32(-5.0), np.float32(5.0)).reshape(B, 42)
        e_vel = np.clip(vr - vf, np.float32(-5.0), np.float32(5.0)).reshape(B, 42)
        h_rob_s = (hr * inv03).astype(np.float32)
        close_rob = np.exp(-hr * inv003).astype(np.float32)
        x_ref_s = (xf * inv03).reshape(B, 42).astype(np.float32)
        v_ref_s = vf.reshape(B, 42).astype(np.float32)
        h_ref_s = (hf * inv03).astype(np.float32)
        close_ref = np.exp(-hf * inv003).astype(np.float32)

        out = np.concatenate((e_pos, e_vel, h_rob_s, close_rob, x_ref_s, v_ref_s, h_ref_s, close_ref), axis=-1)
        assert out.shape == (B, BM_PI_BODY_DIM)
        return out[0] if single else out


# ============================================================================
# 2. MLX MimicDuo Checkpoint Save / Load (`.npz` + `meta.json`, zero pickle)
# ============================================================================


def build_actor_arch_meta(actor: FlashSACActor) -> dict[str, Any]:
    """Return exact self-describing ``actor_arch`` metadata matching ``MimicDuo``."""
    return {
        "norm_type": "ln",
        "emb_norm_type": "rms",
        "actor_act": "silu",
        "actor_input_dim": int(actor.input_dim),
        "actor_action_dim": int(actor.action_dim),
        "actor_num_blocks": 0,
        "actor_hidden": int(actor.hidden_dim),
        "actor_hidden_dims": [int(d) for d in actor.hidden_dims],
        "goal_dim": int(actor.goal_dim),
        "goal_enc_dim": int(actor.goal_enc_dim),
        "goal_enc_hidden": [int(h) for h in actor.goal_enc_hidden],
        "goal_skip_dim": int(actor.goal_skip_dim),
        "actor_mean_scale": float(actor.predictor.mean_scale),
        "actor_std_scale": float(actor.predictor.std_scale),
        "log_std_min": float(actor.predictor.log_std_min),
        "log_std_max": float(actor.predictor.log_std_max),
        "action_head_beta": float(actor.action_head_beta),
        "noise_zeta_mu": 2.0,
        "noise_zeta_max": 16,
    }


def resolve_mlx_checkpoint_paths(ckpt_path: str | Path) -> tuple[Path, Path]:
    """Resolve a MimicDuo-Metal checkpoint directory or ``.npz`` file to ``(weights_npz, meta_json)``."""
    p = Path(ckpt_path).resolve()
    if p.is_dir():
        npz_p = p / "weights.npz"
        meta_p = p / "meta.json"
        if not npz_p.is_file():
            npzs = sorted(p.glob("*.npz"))
            if not npzs:
                raise FileNotFoundError(f"No .npz weights file found in checkpoint directory {p}")
            npz_p = npzs[0]
        if not meta_p.is_file():
            alt = npz_p.with_suffix(".meta.json")
            if alt.is_file():
                meta_p = alt
            else:
                raise FileNotFoundError(f"Missing meta.json in checkpoint directory {p}")
        return npz_p, meta_p

    if p.is_file() and p.suffix == ".npz":
        cands = [
            p.with_name(p.stem + ".meta.json"),
            p.with_suffix(".json"),
            p.parent / "meta.json",
        ]
        for c in cands:
            if c.is_file():
                return p, c
        raise FileNotFoundError(f"Missing sidecar meta.json for checkpoint {p} (tried {cands})")

    raise FileNotFoundError(f"Checkpoint path not found or unsupported format: {p}")


def save_mlx_checkpoint(
    out_path: str | Path,
    *,
    eval_actor: FlashSACActor | None = None,
    actor: FlashSACActor | None = None,
    actor_obs_norm: FastRunningNorm | None = None,
    critic: FlashSACDoubleCritic | None = None,
    critic_obs_norm: FastRunningNorm | None = None,
    log_temp: float = 0.0,
    cfg: Mapping[str, Any] | None = None,
    args: Mapping[str, Any] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save a MimicDuo-Metal MLX checkpoint as ``weights.npz`` + ``meta.json`` (dense FP32, pickle-free).

    If ``out_path`` ends with ``.npz``, writes ``out_path`` and sibling ``<stem>.meta.json``;
    otherwise treats ``out_path`` as a directory and writes ``weights.npz`` + ``meta.json``.
    """
    ref_actor = eval_actor if eval_actor is not None else actor
    if ref_actor is None:
        raise ValueError("Provide at least one of `eval_actor` or `actor` to save_mlx_checkpoint.")

    p = Path(out_path).resolve()
    if p.suffix == ".npz":
        npz_path = p
        meta_path = p.with_name(p.stem + ".meta.json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        p.mkdir(parents=True, exist_ok=True)
        npz_path = p / "weights.npz"
        meta_path = p / "meta.json"

    arrays: dict[str, np.ndarray] = {}
    if actor is not None:
        for k, v in actor.export_dense_state_dict().items():
            arrays[f"actor/{k}"] = np.asarray(v, dtype=np.float32)
    if eval_actor is not None:
        for k, v in eval_actor.export_dense_state_dict().items():
            arrays[f"eval_actor/{k}"] = np.asarray(v, dtype=np.float32)
    if critic is not None:
        for k, v in critic.export_dense_state_dict().items():
            arrays[f"critic/{k}"] = np.asarray(v, dtype=np.float32)

    norm_meta: dict[str, Any] = {}
    if actor_obs_norm is not None:
        nsd = actor_obs_norm.state_dict()
        arrays["actor_obs_norm/mean"] = np.asarray(nsd["mean"], dtype=np.float32)
        arrays["actor_obs_norm/var"] = np.asarray(nsd["var"], dtype=np.float32)
        arrays["actor_obs_norm/inv_std"] = np.asarray(nsd["inv_std"], dtype=np.float32)
        norm_meta["actor_obs_norm"] = {
            "dim": int(nsd["dim"]),
            "eps": float(nsd["eps"]),
            "clip": float(nsd["clip"]),
            "count": float(nsd["count"]),
        }
    if critic_obs_norm is not None:
        cnsd = critic_obs_norm.state_dict()
        arrays["critic_obs_norm/mean"] = np.asarray(cnsd["mean"], dtype=np.float32)
        arrays["critic_obs_norm/var"] = np.asarray(cnsd["var"], dtype=np.float32)
        arrays["critic_obs_norm/inv_std"] = np.asarray(cnsd["inv_std"], dtype=np.float32)
        norm_meta["critic_obs_norm"] = {
            "dim": int(cnsd["dim"]),
            "eps": float(cnsd["eps"]),
            "clip": float(cnsd["clip"]),
            "count": float(cnsd["count"]),
        }

    actor_arch = build_actor_arch_meta(ref_actor)
    default_cfg: dict[str, Any] = {
        "algo": "symsapo",
        "norm_type": "ln",
        "actor_act": "silu",
        "critic_act": "silu",
        "critic_arch": "simba",
        "actor_num_blocks": 0,
        "critic_num_blocks": int(critic.num_blocks) if critic is not None else 2,
        "actor_hidden": int(ref_actor.hidden_dim),
        "critic_hidden": int(critic.hidden_dim) if critic is not None else 384,
        "actor_hidden_dims": [int(d) for d in ref_actor.hidden_dims],
        "goal_dim": int(ref_actor.goal_dim),
        "goal_enc_dim": int(ref_actor.goal_enc_dim),
        "goal_enc_hidden": [int(h) for h in ref_actor.goal_enc_hidden],
        "goal_skip_dim": int(ref_actor.goal_skip_dim),
        "actor_mean_scale": float(ref_actor.predictor.mean_scale),
        "log_std_min": float(ref_actor.predictor.log_std_min),
        "log_std_max": float(ref_actor.predictor.log_std_max),
        "action_head_beta": float(ref_actor.action_head_beta),
        "critic_dist": "hl_gauss",
        "goal_offsets": list(MIMICDUO_GOAL_OFFSETS),
        "root_anchor_mode": "pelvis",
        "bare_sim": False,
        "use_pi_body": True,
        "pi_body_dim": BM_PI_BODY_DIM,
        "actor_arch": actor_arch,
    }
    if cfg:
        default_cfg.update(dict(cfg))
    default_cfg["actor_arch"] = actor_arch

    default_args: dict[str, Any] = {
        "actor_obs_mode": "deployable",
        "obs_hist": MIMICDUO_OBS_HIST,
        "goal_steps": len(default_cfg["goal_offsets"]),
        "goal_offsets": ",".join(str(x) for x in default_cfg["goal_offsets"]),
        "ori_mode": "full6d",
        "root_anchor_mode": str(default_cfg.get("root_anchor_mode", "pelvis")),
        "obs_ori_hist": False,
        "goal_rel_pos_full6d": False,
        "action_range": MIMICDUO_ACTION_RANGE,
        "residual_action": True,
        "actor_pi_body": bool(default_cfg.get("use_pi_body", True)),
        "action_prior_rho": 0.0,
        "action_head_beta": float(ref_actor.action_head_beta),
        "actor_mean_scale": float(ref_actor.predictor.mean_scale),
        "log_std_min": float(ref_actor.predictor.log_std_min),
        "log_std_max": float(ref_actor.predictor.log_std_max),
    }
    if args:
        default_args.update(dict(args))

    meta: dict[str, Any] = {
        "format": "mimicduo_metal_ckpt_v1",
        "has_actor": actor is not None,
        "has_eval_actor": eval_actor is not None,
        "has_critic": critic is not None,
        "log_temp": float(log_temp),
        "actor_arch": actor_arch,
        "cfg": default_cfg,
        "args": default_args,
        "norms": norm_meta,
    }
    if extra_meta:
        meta.update(dict(extra_meta))

    tmp_npz = npz_path.with_name(npz_path.name + ".tmp.npz")
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return npz_path, meta_path


def load_mlx_checkpoint(
    ckpt_path: str | Path,
    *,
    policy_mode: str = "ema",
    load_critic: bool = False,
) -> dict[str, Any]:
    """Load a MimicDuo-Metal MLX checkpoint (``FlashSACActor``, ``FastRunningNorm``, metadata)."""
    npz_path, meta_path = resolve_mlx_checkpoint_paths(ckpt_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arch = meta.get("actor_arch", {}) or {}
    cfg = meta.get("cfg", {}) or {}
    cargs = meta.get("args", {}) or {}
    norms_meta = meta.get("norms", {}) or {}

    with np.load(npz_path, allow_pickle=False) as z:
        all_keys = list(z.files)
        eval_sd = {k[len("eval_actor/") :]: np.array(z[k], dtype=np.float32) for k in all_keys if k.startswith("eval_actor/")}
        online_sd = {k[len("actor/") :]: np.array(z[k], dtype=np.float32) for k in all_keys if k.startswith("actor/")}
        critic_sd = (
            {k[len("critic/") :]: np.array(z[k], dtype=np.float32) for k in all_keys if k.startswith("critic/")}
            if load_critic
            else {}
        )
        a_norm_arrs = {
            k[len("actor_obs_norm/") :]: np.array(z[k], dtype=np.float32)
            for k in all_keys
            if k.startswith("actor_obs_norm/")
        }
        c_norm_arrs = (
            {
                k[len("critic_obs_norm/") :]: np.array(z[k], dtype=np.float32)
                for k in all_keys
                if k.startswith("critic_obs_norm/")
            }
            if load_critic
            else {}
        )

    if policy_mode == "online":
        if not online_sd:
            raise ValueError(f"Requested policy_mode='online', but 'actor/' weights missing in {npz_path}")
        chosen_sd = online_sd
        resolved_mode = "online"
        actor_key = "actor"
    else:
        if eval_sd:
            chosen_sd = eval_sd
            resolved_mode = "ema"
            actor_key = "eval_actor"
        elif online_sd:
            chosen_sd = online_sd
            resolved_mode = "online_fallback"
            actor_key = "actor"
        else:
            raise ValueError(f"Neither 'eval_actor/' nor 'actor/' weights found in {npz_path}")

    input_dim = int(arch.get("actor_input_dim", MIMICDUO_INPUT_DIM))
    action_dim = int(arch.get("actor_action_dim", G1_NU))
    obs_hist = int(cargs.get("obs_hist", MIMICDUO_OBS_HIST))
    raw_offs = cfg.get("goal_offsets", cargs.get("goal_offsets", MIMICDUO_GOAL_OFFSETS))
    if isinstance(raw_offs, str):
        goal_offsets = tuple(int(t.strip()) for t in raw_offs.split(",") if t.strip())
    elif raw_offs is not None:
        goal_offsets = tuple(int(x) for x in raw_offs)
    else:
        goal_offsets = MIMICDUO_GOAL_OFFSETS
    goal_steps = len(goal_offsets)
    use_pi_body = bool(cargs.get("actor_pi_body", cfg.get("use_pi_body", True)))

    obs_sym_map = build_aobs_map(
        "deployable",
        obs_hist=obs_hist,
        goal_steps=goal_steps,
        obs_ori_hist=bool(cargs.get("obs_ori_hist", False)),
        goal_rel_pos_full6d=bool(cargs.get("goal_rel_pos_full6d", False)),
        use_pi_body=use_pi_body,
    )
    if len(obs_sym_map[0]) != input_dim:
        raise ValueError(
            f"Deployable observation leakage/mismatch guard tripped: actor input_dim={input_dim} != "
            f"expected deployable dim={len(obs_sym_map[0])} "
            f"(obs_hist={obs_hist}, goal_steps={goal_steps}, use_pi_body={use_pi_body})"
        )

    actor_mod = FlashSACActor(
        input_dim=input_dim,
        action_dim=action_dim,
        goal_dim=int(arch.get("goal_dim", goal_steps * GOAL_FRAME_DIM)),
        goal_enc_dim=int(arch.get("goal_enc_dim", 64)),
        goal_enc_hidden=tuple(int(h) for h in arch.get("goal_enc_hidden", (512, 256))),
        goal_skip_dim=int(arch.get("goal_skip_dim", MIMICDUO_GOAL_SKIP_DIM)),
        hidden_dims=tuple(int(d) for d in arch.get("actor_hidden_dims", (2048, 1024, 512, 256))),
        mean_scale=float(arch.get("actor_mean_scale", 0.25)),
        std_scale=float(arch.get("actor_std_scale", 0.25)),
        log_std_min=float(arch.get("log_std_min", -5.0)),
        log_std_max=float(arch.get("log_std_max", 0.5)),
        action_head_beta=float(arch.get("action_head_beta", 1.0)),
        obs_sym_map=obs_sym_map,
    )
    actor_mod.load_dense_state_dict(chosen_sd)
    mx.eval(actor_mod.parameters())

    obs_norm: FastRunningNorm | None = None
    if a_norm_arrs:
        nm = norms_meta.get("actor_obs_norm", {})
        dim_n = int(nm.get("dim", a_norm_arrs["mean"].shape[0]))
        obs_norm = FastRunningNorm(
            dim_n,
            eps=float(nm.get("eps", 1e-2)),
            clip=float(nm.get("clip", 10.0)),
            sym_map=obs_sym_map,
        )
        obs_norm.load_state_dict(
            {
                "mean": a_norm_arrs["mean"],
                "var": a_norm_arrs["var"],
                "inv_std": a_norm_arrs["inv_std"],
                "count": float(nm.get("count", 0.0)),
            }
        )
        mx.eval(obs_norm.mean, obs_norm.var, obs_norm.inv_std, obs_norm.count)

    critic_mod: FlashSACDoubleCritic | None = None
    critic_norm: FastRunningNorm | None = None
    if load_critic and critic_sd:
        c_in = int(critic_sd["embedder.w.weight"].shape[-1])
        c_hid = int(critic_sd["embedder.w.weight"].shape[-2])
        c_blocks = int(cfg.get("critic_num_blocks", 2))
        critic_mod = FlashSACDoubleCritic(
            input_dim=c_in,
            hidden_dim=c_hid,
            num_blocks=c_blocks,
        )
        critic_mod.load_dense_state_dict(critic_sd)
        mx.eval(critic_mod.parameters())
        if c_norm_arrs:
            cnm = norms_meta.get("critic_obs_norm", {})
            critic_norm = FastRunningNorm(
                int(cnm.get("dim", c_norm_arrs["mean"].shape[0])),
                eps=float(cnm.get("eps", 1e-2)),
                clip=float(cnm.get("clip", 10.0)),
            )
            critic_norm.load_state_dict(
                {
                    "mean": c_norm_arrs["mean"],
                    "var": c_norm_arrs["var"],
                    "inv_std": c_norm_arrs["inv_std"],
                    "count": float(cnm.get("count", 0.0)),
                }
            )
            mx.eval(critic_norm.mean, critic_norm.var, critic_norm.inv_std, critic_norm.count)

    return {
        "actor": actor_mod,
        "actor_obs_norm": obs_norm,
        "critic": critic_mod,
        "critic_obs_norm": critic_norm,
        "meta": meta,
        "resolved_policy_mode": resolved_mode,
        "actor_key": actor_key,
        "goal_offsets": goal_offsets,
        "obs_hist": obs_hist,
        "use_pi_body": use_pi_body,
        "action_range": float(cargs.get("action_range", MIMICDUO_ACTION_RANGE)),
        "residual_action": bool(cargs.get("residual_action", True)),
        "root_anchor_mode": str(cargs.get("root_anchor_mode", cfg.get("root_anchor_mode", "pelvis"))),
        "ori_mode": str(cargs.get("ori_mode", "full6d")),
    }


# ============================================================================
# 3. Deterministic MimicDuo Deployable Policy Runner (1,704-D Obs -> PD Setpoint)
# ============================================================================


def _compute_goal_frame_68d_from_bones_row_np(ref_rows: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Compute exact 68-D reference goal frame(s) from BONES-SEED 71-col row(s) ``[..., 71]``."""
    rows = np.asarray(ref_rows, dtype=np.float64)
    pos_z = rows[..., 2:3]
    q_wxyz = rows[..., 3:7]
    R = quat_wxyz_to_mat_np(q_wxyz)
    grav = -R[..., 2, :]
    ref_v = rows[..., 36:39]
    ref_w = rows[..., 39:42]
    w_body = np.einsum("...ji,...j->...i", R, ref_w)
    yaw_R = yaw_mat_np(R)
    lin_h = np.einsum("...ji,...j->...i", yaw_R, ref_v)
    ref_q = rows[..., 7:36]
    ref_qd = rows[..., 42:71]
    feat = np.concatenate(
        (
            ref_q - q0,
            ref_qd * SCALE_JVEL,
            grav,
            w_body * SCALE_AVEL,
            lin_h,
            pos_z,
        ),
        axis=-1,
    )
    return feat.astype(np.float32)


class MimicDuoEvalPolicy:
    """Deterministic MimicDuo deployable EMA policy runner (pure MLX + NumPy).

    Computes the exact 1,704-D deployable observation:
      ``[proprio_hist (10 x 93 = 930), ori6 (6), pi_body (224), future_ref (8 x 68 = 544)]``
    normalizes via ``FastRunningNorm``, evaluates ``FlashSACActor(..., deterministic=True)``,
    scales ``a_nm = 2.0 * a_raw``, and returns the clipped PD position setpoint:
      ``u = clip(q_ref_next + action_scale * a_nm, ctrl_lo, ctrl_hi)``.
    """

    def __init__(
        self,
        actor: FlashSACActor,
        obs_norm: FastRunningNorm | None = None,
        *,
        robot_const: G1RobotConst | None = None,
        baked_model_path: str | Path = DEFAULT_BAKED_MODEL,
        obs_hist: int = MIMICDUO_OBS_HIST,
        goal_offsets: Sequence[int] = MIMICDUO_GOAL_OFFSETS,
        use_pi_body: bool = True,
        action_range: float = MIMICDUO_ACTION_RANGE,
        residual_action: bool = True,
        root_anchor_mode: str = "pelvis",
        ori_mode: str = "full6d",
        compute_dtype: mx.Dtype = mx.float32,
        policy_mode: str = "ema",
        resolved_policy_mode: str = "ema",
        actor_key: str = "eval_actor",
    ):
        self.actor = actor
        self.obs_norm = obs_norm
        self.robot_const = robot_const if robot_const is not None else G1RobotConst(baked_model_path)
        self.obs_hist = int(obs_hist)
        self.goal_offsets = tuple(int(x) for x in goal_offsets)
        self.goal_steps = len(self.goal_offsets)
        self.use_pi_body = bool(use_pi_body)
        self.action_range = float(action_range)
        self.residual_action = bool(residual_action)
        self.root_anchor_mode = str(root_anchor_mode)
        self.ori_mode = str(ori_mode)
        self.compute_dtype = compute_dtype
        self.policy_mode = str(policy_mode)
        self.resolved_policy_mode = str(resolved_policy_mode)
        self.actor_key = str(actor_key)

        expected_dim = (
            self.obs_hist * PROPRIO_DIM
            + 6
            + (BM_PI_BODY_DIM if self.use_pi_body else 0)
            + self.goal_steps * GOAL_FRAME_DIM
        )
        if int(self.actor.input_dim) != expected_dim:
            raise ValueError(
                f"Actor input_dim={self.actor.input_dim} != deployable obs dim={expected_dim}"
            )
        self.input_dim = expected_dim

        self.pi_body_np: G1LocalPiBodyNumPy | None = (
            G1LocalPiBodyNumPy(baked_model_path) if self.use_pi_body else None
        )

        self.q0_np = self.robot_const.q0_np.astype(np.float64)
        self.q0_f32 = self.robot_const.q0_np.astype(np.float32)
        self.action_scale_f32 = self.robot_const.action_scale_np.astype(np.float32)
        self.inv_action_scale_f32 = self.robot_const.inv_action_scale_np.astype(np.float32)
        self.ctrl_lo_f32 = self.robot_const.ctrl_lo_np.astype(np.float32)
        self.ctrl_hi_f32 = self.robot_const.ctrl_hi_np.astype(np.float32)

        # History & previous action state (initialized for batch_size=1 by default)
        self._batch_size = 1
        self.proprio_hist = np.zeros((1, self.obs_hist, PROPRIO_DIM), dtype=np.float32)
        self.prev_a_nm = np.zeros((1, G1_NU), dtype=np.float32)
        self.fresh = np.ones((1,), dtype=bool)

        # Cached human-readable policy descriptor
        ge_tag = f"_ge{actor.goal_enc_dim}" if actor.goal_enc_dim > 0 else ""
        pb_tag = "_pibody" if self.use_pi_body else ""
        pyr_tag = "pyr" + "x".join(str(d) for d in actor.hidden_dims)
        self.policy_type = f"mimicduo/flashsac_sym{ge_tag}{pb_tag}_{pyr_tag}_{self.ori_mode}"

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        policy_mode: str = "ema",
        compute_dtype: mx.Dtype = mx.float32,
        baked_model_path: str | Path = DEFAULT_BAKED_MODEL,
        robot_const: G1RobotConst | None = None,
    ) -> MimicDuoEvalPolicy:
        """Instantiate ``MimicDuoEvalPolicy`` from a MimicDuo-Metal MLX checkpoint."""
        loaded = load_mlx_checkpoint(ckpt_path, policy_mode=policy_mode, load_critic=False)
        return cls(
            actor=loaded["actor"],
            obs_norm=loaded["actor_obs_norm"],
            robot_const=robot_const,
            baked_model_path=baked_model_path,
            obs_hist=loaded["obs_hist"],
            goal_offsets=loaded["goal_offsets"],
            use_pi_body=loaded["use_pi_body"],
            action_range=loaded["action_range"],
            residual_action=loaded["residual_action"],
            root_anchor_mode=loaded["root_anchor_mode"],
            ori_mode=loaded["ori_mode"],
            compute_dtype=compute_dtype,
            policy_mode=policy_mode,
            resolved_policy_mode=loaded["resolved_policy_mode"],
            actor_key=loaded["actor_key"],
        )

    def reset(self, batch_size: int = 1) -> None:
        """Reset proprioception history and previous action buffers for ``batch_size`` envs."""
        b = int(batch_size)
        self._batch_size = b
        self.proprio_hist = np.zeros((b, self.obs_hist, PROPRIO_DIM), dtype=np.float32)
        self.prev_a_nm = np.zeros((b, G1_NU), dtype=np.float32)
        self.fresh = np.ones((b,), dtype=bool)

    def reset_rows(self, env_ids: Sequence[int] | np.ndarray) -> None:
        """Reset only the selected environment indices."""
        idx = np.asarray(env_ids, dtype=np.int64)
        self.prev_a_nm[idx] = 0.0
        self.proprio_hist[idx] = 0.0
        self.fresh[idx] = True

    def _compute_ori6(
        self,
        R_pelvis: np.ndarray,
        ref_R_pelvis: np.ndarray,
    ) -> np.ndarray:
        """Column-major 6D relative pelvis orientation error ``[B, 6]`` FP32."""
        if self.ori_mode == "tilt_only":
            R_tilt = np.einsum("...ji,...jk->...ik", yaw_mat_np(R_pelvis), R_pelvis)
            ref_tilt = np.einsum("...ji,...jk->...ik", yaw_mat_np(ref_R_pelvis), ref_R_pelvis)
            R_rel = np.einsum("...ji,...jk->...ik", R_tilt, ref_tilt)
        else:
            R_rel = np.einsum("...ji,...jk->...ik", R_pelvis, ref_R_pelvis)
        return mat_to_6d_colmajor_np(R_rel).astype(np.float32)

    def build_observation(
        self,
        R_pelvis: np.ndarray,
        w_world: np.ndarray,
        q_joints: np.ndarray,
        qd_joints: np.ndarray,
        ref_row_cur: np.ndarray,
        ref_row_next: np.ndarray,
        ref_rows_future: np.ndarray | None = None,
        *,
        goal_ref_override: np.ndarray | None = None,
        pi_body_override: np.ndarray | None = None,
        update_history: bool = True,
    ) -> np.ndarray:
        """Assemble exact 1,704-D deployable observation ``[B, 1704]`` (or ``[1704]`` if unbatched).

        Args:
            R_pelvis: Robot pelvis rotation matrix ``[3, 3]`` or ``[B, 3, 3]``.
            w_world: Robot pelvis world angular velocity ``[3]`` or ``[B, 3]``.
            q_joints: Robot 29 joint positions ``[29]`` or ``[B, 29]``.
            qd_joints: Robot 29 joint velocities ``[29]`` or ``[B, 29]``.
            ref_row_cur: Current reference row ``[71]`` or ``[B, 71]`` (BONES-SEED layout).
            ref_row_next: Next reference row ``f1 = min(f + 1, clip_end)``, ``[71]`` or ``[B, 71]``.
            ref_rows_future: Future reference rows ``[K, 71]`` or ``[B, K, 71]`` at ``self.goal_offsets``
                (required unless ``goal_ref_override`` is provided).
            goal_ref_override: Optional precomputed ``[K*68]`` or ``[B, K*68]`` goal features (e.g. LAFAN1).
            pi_body_override: Optional precomputed ``[224]`` or ``[B, 224]`` (e.g. from Metal ``pi_body``).
            update_history: If True, shifts ``self.proprio_hist`` and clears ``self.fresh``.
        """
        R_p = np.asarray(R_pelvis, dtype=np.float64)
        single = R_p.ndim == 2
        if single:
            R_p = R_p[None, :, :]
            w_w = np.asarray(w_world, dtype=np.float64)[None, :]
            qj = np.asarray(q_joints, dtype=np.float64)[None, :]
            qdj = np.asarray(qd_joints, dtype=np.float64)[None, :]
            r_cur = np.asarray(ref_row_cur, dtype=np.float64)[None, :]
            r_nxt = np.asarray(ref_row_next, dtype=np.float64)[None, :]
            r_fut = (
                np.asarray(ref_rows_future, dtype=np.float64)[None, :, :]
                if ref_rows_future is not None
                else None
            )
            g_ov = (
                np.asarray(goal_ref_override, dtype=np.float32)[None, :]
                if goal_ref_override is not None
                else None
            )
            pb_ov = (
                np.asarray(pi_body_override, dtype=np.float32)[None, :]
                if pi_body_override is not None
                else None
            )
        else:
            w_w = np.asarray(w_world, dtype=np.float64)
            qj = np.asarray(q_joints, dtype=np.float64)
            qdj = np.asarray(qd_joints, dtype=np.float64)
            r_cur = np.asarray(ref_row_cur, dtype=np.float64)
            r_nxt = np.asarray(ref_row_next, dtype=np.float64)
            r_fut = np.asarray(ref_rows_future, dtype=np.float64) if ref_rows_future is not None else None
            g_ov = np.asarray(goal_ref_override, dtype=np.float32) if goal_ref_override is not None else None
            pb_ov = np.asarray(pi_body_override, dtype=np.float32) if pi_body_override is not None else None

        B = int(R_p.shape[0])
        if B != self._batch_size:
            self.reset(B)

        # 1. Exact 93-D deployable proprioception (oldest-first history, repeated on fresh reset)
        w_body = np.einsum("bij,bi->bj", R_p, w_w)
        grav_b = -R_p[:, 2, :]
        prop = np.concatenate(
            (
                (qj - self.q0_np[None, :]).astype(np.float32),
                (qdj * SCALE_JVEL).astype(np.float32),
                (w_body * SCALE_AVEL).astype(np.float32),
                grav_b.astype(np.float32),
                self.prev_a_nm,
            ),
            axis=-1,
        )

        if update_history:
            shifted = np.concatenate((self.proprio_hist[:, 1:, :], prop[:, None, :]), axis=1)
            repeated = np.broadcast_to(prop[:, None, :], self.proprio_hist.shape)
            self.proprio_hist = np.where(self.fresh[:, None, None], repeated, shifted).astype(np.float32)
            self.fresh[:] = False
            hist_flat = self.proprio_hist.reshape(B, self.obs_hist * PROPRIO_DIM)
        else:
            shifted = np.concatenate((self.proprio_hist[:, 1:, :], prop[:, None, :]), axis=1)
            repeated = np.broadcast_to(prop[:, None, :], self.proprio_hist.shape)
            hist_tmp = np.where(self.fresh[:, None, None], repeated, shifted).astype(np.float32)
            hist_flat = hist_tmp.reshape(B, self.obs_hist * PROPRIO_DIM)

        # 2. Exact 6-D column-major pelvis orientation error
        ref_R_cur = quat_wxyz_to_mat_np(r_cur[:, 3:7])
        ori6 = self._compute_ori6(R_p, ref_R_cur)

        # 3. Exact 224-D local-pelvis 14-body FK (`pi_body`)
        parts: list[np.ndarray] = [hist_flat, ori6]
        if self.use_pi_body:
            if pb_ov is not None:
                pi_b = pb_ov
            else:
                assert self.pi_body_np is not None
                ref_R_nxt = quat_wxyz_to_mat_np(r_nxt[:, 3:7])
                w_ref_loc = np.einsum("bij,bi->bj", ref_R_nxt, r_nxt[:, 39:42])
                up_rob = R_p[:, 2, :]
                up_ref = ref_R_nxt[:, 2, :]
                # Feed the exact quantized proprio quantities just like g1_pi_body.cu
                q_rob_in = prop[:, 0:29] + self.q0_f32[None, :]
                qd_rob_in = prop[:, 29:58] * np.float32(5.0)
                w_rob_in = prop[:, 58:61] * np.float32(2.0)
                up_rob_in = -prop[:, 61:64]
                pi_b = self.pi_body_np.compute(
                    q_rob_in,
                    qd_rob_in,
                    w_rob_in,
                    up_rob_in,
                    r_nxt[:, 7:36].astype(np.float32),
                    r_nxt[:, 42:71].astype(np.float32),
                    w_ref_loc.astype(np.float32),
                    up_ref.astype(np.float32),
                )
            parts.append(pi_b)

        # 4. Exact 544-D (8 x 68-D) future reference goal frames
        if g_ov is not None:
            g_ref = g_ov.reshape(B, self.goal_steps * GOAL_FRAME_DIM)
        else:
            if r_fut is None:
                raise ValueError("Provide either `ref_rows_future` or `goal_ref_override`.")
            g_ref = _compute_goal_frame_68d_from_bones_row_np(r_fut, self.q0_np).reshape(
                B, self.goal_steps * GOAL_FRAME_DIM
            )
        parts.append(g_ref)

        obs = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
        assert obs.shape == (B, self.input_dim), f"Expected obs {(B, self.input_dim)}, got {obs.shape}"
        return obs[0] if single else obs

    def infer_raw_action(self, obs_np: np.ndarray) -> np.ndarray:
        """Run deterministic mean actor forward pass on raw deployable observation(s)."""
        obs = np.asarray(obs_np, dtype=np.float32)
        single = obs.ndim == 1
        obs_mx = mx.array(obs[None, :] if single else obs, dtype=mx.float32)
        if self.obs_norm is not None:
            obs_mx = self.obs_norm.normalize(obs_mx)
        a_raw, _ = self.actor(obs_mx, deterministic=True, compute_dtype=self.compute_dtype)
        mx.eval(a_raw)
        out = np.asarray(a_raw, dtype=np.float32)
        return out[0] if single else out

    def act(
        self,
        R_pelvis: np.ndarray,
        w_world: np.ndarray,
        q_joints: np.ndarray,
        qd_joints: np.ndarray,
        ref_row_cur: np.ndarray,
        ref_row_next: np.ndarray,
        ref_rows_future: np.ndarray | None = None,
        *,
        goal_ref_override: np.ndarray | None = None,
        pi_body_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute deterministic MimicDuo control step.

        Returns ``(ctrl, a_nm, env_action)`` (all FP32):
          - ``ctrl = clip(base + action_scale * a_nm, ctrl_lo, ctrl_hi)`` (PD position setpoint)
          - ``a_nm = action_range * a_raw`` (scaled policy residual action stored into ``prev_a_nm``)
          - ``env_action = (ctrl - q0) / action_scale`` (Uni-SuperMimic setpoint-space action)
        """
        single = np.asarray(R_pelvis).ndim == 2
        obs = self.build_observation(
            R_pelvis,
            w_world,
            q_joints,
            qd_joints,
            ref_row_cur,
            ref_row_next,
            ref_rows_future,
            goal_ref_override=goal_ref_override,
            pi_body_override=pi_body_override,
            update_history=True,
        )
        a_raw = self.infer_raw_action(obs)
        a_nm = (np.float32(self.action_range) * a_raw).astype(np.float32)

        r_nxt = np.asarray(ref_row_next, dtype=np.float32)
        if self.residual_action:
            base = r_nxt[7:36] if single else r_nxt[:, 7:36]
        else:
            base = self.q0_f32 if single else np.broadcast_to(self.q0_f32, a_nm.shape)

        ctrl = np.clip(base + self.action_scale_f32 * a_nm, self.ctrl_lo_f32, self.ctrl_hi_f32).astype(
            np.float32
        )
        if single:
            self.prev_a_nm[0] = a_nm
        else:
            self.prev_a_nm[:] = a_nm
        env_action = ((ctrl - self.q0_f32) * self.inv_action_scale_f32).astype(np.float32)
        return ctrl, a_nm, env_action
