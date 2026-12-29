"""Unitree G1 Robot Constants & Baked Model Parser (pure NumPy + MLX, zero PyTorch/MuJoCo).

Matches `MimicDuo/mimicduo/data/motion.py` and `MotrixGrad G1Model binary layout` to exact bit-level
binary layout (`baked/g1_supermimic.bin`, 9680 bytes, magic `0x47314355` v2).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import mlx.core as mx
import numpy as np
from motrixgrad.g1 import (
    DEFAULT_BAKED as DEFAULT_BAKED_MODEL,
    DEFAULT_CAPSULE_BIN as DEFAULT_BAKED_CAPSULES,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINGERPRINT_JSON = ROOT / "results" / "bones_seed_129514_fingerprint.json"
DEFAULT_BONES_MMAP_DIR = ROOT / "data" / "bones_mmap_v1"

# Exact MotrixGrad / NablaMimic / BeyondMimic constants (matching MotrixGrad G1Model binary layout)
G1_NB = 30
G1_NUM_LINKS = 32
G1_NQ = 36
G1_NV = 35
G1_NV_PAD = 36
G1_NU = 29
G1_NLIM = 29
G1_NPTS = 72
G1_MAX_CONTACTS = 64
G1_MAX_LAYERS = 12
G1_NNZ = 341
G1_NNZ_PAD = 344
G1_DESC_LEN = 308
G1_BAKED_MAGIC = 0x47314355
G1_BAKED_VERSION = 2

BM_BODIES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
BM_NUM_BODIES = len(BM_BODIES)  # 14
# MotrixSim / G1Metal 32-link indices corresponding to BM_BODIES (mj_body_id + 1)
BM_LINK_IDX: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31)
ANCHOR_NAME = "torso_link"
ANCHOR_K = BM_BODIES.index(ANCHOR_NAME)  # 7
BM_ANCHOR_K = ANCHOR_K
TORSO_LINK_ID = BM_LINK_IDX[ANCHOR_K]    # 17
PELVIS_LINK_ID = BM_LINK_IDX[0]          # 2

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

Q0_MAP: dict[str, float] = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}

DT = 0.02
FPS = 50.0
BIN_SIZE = 50
HIST = 10
FUTURE = 10
BM_GOAL_STEPS = 8
PROPRIO_DIM = 93
GOAL_FRAME_DIM = 68
ANCHOR_DIM = 9
GOAL_ANCHOR = slice(3, 9)
GOAL_ANC_DIM = GOAL_ANCHOR.stop - GOAL_ANCHOR.start  # 6
GOAL_REF_DIM = FUTURE * GOAL_FRAME_DIM               # 680
GOAL_DIM = GOAL_REF_DIM + GOAL_ANC_DIM               # 686
HIST_DIM = HIST * PROPRIO_DIM                        # 930
XI_DIM = 1 + G1_NU + 3                               # 33
CRITIC_DIM = PROPRIO_DIM + ANCHOR_DIM + GOAL_DIM + 1 + 3 + XI_DIM  # 825
BM_ROOT_ERR_DIM = 4
BM_MBERR_DIM = 239
BM_PI_BODY_DIM = 224
BONES_REF_COLS = 71

STD: dict[str, float] = {
    "body_pos": 0.3,
    "body_ori": 0.4,
    "body_lin_vel": 1.0,
    "body_ang_vel": 3.14,
    "root_pos": 0.3,
    "root_ori": 0.4,
}
REW_W: dict[str, float] = {
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "root_pos": 0.5,
    "root_ori": 0.5,
    "action_rate": -0.1,
    "joint_limit": -2.0,
}
TERMS: tuple[str, ...] = tuple(REW_W.keys())
MAX_REWARD: float = DT * (
    REW_W["body_pos"]
    + REW_W["body_ori"]
    + REW_W["body_lin_vel"]
    + REW_W["body_ang_vel"]
    + REW_W["root_pos"]
    + REW_W["root_ori"]
)  # 0.10

NOISE: dict[str, float] = {
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "ang_vel": 0.2,
    "gravity": 0.05,
}
SCALE_JVEL = 1.0 / 5.0
SCALE_AVEL = 1.0 / 2.0

TERM_HEIGHT = 0.25
TERM_TILT = 0.80


def _build_q0_np() -> np.ndarray:
    q0 = np.zeros(G1_NU, dtype=np.float64)
    for i, name in enumerate(G1_JOINT_NAMES):
        for substr, val in Q0_MAP.items():
            if substr in name:
                q0[i] = val
    return q0


Q0_NP_F64 = _build_q0_np()
Q0_NP_F32 = Q0_NP_F64.astype(np.float32)


# ============================================================================
# Binary parser for baked/g1_supermimic.bin (exact mirror of MotrixGrad G1Model binary layout)
# ============================================================================
class _G1Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class _G1ForceModel(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_float),
        ("d", ctypes.c_float),
        ("d0", ctypes.c_float),
        ("dmax", ctypes.c_float),
        ("width", ctypes.c_float),
        ("middle", ctypes.c_float),
        ("power", ctypes.c_float),
        ("force_type", ctypes.c_int32),
    ]


class _G1ContactPoint(ctypes.Structure):
    _fields_ = [
        ("local_x", ctypes.c_float),
        ("local_y", ctypes.c_float),
        ("local_z", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("priority", ctypes.c_int32),
        ("friction", ctypes.c_float),
        ("_pad0", ctypes.c_int32),
    ]


class _G1CudaModelStruct(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_bodies", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("torso_body_idx", ctypes.c_int32),
        ("floor_priority", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("gravity_x", ctypes.c_float),
        ("gravity_y", ctypes.c_float),
        ("gravity_z", ctypes.c_float),
        ("solver_tol", ctypes.c_float),
        ("max_iterations", ctypes.c_int32),
        ("num_pts", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("contact_fm", _G1ForceModel),
        ("limit_fm", _G1ForceModel),
        ("parent", ctypes.c_int32 * 32),
        ("axis_id", ctypes.c_int32 * 32),
        ("child_start", ctypes.c_int32 * 32),
        ("child_count", ctypes.c_int32 * 32),
        ("children", ctypes.c_int32 * 32),
        ("layer_offsets", ctypes.c_int32 * 16),
        ("layer_bodies", ctypes.c_int32 * 32),
        ("p2j_pos", _G1Float4 * 32),
        ("p2j_quat", _G1Float4 * 32),
        ("mass", ctypes.c_float * 32),
        ("com_local", _G1Float4 * 32),
        ("diag_inertia", _G1Float4 * 32),
        ("iquat", _G1Float4 * 32),
        ("body_invweight0", ctypes.c_float * 32),
        ("dof_invweight0", ctypes.c_float * G1_NV_PAD),
        ("dof_armature", ctypes.c_float * G1_NV_PAD),
        ("dof_body", ctypes.c_int32 * G1_NV_PAD),
        ("body_anc_nnz", ctypes.c_int32 * 32),
        ("body_anc_dofs", ctypes.c_uint8 * (32 * 16)),
        ("row_off", ctypes.c_uint16 * G1_NV_PAD),
        ("dof_depth_pos", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_start", ctypes.c_uint16 * G1_NV_PAD),
        ("desc_count", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_dofs", ctypes.c_uint8 * G1_DESC_LEN),
        ("nz_ij", ctypes.c_uint16 * G1_NNZ_PAD),
        ("sym_pair_ij", ctypes.c_uint16 * 138),
        ("act_kp", ctypes.c_float * 32),
        ("act_kv", ctypes.c_float * 32),
        ("act_fmin", ctypes.c_float * 32),
        ("act_fmax", ctypes.c_float * 32),
        ("lim_lo", ctypes.c_float * 32),
        ("lim_hi", ctypes.c_float * 32),
        ("init_qpos", ctypes.c_float * G1_NV_PAD),
        ("init_ctrl", ctypes.c_float * 32),
        ("pts", _G1ContactPoint * G1_NPTS),
    ]


class _BMTaskConstsStruct(ctypes.Structure):
    """Exact mirror of `BMTaskConsts` (768 bytes) in `MotrixGrad G1Model binary layout`."""

    _fields_ = [
        ("q0", ctypes.c_float * 32),
        ("action_scale", ctypes.c_float * 32),
        ("soft_lo", ctypes.c_float * 32),
        ("soft_hi", ctypes.c_float * 32),
        ("ctrl_lo", ctypes.c_float * 32),
        ("ctrl_hi", ctypes.c_float * 32),
    ]


assert ctypes.sizeof(_G1CudaModelStruct) == 9680, f"Expected 9680 bytes, got {ctypes.sizeof(_G1CudaModelStruct)}"
assert ctypes.sizeof(_BMTaskConstsStruct) == 768, f"Expected 768 bytes, got {ctypes.sizeof(_BMTaskConstsStruct)}"


class G1RobotConst:
    """Exact Unitree G1 constants loaded directly from `baked/g1_supermimic.bin` as NumPy + MLX arrays."""

    def __init__(self, model_path: str | Path = DEFAULT_BAKED_MODEL):
        self.model_path = Path(model_path).resolve()
        raw = self.model_path.read_bytes()
        expected = ctypes.sizeof(_G1CudaModelStruct)
        if len(raw) != expected:
            raise ValueError(f"Baked model size mismatch: {len(raw)} != {expected} ({self.model_path})")
        cm = _G1CudaModelStruct.from_buffer_copy(raw)
        if cm.magic != G1_BAKED_MAGIC or cm.version != G1_BAKED_VERSION:
            raise ValueError(f"Invalid baked model header: magic=0x{cm.magic:x}, version={cm.version}")

        kp = np.array([cm.act_kp[i] for i in range(G1_NU)], dtype=np.float64)
        kv = np.array([cm.act_kv[i] for i in range(G1_NU)], dtype=np.float64)
        effort = np.array([cm.act_fmax[i] for i in range(G1_NU)], dtype=np.float64)
        lim_lo = np.array([cm.lim_lo[i] for i in range(G1_NU)], dtype=np.float64)
        lim_hi = np.array([cm.lim_hi[i] for i in range(G1_NU)], dtype=np.float64)

        action_scale = (0.25 * effort / kp).astype(np.float32)
        ext = effort / kp
        ctrl_lo = (lim_lo - ext).astype(np.float32)
        ctrl_hi = (lim_hi + ext).astype(np.float32)
        mid = 0.5 * (lim_lo + lim_hi)
        half = 0.5 * (lim_hi - lim_lo) * 0.9
        soft_lo = (mid - half).astype(np.float32)
        soft_hi = (mid + half).astype(np.float32)

        self.nu = G1_NU
        self.nq = G1_NQ
        self.nv = G1_NV
        self.torso_body_idx = int(cm.torso_body_idx)
        self.torso_link_id = self.torso_body_idx + 2  # 17
        assert self.torso_link_id == TORSO_LINK_ID
        self.anchor_k = ANCHOR_K

        # NumPy float32 copies
        self.q0_np = Q0_NP_F32.copy()
        self.kp_np = kp.astype(np.float32)
        self.kv_np = kv.astype(np.float32)
        self.effort_np = effort.astype(np.float32)
        self.lim_lo_np = lim_lo.astype(np.float32)
        self.lim_hi_np = lim_hi.astype(np.float32)
        self.action_scale_np = action_scale
        self.action_scale_sq_np = (action_scale * action_scale).astype(np.float32)
        self.inv_action_scale_np = (1.0 / action_scale).astype(np.float32)
        self.ctrl_lo_np = ctrl_lo
        self.ctrl_hi_np = ctrl_hi
        self.soft_lo_np = soft_lo
        self.soft_hi_np = soft_hi

        # MLX Unified Memory arrays
        self.q0 = mx.array(self.q0_np, dtype=mx.float32)
        self.kp = mx.array(self.kp_np, dtype=mx.float32)
        self.kv = mx.array(self.kv_np, dtype=mx.float32)
        self.effort = mx.array(self.effort_np, dtype=mx.float32)
        self.lim_lo = mx.array(self.lim_lo_np, dtype=mx.float32)
        self.lim_hi = mx.array(self.lim_hi_np, dtype=mx.float32)
        self.action_scale = mx.array(self.action_scale_np, dtype=mx.float32)
        self.action_scale_sq = mx.array(self.action_scale_sq_np, dtype=mx.float32)
        self.inv_action_scale = mx.array(self.inv_action_scale_np, dtype=mx.float32)
        self.ctrl_lo = mx.array(self.ctrl_lo_np, dtype=mx.float32)
        self.ctrl_hi = mx.array(self.ctrl_hi_np, dtype=mx.float32)
        self.soft_lo = mx.array(self.soft_lo_np, dtype=mx.float32)
        self.soft_hi = mx.array(self.soft_hi_np, dtype=mx.float32)
        self.bm_link_idx = mx.array(BM_LINK_IDX, dtype=mx.int64)
        self.bm_link_idx_i32 = mx.array(BM_LINK_IDX, dtype=mx.int32)

        noise_vec = np.concatenate([
            np.full(G1_NU, NOISE["joint_pos"], dtype=np.float32),
            np.full(G1_NU, NOISE["joint_vel"] * SCALE_JVEL, dtype=np.float32),
            np.full(3, NOISE["ang_vel"] * SCALE_AVEL, dtype=np.float32),
            np.full(3, NOISE["gravity"], dtype=np.float32),
            np.zeros(G1_NU, dtype=np.float32),
        ])
        self.proprio_noise_lim_np = noise_vec
        self.proprio_noise_lim = mx.array(noise_vec, dtype=mx.float32)
        self.anchor_noise_lim = mx.full((GOAL_ANC_DIM,), 0.05, dtype=mx.float32)
        self.reset_pos_lim = mx.array([0.05, 0.05, 0.01], dtype=mx.float32)
        self.reset_rpy_lim = mx.array([0.1, 0.1, 0.2], dtype=mx.float32)
        self.reset_vel_lim = mx.array([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], dtype=mx.float32)
        self.com_lim = mx.array([0.025, 0.05, 0.05], dtype=mx.float32)

    def to_bm_task_consts_bytes(self) -> bytes:
        """Pack `BMTaskConsts` (768 bytes) matching `MotrixGrad G1Model binary layout` for Metal upload."""
        s = _BMTaskConstsStruct()
        for i in range(G1_NU):
            s.q0[i] = float(self.q0_np[i])
            s.action_scale[i] = float(self.action_scale_np[i])
            s.soft_lo[i] = float(self.soft_lo_np[i])
            s.soft_hi[i] = float(self.soft_hi_np[i])
            s.ctrl_lo[i] = float(self.ctrl_lo_np[i])
            s.ctrl_hi[i] = float(self.ctrl_hi_np[i])
        return bytes(s)
