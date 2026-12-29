"""Exact Z2 sagittal mirror symmetry (M = diag(1, -1, 1)) and orthonormal Hadamard eigenbasis in MLX.

Implements the frozen MimicDuo symmetry maps and orthonormal involution eigenbasis U = [U_+; U_-]
satisfying U U^T = U^T U = I_D and P U^T = U^T diag(+I_{d_+}, -I_{d_-}).

Every Z2-symmetric linear layer W obeying P_out W P_in = W block-diagonalizes exactly as:
    U_out W U_in^T = block_diag(W_+, W_-)
giving an exact 2.00x FLOP and parameter reduction with zero approximation.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

# MuJoCo-verified exact Unitree G1 29-joint sagittal mirror map (M = diag(1, -1, 1))
G1_JOINT_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,            # left leg -> right leg
    0, 1, 2, 3, 4, 5,              # right leg -> left leg
    12, 13, 14,                    # waist_yaw, waist_roll, waist_pitch
    22, 23, 24, 25, 26, 27, 28,    # left arm -> right arm
    15, 16, 17, 18, 19, 20, 21,    # right arm -> left arm
)
G1_JOINT_SIGN: tuple[float, ...] = (
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
)

# Exact mirror partner permutation among the 14 BM_BODIES links:
# [0:pelvis, 1:l_hip, 2:l_knee, 3:l_ank, 4:r_hip, 5:r_knee, 6:r_ank,
#  7:torso, 8:l_sh, 9:l_elb, 10:l_wri, 11:r_sh, 12:r_elb, 13:r_wri]
BM_BODY_PERM: tuple[int, ...] = (0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10)

SymMap = tuple[np.ndarray, np.ndarray]

_INV_SQRT2: float = math.sqrt(0.5)
_SQRT2: float = math.sqrt(2.0)

# ---------------------------------------------------------------------------
# Fused Zero-Atomic Metal Kernels for SymEigenBasis & Involution Permutations
# ---------------------------------------------------------------------------

_TO_EIGEN_BOTH_SRC = """
    constexpr uint R = 8;
    uint k = thread_position_in_grid.x;
    uint r0 = thread_position_in_grid.y * R;
    uint N = x_shape[0];
    uint D = x_shape[1];
    uint dp = plus_a_shape[0];
    uint dm = minus_a_shape[0];
    uint r_end = min(N, r0 + R);

    if (k < dp) {
        int ia = plus_a[k];
        int ib = plus_b[k];
        float ca = x_plus_ca[k];
        float cb = x_plus_cb[k];
        for (uint r = r0; r < r_end; r++) {
            uint base = r * D;
            float xa = float(x[base + ia]);
            float xb = float(x[base + ib]);
            float v = (cb == 0.0f) ? (ca * xa) : (ca * (xa + ((cb > 0.0f) ? xb : -xb)));
            xp[r * dp + k] = T(v);
        }
    }
    if (k < dm) {
        int ia = minus_a[k];
        int ib = minus_b[k];
        float ca = x_minus_ca[k];
        float cb = x_minus_cb[k];
        for (uint r = r0; r < r_end; r++) {
            uint base = r * D;
            float xa = float(x[base + ia]);
            float xb = float(x[base + ib]);
            float v = (cb == 0.0f) ? (ca * xa) : (ca * (xa + ((cb > 0.0f) ? xb : -xb)));
            xm[r * dm + k] = T(v);
        }
    }
"""

_TO_EIGEN_PLUS_SRC = """
    constexpr uint R = 8;
    uint k = thread_position_in_grid.x;
    uint r0 = thread_position_in_grid.y * R;
    uint N = x_shape[0];
    uint D = x_shape[1];
    uint dp = plus_a_shape[0];
    uint r_end = min(N, r0 + R);

    if (k < dp) {
        int ia = plus_a[k];
        int ib = plus_b[k];
        float ca = x_plus_ca[k];
        float cb = x_plus_cb[k];
        for (uint r = r0; r < r_end; r++) {
            uint base = r * D;
            float xa = float(x[base + ia]);
            float xb = float(x[base + ib]);
            float v = (cb == 0.0f) ? (ca * xa) : (ca * (xa + ((cb > 0.0f) ? xb : -xb)));
            xp[r * dp + k] = T(v);
        }
    }
"""

_FROM_EIGEN_BOTH_SRC = """
    constexpr uint R = 8;
    uint i = thread_position_in_grid.x;
    uint r0 = thread_position_in_grid.y * R;
    uint N = xp_shape[0];
    uint D = rev_kp_shape[0];
    uint r_end = min(N, r0 + R);

    if (i < D) {
        uint dp = xp_shape[1];
        uint dm = xm_shape[1];
        int kp = rev_kp[i];
        int km = rev_km[i];
        float cp = rev_cp[i];
        float cm = rev_cm[i];
        for (uint r = r0; r < r_end; r++) {
            float v = cp * float(xp[r * dp + kp]) + cm * float(xm[r * dm + km]);
            out[r * D + i] = T(v);
        }
    }
"""

_FROM_EIGEN_PLUS_SRC = """
    constexpr uint R = 8;
    uint i = thread_position_in_grid.x;
    uint r0 = thread_position_in_grid.y * R;
    uint N = xp_shape[0];
    uint D = rev_kp_shape[0];
    uint r_end = min(N, r0 + R);

    if (i < D) {
        uint dp = xp_shape[1];
        int kp = rev_kp[i];
        float cp = rev_cp[i];
        for (uint r = r0; r < r_end; r++) {
            float v = cp * float(xp[r * dp + kp]);
            out[r * D + i] = T(v);
        }
    }
"""

_to_eigen_both_k = mx.fast.metal_kernel(
    name="mimicduo_sym_to_eigen_both",
    input_names=[
        "x",
        "plus_a",
        "plus_b",
        "x_plus_ca",
        "x_plus_cb",
        "minus_a",
        "minus_b",
        "x_minus_ca",
        "x_minus_cb",
    ],
    output_names=["xp", "xm"],
    source=_TO_EIGEN_BOTH_SRC,
)

_to_eigen_plus_k = mx.fast.metal_kernel(
    name="mimicduo_sym_to_eigen_plus",
    input_names=["x", "plus_a", "plus_b", "x_plus_ca", "x_plus_cb"],
    output_names=["xp"],
    source=_TO_EIGEN_PLUS_SRC,
)

_from_eigen_both_k = mx.fast.metal_kernel(
    name="mimicduo_sym_from_eigen_both",
    input_names=["xp", "xm", "rev_kp", "rev_km", "rev_cp", "rev_cm"],
    output_names=["out"],
    source=_FROM_EIGEN_BOTH_SRC,
)

_from_eigen_plus_k = mx.fast.metal_kernel(
    name="mimicduo_sym_from_eigen_plus",
    input_names=["xp", "rev_kp", "rev_cp"],
    output_names=["out"],
    source=_FROM_EIGEN_PLUS_SRC,
)


def sym_take_involution(x: mx.array, perm: mx.array) -> mx.array:
    """Gather along last axis by an involution ``perm`` (``P^T = P``) with zero-atomic VJP."""

    @mx.custom_function
    def _op(inp: mx.array) -> mx.array:
        return mx.take(inp, perm, axis=-1)

    @_op.vjp
    def _op_vjp(primals, cotangents, outputs):
        g = cotangents[0] if isinstance(cotangents, tuple) else cotangents
        return mx.take(g, perm, axis=-1)

    return _op(x)


def _check_involution(m: SymMap, name: str = "") -> SymMap:
    p = np.asarray(m[0], dtype=np.int64)
    s = np.asarray(m[1], dtype=np.float32)
    n = len(p)
    assert np.array_equal(p[p], np.arange(n, dtype=np.int64)), f"{name}: perm is not an involution"
    assert np.array_equal(s[p], s), f"{name}: sign is not symmetric under perm"
    assert np.all((s == 1.0) | (s == -1.0)), f"{name}: sign must be +-1"
    return p, s


def ident_map(n: int, sign: tuple[float, ...] | np.ndarray | None = None) -> SymMap:
    p = np.arange(n, dtype=np.int64)
    s = np.ones(n, dtype=np.float32) if sign is None else np.asarray(sign, dtype=np.float32)
    return _check_involution((p, s), "ident")


def swap_map(n: int) -> SymMap:
    assert n % 2 == 0, f"Hidden width must be even for Z2 symmetry, got {n}"
    p = (np.arange(n, dtype=np.int64) + n // 2) % n
    s = np.ones(n, dtype=np.float32)
    return _check_involution((p, s), "swap")


def cat_maps(*maps: SymMap) -> SymMap:
    ps, ss, off = [], [], 0
    for p, s in maps:
        p_arr = np.asarray(p, dtype=np.int64)
        s_arr = np.asarray(s, dtype=np.float32)
        ps.append(p_arr + off)
        ss.append(s_arr)
        off += len(p_arr)
    return _check_involution((np.concatenate(ps), np.concatenate(ss)), "cat")


def split_sym_map(sym_map: SymMap, split_idx: int) -> tuple[SymMap, SymMap]:
    """Split a block-diagonal SymMap ``[0:split_idx]`` and ``[split_idx:]`` into two valid involutions."""
    p = np.asarray(sym_map[0], dtype=np.int64)
    s = np.asarray(sym_map[1], dtype=np.float32)
    n = len(p)
    k = int(split_idx)
    assert 0 < k < n, f"split_idx={k} must satisfy 0 < split_idx < {n}"
    p_lo, s_lo = p[:k], s[:k]
    p_hi, s_hi = p[k:] - k, s[k:]
    assert int(p_lo.max()) < k and int(p_lo.min()) >= 0, f"SymMap crosses split boundary {k} (lower)"
    assert int(p_hi.min()) >= 0 and int(p_hi.max()) < (n - k), f"SymMap crosses split boundary {k} (upper)"
    return _check_involution((p_lo, s_lo), "split_lo"), _check_involution((p_hi, s_hi), "split_hi")


def _body_block_map(inner_signs: tuple[float, ...]) -> SymMap:
    k = len(inner_signs)
    perm, sign = [], []
    for b in range(len(BM_BODY_PERM)):
        pb = BM_BODY_PERM[b]
        for c in range(k):
            perm.append(pb * k + c)
            sign.append(inner_signs[c])
    return _check_involution((np.asarray(perm, dtype=np.int64), np.asarray(sign, dtype=np.float32)), "body")


# Primitive geometric mirror maps under M = diag(1, -1, 1)
PJ_MAP: SymMap = _check_involution(
    (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.asarray(G1_JOINT_SIGN, dtype=np.float32)), "PJ"
)
PJ_UNSIGNED_MAP: SymMap = _check_involution(
    (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.ones(29, dtype=np.float32)), "PJ_unsigned"
)
V3_MAP: SymMap = ident_map(3, (1.0, -1.0, 1.0))          # Polar 3D vector
W3_MAP: SymMap = ident_map(3, (-1.0, 1.0, -1.0))         # Axial / pseudovector (ang vel)
# Column-major first two columns of R: [R00, R10, R20, R01, R11, R21] under M R M
R6_COL_MAP: SymMap = ident_map(6, (1.0, -1.0, 1.0, -1.0, 1.0, -1.0))
ID1_MAP: SymMap = ident_map(1)

# Observation component maps matching MimicDuo task bit-for-bit
PROPRIO_MAP: SymMap = cat_maps(PJ_MAP, PJ_MAP, W3_MAP, V3_MAP, PJ_MAP)                # 93D
ANCHOR_REL_MAP: SymMap = cat_maps(V3_MAP, R6_COL_MAP)                                  # 9D
ANCHOR_ORI_MAP: SymMap = R6_COL_MAP                                                    # 6D
PROPRIO_ORI_MAP: SymMap = cat_maps(PROPRIO_MAP, R6_COL_MAP)                            # 99D
ROOT_ERR_MAP: SymMap = cat_maps(ID1_MAP, V3_MAP)                                       # 4D
GOAL_FRAME_MAP: SymMap = cat_maps(PJ_MAP, PJ_MAP, V3_MAP, W3_MAP, V3_MAP, ID1_MAP)    # 68D
GOAL_FRAME_73D_MAP: SymMap = cat_maps(V3_MAP, R6_COL_MAP, V3_MAP, W3_MAP, PJ_MAP, PJ_MAP)  # 73D
XI_MAP: SymMap = cat_maps(ID1_MAP, PJ_MAP, V3_MAP)                                     # 33D
MBERR_MAP: SymMap = cat_maps(
    _body_block_map((1.0, -1.0, 1.0)),                   # e_bpos [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0, -1.0, 1.0, -1.0)),  # e_bori [14, 6] = 84D
    _body_block_map((1.0, -1.0, 1.0)),                   # e_blin [14, 3] = 42D
    _body_block_map((-1.0, 1.0, -1.0)),                  # e_bang [14, 3] = 42D
    PJ_MAP,                                              # e_q    [29]    = 29D
)  # 239D

# Deployable local-pelvis 14-body FK decoder features (224D)
PI_BODY_MAP: SymMap = cat_maps(
    _body_block_map((1.0, -1.0, 1.0)),   # e_pos     [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0)),   # e_vel     [14, 3] = 42D
    _body_block_map((1.0,)),             # h_rob     [14]    = 14D
    _body_block_map((1.0,)),             # close_rob [14]    = 14D
    _body_block_map((1.0, -1.0, 1.0)),   # x_ref     [14, 3] = 42D
    _body_block_map((1.0, -1.0, 1.0)),   # v_ref     [14, 3] = 42D
    _body_block_map((1.0,)),             # h_ref     [14]    = 14D
    _body_block_map((1.0,)),             # close_ref [14]    = 14D
)  # 224D


def build_aobs_map(
    actor_obs_mode: str = "deployable",
    obs_hist: int = 10,
    goal_steps: int = 8,
    *,
    obs_ori_hist: bool = False,
    goal_rel_pos_full6d: bool = False,
    use_pi_body: bool = True,
) -> SymMap:
    """Build exact sagittal mirror map for actor observations.

    Default frozen paper recipe (deployable, obs_hist=10, goal_steps=8, use_pi_body=True):
        930 (proprio hist) + 6 (ori6) + 224 (pi_body) + 544 (future_ref) = 1,704-D.
    """
    hist_unit = PROPRIO_ORI_MAP if obs_ori_hist else PROPRIO_MAP
    goal_unit = GOAL_FRAME_73D_MAP if goal_rel_pos_full6d else GOAL_FRAME_MAP
    hist_maps = [hist_unit] * int(obs_hist)
    goal_maps = [goal_unit] * int(goal_steps)
    pi_maps = [PI_BODY_MAP] if use_pi_body else []
    if actor_obs_mode == "deployable":
        if obs_ori_hist:
            return cat_maps(*hist_maps, *pi_maps, *goal_maps)
        return cat_maps(*hist_maps, ANCHOR_ORI_MAP, *pi_maps, *goal_maps)
    return cat_maps(*hist_maps, ANCHOR_REL_MAP, ROOT_ERR_MAP, *pi_maps, *goal_maps)


build_obs_perm_sign = build_aobs_map


def build_cobs_map(
    goal_steps: int = 8,
    use_mberr: bool = True,
    *,
    goal_rel_pos_full6d: bool = False,
) -> SymMap:
    """Build exact sagittal mirror map for critic observations.

    Default frozen paper recipe (goal_steps=8, use_mberr=True):
        93 (prop) + 9 (anchor_rel) + 4 (root_err) + 239 (mberr) + 544 (future_ref) + 33 (DR) = 922-D.
    """
    goal_unit = GOAL_FRAME_73D_MAP if goal_rel_pos_full6d else GOAL_FRAME_MAP
    goal_maps = [goal_unit] * int(goal_steps)
    if use_mberr:
        return cat_maps(PROPRIO_MAP, ANCHOR_REL_MAP, ROOT_ERR_MAP, MBERR_MAP, *goal_maps, XI_MAP)
    return cat_maps(PROPRIO_MAP, ANCHOR_REL_MAP, ROOT_ERR_MAP, *goal_maps, XI_MAP)


def apply_sym_map(x: mx.array, sym_map: SymMap) -> mx.array:
    """Apply signed permutation ``P x`` along the last axis."""
    p = mx.array(sym_map[0], dtype=mx.int32)
    s = mx.array(sym_map[1], dtype=x.dtype)
    return mx.take(x, p, axis=-1) * s


class SymEigenBasis:
    """Orthonormal involution eigenbasis U = [U_+; U_-] for any Z2 SymMap.

    Properties:
      - U U^T = U^T U = I_D
      - P U_+^T = +U_+^T  (even eigenspace, dim d_plus = n_pairs + n_evens)
      - P U_-^T = -U_-^T  (odd eigenspace, dim d_minus = n_pairs + n_odds)
      - Fast O(D) branchless gather/butterfly forward (to_eigen) and inverse (from_eigen),
        100% compatible with mx.compile and mx.grad.
      - Exact dense <-> block-diagonal weight conversion for any pair (in_basis, out_basis).
    """

    def __init__(self, sym_map: SymMap):
        p, s = _check_involution(sym_map, "SymEigenBasis")
        d = len(p)

        pairs = [(i, int(p[i]), float(s[i])) for i in range(d) if i < p[i]]
        evens = [i for i in range(d) if p[i] == i and s[i] > 0.0]
        odds = [i for i in range(d) if p[i] == i and s[i] < 0.0]

        n_p = len(pairs)
        n_e = len(evens)
        n_o = len(odds)
        dp = n_p + n_e
        dm = n_p + n_o

        self.sym_map: SymMap = (p.copy(), s.copy())
        self.dim: int = int(d)
        self.n_pairs: int = int(n_p)
        self.n_evens: int = int(n_e)
        self.n_odds: int = int(n_o)
        self.d_plus: int = int(dp)
        self.d_minus: int = int(dm)

        # Detect pure swap_map(2M): p[i] = (i + M) % (2M), s = +1
        self.is_swap: bool = (
            d % 2 == 0
            and n_e == 0
            and n_o == 0
            and np.array_equal(p, (np.arange(d, dtype=np.int64) + d // 2) % d)
            and np.all(s == 1.0)
        )
        # Detect pure invariant ident_map(D): p[i] = i, s = +1
        self.is_ident_even: bool = (
            n_p == 0 and n_o == 0 and n_e == d
        )

        # Forward activation transform tables:
        #   x_p[k] = x_plus_ca[k] * x[plus_a[k]] + x_plus_cb[k] * x[plus_b[k]]
        #   x_m[k] = x_minus_ca[k] * x[minus_a[k]] + x_minus_cb[k] * x[minus_b[k]]
        plus_a = np.zeros(dp, dtype=np.int32)
        plus_b = np.zeros(dp, dtype=np.int32)
        x_plus_ca = np.zeros(dp, dtype=np.float32)
        x_plus_cb = np.zeros(dp, dtype=np.float32)

        minus_a = np.zeros(dm, dtype=np.int32)
        minus_b = np.zeros(dm, dtype=np.int32)
        x_minus_ca = np.zeros(dm, dtype=np.float32)
        x_minus_cb = np.zeros(dm, dtype=np.float32)

        # Reverse transform tables (for every original coordinate i in 0..D-1):
        #   x[i] = rev_cp[i] * x_p[rev_kp[i]] + rev_cm[i] * x_m[rev_km[i]]
        rev_kp = np.zeros(d, dtype=np.int32)
        rev_km = np.zeros(d, dtype=np.int32)
        rev_cp = np.zeros(d, dtype=np.float32)
        rev_cm = np.zeros(d, dtype=np.float32)

        c = _INV_SQRT2
        for k, (i, j, sg) in enumerate(pairs):
            plus_a[k] = i
            plus_b[k] = j
            x_plus_ca[k] = c
            x_plus_cb[k] = sg * c

            minus_a[k] = i
            minus_b[k] = j
            x_minus_ca[k] = c
            x_minus_cb[k] = -sg * c

            rev_kp[i] = k
            rev_km[i] = k
            rev_cp[i] = c
            rev_cm[i] = c

            rev_kp[j] = k
            rev_km[j] = k
            rev_cp[j] = sg * c
            rev_cm[j] = -sg * c

        for r, i in enumerate(evens):
            k = n_p + r
            plus_a[k] = i
            plus_b[k] = i
            x_plus_ca[k] = 1.0
            x_plus_cb[k] = 0.0

            rev_kp[i] = k
            rev_km[i] = 0
            rev_cp[i] = 1.0
            rev_cm[i] = 0.0

        for r, i in enumerate(odds):
            k = n_p + r
            minus_a[k] = i
            minus_b[k] = i
            x_minus_ca[k] = 1.0
            x_minus_cb[k] = 0.0

            rev_kp[i] = 0
            rev_km[i] = k
            rev_cp[i] = 0.0
            rev_cm[i] = 1.0

        self.plus_a_np = plus_a
        self.plus_b_np = plus_b
        self.x_plus_ca_np = x_plus_ca
        self.x_plus_cb_np = x_plus_cb

        self.minus_a_np = minus_a
        self.minus_b_np = minus_b
        self.x_minus_ca_np = x_minus_ca
        self.x_minus_cb_np = x_minus_cb

        self.rev_kp_np = rev_kp
        self.rev_km_np = rev_km
        self.rev_cp_np = rev_cp
        self.rev_cm_np = rev_cm

        # Pre-built MLX index/coefficient arrays for compiled forward/backward
        self.perm_mx = mx.array(p.astype(np.int32), dtype=mx.int32)
        self.sign_mx = mx.array(s, dtype=mx.float32)

        self.plus_a = mx.array(plus_a, dtype=mx.int32)
        self.plus_b = mx.array(plus_b, dtype=mx.int32)
        self.x_plus_ca = mx.array(x_plus_ca, dtype=mx.float32)
        self.x_plus_cb = mx.array(x_plus_cb, dtype=mx.float32)

        self.minus_a = mx.array(minus_a, dtype=mx.int32)
        self.minus_b = mx.array(minus_b, dtype=mx.int32)
        self.x_minus_ca = mx.array(x_minus_ca, dtype=mx.float32)
        self.x_minus_cb = mx.array(x_minus_cb, dtype=mx.float32)

        self.rev_kp = mx.array(rev_kp, dtype=mx.int32)
        self.rev_km = mx.array(rev_km, dtype=mx.int32)
        self.rev_cp = mx.array(rev_cp, dtype=mx.float32)
        self.rev_cm = mx.array(rev_cm, dtype=mx.float32)

        # Build zero-atomic custom_function ops bound to this basis once
        self._build_fast_ops()

    def _raw_to_eigen_both(self, x: mx.array) -> tuple[mx.array, mx.array]:
        dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.dim)
        n_rows = int(x2d.shape[0])
        if n_rows == 0:
            return (
                mx.zeros(orig_shape[:-1] + (self.d_plus,), dtype=dtype),
                mx.zeros(orig_shape[:-1] + (self.d_minus,), dtype=dtype),
            )
        if mx.default_device().type == mx.DeviceType.gpu and dtype in (mx.float32, mx.bfloat16, mx.float16):
            max_k = max(self.d_plus, self.d_minus)
            tgx = 128
            gx = ((max_k + tgx - 1) // tgx) * tgx
            gy = (n_rows + 7) // 8
            xp, xm = _to_eigen_both_k(
                inputs=[
                    x2d,
                    self.plus_a,
                    self.plus_b,
                    self.x_plus_ca,
                    self.x_plus_cb,
                    self.minus_a,
                    self.minus_b,
                    self.x_minus_ca,
                    self.x_minus_cb,
                ],
                template=[("T", dtype)],
                grid=(gx, gy, 1),
                threadgroup=(tgx, 1, 1),
                output_shapes=[(n_rows, self.d_plus), (n_rows, self.d_minus)],
                output_dtypes=[dtype, dtype],
            )
            return xp.reshape(orig_shape[:-1] + (self.d_plus,)), xm.reshape(orig_shape[:-1] + (self.d_minus,))

        ca_p = self.x_plus_ca.astype(dtype)
        cb_p = self.x_plus_cb.astype(dtype)
        xp = ca_p * mx.take(x, self.plus_a, axis=-1) + cb_p * mx.take(x, self.plus_b, axis=-1)
        ca_m = self.x_minus_ca.astype(dtype)
        cb_m = self.x_minus_cb.astype(dtype)
        xm = ca_m * mx.take(x, self.minus_a, axis=-1) + cb_m * mx.take(x, self.minus_b, axis=-1)
        return xp, xm

    def _raw_to_eigen_plus(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.dim)
        n_rows = int(x2d.shape[0])
        if n_rows == 0:
            return mx.zeros(orig_shape[:-1] + (self.d_plus,), dtype=dtype)
        if mx.default_device().type == mx.DeviceType.gpu and dtype in (mx.float32, mx.bfloat16, mx.float16):
            tgx = 128
            gx = ((self.d_plus + tgx - 1) // tgx) * tgx
            gy = (n_rows + 7) // 8
            (xp,) = _to_eigen_plus_k(
                inputs=[x2d, self.plus_a, self.plus_b, self.x_plus_ca, self.x_plus_cb],
                template=[("T", dtype)],
                grid=(gx, gy, 1),
                threadgroup=(tgx, 1, 1),
                output_shapes=[(n_rows, self.d_plus)],
                output_dtypes=[dtype],
            )
            return xp.reshape(orig_shape[:-1] + (self.d_plus,))

        ca_p = self.x_plus_ca.astype(dtype)
        cb_p = self.x_plus_cb.astype(dtype)
        return ca_p * mx.take(x, self.plus_a, axis=-1) + cb_p * mx.take(x, self.plus_b, axis=-1)

    def _raw_from_eigen_both(self, xp: mx.array, xm: mx.array) -> mx.array:
        dtype = xp.dtype
        if xm.dtype != dtype:
            xm = xm.astype(dtype)
        orig_shape = xp.shape
        xp2d = xp.reshape(-1, self.d_plus)
        xm2d = xm.reshape(-1, self.d_minus)
        n_rows = int(xp2d.shape[0])
        if n_rows == 0:
            return mx.zeros(orig_shape[:-1] + (self.dim,), dtype=dtype)
        if mx.default_device().type == mx.DeviceType.gpu and dtype in (mx.float32, mx.bfloat16, mx.float16):
            tgx = 128
            gx = ((self.dim + tgx - 1) // tgx) * tgx
            gy = (n_rows + 7) // 8
            (out,) = _from_eigen_both_k(
                inputs=[xp2d, xm2d, self.rev_kp, self.rev_km, self.rev_cp, self.rev_cm],
                template=[("T", dtype)],
                grid=(gx, gy, 1),
                threadgroup=(tgx, 1, 1),
                output_shapes=[(n_rows, self.dim)],
                output_dtypes=[dtype],
            )
            return out.reshape(orig_shape[:-1] + (self.dim,))

        cp = self.rev_cp.astype(dtype)
        cm = self.rev_cm.astype(dtype)
        return cp * mx.take(xp, self.rev_kp, axis=-1) + cm * mx.take(xm, self.rev_km, axis=-1)

    def _raw_from_eigen_plus(self, xp: mx.array) -> mx.array:
        dtype = xp.dtype
        orig_shape = xp.shape
        xp2d = xp.reshape(-1, self.d_plus)
        n_rows = int(xp2d.shape[0])
        if n_rows == 0:
            return mx.zeros(orig_shape[:-1] + (self.dim,), dtype=dtype)
        if mx.default_device().type == mx.DeviceType.gpu and dtype in (mx.float32, mx.bfloat16, mx.float16):
            tgx = 128
            gx = ((self.dim + tgx - 1) // tgx) * tgx
            gy = (n_rows + 7) // 8
            (out,) = _from_eigen_plus_k(
                inputs=[xp2d, self.rev_kp, self.rev_cp],
                template=[("T", dtype)],
                grid=(gx, gy, 1),
                threadgroup=(tgx, 1, 1),
                output_shapes=[(n_rows, self.dim)],
                output_dtypes=[dtype],
            )
            return out.reshape(orig_shape[:-1] + (self.dim,))

        cp = self.rev_cp.astype(dtype)
        return cp * mx.take(xp, self.rev_kp, axis=-1)

    def _build_fast_ops(self) -> None:
        basis = self

        @mx.custom_function
        def _to_both(x: mx.array) -> tuple[mx.array, mx.array]:
            return basis._raw_to_eigen_both(x)

        @_to_both.vjp
        def _to_both_vjp(primals, cotangents, outputs):
            gp, gm = cotangents
            x = primals[0] if isinstance(primals, tuple) else primals
            return basis._raw_from_eigen_both(gp.astype(x.dtype), gm.astype(x.dtype))

        @mx.custom_function
        def _to_plus(x: mx.array) -> mx.array:
            return basis._raw_to_eigen_plus(x)

        @_to_plus.vjp
        def _to_plus_vjp(primals, cotangents, outputs):
            gp = cotangents[0] if isinstance(cotangents, tuple) else cotangents
            x = primals[0] if isinstance(primals, tuple) else primals
            return basis._raw_from_eigen_plus(gp.astype(x.dtype))

        @mx.custom_function
        def _from_both(xp: mx.array, xm: mx.array) -> mx.array:
            return basis._raw_from_eigen_both(xp, xm)

        @_from_both.vjp
        def _from_both_vjp(primals, cotangents, outputs):
            g = cotangents[0] if isinstance(cotangents, tuple) else cotangents
            xp, xm = primals
            gp, gm = basis._raw_to_eigen_both(g.astype(xp.dtype))
            return (gp, gm.astype(xm.dtype))

        @mx.custom_function
        def _from_plus(xp: mx.array) -> mx.array:
            return basis._raw_from_eigen_plus(xp)

        @_from_plus.vjp
        def _from_plus_vjp(primals, cotangents, outputs):
            g = cotangents[0] if isinstance(cotangents, tuple) else cotangents
            xp = primals[0] if isinstance(primals, tuple) else primals
            return basis._raw_to_eigen_plus(g.astype(xp.dtype))

        self._to_both_fn = _to_both
        self._to_plus_fn = _to_plus
        self._from_both_fn = _from_both
        self._from_plus_fn = _from_plus

    def to_eigen(self, x: mx.array) -> tuple[mx.array, mx.array | None]:
        """Map primal tensor ``x[..., D]`` to eigenbasis ``(x_plus[..., d_+], x_minus[..., d_-])``."""
        dtype = x.dtype
        if self.is_swap:
            m = self.dim // 2
            x0 = x[..., :m]
            x1 = x[..., m:]
            c = mx.array(_INV_SQRT2, dtype=dtype)
            return c * (x0 + x1), c * (x0 - x1)
        if self.is_ident_even:
            return x, None
        if self.d_minus == 0:
            return self._to_plus_fn(x), None
        return self._to_both_fn(x)

    def from_eigen(self, xp: mx.array, xm: mx.array | None) -> mx.array:
        """Map eigenbasis ``(x_plus, x_minus)`` back to primal tensor ``x[..., D]``."""
        dtype = xp.dtype
        if self.is_swap:
            assert xm is not None
            c = mx.array(_INV_SQRT2, dtype=dtype)
            return mx.concatenate([c * (xp + xm), c * (xp - xm)], axis=-1)
        if self.is_ident_even:
            return xp
        if self.d_minus > 0 and xm is not None:
            return self._from_both_fn(xp, xm)
        return self._from_plus_fn(xp)

    def basis_matrices_np(self) -> tuple[np.ndarray, np.ndarray]:
        """Construct explicit numpy orthonormal basis matrices ``(U_plus [d_+, D], U_minus [d_-, D])``."""
        u_p = np.zeros((self.d_plus, self.dim), dtype=np.float32)
        u_m = np.zeros((self.d_minus, self.dim), dtype=np.float32)
        for k in range(self.d_plus):
            u_p[k, self.plus_a_np[k]] += self.x_plus_ca_np[k]
            u_p[k, self.plus_b_np[k]] += self.x_plus_cb_np[k]
        for k in range(self.d_minus):
            u_m[k, self.minus_a_np[k]] += self.x_minus_ca_np[k]
            u_m[k, self.minus_b_np[k]] += self.x_minus_cb_np[k]
        return u_p, u_m


def dense_weight_from_blocks(
    w_plus: np.ndarray,
    w_minus: np.ndarray | None,
    in_basis: SymEigenBasis,
    out_basis: SymEigenBasis,
) -> np.ndarray:
    """Reconstruct exact dense weight ``W = U_out,+^T W_+ U_in,+ + U_out,-^T W_- U_in,-``.

    Supports both 2D ``[d_out, d_in]`` and 3D ensemble ``[E, d_out, d_in]`` weights.
    """
    u_in_p, u_in_m = in_basis.basis_matrices_np()
    u_out_p, u_out_m = out_basis.basis_matrices_np()

    wp = np.asarray(w_plus, dtype=np.float32)
    if wp.ndim == 2:
        w_dense = (u_out_p.T @ wp) @ u_in_p
        if w_minus is not None and out_basis.d_minus > 0 and in_basis.d_minus > 0:
            wm = np.asarray(w_minus, dtype=np.float32)
            w_dense = w_dense + (u_out_m.T @ wm) @ u_in_m
        return w_dense.astype(np.float32)
    if wp.ndim == 3:
        e_num = wp.shape[0]
        out = np.empty((e_num, out_basis.dim, in_basis.dim), dtype=np.float32)
        wm = np.asarray(w_minus, dtype=np.float32) if w_minus is not None else None
        for e in range(e_num):
            w_e = (u_out_p.T @ wp[e]) @ u_in_p
            if wm is not None and out_basis.d_minus > 0 and in_basis.d_minus > 0:
                w_e = w_e + (u_out_m.T @ wm[e]) @ u_in_m
            out[e] = w_e
        return out
    raise ValueError(f"Unsupported w_plus ndim={wp.ndim}")


def blocks_from_dense_weight(
    w_dense: np.ndarray,
    in_basis: SymEigenBasis,
    out_basis: SymEigenBasis,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decompose a dense symmetric weight ``W`` into eigenblocks ``(W_+, W_-)``.

    Computes ``W_+ = U_out,+ W U_in,+^T`` and ``W_- = U_out,- W U_in,-^T``.
    Supports both 2D ``[out, in]`` and 3D ``[E, out, in]`` weights.
    """
    u_in_p, u_in_m = in_basis.basis_matrices_np()
    u_out_p, u_out_m = out_basis.basis_matrices_np()
    has_minus = out_basis.d_minus > 0 and in_basis.d_minus > 0

    w = np.asarray(w_dense, dtype=np.float32)
    if w.ndim == 2:
        wp = (u_out_p @ w) @ u_in_p.T
        wm = ((u_out_m @ w) @ u_in_m.T) if has_minus else None
        return wp.astype(np.float32), (wm.astype(np.float32) if wm is not None else None)
    if w.ndim == 3:
        e_num = w.shape[0]
        wp = np.empty((e_num, out_basis.d_plus, in_basis.d_plus), dtype=np.float32)
        wm = (
            np.empty((e_num, out_basis.d_minus, in_basis.d_minus), dtype=np.float32)
            if has_minus
            else None
        )
        for e in range(e_num):
            wp[e] = (u_out_p @ w[e]) @ u_in_p.T
            if wm is not None:
                wm[e] = (u_out_m @ w[e]) @ u_in_m.T
        return wp, wm
    raise ValueError(f"Unsupported w_dense ndim={w.ndim}")
