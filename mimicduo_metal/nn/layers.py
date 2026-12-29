"""Hyperspherical unit-norm layers & Z2 block-diagonal MLX primitives for MimicDuo-Metal.

All learnable parameters are stored in FP32 master precision while linear GEMMs run in
configurable ``compute_dtype`` (default ``mx.bfloat16``) and norms/log-probs run in FP32.
Every Z2-symmetric linear layer operates natively in the orthonormal Hadamard eigenbasis
``(W_+, W_-)`` for exact 2x FLOP reduction and exact dense weight export parity.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mimicduo_metal.nn.sym import (
    PJ_MAP,
    PJ_UNSIGNED_MAP,
    SymEigenBasis,
    SymMap,
    blocks_from_dense_weight,
    dense_weight_from_blocks,
    ident_map,
    swap_map,
    sym_take_involution,
)

_RENORM_EPS: float = 1e-8
_INV_SQRT2: float = math.sqrt(0.5)
_SQRT2: float = math.sqrt(2.0)
_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)


def _orthogonal_matrix_np(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Semi-orthogonal matrix with gain=1.0 matching torch.nn.init.orthogonal_."""
    flat_shape = (rows, cols)
    a = rng.standard_normal(flat_shape, dtype=np.float64)
    if rows < cols:
        a = a.T
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    ph = np.sign(d)
    ph[ph == 0.0] = 1.0
    q = q * ph[None, :]
    if rows < cols:
        q = q.T
    return q.astype(np.float32)


def _softplus(x: mx.array) -> mx.array:
    """Numerically stable softplus(x) = log(1 + exp(x))."""
    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


def safe_tanh_log_det_jacobian(x: mx.array) -> mx.array:
    """Stable C-infinity log|det J_tanh(x)| = 2 * (log 2 - x - softplus(-2x))."""
    return 2.0 * (_LOG_2 - x - _softplus(-2.0 * x))


def hybrid_squash_fwd(raw_a: mx.array, beta: float) -> tuple[mx.array, mx.array]:
    """Smooth odd bijection ``f_beta(u) = (1 - beta) * tanh(u) + beta * u`` and ``log|f_beta'(u)|``.

    - ``beta = 1.0`` (frozen paper recipe): exact identity ``u``, ``ldj = 0``.
    - ``beta = 0.0``: exact ``tanh(u)``, ``ldj = 2 * (log 2 - u - softplus(-2u))``.
    - ``0 < beta < 1``: smooth odd non-saturating bijection with overflow-free ``sech^2``.
    """
    b = float(beta)
    if not (0.0 <= b <= 1.0):
        raise ValueError(f"action_head_beta must be in [0, 1], got {b}")
    u = raw_a.astype(mx.float32)
    if b == 1.0:
        return u, mx.zeros_like(u)
    t = mx.tanh(u)
    if b == 0.0:
        return t, safe_tanh_log_det_jacobian(u)
    e = mx.exp(-2.0 * mx.abs(u))
    sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
    deriv = (1.0 - b) * sech2 + b
    act = (1.0 - b) * t + b * u
    ldj = mx.log(deriv)
    return act, ldj


# ---------------------------------------------------------------------------
# Fused Single-Pass Metal Kernels (RMSNorm+Eigen, SymUnitLayerNorm, SymPostRMSNorm)
# ---------------------------------------------------------------------------

_RMS_TO_EIGEN_FWD_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint B = x_shape[0];
    uint D = x_shape[1];
    uint E = w_eff_shape[0];
    uint dp = plus_a_shape[0];
    uint dm = minus_a_shape[0];
    uint dp_out = DP_OUT;
    uint dm_out = DM_OUT;
    float eps_v = eps_arr[0];

    threadgroup float xs[MAX_D];
    threadgroup float sh_sq[32];

    // 1. Load x[row, 0..D-1] once into threadgroup SRAM
    uint base = row * D;
    for (uint i = tid; i < D; i += tgp) {
        xs[i] = float(x[base + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Project to orthonormal eigenbasis (U_+ x, U_- x) in registers and sum ||U x||^2.
    //    By Parseval ||U x||^2 == ||x||^2, and because (U_+ Px)_k == (U_+ x)_k and
    //    (U_- Px)_k == -(U_- x)_k bit-for-bit, this RMS reduction is BIT-EXACT Z2-invariant!
    float rup[4];
    float rum[4];
    int rpa[4];
    int rma[4];
    float sq_sum = 0.0f;

    uint cp_cnt = 0;
    for (uint k = tid; k < dp; k += tgp) {
        int ia = plus_a[k];
        int ib = plus_b[k];
        float ca = x_plus_ca[k];
        float cb = x_plus_cb[k];
        float u = (cb == 0.0f) ? (ca * xs[ia]) : (ca * (xs[ia] + ((cb > 0.0f) ? xs[ib] : -xs[ib])));
        rup[cp_cnt] = u;
        rpa[cp_cnt] = ia;
        sq_sum += u * u;
        cp_cnt++;
    }
    uint cm_cnt = 0;
    for (uint k = tid; k < dm; k += tgp) {
        int ia = minus_a[k];
        int ib = minus_b[k];
        float ca = x_minus_ca[k];
        float cb = x_minus_cb[k];
        float u = (cb == 0.0f) ? (ca * xs[ia]) : (ca * (xs[ia] + ((cb > 0.0f) ? xs[ib] : -xs[ib])));
        rum[cm_cnt] = u;
        rma[cm_cnt] = ia;
        sq_sum += u * u;
        cm_cnt++;
    }

    float sg_sq = simd_sum(sq_sum);
    if (simd_lane == 0) sh_sq[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (simd_lane < num_simds) ? sh_sq[simd_lane] : 0.0f;
    tot_sq = simd_sum(tot_sq);
    float rrms = rsqrt(tot_sq / float(D) + eps_v);

    // 3. Scale by rrms * w_eff and write 8-aligned padded (xp, xm) once
    uint cp = 0;
    for (uint k = tid; k < dp_out; k += tgp) {
        if (k < dp) {
            float u_val = rup[cp] * rrms;
            int ia = rpa[cp];
            for (uint e = 0; e < E; e++) {
                float wv = w_eff[e * D + ia];
                xp[(e * B + row) * dp_out + k] = OUT_T(u_val * wv);
            }
            cp++;
        } else {
            for (uint e = 0; e < E; e++) {
                xp[(e * B + row) * dp_out + k] = OUT_T(0.0f);
            }
        }
    }
    uint cm = 0;
    for (uint k = tid; k < dm_out; k += tgp) {
        if (k < dm) {
            float u_val = rum[cm] * rrms;
            int ia = rma[cm];
            for (uint e = 0; e < E; e++) {
                float wv = w_eff[e * D + ia];
                xm[(e * B + row) * dm_out + k] = OUT_T(u_val * wv);
            }
            cm++;
        } else {
            for (uint e = 0; e < E; e++) {
                xm[(e * B + row) * dm_out + k] = OUT_T(0.0f);
            }
        }
    }
"""

_RMS_TO_EIGEN_BWD_SRC = """
    uint chunk_id = threadgroup_position_in_grid.x;
    uint n_chunks = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint B = x_shape[0];
    uint D = x_shape[1];
    uint E = w_eff_shape[0];
    uint dp = gyp_shape[1];
    uint dm = gym_shape[1];
    float eps_v = eps_arr[0];

    int rkp[8];
    int rkm[8];
    float rcp[8];
    float rcm[8];
    float rw0[8];
    float rw1[8];
    float dw0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dw1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint count = 0;
    for (uint i = tid; i < D; i += tgp) {
        rkp[count] = rev_kp[i];
        rkm[count] = rev_km[i];
        rcp[count] = rev_cp[i];
        rcm[count] = rev_cm[i];
        rw0[count] = w_eff[i];
        if (E > 1) rw1[count] = w_eff[D + i];
        count++;
    }

    threadgroup float sh_sq[32];
    threadgroup float sh_dot[32];

    uint rows_per_chunk = (B + n_chunks - 1) / n_chunks;
    uint r_start = chunk_id * rows_per_chunk;
    uint r_end = min(B, r_start + rows_per_chunk);

    for (uint r = r_start; r < r_end; r++) {
        uint base = r * D;
        float rx[8];
        float sq_sum = 0.0f;
        uint c = 0;
        for (uint i = tid; i < D; i += tgp) {
            float v = float(x[base + i]);
            rx[c] = v;
            sq_sum += v * v;
            c++;
        }

        float sg_sq = simd_sum(sq_sum);
        if (simd_lane == 0) sh_sq[simd_id] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (simd_lane < num_simds) ? sh_sq[simd_lane] : 0.0f;
        tot_sq = simd_sum(tot_sq);
        float rrms = rsqrt(tot_sq / float(D) + eps_v);

        float rgxu[8];
        float dot_sum = 0.0f;
        uint gp0_base = r * dp;
        uint gm0_base = r * dm;
        uint gp1_base = (B + r) * dp;
        uint gm1_base = (B + r) * dm;

        c = 0;
        for (uint i = tid; i < D; i += tgp) {
            float xu = rx[c] * rrms;
            rx[c] = xu;
            float gxn0 = rcp[c] * float(gyp[gp0_base + rkp[c]]) + rcm[c] * float(gym[gm0_base + rkm[c]]);
            dw0[c] += xu * gxn0;
            float gxu = rw0[c] * gxn0;
            if (E > 1) {
                float gxn1 = rcp[c] * float(gyp[gp1_base + rkp[c]]) + rcm[c] * float(gym[gm1_base + rkm[c]]);
                dw1[c] += xu * gxn1;
                gxu += rw1[c] * gxn1;
            }
            rgxu[c] = gxu;
            dot_sum += gxu * xu;
            c++;
        }

        float sg_dot = simd_sum(dot_sum);
        if (simd_lane == 0) sh_dot[simd_id] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dot = (simd_lane < num_simds) ? sh_dot[simd_lane] : 0.0f;
        float c_dot = simd_sum(tot_dot) / float(D);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c = 0;
        for (uint i = tid; i < D; i += tgp) {
            gx[base + i] = IN_T(rrms * (rgxu[c] - rx[c] * c_dot));
            c++;
        }
    }

    uint p0 = (chunk_id * E) * D;
    uint p1 = (chunk_id * E + 1) * D;
    uint c = 0;
    for (uint i = tid; i < D; i += tgp) {
        dw_part[p0 + i] = dw0[c];
        if (E > 1) dw_part[p1 + i] = dw1[c];
        c++;
    }
"""

_SYM_LN_FWD_SRC = """
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint M = zp_shape[1];
    uint E = w_shape[0];
    uint B_per_e = zp_shape[0] / E;
    uint e_idx = row / B_per_e;
    uint base = row * M;
    uint w_base = e_idx * M;
    float eps_v = eps_arr[0];

    // Parseval bit-exact Z2-invariant statistics directly in eigenbasis:
    //   x0 + x1 = sqrt(2) * zp  =>  sqrt(2) * mean = mean(zp)
    //   (x0 - mean)^2 + (x1 - mean)^2 = (zp - mean_p)^2 + zm^2
    // Under mirroring (zp -> +zp, zm -> -zm), mean_p and var are BIT-FOR-BIT IDENTICAL!
    float rvp[4];
    float rvm[4];
    float sum_p = 0.0f;
    uint count = 0;
    for (uint j = tid; j < M; j += tgp) {
        float vp = float(zp[base + j]);
        float vm = float(zm[base + j]);
        rvp[count] = vp;
        rvm[count] = vm;
        sum_p += vp;
        count++;
    }

    threadgroup float sh_mean[32];
    threadgroup float sh_var[32];

    float sg_sum = simd_sum(sum_p);
    if (simd_lane == 0) sh_mean[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_p = (simd_lane < num_simds) ? sh_mean[simd_lane] : 0.0f;
    total_p = simd_sum(total_p);
    float mean_p = total_p / float(M);

    float var_sum = 0.0f;
    for (uint c = 0; c < count; c++) {
        float dp = rvp[c] - mean_p;
        rvp[c] = dp;
        var_sum += dp * dp + rvm[c] * rvm[c];
    }

    float sg_var = simd_sum(var_sum);
    if (simd_lane == 0) sh_var[simd_id] = sg_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_var = (simd_lane < num_simds) ? sh_var[simd_lane] : 0.0f;
    total_var = simd_sum(total_var);
    float rstd = rsqrt(total_var / float(2 * M) + eps_v);

    uint c = 0;
    for (uint j = tid; j < M; j += tgp) {
        float xc0 = INV_SQRT2 * (rvp[c] + rvm[c]);
        float xc1 = INV_SQRT2 * (rvp[c] - rvm[c]);
        float wj = w[w_base + j];
        float bj = b[w_base + j];
        float u0 = xc0 * rstd * wj + bj;
        float u1 = xc1 * rstd * wj + bj;
        float a0 = ACT_SILU ? (u0 / (1.0f + exp(-u0))) : u0;
        float a1 = ACT_SILU ? (u1 / (1.0f + exp(-u1))) : u1;
        float out_p = INV_SQRT2 * (a0 + a1);
        float out_m = INV_SQRT2 * (a0 - a1);
        if (HAS_RES) {
            out_p += float(res_p[base + j]);
            out_m += float(res_m[base + j]);
        }
        yp[base + j] = OUT_T(out_p);
        ym[base + j] = OUT_T(out_m);
        c++;
    }
"""

_SYM_LN_BWD_SRC = """
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    uint chunk_id = threadgroup_position_in_grid.x;
    uint e_idx = threadgroup_position_in_grid.y;
    uint n_chunks = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint M = zp_shape[1];
    uint E = w_shape[0];
    uint B = zp_shape[0] / E;
    uint w_base = e_idx * M;
    float eps_v = eps_arr[0];

    float rw[4];
    float rb[4];
    float dw_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float db_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint count = 0;
    for (uint j = tid; j < M; j += tgp) {
        rw[count] = w[w_base + j];
        rb[count] = b[w_base + j];
        count++;
    }

    threadgroup float sh_mean[32];
    threadgroup float sh_var[32];
    threadgroup float sh_s1[32];
    threadgroup float sh_s2[32];

    uint rows_per_chunk = (B + n_chunks - 1) / n_chunks;
    uint r_start = chunk_id * rows_per_chunk;
    uint r_end = min(B, r_start + rows_per_chunk);

    for (uint r = r_start; r < r_end; r++) {
        uint row = e_idx * B + r;
        uint base = row * M;

        float rvp[4], rvm[4];
        float sum_p = 0.0f;
        uint c = 0;
        for (uint j = tid; j < M; j += tgp) {
            float vp = float(zp[base + j]);
            float vm = float(zm[base + j]);
            rvp[c] = vp;
            rvm[c] = vm;
            sum_p += vp;
            c++;
        }
        float sg_sum = simd_sum(sum_p);
        if (simd_lane == 0) sh_mean[simd_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_p = (simd_lane < num_simds) ? sh_mean[simd_lane] : 0.0f;
        total_p = simd_sum(total_p);
        float mean_p = total_p / float(M);

        float var_sum = 0.0f;
        for (uint ci = 0; ci < count; ci++) {
            float dp = rvp[ci] - mean_p;
            rvp[ci] = dp;
            var_sum += dp * dp + rvm[ci] * rvm[ci];
        }
        float sg_var = simd_sum(var_sum);
        if (simd_lane == 0) sh_var[simd_id] = sg_var;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_var = (simd_lane < num_simds) ? sh_var[simd_lane] : 0.0f;
        total_var = simd_sum(total_var);
        float rstd = rsqrt(total_var / float(2 * M) + eps_v);

        float rx0[4], rx1[4];
        float rgxh0[4], rgxh1[4];
        float s1 = 0.0f;
        float s2 = 0.0f;
        c = 0;
        for (uint j = tid; j < M; j += tgp) {
            float xh0 = INV_SQRT2 * (rvp[c] + rvm[c]) * rstd;
            float xh1 = INV_SQRT2 * (rvp[c] - rvm[c]) * rstd;
            rx0[c] = xh0;
            rx1[c] = xh1;
            float gp = float(gyp[base + j]);
            float gm = float(gym[base + j]);
            float ga0 = INV_SQRT2 * (gp + gm);
            float ga1 = INV_SQRT2 * (gp - gm);
            float gu0, gu1;
            if (ACT_SILU) {
                float u0 = xh0 * rw[c] + rb[c];
                float u1 = xh1 * rw[c] + rb[c];
                float sig0 = 1.0f / (1.0f + exp(-u0));
                float sig1 = 1.0f / (1.0f + exp(-u1));
                gu0 = ga0 * sig0 * (1.0f + u0 * (1.0f - sig0));
                gu1 = ga1 * sig1 * (1.0f + u1 * (1.0f - sig1));
            } else {
                gu0 = ga0;
                gu1 = ga1;
            }
            dw_acc[c] += gu0 * xh0 + gu1 * xh1;
            db_acc[c] += gu0 + gu1;
            float gxh0 = gu0 * rw[c];
            float gxh1 = gu1 * rw[c];
            rgxh0[c] = gxh0;
            rgxh1[c] = gxh1;
            s1 += (gxh0 + gxh1);
            s2 += (gxh0 * xh0 + gxh1 * xh1);
            c++;
        }

        float sg_s1 = simd_sum(s1);
        float sg_s2 = simd_sum(s2);
        if (simd_lane == 0) {
            sh_s1[simd_id] = sg_s1;
            sh_s2[simd_id] = sg_s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_s1 = (simd_lane < num_simds) ? sh_s1[simd_lane] : 0.0f;
        float tot_s2 = (simd_lane < num_simds) ? sh_s2[simd_lane] : 0.0f;
        float c1 = simd_sum(tot_s1) / float(2 * M);
        float c2 = simd_sum(tot_s2) / float(2 * M);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c = 0;
        for (uint j = tid; j < M; j += tgp) {
            float gx0 = rstd * (rgxh0[c] - c1 - rx0[c] * c2);
            float gx1 = rstd * (rgxh1[c] - c1 - rx1[c] * c2);
            gzp[base + j] = IN_T(INV_SQRT2 * (gx0 + gx1));
            gzm[base + j] = IN_T(INV_SQRT2 * (gx0 - gx1));
            c++;
        }
    }

    uint p_base = (chunk_id * E + e_idx) * M;
    uint c = 0;
    for (uint j = tid; j < M; j += tgp) {
        dw_part[p_base + j] = dw_acc[c];
        db_part[p_base + j] = db_acc[c];
        c++;
    }
"""

_SYM_POST_RMS_FWD_BOTH_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint M = hp_shape[1];
    uint E = w_shape[0];
    uint B_per_e = hp_shape[0] / E;
    uint e_idx = row / B_per_e;
    uint base = row * M;
    uint w_base = e_idx * M;
    float eps_v = eps_arr[0];

    float rhp[4];
    float rhm[4];
    float sq_sum = 0.0f;
    uint count = 0;
    for (uint j = tid; j < M; j += tgp) {
        float vp = float(hp[base + j]);
        float vm = float(hm[base + j]);
        rhp[count] = vp;
        rhm[count] = vm;
        sq_sum += vp * vp + vm * vm;
        count++;
    }

    threadgroup float sh_sq[32];
    float sg_sq = simd_sum(sq_sum);
    if (simd_lane == 0) sh_sq[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (simd_lane < num_simds) ? sh_sq[simd_lane] : 0.0f;
    tot_sq = simd_sum(tot_sq);
    float rrms = rsqrt(tot_sq / float(2 * M) + eps_v);

    uint c = 0;
    for (uint j = tid; j < M; j += tgp) {
        float scale = rrms * w[w_base + j];
        yp[base + j] = OUT_T(rhp[c] * scale);
        ym[base + j] = OUT_T(rhm[c] * scale);
        c++;
    }
"""

_SYM_POST_RMS_FWD_EVEN_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint M = hp_shape[1];
    uint E = w_shape[0];
    uint B_per_e = hp_shape[0] / E;
    uint e_idx = row / B_per_e;
    uint base = row * M;
    uint w_base = e_idx * M;
    float eps_v = eps_arr[0];

    float rhp[4];
    float sq_sum = 0.0f;
    uint count = 0;
    for (uint j = tid; j < M; j += tgp) {
        float vp = float(hp[base + j]);
        float vm = float(hm[base + j]);
        rhp[count] = vp;
        sq_sum += vp * vp + vm * vm;
        count++;
    }

    threadgroup float sh_sq[32];
    float sg_sq = simd_sum(sq_sum);
    if (simd_lane == 0) sh_sq[simd_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (simd_lane < num_simds) ? sh_sq[simd_lane] : 0.0f;
    tot_sq = simd_sum(tot_sq);
    float rrms = rsqrt(tot_sq / float(2 * M) + eps_v);

    uint c = 0;
    for (uint j = tid; j < M; j += tgp) {
        yp[base + j] = OUT_T(rhp[c] * (rrms * w[w_base + j]));
        c++;
    }
"""

_SYM_POST_RMS_BWD_SRC = """
    uint chunk_id = threadgroup_position_in_grid.x;
    uint e_idx = threadgroup_position_in_grid.y;
    uint n_chunks = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint tgp = threads_per_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint num_simds = (tgp + 31) / 32;

    uint M = hp_shape[1];
    uint E = w_shape[0];
    uint B = hp_shape[0] / E;
    uint w_base = e_idx * M;
    float eps_v = eps_arr[0];

    float rw[4];
    float dw_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint count = 0;
    for (uint j = tid; j < M; j += tgp) {
        rw[count] = w[w_base + j];
        count++;
    }

    threadgroup float sh_sq[32];
    threadgroup float sh_dot[32];

    uint rows_per_chunk = (B + n_chunks - 1) / n_chunks;
    uint r_start = chunk_id * rows_per_chunk;
    uint r_end = min(B, r_start + rows_per_chunk);

    for (uint r = r_start; r < r_end; r++) {
        uint row = e_idx * B + r;
        uint base = row * M;

        float rhp[4], rhm[4], rgp[4], rgm[4];
        float sq_sum = 0.0f;
        float dot_sum = 0.0f;
        uint c = 0;
        for (uint j = tid; j < M; j += tgp) {
            float vp = float(hp[base + j]);
            float vm = float(hm[base + j]);
            float gp = float(gyp[base + j]);
            float gm = EVEN_ONLY ? 0.0f : float(gym[base + j]);
            rhp[c] = vp;
            rhm[c] = vm;
            rgp[c] = gp;
            rgm[c] = gm;
            sq_sum += vp * vp + vm * vm;
            dot_sum += rw[c] * (gp * vp + gm * vm);
            c++;
        }

        float sg_sq = simd_sum(sq_sum);
        float sg_dot = simd_sum(dot_sum);
        if (simd_lane == 0) {
            sh_sq[simd_id] = sg_sq;
            sh_dot[simd_id] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (simd_lane < num_simds) ? sh_sq[simd_lane] : 0.0f;
        float tot_dot = (simd_lane < num_simds) ? sh_dot[simd_lane] : 0.0f;
        tot_sq = simd_sum(tot_sq);
        tot_dot = simd_sum(tot_dot);
        float rrms = rsqrt(tot_sq / float(2 * M) + eps_v);
        float c_dot = rrms * rrms * (tot_dot / float(2 * M));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c = 0;
        for (uint j = tid; j < M; j += tgp) {
            dw_acc[c] += rrms * (rgp[c] * rhp[c] + rgm[c] * rhm[c]);
            ghp[base + j] = IN_T(rrms * (rgp[c] * rw[c] - rhp[c] * c_dot));
            ghm[base + j] = IN_T(rrms * (rgm[c] * rw[c] - rhm[c] * c_dot));
            c++;
        }
    }

    uint p_base = (chunk_id * E + e_idx) * M;
    uint c = 0;
    for (uint j = tid; j < M; j += tgp) {
        dw_part[p_base + j] = dw_acc[c];
        c++;
    }
"""

_rms_to_eig_fwd_k = mx.fast.metal_kernel(
    name="mimicduo_rms_to_eigen_fwd",
    input_names=[
        "x",
        "w_eff",
        "eps_arr",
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
    source=_RMS_TO_EIGEN_FWD_SRC,
)

_rms_to_eig_bwd_k = mx.fast.metal_kernel(
    name="mimicduo_rms_to_eigen_bwd",
    input_names=["x", "w_eff", "eps_arr", "gyp", "gym", "rev_kp", "rev_km", "rev_cp", "rev_cm"],
    output_names=["gx", "dw_part"],
    source=_RMS_TO_EIGEN_BWD_SRC,
)

_sym_ln_fwd_nores_k = mx.fast.metal_kernel(
    name="mimicduo_sym_ln_fwd_nores",
    input_names=["zp", "zm", "w", "b", "eps_arr"],
    output_names=["yp", "ym"],
    source=_SYM_LN_FWD_SRC.replace("HAS_RES", "false")
    .replace("res_p[base + j]", "0.0f")
    .replace("res_m[base + j]", "0.0f"),
)

_sym_ln_fwd_res_k = mx.fast.metal_kernel(
    name="mimicduo_sym_ln_fwd_res",
    input_names=["zp", "zm", "w", "b", "eps_arr", "res_p", "res_m"],
    output_names=["yp", "ym"],
    source=_SYM_LN_FWD_SRC.replace("HAS_RES", "true"),
)

_sym_ln_bwd_k = mx.fast.metal_kernel(
    name="mimicduo_sym_ln_bwd",
    input_names=["zp", "zm", "w", "b", "eps_arr", "gyp", "gym"],
    output_names=["gzp", "gzm", "dw_part", "db_part"],
    source=_SYM_LN_BWD_SRC,
)

_sym_post_rms_fwd_both_k = mx.fast.metal_kernel(
    name="mimicduo_sym_post_rms_fwd_both",
    input_names=["hp", "hm", "w", "eps_arr"],
    output_names=["yp", "ym"],
    source=_SYM_POST_RMS_FWD_BOTH_SRC,
)

_sym_post_rms_fwd_even_k = mx.fast.metal_kernel(
    name="mimicduo_sym_post_rms_fwd_even",
    input_names=["hp", "hm", "w", "eps_arr"],
    output_names=["yp"],
    source=_SYM_POST_RMS_FWD_EVEN_SRC,
)

_sym_post_rms_bwd_both_k = mx.fast.metal_kernel(
    name="mimicduo_sym_post_rms_bwd_both",
    input_names=["hp", "hm", "w", "eps_arr", "gyp", "gym"],
    output_names=["ghp", "ghm", "dw_part"],
    source=_SYM_POST_RMS_BWD_SRC.replace("EVEN_ONLY", "false"),
)

_sym_post_rms_bwd_even_k = mx.fast.metal_kernel(
    name="mimicduo_sym_post_rms_bwd_even",
    input_names=["hp", "hm", "w", "eps_arr", "gyp"],
    output_names=["ghp", "ghm", "dw_part"],
    source=_SYM_POST_RMS_BWD_SRC.replace("EVEN_ONLY", "true").replace("gym[base + j]", "0.0f"),
)


def _select_tgp(m_dim: int) -> int:
    if m_dim <= 256:
        return max(32, ((m_dim + 31) // 32) * 32)
    return 256


_WCAT_KERNEL_CACHE: dict[int, Any] = {}
_CAT_KERNEL_CACHE: dict[int, Any] = {}


def _get_wcat_kernel(h: int) -> Any:
    k = _WCAT_KERNEL_CACHE.get(h)
    if k is not None:
        return k
    in_names = [f"x{i}" for i in range(h)] + ["w"]
    cases = "\n".join(f"        case {i}: p = x{i}; break;" for i in range(h))
    src = f"""
        uint base = thread_position_in_grid.x * 4u;
        uint k = thread_position_in_grid.y;
        uint n_elem = x0_shape[0] * x0_shape[1];
        if (base >= n_elem || k >= {h}u) return;
        const device T* p = x0;
        switch (k) {{
{cases}
        }}
        float wk = w[k];
        uint out_base = k * n_elem + base;
        if (base + 3u < n_elem) {{
            out[out_base + 0u] = T(float(p[base + 0u]) * wk);
            out[out_base + 1u] = T(float(p[base + 1u]) * wk);
            out[out_base + 2u] = T(float(p[base + 2u]) * wk);
            out[out_base + 3u] = T(float(p[base + 3u]) * wk);
        }} else {{
            for (uint j = 0u; j < 4u && base + j < n_elem; j++) {{
                out[out_base + j] = T(float(p[base + j]) * wk);
            }}
        }}
    """
    k = mx.fast.metal_kernel(
        name=f"mimicduo_wcat4_{h}",
        input_names=in_names,
        output_names=["out"],
        source=src,
    )
    _WCAT_KERNEL_CACHE[h] = k
    return k


def _get_cat_kernel(h: int) -> Any:
    k = _CAT_KERNEL_CACHE.get(h)
    if k is not None:
        return k
    in_names = [f"x{i}" for i in range(h)]
    cases = "\n".join(f"        case {i}: p = x{i}; break;" for i in range(h))
    src = f"""
        uint base = thread_position_in_grid.x * 4u;
        uint k = thread_position_in_grid.y;
        uint n_elem = x0_shape[0] * x0_shape[1];
        if (base >= n_elem || k >= {h}u) return;
        const device T* p = x0;
        switch (k) {{
{cases}
        }}
        uint out_base = k * n_elem + base;
        if (base + 3u < n_elem) {{
            out[out_base + 0u] = p[base + 0u];
            out[out_base + 1u] = p[base + 1u];
            out[out_base + 2u] = p[base + 2u];
            out[out_base + 3u] = p[base + 3u];
        }} else {{
            for (uint j = 0u; j < 4u && base + j < n_elem; j++) {{
                out[out_base + j] = p[base + j];
            }}
        }}
    """
    k = mx.fast.metal_kernel(
        name=f"mimicduo_cat4_{h}",
        input_names=in_names,
        output_names=["out"],
        source=src,
    )
    _CAT_KERNEL_CACHE[h] = k
    return k


def fused_concat_2d(xs: list[mx.array], *, dtype: mx.Dtype) -> mx.array:
    """Fast single-pass 2D concatenation along axis 0 for ``H`` equal-shape tensors."""
    h = len(xs)
    d = int(xs[0].shape[-1])
    if h == 1:
        return xs[0].reshape(-1, d).astype(dtype)
    xs2 = [t.reshape(-1, d).astype(dtype) for t in xs]
    rows = int(xs2[0].shape[0])
    n_elem = rows * d
    if (
        2 <= h <= 24
        and n_elem > 0
        and mx.default_device().type == mx.DeviceType.gpu
        and dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        gx = (((n_elem + 3) // 4) + 255) // 256 * 256
        (out,) = _get_cat_kernel(h)(
            inputs=xs2,
            template=[("T", dtype)],
            grid=(gx, h, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(h * rows, d)],
            output_dtypes=[dtype],
        )
        return out
    return mx.concatenate(xs2, axis=0)


def fused_weighted_concat_2d(xs: list[mx.array], w_f32: mx.array, *, dtype: mx.Dtype) -> mx.array:
    """Fast single-pass weighted 2D concatenation ``cat_k (w_k * xs[k])`` with zero extra DRAM pass."""
    h = len(xs)
    d = int(xs[0].shape[-1])
    if h == 1:
        return (xs[0].reshape(-1, d).astype(mx.float32) * w_f32[0]).astype(dtype)
    xs2 = [t.reshape(-1, d).astype(dtype) for t in xs]
    rows = int(xs2[0].shape[0])
    n_elem = rows * d
    if (
        2 <= h <= 24
        and n_elem > 0
        and mx.default_device().type == mx.DeviceType.gpu
        and dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        gx = (((n_elem + 3) // 4) + 255) // 256 * 256
        (out,) = _get_wcat_kernel(h)(
            inputs=[*xs2, w_f32],
            template=[("T", dtype)],
            grid=(gx, h, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(h * rows, d)],
            output_dtypes=[dtype],
        )
        return out
    return (mx.stack(xs2, axis=0).astype(mx.float32) * w_f32[:, None, None]).astype(dtype).reshape(h * rows, d)


# ---------------------------------------------------------------------------
# Primal Input / Standard Unit-Norm Layers
# ---------------------------------------------------------------------------


class UnitRMSNorm(nn.Module):
    """FP32-stats RMSNorm with unit-length scale vector and optional unsigned Z2 symmetry."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        sym_map: SymMap | None = None,
        num_ensemble: int = 0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.num_ensemble = int(num_ensemble)
        self._eps_arr = mx.array([self.eps], dtype=mx.float32)
        self._sym_perm: mx.array | None = (
            mx.array(np.asarray(sym_map[0], dtype=np.int32), dtype=mx.int32)
            if sym_map is not None
            else None
        )
        shape = (self.num_ensemble, self.dim) if self.num_ensemble > 0 else (self.dim,)
        self.weight = mx.ones(shape, dtype=mx.float32)
        self._fused_eigen_cache: dict[tuple[int, mx.Dtype, bool], Any] = {}

    def _effective_weight(self) -> mx.array:
        w = self.weight
        if self._sym_perm is not None:
            w = 0.5 * (w + sym_take_involution(w, self._sym_perm))
        return w

    def _can_fuse_eigen(self, x: mx.array, basis: SymEigenBasis, out_dtype: mx.Dtype) -> bool:
        return (
            mx.default_device().type == mx.DeviceType.gpu
            and not basis.is_swap
            and not basis.is_ident_even
            and basis.d_minus > 0
            and basis.dim <= 2048
            and basis.d_plus <= 1024
            and basis.d_minus <= 1024
            and self.num_ensemble <= 2
            and (self.num_ensemble == 0 or x.ndim == 2)
            and out_dtype in (mx.float32, mx.bfloat16, mx.float16)
            and x.dtype in (mx.float32, mx.bfloat16, mx.float16)
        )

    def _fused_eigen_bwd_gpu(
        self,
        x: mx.array,
        w_eff: mx.array,
        basis: SymEigenBasis,
        gyp: mx.array,
        gym: mx.array,
    ) -> tuple[mx.array, mx.array]:
        d_dim = basis.dim
        e_eff = max(self.num_ensemble, 1)
        orig_shape = x.shape
        x2d = x.reshape(-1, d_dim)
        b_rows = int(x2d.shape[0])
        if b_rows == 0:
            return mx.zeros_like(x), mx.zeros_like(w_eff)
        w2d = w_eff.reshape(e_eff, d_dim)
        dp_in = int(gyp.shape[-1])
        dm_in = int(gym.shape[-1])
        gyp2 = gyp.reshape(e_eff * b_rows, dp_in)
        gym2 = gym.reshape(e_eff * b_rows, dm_in)
        max_chunks = 512 if (e_eff == 1 and b_rows >= 8192) else 128
        n_chunks = min(b_rows, max_chunks)
        tgp = 256
        gx, dw_part = _rms_to_eig_bwd_k(
            inputs=[
                x2d,
                w2d,
                self._eps_arr,
                gyp2,
                gym2,
                basis.rev_kp,
                basis.rev_km,
                basis.rev_cp,
                basis.rev_cm,
            ],
            template=[("IN_T", x.dtype)],
            grid=(n_chunks * tgp, 1, 1),
            threadgroup=(tgp, 1, 1),
            output_shapes=[(b_rows, d_dim), (n_chunks, e_eff, d_dim)],
            output_dtypes=[x.dtype, mx.float32],
        )
        dw = mx.sum(dw_part, axis=0).reshape(w_eff.shape)
        return gx.reshape(orig_shape), dw

    def _get_fused_eigen_op(self, basis: SymEigenBasis, out_dtype: mx.Dtype, pad_to_8: bool) -> Any:
        key = (id(basis), out_dtype, pad_to_8)
        fn = self._fused_eigen_cache.get(key)
        if fn is not None:
            return fn

        d_dim = basis.dim
        dp = basis.d_plus
        dm = basis.d_minus
        dp_out = ((dp + 7) // 8) * 8 if pad_to_8 else dp
        dm_out = ((dm + 7) // 8) * 8 if pad_to_8 else dm
        num_e = self.num_ensemble
        e_eff = max(num_e, 1)
        max_d = ((d_dim + 31) // 32) * 32
        eps_arr = self._eps_arr
        owner = self

        @mx.custom_function
        def _op(x: mx.array, w_eff: mx.array) -> tuple[mx.array, mx.array]:
            orig_shape = x.shape
            x2d = x.reshape(-1, d_dim)
            b_rows = int(x2d.shape[0])
            if b_rows == 0:
                sh_p = (e_eff, 0, dp_out) if num_e > 0 else orig_shape[:-1] + (dp_out,)
                sh_m = (e_eff, 0, dm_out) if num_e > 0 else orig_shape[:-1] + (dm_out,)
                return mx.zeros(sh_p, dtype=out_dtype), mx.zeros(sh_m, dtype=out_dtype)
            w2d = w_eff.reshape(e_eff, d_dim)
            tgp = 256
            xp, xm = _rms_to_eig_fwd_k(
                inputs=[
                    x2d,
                    w2d,
                    eps_arr,
                    basis.plus_a,
                    basis.plus_b,
                    basis.x_plus_ca,
                    basis.x_plus_cb,
                    basis.minus_a,
                    basis.minus_b,
                    basis.x_minus_ca,
                    basis.x_minus_cb,
                ],
                template=[("OUT_T", out_dtype), ("MAX_D", max_d), ("DP_OUT", dp_out), ("DM_OUT", dm_out)],
                grid=(b_rows * tgp, 1, 1),
                threadgroup=(tgp, 1, 1),
                output_shapes=[(e_eff * b_rows, dp_out), (e_eff * b_rows, dm_out)],
                output_dtypes=[out_dtype, out_dtype],
            )
            if num_e > 0:
                return xp.reshape(e_eff, b_rows, dp_out), xm.reshape(e_eff, b_rows, dm_out)
            return xp.reshape(orig_shape[:-1] + (dp_out,)), xm.reshape(orig_shape[:-1] + (dm_out,))

        @_op.vjp
        def _op_vjp(primals, cotangents, outputs):
            x, w_eff = primals
            gyp, gym = cotangents
            return owner._fused_eigen_bwd_gpu(x, w_eff, basis, gyp, gym)

        self._fused_eigen_cache[key] = _op
        return _op

    def fused_rmsnorm_to_eigen(
        self,
        x: mx.array,
        basis: SymEigenBasis,
        *,
        compute_dtype: mx.Dtype | None = None,
        pad_to_8: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Single-pass fused ``UnitRMSNorm`` + ``SymEigenBasis.to_eigen`` (zero atomic VJP).

        Eliminates redundant 2x normalization & 2x gather across ensemble critics when ``x`` is 2D.
        When ``pad_to_8=True``, zero-pads output columns to a multiple of 8 directly in-kernel
        so downstream ``UnitLinear`` avoids copying ``x`` for Metal 8-aligned K matmul.
        """
        out_dtype = x.dtype if compute_dtype is None else compute_dtype
        if self._can_fuse_eigen(x, basis, out_dtype):
            w_eff = self._effective_weight()
            op = self._get_fused_eigen_op(basis, out_dtype, pad_to_8)
            return op(x, w_eff)
        x_n = self(x, compute_dtype=out_dtype)
        return basis.to_eigen(x_n)

    def fused_rmsnorm_to_eigen_bwd(
        self,
        x: mx.array,
        basis: SymEigenBasis,
        gyp: mx.array,
        gym: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Direct zero-recomputation backward for ``fused_rmsnorm_to_eigen``.

        Returns ``(gx, dw)`` where ``dw`` is the gradient w.r.t. ``self.weight`` (including the
        involution symmetrization Jacobian when ``sym_map`` was provided). Accepts either padded
        or unpadded ``(gyp, gym)`` directly.
        """
        if gym is not None and self._can_fuse_eigen(x, basis, gyp.dtype):
            w_eff = self._effective_weight()
            gx, dw_eff = self._fused_eigen_bwd_gpu(x, w_eff, basis, gyp, gym)
            if self._sym_perm is not None:
                dw = 0.5 * (dw_eff + mx.take(dw_eff, self._sym_perm, axis=-1))
            else:
                dw = dw_eff
            return gx, dw

        # Exact fallback for CPU / non-fusible shapes
        out_dtype = gyp.dtype
        dp = basis.d_plus
        dm = basis.d_minus
        gyp_u = gyp[..., :dp] if int(gyp.shape[-1]) > dp else gyp
        gym_u = (gym[..., :dm] if (gym is not None and int(gym.shape[-1]) > dm) else gym)

        if gym_u is not None and dm > 0:
            def _fn_both(xi: mx.array, wi: mx.array) -> tuple[mx.array, mx.array]:
                w_e = 0.5 * (wi + mx.take(wi, self._sym_perm, axis=-1)) if self._sym_perm is not None else wi
                xf = xi.astype(mx.float32)
                if self.num_ensemble == 0:
                    xn = mx.fast.rms_norm(xf, w_e, self.eps).astype(out_dtype)
                else:
                    xu = mx.fast.rms_norm(xf, None, self.eps)
                    xn = (xu[None, :, :] * w_e[:, None, :] if xu.ndim == 2 else xu * w_e[:, None, :]).astype(out_dtype)
                yp, ym = basis.to_eigen(xn)
                assert ym is not None
                return yp, ym

            _, (gx, dw) = mx.vjp(_fn_both, [x, self.weight], [gyp_u, gym_u])
            return gx, dw

        def _fn_plus(xi: mx.array, wi: mx.array) -> mx.array:
            w_e = 0.5 * (wi + mx.take(wi, self._sym_perm, axis=-1)) if self._sym_perm is not None else wi
            xf = xi.astype(mx.float32)
            if self.num_ensemble == 0:
                xn = mx.fast.rms_norm(xf, w_e, self.eps).astype(out_dtype)
            else:
                xu = mx.fast.rms_norm(xf, None, self.eps)
                xn = (xu[None, :, :] * w_e[:, None, :] if xu.ndim == 2 else xu * w_e[:, None, :]).astype(out_dtype)
            yp, _ = basis.to_eigen(xn)
            return yp

        _, (gx, dw) = mx.vjp(_fn_plus, [x, self.weight], [gyp_u])
        return gx, dw

    def __call__(self, x: mx.array, *, compute_dtype: mx.Dtype | None = None) -> mx.array:
        out_dtype = x.dtype if compute_dtype is None else compute_dtype
        xf = x.astype(mx.float32)
        w = self._effective_weight()
        if self.num_ensemble == 0:
            out = mx.fast.rms_norm(xf, w, self.eps)
            return out.astype(out_dtype)
        # Ensemble path: compute unit RMS norm ONCE on [B, D] before broadcasting across E!
        x_unit = mx.fast.rms_norm(xf, None, self.eps)
        if x_unit.ndim == 2:
            out = x_unit[None, :, :] * w[:, None, :]
        else:
            out = x_unit * w[:, None, :]
        return out.astype(out_dtype)

    def export_dense_weight(self) -> np.ndarray:
        return np.array(self._effective_weight(), dtype=np.float32)


class UnitLayerNorm(nn.Module):
    """Primal FP32-stats LayerNorm with joint affine (weight, bias) renormalization."""

    def __init__(self, dim: int, *, eps: float = 1e-5, num_ensemble: int = 0):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.num_ensemble = int(num_ensemble)
        shape = (self.num_ensemble, self.dim) if self.num_ensemble > 0 else (self.dim,)
        self.weight = mx.ones(shape, dtype=mx.float32)
        self.bias = mx.zeros(shape, dtype=mx.float32)

    def __call__(self, x: mx.array, *, compute_dtype: mx.Dtype | None = None) -> mx.array:
        out_dtype = x.dtype if compute_dtype is None else compute_dtype
        xf = x.astype(mx.float32)
        if self.num_ensemble == 0:
            out = mx.fast.layer_norm(xf, self.weight, self.bias, self.eps)
            return out.astype(out_dtype)
        x_unit = mx.fast.layer_norm(xf, None, None, self.eps)
        out = x_unit * self.weight[:, None, :] + self.bias[:, None, :]
        return out.astype(out_dtype)


# ---------------------------------------------------------------------------
# Z2 Hadamard-Basis Unit-Norm Layers (Exact Butterfly + Joint Affine Renorm)
# ---------------------------------------------------------------------------


class SymUnitLayerNorm(nn.Module):
    """Exact UnitLayerNorm (+ optional SiLU + optional residual) operating in Hadamard eigenbasis.

    Represents dense symmetric ``weight = [w, w]`` and ``bias = [b, b]`` of width ``2M``
    with half-width FP32 parameters ``weight, bias`` of width ``M = dim // 2``.
    """

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-5,
        act_silu: bool = True,
        num_ensemble: int = 0,
    ):
        super().__init__()
        assert dim % 2 == 0, f"SymUnitLayerNorm requires even dim, got {dim}"
        self.dim = int(dim)
        self.half_dim = int(dim // 2)
        self.eps = float(eps)
        self.act_silu = bool(act_silu)
        self.num_ensemble = int(num_ensemble)
        self._eps_arr = mx.array([self.eps], dtype=mx.float32)
        shape = (self.num_ensemble, self.half_dim) if self.num_ensemble > 0 else (self.half_dim,)
        self.weight = mx.ones(shape, dtype=mx.float32)
        self.bias = mx.zeros(shape, dtype=mx.float32)
        self._fast_op_cache: dict[tuple[mx.Dtype, bool], Any] = {}

    def _bwd_gpu(
        self,
        zp: mx.array,
        zm: mx.array,
        w: mx.array,
        b: mx.array,
        gyp: mx.array,
        gym: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        m_dim = self.half_dim
        e_eff = max(self.num_ensemble, 1)
        tgp = _select_tgp(m_dim)
        orig_shape = zp.shape
        zp2 = zp.reshape(-1, m_dim)
        zm2 = zm.reshape(-1, m_dim)
        n_rows = int(zp2.shape[0])
        if n_rows == 0:
            return mx.zeros_like(zp), mx.zeros_like(zm), mx.zeros_like(w), mx.zeros_like(b)
        w2 = w.reshape(e_eff, m_dim)
        b2 = b.reshape(e_eff, m_dim)
        gyp2 = gyp.reshape(-1, m_dim)
        gym2 = gym.reshape(-1, m_dim)
        b_per_e = n_rows // e_eff
        max_chunks = 512 if (e_eff == 1 and b_per_e >= 8192) else 128
        n_chunks = min(b_per_e, max_chunks)
        in_dtype = zp.dtype
        gzp, gzm, dw_part, db_part = _sym_ln_bwd_k(
            inputs=[zp2, zm2, w2, b2, self._eps_arr, gyp2, gym2],
            template=[("IN_T", in_dtype), ("ACT_SILU", self.act_silu)],
            grid=(n_chunks * tgp, e_eff, 1),
            threadgroup=(tgp, 1, 1),
            output_shapes=[(n_rows, m_dim), (n_rows, m_dim), (n_chunks, e_eff, m_dim), (n_chunks, e_eff, m_dim)],
            output_dtypes=[in_dtype, in_dtype, mx.float32, mx.float32],
        )
        dw = mx.sum(dw_part, axis=0).reshape(w.shape)
        db = mx.sum(db_part, axis=0).reshape(b.shape)
        return gzp.reshape(orig_shape), gzm.reshape(orig_shape).astype(zm.dtype), dw, db

    def backward(
        self,
        zp: mx.array,
        zm: mx.array,
        gyp: mx.array,
        gym: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Direct zero-recomputation backward returning ``(gzp, gzm, dw, db)``."""
        can_use_metal = (
            mx.default_device().type == mx.DeviceType.gpu
            and self.half_dim <= 1024
            and zp.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and gyp.dtype in (mx.float32, mx.bfloat16, mx.float16)
        )
        if can_use_metal:
            return self._bwd_gpu(zp, zm, self.weight, self.bias, gyp, gym)

        out_dtype = gyp.dtype

        def _fn(a: mx.array, b_in: mx.array, ww: mx.array, bb: mx.array) -> tuple[mx.array, mx.array]:
            zpf = a.astype(mx.float32)
            zmf = b_in.astype(mx.float32)
            x0 = _INV_SQRT2 * (zpf + zmf)
            x1 = _INV_SQRT2 * (zpf - zmf)
            mean = 0.5 * (mx.mean(x0, axis=-1, keepdims=True) + mx.mean(x1, axis=-1, keepdims=True))
            xc0 = x0 - mean
            xc1 = x1 - mean
            var = 0.5 * (mx.mean(xc0 * xc0, axis=-1, keepdims=True) + mx.mean(xc1 * xc1, axis=-1, keepdims=True))
            rstd = mx.rsqrt(var + self.eps)
            wb = ww[:, None, :] if self.num_ensemble > 0 else ww
            bbb = bb[:, None, :] if self.num_ensemble > 0 else bb
            u0 = (xc0 * rstd) * wb + bbb
            u1 = (xc1 * rstd) * wb + bbb
            a0 = nn.silu(u0) if self.act_silu else u0
            a1 = nn.silu(u1) if self.act_silu else u1
            return (_INV_SQRT2 * (a0 + a1)).astype(out_dtype), (_INV_SQRT2 * (a0 - a1)).astype(out_dtype)

        _, (gzp, gzm, dw, db) = mx.vjp(_fn, [zp, zm, self.weight, self.bias], [gyp, gym])
        return gzp, gzm, dw, db

    def _get_fast_op(self, out_dtype: mx.Dtype, has_res: bool) -> Any:
        key = (out_dtype, has_res)
        fn = self._fast_op_cache.get(key)
        if fn is not None:
            return fn

        m_dim = self.half_dim
        e_eff = max(self.num_ensemble, 1)
        act_silu = self.act_silu
        eps_arr = self._eps_arr
        tgp = _select_tgp(m_dim)
        owner = self

        if not has_res:
            @mx.custom_function
            def _op_nores(zp: mx.array, zm: mx.array, w: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
                orig_shape = zp.shape
                zp2 = zp.reshape(-1, m_dim)
                zm2 = zm.reshape(-1, m_dim)
                n_rows = int(zp2.shape[0])
                if n_rows == 0:
                    return mx.zeros(orig_shape, dtype=out_dtype), mx.zeros(orig_shape, dtype=out_dtype)
                w2 = w.reshape(e_eff, m_dim)
                b2 = b.reshape(e_eff, m_dim)
                yp, ym = _sym_ln_fwd_nores_k(
                    inputs=[zp2, zm2, w2, b2, eps_arr],
                    template=[("OUT_T", out_dtype), ("ACT_SILU", act_silu)],
                    grid=(n_rows * tgp, 1, 1),
                    threadgroup=(tgp, 1, 1),
                    output_shapes=[(n_rows, m_dim), (n_rows, m_dim)],
                    output_dtypes=[out_dtype, out_dtype],
                )
                return yp.reshape(orig_shape), ym.reshape(orig_shape)

            @_op_nores.vjp
            def _op_nores_vjp(primals, cotangents, outputs):
                zp, zm, w, b = primals
                gyp, gym = cotangents
                return owner._bwd_gpu(zp, zm, w, b, gyp, gym)

            self._fast_op_cache[key] = _op_nores
            return _op_nores

        @mx.custom_function
        def _op_res(
            zp: mx.array,
            zm: mx.array,
            w: mx.array,
            b: mx.array,
            res_p: mx.array,
            res_m: mx.array,
        ) -> tuple[mx.array, mx.array]:
            orig_shape = zp.shape
            zp2 = zp.reshape(-1, m_dim)
            zm2 = zm.reshape(-1, m_dim)
            n_rows = int(zp2.shape[0])
            if n_rows == 0:
                return mx.zeros(orig_shape, dtype=out_dtype), mx.zeros(orig_shape, dtype=out_dtype)
            w2 = w.reshape(e_eff, m_dim)
            b2 = b.reshape(e_eff, m_dim)
            rp2 = res_p.reshape(-1, m_dim)
            rm2 = res_m.reshape(-1, m_dim)
            yp, ym = _sym_ln_fwd_res_k(
                inputs=[zp2, zm2, w2, b2, eps_arr, rp2, rm2],
                template=[("OUT_T", out_dtype), ("ACT_SILU", act_silu)],
                grid=(n_rows * tgp, 1, 1),
                threadgroup=(tgp, 1, 1),
                output_shapes=[(n_rows, m_dim), (n_rows, m_dim)],
                output_dtypes=[out_dtype, out_dtype],
            )
            return yp.reshape(orig_shape), ym.reshape(orig_shape)

        @_op_res.vjp
        def _op_res_vjp(primals, cotangents, outputs):
            zp, zm, w, b, res_p, res_m = primals
            gyp, gym = cotangents
            gzp, gzm, dw, db = owner._bwd_gpu(zp, zm, w, b, gyp, gym)
            return (gzp, gzm, dw, db, gyp.astype(res_p.dtype), gym.astype(res_m.dtype))

        self._fast_op_cache[key] = _op_res
        return _op_res

    def __call__(
        self,
        zp: mx.array,
        zm: mx.array,
        *,
        res_p: mx.array | None = None,
        res_m: mx.array | None = None,
        compute_dtype: mx.Dtype | None = None,
    ) -> tuple[mx.array, mx.array]:
        out_dtype = zp.dtype if compute_dtype is None else compute_dtype
        has_res = (res_p is not None) and (res_m is not None)
        can_use_metal = (
            mx.default_device().type == mx.DeviceType.gpu
            and self.half_dim <= 1024
            and zp.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and out_dtype in (mx.float32, mx.bfloat16, mx.float16)
        )
        if can_use_metal:
            op = self._get_fast_op(out_dtype, has_res)
            if has_res:
                assert res_p is not None and res_m is not None
                return op(zp, zm, self.weight, self.bias, res_p, res_m)
            return op(zp, zm, self.weight, self.bias)

        # Fallback pure MLX path (for M > 1024 or CPU)
        zpf = zp.astype(mx.float32)
        zmf = zm.astype(mx.float32)
        x0 = _INV_SQRT2 * (zpf + zmf)
        x1 = _INV_SQRT2 * (zpf - zmf)
        mean = 0.5 * (mx.mean(x0, axis=-1, keepdims=True) + mx.mean(x1, axis=-1, keepdims=True))
        xc0 = x0 - mean
        xc1 = x1 - mean
        var = 0.5 * (mx.mean(xc0 * xc0, axis=-1, keepdims=True) + mx.mean(xc1 * xc1, axis=-1, keepdims=True))
        rstd = mx.rsqrt(var + self.eps)

        w = self.weight[:, None, :] if self.num_ensemble > 0 else self.weight
        b = self.bias[:, None, :] if self.num_ensemble > 0 else self.bias
        u0 = (xc0 * rstd) * w + b
        u1 = (xc1 * rstd) * w + b
        a0 = nn.silu(u0) if self.act_silu else u0
        a1 = nn.silu(u1) if self.act_silu else u1
        yp = _INV_SQRT2 * (a0 + a1)
        ym = _INV_SQRT2 * (a0 - a1)
        if has_res:
            assert res_p is not None and res_m is not None
            yp = yp + res_p.astype(mx.float32)
            ym = ym + res_m.astype(mx.float32)
        return yp.astype(out_dtype), ym.astype(out_dtype)

    def export_dense_weight_bias(self) -> tuple[np.ndarray, np.ndarray]:
        w = np.array(self.weight, dtype=np.float32)
        b = np.array(self.bias, dtype=np.float32)
        return np.concatenate([w, w], axis=-1), np.concatenate([b, b], axis=-1)


class SymPostRMSNorm(nn.Module):
    """Exact Post-RMSNorm operating directly in Hadamard eigenbasis (no butterfly needed!).

    Because symmetric scaling commutes with the Hadamard matrix H_M,
    ``H_M (rrms * [w, w] * H_M^T [hp; hm]) = [rrms * w * hp; rrms * w * hm]``.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6, num_ensemble: int = 0):
        super().__init__()
        assert dim % 2 == 0, f"SymPostRMSNorm requires even dim, got {dim}"
        self.dim = int(dim)
        self.half_dim = int(dim // 2)
        self.eps = float(eps)
        self.num_ensemble = int(num_ensemble)
        self._eps_arr = mx.array([self.eps], dtype=mx.float32)
        shape = (self.num_ensemble, self.half_dim) if self.num_ensemble > 0 else (self.half_dim,)
        self.weight = mx.ones(shape, dtype=mx.float32)
        self._fast_op_cache: dict[tuple[mx.Dtype, bool], Any] = {}

    def _bwd_gpu(
        self,
        hp: mx.array,
        hm: mx.array,
        w: mx.array,
        gyp: mx.array,
        gym: mx.array | None,
        *,
        even_only: bool,
    ) -> tuple[mx.array, mx.array, mx.array]:
        m_dim = self.half_dim
        e_eff = max(self.num_ensemble, 1)
        tgp = _select_tgp(m_dim)
        orig_shape = hp.shape
        hp2 = hp.reshape(-1, m_dim)
        hm2 = hm.reshape(-1, m_dim)
        n_rows = int(hp2.shape[0])
        if n_rows == 0:
            return mx.zeros_like(hp), mx.zeros_like(hm), mx.zeros_like(w)
        w2 = w.reshape(e_eff, m_dim)
        gyp2 = gyp.reshape(-1, m_dim)
        b_per_e = n_rows // e_eff
        max_chunks = 512 if (e_eff == 1 and b_per_e >= 8192) else 128
        n_chunks = min(b_per_e, max_chunks)
        in_dtype = hp.dtype
        if even_only:
            ghp, ghm, dw_part = _sym_post_rms_bwd_even_k(
                inputs=[hp2, hm2, w2, self._eps_arr, gyp2],
                template=[("IN_T", in_dtype)],
                grid=(n_chunks * tgp, e_eff, 1),
                threadgroup=(tgp, 1, 1),
                output_shapes=[(n_rows, m_dim), (n_rows, m_dim), (n_chunks, e_eff, m_dim)],
                output_dtypes=[in_dtype, in_dtype, mx.float32],
            )
        else:
            assert gym is not None
            gym2 = gym.reshape(-1, m_dim)
            ghp, ghm, dw_part = _sym_post_rms_bwd_both_k(
                inputs=[hp2, hm2, w2, self._eps_arr, gyp2, gym2],
                template=[("IN_T", in_dtype)],
                grid=(n_chunks * tgp, e_eff, 1),
                threadgroup=(tgp, 1, 1),
                output_shapes=[(n_rows, m_dim), (n_rows, m_dim), (n_chunks, e_eff, m_dim)],
                output_dtypes=[in_dtype, in_dtype, mx.float32],
            )
        dw = mx.sum(dw_part, axis=0).reshape(w.shape)
        return ghp.reshape(orig_shape), ghm.reshape(orig_shape).astype(hm.dtype), dw

    def backward(
        self,
        hp: mx.array,
        hm: mx.array,
        gyp: mx.array,
        gym: mx.array | None = None,
        *,
        even_only: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Direct zero-recomputation backward returning ``(ghp, ghm, dw)``."""
        can_use_metal = (
            mx.default_device().type == mx.DeviceType.gpu
            and self.half_dim <= 1024
            and hp.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and gyp.dtype in (mx.float32, mx.bfloat16, mx.float16)
        )
        if can_use_metal:
            return self._bwd_gpu(hp, hm, self.weight, gyp, gym, even_only=even_only)

        out_dtype = gyp.dtype
        if even_only:
            def _fn_e(a: mx.array, b: mx.array, ww: mx.array) -> mx.array:
                hpf = a.astype(mx.float32)
                hmf = b.astype(mx.float32)
                msq = 0.5 * (mx.mean(hpf * hpf, axis=-1, keepdims=True) + mx.mean(hmf * hmf, axis=-1, keepdims=True))
                rrms = mx.rsqrt(msq + self.eps)
                wb = ww[:, None, :] if self.num_ensemble > 0 else ww
                return (hpf * (rrms * wb)).astype(out_dtype)

            _, (ghp, ghm, dw) = mx.vjp(_fn_e, [hp, hm, self.weight], [gyp])
            return ghp, ghm, dw

        assert gym is not None

        def _fn_b(a: mx.array, b: mx.array, ww: mx.array) -> tuple[mx.array, mx.array]:
            hpf = a.astype(mx.float32)
            hmf = b.astype(mx.float32)
            msq = 0.5 * (mx.mean(hpf * hpf, axis=-1, keepdims=True) + mx.mean(hmf * hmf, axis=-1, keepdims=True))
            rrms = mx.rsqrt(msq + self.eps)
            wb = ww[:, None, :] if self.num_ensemble > 0 else ww
            sc = rrms * wb
            return (hpf * sc).astype(out_dtype), (hmf * sc).astype(out_dtype)

        _, (ghp, ghm, dw) = mx.vjp(_fn_b, [hp, hm, self.weight], [gyp, gym])
        return ghp, ghm, dw

    def _get_fast_op(self, out_dtype: mx.Dtype, even_only: bool) -> Any:
        key = (out_dtype, even_only)
        fn = self._fast_op_cache.get(key)
        if fn is not None:
            return fn

        m_dim = self.half_dim
        e_eff = max(self.num_ensemble, 1)
        eps_arr = self._eps_arr
        tgp = _select_tgp(m_dim)
        owner = self

        if even_only:
            @mx.custom_function
            def _op_even(hp: mx.array, hm: mx.array, w: mx.array) -> mx.array:
                orig_shape = hp.shape
                hp2 = hp.reshape(-1, m_dim)
                hm2 = hm.reshape(-1, m_dim)
                n_rows = int(hp2.shape[0])
                if n_rows == 0:
                    return mx.zeros(orig_shape, dtype=out_dtype)
                w2 = w.reshape(e_eff, m_dim)
                (yp,) = _sym_post_rms_fwd_even_k(
                    inputs=[hp2, hm2, w2, eps_arr],
                    template=[("OUT_T", out_dtype)],
                    grid=(n_rows * tgp, 1, 1),
                    threadgroup=(tgp, 1, 1),
                    output_shapes=[(n_rows, m_dim)],
                    output_dtypes=[out_dtype],
                )
                return yp.reshape(orig_shape)

            @_op_even.vjp
            def _op_even_vjp(primals, cotangents, outputs):
                hp, hm, w = primals
                gyp = cotangents[0] if isinstance(cotangents, tuple) else cotangents
                return owner._bwd_gpu(hp, hm, w, gyp, None, even_only=True)

            self._fast_op_cache[key] = _op_even
            return _op_even

        @mx.custom_function
        def _op_both(hp: mx.array, hm: mx.array, w: mx.array) -> tuple[mx.array, mx.array]:
            orig_shape = hp.shape
            hp2 = hp.reshape(-1, m_dim)
            hm2 = hm.reshape(-1, m_dim)
            n_rows = int(hp2.shape[0])
            if n_rows == 0:
                return mx.zeros(orig_shape, dtype=out_dtype), mx.zeros(orig_shape, dtype=out_dtype)
            w2 = w.reshape(e_eff, m_dim)
            yp, ym = _sym_post_rms_fwd_both_k(
                inputs=[hp2, hm2, w2, eps_arr],
                template=[("OUT_T", out_dtype)],
                grid=(n_rows * tgp, 1, 1),
                threadgroup=(tgp, 1, 1),
                output_shapes=[(n_rows, m_dim), (n_rows, m_dim)],
                output_dtypes=[out_dtype, out_dtype],
            )
            return yp.reshape(orig_shape), ym.reshape(orig_shape)

        @_op_both.vjp
        def _op_both_vjp(primals, cotangents, outputs):
            hp, hm, w = primals
            gyp, gym = cotangents
            return owner._bwd_gpu(hp, hm, w, gyp, gym, even_only=False)

        self._fast_op_cache[key] = _op_both
        return _op_both

    def __call__(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        even_only: bool = False,
        compute_dtype: mx.Dtype | None = None,
    ) -> mx.array | tuple[mx.array, mx.array]:
        out_dtype = hp.dtype if compute_dtype is None else compute_dtype
        can_use_metal = (
            mx.default_device().type == mx.DeviceType.gpu
            and self.half_dim <= 1024
            and hp.dtype in (mx.float32, mx.bfloat16, mx.float16)
            and out_dtype in (mx.float32, mx.bfloat16, mx.float16)
        )
        if can_use_metal:
            op = self._get_fast_op(out_dtype, even_only)
            return op(hp, hm, self.weight)

        hpf = hp.astype(mx.float32)
        hmf = hm.astype(mx.float32)
        mean_sq = 0.5 * (
            mx.mean(hpf * hpf, axis=-1, keepdims=True)
            + mx.mean(hmf * hmf, axis=-1, keepdims=True)
        )
        rrms = mx.rsqrt(mean_sq + self.eps)
        w = self.weight[:, None, :] if self.num_ensemble > 0 else self.weight
        scale = rrms * w
        yp = (hpf * scale).astype(out_dtype)
        if even_only:
            return yp
        ym = (hmf * scale).astype(out_dtype)
        return yp, ym

    def export_dense_weight(self) -> np.ndarray:
        w = np.array(self.weight, dtype=np.float32)
        return np.concatenate([w, w], axis=-1)


# ---------------------------------------------------------------------------
# Z2 Block-Diagonal UnitLinear (2x FLOP Reduction + Exact Parseval Row Renorm)
# ---------------------------------------------------------------------------


class UnitLinear(nn.Module):
    """Bias-free linear layer with row-L2 projection and native Z2 even/odd block parameterization.

    When ``in_basis`` and ``out_basis`` are provided, stores FP32 ``w_plus`` (and ``w_minus`` when
    both bases have odd dimensions) directly in the orthonormal eigenbasis for exact 2x FLOP
    reduction. Also supports standard dense mode when bases are omitted.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        in_basis: SymEigenBasis | None = None,
        out_basis: SymEigenBasis | None = None,
        num_ensemble: int = 0,
        skip_renorm: bool = False,
        zero_init: bool = False,
        seed: int | None = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_ensemble = int(num_ensemble)
        self.skip_renorm = bool(skip_renorm)
        self.zero_init = bool(zero_init)
        self._in_basis = in_basis
        self._out_basis = out_basis
        self.is_sym = (in_basis is not None) and (out_basis is not None)

        rng = np.random.default_rng(seed)

        if self.is_sym:
            assert in_basis is not None and out_basis is not None
            assert in_basis.dim == self.in_dim and out_basis.dim == self.out_dim
            self.has_minus = (out_basis.d_minus > 0) and (in_basis.d_minus > 0)

            wp_shape = (
                (self.num_ensemble, out_basis.d_plus, in_basis.d_plus)
                if self.num_ensemble > 0
                else (out_basis.d_plus, in_basis.d_plus)
            )
            if self.zero_init:
                self.w_plus = mx.zeros(wp_shape, dtype=mx.float32)
            else:
                if self.num_ensemble > 0:
                    wp_np = np.stack(
                        [_orthogonal_matrix_np(out_basis.d_plus, in_basis.d_plus, rng) for _ in range(self.num_ensemble)],
                        axis=0,
                    )
                else:
                    wp_np = _orthogonal_matrix_np(out_basis.d_plus, in_basis.d_plus, rng)
                self.w_plus = mx.array(wp_np, dtype=mx.float32)

            if self.has_minus:
                wm_shape = (
                    (self.num_ensemble, out_basis.d_minus, in_basis.d_minus)
                    if self.num_ensemble > 0
                    else (out_basis.d_minus, in_basis.d_minus)
                )
                if self.zero_init:
                    self.w_minus = mx.zeros(wm_shape, dtype=mx.float32)
                else:
                    if self.num_ensemble > 0:
                        wm_np = np.stack(
                            [_orthogonal_matrix_np(out_basis.d_minus, in_basis.d_minus, rng) for _ in range(self.num_ensemble)],
                            axis=0,
                        )
                    else:
                        wm_np = _orthogonal_matrix_np(out_basis.d_minus, in_basis.d_minus, rng)
                    self.w_minus = mx.array(wm_np, dtype=mx.float32)
        else:
            self.has_minus = False
            w_shape = (
                (self.num_ensemble, self.out_dim, self.in_dim)
                if self.num_ensemble > 0
                else (self.out_dim, self.in_dim)
            )
            if self.zero_init:
                self.weight = mx.zeros(w_shape, dtype=mx.float32)
            else:
                if self.num_ensemble > 0:
                    w_np = np.stack(
                        [_orthogonal_matrix_np(self.out_dim, self.in_dim, rng) for _ in range(self.num_ensemble)],
                        axis=0,
                    )
                else:
                    w_np = _orthogonal_matrix_np(self.out_dim, self.in_dim, rng)
                self.weight = mx.array(w_np, dtype=mx.float32)

    @staticmethod
    def _aligned_matmul_nt(x: mx.array, w: mx.array) -> mx.array:
        """Compute ``x @ w^T`` with 8-aligned K padding to avoid Metal odd-K tail inaccuracy.

        If ``x`` was already pre-padded to an 8-aligned width (e.g. by ``fused_rmsnorm_to_eigen``),
        only the tiny weight matrix ``w`` is padded, avoiding any copy of ``x``.
        """
        kx = int(x.shape[-1])
        kw = int(w.shape[-1])
        k_tgt = ((max(kx, kw) + 7) // 8) * 8
        if kx < k_tgt:
            x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, k_tgt - kx)])
        if kw < k_tgt:
            w = mx.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, k_tgt - kw)])
        return x @ mx.swapaxes(w, -1, -2)

    @staticmethod
    def _aligned_matmul_nn(dy: mx.array, w: mx.array, *, pad_out_to_8: bool = False) -> mx.array:
        """Compute ``dy @ w`` with 8-aligned contracting dim N (and optional 8-aligned output dim K)."""
        ndy = int(dy.shape[-1])
        nw = int(w.shape[-2])
        n_tgt = ((max(ndy, nw) + 7) // 8) * 8
        if ndy < n_tgt:
            dy = mx.pad(dy, [(0, 0)] * (dy.ndim - 1) + [(0, n_tgt - ndy)])
        kw = int(w.shape[-1])
        k_tgt = ((kw + 7) // 8) * 8 if pad_out_to_8 else kw
        if nw < n_tgt or kw < k_tgt:
            w = mx.pad(w, [(0, 0)] * (w.ndim - 2) + [(0, n_tgt - nw), (0, k_tgt - kw)])
        return dy @ w

    @staticmethod
    def _aligned_matmul_tn(dy: mx.array, x: mx.array) -> mx.array:
        """Compute ``dy^T @ x`` with 8-aligned contracting dim M (zero padding when M % 8 == 0)."""
        m = int(dy.shape[-2])
        m_tgt = ((m + 7) // 8) * 8
        if m < m_tgt:
            pad_spec = [(0, 0)] * (dy.ndim - 2) + [(0, m_tgt - m), (0, 0)]
            dy = mx.pad(dy, pad_spec)
            x = mx.pad(x, pad_spec)
        return mx.swapaxes(dy, -1, -2) @ x

    def backward_dx(
        self,
        dyp: mx.array,
        dym: mx.array | None = None,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        pad_out_to_8: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Compute input gradient ``dX = dY @ W`` only (no ``dW`` GEMM)."""
        if not self.is_sym:
            return self._aligned_matmul_nn(
                dyp.astype(compute_dtype), self.weight.astype(compute_dtype), pad_out_to_8=pad_out_to_8
            )
        dxp = self._aligned_matmul_nn(
            dyp.astype(compute_dtype), self.w_plus.astype(compute_dtype), pad_out_to_8=pad_out_to_8
        )
        if not self.has_minus:
            return dxp
        assert dym is not None
        dxm = self._aligned_matmul_nn(
            dym.astype(compute_dtype), self.w_minus.astype(compute_dtype), pad_out_to_8=pad_out_to_8
        )
        return dxp, dxm

    def backward_dw(
        self,
        xp: mx.array,
        dyp: mx.array,
        xm: mx.array | None = None,
        dym: mx.array | None = None,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Compute FP32 weight gradient ``dW = dY^T @ X`` (slicing away any 8-aligned input padding)."""
        if not self.is_sym:
            dw = self._aligned_matmul_tn(dyp.astype(compute_dtype), xp.astype(compute_dtype))
            if int(dw.shape[-1]) > self.in_dim:
                dw = dw[..., : self.in_dim]
            return dw.astype(mx.float32)
        assert self._in_basis is not None
        dwp = self._aligned_matmul_tn(dyp.astype(compute_dtype), xp.astype(compute_dtype))
        if int(dwp.shape[-1]) > self._in_basis.d_plus:
            dwp = dwp[..., : self._in_basis.d_plus]
        dwp = dwp.astype(mx.float32)
        if not self.has_minus:
            return dwp
        assert xm is not None and dym is not None
        dwm = self._aligned_matmul_tn(dym.astype(compute_dtype), xm.astype(compute_dtype))
        if int(dwm.shape[-1]) > self._in_basis.d_minus:
            dwm = dwm[..., : self._in_basis.d_minus]
        dwm = dwm.astype(mx.float32)
        return dwp, dwm

    def __call__(
        self,
        xp: mx.array,
        xm: mx.array | None = None,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array | tuple[mx.array, mx.array]:
        if not self.is_sym:
            x_c = xp.astype(compute_dtype)
            w_c = self.weight.astype(compute_dtype)
            return self._aligned_matmul_nt(x_c, w_c)

        xp_c = xp.astype(compute_dtype)
        wp_c = self.w_plus.astype(compute_dtype)
        yp = self._aligned_matmul_nt(xp_c, wp_c)
        if not self.has_minus:
            return yp
        assert xm is not None
        xm_c = xm.astype(compute_dtype)
        wm_c = self.w_minus.astype(compute_dtype)
        ym = self._aligned_matmul_nt(xm_c, wm_c)
        return yp, ym

    def to_dense_weight(self) -> np.ndarray:
        """Export exact PyTorch-compatible dense weight matrix ``[out, in]`` or ``[E, out, in]``."""
        if not self.is_sym:
            return np.array(self.weight, dtype=np.float32)
        assert self._in_basis is not None and self._out_basis is not None
        wp = np.array(self.w_plus, dtype=np.float32)
        wm = np.array(self.w_minus, dtype=np.float32) if self.has_minus else None
        return dense_weight_from_blocks(wp, wm, self._in_basis, self._out_basis)

    def load_dense_weight(self, w_dense: np.ndarray) -> None:
        """Load a dense symmetric weight matrix into eigenblocks (or dense weight)."""
        if not self.is_sym:
            self.weight = mx.array(np.asarray(w_dense, dtype=np.float32), dtype=mx.float32)
            return
        assert self._in_basis is not None and self._out_basis is not None
        wp, wm = blocks_from_dense_weight(w_dense, self._in_basis, self._out_basis)
        self.w_plus = mx.array(wp, dtype=mx.float32)
        if self.has_minus and wm is not None:
            self.w_minus = mx.array(wm, dtype=mx.float32)


# ---------------------------------------------------------------------------
# Policy Head & Critic HL-Gauss Head
# ---------------------------------------------------------------------------


class NormalTanhPolicy(nn.Module):
    """Z2-equivariant policy head with hybrid odd squash ``f_beta(u) = (1-beta)*tanh(u) + beta*u``.

    Frozen paper recipe defaults:
      ``mean_scale=0.25, std_scale=0.25, log_std_min=-5.0, log_std_max=0.5,
        std_bias_init=0.0, action_head_beta=1.0``.
      ``mean_w/mean_bias`` are signed-equivariant under ``PJ_MAP``;
      ``std_w/std_bias`` are unsigned-equivariant under ``PJ_UNSIGNED_MAP``.
    """

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int = 29,
        *,
        log_std_min: float = -5.0,
        log_std_max: float = 0.5,
        mean_scale: float = 0.25,
        std_scale: float = 0.25,
        std_bias_init: float = 0.0,
        action_head_beta: float = 1.0,
        in_basis: SymEigenBasis | None = None,
        mean_out_map: SymMap = PJ_MAP,
        std_out_map: SymMap = PJ_UNSIGNED_MAP,
        seed: int | None = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_scale = float(mean_scale)
        self.std_scale = float(std_scale)
        self.action_head_beta = float(action_head_beta)
        if not (0.0 <= self.action_head_beta <= 1.0):
            raise ValueError(f"action_head_beta must be in [0, 1], got {self.action_head_beta}")

        self._in_basis = in_basis if in_basis is not None else SymEigenBasis(swap_map(self.hidden_dim))
        self._mean_basis = SymEigenBasis(mean_out_map)
        self._std_basis = SymEigenBasis(std_out_map)

        s1 = None if seed is None else seed + 101
        s2 = None if seed is None else seed + 202
        self.mean_w = UnitLinear(
            self.hidden_dim,
            self.action_dim,
            in_basis=self._in_basis,
            out_basis=self._mean_basis,
            seed=s1,
        )
        self.mean_bias = mx.zeros((self.action_dim,), dtype=mx.float32)

        self.std_w = UnitLinear(
            self.hidden_dim,
            self.action_dim,
            in_basis=self._in_basis,
            out_basis=self._std_basis,
            seed=s2,
        )
        self.std_bias = mx.full((self.action_dim,), float(std_bias_init), dtype=mx.float32)

    def _sym_mean_bias(self) -> mx.array:
        b = self.mean_bias
        return 0.5 * (b + sym_take_involution(b, self._mean_basis.perm_mx) * self._mean_basis.sign_mx)

    def _sym_std_bias(self) -> mx.array:
        b = self.std_bias
        return 0.5 * (b + sym_take_involution(b, self._std_basis.perm_mx))

    def get_mean_and_log_std(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        mp, mm = self.mean_w(hp, hm, compute_dtype=compute_dtype)
        m_raw = self._mean_basis.from_eigen(mp.astype(mx.float32), mm.astype(mx.float32))
        mean = self.mean_scale * m_raw + self._sym_mean_bias()

        sp, sm = self.std_w(hp, hm, compute_dtype=compute_dtype)
        s_raw = self._std_basis.from_eigen(sp.astype(mx.float32), sm.astype(mx.float32))
        raw_log_std = self.std_scale * s_raw + self._sym_std_bias()
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            1.0 + mx.tanh(raw_log_std)
        )
        return mean, log_std

    def get_mean_and_std(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        mean, log_std = self.get_mean_and_log_std(hp, hm, compute_dtype=compute_dtype)
        return mean, mx.exp(log_std)

    def sample_with_eps(
        self,
        hp: mx.array,
        hm: mx.array,
        eps: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        mean, log_std = self.get_mean_and_log_std(hp, hm, compute_dtype=compute_dtype)
        std = mx.exp(log_std)
        eps_f = eps.astype(mx.float32)
        raw_action = mean + std * eps_f
        action, ldj = hybrid_squash_fwd(raw_action, self.action_head_beta)
        log_prob = mx.sum(
            -0.5 * (eps_f * eps_f + _LOG_2PI) - log_std - ldj,
            axis=-1,
        )
        return action, {
            "log_prob": log_prob,
            "mean": mean,
            "std": std,
            "log_std": log_std,
            "raw_action": raw_action,
        }

    def sample_with_eps_cache(
        self,
        hp: mx.array,
        hm: mx.array,
        eps: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array, tuple[mx.array, ...]]:
        """Forward pass returning ``(action, log_prob, pred_cache)`` with zero extra FLOPs."""
        mp, mm = self.mean_w(hp, hm, compute_dtype=compute_dtype)
        m_raw = self._mean_basis.from_eigen(mp.astype(mx.float32), mm.astype(mx.float32))
        mean = self.mean_scale * m_raw + self._sym_mean_bias()

        sp, sm = self.std_w(hp, hm, compute_dtype=compute_dtype)
        s_raw = self._std_basis.from_eigen(sp.astype(mx.float32), sm.astype(mx.float32))
        raw_log_std = self.std_scale * s_raw + self._sym_std_bias()
        t_ls = mx.tanh(raw_log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (1.0 + t_ls)

        std = mx.exp(log_std)
        eps_f = eps.astype(mx.float32)
        raw_action = mean + std * eps_f
        action, ldj = hybrid_squash_fwd(raw_action, self.action_head_beta)
        log_prob = mx.sum(
            -0.5 * (eps_f * eps_f + _LOG_2PI) - log_std - ldj,
            axis=-1,
        )
        if self.action_head_beta == 1.0:
            pred_cache: tuple[mx.array, ...] = (t_ls, std, eps_f)
        else:
            pred_cache = (t_ls, std, eps_f, raw_action)
        return action, log_prob, pred_cache

    def backward_dx_from_cache(
        self,
        pred_cache: tuple[mx.array, ...],
        ga: mx.array,
        d_logp: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array, tuple[mx.array, ...]]:
        """Analytical backward for ``NormalTanhPolicy`` computing ``dX`` only (no ``dW`` GEMMs).

        Returns ``(d_hp, d_hm, pred_dz)`` where ``pred_dz`` packs the upstream eigen gradients
        for ``mean_w`` and ``std_w`` alongside the 1D bias gradients ``(d_mean_bias, d_std_bias)``.
        """
        ga_f = ga.astype(mx.float32)
        d_logp_col = d_logp.astype(mx.float32)[..., None]

        if self.action_head_beta == 1.0:
            t_ls, std, eps_f = pred_cache
            d_raw_action = ga_f
        else:
            t_ls, std, eps_f, raw_action = pred_cache
            b = self.action_head_beta
            t_u = mx.tanh(raw_action)
            if b == 0.0:
                d_raw_action = ga_f * (1.0 - t_u * t_u) + (2.0 * d_logp_col) * t_u
            else:
                e = mx.exp(-2.0 * mx.abs(raw_action))
                sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
                deriv = (1.0 - b) * sech2 + b
                d_ldj_du = (-2.0 * (1.0 - b) * sech2 * t_u) / deriv
                d_raw_action = ga_f * deriv - d_logp_col * d_ldj_du

        d_mean = d_raw_action
        d_log_std = d_raw_action * (std * eps_f) - d_logp_col
        half_span = 0.5 * (self.log_std_max - self.log_std_min)
        d_raw_ls = d_log_std * (half_span * (1.0 - t_ls * t_ls))

        reduce_axes = tuple(range(d_mean.ndim - 1))
        d_mb_eff = mx.sum(d_mean, axis=reduce_axes)
        d_mean_bias = 0.5 * (
            d_mb_eff + mx.take(d_mb_eff, self._mean_basis.perm_mx, axis=-1) * self._mean_basis.sign_mx
        )
        d_sb_eff = mx.sum(d_raw_ls, axis=reduce_axes)
        d_std_bias = 0.5 * (d_sb_eff + mx.take(d_sb_eff, self._std_basis.perm_mx, axis=-1))

        d_mp_f, d_mm_f = self._mean_basis.to_eigen(d_mean * self.mean_scale)
        d_sp_f, d_sm_f = self._std_basis.to_eigen(d_raw_ls * self.std_scale)

        d_mp = d_mp_f.astype(compute_dtype)
        d_sp = d_sp_f.astype(compute_dtype)

        pred_dz_list: list[mx.array] = [d_mp]
        if self.mean_w.has_minus:
            assert d_mm_f is not None
            d_mm = d_mm_f.astype(compute_dtype)
            pred_dz_list.append(d_mm)
            d_hp_m, d_hm_m = self.mean_w.backward_dx(d_mp, d_mm, compute_dtype=compute_dtype)
        else:
            d_hp_m = self.mean_w.backward_dx(d_mp, None, compute_dtype=compute_dtype)
            d_hm_m = mx.zeros_like(d_hp_m)
        pred_dz_list.append(d_mean_bias)

        pred_dz_list.append(d_sp)
        if self.std_w.has_minus:
            assert d_sm_f is not None
            d_sm = d_sm_f.astype(compute_dtype)
            pred_dz_list.append(d_sm)
            d_hp_s, d_hm_s = self.std_w.backward_dx(d_sp, d_sm, compute_dtype=compute_dtype)
        else:
            d_hp_s = self.std_w.backward_dx(d_sp, None, compute_dtype=compute_dtype)
            d_hm_s = mx.zeros_like(d_hp_s)
        pred_dz_list.append(d_std_bias)

        return d_hp_m + d_hp_s, d_hm_m + d_hm_s, tuple(pred_dz_list)

    def __call__(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        eps: mx.array | None = None,
        deterministic: bool = False,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        if deterministic:
            mean, log_std = self.get_mean_and_log_std(hp, hm, compute_dtype=compute_dtype)
            std = mx.exp(log_std)
            action, _ = hybrid_squash_fwd(mean, self.action_head_beta)
            log_prob = mx.zeros(mean.shape[:-1], dtype=mx.float32)
            return action, {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
                "log_std": log_std,
                "raw_action": mean,
            }
        if eps is None:
            eps = mx.random.normal(hp.shape[:-1] + (self.action_dim,), dtype=mx.float32)
        return self.sample_with_eps(hp, hm, eps, compute_dtype=compute_dtype)


class EnsembleHLGaussHead(nn.Module):
    """Mirror-invariant 32-bin HL-Gauss distributional value head (even subspace only!)."""

    def __init__(
        self,
        num_ensemble: int = 2,
        hidden_dim: int = 384,
        num_atoms: int = 32,
        v_min: float = -5.0,
        v_max: float = 5.0,
        *,
        zero_init: bool = True,
        in_basis: SymEigenBasis | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.num_ensemble = int(num_ensemble)
        self.hidden_dim = int(hidden_dim)
        self.num_atoms = int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.zero_init = bool(zero_init)

        self._in_basis = in_basis if in_basis is not None else SymEigenBasis(swap_map(self.hidden_dim))
        self._out_basis = SymEigenBasis(ident_map(self.num_atoms))

        self.logit_w = UnitLinear(
            self.hidden_dim,
            self.num_atoms,
            in_basis=self._in_basis,
            out_basis=self._out_basis,
            num_ensemble=self.num_ensemble,
            skip_renorm=self.zero_init,
            zero_init=self.zero_init,
            seed=seed,
        )
        self.logit_bias = mx.zeros((self.num_ensemble, self.num_atoms), dtype=mx.float32)

        bin_w = (self.v_max - self.v_min) / float(self.num_atoms)
        self._support = mx.array(
            self.v_min + (np.arange(self.num_atoms, dtype=np.float32) + 0.5) * bin_w,
            dtype=mx.float32,
        )

    @property
    def support(self) -> mx.array:
        return self._support

    def forward_logits(
        self,
        hp_post: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        """Compute HL-Gauss logits ``[E, B, K]`` in FP32 from even post-norm features ``[E, B, M]``."""
        raw = self.logit_w(hp_post, None, compute_dtype=compute_dtype)
        return raw.astype(mx.float32) + self.logit_bias[:, None, :]

    def forward_values(
        self,
        hp_post: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        logits = self.forward_logits(hp_post, compute_dtype=compute_dtype)
        probs = mx.softmax(logits, axis=-1)
        return mx.sum(probs * self._support[None, None, :], axis=-1)

    def __call__(
        self,
        hp_post: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        logits = self.forward_logits(hp_post, compute_dtype=compute_dtype)
        probs = mx.softmax(logits, axis=-1)
        values = mx.sum(probs * self._support[None, None, :], axis=-1)
        return values, logits


# ---------------------------------------------------------------------------
# Functional & Imperative RowRenormalizer (mx.compile-friendly!)
# ---------------------------------------------------------------------------


def _get_tree_value(tree: Any, path: tuple[str | int, ...]) -> Any:
    cur = tree
    for k in path:
        cur = cur[k]
    return cur


def _set_tree_value(tree: Any, path: tuple[str | int, ...], val: Any) -> None:
    cur = tree
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = val


def _clone_tree_structure(tree: Any) -> Any:
    if isinstance(tree, dict):
        return {k: _clone_tree_structure(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_clone_tree_structure(v) for v in tree]
    return tree


def _renorm_sym_linear_blocks(
    wp: mx.array,
    wm: mx.array | None,
    out_basis: SymEigenBasis,
) -> tuple[mx.array, mx.array | None]:
    """Exact Parseval row-L2 projection matching ``F.normalize(W_dense, dim=-1, eps=1e-8)``."""
    n_p = out_basis.n_pairs
    n_e = out_basis.n_evens
    n_o = out_basis.n_odds

    # Fast path 1: pure swap_map(2M) output (all rows are pairs!)
    if out_basis.is_swap:
        assert wm is not None
        sq_p = mx.sum(wp * wp, axis=-1, keepdims=True)
        sq_m = mx.sum(wm * wm, axis=-1, keepdims=True)
        denom = mx.maximum(mx.sqrt(0.5 * (sq_p + sq_m)), _RENORM_EPS)
        return wp / denom, wm / denom

    # Fast path 2: pure invariant output (even only, no pairs)
    if out_basis.is_ident_even or wm is None:
        sq_p = mx.sum(wp * wp, axis=-1, keepdims=True)
        denom = mx.maximum(mx.sqrt(sq_p), _RENORM_EPS)
        return wp / denom, wm

    # General mixed output (e.g. PJ_MAP: 13 pairs + 1 even + 2 odd; PJ_UNSIGNED_MAP: 13 pairs + 3 even)
    sq_p = mx.sum(wp * wp, axis=-1, keepdims=True)
    sq_m = mx.sum(wm * wm, axis=-1, keepdims=True)

    # Paired rows 0..n_p share exact dense row norm sqrt(0.5 * (||wp_k||^2 + ||wm_k||^2))
    denom_pair = mx.maximum(mx.sqrt(0.5 * (sq_p[..., :n_p, :] + sq_m[..., :n_p, :])), _RENORM_EPS)

    if n_e > 0:
        denom_even = mx.maximum(mx.sqrt(sq_p[..., n_p:, :]), _RENORM_EPS)
        denom_p = mx.concatenate([denom_pair, denom_even], axis=-2)
    else:
        denom_p = denom_pair

    if n_o > 0:
        denom_odd = mx.maximum(mx.sqrt(sq_m[..., n_p:, :]), _RENORM_EPS)
        denom_m = mx.concatenate([denom_pair, denom_odd], axis=-2)
    else:
        denom_m = denom_pair

    return wp / denom_p, wm / denom_m


class RowRenormalizer:
    """Hyperspherical post-step weight & norm projector (pure functional + imperative).

    - ``UnitLinear``: exact row-L2 projection (Parseval-exact in Z2 eigenbasis, respects ``skip_renorm``).
    - ``UnitLayerNorm`` / ``SymUnitLayerNorm``: joint affine ``sqrt(D) / sqrt(||w||^2 + ||b||^2 + eps)``.
    - ``UnitRMSNorm`` / ``SymPostRMSNorm``: scale vector ``sqrt(D) / sqrt(||w||^2 + eps)``.
    - Also enforces exact Z2 symmetry on primal input RMSNorm weights and policy head biases.
    """

    def __init__(self, module: nn.Module):
        self._module = module
        self._rules: list[tuple[str, tuple[str | int, ...], Any]] = []
        self._scan(module, ())

    def _scan(self, mod: Any, prefix: tuple[str | int, ...]) -> None:
        if isinstance(mod, UnitLinear):
            if not mod.skip_renorm:
                if mod.is_sym:
                    self._rules.append(("sym_linear", prefix, (mod._out_basis, mod.has_minus)))
                else:
                    self._rules.append(("dense_linear", prefix, None))
            return
        if isinstance(mod, SymUnitLayerNorm):
            self._rules.append(("sym_ln", prefix, mod.dim))
            return
        if isinstance(mod, SymPostRMSNorm):
            self._rules.append(("sym_rms", prefix, mod.dim))
            return
        if isinstance(mod, UnitRMSNorm):
            self._rules.append(("primal_rms", prefix, (mod.dim, mod._sym_perm)))
            return
        if isinstance(mod, UnitLayerNorm):
            self._rules.append(("primal_ln", prefix, mod.dim))
            return
        if isinstance(mod, NormalTanhPolicy):
            self._rules.append(("policy_bias_sym", prefix, (mod._mean_basis, mod._std_basis)))
            # Continue scanning children (mean_w, std_w)
        if isinstance(mod, nn.Module):
            for k, v in mod.children().items():
                if isinstance(v, nn.Module):
                    self._scan(v, prefix + (k,))
                elif isinstance(v, list):
                    for i, elem in enumerate(v):
                        self._scan(elem, prefix + (k, i))
                elif isinstance(v, dict):
                    for dk, dv in v.items():
                        self._scan(dv, prefix + (k, dk))
                else:
                    self._scan(v, prefix + (k,))

    def renormalize_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Pure functional parameter tree projection (100% ``mx.compile``-friendly!)."""
        out = _clone_tree_structure(params)
        for kind, prefix, meta in self._rules:
            if kind == "sym_linear":
                out_basis, has_minus = meta
                wp = _get_tree_value(out, prefix + ("w_plus",))
                wm = _get_tree_value(out, prefix + ("w_minus",)) if has_minus else None
                wp_n, wm_n = _renorm_sym_linear_blocks(wp, wm, out_basis)
                _set_tree_value(out, prefix + ("w_plus",), wp_n)
                if has_minus and wm_n is not None:
                    _set_tree_value(out, prefix + ("w_minus",), wm_n)
            elif kind == "dense_linear":
                w = _get_tree_value(out, prefix + ("weight",))
                denom = mx.maximum(mx.sqrt(mx.sum(w * w, axis=-1, keepdims=True)), _RENORM_EPS)
                _set_tree_value(out, prefix + ("weight",), w / denom)
            elif kind == "sym_ln":
                dim = float(meta)
                w = _get_tree_value(out, prefix + ("weight",))
                b = _get_tree_value(out, prefix + ("bias",))
                sqsum = 2.0 * mx.sum(w * w + b * b, axis=-1, keepdims=True)
                factor = math.sqrt(dim) * mx.rsqrt(sqsum + _RENORM_EPS)
                _set_tree_value(out, prefix + ("weight",), w * factor)
                _set_tree_value(out, prefix + ("bias",), b * factor)
            elif kind == "sym_rms":
                dim = float(meta)
                w = _get_tree_value(out, prefix + ("weight",))
                sqsum = 2.0 * mx.sum(w * w, axis=-1, keepdims=True)
                factor = math.sqrt(dim) * mx.rsqrt(sqsum + _RENORM_EPS)
                _set_tree_value(out, prefix + ("weight",), w * factor)
            elif kind == "primal_rms":
                dim, sym_perm = meta
                w = _get_tree_value(out, prefix + ("weight",))
                if sym_perm is not None:
                    w = 0.5 * (w + mx.take(w, sym_perm, axis=-1))
                sqsum = mx.sum(w * w, axis=-1, keepdims=True)
                factor = math.sqrt(float(dim)) * mx.rsqrt(sqsum + _RENORM_EPS)
                _set_tree_value(out, prefix + ("weight",), w * factor)
            elif kind == "primal_ln":
                dim = float(meta)
                w = _get_tree_value(out, prefix + ("weight",))
                b = _get_tree_value(out, prefix + ("bias",))
                sqsum = mx.sum(w * w + b * b, axis=-1, keepdims=True)
                factor = math.sqrt(dim) * mx.rsqrt(sqsum + _RENORM_EPS)
                _set_tree_value(out, prefix + ("weight",), w * factor)
                _set_tree_value(out, prefix + ("bias",), b * factor)
            elif kind == "policy_bias_sym":
                mean_basis, std_basis = meta
                mb = _get_tree_value(out, prefix + ("mean_bias",))
                sb = _get_tree_value(out, prefix + ("std_bias",))
                mb = 0.5 * (mb + mx.take(mb, mean_basis.perm_mx, axis=-1) * mean_basis.sign_mx)
                sb = 0.5 * (sb + mx.take(sb, std_basis.perm_mx, axis=-1))
                _set_tree_value(out, prefix + ("mean_bias",), mb)
                _set_tree_value(out, prefix + ("std_bias",), sb)
        return out

    def __call__(self, module: nn.Module | None = None) -> None:
        target = self._module if module is None else module
        new_params = self.renormalize_params(target.trainable_parameters())
        target.update(new_params)
