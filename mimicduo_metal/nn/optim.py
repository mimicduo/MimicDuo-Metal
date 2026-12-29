"""Frozen MimicDuo optimizers & schedules in pure Apple MLX.

Implements:
- **Polar-3 NorMuon** inside Z2 even/odd blocks:
  - Momentum ``0.95`` (Nesterov), exact Polar Express 3-step quintic Newton-Schulz coefficients
    with ``1/1.01, 1/1.01^3, 1/1.01^5`` scaling on non-final steps, per-row Parseval RMS
    equalization, step multiplier ``0.2 * sqrt(max(M, N)) * muon_lr_mult``.
- **Input-layer block Cholesky whitening** (``InputBlockWhitener``):
  - ``pi_white=0.2, pi_white_mem=0.95, pi_white_every=10, pi_white_in_only=True``,
    refreshed every step for ``it <= 20``, exact joint Frobenius norm preservation for
    actor input layers (``embedder_w`` and ``goal_enc.layers[0]``).
- **Adam** (``beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0``) for biases, norms, heads, critic embedder.
- **1-scalar Adam for ``log_temp``** (``TemperatureOptimizer``, ``target_sigma=0.15, temp_init=0.005``,
  clamped ``[-12, 4]``).
- **2-segment anytime cosine LR schedule** (actor by iter; critic by cumulative critic updates).
- **Decreasing-tau anytime EMA** (``0.18 -> 0.007 @ 3200 -> 0.004 @ 13000``, warmup cap ``t/(t+7)``).

All update steps are pure functional tree transformations compatible with ``mx.compile``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mimicduo_metal.nn.layers import (
    RowRenormalizer,
    SymPostRMSNorm,
    SymUnitLayerNorm,
    UnitLinear,
    _clone_tree_structure,
    _get_tree_value,
    _set_tree_value,
)
from mimicduo_metal.nn.losses import resolve_target_entropy
from mimicduo_metal.nn.networks import FlashSACActor, FlashSACDoubleCritic, GoalBottleneckEncoder

# Polar Express optimal quintic coefficients (Amsel et al. 2025) on [1e-2, 1]
POLAR_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
)


# ============================================================================
# 1. 2-Segment Anytime Cosine LR Schedule & Decreasing-Tau Anytime EMA
# ============================================================================


def eval_lr_schedule(
    step: int,
    *,
    lr_init: float,
    lr_peak: float,
    lr_end: float,
    warmup_steps: int = 0,
    decay_steps: int = 35000,
    lr_mid: float = 0.0,
    lr_mid_step: int = 0,
    decay_start: int = 0,
    lr_mult: float = 1.0,
) -> float:
    """Exact 2-segment anytime cosine LR schedule (host scalar)."""
    s = int(step)
    w = int(warmup_steps)
    d = int(decay_steps)
    ds = int(decay_start)
    lm = float(lr_mid)
    lms = int(lr_mid_step)

    if lm > 0.0 and lms > w and ds <= 0:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif s < lms:
            prog = min(max(float(s - w) / float(lms - w), 0.0), 1.0)
            lr = lm + (float(lr_peak) - lm) * 0.5 * (1.0 + math.cos(math.pi * prog))
        elif d <= lms:
            lr = lm
        else:
            prog = min(max(float(s - lms) / float(d - lms), 0.0), 1.0)
            lr = float(lr_end) + (lm - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))
    elif ds > 0:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif s < ds or d <= 0:
            lr = float(lr_peak)
        else:
            prog = min(max(float(s - ds) / float(d), 0.0), 1.0)
            lr = float(lr_end) + (float(lr_peak) - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif d <= w:
            lr = float(lr_peak)
        else:
            prog = min(max(float(s - w) / float(d - w), 0.0), 1.0)
            lr = float(lr_end) + (float(lr_peak) - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return float(lr * float(lr_mult))


def eval_lr_schedule_mx(
    step: mx.array,
    *,
    lr_init: float,
    lr_peak: float,
    lr_end: float,
    warmup_steps: int = 0,
    decay_steps: int = 35000,
    lr_mid: float = 0.0,
    lr_mid_step: int = 0,
    decay_start: int = 0,
    lr_mult: float | mx.array = 1.0,
) -> mx.array:
    """Device-side ``mx.compile``-friendly 2-segment anytime cosine LR schedule."""
    sf = step.astype(mx.float32)
    w = float(warmup_steps)
    d = float(decay_steps)
    ds = float(decay_start)
    lm = float(lr_mid)
    lms = float(lr_mid_step)
    li = float(lr_init)
    lp = float(lr_peak)
    le = float(lr_end)

    if lm > 0.0 and lms > w and ds <= 0.0:
        prog1 = mx.clip((sf - w) / max(lms - w, 1.0), 0.0, 1.0)
        seg1 = lm + (lp - lm) * 0.5 * (1.0 + mx.cos(math.pi * prog1))
        if d <= lms:
            seg2 = mx.array(lm, dtype=mx.float32)
        else:
            prog2 = mx.clip((sf - lms) / max(d - lms, 1.0), 0.0, 1.0)
            seg2 = le + (lm - le) * 0.5 * (1.0 + mx.cos(math.pi * prog2))
        lr = mx.where(sf < lms, seg1, seg2)
        if w > 0.0:
            wu = li + (lp - li) * ((sf + 1.0) / w)
            lr = mx.where(sf < w, wu, lr)
    elif ds > 0.0:
        if d <= 0.0:
            lr = mx.array(lp, dtype=mx.float32)
        else:
            prog = mx.clip((sf - ds) / d, 0.0, 1.0)
            cos_lr = le + (lp - le) * 0.5 * (1.0 + mx.cos(math.pi * prog))
            lr = mx.where(sf < ds, lp, cos_lr)
        if w > 0.0:
            wu = li + (lp - li) * ((sf + 1.0) / w)
            lr = mx.where(sf < w, wu, lr)
    else:
        if d <= w:
            lr = mx.array(lp, dtype=mx.float32)
        else:
            prog = mx.clip((sf - w) / max(d - w, 1.0), 0.0, 1.0)
            lr = le + (lp - le) * 0.5 * (1.0 + mx.cos(math.pi * prog))
        if w > 0.0:
            wu = li + (lp - li) * ((sf + 1.0) / w)
            lr = mx.where(sf < w, wu, lr)

    return lr * lr_mult


def eval_ema_tau(
    step: int,
    *,
    tau: float = 0.004,
    tau_start: float | None = 0.18,
    tau_mid: float = 0.007,
    ema_mid_steps: int = 3200,
    ema_end_steps: int = 13000,
    ema_ramp_steps: int = 5500,
) -> float:
    """Exact decreasing-tau anytime EMA schedule with warmup cap ``d_wu = t / (t + 7)``.

    Frozen actor EMA defaults: ``0.18 -> 0.007 @ 3200 -> 0.004 @ 13000``.
    """
    anneal = (tau_start is not None) and (
        (int(ema_ramp_steps) > 0) or (float(tau_mid) > 0.0 and int(ema_mid_steps) > 0)
    )
    if not anneal:
        return float(tau)
    sf = float(step)
    ts = float(tau_start) if tau_start is not None else float(tau)
    tm = float(tau_mid)
    ms = float(ema_mid_steps)
    es = float(ema_end_steps)
    if tm > 0.0 and ms > 0.0:
        if sf <= ms:
            frac = min(max(sf / ms, 0.0), 1.0)
            d_tgt = (1.0 - ts) + ((1.0 - tm) - (1.0 - ts)) * frac
        elif es > ms:
            frac = min(max((sf - ms) / (es - ms), 0.0), 1.0)
            d_tgt = (1.0 - tm) + ((1.0 - float(tau)) - (1.0 - tm)) * frac
        else:
            d_tgt = 1.0 - tm
    else:
        frac = min(max((sf - 1.0) / float(max(int(ema_ramp_steps), 1)), 0.0), 1.0)
        d_tgt = (1.0 - ts) + ((1.0 - float(tau)) - (1.0 - ts)) * frac
    d_wu = sf / (sf + 7.0)
    return float(1.0 - min(d_tgt, d_wu))


def eval_ema_tau_mx(
    step: mx.array,
    *,
    tau: float = 0.004,
    tau_start: float | None = 0.18,
    tau_mid: float = 0.007,
    ema_mid_steps: int = 3200,
    ema_end_steps: int = 13000,
    ema_ramp_steps: int = 5500,
) -> mx.array:
    """Device-side ``mx.compile``-friendly decreasing-tau anytime EMA schedule."""
    anneal = (tau_start is not None) and (
        (int(ema_ramp_steps) > 0) or (float(tau_mid) > 0.0 and int(ema_mid_steps) > 0)
    )
    if not anneal:
        return mx.array(float(tau), dtype=mx.float32)
    sf = step.astype(mx.float32)
    ts = float(tau_start) if tau_start is not None else float(tau)
    tm = float(tau_mid)
    ms = float(ema_mid_steps)
    es = float(ema_end_steps)
    if tm > 0.0 and ms > 0.0:
        frac1 = mx.clip(sf / ms, 0.0, 1.0)
        d1 = (1.0 - ts) + ((1.0 - tm) - (1.0 - ts)) * frac1
        if es > ms:
            frac2 = mx.clip((sf - ms) / (es - ms), 0.0, 1.0)
            d2 = (1.0 - tm) + ((1.0 - float(tau)) - (1.0 - tm)) * frac2
        else:
            d2 = mx.array(1.0 - tm, dtype=mx.float32)
        d_tgt = mx.where(sf <= ms, d1, d2)
    else:
        frac = mx.clip((sf - 1.0) / float(max(int(ema_ramp_steps), 1)), 0.0, 1.0)
        d_tgt = (1.0 - ts) + ((1.0 - float(tau)) - (1.0 - ts)) * frac
    d_wu = sf / (sf + 7.0)
    return 1.0 - mx.minimum(d_tgt, d_wu)


def ema_update_tree(target_params: Any, online_params: Any, tau: float | mx.array) -> Any:
    """Pure functional Polyak EMA tree update: ``tgt + tau * (online - tgt)``."""
    if isinstance(target_params, dict):
        return {k: ema_update_tree(target_params[k], online_params[k], tau) for k in target_params}
    if isinstance(target_params, list):
        return [ema_update_tree(t, o, tau) for t, o in zip(target_params, online_params, strict=True)]
    return target_params + tau * (online_params - target_params)


# ============================================================================
# 2. Polar Express 3-Step Newton-Schulz & Z2 Block NorMuon
# ============================================================================


def _polar_ns_core(x_in: mx.array, *, steps: int = 3, compute_dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """Run Polar Express quintic Newton-Schulz iterations on already-normalized matrix ``x_in``."""
    tall = x_in.shape[-2] > x_in.shape[-1]
    x = mx.swapaxes(x_in, -1, -2) if tall else x_in
    k_orig = int(x.shape[-1])
    k_pad = (-k_orig) % 8
    if k_pad != 0:
        x = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, k_pad)])
    x = x.astype(compute_dtype)

    coeffs = POLAR_COEFFS[: max(1, min(int(steps), 3))]
    n_steps = len(coeffs)
    for idx_s, (a, b, c) in enumerate(coeffs):
        if idx_s < n_steps - 1:
            a = a / 1.01
            b = b / (1.01 ** 3)
            c = c / (1.01 ** 5)
        a_mat = x @ mx.swapaxes(x, -1, -2)
        aa = a_mat @ a_mat
        b_mat = (b * a_mat.astype(mx.float32) + c * aa.astype(mx.float32)).astype(compute_dtype)
        bx = b_mat @ x
        x = (a * x.astype(mx.float32) + bx.astype(mx.float32)).astype(compute_dtype)

    if k_pad != 0:
        x = x[..., :k_orig]
    if tall:
        x = mx.swapaxes(x, -1, -2)
    return x.astype(mx.float32)


def polar_ns_matrix(
    g: mx.array,
    *,
    steps: int = 3,
    eps: float = 1e-7,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Polar Express 3-step Newton-Schulz on a single or batched matrix ``[..., M, K]``."""
    gf = g.astype(mx.float32)
    nrm = mx.maximum(mx.sqrt(mx.sum(gf * gf, axis=(-2, -1), keepdims=True)), float(eps)) * 1.02
    return _polar_ns_core(gf / nrm, steps=steps, compute_dtype=compute_dtype)


def polar_ns_pair(
    g_p: mx.array,
    g_m: mx.array,
    *,
    steps: int = 3,
    eps: float = 1e-7,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array]:
    """Exact joint Z2 even/odd block Polar Express 3-step Newton-Schulz (75% fewer FLOPs!).

    Uses joint Frobenius norm ``sqrt(||G_+||_F^2 + ||G_-||_F^2) * 1.02`` across the pair
    so singular value normalization matches the full dense symmetric matrix identically.
    """
    gp_f = g_p.astype(mx.float32)
    gm_f = g_m.astype(mx.float32)
    sq = mx.sum(gp_f * gp_f, axis=(-2, -1), keepdims=True) + mx.sum(
        gm_f * gm_f, axis=(-2, -1), keepdims=True
    )
    nrm = mx.maximum(mx.sqrt(sq), float(eps)) * 1.02
    u_p = _polar_ns_core(gp_f / nrm, steps=steps, compute_dtype=compute_dtype)
    u_m = _polar_ns_core(gm_f / nrm, steps=steps, compute_dtype=compute_dtype)
    return u_p, u_m


def normuon_sym_pair_step(
    w_p: mx.array,
    w_m: mx.array,
    g_p: mx.array,
    g_m: mx.array,
    m_p: mx.array,
    m_m: mx.array,
    *,
    lr: float | mx.array,
    full_out_dim: int,
    full_in_dim: int,
    momentum: float = 0.95,
    steps: int = 3,
    muon_lr_mult: float = 1.0,
    weight_decay: float = 0.0,
    white_c_p: mx.array | None = None,
    white_c_m: mx.array | None = None,
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Exact Polar-3 NorMuon update on Z2 even/odd weight blocks ``(w_p, w_m)``.

    Includes:
      1. Nesterov momentum (``momentum=0.95``).
      2. Optional block pre-whitening ``nest @ C^T``.
      3. Joint Polar-3 quintic Newton-Schulz in ``compute_dtype``.
      4. Optional block post-whitening ``U @ C`` with exact joint Frobenius norm preservation.
      5. Exact Parseval per-row RMS equalization across ``(u_p, u_m)``.
      6. Step multiplier ``0.2 * sqrt(max(M, N)) * muon_lr_mult``.
    """
    mom = float(momentum)
    gp_f = g_p.astype(mx.float32)
    gm_f = g_m.astype(mx.float32)

    m_p_new = mom * m_p + (1.0 - mom) * gp_f
    m_m_new = mom * m_m + (1.0 - mom) * gm_f
    nest_p = gp_f + mom * (m_p_new - gp_f)
    nest_m = gm_f + mom * (m_m_new - gm_f)

    is_wh = (white_c_p is not None) and (white_c_m is not None)
    if is_wh:
        assert white_c_p is not None and white_c_m is not None
        cp_c = white_c_p.astype(compute_dtype)
        cm_c = white_c_m.astype(compute_dtype)
        nest_p = (nest_p.astype(compute_dtype) @ mx.swapaxes(cp_c, -1, -2)).astype(mx.float32)
        nest_m = (nest_m.astype(compute_dtype) @ mx.swapaxes(cm_c, -1, -2)).astype(mx.float32)

    u_p, u_m = polar_ns_pair(nest_p, nest_m, steps=steps, compute_dtype=compute_dtype)

    if is_wh:
        assert white_c_p is not None and white_c_m is not None
        cp_c = white_c_p.astype(compute_dtype)
        cm_c = white_c_m.astype(compute_dtype)
        b_p = (u_p.astype(compute_dtype) @ cp_c).astype(mx.float32)
        b_m = (u_m.astype(compute_dtype) @ cm_c).astype(mx.float32)
        u_n = mx.sqrt(
            mx.sum(u_p * u_p, axis=(-2, -1), keepdims=True)
            + mx.sum(u_m * u_m, axis=(-2, -1), keepdims=True)
            + 1e-30
        )
        b_n = mx.sqrt(
            mx.sum(b_p * b_p, axis=(-2, -1), keepdims=True)
            + mx.sum(b_m * b_m, axis=(-2, -1), keepdims=True)
            + 1e-30
        )
        frob_scale = u_n / b_n
        u_p = b_p * frob_scale
        u_m = b_m * frob_scale

    # Exact Parseval per-row RMS equalization matching dense [2M, D_in] NorMuon!
    inv_2d = 0.5 / float(full_in_dim)
    row_msq = (mx.sum(u_p * u_p, axis=-1, keepdims=True) + mx.sum(u_m * u_m, axis=-1, keepdims=True)) * inv_2d
    all_msq = mx.mean(row_msq, axis=-2, keepdims=True)
    rms_scale = mx.sqrt(all_msq + 1e-12) / mx.sqrt(row_msq + 1e-12)
    u_p = u_p * rms_scale
    u_m = u_m * rms_scale

    ratio = 0.2 * math.sqrt(float(max(int(full_out_dim), int(full_in_dim)))) * float(muon_lr_mult)
    step_scale = lr * ratio
    wd = float(weight_decay)
    if wd > 0.0:
        decay = 1.0 - lr * wd
        w_p_new = w_p * decay - step_scale * u_p
        w_m_new = w_m * decay - step_scale * u_m
    else:
        w_p_new = w_p - step_scale * u_p
        w_m_new = w_m - step_scale * u_m

    return w_p_new, w_m_new, m_p_new, m_m_new


# ============================================================================
# 3. Input-Layer Block Cholesky Whitener (Z2 Eigenblock Native)
# ============================================================================


def _chol_inv_lower_safe(mat: mx.array, prev_c: mx.array) -> mx.array:
    """Compute ``L^{-1}`` (lower triangular) where ``mat = L L^T`` on CPU stream with finite guard."""
    # MLX linear algebra (cholesky / tri_inv) executes on CPU stream on Apple Silicon unified memory
    try:
        l_mat = mx.linalg.cholesky(mat, upper=False, stream=mx.cpu)
        c_mat = mx.linalg.tri_inv(l_mat, upper=False, stream=mx.cpu)
        ok = mx.all(mx.isfinite(c_mat))
        return mx.where(ok, c_mat, prev_c)
    except Exception:
        return prev_c


class InputBlockWhitener:
    """Z2 eigenblock Cholesky whitener for actor input layers (``embedder_w`` & ``goal_enc.layers.0``).

    Frozen recipe defaults: ``pi_white=0.2, pi_white_mem=0.95, pi_white_every=10``.
    Refreshes every iteration for ``it <= 20``, then every ``pi_white_every`` iterations.
    """

    def __init__(
        self,
        layer_dims: dict[str, tuple[int, int]],
        *,
        pi_white: float = 0.2,
        pi_white_mem: float = 0.95,
        pi_white_every: int = 10,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ):
        self.pi_white = float(pi_white)
        self.pi_white_mem = float(pi_white_mem)
        self.pi_white_every = max(int(pi_white_every), 1)
        self.compute_dtype = compute_dtype
        self.refresh_count: int = 0

        self.layer_dims = {k: (int(dp), int(dm)) for k, (dp, dm) in layer_dims.items()}
        self.cov: dict[str, tuple[mx.array, mx.array]] = {}
        self.factors: dict[str, tuple[mx.array, mx.array]] = {}
        self._eyes: dict[int, mx.array] = {}
        for name, (dp, dm) in self.layer_dims.items():
            self.cov[name] = (
                mx.zeros((dp, dp), dtype=mx.float32),
                mx.zeros((dm, dm), dtype=mx.float32),
            )
            self.factors[name] = (
                mx.eye(dp, dtype=mx.float32),
                mx.eye(dm, dtype=mx.float32),
            )
            if dp not in self._eyes:
                self._eyes[dp] = mx.eye(dp, dtype=mx.float32)
            if dm not in self._eyes:
                self._eyes[dm] = mx.eye(dm, dtype=mx.float32)

    def should_refresh(self, it_num: int) -> bool:
        if self.pi_white <= 0.0 or not self.layer_dims:
            return False
        it = int(it_num)
        return (it <= 20) or (it % self.pi_white_every == 0)

    def refresh(
        self,
        layer_acts: dict[str, tuple[mx.array, mx.array]],
        it_num: int,
        *,
        stride: int = 1,
    ) -> None:
        """Update EMA covariance & lower-triangular Cholesky inverse factors ``(C_+, C_-)``."""
        if self.pi_white <= 0.0:
            return
        t = self.refresh_count
        if int(it_num) <= 20:
            keep = min(self.pi_white_mem, float(t) / float(t + 1)) if t > 0 else 0.0
        else:
            keep = self.pi_white_mem ** float(self.pi_white_every)
        one_m_keep = 1.0 - keep

        for name, (dp, dm) in self.layer_dims.items():
            if name not in layer_acts:
                continue
            xp, xm = layer_acts[name]
            ap = xp.reshape(-1, dp)[:: max(int(stride), 1)].astype(self.compute_dtype)
            am = xm.reshape(-1, dm)[:: max(int(stride), 1)].astype(self.compute_dtype)
            inv_n = 1.0 / float(max(int(ap.shape[0]), 1))

            sp_now = (mx.swapaxes(ap, -1, -2) @ ap).astype(mx.float32) * inv_n
            sm_now = (mx.swapaxes(am, -1, -2) @ am).astype(mx.float32) * inv_n
            ok_g = mx.all(mx.isfinite(sp_now)) & mx.all(mx.isfinite(sm_now))

            cov_p, cov_m = self.cov[name]
            cov_p = mx.where(ok_g, cov_p * keep + sp_now * one_m_keep, cov_p)
            cov_m = mx.where(ok_g, cov_m * keep + sm_now * one_m_keep, cov_m)
            self.cov[name] = (cov_p, cov_m)

            tr_mean = (mx.sum(mx.diagonal(cov_p)) + mx.sum(mx.diagonal(cov_m))) / float(dp + dm)
            ridge = self.pi_white * tr_mean + 1e-8

            sp_reg = 0.5 * (cov_p + mx.swapaxes(cov_p, -1, -2)) + ridge * self._eyes[dp]
            sm_reg = 0.5 * (cov_m + mx.swapaxes(cov_m, -1, -2)) + ridge * self._eyes[dm]

            prev_cp, prev_cm = self.factors[name]
            cp = _chol_inv_lower_safe(sp_reg, prev_cp)
            cm = _chol_inv_lower_safe(sm_reg, prev_cm)
            self.factors[name] = (cp, cm)

        self.refresh_count += 1


# ============================================================================
# 4. Composite MimicDuo Optimizer (Polar-3 NorMuon + Adam + Clip + Renorm + EMA)
# ============================================================================


@dataclass(frozen=True)
class _MuonPairSpec:
    wp_path: tuple[str | int, ...]
    wm_path: tuple[str | int, ...]
    full_out_dim: int
    full_in_dim: int
    white_key: str | None


@dataclass(frozen=True)
class _AdamLeafSpec:
    path: tuple[str | int, ...]
    half_stored: bool  # True for SymUnitLayerNorm / SymPostRMSNorm / GoalEnc.out_bias


class MimicDuoOptimizer:
    """Frozen MimicDuo composite optimizer: Polar-3 NorMuon + Input Whitening + Adam + Renorm + EMA.

    - Supports both ``FlashSACActor`` (NorMuon on hidden + input matrices with input whitening;
      Adam on heads, norms, biases) and ``FlashSACDoubleCritic`` (NorMuon on SimBa w1/w2;
      Adam on embedder, HL-Gauss head, norms, biases).
    - ``step_functional(params, grads, state, ...)`` is a pure tree transformation compatible with
      ``mx.compile``!
    - ``update(model, grads, target_model=None)`` provides a convenient stateful wrapper.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_init: float = 1.25e-3,
        lr_peak: float = 1.25e-3,
        lr_mid: float = 0.0,
        lr_end: float = 2.0e-5,
        warmup_steps: int = 0,
        lr_mid_step: int = 0,
        decay_steps: int = 35000,
        decay_start: int = 0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_norm: float = 0.0,
        muon_momentum: float = 0.95,
        muon_steps: int = 3,
        muon_lr_mult: float = 1.0,
        pi_muon_in: bool = True,
        pi_white: float = 0.0,
        pi_white_mem: float = 0.95,
        pi_white_every: int = 10,
        pi_white_in_only: bool = True,
        ema_tau: float = 0.0,
        ema_tau_start: float | None = None,
        ema_tau_mid: float = 0.0,
        ema_mid_steps: int = 0,
        ema_end_steps: int = 0,
        ema_ramp_steps: int = 5500,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ):
        self.lr_init = float(lr_init)
        self.lr_peak = float(lr_peak)
        self.lr_mid = float(lr_mid)
        self.lr_end = float(lr_end)
        self.warmup_steps = int(warmup_steps)
        self.lr_mid_step = int(lr_mid_step)
        self.decay_steps = int(decay_steps)
        self.decay_start = int(decay_start)

        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_norm = float(max_norm)

        self.muon_momentum = float(muon_momentum)
        self.muon_steps = max(1, min(int(muon_steps), 3))
        self.muon_lr_mult = float(muon_lr_mult)
        self.pi_muon_in = bool(pi_muon_in or (float(pi_white) > 0.0))
        self.pi_white = float(pi_white)
        self.pi_white_in_only = bool(pi_white_in_only)

        self.ema_tau = float(ema_tau)
        self.ema_tau_start = ema_tau_start
        self.ema_tau_mid = float(ema_tau_mid)
        self.ema_mid_steps = int(ema_mid_steps)
        self.ema_end_steps = int(ema_end_steps)
        self.ema_ramp_steps = int(ema_ramp_steps)
        self.compute_dtype = compute_dtype

        self.renormalizer = RowRenormalizer(model)
        self._muon_specs: list[_MuonPairSpec] = []
        self._adam_specs: list[_AdamLeafSpec] = []
        self._white_dims: dict[str, tuple[int, int]] = {}

        self._classify_model_params(model)
        self.whitener: InputBlockWhitener | None = (
            InputBlockWhitener(
                self._white_dims,
                pi_white=self.pi_white,
                pi_white_mem=pi_white_mem,
                pi_white_every=pi_white_every,
                compute_dtype=compute_dtype,
            )
            if (self.pi_white > 0.0 and self._white_dims)
            else None
        )
        self.state = self.init_state(model.trainable_parameters())

    def _classify_model_params(self, model: nn.Module) -> None:
        muon_paths: set[tuple[str | int, ...]] = set()
        half_stored_paths: set[tuple[str | int, ...]] = set()

        def _register_muon(lin: UnitLinear, prefix: tuple[str | int, ...], white_key: str | None) -> None:
            if not (lin.is_sym and lin.has_minus):
                return
            wp_p = prefix + ("w_plus",)
            wm_p = prefix + ("w_minus",)
            muon_paths.add(wp_p)
            muon_paths.add(wm_p)
            self._muon_specs.append(
                _MuonPairSpec(
                    wp_path=wp_p,
                    wm_path=wm_p,
                    full_out_dim=lin.out_dim,
                    full_in_dim=lin.in_dim,
                    white_key=white_key,
                )
            )
            if white_key is not None:
                assert lin._in_basis is not None
                self._white_dims[white_key] = (lin._in_basis.d_plus, lin._in_basis.d_minus)

        if isinstance(model, FlashSACActor):
            if model.goal_enc is not None:
                for i, lin in enumerate(model.goal_enc.layers):
                    if i == 0 and self.pi_muon_in:
                        wk = "goal_enc.layers.0" if self.pi_white > 0.0 else None
                        _register_muon(lin, ("goal_enc", "layers", i), wk)
                    elif i >= 1:
                        wk = f"goal_enc.layers.{i}" if (self.pi_white > 0.0 and not self.pi_white_in_only) else None
                        _register_muon(lin, ("goal_enc", "layers", i), wk)
                if self.pi_muon_in:
                    wk = (
                        "goal_enc.layers.0"
                        if (self.pi_white > 0.0 and len(model.goal_enc.layers) == 0)
                        else ("goal_enc.out_w" if (self.pi_white > 0.0 and not self.pi_white_in_only) else None)
                    )
                    _register_muon(model.goal_enc.out_w, ("goal_enc", "out_w"), wk)
            if self.pi_muon_in:
                wk = "embedder_w" if self.pi_white > 0.0 else None
                _register_muon(model.embedder_w, ("embedder_w",), wk)
            for i, layer in enumerate(model.pyramid):
                wk = f"pyramid.{i}.w" if (self.pi_white > 0.0 and not self.pi_white_in_only) else None
                _register_muon(layer.w, ("pyramid", i, "w"), wk)
        elif isinstance(model, FlashSACDoubleCritic):
            for i, block in enumerate(model.encoder):
                _register_muon(block.w1, ("encoder", i, "w1"), None)
                _register_muon(block.w2, ("encoder", i, "w2"), None)
        else:
            # Generic fallback: all symmetric 2D/3D UnitLinear with swap output get NorMuon
            def _scan_muon(mod: Any, prefix: tuple[str | int, ...]) -> None:
                if isinstance(mod, UnitLinear) and mod.is_sym and mod.has_minus and mod._out_basis is not None and mod._out_basis.is_swap:
                    _register_muon(mod, prefix, None)
                    return
                if isinstance(mod, nn.Module):
                    for k, v in mod.children().items():
                        if isinstance(v, nn.Module):
                            _scan_muon(v, prefix + (k,))
                        elif isinstance(v, list):
                            for idx, e in enumerate(v):
                                _scan_muon(e, prefix + (k, idx))
                        elif isinstance(v, dict):
                            for dk, dv in v.items():
                                _scan_muon(dv, prefix + (k, dk))
                        else:
                            _scan_muon(v, prefix + (k,))
            _scan_muon(model, ())

        # Identify half-stored symmetric 1D params (SymUnitLayerNorm, SymPostRMSNorm, GoalEnc.out_bias)
        def _scan_half(mod: Any, prefix: tuple[str | int, ...]) -> None:
            if isinstance(mod, SymUnitLayerNorm):
                half_stored_paths.add(prefix + ("weight",))
                half_stored_paths.add(prefix + ("bias",))
                return
            if isinstance(mod, SymPostRMSNorm):
                half_stored_paths.add(prefix + ("weight",))
                return
            if isinstance(mod, GoalBottleneckEncoder):
                half_stored_paths.add(prefix + ("out_bias",))
            if isinstance(mod, nn.Module):
                for k, v in mod.children().items():
                    if isinstance(v, nn.Module):
                        _scan_half(v, prefix + (k,))
                    elif isinstance(v, list):
                        for idx, e in enumerate(v):
                            _scan_half(e, prefix + (k, idx))
                    elif isinstance(v, dict):
                        for dk, dv in v.items():
                            _scan_half(dv, prefix + (k, dk))
                    else:
                        _scan_half(v, prefix + (k,))
        _scan_half(model, ())

        # Collect all remaining trainable leaf paths as Adam params
        def _collect_leaves(tree: Any, prefix: tuple[str | int, ...]) -> None:
            if isinstance(tree, dict):
                for k, v in tree.items():
                    _collect_leaves(v, prefix + (k,))
            elif isinstance(tree, list):
                for i, v in enumerate(tree):
                    _collect_leaves(v, prefix + (i,))
            elif isinstance(tree, mx.array):
                if prefix not in muon_paths:
                    self._adam_specs.append(
                        _AdamLeafSpec(path=prefix, half_stored=(prefix in half_stored_paths))
                    )
        _collect_leaves(model.trainable_parameters(), ())

    def init_state(self, params: dict[str, Any]) -> dict[str, Any]:
        """Create zero-initialized FP32 optimizer state tree."""
        muon_m: list[tuple[mx.array, mx.array]] = []
        for spec in self._muon_specs:
            wp = _get_tree_value(params, spec.wp_path)
            wm = _get_tree_value(params, spec.wm_path)
            muon_m.append((mx.zeros_like(wp), mx.zeros_like(wm)))
        adam_m: list[mx.array] = []
        adam_v: list[mx.array] = []
        for spec in self._adam_specs:
            p = _get_tree_value(params, spec.path)
            adam_m.append(mx.zeros_like(p))
            adam_v.append(mx.zeros_like(p))
        return {
            "step": mx.array(0, dtype=mx.int32),
            "muon_m": muon_m,
            "adam_m": adam_m,
            "adam_v": adam_v,
        }

    def current_lr(self, step_override: int | None = None) -> float:
        step_i = int(self.state["step"].item()) if step_override is None else int(step_override)
        s = max(step_i - 1, 0) if step_override is None else max(step_i, 0)
        return eval_lr_schedule(
            s,
            lr_init=self.lr_init,
            lr_peak=self.lr_peak,
            lr_end=self.lr_end,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            lr_mid=self.lr_mid,
            lr_mid_step=self.lr_mid_step,
            decay_start=self.decay_start,
        )

    def _compute_grad_scale(self, grads: dict[str, Any]) -> mx.array:
        if self.max_norm <= 0.0:
            return mx.array(1.0, dtype=mx.float32)
        sq = mx.array(0.0, dtype=mx.float32)
        for spec in self._muon_specs:
            gp = _get_tree_value(grads, spec.wp_path).astype(mx.float32)
            gm = _get_tree_value(grads, spec.wm_path).astype(mx.float32)
            sq = sq + mx.sum(gp * gp) + mx.sum(gm * gm)
        for spec in self._adam_specs:
            g = _get_tree_value(grads, spec.path).astype(mx.float32)
            # Half-stored symmetric params: dense grad is [0.5*g, 0.5*g], norm^2 = 0.5 * sum(g^2)
            w_factor = 0.5 if spec.half_stored else 1.0
            sq = sq + w_factor * mx.sum(g * g)
        gn = mx.sqrt(sq)
        return mx.where(gn > self.max_norm, self.max_norm / (gn + 1e-6), 1.0)

    def step_functional(
        self,
        params: dict[str, Any],
        grads: dict[str, Any],
        state: dict[str, Any],
        *,
        white_factors: dict[str, tuple[mx.array, mx.array]] | None = None,
        target_params: dict[str, Any] | None = None,
        do_renorm: bool = True,
        do_polyak: bool = True,
        lr_mult: float | mx.array = 1.0,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Pure functional optimizer step (100% ``mx.compile``-friendly!)."""
        step_i = state["step"]
        t = (step_i + 1).astype(mx.float32)
        lr = eval_lr_schedule_mx(
            step_i,
            lr_init=self.lr_init,
            lr_peak=self.lr_peak,
            lr_end=self.lr_end,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            lr_mid=self.lr_mid,
            lr_mid_step=self.lr_mid_step,
            decay_start=self.decay_start,
            lr_mult=lr_mult,
        )
        g_scale = self._compute_grad_scale(grads)

        new_params = _clone_tree_structure(params)

        # 1. Polar-3 NorMuon updates on Z2 even/odd weight blocks
        new_muon_m: list[tuple[mx.array, mx.array]] = []
        wf_map = white_factors if white_factors is not None else {}
        for idx, spec in enumerate(self._muon_specs):
            wp = _get_tree_value(params, spec.wp_path)
            wm = _get_tree_value(params, spec.wm_path)
            gp = _get_tree_value(grads, spec.wp_path) * g_scale
            gm = _get_tree_value(grads, spec.wm_path) * g_scale
            mp, mm = state["muon_m"][idx]
            cp, cm = wf_map.get(spec.white_key, (None, None)) if spec.white_key is not None else (None, None)
            wp_n, wm_n, mp_n, mm_n = normuon_sym_pair_step(
                wp,
                wm,
                gp,
                gm,
                mp,
                mm,
                lr=lr,
                full_out_dim=spec.full_out_dim,
                full_in_dim=spec.full_in_dim,
                momentum=self.muon_momentum,
                steps=self.muon_steps,
                muon_lr_mult=self.muon_lr_mult,
                weight_decay=self.weight_decay,
                white_c_p=cp,
                white_c_m=cm,
                compute_dtype=self.compute_dtype,
            )
            _set_tree_value(new_params, spec.wp_path, wp_n)
            _set_tree_value(new_params, spec.wm_path, wm_n)
            new_muon_m.append((mp_n, mm_n))

        # 2. Adam updates on biases, norms, heads, and non-NorMuon weights
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - mx.power(b1, t)
        bc2 = 1.0 - mx.power(b2, t)
        step_size = lr / bc1
        inv_sqrt_bc2 = mx.rsqrt(bc2)

        new_adam_m: list[mx.array] = []
        new_adam_v: list[mx.array] = []
        for idx, spec in enumerate(self._adam_specs):
            w = _get_tree_value(params, spec.path)
            g = _get_tree_value(grads, spec.path).astype(mx.float32) * g_scale
            if spec.half_stored:
                g = 0.5 * g
            m_old = state["adam_m"][idx]
            v_old = state["adam_v"][idx]
            m_new = b1 * m_old + (1.0 - b1) * g
            v_new = b2 * v_old + (1.0 - b2) * (g * g)
            w_new = w - step_size * m_new / (mx.sqrt(v_new) * inv_sqrt_bc2 + eps)
            _set_tree_value(new_params, spec.path, w_new)
            new_adam_m.append(m_new)
            new_adam_v.append(v_new)

        next_step = step_i + 1
        new_state = {
            "step": next_step,
            "muon_m": new_muon_m,
            "adam_m": new_adam_m,
            "adam_v": new_adam_v,
        }

        # 3. Hyperspherical RowRenormalizer projection
        if do_renorm:
            new_params = self.renormalizer.renormalize_params(new_params)

        # 4. Optional Polyak / decreasing-tau anytime EMA target update
        new_target: dict[str, Any] | None = None
        if target_params is not None:
            if do_polyak and (self.ema_tau > 0.0 or self.ema_tau_start is not None):
                tau_eff = eval_ema_tau_mx(
                    next_step,
                    tau=self.ema_tau,
                    tau_start=self.ema_tau_start,
                    tau_mid=self.ema_tau_mid,
                    ema_mid_steps=self.ema_mid_steps,
                    ema_end_steps=self.ema_end_steps,
                    ema_ramp_steps=self.ema_ramp_steps,
                )
                new_target = ema_update_tree(target_params, new_params, tau_eff)
            else:
                new_target = target_params

        return new_params, new_state, new_target

    def update(
        self,
        model: nn.Module,
        grads: dict[str, Any],
        *,
        target_model: nn.Module | None = None,
        do_renorm: bool = True,
        do_polyak: bool = True,
        lr_mult: float | mx.array = 1.0,
    ) -> None:
        """Stateful convenience wrapper around ``step_functional``."""
        wf = self.whitener.factors if self.whitener is not None else None
        tgt_p = target_model.trainable_parameters() if target_model is not None else None
        new_p, new_s, new_t = self.step_functional(
            model.trainable_parameters(),
            grads,
            self.state,
            white_factors=wf,
            target_params=tgt_p,
            do_renorm=do_renorm,
            do_polyak=do_polyak,
            lr_mult=lr_mult,
        )
        model.update(new_p)
        self.state = new_s
        if target_model is not None and new_t is not None:
            target_model.update(new_t)


# ============================================================================
# 5. 1-Scalar Adam for SAC Entropy Temperature (log_temp)
# ============================================================================


class TemperatureOptimizer:
    """1-scalar Adam for SAC entropy temperature ``log_temp``.

    Frozen paper defaults: ``action_dim=29, target_sigma=0.15, temp_init=0.005``,
    clamped ``log_temp in [-12.0, 4.0]``, ``beta1=0.9, beta2=0.999, eps=1e-8``.
    """

    def __init__(
        self,
        *,
        action_dim: int = 29,
        target_sigma: float = 0.15,
        target_entropy: float | None = None,
        temp_init: float = 0.005,
        lr_init: float = 1.25e-3,
        lr_peak: float = 1.25e-3,
        lr_end: float = 2.0e-5,
        warmup_steps: int = 0,
        decay_steps: int = 35000,
        log_temp_min: float = -12.0,
        log_temp_max: float = 4.0,
    ):
        self.target_entropy = resolve_target_entropy(
            action_dim=action_dim,
            target_sigma=target_sigma,
            target_entropy=target_entropy,
        )
        self.lr_init = float(lr_init)
        self.lr_peak = float(lr_peak)
        self.lr_end = float(lr_end)
        self.warmup_steps = int(warmup_steps)
        self.decay_steps = int(decay_steps)
        self.log_temp_min = float(log_temp_min)
        self.log_temp_max = float(log_temp_max)

        init_lt = math.log(max(float(temp_init), 1e-6))
        self.state = {
            "log_temp": mx.array(init_lt, dtype=mx.float32),
            "alpha": mx.array(math.exp(init_lt), dtype=mx.float32),
            "m": mx.array(0.0, dtype=mx.float32),
            "v": mx.array(0.0, dtype=mx.float32),
            "step": mx.array(0, dtype=mx.int32),
        }

    @property
    def log_temp(self) -> mx.array:
        return self.state["log_temp"]

    @property
    def alpha(self) -> mx.array:
        return self.state["alpha"]

    def step_functional(
        self,
        entropy: mx.array,
        state: dict[str, mx.array],
    ) -> dict[str, mx.array]:
        """Pure functional 1-scalar Adam step (matches ``_temp_adam_step_kernel``)."""
        step_i = state["step"]
        t = (step_i + 1).astype(mx.float32)
        lr = eval_lr_schedule_mx(
            step_i,
            lr_init=self.lr_init,
            lr_peak=self.lr_peak,
            lr_end=self.lr_end,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )

        lt = state["log_temp"]
        alpha = mx.exp(lt)
        ent = entropy.astype(mx.float32)
        g = alpha * (ent - self.target_entropy)

        is_fin = mx.isfinite(g) & (mx.abs(g) < 1e30)
        g_s = mx.where(is_fin, g, 0.0)
        m_old = state["m"]
        v_old = state["v"]
        m_new = mx.where(is_fin, 0.9 * m_old + 0.1 * g_s, m_old)
        v_new = mx.where(is_fin, 0.999 * v_old + 0.001 * g_s * g_s, v_old)
        bc1 = 1.0 - mx.power(0.9, t)
        bc2 = 1.0 - mx.power(0.999, t)
        lt_upd = lt - (lr / bc1) * m_new / (mx.sqrt(v_new) * mx.rsqrt(bc2) + 1e-8)
        lt_upd = mx.clip(lt_upd, self.log_temp_min, self.log_temp_max)
        lt_out = mx.where(is_fin, lt_upd, lt)

        return {
            "log_temp": lt_out,
            "alpha": mx.exp(lt_out),
            "m": m_new,
            "v": v_new,
            "step": step_i + 1,
        }

    def step(self, entropy: mx.array) -> mx.array:
        """Stateful convenience update; returns updated scalar ``alpha``."""
        self.state = self.step_functional(entropy, self.state)
        return self.state["alpha"]
