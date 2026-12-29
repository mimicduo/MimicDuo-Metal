"""Frozen MimicDuo losses, Soft-TD(lambda) targets, running normalizers, and survival penalty in MLX.

Provides:
- ``hl_gauss_support``, ``hl_gauss_target_probs``, ``hl_gauss_expected_value``, ``hl_gauss_ce_loss``
  (32-bin HL-Gauss, ``v_min=-5.0, v_max=5.0, sigma_ratio=0.75``).
- ``soft_td_lambda_targets`` (``gamma=0.98, td_lambda=0.95``, clipped min-twin bootstrap).
- ``FastRunningNorm`` (parallel Welford + exact Z2 mirror moment pooling, ``eps=1e-2, clip=10.0``).
- ``FastRewardNormalizer`` (``gamma=0.98, g_max=5.0``).
- ``actor_fail_penalty`` & ``actor_fail_penalty_and_grad`` (exact smooth survival boundary penalty
  + analytical gradients w.r.t. ``(dz, dg)`` and ``q``, frozen defaults ``P=0.75, z0=0.25, g0=0.80,
  tau_z=0.015, tau_g=0.03``).
- ``resolve_target_entropy`` (``target_sigma=0.15``).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from mimicduo_metal.nn.sym import SymMap


# ============================================================================
# 1. HL-Gauss Distributional Value Loss & Expected Value
# ============================================================================


def hl_gauss_support(
    num_atoms: int = 32,
    v_min: float = -5.0,
    v_max: float = 5.0,
) -> mx.array:
    """Return HL-Gauss bin centers ``[num_atoms]`` (FP32)."""
    bin_w = (float(v_max) - float(v_min)) / float(num_atoms)
    return mx.array(
        float(v_min) + (np.arange(int(num_atoms), dtype=np.float32) + 0.5) * bin_w,
        dtype=mx.float32,
    )


def hl_gauss_target_probs(
    targets: mx.array,
    *,
    num_atoms: int = 32,
    v_min: float = -5.0,
    v_max: float = 5.0,
    sigma_ratio: float = 0.75,
) -> mx.array:
    """Histogram-Loss Gaussian (HL-Gauss) two-sided truncated Gaussian target distribution.

    Args:
        targets: Scalar target values of shape ``[...]``.
        num_atoms: Number of categorical bins (default 32).
        v_min: Support lower bound (default -5.0).
        v_max: Support upper bound (default 5.0).
        sigma_ratio: Gaussian std in units of bin width (default 0.75).

    Returns:
        Normalized target probabilities of shape ``[..., num_atoms]`` (FP32).
    """
    y = mx.clip(targets.astype(mx.float32), float(v_min), float(v_max))
    bin_w = (float(v_max) - float(v_min)) / float(num_atoms)
    sigma = float(sigma_ratio) * bin_w
    inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

    edges = float(v_min) + mx.arange(int(num_atoms) + 1, dtype=mx.float32) * bin_w
    cdf = 0.5 * mx.erf((edges - y[..., None]) * inv_sqrt2_sigma)
    tp_raw = mx.maximum(cdf[..., 1:] - cdf[..., :-1], 0.0)
    tp = tp_raw / mx.maximum(mx.sum(tp_raw, axis=-1, keepdims=True), 1e-12)
    return tp


def hl_gauss_expected_value(
    logits: mx.array,
    *,
    num_atoms: int = 32,
    v_min: float = -5.0,
    v_max: float = 5.0,
) -> mx.array:
    """Compute expected value ``sum_k softmax(logits)_k * support_k`` in FP32."""
    logits_f = logits.astype(mx.float32)
    probs = mx.softmax(logits_f, axis=-1)
    supp = hl_gauss_support(num_atoms=num_atoms, v_min=v_min, v_max=v_max)
    return mx.sum(probs * supp, axis=-1)


def hl_gauss_ce_loss(
    logits: mx.array,
    targets: mx.array,
    valid: mx.array | None = None,
    *,
    num_atoms: int = 32,
    v_min: float = -5.0,
    v_max: float = 5.0,
    sigma_ratio: float = 0.75,
) -> mx.array:
    """HL-Gauss cross-entropy loss for single ``[B, K]`` or ensemble ``[E, B, K]`` logits.

    Matches ``_hlg_target_val_ce_dlogits_kernel``:
      ``loss = mean_{e, b}( -sum_k tp[b, k] * log_softmax(logits[e, b])[k] * valid[b] )``.
    """
    logits_f = logits.astype(mx.float32)
    log_probs = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
    tp = mx.stop_gradient(
        hl_gauss_target_probs(
            targets,
            num_atoms=num_atoms,
            v_min=v_min,
            v_max=v_max,
            sigma_ratio=sigma_ratio,
        )
    )
    if logits_f.ndim == tp.ndim + 1:
        tp = tp[None, ...]
    ce = -mx.sum(tp * log_probs, axis=-1)
    if valid is not None:
        v_mask = valid.astype(mx.float32)
        if ce.ndim == v_mask.ndim + 1:
            v_mask = v_mask[None, ...]
        ce = ce * v_mask
    return mx.mean(ce)


# ============================================================================
# 2. Soft-TD(lambda) Multi-Step Return Targets
# ============================================================================

_SOFT_TD_LAMBDA_SRC = """
    uint w = thread_position_in_grid.x;
    uint H = rew_shape[0];
    uint W = rew_shape[1];
    if (w >= W) return;

    float gam = scalars[0];
    float lam = scalars[1];
    float one_m_lam = 1.0f - lam;
    float v_bound = scalars[2];
    float rscale = rscale_arr[0];
    float alpha = alpha_arr[0];

    float g_next = 0.0f;
    bool td_ok = true;

    for (int k = int(H) - 1; k >= 0; k--) {
        uint idx = uint(k) * W + w;
        float r_soft = float(rew[idx]) * rscale;
        if (HAS_LOGP) {
            r_soft -= alpha * float(logp[idx]);
        }
        bool t_k = (term[idx] != 0);
        bool d_k = (done[idx] != 0);
        bool tr_k = (trunc[idx] != 0);
        bool b_k = (bad[idx] != 0);

        float v_nxt;
        if (TWIN_V) {
            float v0 = float(v_next[idx]);
            float v1 = float(v_next[H * W + idx]);
            v_nxt = min(v0, v1);
        } else {
            v_nxt = float(v_next[idx]);
        }
        if (HAS_VBOUND) {
            v_nxt = clamp(v_nxt, -v_bound, v_bound);
        }

        float nt = t_k ? 0.0f : 1.0f;
        float g_k;
        bool ok_k;
        if (k == int(H) - 1) {
            g_k = r_soft + gam * nt * v_nxt;
            ok_k = !b_k;
        } else if (HAS_CEND) {
            bool c_k = (cend[idx] != 0);
            float cont_boot = one_m_lam * v_nxt + lam * g_next;
            float boot_term = d_k ? v_nxt : cont_boot;
            g_k = r_soft + gam * nt * boot_term;
            ok_k = (!b_k) && (t_k || c_k || ((!tr_k) && td_ok));
        } else {
            float nd = d_k ? 0.0f : 1.0f;
            g_k = r_soft + gam * nt * nd * (one_m_lam * v_nxt + lam * g_next);
            ok_k = (!b_k) && (!tr_k) && (t_k || td_ok);
        }
        if (HAS_VBOUND) {
            g_k = clamp(g_k, -v_bound, v_bound);
        }
        v_targ[idx] = g_k;
        v_valid[idx] = ok_k ? 1.0f : 0.0f;
        g_next = g_k;
        td_ok = ok_k;
    }
"""

_soft_td_lambda_k = mx.fast.metal_kernel(
    name="mimicduo_soft_td_lambda",
    input_names=[
        "rew",
        "term",
        "done",
        "trunc",
        "bad",
        "v_next",
        "logp",
        "cend",
        "rscale_arr",
        "alpha_arr",
        "scalars",
    ],
    output_names=["v_targ", "v_valid"],
    source=_SOFT_TD_LAMBDA_SRC,
)

_DUMMY_F32_1 = mx.zeros((1,), dtype=mx.float32)
_DUMMY_U8_1 = mx.zeros((1,), dtype=mx.uint8)


def soft_td_lambda_targets(
    rew: mx.array,
    term: mx.array,
    done: mx.array,
    trunc: mx.array,
    bad: mx.array,
    v_next: mx.array,
    *,
    rscale: float | mx.array = 1.0,
    alpha: float | mx.array = 0.0,
    logp: mx.array | None = None,
    cend: mx.array | None = None,
    gamma: float = 0.98,
    td_lambda: float = 0.95,
    v_bound: float | None = 5.0,
) -> tuple[mx.array, mx.array]:
    """Compute exact Soft-TD(lambda) targets and valid masks over rollout horizon ``[H, W]``.

    Args:
        rew: Raw rewards ``[H, W]``.
        term: True failure termination flags ``[H, W]`` (bool/float).
        done: Episode done flags (term | trunc | clip_end) ``[H, W]``.
        trunc: Time-limit truncation flags ``[H, W]``.
        bad: Non-finite / invalid transition flags ``[H, W]``.
        v_next: Bootstrap values ``[H, W]`` OR twin target values ``[2, H, W]``
            (when 3D, automatically reduces via ``clip(min(V1_tgt, V2_tgt), -v_bound, v_bound)``).
        rscale: Reward normalizer scale ``1 / denom``.
        alpha: Entropy temperature scalar.
        logp: Optional policy log-probabilities ``[H, W]`` for soft max-ent reward.
        cend: Optional clip-end (pre-reset) flags ``[H, W]``.
        gamma: Discount factor (frozen recipe: ``0.98``).
        td_lambda: TD(lambda) trace decay (frozen recipe: ``0.95``).
        v_bound: Symmetric value clip bound (frozen recipe: ``5.0``).

    Returns:
        ``(v_targ [H, W] float32, v_valid [H, W] float32)``.
    """
    rew_f = rew.astype(mx.float32)
    h_steps = int(rew_f.shape[0])
    w_envs = int(rew_f.shape[1])

    if mx.default_device().type == mx.DeviceType.gpu and h_steps > 0 and w_envs > 0:
        has_logp = logp is not None
        has_cend = cend is not None
        twin_v = v_next.ndim == 3
        has_vb = v_bound is not None
        rscale_arr = (
            rscale.astype(mx.float32).reshape(1)
            if isinstance(rscale, mx.array)
            else mx.array([float(rscale)], dtype=mx.float32)
        )
        alpha_arr = (
            alpha.astype(mx.float32).reshape(1)
            if isinstance(alpha, mx.array)
            else mx.array([float(alpha)], dtype=mx.float32)
        )
        scalars = mx.array(
            [float(gamma), float(td_lambda), float(v_bound) if has_vb else 0.0],
            dtype=mx.float32,
        )
        tgx = 256
        gx = ((w_envs + tgx - 1) // tgx) * tgx
        vt, vv = _soft_td_lambda_k(
            inputs=[
                rew_f,
                term.astype(mx.uint8),
                done.astype(mx.uint8),
                trunc.astype(mx.uint8),
                bad.astype(mx.uint8),
                v_next.astype(mx.float32),
                logp.astype(mx.float32) if has_logp else _DUMMY_F32_1,
                cend.astype(mx.uint8) if has_cend else _DUMMY_U8_1,
                rscale_arr,
                alpha_arr,
                scalars,
            ],
            template=[
                ("HAS_LOGP", has_logp),
                ("HAS_CEND", has_cend),
                ("TWIN_V", twin_v),
                ("HAS_VBOUND", has_vb),
            ],
            grid=(gx, 1, 1),
            threadgroup=(tgx, 1, 1),
            output_shapes=[(h_steps, w_envs), (h_steps, w_envs)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return vt, vv

    term_b = term.astype(mx.bool_)
    done_b = done.astype(mx.bool_)
    trunc_b = trunc.astype(mx.bool_)
    bad_b = bad.astype(mx.bool_)
    cend_b = cend.astype(mx.bool_) if cend is not None else None

    if v_next.ndim == 3:
        v_nxt_all = mx.minimum(v_next[0], v_next[1]).astype(mx.float32)
    else:
        v_nxt_all = v_next.astype(mx.float32)
    if v_bound is not None:
        v_nxt_all = mx.clip(v_nxt_all, -float(v_bound), float(v_bound))

    r_soft_all = rew_f * rscale
    if logp is not None:
        r_soft_all = r_soft_all - alpha * logp.astype(mx.float32)

    g_f = float(gamma)
    lam_f = float(td_lambda)
    one_m_lam = 1.0 - lam_f

    v_targs: list[mx.array] = [mx.zeros((w_envs,), dtype=mx.float32)] * h_steps
    v_valids: list[mx.array] = [mx.zeros((w_envs,), dtype=mx.float32)] * h_steps

    g_next = mx.zeros((w_envs,), dtype=mx.float32)
    td_ok = mx.ones((w_envs,), dtype=mx.bool_)

    for k in range(h_steps - 1, -1, -1):
        r_soft = r_soft_all[k]
        t_k = term_b[k]
        d_k = done_b[k]
        tr_k = trunc_b[k]
        b_k = bad_b[k]
        v_nxt = v_nxt_all[k]
        not_term = mx.where(t_k, 0.0, 1.0)
        not_done = mx.where(d_k, 0.0, 1.0)

        if k == h_steps - 1:
            g_k = r_soft + g_f * not_term * v_nxt
            ok_k = mx.logical_not(b_k)
        else:
            if cend_b is not None:
                c_k = cend_b[k]
                cont_boot = one_m_lam * v_nxt + lam_f * g_next
                boot_term = mx.where(d_k, v_nxt, cont_boot)
                g_k = r_soft + g_f * not_term * boot_term
                ok_k = mx.logical_not(b_k) & (t_k | c_k | (mx.logical_not(tr_k) & td_ok))
            else:
                g_k = r_soft + g_f * not_term * not_done * (one_m_lam * v_nxt + lam_f * g_next)
                ok_k = mx.logical_not(b_k) & mx.logical_not(tr_k) & (t_k | td_ok)

        if v_bound is not None:
            g_k = mx.clip(g_k, -float(v_bound), float(v_bound))

        v_targs[k] = g_k
        v_valids[k] = mx.where(ok_k, 1.0, 0.0)
        g_next = g_k
        td_ok = ok_k

    return mx.stack(v_targs, axis=0), mx.stack(v_valids, axis=0)


# ============================================================================
# 3. Mirror-Pooled Running Observation Normalizer
# ============================================================================


class FastRunningNorm:
    """Online per-channel running normalizer with exact Z2 mirror moment pooling.

    Frozen recipe defaults: ``eps=1e-2, clip=10.0, max_count=2e8``.
    Differentiable through ``normalize(x)`` (exact clamp gradient) and ``mx.compile``-safe.
    """

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-2,
        clip: float = 10.0,
        max_count: float = 2e8,
        sym_map: SymMap | None = None,
        freeze_slice: tuple[int, int] | None = None,
    ):
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.max_count = float(max_count)

        if freeze_slice is not None and int(freeze_slice[1]) > int(freeze_slice[0]):
            self.freeze_lo = max(0, int(freeze_slice[0]))
            self.freeze_hi = min(self.dim, int(freeze_slice[1]))
            f_mask = np.zeros(self.dim, dtype=bool)
            f_mask[self.freeze_lo : self.freeze_hi] = True
            self._freeze_mask: mx.array | None = mx.array(f_mask, dtype=mx.bool_)
        else:
            self.freeze_lo = 0
            self.freeze_hi = 0
            self._freeze_mask = None

        self.mean = mx.zeros((self.dim,), dtype=mx.float32)
        self.var = mx.ones((self.dim,), dtype=mx.float32)
        init_istd = 1.0 / math.sqrt(1.0 + self.eps)
        self.inv_std = mx.full((self.dim,), init_istd, dtype=mx.float32)
        if self._freeze_mask is not None:
            self.inv_std = mx.where(self._freeze_mask, 1.0, self.inv_std)
        self.count = mx.array(0.0, dtype=mx.float32)

        self.sym_perm: mx.array | None = (
            mx.array(np.asarray(sym_map[0], dtype=np.int32), dtype=mx.int32)
            if sym_map is not None
            else None
        )
        self.sym_sign: mx.array | None = (
            mx.array(np.asarray(sym_map[1], dtype=np.float32), dtype=mx.float32)
            if sym_map is not None
            else None
        )

    def update(self, x: mx.array) -> None:
        """Exact parallel Welford merge + mirror moment pooling (data union mirror(data))."""
        xf = x.astype(mx.float32)
        if xf.ndim > 2:
            xf = xf.reshape(-1, self.dim)
        b = float(xf.shape[0])
        if b <= 0.0:
            return

        b_mean = mx.mean(xf, axis=0)
        dx = xf - b_mean[None, :]
        b_var = mx.mean(dx * dx, axis=0)

        active = self.count < self.max_count
        old_c = self.count
        new_c = old_c + b
        denom = mx.maximum(new_c, 1.0)
        delta = b_mean - self.mean
        mu_next = self.mean + delta * (b / denom)
        m2 = self.var * old_c + b_var * b + (delta * delta) * (old_c * b / denom)
        var_next = mx.maximum(m2 / denom, 0.0)

        # Exact mirror moment pooling: moments of (X union P X)
        if self.sym_perm is not None and self.sym_sign is not None:
            mu_m = mx.take(mu_next, self.sym_perm, axis=0) * self.sym_sign
            var_m = mx.take(var_next, self.sym_perm, axis=0)
            mu_sym = 0.5 * (mu_next + mu_m)
            var_sym = mx.maximum(0.5 * (var_next + var_m) + 0.25 * (mu_next - mu_m) ** 2, 0.0)
            mu_next = mu_sym
            var_next = var_sym

        mean_out = mx.where(active, mu_next, self.mean)
        var_out = mx.where(active, var_next, self.var)
        count_out = mx.where(active, new_c, old_c)
        istd_out = mx.rsqrt(var_out + self.eps)

        if self._freeze_mask is not None:
            mean_out = mx.where(self._freeze_mask, 0.0, mean_out)
            var_out = mx.where(self._freeze_mask, 1.0, var_out)
            istd_out = mx.where(self._freeze_mask, 1.0, istd_out)

        self.mean = mean_out
        self.var = var_out
        self.inv_std = istd_out
        self.count = count_out

    def normalize(self, x: mx.array, *, out_dtype: mx.Dtype | None = None) -> mx.array:
        """Normalize and clip to ``[-clip, +clip]`` (differentiable w.r.t. ``x``)."""
        xf = x.astype(mx.float32)
        y = (xf - self.mean) * self.inv_std
        y = mx.clip(y, -self.clip, self.clip)
        if out_dtype is not None:
            return y.astype(out_dtype)
        return y

    def __call__(self, x: mx.array, *, out_dtype: mx.Dtype | None = None) -> mx.array:
        return self.normalize(x, out_dtype=out_dtype)

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "eps": self.eps,
            "clip": self.clip,
            "mean": np.array(self.mean, dtype=np.float32),
            "var": np.array(self.var, dtype=np.float32),
            "inv_std": np.array(self.inv_std, dtype=np.float32),
            "count": float(self.count.item()),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.mean = mx.array(np.asarray(sd["mean"], dtype=np.float32), dtype=mx.float32)
        self.var = mx.array(np.asarray(sd["var"], dtype=np.float32), dtype=mx.float32)
        self.inv_std = mx.array(np.asarray(sd["inv_std"], dtype=np.float32), dtype=mx.float32)
        self.count = mx.array(float(sd["count"]), dtype=mx.float32)


# ============================================================================
# 4. Return-Based Reward Normalizer
# ============================================================================

_REW_NORM_SCAN_SRC = """
    uint w = thread_position_in_grid.x;
    uint T = rew_shape[0];
    uint W = rew_shape[1];
    if (w >= W) return;

    float gam = gamma_arr[0];
    float g = g_r_in[w];
    for (uint s = 0; s < T; s++) {
        uint idx = s * W + w;
        float d = clamp(float(dn[idx]), 0.0f, 1.0f);
        g = g * (gam * (1.0f - d)) + float(rew[idx]);
        g_r_all[idx] = g;
    }
    g_r_out[w] = g;
"""

_rew_norm_scan_k = mx.fast.metal_kernel(
    name="mimicduo_rew_norm_scan",
    input_names=["rew", "dn", "g_r_in", "gamma_arr"],
    output_names=["g_r_all", "g_r_out"],
    source=_REW_NORM_SCAN_SRC,
)


class FastRewardNormalizer:
    """Discounted-return RMS + max-return bounded reward normalizer (``gamma=0.98, g_max=5.0``)."""

    def __init__(
        self,
        gamma: float = 0.98,
        g_max: float = 5.0,
        *,
        eps: float = 1e-8,
    ):
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self._gamma_arr = mx.array([self.gamma], dtype=mx.float32)

        self.mean = mx.array(0.0, dtype=mx.float32)
        self.var = mx.array(1.0, dtype=mx.float32)
        self.count = mx.array(1e-4, dtype=mx.float32)
        self.g_r: mx.array | None = None
        self.g_r_max = mx.array(0.0, dtype=mx.float32)

    def _ensure_g_r(self, num_envs: int) -> None:
        if self.g_r is None or self.g_r.shape != (num_envs,):
            self.g_r = mx.zeros((num_envs,), dtype=mx.float32)

    def update_from_transitions(self, rewards: mx.array, dones: mx.array) -> None:
        """Update running return statistics from ``rewards`` / ``dones`` of shape ``[W]`` or ``[T, W]``."""
        if rewards.size == 0:
            return
        rew = rewards.astype(mx.float32)
        dn = mx.clip(dones.astype(mx.float32), 0.0, 1.0)
        if rew.ndim == 1:
            rew = rew[None, :]
            dn = dn[None, :]
        t_steps, w_envs = int(rew.shape[0]), int(rew.shape[1])
        self._ensure_g_r(w_envs)
        assert self.g_r is not None

        if mx.default_device().type == mx.DeviceType.gpu and t_steps > 0 and w_envs > 0:
            tgx = 256
            gx = ((w_envs + tgx - 1) // tgx) * tgx
            g_r_all, g_r_out = _rew_norm_scan_k(
                inputs=[rew, dn, self.g_r, self._gamma_arr],
                grid=(gx, 1, 1),
                threadgroup=(tgx, 1, 1),
                output_shapes=[(t_steps, w_envs), (w_envs,)],
                output_dtypes=[mx.float32, mx.float32],
            )
            # Parallel Welford is exactly associative: merging T*W samples once == T sequential merges of W!
            bc = float(t_steps * w_envs)
            bm = mx.mean(g_r_all)
            dx = g_r_all - bm
            bv = mx.mean(dx * dx)
            delta = bm - self.mean
            tc = self.count + bc
            self.mean = self.mean + delta * (bc / tc)
            self.var = (self.var * self.count + bv * bc + delta * delta * (self.count * bc / tc)) / tc
            self.count = tc
            self.g_r_max = mx.maximum(self.g_r_max, mx.max(mx.abs(g_r_all)))
            self.g_r = g_r_out
            return

        g_r = self.g_r
        g_r_max = self.g_r_max
        mean = self.mean
        var = self.var
        count = self.count
        bc = float(w_envs)

        for s in range(t_steps):
            g_r = g_r * (self.gamma * (1.0 - dn[s])) + rew[s]
            g_r_max = mx.maximum(g_r_max, mx.max(mx.abs(g_r)))
            bm = mx.mean(g_r)
            dx = g_r - bm
            bv = mx.mean(dx * dx)
            delta = bm - mean
            tc = count + bc
            mean = mean + delta * (bc / tc)
            var = (var * count + bv * bc + delta * delta * (count * bc / tc)) / tc
            count = tc

        self.g_r = g_r
        self.g_r_max = g_r_max
        self.mean = mean
        self.var = var
        self.count = count

    def get_denominator(self) -> mx.array:
        return mx.maximum(
            mx.sqrt(self.var + self.eps),
            self.g_r_max / max(self.g_max, self.eps),
        )

    def get_scale(self) -> mx.array:
        return mx.stop_gradient(1.0 / self.get_denominator())

    def normalize(self, rewards: mx.array) -> mx.array:
        return rewards.astype(mx.float32) / self.get_denominator()

    def state_dict(self) -> dict[str, Any]:
        return {
            "rms": {
                "mean": np.array(self.mean, dtype=np.float32),
                "var": np.array(self.var, dtype=np.float32),
                "count": np.array(self.count, dtype=np.float32),
            },
            "g_r": np.array(self.g_r, dtype=np.float32) if self.g_r is not None else np.zeros((0,), dtype=np.float32),
            "g_r_max": np.array(self.g_r_max, dtype=np.float32),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        rms = sd["rms"]
        self.mean = mx.array(np.asarray(rms["mean"], dtype=np.float32), dtype=mx.float32).reshape(())
        self.var = mx.array(np.asarray(rms["var"], dtype=np.float32), dtype=mx.float32).reshape(())
        self.count = mx.array(np.asarray(rms["count"], dtype=np.float32), dtype=mx.float32).reshape(())
        g_r_np = np.asarray(sd["g_r"], dtype=np.float32)
        self.g_r = mx.array(g_r_np, dtype=mx.float32) if g_r_np.size > 0 else None
        self.g_r_max = mx.array(np.asarray(sd["g_r_max"], dtype=np.float32), dtype=mx.float32).reshape(())


# ============================================================================
# 5. Smooth Survival Boundary Penalty (Actor Objective Only) + Analytical Grad
# ============================================================================


def _stable_sigmoid_and_comp(u: mx.array) -> tuple[mx.array, mx.array]:
    """Overflow-free ``(sigmoid(u), 1 - sigmoid(u))`` matching ``_actor_fail_pen_grad_kernel``."""
    e = mx.exp(-mx.abs(u))
    inv = 1.0 / (1.0 + e)
    p = mx.where(u >= 0.0, inv, e * inv)
    om_p = mx.where(u >= 0.0, e * inv, inv)
    return p, om_p


def actor_fail_penalty_from_errors(
    dz: mx.array,
    dg: mx.array,
    *,
    P: float | mx.array = 0.75,
    z0: float = 0.25,
    g0: float = 0.80,
    tau_z: float = 0.015,
    tau_g: float = 0.03,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Smooth survival boundary penalty and exact analytical gradients w.r.t. ``(dz, dg)``.

    Formula:
      ``sz = min(1, sigmoid((z0 - dz) / tau_z) * (1 + exp(-z0 / tau_z)))``
      ``st = min(1, sigmoid((g0 - dg) / tau_g) * (1 + exp(-g0 / tau_g)))``
      ``c = sz * st``
      ``r_pen = -P * (1 - c)``

    Returns:
        ``(r_pen, c, d_rpen_d_dz, d_rpen_d_dg)`` (all FP32).
    """
    if tau_z <= 0.0 or tau_g <= 0.0:
        raise ValueError(f"tau_z={tau_z} and tau_g={tau_g} must be > 0")
    dz_f = dz.astype(mx.float32)
    dg_f = dg.astype(mx.float32)
    inv_tz = 1.0 / float(tau_z)
    inv_tg = 1.0 / float(tau_g)
    inv_sig_z0 = 1.0 + math.exp(-float(z0) * inv_tz)
    inv_sig_g0 = 1.0 + math.exp(-float(g0) * inv_tg)

    uz = (float(z0) - dz_f) * inv_tz
    ug = (float(g0) - dg_f) * inv_tg
    pz, om_pz = _stable_sigmoid_and_comp(uz)
    pg, om_pg = _stable_sigmoid_and_comp(ug)

    sz_raw = pz * inv_sig_z0
    st_raw = pg * inv_sig_g0
    sz = mx.minimum(1.0, sz_raw)
    st = mx.minimum(1.0, st_raw)
    c = sz * st

    p_val = P.astype(mx.float32) if isinstance(P, mx.array) else float(P)
    r_pen = -p_val * (1.0 - c)

    act_z = mx.where(dz_f > 0.0, 1.0, 0.0)
    act_g = mx.where(dg_f > 0.0, 1.0, 0.0)
    dr_ddz = -p_val * st * act_z * (sz_raw * om_pz * inv_tz)
    dr_ddg = -p_val * sz * act_g * (st_raw * om_pg * inv_tg)
    return r_pen, c, dr_ddz, dr_ddg


def actor_fail_penalty(
    q: mx.array,
    ref_q: mx.array,
    *,
    P: float | mx.array = 0.75,
    z0: float = 0.25,
    g0: float = 0.80,
    tau_z: float = 0.015,
    tau_g: float = 0.03,
    abs_eps: float = 0.0,
    quat_order: str = "xyzw",
) -> tuple[mx.array, mx.array]:
    """Differentiable survival boundary penalty (actor objective ONLY, NOT multiplied by dt).

    Frozen paper defaults: ``P=0.75, z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03``.
    """
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    if isinstance(P, (int, float)) and float(P) == 0.0:
        return (
            mx.zeros(q.shape[:-1], dtype=mx.float32),
            mx.ones(q.shape[:-1], dtype=mx.float32),
        )

    qf = q.astype(mx.float32)
    rqf = ref_q.astype(mx.float32)
    col_x, col_y = (4, 5) if quat_order == "wxyz" else (3, 4)

    z_err = qf[..., 2] - rqf[..., 2]
    qx, qy = qf[..., col_x], qf[..., col_y]
    rqx, rqy = rqf[..., col_x], rqf[..., col_y]
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
    g_err = gz - rgz

    if abs_eps > 0.0:
        eps2 = float(abs_eps) * float(abs_eps)
        dz = mx.sqrt(z_err * z_err + eps2)
        dg = mx.sqrt(g_err * g_err + eps2)
    else:
        dz = mx.abs(z_err)
        dg = mx.abs(g_err)

    r_pen, c, _, _ = actor_fail_penalty_from_errors(
        dz, dg, P=P, z0=z0, g0=g0, tau_z=tau_z, tau_g=tau_g
    )
    return r_pen, c


def actor_fail_penalty_and_grad(
    q: mx.array,
    ref_q: mx.array,
    *,
    P: float | mx.array = 0.75,
    z0: float = 0.25,
    g0: float = 0.80,
    tau_z: float = 0.015,
    tau_g: float = 0.03,
    abs_eps: float = 0.0,
    weight: mx.array | None = None,
    quat_order: str = "xyzw",
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute exact penalty, survival factor ``c``, and zero-NaN analytical gradient ``dq``.

    Returns:
        ``(r_pen [...], c [...], dq [..., NQ])`` (all FP32).
    """
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    qf = q.astype(mx.float32)
    rqf = ref_q.astype(mx.float32)
    if isinstance(P, (int, float)) and float(P) == 0.0:
        return (
            mx.zeros(qf.shape[:-1], dtype=mx.float32),
            mx.ones(qf.shape[:-1], dtype=mx.float32),
            mx.zeros_like(qf),
        )

    col_x, col_y = (4, 5) if quat_order == "wxyz" else (3, 4)
    z_err = qf[..., 2] - rqf[..., 2]
    qx, qy = qf[..., col_x], qf[..., col_y]
    rqx, rqy = rqf[..., col_x], rqf[..., col_y]
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
    g_err = gz - rgz

    p_arr = P.astype(mx.float32) if isinstance(P, mx.array) else mx.array(float(P), dtype=mx.float32)
    fin = (
        mx.isfinite(z_err)
        & mx.isfinite(g_err)
        & mx.isfinite(qx)
        & mx.isfinite(qy)
        & mx.isfinite(p_arr)
    )
    z_s = mx.where(fin, z_err, 0.0)
    g_s = mx.where(fin, g_err, 0.0)
    qx_s = mx.where(fin, qx, 0.0)
    qy_s = mx.where(fin, qy, 0.0)

    if abs_eps > 0.0:
        eps2 = float(abs_eps) * float(abs_eps)
        dz = mx.sqrt(z_s * z_s + eps2)
        ddz = z_s / dz
        dg = mx.sqrt(g_s * g_s + eps2)
        ddg = g_s / dg
    else:
        dz = mx.abs(z_s)
        ddz = mx.where(z_s > 0.0, 1.0, mx.where(z_s < 0.0, -1.0, 0.0))
        dg = mx.abs(g_s)
        ddg = mx.where(g_s > 0.0, 1.0, mx.where(g_s < 0.0, -1.0, 0.0))

    r_pen, c, dr_ddz, dr_ddg = actor_fail_penalty_from_errors(
        dz, dg, P=p_arr, z0=z0, g0=g0, tau_z=tau_z, tau_g=tau_g
    )
    r_pen = mx.where(fin, r_pen, 0.0)

    if weight is not None:
        w_f = weight.astype(mx.float32)
        w_ok = fin & mx.isfinite(w_f)
        w_eff = mx.where(w_ok, w_f, 0.0)
    else:
        w_eff = mx.where(fin, 1.0, 0.0)

    dq_z = w_eff * dr_ddz * ddz
    dr_dg_err = w_eff * dr_ddg * ddg
    dq_x = dr_dg_err * (4.0 * qx_s)
    dq_y = dr_dg_err * (4.0 * qy_s)

    nq = int(qf.shape[-1])
    dq = mx.zeros_like(qf)
    idx = mx.arange(nq, dtype=mx.int32)
    dq = mx.where(idx == 2, dq_z[..., None], dq)
    dq = mx.where(idx == col_x, dq_x[..., None], dq)
    dq = mx.where(idx == col_y, dq_y[..., None], dq)
    return r_pen, c, dq


# ============================================================================
# 6. Entropy Target Utility
# ============================================================================


def resolve_target_entropy(
    action_dim: int = 29,
    target_sigma: float = 0.15,
    target_entropy: float | None = None,
) -> float:
    """Compute target Gaussian entropy ``action_dim * 0.5 * log(2 * pi * e * sigma^2)``."""
    if target_entropy is not None:
        return float(target_entropy)
    sigma = max(float(target_sigma), 1e-6)
    return float(action_dim) * 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)
