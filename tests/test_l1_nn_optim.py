"""L1 verification suite for MimicDuo-Metal pure MLX neural networks, Z2 symmetry, losses, and optimizers."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mimicduo_metal.nn import (
    G1_JOINT_PERM,
    G1_JOINT_SIGN,
    PJ_MAP,
    PJ_UNSIGNED_MAP,
    FastRewardNormalizer,
    FastRunningNorm,
    FlashSACActor,
    FlashSACDoubleCritic,
    InputBlockWhitener,
    MimicDuoOptimizer,
    RowRenormalizer,
    SymEigenBasis,
    TemperatureOptimizer,
    actor_fail_penalty,
    actor_fail_penalty_and_grad,
    actor_fail_penalty_from_errors,
    apply_sym_map,
    build_aobs_map,
    build_cobs_map,
    dense_weight_from_blocks,
    ema_update_tree,
    eval_ema_tau,
    eval_ema_tau_mx,
    eval_lr_schedule,
    eval_lr_schedule_mx,
    hl_gauss_ce_loss,
    hl_gauss_expected_value,
    hl_gauss_support,
    hl_gauss_target_probs,
    normuon_sym_pair_step,
    polar_ns_matrix,
    polar_ns_pair,
    resolve_target_entropy,
    soft_td_lambda_targets,
    swap_map,
)


# ---------------------------------------------------------------------------
# Helpers: Independent Dense Reference Forward Passes (for Export Parity)
# ---------------------------------------------------------------------------


def _dense_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rrms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rrms * w


def _dense_layernorm_silu(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    u = xc / np.sqrt(var + eps) * w + b
    return u / (1.0 + np.exp(-u))


def _dense_actor_forward(
    obs: np.ndarray,
    sd: dict[str, np.ndarray],
    *,
    prop_dim: int = 1160,
    direct_dim: int = 1364,
    mean_scale: float = 0.25,
    std_scale: float = 0.25,
    log_std_min: float = -5.0,
    log_std_max: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    x_direct = obs[:, :direct_dim]
    x_goal = obs[:, prop_dim:]

    # GoalBottleneckEncoder
    h = _dense_rmsnorm(x_goal, sd["goal_enc.in_norm.weight"])
    for i in range(2):
        h = h @ sd[f"goal_enc.layers.{i}.w.weight"].T
        h = _dense_layernorm_silu(h, sd[f"goal_enc.norms.{i}.weight"], sd[f"goal_enc.norms.{i}.bias"])
    z = np.tanh(h @ sd["goal_enc.out_w.w.weight"].T + sd["goal_enc.out_bias"])

    # Trunk
    x = np.concatenate([x_direct, z], axis=-1)
    x = _dense_rmsnorm(x, sd["embedder.norm.weight"])
    x = x @ sd["embedder.w.w.weight"].T
    x = _dense_layernorm_silu(x, sd["emb_act_norm.weight"], sd["emb_act_norm.bias"])
    for i in range(3):
        x = x @ sd[f"pyramid.{i}.w.w.weight"].T
        x = _dense_layernorm_silu(x, sd[f"pyramid.{i}.norm.weight"], sd[f"pyramid.{i}.norm.bias"])
    x = _dense_rmsnorm(x, sd["post_norm.weight"])

    mean = mean_scale * (x @ sd["predictor.mean_w.w.weight"].T) + sd["predictor.mean_bias"]
    raw_ls = std_scale * (x @ sd["predictor.std_w.w.weight"].T) + sd["predictor.std_bias"]
    log_std = log_std_min + 0.5 * (log_std_max - log_std_min) * (1.0 + np.tanh(raw_ls))
    return mean, np.exp(log_std)


def _dense_critic_forward(cobs: np.ndarray, sd: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    e_num = sd["embedder.w.weight"].shape[0]
    logits_list = []
    for e in range(e_num):
        x = _dense_rmsnorm(cobs, sd["embedder.norm.weight"][e])
        x = x @ sd["embedder.w.weight"][e].T
        for i in range(2):
            res = x
            h = x @ sd[f"encoder.{i}.w1.weight"][e].T
            h = _dense_layernorm_silu(h, sd[f"encoder.{i}.norm1.weight"][e], sd[f"encoder.{i}.norm1.bias"][e])
            h = h @ sd[f"encoder.{i}.w2.weight"][e].T
            h = _dense_layernorm_silu(h, sd[f"encoder.{i}.norm2.weight"][e], sd[f"encoder.{i}.norm2.bias"][e])
            x = h + res
        x = _dense_rmsnorm(x, sd["post_norm.weight"][e])
        logits_e = x @ sd["predictor.logit_w.weight"][e].T + sd["predictor.logit_bias"][e]
        logits_list.append(logits_e)
    logits = np.stack(logits_list, axis=0)
    z = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True)
    vals = np.sum(probs * sd["predictor.support"][None, None, :], axis=-1)
    return vals, logits


# ---------------------------------------------------------------------------
# 1. Exact Z2 Equivariance of FlashSACActor & SymEigenBasis
# ---------------------------------------------------------------------------


def test_sym_eigenbasis_orthonormality_and_maps():
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    assert len(aobs_map[0]) == 1704
    assert len(cobs_map[0]) == 922

    for name, smap in [("PJ", PJ_MAP), ("PJ_unsigned", PJ_UNSIGNED_MAP), ("aobs", aobs_map), ("cobs", cobs_map)]:
        basis = SymEigenBasis(smap)
        assert basis.d_plus + basis.d_minus == basis.dim
        u_p, u_m = basis.basis_matrices_np()
        u = np.concatenate([u_p, u_m], axis=0)
        # Orthonormal: U U^T = I
        err_orth = np.max(np.abs(u @ u.T - np.eye(basis.dim, dtype=np.float32)))
        assert err_orth < 1e-5, f"{name}: orthonormality err={err_orth}"

        # Round-trip and eigen-action on random vector
        rng = np.random.default_rng(42)
        x = mx.array(rng.standard_normal((8, basis.dim)).astype(np.float32))
        xp, xm = basis.to_eigen(x)
        x_rec = basis.from_eigen(xp, xm)
        assert float(mx.max(mx.abs(x - x_rec)).item()) < 1e-5

        x_mir = apply_sym_map(x, smap)
        xmp, xmm = basis.to_eigen(x_mir)
        assert float(mx.max(mx.abs(xmp - xp)).item()) < 1e-5
        if xm is not None and xmm is not None:
            assert float(mx.max(mx.abs(xmm + xm)).item()) < 1e-5


def test_actor_z2_equivariance_fp32_and_bf16():
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    actor = FlashSACActor(seed=7)
    assert actor.input_dim == 1704
    assert actor.trunk_in_dim == 1428
    assert actor.direct_dim == 1364
    assert actor.goal_dim == 544
    assert actor.goal_skip_dim == 204

    rng = np.random.default_rng(123)
    obs = mx.array(rng.standard_normal((16, 1704)).astype(np.float32))
    obs_mir = apply_sym_map(obs, aobs_map)

    # FP32 exact equivariance (< 1e-5)
    mean_f32, std_f32 = actor.get_mean_and_std(obs, compute_dtype=mx.float32)
    mean_mir_f32, std_mir_f32 = actor.get_mean_and_std(obs_mir, compute_dtype=mx.float32)
    mean_exp_f32 = apply_sym_map(mean_f32, PJ_MAP)
    std_exp_f32 = apply_sym_map(std_f32, PJ_UNSIGNED_MAP)
    mx.eval(mean_mir_f32, std_mir_f32, mean_exp_f32, std_exp_f32)

    err_mean_f32 = float(mx.max(mx.abs(mean_mir_f32 - mean_exp_f32)).item())
    err_std_f32 = float(mx.max(mx.abs(std_mir_f32 - std_exp_f32)).item())
    assert err_mean_f32 < 1e-5, f"FP32 actor mean equivariance err={err_mean_f32}"
    assert err_std_f32 < 1e-5, f"FP32 actor std equivariance err={err_std_f32}"

    # BF16 exact equivariance (< 1e-4)
    mean_bf16, std_bf16 = actor.get_mean_and_std(obs, compute_dtype=mx.bfloat16)
    mean_mir_bf16, std_mir_bf16 = actor.get_mean_and_std(obs_mir, compute_dtype=mx.bfloat16)
    mean_exp_bf16 = apply_sym_map(mean_bf16, PJ_MAP)
    std_exp_bf16 = apply_sym_map(std_bf16, PJ_UNSIGNED_MAP)
    mx.eval(mean_mir_bf16, std_mir_bf16, mean_exp_bf16, std_exp_bf16)

    err_mean_bf16 = float(mx.max(mx.abs(mean_mir_bf16 - mean_exp_bf16)).item())
    err_std_bf16 = float(mx.max(mx.abs(std_mir_bf16 - std_exp_bf16)).item())
    assert err_mean_bf16 < 1e-4, f"BF16 actor mean equivariance err={err_mean_bf16}"
    assert err_std_bf16 < 1e-4, f"BF16 actor std equivariance err={err_std_bf16}"

    # Verify log_std bounds and action_head_beta=1.0 (unbounded linear Gaussian)
    eps = mx.array(rng.standard_normal((16, 29)).astype(np.float32))
    act, info = actor.sample_with_eps(obs, eps, compute_dtype=mx.float32)
    mx.eval(act, info["mean"], info["std"], info["log_std"], info["log_prob"])
    assert float(mx.min(info["log_std"]).item()) >= -5.0 - 1e-6
    assert float(mx.max(info["log_std"]).item()) <= 0.5 + 1e-6
    assert float(mx.max(mx.abs(act - (info["mean"] + info["std"] * eps))).item()) < 1e-5


# ---------------------------------------------------------------------------
# 2. Exact Z2 Invariance of FlashSACDoubleCritic
# ---------------------------------------------------------------------------


def test_critic_z2_invariance():
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    critic = FlashSACDoubleCritic(seed=11)
    assert critic.input_dim == 922
    assert critic.hidden_dim == 384
    assert critic.num_blocks == 2
    assert critic.num_qs == 2
    assert critic.num_atoms == 32

    rng = np.random.default_rng(456)
    cobs = mx.array(rng.standard_normal((16, 922)).astype(np.float32))
    cobs_mir = apply_sym_map(cobs, cobs_map)

    # Zero-initialized head gives exact 0 logits & 0 expected values initially
    vals0, logits0 = critic(cobs, compute_dtype=mx.float32)
    mx.eval(vals0, logits0)
    assert float(mx.max(mx.abs(logits0)).item()) == 0.0
    assert float(mx.max(mx.abs(vals0)).item()) < 1e-6

    # Perturb head weights to non-zero values to test non-trivial Z2 invariance
    critic.predictor.logit_w.w_plus = mx.array(rng.standard_normal((2, 32, 192)).astype(np.float32) * 0.1)
    critic.predictor.logit_bias = mx.array(rng.standard_normal((2, 32)).astype(np.float32) * 0.2)

    for dtype in (mx.float32, mx.bfloat16):
        vals, logits = critic(cobs, compute_dtype=dtype)
        vals_m, logits_m = critic(cobs_mir, compute_dtype=dtype)
        mx.eval(vals, logits, vals_m, logits_m)
        err_l = float(mx.max(mx.abs(logits - logits_m)).item())
        err_v = float(mx.max(mx.abs(vals - vals_m)).item())
        tol = 1e-5 if dtype == mx.float32 else 1e-4
        assert err_l < tol, f"{dtype} critic logits invariance err={err_l}"
        assert err_v < tol, f"{dtype} critic value invariance err={err_v}"

    # Verify the two ensemble members are genuinely independent
    assert float(mx.max(mx.abs(logits[0] - logits[1])).item()) > 1e-2


# ---------------------------------------------------------------------------
# 3. HL-Gauss CE Loss & Gradients + Actor Fail Penalty vs Finite Difference
# ---------------------------------------------------------------------------


def test_hl_gauss_ce_loss_and_grad_vs_finite_diff():
    rng = np.random.default_rng(789)
    logits_np = rng.standard_normal((2, 8, 32)).astype(np.float32)
    targets_np = rng.uniform(-6.0, 6.0, size=(8,)).astype(np.float32)
    valid_np = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=np.float32)

    logits = mx.array(logits_np)
    targets = mx.array(targets_np)
    valid = mx.array(valid_np)

    # Verify target probabilities sum to 1 and expected value recovers interior targets
    tp = hl_gauss_target_probs(targets, num_atoms=32, v_min=-5.0, v_max=5.0, sigma_ratio=0.75)
    supp = hl_gauss_support(32, -5.0, 5.0)
    mx.eval(tp, supp)
    assert float(mx.max(mx.abs(mx.sum(tp, axis=-1) - 1.0)).item()) < 1e-6
    interior = mx.array([-2.3, 0.0, 1.75], dtype=mx.float32)
    tp_int = hl_gauss_target_probs(interior, num_atoms=32, v_min=-5.0, v_max=5.0, sigma_ratio=0.75)
    ev_int = mx.sum(tp_int * supp, axis=-1)
    mx.eval(ev_int)
    assert float(mx.max(mx.abs(ev_int - interior)).item()) < 1e-2

    # Check expected value helper
    ev = hl_gauss_expected_value(logits, num_atoms=32, v_min=-5.0, v_max=5.0)
    mx.eval(ev)
    assert ev.shape == (2, 8)
    assert float(mx.min(ev).item()) >= -5.0 and float(mx.max(ev).item()) <= 5.0

    # Autograd vs central finite difference on logits
    def loss_fn(lg):
        return hl_gauss_ce_loss(lg, targets, valid, num_atoms=32, v_min=-5.0, v_max=5.0, sigma_ratio=0.75)

    val, grad_ad = mx.value_and_grad(loss_fn)(logits)
    mx.eval(val, grad_ad)
    grad_ad_np = np.array(grad_ad, dtype=np.float32)

    # 1. Exact analytical softmax CE gradient: (softmax(logits) - tp) * valid / (E * B)
    tp_np = np.array(tp, dtype=np.float64)[None, :, :]
    lg64 = logits_np.astype(np.float64)
    z = lg64 - np.max(lg64, axis=-1, keepdims=True)
    probs64 = np.exp(z) / np.sum(np.exp(z), axis=-1, keepdims=True)
    grad_exact = (probs64 - tp_np) * valid_np[None, :, None] / (2.0 * 8.0)
    assert np.max(np.abs(grad_ad_np - grad_exact)) < 1e-6

    # 2. Central finite difference on MLX loss_fn (eps=5e-3 avoids FP32 cancellation noise)
    eps = 5e-3
    for _ in range(24):
        e_i = int(rng.integers(0, 2))
        b_i = int(rng.integers(0, 8))
        k_i = int(rng.integers(0, 32))
        lp = logits_np.copy()
        lm = logits_np.copy()
        lp[e_i, b_i, k_i] += eps
        lm[e_i, b_i, k_i] -= eps
        fd = (float(loss_fn(mx.array(lp)).item()) - float(loss_fn(mx.array(lm)).item())) / (2.0 * eps)
        assert abs(grad_ad_np[e_i, b_i, k_i] - fd) < 5e-5, (
            f"HL-Gauss grad mismatch at ({e_i},{b_i},{k_i}): ad={grad_ad_np[e_i,b_i,k_i]} fd={fd}"
        )

    # Zero valid rows must have zero gradient
    assert np.max(np.abs(grad_ad_np[:, 2, :])) == 0.0
    assert np.max(np.abs(grad_ad_np[:, 6, :])) == 0.0


def test_actor_fail_penalty_analytical_grad_vs_fd():
    rng = np.random.default_rng(101)
    # 1. Direct (dz, dg) analytical gradient vs central finite difference
    dz_np = np.array([0.05, 0.23, 0.25, 0.27, 0.35], dtype=np.float32)
    dg_np = np.array([0.10, 0.76, 0.80, 0.84, 0.95], dtype=np.float32)

    r_pen, c, dr_ddz, dr_ddg = actor_fail_penalty_from_errors(
        mx.array(dz_np), mx.array(dg_np), P=0.75, z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03
    )
    mx.eval(r_pen, c, dr_ddz, dr_ddg)

    eps = 1e-4
    for i in range(len(dz_np)):
        dz_p = dz_np.copy(); dz_p[i] += eps
        dz_m = dz_np.copy(); dz_m[i] -= eps
        rp_p, _, _, _ = actor_fail_penalty_from_errors(mx.array(dz_p), mx.array(dg_np))
        rp_m, _, _, _ = actor_fail_penalty_from_errors(mx.array(dz_m), mx.array(dg_np))
        fd_z = (float(rp_p[i].item()) - float(rp_m[i].item())) / (2.0 * eps)
        assert abs(float(dr_ddz[i].item()) - fd_z) < 2e-3

        dg_p = dg_np.copy(); dg_p[i] += eps
        dg_m = dg_np.copy(); dg_m[i] -= eps
        rp_p, _, _, _ = actor_fail_penalty_from_errors(mx.array(dz_np), mx.array(dg_p))
        rp_m, _, _, _ = actor_fail_penalty_from_errors(mx.array(dz_np), mx.array(dg_m))
        fd_g = (float(rp_p[i].item()) - float(rp_m[i].item())) / (2.0 * eps)
        assert abs(float(dr_ddg[i].item()) - fd_g) < 2e-3

    # 2. Full pose q gradient vs MLX autograd & finite difference
    q_np = rng.standard_normal((12, 36)).astype(np.float32) * 0.3
    ref_q_np = rng.standard_normal((12, 36)).astype(np.float32) * 0.3
    q_np[:, 2] = ref_q_np[:, 2] + np.linspace(0.18, 0.32, 12, dtype=np.float32)
    weight_np = rng.uniform(0.5, 1.5, size=(12,)).astype(np.float32)

    pen_a, c_a, dq_ana = actor_fail_penalty_and_grad(
        mx.array(q_np), mx.array(ref_q_np), weight=mx.array(weight_np), P=0.75, z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03
    )

    def sum_pen(q_in):
        p, _ = actor_fail_penalty(q_in, mx.array(ref_q_np), P=0.75, z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03)
        return mx.sum(p * mx.array(weight_np))

    dq_ad = mx.grad(sum_pen)(mx.array(q_np))
    mx.eval(pen_a, c_a, dq_ana, dq_ad)
    assert float(mx.max(mx.abs(dq_ana - dq_ad)).item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. Soft-TD(lambda) Scan vs Explicit Reference Loop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_cend", [False, True])
def test_soft_td_lambda_targets_vs_explicit_loop(use_cend: bool):
    rng = np.random.default_rng(2025 + int(use_cend))
    h_steps, w_envs = 24, 16
    gamma = 0.98
    td_lambda = 0.95
    v_bound = 5.0
    rscale = 0.42
    alpha = 0.005

    rew_np = rng.standard_normal((h_steps, w_envs)).astype(np.float32)
    logp_np = rng.uniform(-30.0, 5.0, size=(h_steps, w_envs)).astype(np.float32)
    term_np = rng.random((h_steps, w_envs)) < 0.08
    trunc_np = (rng.random((h_steps, w_envs)) < 0.06) & (~term_np)
    cend_np = (rng.random((h_steps, w_envs)) < 0.05) & (~term_np) & (~trunc_np) if use_cend else None
    done_np = term_np | trunc_np | (cend_np if cend_np is not None else False)
    bad_np = rng.random((h_steps, w_envs)) < 0.03
    v_twin_np = rng.uniform(-7.0, 7.0, size=(2, h_steps, w_envs)).astype(np.float32)

    v_targ, v_valid = soft_td_lambda_targets(
        mx.array(rew_np),
        mx.array(term_np),
        mx.array(done_np),
        mx.array(trunc_np),
        mx.array(bad_np),
        mx.array(v_twin_np),
        rscale=rscale,
        alpha=alpha,
        logp=mx.array(logp_np),
        cend=mx.array(cend_np) if cend_np is not None else None,
        gamma=gamma,
        td_lambda=td_lambda,
        v_bound=v_bound,
    )
    mx.eval(v_targ, v_valid)

    # Independent explicit scalar reference loop in numpy
    ref_targ = np.zeros((h_steps, w_envs), dtype=np.float32)
    ref_valid = np.zeros((h_steps, w_envs), dtype=np.float32)
    for w in range(w_envs):
        g_next = 0.0
        td_ok = True
        for k in range(h_steps - 1, -1, -1):
            r_soft = float(rew_np[k, w]) * rscale - alpha * float(logp_np[k, w])
            v_nxt = float(np.clip(min(v_twin_np[0, k, w], v_twin_np[1, k, w]), -v_bound, v_bound))
            nt = 0.0 if term_np[k, w] else 1.0
            nd = 0.0 if done_np[k, w] else 1.0
            if k == h_steps - 1:
                g_k = r_soft + gamma * nt * v_nxt
                ok_k = not bad_np[k, w]
            elif cend_np is not None:
                boot = v_nxt if done_np[k, w] else ((1.0 - td_lambda) * v_nxt + td_lambda * g_next)
                g_k = r_soft + gamma * nt * boot
                ok_k = (not bad_np[k, w]) and (term_np[k, w] or cend_np[k, w] or ((not trunc_np[k, w]) and td_ok))
            else:
                g_k = r_soft + gamma * nt * nd * ((1.0 - td_lambda) * v_nxt + td_lambda * g_next)
                ok_k = (not bad_np[k, w]) and (not trunc_np[k, w]) and (term_np[k, w] or td_ok)
            g_k = float(np.clip(g_k, -v_bound, v_bound))
            ref_targ[k, w] = g_k
            ref_valid[k, w] = 1.0 if ok_k else 0.0
            g_next = g_k
            td_ok = ok_k

    assert np.max(np.abs(np.array(v_targ) - ref_targ)) < 1e-5
    assert np.array_equal(np.array(v_valid), ref_valid)


# ---------------------------------------------------------------------------
# 5. Mirror-Pooled FastRunningNorm & FastRewardNormalizer
# ---------------------------------------------------------------------------


def test_fast_running_norm_mirror_pooled():
    smap = build_cobs_map(goal_steps=8, use_mberr=True)
    dim = len(smap[0])
    rn = FastRunningNorm(dim, eps=1e-2, clip=10.0, sym_map=smap)

    rng = np.random.default_rng(321)
    x1 = mx.array(rng.standard_normal((128, dim)).astype(np.float32) * 3.0 + 1.5)
    x2 = mx.array(rng.standard_normal((96, dim)).astype(np.float32) * 2.0 - 0.5)
    rn.update(x1)
    rn.update(x2)
    mx.eval(rn.mean, rn.var, rn.inv_std, rn.count)

    # Exact reference: pool X and mirror(X)
    x_all = mx.concatenate([x1, x2], axis=0)
    x_mir = apply_sym_map(x_all, smap)
    x_pool = np.array(mx.concatenate([x_all, x_mir], axis=0), dtype=np.float64)
    ref_mean = x_pool.mean(axis=0).astype(np.float32)
    ref_var = x_pool.var(axis=0, ddof=0).astype(np.float32)
    ref_istd = 1.0 / np.sqrt(ref_var + 1e-2)

    assert np.max(np.abs(np.array(rn.mean) - ref_mean)) < 1e-4
    assert np.max(np.abs(np.array(rn.var) - ref_var)) < 1e-3
    assert np.max(np.abs(np.array(rn.inv_std) - ref_istd)) < 1e-4

    # Exact equivariance of normalize: norm(P x) == P norm(x)
    x_test = mx.array(rng.standard_normal((16, dim)).astype(np.float32) * 25.0)
    y = rn.normalize(x_test)
    y_mir = rn.normalize(apply_sym_map(x_test, smap))
    y_exp = apply_sym_map(y, smap)
    mx.eval(y, y_mir, y_exp)
    assert float(mx.max(mx.abs(y_mir - y_exp)).item()) < 1e-5
    assert float(mx.max(mx.abs(y)).item()) <= 10.0 + 1e-6

    # state_dict round-trip
    sd = rn.state_dict()
    rn2 = FastRunningNorm(dim, eps=1e-2, clip=10.0, sym_map=smap)
    rn2.load_state_dict(sd)
    assert np.allclose(np.array(rn2.mean), np.array(rn.mean))
    assert np.allclose(np.array(rn2.var), np.array(rn.var))
    assert float(rn2.count.item()) == float(rn.count.item())


def test_fast_reward_normalizer():
    rn = FastRewardNormalizer(gamma=0.98, g_max=5.0)
    rng = np.random.default_rng(654)
    rews = rng.uniform(-0.2, 1.0, size=(12, 32)).astype(np.float32)
    dones = (rng.random((12, 32)) < 0.1).astype(np.float32)
    rn.update_from_transitions(mx.array(rews), mx.array(dones))
    denom = rn.get_denominator()
    scale = rn.get_scale()
    mx.eval(denom, scale)

    # Independent explicit numpy reference
    g_r = np.zeros(32, dtype=np.float64)
    g_r_max = 0.0
    mean = 0.0
    var = 1.0
    count = 1e-4
    for t in range(12):
        g_r = g_r * 0.98 * (1.0 - dones[t]) + rews[t]
        g_r_max = max(g_r_max, float(np.max(np.abs(g_r))))
        bm = float(np.mean(g_r))
        bv = float(np.var(g_r))
        bc = 32.0
        delta = bm - mean
        tc = count + bc
        mean = mean + delta * bc / tc
        var = (var * count + bv * bc + delta * delta * count * bc / tc) / tc
        count = tc
    ref_denom = max(math.sqrt(var + 1e-8), g_r_max / 5.0)

    assert abs(float(denom.item()) - ref_denom) < 1e-5
    assert abs(float(scale.item()) - (1.0 / ref_denom)) < 1e-5

    sd = rn.state_dict()
    rn2 = FastRewardNormalizer(gamma=0.98, g_max=5.0)
    rn2.load_state_dict(sd)
    assert abs(float(rn2.get_denominator().item()) - ref_denom) < 1e-5


# ---------------------------------------------------------------------------
# 6. Polar-3 NorMuon, Cholesky Whitening, RowRenormalizer, Schedules, Export
# ---------------------------------------------------------------------------


def test_polar3_normuon_block_vs_dense_parity():
    """Verify Z2 eigenblock Polar-3 NorMuon matches dense symmetric Polar-3 NorMuon identically."""
    in_basis = SymEigenBasis(build_cobs_map(goal_steps=8, use_mberr=True))
    out_basis = SymEigenBasis(swap_map(128))
    rng = np.random.default_rng(777)

    wp = mx.array(rng.standard_normal((out_basis.d_plus, in_basis.d_plus)).astype(np.float32) * 0.1)
    wm = mx.array(rng.standard_normal((out_basis.d_minus, in_basis.d_minus)).astype(np.float32) * 0.1)
    gp = mx.array(rng.standard_normal((out_basis.d_plus, in_basis.d_plus)).astype(np.float32))
    gm = mx.array(rng.standard_normal((out_basis.d_minus, in_basis.d_minus)).astype(np.float32))
    mp = mx.zeros_like(wp)
    mm = mx.zeros_like(wm)

    # Compare Polar-1/3 NS in eigenblocks vs dense symmetric matrix
    # (1-step matches to <1e-5 in FP32; 3-step degree-125 quintic amplifies FP32 rounding ~2e-3)
    up1, um1 = polar_ns_pair(gp, gm, steps=1, compute_dtype=mx.float32)
    u1_blk = dense_weight_from_blocks(np.array(up1), np.array(um1), in_basis, out_basis)
    g_dense = dense_weight_from_blocks(np.array(gp), np.array(gm), in_basis, out_basis)
    u1_dense = np.array(polar_ns_matrix(mx.array(g_dense), steps=1, compute_dtype=mx.float32))
    assert np.max(np.abs(u1_blk - u1_dense)) < 1e-5

    up_blk, um_blk = polar_ns_pair(gp, gm, steps=3, compute_dtype=mx.float32)
    u_from_blk = dense_weight_from_blocks(np.array(up_blk), np.array(um_blk), in_basis, out_basis)
    u_dense = np.array(polar_ns_matrix(mx.array(g_dense), steps=3, compute_dtype=mx.float32))
    assert float(np.sqrt(np.mean((u_from_blk - u_dense) ** 2))) < 5e-4
    assert float(np.max(np.abs(u_from_blk - u_dense))) < 3e-3

    # Full NorMuon step parity including Nesterov, per-row RMS equalization & 0.2*sqrt(max(M,N))
    lr = 1.25e-3
    wp_n, wm_n, _, _ = normuon_sym_pair_step(
        wp, wm, gp, gm, mp, mm,
        lr=lr,
        full_out_dim=out_basis.dim,
        full_in_dim=in_basis.dim,
        momentum=0.95,
        steps=3,
        compute_dtype=mx.float32,
    )
    w_dense_after_blk = dense_weight_from_blocks(np.array(wp_n), np.array(wm_n), in_basis, out_basis)

    # Dense reference step
    w_dense0 = dense_weight_from_blocks(np.array(wp), np.array(wm), in_basis, out_basis)
    m_d = 0.05 * g_dense
    nest_d = g_dense + 0.95 * (m_d - g_dense)
    u_d = np.array(polar_ns_matrix(mx.array(nest_d), steps=3, compute_dtype=mx.float32))
    rms_row = np.sqrt(np.mean(u_d * u_d, axis=-1, keepdims=True) + 1e-12)
    rms_all = np.sqrt(np.mean(u_d * u_d, axis=(-2, -1), keepdims=True) + 1e-12)
    u_d = u_d * (rms_all / rms_row)
    ratio = 0.2 * math.sqrt(float(max(out_basis.dim, in_basis.dim)))
    w_dense_ref = w_dense0 - (lr * ratio) * u_d

    assert np.max(np.abs(w_dense_after_blk - w_dense_ref)) < 5e-5


def test_input_block_whitener_and_frob_norm_preservation():
    whitener = InputBlockWhitener(
        {"embedder_w": (32, 28)},
        pi_white=0.2,
        pi_white_mem=0.95,
        pi_white_every=10,
        compute_dtype=mx.float32,
    )
    # Refresh schedule: every step for it <= 20, then every 10 steps
    for it in range(1, 21):
        assert whitener.should_refresh(it) is True
    assert whitener.should_refresh(21) is False
    assert whitener.should_refresh(29) is False
    assert whitener.should_refresh(30) is True

    rng = np.random.default_rng(888)
    # Create correlated activations so whitening factor is strongly non-identity
    ap = mx.array((rng.standard_normal((256, 32)) @ rng.standard_normal((32, 32))).astype(np.float32))
    am = mx.array((rng.standard_normal((256, 28)) @ rng.standard_normal((28, 28))).astype(np.float32))
    whitener.refresh({"embedder_w": (ap, am)}, it_num=1)

    cp, cm = whitener.factors["embedder_w"]
    cov_p, cov_m = whitener.cov["embedder_w"]
    mx.eval(cp, cm, cov_p, cov_m)

    # Verify C @ S_reg @ C^T == I (exact lower Cholesky inverse!)
    tr_mean = (float(mx.sum(mx.diagonal(cov_p)).item()) + float(mx.sum(mx.diagonal(cov_m)).item())) / (32 + 28)
    ridge = 0.2 * tr_mean + 1e-8
    sp_reg = 0.5 * (np.array(cov_p) + np.array(cov_p).T) + ridge * np.eye(32, dtype=np.float32)
    sm_reg = 0.5 * (np.array(cov_m) + np.array(cov_m).T) + ridge * np.eye(28, dtype=np.float32)
    cp_np, cm_np = np.array(cp), np.array(cm)
    assert np.max(np.abs(cp_np @ sp_reg @ cp_np.T - np.eye(32))) < 1e-4
    assert np.max(np.abs(cm_np @ sm_reg @ cm_np.T - np.eye(28))) < 1e-4

    # Verify NorMuon step with whitening preserves finite updates & Frobenius norm invariance
    wp = mx.array(rng.standard_normal((16, 32)).astype(np.float32) * 0.1)
    wm = mx.array(rng.standard_normal((16, 28)).astype(np.float32) * 0.1)
    gp = mx.array(rng.standard_normal((16, 32)).astype(np.float32))
    gm = mx.array(rng.standard_normal((16, 28)).astype(np.float32))
    wp_n, wm_n, _, _ = normuon_sym_pair_step(
        wp, wm, gp, gm, mx.zeros_like(wp), mx.zeros_like(wm),
        lr=1e-3, full_out_dim=32, full_in_dim=60,
        white_c_p=cp, white_c_m=cm, compute_dtype=mx.float32,
    )
    mx.eval(wp_n, wm_n)
    assert bool(mx.all(mx.isfinite(wp_n)).item()) and bool(mx.all(mx.isfinite(wm_n)).item())
    # Verify non-trivial difference vs unwhitened step
    wp_u, wm_u, _, _ = normuon_sym_pair_step(
        wp, wm, gp, gm, mx.zeros_like(wp), mx.zeros_like(wm),
        lr=1e-3, full_out_dim=32, full_in_dim=60, compute_dtype=mx.float32,
    )
    mx.eval(wp_u, wm_u)
    assert float(mx.max(mx.abs(wp_n - wp_u)).item()) > 1e-5


def test_schedules_lr_ema_and_temperature():
    # 2-segment cosine LR (frozen paper actor & critic schedules)
    actor_kw = dict(lr_init=1.25e-3, lr_peak=1.25e-3, lr_mid=2.1e-4, lr_end=2.0e-5, lr_mid_step=3800, decay_steps=35000)
    assert abs(eval_lr_schedule(0, **actor_kw) - 1.25e-3) < 1e-9
    assert abs(eval_lr_schedule(3800, **actor_kw) - 2.1e-4) < 1e-9
    assert abs(eval_lr_schedule(35000, **actor_kw) - 2.0e-5) < 1e-9
    # Midpoint of segment 1 is exact average of peak and mid
    assert abs(eval_lr_schedule(1900, **actor_kw) - 0.5 * (1.25e-3 + 2.1e-4)) < 1e-9
    # Critic stepped by cumulative updates (3x)
    crit_kw = dict(lr_init=1.3e-3, lr_peak=1.3e-3, lr_mid=3.8e-4, lr_end=3.0e-5, lr_mid_step=3800 * 3, decay_steps=35000 * 3)
    assert abs(eval_lr_schedule(3800 * 3, **crit_kw) - 3.8e-4) < 1e-9
    assert abs(eval_lr_schedule(35000 * 3, **crit_kw) - 3.0e-5) < 1e-9

    # Device-side MLX parity with scalar LR
    for s in (0, 500, 1900, 3800, 15000, 35000, 40000):
        v_mx = float(eval_lr_schedule_mx(mx.array(s, dtype=mx.int32), **actor_kw).item())
        assert abs(v_mx - eval_lr_schedule(s, **actor_kw)) < 1e-7

    # Decreasing-tau anytime EMA: 0.18 -> 0.007 @ 3200 -> 0.004 @ 13000, warmup cap t/(t+7)
    ema_kw = dict(tau=0.004, tau_start=0.18, tau_mid=0.007, ema_mid_steps=3200, ema_end_steps=13000)
    # Warmup cap active at small t: t=1 -> d_wu = 1/8 = 0.125 -> tau_eff = 0.875
    assert abs(eval_ema_tau(1, **ema_kw) - (1.0 - 1.0 / 8.0)) < 1e-7
    assert abs(eval_ema_tau(3200, **ema_kw) - 0.007) < 1e-6
    assert abs(eval_ema_tau(13000, **ema_kw) - 0.004) < 1e-6
    for s in (1, 10, 50, 1600, 3200, 8000, 13000, 20000):
        t_mx = float(eval_ema_tau_mx(mx.array(s, dtype=mx.int32), **ema_kw).item())
        assert abs(t_mx - eval_ema_tau(s, **ema_kw)) < 1e-7

    # Temperature 1-scalar Adam
    topt = TemperatureOptimizer(action_dim=29, target_sigma=0.15, temp_init=0.005)
    assert abs(topt.target_entropy - resolve_target_entropy(29, 0.15)) < 1e-9
    assert abs(float(topt.alpha.item()) - 0.005) < 1e-7
    # High entropy (> target) should decrease alpha; low entropy should increase alpha
    a_prev = float(topt.alpha.item())
    a_hi = float(topt.step(mx.array(topt.target_entropy + 5.0, dtype=mx.float32)).item())
    assert a_hi < a_prev
    # Clamping bounds [-12, 4]
    topt.state["log_temp"] = mx.array(-11.999, dtype=mx.float32)
    topt.step(mx.array(topt.target_entropy + 100.0, dtype=mx.float32))
    assert float(topt.log_temp.item()) >= -12.0 - 1e-6


def test_row_renormalizer_and_dense_export_parity():
    """Verify exact dense row norms after RowRenormalizer AND exact forward parity with dense export."""
    actor = FlashSACActor(seed=42)
    critic = FlashSACDoubleCritic(seed=43)
    # Set non-zero critic head weights to test dense export parity thoroughly
    rng = np.random.default_rng(999)
    critic.predictor.logit_w.w_plus = mx.array(rng.standard_normal((2, 32, 192)).astype(np.float32) * 0.1)
    critic.predictor.logit_bias = mx.array(rng.standard_normal((2, 32)).astype(np.float32) * 0.1)

    # 1. Check dense exported row norms match unit L2 (1.0) for every renormalized linear layer
    a_sd = actor.export_dense_state_dict()
    for k, arr in a_sd.items():
        if k.endswith(".weight") and arr.ndim == 2:
            row_norms = np.linalg.norm(arr, axis=-1)
            assert np.max(np.abs(row_norms - 1.0)) < 1e-5, f"Actor {k} row norm not 1: {row_norms[:4]}"
        elif k.endswith(".weight") and arr.ndim == 1:
            b_key = k[:-7] + ".bias"
            if b_key in a_sd:
                joint_norm = math.sqrt(float(np.sum(arr ** 2 + a_sd[b_key] ** 2)))
                assert abs(joint_norm - math.sqrt(len(arr))) < 1e-4, f"Actor LN {k} joint norm err"
            else:
                rms_norm = math.sqrt(float(np.sum(arr ** 2)))
                assert abs(rms_norm - math.sqrt(len(arr))) < 1e-4, f"Actor RMS {k} norm err"

    c_sd = critic.export_dense_state_dict()
    for k, arr in c_sd.items():
        if k.endswith(".weight") and arr.ndim == 3 and "logit_w" not in k:
            row_norms = np.linalg.norm(arr, axis=-1)
            assert np.max(np.abs(row_norms - 1.0)) < 1e-5, f"Critic {k} row norm not 1"

    # 2. Exact forward parity: MLX Z2 block-diagonal forward vs independent dense numpy forward!
    aobs_np = rng.standard_normal((8, 1704)).astype(np.float32)
    mean_mlx, std_mlx = actor.get_mean_and_std(mx.array(aobs_np), compute_dtype=mx.float32)
    mx.eval(mean_mlx, std_mlx)
    mean_ref, std_ref = _dense_actor_forward(aobs_np, a_sd)
    assert np.max(np.abs(np.array(mean_mlx) - mean_ref)) < 1e-5
    assert np.max(np.abs(np.array(std_mlx) - std_ref)) < 1e-5

    cobs_np = rng.standard_normal((8, 922)).astype(np.float32)
    vals_mlx, logits_mlx = critic(mx.array(cobs_np), compute_dtype=mx.float32)
    mx.eval(vals_mlx, logits_mlx)
    vals_ref, logits_ref = _dense_critic_forward(cobs_np, c_sd)
    assert np.max(np.abs(np.array(logits_mlx) - logits_ref)) < 1e-5
    assert np.max(np.abs(np.array(vals_mlx) - vals_ref)) < 1e-5

    # 3. Round-trip load_dense_state_dict into a fresh model
    actor2 = FlashSACActor(seed=0)
    actor2.load_dense_state_dict(a_sd)
    m2, s2 = actor2.get_mean_and_std(mx.array(aobs_np), compute_dtype=mx.float32)
    mx.eval(m2, s2)
    assert float(mx.max(mx.abs(m2 - mean_mlx)).item()) < 1e-5
    assert float(mx.max(mx.abs(s2 - std_mlx)).item()) < 1e-5

    critic2 = FlashSACDoubleCritic(seed=0)
    critic2.load_dense_state_dict(c_sd)
    v2, l2 = critic2(mx.array(cobs_np), compute_dtype=mx.float32)
    mx.eval(v2, l2)
    assert float(mx.max(mx.abs(l2 - logits_mlx)).item()) < 1e-5


def test_compiled_actor_and_critic_training_steps_preserve_symmetry():
    """Verify mx.compile end-to-end forward + loss + grad + Polar-3 NorMuon + whitening + renorm + EMA."""
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)

    actor = FlashSACActor(seed=1)
    actor_ema = FlashSACActor(seed=1)
    actor_ema.update(actor.trainable_parameters())
    actor_opt = MimicDuoOptimizer(
        actor,
        lr_init=1.25e-3,
        lr_peak=1.25e-3,
        lr_mid=2.1e-4,
        lr_end=2.0e-5,
        lr_mid_step=3800,
        decay_steps=35000,
        pi_muon_in=True,
        pi_white=0.2,
        pi_white_every=10,
        pi_white_in_only=True,
        ema_tau=0.004,
        ema_tau_start=0.18,
        ema_tau_mid=0.007,
        ema_mid_steps=3200,
        ema_end_steps=13000,
    )
    assert actor_opt.whitener is not None
    assert set(actor_opt.whitener.layer_dims.keys()) == {"embedder_w", "goal_enc.layers.0"}

    rng = np.random.default_rng(2026)
    obs = mx.array(rng.standard_normal((32, 1704)).astype(np.float32))
    eps = mx.array(rng.standard_normal((32, 29)).astype(np.float32))

    # Refresh input whitening from forward pass activations
    _, info_w = actor.sample_with_eps(obs, eps, return_white_inputs=True)
    actor_opt.whitener.refresh(info_w["white_inputs"], it_num=1)

    def actor_loss_fn(params, x_in, eps_in):
        actor.update(params)
        act, info = actor.sample_with_eps(x_in, eps_in, compute_dtype=mx.bfloat16)
        return mx.mean(act * act) + 0.005 * mx.mean(info["log_prob"])

    @mx.compile
    def compiled_actor_step(params, opt_state, ema_params, white_factors, x_in, eps_in):
        loss, grads = mx.value_and_grad(actor_loss_fn)(params, x_in, eps_in)
        new_p, new_s, new_ema = actor_opt.step_functional(
            params, grads, opt_state, white_factors=white_factors, target_params=ema_params
        )
        return loss, new_p, new_s, new_ema

    p = actor.trainable_parameters()
    s = actor_opt.state
    ema_p = actor_ema.trainable_parameters()
    loss_a, p, s, ema_p = compiled_actor_step(p, s, ema_p, actor_opt.whitener.factors, obs, eps)
    mx.eval(loss_a, p, s, ema_p)
    actor.update(p)
    actor_ema.update(ema_p)
    assert math.isfinite(float(loss_a.item()))

    # Verify exact Z2 equivariance still holds on BOTH online & EMA actors after compiled step!
    obs_mir = apply_sym_map(obs, aobs_map)
    for m_net in (actor, actor_ema):
        m1, sd1 = m_net.get_mean_and_std(obs, compute_dtype=mx.float32)
        m2, sd2 = m_net.get_mean_and_std(obs_mir, compute_dtype=mx.float32)
        mx.eval(m1, sd1, m2, sd2)
        assert float(mx.max(mx.abs(m2 - apply_sym_map(m1, PJ_MAP))).item()) < 1e-5
        assert float(mx.max(mx.abs(sd2 - apply_sym_map(sd1, PJ_UNSIGNED_MAP))).item()) < 1e-5

    # Compiled critic step (HL-Gauss CE loss + Polar-3 NorMuon on SimBa + Adam + grad clip + renorm + EMA)
    critic = FlashSACDoubleCritic(seed=2)
    critic_tgt = FlashSACDoubleCritic(seed=2)
    critic_tgt.update(critic.trainable_parameters())
    critic_opt = MimicDuoOptimizer(
        critic,
        lr_init=1.3e-3,
        lr_peak=1.3e-3,
        lr_mid=3.8e-4,
        lr_end=3.0e-5,
        lr_mid_step=3800 * 3,
        decay_steps=35000 * 3,
        max_norm=10.0,
        ema_tau=0.05,
    )
    assert critic_opt.whitener is None

    cobs = mx.array(rng.standard_normal((32, 922)).astype(np.float32))
    targets = mx.array(rng.uniform(-2.0, 2.0, size=(32,)).astype(np.float32))

    def critic_loss_fn(params, c_in, t_in):
        critic.update(params)
        logits = critic.forward_logits(c_in, compute_dtype=mx.bfloat16)
        return hl_gauss_ce_loss(logits, t_in, num_atoms=32, v_min=-5.0, v_max=5.0, sigma_ratio=0.75)

    @mx.compile
    def compiled_critic_step(params, opt_state, tgt_params, c_in, t_in):
        loss, grads = mx.value_and_grad(critic_loss_fn)(params, c_in, t_in)
        new_p, new_s, new_t = critic_opt.step_functional(
            params, grads, opt_state, target_params=tgt_params
        )
        return loss, new_p, new_s, new_t

    cp = critic.trainable_parameters()
    cs = critic_opt.state
    tp = critic_tgt.trainable_parameters()
    loss_c, cp, cs, tp = compiled_critic_step(cp, cs, tp, cobs, targets)
    mx.eval(loss_c, cp, cs, tp)
    critic.update(cp)
    critic_tgt.update(tp)
    assert math.isfinite(float(loss_c.item()))

    # Critic head moved off zero and stays strictly Z2-invariant!
    cobs_mir = apply_sym_map(cobs, cobs_map)
    v_c, l_c = critic(cobs, compute_dtype=mx.float32)
    v_cm, l_cm = critic(cobs_mir, compute_dtype=mx.float32)
    mx.eval(v_c, l_c, v_cm, l_cm)
    assert float(mx.max(mx.abs(l_c)).item()) > 1e-5
    assert float(mx.max(mx.abs(l_c - l_cm)).item()) < 1e-5
    assert float(mx.max(mx.abs(v_c - v_cm)).item()) < 1e-5


# ---------------------------------------------------------------------------
# 7. Fast-Path Custom VJP & Fused Metal Kernel Gradient Parity Tests
# ---------------------------------------------------------------------------


def test_fast_metal_kernels_vjp_exact_parity():
    """Verify analytical VJPs of SymEigenBasis, fused rmsnorm_to_eigen, SymUnitLayerNorm, and SymPostRMSNorm."""
    from mimicduo_metal.nn.layers import SymPostRMSNorm, SymUnitLayerNorm, UnitRMSNorm

    rng = np.random.default_rng(2027)

    # 1. SymEigenBasis to_eigen & from_eigen exact orthonormal VJP vs explicit U / U^T
    for smap in (PJ_MAP, PJ_UNSIGNED_MAP, build_cobs_map(goal_steps=8, use_mberr=True)):
        basis = SymEigenBasis(smap)
        u_p, u_m = basis.basis_matrices_np()
        x = mx.array(rng.standard_normal((12, basis.dim)).astype(np.float32))
        gp = mx.array(rng.standard_normal((12, basis.d_plus)).astype(np.float32))
        gm = mx.array(rng.standard_normal((12, basis.d_minus)).astype(np.float32))

        (xp, xm), (gx,) = mx.vjp(lambda z: basis.to_eigen(z), [x], [gp, gm])
        gx_ref = np.array(gp) @ u_p + np.array(gm) @ u_m
        mx.eval(xp, xm, gx)
        assert np.max(np.abs(np.array(gx) - gx_ref)) < 1e-5

        g_primal = mx.array(rng.standard_normal((12, basis.dim)).astype(np.float32))
        out, (gxp, gxm) = mx.vjp(lambda a, b: basis.from_eigen(a, b), [xp, xm], [g_primal])
        gxp_ref = np.array(g_primal) @ u_p.T
        gxm_ref = np.array(g_primal) @ u_m.T
        mx.eval(out, gxp, gxm)
        assert np.max(np.abs(np.array(gxp) - gxp_ref)) < 1e-5
        assert np.max(np.abs(np.array(gxm) - gxm_ref)) < 1e-5

    # 2. Fused UnitRMSNorm + to_eigen (both single and ensemble=2 with pad_to_8=True)
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    c_basis = SymEigenBasis(cobs_map)
    for num_e, pad8 in [(0, False), (0, True), (2, True)]:
        rms = UnitRMSNorm(c_basis.dim, sym_map=cobs_map, num_ensemble=num_e)
        w0 = mx.array(rng.uniform(0.5, 1.5, size=rms.weight.shape).astype(np.float32))
        rms.weight = w0
        x = mx.array(rng.standard_normal((16, c_basis.dim)).astype(np.float32))
        dp_pad = ((c_basis.d_plus + 7) // 8) * 8 if pad8 else c_basis.d_plus
        dm_pad = ((c_basis.d_minus + 7) // 8) * 8 if pad8 else c_basis.d_minus
        sh_p = (num_e, 16, dp_pad) if num_e > 0 else (16, dp_pad)
        sh_m = (num_e, 16, dm_pad) if num_e > 0 else (16, dm_pad)
        gp = mx.array(rng.standard_normal(sh_p).astype(np.float32))
        gm = mx.array(rng.standard_normal(sh_m).astype(np.float32))

        def fused_fn(xi, wi):
            rms.weight = wi
            return rms.fused_rmsnorm_to_eigen(xi, c_basis, compute_dtype=mx.float32, pad_to_8=pad8)

        def ref_fn(xi, wi):
            w_eff = 0.5 * (wi + mx.take(wi, rms._sym_perm, axis=-1))
            rrms = mx.rsqrt(mx.mean(xi * xi, axis=-1, keepdims=True) + rms.eps)
            if num_e > 0:
                xn = xi[None, :, :] * rrms[None, :, :] * w_eff[:, None, :]
            else:
                xn = xi * rrms * w_eff
            yp, ym = c_basis.to_eigen(xn)
            assert ym is not None
            if pad8:
                yp = mx.pad(yp, [(0, 0)] * (yp.ndim - 1) + [(0, dp_pad - c_basis.d_plus)])
                ym = mx.pad(ym, [(0, 0)] * (ym.ndim - 1) + [(0, dm_pad - c_basis.d_minus)])
            return yp, ym

        (yp_f, ym_f), (gx_f, gw_f) = mx.vjp(fused_fn, [x, w0], [gp, gm])
        (yp_r, ym_r), (gx_r, gw_r) = mx.vjp(ref_fn, [x, w0], [gp, gm])
        mx.eval(yp_f, ym_f, gx_f, gw_f, yp_r, ym_r, gx_r, gw_r)
        assert float(mx.max(mx.abs(yp_f - yp_r)).item()) < 1e-5
        assert float(mx.max(mx.abs(ym_f - ym_r)).item()) < 1e-5
        assert float(mx.max(mx.abs(gx_f - gx_r)).item()) < 1e-5
        assert float(mx.max(mx.abs(gw_f - gw_r)).item()) < 5e-5

    # 3. SymUnitLayerNorm forward & backward (with and without residual, silu True/False, single & ensemble)
    for num_e, dim, act_silu, use_res in [(0, 512, True, False), (2, 384, True, True), (0, 256, False, False)]:
        ln = SymUnitLayerNorm(dim, act_silu=act_silu, num_ensemble=num_e)
        m = dim // 2
        w0 = mx.array(rng.uniform(0.5, 1.5, size=ln.weight.shape).astype(np.float32))
        b0 = mx.array(rng.standard_normal(ln.bias.shape).astype(np.float32) * 0.2)
        sh = (num_e, 16, m) if num_e > 0 else (16, m)
        zp = mx.array(rng.standard_normal(sh).astype(np.float32))
        zm = mx.array(rng.standard_normal(sh).astype(np.float32))
        rp = mx.array(rng.standard_normal(sh).astype(np.float32))
        rm = mx.array(rng.standard_normal(sh).astype(np.float32))
        gp = mx.array(rng.standard_normal(sh).astype(np.float32))
        gm = mx.array(rng.standard_normal(sh).astype(np.float32))

        def ln_ref(a, b, ww, bb, r1, r2):
            inv_s2 = math.sqrt(0.5)
            x0 = inv_s2 * (a + b)
            x1 = inv_s2 * (a - b)
            mean = 0.5 * (mx.mean(x0, axis=-1, keepdims=True) + mx.mean(x1, axis=-1, keepdims=True))
            xc0 = x0 - mean
            xc1 = x1 - mean
            var = 0.5 * (mx.mean(xc0 * xc0, axis=-1, keepdims=True) + mx.mean(xc1 * xc1, axis=-1, keepdims=True))
            rstd = mx.rsqrt(var + ln.eps)
            wb = ww[:, None, :] if num_e > 0 else ww
            bb_b = bb[:, None, :] if num_e > 0 else bb
            u0 = xc0 * rstd * wb + bb_b
            u1 = xc1 * rstd * wb + bb_b
            a0 = u0 * mx.sigmoid(u0) if act_silu else u0
            a1 = u1 * mx.sigmoid(u1) if act_silu else u1
            yp = inv_s2 * (a0 + a1)
            ym = inv_s2 * (a0 - a1)
            if use_res:
                yp = yp + r1
                ym = ym + r2
            return yp, ym

        def ln_fast(a, b, ww, bb, r1, r2):
            ln.weight = ww
            ln.bias = bb
            if use_res:
                return ln(a, b, res_p=r1, res_m=r2, compute_dtype=mx.float32)
            return ln(a, b, compute_dtype=mx.float32)

        (yp_f, ym_f), grads_f = mx.vjp(ln_fast, [zp, zm, w0, b0, rp, rm], [gp, gm])
        (yp_r, ym_r), grads_r = mx.vjp(ln_ref, [zp, zm, w0, b0, rp, rm], [gp, gm])
        mx.eval(yp_f, ym_f, grads_f, yp_r, ym_r, grads_r)
        assert float(mx.max(mx.abs(yp_f - yp_r)).item()) < 1e-5
        assert float(mx.max(mx.abs(ym_f - ym_r)).item()) < 1e-5
        for gf, gr in zip(grads_f, grads_r, strict=True):
            assert float(mx.max(mx.abs(gf - gr)).item()) < 5e-5

    # 4. SymPostRMSNorm forward & backward (both even_only=True and even_only=False)
    for num_e, dim, even_only in [(0, 256, False), (2, 384, True)]:
        pn = SymPostRMSNorm(dim, num_ensemble=num_e)
        m = dim // 2
        w0 = mx.array(rng.uniform(0.5, 1.5, size=pn.weight.shape).astype(np.float32))
        sh = (num_e, 16, m) if num_e > 0 else (16, m)
        hp = mx.array(rng.standard_normal(sh).astype(np.float32))
        hm = mx.array(rng.standard_normal(sh).astype(np.float32))
        gp = mx.array(rng.standard_normal(sh).astype(np.float32))
        gm = mx.array(rng.standard_normal(sh).astype(np.float32))

        def pn_ref(a, b, ww):
            msq = 0.5 * (mx.mean(a * a, axis=-1, keepdims=True) + mx.mean(b * b, axis=-1, keepdims=True))
            rrms = mx.rsqrt(msq + pn.eps)
            wb = ww[:, None, :] if num_e > 0 else ww
            yp = a * rrms * wb
            return yp if even_only else (yp, b * rrms * wb)

        def pn_fast(a, b, ww):
            pn.weight = ww
            return pn(a, b, even_only=even_only, compute_dtype=mx.float32)

        cot = [gp] if even_only else [gp, gm]
        out_f, grads_f = mx.vjp(pn_fast, [hp, hm, w0], cot)
        out_r, grads_r = mx.vjp(pn_ref, [hp, hm, w0], cot)
        mx.eval(out_f, grads_f, out_r, grads_r)
        if even_only:
            assert float(mx.max(mx.abs(out_f[0] - out_r[0])).item()) < 1e-5
        else:
            assert float(mx.max(mx.abs(out_f[0] - out_r[0])).item()) < 1e-5
            assert float(mx.max(mx.abs(out_f[1] - out_r[1])).item()) < 1e-5
        for gf, gr in zip(grads_f, grads_r, strict=True):
            assert float(mx.max(mx.abs(gf - gr)).item()) < 5e-5


def test_actor_split_daobs_and_batched_dparams_vjp_parity():
    """Verify FlashSACActor d_aobs-only VJP + batched [H*W] d_params VJP matches per-step full VJP."""
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    actor = FlashSACActor(seed=19)
    params = actor.trainable_parameters()
    flat_p = tree_flatten(params)
    p_keys = [k for k, _ in flat_p]
    p_vals = [v for _, v in flat_p]

    rng = np.random.default_rng(2028)
    h_steps, w_envs = 4, 16
    obs_hw = mx.array(rng.standard_normal((h_steps, w_envs, 1704)).astype(np.float32))
    eps_hw = mx.array(rng.standard_normal((h_steps, w_envs, 29)).astype(np.float32))
    ga_hw = mx.array(rng.standard_normal((h_steps, w_envs, 29)).astype(np.float32)) / float(h_steps * w_envs)
    dlp_hw = mx.array(rng.standard_normal((h_steps, w_envs)).astype(np.float32)) / float(h_steps * w_envs)

    # 1. Per-step full VJP (reference)
    dp_acc = None
    dx_list = []
    for k in range(h_steps):
        def _full(*primals):
            pt = tree_unflatten(list(zip(p_keys, primals[:-1])))
            orig = actor.trainable_parameters()
            try:
                actor.update(pt)
                act, info = actor.sample_with_eps(primals[-1], eps_hw[k], compute_dtype=mx.float32)
                return act, info["log_prob"]
            finally:
                actor.update(orig)

        _, vjps = mx.vjp(_full, [*p_vals, obs_hw[k]], [ga_hw[k], dlp_hw[k]])
        dp_k = tree_unflatten(list(zip(p_keys, vjps[:-1])))
        dp_acc = dp_k if dp_acc is None else tree_map(lambda a, b: a + b, dp_acc, dp_k)
        dx_list.append(vjps[-1])
    dx_full = mx.stack(dx_list, axis=0)

    # 2. Split: per-step d_aobs-only VJP + single batched [H*W] d_params-only VJP
    dx_only_list = []
    for k in range(h_steps):
        def _dx(x_in):
            act, info = actor.sample_with_eps(x_in, eps_hw[k], compute_dtype=mx.float32)
            return act, info["log_prob"]

        _, (dx_k,) = mx.vjp(_dx, [obs_hw[k]], [ga_hw[k], dlp_hw[k]])
        dx_only_list.append(dx_k)
    dx_split = mx.stack(dx_only_list, axis=0)

    def _dp_batched(*p_primals):
        pt = tree_unflatten(list(zip(p_keys, p_primals)))
        orig = actor.trainable_parameters()
        try:
            actor.update(pt)
            act, info = actor.sample_with_eps(
                obs_hw.reshape(h_steps * w_envs, 1704),
                eps_hw.reshape(h_steps * w_envs, 29),
                compute_dtype=mx.float32,
            )
            return act, info["log_prob"]
        finally:
            actor.update(orig)

    _, vjps_p = mx.vjp(
        _dp_batched,
        list(p_vals),
        [ga_hw.reshape(h_steps * w_envs, 29), dlp_hw.reshape(h_steps * w_envs)],
    )
    dp_batched = tree_unflatten(list(zip(p_keys, vjps_p)))

    mx.eval(dx_full, dx_split, dp_acc, dp_batched)
    assert float(mx.max(mx.abs(dx_full - dx_split)).item()) < 1e-5
    for (k1, v1), (_, v2) in zip(tree_flatten(dp_acc), tree_flatten(dp_batched), strict=True):
        err = float(mx.max(mx.abs(v1 - v2)).item())
        assert err < 2e-4, f"Batched d_params mismatch on {k1}: err={err}"


@pytest.mark.parametrize(
    ("compute_dtype", "use_cpu_ieee_fp32"),
    [
        (mx.float32, True),   # True IEEE-754 FP32: exact < 1e-5 max_abs & rel_l2 across all 36 params
        (mx.float32, False),  # GPU FP32 (M5 Max NAX TF32 matmul): tests custom Metal kernels in FP32
        (mx.bfloat16, False), # GPU BF16 (production path): tests custom Metal kernels in BF16
    ],
)
def test_actor_saved_cache_backward_exact_parity(compute_dtype: mx.Dtype, use_cpu_ieee_fp32: bool):
    """Verify saved-activation forward + split dX / batched [H*W] dW matches per-step mx.vjp."""
    from mlx.utils import tree_flatten, tree_map, tree_unflatten

    prev_dev = mx.default_device()
    if use_cpu_ieee_fp32:
        mx.set_default_device(mx.cpu)
    try:
        actor = FlashSACActor(seed=23)
        params = actor.trainable_parameters()
        flat_p = tree_flatten(params)
        p_vals = [v for _, v in flat_p]

        rng = np.random.default_rng(2029 if compute_dtype == mx.float32 else 2030)
        h_steps = 4
        w_envs = 8 if use_cpu_ieee_fp32 else 32
        gamma = 0.98
        weights_k = [float(gamma ** k) for k in range(h_steps)]
        clip_v = 10.0

        # Raw observations with realistic scale so some entries trigger the clip boundary
        obs_raw_np = rng.standard_normal((h_steps, w_envs, 1704)).astype(np.float32) * 3.5
        obs_raw_np[0, 0, :8] = 50.0
        obs_raw_np[1, 3, 100:110] = -50.0
        a_mean = mx.array(rng.standard_normal((1704,)).astype(np.float32) * 0.5)
        a_istd = mx.array(rng.uniform(0.5, 2.5, size=(1704,)).astype(np.float32))
        obs_raw_hw = mx.array(obs_raw_np, dtype=mx.float32)
        eps_hw = mx.array(rng.standard_normal((h_steps, w_envs, 29)).astype(np.float32))
        ga_hw = mx.array(rng.standard_normal((h_steps, w_envs, 29)).astype(np.float32)) / float(h_steps * w_envs)
        dlp_hw = mx.array(rng.standard_normal((h_steps, w_envs)).astype(np.float32)) / float(h_steps * w_envs)

        # 1. Reference: per-step compiled mx.vjp matching runner.py _compiled_actor_vjp
        def _ref_vjp_step(p_in, aobs_raw, mean, istd, eps, ga, dlp):
            fp = tree_flatten(p_in)
            keys = [k for k, _ in fp]
            vals = [v for _, v in fp]

            def _fn(*primals):
                pt = tree_unflatten(list(zip(keys, primals[:-1])))
                orig = actor.trainable_parameters()
                try:
                    actor.update(pt)
                    x = FlashSACActor.norm_clip_obs(primals[-1], mean, istd, clip_v)
                    act, info = actor.sample_with_eps(x, eps, compute_dtype=compute_dtype)
                    return act, info["log_prob"]
                finally:
                    actor.update(orig)

            outs, vjps = mx.vjp(_fn, [*vals, aobs_raw.astype(mx.float32)], [ga, dlp])
            d_params = tree_unflatten(list(zip(keys, vjps[:-1])))
            return outs[0], outs[1], d_params, vjps[-1]

        compiled_ref_vjp = mx.compile(_ref_vjp_step)

        ref_acts = []
        ref_logps = []
        ref_dx_list = []
        ref_dp_acc = None
        for k in range(h_steps):
            act_r, lp_r, dp_k, dx_k = compiled_ref_vjp(
                params, obs_raw_hw[k], a_mean, a_istd, eps_hw[k], ga_hw[k], dlp_hw[k]
            )
            ref_acts.append(act_r)
            ref_logps.append(lp_r)
            ref_dx_list.append(dx_k)
            wk = weights_k[k]
            if ref_dp_acc is None:
                ref_dp_acc = tree_map(lambda g: g * wk, dp_k)
            else:
                ref_dp_acc = tree_map(lambda a, b: a + b * wk, ref_dp_acc, dp_k)

        # 2. New saved-activation compiled pipeline: fwd_cache -> bwd_dx -> bwd_dw_batched
        def _fwd_cache_step(p_in, aobs_raw, mean, istd, eps):
            orig = actor.trainable_parameters()
            try:
                actor.update(p_in)
                x = FlashSACActor.norm_clip_obs(aobs_raw, mean, istd, clip_v)
                return actor.sample_with_eps_cache(x, eps, compute_dtype=compute_dtype)
            finally:
                actor.update(orig)

        def _bwd_dx_step(p_in, cache, aobs_raw, mean, istd, ga, dlp):
            orig = actor.trainable_parameters()
            try:
                actor.update(p_in)
                d_obs_n, dz = actor.backward_dx_from_cache(cache, ga, dlp, compute_dtype=compute_dtype)
                d_aobs_raw = FlashSACActor.norm_clip_obs_bwd(d_obs_n, aobs_raw, mean, istd, clip_v)
                return d_aobs_raw, dz
            finally:
                actor.update(orig)

        def _bwd_dw_batched(caches, dzs, w_arr):
            return actor.backward_dw_batched(caches, dzs, w_arr, compute_dtype=compute_dtype)

        compiled_fwd_cache = mx.compile(_fwd_cache_step)
        compiled_bwd_dx = mx.compile(_bwd_dx_step)
        compiled_bwd_dw = mx.compile(_bwd_dw_batched)

        new_acts = []
        new_logps = []
        caches_list = []
        for k in range(h_steps):
            act_k, lp_k, cache_k = compiled_fwd_cache(params, obs_raw_hw[k], a_mean, a_istd, eps_hw[k])
            new_acts.append(act_k)
            new_logps.append(lp_k)
            caches_list.append(cache_k)

        new_dx_list = []
        dzs_list = []
        for k in range(h_steps):
            dx_k, dz_k = compiled_bwd_dx(
                params, caches_list[k], obs_raw_hw[k], a_mean, a_istd, ga_hw[k], dlp_hw[k]
            )
            new_dx_list.append(dx_k)
            dzs_list.append(dz_k)

        w_mx = mx.array(weights_k, dtype=mx.float32)
        new_dp = compiled_bwd_dw(caches_list, dzs_list, w_mx)

        mx.eval(ref_acts, ref_logps, ref_dx_list, ref_dp_acc, new_acts, new_logps, new_dx_list, new_dp)

        # Verify exact forward parity
        for k in range(h_steps):
            act_err = float(mx.max(mx.abs(new_acts[k] - ref_acts[k])).item())
            lp_err = float(mx.max(mx.abs(new_logps[k] - ref_logps[k])).item())
            assert act_err < 1e-5, f"Step {k} action mismatch: {act_err}"
            assert lp_err < 1e-5, f"Step {k} log_prob mismatch: {lp_err}"

        # Verify d_aobs_raw parity at every step
        for k in range(h_steps):
            diff = (new_dx_list[k] - ref_dx_list[k]).astype(mx.float32)
            max_abs = float(mx.max(mx.abs(diff)).item())
            denom = float(mx.sqrt(mx.sum(ref_dx_list[k].astype(mx.float32) ** 2)).item()) + 1e-12
            rel_l2 = float(mx.sqrt(mx.sum(diff * diff)).item()) / denom
            if use_cpu_ieee_fp32:
                assert max_abs < 1e-5, f"IEEE FP32 step {k} d_aobs max_abs={max_abs}"
                assert rel_l2 < 1e-5, f"IEEE FP32 step {k} d_aobs rel_l2={rel_l2}"
            elif compute_dtype == mx.float32:
                assert max_abs < 1e-5, f"GPU FP32 step {k} d_aobs max_abs={max_abs}"
                assert rel_l2 < 5e-4, f"GPU FP32 step {k} d_aobs rel_l2={rel_l2}"
            else:
                assert max_abs < 1e-4, f"BF16 step {k} d_aobs max_abs={max_abs}"
                assert rel_l2 < 5e-3, f"BF16 step {k} d_aobs rel_l2={rel_l2}"

        # Verify EVERY SINGLE trainable parameter gradient tensor (structure, keys, shapes, values)
        ref_flat = tree_flatten(ref_dp_acc)
        new_flat = tree_flatten(new_dp)
        assert [k for k, _ in ref_flat] == [k for k, _ in new_flat], "Parameter gradient tree keys mismatch!"
        assert len(new_flat) == len(p_vals)

        for (key, g_ref), (_, g_new) in zip(ref_flat, new_flat, strict=True):
            assert g_new.shape == g_ref.shape, f"{key} shape mismatch: {g_new.shape} vs {g_ref.shape}"
            assert g_new.dtype == mx.float32, f"{key} expected float32 grad, got {g_new.dtype}"
            diff = g_new - g_ref
            max_abs = float(mx.max(mx.abs(diff)).item())
            denom = float(mx.sqrt(mx.sum(g_ref * g_ref)).item()) + 1e-12
            rel_l2 = float(mx.sqrt(mx.sum(diff * diff)).item()) / denom
            if use_cpu_ieee_fp32:
                assert max_abs < 1e-5, f"IEEE FP32 {key}: max_abs={max_abs} rel_l2={rel_l2}"
                assert rel_l2 < 1e-5, f"IEEE FP32 {key}: max_abs={max_abs} rel_l2={rel_l2}"
            elif compute_dtype == mx.float32:
                assert rel_l2 < 5e-4, f"GPU FP32 {key}: max_abs={max_abs} rel_l2={rel_l2}"
            else:
                assert rel_l2 < 5e-3, f"BF16 {key}: max_abs={max_abs} rel_l2={rel_l2}"
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_actor_saved_cache_backward_hybrid_squash_betas(beta: float):
    """Verify saved-activation backward exact parity for action_head_beta in {0.0, 0.5}."""
    from mlx.utils import tree_flatten, tree_unflatten

    actor = FlashSACActor(seed=31, action_head_beta=beta)
    params = actor.trainable_parameters()
    flat_p = tree_flatten(params)
    p_keys = [k for k, _ in flat_p]
    p_vals = [v for _, v in flat_p]

    rng = np.random.default_rng(3031)
    obs = mx.array(rng.standard_normal((16, 1704)).astype(np.float32))
    eps = mx.array(rng.standard_normal((16, 29)).astype(np.float32))
    ga = mx.array(rng.standard_normal((16, 29)).astype(np.float32)) / 16.0
    dlp = mx.array(rng.standard_normal((16,)).astype(np.float32)) / 16.0

    def _ref(*primals):
        pt = tree_unflatten(list(zip(p_keys, primals[:-1])))
        orig = actor.trainable_parameters()
        try:
            actor.update(pt)
            act, info = actor.sample_with_eps(primals[-1], eps, compute_dtype=mx.float32)
            return act, info["log_prob"]
        finally:
            actor.update(orig)

    _, vjps = mx.vjp(_ref, [*p_vals, obs], [ga, dlp])
    dp_ref = tree_unflatten(list(zip(p_keys, vjps[:-1])))
    dx_ref = vjps[-1]

    _, _, cache = actor.sample_with_eps_cache(obs, eps, compute_dtype=mx.float32)
    dx_new, dz = actor.backward_dx_from_cache(cache, ga, dlp, compute_dtype=mx.float32)
    dp_new = actor.backward_dw_batched([cache], [dz], [1.0], compute_dtype=mx.float32)
    mx.eval(dx_ref, dp_ref, dx_new, dp_new)

    assert float(mx.max(mx.abs(dx_new - dx_ref)).item()) < 1e-5
    for (k, v_ref), (_, v_new) in zip(tree_flatten(dp_ref), tree_flatten(dp_new), strict=True):
        assert float(mx.max(mx.abs(v_new - v_ref)).item()) < 1e-5, f"beta={beta} {k} mismatch"
