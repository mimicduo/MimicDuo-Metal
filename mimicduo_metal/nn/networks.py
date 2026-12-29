"""Frozen MimicDuo neural network architectures in pure Apple MLX.

Implements:
- ``GoalBottleneckEncoder``: ``UnitRMSNorm(544) -> UnitLinear(544,512)->LN->SiLU ->
    UnitLinear(512,256)->LN->SiLU -> UnitLinear(256,64)+b -> tanh``.
- ``FlashSACActor``: 1,704-D deployable input with ``pi_skip=3`` direct goal frames (204-D) +
    64-D goal bottleneck ``z`` -> pyramid trunk ``1428 -> 2048 -> 1024 -> 512 -> 256`` ->
    ``UnitRMSNorm(256)`` -> ``NormalTanhPolicy`` (``action_head_beta=1.0``).
- ``FlashSACDoubleCritic``: 922-D privileged state input -> 2 independent ensemble networks,
    each ``UnitRMSNorm(922) -> UnitLinear(922,384) -> 2x SimBa residual blocks (384->1536->384,
    LN+SiLU) -> UnitRMSNorm(384) -> zero-initialized 32-bin HL-Gauss logits head`` (even subspace).

Both models natively operate in the Z2 orthonormal Hadamard eigenbasis (exact 2x FLOP reduction)
and provide ``export_dense_state_dict()`` / ``load_dense_state_dict()`` for exact PyTorch
checkpoint interoperability.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mimicduo_metal.nn.layers import (
    EnsembleHLGaussHead,
    NormalTanhPolicy,
    RowRenormalizer,
    SymPostRMSNorm,
    SymUnitLayerNorm,
    UnitLinear,
    UnitRMSNorm,
    fused_concat_2d,
    fused_weighted_concat_2d,
)
from mimicduo_metal.nn.sym import (
    GOAL_FRAME_MAP,
    PJ_MAP,
    PJ_UNSIGNED_MAP,
    SymEigenBasis,
    SymMap,
    build_aobs_map,
    build_cobs_map,
    cat_maps,
    split_sym_map,
    swap_map,
)

_INV_SQRT2: float = math.sqrt(0.5)


class GoalBottleneckEncoder(nn.Module):
    """Z2-equivariant goal-compression bottleneck: RMSNorm -> SiLU MLP -> tanh(z).

    Default frozen paper recipe:
      ``UnitRMSNorm(544) -> UnitLinear(544,512)->LN->SiLU ->
        UnitLinear(512,256)->LN->SiLU -> UnitLinear(256,64)+b -> tanh``.
    """

    def __init__(
        self,
        goal_dim: int = 544,
        hidden_dims: Sequence[int] = (512, 256),
        enc_dim: int = 64,
        *,
        goal_map: SymMap | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.goal_dim = int(goal_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.enc_dim = int(enc_dim)

        if goal_map is None:
            assert self.goal_dim % 68 == 0, f"Provide goal_map for non-68*K goal_dim={self.goal_dim}"
            goal_map = cat_maps(*([GOAL_FRAME_MAP] * (self.goal_dim // 68)))
        self._goal_map = goal_map
        self._goal_basis = SymEigenBasis(goal_map)

        self.in_norm = UnitRMSNorm(self.goal_dim, sym_map=goal_map)
        layers: list[UnitLinear] = []
        norms: list[SymUnitLayerNorm] = []
        prev_dim = self.goal_dim
        prev_basis = self._goal_basis
        for i, h_d in enumerate(self.hidden_dims):
            cur_basis = SymEigenBasis(swap_map(h_d))
            s_i = None if seed is None else seed + 10 * (i + 1)
            layers.append(UnitLinear(prev_dim, h_d, in_basis=prev_basis, out_basis=cur_basis, seed=s_i))
            norms.append(SymUnitLayerNorm(h_d, act_silu=True))
            prev_dim = h_d
            prev_basis = cur_basis
        self.layers = layers
        self.norms = norms

        self._out_basis = SymEigenBasis(swap_map(self.enc_dim))
        s_out = None if seed is None else seed + 99
        self.out_w = UnitLinear(
            prev_dim,
            self.enc_dim,
            in_basis=prev_basis,
            out_basis=self._out_basis,
            seed=s_out,
        )
        # Symmetric swap_map(enc_dim) bias: dense [b_half, b_half]
        self.out_bias = mx.zeros((self.enc_dim // 2,), dtype=mx.float32)

    @property
    def in_basis(self) -> SymEigenBasis:
        return self._goal_basis

    def __call__(
        self,
        x_goal: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        return_input_eigen: bool = False,
    ) -> mx.array | tuple[mx.array, tuple[mx.array, mx.array]]:
        gp, gm = self.in_norm.fused_rmsnorm_to_eigen(x_goal, self._goal_basis, compute_dtype=compute_dtype)
        assert gm is not None
        in_eigen = (gp, gm)

        hp, hm = gp, gm
        for lin, norm in zip(self.layers, self.norms, strict=True):
            zp, zm = lin(hp, hm, compute_dtype=compute_dtype)
            hp, hm = norm(zp, zm, compute_dtype=compute_dtype)

        zp, zm = self.out_w(hp, hm, compute_dtype=compute_dtype)
        zpf = zp.astype(mx.float32)
        zmf = zm.astype(mx.float32)
        # Exact butterfly to primal + symmetric bias [b, b] -> tanh
        z0 = mx.tanh(_INV_SQRT2 * (zpf + zmf) + self.out_bias)
        z1 = mx.tanh(_INV_SQRT2 * (zpf - zmf) + self.out_bias)
        z = mx.concatenate([z0, z1], axis=-1).astype(compute_dtype)
        if return_input_eigen:
            return z, in_eigen
        return z

    def forward_with_cache(
        self,
        x_goal: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        save_input: bool = True,
    ) -> tuple[mx.array, list[mx.array]]:
        """Forward pass returning ``(z, cache_items)`` with zero extra FLOPs."""
        gp, gm = self.in_norm.fused_rmsnorm_to_eigen(x_goal, self._goal_basis, compute_dtype=compute_dtype)
        assert gm is not None
        cache: list[mx.array] = [x_goal] if save_input else []

        hp, hm = gp, gm
        for i, (lin, norm) in enumerate(zip(self.layers, self.norms, strict=True)):
            if i == 0:
                cache.append(hp)
                if lin.has_minus:
                    cache.append(hm)
            zp, zm = lin(hp, hm, compute_dtype=compute_dtype)
            cache.append(zp)
            cache.append(zm)
            hp, hm = norm(zp, zm, compute_dtype=compute_dtype)

        zp_out, zm_out = self.out_w(hp, hm, compute_dtype=compute_dtype)
        zpf = zp_out.astype(mx.float32)
        zmf = zm_out.astype(mx.float32)
        z0 = mx.tanh(_INV_SQRT2 * (zpf + zmf) + self.out_bias)
        z1 = mx.tanh(_INV_SQRT2 * (zpf - zmf) + self.out_bias)
        cache.append(z0)
        cache.append(z1)
        z = mx.concatenate([z0, z1], axis=-1).astype(compute_dtype)
        return z, cache

    def backward_dx_from_cache(
        self,
        cache: Sequence[mx.array],
        d_z: mx.array,
        *,
        x_goal_override: mx.array | None = None,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, list[mx.array]]:
        """Analytical backward computing ``d_x_goal`` and per-layer upstream grads (no ``dW`` GEMMs)."""
        idx = 0
        if x_goal_override is not None:
            x_goal = x_goal_override
        else:
            x_goal = cache[idx]; idx += 1
        layer_z: list[tuple[mx.array, mx.array]] = []
        for i, lin in enumerate(self.layers):
            if i == 0:
                idx += 2 if lin.has_minus else 1  # skip input eigen (used in backward_dw_batched)
            zp_i = cache[idx]; zm_i = cache[idx + 1]; idx += 2
            layer_z.append((zp_i, zm_i))
        z0 = cache[idx]; z1 = cache[idx + 1]; idx += 2

        d_zf = d_z.astype(mx.float32)
        m = self.enc_dim // 2
        d_z0 = d_zf[..., :m]
        d_z1 = d_zf[..., m:]
        d_u0 = d_z0 * (1.0 - z0 * z0)
        d_u1 = d_z1 * (1.0 - z1 * z1)

        reduce_axes = tuple(range(d_u0.ndim - 1))
        d_out_bias = mx.sum(d_u0 + d_u1, axis=reduce_axes)
        d_zp_out = (_INV_SQRT2 * (d_u0 + d_u1)).astype(compute_dtype)
        d_zm_out = (_INV_SQRT2 * (d_u0 - d_u1)).astype(compute_dtype)

        if self.out_w.has_minus:
            d_hp, d_hm = self.out_w.backward_dx(d_zp_out, d_zm_out, compute_dtype=compute_dtype)
        else:
            d_hp = self.out_w.backward_dx(d_zp_out, None, compute_dtype=compute_dtype)
            d_hm = mx.zeros_like(d_hp)

        n_layers = len(self.layers)
        layer_dz_rev: list[list[mx.array]] = []
        for i in range(n_layers - 1, -1, -1):
            lin = self.layers[i]
            norm = self.norms[i]
            zp_i, zm_i = layer_z[i]
            d_zp, d_zm, d_nw, d_nb = norm.backward(zp_i, zm_i, d_hp, d_hm)
            if lin.has_minus:
                d_hp, d_hm = lin.backward_dx(d_zp, d_zm, compute_dtype=compute_dtype)
                layer_dz_rev.append([d_zp, d_zm, d_nw, d_nb])
            else:
                d_hp = lin.backward_dx(d_zp, None, compute_dtype=compute_dtype)
                d_hm = mx.zeros_like(d_hp)
                layer_dz_rev.append([d_zp, d_nw, d_nb])

        d_x_goal, d_in_w = self.in_norm.fused_rmsnorm_to_eigen_bwd(x_goal, self._goal_basis, d_hp, d_hm)

        # Pack dz items in forward order: [in_norm_w, layer_0.., out_w_dz.., out_bias]
        dz_items: list[mx.array] = [d_in_w]
        for items in reversed(layer_dz_rev):
            dz_items.extend(items)
        dz_items.append(d_zp_out)
        if self.out_w.has_minus:
            dz_items.append(d_zm_out)
        dz_items.append(d_out_bias)
        return d_x_goal, dz_items


class PyramidLayer(nn.Module):
    """Z2 block-diagonal pyramid decoder layer: ``UnitLinear -> SymUnitLayerNorm -> SiLU``."""

    def __init__(self, in_dim: int, out_dim: int, *, seed: int | None = None):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self._in_basis = SymEigenBasis(swap_map(self.in_dim))
        self._out_basis = SymEigenBasis(swap_map(self.out_dim))
        self.w = UnitLinear(
            self.in_dim,
            self.out_dim,
            in_basis=self._in_basis,
            out_basis=self._out_basis,
            seed=seed,
        )
        self.norm = SymUnitLayerNorm(self.out_dim, act_silu=True)

    def __call__(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        zp, zm = self.w(hp, hm, compute_dtype=compute_dtype)
        return self.norm(zp, zm, compute_dtype=compute_dtype)


class FlashSACActor(nn.Module):
    """Frozen MimicDuo Z2-equivariant deployable Pyramid Actor with GoalBottleneck.

    Default frozen paper recipe:
      - ``input_dim = 1704`` (= 930 proprio hist + 6 ori6 + 224 pi_body + 544 future_ref)
      - ``goal_dim = 544``, ``pi_skip = 3`` (``goal_skip_dim = 204``), ``goal_enc_dim = 64``,
        ``goal_enc_hidden = (512, 256)``
      - ``trunk_in_dim = 1428`` -> pyramid ``(2048, 1024, 512, 256)`` -> ``UnitRMSNorm(256)``
      - ``NormalTanhPolicy(256, 29)`` with ``mean_scale=0.25, std_scale=0.25,
        log_std in [-5.0, 0.5], action_head_beta=1.0``.
    """

    def __init__(
        self,
        input_dim: int = 1704,
        action_dim: int = 29,
        *,
        goal_dim: int = 544,
        goal_enc_dim: int = 64,
        goal_enc_hidden: Sequence[int] = (512, 256),
        goal_skip_dim: int = 204,
        hidden_dims: Sequence[int] = (2048, 1024, 512, 256),
        mean_scale: float = 0.25,
        std_scale: float = 0.25,
        log_std_min: float = -5.0,
        log_std_max: float = 0.5,
        std_bias_init: float = 0.0,
        action_head_beta: float = 1.0,
        obs_sym_map: SymMap | None = None,
        mean_out_map: SymMap = PJ_MAP,
        std_out_map: SymMap = PJ_UNSIGNED_MAP,
        seed: int | None = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.goal_dim = int(goal_dim)
        self.goal_enc_dim = int(goal_enc_dim)
        self.goal_enc_hidden = tuple(int(h) for h in goal_enc_hidden)
        self.goal_skip_dim = int(goal_skip_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        assert len(self.hidden_dims) >= 1, "hidden_dims must be non-empty"
        self.hidden_dim = int(self.hidden_dims[0])
        self.out_hidden_dim = int(self.hidden_dims[-1])
        self.action_head_beta = float(action_head_beta)

        if obs_sym_map is None:
            if self.input_dim == 1704:
                obs_sym_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
            else:
                raise ValueError(
                    f"obs_sym_map must be provided when input_dim={self.input_dim} != 1704"
                )
        assert len(obs_sym_map[0]) == self.input_dim
        self._obs_sym_map = obs_sym_map

        # Goal bottleneck + direct near-future skip slice
        if self.goal_enc_dim > 0:
            assert 0 < self.goal_dim < self.input_dim
            assert 0 <= self.goal_skip_dim <= self.goal_dim
            self.prop_dim = self.input_dim - self.goal_dim
            self.direct_dim = self.prop_dim + self.goal_skip_dim
            _, goal_map = split_sym_map(obs_sym_map, self.prop_dim)
            direct_map = (
                split_sym_map(obs_sym_map, self.direct_dim)[0]
                if self.direct_dim < self.input_dim
                else obs_sym_map
            )
            self.goal_enc: GoalBottleneckEncoder | None = GoalBottleneckEncoder(
                goal_dim=self.goal_dim,
                hidden_dims=self.goal_enc_hidden,
                enc_dim=self.goal_enc_dim,
                goal_map=goal_map,
                seed=None if seed is None else seed + 1000,
            )
            trunk_in_map = cat_maps(direct_map, swap_map(self.goal_enc_dim))
            self.trunk_in_dim = self.direct_dim + self.goal_enc_dim
        else:
            self.prop_dim = self.input_dim
            self.direct_dim = self.input_dim
            self.goal_enc = None
            trunk_in_map = obs_sym_map
            self.trunk_in_dim = self.input_dim

        self._trunk_in_map = trunk_in_map
        self._trunk_in_basis = SymEigenBasis(trunk_in_map)
        self._d0_basis = SymEigenBasis(swap_map(self.hidden_dim))

        # Embedder: UnitRMSNorm(trunk_in_dim) -> UnitLinear(trunk_in_dim, d0)
        self.embedder_norm = UnitRMSNorm(self.trunk_in_dim, sym_map=trunk_in_map)
        self.embedder_w = UnitLinear(
            self.trunk_in_dim,
            self.hidden_dim,
            in_basis=self._trunk_in_basis,
            out_basis=self._d0_basis,
            seed=None if seed is None else seed + 2000,
        )
        self.emb_act_norm = SymUnitLayerNorm(self.hidden_dim, act_silu=True)

        # Pyramid decoder layers: d0 -> d1 -> ... -> d_{L-1}
        self.pyramid: list[PyramidLayer] = [
            PyramidLayer(
                self.hidden_dims[i],
                self.hidden_dims[i + 1],
                seed=None if seed is None else seed + 3000 + 10 * i,
            )
            for i in range(len(self.hidden_dims) - 1)
        ]

        # Post RMSNorm + Policy Head
        self.post_norm = SymPostRMSNorm(self.out_hidden_dim)
        self.predictor = NormalTanhPolicy(
            hidden_dim=self.out_hidden_dim,
            action_dim=self.action_dim,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            mean_scale=mean_scale,
            std_scale=std_scale,
            std_bias_init=std_bias_init,
            action_head_beta=action_head_beta,
            in_basis=SymEigenBasis(swap_map(self.out_hidden_dim)),
            mean_out_map=mean_out_map,
            std_out_map=std_out_map,
            seed=None if seed is None else seed + 4000,
        )

        # Hyperspherical initialization projection
        self._renormalizer = RowRenormalizer(self)
        self.normalize_parameters()
        self._dw_keep_with_obs: frozenset[int] = self._compute_dw_keep_indices(has_obs=True)
        self._dw_keep_no_obs: frozenset[int] = self._compute_dw_keep_indices(has_obs=False)

    def _compute_dw_keep_indices(self, *, has_obs: bool) -> frozenset[int]:
        keep: set[int] = set()
        ci = 1 if has_obs else 0
        if self.goal_enc is not None:
            for i, lin in enumerate(self.goal_enc.layers):
                if i == 0:
                    keep.add(ci); ci += 1
                    if lin.has_minus:
                        keep.add(ci); ci += 1
                keep.add(ci); keep.add(ci + 1)  # pre-norm (zp, zm) reconstructs next layer hp/hm
                ci += 2
            ci += 2  # (z0, z1)
        keep.add(ci); ci += 1  # xp_emb
        if self.embedder_w.has_minus:
            keep.add(ci); ci += 1  # xm_emb
        keep.add(ci); keep.add(ci + 1)  # (zp_emb, zm_emb)
        ci += 2
        for _ in self.pyramid:
            keep.add(ci); keep.add(ci + 1)  # (zp, zm)
            ci += 2
        return frozenset(keep)

    def trim_cache_for_dw(
        self, cache: Sequence[mx.array | None], *, has_obs: bool = False
    ) -> list[mx.array | None]:
        """Drop all dX-only tensors (~43% of cache bytes) once ``backward_dx_from_cache`` is queued."""
        keep = self._dw_keep_with_obs if has_obs else self._dw_keep_no_obs
        return [t if i in keep else None for i, t in enumerate(cache)]

    @property
    def obs_sym_map(self) -> SymMap:
        return self._obs_sym_map

    @property
    def trunk_in_basis(self) -> SymEigenBasis:
        return self._trunk_in_basis

    def normalize_parameters(self) -> None:
        self._renormalizer(self)

    def encode(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        return_white_inputs: bool = False,
    ) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, dict[str, tuple[mx.array, mx.array]]]:
        white_inputs: dict[str, tuple[mx.array, mx.array]] = {}
        if self.goal_enc is not None:
            x_direct = observations[..., : self.direct_dim].astype(compute_dtype)
            x_goal = observations[..., self.prop_dim :]
            if return_white_inputs:
                z, g_eig = self.goal_enc(x_goal, compute_dtype=compute_dtype, return_input_eigen=True)
                white_inputs["goal_enc.layers.0"] = g_eig
            else:
                z = self.goal_enc(x_goal, compute_dtype=compute_dtype, return_input_eigen=False)
            x = mx.concatenate([x_direct, z], axis=-1)
        else:
            x = observations

        xp, xm = self.embedder_norm.fused_rmsnorm_to_eigen(
            x, self._trunk_in_basis, compute_dtype=compute_dtype, pad_to_8=True
        )
        assert xm is not None
        if return_white_inputs:
            white_inputs["embedder_w"] = (
                xp[..., : self._trunk_in_basis.d_plus],
                xm[..., : self._trunk_in_basis.d_minus],
            )

        hp, hm = self.embedder_w(xp, xm, compute_dtype=compute_dtype)
        hp, hm = self.emb_act_norm(hp, hm, compute_dtype=compute_dtype)
        for layer in self.pyramid:
            hp, hm = layer(hp, hm, compute_dtype=compute_dtype)

        hp, hm = self.post_norm(hp, hm, even_only=False, compute_dtype=compute_dtype)
        if return_white_inputs:
            return hp, hm, white_inputs
        return hp, hm

    def get_mean_and_log_std(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        hp, hm = self.encode(observations, compute_dtype=compute_dtype, return_white_inputs=False)
        return self.predictor.get_mean_and_log_std(hp, hm, compute_dtype=compute_dtype)

    def get_mean_and_std(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        hp, hm = self.encode(observations, compute_dtype=compute_dtype, return_white_inputs=False)
        return self.predictor.get_mean_and_std(hp, hm, compute_dtype=compute_dtype)

    def sample_with_eps(
        self,
        observations: mx.array,
        eps: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        return_white_inputs: bool = False,
    ) -> tuple[mx.array, dict[str, Any]]:
        if return_white_inputs:
            hp, hm, white_inputs = self.encode(
                observations, compute_dtype=compute_dtype, return_white_inputs=True
            )
            action, info = self.predictor.sample_with_eps(hp, hm, eps, compute_dtype=compute_dtype)
            info["white_inputs"] = white_inputs
            return action, info
        hp, hm = self.encode(observations, compute_dtype=compute_dtype, return_white_inputs=False)
        return self.predictor.sample_with_eps(hp, hm, eps, compute_dtype=compute_dtype)

    @staticmethod
    def norm_clip_obs(
        obs_raw: mx.array,
        mean: mx.array,
        inv_std: mx.array,
        clip_v: float,
    ) -> mx.array:
        """Normalize and clip raw observations identically to ``MimicDuoTrainer``."""
        return mx.clip((obs_raw.astype(mx.float32) - mean) * inv_std, -clip_v, clip_v)

    @staticmethod
    def norm_clip_obs_bwd(
        d_obs_normed: mx.array,
        obs_raw: mx.array,
        mean: mx.array,
        inv_std: mx.array,
        clip_v: float,
    ) -> mx.array:
        """Exact analytical VJP through ``mx.clip((obs_raw.astype(f32) - mean) * inv_std, -c, c)``."""
        y = (obs_raw.astype(mx.float32) - mean) * inv_std
        mask = (y > -clip_v) & (y < clip_v)
        return mx.where(mask, d_obs_normed.astype(mx.float32) * inv_std, 0.0)

    def sample_with_eps_cache(
        self,
        observations: mx.array,
        eps: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
        save_obs: bool = True,
    ) -> tuple[mx.array, mx.array, tuple[mx.array, ...]]:
        """Zero-extra-FLOP forward pass returning ``(action, log_prob, cache)``.

        Caches linear inputs and pre-norm activations for zero-recomputation ``dX`` and
        peak-TFLOPS batched ``dW`` GEMMs. When ``save_obs=False``, omits ``observations``
        (avoiding redundant 10.3 MB/step ``x_goal`` + ``x_trunk`` storage when the caller
        already holds ``aobs_list``).
        """
        cache: list[mx.array] = [observations] if save_obs else []
        if self.goal_enc is not None:
            x_direct = observations[..., : self.direct_dim].astype(compute_dtype)
            x_goal = observations[..., self.prop_dim :]
            z, ge_cache = self.goal_enc.forward_with_cache(
                x_goal, compute_dtype=compute_dtype, save_input=False
            )
            cache.extend(ge_cache)
            x_trunk = mx.concatenate([x_direct, z], axis=-1)
        else:
            x_trunk = observations

        xp_emb, xm_emb = self.embedder_norm.fused_rmsnorm_to_eigen(
            x_trunk, self._trunk_in_basis, compute_dtype=compute_dtype, pad_to_8=True
        )
        assert xm_emb is not None
        cache.append(xp_emb)
        if self.embedder_w.has_minus:
            cache.append(xm_emb)

        zp_emb, zm_emb = self.embedder_w(xp_emb, xm_emb, compute_dtype=compute_dtype)
        cache.append(zp_emb)
        cache.append(zm_emb)
        hp, hm = self.emb_act_norm(zp_emb, zm_emb, compute_dtype=compute_dtype)

        for layer in self.pyramid:
            zp, zm = layer.w(hp, hm, compute_dtype=compute_dtype)
            cache.append(zp)
            cache.append(zm)
            hp, hm = layer.norm(zp, zm, compute_dtype=compute_dtype)

        ph_p, ph_m = self.post_norm(hp, hm, even_only=False, compute_dtype=compute_dtype)

        action, log_prob, pred_cache = self.predictor.sample_with_eps_cache(
            ph_p, ph_m, eps, compute_dtype=compute_dtype
        )
        cache.extend(pred_cache)
        return action, log_prob, tuple(cache)

    def _goal_enc_cache_len(self) -> int:
        if self.goal_enc is None:
            return 0
        ge = self.goal_enc
        n = 0
        for i, lin in enumerate(ge.layers):
            if i == 0:
                n += 2 if lin.has_minus else 1
            n += 2  # pre-norm (zp, zm)
        n += 2  # (z0, z1)
        return n

    def backward_dx_from_cache(
        self,
        cache: tuple[mx.array, ...],
        ga_phys: mx.array,
        d_logp: mx.array,
        *,
        observations: mx.array | None = None,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        """Zero-recomputation analytical backward computing ONLY ``dX`` GEMMs + 1D norm/bias grads.

        Never recomputes any ``UnitLinear`` forward matmul and never computes any ``UnitLinear``
        weight gradient ``dW`` (deferred to ``backward_dw_batched`` for peak-TFLOPS batched GEMMs).

        Returns ``(d_obs_normed, dz_tuple)`` where ``d_obs_normed`` has shape ``observations.shape``
        and ``dz_tuple`` is a flat tuple of per-layer upstream eigen grads and 1D norm/bias grads.
        """
        idx = 0
        if observations is not None:
            x_obs = observations
        else:
            x_obs = cache[idx]; idx += 1

        ge_len = self._goal_enc_cache_len()
        ge_cache = cache[idx : idx + ge_len]
        idx += ge_len

        idx += 2 if self.embedder_w.has_minus else 1  # skip emb input eigen
        zp_emb = cache[idx]; zm_emb = cache[idx + 1]; idx += 2

        pyr_z: list[tuple[mx.array, mx.array]] = []
        for _ in self.pyramid:
            zp_i = cache[idx]; zm_i = cache[idx + 1]; idx += 2
            pyr_z.append((zp_i, zm_i))

        pred_cache = cache[idx:]

        # 1. Predictor head backward (dX only)
        d_ph_p, d_ph_m, pred_dz = self.predictor.backward_dx_from_cache(
            pred_cache, ga_phys, d_logp, compute_dtype=compute_dtype
        )

        # 2. Post-RMSNorm backward (recompute tiny [W, 256] post_hp/hm from last norm — zero GEMMs!)
        if self.pyramid:
            post_hp, post_hm = self.pyramid[-1].norm(pyr_z[-1][0], pyr_z[-1][1], compute_dtype=compute_dtype)
        else:
            post_hp, post_hm = self.emb_act_norm(zp_emb, zm_emb, compute_dtype=compute_dtype)
        d_hp, d_hm, d_post_w = self.post_norm.backward(post_hp, post_hm, d_ph_p, d_ph_m, even_only=False)

        # 3. Pyramid layers backward (reverse order, dX only)
        n_pyr = len(self.pyramid)
        pyr_dz_rev: list[list[mx.array]] = []
        for i in range(n_pyr - 1, -1, -1):
            layer = self.pyramid[i]
            zp_i, zm_i = pyr_z[i]
            d_zp, d_zm, d_nw, d_nb = layer.norm.backward(zp_i, zm_i, d_hp, d_hm)
            if layer.w.has_minus:
                d_hp, d_hm = layer.w.backward_dx(d_zp, d_zm, compute_dtype=compute_dtype)
                pyr_dz_rev.append([d_zp, d_zm, d_nw, d_nb])
            else:
                d_hp = layer.w.backward_dx(d_zp, None, compute_dtype=compute_dtype)
                d_hm = mx.zeros_like(d_hp)
                pyr_dz_rev.append([d_zp, d_nw, d_nb])

        # 4. Embedder act-norm, UnitLinear (dX only, 8-aligned N for fast Metal GEMM), and input RMSNorm+eigen
        d_zp_emb, d_zm_emb, d_emb_nw, d_emb_nb = self.emb_act_norm.backward(zp_emb, zm_emb, d_hp, d_hm)
        if self.embedder_w.has_minus:
            d_xp_emb, d_xm_emb = self.embedder_w.backward_dx(
                d_zp_emb, d_zm_emb, compute_dtype=compute_dtype, pad_out_to_8=True
            )
        else:
            d_xp_emb = self.embedder_w.backward_dx(
                d_zp_emb, None, compute_dtype=compute_dtype, pad_out_to_8=True
            )
            d_xm_emb = None

        if self.goal_enc is not None:
            z0 = ge_cache[-2]
            z1 = ge_cache[-1]
            z_cat = mx.concatenate([z0, z1], axis=-1).astype(compute_dtype)
            x_trunk = mx.concatenate([x_obs[..., : self.direct_dim].astype(compute_dtype), z_cat], axis=-1)
        else:
            x_trunk = x_obs

        d_x_trunk, d_emb_rms_w = self.embedder_norm.fused_rmsnorm_to_eigen_bwd(
            x_trunk, self._trunk_in_basis, d_xp_emb, d_xm_emb
        )

        # 5. Goal encoder backward & combine d_obs_normed
        ge_dz: list[mx.array] = []
        if self.goal_enc is not None:
            d_x_direct = d_x_trunk[..., : self.direct_dim]
            d_z = d_x_trunk[..., self.direct_dim :]
            x_goal = x_obs[..., self.prop_dim :]
            d_x_goal, ge_dz = self.goal_enc.backward_dx_from_cache(
                ge_cache, d_z, x_goal_override=x_goal, compute_dtype=compute_dtype
            )
            d_x_direct_out = d_x_direct.astype(d_x_goal.dtype)
            parts: list[mx.array] = [d_x_direct_out[..., : self.prop_dim]]
            if self.goal_skip_dim > 0:
                parts.append(d_x_direct_out[..., self.prop_dim :] + d_x_goal[..., : self.goal_skip_dim])
            if self.direct_dim < self.input_dim:
                parts.append(d_x_goal[..., self.goal_skip_dim :])
            d_obs_normed = mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        else:
            d_obs_normed = d_x_trunk

        # Pack dz_tuple in forward order matching cache layout:
        # [ge_dz..., d_emb_rms_w, d_zp_emb, (d_zm_emb), d_emb_nw, d_emb_nb,
        #  pyr_0.., d_post_w, pred_dz...]
        dz_out: list[mx.array] = []
        dz_out.extend(ge_dz)
        dz_out.append(d_emb_rms_w)
        dz_out.append(d_zp_emb)
        if self.embedder_w.has_minus:
            dz_out.append(d_zm_emb)
        dz_out.append(d_emb_nw)
        dz_out.append(d_emb_nb)
        for items in reversed(pyr_dz_rev):
            dz_out.extend(items)
        dz_out.append(d_post_w)
        dz_out.extend(pred_dz)
        return d_obs_normed, tuple(dz_out)

    def backward_dw_batched(
        self,
        caches_list: Sequence[Sequence[mx.array | None]],
        dzs_list: Sequence[Sequence[mx.array | None]],
        weights_k: Sequence[float] | mx.array,
        *,
        has_obs: bool = True,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> dict[str, Any]:
        """Compute exact parameter gradient tree across all ``H`` rollout steps via batched ``[H*W]`` GEMMs.

        Stacks ``(X_k, w_k * dZ_k)`` across all steps ``k = 0..H-1`` into a single giant BF16/FP32
        GEMM per ``UnitLinear`` eigenblock (zero recomputation!) and sums all 1D norm/bias gradients
        weighted by ``weights_k``. Returns the exact same nested tree structure as
        ``self.trainable_parameters()``.
        """
        h_steps = len(caches_list)
        assert h_steps == len(dzs_list) and h_steps >= 1
        if isinstance(weights_k, mx.array):
            w_f32 = weights_k.astype(mx.float32).reshape(h_steps)
        else:
            w_f32 = mx.array([float(v) for v in weights_k], dtype=mx.float32)

        def _sum_1d(dz_idx: int) -> mx.array:
            stacked = mx.stack([dzs_list[k][dz_idx].astype(mx.float32) for k in range(h_steps)], axis=0)  # type: ignore[union-attr]
            return mx.sum(stacked * w_f32[:, None], axis=0)

        def _linear_dw_single(
            c_idx: int,
            dz_idx: int,
            in_dim: int,
            *,
            x_all_override: mx.array | None = None,
        ) -> mx.array:
            dz_list = [dzs_list[k][dz_idx] for k in range(h_steps)]
            n_out = int(dz_list[0].shape[-1])  # type: ignore[union-attr]
            if x_all_override is not None:
                dz_all = fused_weighted_concat_2d(dz_list, w_f32, dtype=compute_dtype)  # type: ignore[arg-type]
                x_all = x_all_override
            else:
                x_list = [caches_list[k][c_idx] for k in range(h_steps)]
                k_in = int(x_list[0].shape[-1])  # type: ignore[union-attr]
                if n_out <= k_in:
                    dz_all = fused_weighted_concat_2d(dz_list, w_f32, dtype=compute_dtype)  # type: ignore[arg-type]
                    x_all = fused_concat_2d(x_list, dtype=compute_dtype)  # type: ignore[arg-type]
                else:
                    dz_all = fused_concat_2d(dz_list, dtype=compute_dtype)  # type: ignore[arg-type]
                    x_all = fused_weighted_concat_2d(x_list, w_f32, dtype=compute_dtype)  # type: ignore[arg-type]
            dw = UnitLinear._aligned_matmul_tn(dz_all, x_all)
            if int(dw.shape[-1]) > in_dim:
                dw = dw[..., :in_dim]
            return dw.astype(mx.float32)

        def _linear_dw_dict(
            lin: UnitLinear,
            c_idx: int,
            dz_idx: int,
            *,
            xp_override: mx.array | None = None,
            xm_override: mx.array | None = None,
        ) -> tuple[dict[str, mx.array], int, int]:
            assert lin._in_basis is not None
            dwp = _linear_dw_single(c_idx, dz_idx, lin._in_basis.d_plus, x_all_override=xp_override)
            c_idx += 1
            dz_idx += 1
            out: dict[str, mx.array] = {"w_plus": dwp}
            if lin.has_minus:
                dwm = _linear_dw_single(c_idx, dz_idx, lin._in_basis.d_minus, x_all_override=xm_override)
                c_idx += 1
                dz_idx += 1
                out["w_minus"] = dwm
            return out, c_idx, dz_idx

        grads: dict[str, Any] = {}
        ci = 1 if has_obs else 0
        di = 0

        # 1. GoalBottleneckEncoder
        if self.goal_enc is not None:
            ge = self.goal_enc
            d_ge_in_w = _sum_1d(di); di += 1
            ge_layers_g: list[dict[str, mx.array]] = []
            ge_norms_g: list[dict[str, mx.array]] = []
            ge_hp_all: mx.array | None = None
            ge_hm_all: mx.array | None = None
            for i, (lin, norm) in enumerate(zip(ge.layers, ge.norms, strict=True)):
                if i == 0:
                    lw_g, ci, di = _linear_dw_dict(lin, ci, di)
                else:
                    lw_g, _, di = _linear_dw_dict(lin, ci, di, xp_override=ge_hp_all, xm_override=ge_hm_all)
                zp_all = fused_concat_2d([caches_list[k][ci] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
                zm_all = fused_concat_2d([caches_list[k][ci + 1] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
                ci += 2
                ge_hp_all, ge_hm_all = norm(zp_all, zm_all, compute_dtype=compute_dtype)
                del zp_all, zm_all
                d_nw = _sum_1d(di); di += 1
                d_nb = _sum_1d(di); di += 1
                ge_layers_g.append(lw_g)
                ge_norms_g.append({"weight": d_nw, "bias": d_nb})
            ge_out_w_g, _, di = _linear_dw_dict(ge.out_w, ci, di, xp_override=ge_hp_all, xm_override=ge_hm_all)
            del ge_hp_all, ge_hm_all
            ci += 2  # skip (z0, z1)
            d_ge_out_bias = _sum_1d(di); di += 1
            grads["goal_enc"] = {
                "in_norm": {"weight": d_ge_in_w},
                "layers": ge_layers_g,
                "norms": ge_norms_g,
                "out_w": ge_out_w_g,
                "out_bias": d_ge_out_bias,
            }

        # 2. Embedder
        d_emb_rms_w = _sum_1d(di); di += 1
        emb_w_g, ci, di = _linear_dw_dict(self.embedder_w, ci, di)
        zp_emb_idx, zm_emb_idx = ci, ci + 1
        ci += 2  # (zp_emb, zm_emb)
        d_emb_nw = _sum_1d(di); di += 1
        d_emb_nb = _sum_1d(di); di += 1
        grads["embedder_norm"] = {"weight": d_emb_rms_w}
        grads["embedder_w"] = emb_w_g
        grads["emb_act_norm"] = {"weight": d_emb_nw, "bias": d_emb_nb}

        # 3. Pyramid layers (reconstruct post-norm hp/hm on the fly from pre-norm zp/zm -> saves 14.7 MB/step!)
        prev_zp_idx, prev_zm_idx = zp_emb_idx, zm_emb_idx
        prev_norm = self.emb_act_norm
        if self.pyramid:
            pyr_g: list[dict[str, Any]] = []
            for layer in self.pyramid:
                zp_all = fused_concat_2d([caches_list[k][prev_zp_idx] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
                zm_all = fused_concat_2d([caches_list[k][prev_zm_idx] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
                hp_all, hm_all = prev_norm(zp_all, zm_all, compute_dtype=compute_dtype)
                del zp_all, zm_all
                lw_g, _, di = _linear_dw_dict(layer.w, ci, di, xp_override=hp_all, xm_override=hm_all)
                del hp_all, hm_all
                prev_zp_idx, prev_zm_idx = ci, ci + 1
                prev_norm = layer.norm
                ci += 2  # (zp, zm)
                d_nw = _sum_1d(di); di += 1
                d_nb = _sum_1d(di); di += 1
                pyr_g.append({"w": lw_g, "norm": {"weight": d_nw, "bias": d_nb}})
            grads["pyramid"] = pyr_g

        # 4. Post-RMSNorm + Predictor (mean_w & std_w share ph_p_all / ph_m_all)
        d_post_w = _sum_1d(di); di += 1
        grads["post_norm"] = {"weight": d_post_w}
        zp_last = fused_concat_2d([caches_list[k][prev_zp_idx] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
        zm_last = fused_concat_2d([caches_list[k][prev_zm_idx] for k in range(h_steps)], dtype=compute_dtype)  # type: ignore[arg-type]
        post_hp_all, post_hm_all = prev_norm(zp_last, zm_last, compute_dtype=compute_dtype)
        del zp_last, zm_last
        ph_p_all, ph_m_all = self.post_norm(post_hp_all, post_hm_all, even_only=False, compute_dtype=compute_dtype)
        del post_hp_all, post_hm_all

        mean_w_g, _, di = _linear_dw_dict(
            self.predictor.mean_w, ci, di, xp_override=ph_p_all, xm_override=ph_m_all
        )
        d_mean_bias = _sum_1d(di); di += 1
        std_w_g, _, di = _linear_dw_dict(
            self.predictor.std_w, ci, di, xp_override=ph_p_all, xm_override=ph_m_all
        )
        d_std_bias = _sum_1d(di); di += 1
        del ph_p_all, ph_m_all

        grads["predictor"] = {
            "mean_w": mean_w_g,
            "mean_bias": d_mean_bias,
            "std_w": std_w_g,
            "std_bias": d_std_bias,
        }
        return grads

    def __call__(
        self,
        observations: mx.array,
        *,
        eps: mx.array | None = None,
        deterministic: bool = False,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        hp, hm = self.encode(observations, compute_dtype=compute_dtype, return_white_inputs=False)
        return self.predictor(hp, hm, eps=eps, deterministic=deterministic, compute_dtype=compute_dtype)

    def export_dense_state_dict(self) -> dict[str, np.ndarray]:
        """Export standard dense PyTorch-compatible ``FlashSACActor.state_dict()`` (numpy FP32)."""
        sd: dict[str, np.ndarray] = {}
        if self.goal_enc is not None:
            ge = self.goal_enc
            sd["goal_enc.in_norm.weight"] = ge.in_norm.export_dense_weight()
            for i, (lin, norm) in enumerate(zip(ge.layers, ge.norms, strict=True)):
                sd[f"goal_enc.layers.{i}.w.weight"] = lin.to_dense_weight()
                nw, nb = norm.export_dense_weight_bias()
                sd[f"goal_enc.norms.{i}.weight"] = nw
                sd[f"goal_enc.norms.{i}.bias"] = nb
            sd["goal_enc.out_w.w.weight"] = ge.out_w.to_dense_weight()
            ob = np.array(ge.out_bias, dtype=np.float32)
            sd["goal_enc.out_bias"] = np.concatenate([ob, ob], axis=-1)

        sd["embedder.norm.weight"] = self.embedder_norm.export_dense_weight()
        sd["embedder.w.w.weight"] = self.embedder_w.to_dense_weight()
        ew, eb = self.emb_act_norm.export_dense_weight_bias()
        sd["emb_act_norm.weight"] = ew
        sd["emb_act_norm.bias"] = eb

        for i, layer in enumerate(self.pyramid):
            sd[f"pyramid.{i}.w.w.weight"] = layer.w.to_dense_weight()
            nw, nb = layer.norm.export_dense_weight_bias()
            sd[f"pyramid.{i}.norm.weight"] = nw
            sd[f"pyramid.{i}.norm.bias"] = nb

        sd["post_norm.weight"] = self.post_norm.export_dense_weight()
        sd["predictor.mean_w.w.weight"] = self.predictor.mean_w.to_dense_weight()
        sd["predictor.mean_bias"] = np.array(self.predictor._sym_mean_bias(), dtype=np.float32)
        sd["predictor.std_w.w.weight"] = self.predictor.std_w.to_dense_weight()
        sd["predictor.std_bias"] = np.array(self.predictor._sym_std_bias(), dtype=np.float32)
        return sd

    def load_dense_state_dict(self, sd: Mapping[str, np.ndarray]) -> None:
        """Load a dense symmetric PyTorch ``FlashSACActor.state_dict()`` into Z2 eigenblocks."""
        if self.goal_enc is not None:
            ge = self.goal_enc
            ge.in_norm.weight = mx.array(np.asarray(sd["goal_enc.in_norm.weight"], dtype=np.float32))
            for i, (lin, norm) in enumerate(zip(ge.layers, ge.norms, strict=True)):
                lin.load_dense_weight(sd[f"goal_enc.layers.{i}.w.weight"])
                nw = np.asarray(sd[f"goal_enc.norms.{i}.weight"], dtype=np.float32)
                nb = np.asarray(sd[f"goal_enc.norms.{i}.bias"], dtype=np.float32)
                m = norm.half_dim
                norm.weight = mx.array(0.5 * (nw[:m] + nw[m:]), dtype=mx.float32)
                norm.bias = mx.array(0.5 * (nb[:m] + nb[m:]), dtype=mx.float32)
            ge.out_w.load_dense_weight(sd["goal_enc.out_w.w.weight"])
            ob = np.asarray(sd["goal_enc.out_bias"], dtype=np.float32)
            m = ge.enc_dim // 2
            ge.out_bias = mx.array(0.5 * (ob[:m] + ob[m:]), dtype=mx.float32)

        self.embedder_norm.weight = mx.array(np.asarray(sd["embedder.norm.weight"], dtype=np.float32))
        self.embedder_w.load_dense_weight(sd["embedder.w.w.weight"])
        ew = np.asarray(sd["emb_act_norm.weight"], dtype=np.float32)
        eb = np.asarray(sd["emb_act_norm.bias"], dtype=np.float32)
        m0 = self.emb_act_norm.half_dim
        self.emb_act_norm.weight = mx.array(0.5 * (ew[:m0] + ew[m0:]), dtype=mx.float32)
        self.emb_act_norm.bias = mx.array(0.5 * (eb[:m0] + eb[m0:]), dtype=mx.float32)

        for i, layer in enumerate(self.pyramid):
            layer.w.load_dense_weight(sd[f"pyramid.{i}.w.w.weight"])
            nw = np.asarray(sd[f"pyramid.{i}.norm.weight"], dtype=np.float32)
            nb = np.asarray(sd[f"pyramid.{i}.norm.bias"], dtype=np.float32)
            m = layer.norm.half_dim
            layer.norm.weight = mx.array(0.5 * (nw[:m] + nw[m:]), dtype=mx.float32)
            layer.norm.bias = mx.array(0.5 * (nb[:m] + nb[m:]), dtype=mx.float32)

        pw = np.asarray(sd["post_norm.weight"], dtype=np.float32)
        mp = self.post_norm.half_dim
        self.post_norm.weight = mx.array(0.5 * (pw[:mp] + pw[mp:]), dtype=mx.float32)

        self.predictor.mean_w.load_dense_weight(sd["predictor.mean_w.w.weight"])
        self.predictor.mean_bias = mx.array(np.asarray(sd["predictor.mean_bias"], dtype=np.float32))
        self.predictor.std_w.load_dense_weight(sd["predictor.std_w.w.weight"])
        self.predictor.std_bias = mx.array(np.asarray(sd["predictor.std_bias"], dtype=np.float32))


# ---------------------------------------------------------------------------
# Privileged Mirror-Invariant Double Critic (32-bin HL-Gauss, 2x SimBa)
# ---------------------------------------------------------------------------


class EnsembleSimBaBlock(nn.Module):
    """Z2 block-diagonal ensemble SimBa residual block: ``x + SiLU(LN(W2(SiLU(LN(W1(x))))))``."""

    def __init__(
        self,
        num_ensemble: int = 2,
        hidden_dim: int = 384,
        expansion: int = 4,
        *,
        seed: int | None = None,
    ):
        super().__init__()
        self.num_ensemble = int(num_ensemble)
        self.hidden_dim = int(hidden_dim)
        self.expanded_dim = int(hidden_dim * expansion)

        h_basis = SymEigenBasis(swap_map(self.hidden_dim))
        e_basis = SymEigenBasis(swap_map(self.expanded_dim))

        self.w1 = UnitLinear(
            self.hidden_dim,
            self.expanded_dim,
            in_basis=h_basis,
            out_basis=e_basis,
            num_ensemble=self.num_ensemble,
            seed=None if seed is None else seed + 1,
        )
        self.norm1 = SymUnitLayerNorm(self.expanded_dim, act_silu=True, num_ensemble=self.num_ensemble)
        self.w2 = UnitLinear(
            self.expanded_dim,
            self.hidden_dim,
            in_basis=e_basis,
            out_basis=h_basis,
            num_ensemble=self.num_ensemble,
            seed=None if seed is None else seed + 2,
        )
        self.norm2 = SymUnitLayerNorm(self.hidden_dim, act_silu=True, num_ensemble=self.num_ensemble)

    def __call__(
        self,
        hp: mx.array,
        hm: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        zp, zm = self.w1(hp, hm, compute_dtype=compute_dtype)
        ap, am = self.norm1(zp, zm, compute_dtype=compute_dtype)
        zp2, zm2 = self.w2(ap, am, compute_dtype=compute_dtype)
        return self.norm2(zp2, zm2, res_p=hp, res_m=hm, compute_dtype=compute_dtype)


class FlashSACDoubleCritic(nn.Module):
    """Frozen MimicDuo Z2-invariant Double Critic (2 independent ensembles, 32-bin HL-Gauss).

    Default frozen paper recipe:
      - ``input_dim = 922`` (= 93 prop + 9 anchor_rel + 4 root_err + 239 mberr + 544 future_ref + 33 DR)
      - ``num_qs = 2``, ``hidden_dim = 384``, ``num_blocks = 2`` (SimBa 384 -> 1536 -> 384, LN + SiLU)
      - ``UnitRMSNorm(384)`` -> zero-initialized 32-bin HL-Gauss logits head (even subspace only!).
    """

    def __init__(
        self,
        input_dim: int = 922,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        *,
        num_qs: int = 2,
        num_atoms: int = 32,
        v_min: float = -5.0,
        v_max: float = 5.0,
        zero_init_head: bool = True,
        obs_sym_map: SymMap | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.num_qs = int(num_qs)
        self.num_atoms = int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.zero_init_head = bool(zero_init_head)

        if obs_sym_map is None:
            if self.input_dim == 922:
                obs_sym_map = build_cobs_map(goal_steps=8, use_mberr=True)
            else:
                raise ValueError(
                    f"obs_sym_map must be provided when input_dim={self.input_dim} != 922"
                )
        assert len(obs_sym_map[0]) == self.input_dim
        self._obs_sym_map = obs_sym_map
        self._in_basis = SymEigenBasis(obs_sym_map)
        self._h_basis = SymEigenBasis(swap_map(self.hidden_dim))

        # Embedder: UnitRMSNorm(922) -> UnitLinear(922, 384) (2 independent ensemble streams)
        self.embedder_norm = UnitRMSNorm(self.input_dim, sym_map=obs_sym_map, num_ensemble=self.num_qs)
        self.embedder_w = UnitLinear(
            self.input_dim,
            self.hidden_dim,
            in_basis=self._in_basis,
            out_basis=self._h_basis,
            num_ensemble=self.num_qs,
            seed=None if seed is None else seed + 100,
        )

        # 2x SimBa residual blocks (384 -> 1536 -> 384, LN + SiLU)
        self.encoder: list[EnsembleSimBaBlock] = [
            EnsembleSimBaBlock(
                num_ensemble=self.num_qs,
                hidden_dim=self.hidden_dim,
                expansion=4,
                seed=None if seed is None else seed + 200 + 10 * i,
            )
            for i in range(self.num_blocks)
        ]

        # Post-RMSNorm (even subspace only!) + zero-init 32-bin HL-Gauss logits head
        self.post_norm = SymPostRMSNorm(self.hidden_dim, num_ensemble=self.num_qs)
        self.predictor = EnsembleHLGaussHead(
            num_ensemble=self.num_qs,
            hidden_dim=self.hidden_dim,
            num_atoms=self.num_atoms,
            v_min=self.v_min,
            v_max=self.v_max,
            zero_init=self.zero_init_head,
            in_basis=self._h_basis,
            seed=None if seed is None else seed + 500,
        )

        self._renormalizer = RowRenormalizer(self)
        self.normalize_parameters()

    @property
    def obs_sym_map(self) -> SymMap:
        return self._obs_sym_map

    @property
    def support(self) -> mx.array:
        return self.predictor.support

    def normalize_parameters(self) -> None:
        self._renormalizer(self)

    def _encode_even_post(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        # observations: [B, D] (single-pass fused RMSNorm + to_eigen -> [E, B, d_+/-]) or [E, B, D]
        xp, xm = self.embedder_norm.fused_rmsnorm_to_eigen(
            observations, self._in_basis, compute_dtype=compute_dtype, pad_to_8=True
        )
        assert xm is not None
        hp, hm = self.embedder_w(xp, xm, compute_dtype=compute_dtype)
        for block in self.encoder:
            hp, hm = block(hp, hm, compute_dtype=compute_dtype)
        # Mirror-invariant head uses ONLY the even subspace post-RMSNorm output!
        hp_post = self.post_norm(hp, hm, even_only=True, compute_dtype=compute_dtype)
        assert isinstance(hp_post, mx.array)
        return hp_post

    def forward_logits(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        """Compute HL-Gauss logits ``[E, B, num_atoms]`` (FP32)."""
        hp_post = self._encode_even_post(observations, compute_dtype=compute_dtype)
        return self.predictor.forward_logits(hp_post, compute_dtype=compute_dtype)

    def forward_values(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        """Compute expected values ``[E, B]`` (FP32)."""
        hp_post = self._encode_even_post(observations, compute_dtype=compute_dtype)
        return self.predictor.forward_values(hp_post, compute_dtype=compute_dtype)

    def __call__(
        self,
        observations: mx.array,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        """Return ``(expected_values [E, B], logits [E, B, num_atoms])`` (FP32)."""
        hp_post = self._encode_even_post(observations, compute_dtype=compute_dtype)
        return self.predictor(hp_post, compute_dtype=compute_dtype)

    def export_dense_state_dict(self) -> dict[str, np.ndarray]:
        """Export standard dense PyTorch-compatible ``FlashSACDoubleCritic.state_dict()`` (numpy FP32)."""
        sd: dict[str, np.ndarray] = {}
        sd["embedder.norm.weight"] = self.embedder_norm.export_dense_weight()
        sd["embedder.w.weight"] = self.embedder_w.to_dense_weight()
        for i, block in enumerate(self.encoder):
            sd[f"encoder.{i}.w1.weight"] = block.w1.to_dense_weight()
            nw1, nb1 = block.norm1.export_dense_weight_bias()
            sd[f"encoder.{i}.norm1.weight"] = nw1
            sd[f"encoder.{i}.norm1.bias"] = nb1
            sd[f"encoder.{i}.w2.weight"] = block.w2.to_dense_weight()
            nw2, nb2 = block.norm2.export_dense_weight_bias()
            sd[f"encoder.{i}.norm2.weight"] = nw2
            sd[f"encoder.{i}.norm2.bias"] = nb2
        sd["post_norm.weight"] = self.post_norm.export_dense_weight()
        sd["predictor.logit_w.weight"] = self.predictor.logit_w.to_dense_weight()
        sd["predictor.logit_bias"] = np.array(self.predictor.logit_bias, dtype=np.float32)
        sd["predictor.support"] = np.array(self.predictor.support, dtype=np.float32)
        return sd

    def load_dense_state_dict(self, sd: Mapping[str, np.ndarray]) -> None:
        """Load a dense symmetric PyTorch ``FlashSACDoubleCritic.state_dict()`` into Z2 eigenblocks."""
        self.embedder_norm.weight = mx.array(np.asarray(sd["embedder.norm.weight"], dtype=np.float32))
        self.embedder_w.load_dense_weight(sd["embedder.w.weight"])
        for i, block in enumerate(self.encoder):
            block.w1.load_dense_weight(sd[f"encoder.{i}.w1.weight"])
            nw1 = np.asarray(sd[f"encoder.{i}.norm1.weight"], dtype=np.float32)
            nb1 = np.asarray(sd[f"encoder.{i}.norm1.bias"], dtype=np.float32)
            m1 = block.norm1.half_dim
            block.norm1.weight = mx.array(0.5 * (nw1[..., :m1] + nw1[..., m1:]), dtype=mx.float32)
            block.norm1.bias = mx.array(0.5 * (nb1[..., :m1] + nb1[..., m1:]), dtype=mx.float32)

            block.w2.load_dense_weight(sd[f"encoder.{i}.w2.weight"])
            nw2 = np.asarray(sd[f"encoder.{i}.norm2.weight"], dtype=np.float32)
            nb2 = np.asarray(sd[f"encoder.{i}.norm2.bias"], dtype=np.float32)
            m2 = block.norm2.half_dim
            block.norm2.weight = mx.array(0.5 * (nw2[..., :m2] + nw2[..., m2:]), dtype=mx.float32)
            block.norm2.bias = mx.array(0.5 * (nb2[..., :m2] + nb2[..., m2:]), dtype=mx.float32)

        pw = np.asarray(sd["post_norm.weight"], dtype=np.float32)
        mp = self.post_norm.half_dim
        self.post_norm.weight = mx.array(0.5 * (pw[..., :mp] + pw[..., mp:]), dtype=mx.float32)

        self.predictor.logit_w.load_dense_weight(sd["predictor.logit_w.weight"])
        self.predictor.logit_bias = mx.array(np.asarray(sd["predictor.logit_bias"], dtype=np.float32))
