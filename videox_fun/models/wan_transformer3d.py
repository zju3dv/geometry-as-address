# Modified from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import glob
import inspect
import json
import math
import os
import types
import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import is_torch_version, logging
from torch import nn

from ..dist import (get_sequence_parallel_rank,
                    get_sequence_parallel_world_size, get_sp_group,
                    usp_attn_forward, xFuserLongContextAttention)
from ..utils import cfg_skip
from .attention_utils import attention
from .cache_utils import TeaCache
from .wan_camera_adapter import SimpleAdapter


def sinusoidal_embedding_1d(dim, position):
    """
    Generate 1D sinusoidal positional embeddings.
    
    Args:
        dim: Embedding dimension (must be even)
        position: Position indices tensor
    
    Returns:
        Sinusoidal embedding tensor with shape (len(position), dim)
    """
    # Validate dimension is even and split into half
    assert dim % 2 == 0
    half = dim // 2
    # Convert position to float64 for numerical precision
    position = position.type(torch.float64)

    # Compute sinusoidal frequencies: position * 10000^(-i/dim/2)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    # Concatenate cosine and sine components
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    """
    Compute RoPE frequency parameters for a given sequence length.
    
    Args:
        max_seq_len: Maximum sequence length
        dim: Dimension of the embedding (must be even)
        theta: Base frequency scaling factor
    
    Returns:
        Complex frequency tensor with shape (max_seq_len, dim/2)
    """
    assert dim % 2 == 0
    # Compute inverse frequency scaling: 1/theta^(2i/dim)
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    # Convert to complex form exp(i * freq), cast from complex128 to complex64.
    freqs = torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64)
    return freqs


# Modified from https://github.com/thu-ml/RIFLEx/blob/main/riflex_utils.py
@amp.autocast(enabled=False)
def get_1d_rotary_pos_embed_riflex(
    pos: Union[np.ndarray, int],
    dim: int,
    theta: float = 10000.0,
    use_real=False,
    k: Optional[int] = None,
    L_test: Optional[int] = None,
    L_test_scale: Optional[int] = None,
):
    """
    RIFLEx: Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        k (`int`, *optional*, defaults to None): the index for the intrinsic frequency in RoPE
        L_test (`int`, *optional*, defaults to None): the number of frames for inference
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    assert dim % 2 == 0

    # Convert position to tensor if needed
    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    # Compute base frequencies: 1/theta^(2i/dim)
    freqs = 1.0 / torch.pow(theta,
        torch.arange(0, dim, 2).to(torch.float64).div(dim))

    # === Riflex modification start ===
    # Reduce the intrinsic frequency to stay within a single period after extrapolation (see Eq. (8)).
    # Empirical observations show that a few videos may exhibit repetition in the tail frames.
    # To be conservative, we multiply by 0.9 to keep the extrapolated length below 90% of a single period.
    if k is not None:
        freqs[k-1] = 0.9 * 2 * torch.pi / L_test
    # === Riflex modification end ===
    if L_test_scale is not None:
        freqs[k-1] = freqs[k-1] / L_test_scale

    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    if use_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1).float()  # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1).float()  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # Lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # Complex64     # [S, D/2]
        return freqs_cis


@amp.autocast(enabled=False)
@torch.compiler.disable()
def rope_apply(x, grid_sizes, freqs, rope_frame_indices=None):
    """
    Apply rotary positional embedding to input tensor.
    
    Args:
        x: Input tensor with shape (batch, seq_len, n_channels, c*2)
        grid_sizes: Grid dimensions (f, h, w) for each sample
        freqs: Precomputed frequency parameters
        rope_frame_indices: Optional [B,F] original frame indices for temporal RoPE
    
    Returns:
        Tensor with RoPE applied
    """
    dtype = x.dtype
    n, c = x.size(2), x.size(3) // 2

    # Split frequencies into temporal, height, and width components
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # Process each sample in the batch
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # Reshape and convert to complex numbers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(seq_len, n, -1, 2))
        
        if rope_frame_indices is None:
            temporal_freqs = freqs[0][:f]
        else:
            frame_indices = rope_frame_indices[i, :f].to(device=freqs[0].device, dtype=torch.long)
            if frame_indices.min() < 0 or frame_indices.max() >= freqs[0].shape[0]:
                raise ValueError(
                    "RoPE frame indices must be within the precomputed temporal frequency range "
                    f"[0, {freqs[0].shape[0] - 1}], got min={int(frame_indices.min())}, max={int(frame_indices.max())}."
                )
            temporal_freqs = freqs[0].index_select(0, frame_indices)

        # Broadcast frequencies to match spatial dimensions
        freqs_i = torch.cat([
                temporal_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
            ],
        dim=-1).reshape(seq_len, 1, -1)

        # Match dtypes, otherwise complex64 x complex128 promotes the product to complex128.
        freqs_i = freqs_i.to(device=x_i.device, dtype=x_i.dtype)

        # Apply rotation: x * exp(i*freq)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = x_i.to(dtype=dtype)
        # Concatenate with padding tokens (if any)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # Append to collection
        output.append(x_i)
    return torch.stack(output).to(dtype)


def rope_apply_qk(q, k, grid_sizes, freqs, rope_frame_indices=None):
    """
    Apply RoPE to both query and key tensors.
    
    Args:
        q: Query tensor
        k: Key tensor
        grid_sizes: Grid dimensions for spatial positioning
        freqs: Precomputed frequency parameters
    
    Returns:
        Tuple of (q, k) with RoPE applied
    """
    q = rope_apply(q, grid_sizes, freqs, rope_frame_indices=rope_frame_indices)
    k = rope_apply(k, grid_sizes, freqs, rope_frame_indices=rope_frame_indices)
    return q, k


class WanRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        """Compute RMS normalization."""
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):
    """Layer Normalization with dtype preservation."""

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x).type_as(x)

    def _norm(self, x):
        """Compute Layer Normalization with dtype handling."""
        if self.weight is not None:
            x = super().forward(x.to(self.weight.dtype))
            return x
        else:
            return super().forward(x)


class WanSelfAttention(nn.Module):
    """Wan self-attention mechanism with RoPE and optional windowed attention."""

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # Layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0, rope_frame_indices=None):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # Query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)
        
        q, k = rope_apply_qk(q, k, grid_sizes, freqs, rope_frame_indices=rope_frame_indices)

        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v=v.to(dtype),
            k_lens=seq_lens,
            window_size=self.window_size
        )

        # Output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):
    """Text-to-video cross-attention layer."""

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        
        # Compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        
        # Compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )

        # Output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):
    """Image-to-video cross-attention layer with separate image context processing."""

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # Compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)

        img_x = attention(
            q.to(dtype), 
            k_img.to(dtype), 
            v_img.to(dtype), 
            k_lens=None
        )
        # Compute text cross-attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )

        # Output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):
    """Generic cross-attention layer."""
    
    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        
        # Compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        
        # Compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )

        # Output
        x = x.flatten(2)
        x = self.o(x)
        return x
 
class WanWarpLatentAdapter(nn.Module):
    """Geometric correspondence attention: inject source-token features into target tokens.

    Every target token with a warp correspondence reads from its source token(s)
    in the same sequence, through a low-rank Q/K/V projection:

    * single-image condition (first chunk): one source per target, gated by
      `sigmoid(q . k)` per head;
    * history condition: up to `N_cond` sources per target; a single valid source
      uses the same gate, several valid sources are mixed by softmax attention.

    The output projection is zero-initialized, so the adapter starts as a no-op.

    Args:
        dim: Hidden size of the DiT.
        num_heads: Number of heads; must divide both `dim` and `low_rank_dim`.
        eps: Epsilon of the norms.
        low_rank_dim: Width of the Q/K/V projections.
        zero_init: Zero-initialize the output projection.
    """

    def __init__(
            self, 
            dim, 
            num_heads, 
            eps=1e-6, 
            low_rank_dim=1280, 
            zero_init=True
        ):
        super().__init__()
        assert dim % num_heads == 0
        assert low_rank_dim % num_heads == 0

        self.dim = dim
        self.low_rank_dim = low_rank_dim
        self.num_heads = num_heads
        self.head_dim = low_rank_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_warp = WanLayerNorm(dim, eps, elementwise_affine=True)
        self.to_q = nn.Linear(dim, low_rank_dim)
        self.to_k = nn.Linear(dim, low_rank_dim)
        self.to_v = nn.Linear(dim, low_rank_dim)
        self.to_out = nn.Linear(low_rank_dim, dim)

        self.norm_q = WanRMSNorm(low_rank_dim, eps=eps)
        self.norm_k = WanRMSNorm(low_rank_dim, eps=eps)

        # Project the whole sequence before gathering source tokens, which avoids
        # projecting each source token once per referencing target token. The forward
        # pass is bit-identical, but the K/V backward reduces in a different order and
        # lands at fp32 epsilon (norm_k normalizes in fp32), so training keeps the
        # original ordering and inference opts in explicitly.
        self.use_optimized_gather = False

        if zero_init:
            self.zero_init_weights()

    def zero_init_weights(self):
        nn.init.zeros_(self.to_out.weight)
        if self.to_out.bias is not None:
            nn.init.zeros_(self.to_out.bias)

    def forward(
        self, 
        x, 
        source_indices, 
        warp_mask, 
        source_mask=None,
        scale=1.0, 
        detach_source=True,
        use_history_cond=False,
        sp_all_gather=None,
        sp_world_size=1,
        sp_world_rank=0):
        """Compute the residual `delta` [B, L, dim] to add to `x`.

        Under Ulysses sequence parallelism every tensor here is this rank's shard
        along the token axis, while `source_indices` still addresses the full
        sequence; see `_sequence_parallel_kv_bank` for how the K/V bank is rebuilt
        from the shards.

        Args:
            x: [B, L, dim] tokens after self-attention; sources and targets share the sequence.
            source_indices: Flattened source token indices, [B, L] for the single-image
                condition or [B, L, N_cond] with `use_history_cond`.
            warp_mask: Same shape as `source_indices`, True for valid correspondences.
            source_mask: Unused by the adapter, kept for interface compatibility.
            scale: Multiplier of the output.
            detach_source: Stop gradients through the source tokens.
            use_history_cond: Use the multi-source history path.
            sp_all_gather: All-gather callable of the sequence-parallel group.
            sp_world_size: Sequence-parallel world size.
            sp_world_rank: Rank within the sequence-parallel group.
        """
        if not use_history_cond:
            return self.forward_single_chunk(
                x, 
                source_indices, 
                warp_mask, 
                source_mask,
                scale, 
                detach_source,
                use_optimized_gather=self.use_optimized_gather,
                sp_all_gather=sp_all_gather,
                sp_world_size=sp_world_size,
                sp_world_rank=sp_world_rank,
            )
        else:
            return self.forward_history_chunk(
                x,
                source_indices,
                warp_mask,
                source_mask,
                scale,
                detach_source,
                use_optimized_gather=self.use_optimized_gather,
                sp_all_gather=sp_all_gather,
                sp_world_size=sp_world_size,
                sp_world_rank=sp_world_rank,
            )

    def _sequence_parallel_kv_bank(self, x, detach_source, sp_all_gather):
        """Build the full-sequence K/V bank out of the per-rank shards of `x`.

        `to_k`/`to_v` are per-token linears and `norm_k` is a per-token RMSNorm, so projecting
        this rank's shard and exchanging the result is the same bank that projecting the
        gathered sequence would produce, at `low_rank_dim / dim` of the traffic and
        `1 / sp_world_size` of the projection work.

        Every rank has to reach this collective, so callers must not take a data-dependent
        early return before it.
        """
        if sp_all_gather is None:
            raise ValueError("Sequence-parallel warp adapter needs an all_gather callable.")
        source_x = x.detach() if detach_source else x
        k_all = sp_all_gather(self.norm_k(self.to_k(source_x)).contiguous(), dim=1)
        v_all = sp_all_gather(self.to_v(source_x).contiguous(), dim=1)
        return k_all, v_all

    def forward_single_chunk(
        self, 
        x, 
        source_indices, 
        warp_mask, 
        source_mask=None,
        scale=1.0, 
        detach_source=True,
        use_optimized_gather=False,
        sp_all_gather=None,
        sp_world_size=1,
        sp_world_rank=0,
    ):
        """Single-source path: every valid target token reads one source token through a gate.

        Args:
            x: [B, L_local, dim], this rank's shard of the target tokens.
            source_indices: [B, L_local], source token indices into the *full* sequence.
            warp_mask: [B, L_local], True for valid correspondences.

        `L_local == L` and the shard is the whole sequence unless sequence parallelism is on.
        The other arguments are as in `forward`.
        """
        sequence_parallel = sp_world_size > 1
        B, L_local, _ = x.shape
        # Source tokens may live on any rank, so indices span the full sequence even though
        # this rank only holds and only has to produce L_local of the target tokens.
        L = L_local * sp_world_size
        H = self.num_heads
        D = self.head_dim
        if source_indices.shape != (B, L_local) or warp_mask.shape != (B, L_local):
            raise ValueError(
                "Warp adapter expects source_indices and warp_mask with shape "
                f"{(B, L_local)}, but got {tuple(source_indices.shape)} and {tuple(warp_mask.shape)}."
            )

        valid = warp_mask.bool()
        delta = torch.zeros_like(x)
        x = self.norm_warp(x)

        k_all = v_all = None
        if sequence_parallel:
            # Collective first: `valid` is rank-local, and a rank that returned early below
            # would strand the others inside all_gather.
            k_all, v_all = self._sequence_parallel_kv_bank(x, detach_source, sp_all_gather)

        if not valid.any():
            return delta + self.to_out.weight.sum().to(delta.dtype) * 0

        batch_indices, _ = valid.nonzero(as_tuple=True)
        valid_source_indices = source_indices[valid]
        if (valid_source_indices < 0).any() or (valid_source_indices >= L).any():
            raise ValueError("Valid warp source indices must be within the current `x` sequence.")

        target_tokens = x[valid]
        q = self.norm_q(self.to_q(target_tokens)).view(-1, H, D)

        if sequence_parallel:
            k = k_all[batch_indices, valid_source_indices].view(-1, H, D)
            v = v_all[batch_indices, valid_source_indices].view(-1, H, D)
        elif use_optimized_gather:
            # to_k / to_v are per-token linears and norm_k a per-token RMSNorm, so both commute
            # with indexing. Projecting the whole sequence first projects each source token once,
            # however often it is referenced, and gathers low_rank_dim instead of dim channels.
            source_x = x.detach() if detach_source else x
            k_all = self.norm_k(self.to_k(source_x))
            v_all = self.to_v(source_x)
            k = k_all[batch_indices, valid_source_indices].view(-1, H, D)
            v = v_all[batch_indices, valid_source_indices].view(-1, H, D)
        else:
            source_tokens = x[batch_indices, valid_source_indices]
            if detach_source:
                source_tokens = source_tokens.detach()

            k = self.norm_k(self.to_k(source_tokens)).view(-1, H, D)
            v = self.to_v(source_tokens).view(-1, H, D)

        # One source token corresponds to one target token. The learned Q/K
        # similarity acts as a per-head gate for injecting the source value.
        score = (q * k).sum(dim=-1) * self.scale
        score = score.float()
        gate = torch.sigmoid(score).to(v.dtype)  # [N_valid, H]

        out = gate[..., None] * v
        delta[valid] = self.to_out(out.reshape(-1, self.low_rank_dim)).to(delta.dtype)

        return scale * delta

    
    def forward_history_chunk(
        self,
        x,
        source_indices,
        warp_mask,
        source_mask=None,
        scale=1.0,
        detach_source=True,
        use_optimized_gather=False,
        sp_all_gather=None,
        sp_world_size=1,
        sp_world_rank=0,
    ):
        """History path: every target token reads from up to `N_cond` source tokens.

        A token with a single valid source uses the gate of `forward_single_chunk`;
        a token with several valid sources mixes them by softmax attention.

        Args:
            x: [B, L_local, dim], this rank's shard of the target tokens.
            source_indices: [B, L_local, N_cond], source token indices into the *full* sequence.
            warp_mask: [B, L_local, N_cond], True for valid correspondences.

        `L_local == L` and the shard is the whole sequence unless sequence parallelism is on.
        The other arguments are as in `forward`.
        """
        sequence_parallel = sp_world_size > 1
        B, L_local, C = x.shape
        # Source tokens may live on any rank, so indices span the full sequence even though
        # this rank only holds and only has to produce L_local of the target tokens.
        L = L_local * sp_world_size
        H = self.num_heads
        D = self.head_dim
        if source_indices.ndim != 3 or warp_mask.ndim != 3:
            raise ValueError(
                "History warp adapter expects source_indices and warp_mask with shape "
                f"[B,L,N_cond], but got {tuple(source_indices.shape)} and {tuple(warp_mask.shape)}."
            )
        if source_indices.shape[:2] != (B, L_local) or warp_mask.shape != source_indices.shape:
            raise ValueError(
                "History warp adapter source_indices/warp_mask shape mismatch: "
                f"x={tuple(x.shape)}, source_indices={tuple(source_indices.shape)}, warp_mask={tuple(warp_mask.shape)}."
            )

        valid = warp_mask.bool()
        gather_indices = source_indices.clamp(0, L - 1)
        invalid_source = valid & ((source_indices < 0) | (source_indices >= L))
        if invalid_source.any():
            raise ValueError("Valid history warp source indices must be within the current `x` sequence.")

        N_cond = source_indices.shape[-1]

        x = self.norm_warp(x)
        target_tokens = x

        k_all = v_all = None
        if sequence_parallel:
            # Collective first: `valid` is rank-local, and a rank that returned early below
            # would strand the others inside all_gather.
            k_all, v_all = self._sequence_parallel_kv_bank(x, detach_source, sp_all_gather)

        if not valid.any():
            return torch.zeros_like(x) + self.to_out.weight.sum().to(x.dtype) * 0

        q = self.norm_q(self.to_q(target_tokens)).view(B, L_local, H, D)

        if sequence_parallel or use_optimized_gather:
            # Project first, then gather: the K/V projections shrink from L * N_cond tokens to L,
            # the gather moves low_rank_dim instead of dim channels, and the huge
            # [B, L, N_cond, dim] intermediate disappears.
            if not sequence_parallel:
                source_x = x.detach() if detach_source else x
                k_all = self.norm_k(self.to_k(source_x))
                v_all = self.to_v(source_x)
            gather_index = gather_indices.reshape(B, L_local * N_cond, 1).expand(-1, -1, self.low_rank_dim)
            k = torch.gather(k_all, dim=1, index=gather_index).view(B, L_local, N_cond, H, D)
            v = torch.gather(v_all, dim=1, index=gather_index).view(B, L_local, N_cond, H, D)
        else:
            # Reference path (training): gather the source tokens first, then project them.
            source_tokens = torch.gather(
                x,
                dim=1,
                index=gather_indices.reshape(B, L_local * N_cond, 1).expand(-1, -1, C),
            ).reshape(B, L_local, N_cond, C)
            if detach_source:
                source_tokens = source_tokens.detach()

            k = self.norm_k(self.to_k(source_tokens)).view(B, L_local, N_cond, H, D)
            v = self.to_v(source_tokens).view(B, L_local, N_cond, H, D)

        scores = torch.einsum("blhd,blnhd->blhn", q, k) * self.scale
        scores = scores.float()
        valid_count = valid.sum(dim=-1)
        single_valid = valid_count == 1
        multi_valid = valid_count > 1

        # A single valid source: per-head sigmoid gate.
        single_source_pos = valid.to(torch.int64).argmax(dim=-1)
        single_gather_index = single_source_pos[:, :, None, None, None].expand(-1, -1, 1, H, D)
        single_k = torch.gather(k, dim=2, index=single_gather_index).squeeze(2)
        single_v = torch.gather(v, dim=2, index=single_gather_index).squeeze(2)
        single_score = (q * single_k).sum(dim=-1) * self.scale
        single_score = single_score.float()
        single_gate = torch.sigmoid(single_score).to(single_v.dtype)
        single_out = single_v * single_gate[..., None]
        
        # Several valid sources: softmax attention over them.
        masked_scores = scores.masked_fill(~valid[:, :, None, :], torch.finfo(scores.dtype).min)
        attn = torch.softmax(masked_scores, dim=-1).to(v.dtype)
        attn = attn.masked_fill(~valid[:, :, None, :], 0)
        multi_out = torch.einsum("blhn,blnhd->blhd", attn, v)

        out = torch.zeros(B, L_local, H, D, device=x.device, dtype=v.dtype)
        out = torch.where(single_valid[:, :, None, None], single_out, out)
        out = torch.where(multi_valid[:, :, None, None], multi_out, out)

        delta = self.to_out(out.reshape(B, L_local, self.low_rank_dim)).to(x.dtype)
        delta = delta * valid.any(dim=-1, keepdim=True).to(delta.dtype)
        return scale * delta



WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
    'cross_attn': WanCrossAttention,
}


class WanAttentionBlock(nn.Module):
    """Wan transformer block with self-attention, cross-attention, and FFN."""

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 enable_warp_adapter=False,
                 warp_adapter_low_rank_dim=1280):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # Layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        
        # Correspondence-guided source-token adapter.
        self.warp_latent_adapter = None
        if enable_warp_adapter:
            self.warp_latent_adapter = WanWarpLatentAdapter(
                dim, low_rank_dim=warp_adapter_low_rank_dim, num_heads=num_heads, eps=eps, zero_init=True)
        
        
        self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True) \
            if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # Modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        dtype=torch.bfloat16,
        t=0,
        warp_source_indices=None,
        warp_attention_mask=None,
        source_mask=None,
        warp_all_gather=None,
        warp_sp_world_size=1,
        warp_sp_world_rank=0,
        using_history_memory=False,
        rope_frame_indices=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C] or [B, L, 6, C] for modulation
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            context(Tensor): Shape [B, L_context, C]
            context_lens(Tensor): Shape [B]
            warp_source_indices(Tensor): Shape [B, L] or [B, L, N_cond], flattened
                source token index of every target token (full sequence)
            warp_attention_mask(Tensor): Same shape, True for valid correspondences
            source_mask(Tensor): Shape [B, L], True for source image tokens
            warp_all_gather(Callable): All-gather of the sequence-parallel group, if any
            warp_sp_world_size(int): Sequence-parallel world size
            warp_sp_world_rank(int): Rank within the sequence-parallel group
            using_history_memory(bool): Use the multi-source history path of the warp adapter
            rope_frame_indices(Tensor): Optional [B, F] frame indices for the temporal RoPE
        """
        if e.dim() > 3:
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
            e = [e.squeeze(2) for e in e]
        else:        
            e = (self.modulation + e).chunk(6, dim=1)

        # Self-attention with modulation
        temp_x = self.norm1(x) * (1 + e[1]) + e[0]
        temp_x = temp_x.to(dtype)

        y = self.self_attn(
            temp_x,
            seq_lens,
            grid_sizes,
            freqs,
            dtype,
            t=t,
            rope_frame_indices=rope_frame_indices,
        )
        x = x + y * e[2] 

        # Correspondence-guided source-token injection after self-attention.
        if (
            self.warp_latent_adapter is not None
            and warp_source_indices is not None
            and warp_attention_mask is not None
        ):
            sharded_warp = (
                warp_sp_world_size > 1
                and warp_all_gather is not None
                and self.warp_latent_adapter.use_optimized_gather
            )
            if sharded_warp:
                # Keep the target axis sharded and let the adapter exchange only the
                # low_rank_dim K/V. All-gathering `x` instead would make every rank redo the
                # whole sequence, so this layer would not scale with the GPU count at all.
                # `torch.chunk` returns views, so the per-block slicing is free.
                warp_delta = self.warp_latent_adapter(
                    x.to(dtype),
                    torch.chunk(warp_source_indices, warp_sp_world_size, dim=1)[warp_sp_world_rank],
                    torch.chunk(warp_attention_mask, warp_sp_world_size, dim=1)[warp_sp_world_rank],
                    source_mask=source_mask,
                    use_history_cond=using_history_memory,
                    sp_all_gather=warp_all_gather,
                    sp_world_size=warp_sp_world_size,
                    sp_world_rank=warp_sp_world_rank,
                )
            else:
                complete_x = warp_all_gather(x, dim=1) if warp_all_gather is not None else x
                warp_delta = self.warp_latent_adapter(
                    complete_x.to(dtype),
                    warp_source_indices,
                    warp_attention_mask,
                    source_mask=source_mask,
                    use_history_cond=using_history_memory,
                )
                if warp_sp_world_size > 1:
                    warp_delta = torch.chunk(warp_delta, warp_sp_world_size, dim=1)[warp_sp_world_rank]
            x = x + warp_delta

        # Cross-attention and FFN with modulation
        def cross_attn_ffn(x, context, context_lens, e):
            # Cross-attention: attend to text context
            x = x + self.cross_attn(self.norm3(x).to(x.dtype), context, context_lens, dtype, t=t)

            # FFN with modulation
            temp_x = self.norm2(x) * (1 + e[4]) + e[3]
            temp_x = temp_x.to(dtype)
            
            y = self.ffn(temp_x)
            x = x + y * e[5]
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class Head(nn.Module):
    """Output head for reconstructing video from transformer features."""

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # Layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # Modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        if e.dim() > 2:
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            e = [e.squeeze(2) for e in e]
        else:
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        
        x = self.head(
            (self.norm(x) * (1 + e[1]) + e[0]).to(x.dtype)
        )
        return x


class MLPProj(torch.nn.Module):
    """MLP projection network for embedding transformation."""

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens



class WanTransformer3DModel(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=6,
        downscale_factor_control_adapter=16,
        add_ref_conv=False,
        in_dim_ref_conv=16,
        cross_attn_type=None,
        enable_warp_latent_adapter=True,
        warp_layer_indices=None,
        warp_adapter_low_rank_dim=None,

        using_history_memory=False,
    ):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to True):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
            in_channels (`int`, *optional*, defaults to 16):
                Alias for in_dim (diffusers compatibility)
            hidden_size (`int`, *optional*, defaults to 2048):
                Alias for dim (diffusers compatibility)
            add_control_adapter (`bool`, *optional*, defaults to False):
                Enable camera control adapter
            in_dim_control_adapter (`int`, *optional*, defaults to 6):
                Input channels for control adapter
            downscale_factor_control_adapter (`int`, *optional*, defaults to 16):
                Downscale factor for control adapter
            add_ref_conv (`bool`, *optional*, defaults to False):
                Enable reference frame convolution
            in_dim_ref_conv (`int`, *optional*, defaults to 16):
                Input channels for reference convolution
            cross_attn_type (`str`, *optional*, defaults to None):
                Cross-attention type, auto-determined from model_type if None
            enable_warp_latent_adapter (`bool`, *optional*, defaults to True):
                Enable WanWarpLatentAdapter blocks for correspondence conditioning.
            warp_layer_indices (`list[int]` or `str`, *optional*, defaults to None):
                Blocks that get a warp latent adapter: None for every other block,
                "all" for every block, or an explicit list of block indices.
            warp_adapter_low_rank_dim (`int`, *optional*, defaults to None):
                Q/K/V width of the warp latent adapter; None for 1280 (or `dim` if
                1280 is not divisible by `num_heads`), 0 for `dim`.
            using_history_memory (`bool`, *optional*, defaults to False):
                Stored in the config only; the history path is selected per call in `forward`.
        """

        super().__init__()

        # assert model_type in ['t2v', 'i2v', 'ti2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # Embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # Blocks
        if cross_attn_type is None:
            cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        
        if warp_adapter_low_rank_dim == 0:  # full width, no low-rank projection
            warp_adapter_low_rank_dim = dim
        elif warp_adapter_low_rank_dim is None:
            warp_adapter_low_rank_dim = 1280 if 1280 % num_heads == 0 else dim
        if warp_adapter_low_rank_dim % num_heads != 0:
            raise ValueError(
                f"warp_adapter_low_rank_dim={warp_adapter_low_rank_dim} must be divisible by num_heads={num_heads}."
            )

        self.warp_layers = set()
        if enable_warp_latent_adapter:
            if warp_layer_indices == "all":
                self.warp_layers = set(range(num_layers))
            elif warp_layer_indices is None:
                self.warp_layers = set(range(0, num_layers, 2))
            else:
                self.warp_layers = {int(layer_idx) for layer_idx in warp_layer_indices}
            invalid_warp_layers = sorted(
                layer_idx for layer_idx in self.warp_layers if layer_idx < 0 or layer_idx >= num_layers
            )
            if invalid_warp_layers:
                raise ValueError(f"Invalid warp layer indices for {num_layers} layers: {invalid_warp_layers}")

        print(f"\033[96m Layers with Warp Latent Adapter: {sorted(self.warp_layers)} \033[0m")
        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps,
                              enable_warp_adapter=layer_idx in self.warp_layers,
                              warp_adapter_low_rank_dim=warp_adapter_low_rank_dim)
            for layer_idx in range(num_layers)
        ])
        for layer_idx, block in enumerate(self.blocks):
            block.self_attn.layer_idx = layer_idx
            block.self_attn.num_layers = self.num_layers

        # Head
        self.head = Head(dim, out_dim, patch_size, eps)

        # Buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.d = d
        self.dim = dim
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6))
            ],
            dim=1
        )

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)
        
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:], downscale_factor=downscale_factor_control_adapter)
        else:
            self.control_adapter = None

        if add_ref_conv:
            self.ref_conv = nn.Conv2d(in_dim_ref_conv, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.ref_conv = None

        self.teacache = None
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None
        self.gradient_checkpointing = False
        self.all_gather = None
        self.sp_world_size = 1
        self.sp_world_rank = 0
        self.init_weights()
        for block in self.blocks:
            if block.warp_latent_adapter is not None:
                block.warp_latent_adapter.zero_init_weights()

    def _set_gradient_checkpointing(self, *args, **kwargs):
        if "value" in kwargs:
            self.gradient_checkpointing = kwargs["value"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["value"]
        elif "enable" in kwargs:
            self.gradient_checkpointing = kwargs["enable"]
            if hasattr(self, "motioner") and hasattr(self.motioner, "gradient_checkpointing"):
                self.motioner.gradient_checkpointing = kwargs["enable"]
        else:
            raise ValueError("Invalid set gradient checkpointing")

    def enable_teacache(
        self,
        coefficients,
        num_steps: int,
        rel_l1_thresh: float,
        num_skip_start_steps: int = 0,
        offload: bool = True,
    ):
        self.teacache = TeaCache(
            coefficients, num_steps, rel_l1_thresh=rel_l1_thresh, num_skip_start_steps=num_skip_start_steps, offload=offload
        )

    def share_teacache(
        self,
        transformer = None,
    ):
        self.teacache = transformer.teacache

    def disable_teacache(self):
        self.teacache = None

    def enable_cfg_skip(self, cfg_skip_ratio, num_steps):
        if cfg_skip_ratio != 0:
            self.cfg_skip_ratio = cfg_skip_ratio
            self.current_steps = 0
            self.num_inference_steps = num_steps
        else:
            self.cfg_skip_ratio = None
            self.current_steps = 0
            self.num_inference_steps = None

    def share_cfg_skip(
        self,
        transformer = None,
    ):
        self.cfg_skip_ratio = transformer.cfg_skip_ratio
        self.current_steps = transformer.current_steps
        self.num_inference_steps = transformer.num_inference_steps

    def disable_cfg_skip(self):
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None

    def enable_riflex(
        self,
        k = 6,
        L_test = 66,
        L_test_scale = 4.886,
    ):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                get_1d_rotary_pos_embed_riflex(1024, self.d - 4 * (self.d // 6), use_real=False, k=k, L_test=L_test, L_test_scale=L_test_scale),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def disable_riflex(self):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                rope_params(1024, self.d - 4 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def enable_multi_gpus_inference(self,):
        self.sp_world_size = get_sequence_parallel_world_size()
        self.sp_world_rank = get_sequence_parallel_rank()
        self.all_gather = get_sp_group().all_gather

        # For normal model.
        for block in self.blocks:
            block.self_attn.forward = types.MethodType(
                usp_attn_forward, block.self_attn)

        # For vace model.
        if hasattr(self, 'vace_blocks'):
            for block in self.vace_blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)

    @staticmethod
    def prepare_warp_source_indices(
        warp_correspondence,
        grid_sizes,
        batch_size,
        seq_len,
        device,
        using_history_memory=False,
    ):
        """Convert `(source_frame, source_x, source_y)` correspondence to flattened token indices.

        Frames that serve as a source never read from other frames: their own
        correspondences are invalidated. Outputs are zero-padded to `seq_len`.

        Args:
            warp_correspondence: [B, 3, F, h, w] (or [B, F, h, w, 3]) correspondence, or
                [B, 3, F, h, w, N_cond] (or [B, F, h, w, N_cond, 3]) with
                `using_history_memory`, at DiT token resolution; -1 marks no source.
            grid_sizes: [B, 3] DiT token grid `(F, h, w)`.
            batch_size: Model batch size; a correspondence of batch 1 is broadcast.
            seq_len: Padded DiT sequence length.
            device: Target device.
            using_history_memory: Expect a trailing `N_cond` axis.

        Returns:
            `(source_indices, valid, source_mask)`: source token indices [B, L] or
            [B, L, N_cond], their validity mask (same shape), and the [B, L] mask
            of tokens in source frames.
        """

        coords = warp_correspondence.to(device=device)
        if using_history_memory:
            if coords.ndim == 5 and coords.shape[1] == 3:
                coords = coords.unsqueeze(-1)
            elif coords.ndim == 5 and coords.shape[-1] == 3:
                coords = coords.permute(0, 4, 1, 2, 3).unsqueeze(-1)
            elif coords.ndim == 6 and coords.shape[1] == 3:
                pass
            elif coords.ndim == 6 and coords.shape[-1] == 3:
                coords = coords.permute(0, 5, 1, 2, 3, 4)
        else:
            if coords.ndim == 5 and coords.shape[1] == 3:
                pass
            elif coords.ndim == 5 and coords.shape[-1] == 3:
                coords = coords.permute(0, 4, 1, 2, 3)

        expected_ndim = 6 if using_history_memory else 5
        if coords.ndim != expected_ndim or coords.shape[1] != 3:
            raise ValueError(
                "warp_correspondence must have shape [B,3,F,H,W] / [B,F,H,W,3] "
                "or history shape [B,3,F,H,W,N_cond] / [B,F,H,W,N_cond,3], "
                f"but got {tuple(coords.shape)}."
            )
        if coords.shape[0] == 1 and batch_size > 1:
            coords = coords.expand(batch_size, *([-1] * (coords.ndim - 1)))
        elif coords.shape[0] != batch_size:
            raise ValueError(
                f"warp_correspondence batch size {coords.shape[0]} does not match model batch size {batch_size}."
            )

        expected_grid = tuple(coords.shape[2:5]) if using_history_memory else tuple(coords.shape[2:])
        for grid_size in grid_sizes.tolist():
            if tuple(grid_size) != expected_grid:
                raise ValueError(
                    "warp_correspondence must already be at DiT token resolution. "
                    f"Got correspondence grid {expected_grid}, but DiT grid is {tuple(grid_size)}."
                )

        frames, height, width = expected_grid
        coords = coords.clone()
        source_mask = torch.zeros(
            (batch_size, frames, height, width),
            device=device,
            dtype=torch.bool,
        )
        for batch_idx in range(batch_size):
            source_frame_indices = torch.unique(coords[batch_idx, 0])
            source_frame_indices = source_frame_indices[
                (source_frame_indices >= 0) & (source_frame_indices < frames)
            ].long()
            source_mask[batch_idx, source_frame_indices] = True
            coords[batch_idx, :, source_frame_indices] = -1  # source tokens do not read from themselves

        source_frame = coords[:, 0].long()
        source_x = coords[:, 1].long()
        source_y = coords[:, 2].long()
        invalid = (coords == -1).all(dim=1)
        valid = (
            ~invalid
            & (source_frame >= 0)
            & (source_frame < frames)
            & (source_x >= 0)
            & (source_x < width)
            & (source_y >= 0)
            & (source_y < height)
        )
        source_indices = source_frame.clamp(0, frames - 1) * (height * width)
        source_indices = source_indices + source_y.clamp(0, height - 1) * width
        source_indices = source_indices + source_x.clamp(0, width - 1)
        if using_history_memory:
            source_indices = source_indices.flatten(1, 3)
            valid = valid.flatten(1, 3)
        else:
            source_indices = source_indices.flatten(1)
            valid = valid.flatten(1)
        source_mask = source_mask.flatten(1)

        pad_length = seq_len - source_indices.shape[1]
        if pad_length < 0:
            raise ValueError(
                f"DiT sequence length {seq_len} is shorter than correspondence length {source_indices.shape[1]}."
            )
        if pad_length:
            pad_shape = (batch_size, pad_length, *source_indices.shape[2:])
            source_indices = torch.cat(
                [source_indices, source_indices.new_zeros(pad_shape)], dim=1
            )
            valid = torch.cat([valid, valid.new_zeros(pad_shape)], dim=1)
            source_mask = torch.cat(
                [source_mask, source_mask.new_zeros(batch_size, pad_length)], dim=1
            )
        return source_indices, valid, source_mask

    @cfg_skip()
    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        y_camera=None,
        full_ref=None,
        subject_ref=None,
        cond_flag=True,

        skip_camera_adaptor=False,
        skip_warp_adaptor=False,

        warp_correspondence=None,
        using_history_memory=False,
        rope_frame_indices=None,
    ):
        r"""
        Forward pass through the diffusion model
        
        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B] or [B, seq_len] for per-token timesteps
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode, shape [B, 257, dim]
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, [20, F, H, W] each
                (4 mask channels + 16 latent channels)
            y_camera (Tensor, *optional*):
                Camera condition for the control adapter, e.g. Plücker rays [B, 6, F, H_pixel, W_pixel]
            full_ref (Tensor, *optional*):
                Full reference frame for fun control mode, shape [B, C, F, H, W]
            subject_ref (Tensor, *optional*):
                Subject reference frames for phantom mode, shape [B, C, F_ref, H, W]
            cond_flag (`bool`, *optional*, defaults to True):
                Flag to indicate whether this is conditional or unconditional forward pass
            skip_camera_adaptor (`bool`, *optional*, defaults to False):
                Ignore `y_camera`
            skip_warp_adaptor (`bool`, *optional*, defaults to False):
                Ignore `warp_correspondence`
            warp_correspondence (Tensor, *optional*):
                Source-token coordinates `(source_frame, source_x, source_y)` on the
                DiT token grid, [B, 3, F, h, w], or [B, 3, F, h, w, N_cond] when
                using history memory; -1 marks no source.
            using_history_memory (`bool`, *optional*, defaults to False):
                Use the multi-source history path of the warp latent adapters
            rope_frame_indices (Tensor, *optional*):
                Original frame indices with shape [B, F] for temporal RoPE.
        
        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        # Wan2.2 I2V doesn't need a clip embeddings (handled separately if provided)
        # Get device and dtype

        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device and torch.device(type="meta") != device: # [1024,64]
            self.freqs = self.freqs.to(device)

        # Concatenate condition video to input (for I2V)
        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
        
        # Patch embedding: convert video to sequence of patches
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]  # [36, F, H/8, W/8] -> [1, dim, F, H/16, W/16]

        # Add control adapter features (for camera control)
        if not skip_camera_adaptor and self.control_adapter is not None and y_camera is not None:
            # The adapter output must land on the same token grid as the patch embedding.
            y_camera = self.control_adapter(y_camera)
            x = [u + v for u, v in zip(x, y_camera)]

        # Get grid_sizes
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        
        # Flatten x
        x = [u.flatten(2).transpose(1, 2) for u in x]

        # Add full reference frame (for fun control)
        if self.ref_conv is not None and full_ref is not None:
            full_ref = self.ref_conv(full_ref).flatten(2).transpose(1, 2)
            grid_sizes = torch.stack([torch.tensor([u[0] + 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
            seq_len += full_ref.size(1)
            x = [torch.concat([_full_ref.unsqueeze(0), u], dim=1) for _full_ref, u in zip(full_ref, x)]
            if t.dim() != 1 and t.size(1) < seq_len:
                pad_size = seq_len - t.size(1)
                last_elements = t[:, -1].unsqueeze(1)
                padding = last_elements.repeat(1, pad_size)
                t = torch.cat([padding, t], dim=1)

        # Add reference for phantom
        if subject_ref is not None:
            subject_ref_frames = subject_ref.size(2)
            subject_ref = self.patch_embedding(subject_ref).flatten(2).transpose(1, 2)
            grid_sizes = torch.stack([torch.tensor([u[0] + subject_ref_frames, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
            seq_len += subject_ref.size(1)
            x = [torch.concat([u, _subject_ref.unsqueeze(0)], dim=1) for _subject_ref, u in zip(subject_ref, x)]
            if t.dim() != 1 and t.size(1) < seq_len:
                pad_size = seq_len - t.size(1)
                last_elements = t[:, -1].unsqueeze(1)
                padding = last_elements.repeat(1, pad_size)
                t = torch.cat([t, padding], dim=1)

        if rope_frame_indices is not None:
            if full_ref is not None or subject_ref is not None:
                raise ValueError("rope_frame_indices does not support full_ref or subject_ref tokens.")
            rope_frame_indices = torch.as_tensor(rope_frame_indices, device=device, dtype=torch.long)
            if rope_frame_indices.ndim == 1:
                rope_frame_indices = rope_frame_indices.unsqueeze(0)
            if rope_frame_indices.ndim != 2:
                raise ValueError(
                    "`rope_frame_indices` must have shape [F] or [B,F], "
                    f"but got {tuple(rope_frame_indices.shape)}."
                )
            if rope_frame_indices.shape[0] == 1 and len(x) > 1:
                rope_frame_indices = rope_frame_indices.expand(len(x), -1)
            elif rope_frame_indices.shape[0] != len(x):
                raise ValueError(
                    f"RoPE frame index batch size {rope_frame_indices.shape[0]} does not match model batch size {len(x)}."
                )
            max_frame_count = int(grid_sizes[:, 0].max().item())
            if rope_frame_indices.shape[1] < max_frame_count:
                raise ValueError(
                    f"RoPE frame indices length {rope_frame_indices.shape[1]} is shorter than grid frame count {max_frame_count}."
                )
            rope_frame_indices = rope_frame_indices[:, :max_frame_count]
        
        # Padding for multi-gpu inference
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        if self.sp_world_size > 1:
            seq_len = int(math.ceil(seq_len / self.sp_world_size)) * self.sp_world_size
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        warp_source_indices = None
        warp_attention_mask = None
        source_mask = None
        if not skip_warp_adaptor and warp_correspondence is not None and self.warp_layers:
            if full_ref is not None or subject_ref is not None:
                raise ValueError("warp_correspondence does not support full_ref or subject_ref tokens.")
            warp_source_indices, warp_attention_mask, source_mask = self.prepare_warp_source_indices(
                warp_correspondence,
                grid_sizes,
                x.shape[0],
                seq_len,
                device,
                using_history_memory=using_history_memory,
            )

        # Time embeddings with sinusoidal encoding
        if t.dim() != 1:
            if t.size(1) < seq_len:
                pad_size = seq_len - t.size(1)
                last_elements = t[:, -1].unsqueeze(1)
                padding = last_elements.repeat(1, pad_size)
                t = torch.cat([t, padding], dim=1)
            bt = t.size(0)
            ft = t.flatten()
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, ft).unflatten(0, (bt, seq_len)).float()).to(dtype)
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
        else:
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float()).to(dtype)
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # Context: text embeddings (padded to fixed length)
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ])) # text_len: 512

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # Shape: [B, 257, dim]
            context = torch.concat([context_clip, context], dim=1) # 

        # Context Parallel: split input across GPUs
        if self.sp_world_size > 1:
            x = torch.chunk(x, self.sp_world_size, dim=1)[self.sp_world_rank]
            if t.dim() != 1:
                e0 = torch.chunk(e0, self.sp_world_size, dim=1)[self.sp_world_rank]
                e = torch.chunk(e, self.sp_world_size, dim=1)[self.sp_world_rank]
        
        # TeaCache: skip computation when change is small
        if self.teacache is not None:
            if cond_flag:
                if t.dim() != 1:
                    modulated_inp = e0[:, -1, :]
                else:
                    modulated_inp = e0
                skip_flag = self.teacache.cnt < self.teacache.num_skip_start_steps
                if skip_flag:
                    self.should_calc = True
                    self.teacache.accumulated_rel_l1_distance = 0
                else:
                    if cond_flag:
                        rel_l1_distance = self.teacache.compute_rel_l1_distance(self.teacache.previous_modulated_input, modulated_inp)
                        self.teacache.accumulated_rel_l1_distance += self.teacache.rescale_func(rel_l1_distance)
                    if self.teacache.accumulated_rel_l1_distance < self.teacache.rel_l1_thresh:
                        self.should_calc = False
                    else:
                        self.should_calc = True
                        self.teacache.accumulated_rel_l1_distance = 0
                self.teacache.previous_modulated_input = modulated_inp
                self.teacache.should_calc = self.should_calc
            else:
                self.should_calc = self.teacache.should_calc
        
        # Prepare checkpointing utilities
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            def create_custom_forward(module, module_kwargs=None):
                def custom_forward(*inputs):
                    return module(*inputs, **(module_kwargs or {}))
                return custom_forward
            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}

        warp_block_kwargs = dict(
            warp_source_indices=warp_source_indices,
            warp_attention_mask=warp_attention_mask,
            source_mask=source_mask,
            warp_all_gather=self.all_gather if self.sp_world_size > 1 else None,
            warp_sp_world_size=self.sp_world_size,
            warp_sp_world_rank=self.sp_world_rank,
            using_history_memory=using_history_memory,
            rope_frame_indices=rope_frame_indices,
        )
        
        # Main transformer loop
        if self.teacache is not None:
            if not self.should_calc:
                # Skip: use cached residual
                previous_residual = self.teacache.previous_residual_cond if cond_flag else self.teacache.previous_residual_uncond
                x = x + previous_residual.to(x.device)[-x.size()[0]:,]
            else:
                ori_x = x.clone().cpu() if self.teacache.offload else x.clone()

                for block in self.blocks:
                    if torch.is_grad_enabled() and self.gradient_checkpointing:
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block, warp_block_kwargs),
                            x,
                            e0,
                            seq_lens,
                            grid_sizes,
                            self.freqs,
                            context,
                            context_lens,
                            dtype,
                            t,
                            **ckpt_kwargs,
                        )
                    else:
                        # Arguments
                        kwargs = dict(
                            e=e0,
                            seq_lens=seq_lens,
                            grid_sizes=grid_sizes,
                            freqs=self.freqs,
                            context=context,
                            context_lens=context_lens,
                            dtype=dtype,
                            t=t,
                            **warp_block_kwargs,
                        )
                        x = block(x, **kwargs)
                    
                if cond_flag:
                    self.teacache.previous_residual_cond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
                else:
                    self.teacache.previous_residual_uncond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
        else:
            for block in self.blocks:
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block, warp_block_kwargs),
                        x,
                        e0,
                        seq_lens,
                        grid_sizes,
                        self.freqs,
                        context,
                        context_lens,
                        dtype,
                        t,
                        **ckpt_kwargs,
                    )
                else:
                    # Arguments
                    kwargs = dict(
                        e=e0,
                        seq_lens=seq_lens,
                        grid_sizes=grid_sizes,
                        freqs=self.freqs,
                        context=context,
                        context_lens=context_lens,
                        dtype=dtype,
                        t=t,
                        **warp_block_kwargs,
                    )
                    x = block(x, **kwargs)

        # Head: project to output space
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            x = torch.utils.checkpoint.checkpoint(create_custom_forward(self.head), x, e, **ckpt_kwargs)
        else:
            x = self.head(x, e)
        # Context Parallel: gather results from all GPUs
        if self.sp_world_size > 1:
            x = self.all_gather(x, dim=1)

        # Remove full reference frame from output
        if self.ref_conv is not None and full_ref is not None:
            full_ref_length = full_ref.size(1)
            x = x[:, full_ref_length:]
            grid_sizes = torch.stack([torch.tensor([u[0] - 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)

        # Remove subject reference frames from output
        if subject_ref is not None:
            subject_ref_length = subject_ref.size(1)
            x = x[:, :-subject_ref_length]
            grid_sizes = torch.stack([torch.tensor([u[0] - subject_ref_frames, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)

        # Unpatchify: reconstruct video from patches
        x = self.unpatchify(x, grid_sizes)
        x = torch.stack(x)

        # Increment teacache counter and reset if completed
        if self.teacache is not None and cond_flag:
            self.teacache.cnt += 1
            if self.teacache.cnt == self.teacache.num_steps:
                self.teacache.reset()
        
        # torch.cuda.empty_cache()
        return x


    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # Basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # Init output layer
        nn.init.zeros_(self.head.head.weight)

    @staticmethod
    def _convert_from_wan_model_config(config: dict) -> dict:
        """
        Convert WanModel config to WanTransformer3DModel config.
        This enables loading WanModel checkpoints with WanTransformer3DModel.
        """
        new_config = config.copy()
        
        # Convert has_image_input -> model_type
        if 'has_image_input' in new_config:
            new_config['model_type'] = 'i2v' if new_config.pop('has_image_input') else 't2v'
        
        # Convert has_ref_conv -> add_ref_conv
        if 'has_ref_conv' in new_config:
            new_config['add_ref_conv'] = new_config.pop('has_ref_conv')
        
        # Set WanTransformer3DModel specific defaults
        new_config.setdefault('cross_attn_type', 'cross_attn')
        new_config.setdefault('qk_norm', True)
        new_config.setdefault('cross_attn_norm', True)
        new_config.setdefault('text_len', 512)
        new_config.setdefault('window_size', (-1, -1))
        
        # Compatibility fields
        if 'in_dim' in new_config:
            new_config['in_channels'] = new_config['in_dim']
        if 'dim' in new_config:
            new_config['hidden_size'] = new_config['dim']
        
        # Remove WanModel-specific keys that WanTransformer3DModel doesn't use
        keys_to_remove = [
            'has_image_pos_emb', 'require_clip_embedding', 'require_vae_embedding',
            'seperated_timestep', 'fuse_vae_embedding_in_latents', '_class_name',
            '_diffusers_version', '_name_or_path'
        ]
        for key in keys_to_remove:
            new_config.pop(key, None)
        
        return new_config

    @classmethod
    def from_pretrained(
        cls, pretrained_model_path, subfolder=None, transformer_additional_kwargs={},
        low_cpu_mem_usage=False, torch_dtype=torch.bfloat16, ignore_keys_prefix=(),
        init_missing_keys=True,
    ):
        if subfolder is not None:
            pretrained_model_path = os.path.join(pretrained_model_path, subfolder)
        print(f"loaded 3D transformer's pretrained weights from {pretrained_model_path} ...")

        config_file = os.path.join(pretrained_model_path, 'config.json')
        if not os.path.isfile(config_file):
            raise RuntimeError(f"{config_file} does not exist")
        with open(config_file, "r") as f:
            config = json.load(f)

        # Auto-convert WanModel config to WanTransformer3DModel config
        if 'has_image_input' in config:
            print("Detected diffsynth config, converting to WanTransformer3DModel config...")
            config = cls._convert_from_wan_model_config(config)

        from diffusers.utils import WEIGHTS_NAME
        model_file = os.path.join(pretrained_model_path, WEIGHTS_NAME)
        model_file_safetensors = model_file.replace(".bin", ".safetensors")

        if "dict_mapping" in transformer_additional_kwargs.keys():
            for key in transformer_additional_kwargs["dict_mapping"]:
                transformer_additional_kwargs[transformer_additional_kwargs["dict_mapping"][key]] = config[key]

        valid_init_keys = set(inspect.signature(cls.__init__).parameters) - {"self"}
        for key, value in transformer_additional_kwargs.items():
            if key in valid_init_keys:
                config[key] = value

        if low_cpu_mem_usage:
            try:
                import re

                from diffusers import __version__ as diffusers_version
                if diffusers_version >= "0.33.0":
                    from diffusers.models.model_loading_utils import \
                        load_model_dict_into_meta
                else:
                    from diffusers.models.modeling_utils import \
                        load_model_dict_into_meta
                from diffusers.utils import is_accelerate_available
                if is_accelerate_available():
                    import accelerate
                
                # Instantiate model with empty weights
                with accelerate.init_empty_weights():
                    model = cls.from_config(config, **transformer_additional_kwargs)

                param_device = "cpu"
                if os.path.exists(model_file):
                    state_dict = torch.load(model_file, map_location="cpu")
                elif os.path.exists(model_file_safetensors):
                    from safetensors.torch import load_file, safe_open
                    state_dict = load_file(model_file_safetensors)
                else:
                    from safetensors.torch import load_file, safe_open
                    model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
                    state_dict = {}
                    print(model_files_safetensors)
                    for _model_file_safetensors in model_files_safetensors:
                        _state_dict = load_file(_model_file_safetensors)
                        for key in _state_dict:
                            state_dict[key] = _state_dict[key]

                if ignore_keys_prefix:
                    state_dict = {
                        key: value
                        for key, value in state_dict.items()
                        if not key.startswith(tuple(ignore_keys_prefix))
                    }

                if model.state_dict()['patch_embedding.weight'].size() != state_dict['patch_embedding.weight'].size():
                    model.state_dict()['patch_embedding.weight'][:, :state_dict['patch_embedding.weight'].size()[1], :, :] = state_dict['patch_embedding.weight'][:, :model.state_dict()['patch_embedding.weight'].size()[1], :, :]
                    model.state_dict()['patch_embedding.weight'][:, state_dict['patch_embedding.weight'].size()[1]:, :, :] = 0
                    state_dict['patch_embedding.weight'] = model.state_dict()['patch_embedding.weight']

                filtered_state_dict = {}
                for key in state_dict:
                    if key in model.state_dict() and model.state_dict()[key].size() == state_dict[key].size():
                        filtered_state_dict[key] = state_dict[key]
                    else:
                        print(f"Skipping key '{key}' due to size mismatch or absence in model.")
                        
                model_keys = set(model.state_dict().keys())
                loaded_keys = set(filtered_state_dict.keys())
                missing_keys = model_keys - loaded_keys

                def initialize_missing_parameters(missing_keys, model_state_dict, torch_dtype=None):
                    initialized_dict = {}
                    
                    with torch.no_grad():
                        for key in missing_keys:
                            param_shape = model_state_dict[key].shape
                            param_dtype = torch_dtype if torch_dtype is not None else model_state_dict[key].dtype
                            if 'weight' in key:
                                if any(norm_type in key for norm_type in ['norm', 'ln_', 'layer_norm', 'group_norm', 'batch_norm']):
                                    initialized_dict[key] = torch.ones(param_shape, dtype=param_dtype)
                                elif 'embedding' in key or 'embed' in key:
                                    initialized_dict[key] = torch.randn(param_shape, dtype=param_dtype) * 0.02
                                elif 'head' in key or 'output' in key or 'proj_out' in key or 'to_out' in key:
                                    initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                                elif len(param_shape) >= 2:
                                    initialized_dict[key] = torch.empty(param_shape, dtype=param_dtype)
                                    nn.init.xavier_uniform_(initialized_dict[key])
                                else:
                                    initialized_dict[key] = torch.randn(param_shape, dtype=param_dtype) * 0.02
                            elif 'bias' in key:
                                initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                            elif 'running_mean' in key:
                                initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                            elif 'running_var' in key:
                                initialized_dict[key] = torch.ones(param_shape, dtype=param_dtype)
                            elif 'num_batches_tracked' in key:
                                initialized_dict[key] = torch.zeros(param_shape, dtype=torch.long)
                            else:
                                initialized_dict[key] = torch.zeros(param_shape, dtype=param_dtype)
                            
                    return initialized_dict

                if missing_keys:
                    if init_missing_keys:
                        print(f"Missing keys will be initialized: {sorted(missing_keys)}")
                        initialized_params = initialize_missing_parameters(
                            missing_keys, 
                            model.state_dict(), 
                            torch_dtype
                        )
                        filtered_state_dict.update(initialized_params)
                    else:
                        print(f"Missing keys will not be initialized: {sorted(missing_keys)}")

                if diffusers_version >= "0.33.0":
                    # Diffusers has refactored `load_model_dict_into_meta` since version 0.33.0 in this commit:
                    # https://github.com/huggingface/diffusers/commit/f5929e03060d56063ff34b25a8308833bec7c785.
                    load_model_dict_into_meta(
                        model,
                        filtered_state_dict,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )
                else:
                    model._convert_deprecated_attention_blocks(filtered_state_dict)
                    unexpected_keys = load_model_dict_into_meta(
                        model,
                        filtered_state_dict,
                        device=param_device,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )

                    if cls._keys_to_ignore_on_load_unexpected is not None:
                        for pat in cls._keys_to_ignore_on_load_unexpected:
                            unexpected_keys = [k for k in unexpected_keys if re.search(pat, k) is None]

                    if len(unexpected_keys) > 0:
                        print(
                            f"Some weights of the model checkpoint were not used when initializing {cls.__name__}: \n {[', '.join(unexpected_keys)]}"
                        )
                
                return model
            except Exception as e:
                print(
                    f"The low_cpu_mem_usage mode is not work because {e}. Use low_cpu_mem_usage=False instead."
                )
        
        model = cls.from_config(config, **transformer_additional_kwargs)
        if os.path.exists(model_file):
            state_dict = torch.load(model_file, map_location="cpu")
        elif os.path.exists(model_file_safetensors):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(model_file_safetensors)
        else:
            from safetensors.torch import load_file, safe_open
            model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
            state_dict = {}
            for _model_file_safetensors in model_files_safetensors:
                _state_dict = load_file(_model_file_safetensors)
                for key in _state_dict:
                    state_dict[key] = _state_dict[key]

        if ignore_keys_prefix:
            state_dict = {
                key: value
                for key, value in state_dict.items()
                if not key.startswith(tuple(ignore_keys_prefix))
            }
        
        if model.state_dict()['patch_embedding.weight'].size() != state_dict['patch_embedding.weight'].size():
            model.state_dict()['patch_embedding.weight'][:, :state_dict['patch_embedding.weight'].size()[1], :, :] = state_dict['patch_embedding.weight'][:, :model.state_dict()['patch_embedding.weight'].size()[1], :, :]
            model.state_dict()['patch_embedding.weight'][:, state_dict['patch_embedding.weight'].size()[1]:, :, :] = 0
            state_dict['patch_embedding.weight'] = model.state_dict()['patch_embedding.weight']
        
        tmp_state_dict = {} 
        for key in state_dict:
            if key in model.state_dict().keys() and model.state_dict()[key].size() == state_dict[key].size():
                tmp_state_dict[key] = state_dict[key]
            else:
                print(key, "Size don't match, skip")
                
        state_dict = tmp_state_dict

        m, u = model.load_state_dict(state_dict, strict=False)
        print(f"### missing keys: {len(m)}; \n### unexpected keys: {len(u)};")
        print(m)
        
        params = [p.numel() if "." in n else 0 for n, p in model.named_parameters()]
        print(f"### All Parameters: {sum(params) / 1e6} M")

        params = [p.numel() if "attn1." in n else 0 for n, p in model.named_parameters()]
        print(f"### attn1 Parameters: {sum(params) / 1e6} M")
        
        model = model.to(torch_dtype)
        return model


class Wan2_2Transformer3DModel(WanTransformer3DModel):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True
    
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=6,
        downscale_factor_control_adapter=16,
        add_ref_conv=False,
        in_dim_ref_conv=16,
    ):
        r"""
        Initialize the diffusion model backbone.
        
        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to True):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
            in_channels (`int`, *optional*, defaults to 16):
                Alias for in_dim (diffusers compatibility)
            hidden_size (`int`, *optional*, defaults to 2048):
                Alias for dim (diffusers compatibility)
            add_control_adapter (`bool`, *optional*, defaults to False):
                Enable camera control adapter
            in_dim_control_adapter (`int`, *optional*, defaults to 6):
                Input channels for control adapter
            downscale_factor_control_adapter (`int`, *optional*, defaults to 16):
                Downscale factor for control adapter
            add_ref_conv (`bool`, *optional*, defaults to False):
                Enable reference frame convolution
            in_dim_ref_conv (`int`, *optional*, defaults to 16):
                Input channels for reference convolution
        """
        super().__init__(
            model_type=model_type,
            patch_size=patch_size,
            text_len=text_len,
            in_dim=in_dim,
            dim=dim,
            ffn_dim=ffn_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            in_channels=in_channels,
            hidden_size=hidden_size,
            add_control_adapter=add_control_adapter,
            in_dim_control_adapter=in_dim_control_adapter,
            downscale_factor_control_adapter=downscale_factor_control_adapter,
            add_ref_conv=add_ref_conv,
            in_dim_ref_conv=in_dim_ref_conv,
            cross_attn_type="cross_attn"
        )
        
        if hasattr(self, "img_emb"):
            del self.img_emb