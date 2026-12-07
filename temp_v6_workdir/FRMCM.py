# -*- coding: utf-8 -*-
"""
Created on Tue Dec 31 22:30:09 2024

@author: guojianhua
@email: jhguo0525@stu.xjtu.edu.cn

"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import functools
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union
from typing import Callable, Literal, Optional, Tuple, Type, Union, Iterable
import pdb
from torch.nn import GELU, LayerNorm, Linear, Module, Sequential
from typing import Type
from timm.layers import trunc_normal_, lecun_normal_, DropPath
from torch import Tensor
from timm.models.vision_transformer import Attention, LayerScale, PatchDropout, VisionTransformer, PatchDropout, named_apply, init_weights_vit_jax, get_init_weights_vit, init_weights_vit_timm 
import math
try:
    from lightly.models import utils as lightly_utils
    from lightly.utils.scheduler import CosineWarmupScheduler
except ImportError:  # Optional: unused by the V7 inference path (is_mask=False).
    lightly_utils = None
    CosineWarmupScheduler = None

try:
    import pytorch_lightning as pl
except ImportError:  # Optional: only used by legacy training helpers below.
    pl = None
from torch.nn.modules.batchnorm import _NormBase
from torch.nn.modules import CrossMapLRN2d, GroupNorm, LayerNorm, LocalResponseNorm
from torch.nn.parameter import Parameter
import numpy as np
import os
from nnk.nnk import phi_relu_mapping_torch, gaussian_orthogonal_random_matrix
import random

#os.environ['CUDA_VISIBLE_DEVICES']="1"


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, multiple_of=256, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = int(2 * hidden_features / 3)
        hidden_features = multiple_of * ((hidden_features + multiple_of - 1) // multiple_of)

        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.fc2 = nn.Linear(hidden_features, in_features, bias=False)
        self.fc3 = nn.Linear(in_features, hidden_features, bias=False)

    def forward(self, x):
        x = F.silu(self.fc1(x)) * self.fc3(x) # [B, N+1, 4D*2/3]
        # print(x.shape)
        x = self.fc2(x)
        return x
    
try:
    from transformers import Cache
except ImportError:  # Optional type used only by legacy cache-aware code.
    Cache = Any

def _compute_default_rope_parameters(dim: int, end: int, base: int = 10000) -> tuple["torch.Tensor", float]:
    base = 10000.0

    attention_factor = 1.0  # Unused in this type of RoPE
    # Compute the inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64) / dim))
    return inv_freq, attention_factor

class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, end: int, base: float = 10000.0):
        super().__init__()
        # BC: "rope_type" was originally "type"
        
        self.rope_type = "default"

        self.rope_init_fn = _compute_default_rope_parameters

        inv_freq, self.attention_scaling = self.rope_init_fn(dim, end, base)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    # @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # pdb.set_trace()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed



class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class PatchEmbed(nn.Module):
    def __init__(
            self,
            input_size=(128,128),
            in_channels=2, #Ns
            Ns=14,
            patch_size=(16,16),
            embed_dim=768,
            is_mask=False,
            # mask_ratio=0.5,
            idx_mask=None,
            ):
        super().__init__()
        
        self.Nf = input_size[0]
        self.Ants = input_size[1]
        self.patch_size = patch_size
        self.grid_size = ((input_size[0] // patch_size[0], input_size[1] // patch_size[1]))
        self.num_patches = self.grid_size[0] * self.grid_size[1] * Ns
        
        #self.norm_pre = nn.LayerNorm(patch_size[0]*patch_size[1]*in_channels)
        self.proj = nn.Linear(patch_size[0]*patch_size[1]*in_channels, embed_dim)
        #self.norm = nn.LayerNorm(embed_dim)
        
        self.is_mask = is_mask
        # self.mask_ratio = mask_ratio
        #self.idx_mask = idx_mask
        if is_mask:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, patch_size[0]*patch_size[1]*in_channels))
            trunc_normal_(self.mask_token, std=.02)

            #self.mask_token = torch.zeros(1, 1, patch_size[0]*patch_size[1], device=x.device)
    def forward(self, x, MR, idx_mask=None):
        # x.shape = (B, 14, 2, 64, 32)
        x1 = rearrange(x, 'b t c (h s1) (w s2) -> b (t h w) (c s1 s2)', s1=self.patch_size[0], s2=self.patch_size[1]) # torch.Size([1, 448, 64])
        patches = x1.clone()
        #pdb.set_trace() 
        if self.is_mask and MR != 0:
            N, L, D = x1.shape
            if idx_mask==None:
                idx_keep, idx_mask = lightly_utils.random_token_mask(
                    size=(N, L),
                    mask_ratio=MR,
                    device=patches.device,
                )
            x1 = lightly_utils.mask_at_index(
                tokens=x1, index=idx_mask, mask_token=self.mask_token
            )

        #x1 = self.norm_pre(x1)
        x1 = self.proj(x1)
        #x1 = self.norm(x1)
        return patches, x1

def get_position_angle_vec(position, hidden_dim):
    return [position / np.power(10000, 2 * (hid_j // 2) / hidden_dim) for hid_j in range(hidden_dim)]

def get_pos_embed_sincos(seq_len, hidden_dim):
    position_angle_vecs = np.array([get_position_angle_vec(pos_i, hidden_dim) for pos_i in range(seq_len)])
    # 分别计算奇偶索引位置对应的 sin 和 cos 值
    position_angle_vecs[:, 0::2] = np.sin(position_angle_vecs[:, 0::2])  # dim 2t
    position_angle_vecs[:, 1::2] = np.cos(position_angle_vecs[:, 1::2])  # dim 2t+1
    # positional_embeddings.shape = [1, seq_len, hidden_dim]
    positional_embeddings = torch.FloatTensor(position_angle_vecs).unsqueeze(0)
    return positional_embeddings
    
class SinCosPosEmbed(nn.Module):
    def __init__(self, cls_token: bool = False):
        super().__init__()
        self.cls_token = cls_token

    def forward(self, h: int, w: int, t: int, embed_dim: int) -> torch.Tensor:
        assert embed_dim % 2 == 0, embed_dim
       
        #pdb.set_trace()
        grid_h = torch.arange(h).float()
        grid_w = torch.arange(w).float()
        grid_t = torch.arange(t).float()

        grid = torch.meshgrid(grid_w, grid_h, indexing="xy")
        grid = torch.stack(grid, dim=0)
        grid = grid.reshape([2, 1, h, w])

        embed_dim_spatial = embed_dim // 4 * 3
        embed_dim_temporal = embed_dim // 4

        emb_h = self._get_1d_sincos_pos_embed_from_grid(embed_dim_spatial // 2, grid[0])
        emb_w = self._get_1d_sincos_pos_embed_from_grid(embed_dim_spatial // 2, grid[1])

        pos_embed_temporal = self._get_1d_sincos_pos_embed_from_grid(embed_dim_temporal, grid_t)

        pos_embed_spatial = torch.concatenate([emb_h, emb_w], dim=-1)

        pos_embed_temporal = pos_embed_temporal[:, None, :]
        pos_embed_temporal = pos_embed_temporal.repeat(1, h*w, 1)
        pos_embed_spatial = pos_embed_spatial[None, :, :]
        pos_embed_spatial = pos_embed_spatial.repeat(t, 1, 1)
        pos_embed = torch.concatenate([pos_embed_temporal, pos_embed_spatial], axis=-1)
        pos_embed = pos_embed.reshape([-1, embed_dim])
        
        if self.cls_token:
            pos_embed = torch.concatenate(
                [torch.zeros([1, embed_dim]), pos_embed], dim=0
            )
        return pos_embed

    @staticmethod
    def _get_1d_sincos_pos_embed_from_grid(
        embed_dim: int, pos: torch.Tensor
    ) -> torch.Tensor:
        omega = torch.arange(embed_dim // 2).float()
        omega /= embed_dim / 2.0
        omega = 1.0 / 10000**omega  # (D/2,)

        pos = pos.reshape(-1)  # (M,)
        out = torch.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

        emb_sin = torch.sin(out)  # (M, D/2)
        emb_cos = torch.cos(out)  # (M, D/2)

        emb = torch.concatenate([emb_sin, emb_cos], dim=1)  # (M, D)
        return emb
        

# Type ignore because superclass has Any types.
class MaskedCausalAttention(Attention):  # type: ignore[misc]
    """Identical to timm.models.vision_transformer.Attention, but supports causal
    attention with masking.

    The implementation is based on AIM [0].

    - [0]: AIM, 2024, https://arxiv.org/abs/2401.08541
    """

    def forward(self, x: Tensor, 
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                # freqs_cis: torch.Tensor, 
                mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass of the attention layer.

        Args:
            x:
                Input tensor of shape (batch_size, sequence_length, channels).
            mask:
                Mask of shape (batch_size, sequence_length) indicating which tokens
                should be masked. Tokens where the mask is True will only be used for
                causal attention, while unmasked tokens are used for bidirectional
                attention. If the mask is None, all tokens are used for bidirectional
                attention.
        """
        B, N, C = x.shape
        attn_mask = self._get_attention_mask(x, mask=mask)
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        # q = q.transpose(1, 2)  # [B, self.num_heads, N, C // self.num_heads]
        # k = k.transpose(1, 2)  # [B, self.num_heads, N, C // self.num_heads]
        
        # q, k = apply_rotary_emb(q, k, freqs_cis=freqs_cis)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # q = q.transpose(1, 2)  # [B, self.num_heads, N, C // self.num_heads]
        # k = k.transpose(1, 2)  # [B, self.num_heads, N, C // self.num_heads]
        
        # FlashAttention2: Type ignore because only new torch versions support this.
        x = F.scaled_dot_product_attention(  # type: ignore[attr-defined]
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def _get_attention_mask(
        self, x: Tensor, mask: Optional[Tensor]
    ) -> Optional[Tensor]:
        B, N = x.shape[:2]

        # Only apply causal attention if mask is not None. This is a bit hacky, but it
        # allows us to use bidirectional instead of causal attention during evaluation
        # and fine-tuning.
        attn_mask = None
        if mask is not None:
            attn_mask = x.new_ones(size=(B, N, N), dtype=torch.bool).tril(diagonal=0)
            # mask has shape (B, N)
            mask = (~mask).unsqueeze(1).expand(B, N, N).bool()
            attn_mask = torch.logical_or(attn_mask, mask)
            attn_mask = attn_mask.unsqueeze(1)  # (B, 1, N, N)
        return attn_mask
    
class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = RMSNorm,
            mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x
    
class MaskedCausalBlock(Block):  # type: ignore[misc]
    """Identical to timm.models.vision_transformer.Block, but uses PrefixCausalAttention
    instead of Attention.

    The implementation is based on AIM [0].

    - [0]: AIM, 2024, https://arxiv.org/abs/2401.08541
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        proj_drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values: Optional[float] = None,
        drop_path: float = 0.0,
        act_layer: Type[Module] = GELU,
        norm_layer: Type[Module] = RMSNorm,
        mlp_layer: Type[Module] = Mlp,
    ) -> None:
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_drop=proj_drop,
            attn_drop=attn_drop,
            init_values=init_values,
            drop_path=drop_path,
            act_layer=act_layer,
            norm_layer=norm_layer,
            mlp_layer=mlp_layer,
        )
        self.attn = MaskedCausalAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        
        self.dim=dim
        self.orthogonal = True
        self.num_rfs=dim//2
        if self.orthogonal:
            self.projection_matrix = gaussian_orthogonal_random_matrix(
                self.num_rfs, self.dim, scaling=0
            )
        else:
            self.projection_matrix = torch.randn(self.num_rfs, self.dim)
        
        self.random_w = nn.Linear(dim, self.num_rfs, bias=False)
        nn.init.kaiming_uniform_(self.random_w.weight.data, a=math.sqrt(5))
        
        self.rand_ls = LayerScale(self.num_rfs, init_values=init_values) if init_values else nn.Identity()
        self.rand_drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.rand_norm = norm_layer(dim)
        self.modulating_vector = torch.zeros(dim)  # device placement can be handled
        self.modulating_vector = nn.Parameter(self.modulating_vector)
        
        #self.random_c = nn.Linear(dim, dim, bias=False)
        #self.norm_c = norm_layer(dim)

    def rff(self, x):
        #x = self.rand_drop_path(self.rand_ls(self.rand_norm(x) @ self.projection_matrix.t().to(x.device)))
        rx = self.rand_drop_path(self.rand_ls(self.random_w(self.rand_norm(x))))
        x_cos = torch.cos(rx)
        x_sin = torch.sin(rx)
        output_x = (1.0 / math.sqrt(self.num_rfs))*torch.concat([x_sin, x_cos], -1)
        # pdb.set_trace()
        return self.modulating_vector * output_x + x

    def forward(self, x: Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                # freqs_cis: torch.Tensor, 
                mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass of the attention block.

        Args:
            x:
                Input tensor of shape (batch_size, sequence_length, channels).
            mask:
                Mask of shape (batch_size, sequence_length) indicating which tokens
                should be masked. Tokens where the mask is True will only be used for
                causal attention, while unmasked tokens are used for bidirectional
                attention. If the mask is None, all tokens are used for bidirectional
                attention.
        """
        # x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), freqs_cis, mask=mask)))
        x = x + self.drop_path1(self.ls1(self.rff(self.attn(self.norm1(x), position_embeddings, mask=mask))))
        # pdb.set_trace()
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

_NORM_LAYERS = (_NormBase, LayerNorm, CrossMapLRN2d, LocalResponseNorm, GroupNorm, RMSNorm)


def get_weight_decay_parameters(
    modules: Iterable[Module],
    decay_norm: bool = False,
    decay_bias: bool = False,
    norm_layers: Tuple[Type[Module], ...] = _NORM_LAYERS,
) -> Tuple[List[Parameter], List[Parameter]]:
    """Returns all parameters of the modules that should be decayed and not decayed
    Args:
        modules:
            List of modules to get the parameters from.
        decay_norm:
            If True, normalization parameters are decayed.
        decay_bias:
            If True, bias parameters are decayed.
        norm_layers:
            Tuple of normalization classes to decay if decay_norm is True.
    Returns:
        (params, params_no_weight_decay) tuple.
    """
    params = []
    params_no_weight_decay = []
    for module in modules:
        for mod in module.modules():
            if isinstance(mod, norm_layers):
                if not decay_norm:
                    params_no_weight_decay.extend(mod.parameters(recurse=False))
                else:
                    params.extend(mod.parameters(recurse=False))
            else:
                for name, param in mod.named_parameters(recurse=False):
                    if not decay_bias and name.endswith("bias"):
                        params_no_weight_decay.append(param)
                    else:
                        params.append(param)
    return params, params_no_weight_decay

class MaskedCausalTransformer(nn.Module):
    def __init__(
        self,
        Nf: int=128, # 子载波数
        Na: int=128, # 天线数*2
        Ns: int=14, # 符号数
        channels: int=2, #
        patch_size: Union[int, Tuple[int, int]] = 16, # Tuple (16, 16)
        embed_dim: int = 768,
        num_heads: int = 12,
        depth: int = 12, 
        mlp_ratio: float = 4.0,
        cls_token=True,
        is_mask: bool = True,
        # mask_ratio: float = 0.5,
        norm_layer: Callable[[int], nn.Module] = RMSNorm,
        pre_norm: bool = False,
        block_fn: Type[Module] = MaskedCausalBlock,
        qkv_bias: bool = True,
        qk_norm: bool = True,
        init_values: Optional[float] = None,
        patch_drop_rate: float = 0.0,
        proj_drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        mlp_layer: Type[nn.Module] = Mlp,
        weight_init: Literal['skip', 'jax', 'jax_nlhb', 'moco', ''] = '',
        fix_init: bool = False,
        global_pool: Literal['', 'avg', 'token', 'map'] = 'token',
        fc_norm: Optional[bool] = None,
    
    ):
        super().__init__()
        self.Nf = Nf
        self.Na = Na
        self.Ns = Ns
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.channels = channels
        self.patch_embed = PatchEmbed(
                    input_size=(Nf, Na),
                    in_channels=self.channels,
                    Ns=self.Ns,
                    patch_size=self.patch_size,
                    embed_dim=embed_dim,
                    is_mask=is_mask,
                    # mask_ratio=mask_ratio,
                    )
        
        
        self.pos_embed = SinCosPosEmbed(cls_token) # 3D-sin-cos pos_embeding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if cls_token else None
    
        if patch_drop_rate > 0:
            self.patch_drop = PatchDropout(
                patch_drop_rate,
                num_prefix_tokens=self.num_prefix_tokens,
            )
        else:
            self.patch_drop = nn.Identity()
            
        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.Sequential(*[
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                init_values=init_values,
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                mlp_layer=mlp_layer,
            )
            for i in range(depth)])
        
        assert global_pool in ('', 'avg', 'token', 'map')
        use_fc_norm = global_pool == 'avg' if fc_norm is None else fc_norm

        self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()

        if weight_init != 'skip':
            self.init_weights(weight_init)
        if fix_init:
            self.fix_init_weight()

        num_patches = self.patch_embed.num_patches
        embed_len = num_patches + 1 if cls_token else num_patches
        #self.pos_embed = get_pos_embed_sincos(embed_len, embed_dim) # directly sin-cos pos_embeding 
        #self.pos_embed = nn.Parameter(torch.randn(1, embed_len, embed_dim) * .02)
        #self.pos_embed = nn.Parameter(torch.zeros(1, embed_len, embed_dim) * .02)


        self.num_features = self.embed_dim = embed_dim
        # self.freqs_cis = precompute_freqs_cis(
        #     self.num_features // num_heads, embed_len
        # )
        self.rotary_emb = LlamaRotaryEmbedding(self.num_features // num_heads, embed_len)


    def fix_init_weight(self):
        def rescale(param, _layer_id):
            param.div_(math.sqrt(2.0 * _layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def init_weights(self, mode: str = '') -> None:
        assert mode in ('jax', 'jax_nlhb', 'moco', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        # trunc_normal_(self.pos_embed, std=.02)

        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        # pdb.set_trace()
        named_apply(get_init_weights_vit(mode, head_bias), self)

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d) following MAE

        if hasattr(self.patch_embed, "proj"):
            w = self.patch_embed.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    def _init_weights(self, m: nn.Module) -> None:
        # this fn left here for compat with downstream users
        init_weights_vit_timm(m)
    
    def forward(self, x: Tensor, mr, mask: Optional[Tensor] = None, idx_mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass of the model without the classification head.
    
        Args:
            x:
                Input tensor of shape (batch_size, sequence_length, channels).
            mask:
                Mask of shape (batch_size, sequence_length) indicating which tokens
                should be masked. Tokens where the mask is True will only be used for
                causal attention, while unmasked tokens are used for bidirectional
                attention. If the mask is None, all tokens are used for bidirectional
                attention.
        """
        # pdb.set_trace()
        patches, tokens = self.patch_embed(x, mr, idx_mask)
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls_token, tokens], dim=1)
      
        # freqs_cis = self.freqs_cis.to(tokens.device)
        # position_ids = self.position_ids.to(tokens.device)
        
        past_seen_tokens = 0
        cache_position: torch.Tensor = torch.arange(
            past_seen_tokens, past_seen_tokens + tokens.shape[1], device=tokens.device
        )
        
        position_ids = cache_position.unsqueeze(0)
        
        hidden_states = tokens
        position_embeddings = self.rotary_emb(hidden_states, position_ids)


        B, N, D = tokens.shape
        h, w = self.patch_embed.grid_size
         
        pos_embed = self.pos_embed(h, w, self.Ns, self.embed_dim)
        pos_embed = pos_embed.to(tokens.device)
        #pdb.set_trace()
        tokens = tokens + pos_embed[None, :N]
        #tokens = tokens + self.pos_embed.to(tokens.device)

        tokens = self.patch_drop(tokens)
        tokens = self.norm_pre(tokens)

        for block in self.blocks:
            # tokens = block(tokens, freqs_cis, mask=mask)
            tokens = block(tokens, position_embeddings, mask=mask)

        tokens = self.norm(tokens)
        return patches, tokens



class AIM(nn.Module):
    def __init__(self, vit):
        super().__init__()

        self.patch_size = vit.patch_embed.patch_size[0]
        self.num_patches = vit.patch_embed.num_patches
        self.backbone = vit
        self.projection_head = nn.Linear(vit.embed_dim, vit.channels*self.patch_size**2)

    def forward(self, images, mr=12/14):
        patches, features = self.backbone(images, mr)
        predictions = self.projection_head(features)
        return patches, predictions


def NMSE_cuda(x_hat, x):
    mse = torch.mean(torch.norm(x_hat - x)**2)
    return mse/torch.mean(torch.norm(x)**2)

class NMSELoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(NMSELoss, self).__init__()
        self.reduction = reduction

    def forward(self, x_hat, x):
        nmse = NMSE_cuda(x_hat, x)
        if self.reduction == 'mean':
            nmse = torch.mean(nmse)
        else:
            nmse = torch.sum(nmse)
        return nmse

try:
    import lightning as L
except ImportError:  # Keep the legacy AIM_pl definition importable for inference.
    class _LightningCompat:
        LightningModule = nn.Module

    L = _LightningCompat()

try:
    import bitsandbytes as bnb
except ImportError:  # The active optimizer path uses torch.optim, not bitsandbytes.
    bnb = None


class AIM_pl(L.LightningModule):
    def __init__(self):
        super().__init__()

        vit = MaskedCausalTransformer(
                Nf=64,
                Na=32,
                Ns=14,
                patch_size=(16,8),
                embed_dim=2560,
                depth=32,
                num_heads=20,
                mlp_ratio=2.5,
                cls_token=True,
                is_mask=True,
                )
        self.patch_size = vit.patch_embed.patch_size
        self.num_patches = vit.patch_embed.num_patches

        self.backbone = vit
        
        self.projection_head = nn.Linear(vit.embed_dim, vit.channels*self.patch_size[0]*self.patch_size[1])

        self.criterion = nn.MSELoss()
        self.nmse = NMSELoss()
  
    def recovery(self, x, t, c, h, w, patch_size):
        xn = rearrange(x, 'b (t h w) (c s1 s2) -> b t c (h s1) (w s2)', c=c, h=h//patch_size[0], w=w//patch_size[1], s1=patch_size[0], s2=patch_size[1])
        return xn

    def get_ps_mask(self, pilot_idx=[2,11], know_time=2):
        idx_mask_s = torch.tensor(np.array([list(range(int(16*know_time),16*14))]), dtype=torch.int64)
        #idx_mask_s = torch.tensor(np.array([list(range(int(8*know_time),8*14))]), dtype=torch.int64)
        return idx_mask_s

    def forward(self, input_):
        if len(input_) == 2:
            x, mr = input_[0], input_[1]
            idx_mask = None
        elif len(input_) == 3:
            x, mr, idx_mask = input_[0], input_[1], input_[2]

        patches, features = self.backbone(x, mr, idx_mask=idx_mask)
        predictions = self.projection_head(features)
        predictions = self.recovery(predictions[:, 1:, :], 14, 2, 64, 32, (16, 8))
        return predictions

    def training_step(self, batch, batch_idx):
        views = batch[0]
        images = views  # AIM has only a single view
        batch_size = images.shape[0]

        mr = random.randint(1, 13)/14
        know_steps = 14 - int(14*mr)
        idx_keep, idx_mask_rand = lightly_utils.random_token_mask(
                size=(batch_size - batch_size//2, 224),
                mask_ratio=mr,
                device=images.device,
        )
        idx_mask_s = self.get_ps_mask(know_time=know_steps)
        idx_mask_s = idx_mask_s.to(images.device)
        idx_mask_s = idx_mask_s.repeat(batch_size//2,1)
        idx_mask = torch.concat([idx_mask_rand, idx_mask_s], axis=0)
        idx_mask = idx_mask[torch.randperm(batch_size)]
        
        patches, features = self.backbone(images, mr, idx_mask=idx_mask)
        predictions = self.projection_head(features)
        predictions = self.recovery(predictions[:, 1:, :], 14, 2, 64, 32, (16,8))

        loss = self.criterion(predictions, views)
        nmse = self.nmse(predictions, views)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_nmse", 10*torch.log10(nmse), prog_bar=True)

        return loss
    
    def validation_step(self, batch, idx):
        views = batch[0]
        images = views  # AIM has only a single view
        batch_size = images.shape[0]

        mr = random.randint(1, 13)/14
        know_steps = 14 - int(14*mr)
        idx_keep, idx_mask_rand = lightly_utils.random_token_mask(
                size=(batch_size - batch_size//2, 224),
                mask_ratio=mr,
                device=images.device,
        )
        idx_mask_s = self.get_ps_mask(know_time=know_steps)
        idx_mask_s = idx_mask_s.to(images.device)
        idx_mask_s = idx_mask_s.repeat(batch_size//2,1)
        idx_mask = torch.concat([idx_mask_rand, idx_mask_s], axis=0)
        idx_mask = idx_mask[torch.randperm(batch_size)]

        patches, features = self.backbone(images, mr, idx_mask=idx_mask)
        predictions = self.projection_head(features)
        predictions = self.recovery(predictions[:, 1:, :], 14, 2, 64, 32, (16,8))

        val_loss = self.criterion(predictions, views)
        val_nmse = self.nmse(predictions, views)
        self.log("val_loss", val_loss, prog_bar=True, sync_dist=True)
        self.log("val_nmse", 10*torch.log10(val_nmse), prog_bar=True, sync_dist=True)
        return val_loss

    def configure_optimizers(self):
        params, params_no_weight_decay = get_weight_decay_parameters(
            [self.backbone, self.projection_head]
        )
        
        optim = torch.optim.AdamW(self.parameters(), 
        #optim = bnb.optim.AdamW8bit(self.parameters(),
                lr=1e-3, # 2e-4 
                weight_decay=0.05, betas=(0.9, 0.95))
        scheduler = {
            "scheduler": CosineWarmupScheduler(
                optimizer=optim,
                warmup_epochs=25502*1 / (25502*10) * self.trainer.estimated_stepping_batches,
                #warmup_epochs=4250*1 / (4250*10) * self.trainer.estimated_stepping_batches,
                max_epochs=self.trainer.estimated_stepping_batches,
                #warmup_epochs=0,
                #max_epochs=5,
                #start_value=1e-3 * self.trainer.world_size,
                end_value=1e-2,
                #end_value=2e-2,
                #period=10,
            ),

            "interval": "step",
            "name": 'train_lr'
        }
        return [optim], [scheduler]
 





    
# input1 = torch.rand(1, 14, 128, 128)
# model = AIM(vit)
# pred, patches = model(input1)

try:
    from torchsummary import summary
except ImportError:  # Optional command-line model summary helper.
    summary = None

try:
    from thop import profile
except ImportError:  # Optional command-line FLOP profiler.
    profile = None

if __name__ == '__main__':
    vit = MaskedCausalTransformer(
        Nf=64,
        Na=32,
        Ns=14,
        patch_size=(16,8),
        embed_dim=2560,
        depth=32,
        num_heads=20,
        mlp_ratio=2.5,
        cls_token=True,
        is_mask=True,
        # mask_ratio=12/14,
    )

    model = AIM(vit).cuda()

    
    input1 = torch.rand(1, 14, 2, 64, 32).cuda() # 需要先提供一个输入张量
    idx_keep, idx_mask = lightly_utils.random_token_mask(
                    size=(1, 448),
                    mask_ratio=12/14,
                    device=input1.device,
                ) 

    pred, patches = model(input1, 0.85)
    print(pred.shape)
    flops, params = profile(model, inputs=(input1, ))
    params = sum(p.numel() for p in model.parameters())
    print('FLOPs = ' + str(round(flops/1000**3, 2)) + 'G')
    print('Params = ' + str(round(params/1000**2, 2)) + 'M') 
