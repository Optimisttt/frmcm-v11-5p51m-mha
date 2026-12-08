"""V11 FRMCM with independent query heads and one shared key/value head."""
from v11_paths import configure_runtime

configure_runtime()

import copy

import torch
from torch import nn
import torch.nn.functional as F

from v11_frmcm_5p51m import FRMCM5p51MEstimator, MODEL_CONFIG as ORIGINAL_CONFIG
from FRMCM import MaskedCausalAttention, apply_rotary_pos_emb


EXPECTED_PARAMETERS = 4_843_072
EXPECTED_MAIN_MACS = 1_319_056_896
MODEL_CONFIG = copy.deepcopy(ORIGINAL_CONFIG)
MODEL_CONFIG.update(
    architecture="FRMCM-5p51m-MQA",
    attention="Four independent query heads; one shared key head and one shared value head",
    num_kv_heads=1,
    fused_qkv_width=288,
    expected_parameters=EXPECTED_PARAMETERS,
)


class MultiQueryAttention(MaskedCausalAttention):
    def __init__(self, original):
        nn.Module.__init__(self)
        fused = original.qkv
        self.dim = fused.in_features
        self.num_heads = original.num_heads
        self.head_dim = original.head_dim
        if self.dim != self.num_heads * self.head_dim or fused.out_features != 3 * self.dim:
            raise ValueError("Unexpected original QKV dimensions")

        self.split_sizes = (self.dim, self.head_dim, self.head_dim)
        self.qkv = nn.Linear(
            self.dim, sum(self.split_sizes), bias=fused.bias is not None,
            device=fused.weight.device, dtype=fused.weight.dtype,
        )
        for name in ("q_norm", "k_norm", "attn_drop", "proj", "proj_drop"):
            setattr(self, name, copy.deepcopy(getattr(original, name)))

        with torch.no_grad():
            for name in ("weight", "bias"):
                old = getattr(fused, name)
                if old is None:
                    continue
                q, k, v = old.split(self.dim, dim=0)
                k = k.unflatten(0, (self.num_heads, self.head_dim)).mean(0)
                v = v.unflatten(0, (self.num_heads, self.head_dim)).mean(0)
                getattr(self.qkv, name).copy_(torch.cat((q, k, v), dim=0))
        self.train(original.training)

    def forward(self, x, position_embeddings, mask=None):
        batch, tokens, _ = x.shape
        q, k, v = self.qkv(x).split(self.split_sizes, dim=-1)
        q = q.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k).unsqueeze(1)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        # A single logical KV head feeds each of the four query heads.
        k = k.expand(-1, self.num_heads, -1, -1)
        v = v.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self._get_attention_mask(x, mask=mask),
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(batch, tokens, self.dim)))


class FRMCM5p51MMQAEstimator(FRMCM5p51MEstimator):
    def __init__(self, original_state=None):
        super().__init__()
        if original_state is not None:
            self.load_state_dict(original_state, strict=True)
        for block in self.core.backbone.blocks:
            block.attn = MultiQueryAttention(block.attn)
        self.config = copy.deepcopy(MODEL_CONFIG)
        self.core.config = copy.deepcopy(MODEL_CONFIG)
        if sum(parameter.numel() for parameter in self.parameters()) != EXPECTED_PARAMETERS:
            raise RuntimeError("Unexpected MQA parameter count")


def load_fp32_state_dict(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FRMCM5p51MMQAEstimator().float()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
