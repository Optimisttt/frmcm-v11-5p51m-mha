"""Original V11 5.51M FRMCM with the existing post-norm SP-MHA design."""
from v11_paths import configure_runtime

configure_runtime()

import copy

import torch
from torch import nn

from v11_frmcm_5p51m import FRMCM5p51MEstimator, MODEL_CONFIG as ORIGINAL_CONFIG
from v11_sp_mha import SharedProjectionAttention as PostNormSharedProjectionAttention


EXPECTED_PARAMETERS = 4_509_712
EXPECTED_MAIN_MACS = 1_244_407_296
MODEL_CONFIG = copy.deepcopy(ORIGINAL_CONFIG)
MODEL_CONFIG.update(
    architecture="FRMCM-5p51m-SP-MHA-postnorm",
    attention="Separate shared Q/K/V projections; one scalar per head and projection",
    expected_parameters=EXPECTED_PARAMETERS,
)


class SharedProjectionAttention(PostNormSharedProjectionAttention):
    """Reuse the post-norm forward with dimensions obtained from the original attention."""

    def __init__(self, original):
        nn.Module.__init__(self)
        fused = original.qkv
        self.dim = fused.in_features
        self.num_heads = original.num_heads
        self.head_dim = original.head_dim
        if self.dim != self.num_heads * self.head_dim or fused.out_features != 3 * self.dim:
            raise ValueError("Unexpected fused QKV dimensions")

        options = {"device": fused.weight.device, "dtype": fused.weight.dtype}
        has_bias = fused.bias is not None
        self.q_proj = nn.Linear(self.dim, self.head_dim, bias=has_bias, **options)
        self.k_proj = nn.Linear(self.dim, self.head_dim, bias=has_bias, **options)
        self.v_proj = nn.Linear(self.dim, self.head_dim, bias=has_bias, **options)
        self.Wq_scale = nn.Parameter(torch.ones(self.num_heads, **options))
        self.Wk_scale = nn.Parameter(torch.ones(self.num_heads, **options))
        self.Wv_scale = nn.Parameter(torch.ones(self.num_heads, **options))
        for name in ("q_norm", "k_norm", "attn_drop", "proj", "proj_drop"):
            setattr(self, name, copy.deepcopy(getattr(original, name)))

        with torch.no_grad():
            weights = fused.weight.reshape(3, self.num_heads, self.head_dim, self.dim).mean(dim=1)
            biases = fused.bias.reshape(3, self.num_heads, self.head_dim).mean(dim=1) if has_bias else None
            for index, projection in enumerate((self.q_proj, self.k_proj, self.v_proj)):
                projection.weight.copy_(weights[index])
                if biases is not None:
                    projection.bias.copy_(biases[index])
        self.train(original.training)


class FRMCM5p51MSPEstimator(FRMCM5p51MEstimator):
    """Keep the V11 complex64 interface, including padding and cropping."""

    def __init__(self, original_state=None):
        super().__init__()
        if original_state is not None:
            self.load_state_dict(original_state, strict=True)
        for block in self.core.backbone.blocks:
            block.attn = SharedProjectionAttention(block.attn)
        self.config = copy.deepcopy(MODEL_CONFIG)
        self.core.config = copy.deepcopy(MODEL_CONFIG)
        if sum(parameter.numel() for parameter in self.parameters()) != EXPECTED_PARAMETERS:
            raise RuntimeError("Unexpected SP-MHA parameter count")


def load_fp32_state_dict(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FRMCM5p51MSPEstimator().float()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
