"""FP32-ready 5.51M FRMCM: original independent-head MHA and RFF."""
from __future__ import annotations
from v11_paths import configure_runtime
configure_runtime()
import copy
from functools import partial
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / '.v9_vendor'))
import torch
from torch import nn
import torch.nn.functional as F
import FRMCM
from train_frmcm_small_stage1 import FRMCMSmallEstimator, RMSNormCompat

EXPECTED_PARAMETERS = 5_510_080
MODEL_CONFIG = {
    "architecture": "FRMCM-original-MHA-RFF-5p51M",
    "version": 1,
    "embed_dim": 192,
    "depth": 12,
    "num_heads": 4,
    "head_dim": 48,
    "ffn_hidden_dim_actual": 492,
    "ffn_type": "original three-matrix SwiGLU; explicit intermediate width",
    "ffn_width_policy": "492 explicitly; bypass legacy rounding to a multiple of 256",
    "attention": "original MaskedCausalAttention; independent Q/K/V per head",
    "qkv_bias": True,
    "qk_norm": True,
    "rff": True,
    "num_rfs_per_block": 96,
    "patch_size": [16, 8],
    "embed_input_features": 256,
    "tokens_excluding_cls": 224,
    "tokens_including_cls": 225,
    "cls_token": True,
    "is_mask": False,
    "residual_scale": 0.05,
    "core_grid": {"Nf": 64, "Na": 32, "Ns": 14, "channels": 2},
    "external_effective_subcarriers": 60,
    "frequency_adapter": "right-zero-pad 60 to 64, crop reconstruction back to 60",
    "input_shape": ["B", 1, 8, 1, 4, 14, 60],
    "output_shape": ["B", 1, 8, 1, 4, 14, 60],
    "parameter_dtype": "float32",
    "channel_tensor_dtype": "complex64",
    "expected_parameters": EXPECTED_PARAMETERS,
}

class ExplicitWidthSwiGLU(FRMCM.Mlp):
    """Keep FRMCM.Mlp.forward exactly, with an explicit hidden dimension."""
    def __init__(self, in_features, hidden_features, *, exact_hidden_dim=492,
                 multiple_of=256, act_layer=nn.GELU, drop=0.0):
        nn.Module.__init__(self)
        del hidden_features, multiple_of, act_layer, drop
        self.fc1 = nn.Linear(in_features, exact_hidden_dim, bias=False)
        self.fc2 = nn.Linear(exact_hidden_dim, in_features, bias=False)
        self.fc3 = nn.Linear(in_features, exact_hidden_dim, bias=False)

class FRMCM5p51MCore(FRMCMSmallEstimator):
    """Reuse the original FRMCM input conversion, reconstruction and residual."""
    def __init__(self):
        nn.Module.__init__(self)
        self.config = copy.deepcopy(MODEL_CONFIG)
        self.backbone = FRMCM.MaskedCausalTransformer(
            Nf=64, Na=32, Ns=14, channels=2, patch_size=(16, 8),
            embed_dim=192, depth=12, num_heads=4, mlp_ratio=4.0,
            cls_token=True, is_mask=False, norm_layer=RMSNormCompat,
            qkv_bias=True, qk_norm=True,
            mlp_layer=partial(ExplicitWidthSwiGLU, exact_hidden_dim=492),
        )
        self.projection_head = nn.Linear(192, 2 * 16 * 8)
        self.residual_scale = 0.05

class FRMCM5p51MEstimator(nn.Module):
    """V11 60-active-subcarrier interface; no SP-MHA and no pretrained weights."""
    def __init__(self):
        super().__init__()
        self.core = FRMCM5p51MCore()
        self.config = copy.deepcopy(MODEL_CONFIG)

    def forward(self, h_ls):
        if tuple(h_ls.shape[1:]) != (1, 8, 1, 4, 14, 60):
            raise ValueError("Expected [B,1,8,1,4,14,60] complex LS input")
        if h_ls.dtype != torch.complex64:
            raise TypeError("FP32 FRMCM expects complex64 channel tensors")
        return self.core(F.pad(h_ls, (0, 4)))[..., :60]

def load_fp32_state_dict(path: str | Path, device="cpu"):
    """Load the exported tensor-only state dict using strict key/shape checking."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError("Expected a tensor-only state dict")
    if not all(t.dtype == torch.float32 for t in state.values() if t.is_floating_point()):
        raise TypeError("Expected FP32 floating-point weights")
    model = FRMCM5p51MEstimator().float()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()