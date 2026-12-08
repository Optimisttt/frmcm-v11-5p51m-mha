"""V11 SP-MHA-postnorm, replacing attention modules only."""
from v11_paths import configure_runtime
configure_runtime()
import copy
import torch
from torch import nn
import torch.nn.functional as F
from FRMCM import apply_rotary_pos_emb

class SharedProjectionAttention(nn.Module):
    variant="sp_mha_postnorm"
    def __init__(self,original):
        super().__init__()
        self.num_heads=original.num_heads
        self.head_dim=original.head_dim
        dim=original.qkv.in_features
        self.dim=dim
        assert dim==128 and self.num_heads==4 and self.head_dim==32
        bias=original.qkv.bias is not None
        self.q_proj=nn.Linear(dim,self.head_dim,bias=bias)
        self.k_proj=nn.Linear(dim,self.head_dim,bias=bias)
        self.v_proj=nn.Linear(dim,self.head_dim,bias=bias)
        self.Wq_scale=nn.Parameter(torch.ones(self.num_heads))
        self.Wk_scale=nn.Parameter(torch.ones(self.num_heads))
        self.Wv_scale=nn.Parameter(torch.ones(self.num_heads))
        self.q_norm=copy.deepcopy(original.q_norm)
        self.k_norm=copy.deepcopy(original.k_norm)
        self.attn_drop=copy.deepcopy(original.attn_drop)
        self.proj=copy.deepcopy(original.proj)
        self.proj_drop=copy.deepcopy(original.proj_drop)
        # Deterministic head-mean conversion, preserving all non-QKV parameters.
        with torch.no_grad():
            weight=original.qkv.weight.reshape(3,self.num_heads,self.head_dim,dim).mean(1)
            biases=None if not bias else original.qkv.bias.reshape(3,self.num_heads,self.head_dim).mean(1)
            for index,projection in enumerate((self.q_proj,self.k_proj,self.v_proj)):
                projection.weight.copy_(weight[index])
                if bias:projection.bias.copy_(biases[index])

    def _get_attention_mask(self,x,mask):
        if mask is None:return None
        batch,tokens=x.shape[:2]
        attn_mask=x.new_ones((batch,tokens,tokens),dtype=torch.bool).tril()
        known=(~mask).unsqueeze(1).expand(batch,tokens,tokens).bool()
        return torch.logical_or(attn_mask,known).unsqueeze(1)

    def forward(self,x,position_embeddings,mask=None):
        batch,tokens,_=x.shape
        # Q/K RMSNorm is performed BEFORE head scaling.
        q0=self.q_norm(self.q_proj(x))
        k0=self.k_norm(self.k_proj(x))
        v0=self.v_proj(x)
        q=q0.unsqueeze(1).expand(batch,self.num_heads,tokens,self.head_dim)
        k=k0.unsqueeze(1).expand(batch,self.num_heads,tokens,self.head_dim)
        v=v0.unsqueeze(1).expand(batch,self.num_heads,tokens,self.head_dim)
        q=(q*self.Wq_scale.view(1,-1,1,1)).contiguous()
        k=(k*self.Wk_scale.view(1,-1,1,1)).contiguous()
        v=(v*self.Wv_scale.view(1,-1,1,1)).contiguous()
        cos,sin=position_embeddings
        q,k=apply_rotary_pos_emb(q,k,cos,sin)
        output=F.scaled_dot_product_attention(q,k,v,
            attn_mask=self._get_attention_mask(x,mask),
            dropout_p=self.attn_drop.p if self.training else 0.)
        output=output.transpose(1,2).reshape(batch,tokens,self.dim)
        return self.proj_drop(self.proj(output))

def build_front(estimator_class,warm_start=False,return_audit=False):
    front=estimator_class(warm_start=warm_start)
    before={k:v.detach().cpu().clone() for k,v in front.state_dict().items()}
    transformed=[]
    for index,block in enumerate(front.core.backbone.blocks):
        block.attn=SharedProjectionAttention(block.attn)
        prefix=f"core.backbone.blocks.{index}.attn."
        for suffix in ("weight","bias"):
            old=prefix+"qkv."+suffix
            if old in before:
                transformed.append(dict(source=old,targets=[prefix+c+"_proj."+suffix for c in ("q","k","v")],
                    operation="reshape QKV/head/head_dim and mean over four heads"))
    after=front.state_dict()
    copied=[]
    for key,value in before.items():
        if ".attn.qkv." in key:continue
        assert key in after and torch.equal(value,after[key]),key
        copied.append(key)
    new=[key for key in after if key not in before]
    mapped={key for row in transformed for key in row["targets"]}
    scales={key for key in after if key.endswith(("Wq_scale","Wk_scale","Wv_scale"))}
    assert set(new)==mapped|scales
    assert all(torch.equal(after[key],torch.ones(4)) for key in scales)
    assert sum(p.numel() for p in front.parameters())==338136
    assert sum(isinstance(m,nn.Linear) for m in front.modules())==18
    audit=dict(variant=SharedProjectionAttention.variant,warm_start=warm_start,
        copied_keys=copied,transformed=transformed,new_scalar_keys=sorted(scales),
        unexpected_keys=[],parameters=338136,linear_modules=18,linear_matrix_weights=335872,
        all_non_qkv_tensors_unchanged=True,strict_state_coverage=True)
    if return_audit:return front,audit
    return front
