"""BRIG-GNN relational graph attention classifier and transparent baselines."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

class RelationalAttention(nn.Module):
    def __init__(self,dim,typed=True,dropout=.1):
        super().__init__();self.dim=dim;self.typed=typed
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim)
        self.val=nn.ModuleList(nn.Linear(dim,dim) for _ in range(6 if typed else 1))
        self.rel_bias=nn.Embedding(6,1) if typed else None
        self.out=nn.Linear(dim,dim);self.norm=nn.LayerNorm(dim);self.dropout=nn.Dropout(dropout)
    def forward(self,x,adj,rel,nodes):
        logits=self.q(x)@self.k(x).transpose(1,2)/math.sqrt(self.dim)
        if self.typed: logits=logits+self.rel_bias(rel.long()).squeeze(-1)
        allowed=adj.bool() & nodes.bool()[:,:,None] & nodes.bool()[:,None,:]
        scores=logits.masked_fill(~allowed,-1e4)
        weights=F.softmax(scores,dim=-1)*allowed.float()
        # Renormalize to keep padded-node contributions zero.
        weights=weights/weights.sum(-1,keepdim=True).clamp(min=1e-8)
        if self.typed:
            msg=torch.zeros_like(x)
            for r,linear in enumerate(self.val):
                att_r=weights*(rel==r).float()
                msg=msg+att_r@linear(x)
        else:msg=weights@self.val[0](x)
        y=self.norm(x+self.dropout(self.out(F.gelu(msg))))
        return y*nodes[...,None].float(),weights

class BRIGNet(nn.Module):
    def __init__(self,variant='typed_inv',feat_dim=135,hidden=64,classes=7):
        super().__init__();self.variant=variant;self.feat_dim=feat_dim;self.hidden=hidden
        if variant not in ('cnn_features','gat','typed','typed_aug','typed_inv'):
            raise ValueError('Unknown model '+variant)
        self.proj=nn.Sequential(nn.Linear(feat_dim,hidden),nn.LayerNorm(hidden),nn.ReLU())
        if variant!='cnn_features':
            self.layers=nn.ModuleList([RelationalAttention(hidden,typed=variant.startswith('typed')) for _ in range(2)])
            self.gate=nn.Linear(hidden,1)
        self.head=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(.2),nn.Linear(hidden,classes))
    def forward(self,x,adj,rel,nodes,return_aux=False):
        h=self.proj(x)
        if self.variant=='cnn_features':
            w=nodes.float()/nodes.float().sum(1,keepdim=True).clamp(min=1)
            summary=(h*w.unsqueeze(-1)).sum(1)
            att=None
        else:
            for layer in self.layers:h,att=layer(h,adj,rel,nodes)
            scores=self.gate(h).squeeze(-1).masked_fill(~nodes.bool(),-1e4)
            w=scores.softmax(dim=1)
            summary=(h*w.unsqueeze(-1)).sum(1)
        logits=self.head(summary)
        return (logits,{'pool_weights':w,'attention':att,'node_embeddings':h}) if return_aux else logits


def js_divergence(logits_a,logits_b):
    p=logits_a.softmax(-1).clamp(min=1e-8)
    q=logits_b.softmax(-1).clamp(min=1e-8)
    m=.5*(p+q)
    return .5*((p*(p.log()-m.log())).sum(-1)+(q*(q.log()-m.log())).sum(-1)).mean()
