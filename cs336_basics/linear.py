import pdb
from einops import einsum

import math
import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        std = math.sqrt(2/(in_features+out_features))
        self.weights = nn.Parameter(nn.init.trunc_normal_(torch.zeros((out_features, in_features), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))


    def forward(self, x):
        return einsum(x, self.weights, '... d_in, d_out d_in -> ... d_out')


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weights = nn.Parameter(nn.init.trunc_normal_(torch.zeros((num_embeddings, embedding_dim), device=device, dtype=dtype), mean=0.0, std=1, a=-3, b=3))

    
    def forward(self, token_ids: torch.Tensor):
        return self.weights[token_ids]


def silu(x):
    return einsum(x, torch.sigmoid(x), '..., ... -> ...')


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        std = math.sqrt(2/(d_model + d_ff))
        self.w1 = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_ff, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.w2 = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_model, d_ff), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.w3 = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_ff, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))


    def forward(self, x):
        x1 = einsum(x, self.w1, '... d_model, d_ff d_model -> ... d_ff')
        x3 = einsum(x, self.w3, '... d_model, d_ff d_model -> ... d_ff')

        x_silu = silu(x1)
        gate = einsum(x_silu, x3, '..., ... -> ...')
        out = einsum(gate, self.w2, '... d_ff, d_model d_ff -> ... d_model')
        return out


class SiLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        std = math.sqrt(2/(d_model + d_ff))
        self.w1 = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_ff, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.w2 = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_model, d_ff), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))

    def forward(self, x):
        x1 = einsum(x, self.w1, '... d_model, d_ff d_model -> ... d_ff')
        x_silu = silu(x1)
        out = einsum(x_silu, self.w2, '... d_ff, d_model d_ff -> ... d_model')
        return out
