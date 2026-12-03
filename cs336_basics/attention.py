import pdb
import math
from einops import einsum

import math
import torch
import torch.nn as nn

def softmax(tensor: torch.Tensor, dim):
    maxes = torch.max(tensor, dim=dim).values.unsqueeze(dim)
    exp = torch.exp(tensor - maxes)
    exp_sum = torch.sum(exp, dim=dim).unsqueeze(dim)
    return exp / exp_sum


def scaled_dot_attention(queries, keys, values, mask):
    d_k = keys.shape[-1]
    att_mat = einsum(queries, keys, '... seq1 d_k, ... seq2 d_k -> ... seq1 seq2') / math.sqrt(d_k)
    masked_att = att_mat.masked_fill(~mask, value=-torch.inf)
    probs = softmax(masked_att, -1)
    return einsum(probs, values, '... seq1 seq2, ... seq2 d_v -> ... seq1 d_v')


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, device=None, dtype=None, head_dim=None):
        super().__init__()
        embed_dim = (d_model // num_heads) * num_heads if head_dim is None else head_dim * num_heads
        std = math.sqrt(2/(d_model + embed_dim))
        self.wq = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wk = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wv = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wo = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_model, embed_dim), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))

    def forward(x):
        pass