import pdb
import math
from einops import einsum, rearrange

import math
import torch
import torch.nn as nn

from cs336_basics.rope import RoPE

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
        head_dim = (d_model // num_heads) if head_dim is None else head_dim
        embed_dim = head_dim * num_heads
        self.num_heads = num_heads
        std = math.sqrt(2/(d_model + embed_dim))
        self.wq = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wk = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wv = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wo = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_model, embed_dim), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))

    def forward(self, x):
        seq_len = x.shape[-2]
        mask = torch.tril(torch.ones((seq_len, seq_len))).bool().to(device=x.device)
        
        q = einsum(x, self.wq, '... d_model, embed_dim d_model -> ... embed_dim')
        q = rearrange(q, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)

        k = einsum(x, self.wk, '... d_model, embed_dim d_model -> ... embed_dim')
        k = rearrange(k, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)

        v = einsum(x, self.wv, '... d_model, embed_dim d_model -> ... embed_dim')
        v = rearrange(v, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)

        att = rearrange(scaled_dot_attention(q, k, v, mask), '... h seq d_v -> ... seq (h d_v)')
        return einsum(att, self.wo, '... seq embed_dim, d_model embed_dim -> ... seq d_model')


class MultiHeadAttentionRoPE(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None, device=None, dtype=None, head_dim=None):
        super().__init__()
        head_dim = (d_model // num_heads) if head_dim is None else head_dim
        embed_dim = head_dim * num_heads
        self.num_heads = num_heads
        std = math.sqrt(2/(d_model + embed_dim))
        self.wq = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wk = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wv = nn.Parameter(nn.init.trunc_normal_(torch.zeros((embed_dim, d_model), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))
        self.wo = nn.Parameter(nn.init.trunc_normal_(torch.zeros((d_model, embed_dim), device=device, dtype=dtype), mean=0.0, std=std, a=-3*std, b=3*std))

        max_seq_len = 64 if max_seq_len is None else max_seq_len
        theta = 10000 if theta is None else theta
        self.rope = RoPE(theta, head_dim, max_seq_len, device=device)

    def forward(self, x, positions):
        seq_len = x.shape[-2]
        mask = torch.tril(torch.ones((seq_len, seq_len))).bool().to(device=x.device)
        positions = torch.arange(seq_len).to(device=x.device)
        
        q = einsum(x, self.wq, '... d_model, embed_dim d_model -> ... embed_dim')
        q = rearrange(q, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)
        q_rope = self.rope(q, positions)

        k = einsum(x, self.wk, '... d_model, embed_dim d_model -> ... embed_dim')
        k = rearrange(k, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)
        k_rope = self.rope(k, positions)

        v = einsum(x, self.wv, '... d_model, embed_dim d_model -> ... embed_dim')
        v = rearrange(v, '... seq (h d_k) -> ... h seq d_k', h=self.num_heads)

        att = rearrange(scaled_dot_attention(q_rope, k_rope, v, mask), '... h seq d_v -> ... seq (h d_v)')
        return einsum(att, self.wo, '... seq embed_dim, d_model embed_dim -> ... seq d_model')
