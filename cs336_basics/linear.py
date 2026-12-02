from einops import einsum

import math
import torch
import torch.nn as nn

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        std = math.sqrt(2/(in_features+out_features))
        self.weights = nn.Parameter(nn.init.trunc_normal_(torch.zeros((out_features, in_features)), mean=0.0, std=std, a=-3*std, b=3*std))
        self.device = device
        self.dtype = dtype

    def forward(self, x):
        return einsum(x, self.weights, '... d_in, d_out d_in -> ... d_out')
