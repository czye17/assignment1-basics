from einops import einsum

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.gains = nn.Parameter(torch.ones((d_model), device=device, dtype=dtype))
        self.eps = eps


    def forward(self, x):
        rms = torch.sqrt((einsum(x, x, '... d_model , ... d_model -> ...') / self.d_model) + self.eps) # (batch, seq)
        raw = einsum(x, self.gains, '... d_model, d_model -> ... d_model') # (batch, seq, d_model)
        return einsum(raw, 1/rms, '... d_model, ... -> ... d_model')
