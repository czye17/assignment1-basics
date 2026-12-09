import pdb
import torch
import torch.nn as nn

from einops import einsum, rearrange

class RoPE(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        self.d_k = d_k
        idxs = torch.arange(max_seq_len, device=device)
        rots = theta ** (torch.arange(0, d_k, 2, device=device) / d_k)
        inv_rots = 1 / rots
        thetas = einsum(idxs, inv_rots, 'i, k -> i k')
        
        rotations = rearrange([thetas.cos(), - thetas.sin(), thetas.sin(), thetas.cos()], '(r c) i k -> i k r c', r=2)
        self.register_buffer('rotations', rotations, persistent=False)


    def forward(self, x, token_positions):
        rotations = self.rotations[token_positions]
        x_arr = rearrange(x, '... seq (d1 d2) -> ... seq d1 d2', d2=2)
        out =  einsum(rotations, x_arr, '... dim l r, ... dim r -> ... dim l')
        out2 = rearrange(out, '... d1 d2 -> ... (d1 d2)')
        return out2
