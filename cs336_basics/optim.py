import pdb
import math

import torch

from collections.abc import Callable
from typing import Optional
from einops import einsum, rearrange


def cross_entropy(logits, target):
    # logit  (... seq vocab)
    # target (... seq)
    # log (exp x / sum exp y) = x - log (sum exp y)
    # pdb.set_trace()
    logits = logits - torch.max(logits, dim=-1).values.unsqueeze(-1)
    loss = torch.log(torch.sum(torch.exp(logits), dim=-1)).unsqueeze(-1) - torch.gather(logits, -1, target.unsqueeze(-1)) # reverse order since -ve log
    return torch.mean(loss)


def perplexity(logits, target):
    logits = logits - torch.max(logits, dim=-1).values.unsqueeze(-1)
    loss = torch.log(torch.sum(torch.exp(logits), dim=-1)) - torch.gather(logits, -1, target.unsqueeze(-1)) 
    # loss of shape (... seq)
    return torch.exp(torch.mean(loss, -1))


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):

        defaults = {
            'lr': lr,
            'betas': betas,
            'weight_decay': weight_decay,
            'eps': eps
        }
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            weight_decay = group['weight_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                
                if 'm' in state:
                    m = state['m']
                else:
                    m = torch.zeros(p.data.shape, device=p.device, dtype=p.dtype)

                if 'v' in state:
                    v = state['v']
                else:
                    v = torch.zeros(p.data.shape, device=p.device, dtype=p.dtype)

                t = state.get('t', 1)

                grad = p.grad.data
                lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p.data -= lr * weight_decay * p.data

                # pdb.set_trace()

                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * (grad * grad)
    
                p.data -= lr_t * m / (torch.sqrt(v) + eps)

                state['m'] = m
                state['v'] = v
                state['t'] = t + 1
        

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)
        
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        return loss


def lr_schedule(t, lr_max, lr_min, warmup, t_c):
    if t < warmup:
        return (t / warmup) * lr_max
    elif t > t_c:
        return lr_min
    else:
        return lr_min + (lr_max - lr_min) * (1 + math.cos(((t - warmup)/(t_c - warmup))*math.pi)) / 2


def gradient_clipping(params, bound):
    param_list = list(params)
    ell_2_norm = 0
    for p in param_list:
        if p.grad is None:
            continue
        grad = p.grad.data
        ell_2_norm += torch.sum(einsum(grad, grad, '..., ... -> ...'))

    if math.sqrt(ell_2_norm) > bound:
        scale = bound / (math.sqrt(ell_2_norm) + 1e-6)
        for p in param_list:
            if p.grad is None:
                continue
            p.grad.data *= scale
