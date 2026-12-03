import pdb
import math

import torch
import torch.optim as opt

def cross_entropy(logits, target):
    # logit  (... seq vocab)
    # target (... seq)
    # log (exp x / sum exp y) = x - log (sum exp y)
    # pdb.set_trace()
    logits = logits - torch.max(logits, dim=-1).values.unsqueeze(-1)
    loss = torch.log(torch.sum(torch.exp(logits), dim=-1)) - torch.gather(logits, -1, target.unsqueeze(-1)) # reverse order since -ve log
    return torch.mean(loss)

def perplexity(logits, target):
    logits = logits - torch.max(logits, dim=-1).values.unsqueeze(-1)
    loss = torch.log(torch.sum(torch.exp(logits), dim=-1)) - torch.gather(logits, -1, target.unsqueeze(-1)) 
    # loss of shape (... seq)
    return torch.exp(torch.mean(loss, -1))

class SGD(opt.Optimizer):
    pass
