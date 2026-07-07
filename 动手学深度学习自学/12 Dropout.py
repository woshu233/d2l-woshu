import torch
from torch import nn
from d2l import torch as d2l

def drop_layer(X,dropout):
    assert 0 <= dropout <= 1
    if dropout == 1:
        return torch.zeros_like(X)
    if dropout == 0:
        return X
    mask = (torch.randn(X.shape) > dropout).float()
    return X * mask / (1.0-dropout)