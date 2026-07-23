import math
import torch
from d2l import torch as d2l
from torch import nn


num_hiddens, num_heads = 100, 5
attention = d2l.MultiHeadAttention(num_hiddens, num_hiddens,num_hiddens,num_hiddens, num_heads, 0.5,)
print(attention.eval())

batch_size, num_queries, valid_lens = 2,4,torch.tensor([3,2])
X = torch.ones((batch_size, num_queries, num_hiddens))

print(attention(X, X, X, valid_lens).shape)

class PositionalEncoding(nn.Module):
    def __init__(self, num_hiddens, dropout, max_len=1000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.P = torch.zeros((1,max_len,num_hiddens))
        X = (torch.arange(max_len, dtype=torch.float32).reshape(-1,1) /
             torch.pow(10000,torch.arange(0,num_hiddens,2,dtype=torch.float32)/num_hiddens))

        self.P[:,:,0::2] = torch.sin(X)
        self.P[:,:,1::2] = torch.cos(X)

    def forward(self, x):
        x = x + self.P[:,:x.shape[1],:].to(X.device)
        return self.dropout(x)
