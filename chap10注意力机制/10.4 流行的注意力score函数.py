import math
import torch
from d2l import torch as d2l
from torch import nn

def masked_softmax(X, valid_lens):
    if valid_lens is None:
        return nn.functional.softmax(X,dim=1)
    else:
        shape = X.shape
        if valid_lens.dim() == 1:
            valid_lens = torch.repeat_interleave(valid_lens, shape[1])
        else:
            valid_lens = valid_lens.reshape(-1)
        #最后一个轴上被遮掩的元素用很大的负值替换，使其softmax=0
        X = d2l.sequence_mask(X.reshape(-1, shape[-1]), valid_lens, value=-1e6)
        return nn.functional.softmax(X.reshape(shape), dim=-1)

print(masked_softmax(torch.rand(2,2,4),torch.tensor([2,3])))

class AdditiveAttention(nn.Module):
    def __init__(self, key_size, query_size, hiddens, dropout):
        super(AdditiveAttention, self).__init__()
        self.W_k = nn.Linear(key_size, hiddens,bias=False)
        self.W_q = nn.Linear(query_size, hiddens,bias=False)
        self.w_v = nn.Linear(hiddens, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, valid_lens):
        queries, keys = self.W_q(queries), self.W_k(keys)

        features = queries.unsqueeze(2) + keys.unsqueeze(1)
        #维度扩展后，q的形状（B，查询数，1，hiddens）
        #k的形状(B,1,键值对数，hiddens) 广播求和

        features = torch.tanh(features)

        scores = self.wv(features).squeeze(-1) #不需要输出的维度,变成(B,查询数，键值对数)
        self.attention_weights = masked_softmax(scores, valid_lens)

        #values是（B,键值对数，值的维度）
        return torch.bmm(self.dropout(self.attention_weights), values)


class DotProductAttention(nn.Module):
    def __init__(self,  dropout):
        super(DotProductAttention, self).__init__()
        self.dropout = nn.Dropout(dropout)

    #q形状(B,查询数，d)，k形状（B，键值对数，d），v形状（B，键值对数，值的维度）
    def forward(self, queries, keys, values, valid_lens=None):
        d = queries.shape[-1]
        scores = torch.bmm(queries, keys.transpose(1,2)) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, valid_lens)
        return torch.bmm(self.dropout(self.attention_weights), values)