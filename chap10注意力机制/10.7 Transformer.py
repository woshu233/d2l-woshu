import math
import torch
from d2l import torch as d2l
from torch import nn
import pandas as pd

class PositionWiseFFN(nn.Module):
    def __init__(self, in_dim, hiddens, out_dim):
        super(PositionWiseFFN, self).__init__()
        self.dense1 = nn.Linear(in_dim, hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(hiddens, out_dim)

    def forward(self, x):
        return self.dense2(self.relu(self.dense1(x)))

class AddNorm(nn.Module):
    def __init__(self, norm_shape, dropout):
        super(AddNorm, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(norm_shape)

    def forward(self, x,y):
        return self.ln(x + self.dropout(y))

#编码器的一个层
class EncoderBlock(nn.Module):
    def __init__(self, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input,ffn_num_hiddens,
                 num_heads, dropout,use_bias=False):
        super(EncoderBlock, self).__init__()
        self.attention = d2l.MultiHeadAttention(key_size, query_size, value_size, num_hiddens, num_heads,
                                                dropout,use_bias)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(norm_shape, dropout)

    def forward(self, x,valid_lens):
        Y = self.addnorm1(x, self.attention(x,x,x,valid_lens))
        return self.addnorm2(Y, self.ffn(Y))


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, use_bias=False):
        super(TransformerEncoder, self).__init__()
        self.num_hiddens = num_hiddens
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = d2l.PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module('block'+str(i),
                                 EncoderBlock(key_size, query_size, value_size,
                                              num_hiddens, norm_shape,
                                              ffn_num_input,ffn_num_hiddens,
                                              num_heads, dropout,use_bias))
    def forward(self, X, valid_lens):
        # 注意，由于位置编码范围在-1~+1，而嵌入值很小，所以要乘以根号d，放大一些
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))
        self.attention_weights = [None] * len(self.blks)
        for i, blk in enumerate(self.blks):
            X = blk(X, valid_lens)
            self.attention_weights[i] = blk.attention.attention.attention_weights
            # 第1层：blk:EncoderBlock 实例
            # 第2层：blk.attention:EncoderBlock 中的 self.attention = d2l.MultiHeadAttention(...)
            # 第3层：blk.attention.attention:MultiHeadAttention 中的 self.attention = d2l.DotProductAttention(dropout)
            # 第4层：blk.attention.attention.attention_weights:DotProductAttention 中的 self.attention_weights
        return X

class DecoderBlock(nn.Module):
    # 解码器中第i个块
    def __init__(self, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input,ffn_num_hiddens,
                 num_heads, dropout,i):
        super(DecoderBlock, self).__init__()
        self.i = i
        self.attention1 = d2l.MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.attention2 = d2l.MultiHeadAttention(
            key_size, query_size, value_size, num_hiddens, num_heads, dropout)
        self.addnorm2 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm3 = AddNorm(norm_shape, dropout)

    def forward(self, X, state):
        enc_outputs, enc_valid_lens = state[0], state[1]
        # 训练阶段state[2]是空的，预测阶段输出序列是通过词元一个接一个解码的，
        # 因此state[2][self.i]包含直到当前时间步第i块解码的输出表示
        if state[2][self.i] is None:
            key_values = X
        else:
            key_values = torch.cat((state[2][self.i], X), dim=1)
        state[2][self.i] = key_values
        if self.training:
            batch_size, num_steps, _ = X.shape
            dec_valid_lens = torch.arange(1, num_steps + 1, device=X.device).repeat(batch_size,1)
        else:
            dec_valid_lens = None

        #自注意力，注意训练/预测有不同key_values 注意forward顺序是QKV，而创建层时候是KQV
        X2 = self.attention1(X, key_values, key_values, dec_valid_lens)
        Y = self.addnorm1(X, X2)
        # 编码器-解码器注意力
        Y2 = self.attention2(Y, enc_outputs, enc_outputs, enc_valid_lens)
        Z = self.addnorm2(Y, Y2)
        return self.addnorm3(Z, self.ffn(Z)), state


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout,):
        super(TransformerDecoder, self).__init__()
        self.num_hiddens = num_hiddens
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, num_hiddens)
        self.pos_encoding = d2l.PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module('block'+str(i),
                                 DecoderBlock(key_size, query_size, value_size,
                                              num_hiddens, norm_shape,
                                              ffn_num_input,ffn_num_hiddens,
                                              num_heads, dropout,i))
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, enc_valid_lens):
        return [enc_outputs, enc_valid_lens,[None] * self.num_layers]

    def forward(self, X, state):
        X = self.pos_encoding(self.embedding(X) * math.sqrt(self.num_hiddens))
        self._attention_weights = [ [None] * len(self.blks) for _ in range(2) ]
        for i, blk in enumerate(self.blks):
            X, state = blk(X, state)
            #解码器自注意力权重
            self._attention_weights[0][i] = blk.attention1.attention.attention_weights
            #编码器-解码器子注意力权重
            self._attention_weights[1][i] = blk.attention2.attention.attention_weights
        return self.dense(X), state

    @property
    def attention_weights(self):
        return self._attention_weights

#训练
num_hiddens, num_layers, dropout, batch_size, num_steps = 32, 2, 0.1, 64, 10
lr, num_epochs, device = 0.005, 200, d2l.try_gpu()
ffn_num_input, ffn_num_hiddens, num_heads = 32, 64, 4
key_size, query_size, value_size = 32, 32, 32
norm_shape = [32]

train_iter, src_vocab, tgt_vocab = d2l.load_data_nmt(batch_size, num_steps)
encoder = TransformerEncoder(len(src_vocab), key_size, query_size, value_size,
                             num_hiddens, norm_shape, ffn_num_input,ffn_num_hiddens,num_heads,
                             num_layers, dropout)
decoder = TransformerDecoder(len(tgt_vocab), key_size, query_size, value_size,###
                             num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,num_heads,
                             num_layers, dropout)
net = d2l.EncoderDecoder(encoder, decoder)
d2l.train_seq2seq(net,train_iter, lr,num_epochs, tgt_vocab,device,)
d2l.plt.show()