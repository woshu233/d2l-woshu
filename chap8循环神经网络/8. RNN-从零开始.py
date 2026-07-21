import math
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l

batch_size, num_steps = 32, 35
data = d2l.TimeMachine(batch_size=batch_size, num_steps=num_steps)
train_iter = data.train_dataloader()
vocab = data.vocab
print(F.one_hot(torch.tensor([0,2]), num_classes=len(vocab)))

X = torch.arange(10).reshape((2,5))
print(F.one_hot(X.T, num_classes=28).shape)


def get_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size

    def normal(shape):
        return torch.randn(shape, device=device) *0.01

    #隐藏层参数
    W_xh = normal((num_inputs, num_hiddens))
    W_hh = normal((num_hiddens, num_hiddens))
    b_h = torch.zeros(num_hiddens, device=device)
    #输出层参数
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    #附加梯度
    params = [W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params


def init_rnn_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device),) #打包成元组

def rnn(inputs, state, params):
    # inputs的形状是(B,时间步数，词表大小)
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs=[]
    # X的形状是(B，词表大小)
    for X in inputs:
        H = torch.tanh(X @ W_xh + H @ W_hh + b_h)
        Y = H @ W_hq + b_q
        outputs.append(Y)
    return torch.cat(outputs, 0),(H,) #单元素元组，表示返回的隐藏状态

class RNNModelScratch():
    def __init__(self,vocab_size, num_hiddens, device, get_params, init_state,forward_fn):
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens
        self.params = get_params(vocab_size, num_hiddens, device)
        self.init_state, self.forward_fn = init_state,forward_fn

    def __call__(self, X, state):
        X = F.one_hot(X.T, self.vocab_size).type(torch.float32)
        return self.forward_fn(X, state, self.params)

    def begin_state(self,batch_size, device):
        return self.init_state(batch_size, self.num_hiddens, device)


num_hiddens = 512
net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params,
                      init_rnn_state, rnn)
state = net.begin_state(X.shape[0], d2l.try_gpu())
Y, new_state = net(X.to(d2l.try_gpu()), state)
print(Y.shape, len(new_state),new_state[0].shape)


def predict_ch8(preflix, num_preds, net, vocab, device):
    state = net.begin_state(batch_size = 1, device=device)
    outputs = [vocab[preflix[0]]]
    get_input = lambda: torch.tensor([outputs[-1]],device=device).reshape((1,1))
    for y in preflix[1:] :  #预热期间
        _, state = net(get_input(),state)
        outputs.append(vocab[y])
    for _ in range(num_preds):  #预测
        y, state = net(get_input(), state)
        outputs.append(int(y.argmax(dim=1).reshape(1)))
    return ''.join([vocab.idx_to_token[i] for i in outputs])



print(predict_ch8('time traveller ', 10, net, vocab, d2l.try_gpu()))