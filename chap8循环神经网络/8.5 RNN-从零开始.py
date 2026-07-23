import math
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
from torch.utils.data import TensorDataset, DataLoader


###pip  install d2l==0.17.6 --no-deps



batch_size, num_steps = 32, 35
train_iter,vocab = d2l.load_data_time_machine(batch_size=batch_size, num_steps=num_steps)
# train_iter = data.train_dataloader()
# for X, Y in train_iter:
#     print(X.shape, Y.shape)

print(F.one_hot(torch.tensor([0,2]), num_classes=len(vocab)))

X = torch.arange(10).reshape((2,5))
print(F.one_hot(X.T, num_classes=28).shape)# 时间放到了前面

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
    def __init__(self,vocab_size, num_hiddens, device, get_params, init_state, forward_fn):
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens
        self.params = get_params(vocab_size, num_hiddens, device)
        self.init_state, self.forward_fn = init_state,forward_fn

    def __call__(self, X, state): #X是批量大小x时间步数（一句话的长度）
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


def predict_ch8(prefix, num_preds, net, vocab, device):
    """在prefix后生成新字符"""
    state = net.begin_state(batch_size = 1, device=device)
    outputs = [vocab[prefix[0]]]
    get_input = lambda: torch.tensor([outputs[-1]],device=device).reshape((1,1))
    for y in prefix[1:] :  #预热期间
        _, state = net(get_input(),state) #暂时不care预测，仅用于初始化状态
        outputs.append(vocab[y]) #有真实值
    for _ in range(num_preds):  #开始真正的预测
        y, state = net(get_input(), state)
        outputs.append(int(y.argmax(dim=1).reshape(1)))
    return ''.join([vocab.idx_to_token[i] for i in outputs])



print(predict_ch8('time traveller ', 10, net, vocab, d2l.try_gpu()))


def grad_clipping(net, theta):
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    if norm > theta:
        for p in params:
            p.grad[:] *= theta / norm


def train_epoch_ch8(net, train_iter,loss, updater, device, use_random_iter):
    state, timer = None, d2l.Timer()
    metric = d2l.Accumulator(2) #训练损失之和、词元数量
    for X, Y in train_iter:
        if state is None or use_random_iter:
            state = net.begin_state(batch_size=X.shape[0], device=device)
        else:
            # 在顺序分区训练中（use_random_iter=False），我们要保持批次之间的状态连续性：detach()切断计算图，防止梯度回传到上一个批次
            if isinstance(net, nn.Module) and not isinstance(state, tuple):#单层RNN，state是张量
                state.detach_()#不要计算图了
            else:#情况2：多层RNN/LSTM，state是元组
                for s in state:
                    s.detach_()
        y = Y.T.reshape(-1)#转置展平
        X, y = X.to(device), y.to(device)
        y_hat, state = net(X, state)
        l = loss(y_hat, y.long()).mean()
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            grad_clipping(net, 1)
            updater.step()
        else:
            l.backward()
            grad_clipping(net, 1)
            #已经调用了mean
            updater(batch_size=1)
        metric.add(l * y.numel(),y.numel())
    return math.exp(metric[0]/metric[1]),metric[1] / timer.stop()

def train_ch8(net, train_iter, vocab, lr, num_epochs, device,use_random_iter=False):
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch',ylabel='perplexity',legend=['train'],xlim=[10,num_epochs])

    if isinstance(net, nn.Module) :
        updater = torch.optim.SGD(net.parameters(), lr=lr)
    else:
        updater = lambda batch_size : d2l.sgd(net.params, lr=lr,batch_size=batch_size)
    predict = lambda prefix: predict_ch8(prefix, 50, net, vocab, device)

    #训练和预测
    for epoch in range(num_epochs):
        ppl, speed = train_epoch_ch8(net, train_iter, loss, updater, device, use_random_iter)
        if (epoch+1) % 20 == 0:
            print(predict('time traveller'))
            animator.add(epoch+1, [ppl])
    print(f'困惑度 {ppl:1f}, {speed:1f} 词元/秒 {str(device)}')
    print(predict('time traveller'))
    print(predict('traveller'))


num_epochs, lr = 500, 1
# train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu())
# d2l.plt.show()

net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params, init_rnn_state, rnn)
train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu(),
          use_random_iter=True)
d2l.plt.show()