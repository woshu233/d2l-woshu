import torch
from torch import nn
from d2l import torch as d2l

def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum):
    #通过is_grad_enabled方法判断是训练模式还是预测模式
    if not torch.is_grad_enabled():
        #预测
        X_hat = (X-moving_mean)/torch.sqrt(moving_var+eps)
    else:
        assert len(X.shape) in (2,4)#X 必须是 2D（全连接层）或 4D（卷积层）张量
        if len(X.shape) == 2:
            mean = X.mean(dim=0)
            var = ((X-mean) ** 2).mean(dim=0)
        else:
            #2d卷积层，计算通道维度axis=1
            #注意保持形状以广播运算
            mean = X.mean(dim=(0,2,3),keepdim=True)
            var = ((X-mean) ** 2).mean(dim=(0,2,3),keepdim=True)
        X_hat = (X - mean) / torch.sqrt(var + eps)
        #更新移动平均的均值方差
        moving_mean = momentum * moving_mean +(1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta
    return Y, moving_mean.data, moving_var.data

class BatchNorm(nn.Module):
    '''num_features是全连接的输出数量或者卷积层的输出通道数'''
    def __init__(self, num_features, num_dims):
        super().__init__()
        if num_dims == 2:
            shape = (1, num_features)
        else:
            shape = (1,num_features,1,1)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))#这两个参数要迭代
        self.moving_mean = torch.zeros(shape)
        self.moving_variance = torch.ones(shape)

    def forward(self, X):
        #如果X不在内存上，将moving的两个值复制到X所在显存上
        if self.moving_mean.device != X.device:
            self.moving_mean = (self.moving_mean.to(X.device))
            self.moving_variance = (self.moving_variance.to(X.device))
        #保存更新过的moving的两个值
        Y,self.moving_mean,self.moving_variance = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_variance,
            eps=1e-5,momentum=0.9)
        return Y

# BN用于6.6的LeNet
net = nn.Sequential(
    #输入(1,28,28)
    nn.Conv2d(1,6,kernel_size=5,padding=2), BatchNorm(6,4),##
    nn.Sigmoid(),
    nn.AvgPool2d(2,stride=2),
    nn.Conv2d(6,16,kernel_size=5), BatchNorm(16,4),##
    nn.Sigmoid(),
    nn.AvgPool2d(2,stride=2),
    nn.Flatten(),
    nn.Linear(16*5*5,120),BatchNorm(120,2),nn.Sigmoid(), ##
    nn.Linear(120,84),BatchNorm(84,2),nn.Sigmoid(),  ##
    nn.Linear(84,10)
)

lr,num_epochs,batch_size = 1.0,10,256   #学习率很大！1.0！
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)
d2l.train_ch6(net, train_iter, test_iter, num_epochs, lr, d2l.try_gpu())
d2l.plt.show()
