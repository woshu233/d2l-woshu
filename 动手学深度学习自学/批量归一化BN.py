import torch
from torch import nn
from d2l import torch as d2l

def batch_norm(X, gamma, beta, moving_mean, moving_variance,eps,momentum):
    if not torch.is_grad_enabled():
        X_hat = (X-moving_mean)/torch.sqrt(moving_variance+eps)
    else:
        assert len(X.shape) in (2,4)
        if len(X.shape) == 2:
            mean = X.mean(dim=0)
            var = ((X-mean)**2).mean(dim=0)
        else:
            mean = X.mean(dim=(0,2,3),keepdim=True)
            var = ((X-mean)**2).mean(dim=(0,2,3),keepdim=True)
        X_hat = (X-mean)/torch.sqrt(var+eps)
        moving_mean = momentum * moving_mean + (1.0-momentum) * mean
        moving_variance = momentum * moving_variance + (1.0-momentum) * var
    Y = gamma*X_hat + beta
    return Y,moving_mean.data,moving_variance.data

class BatchNorm(nn.Module):
    '''BN层'''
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
        if self.moving_mean.device != X.device:
            self.moving_mean = (self.moving_mean.to(X.device))
            self.moving_variance = (self.moving_variance.to(X.device))
        Y,self.moving_mean,self.moving_variance = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_variance,
            eps=1e-5,momentum=0.9)
        return Y
# 用于LeNet
net = nn.Sequential(
    nn.Conv2d(1,6,kernel_size=5), BatchNorm(6,4),
    nn.Sigmoid(),nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6,16,kernel_size=5), BatchNorm(16,4),
    nn.Sigmoid(),nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(),nn.Linear(16*4*4,120),
    BatchNorm(120,2),nn.Sigmoid(),
    nn.Linear(120,84),BatchNorm(84,2),
    nn.Sigmoid(),nn.Linear(84,10)
)

lr,num_epochs,batch_size = 1.0,10,256
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size,)
d2l.train_ch6(net, train_iter, test_iter, num_epochs, lr, 0)

# 简易实现的BN LeNet
net = nn.Sequential(
    nn.Conv2d(1,6,kernel_size=5), nn.BatchNorm2d(6),
    nn.Sigmoid(),nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6,16,kernel_size=5), nn.BatchNorm2d(16),
    nn.Sigmoid(),nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(),nn.Linear(16*4*4,120),
    nn.BatchNorm2d(120),nn.Sigmoid(),
    nn.Linear(120,84),BatchNorm(84,2),
    nn.Sigmoid(),nn.Linear(84,10)
)