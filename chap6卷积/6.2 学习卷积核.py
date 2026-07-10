import torch
from torch import nn
from d2l import torch as d2l


def corr2d(X, K):
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i: i + h, j:j+w] * K).sum()
    return Y


# 对角线边缘的图像X
X = torch.tensor([[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0, 0.0],[0.0,0.0,0.0,1.0]])
K = torch.tensor([[1,-1.0]])

Y = corr2d(X, K)
print(f'对角线的水平边缘检测结果是','\n',{Y})

print(f'转置X，对角线的水平边缘检测结果是:','\n',{corr2d(X.t(),K)})
print(f'转置K，对角线的水平边缘检测结果是:','\n',{corr2d(X,K.t())})

conv2d = nn.Conv2d(1,1 ,kernel_size=(1,2),bias=False) #现在是随机kernel

X = torch.ones((6,8)).reshape((1,1,6,8)) #[B,C,W,H]
Y = Y.reshape((1,1,6,7))
lr = 3e-2

for i in range(100):
    Y_hat = conv2d(X)
    l = (Y_hat - Y) ** 2
    conv2d.zero_grad()
    l.backward()
    conv2d.weight.data[:] -= lr * conv2d.weight.grad
    if (i+1)%2 == 0:
        print(f'epoch {i+1},loss {l.sum():.3f}')
