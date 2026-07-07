import torch
from torch import nn
from torch.nn import functional as F

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(in_features=20, out_features=256)
        self.out = nn.Linear(in_features=256, out_features=10)

    def forward(self, x):
        return self.out(F.relu(self.hidden(x)))

net = MLP()
print(torch.cuda.device('cuda'))
def corr2d(X,K):
    """计算二维互相关"""
    h,w = K.shape
    Y=torch.zeros(X.shape[0]-h+1,X.shape[1]-w+1)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i,j] = (X[i:i+h,j:j+w] * K).sum()
    return Y
X = torch.tensor([[0.0,1.0,2.0],[3.0,4,5,],[6,7,8]])
K = torch.tensor([[0,1],[2,3]])
print(corr2d(X,K))

def comp_conv2d(conv2d,X):
    X =X.reshape((1,1)+X.shape)#重塑为 (1, 1, h, w)
    Y = conv2d(X)#Y 的形状为 (1, out_channels, out_h, out_w)
    return Y.reshape(Y.shape[2:])#表示去掉前两维（batch 和 channel）恢复为二维形状 (out_h, out_w) 并返回

conv2d = nn.Conv2d(1,1,kernel_size=(3,3),padding=(1,1))
X = torch.rand((8,8))
print(comp_conv2d(conv2d,X).shape)

