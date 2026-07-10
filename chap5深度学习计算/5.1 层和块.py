import torch
from torch import nn
from torch.nn import functional as F

class MLP(nn.Module):
    #提供自定义的构造函数__init__()
    def __init__(self):
        #调用父类的初始化函数
        super().__init__()
        self.hidden = nn.Linear(20,256)
        self.out = nn.Linear(256,7)

    def forward(self, x):
        return self.out(F.relu(self.hidden(x)))
X = torch.rand(2,20)

#try
# net = MLP()
# print(net(X))


class FixedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rand_weight = torch.rand((20,20),requires_grad=False) #不需要优化的权重
        self.linear = nn.Linear(20,20)

    def forward(self, X):
        X = self.linear(X)
        X = F.relu( X @ (1+self.rand_weight))
        X = self.linear(X)
        #控制流
        while X.abs().sum() > 1:
            X /= 2
        return X.sum()

# net = FixedMLP()
# print(net(X))

#嵌套块
class NestMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20,64),nn.ReLU(),
                                 nn.Linear(64,32),nn.ReLU())
        self.linear = nn.Linear(32,7)

    def forward(self, x):
        return self.linear(self.net(x))

chimera = nn.Sequential(NestMLP(),nn.Linear(7,20),FixedMLP(),)
print(chimera(X))