import torch
import torch.nn.functional as F
from torch import nn

class CenteredLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x-(x).mean()


layer = nn.Sequential(CenteredLayer())
print(layer(torch.FloatTensor([1,2,3,4,5])))

net = nn.Sequential(nn.Linear(10,64),CenteredLayer())
Y = net(torch.randn(50,10))
print(Y.mean())

class MyLinear(nn.Module):
    def __init__(self, in_units, out_units):
        super().__init__()
        self.weight = nn.Parameter(torch.randn((in_units,out_units)))
        self.bias = nn.Parameter(torch.randn((out_units,)))

    def forward(self, x):
        linear = x @ self.weight + self.bias
        return F.relu(linear)

print('###########')
linear = MyLinear(10,10)
print(linear.weight)