import torch
from torch import nn

def comp_conv2d(conv2d,X):
    #把输入添加B、C维度
    X = X.reshape((1,1)+X.shape)
    Y = conv2d(X)
    #返回时去掉B、C维度
    return Y.reshape(Y.shape[-2:])


conv2d = nn.Conv2d(1,1,kernel_size=3,padding=1) # 上下左右都扩充1
X = torch.rand(32,32)
print(comp_conv2d(conv2d,X).shape)

#输入 32，pw = 2，k=3  out=32-3+2+1=32

conv2d = nn.Conv2d(1,1,kernel_size=3,padding=1,stride=2) # 上下左右都扩充1,步幅2
X = torch.rand(8,8)
print(comp_conv2d(conv2d,X).shape)

conv2d = nn.Conv2d(1,1,kernel_size=(3,5),padding=(0,1),stride=(3,4) )
print(comp_conv2d(conv2d,X).shape)