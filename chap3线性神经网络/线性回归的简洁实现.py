import torch
import random
from d2l import torch as d2l
from torch.utils import data
from torch import nn


true_w = torch.tensor([2, -3.4]) #float 1x2
true_b = 4.2
features,labels = d2l.synthetic_data(true_w, true_b, 1000)

def load_array(data_arrays, batch_size, is_train=True):
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)


net = nn.Sequential(nn.Linear(2,1)) #
loss = nn.MSELoss() #
batch_size=20
data_iter = load_array(features,batch_size,is_train=True) #
trainer = torch.optim.SGD(net.parameters(),lr=0.03)
# 随机初始化权重和偏置
net[0].weight.data.normal_(0,0.01)
net[0].bias.data.fill_(0)

num_epochs = 3
for epoch in range(num_epochs):
    for X, y in data_iter:
        l=loss(net(X),y)
        trainer.zero_grad() # for what?
        l.backward() # why not sum()? l.backward() 为什么不用 .sum()
        trainer.step()
    #评估+优化
    l = loss(net(features),labels)
    print(f'epoch {epoch+1}, loss: {l:f}')
w = net[0].weight.data
b = net[0].bias.data
print(f'w的估计误差：{true_w-w.reshape(true_w.shape)}')
print(f'b的估计误差：{true_b-b}')