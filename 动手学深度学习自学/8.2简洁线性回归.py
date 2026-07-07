
import torch
from torch.utils import data
from torch import nn
from d2l import torch as d2l
# 构造带有噪声的线性模型（人造数据集） w=[2,-3,4],b=4.2,c为噪声
def synthetic_data(w,b,num):
    X = torch.normal(0,1,(num, len(w)))
    y = torch.matmul(X,w)+b
    y += torch.normal(0,0.01,y.shape)
    return X,y.reshape((-1,1)) #重塑为列向量

true_w = torch.tensor([2,-3,4], dtype=torch.float32)
true_b = 4.2
features, labels = synthetic_data(true_w, true_b, 1000)
print('features:',features[0],'\nlabels:',labels[0])

def load_array(data_arrays, batch_size,is_train=True):
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)

batch_size = 10

data_iter = load_array((features,labels), batch_size, is_train=True)

next(iter(data_iter))

#训练
lr = 0.03
num_epoch = 3
net = nn.Sequential(nn.Linear(3,1))
net[0].weight.data.normal_(0.0, 0.01)
net[0].bias.data.fill_(0)
loss = nn.MSELoss()#平方L2范数

trainer = torch.optim.SGD(net.parameters(), lr=lr)

for epoch in range(num_epoch):
    for X, y in data_iter:
        l = loss(net(X), y)
        trainer.zero_grad()
        l.backward()
        trainer.step()
    l = loss(net(features), labels)
    print('Epoch %d, Loss: %f' % (epoch+1, l.item()))







