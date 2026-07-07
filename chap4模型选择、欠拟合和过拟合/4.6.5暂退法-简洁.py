import torch
from torch import nn
from d2l import torch as d2l

dropout1 = 0.2
dropout2 = 0.5
#激活后加暂退层
net = nn.Sequential(nn.Flatten(),
                    nn.Linear(784, 256), nn.ReLU(),
                    nn.Dropout(dropout1),
                    nn.Linear(256, 256),nn.ReLU(),
                    nn.Dropout(dropout2),
                    nn.Linear(256, 10))

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.01)

net.apply(init_weights)
num_epochs,  batch_size = 10, 256
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=0.5)
d2l.train_ch3(net,train_iter,test_iter,loss,num_epochs,trainer)
d2l.plt.show()