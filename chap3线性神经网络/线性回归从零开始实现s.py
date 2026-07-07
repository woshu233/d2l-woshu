import numpy as np
import torch
import random
import matplotlib.pyplot as plt
from d2l import torch as d2l

def synthetic_data(w,b,num_examples):
    """生成y=Xw+b+noise 的数据."""
    X = torch.normal(0,1,(num_examples,len(w)))  #维度是(num_examples,len(w))
    y = torch.matmul(X,w) + b  #matmul 比 mm 更灵活，或者@
    y += torch.normal(0,0.01,y.shape)
    return X,y.reshape(-1,1) #返回随机输入样本和对应的列向量的输出标签y（含噪声）

true_w = torch.tensor([2,-3.4]) #float 1x2
true_b = 4.2
features,labels = synthetic_data(true_w, true_b, 1000)

print('feature:',features[0],'\nlabel:',labels[0])

d2l.set_figsize()

#生成第二个特征和labels的散点图，观察线性性
d2l.plt.scatter(features[:,(1)].detach().numpy(), labels.detach().numpy(),1)
d2l.plt.show()   # 加这一句

def data_iter(batch_size,features,labels):
    num_examples = len(labels)
    indices = list(range(num_examples))

    random.shuffle(indices)
    for i in range(0,num_examples,batch_size):
        batch_indices = torch.tensor(indices[i:min(i+batch_size,num_examples)])
        yield features[batch_indices],labels[batch_indices]


# 随机初始化权重和偏置
# w = torch.normal(0,0.01,size=(2,1),requires_grad=True)
b = torch.zeros((1,1),requires_grad=True)
w = torch.zeros((2,1),requires_grad=True)

def linreg(X,w,b):
    return torch.matmul(X,w) + b
def squared_loss(y_hat,y):
    return (y.reshape(y_hat.shape)-y_hat) ** 2 / 2
def sgd(params,lr,batch_size):
    with torch.no_grad(): #注意括号
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


lr=0.03
num_epochs = 3
net = linreg
loss = squared_loss
batch_size=20
for epoch in range(num_epochs):
    for X, y in data_iter(batch_size,features=features,labels=labels):
        l=loss(net(X,w,b),y)
        l.sum().backward()
        sgd([w,b],lr,batch_size)
    with torch.no_grad(): #评估
        train_l = loss(net(features,w,b),labels)
        print(f'epoch {epoch+1}, loss: {train_l.mean()}')
print(f'w的估计误差：{true_w-w.reshape(true_w.shape)}')
print(f'b的估计误差：{true_b-b}')