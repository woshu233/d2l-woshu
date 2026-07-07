import torch
import numpy as np
import math
from torch import nn
from d2l import torch as d2l

max_degree = 20
n_train, n_test =100,100
true_w = np.zeros(max_degree) #(20,)
true_w[0:4] = np.array([5, 1.2, -3.4, 5.6, ]) #生成标签所用 (20,)

features = np.random.normal(size=(n_train+n_test, 1)) #样本 列向量 (n_train+n_test, 1)
np.random.shuffle(features)
poly_features = np.power(features,np.arange(max_degree).reshape(1,-1)) #广播，对 features 中的每个元素，分别计算 0次方、1次方、2次方、...、19次方。(单项式)  (n_train+n_test, 20)

for i in range(max_degree):
    poly_features[:,i] /= math.gamma(i+1)  #gamma(n)=(n-1)! 进一步缩放

labels = np.dot(poly_features,true_w)  #（200,）
labels += np.random.normal(0,0.1,size=labels.shape)

true_w,features,poly_features,labels = [torch.tensor(x,dtype=torch.float32) for x in [true_w,features,poly_features,labels]]
# print(features[:2],poly_features[:2],labels[:2])

def evaluate_loss(net,data_iter,loss):
    metric = d2l.Accumulator(2)
    for X,y in data_iter:
        out = net(X)
        y = y.reshape(out.shape)
        l = loss(out,y)
        metric.add(l.sum(),l.numel())
    return metric[0] / metric[1]

def train(train_features,test_features,train_labels,test_labels,
          num_epochs=400):
    loss = nn.MSELoss(reduction='none')
    input_shape = train_features.shape[-1]

    net = nn.Sequential(nn.Linear(input_shape,1,bias=False),)
    batch_size = min(10,train_labels.shape[0])

    train_iter = d2l.load_array((train_features,train_labels.reshape(-1,1)),batch_size)
    test_iter = d2l.load_array((test_features,test_labels.reshape(-1,1)),batch_size,is_train=False)
    trainer = torch.optim.SGD(net.parameters(),lr=0.01)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss', yscale='log',
                            xlim=[0,num_epochs],ylim=[1e-3,1e2],legend=['train','test'])
    for epoch in range(num_epochs):
        d2l.train_epoch_ch3(net,train_iter,loss,trainer)
        if epoch == 0 or (epoch+1)%20 ==0:
            animator.add(epoch+1,(evaluate_loss(net,train_iter,loss),
                                    evaluate_loss(net,test_iter,loss)))
    print('weight:', net[0].weight.data.numpy())

if __name__ == '__main__':
    #正常拟合,选4个特征
    num = 20
    train(poly_features[:n_train, :num], poly_features[n_train:, :num],
          labels[:n_train],labels[n_train:])
    d2l.plt.show()