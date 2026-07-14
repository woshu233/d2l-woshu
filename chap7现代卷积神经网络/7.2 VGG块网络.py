import torch
import torch.nn as nn
from d2l import torch as d2l

net = nn.Sequential(

)

X = torch.randn(size=(1,1,224,224),dtype=torch.float32)
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__, 'output shape:\t', X.shape)

batch_siz = 128
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_siz, resize=224)
lr, num_epochs = 0.01, 10
d2l.train_ch6(net, train_iter, test_iter,  num_epochs,lr, d2l.try_gpu())
d2l.plt.show()