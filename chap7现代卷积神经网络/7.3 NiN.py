import torch
from torch import nn
from d2l import torch as d2l

def nin_block(in_channels, out_channels,kernel_size,stride,padding):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
        nn.ReLU(),
        nn.Conv2d(out_channels,out_channels, kernel_size=1),nn.ReLU(),
        nn.Conv2d(out_channels,out_channels, kernel_size=1),nn.ReLU()
    )

net = nn.Sequential(
    nin_block(in_channels=1,out_channels=96,kernel_size=11,stride=4,padding=0),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nin_block(in_channels=96,out_channels=256,kernel_size=5,stride=1,padding=1),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nin_block(in_channels=256,out_channels=384,kernel_size=3,stride=1,padding=1),
    nn.MaxPool2d(kernel_size=3, stride=2),
    nn.Dropout(p=0.5),
    #标签类别数10
    nin_block(in_channels=384,out_channels=10,kernel_size=3,stride=1,padding=1),
    nn.AdaptiveAvgPool2d((1,1)),
    nn.Flatten(),#将四维的输出转成二维，(Batch, 10)
)

X = torch.rand(size=(1,1,224,224))
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__,'output shape:\t',X.shape)

lr, num_epochs,batch_size = 0.05, 20, 128 #
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size, resize=224)

d2l.train_ch6(net, train_iter, test_iter, num_epochs, lr, d2l.try_gpu())
d2l.plt.show()
