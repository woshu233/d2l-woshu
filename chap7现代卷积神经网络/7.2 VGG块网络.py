import torch
import torch.nn as nn
from d2l import torch as d2l

def vgg_block(num_convs, in_channels, out_channels):
    layers = []
    for _ in range(num_convs):
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
        in_channels = out_channels
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)

def vgg(conv_arch):
    conv_blks = []
    in_channels = 1
    # 卷积
    for (num_convs, out_channels) in conv_arch:
        conv_blks.append(vgg_block(num_convs, in_channels, out_channels))
        in_channels = out_channels

    return nn.Sequential(
        *conv_blks,nn.Flatten(),
        #全连接
        nn.Linear(out_channels *7 *7,4096),# 假设输入 VGG 网络的图像经过所有卷积和池化层后，特征图的空间尺寸正好是 7 × 7
    # 1. 标准 VGG 的输入是 224 × 224 VGG 有 5 个池化层，每个池化将尺寸减半： 224 → 112 → 56 → 28 → 14 → 7
        nn.ReLU(),nn.Dropout(0.5),
        nn.Linear(4096,4096),nn.ReLU(),nn.Dropout(0.5),
        nn.Linear(4096,10))

conv_arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))
net = vgg(conv_arch)


X = torch.randn(size=(1,1,224,224),dtype=torch.float32)
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__, 'output shape:\t', X.shape)

# VGG的训练量甚至比AlexNet更大，所以使用一个较小规模的网络来测试
ratio = 4
small_conv_arch = [(pair[0], pair[1] // ratio) for pair in conv_arch]
net = vgg(small_conv_arch)

batch_siz = 128
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_siz, resize=224)
lr, num_epochs = 0.05, 10 #
d2l.train_ch6(net, train_iter, test_iter,  num_epochs,lr, d2l.try_gpu())
d2l.plt.show()