import matplotlib
matplotlib.use('TkAgg')

import os
import torch
import torchvision
from torch import nn
from d2l import torch as d2l
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# 覆盖 d2l 的 Animator，使其在 PyCharm 中正常工作
class Animator:
    def __init__(self, xlabel=None, ylabel=None, legend=None,
                 xlim=None, ylim=None, xscale='linear', yscale='linear',
                 fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
                 figsize=(3.5, 2.5)):
        if legend is None:
            legend = []
        self.fig, self.axes = plt.subplots(nrows, ncols, figsize=figsize)
        if nrows * ncols == 1:
            self.axes = [self.axes]
        self.config_axes = lambda: d2l.set_axes(
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
        self.X, self.Y, self.fmts = None, None, fmts
        plt.ion()
        plt.show()

    def add(self, x, y):
        if not hasattr(y, '__len__'):
            y = [y]
        n = len(y)
        if not hasattr(x, '__len__'):
            x = [x] * n
        if not self.X:
            self.X = [[] for _ in range(n)]
            self.Y = [[] for _ in range(n)]
        for i, (a, b) in enumerate(zip(x, y)):
            if a is not None and b is not None:
                self.X[i].append(a)
                self.Y[i].append(b)
        self.axes[0].cla()
        for x_vals, y_vals, fmt in zip(self.X, self.Y, self.fmts):
            self.axes[0].plot(x_vals, y_vals, fmt)
        self.config_axes()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)  # ← 关键：让窗口有机会刷新

# 替换 d2l 中的 Animator
d2l.Animator = Animator



#@save
d2l.DATA_HUB['hotdog'] = (d2l.DATA_URL + 'hotdog.zip',
                         'fba480ffa8aa7e0febbb511d181409f899b9baa5')

data_dir = d2l.download_extract('hotdog')
# 打印数据集路径和文件列表
print(f"数据集路径: {data_dir}")
print("文件列表:")
print(os.listdir(data_dir))
# 分别读取训练和测试集的所有图像文件
train_img = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_img = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))

hotdogs = [train_img[i][0] for i in range(8)]
not_hotdogs = [train_img[-i-1][0] for i in range(8)]
d2l.show_images(hotdogs+not_hotdogs,2,8,scale=1.5)
# d2l.plt.show()

# 使用RGB通道的均值和标准差，以标准化每个通道
normalize = torchvision.transforms.Normalize(
    mean=[0.485, 0.456, 0.406],std=[0.229,0.224,0.225])
train_augs=torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    normalize
])
test_augs=torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    normalize
])

# 使用在ImageNet数据集上预训练的ResNet-18作为源模型
pretrained_net = torchvision.models.resnet18(pretrained=True)

finetune_net = torchvision.models.resnet18(pretrained=True)
finetune_net.fc=nn.Linear(finetune_net.fc.in_features, out_features=2)
nn.init.xavier_uniform_(finetune_net.fc.weight)

#定义了一个训练函数train_fine_tuning，该函数使用微调，因此可以多次调用
# 如果param_group=True，输出层中的模型参数将使用十倍的学习率
def train_fine_tuning(net,lr,batch_size=32,num_epoch=5,
                      param_group=True):
    train_iter=DataLoader(torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'),transform=train_augs),
                          batch_size=batch_size,shuffle=True)
    test_iter=DataLoader(torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'),transform=test_augs),
                         batch_size=batch_size)
    devices = d2l.try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction='none')
    #设置不同层使用不同学习率
    if param_group:
        params_1x= [param for name,param in net.named_parameters()
                    if name not in ['fc.weight','fc.bias']]
        trainer = torch.optim.SGD([{'params':params_1x},
                                   {'params':net.fc.parameters(),
                                    'lr':lr*10}],
                                  lr=lr,weight_decay=0.001)
    else:
        trainer = torch.optim.SGD(net.parameters(),lr=lr,weight_decay=0.001)
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epoch,devices)
# 我们使用较小的学习率，通过微调预训练获得的模型参数。
train_fine_tuning(finetune_net, 5e-5)
plt.ioff()
plt.show() # 训练完后保持窗口不关闭
# scratch_net = torchvision.models.resnet18()
# scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
# train_fine_tuning(scratch_net, 5e-4, param_group=False)