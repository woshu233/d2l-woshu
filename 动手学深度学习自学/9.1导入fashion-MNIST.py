
import torch
import torchvision
from torch.utils import data
from torchvision import transforms
from d2l import torch as d2l
d2l.use_svg_display()

trans = transforms.ToTensor()
mnist_train = torchvision.datasets.FashionMNIST(
    root='data', train=True, transform=trans, download=True)
mnist_test = torchvision.datasets.FashionMNIST(
    root='data', train=False, transform=trans, download=True
)
# print(mnist_train[0])

# look
def get_fashion_mnist_labels(labels):
    text_labels = [
        't-shirt','trouser','pullover','dress','coat','sandal','shirt','sneaker','bag','ankle boot'
    ]
    return [text_labels[int(i)]for i in labels]

def show_images(imgs,num_rows,num_cols,titles=None,scale=1.5):
    figsize = (num_cols*scale,num_rows*scale)
    _,axes = d2l.plt.subplots(num_rows,num_cols,figsize=figsize)
    axes = axes.flatten()
    for i ,(ax,img)in enumerate(zip(axes,imgs)):
        if torch.is_tensor(img):
            ax.imshow(img.numpy())
        else:
            ax.imshow(img)
        # 🔧 加上这两行显示标题
        if titles is not None and i < len(titles):
            ax.set_title(titles[i])

        ax.axis('off')  # 关闭坐标轴，画面更干净

X,y = next(iter(data.DataLoader(mnist_train, batch_size=18)))
# show_images(X.reshape(18,28,28),2,9,titles=get_fashion_mnist_labels(y))
# d2l.plt.show()

batch_size = 256

def get_dataloader_workers():
    return 2

# train_iter = data.DataLoader(mnist_train, batch_size=batch_size, shuffle=True,num_workers=get_dataloader_workers())
# timer = d2l.Timer()
# for X, y in train_iter:
#     continue
# print(f'{timer.stop():.2f} sec')

def load_data_fashion_mnist(batch_size,resize=None):
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root='data', train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(
        root='data', train=False, transform=trans, download=True
    )
    return (data.DataLoader(mnist_train,batch_size,shuffle=True,num_workers=get_dataloader_workers()),
            data.DataLoader(mnist_test,batch_size,shuffle=True,num_workers=get_dataloader_workers()))


