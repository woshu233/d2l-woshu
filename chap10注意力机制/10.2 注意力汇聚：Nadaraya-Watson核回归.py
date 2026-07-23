import torch
from d2l import torch as d2l
from torch import nn

n_train = 50
x_train, _ = torch.sort(torch.rand(n_train) * 5)#范围从 [0, 1) 扩展到 [0, 5)
def f(x):
    return 2 * torch.sin(x) + x ** 0.8

y_train = f(x_train) + torch.normal(0, 0.5, (n_train,))
x_test = torch.arange(0,5,0.1)
y_truth = f(x_test)
n_test = len(x_test)

def plot_kernel_reg(y_hat):
    d2l.plot(x_test, [y_truth,y_hat],'x','y',legend=['truth','pred'],xlim=[0,5],ylim=[-1,5])
    d2l.plt.plot(x_train,y_train,'o',alpha=0.5)

y_hat = torch.repeat_interleave(y_train.mean(),n_test)#将这个标量重复 n_test 次，生成一个形状为 (n_test,) 的张量。
plot_kernel_reg(y_hat)

d2l.plt.figure()

X_repeat = x_test.repeat_interleave(n_train).reshape((-1,n_train)) # 将 x_test 中的每个元素重复 n_train 次,将一维张量重塑为矩阵：
attention_weights =nn.functional.softmax(-(X_repeat - x_train) ** 2 /2, dim=1)
y_hat = torch.matmul(attention_weights , y_train)
plot_kernel_reg(y_hat)
d2l.show_heatmaps(attention_weights.unsqueeze(0).unsqueeze(0),xlabel='sored training inputs',ylabel='sored training outputs')

d2l.plt.show()