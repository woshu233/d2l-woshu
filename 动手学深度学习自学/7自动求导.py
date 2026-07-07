# 在计算y关于x的 梯度之前，需要一个地方存储梯度
import torch
x = torch.tensor([1., 2., 3.])  # 假设输入
x.requires_grad_(True)
print(x.grad)
y = 2 * torch.dot(x, x)
# 调用反向传播函数来自动计算y关于x每个分量的梯度
y.backward()
print(x.grad)
print(x.grad == 4 *x)
# 默认情况下torch会累计梯度，所以记得要清楚之前的值
x.grad.zero_()
y=x.sum()
y.backward()
print(x.grad)
# 深度学习中我们的目的不是计算微分矩阵，而是计算批量中每个样本单独计算的偏导数之和

#可以将某些计算移动到记录的计算图之外！
x.grad.zero_()
y=x*x
u=y.detach()  #系统认为u不是x的函数，只是值等于x*x
z=u*x
z.sum().backward()
print(x.grad)
print(x.grad==u)


print("========================")

# 复杂控制流的计算图，也能得到梯度！
def f(a):
    b = a * 2
    while b.norm() < 1000:
        b = b * 2
    if b.sum()>0:
        c = b
    else:
        c = 100* b
    return c
a = torch.randn(size=(),requires_grad=True)
d = f(a)
d.backward()
print(a)
print(a.grad)
print(a.grad==d/a)









