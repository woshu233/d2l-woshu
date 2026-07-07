import torch

x = torch.arange(12)#创建一个包含从 0 到 11 的整数的一维张量
print(x)
a=x.shape
b=x.numel()
c=torch.zeros((2,3,4))# 深度2（个矩阵），三行四列
print(c)
d = torch.tensor([[2,1,4,3],[1,2,3,4],[1,1,1,1]])#形状: torch.Size([3, 4])  # 3行4列的矩阵
print(d)
d = torch.tensor([[[2,1,4,3],[1,2,3,4],[1,1,1,1]]])#形状: torch.Size([1, 3, 4])  # 1个3x4的矩阵
print(d)
x = torch.tensor([1.0,2,4,85])
y= torch.tensor([2,2,2,2])
a,b,c,d,e=x+y,x-y,x*y,x/y,x**y
print(f"加法: {a}")
print(f"减法: {b}")
print(f"乘法: {c}")
print(f"除法: {d}")
print(f"幂运算: {e}")

#把多个张量 连在一次
X = torch.arange(12,dtype=torch.float32).reshape((3,4))
print(X)
Y = torch.tensor([[2,1,4,3],[1,2,3,4],[1,1,1,1]])
z0=torch.cat((X,Y),dim=0)#按行拼接
z1=torch.cat((X,Y),dim=1)#按列拼接
print(z0)
print(z1)
t  = X==Y
print(t)
print(X.sum())
# 从numpy来的广播机制
a = torch.arange(3).reshape((3,1))#列向量
b = torch.arange(2).reshape((1,2))#行向量
print("看一下a+b，形状不一样时候的加法！但是都是维度是2（矩阵类型），且可以分别复制自己成为3x2的矩阵再相加\n",a+b)
print("用 [-1]选择最后一个元素，用[1:3]选择第2个到第3个元素",X[-1],X[1:3])
X[1,2]=9
print("指定索引将元素写入矩阵：X[1,2]=9\n",X)
#转化为numpy张量
A =X.numpy()
B = torch.tensor(A)
print(A,"\n",B)





