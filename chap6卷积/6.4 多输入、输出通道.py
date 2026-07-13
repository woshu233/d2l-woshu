import torch
from d2l import torch as d2l

def corr2d_multi_in(X,K):
    # 先遍历通道维度0，再相加
    return sum(d2l.corr2d(x,k) for x,k in zip(X,K))

X = torch.tensor([[[0.0,1 , 2],[3,4,5],[6,7,8]],
                  [[1.0,2,3],[4,5,6],[7,8,9]]])
K = torch.tensor([[[0.0,1.0],[2.0,3.0]],[[1.0,2.0],[3.0,4.0]]])
print(corr2d_multi_in(X,K))

def corr2d_multi_in_out(X,K):
    # 迭代K的0维度，每次都对输入X进行互相关
    # 最后把结果叠加在一起
    return torch.stack([corr2d_multi_in(X,k) for k in K], 0)

K = torch.stack((K,K+1,K+2),0)
print(K.shape)
print(corr2d_multi_in_out(X,K))

def corr2d_multi_in_out_1x1(X,K):
    c_i, h ,w = X.shape
    c_o = K.shape[0]
    X = X.reshape((c_i,h*w))
    K = K.reshape((c_o,c_i))
    #矩阵乘法
    Y = K @ X
    return Y.reshape((c_o,h,w))

# test
X = torch.normal(0,1,size=(3,6,6))   #ci,h,w
K = torch.normal(0,1,size=(2,3,1,1)) #co,ci,kh,kw

Y1 = corr2d_multi_in_out_1x1(X,K)
Y2 = corr2d_multi_in_out(X,K)
print(float(torch.abs(Y1-Y2).sum()))