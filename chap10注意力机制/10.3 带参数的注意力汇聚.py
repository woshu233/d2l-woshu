import torch
from d2l import torch as d2l
from torch import nn

weights = torch.ones((2,10))*0.1
values = torch.arange(20.0).reshape((2,10))
print(torch.bmm(weights.unsqueeze(1), values.unsqueeze(-1)))#(2, 1, 10)	2个样本，1个头，10个权重值    #2个样本，10个值，每个值维度为1


class NWKernelRegression(nn.Module):
    def __init__(self,**kwargs):
        super(NWKernelRegression,self).__init__(**kwargs)
        self.w = nn.Parameter(torch.rand(1,),requires_grad=True)

    def forward(self, queries,keys,values):
        #queries和atten_weights的形状是(查询数，键-值对数)
        queries = queries.repeat_interleave(keys.shape[1]).reshape((-1,keys.shape[1]))
        self.attention_weights = nn.functional.softmax(-((queries-keys)*self.w)**2 / 2,dim=1)
        #values的形状为(查询数，键-值对数)
        return torch.bmm(self.attention_weights.unsqueeze(1),
                         values.unsqueeze(-1)).reshape(-1)

n_train = 50
x_train, _ = torch.sort(torch.rand(n_train) * 5)#范围从 [0, 1) 扩展到 [0, 5)
def f(x):
    return 2 * torch.sin(x) + x ** 0.8

y_train = f(x_train) + torch.normal(0, 0.5, (n_train,))
x_test = torch.arange(0,5,0.1)
y_truth = f(x_test)
n_test = len(x_test)
#训练
X_tile = x_train.repeat((n_train,1))#参数是每个维度的重复次数：：x_train 是 1维张量 (n_train,)，repeat((n_train, 1)) 会先将其视为 2维 (1, n_train)：
Y_tile = y_train.repeat((n_train,1))
#keys和values的形状为(n_train, n_train-1)
keys = X_tile[(1-torch.eye(n_train)).type(torch.bool)].reshape((n_train,-1))
# keys.shape = (50, 49)  # 去掉了对角线
values = Y_tile[(1-torch.eye(n_train)).type(torch.bool)].reshape((n_train,-1))

net = NWKernelRegression()
loss = nn.MSELoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=0.5)
animator = d2l.Animator(xlabel='epoch', ylabel='loss', xlim=[1,5])
for epoch in range(5):
    trainer.zero_grad()
    l = loss(net(x_train, keys, values), y_train)
    l.sum().backward()
    trainer.step()
    print(f'epoch: {epoch+1}, loss: {float(l.sum()):.6f}')
    animator.add(epoch+1,float(l.sum()))

d2l.plt.show(block=False)
d2l.plt.figure()
keys = x_train.repeat((n_test,1))#参数是每个维度的重复次数：：x_train 是 1维张量 (n_train,)，repeat((n_train, 1)) 会先将其视为 2维 (1, n_train)：
values = y_train.repeat((n_test,1))
y_hat = net(x_test, keys, values).unsqueeze(1).detach()

def plot_kernel_reg(y_hat):
    d2l.plot(x_test, [y_truth,y_hat],'x','y',legend=['truth','pred'],xlim=[0,5],ylim=[-1,5])
    d2l.plt.plot(x_train,y_train,'o',alpha=0.5)
plot_kernel_reg(y_hat)

d2l.show_heatmaps(net.attention_weights.unsqueeze(0).unsqueeze(0),
                  xlabel='sored training inputs',ylabel='sored training outputs')

d2l.plt.show()
