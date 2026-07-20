import torch
from torch import nn
from d2l import torch as d2l

# 利用正弦函数和可加性噪声生成序列数据
T = 1000
time = torch.arange(1, T + 1, dtype=torch.float32)
x = torch.sin(0.01 * time) + torch.normal(0, 0.2, size=(T,))
d2l.plot(time, [x], 'time', 'x', xlim=[1, 1000], figsize=(6, 3))
d2l.plt.show(block=False)
d2l.plt.figure()

tau = 4  # 嵌入的维度,想用前 tau 个点预测下一个点，构造一个监督学习数据集：
features = torch.zeros((T - tau, tau))
for i in range(tau):
    features[:, i] = x[i: T - tau + i]
labels = x[tau:].reshape(-1, 1)

batch_size, n_train = 16, 600

train_iter = d2l.load_array((features[:n_train], labels[:n_train]), batch_size, is_train=True)


def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)


def get_net():  #一个简单的MLP
    net = nn.Sequential(nn.Linear(4, 10), nn.ReLU(),
                        nn.Linear(10, 1))
    net.apply(init_weights)
    return net


loss = nn.MSELoss(reduction='none')


def train(net, train_iter, loss, epoch, lr):
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(epoch):
        for X, y in train_iter:
            trainer.zero_grad()
            l = loss(net(X), y)
            l.sum().backward()
            trainer.step()
        print(f'Epoch {epoch + 1},loss:{d2l.evaluate_loss(net, train_iter, loss):f}')


net = get_net()
train(net, train_iter, loss, 5, 0.01)

# 单步预测：
one_step_preds = net(features)
d2l.plot([time, time[tau:]],
         [x.detach().numpy(), one_step_preds.detach().numpy()], 'time', 'x', xlim=[1, 1000], figsize=(6, 3),
         legend=['data', '1-step preds'])
d2l.plt.show(block=False)
d2l.plt.figure()

# 多步   1 到 396 步的连续多步预测。
multistep_preds = torch.zeros(T)
multistep_preds[:n_train + tau] = x[:n_train + tau]
for i in range(n_train + tau, T):
    multistep_preds[i] = net(multistep_preds[i - tau:i]).reshape((1, -1))
d2l.plot([time, time[tau:], time[n_train + tau:]],
         [x.detach().numpy(), one_step_preds.detach().numpy(), multistep_preds[n_train + tau:].detach().numpy()],
         'time', 'x', xlim=[1, 1000], figsize=(6, 3), legend=['data', '1-step preds', 'multistep preds'])
d2l.plt.show(block=False)
d2l.plt.figure()

#几步？
max_steps = 64
features = torch.zeros((T - tau - max_steps + 1, tau + max_steps))
# 列 i(i<tau) 是来自x的观测，其时间步从(i+1)到(i+T-tau-max_steps+1)
for i in range(tau):
    features[:, i] = x[i: T - tau + i - max_steps + 1]

# 列i(i>=tau)是来自(i-tau+1)步的预测，其时间步从(i+1)到(i+T-tau-max_steps+1)
for i in range(tau, tau + max_steps):
    features[:, i] = net(features[:, i - tau:i]).reshape(-1)  # 展平为一维
steps = (1,4,16,64)

d2l.plot([time[tau+i-1:T-max_steps+i]for i in steps],
         [features[:,(tau+i-1)].detach().numpy()for i in steps],
         'time', 'x', xlim=[1, 1000], figsize=(6, 3), legend=[f'{i}-step preds'for i in steps])

d2l.plt.show()
