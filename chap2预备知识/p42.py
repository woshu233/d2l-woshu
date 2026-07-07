import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from d2l import torch as d2l

# a = torch.arange(15).reshape(3, 1, 5)
# b = torch.arange(20).reshape(1, 4, 5)
# print(a+b)

# x = torch.arange(6.0)
# x.requires_grad_(True)
#
# y = 2 * torch.dot(x, x)
# y.backward()
# print(x.grad == 4*x)
# y.backward()
# print(x.grad == 4*x)

import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from d2l import torch as d2l


x=torch.arange(0.1,3,0.1,requires_grad=True)
y = torch.sin(x)
# 对所有元素求和，得到标量
y.sum().backward()
dy = x.grad
d2l.plot(x.detach(),[y.detach(),dy],'x','f(x)',legend=['sin(x)','dy/dx'])
plt.show()   # 加这一句