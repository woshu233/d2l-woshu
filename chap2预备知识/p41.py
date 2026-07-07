import numpy as np
import torch
import os
import matplotlib.pyplot as plt
from d2l import torch as d2l

# a = torch.arange(15).reshape(3, 1, 5)
# b = torch.arange(20).reshape(1, 4, 5)
# print(a+b)

x=np.arange(0.1,3,0.1)
f = x**3-1/x
d2l.plot(x,[f,4*x-4],'x','f(x)',legend=['f(x)','tangent line'])
plt.show()   # 加这一句