import torch
import os
import pandas as pd


# a = torch.arange(15).reshape(3, 1, 5)
# b = torch.arange(20).reshape(1, 4, 5)
# print(a+b)
A = torch.arange(20,dtype=torch.float).reshape(2,-1)
B=A.sum(axis=1)
print(A/B)
    