import torch
import os
import pandas as pd


# a = torch.arange(15).reshape(3, 1, 5)
# b = torch.arange(20).reshape(1, 4, 5)
# print(a+b)
os.makedirs('data', exist_ok=True)
data_file = os.path.join('data', 'house.csv')
with open(data_file, 'w') as f:
    f.write('NumRooms,Alley,Price\n')
    f.write('NA,Pave,127500\n')
    f.write('2,NA,127500\n')
    f.write('4,NA,177500\n')
    f.write('NA,NA,140000\n')
