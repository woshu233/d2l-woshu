#创建人工数据集，存储在csv逗号分隔值文件
import os
import pandas as pd

os.makedirs(os.path.join("..","data"), exist_ok=True)
data_file = os.path.join(os.path.join("..","data"),"house.csv")
with open(data_file,'w') as f:
    f.write('NumRooms,Alley,Price\n') #列名
    f.write('NA,Pave,127500\n')
    f.write('2,NA,127500\n')
    f.write('4,NA,127500\n')
    f.write('NA,NA,127500\n')
print(f"文件已创建: {os.path.abspath(data_file)}")

data = pd.read_csv(data_file)
print(data)

#处理缺失的数据：【插值】和删除

inputs,outputs = data.iloc[:,0:2],data.iloc[:,2]
inputs = inputs.fillna(inputs.mean())
print(inputs)

