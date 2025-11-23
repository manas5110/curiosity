import torch

a = torch.rand(4,5)

print("Shape : ", a.shape)
print("Datatype : ", a.dtype)
print("Device : ", a.device)

t = [i for i in range(1,21)]
b = torch.tensor(t).reshape(4,5)
print("Reshaped tensor : ",b)