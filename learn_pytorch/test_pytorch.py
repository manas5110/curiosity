import torch

# Check if MPS (Apple GPU) is available
print("PyTorch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

# Create two tensors
a = torch.rand((3, 3))
b = torch.rand((3, 3))

# Move them to GPU if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
a, b = a.to(device), b.to(device)

# Matrix multiply
c = torch.matmul(a, b)
print("Result tensor:\n", c)

# Confirm where the tensor lives
print("Tensor device:", c.device)