import torch

# 1️⃣ Create tensors in different ways
x = torch.empty(2, 3)                 # Uninitialized (random memory)
y = torch.zeros(2, 3)                 # All zeros
z = torch.ones(2, 3) * 5              # All fives
a = torch.rand(2, 3)                  # Random values [0,1)

print("x:", x)
print("y:", y)
print("z:", z)
print("a:", a)

# 2️⃣ Tensor from Python list
data = [[1, 2, 3], [4, 5, 6]]
t = torch.tensor(data)
print("\nTensor from list:\n", t)

# 3️⃣ Tensor attributes
print("\nShape:", t.shape)
print("Datatype:", t.dtype)
print("Device:", t.device)

# 4️⃣ Move to GPU (MPS on Mac)
if torch.backends.mps.is_available():
    t = t.to("mps")
    print("\nMoved tensor to:", t.device)

# 5️⃣ Basic arithmetic
print("\nAddition:\n", t + t)
print("Multiplication:\n", t * 2)
print("Matrix multiply (t @ t.T):\n", t @ t.T)