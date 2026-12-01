# Lesson 0.10, run it for real. This file needs PyTorch installed (pip install torch).
# It was NOT run here: we had no PyTorch, so we claim no output from it. Run it yourself and read what it prints.
import torch

# 1. A tensor, its shape, dtype and strides.
x = torch.tensor([[7.0, 8.0, 4.0], [7.0, 5.0, 4.0]])
print("shape", x.shape, "dtype", x.dtype, "strides", x.stride())

# 2. A transpose shares storage. Strides change, numbers are not copied.
xt = x.t()
print("transpose strides", xt.stride(), "contiguous", xt.is_contiguous())
print("same storage", x.data_ptr() == xt.data_ptr())

# 3. A matrix product. The inner sizes must match: (2, 3) times (3, 2) gives (2, 2).
m = x @ xt
print("matmul shape", m.shape)
print(m)

# 4. A knob, a loss and .backward(): the bowl of the lesson, loss = (w1 - 3)^2 + 10 (w2 + 1)^2.
w = torch.zeros(2, requires_grad=True)
loss = (w[0] - 3) ** 2 + 10 * (w[1] + 1) ** 2
loss.backward()
print("loss", loss.item(), "grad", w.grad)

# 5. Call backward again without zeroing: the new slopes are added to the old.
loss = (w[0] - 3) ** 2 + 10 * (w[1] + 1) ** 2
loss.backward()
print("grad after a second backward", w.grad)

# 6. Zero the slopes, then update the knob under no_grad so the update is not recorded.
w.grad.zero_()
loss = (w[0] - 3) ** 2 + 10 * (w[1] + 1) ** 2
loss.backward()
with torch.no_grad():
    w -= 0.05 * w.grad
print("w after one step", w, "requires_grad", w.requires_grad)
