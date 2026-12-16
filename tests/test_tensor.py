from mininn.tensor import Tensor

x = Tensor(5, requires_grad=True)

a = x + 3
b = 3 + x
c = x - 3
d = 3 - x
e = x * 3
f = 3 * x