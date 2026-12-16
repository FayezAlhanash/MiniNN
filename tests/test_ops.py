from mininn.tensor import Tensor
from mininn.ops import Multiply
from mininn.ops import Add
from mininn.ops import Subtract
from mininn.ops import Power
from mininn.ops import Negate

x = Tensor(3, requires_grad=True)
y = Tensor(4, requires_grad=True)

z = (x * y) + (x ** 2) - y

z.backward()

print("z:", z.data)
print("x.grad:", x.grad)
print("y.grad:", y.grad)