from mininn.tensor import Tensor
import numpy as np
from mininn.autograd import no_grad
import gc
x = Tensor(3.0, requires_grad=True)
a = x ** 2
y = a * 2

y.backward(retain_graph=True)

assert x.grad == 12
assert y.creator is not None

y.backward(retain_graph=True)

assert x.grad == 24

print("Retain Graph: PASSED")