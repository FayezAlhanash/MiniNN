
import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data)
        self.requires_grad = requires_grad

        self.grad = None
        self.creator = None

    def backward(self):
        if self.grad is None:
            self.grad = np.ones_like(self.data)

        topo = []
        visited = set()

        def build_topo(tensor):
            if tensor not in visited:
                visited.add(tensor)

                if tensor.creator is not None:
                    for input_tensor in tensor.creator.inputs:
                        build_topo(input_tensor)

                    topo.append(tensor)

        build_topo(self)

        for tensor in reversed(topo):
            function = tensor.creator
            grads = function.backward(tensor.grad)

            for input_tensor, grad in zip(function.inputs, grads):
                if input_tensor.requires_grad:
                    if input_tensor.grad is None:
                        input_tensor.grad = grad
                    else:
                        input_tensor.grad += grad

    # Addition
    def __add__(self, other):
        from mininn.ops import Add

        if not isinstance(other, Tensor):
            other = Tensor(other)

        return Add()(self, other)

    def __radd__(self, other):
        return self.__add__(other)

    # Subtraction
    def __sub__(self, other):
        from mininn.ops import Subtract

        if not isinstance(other, Tensor):
            other = Tensor(other)

        return Subtract()(self, other)

    def __rsub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)

        return Subtract()(other, self)

    # Multiplication
    def __mul__(self, other):
        from mininn.ops import Multiply

        if not isinstance(other, Tensor):
            other = Tensor(other)

        return Multiply()(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    # Power
    def __pow__(self, power):
        from mininn.ops import Power
        return Power(power)(self)

    # Negation
    def __neg__(self):
        from mininn.ops import Negate
        return Negate()(self)
