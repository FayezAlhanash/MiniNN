
import numpy as np


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data)
        self.requires_grad = requires_grad

        self.grad = None
        self.creator = None
        self._graph_freed = False

    
    def backward(self, retain_graph=False):

        if not self.requires_grad:
            raise RuntimeError("Tensor does not require gradients")

        topo = []
        visited = set()

        def build_topo(tensor):
            if tensor in visited:
                return

            visited.add(tensor)

            if tensor._graph_freed:
                raise RuntimeError("Graph has already been freed")

            if tensor.creator is not None:
                for input_tensor in tensor.creator.inputs:
                    build_topo(input_tensor)

                topo.append(tensor)

        build_topo(self)

        # Reset intermediate gradients
        for tensor in topo:
            tensor.grad = None

        if self.creator is None and self.grad is not None:
            self.grad = self.grad + np.ones_like(self.data)
        else:
            self.grad = np.ones_like(self.data)

        for tensor in reversed(topo):
            function = tensor.creator

            grads = function.backward(tensor.grad)

            for input_tensor, grad in zip(function.inputs, grads):
                if input_tensor.requires_grad:
                    if input_tensor.grad is None:
                        input_tensor.grad = np.array(grad, copy=True)
                    else:
                        input_tensor.grad = input_tensor.grad + grad

            if not retain_graph:
                tensor.creator = None
                tensor._graph_freed = True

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
        from mininn.ops import Subtract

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

    def sum(self, axis=None, keepdims=False):
        from mininn.ops import Sum

        return Sum(axis, keepdims)(self)

    def mean(self, axis=None, keepdims=False):
        from mininn.ops import Mean

        return Mean(axis, keepdims)(self)

    def __matmul__(self, other):
        from mininn.ops import MatMul

        if not isinstance(other, Tensor):
            other = Tensor(other)

        return MatMul()(self, other)

    def transpose(self):
        from mininn.ops import Transpose

        return Transpose()(self)

    @property
    def T(self):
        return self.transpose()

    def reshape(self, *shape):
        from mininn.ops import Reshape

        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]

        return Reshape(shape)(self)

    def flatten(self):
        return self.reshape(-1)

    def __getitem__(self, index):
        from mininn.ops import GetItem

        return GetItem(index)(self)
