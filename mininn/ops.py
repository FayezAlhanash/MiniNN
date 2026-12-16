import numpy as np
from mininn.autograd import Function


class Multiply(Function):

    def forward(self, x, y):
        return x * y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = grad_output * y.data
        grad_y = grad_output * x.data

        grad_x = unbroadcast(grad_x, x.data.shape)
        grad_y = unbroadcast(grad_y, y.data.shape)

        return grad_x, grad_y


class Add(Function):

    def forward(self, x, y):
        return x + y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = unbroadcast(grad_output, x.data.shape)
        grad_y = unbroadcast(grad_output, y.data.shape)

        return grad_x, grad_y


class Subtract(Function):

    def forward(self, x, y):
        return x - y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = unbroadcast(grad_output, x.data.shape)
        grad_y = unbroadcast(-grad_output, y.data.shape)

        return grad_x, grad_y


class Power(Function):

    def __init__(self, power):
        super().__init__()
        self.power = power

    def forward(self, x):
        return x**self.power

    def backward(self, grad_output):
        x = self.inputs[0]

        return (grad_output * self.power * x.data ** (self.power - 1),)


class Negate(Function):

    def forward(self, x):
        return -x

    def backward(self, grad_output):
        return (-grad_output,)

    def __neg__(self):
        from mininn.ops import Negate

        return Negate()(self)

def unbroadcast(grad, shape):
        grad = np.asarray(grad)

    # Remove extra dimensions
        while grad.ndim > len(shape):
         grad = grad.sum(axis=0)

    # Sum dimensions that were originally 1
        for axis, size in enumerate(shape):
            if size == 1:
             grad = grad.sum(axis=axis, keepdims=True)

        return grad
    
    
class Sum(Function):

    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x):
        self.input_shape = x.shape

        return np.sum(
            x,
            axis=self.axis,
            keepdims=self.keepdims
        )

    def backward(self, grad_output):
        if self.axis is None:
            return (np.ones(self.input_shape) * grad_output,)

        axes = self.axis
        if isinstance(axes, int):
            axes = (axes,)

        axes = tuple(
            axis % len(self.input_shape)
            for axis in axes
        )

        if not self.keepdims:
            for axis in sorted(axes):
                grad_output = np.expand_dims(
                    grad_output, axis=axis
                )

        grad = np.broadcast_to(
            grad_output, self.input_shape
        )

        return (grad,)


class Mean(Function):

    def __init__(self, axis=None, keepdims=False):
        super().__init__()
        self.axis = axis
        self.keepdims = keepdims

    def forward(self, x):
        self.input_shape = x.shape

        return np.mean(
            x,
            axis=self.axis,
            keepdims=self.keepdims
        )

    def backward(self, grad_output):

        if self.axis is None:
            count = np.prod(self.input_shape)

            return (
                np.ones(self.input_shape) * grad_output / count,
            )

        axes = self.axis

        if isinstance(axes, int):
            axes = (axes,)

        axes = tuple(
            axis % len(self.input_shape)
            for axis in axes
        )

        count = np.prod([
            self.input_shape[axis] for axis in axes
        ])

        if not self.keepdims:
            for axis in sorted(axes):
                grad_output = np.expand_dims(
                    grad_output, axis=axis
                )

        grad = np.broadcast_to(
            grad_output, self.input_shape
        ).copy() / count

        return (grad,)



class MatMul(Function):

    def forward(self, x, y):
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("MatMul currently supports 2D tensors only")

        if x.shape[1] != y.shape[0]:
            raise ValueError("Matrix dimensions do not match")

        return x @ y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = grad_output @ y.data.T
        grad_y = x.data.T @ grad_output

        return grad_x, grad_y


class Transpose(Function):

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("Transpose currently supports 2D tensors only")

        return x.T

    def backward(self, grad_output):
        return (grad_output.T,)


class Reshape(Function):

    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, x):
        self.input_shape = x.shape

        return x.reshape(self.shape)

    def backward(self, grad_output):
        return (grad_output.reshape(self.input_shape),)


class GetItem(Function):

    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        self.input_shape = x.shape

        return x[self.index]

    def backward(self, grad_output):
        grad = np.zeros(
            self.input_shape,
            dtype=grad_output.dtype
        )

        np.add.at(grad, self.index, grad_output)

        return (grad,)
