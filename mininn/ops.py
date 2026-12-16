from mininn.autograd import Function


class Multiply(Function):

    def forward(self, x, y):
        return x * y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = grad_output * y.data
        grad_y = grad_output * x.data

        return grad_x, grad_y


class Add(Function):

    def forward(self, x, y):
        return x + y

    def backward(self, grad_output):
        return grad_output, grad_output


class Subtract(Function):

    def forward(self, x, y):
        return x - y

    def backward(self, grad_output):
        return grad_output, -grad_output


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
