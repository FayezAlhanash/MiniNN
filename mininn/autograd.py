
import weakref
from contextlib import contextmanager


_grad_enabled = True


@contextmanager
def no_grad():
    global _grad_enabled

    previous = _grad_enabled
    _grad_enabled = False

    try:
        yield
    finally:
        _grad_enabled = previous


class Function:

    def __init__(self):
        self.inputs = ()
        self.output = None

    def forward(self, *xs):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

    def __call__(self, *inputs):
        self.inputs = inputs

        xs = [x.data for x in inputs]
        y = self.forward(*xs)

        from mininn.tensor import Tensor

        requires_grad = (
            _grad_enabled
            and any(x.requires_grad for x in inputs)
        )

        output = Tensor(
            y,
            requires_grad=requires_grad
        )

        if requires_grad:
            output.creator = self
            self.output = weakref.ref(output)

        return output
