class Function:

    def __init__(self):
        self.inputs = ()

    def forward(self, *xs):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

    def __call__(self, *inputs):
        self.inputs = inputs

        xs = [x.data for x in inputs]
        y = self.forward(*xs)

        from mininn.tensor import Tensor

        output = Tensor(
            y,
            requires_grad=any(x.requires_grad for x in inputs)
        )

        output.creator = self

        return output