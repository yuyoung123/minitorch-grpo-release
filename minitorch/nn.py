"""Tensor-level NN ops: pooling, (log)softmax, SiLU/GELU, dropout, layer norm, losses."""

import math

import numpy as np

from .autodiff import Context
from .tensor import Tensor
from .tensor_functions import Function, rand, tensor, tensor_from_numpy


def tile(input: Tensor, kernel: tuple[int, int]) -> tuple[Tensor, int, int]:
    """
    Reshape an image tensor for 2D pooling

    Args:
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
        Tensor of size batch x channel x new_height x new_width x (kernel_height * kernel_width) as well as the new_height and new_width value.
    """

    batch, channel, height, width = input.shape
    kh, kw = kernel
    assert height % kh == 0
    assert width % kw == 0
    new_width = width // kw
    new_height = height // kh

    x = input.contiguous().view(batch, channel, new_height, kh, new_width, kw)
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
    x = x.view(batch, channel, new_height, new_width, kh * kw)
    return x, new_height, new_width


def avgpool2d(input: Tensor, kernel: tuple[int, int]) -> Tensor:
    """
    Tiled average pooling 2D

    Args:
        input : batch x channel x height x width
        kernel : height x width of pooling

    Returns:
        Pooled tensor
    """
    batch, channel, height, width = input.shape
    x, new_height, new_width = tile(input, kernel)
    return x.mean(dim=4).view(batch, channel, new_height, new_width)


def max_reduce(input, dim):
    # Select the input's backend, not whichever GPU happens to be installed.
    return input.backend.max_reduce(input, dim)


def argmax(input: Tensor, dim: int) -> Tensor:
    """
    Compute the argmax as a 1-hot tensor.

    Args:
        input : input tensor
        dim : dimension to apply argmax


    Returns:
        :class:`Tensor` : tensor with 1 on highest cell in dim, 0 otherwise

    """
    out = max_reduce(input, dim)
    return out == input


class Max(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: Tensor) -> Tensor:
        "Forward of max should be max reduction"
        out = max_reduce(input, int(dim.item()))
        ctx.save_for_backward(input, out)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor) -> tuple[Tensor, float]:
        "Backward of max should be argmax (see above)"
        input, out = ctx.saved_values
        return (out == input) * grad_output, 0.0


def max(input: Tensor, dim: int) -> Tensor:
    return Max.apply(input, tensor([dim]))


def softmax(input: Tensor, dim: int) -> Tensor:
    r"""
    Compute the softmax as a tensor.

    $z_i = \frac{e^{x_i}}{\sum_i e^{x_i}}$

    Args:
        input : input tensor
        dim : dimension to apply softmax

    Returns:
        softmax tensor
    """
    e = (input - Max.apply(input, tensor([dim]))).exp()
    partition = e.sum(dim=dim)
    return e / partition


def silu(input: Tensor) -> Tensor:
    """SiLU composed from existing differentiable MiniTorch operations."""
    return input * input.sigmoid()


class CudaLogSoftmax(Function):
    """Device-resident log-softmax with exact log and FP64 accumulation.

    Tensor storage stays FP32. Avoid HW scalar log's +1e-6, unnecessary for
    the positive shifted partition, and use the analytic vector-Jacobian
    product instead of differentiating the max-shift cancellation graph.
    """

    @staticmethod
    def forward(ctx, input, dim):
        from .cupy_ops import array_api, storage_array, tensor_array

        xp = array_api()
        axis = int(dim.item())
        x = storage_array(input).astype(np.float64)
        shifted = x - x.max(axis=axis, keepdims=True)
        exps = xp.exp(shifted)
        partition = exps.sum(axis=axis, keepdims=True)
        probabilities = exps / partition
        ctx.save_for_backward(probabilities, axis, input.backend)
        return tensor_array(
            (shifted - xp.log(partition)).astype(np.float32), input.backend
        )

    @staticmethod
    def backward(ctx, grad_output):
        from .cupy_ops import storage_array, tensor_array

        probabilities, axis, backend = ctx.saved_values
        grad = storage_array(grad_output).astype(np.float64)
        result = grad - probabilities * grad.sum(axis=axis, keepdims=True)
        return tensor_array(result.astype(np.float32), backend), 0.0


def logsoftmax(input: Tensor, dim: int) -> Tensor:
    r"""
    Compute the log of the softmax as a tensor.

    $z_i = x_i - \log \sum_i e^{x_i}$

    See https://en.wikipedia.org/wiki/LogSumExp#log-sum-exp_trick_for_log-domain_calculations

    Args:
        input : input tensor
        dim : dimension to apply log-softmax

    Returns:
         log of softmax tensor
    """
    if getattr(input.backend, "device_storage", None) == "cupy":
        return CudaLogSoftmax.apply(input, tensor([dim]))
    mx = Max.apply(input, tensor([dim]))
    shifted = input - mx
    # Subtract before adding back a potentially huge maximum. This avoids
    # cancellation for peaked Qwen vocabulary logits (and large offsets).
    return shifted - shifted.exp().sum(dim=dim).log()


def maxpool2d(input: Tensor, kernel: tuple[int, int]) -> Tensor:
    """
    Tiled max pooling 2D

    Args:
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
        Tensor : pooled tensor
    """
    batch, channel, height, width = input.shape
    x, new_height, new_width = tile(input, kernel)
    return max(x, 4).view(batch, channel, new_height, new_width)


def dropout(input: Tensor, rate: float, ignore: bool = False) -> Tensor:
    """
    Dropout positions based on random noise.

    Args:
        input : input tensor
        rate : probability [0, 1) of dropping out each position
        ignore : skip dropout, i.e. do nothing at all

    Returns:
        tensor with random positions dropped out
    """
    if ignore:
        return input
    r = rand(input.shape, backend=input.backend)
    drop = rate < r
    return input * drop


def layer_norm(input: Tensor, eps: float = 1e-5) -> Tensor:
    # Calculate mean and variance along the last axis (features)
    batch, channel, height, width = input.shape

    mean = input.mean(dim=4).view(batch, channel, height, width)
    variance = input.var(dim=4).view(batch, channel, height, width)

    input_normalized = (input - mean) / (variance + eps)
    return input_normalized


def GELU(input: Tensor) -> Tensor:
    """Applies the GELU activation function with 'tanh' approximation element-wise
    https://pytorch.org/docs/stable/generated/torch.nn.GELU.html
    """
    return (
        0.5
        * input
        * (1 + (np.sqrt(2 / math.pi) * (input + 0.044715 * (input**3))).tanh())
    )


def one_hot(input: Tensor, num_classes: int) -> Tensor:
    """Takes a Tensor containing indices of shape (*) and returns a tensor of shape (*, num_classes)
    that contains zeros except a 1 where the index of last dimension matches the corresponding value of the input tensor.
    This is analogous to torch.nn.functional.one_hot (which contains helpful examples you may want to play around with)

    Hint: You may want to use a combination of np.eye, tensor_from_numpy,
    """
    return tensor_from_numpy(
        np.eye(num_classes)[input.to_numpy().astype(int)], backend=input.backend
    )


def logsumexp(input: Tensor, dim: int) -> Tensor:
    """Calculates logsumexp with logsumexp trick for numerical stability
    https://en.wikipedia.org/wiki/LogSumExp

    Args:
        input : The tensor to calculate logsumexp over
        dim : The dimension to reduce over

    Returns:
        out : The output tensor with the same number of dimensions as input (equiv. to keepdims=True)
            NOTE: minitorch functions/tensor functions typically keep dimensions if you provide a dimensions.
    """
    max_value = max(input, dim)
    return (input - max_value).exp().sum(dim).log() + max_value


def softmax_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Softmax + Cross Entropy Loss function with 'reduction=None'.
    Formula is provided in writeup.

    Args:
        logits : (minibatch, C) Tensor of raw logits
        target : (minibatch, ) Tensor of true labels

    Returns:
        loss : (minibatch, )
    """
    batch, classNum = logits.shape
    target_one_hot = one_hot(target, classNum)
    return (logsumexp(logits, 1) - (logits * target_one_hot).sum(1)).view(batch)
