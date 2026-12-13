"""How often the builder is called, and what decides it.

The contract, which TileOPs fixes and a backend cannot change: the external path remembers
a kernel under the device, the *input signature* — a ``TensorSpec`` per input, in
``signature.inputs`` order — the values of the op's manifest params, and the builder. Two
calls agreeing on all of them get the same kernel object.
"""

import torch

from tileops.norm import RMSNormFwdOp
from tileops_cpu.ops.rms_norm import build_rms_norm

N = 64


def _run(op, rows, dtype=torch.float16):
    return op(torch.randn(rows, N, dtype=dtype), torch.randn(N, dtype=dtype))


def test_the_same_input_signature_reuses_the_same_kernel():
    op = RMSNormFwdOp(normalized_shape=(N,))

    _run(op, 4)
    _run(op, 4)

    built = op._entries_built("rms_norm")
    assert len(built) == 1, "one build for one signature"


def test_the_key_is_the_device_each_input_the_params_and_the_builder():
    op = RMSNormFwdOp(normalized_shape=(N,))
    _run(op, 4)

    (key,) = op._entries_built("rms_norm")
    device, x, weight, _params, builder = key
    assert device.type == "cpu", "the device a kernel was built for is part of the key"
    assert (x.dtype, x.shape) == (torch.float16, (4, N)), "x first"
    assert (weight.dtype, weight.shape) == (torch.float16, (N,)), "then weight"
    assert builder is build_rms_norm, "then the builder"


def test_a_new_shape_asks_the_builder_again():
    op = RMSNormFwdOp(normalized_shape=(N,))

    _run(op, 4)
    _run(op, 8)

    built = op._entries_built("rms_norm")
    assert len(built) == 2
    assert len({id(k) for k in built.values()}) == 2, "distinct kernels, not one reused"


def test_a_new_dtype_asks_the_builder_again():
    op = RMSNormFwdOp(normalized_shape=(N,))

    _run(op, 4, torch.float16)
    _run(op, 4, torch.bfloat16)

    assert len(op._entries_built("rms_norm")) == 2


def test_each_op_instance_memoizes_on_its_own():
    first, second = RMSNormFwdOp(normalized_shape=(N,)), RMSNormFwdOp(normalized_shape=(N,))

    _run(first, 4)
    _run(second, 4)

    assert len(first._entries_built("rms_norm")) == 1
    assert len(second._entries_built("rms_norm")) == 1


def test_a_reassigned_param_asks_the_builder_again():
    """The param values are part of the key: a value not called with before builds again."""
    op = RMSNormFwdOp(normalized_shape=(N,))
    _run(op, 4)

    op.eps = 1e-5
    _run(op, 4)

    assert len(op._entries_built("rms_norm")) == 2
