"""What goes wrong, and which side has to fix it.

Every case here is one a backend author meets in the first hour, and each message says
which side the fix belongs to.
"""

import pytest
import torch

from tileops.backend import OpNotServedError, UnknownTargetError
from tileops.norm import RMSNormFwdOp
from tileops.reduction import SoftmaxFwdOp

F16 = torch.float16


def test_an_op_this_target_did_not_register_is_an_error_not_a_fallback():
    """No cross-target fallback: in-tree kernels do not run on the target's devices."""
    op = SoftmaxFwdOp()

    with pytest.raises(OpNotServedError, match="registers no kernel builder"):
        op(torch.randn(8, 8, dtype=F16))


def test_naming_a_target_nobody_registered():
    op = RMSNormFwdOp(normalized_shape=(8,), target="nope")

    with pytest.raises(UnknownTargetError, match="known targets"):
        op(torch.randn(4, 8, dtype=F16), torch.randn(8, dtype=F16))


def test_a_failed_call_selects_no_target():
    """One rejected call must not aim the instance for the rest of its life."""
    op = RMSNormFwdOp(normalized_shape=(8,))

    with pytest.raises(ValueError):
        op(torch.randn(4, 9, dtype=F16), torch.randn(8, dtype=F16))
    assert op.serving_target is None

    op(torch.randn(4, 8, dtype=F16), torch.randn(8, dtype=F16))
    assert op.serving_target == "torch_cpu"


def test_a_param_the_kernel_does_not_implement_is_refused_by_name_and_value():
    """Every manifest param reaches the builder; one it does not implement raises there."""
    op = RMSNormFwdOp(normalized_shape=(8,), zero_centered=True)

    with pytest.raises(ValueError, match="zero_centered=True"):
        op(torch.randn(4, 8, dtype=F16), torch.randn(8, dtype=F16))
