"""GEMM: the kernel, and the builder that constructs it.

One builder per ``(op, target)``, and the target serves the whole op. Which of its in-tree
kernels ``GEMMFwdOp`` would have picked — it declares several in ``kernel_types`` — is not
passed to a backend, so a builder that cares reads the shapes off its
:class:`~tileops.backend.TensorSpec` arguments and decides for itself. This one does not
care: ``torch.matmul`` serves the plain product under every layout, and the builder refuses
a bias, an ``out_dtype`` or an ``activation``.

Registration happens in ``ops/__init__.py``, under the name the manifest gives the op —
``GEMMFwdOp``. Any other spelling makes ``register_kernel_builder`` raise ``BackendError``,
and TileOPs skips the whole backend with a warning.
"""

import torch

__all__ = ["CpuGemm", "build_gemm"]


class CpuGemm:
    """``d = a @ b``, with either operand optionally transposed first.

    Args:
        trans_a: Transpose *a* before multiplying.
        trans_b: Transpose *b* before multiplying.
        dtype: Storage dtype. The accumulation runs in float32.
    """

    def __init__(self, trans_a: bool, trans_b: bool, dtype: torch.dtype) -> None:
        self.trans_a = bool(trans_a)
        self.trans_b = bool(trans_b)
        self.dtype = dtype
        self.tuned = False

    @property
    def config(self) -> dict:
        """The compile-time choices this kernel was built with, for ``op.kernel_config()``."""
        return {"trans_a": self.trans_a, "trans_b": self.trans_b}

    def request_tune(self) -> None:
        """Tune this kernel on the current device; idempotent. PyTorch has nothing to search."""
        self.tuned = True

    def __call__(self, a: torch.Tensor, b: torch.Tensor, bias: None) -> torch.Tensor:
        # The op layer passes every input slot; the builder refused a call with a bias.
        lhs = a.float().t() if self.trans_a else a.float()
        rhs = b.float().t() if self.trans_b else b.float()
        return (lhs @ rhs).to(self.dtype)

    def __repr__(self) -> str:
        return f"CpuGemm(trans_a={self.trans_a}, trans_b={self.trans_b}, dtype={self.dtype})"


def build_gemm(a, b, bias, *, trans_a, trans_b, out_dtype, activation):
    """Build the kernel for one GEMM call shape.

    Same rule as every builder: the signature is the op's manifest signature. ``m``, ``n``
    and ``k`` are readable from ``a.shape`` and ``b.shape`` if a backend wants to
    specialize on them. This one does not: it returns the same kind of ``CpuGemm`` for every
    shape. TileOPs still calls it once per memo key — the device, the inputs' descriptions,
    the manifest params and the builder — and keeps each kernel it returns under that key.

    Args:
        a: Left operand.
        b: Right operand.
        bias: The optional bias, ``None`` when the call omits it. Only ``None`` is
            implemented.
        trans_a: Whether *a* is transposed, per the manifest param of that name.
        trans_b: Whether *b* is transposed.
        out_dtype: The result dtype, ``None`` for the operands' dtype. Only ``None`` is
            implemented.
        activation: The fused epilogue, ``None`` for the plain product. Only ``None`` is
            implemented.

    Returns:
        Something callable with the three input slots described above.

    Raises:
        ValueError: The call has a bias, an ``out_dtype`` or an ``activation``.
    """
    if bias is not None or out_dtype is not None or activation is not None:
        raise ValueError(
            f"torch_cpu gemm implements the plain product only, got bias={bias}, "
            f"out_dtype={out_dtype}, activation={activation}"
        )
    return CpuGemm(trans_a, trans_b, a.dtype)
