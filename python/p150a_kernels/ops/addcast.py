"""add: base output (bf16) + adapter output (fp32) -> bf16 in one device kernel.

The stock path takes two launches: convert the adapter output to bf16, then add. This saves reading and writing a large tensor once.
The kernel adds in fp32 registers and rounds to bf16 once. So the value can differ in the last digit from the stock path (which rounds twice).
On the CPU it is the plain formula y + d.to(y.dtype) (so that test references do not change)."""
import torch

from ..config import SCALAR
from ..runtime import launch as core


def usable(y, d):
    """Can the kernel take this shape: on the card, bf16 + fp32, same shape, last two axes multiples of 32 (no padding inside tiles)."""
    return (y.device.type == "tt" and y.dtype == torch.bfloat16 and d.dtype == torch.float32 and y.shape == d.shape and y.numel() > 0
            and y.dim() >= 2 and y.shape[-1] % 32 == 0 and y.shape[-2] % 32 == 0 and not core.storage_format(y).startswith("bfp"))


def add(y, d):
    """y + d.to(y.dtype). Value only (AddCast has the gradient). What the kernel cannot take is added with the stock operations."""
    if usable(y, d):
        return core.launch("add_cast", [core.plain(y), core.plain(d)], [y.numel() // 1024], [y.dim(), *y.shape], [SCALAR[y.dtype]])[0]
    return y + d.to(y.dtype)
