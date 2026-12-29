"""add: base output (bf16) + adapter output (fp32) -> bf16 in one device kernel.

The usual y + d.to(bf16) takes two launches: convert the adapter output to bf16, then add. This saves reading and writing a large tensor once.
The sum is rounded to bf16 once, on the card as on the CPU. So the last digit can differ from y + d.to(bf16), which rounds twice."""
import torch

from ..config import SCALAR
from ..runtime import launch as core


def usable(y, d):
    """Can the kernel take this shape: on the card, bf16 + fp32, same shape, last two axes multiples of 32 (no padding inside tiles)."""
    return (y.device.type == "tt" and y.dtype == torch.bfloat16 and d.dtype == torch.float32 and y.shape == d.shape and y.numel() > 0
            and y.dim() >= 2 and y.shape[-1] % 32 == 0 and y.shape[-2] % 32 == 0 and not core.storage_format(y).startswith("bfp"))


def add(y, d):
    """y + d in the wider of the two formats, rounded to that of y. Value only (AddCast has the gradient). What the kernel cannot take is added with the stock operations, to the same value."""
    if usable(y, d):
        return core.launch("add_cast", [core.plain(y), core.plain(d)], [y.numel() // 1024], [y.dim(), *y.shape], [SCALAR[y.dtype]])[0]
    wide = torch.promote_types(y.dtype, d.dtype)
    return (y.to(wide) + d.to(wide)).to(y.dtype)
