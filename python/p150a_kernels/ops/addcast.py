"""add: base output (bf16) + adapter output (fp32) -> bf16 in one device kernel.

The usual y + d.to(bf16) takes two launches: convert the adapter output to bf16, then add. This saves reading and writing a large tensor once.
The sum is rounded to bf16 once, on the card as on the CPU. So the last digit can differ from y + d.to(bf16), which rounds twice."""
import torch

from ..runtime import launch as core


def add(y, d):
    """y + d in the wider of the two formats, rounded to that of y. Value only (AddCast has the gradient). What the kernel cannot take is added with the stock operations, to the same value."""
    if core.on_card(y):
        try:
            return core.call("add_cast", y, d)[0]
        except core.Unsupported:
            pass
    wide = torch.promote_types(y.dtype, d.dtype)
    return (y.to(wide) + d.to(wide)).to(y.dtype)
