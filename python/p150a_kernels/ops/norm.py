"""RMSNorm straight from bf16. Not a new kernel but the stock device operation: it computes the statistics and the product in fp32 internally, so the input does not need an fp32 copy first."""
import torch

from ..config import Unsupported
from ..runtime import auto


def rms_norm(x, weight, eps):
    """Same value as F.rms_norm(x.float(), last axis, weight, eps).to(bf16). x bf16, weight fp32. Compares bits once per shape and raises Unsupported if they differ.
    The backward is the stock one. dX rounds at one different place, so its last digits can differ slightly; the error against fp64 is the same (tests/card/card_reuse.py)."""
    if x.device.type != "tt" or x.dtype != torch.bfloat16 or weight.dtype != torch.float32:
        raise Unsupported("only bf16 x and fp32 weight on the card")
    norm = lambda v: torch.nn.functional.rms_norm(v, (x.shape[-1],), weight=weight, eps=eps)
    with torch.no_grad():
        same = auto.pick("rms_norm", (x.numel() // x.shape[-1], x.shape[-1]), lambda: norm(x.float()).to(x.dtype), lambda _: norm(x), (0,))
    if same is None:
        raise Unsupported("bits differ from the stock result")
    return norm(x)
