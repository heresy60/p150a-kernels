"""Values that were fitted to the stock operations of Kohaku-TT. The kernels do not need them to calculate. They say where a kernel gives the same bits as the stock operation, and what was found for some sizes by hand.

Another backend needs its own answers, or none: other_bits can always return None, and lokr_by_hand too, then every LoKr size is checked by itself (autograd/lokr_sizes.py)."""

import math

CHECKED = {"version": "0.1.0", "tt-metal": "v0.81.1", "chip": "blackhole"}  # what the LoKr sizes below were checked with

# Way per formula. 0 calls the device functions of the stock operations in turn. 1 computes the same values in one SFPU function. Both are bit-identical to the stock version on the card, except way 1 of gated_add; the faster one is listed (tests/card/card_elementwise.py)
ELEMENTWISE_WAY = {"silu_bwd": 1, "swiglu": 0, "swiglu_bwd": 1, "gate": 0, "gate_bwd": 0, "gated_add": 0, "modulate": 1}
ROW_ADD_TILES = 512  # Size from which Kohaku-TT runs [.., T, C] + [1, C] in its own kernel (kMinTiles of ktt_binary). Below it the stock version adds on the FPU and the last digit differs


def other_bits(op, rows, columns, grid):
    """Why modulate or scale_bwd gives other bits than the stock operations for this size in tiles, or None. The result of the kernel is as accurate there (tests/card/card_small.py). grid: a function, because asking opens the device."""
    if rows * columns < ROW_ADD_TILES:
        return f"for small tensors the stock version uses a different {'addition' if op == 'modulate' else 'product'}"
    if op == "scale_bwd" and 2 * columns <= math.prod(grid()):  # seen on the card: 48 columns are cut in two, 112 are not
        return "too few columns: the stock sum cuts each column into pieces for several cores and adds in another order"
    return None


HAND = {(768, 768), (768, 192), (768, 2048), (2048, 768)}  # (S, R) of Krea 2 with an 8 x 8 w1, checked by hand on 11x10 and 12x10 in HiFi2


def _kb(k, tokens):
    """K accumulation block that is bit-identical to the stock TT-NN mm in fp32, for the widths of Krea 2 with factor 8."""
    return {768: 12, 192: 3, 2048: 1 if tokens == 32 else 8}[k]


def lokr_by_hand(p, q, s, r, turned, tokens, fidelity, grid):
    """The fields of autograd/lokr_sizes.Plan for a size that was checked by hand, or None."""
    if (p, q) != (8, 8) or (s, r) not in HAND or fidelity != "HiFi2":
        return None
    idle = grid == (11, 10) and s == 768 and r <= 768 and not turned  # measured on this grid only
    return {"kb": _kb(s, tokens), "kb_back": _kb(r, tokens), "fused": s >= r, "supply": 1 if idle else -1}
