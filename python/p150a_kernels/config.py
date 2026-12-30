"""Values of the stored formats, and the shared exception. What changes with the card generation is in the C++ library: the L1 budget of a chip (budget_for in cpp/include/p150a/types.hpp), the fidelities each kernel
was tested in (cpp/core/checks.cpp) and the measured layouts, which its build reads from configs/hardware/<chip>/. The chip and its grid are read from the device."""
import torch

BYTES = {torch.bfloat16: 2048, torch.float32: 4096}  # bytes of one stored tile
BFP8_BYTES = 1088
FIDELITY = {"LoFi": 0, "HiFi2": 1, "HiFi3": 2, "HiFi4": 3}


class Unsupported(ValueError):
    """The dedicated kernel cannot take this shape or format (raised as is in strict mode; auto mode uses the stock operation)."""
