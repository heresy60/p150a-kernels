"""Values that change with the card generation, and the shared exception. The first file to look at when adding the next generation.

Grid size, worker coordinates and free L1 are not kept here but read from the device. Layouts measured per grid are in configs/hardware/<HARDWARE>/."""
import torch

HARDWARE = "blackhole"  # folder to read under configs/hardware/
BYTES = {torch.bfloat16: 2048, torch.float32: 4096}  # bytes of one stored tile
BFP8_BYTES = 1088
SCALAR = {torch.bfloat16: 15, torch.float32: 6}  # at::ScalarType numbers
FIDELITY = {"LoFi": 0, "HiFi2": 1, "HiFi3": 2, "HiFi4": 3}
BUDGET = 1343488  # circular buffer budget per core (bytes; still fits with Ethernet dispatch)


class Unsupported(ValueError):
    """The dedicated kernel cannot take this shape or format (raised as is in strict mode; auto mode uses the stock operation)."""
