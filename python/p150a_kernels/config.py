"""Values that change with the card generation, and the shared exception. The first file to look at when adding the next generation.

Grid size and worker coordinates are not kept here but read from the device. Layouts measured per grid are in configs/hardware/<HARDWARE>/."""
import torch

HARDWARE = "blackhole"  # folder to read under configs/hardware/
BYTES = {torch.bfloat16: 2048, torch.float32: 4096}  # bytes of one stored tile
BFP8_BYTES = 1088
SCALAR = {torch.bfloat16: 15, torch.float32: 6}  # at::ScalarType numbers
FIDELITY = {"LoFi": 0, "HiFi2": 1, "HiFi3": 2, "HiFi4": 3}
TESTED = {  # the fidelities in which tests/card compares each group of kernels with fp64 and the stock operations. Any other one is refused
    "gemm": ("HiFi2", "HiFi3", "HiFi4"),
    "lora": ("HiFi2", "HiFi4"),
    "lokr": ("HiFi2", "HiFi4"),
    "attention": ("HiFi2", "HiFi3"),
    "precise attention": ("HiFi4",),
}
BUDGET = 1343488  # bytes per core for the circular buffers of one program (still fits with Ethernet dispatch). Every plan is made with it, before the program is queued and when it is built


class Unsupported(ValueError):
    """The dedicated kernel cannot take this shape or format (raised as is in strict mode; auto mode uses the stock operation)."""
