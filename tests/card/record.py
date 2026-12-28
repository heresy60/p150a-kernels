"""What the programs on the card really ran in, from stats(): the first number of a configuration is its fidelity."""
import p150a_kernels as pk
from p150a_kernels.config import FIDELITY

NAMES = {v: k for k, v in FIDELITY.items()}
KERNELS = ("gemm", "mix", "contract", "lora_up_bwd", "lokr_fused", "attention_ring_bwd")


def ran():
    """{(program, fidelity)} since the last call."""
    names = (s["program"].removeprefix("p150a::").split(",", 1) for s in pk.stats() if s["calls"])
    found = {(op, NAMES[int(spec.split(",")[0])]) for op, spec in names if op in KERNELS}
    pk.reset_stats()
    return found
