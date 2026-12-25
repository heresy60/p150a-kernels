"""Writes the FPU bf16 addition t + 1 for every bf16 value to a file (to find the rounding rule for the combined way on the CPU). python dump_plus_one.py FILE.pt"""
import os
import sys

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
import kohakutt
import torch

dev, bf = kohakutt.device(0), torch.bfloat16
every = torch.arange(65536).to(torch.int32).sub(32768).to(torch.int16).view(bf).reshape(1, 256, 256).contiguous()
t = every.to(dev)
torch.save({"t": every, "plus_one": (t + 1).cpu(), "one_minus": (1 - t).cpu(), "neg": (-t).cpu()}, sys.argv[1])
print("saved", sys.argv[1], kohakutt.fallback_counts() or {})
