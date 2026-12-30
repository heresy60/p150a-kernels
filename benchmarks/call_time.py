"""Host time of one kernel call: what the checks, the plan and the queueing cost before the card starts. python call_time.py [CALLS]
Uses a retile of one tile, the smallest call there is. Run it with PYTHONPATH naming each of two builds in turns (A B B A) to compare them."""
import os
import statistics
import sys
import time

import kohakutt
import torch

import p150a_kernels
from p150a_kernels.ops.retile import retile

calls, dev = int(sys.argv[1]) if len(sys.argv) > 1 else 2000, kohakutt.device(0)
x = torch.ones(1, 32, 32).bfloat16().to(dev)
for _ in range(50):
    retile(x, [32, 32], torch.float32)
kohakutt.synchronize()
times = []
for i in range(calls):
    start = time.perf_counter_ns()
    y = retile(x, [32, 32], torch.float32)
    times.append(time.perf_counter_ns() - start)
    if i % 50 == 49:
        kohakutt.synchronize()  # the queue must not fill up
times = [t / 1000 for t in times]
q = statistics.quantiles(times, n=10)
print(f"{os.path.dirname(p150a_kernels.__file__)} calls {calls} median {statistics.median(times):.2f} us, 10% {q[0]:.2f}, 90% {q[-1]:.2f}")
