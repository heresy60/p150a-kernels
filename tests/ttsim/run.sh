#!/bin/bash
# Builds placement.cpp and runs it on ttsim, Tenstorrent's simulator (env.sh). Never opens a real card.   tests/ttsim/run.sh [folder with libp150a_kernels.so and kernels/]
# Needs tools/fetch_headers.sh and tools/build.sh.
set -e; ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd $ROOT; . tools/flags.sh; . tools/python.sh; K=$(site)
P=$(realpath ${1:-python/p150a_kernels/backends/kohakutt}); N=$K/kohakutt_native/_tt RT=$K/kohakutt_native/_tt/root; mkdir -p build; . tests/ttsim/env.sh
nice g++ -std=c++20 -O1 -w $INC $DEF tests/ttsim/placement.cpp -o build/placement $P/libp150a_kernels.so $N/lib/_ttnncpp.so $N/lib/libtt_metal.so $N/lib/libtt_stl.so -Wl,-rpath,$P:$N/lib -Wl,--allow-shlib-undefined
build/placement $(sed -n "s/^BUDGET = \([0-9]*\).*/\1/p" python/p150a_kernels/config.py)
