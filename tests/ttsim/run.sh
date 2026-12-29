#!/bin/bash
# Builds placement.cpp and runs it on ttsim, Tenstorrent's simulator. Never opens a real card.   tests/ttsim/run.sh [folder with libp150a_kernels.so and kernels/]
# Needs tools/fetch_headers.sh and tools/build.sh. Fetches the simulator once (0.25 MB), in the version that TT-Metal v0.81.1 names in tt_metal/ttsim-version.
set -e; ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd $ROOT; . tools/flags.sh
P=$(realpath ${1:-python/p150a_kernels/backends/kohakutt}); N=$K/kohakutt_native/_tt; V=v1.12.1 SUM=30483f6bf83fb07c77ffb2c63a246c4b2303b2374e5a7177de9cd89fea43a486
S=${P150A_TTSIM:-$HOME/.cache/p150a_kernels/ttsim-$V}; mkdir -p $S/root/runtime build
if [ ! -e $S/libttsim_bh.so ]; then
  curl -sfL -o $S/part https://github.com/tenstorrent/ttsim/releases/download/$V/libttsim_bh.so; echo "$SUM  $S/part" | sha256sum -c --quiet; mv $S/part $S/libttsim_bh.so; fi
cp $N/root/tt_metal/soc_descriptors/blackhole_140_arch.yaml $S/soc_descriptor.yaml  # TT-Metal looks for it next to the simulator
# A runtime folder and a kernel cache of its own, so that nothing of the installed one changes
for d in tt_metal ttnn runtime/hw; do ln -sfn $N/root/$d $S/root/$d; done; ln -sfn ${KOHAKUTT_SFPI:-$HOME/.cache/kohakutt/sfpi} $S/root/runtime/sfpi
nice g++ -std=c++20 -O1 -w $INC $DEF tests/ttsim/placement.cpp -o build/placement $P/libp150a_kernels.so $N/lib/_ttnncpp.so $N/lib/libtt_metal.so $N/lib/libtt_stl.so -Wl,-rpath,$P:$N/lib -Wl,--allow-shlib-undefined
export TT_METAL_SIMULATOR=$S/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_RUNTIME_ROOT=$S/root TT_METAL_HOME=$S/root TT_METAL_CACHE=$S/cache TT_METAL_LOGS_PATH=$S TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
unset LD_PRELOAD KTT_DISPATCH; build/placement $P/kernels $(sed -n "s/^BUDGET = \([0-9]*\).*/\1/p" python/p150a_kernels/config.py)
