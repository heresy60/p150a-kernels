#!/bin/bash
# Builds the extension library (_p150a.so) and collects the device kernels in one folder, kernels/, next to it (g++, no cmake). Recompiles only changed files.
# build.sh [output folder]   default: inside the package.
set -e; ROOT=$(cd "$(dirname "$0")/.." && pwd); cd $ROOT; . tools/flags.sh; P=${1:-python/p150a_kernels/backends/kohakutt}; mkdir -p build $P
TI="-isystem $K/torch/include -isystem $K/torch/include/torch/csrc/api/include"
W="-Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter"; pids=(); objs=()
for f in cpp/core/*.cpp cpp/ops/*/*.cpp cpp/bindings/kohakutt/*.cpp; do o=build/$(echo $f | tr '/' '_').o; objs+=($o)
  if [ ! -e $o ] || [ $f -nt $o ] || [ -n "$(find cpp/include cpp/bindings/kohakutt/*.hpp tools/flags.sh -newer $o)" ]; then
    case $f in
      */programs.cpp) X="$INC $KTT $DEF";;                  # device headers + Kohaku-TT
      cpp/bindings/*) X="-I$ROOT/cpp/include $KTT $TI";;   # torch headers + Kohaku-TT
      *) X="$INC $DEF";; esac                              # shared: no Kohaku-TT headers
    nice g++ -std=c++20 -O2 -fPIC $W $X -c $f -o $o & pids+=($!); fi; done
for p in "${pids[@]}"; do wait $p; done
N=$K/kohakutt_native
g++ -shared -o build/_p150a.so "${objs[@]}" $N/_ktt_native.so $N/_tt/lib/_ttnncpp.so $N/_tt/lib/libtt_metal.so $N/_tt/lib/libtt_stl.so \
  -L$K/torch/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$N:$N/_tt/lib:$K/torch/lib -Wl,--allow-shlib-undefined
rm -rf $P/kernels; mkdir $P/kernels; cp cpp/primitives/*.hpp cpp/ops/*/kernels/* $P/kernels/; mv build/_p150a.so $P/_p150a.so
python3 tools/write_build_record.py $P $(cd $K; ls -d kohakutt-*.dist-info torch-*.dist-info)
