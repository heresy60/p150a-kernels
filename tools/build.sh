#!/bin/bash
# Builds two libraries and collects the device kernels in one folder, kernels/, next to them (g++, no cmake). Recompiles only changed files, and everything after a change to a header.
#   libp150a_kernels.so  the common library: cpp/core and cpp/ops. Uses TT-Metal and TT-NN only. With -z defs the link fails if this code needs anything of Kohaku-TT or torch
#   _p150a.so            the Kohaku-TT binding: cpp/bindings/kohakutt. Registers the torch operations and the programs
# build.sh [output folder]   default: inside the package.
set -e; ROOT=$(cd "$(dirname "$0")/.." && pwd); cd $ROOT; . tools/flags.sh; P=${1:-python/p150a_kernels/backends/kohakutt}; mkdir -p build $P
TI="-isystem $K/torch/include -isystem $K/torch/include/torch/csrc/api/include"
W="-Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter"; pids=(); common=(); binding=()
for f in cpp/core/*.cpp cpp/ops/*/*.cpp cpp/bindings/kohakutt/*.cpp; do o=build/$(echo $f | tr '/' '_').o; case $f in cpp/bindings/*) binding+=($o);; *) common+=($o);; esac
  if [ ! -e $o ] || [ $f -nt $o ] || [ -n "$(find cpp tools/flags.sh \( -name '*.hpp' -o -name flags.sh \) -newer $o)" ]; then
    case $f in
      */programs.cpp) X="$INC $KTT $DEF";;                  # device headers + Kohaku-TT
      cpp/bindings/*) X="-I$ROOT/cpp/include $KTT $TI";;   # torch headers + Kohaku-TT
      *) X="$INC $DEF";; esac                              # common: no Kohaku-TT or torch headers
    nice g++ -std=c++20 -O2 -fPIC $W $X -c $f -o $o & pids+=($!); fi; done
for p in "${pids[@]}"; do wait $p; done
N=$K/kohakutt_native; TT="$N/_tt/lib/_ttnncpp.so $N/_tt/lib/libtt_metal.so $N/_tt/lib/libtt_stl.so"  # TT-NN and TT-Metal as the wheel ships them
g++ -shared -o build/libp150a_kernels.so -Wl,-soname,libp150a_kernels.so "${common[@]}" $TT -Wl,-rpath,$N/_tt/lib -Wl,-z,defs -Wl,--allow-shlib-undefined
g++ -shared -o build/_p150a.so "${binding[@]}" build/libp150a_kernels.so $N/_ktt_native.so $TT \
  -L$K/torch/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,'$ORIGIN':$N:$N/_tt/lib:$K/torch/lib -Wl,--allow-shlib-undefined
rm -rf $P/kernels; mkdir $P/kernels; cp cpp/primitives/*.hpp cpp/ops/*/kernels/* $P/kernels/; mv build/libp150a_kernels.so build/_p150a.so $P/
python3 tools/write_build_record.py $P $(cd $K; ls -d kohakutt-*.dist-info torch-*.dist-info)
