#!/bin/bash
# Builds two libraries and collects the device kernels in one folder, kernels/, next to them (g++, no cmake). Recompiles only changed files, and everything after a change to a header.
#   libp150a_kernels.so  the common library: cpp/core and cpp/ops, made by tools/build_common.sh. Uses TT-Metal and TT-NN only
#   _p150a.so            the Kohaku-TT binding: cpp/bindings/kohakutt. Registers the torch operations and the programs
# build.sh [output folder]   default: inside the package.
set -e; ROOT=$(cd "$(dirname "$0")/.." && pwd); cd $ROOT; . tools/python.sh; export KTT_SITE=$(site); . tools/flags.sh; P=${1:-python/p150a_kernels/backends/kohakutt}; K=$KTT_SITE; N=$K/kohakutt_native
KTT="-I$N/include"; TI="-isystem $K/torch/include -isystem $K/torch/include/torch/csrc/api/include"
CC="g++ -std=c++20 -O2 -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter"
B=build/binding-$(echo "$CC|$INC|$DEF|$KTT|$TI|$(g++ -dumpfullversion)" | sha256sum | cut -c1-12); mkdir -p $B $P
tools/build_common.sh wheel > $B/common.log 2>&1 & common=$!; pids=(); objects=()
for f in cpp/bindings/kohakutt/*.cpp; do o=$B/$(basename $f).o; objects+=($o)
  if [ ! -e $o ] || [ $f -nt $o ] || [ -n "$(find cpp -name '*.hpp' -newer $o)" ]; then
    case $f in
      */programs.cpp) X="$INC $KTT $DEF";;              # device headers + Kohaku-TT
      *) X="-I$ROOT/cpp/include $KTT $TI";; esac        # torch headers + Kohaku-TT
    nice $CC $X -c $f -o $o & pids+=($!); fi; done
for p in "${pids[@]}"; do wait $p; done
wait $common || { cat $B/common.log; exit 1; }; grep -i warning $B/common.log || true; O=$(tail -1 $B/common.log)
g++ -shared -o $B/_p150a.so "${objects[@]}" $O/libp150a_kernels.so $N/_ktt_native.so $N/_tt/lib/_ttnncpp.so $N/_tt/lib/libtt_metal.so $N/_tt/lib/libtt_stl.so \
  -L$K/torch/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,'$ORIGIN':$N:$N/_tt/lib:$K/torch/lib -Wl,--allow-shlib-undefined
rm -rf $P/kernels; cp -r $O/kernels $P/; cp $O/libp150a_kernels.so $P/.new.so; mv $P/.new.so $P/libp150a_kernels.so; mv $B/_p150a.so $P/
python3 tools/write_build_record.py $P $(cd $K; ls -d kohakutt-*.dist-info torch-*.dist-info)
