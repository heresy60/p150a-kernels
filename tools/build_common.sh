#!/bin/bash
# Builds the common library, libp150a_kernels.so (cpp/core and cpp/ops), and puts the device kernels next to it in kernels/. Plain g++, no cmake.
# It uses TT-Metal and TT-NN only. With -z defs the link fails if this code needs anything of Kohaku-TT or torch.
# build_common.sh wheel    links to the TT-NN inside the wheel of Kohaku-TT
# build_common.sh FOLDER   links to the official packages of TT-Metal, unpacked by tools/fetch_tt_metal.sh
# One build at a time per folder (flock), so tests can ask for the library side by side.
# The last line of the output is the folder with the result. Every set of headers, options and libraries has a folder of its own, so object files of two TT-Metal installations never mix.
set -e; ROOT=$(cd "$(dirname "$0")/.." && pwd); cd $ROOT; . tools/flags.sh
. tools/tt_metal.sh "${1:?wheel or a folder}"
CC="g++ -std=c++20 ${CXXFLAGS:--O2} -fPIC -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter $INC $DEF"
O=build/common-$(echo "$CC|$LIB|$(g++ -dumpfullversion)" | sha256sum | cut -c1-12); mkdir -p $O/obj; exec 9> $O/lock; flock 9; pids=(); objects=()
for f in cpp/core/*.cpp cpp/ops/*/*.cpp; do o=$O/obj/$(echo $f | tr '/' '_').o; objects+=($o)
  if [ ! -e $o ] || [ $f -nt $o ] || [ -n "$(find cpp -name '*.hpp' -newer $o)" ]; then echo "compile $f"; nice $CC -c $f -o $o & pids+=($!); fi; done
for p in "${pids[@]}"; do wait $p; done
# The command itself is kept: the object file of a deleted source is not newer, and neither is another option
LINK=(g++ -shared -o $O/new.so -Wl,-soname,libp150a_kernels.so "${objects[@]}" $LIB/_ttnncpp.so $LIB/libtt_metal.so $LIB/libtt_stl.so -Wl,-rpath,$LIB -Wl,-z,defs -Wl,--allow-shlib-undefined)
if [ ! -e $O/libp150a_kernels.so ] || [ "${LINK[*]}" != "$(cat $O/link 2> /dev/null)" ] || [ -n "$(find "${objects[@]}" -newer $O/libp150a_kernels.so)" ]; then
  "${LINK[@]}"; mv $O/new.so $O/libp150a_kernels.so; echo "${LINK[*]}" > $O/link; fi
# Replaced only if they changed: a test may be reading them
rm -rf $O/fresh; mkdir $O/fresh; cp cpp/primitives/*.hpp cpp/ops/*/kernels/* $O/fresh/
if diff -rq $O/fresh $O/kernels > /dev/null 2>&1; then rm -r $O/fresh; else rm -rf $O/kernels; mv $O/fresh $O/kernels; fi
echo $ROOT/$O
