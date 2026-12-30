#!/bin/bash
# Copies consumer/ out of the repository, builds it with the installed folder and TT-Metal alone, and runs it.   run.sh sim|card|build
# P150A_TT_METAL: wheel (default), or the folder that tools/fetch_tt_metal.sh prints. build only builds
set -e; ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd $ROOT; WHERE=$1; M=${P150A_TT_METAL:-wheel}; . tools/flags.sh; . tools/tt_metal.sh $M
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; cp tests/cpp/consumer/main.cpp "$T/"; tools/install.sh $M "$T/p150a" > /dev/null
# With the official packages this is all that a project needs, docs/architecture.md says the same. The wheel has no headers, so there it takes those of tools/fetch_headers.sh
OPT="-isystem $M/usr/include -isystem $DEPS/json/include -DFMT_HEADER_ONLY=1 -DSPDLOG_FMT_EXTERNAL"; [ $M = wheel ] && OPT="${INC//-I$ROOT\/cpp\/include/} $DEF"
cd "$T"; nice g++ -std=c++20 -O1 -Wall -Ip150a/include $OPT main.cpp -o consumer -Lp150a/lib -lp150a_kernels $LIB/_ttnncpp.so $LIB/libtt_metal.so $LIB/libtt_stl.so -Wl,-rpath,'$ORIGIN/p150a/lib':$LIB -Wl,--allow-shlib-undefined
echo "built outside the repository, against $LIB"; cd $ROOT
case $WHERE in build) exit 0;; sim) . tests/ttsim/env.sh;; card) . tests/cpp/card_env.sh; fuser /dev/tenstorrent/* > /dev/null 2>&1 && { echo "the card is in use"; exit 1; };; *) echo "sim, card or build"; exit 2;; esac
words="_ktt_native torch libpython $ROOT"; [ $M = wheel ] || words="$words kohaku ktt python"  # the TT-NN of the wheel lies in a folder of Python
cd "$T"; timeout -s TERM 100 ./consumer $words
