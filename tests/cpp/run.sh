#!/bin/bash
# C++ tests of the common library. They link it, TT-NN and TT-Metal, and nothing of Kohaku-TT, torch or Python.
# P150A_TT_METAL: wheel (default), or the folder that tools/fetch_tt_metal.sh prints
# run.sh host NAME...   without a device
# run.sh sim NAME...    on ttsim, Tenstorrent's simulator. Never opens a real card. A test that does not end is ended after LIMIT seconds (600), as without a device
# run.sh card NAME...   on the real card, if nobody uses it. Ends the test with TERM as soon as the log shows a hang, and leaves the card as it is
set -e; ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd $ROOT; WHERE=$1; shift; M=${P150A_TT_METAL:-wheel}; . tools/flags.sh; . tools/tt_metal.sh $M
LOG=$(tools/build_common.sh $M) || { echo "$LOG"; exit 1; }; O=$(tail -1 <<< "$LOG"); mkdir -p $O/tests
case $WHERE in host) ;; sim) . tests/ttsim/env.sh;;
  card) . tests/cpp/card_env.sh;; *) echo "host, sim or card"; exit 2;; esac
for t in "$@"; do b=$O/tests/$t
  if [ ! -e $b ] || [ -n "$(find tests/cpp/$t.cpp tests/cpp/*.hpp cpp/include -newer $b)" ]; then
    nice g++ -std=c++20 ${CXXFLAGS:--O1} -Wall $INC $DEF tests/cpp/$t.cpp -o $b $O/libp150a_kernels.so $LIB/_ttnncpp.so $LIB/libtt_metal.so $LIB/libtt_stl.so -Wl,-rpath,$O:$LIB -Wl,--allow-shlib-undefined; fi
  if [ $WHERE != card ]; then timeout -s TERM ${LIMIT:-600} $b || { E=$?; echo "$t exit $E"; exit $E; }; continue; fi
  fuser /dev/tenstorrent/* > /dev/null 2>&1 && { echo "the card is in use"; exit 1; }
  timeout -s TERM ${LIMIT:-300} $b > $O/tests/$t.log 2>&1 & P=$!
  while kill -0 $P 2> /dev/null; do
    if grep -qE 'TT_FATAL|is hung|board should be reset' $O/tests/$t.log; then echo "fatal error, stopping"; kill -TERM $P; break; fi; sleep 0.2; done
  E=0; wait $P || E=$?; cat $O/tests/$t.log; [ $E = 0 ] || { echo "$t exit $E, log $O/tests/$t.log"; exit $E; }; done
