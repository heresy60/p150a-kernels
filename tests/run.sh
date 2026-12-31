#!/bin/bash
# All tests of this repository at once: tests/run.sh cpu | cpp | card [log folder]. Exit code 1 if anything fails.
# cpp: the common library without Kohaku-TT, torch and Python, once without a device and then on ttsim, Tenstorrent's simulator (tests/ttsim/run.sh fetches it). card runs these tests too.
# card runs one at a time (a few minutes, the first time longer because the device kernels are compiled). Tests that need a model are not in this repository.
R=$(cd "$(dirname "$0")/.." && pwd); cd $R; L=${2:-runs/tests/$(date +%Y%m%d_%H%M%S)}; mkdir -p $L; bad=0; . tools/python.sh
judge() { # name exit-code
  if [ $2 = 0 ] && ! grep -qE "failed ([1-9]|\[[^]])|^FAIL|not refused" $L/$1.log; then echo "PASS $1 | $( (grep '^checks' $L/$1.log || tail -1 $L/$1.log) | tail -1 | cut -c1-140)"; else echo "FAIL $1 (exit $2) $L/$1.log"; bad=1; fi; }
if [ "$1" = cpu ]; then
  for t in cpu/reference_numpy cpu/cpu_topology cpu/cpu_rings cpu/cpu_tuning cpu/cpu_auto cpu/cpu_layout cpu/cpu_precision cpu/cpu_elementwise cpu/cpu_attention cpu/cpu_norm_rotate cpu/cpu_lokr_args cpu/cpu_lokr_sizes cpu/cpu_lora_down cpu/cpu_lora_up cpu/cpu_scale cpu/cpu_ranks cpu/cpu_reuse cpu/cpu_requests backends/cpu_registry; do $PY -B tests/$t.py > $L/$(basename $t).log 2>&1 & p[${#p[@]}]="$! $(basename $t)"; done
  $PY -B tests/regression/bitcompare.py --selftest > $L/bitcompare.log 2>&1 & p[${#p[@]}]="$! bitcompare"
  for v in "${p[@]}"; do set -- $v; wait $1; judge $2 $?; done; exit $bad; fi
plain=(runner layers queue blocks); [ -d runs/replay ] && plain+=(replay) || echo "SKIP replay: record it on the card first, tests/cpp/record_calls.py runs/replay"
if [ "$1" = cpp ]; then
  tools/build_common.sh ${P150A_TT_METAL:-wheel} > $L/build.log || { tail -5 $L/build.log; exit 1; }  # once, before the tests that link it
  go() { local n=$1; shift; "$@" > $L/$n.log 2>&1 & p[${#p[@]}]="$! $n"; }
  go plan tests/cpp/run.sh host plan; CXXFLAGS=-O0 go plan_unoptimised tests/cpp/run.sh host plan; go consumer_sim tests/cpp/consumer/run.sh sim; for t in ${plain[@]}; do go ${t}_sim tests/cpp/run.sh sim $t; done
  for v in "${p[@]}"; do set -- $v; wait $1; judge $2 $?; done; exit $bad; fi
[ "$1" = card ] || { echo "cpu | cpp | card"; exit 2; }
export KTT_NORM_DYNAMIC=${KTT_NORM_DYNAMIC:-0}  # the setting the README recommends: without it the stock norm, with which some tests compare, sometimes returns a wrong row
export PYTHONPATH=$R/python P150A_LOKR_FILE=$(realpath -m $L)/lokr_sizes.json; M=${P150A_DISPATCH:-plain}
one() { local n=$1 t=$2; shift 2; tools/card_run.sh $M $t $L/$n.log "$@"; judge $n $?; }
one gemm 90 tests/card/card_gemm.py
one fused 90 tests/card/card_fused.py 1088
one lokr_add 120 tests/card/card_lokr_add.py 32,1120
FACTOR=16 one fused_f16 90 tests/card/card_fused.py 1088
FACTOR=16 one lokr_add_f16 120 tests/card/card_lokr_add.py 32,1120
one lokr_sizes 120 tests/card/card_lokr_sizes.py 1088,4160 8,8,768,768 8,8,2048,768 8,8,1728,576 8,8,1024,384t 16,16,384,1024
one elementwise 180 tests/card/card_elementwise.py
one tiles 60 tests/card/card_tiles.py
one rotate 60 tests/card/card_rotate.py
one residual_rounding 90 tests/card/card_residual_rounding.py
one scale_bwd 90 tests/card/card_scale_bwd.py
one small 60 tests/card/card_small.py
one situ 90 tests/card/card_situ.py
one attention 90 tests/card/card_attention.py
one norm_rotate 90 tests/card/card_norm_rotate.py
one norm_rotate_dsl 90 tests/card/card_norm_rotate_dsl.py
one lora 120 tests/card/card_lora.py 1088
one lora_down 120 tests/card/card_lora_down.py 1088
one scale 120 tests/card/card_scale.py 1088
one ranks 120 tests/card/card_ranks.py 1088
one reuse 120 tests/card/card_reuse.py 1088
one cache_args 60 tests/card/card_cache_args.py
one refuse 60 tests/card/card_refuse.py
one fidelity 150 tests/card/card_fidelity.py
KTT_FIDELITY=HiFi4 one gemm_hifi4 90 tests/card/card_gemm.py
KTT_FIDELITY=HiFi4 one ranks_hifi4 120 tests/card/card_ranks.py 1088 16,32,64
KTT_FIDELITY=HiFi4 one lokr_sizes_hifi4 150 tests/card/card_lokr_sizes.py 1088,4160 8,8,768,768 8,8,2048,768 16,16,384,384 16,16,384,1024
one selftest_strict 90 -m p150a_kernels selftest --mode strict --out $L
one selftest_auto 90 -m p150a_kernels selftest --mode auto --out $L
T=$(mktemp -d); cp -r python/p150a_kernels "$T/"; unset PYTHONPATH   # Only the package, copied outside the repository: compiles the device kernels from a new path and calls the same program again
one outside 120 $R/tests/external_consumer/run.py "$T"; rm -rf "$T"
# The same card without Kohaku-TT, torch and Python
for t in ${plain[@]}; do LIMIT=300 tests/cpp/run.sh card $t > $L/cpp_$t.log 2>&1; judge cpp_$t $?; done
tests/cpp/consumer/run.sh card > $L/cpp_consumer.log 2>&1; judge cpp_consumer $?
exit $bad
