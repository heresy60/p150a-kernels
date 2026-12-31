# Source this with RT set to the runtime folder of TT-Metal (tools/tt_metal.sh): the environment for the real card without Kohaku-TT.
# A runtime folder and a kernel cache of its own, so that nothing of the installed one changes
C=${P150A_CARD_CACHE:-$HOME/.cache/p150a_kernels/card-v0.81.1}/$(echo $RT | sha256sum | cut -c1-8); mkdir -p $C/root/runtime
for d in tt_metal ttnn runtime/hw; do [ "$(readlink $C/root/$d)" = $RT/$d ] || ln -sfn $RT/$d $C/root/$d; done
if [ -e $RT/runtime/sfpi ]; then ln -sfn $RT/runtime/sfpi $C/root/runtime/sfpi; else ln -sfn ${KOHAKUTT_SFPI:-$HOME/.cache/kohakutt/sfpi} $C/root/runtime/sfpi; fi
export P150A_TEST_CARD=1 TT_METAL_RUNTIME_ROOT=$C/root TT_METAL_HOME=$C/root TT_METAL_CACHE=$C/cache TT_METAL_LOGS_PATH=$C TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-20} TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
unset LD_PRELOAD KTT_DISPATCH TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE
# Fails if somebody uses the card. A program that only reads its temperature opens it for a moment, so it is asked for up to 5 s
card_free() { for _ in $(seq 25); do fuser /dev/tenstorrent/* > /dev/null 2>&1 || return 0; sleep 0.2; done; echo "the card is in use"; return 1; }
