# source tools/run_env.sh eth|worker|plain  : selects the dispatch for this shell only. plain (110 cores) = the wheel as is.
# The runtime needed for eth (120 cores, 2.6 GB) is not in this repository. Its place is P150A_ETH_DIR (default experiments/eth_dispatch). It also uses its own kernel cache.
ETHD=${P150A_ETH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/experiments/eth_dispatch}
unset KTT_DISPATCH LD_PRELOAD TT_METAL_RUNTIME_ROOT TT_METAL_HOME TT_METAL_CACHE
export TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
if [ "$1" != plain ] && [ ! -e $ETHD/libktt_eth.so ]; then echo "runtime for 120 cores is missing: $ETHD"; return 1; fi
case "$1" in
  plain) ;;
  worker) export KTT_DISPATCH=worker LD_PRELOAD=$ETHD/libktt_eth.so ;;
  eth) export KTT_DISPATCH=eth KTT_ETH_PLANS=${KTT_ETH_PLANS:-1} LD_PRELOAD=$ETHD/libktt_eth.so TT_METAL_RUNTIME_ROOT=$ETHD/root TT_METAL_HOME=$ETHD/root TT_METAL_CACHE=$HOME/.cache/tt-metal-cache-eth ;;
  *) echo "eth|worker|plain"; return 1 ;;
esac
