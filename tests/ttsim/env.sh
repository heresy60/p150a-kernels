# Source this with RT set to the runtime folder of TT-Metal (tools/tt_metal.sh): the environment of ttsim, Tenstorrent's simulator. Never opens a real card.
# Fetches the simulator once (0.25 MB), in the version that TT-Metal v0.81.1 names in tt_metal/ttsim-version.
V=v1.12.1 SUM=30483f6bf83fb07c77ffb2c63a246c4b2303b2374e5a7177de9cd89fea43a486
SIM=${P150A_TTSIM:-$HOME/.cache/p150a_kernels/ttsim-$V}; OWN=$SIM/$(echo $RT | sha256sum | cut -c1-8); mkdir -p $OWN/root/runtime
if [ ! -e $SIM/libttsim_bh.so ]; then
  P=$(mktemp $SIM/part.XXXXXX); curl -sfL -o $P https://github.com/tenstorrent/ttsim/releases/download/$V/libttsim_bh.so; echo "$SUM  $P" | sha256sum -c --quiet; chmod 644 $P; mv $P $SIM/libttsim_bh.so; fi  # several tests may do this at once
# Changed only if they differ: another test may be reading them
F=$RT/tt_metal/soc_descriptors/blackhole_140_arch.yaml; cmp -s $F $SIM/soc_descriptor.yaml || { P=$(mktemp $SIM/yaml.XXXXXX); cp $F $P; mv $P $SIM/soc_descriptor.yaml; }  # TT-Metal looks for it next to the simulator
link() { [ "$(readlink $2)" = "$1" ] || ln -sfn "$1" $2; }
# A runtime folder and a kernel cache of its own, so that nothing of the installed one changes
for d in tt_metal ttnn runtime/hw; do link $RT/$d $OWN/root/$d; done
if [ -e $RT/runtime/sfpi ]; then link $RT/runtime/sfpi $OWN/root/runtime/sfpi; else link ${KOHAKUTT_SFPI:-$HOME/.cache/kohakutt/sfpi} $OWN/root/runtime/sfpi; fi
export TT_METAL_SIMULATOR=$SIM/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_RUNTIME_ROOT=$OWN/root TT_METAL_HOME=$OWN/root TT_METAL_CACHE=$OWN/cache TT_METAL_LOGS_PATH=$SIM TT_LOGGER_LEVEL=${TT_LOGGER_LEVEL:-error}
unset LD_PRELOAD KTT_DISPATCH P150A_TEST_CARD
