# Compiler options for the common code (INC, DEF). Uses the headers fetched by tools/fetch_headers.sh (TT-Metal v0.81.1, same as the wheel).
DEPS=${P150A_DEPS:-$HOME/.cache/p150a_kernels/deps}; T=$DEPS/tt-metal
INC="-I$ROOT/cpp/include"
for d in $T $T/tt_metal/api $T/tt_metal/include $T/tt_metal/hostdevcommon/api $T/tt_metal $T/tt_stl $T/ttnn/api $T/ttnn $T/ttnn/cpp $T/tt_metal/hw/inc $DEPS/umd/device/api $DEPS/umd/common $DEPS/umd $DEPS/tracy/public $DEPS/fmt/include $DEPS/reflect $DEPS/reflect/include $DEPS/enchantum/enchantum/include $DEPS/json/include $DEPS/spdlog/include $DEPS/tt-logger/include $DEPS/xtl/include $DEPS/xtensor/include $DEPS/flatbuffers/include; do INC="$INC -isystem $d"; done
DEF="-DFMT_HEADER_ONLY=1 -DSPDLOG_FMT_EXTERNAL"
