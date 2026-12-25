# Compiler options. Uses the headers fetched by tools/fetch_headers.sh (TT-Metal v0.81.1, same as the wheel).
D=${P150A_DEPS:-$HOME/.cache/p150a_kernels/deps}; T=$D/tt-metal; K=${KTT_SITE:-$(. tools/python.sh; $PY -c 'import sysconfig; print(sysconfig.get_path("platlib"))')}
KTT="-I$K/kohakutt_native/include"  # used only by bindings/kohakutt
INC="-I$ROOT/cpp/include"
for d in $T $T/tt_metal/api $T/tt_metal/include $T/tt_metal/hostdevcommon/api $T/tt_metal $T/tt_stl $T/ttnn/api $T/ttnn $T/ttnn/cpp $T/tt_metal/hw/inc $D/umd/device/api $D/umd/common $D/umd $D/tracy/public $D/fmt/include $D/reflect $D/reflect/include $D/enchantum/enchantum/include $D/json/include $D/spdlog/include $D/tt-logger/include $D/xtl/include $D/xtensor/include $D/flatbuffers/include; do INC="$INC -isystem $d"; done
DEF="-DFMT_HEADER_ONLY=1 -DSPDLOG_FMT_EXTERNAL"
