# Source this after flags.sh: tt_metal.sh wheel|FOLDER. Sets LIB (the libraries of TT-Metal and TT-NN) and RT (their runtime folder: device sources, compiler), and puts the headers of FOLDER first.
# wheel: inside the wheel of Kohaku-TT, which has no headers. KTT_SITE names the site-packages folder, or tools/python.sh finds it
# FOLDER: the unpacked official packages (tools/fetch_tt_metal.sh). The only header they lack is nlohmann/json.hpp, a package of Ubuntu (nlohmann-json3-dev). It comes from tools/fetch_headers.sh
if [ "$1" = wheel ]; then
  if [ -z "$KTT_SITE" ]; then . $ROOT/tools/python.sh; export KTT_SITE=$(site); fi
  LIB=$KTT_SITE/kohakutt_native/_tt/lib RT=$KTT_SITE/kohakutt_native/_tt/root
else
  # Their libtt_metal.so starts MPI. A single process then wants the program orted (openmpi-bin in Ubuntu), or this setting, with which Open MPI stays by itself
  export OMPI_MCA_ess_singleton_isolated=1
  F=$(realpath -m "$1"); LIB=$F/usr/lib RT=$F/usr/libexec/tt-metalium; own=""
  for d in include include/metalium-thirdparty include/tt-metalium libexec/tt-metalium/ttnn libexec/tt-metalium/tt_metal/api; do own="$own -isystem $F/usr/$d"; done
  INC="-I$ROOT/cpp/include$own${INC#-I$ROOT/cpp/include}"
fi
for f in _ttnncpp.so libtt_metal.so libtt_stl.so; do [ -e $LIB/$f ] || { echo "$LIB/$f is missing"; exit 1; }; done
