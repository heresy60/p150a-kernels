#!/bin/bash
# Fetches the headers needed only for the build into ~/.cache/p150a_kernels/deps (same tag as the TT-Metal v0.81.1 in the wheel, and pinned versions). Does not change the runtime environment.
set -e
D=${P150A_DEPS:-$HOME/.cache/p150a_kernels/deps}; mkdir -p $D; cd $D
if [ ! -d tt-metal ]; then
  git clone -q -c advice.detachedHead=false --depth 1 --branch v0.81.1 --filter=blob:none --sparse https://github.com/tenstorrent/tt-metal.git
  (cd tt-metal; git sparse-checkout set tt_metal tt_stl ttnn/api ttnn/cpp/ttnn/operations/core ttnn/core third_party cmake)
fi
[ "$(git -C tt-metal rev-parse HEAD)" = d80d9482a418cf04ddcbeecf6adb67010d3091e6 ] || { echo "unexpected tt-metal commit"; exit 1; }
get() { # name repository tag-or-commit
  [ -d $1 ] && return; mkdir $1.tmp; (cd $1.tmp; git init -q; git remote add origin https://github.com/$2.git; timeout 100 git fetch -q --depth 1 origin $3; git checkout -q FETCH_HEAD); mv $1.tmp $1; }
get umd tenstorrent/tt-umd 889651ea5525379cc6bf1807e56404661b48a76d &
get tracy tenstorrent-metal/tracy 9c3ca7e5fe48cecf90aa518c82552aae706cf110 &
get fmt fmtlib/fmt 11.1.4 & get reflect boost-ext/reflect v1.2.6 &
get enchantum ZXShady/enchantum 8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e &
get json nlohmann/json v3.11.3 & get spdlog gabime/spdlog v1.15.2 & get tt-logger tenstorrent/tt-logger v1.1.8 &
get xtl xtensor-stack/xtl 0.8.0 & get xtensor xtensor-stack/xtensor 0.26.0 & get flatbuffers google/flatbuffers v24.3.25 &
wait
ls -d */ | tr '\n' ' '; du -sh . | cut -f1
