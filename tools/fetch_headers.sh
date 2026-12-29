#!/bin/bash
# Fetches the headers needed only for the build into ~/.cache/p150a_kernels/deps (same tag as the TT-Metal v0.81.1 in the wheel, and pinned versions). Does not change the runtime environment.
set -e
D=${P150A_DEPS:-$HOME/.cache/p150a_kernels/deps}; mkdir -p $D; cd $D
if [ ! -d tt-metal ]; then
  rm -rf tt-metal.tmp
  git clone -q -c advice.detachedHead=false --depth 1 --branch v0.81.1 --filter=blob:none --sparse https://github.com/tenstorrent/tt-metal.git tt-metal.tmp
  (cd tt-metal.tmp; git sparse-checkout set tt_metal tt_stl ttnn/api ttnn/cpp/ttnn/operations/core ttnn/core third_party cmake)
  mv tt-metal.tmp tt-metal
fi
[ "$(git -C tt-metal rev-parse HEAD)" = d80d9482a418cf04ddcbeecf6adb67010d3091e6 ] || { echo "unexpected tt-metal commit"; exit 1; }
pids=()
get() { # name repository tag-or-commit
  [ -d $1 ] && return; rm -rf $1.tmp; mkdir $1.tmp; (cd $1.tmp; git init -q; git remote add origin https://github.com/$2.git; timeout 100 git fetch -q --depth 1 origin $3; git checkout -q FETCH_HEAD); mv $1.tmp $1; }
get umd tenstorrent/tt-umd 889651ea5525379cc6bf1807e56404661b48a76d & pids+=($!)
get tracy tenstorrent-metal/tracy 9c3ca7e5fe48cecf90aa518c82552aae706cf110 & pids+=($!)
get fmt fmtlib/fmt 11.1.4 & pids+=($!)
get reflect boost-ext/reflect v1.2.6 & pids+=($!)
get enchantum ZXShady/enchantum 8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e & pids+=($!)
get json nlohmann/json v3.11.3 & pids+=($!)
get spdlog gabime/spdlog v1.15.2 & pids+=($!)
get tt-logger tenstorrent/tt-logger v1.1.8 & pids+=($!)
get xtl xtensor-stack/xtl 0.8.0 & pids+=($!)
get xtensor xtensor-stack/xtensor 0.26.0 & pids+=($!)
get flatbuffers google/flatbuffers v24.3.25 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done
[ $bad = 0 ] || { echo "some headers could not be fetched, run this again"; exit 1; }
ls -d */ | tr '\n' ' '; du -sh . | cut -f1
