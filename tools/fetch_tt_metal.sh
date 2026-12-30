#!/bin/bash
# Fetches the official packages of TT-Metal and TT-NN v0.81.1 for Ubuntu 24.04 (185.5 MB) and unpacks them into a folder of their own. Installs nothing into the system.
# With it the common library is built and run without the wheel of Kohaku-TT.   fetch_tt_metal.sh [FOLDER]   Prints the folder that build_common.sh and install.sh take.
set -e; D=$(realpath -m "${1:-$HOME/.cache/p150a_kernels/tt-metal-v0.81.1}"); U=https://github.com/tenstorrent/tt-metal/releases/download/v0.81.1; S=_0.81.1.ubuntu24.04_amd64.deb
[ ! -e "$D/done" ] || { echo "$D/root"; exit 0; }
[ ! -e "$D" ] || [ -z "$(ls -A "$D")" ] || [ -e "$D/deb/made_here" ] || { echo "$D is not empty and was not made by this script"; exit 1; }
mkdir -p "$D/deb"; touch "$D/deb/made_here"
get() { local f=$1$S; [ -e "$D/deb/$f" ] || { curl -sfL -A curl -o "$D/deb/$f.part" $U/$f; mv "$D/deb/$f.part" "$D/deb/$f"; }; echo "$2  $D/deb/$f" | sha256sum -c --quiet; }
get tt-metalium     83090c114a938253d9756bc13e215ea23cdeae3ee9f2f65ec8e7c57f070e6979 & a=$!
get tt-metalium-jit ef3319afe6160a6fa2433ed91d855a2fcc7eef259fef691e1b88b3d0a07a5472 & b=$!
get tt-metalium-dev 6d08ebd091e3655dbb3137eae2aa560df2336e5b8476c922a95daffa4e6427b9 & c=$!
get tt-nn           4f21a2dbd9625c06d5e7d5f90d22f5fab3def8a819c60a754f45d75432d1b6d7 & d=$!
get tt-nn-dev       be679c0af712ff29a10d38821bb9d89da4809b01064e6bf2602a570700477df7 & e=$!
for p in $a $b $c $d $e; do wait $p || { echo "a package could not be fetched or has another sha256"; exit 1; }; done
rm -rf "$D/root"; mkdir "$D/root"; for f in "$D"/deb/*.deb; do dpkg-deb -x "$f" "$D/root"; done; touch "$D/done"; echo "$D/root"
