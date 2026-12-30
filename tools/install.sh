#!/bin/bash
# Makes a folder that another C++ project can use without this repository: include/p150a/ and lib/ (the common library with its device kernels next to it). The folder can be moved.
# install.sh wheel|TT-METAL-FOLDER FOLDER   the first argument is that of build_common.sh
set -e; ROOT=$(cd "$(dirname "$0")/.." && pwd); TO=$(realpath -m "${2:?folder}"); cd $ROOT
[ ! -e "$TO" ] || [ -z "$(ls -A "$TO")" ] || [ -e "$TO/include/p150a" ] || { echo "$TO is not empty and was not made by this script"; exit 1; }
LOG=$(tools/build_common.sh "$1") || { echo "$LOG"; exit 1; }; O=$(tail -1 <<< "$LOG")
# Moved into place: writing into a library that a program has loaded would crash that program
mkdir -p "$TO/include/p150a" "$TO/lib"; cp $O/libp150a_kernels.so "$TO/lib/.new.so"; rm -rf "$TO/lib/kernels"; cp -r $O/kernels "$TO/lib/"; mv "$TO/lib/.new.so" "$TO/lib/libp150a_kernels.so"
for h in types requests plan run; do cp cpp/include/p150a/$h.hpp "$TO/include/p150a/"; done
echo "$TO"
