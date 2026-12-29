#!/bin/sh
# Rebuilds every binary in this folder. Needs only: pip install ziglang
cd "$(dirname "$0")" || exit 1
for part in core motion; do
    Z="${PYTHON:-python3} -m ziglang cc -O3 -ffast-math -fno-finite-math-only -shared -s $part.c"
    $Z -target x86_64-linux-gnu.2.17 -mcpu=x86_64_v2 -fPIC -lm -o $part-linux-x64.so &&
    $Z -target x86_64-windows-gnu -mcpu=x86_64_v2 -o $part-windows-x64.dll &&
    $Z -target x86_64-macos -o $part-macos-x64.dylib &&
    $Z -target aarch64-macos -o $part-macos-arm64.dylib || exit 1
    rm -f $part*.lib $part*.pdb
done
