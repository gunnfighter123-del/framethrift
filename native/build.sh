#!/bin/sh
# Rebuilds every binary in this folder. Needs only: pip install ziglang
cd "$(dirname "$0")" || exit 1
Z="${PYTHON:-python3} -m ziglang cc -O3 -ffast-math -fno-finite-math-only -shared -s core.c"
$Z -target x86_64-linux-gnu.2.17 -mcpu=x86_64_v2 -fPIC -lm -o core-linux-x64.so &&
$Z -target x86_64-windows-gnu -mcpu=x86_64_v2 -o core-windows-x64.dll &&
$Z -target x86_64-macos -o core-macos-x64.dylib &&
$Z -target aarch64-macos -o core-macos-arm64.dylib
rm -f core*.lib core*.pdb
