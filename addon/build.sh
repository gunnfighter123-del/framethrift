#!/bin/sh
# build.sh CORE_DIR BLENDER: copy the core into the add-on, then validate and build dist/framethrift-VERSION.zip
set -e
here=$(cd "$(dirname "$0")" && pwd)
core=$(cd "$1" && pwd)
mkdir -p "$here/framethrift/core/native" "$here/dist"
cp "$core/framethrift.py" "$core/motionblur.py" "$here/framethrift/core/"
cp "$core"/native/core* "$core"/native/motion* "$here/framethrift/core/native/"
"$2" --command extension validate "$here/framethrift"
"$2" --command extension build --source-dir "$here/framethrift" --output-dir "$here/dist"
