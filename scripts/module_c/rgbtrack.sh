#!/bin/bash
# Run the RGBTrack adapter (perception/track_rgbtrack.py) in its own environment under the shared GPU lock.
# Usage: scripts/module_c/rgbtrack.sh <tag> <extra args or ''> base1 base2 ...
cd "$(dirname "$0")/../.."
E=$PWD/tools/rgbtrack_env
export PATH=$E/bin:$PATH CUDA_HOME=$E CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ LIBRARY_PATH=$E/lib TORCH_EXTENSIONS_DIR=$PWD/tools/rgbtrack_torch_ext
tag=$1; extra=$2; shift 2
for b in "$@"; do
  flock artifacts/m3_rgb/.gpu.lock $E/bin/python perception/track_rgbtrack.py $b --tag $tag $extra 2>&1 | grep -a -E "RGBTRACK_OK|Error|Traceback|error" | tail -3
done
