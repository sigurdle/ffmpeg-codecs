#!/usr/bin/env bash
#
# Build the CineForm WASM decoder from cineform_decode.cpp.
#
# A port of FFmpeg's CineForm decoder (libavcodec, release/8.1, LGPL): cfhd.c, cfhd.h, cfhddata.c and cfhddsp.c.
#
# Outputs:
#   ./cineform_decode.{mjs,wasm}              shipped decoder (web,worker)
#   ../../tests/wasm/cineform_codec.{mjs,wasm}  node build for the conformance test
#
# Usage:
#   ./build.sh            # speed build (-O3)
#   OPT=-Oz ./build.sh    # size build
#
set -euo pipefail

HERE_W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W)"
EMSDK_DIR="${EMSDK_DIR:-/d/dev/tools/emsdk}"
OPT="${OPT:--O3}"
LINK_OPT="${LINK_OPT:--O3}"

EMSDK_W="$(cd "$EMSDK_DIR" && pwd -W)"
PYBIN="$(ls "$EMSDK_DIR"/python/*/python.exe | head -1)"
export EM_CONFIG="$EMSDK_W/.emscripten"
export EMSDK_PYTHON="$(cd "$(dirname "$PYBIN")" && pwd -W)/python.exe"
EMCC="$EMSDK_W/upstream/emscripten/emcc.py"
emcc() { "$PYBIN" "$EMCC" "$@"; }

SRC="$HERE_W/cineform_decode.cpp"
OBJ="$HERE_W/cineform_decode.o"

echo "compiling cineform ($OPT)..."
emcc $OPT -Wall -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_cineform_open,_cineform_close,_cineform_input,_cineform_probe,_cineform_decode,_cineform_info,_cineform_pack,_cineform_plane,_cineform_stride,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=CineFormDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/cineform_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=CineFormCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/cineform_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/cineform_decode.wasm "$TESTDIR_W"/cineform_codec.wasm
