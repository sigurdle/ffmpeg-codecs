#!/usr/bin/env bash
#
# Build the FFV1 WASM decoder from ffv1_decode.cpp.
#
# A port of FFmpeg's FFV1 decoder (libavcodec, release/8.1, LGPL): ffv1.c, ffv1dec.c, ffv1dec_template.c, ffv1_template.c,
# ffv1_parse.c and rangecoder.c. The libavcodec framework is replaced by a self-contained handle that owns two pictures.
#
# -fwrapv: a damaged stream's sums wrap around, as they do in FFmpeg.
#
# Outputs:
#   ./ffv1_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/ffv1_codec.{mjs,wasm}   node build for the conformance test
#
# Usage:
#   ./build.sh            # speed build (-O3)
#   OPT=-Oz ./build.sh    # size build
#
set -euo pipefail

HERE_W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W)"
EMSDK_DIR="${EMSDK_DIR:-/d/dev/tools/emsdk}"
OPT="${OPT:--O3}"

EMSDK_W="$(cd "$EMSDK_DIR" && pwd -W)"
PYBIN="$(ls "$EMSDK_DIR"/python/*/python.exe | head -1)"
export EM_CONFIG="$EMSDK_W/.emscripten"
export EMSDK_PYTHON="$(cd "$(dirname "$PYBIN")" && pwd -W)/python.exe"
EMCC="$EMSDK_W/upstream/emscripten/emcc.py"
emcc() { "$PYBIN" "$EMCC" "$@"; }

OBJ="$HERE_W/ffv1_decode.o"
trap 'rm -f "$OBJ"' EXIT

echo "compiling ffv1 ($OPT)..."
emcc $OPT -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -Wall -c "$HERE_W/ffv1_decode.cpp" -o "$OBJ"

EXPORTS=_ffv1_open,_ffv1_close,_ffv1_input,_ffv1_extradata,_ffv1_probe,_ffv1_decode,_ffv1_reset,_ffv1_info,_ffv1_plane,_ffv1_stride,_ffv1_pack,_malloc,_free

LINK_COMMON=( -O3 -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPU16,HEAP32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=Ffv1DecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/ffv1_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=Ffv1CodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/ffv1_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/ffv1_decode.wasm "$TESTDIR_W"/ffv1_codec.wasm
