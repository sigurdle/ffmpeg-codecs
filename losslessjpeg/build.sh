#!/usr/bin/env bash
#
# Build the lossless JPEG WASM decoder from losslessjpeg_decode.cpp.
#
# A port of FFmpeg's lossless JPEG and JPEG-LS decoders (libavcodec, release/8.1, LGPL): of mjpegdec.c the markers and the
# lossless scans, and jpeglsdec.c, with what they take from their neighbors (listed in the source). The libavcodec framework is
# replaced by a self-contained handle (LosslessJpeg).
#
# Outputs:
#   ./losslessjpeg_decode.{mjs,wasm}                shipped decoder (web,worker)
#   ../../tests/wasm/losslessjpeg_codec.{mjs,wasm}  node build for the conformance test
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

SRC="$HERE_W/losslessjpeg_decode.cpp"
OBJ="$HERE_W/losslessjpeg_decode.o"

echo "compiling losslessjpeg ($OPT)..."
emcc $OPT -Wall -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_losslessjpeg_open,_losslessjpeg_close,_losslessjpeg_input,_losslessjpeg_decode,_losslessjpeg_info,_losslessjpeg_plane,_losslessjpeg_stride,_losslessjpeg_pack,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=LosslessJpegDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/losslessjpeg_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=LosslessJpegCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/losslessjpeg_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/losslessjpeg_decode.wasm "$TESTDIR_W"/losslessjpeg_codec.wasm
