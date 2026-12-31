#!/usr/bin/env bash
#
# Build the MagicYUV WASM decoder from magicyuv_decode.cpp.
#
# A port of FFmpeg's MagicYUV decoder (libavcodec, release/8.1, LGPL): magicyuv.c, with what it takes
# from lossless_videodsp.c and vlc.c. The libavcodec framework is replaced by a self-contained handle (MagicYuv).
#
# Outputs:
#   ./magicyuv_decode.{mjs,wasm}                shipped decoder (web,worker)
#   ../../tests/wasm/magicyuv_codec.{mjs,wasm}  node build for the conformance test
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

SRC="$HERE_W/magicyuv_decode.cpp"
OBJ="$HERE_W/magicyuv_decode.o"

echo "compiling magicyuv ($OPT)..."
emcc $OPT -Wall -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_magicyuv_open,_magicyuv_close,_magicyuv_probe,_magicyuv_decode,_magicyuv_info,_magicyuv_plane,_magicyuv_pack,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=MagicYuvDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/magicyuv_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=MagicYuvCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/magicyuv_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/magicyuv_decode.wasm "$TESTDIR_W"/magicyuv_codec.wasm
