#!/usr/bin/env bash
#
# Build the ZMBV (DOSBox capture) decoder from zmbv_decode.cpp, a port of FFmpeg's
# libavcodec/zmbv.c (LGPL, release/8.1), with zlib 1.4 for its inflate
# (-sUSE_ZLIB=1: emscripten fetches https://github.com/madler/zlib, unchanged, on the first build).
#
# Outputs:
#   ./zmbv_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/zmbv_codec.{mjs,wasm}   node build for the vitest tests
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

SRC="$HERE_W/zmbv_decode.cpp"
OBJ="$HERE_W/zmbv_decode.o"

echo "compiling zmbv ($OPT)..."
emcc $OPT -msimd128 -sUSE_ZLIB=1 -Wall -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_zmbv_open,_zmbv_close,_zmbv_decode_frame,_zmbv_has_picture,_zmbv_rgba,_malloc,_free

LINK_COMMON=( $LINK_OPT -sUSE_ZLIB=1 -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=ZmbvDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/zmbv_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=ZmbvCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/zmbv_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/zmbv_decode.wasm "$TESTDIR_W"/zmbv_codec.wasm
