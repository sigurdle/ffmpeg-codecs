#!/usr/bin/env bash
#
# Build the Cook (RealAudio G2 / 8) WASM audio decoder from cook_decode.cpp.
#
# Same Emscripten setup as the other codecs here (plugins/vp6/build.sh documents it):
# the machine's `python` is a Microsoft Store stub, so emcc is driven through the
# emsdk-bundled interpreter, and emcc gets Windows-form (D:/...) paths. The compile runs at
# -O3; the link runs at -O0 with --gc-sections doing the dead-strip, so Binaryen's wasm-opt
# never runs (Smart App Control).
#
# -fwrapv: the noise generator and the bit reader rely on unsigned wrap and two's-complement
# shifts, as FFmpeg does.
#
# cook_tables.h is FFmpeg's cookdata.h, committed; no FFmpeg tree is needed to build.
#
# Outputs:
#   ./cook_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/cook_codec.{mjs,wasm}   node build for the vitest conformance test
#
# Usage:
#   ./build.sh            # speed build (-O3)
#   OPT=-Oz ./build.sh    # size build
#
set -euo pipefail

HERE_W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W)"
EMSDK_DIR="${EMSDK_DIR:-/d/dev/tools/emsdk}"
OPT="${OPT:--O3}"
LINK_OPT="${LINK_OPT:--O0}"

EMSDK_W="$(cd "$EMSDK_DIR" && pwd -W)"
PYBIN="$(ls "$EMSDK_DIR"/python/*/python.exe | head -1)"
export EM_CONFIG="$EMSDK_W/.emscripten"
export EMSDK_PYTHON="$(cd "$(dirname "$PYBIN")" && pwd -W)/python.exe"
EMCC="$EMSDK_W/upstream/emscripten/emcc.py"
emcc() { "$PYBIN" "$EMCC" "$@"; }

SRC="$HERE_W/cook_decode.cpp"
OBJ="$HERE_W/cook_decode.o"

echo "compiling cook ($OPT)..."
emcc $OPT -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_cook_open,_cook_close,_cook_configure,_cook_input_ptr,_cook_reset,_cook_decode_frame,_cook_channel_ptr,_cook_test_imdct,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPU32,HEAPF32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=CookDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/cook_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=CookCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/cook_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/cook_decode.wasm "$TESTDIR_W"/cook_codec.wasm
