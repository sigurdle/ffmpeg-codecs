#!/usr/bin/env bash
#
# Build the RealVideo 3 / 4 (RV30, RV40) WASM decoder from rv34_decode.cpp.
#
# This is an LGPL-derived module ported from FFmpeg release/8.1 (see the header of
# rv34_decode.cpp), kept in its OWN wasm binary. It includes ../mpeg4/mp4_bits.h,
# ../svq3/svq3_intra.inc and ../svq3/svq3_gen_tables.h.
#
# The recipe is plugins/mpeg4/build.sh's: clang at -O3, the link at -O3 too (Binaryen
# runs fine under Smart App Control), wasm-ld --gc-sections strips unreferenced code.
#
# -fwrapv is REQUIRED: the ported transforms and dequantization rely on
# two's-complement signed-overflow wrap to be byte-identical to FFmpeg.
#
# Outputs:
#   ./rv34_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/rv34_codec.{mjs,wasm}   node build for the vitest conformance test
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

SRC="$HERE_W/rv34_decode.cpp"
OBJ="$HERE_W/rv34_decode.o"

echo "compiling rv34 ($OPT)..."
emcc $OPT -msimd128 -fwrapv -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_rv34_open,_rv34_close,_rv34_reset,_rv34_decode_frame,_rv34_drain,_rv34_y_ptr,_rv34_u_ptr,_rv34_v_ptr,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPU32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=Rv34DecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/rv34_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=Rv34CodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/rv34_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/rv34_decode.wasm "$TESTDIR_W"/rv34_codec.wasm
