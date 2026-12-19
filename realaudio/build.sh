#!/usr/bin/env bash
#
# Build the RealAudio 14.4, 28.8 and sipr WASM audio decoder from realaudio_decode.cpp: one .o, three codecs,
# the CELP / ACELP helpers once.
#
# Same Emscripten setup as the other codecs here (plugins/vp6/build.sh documents it):
# the machine's `python` is a Microsoft Store stub, so emcc is driven through the
# emsdk-bundled interpreter, and emcc gets Windows-form (D:/...) paths. The compile runs at
# -O3; the link runs at -O0 with --gc-sections doing the dead-strip, so Binaryen's wasm-opt
# never runs (Smart App Control).
#
# -fwrapv: the 14.4 decoder relies on two's-complement wrap and shifts, as FFmpeg does.
# -ffp-contract=off: no fused multiply-adds, so the float codecs round as FFmpeg's C does.
#
# ra144_tables.h, ra288_tables.h, sipr_tables.h and sipr16k_tables.h are FFmpeg's ra144.c tables,
# ra288.h, siprdata.h and sipr16kdata.h, committed; no FFmpeg tree is needed to build.
#
# Outputs:
#   ./realaudio_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/realaudio_codec.{mjs,wasm}   node build for the vitest conformance test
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

SRC="$HERE_W/realaudio_decode.cpp"
OBJ="$HERE_W/realaudio_decode.o"

echo "compiling realaudio ($OPT)..."
emcc $OPT -fwrapv -ffp-contract=off -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -c "$SRC" -o "$OBJ"

EXPORTS=_ra_open,_ra_close,_ra_reset,_ra_frame_bytes,_ra_frame_samples,_ra_input_ptr,_ra_output_ptr,_ra_decode_frame,_malloc,_free

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=RealAudioDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$HERE_W/realaudio_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=RealAudioCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "$OBJ" -o "$TESTDIR_W/realaudio_codec.mjs"

echo "BUILD_OK"
ls -la "$HERE_W"/realaudio_decode.wasm "$TESTDIR_W"/realaudio_codec.wasm
