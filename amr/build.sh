#!/usr/bin/env bash
#
# Build the AMR narrowband and wideband WASM audio decoders from amr_decode.c and amrwb_decode.c, with Emscripten 7.0.5 or newer.
# The table headers are FFmpeg's, committed; no FFmpeg tree is needed to build.
#
# Outputs:
#   ./amr_decode.{mjs,wasm}                 shipped decoder (web,worker)
#   ../../tests/wasm/amr_codec.{mjs,wasm}   node build for the vitest conformance test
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

OBJS=( "$HERE_W/amr_decode.o" "$HERE_W/amrwb_decode.o" )

echo "compiling amr ($OPT)..."
for obj in "${OBJS[@]}"; do
	emcc $OPT -ffunction-sections -fdata-sections -c "${obj%.o}.c" -o "$obj"
done

EXPORTS=_amr_open,_amr_close,_amr_reset,_amr_input_ptr,_amr_decode,_amrwb_open,_amrwb_close,_amrwb_reset,_amrwb_input_ptr,_amrwb_decode

LINK_COMMON=( $LINK_OPT -Wl,--gc-sections -sMALLOC=emmalloc -sFILESYSTEM=0
              -sALLOW_MEMORY_GROWTH=1
              -sMODULARIZE=1 -sEXPORT_ES6=1
              -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32 --no-entry )

echo "=== link: shipped decoder (web,worker) ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker -sEXPORT_NAME=AmrDecodeModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "${OBJS[@]}" -o "$HERE_W/amr_decode.mjs"

TESTDIR_W="$(cd "$HERE_W/../../tests" && pwd -W)/wasm"
mkdir -p "$TESTDIR_W"
echo "=== link: node test build ==="
emcc "${LINK_COMMON[@]}" -sENVIRONMENT=web,worker,node -sEXPORT_NAME=AmrCodecModule \
	-sEXPORTED_FUNCTIONS=$EXPORTS "${OBJS[@]}" -o "$TESTDIR_W/amr_codec.mjs"

rm -f "${OBJS[@]}"
echo "BUILD_OK"
ls -la "$HERE_W"/amr_decode.wasm "$TESTDIR_W"/amr_codec.wasm
