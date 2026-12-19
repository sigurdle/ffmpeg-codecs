/*
    RealVideo 3 and 4 (RV30, RV40) video decoder -- C++/WebAssembly, the C ABI.

    A from-source transcription of FFmpeg release/8.1's RealVideo 3/4 decoder: libavcodec/rv34.c (the
    engine, rv34.h here), rv30.c and rv40.c (rv30.h, rv40.h), rv34dsp.c and the loop filter of rv40dsp.c
    (rv34_dsp.h), the VLC builder of vlc.c (rv34_vlc.h), and the tables rv34data.h, rv34vlc.h,
    rv30data.h, rv40data.h and rv40vlc2.h as they are. The bit reader is plugins/mpeg4's, the intra
    prediction and the interleaved exp-Golomb tables plugins/svq3's. One object decodes both codecs:
    rv34.c is shared and each codec registers four callbacks, as in FFmpeg.

    Copyright (c) 2007 Mike Melanson, Konstantin Shishkov (rv34.c and the files above); this port 2026
    Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    The conformance oracle is the ffmpeg CLI: fileformats/tests/RealVideo34Wasm.test.js compares every
    intra picture with FFmpeg's framemd5.

    State (#3681 step D1): intra pictures, loop filter included, bit-exact. P and B pictures return
    RV34_ERR_UNSUP until step D2 (the list is in rv34.h).

    -fwrapv is REQUIRED (the transforms and dequantization wrap as FFmpeg's do).
*/

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rv34.h"
#include "rv30.h"
#include "rv40.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#define KEEP EMSCRIPTEN_KEEPALIVE
#else
#define KEEP
#endif

using rv34::Rv34Decoder;

// info[] int32 layout (caller-owned), the same as plugins/mpeg4's rv_* exports:
// [0]=got_frame [1]=width [2]=height [3]=codedWidth [4]=codedHeight [5]=yStride [6]=cStride
// [7]=pictType (1=I,2=P,3=B) of the output picture [8]=error (0 or the negative code)
enum { RVI_GOT = 0, RVI_W = 1, RVI_H = 2, RVI_CW = 3, RVI_CH = 4, RVI_YSTRIDE = 5,
       RVI_CSTRIDE = 6, RVI_PICT = 7, RVI_ERR = 8, RVI_N = 9 };

enum { RV34_CODEC_RV30 = 3, RV34_CODEC_RV40 = 4 };

static void rv34_fill_info(Rv34Decoder* r, int* info, int err);

extern "C" {

// codec: 3 = RV30, 4 = RV40. extradata: the MDPR's codec data after the picture size and rate (RV30: the
// RPR count in byte 1 and the RPR sizes from byte 8). width, height: the MDPR's picture size. Returns a
// handle, or a negative code.
KEEP int rv34_open(int codec, const uint8_t* extradata, int extradata_size, int width, int height)
{
    if ((codec != RV34_CODEC_RV30 && codec != RV34_CODEC_RV40) || extradata_size < 0) {
        return rv34::RV34_ERR_UNSUP;
    }
    Rv34Decoder* r = (Rv34Decoder*)calloc(1, sizeof(Rv34Decoder));
    if (!r) {
        return rv34::RV34_ERR_MEM;
    }
    bool ok = r->init(width, height, extradata, extradata_size);
    ok = ok && (codec == RV34_CODEC_RV30 ? rv34::rv30_init(r) : rv34::rv40_init(r));
    if (!ok) {
        r->close();
        free(r);
        return rv34::RV34_ERR_DATA;
    }
    return (int)(intptr_t)r;
}

KEEP void rv34_close(int handle)
{
    Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle;
    if (!r) {
        return;
    }
    r->close();
    free(r);
}

// Drop the pictures (a seek): the next packet decodes from scratch.
KEEP void rv34_reset(int handle)
{
    Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle;
    if (r) {
        r->flush();
    }
}

// Decode one packet [inPtr, inPtr+len). Returns 0 or a negative code (RV34_ERR_UNSUP = -2 for a P or B
// picture); info[RVI_GOT] says whether a picture is ready (rv34_y_ptr..). Pictures come out one
// reference late, as FFmpeg's: an I or P packet outputs the reference before it, a B packet itself.
KEEP int rv34_decode_frame(int handle, const uint8_t* inPtr, int len, int* infoPtr)
{
    Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle;
    if (!r || !infoPtr) {
        return -1;
    }
    int err = r->decode_frame(inPtr, len);
    rv34_fill_info(r, infoPtr, err);
    return err;
}

// The end of the stream: outputs the last reference picture, if there is one.
KEEP int rv34_drain(int handle, int* infoPtr)
{
    Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle;
    if (!r || !infoPtr) {
        return -1;
    }
    r->drain();
    rv34_fill_info(r, infoPtr, 0);
    return 0;
}

KEEP int rv34_y_ptr(int handle) { Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle; return r && r->out_pic ? (int)(intptr_t)r->out_pic->data[0] : 0; }
KEEP int rv34_u_ptr(int handle) { Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle; return r && r->out_pic ? (int)(intptr_t)r->out_pic->data[1] : 0; }
KEEP int rv34_v_ptr(int handle) { Rv34Decoder* r = (Rv34Decoder*)(intptr_t)handle; return r && r->out_pic ? (int)(intptr_t)r->out_pic->data[2] : 0; }

} // extern "C"

static void rv34_fill_info(Rv34Decoder* r, int* info, int err)
{
    const rv34::Picture* p = r->out_pic;
    for (int i = 0; i < RVI_N; i++) {
        info[i] = 0;
    }
    info[RVI_ERR] = err;
    if (!p) {
        return;
    }
    info[RVI_GOT]     = 1;
    info[RVI_W]       = p->width;
    info[RVI_H]       = p->height;
    info[RVI_CW]      = r->linesize;
    info[RVI_CH]      = r->mb_height * 16;
    info[RVI_YSTRIDE] = r->linesize;
    info[RVI_CSTRIDE] = r->uvlinesize;
    info[RVI_PICT]    = p->pict_type;
}
