/*
    RealVideo 3/4 DSP -- C++ transcription of FFmpeg release/8.1 libavcodec/rv34dsp.c (the inverse
    transforms) and of the loop filter kernels of libavcodec/rv40dsp.c.

    Copyright (c) 2007 Mike Melanson, Konstantin Shishkov; Copyright (c) 2011 Janne Grunau (rv34dsp.c);
    Copyright (c) 2008 Konstantin Shishkov (rv40dsp.c); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    Not here yet (step D2 of the port): the motion compensation of rv30dsp.c and rv40dsp.c (the RV30
    third-pel and RV40 quarter-pel luma filters, the chroma filters, the RV40 weighted prediction) and
    the H.264 quarter-pel functions rv40dsp.c borrows.
*/

#ifndef RV34_DSP_H
#define RV34_DSP_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

namespace rv34 {

static inline int av_clip(int a, int amin, int amax) { return a < amin ? amin : (a > amax ? amax : a); }
static inline int av_clip_uint8(int a) { return (a & (~255)) ? ((~a) >> 31) & 0xFF : a; }
#define RV34_ABS(a) ((a) >= 0 ? (a) : (-(a)))
#define RV34_CLIP_SYMM(a, b) av_clip(a, -(b), b)

// ---- rv34dsp.c: the 4x4 inverse transforms ------------------------------------------------------

static inline void rv34_row_transform(int temp[16], int16_t* block)
{
    for (int i = 0; i < 4; i++) {
        const int z0 = 13 * (block[i + 4 * 0] + block[i + 4 * 2]);
        const int z1 = 13 * (block[i + 4 * 0] - block[i + 4 * 2]);
        const int z2 = 7 * block[i + 4 * 1] - 17 * block[i + 4 * 3];
        const int z3 = 17 * block[i + 4 * 1] + 7 * block[i + 4 * 3];

        temp[4 * i + 0] = z0 + z3;
        temp[4 * i + 1] = z1 + z2;
        temp[4 * i + 2] = z1 - z2;
        temp[4 * i + 3] = z0 - z3;
    }
}

// Inverse transform and add to the picture; clears the block.
static inline void rv34_idct_add(uint8_t* dst, ptrdiff_t stride, int16_t* block)
{
    int temp[16];

    rv34_row_transform(temp, block);
    memset(block, 0, 16 * sizeof(int16_t));

    for (int i = 0; i < 4; i++) {
        const int z0 = 13 * (temp[4 * 0 + i] + temp[4 * 2 + i]) + 0x200;
        const int z1 = 13 * (temp[4 * 0 + i] - temp[4 * 2 + i]) + 0x200;
        const int z2 = 7 * temp[4 * 1 + i] - 17 * temp[4 * 3 + i];
        const int z3 = 17 * temp[4 * 1 + i] + 7 * temp[4 * 3 + i];

        dst[0] = av_clip_uint8(dst[0] + ((z0 + z3) >> 10));
        dst[1] = av_clip_uint8(dst[1] + ((z1 + z2) >> 10));
        dst[2] = av_clip_uint8(dst[2] + ((z1 - z2) >> 10));
        dst[3] = av_clip_uint8(dst[3] + ((z0 - z3) >> 10));

        dst += stride;
    }
}

// The transform of the block of 16 luma DCs: scaled by 1.5, no rounding.
static inline void rv34_inv_transform_noround(int16_t* block)
{
    int temp[16];

    rv34_row_transform(temp, block);

    for (int i = 0; i < 4; i++) {
        const int z0 = 39 * (temp[4 * 0 + i] + temp[4 * 2 + i]);
        const int z1 = 39 * (temp[4 * 0 + i] - temp[4 * 2 + i]);
        const int z2 = 21 * temp[4 * 1 + i] - 51 * temp[4 * 3 + i];
        const int z3 = 51 * temp[4 * 1 + i] + 21 * temp[4 * 3 + i];

        block[i * 4 + 0] = (z0 + z3) >> 11;
        block[i * 4 + 1] = (z1 + z2) >> 11;
        block[i * 4 + 2] = (z1 - z2) >> 11;
        block[i * 4 + 3] = (z0 - z3) >> 11;
    }
}

static inline void rv34_idct_dc_add(uint8_t* dst, ptrdiff_t stride, int dc)
{
    dc = (13 * 13 * dc + 0x200) >> 10;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            dst[j] = av_clip_uint8(dst[j] + dc);
        }
        dst += stride;
    }
}

static inline void rv34_inv_transform_dc_noround(int16_t* block)
{
    int16_t dc = (13 * 13 * 3 * block[0]) >> 11;
    for (int i = 0; i < 4; i++, block += 4) {
        for (int j = 0; j < 4; j++) {
            block[j] = dc;
        }
    }
}

// ---- rv40dsp.c: the RV40 loop filter kernels ----------------------------------------------------
// `step` is the distance across the edge, `stride` the distance along it.

// Weaker deblocking, very similar to the one described in 4.4.2 of JVT-A003r1.
static inline void rv40_weak_loop_filter(uint8_t* src, const int step, const ptrdiff_t stride,
                                         const int filter_p1, const int filter_q1,
                                         const int alpha, const int beta,
                                         const int lim_p0q0, const int lim_q1, const int lim_p1)
{
    int t, u, diff;

    for (int i = 0; i < 4; i++, src += stride) {
        int diff_p1p0 = src[-2 * step] - src[-1 * step];
        int diff_q1q0 = src[1 * step] - src[0 * step];
        int diff_p1p2 = src[-2 * step] - src[-3 * step];
        int diff_q1q2 = src[1 * step] - src[2 * step];

        t = src[0 * step] - src[-1 * step];
        if (!t) {
            continue;
        }

        u = (alpha * RV34_ABS(t)) >> 7;
        if (u > 3 - (filter_p1 && filter_q1)) {
            continue;
        }

        t *= 1 << 2;
        if (filter_p1 && filter_q1) {
            t += src[-2 * step] - src[1 * step];
        }

        diff = RV34_CLIP_SYMM((t + 4) >> 3, lim_p0q0);
        src[-1 * step] = av_clip_uint8(src[-1 * step] + diff);
        src[0 * step] = av_clip_uint8(src[0 * step] - diff);

        if (filter_p1 && RV34_ABS(diff_p1p2) <= beta) {
            t = (diff_p1p0 + diff_p1p2 - diff) >> 1;
            src[-2 * step] = av_clip_uint8(src[-2 * step] - RV34_CLIP_SYMM(t, lim_p1));
        }

        if (filter_q1 && RV34_ABS(diff_q1q2) <= beta) {
            t = (diff_q1q0 + diff_q1q2 + diff) >> 1;
            src[1 * step] = av_clip_uint8(src[1 * step] - RV34_CLIP_SYMM(t, lim_q1));
        }
    }
}

static inline void rv40_strong_loop_filter(uint8_t* src, const int step, const ptrdiff_t stride,
                                           const int alpha, const int lims, const int dmode, const int chroma)
{
    // dither values for the deblocking filter: left/top, then right/bottom
    static const uint8_t rv40_dither_l[16] = {
        0x40, 0x50, 0x20, 0x60, 0x30, 0x50, 0x40, 0x30,
        0x50, 0x40, 0x50, 0x30, 0x60, 0x20, 0x50, 0x40
    };
    static const uint8_t rv40_dither_r[16] = {
        0x40, 0x30, 0x60, 0x20, 0x50, 0x30, 0x30, 0x40,
        0x40, 0x40, 0x50, 0x30, 0x20, 0x60, 0x30, 0x40
    };

    for (int i = 0; i < 4; i++, src += stride) {
        int sflag, p0, q0, p1, q1;
        int t = src[0 * step] - src[-1 * step];

        if (!t) {
            continue;
        }

        sflag = (alpha * RV34_ABS(t)) >> 7;
        if (sflag > 1) {
            continue;
        }

        p0 = (25 * src[-3 * step] + 26 * src[-2 * step] + 26 * src[-1 * step] +
              26 * src[0 * step] + 25 * src[1 * step] +
              rv40_dither_l[dmode + i]) >> 7;

        q0 = (25 * src[-2 * step] + 26 * src[-1 * step] + 26 * src[0 * step] +
              26 * src[1 * step] + 25 * src[2 * step] +
              rv40_dither_r[dmode + i]) >> 7;

        if (sflag) {
            p0 = av_clip(p0, src[-1 * step] - lims, src[-1 * step] + lims);
            q0 = av_clip(q0, src[0 * step] - lims, src[0 * step] + lims);
        }

        p1 = (25 * src[-4 * step] + 26 * src[-3 * step] + 26 * src[-2 * step] + 26 * p0 +
              25 * src[0 * step] + rv40_dither_l[dmode + i]) >> 7;
        q1 = (25 * src[-1 * step] + 26 * q0 + 26 * src[1 * step] + 26 * src[2 * step] +
              25 * src[3 * step] + rv40_dither_r[dmode + i]) >> 7;

        if (sflag) {
            p1 = av_clip(p1, src[-2 * step] - lims, src[-2 * step] + lims);
            q1 = av_clip(q1, src[1 * step] - lims, src[1 * step] + lims);
        }

        src[-2 * step] = p1;
        src[-1 * step] = p0;
        src[0 * step] = q0;
        src[1 * step] = q1;

        if (!chroma) {
            src[-3 * step] = (25 * src[-1 * step] + 26 * src[-2 * step] +
                              51 * src[-3 * step] + 26 * src[-4 * step] + 64) >> 7;
            src[2 * step] = (25 * src[0 * step] + 26 * src[1 * step] +
                             51 * src[2 * step] + 26 * src[3 * step] + 64) >> 7;
        }
    }
}

static inline int rv40_loop_filter_strength(uint8_t* src, int step, ptrdiff_t stride,
                                            int beta, int beta2, int edge, int* p1, int* q1)
{
    int sum_p1p0 = 0, sum_q1q0 = 0, sum_p1p2 = 0, sum_q1q2 = 0;
    int strong0 = 0, strong1 = 0;
    uint8_t* ptr;
    int i;

    for (i = 0, ptr = src; i < 4; i++, ptr += stride) {
        sum_p1p0 += ptr[-2 * step] - ptr[-1 * step];
        sum_q1q0 += ptr[1 * step] - ptr[0 * step];
    }

    *p1 = RV34_ABS(sum_p1p0) < (beta << 2);
    *q1 = RV34_ABS(sum_q1q0) < (beta << 2);

    if (!*p1 && !*q1) {
        return 0;
    }

    if (!edge) {
        return 0;
    }

    for (i = 0, ptr = src; i < 4; i++, ptr += stride) {
        sum_p1p2 += ptr[-2 * step] - ptr[-3 * step];
        sum_q1q2 += ptr[1 * step] - ptr[2 * step];
    }

    strong0 = *p1 && (RV34_ABS(sum_p1p2) < beta2);
    strong1 = *q1 && (RV34_ABS(sum_q1q2) < beta2);

    return strong0 && strong1;
}

} // namespace rv34

#endif // RV34_DSP_H
