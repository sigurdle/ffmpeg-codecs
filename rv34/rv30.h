/*
    RealVideo 3 (RV30): what differs from RV40 -- C++ transcription of FFmpeg release/8.1
    libavcodec/rv30.c (slice header, intra types, macroblock info, the loop filter) on rv34.h.

    Copyright (c) 2007 Konstantin Shishkov (rv30.c); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    rv30_decode_mb_info is transcribed but not run until step D2 decodes P and B pictures.
*/

#ifndef RV34_RV30_H
#define RV34_RV30_H

#include "rv34.h"
#include "rv30data.h"

namespace rv34 {

static int rv30_parse_slice_header(Rv34Decoder* r, GetBits* gb, SliceInfo* si);
static int rv30_decode_intra_types(Rv34Decoder* r, GetBits* gb, int8_t* dst);
static int rv30_decode_mb_info(Rv34Decoder* r);
static void rv30_loop_filter(Rv34Decoder* r, int row);

// rv30_decode_init: registers the RV30 callbacks. False where the extradata is too small.
static bool rv30_init(Rv34Decoder* r)
{
    if (r->extradata_size < 2) {
        return false;
    }
    r->rv30 = 1;
    r->max_rpr = r->extradata[1] & 7;
    r->parse_slice_header = rv30_parse_slice_header;
    r->decode_intra_types = rv30_decode_intra_types;
    r->decode_mb_info     = rv30_decode_mb_info;
    r->loop_filter        = rv30_loop_filter;
    r->luma_dc_quant_i = rv30_luma_dc_quant;
    r->luma_dc_quant_p = rv30_luma_dc_quant;
    return true;
}

static int rv30_parse_slice_header(Rv34Decoder* r, GetBits* gb, SliceInfo* si)
{
    int w, h;
    int mb_size;
    int rpr;

    memset(si, 0, sizeof(SliceInfo));
    if (get_bits(gb, 3)) {
        return -1;
    }
    si->type = get_bits(gb, 2);
    if (si->type == 1) si->type = 0;
    if (get_bits1(gb)) {
        return -1;
    }
    si->quant = get_bits(gb, 5);
    skip_bits1(gb);
    si->pts = get_bits(gb, 13);
    rpr = get_bits(gb, (r->max_rpr ? 31 - __builtin_clz((unsigned)r->max_rpr) : 0) + 1);
    if (rpr) {
        if (rpr > r->max_rpr) {
            return RV34_ERR_DATA;
        }

        if (r->extradata_size < rpr * 2 + 8) {
            return RV34_ERR_DATA;
        }

        w = r->extradata[6 + rpr * 2] << 2;
        h = r->extradata[7 + rpr * 2] << 2;
    } else {
        w = r->orig_width;
        h = r->orig_height;
    }
    si->width  = w;
    si->height = h;
    mb_size = ((w + 15) >> 4) * ((h + 15) >> 4);
    si->start = rv34_get_start_offset(gb, mb_size);
    skip_bits1(gb);
    return 0;
}

// Decode 4x4 intra types array.
static int rv30_decode_intra_types(Rv34Decoder* r, GetBits* gb, int8_t* dst)
{
    int i, j, k;

    for (i = 0; i < 4; i++, dst += r->intra_types_stride - 4) {
        for (j = 0; j < 4; j += 2) {
            unsigned code = get_interleaved_ue_golomb(gb) << 1;
            if (code > 80U * 2U) {
                return -1;
            }
            for (k = 0; k < 2; k++) {
                int A = dst[-r->intra_types_stride] + 1;
                int B = dst[-1] + 1;
                *dst++ = rv30_itype_from_context[A * 90 + B * 9 + rv30_itype_code[code + k]];
                if (dst[-1] == 9) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

// Decode macroblock information. (Step D2 runs it.)
static int rv30_decode_mb_info(Rv34Decoder* r)
{
    static const int rv30_p_types[6] = { RV34_MB_SKIP, RV34_MB_P_16x16, RV34_MB_P_8x8, -1, RV34_MB_TYPE_INTRA, RV34_MB_TYPE_INTRA16x16 };
    static const int rv30_b_types[6] = { RV34_MB_SKIP, RV34_MB_B_DIRECT, RV34_MB_B_FORWARD, RV34_MB_B_BACKWARD, RV34_MB_TYPE_INTRA, RV34_MB_TYPE_INTRA16x16 };
    GetBits* const gb = &r->gb;
    unsigned code = get_interleaved_ue_golomb(gb);

    if (code > 11) {
        return -1;
    }
    if (code > 5) {
        code -= 6;      // "dquant needed"
    }
    if (r->pict_type != PICT_TYPE_B) {
        return rv30_p_types[code];
    } else {
        return rv30_b_types[code];
    }
}

static inline void rv30_weak_loop_filter(uint8_t* src, const int step, const int stride, const int lim)
{
    int i, diff;

    for (i = 0; i < 4; i++) {
        diff = ((src[-2 * step] - src[1 * step]) - (src[-1 * step] - src[0 * step]) * 4) >> 3;
        diff = av_clip(diff, -lim, lim);
        src[-1 * step] = av_clip_uint8(src[-1 * step] + diff);
        src[ 0 * step] = av_clip_uint8(src[ 0 * step] - diff);
        src += stride;
    }
}

static void rv30_loop_filter(Rv34Decoder* r, int row)
{
    Picture* const pic = r->cur_pic;
    int mb_pos, mb_x;
    int i, j, k;
    uint8_t *Y, *C;
    int loc_lim, cur_lim, left_lim = 0, top_lim = 0;

    mb_pos = row * r->mb_stride;
    for (mb_x = 0; mb_x < r->mb_width; mb_x++, mb_pos++) {
        int mbtype = pic->mb_type[mb_pos];
        if (RV34_IS_INTRA(mbtype) || RV34_IS_SEPARATE_DC(mbtype)) {
            r->deblock_coefs[mb_pos] = 0xFFFF;
        }
        if (RV34_IS_INTRA(mbtype)) {
            r->cbp_chroma[mb_pos] = 0xFF;
        }
    }

    /* all vertical edges are filtered first
     * and horizontal edges are filtered on the next iteration
     */
    mb_pos = row * r->mb_stride;
    for (mb_x = 0; mb_x < r->mb_width; mb_x++, mb_pos++) {
        cur_lim = rv30_loop_filt_lim[pic->qscale_table[mb_pos]];
        if (mb_x) {
            left_lim = rv30_loop_filt_lim[pic->qscale_table[mb_pos - 1]];
        }
        for (j = 0; j < 16; j += 4) {
            Y = pic->data[0] + mb_x * 16 + (row * 16 + j) * r->linesize + 4 * !mb_x;
            for (i = !mb_x; i < 4; i++, Y += 4) {
                int ij = i + j;
                loc_lim = 0;
                if (r->deblock_coefs[mb_pos] & (1 << ij)) {
                    loc_lim = cur_lim;
                } else if (!i && r->deblock_coefs[mb_pos - 1] & (1 << (ij + 3))) {
                    loc_lim = left_lim;
                } else if ( i && r->deblock_coefs[mb_pos]     & (1 << (ij - 1))) {
                    loc_lim = cur_lim;
                }
                if (loc_lim) {
                    rv30_weak_loop_filter(Y, 1, r->linesize, loc_lim);
                }
            }
        }
        for (k = 0; k < 2; k++) {
            int cur_cbp, left_cbp = 0;
            cur_cbp = (r->cbp_chroma[mb_pos] >> (k * 4)) & 0xF;
            if (mb_x) {
                left_cbp = (r->cbp_chroma[mb_pos - 1] >> (k * 4)) & 0xF;
            }
            for (j = 0; j < 8; j += 4) {
                C = pic->data[k + 1] + mb_x * 8 + (row * 8 + j) * r->uvlinesize + 4 * !mb_x;
                for (i = !mb_x; i < 2; i++, C += 4) {
                    int ij = i + (j >> 1);
                    loc_lim = 0;
                    if (cur_cbp & (1 << ij)) {
                        loc_lim = cur_lim;
                    } else if (!i && left_cbp & (1 << (ij + 1))) {
                        loc_lim = left_lim;
                    } else if ( i && cur_cbp  & (1 << (ij - 1))) {
                        loc_lim = cur_lim;
                    }
                    if (loc_lim) {
                        rv30_weak_loop_filter(C, 1, r->uvlinesize, loc_lim);
                    }
                }
            }
        }
    }
    mb_pos = row * r->mb_stride;
    for (mb_x = 0; mb_x < r->mb_width; mb_x++, mb_pos++) {
        cur_lim = rv30_loop_filt_lim[pic->qscale_table[mb_pos]];
        if (row) {
            top_lim = rv30_loop_filt_lim[pic->qscale_table[mb_pos - r->mb_stride]];
        }
        for (j = 4 * !row; j < 16; j += 4) {
            Y = pic->data[0] + mb_x * 16 + (row * 16 + j) * r->linesize;
            for (i = 0; i < 4; i++, Y += 4) {
                int ij = i + j;
                loc_lim = 0;
                if (r->deblock_coefs[mb_pos] & (1 << ij)) {
                    loc_lim = cur_lim;
                } else if (!j && r->deblock_coefs[mb_pos - r->mb_stride] & (1 << (ij + 12))) {
                    loc_lim = top_lim;
                } else if ( j && r->deblock_coefs[mb_pos]                & (1 << (ij - 4))) {
                    loc_lim = cur_lim;
                }
                if (loc_lim) {
                    rv30_weak_loop_filter(Y, r->linesize, 1, loc_lim);
                }
            }
        }
        for (k = 0; k < 2; k++) {
            int cur_cbp, top_cbp = 0;
            cur_cbp = (r->cbp_chroma[mb_pos] >> (k * 4)) & 0xF;
            if (row) {
                top_cbp = (r->cbp_chroma[mb_pos - r->mb_stride] >> (k * 4)) & 0xF;
            }
            for (j = 4 * !row; j < 8; j += 4) {
                C = pic->data[k + 1] + mb_x * 8 + (row * 8 + j) * r->uvlinesize;
                for (i = 0; i < 2; i++, C += 4) {
                    int ij = i + (j >> 1);
                    loc_lim = 0;
                    if (r->cbp_chroma[mb_pos] & (1 << ij)) {
                        loc_lim = cur_lim;
                    } else if (!j && top_cbp & (1 << (ij + 2))) {
                        loc_lim = top_lim;
                    } else if ( j && cur_cbp & (1 << (ij - 2))) {
                        loc_lim = cur_lim;
                    }
                    if (loc_lim) {
                        rv30_weak_loop_filter(C, r->uvlinesize, 1, loc_lim);
                    }
                }
            }
        }
    }
}

} // namespace rv34

#endif // RV34_RV30_H
