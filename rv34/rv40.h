/*
    RealVideo 4 (RV40): what differs from RV30 -- C++ transcription of FFmpeg release/8.1
    libavcodec/rv40.c (slice header, intra types, macroblock info, the loop filter) on rv34.h.

    Copyright (c) 2007 Konstantin Shishkov (rv40.c); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    rv40_decode_mb_info is transcribed but not run until step D2 decodes P and B pictures.
*/

#ifndef RV34_RV40_H
#define RV34_RV40_H

#include "rv34.h"
#include "rv40vlc2.h"
#include "rv40data.h"

namespace rv34 {

static Vlc aic_top_vlc;
static Vlc aic_mode1_vlc[AIC_MODE1_NUM], aic_mode2_vlc[AIC_MODE2_NUM];
static Vlc ptype_vlc[NUM_PTYPE_VLCS], btype_vlc[NUM_BTYPE_VLCS];

static bool rv40_init_tables(void);
static int rv40_parse_slice_header(Rv34Decoder* r, GetBits* gb, SliceInfo* si);
static int rv40_decode_intra_types(Rv34Decoder* r, GetBits* gb, int8_t* dst);
static int rv40_decode_mb_info(Rv34Decoder* r);
static void rv40_loop_filter(Rv34Decoder* r, int row);

// rv40_decode_init: registers the RV40 callbacks. False where the tables could not be built.
static bool rv40_init(Rv34Decoder* r)
{
    r->rv30 = 0;
    r->parse_slice_header = rv40_parse_slice_header;
    r->decode_intra_types = rv40_decode_intra_types;
    r->decode_mb_info     = rv40_decode_mb_info;
    r->loop_filter        = rv40_loop_filter;
    r->luma_dc_quant_i = rv40_luma_dc_quant[0];
    r->luma_dc_quant_p = rv40_luma_dc_quant[1];
    return rv40_init_tables();
}

/**
 * Get stored dimension from bitstream.
 *
 * If the width/height is the standard one then it's coded as a 3-bit index.
 * Otherwise it is coded as escaped 8-bit portions.
 */
static int get_dimension(GetBits* gb, const int* dim)
{
    int t   = get_bits(gb, 3);
    int val = dim[t];
    if (val < 0) {
        val = dim[get_bits1(gb) - val];
    }
    if (!val) {
        do {
            if (get_bits_left(gb) < 8) {
                return RV34_ERR_DATA;
            }
            t = get_bits(gb, 8);
            val += t << 2;
        } while (t == 0xFF);
    }
    return val;
}

static int rv40_parse_slice_header(Rv34Decoder* r, GetBits* gb, SliceInfo* si)
{
    int w = r->width, h = r->height;
    int mb_size;

    memset(si, 0, sizeof(SliceInfo));
    if (get_bits1(gb)) {
        return RV34_ERR_DATA;
    }
    si->type = get_bits(gb, 2);
    if (si->type == 1) si->type = 0;
    si->quant = get_bits(gb, 5);
    if (get_bits(gb, 2)) {
        return RV34_ERR_DATA;
    }
    si->vlc_set = get_bits(gb, 2);
    skip_bits1(gb);
    si->pts = get_bits(gb, 13);
    if (!si->type || !get_bits1(gb)) {
        // rv40_parse_picture_size
        w = get_dimension(gb, rv40_standard_widths);
        h = get_dimension(gb, rv40_standard_heights);
    }
    if (!Rv34Decoder::check_size(w, h)) {
        return RV34_ERR_DATA;
    }
    si->width  = w;
    si->height = h;
    mb_size = ((w + 15) >> 4) * ((h + 15) >> 4);
    si->start = rv34_get_start_offset(gb, mb_size);

    return 0;
}

// Decode 4x4 intra types array.
static int rv40_decode_intra_types(Rv34Decoder* r, GetBits* gb, int8_t* dst)
{
    int i, j, k, v;
    int A, B, C;
    int pattern;
    int8_t* ptr;

    for (i = 0; i < 4; i++, dst += r->intra_types_stride) {
        if (!i && r->first_slice_line) {
            pattern = get_vlc(gb, &aic_top_vlc);
            dst[0] = (pattern >> 2) & 2;
            dst[1] = (pattern >> 1) & 2;
            dst[2] =  pattern       & 2;
            dst[3] = (pattern << 1) & 2;
            continue;
        }
        ptr = dst;
        for (j = 0; j < 4; j++) {
            /* Coefficients are read using VLC chosen by the prediction pattern
             * The first one (used for retrieving a pair of coefficients) is
             * constructed from the top, top right and left coefficients
             * The second one (used for retrieving only one coefficient) is
             * top + 10 * left.
             */
            A = ptr[-r->intra_types_stride + 1]; // it won't be used for the last coefficient in a row
            B = ptr[-r->intra_types_stride];
            C = ptr[-1];
            pattern = A + B * (1 << 4) + C * (1 << 8);
            for (k = 0; k < MODE2_PATTERNS_NUM; k++) {
                if (pattern == rv40_aic_table_index[k]) {
                    break;
                }
            }
            if (j < 3 && k < MODE2_PATTERNS_NUM) { //pattern is found, decoding 2 coefficients
                v = get_vlc(gb, &aic_mode2_vlc[k]);
                ptr[0] = (int8_t)(v & 0xFF);
                ptr[1] = (int8_t)(v >> 8);
                ptr += 2;
                j++;
            } else {
                if (B != -1 && C != -1) {
                    v = get_vlc(gb, &aic_mode1_vlc[B + C * 10]);
                } else { // tricky decoding
                    v = 0;
                    switch (C) {
                    case -1: // code 0 -> 1, 1 -> 0
                        if (B < 2) {
                            v = get_bits1(gb) ^ 1;
                        }
                        break;
                    case  0:
                    case  2: // code 0 -> 2, 1 -> 0
                        v = (get_bits1(gb) ^ 1) << 1;
                        break;
                    }
                }
                *ptr++ = v;
            }
        }
    }
    return 0;
}

// Decode macroblock information. (Step D2 runs it.)
static int rv40_decode_mb_info(Rv34Decoder* r)
{
    GetBits* const gb = &r->gb;
    int q, i;
    int prev_type = 0;
    int mb_pos = r->mb_x + r->mb_y * r->mb_stride;

    if (!r->mb_skip_run) {
        r->mb_skip_run = get_interleaved_ue_golomb(gb) + 1;
        if (r->mb_skip_run > (unsigned)r->mb_num) {
            return -1;
        }
    }

    if (--r->mb_skip_run) {
        return RV34_MB_SKIP;
    }

    if (r->avail_cache[6 - 4]) {
        int blocks[RV34_MB_TYPES] = {0};
        int count = 0;
        if (r->avail_cache[6 - 1]) {
            blocks[r->mb_type[mb_pos - 1]]++;
        }
        blocks[r->mb_type[mb_pos - r->mb_stride]]++;
        if (r->avail_cache[6 - 2]) {
            blocks[r->mb_type[mb_pos - r->mb_stride + 1]]++;
        }
        if (r->avail_cache[6 - 5]) {
            blocks[r->mb_type[mb_pos - r->mb_stride - 1]]++;
        }
        for (i = 0; i < RV34_MB_TYPES; i++) {
            if (blocks[i] > count) {
                count = blocks[i];
                prev_type = i;
                if (count > 1) {
                    break;
                }
            }
        }
    } else if (r->avail_cache[6 - 1]) {
        prev_type = r->mb_type[mb_pos - 1];
    }

    if (r->pict_type == PICT_TYPE_P) {
        prev_type = block_num_to_ptype_vlc_num[prev_type];
        q = get_vlc(gb, &ptype_vlc[prev_type]);
        if (q < PBTYPE_ESCAPE) {
            return q;
        }
        q = get_vlc(gb, &ptype_vlc[prev_type]);     // "Dquant for P-frame"
    } else {
        prev_type = block_num_to_btype_vlc_num[prev_type];
        q = get_vlc(gb, &btype_vlc[prev_type]);
        if (q < PBTYPE_ESCAPE) {
            return q;
        }
        q = get_vlc(gb, &btype_vlc[prev_type]);     // "Dquant for B-frame"
    }
    return 0;
}

// ---- the loop filter --------------------------------------------------------------------------------

enum RV40BlockPos {
    POS_CUR,
    POS_TOP,
    POS_LEFT,
    POS_BOTTOM,
};

#define MASK_CUR          0x0001
#define MASK_RIGHT        0x0008
#define MASK_BOTTOM       0x0010
#define MASK_TOP          0x1000
#define MASK_Y_TOP_ROW    0x000F
#define MASK_Y_LAST_ROW   0xF000
#define MASK_Y_LEFT_COL   0x1111
#define MASK_Y_RIGHT_COL  0x8888
#define MASK_C_TOP_ROW    0x0003
#define MASK_C_LAST_ROW   0x000C
#define MASK_C_LEFT_COL   0x0005
#define MASK_C_RIGHT_COL  0x000A

// `dir` 0 filters across a horizontal edge (the rows above and below src), 1 across a vertical one.
static void rv40_adaptive_loop_filter(uint8_t* src, int stride, int dmode,
                                      int lim_q1, int lim_p1,
                                      int alpha, int beta, int beta2,
                                      int chroma, int edge, int dir)
{
    const int step = dir ? 1 : stride, along = dir ? stride : 1;
    int filter_p1, filter_q1;
    int strong;
    int lims;

    strong = rv40_loop_filter_strength(src, step, along, beta, beta2, edge, &filter_p1, &filter_q1);

    lims = filter_p1 + filter_q1 + ((lim_q1 + lim_p1) >> 1) + 1;

    if (strong) {
        rv40_strong_loop_filter(src, step, along, alpha, lims, dmode, chroma);
    } else if (filter_p1 & filter_q1) {
        rv40_weak_loop_filter(src, step, along, 1, 1, alpha, beta, lims, lim_q1, lim_p1);
    } else if (filter_p1 | filter_q1) {
        rv40_weak_loop_filter(src, step, along, filter_p1, filter_q1,
                              alpha, beta, lims >> 1, lim_q1 >> 1, lim_p1 >> 1);
    }
}

// RV40 loop filtering function
static void rv40_loop_filter(Rv34Decoder* r, int row)
{
    static const int neighbor_offs_x[4] = { 0,  0, -1, 0 };
    static const int neighbor_offs_y[4] = { 0, -1,  0, 1 };
    Picture* const pic = r->cur_pic;
    int mb_pos, mb_x;
    int i, j, k;
    uint8_t *Y, *C;
    int alpha, beta, betaY, betaC;
    int q;
    int mbtype[4];   // current macroblock and its neighbors types
    /*
     * flags indicating that macroblock can be filtered with strong filter
     * it is set only for intra coded MB and MB with DCs coded separately
     */
    int mb_strong[4];
    int clip[4];     // MB filter clipping value calculated from filtering strength
    /*
     * coded block patterns for luma part of current macroblock and its neighbors
     * Format:
     * LSB corresponds to the top left block,
     * each nibble represents one row of subblocks.
     */
    int cbp[4];
    /*
     * coded block patterns for chroma part of current macroblock and its neighbors
     * Format is the same as for luma with two subblocks in a row.
     */
    int uvcbp[4][2];
    /*
     * This mask represents the pattern of luma subblocks that should be filtered
     * in addition to the coded ones because they lie at the edge of
     * 8x8 block with different enough motion vectors
     */
    unsigned mvmasks[4];

    mb_pos = row * r->mb_stride;
    for (mb_x = 0; mb_x < r->mb_width; mb_x++, mb_pos++) {
        int mbtype0 = pic->mb_type[mb_pos];
        if (RV34_IS_INTRA(mbtype0) || RV34_IS_SEPARATE_DC(mbtype0)) {
            r->cbp_luma  [mb_pos] = r->deblock_coefs[mb_pos] = 0xFFFF;
        }
        if (RV34_IS_INTRA(mbtype0)) {
            r->cbp_chroma[mb_pos] = 0xFF;
        }
    }
    mb_pos = row * r->mb_stride;
    for (mb_x = 0; mb_x < r->mb_width; mb_x++, mb_pos++) {
        int y_h_deblock, y_v_deblock;
        int c_v_deblock[2], c_h_deblock[2];
        int clip_left;
        int avail[4];
        unsigned y_to_deblock;
        int c_to_deblock[2];

        q = pic->qscale_table[mb_pos];
        alpha = rv40_alpha_tab[q];
        beta  = rv40_beta_tab [q];
        betaY = betaC = beta * 3;
        if (r->width * r->height <= 176 * 144) {
            betaY += beta;
        }

        avail[0] = 1;
        avail[1] = row;
        avail[2] = mb_x;
        avail[3] = row < r->mb_height - 1;
        for (i = 0; i < 4; i++) {
            if (avail[i]) {
                int pos = mb_pos + neighbor_offs_x[i] + neighbor_offs_y[i] * r->mb_stride;
                mvmasks[i] = r->deblock_coefs[pos];
                mbtype [i] = pic->mb_type[pos];
                cbp    [i] = r->cbp_luma[pos];
                uvcbp[i][0] = r->cbp_chroma[pos] & 0xF;
                uvcbp[i][1] = r->cbp_chroma[pos] >> 4;
            } else {
                mvmasks[i] = 0;
                mbtype [i] = mbtype[0];
                cbp    [i] = 0;
                uvcbp[i][0] = uvcbp[i][1] = 0;
            }
            mb_strong[i] = RV34_IS_INTRA(mbtype[i]) || RV34_IS_SEPARATE_DC(mbtype[i]);
            clip[i] = rv40_filter_clip_tbl[mb_strong[i] + 1][q];
        }
        y_to_deblock =  mvmasks[POS_CUR]
                     | (mvmasks[POS_BOTTOM] << 16);
        /* This pattern contains bits signalling that horizontal edges of
         * the current block can be filtered.
         * That happens when either of adjacent subblocks is coded or lies on
         * the edge of 8x8 blocks with motion vectors differing by more than
         * 3/4 pel in any component (any edge orientation for some reason).
         */
        y_h_deblock =   y_to_deblock
                    | ((cbp[POS_CUR]                           <<  4) & ~MASK_Y_TOP_ROW)
                    | ((cbp[POS_TOP]        & MASK_Y_LAST_ROW) >> 12);
        /* This pattern contains bits signalling that vertical edges of
         * the current block can be filtered.
         * That happens when either of adjacent subblocks is coded or lies on
         * the edge of 8x8 blocks with motion vectors differing by more than
         * 3/4 pel in any component (any edge orientation for some reason).
         */
        y_v_deblock =   y_to_deblock
                    | ((cbp[POS_CUR]                      << 1) & ~MASK_Y_LEFT_COL)
                    | ((cbp[POS_LEFT] & MASK_Y_RIGHT_COL) >> 3);
        if (!mb_x) {
            y_v_deblock &= ~MASK_Y_LEFT_COL;
        }
        if (!row) {
            y_h_deblock &= ~MASK_Y_TOP_ROW;
        }
        if (row == r->mb_height - 1 || (mb_strong[POS_CUR] | mb_strong[POS_BOTTOM])) {
            y_h_deblock &= ~(MASK_Y_TOP_ROW << 16);
        }
        /* Calculating chroma patterns is similar and easier since there is
         * no motion vector pattern for them.
         */
        for (i = 0; i < 2; i++) {
            c_to_deblock[i] = (uvcbp[POS_BOTTOM][i] << 4) | uvcbp[POS_CUR][i];
            c_v_deblock[i] =   c_to_deblock[i]
                           | ((uvcbp[POS_CUR] [i]                       << 1) & ~MASK_C_LEFT_COL)
                           | ((uvcbp[POS_LEFT][i]   & MASK_C_RIGHT_COL) >> 1);
            c_h_deblock[i] =   c_to_deblock[i]
                           | ((uvcbp[POS_TOP][i]    & MASK_C_LAST_ROW)  >> 2)
                           |  (uvcbp[POS_CUR][i]                        << 2);
            if (!mb_x) {
                c_v_deblock[i] &= ~MASK_C_LEFT_COL;
            }
            if (!row) {
                c_h_deblock[i] &= ~MASK_C_TOP_ROW;
            }
            if (row == r->mb_height - 1 || (mb_strong[POS_CUR] | mb_strong[POS_BOTTOM])) {
                c_h_deblock[i] &= ~(MASK_C_TOP_ROW << 4);
            }
        }

        for (j = 0; j < 16; j += 4) {
            Y = pic->data[0] + mb_x * 16 + (row * 16 + j) * r->linesize;
            for (i = 0; i < 4; i++, Y += 4) {
                int ij = i + j;
                int clip_cur = y_to_deblock & (MASK_CUR << ij) ? clip[POS_CUR] : 0;
                int dither = j ? ij : i * 4;

                // if bottom block is coded then we can filter its top edge
                // (or bottom edge of this block, which is the same)
                if (y_h_deblock & (MASK_BOTTOM << ij)) {
                    rv40_adaptive_loop_filter(Y + 4 * r->linesize,
                                              r->linesize, dither,
                                              y_to_deblock & (MASK_BOTTOM << ij) ? clip[POS_CUR] : 0,
                                              clip_cur, alpha, beta, betaY,
                                              0, 0, 0);
                }
                // filter left block edge in ordinary mode (with low filtering strength)
                if (y_v_deblock & (MASK_CUR << ij) && (i || !(mb_strong[POS_CUR] | mb_strong[POS_LEFT]))) {
                    if (!i) {
                        clip_left = mvmasks[POS_LEFT] & (MASK_RIGHT << j) ? clip[POS_LEFT] : 0;
                    } else {
                        clip_left = y_to_deblock & (MASK_CUR << (ij - 1)) ? clip[POS_CUR] : 0;
                    }
                    rv40_adaptive_loop_filter(Y, r->linesize, dither,
                                              clip_cur,
                                              clip_left,
                                              alpha, beta, betaY, 0, 0, 1);
                }
                // filter top edge of the current macroblock when filtering strength is high
                if (!j && y_h_deblock & (MASK_CUR << i) && (mb_strong[POS_CUR] | mb_strong[POS_TOP])) {
                    rv40_adaptive_loop_filter(Y, r->linesize, dither,
                                              clip_cur,
                                              mvmasks[POS_TOP] & (MASK_TOP << i) ? clip[POS_TOP] : 0,
                                              alpha, beta, betaY, 0, 1, 0);
                }
                // filter left block edge in edge mode (with high filtering strength)
                if (y_v_deblock & (MASK_CUR << ij) && !i && (mb_strong[POS_CUR] | mb_strong[POS_LEFT])) {
                    clip_left = mvmasks[POS_LEFT] & (MASK_RIGHT << j) ? clip[POS_LEFT] : 0;
                    rv40_adaptive_loop_filter(Y, r->linesize, dither,
                                              clip_cur,
                                              clip_left,
                                              alpha, beta, betaY, 0, 1, 1);
                }
            }
        }
        for (k = 0; k < 2; k++) {
            for (j = 0; j < 2; j++) {
                C = pic->data[k + 1] + mb_x * 8 + (row * 8 + j * 4) * r->uvlinesize;
                for (i = 0; i < 2; i++, C += 4) {
                    int ij = i + j * 2;
                    int clip_cur = c_to_deblock[k] & (MASK_CUR << ij) ? clip[POS_CUR] : 0;
                    if (c_h_deblock[k] & (MASK_CUR << (ij + 2))) {
                        int clip_bot = c_to_deblock[k] & (MASK_CUR << (ij + 2)) ? clip[POS_CUR] : 0;
                        rv40_adaptive_loop_filter(C + 4 * r->uvlinesize, r->uvlinesize, i * 8,
                                                  clip_bot,
                                                  clip_cur,
                                                  alpha, beta, betaC, 1, 0, 0);
                    }
                    if ((c_v_deblock[k] & (MASK_CUR << ij)) && (i || !(mb_strong[POS_CUR] | mb_strong[POS_LEFT]))) {
                        if (!i) {
                            clip_left = uvcbp[POS_LEFT][k] & (MASK_CUR << (2 * j + 1)) ? clip[POS_LEFT] : 0;
                        } else {
                            clip_left = c_to_deblock[k]    & (MASK_CUR << (ij - 1))    ? clip[POS_CUR]  : 0;
                        }
                        rv40_adaptive_loop_filter(C, r->uvlinesize, j * 8,
                                                  clip_cur,
                                                  clip_left,
                                                  alpha, beta, betaC, 1, 0, 1);
                    }
                    if (!j && c_h_deblock[k] & (MASK_CUR << ij) && (mb_strong[POS_CUR] | mb_strong[POS_TOP])) {
                        int clip_top = uvcbp[POS_TOP][k] & (MASK_CUR << (ij + 2)) ? clip[POS_TOP] : 0;
                        rv40_adaptive_loop_filter(C, r->uvlinesize, i * 8,
                                                  clip_cur,
                                                  clip_top,
                                                  alpha, beta, betaC, 1, 1, 0);
                    }
                    if (c_v_deblock[k] & (MASK_CUR << ij) && !i && (mb_strong[POS_CUR] | mb_strong[POS_LEFT])) {
                        clip_left = uvcbp[POS_LEFT][k] & (MASK_CUR << (2 * j + 1)) ? clip[POS_LEFT] : 0;
                        rv40_adaptive_loop_filter(C, r->uvlinesize, j * 8,
                                                  clip_cur,
                                                  clip_left,
                                                  alpha, beta, betaC, 1, 1, 1);
                    }
                }
            }
        }
    }
}

// ---- the VLC tables (rv40_init_tables) --------------------------------------------------------------

// A table of {symbol, length} pairs.
static bool rv40_init_table(Vlc* vlc, int nb_bits, int nb_codes, const uint8_t (*tab)[2], VlcCode* scratch)
{
    return vlc_from_lengths(vlc, nb_bits, nb_codes, (const int8_t*)&tab[0][1], 2, &tab[0][0], nullptr, 2, scratch);
}

static bool rv40_init_tables(void)
{
    static int done = 0;
    static VlcCode scratch[AIC_MODE2_SIZE];
    bool ok = true;
    int i;

    if (done) {
        return true;
    }
    ok = ok && rv40_init_table(&aic_top_vlc, AIC_TOP_BITS, AIC_TOP_SIZE, rv40_aic_top_vlc_tab, scratch);
    for (i = 0; i < AIC_MODE1_NUM; i++) {
        // Every tenth VLC table is empty
        if ((i % 10) == 9) {
            continue;
        }
        ok = ok && rv40_init_table(&aic_mode1_vlc[i], AIC_MODE1_BITS, AIC_MODE1_SIZE, aic_mode1_vlc_tabs[i], scratch);
    }
    for (i = 0; i < AIC_MODE2_NUM; i++) {
        uint16_t syms[AIC_MODE2_SIZE];

        for (int j = 0; j < AIC_MODE2_SIZE; j++) {
            int first  = aic_mode2_vlc_syms[i][j] >> 4;
            int second = aic_mode2_vlc_syms[i][j] & 0xF;
            syms[j] = first | (second << 8);
        }
        ok = ok && vlc_from_lengths(&aic_mode2_vlc[i], AIC_MODE2_BITS, AIC_MODE2_SIZE,
                                    (const int8_t*)aic_mode2_vlc_bits[i], 1, nullptr, syms, 2, scratch);
    }
    for (i = 0; i < NUM_PTYPE_VLCS; i++) {
        ok = ok && rv40_init_table(&ptype_vlc[i], PTYPE_VLC_BITS, PTYPE_VLC_SIZE, ptype_vlc_tabs[i], scratch);
    }
    for (i = 0; i < NUM_BTYPE_VLCS; i++) {
        ok = ok && rv40_init_table(&btype_vlc[i], BTYPE_VLC_BITS, BTYPE_VLC_SIZE, btype_vlc_tabs[i], scratch);
    }
    done = ok;
    return ok;
}

} // namespace rv34

#endif // RV34_RV40_H
