/*
    RealVideo 3 and 4 (RV30, RV40), the shared engine -- C++ transcription of FFmpeg release/8.1
    libavcodec/rv34.c with the pieces of mpegvideo it runs on (the picture rotation, the per-picture
    macroblock arrays). rv30.h and rv40.h hold what differs between the two (slice header, intra types,
    macroblock info, loop filter) and set the four callbacks, as rv30.c and rv40.c do.

    Copyright (c) 2007 Mike Melanson, Konstantin Shishkov (rv34.c); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    Shared with the siblings by #include: the bit reader (../mpeg4/mp4_bits.h), the H.264-style intra
    prediction with its RV40 overrides (../svq3/svq3_intra.inc, H264PRED_RV40) and the interleaved
    exp-Golomb tables (../svq3/svq3_gen_tables.h).

    Input is FFmpeg's RealVideo packet (what libavformat/rmdec.c and fileformats/helpers/RealMediaDemux.js
    give): the slice count less one, then per slice a 32-bit little-endian flag and offset, then the slices.

    State of the port (#3681 step D1): intra pictures decode in full, loop filter included. A P or B
    picture returns RV34_ERR_UNSUP. Step D2 adds, at the places marked "D2:":
      - rv34_decode_inter_mb_header, rv34_decode_mv, rv34_pred_mv, rv34_pred_mv_b, rv34_pred_mv_rv3,
        calc_add_mv, rv34_pred_b_vector
      - rv34_mc, rv34_mc_1mv, rv34_mc_2mv, rv34_mc_2mv_skip, rv4_weight (and tmp_b_block)
      - rv34_decode_inter_macroblock, rv34_set_deblock_coef, is_mv_diff_gt_3
      - the B picture without a reference (faulty_b) and the dummy reference of a P picture with none
    Its state is already here: the pictures' motion_val, dmv, the pts and the B weights.

    Departures from rv34.c:
      - Error resilience (ff_er_frame_end) is not run: a slice that fails leaves the rest of its picture
        as it was.
      - No frame threading, no skip_frame.
      - The packet is copied with zero padding, and a slice may read into it past its own end (FFmpeg's
        reader stops 8 bits past the slice); a valid slice never does.
*/

#ifndef RV34_H
#define RV34_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "rv34_vlc.h"
#include "rv34_dsp.h"
#include "../svq3/svq3_gen_tables.h"
#include "rv34vlc.h"
#include "rv34data.h"

namespace rv34 {

static inline uint32_t AV_RN32A(const void* p) { return *(const uint32_t*)p; }
static inline void AV_WN32A(void* p, uint32_t v) { *(uint32_t*)p = v; }
#define H264PRED_RV40
#include "../svq3/svq3_intra.inc"

enum { RV34_OK = 0, RV34_ERR_DATA = -1, RV34_ERR_UNSUP = -2, RV34_ERR_MEM = -3 };

// AV_PICTURE_TYPE_*
enum { PICT_TYPE_I = 1, PICT_TYPE_P = 2, PICT_TYPE_B = 3 };

// mpegutils.h macroblock types, as the pictures' mb_type holds them.
enum {
    MB_TYPE_INTRA4x4    = 1 << 0,
    MB_TYPE_INTRA16x16  = 1 << 1,
    MB_TYPE_16x16       = 1 << 3,
    MB_TYPE_16x8        = 1 << 4,
    MB_TYPE_8x16        = 1 << 5,
    MB_TYPE_8x8         = 1 << 6,
    MB_TYPE_DIRECT2     = 1 << 8,
    MB_TYPE_FORWARD_MV  = 1 << 12,
    MB_TYPE_BACKWARD_MV = 1 << 13,
    MB_TYPE_BIDIR_MV    = MB_TYPE_FORWARD_MV | MB_TYPE_BACKWARD_MV,
    MB_TYPE_SKIP        = 1 << 17,
    MB_TYPE_INTRA       = MB_TYPE_INTRA4x4,
    MB_TYPE_SEPARATE_DC = 0x01000000,
};
#define RV34_IS_INTRA(a)       ((a) & 7)
#define RV34_IS_INTRA16x16(a)  ((a) & MB_TYPE_INTRA16x16)
#define RV34_IS_SEPARATE_DC(a) ((a) & MB_TYPE_SEPARATE_DC)

// RV30 and RV40 macroblock types
enum RV40BlockTypes {
    RV34_MB_TYPE_INTRA,      // Intra macroblock
    RV34_MB_TYPE_INTRA16x16, // Intra macroblock with DCs in a separate 4x4 block
    RV34_MB_P_16x16,         // P-frame macroblock, one motion frame
    RV34_MB_P_8x8,           // P-frame macroblock, 8x8 motion compensation partitions
    RV34_MB_B_FORWARD,       // B-frame macroblock, forward prediction
    RV34_MB_B_BACKWARD,      // B-frame macroblock, backward prediction
    RV34_MB_SKIP,            // Skipped block
    RV34_MB_B_DIRECT,        // Bidirectionally predicted B-frame macroblock, no motion vectors
    RV34_MB_P_16x8,          // P-frame macroblock, 16x8 motion compensation partitions
    RV34_MB_P_8x16,          // P-frame macroblock, 8x16 motion compensation partitions
    RV34_MB_B_BIDIR,         // Bidirectionally predicted B-frame macroblock, two motion vectors
    RV34_MB_P_MIX16x16,      // P-frame macroblock with DCs in a separate 4x4 block, one motion vector
    RV34_MB_TYPES
};

// VLC tables used by the decoder. Intra frame VLC sets do not contain some of those tables.
struct RV34VLC {
    Vlc cbppattern[2];     // VLCs used for pattern of coded block patterns decoding
    Vlc cbp[2][4];         // VLCs used for coded block patterns decoding
    Vlc first_pattern[4];  // VLCs used for decoding coefficients in the first subblock
    Vlc second_pattern[2]; // VLCs used for decoding coefficients in the subblocks 2 and 3
    Vlc third_pattern[2];  // VLCs used for decoding coefficients in the last subblock
    Vlc coefficient;       // VLCs used for decoding big coefficients
};

// essential slice information
struct SliceInfo {
    int type;              // slice type (intra, inter)
    int quant;             // quantizer used for this slice
    int vlc_set;           // VLCs used for this slice
    int start, end;        // start and end macroblocks of the slice
    int width;             // coded width
    int height;            // coded height
    int pts;               // frame timestamp
};

// One decoded picture with its per-macroblock arrays (MPVPicture).
struct Picture {
    uint8_t* base;                  // the planes' allocation
    uint8_t* data[3];
    int* mb_type_base;
    int* mb_type;                   // [mb_x + mb_y * mb_stride], MB_TYPE_*
    int8_t* qscale_table_base;
    int8_t* qscale_table;
    int16_t (*motion_val_base[2])[2];
    int16_t (*motion_val[2])[2];    // [dir][x + y * b8_stride], one per 8x8 block (D2)
    int width, height;              // the picture size it was decoded at
    int pict_type;
};

static RV34VLC intra_vlcs[NUM_INTRA_TABLES], inter_vlcs[NUM_INTER_TABLES];

static bool rv34_init_tables(void);

struct Rv34Decoder {
    // ---- what rv30.h / rv40.h set (rv30_decode_init, rv40_decode_init) ----
    int (*parse_slice_header)(Rv34Decoder* r, GetBits* gb, SliceInfo* si);
    int (*decode_mb_info)(Rv34Decoder* r);
    int (*decode_intra_types)(Rv34Decoder* r, GetBits* gb, int8_t* dst);
    void (*loop_filter)(Rv34Decoder* r, int row);
    const uint8_t* luma_dc_quant_i; // luma subblock DC quantizer for intraframes
    const uint8_t* luma_dc_quant_p; // luma subblock DC quantizer for interframes
    int rv30;                       // indicates which RV variant is currently decoded
    int max_rpr;
    int orig_width, orig_height;
    uint8_t* extradata;
    int extradata_size;

    // ---- the MpegEncContext members rv34.c uses ----
    int width, height;              // picture size
    int mb_width, mb_height, mb_stride, mb_num, b8_stride;
    int linesize, uvlinesize;
    int pict_type;
    int qscale;
    int mb_x, mb_y;
    int resync_mb_x, resync_mb_y;
    int first_slice_line;
    uint8_t* dest[3];
    Picture pool[3];
    Picture* cur_pic;
    Picture* last_pic;
    Picture* next_pic;
    Picture* out_pic;               // what the last decode_frame or drain output, or null

    // ---- RV34DecContext ----
    GetBits gb;
    int8_t* intra_types_hist;       // old block types, used for prediction
    int8_t* intra_types;            // block types
    int intra_types_stride;         // block types array stride
    const RV34VLC* cur_vlcs;        // VLC set used for current frame decoding
    SliceInfo si;                   // current slice information
    int mb_num_left;                // number of MBs left in this video packet
    int mb_skip_run;
    int* mb_type;                   // internal macroblock types
    int block_type;                 // current block type
    int luma_vlc;                   // which VLC set will be used for decoding of luma blocks
    int chroma_vlc;                 // which VLC set will be used for decoding of chroma blocks
    int is16;                       // current block has additional 16x16 specific features or not
    int dmv[4][2];                  // differential motion vectors for the current macroblock (D2)
    int cur_pts, last_pts, next_pts;
    int scaled_weight;
    int weight1, weight2;           // B-frame distance fractions (0.14) used in motion compensation
    int mv_weight1, mv_weight2;
    uint16_t* cbp_luma;             // CBP values for luma subblocks
    uint8_t* cbp_chroma;            // CBP values for chroma subblocks
    uint16_t* deblock_coefs;        // deblock coefficients for each macroblock
    int16_t block[16];
    uint32_t avail_cache[3 * 4];    // 8x8 block available flags (for MV prediction)

    uint8_t* in_buf;                // the packet, zero padded
    int in_cap;

    // ---- ff_rv34_decode_frame ---------------------------------------------------------------------
    // One packet. RV34_OK or an error; out_pic is the picture it output, if any: a B picture itself,
    // an I or P picture the reference before it.
    int decode_frame(const uint8_t* pkt, int pkt_size)
    {
        SliceInfo si0;
        int last = 0;

        out_pic = nullptr;
        if (pkt_size <= 0) {
            return RV34_ERR_DATA;
        }
        if (!set_input(pkt, pkt_size)) {
            return RV34_ERR_MEM;
        }
        const uint8_t* buf = in_buf;
        int buf_size = pkt_size;

        int slice_count = (*buf++) + 1;
        if (1 + 8 * slice_count > pkt_size) {
            return RV34_ERR_DATA;
        }
        const uint8_t* slices_hdr = buf + 4;
        buf += 8 * slice_count;
        buf_size -= 1 + 8 * slice_count;

        int offset = get_slice_offset(slices_hdr, 0, slice_count, buf_size);
        // parse first slice header to check whether this frame can be decoded
        if (offset < 0 || offset > buf_size) {
            return RV34_ERR_DATA;
        }
        init_get_bits(&gb, buf + offset, buf_size - offset);
        if (parse_slice_header(this, &gb, &si0) < 0 || si0.start) {
            return RV34_ERR_DATA;
        }
        // D2: inter pictures (and a B picture with no reference, rv34.c's faulty_b).
        if (si0.type) {
            return RV34_ERR_UNSUP;
        }

        // first slice
        if (width != si0.width || height != si0.height || !cbp_luma) {
            if (!check_size(si0.width, si0.height)) {
                return RV34_ERR_DATA;
            }
            if (!set_size(si0.width, si0.height)) {
                return RV34_ERR_MEM;
            }
        }
        pict_type = si0.type ? si0.type : PICT_TYPE_I;
        if (!frame_start()) {
            return RV34_ERR_MEM;
        }
        cur_pts = si0.pts;
        if (pict_type != PICT_TYPE_B) {
            last_pts = next_pts;
            next_pts = cur_pts;
        } else {
            int refdist = get_pts_diff(next_pts, last_pts);
            int dist0   = get_pts_diff(cur_pts,  last_pts);
            int dist1   = get_pts_diff(next_pts, cur_pts);

            if (!refdist) {
                mv_weight1 = mv_weight2 = weight1 = weight2 = 8192;
                scaled_weight = 0;
            } else {
                mv_weight1 = (dist0 << 14) / refdist;
                mv_weight2 = (dist1 << 14) / refdist;
                if ((mv_weight1 | mv_weight2) & 511) {
                    weight1 = mv_weight1;
                    weight2 = mv_weight2;
                    scaled_weight = 0;
                } else {
                    weight1 = mv_weight1 >> 9;
                    weight2 = mv_weight2 >> 9;
                    scaled_weight = 1;
                }
            }
        }
        mb_x = mb_y = 0;

        for (int i = 0; i < slice_count; i++) {
            int off  = get_slice_offset(slices_hdr, i,     slice_count, buf_size);
            int off1 = get_slice_offset(slices_hdr, i + 1, slice_count, buf_size);
            int size;

            if (off < 0 || off > off1 || off1 > buf_size) {
                break;
            }
            size = off1 - off;

            si.end = mb_width * mb_height;
            mb_num_left = mb_x + mb_y * mb_width - si.start;

            if (i + 1 < slice_count) {
                int off2 = get_slice_offset(slices_hdr, i + 2, slice_count, buf_size);
                if (off2 < off1 || off2 > buf_size) {
                    break;
                }
                init_get_bits(&gb, buf + off1, buf_size - off1);
                if (parse_slice_header(this, &gb, &si0) < 0) {
                    size = off2 - off;
                } else {
                    si.end = si0.start;
                }
            }
            last = decode_slice(si.end, buf + off, size);
            if (last) {
                break;
            }
        }

        if (last) {
            if (loop_filter) {
                loop_filter(this, mb_height - 1);
            }
            finish_frame();
        }
        return RV34_OK;
    }

    // The empty packet at the end of the stream: outputs the last reference picture.
    void drain()
    {
        out_pic = next_pic;
        next_pic = nullptr;
    }

    // ff_mpeg_flush: drops the pictures, for a seek.
    void flush()
    {
        cur_pic = last_pic = next_pic = out_pic = nullptr;
        mb_x = mb_y = 0;
        mb_num_left = 0;
    }

    // rv34_decode_slice. 1 where the slice ended the picture, 0 where more slices follow, negative
    // for an error.
    int decode_slice(int end, const uint8_t* buf, int buf_size)
    {
        int mb_pos, slice_type;
        int res;

        init_get_bits(&gb, buf, buf_size);
        res = parse_slice_header(this, &gb, &si);
        if (res < 0) {
            return -1;
        }

        slice_type = si.type ? si.type : PICT_TYPE_I;
        if (slice_type != pict_type) {
            return RV34_ERR_DATA;
        }
        if (width != si.width || height != si.height) {
            return RV34_ERR_DATA;
        }

        si.end = end;
        qscale = si.quant;
        mb_num_left = si.end - si.start;
        mb_skip_run = 0;

        mb_pos = mb_x + mb_y * mb_width;
        if (si.start != mb_pos) {
            mb_x = si.start % mb_width;
            mb_y = si.start / mb_width;
        }
        memset(intra_types_hist, -1, intra_types_stride * 4 * 2 * sizeof(*intra_types_hist));
        first_slice_line = 1;
        resync_mb_x = mb_x;
        resync_mb_y = mb_y;

        while (!check_slice_end()) {
            dest[0] = cur_pic->data[0] + mb_y * 16 * linesize + mb_x * 16;
            dest[1] = cur_pic->data[1] + mb_y * 8 * uvlinesize + mb_x * 8;
            dest[2] = cur_pic->data[2] + mb_y * 8 * uvlinesize + mb_x * 8;

            // D2: rv34_decode_inter_macroblock where si.type is set.
            res = decode_intra_macroblock(intra_types + mb_x * 4 + 4);
            if (res < 0) {
                return -1;
            }
            if (++mb_x == mb_width) {
                mb_x = 0;
                mb_y++;

                memmove(intra_types_hist, intra_types, intra_types_stride * 4 * sizeof(*intra_types_hist));
                memset(intra_types, -1, intra_types_stride * 4 * sizeof(*intra_types_hist));

                if (loop_filter && mb_y >= 2) {
                    loop_filter(this, mb_y - 2);
                }
            }
            if (mb_x == resync_mb_x) {
                first_slice_line = 0;
            }
            mb_num_left--;
        }

        return mb_y == mb_height;
    }

    int check_slice_end()
    {
        int bits;
        if (mb_y >= mb_height) {
            return 1;
        }
        if (!mb_num_left) {
            return 1;
        }
        if (mb_skip_run > 1) {
            return 0;
        }
        bits = get_bits_left(&gb);
        if (bits <= 0 || (bits < 8 && !show_bits(&gb, bits))) {
            return 1;
        }
        return 0;
    }

    // ---- macroblock reconstruction ----------------------------------------------------------------

    int decode_intra_macroblock(int8_t* intra_types_mb)
    {
        int cbp, dist;
        int mb_pos = mb_x + mb_y * mb_stride;

        // Calculate which neighbors are available.
        set_avail_cache(mb_pos, &dist);

        qscale = si.quant;
        cbp = decode_intra_mb_header(intra_types_mb);
        cbp_luma  [mb_pos] = cbp;
        cbp_chroma[mb_pos] = cbp >> 16;
        deblock_coefs[mb_pos] = 0xFFFF;
        cur_pic->qscale_table[mb_pos] = qscale;

        if (cbp == -1) {
            return -1;
        }

        if (is16) {
            output_i16x16(intra_types_mb, cbp);
            return 0;
        }

        output_intra(intra_types_mb, cbp);
        return 0;
    }

    // The neighbor availability both macroblock decoders start with.
    void set_avail_cache(int mb_pos, int* pdist)
    {
        int dist;
        memset(avail_cache, 0, sizeof(avail_cache));
        avail_cache[6] = avail_cache[7] = avail_cache[10] = avail_cache[11] = 1;
        dist = (mb_x - resync_mb_x) + (mb_y - resync_mb_y) * mb_width;
        if (mb_x && dist) {
            avail_cache[5] =
            avail_cache[9] = cur_pic->mb_type[mb_pos - 1];
        }
        if (dist >= mb_width) {
            avail_cache[2] =
            avail_cache[3] = cur_pic->mb_type[mb_pos - mb_stride];
        }
        if (((mb_x + 1) < mb_width) && dist >= mb_width - 1) {
            avail_cache[4] = cur_pic->mb_type[mb_pos - mb_stride + 1];
        }
        if (mb_x && dist > mb_width) {
            avail_cache[1] = cur_pic->mb_type[mb_pos - mb_stride - 1];
        }
        *pdist = dist;
    }

    void output_i16x16(int8_t* intra_types_mb, int cbp)
    {
        int16_t block16[16];
        int q_dc = rv34_qscale_tab[luma_dc_quant_i[qscale]],
            q_ac = rv34_qscale_tab[qscale];
        uint8_t* dst = dest[0];
        int16_t* const ptr = block;
        int i, j, itype, has_ac;

        memset(block16, 0, 16 * sizeof(*block16));

        has_ac = rv34_decode_block(block16, &gb, cur_vlcs, 3, 0, q_dc, q_dc, q_ac);
        if (has_ac) {
            rv34_inv_transform_noround(block16);
        } else {
            rv34_inv_transform_dc_noround(block16);
        }

        itype = ittrans16[intra_types_mb[0]];
        itype = adjust_pred16(itype, avail_cache[6 - 4], avail_cache[6 - 1]);
        rv40_pred16x16[itype](dst, linesize);

        for (j = 0; j < 4; j++) {
            for (i = 0; i < 4; i++, cbp >>= 1) {
                int dc = block16[i + j * 4];

                if (cbp & 1) {
                    has_ac = rv34_decode_block(ptr, &gb, cur_vlcs, luma_vlc, 0, q_ac, q_ac, q_ac);
                } else {
                    has_ac = 0;
                }

                if (has_ac) {
                    ptr[0] = dc;
                    rv34_idct_add(dst + 4 * i, linesize, ptr);
                } else {
                    rv34_idct_dc_add(dst + 4 * i, linesize, dc);
                }
            }

            dst += 4 * linesize;
        }

        itype = ittrans16[intra_types_mb[0]];
        if (itype == PLANE_PRED8x8) {
            itype = DC_PRED8x8;
        }
        itype = adjust_pred16(itype, avail_cache[6 - 4], avail_cache[6 - 1]);

        q_dc = rv34_qscale_tab[rv34_chroma_quant[1][qscale]];
        q_ac = rv34_qscale_tab[rv34_chroma_quant[0][qscale]];

        for (j = 1; j < 3; j++) {
            dst = dest[j];
            rv40_pred8x8[itype](dst, uvlinesize);
            for (i = 0; i < 4; i++, cbp >>= 1) {
                uint8_t* pdst;
                if (!(cbp & 1)) {
                    continue;
                }
                pdst = dst + (i & 1) * 4 + (i & 2) * 2 * uvlinesize;

                process_block(pdst, uvlinesize, chroma_vlc, 1, q_dc, q_ac);
            }
        }
    }

    void output_intra(int8_t* intra_types_mb, int cbp)
    {
        uint8_t* dst = dest[0];
        int avail[6 * 8] = {0};
        int i, j, k;
        int idx, q_ac, q_dc;

        // Set neighbor information.
        if (avail_cache[1]) {
            avail[0] = 1;
        }
        if (avail_cache[2]) {
            avail[1] = avail[2] = 1;
        }
        if (avail_cache[3]) {
            avail[3] = avail[4] = 1;
        }
        if (avail_cache[4]) {
            avail[5] = 1;
        }
        if (avail_cache[5]) {
            avail[8] = avail[16] = 1;
        }
        if (avail_cache[9]) {
            avail[24] = avail[32] = 1;
        }

        q_ac = rv34_qscale_tab[qscale];
        for (j = 0; j < 4; j++) {
            idx = 9 + j * 8;
            for (i = 0; i < 4; i++, cbp >>= 1, dst += 4, idx++) {
                pred_4x4_block(dst, linesize, ittrans[intra_types_mb[i]], avail[idx - 8], avail[idx - 1], avail[idx + 7], avail[idx - 7]);
                avail[idx] = 1;
                if (!(cbp & 1)) {
                    continue;
                }

                process_block(dst, linesize, luma_vlc, 0, q_ac, q_ac);
            }
            dst += linesize * 4 - 4 * 4;
            intra_types_mb += intra_types_stride;
        }

        intra_types_mb -= intra_types_stride * 4;

        q_dc = rv34_qscale_tab[rv34_chroma_quant[1][qscale]];
        q_ac = rv34_qscale_tab[rv34_chroma_quant[0][qscale]];

        for (k = 0; k < 2; k++) {
            dst = dest[1 + k];
            avail_cache[6] = avail_cache[7] = avail_cache[10] = avail_cache[11] = 0;

            for (j = 0; j < 2; j++) {
                uint32_t* acache = avail_cache + 6 + j * 4;
                for (i = 0; i < 2; i++, cbp >>= 1, acache++) {
                    int itype = ittrans[intra_types_mb[i * 2 + j * 2 * intra_types_stride]];
                    pred_4x4_block(dst + 4 * i, uvlinesize, itype, acache[-4], acache[-1], !i && !j, acache[-3]);
                    acache[0] = 1;

                    if (!(cbp & 1)) {
                        continue;
                    }

                    process_block(dst + 4 * i, uvlinesize, chroma_vlc, 1, q_dc, q_ac);
                }

                dst += 4 * uvlinesize;
            }
        }
    }

    // Perform 4x4 intra prediction.
    static void pred_4x4_block(uint8_t* dst, int stride, int itype, int up, int left, int down, int right)
    {
        uint8_t* prev = dst - stride + 4;
        uint32_t topleft;

        if (!up && !left) {
            itype = DC_128_PRED;
        } else if (!up) {
            if (itype == VERT_PRED) itype = HOR_PRED;
            if (itype == DC_PRED)   itype = LEFT_DC_PRED;
        } else if (!left) {
            if (itype == HOR_PRED)  itype = VERT_PRED;
            if (itype == DC_PRED)   itype = TOP_DC_PRED;
            if (itype == DIAG_DOWN_LEFT_PRED) itype = DIAG_DOWN_LEFT_PRED_RV40_NODOWN;
        }
        if (!down) {
            if (itype == DIAG_DOWN_LEFT_PRED) itype = DIAG_DOWN_LEFT_PRED_RV40_NODOWN;
            if (itype == HOR_UP_PRED) itype = HOR_UP_PRED_RV40_NODOWN;
            if (itype == VERT_LEFT_PRED) itype = VERT_LEFT_PRED_RV40_NODOWN;
        }
        if (!right && up) {
            topleft = dst[-stride + 3] * 0x01010101u;
            prev = (uint8_t*)&topleft;
        }
        rv40_pred4x4[itype](dst, prev, stride);
    }

    static inline int adjust_pred16(int itype, int up, int left)
    {
        if (!up && !left) {
            itype = DC_128_PRED8x8;
        } else if (!up) {
            if (itype == PLANE_PRED8x8) itype = HOR_PRED8x8;
            if (itype == VERT_PRED8x8)  itype = HOR_PRED8x8;
            if (itype == DC_PRED8x8)    itype = LEFT_DC_PRED8x8;
        } else if (!left) {
            if (itype == PLANE_PRED8x8) itype = VERT_PRED8x8;
            if (itype == HOR_PRED8x8)   itype = VERT_PRED8x8;
            if (itype == DC_PRED8x8)    itype = TOP_DC_PRED8x8;
        }
        return itype;
    }

    inline void process_block(uint8_t* pdst, int stride, int fc, int sc, int q_dc, int q_ac)
    {
        int16_t* const ptr = block;
        int has_ac = rv34_decode_block(ptr, &gb, cur_vlcs, fc, sc, q_dc, q_ac, q_ac);
        if (has_ac) {
            rv34_idct_add(pdst, stride, ptr);
        } else {
            rv34_idct_dc_add(pdst, stride, ptr[0]);
            ptr[0] = 0;
        }
    }

    // ---- bitstream parsing ------------------------------------------------------------------------

    // Decode intra macroblock header and return CBP in case of success, -1 otherwise.
    int decode_intra_mb_header(int8_t* intra_types_mb)
    {
        int mb_pos = mb_x + mb_y * mb_stride;
        int t;

        is16 = get_bits1(&gb);
        if (is16) {
            cur_pic->mb_type[mb_pos] = MB_TYPE_INTRA16x16;
            block_type = RV34_MB_TYPE_INTRA16x16;
            t = get_bits(&gb, 2);
            for (int j = 0; j < 4; j++) {
                memset(intra_types_mb + j * intra_types_stride, t, 4);
            }
            luma_vlc = 2;
        } else {
            if (!rv30) {
                get_bits1(&gb);     // 0: "Need DQUANT"
            }
            cur_pic->mb_type[mb_pos] = MB_TYPE_INTRA;
            block_type = RV34_MB_TYPE_INTRA;
            if (decode_intra_types(this, &gb, intra_types_mb) < 0) {
                return -1;
            }
            luma_vlc = 1;
        }

        chroma_vlc = 0;
        cur_vlcs = choose_vlc_set(si.quant, si.vlc_set, 0);

        return rv34_decode_cbp(&gb, cur_vlcs, is16);
    }

    // D2: rv34_decode_inter_mb_header, the motion vector prediction and the motion compensation.

    // Select VLC set for decoding from current quantizer, modifier and frame type.
    static inline const RV34VLC* choose_vlc_set(int quant, int mod, int type)
    {
        if (mod == 2 && quant < 19) quant += 10;
        else if (mod && quant < 26) quant += 5;
        return type ? &inter_vlcs[rv34_quant_to_vlc_set[1][quant]]
                    : &intra_vlcs[rv34_quant_to_vlc_set[0][quant]];
    }

    // Decode coded block pattern.
    static int rv34_decode_cbp(GetBits* gb, const RV34VLC* vlc, int table)
    {
        int pattern, code, cbp = 0;
        int ones;
        static const int cbp_masks[3] = {0x100000, 0x010000, 0x110000};
        static const int shifts[4] = { 0, 2, 8, 10 };
        const int* curshift = shifts;
        int i, t, mask;

        code = get_vlc(gb, &vlc->cbppattern[table]);
        pattern = code & 0xF;
        code >>= 4;

        ones = rv34_count_ones[pattern];

        for (mask = 8; mask; mask >>= 1, curshift++) {
            if (pattern & mask) {
                cbp |= get_vlc(gb, &vlc->cbp[table][ones]) << curshift[0];
            }
        }

        for (i = 0; i < 4; i++) {
            t = (modulo_three_table[code] >> (6 - 2 * i)) & 3;
            if (t == 1) {
                cbp |= cbp_masks[get_bits1(gb)] << i;
            }
            if (t == 2) {
                cbp |= cbp_masks[2] << i;
            }
        }
        return cbp;
    }

    /*
     * Decode coefficients for 4x4 block.
     *
     * This is done by filling 2x2 subblocks with decoded coefficients
     * in this order (the same for subblocks and subblock coefficients):
     *  o--o
     *    /
     *   /
     *  o--o
     */
    static int rv34_decode_block(int16_t* dst, GetBits* gb, const RV34VLC* rvlc,
                                 int fc, int sc, int q_dc, int q_ac1, int q_ac2)
    {
        int code, pattern, has_ac = 1;

        code = get_vlc(gb, &rvlc->first_pattern[fc]);

        pattern = code & 0x7;

        code >>= 3;

        if (modulo_three_table[code] & 0x3F) {
            decode_subblock3(dst, code, gb, &rvlc->coefficient, q_dc, q_ac1, q_ac2);
        } else {
            decode_subblock1(dst, code, gb, &rvlc->coefficient, q_dc);
            if (!pattern) {
                return 0;
            }
            has_ac = 0;
        }

        if (pattern & 4) {
            code = get_vlc(gb, &rvlc->second_pattern[sc]);
            decode_subblock(dst + 4 * 0 + 2, code, 0, gb, &rvlc->coefficient, q_ac2);
        }
        if (pattern & 2) { // Looks like coefficients 1 and 2 are swapped for this block
            code = get_vlc(gb, &rvlc->second_pattern[sc]);
            decode_subblock(dst + 4 * 2 + 0, code, 1, gb, &rvlc->coefficient, q_ac2);
        }
        if (pattern & 1) {
            code = get_vlc(gb, &rvlc->third_pattern[sc]);
            decode_subblock(dst + 4 * 2 + 2, code, 0, gb, &rvlc->coefficient, q_ac2);
        }
        return has_ac | pattern;
    }

    // Decode 2x2 subblock of coefficients.
    static inline void decode_subblock(int16_t* dst, int code, const int is_block2,
                                       GetBits* gb, const Vlc* vlc, int q)
    {
        int flags = modulo_three_table[code];

        decode_coeff(    dst + 0 * 4 + 0, (flags >> 6)    , 3, gb, vlc, q);
        if (is_block2) {
            decode_coeff(dst + 1 * 4 + 0, (flags >> 4) & 3, 2, gb, vlc, q);
            decode_coeff(dst + 0 * 4 + 1, (flags >> 2) & 3, 2, gb, vlc, q);
        } else {
            decode_coeff(dst + 0 * 4 + 1, (flags >> 4) & 3, 2, gb, vlc, q);
            decode_coeff(dst + 1 * 4 + 0, (flags >> 2) & 3, 2, gb, vlc, q);
        }
        decode_coeff(    dst + 1 * 4 + 1, (flags >> 0) & 3, 2, gb, vlc, q);
    }

    // Decode a single coefficient.
    static inline void decode_subblock1(int16_t* dst, int code, GetBits* gb, const Vlc* vlc, int q)
    {
        int coeff = modulo_three_table[code] >> 6;
        decode_coeff(dst, coeff, 3, gb, vlc, q);
    }

    static inline void decode_subblock3(int16_t* dst, int code, GetBits* gb, const Vlc* vlc,
                                        int q_dc, int q_ac1, int q_ac2)
    {
        int flags = modulo_three_table[code];

        decode_coeff(dst + 0 * 4 + 0, (flags >> 6)    , 3, gb, vlc, q_dc);
        decode_coeff(dst + 0 * 4 + 1, (flags >> 4) & 3, 2, gb, vlc, q_ac1);
        decode_coeff(dst + 1 * 4 + 0, (flags >> 2) & 3, 2, gb, vlc, q_ac1);
        decode_coeff(dst + 1 * 4 + 1, (flags >> 0) & 3, 2, gb, vlc, q_ac2);
    }

    // Get one coefficient value from the bitstream and store it.
    static inline void decode_coeff(int16_t* dst, int coef, int esc, GetBits* gb, const Vlc* vlc, int q)
    {
        if (coef) {
            if (coef == esc) {
                coef = get_vlc(gb, vlc);
                if (coef > 23) {
                    coef -= 23;
                    coef = 22 + ((1 << coef) | get_bits(gb, coef));
                }
                coef += esc;
            }
            if (get_bits1(gb)) {
                coef = -coef;
            }
            *dst = (coef * q + 8) >> 4;
        }
    }

    // ---- pictures and sizes -----------------------------------------------------------------------

    // ff_mpv_frame_start: a non-B picture becomes the next reference and the one before it the last.
    bool frame_start()
    {
        Picture* fresh = nullptr;
        if (pict_type != PICT_TYPE_B) {
            for (int i = 0; i < 3 && !fresh; i++) {
                if (&pool[i] != next_pic) {
                    fresh = &pool[i];
                }
            }
            last_pic = next_pic;
            next_pic = fresh;
        } else {
            for (int i = 0; i < 3 && !fresh; i++) {
                if (&pool[i] != next_pic && &pool[i] != last_pic) {
                    fresh = &pool[i];
                }
            }
        }
        cur_pic = fresh;
        if (!fresh->base && !alloc_picture(fresh)) {
            return false;
        }
        fresh->width = width;
        fresh->height = height;
        fresh->pict_type = pict_type;
        return true;
    }

    // finish_frame: what the picture just decoded outputs.
    void finish_frame()
    {
        mb_num_left = 0;
        if (pict_type == PICT_TYPE_B) {
            out_pic = cur_pic;
        } else if (last_pic) {
            out_pic = last_pic;
        }
    }

    // av_image_check_size
    static bool check_size(int w, int h)
    {
        return w > 0 && h > 0 && (int64_t)(w + 128) * (h + 128) < INT32_MAX / 8;
    }

    // ff_mpv_common_frame_size_change and rv34_decoder_realloc: every array for a new picture size.
    // The pictures before it are dropped.
    bool set_size(int w, int h)
    {
        free_arrays();
        width = w;
        height = h;
        mb_width = (w + 15) >> 4;
        mb_height = (h + 15) >> 4;
        mb_stride = mb_width + 1;
        b8_stride = mb_width * 2 + 1;
        mb_num = mb_width * mb_height;
        linesize = mb_width * 16;
        uvlinesize = mb_width * 8;

        intra_types_stride = mb_width * 4 + 4;
        cbp_chroma       = (uint8_t*)calloc(mb_stride * mb_height, sizeof(*cbp_chroma));
        cbp_luma         = (uint16_t*)calloc(mb_stride * mb_height, sizeof(*cbp_luma));
        deblock_coefs    = (uint16_t*)calloc(mb_stride * mb_height, sizeof(*deblock_coefs));
        intra_types_hist = (int8_t*)malloc(intra_types_stride * 4 * 2 * sizeof(*intra_types_hist));
        mb_type          = (int*)calloc(mb_stride * mb_height, sizeof(*mb_type));
        if (!(cbp_chroma && cbp_luma && deblock_coefs && intra_types_hist && mb_type)) {
            free_arrays();
            return false;
        }
        intra_types = intra_types_hist + intra_types_stride * 4;
        return true;
    }

    // The planes have two rows of padding above and below: the 4x4 predictors of a top row of
    // macroblocks read the row above (rv34.c reads FFmpeg's frame padding there).
    bool alloc_picture(Picture* p)
    {
        const int ysize = linesize * mb_height * 16, csize = uvlinesize * mb_height * 8;
        const int pad = 2 * linesize;
        const int mbs = mb_stride * (mb_height + 2) + 2;
        const int mvs = b8_stride * (mb_height * 2 + 2) + 2;
        p->base = (uint8_t*)calloc(ysize + 2 * csize + 4 * pad, 1);
        p->mb_type_base = (int*)calloc(mbs, sizeof(int));
        p->qscale_table_base = (int8_t*)calloc(mbs, 1);
        p->motion_val_base[0] = (int16_t (*)[2])calloc(mvs, sizeof(int16_t[2]));
        p->motion_val_base[1] = (int16_t (*)[2])calloc(mvs, sizeof(int16_t[2]));
        if (!(p->base && p->mb_type_base && p->qscale_table_base && p->motion_val_base[0] && p->motion_val_base[1])) {
            free_picture(p);
            return false;
        }
        p->data[0] = p->base + pad;
        p->data[1] = p->data[0] + ysize + pad;
        p->data[2] = p->data[1] + csize + pad;
        p->mb_type = p->mb_type_base + mb_stride + 1;
        p->qscale_table = p->qscale_table_base + mb_stride + 1;
        p->motion_val[0] = p->motion_val_base[0] + b8_stride + 1;
        p->motion_val[1] = p->motion_val_base[1] + b8_stride + 1;
        return true;
    }

    static void free_picture(Picture* p)
    {
        free(p->base);
        free(p->mb_type_base);
        free(p->qscale_table_base);
        free(p->motion_val_base[0]);
        free(p->motion_val_base[1]);
        memset(p, 0, sizeof(*p));
    }

    // rv34_decoder_free, and the pictures.
    void free_arrays()
    {
        free(intra_types_hist);
        free(mb_type);
        free(cbp_luma);
        free(cbp_chroma);
        free(deblock_coefs);
        intra_types_hist = intra_types = nullptr;
        mb_type = nullptr;
        cbp_luma = nullptr;
        cbp_chroma = nullptr;
        deblock_coefs = nullptr;
        for (int i = 0; i < 3; i++) {
            free_picture(&pool[i]);
        }
        cur_pic = last_pic = next_pic = out_pic = nullptr;
        mb_num_left = 0;
    }

    // ff_rv34_decode_init: the tables and the arrays for the container's picture size.
    bool init(int w, int h, const uint8_t* extra, int extra_size)
    {
        if (!rv34_init_tables()) {
            return false;
        }
        rv40_pred_init();
        extradata = (uint8_t*)calloc(extra_size + 1, 1);
        if (!extradata) {
            return false;
        }
        memcpy(extradata, extra, extra_size);
        extradata_size = extra_size;
        orig_width = w;
        orig_height = h;
        if (check_size(w, h) && !set_size(w, h)) {
            return false;
        }
        return true;
    }

    // ff_rv34_decode_end
    void close()
    {
        free_arrays();
        free(extradata);
        free(in_buf);
        extradata = nullptr;
        in_buf = nullptr;
        in_cap = 0;
    }

    // ---- the packet -------------------------------------------------------------------------------

    enum { IN_PADDING = 4096 };     // more than the most a macroblock can read past its slice's end (about 1.5 KB)

    bool set_input(const uint8_t* pkt, int pkt_size)
    {
        if (pkt_size + IN_PADDING > in_cap) {
            free(in_buf);
            in_cap = pkt_size + IN_PADDING + 65536;
            in_buf = (uint8_t*)malloc(in_cap);
            if (!in_buf) {
                in_cap = 0;
                return false;
            }
        }
        memcpy(in_buf, pkt, pkt_size);
        memset(in_buf + pkt_size, 0, IN_PADDING);
        return true;
    }

    // `buf` points 4 bytes into the slice table (at the first offset).
    static int get_slice_offset(const uint8_t* buf, int n, int slice_count, int buf_size)
    {
        if (n < slice_count) {
            const uint8_t* p = buf + n * 8;
            const uint32_t flag = (uint32_t)p[-4] | ((uint32_t)p[-3] << 8) | ((uint32_t)p[-2] << 16) | ((uint32_t)p[-1] << 24);
            return flag == 1 ? (int)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24))
                             : (int)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
        }
        return buf_size;
    }

    static int get_pts_diff(int a, int b) { return (a - b + 8192) & 0x1FFF; }

    // mapping of RV30/40 intra prediction types to standard H.264 types
    static constexpr int ittrans[9] = {
        DC_PRED, VERT_PRED, HOR_PRED, DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_LEFT_PRED,
        VERT_RIGHT_PRED, VERT_LEFT_PRED, HOR_UP_PRED, HOR_DOWN_PRED,
    };

    // mapping of RV30/40 intra 16x16 prediction types to standard H.264 types
    static constexpr int ittrans16[4] = {
        DC_PRED8x8, VERT_PRED8x8, HOR_PRED8x8, PLANE_PRED8x8,
    };
};

// Decode starting slice position.
static int rv34_get_start_offset(GetBits* gb, int mb_size)
{
    int i;
    for (i = 0; i < 5; i++) {
        if (rv34_mb_max_sizes[i] >= mb_size - 1) {
            break;
        }
    }
    return get_bits(gb, rv34_mb_bits_sizes[i]);
}

// golomb.h, the non-cached reader's branch.
static inline unsigned get_interleaved_ue_golomb(GetBits* gb)
{
    uint32_t buf = get_cache(gb);

    if (buf & 0xAA800000) {
        buf >>= 32 - 8;
        skip_bits(gb, ff_interleaved_golomb_vlc_len[buf]);

        return ff_interleaved_ue_golomb_vlc_code[buf];
    } else {
        unsigned ret = 1;

        do {
            buf >>= 32 - 8;
            skip_bits(gb, ff_interleaved_golomb_vlc_len[buf] < 8 ? ff_interleaved_golomb_vlc_len[buf] : 8);

            if (ff_interleaved_golomb_vlc_len[buf] != 9) {
                ret <<= (ff_interleaved_golomb_vlc_len[buf] - 1) >> 1;
                ret  |= ff_interleaved_dirac_golomb_vlc_code[buf];
                break;
            }
            ret = (ret << 4) | ff_interleaved_dirac_golomb_vlc_code[buf];
            buf = get_cache(gb);
        } while (ret < 0x8000000U && get_bits_left(gb) > 0);

        return ret - 1;
    }
}

// ---- the VLC tables (rv34_init_tables) --------------------------------------------------------------

// Generate VLC from codeword lengths (zeroes are accepted); `syms` are the symbols, or null for 0, 1, 2...
static bool rv34_gen_vlc(const uint8_t* bits, int size, Vlc* vlc, const uint8_t* syms)
{
    static VlcCode cw[MAX_VLC_SIZE];
    int counts[17] = {0}, codes[17];
    int maxbits = 0, n = 0;

    for (int i = 0; i < size; i++) {
        counts[bits[i]]++;
    }

    /* bits[0] is zero for some tables, i.e. syms actually starts at 1.
     * So we reset it here. The code assigned to this element is 0x00. */
    codes[0] = counts[0] = 0;
    for (int i = 0; i < 16; i++) {
        codes[i + 1] = (codes[i] + counts[i]) << 1;
        if (counts[i]) {
            maxbits = i;
        }
    }
    for (int i = 0; i < size; i++) {
        const int code = codes[bits[i]]++;
        if (bits[i]) {
            cw[n].code = (uint32_t)code;
            cw[n].len = bits[i];
            cw[n].sym = syms ? syms[i] : i;
            n++;
        }
    }
    return vlc_build(vlc, cw, n, maxbits < 9 ? maxbits : 9);
}

static bool rv34_init_tables(void)
{
    static int done = 0;
    bool ok = true;
    int i, j, k;

    if (done) {
        return true;
    }
    for (i = 0; i < NUM_INTRA_TABLES; i++) {
        for (j = 0; j < 2; j++) {
            ok = ok && rv34_gen_vlc(rv34_table_intra_cbppat   [i][j], CBPPAT_VLC_SIZE,   &intra_vlcs[i].cbppattern[j],     nullptr);
            ok = ok && rv34_gen_vlc(rv34_table_intra_secondpat[i][j], OTHERBLK_VLC_SIZE, &intra_vlcs[i].second_pattern[j], nullptr);
            ok = ok && rv34_gen_vlc(rv34_table_intra_thirdpat [i][j], OTHERBLK_VLC_SIZE, &intra_vlcs[i].third_pattern[j],  nullptr);
            for (k = 0; k < 4; k++) {
                ok = ok && rv34_gen_vlc(rv34_table_intra_cbp[i][j + k * 2], CBP_VLC_SIZE, &intra_vlcs[i].cbp[j][k], rv34_cbp_code);
            }
        }
        for (j = 0; j < 4; j++) {
            ok = ok && rv34_gen_vlc(rv34_table_intra_firstpat[i][j], FIRSTBLK_VLC_SIZE, &intra_vlcs[i].first_pattern[j], nullptr);
        }
        ok = ok && rv34_gen_vlc(rv34_intra_coeff[i], COEFF_VLC_SIZE, &intra_vlcs[i].coefficient, nullptr);
    }

    for (i = 0; i < NUM_INTER_TABLES; i++) {
        ok = ok && rv34_gen_vlc(rv34_inter_cbppat[i], CBPPAT_VLC_SIZE, &inter_vlcs[i].cbppattern[0], nullptr);
        for (j = 0; j < 4; j++) {
            ok = ok && rv34_gen_vlc(rv34_inter_cbp[i][j], CBP_VLC_SIZE, &inter_vlcs[i].cbp[0][j], rv34_cbp_code);
        }
        for (j = 0; j < 2; j++) {
            ok = ok && rv34_gen_vlc(rv34_table_inter_firstpat [i][j], FIRSTBLK_VLC_SIZE, &inter_vlcs[i].first_pattern[j],  nullptr);
            ok = ok && rv34_gen_vlc(rv34_table_inter_secondpat[i][j], OTHERBLK_VLC_SIZE, &inter_vlcs[i].second_pattern[j], nullptr);
            ok = ok && rv34_gen_vlc(rv34_table_inter_thirdpat [i][j], OTHERBLK_VLC_SIZE, &inter_vlcs[i].third_pattern[j],  nullptr);
        }
        ok = ok && rv34_gen_vlc(rv34_inter_coeff[i], COEFF_VLC_SIZE, &inter_vlcs[i].coefficient, nullptr);
    }
    done = ok;
    return ok;
}

} // namespace rv34

#endif // RV34_H
