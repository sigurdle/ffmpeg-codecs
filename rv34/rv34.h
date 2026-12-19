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

    State of the port (#3681 steps D1 and D2): I, P and B pictures decode in full, loop filter included.
    The motion compensation kernels are in rv34_mc.h.

    Departures from rv34.c:
      - Error resilience (ff_er_frame_end) is not run: a slice that fails leaves the rest of its picture
        as it was.
      - No frame threading, no skip_frame.
      - A picture row is mb_width * 16 samples (at least 32), with no border: every block that reaches
        outside the macroblock area goes through the edge emulation, as FFmpeg's does (its h_edge_pos
        and v_edge_pos are the macroblock area too).
      - tmp_b_block_uv holds its four chroma blocks one below the other (rv34.c puts two side by side).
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
#include "rv34_mc.h"
#include "../svq3/svq3_gen_tables.h"
#include "rv34vlc.h"
#include "rv34data.h"

namespace rv34 {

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
#define RV34_IS_SKIP(a)        ((a) & MB_TYPE_SKIP)
#define RV34_IS_16X8(a)        ((a) & MB_TYPE_16x8)
#define RV34_IS_8X16(a)        ((a) & MB_TYPE_8x16)
#define RV34_IS_8X8(a)         ((a) & MB_TYPE_8x8)

#define INVALID_VLC 0x80000000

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
    int16_t (*motion_val[2])[2];    // [dir][x + y * b8_stride], one per 8x8 block
    int width, height;              // the picture size it was decoded at
    int pict_type;
};

static RV34VLC intra_vlcs[NUM_INTRA_TABLES], inter_vlcs[NUM_INTER_TABLES];

static bool rv34_init_tables(void);
static inline int get_interleaved_se_golomb(GetBits* gb);

struct Rv34Decoder {
    // ---- what rv30.h / rv40.h set (rv30_decode_init, rv40_decode_init) ----
    int (*parse_slice_header)(Rv34Decoder* r, GetBits* gb, SliceInfo* si);
    int (*decode_mb_info)(Rv34Decoder* r);
    int (*decode_intra_types)(Rv34Decoder* r, GetBits* gb, int8_t* dst);
    void (*loop_filter)(Rv34Decoder* r, int row);
    const uint8_t* luma_dc_quant_i; // luma subblock DC quantizer for intraframes
    const uint8_t* luma_dc_quant_p; // luma subblock DC quantizer for interframes
    int rv30;                       // indicates which RV variant is currently decoded
    const Rv34McTables* rdsp;       // the motion compensation functions (ff_rv30dsp_init, ff_rv40dsp_init)
    int max_rpr;
    int orig_width, orig_height;
    uint8_t* extradata;
    int extradata_size;

    // ---- the MpegEncContext members rv34.c uses ----
    int width, height;              // picture size
    int mb_width, mb_height, mb_stride, mb_num, b8_stride;
    int linesize, uvlinesize;
    int h_edge_pos, v_edge_pos;     // the macroblock area: where the edge emulation starts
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
    int dmv[4][2];                  // differential motion vectors for the current macroblock
    int cur_pts, last_pts, next_pts;
    int scaled_weight;
    int weight1, weight2;           // B-frame distance fractions (0.14) used in motion compensation
    int mv_weight1, mv_weight2;
    uint16_t* cbp_luma;             // CBP values for luma subblocks
    uint8_t* cbp_chroma;            // CBP values for chroma subblocks
    uint16_t* deblock_coefs;        // deblock coefficients for each macroblock
    int16_t block[16];
    uint32_t avail_cache[3 * 4];    // 8x8 block available flags (for MV prediction)
    uint8_t* tmp_b_block_y[2];      // temporary blocks for RV4 weighted MC
    uint8_t* tmp_b_block_uv[4];
    uint8_t* tmp_b_block_base;
    uint8_t* edge_emu_buffer;       // mpegvideo's sc.edge_emu_buffer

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
        const int faulty_b = !last_pic && si0.type == PICT_TYPE_B;  // a B picture without reference data

        // first slice
        if (width != si0.width || height != si0.height || !cbp_luma) {
            if (!check_size(si0.width, si0.height)) {
                return RV34_ERR_DATA;
            }
            if (!set_size(si0.width, si0.height)) {
                return RV34_ERR_MEM;
            }
        }
        if (faulty_b) {
            return RV34_ERR_DATA;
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

            if (si.type) {
                res = decode_inter_macroblock(intra_types + mb_x * 4 + 4);
            } else {
                res = decode_intra_macroblock(intra_types + mb_x * 4 + 4);
            }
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

    int decode_inter_macroblock(int8_t* intra_types_mb)
    {
        uint8_t* dst = dest[0];
        int16_t* const ptr = block;
        int mb_pos = mb_x + mb_y * mb_stride;
        int cbp;
        int q_dc, q_ac, has_ac;
        int i, j;
        int dist;

        // Calculate which neighbors are available.
        set_avail_cache(mb_pos, &dist);

        qscale = si.quant;
        cbp = decode_inter_mb_header(intra_types_mb);
        cbp_luma  [mb_pos] = cbp;
        cbp_chroma[mb_pos] = cbp >> 16;
        deblock_coefs[mb_pos] = set_deblock_coef() | cbp_luma[mb_pos];
        cur_pic->qscale_table[mb_pos] = qscale;

        if (cbp == -1) {
            return -1;
        }

        if (RV34_IS_INTRA(cur_pic->mb_type[mb_pos])) {
            if (is16) {
                output_i16x16(intra_types_mb, cbp);
            } else {
                output_intra(intra_types_mb, cbp);
            }
            return 0;
        }

        if (is16) {
            // Only for RV34_MB_P_MIX16x16
            int16_t block16[16];
            memset(block16, 0, 16 * sizeof(*block16));
            q_dc = rv34_qscale_tab[luma_dc_quant_p[qscale]];
            q_ac = rv34_qscale_tab[qscale];
            if (rv34_decode_block(block16, &gb, cur_vlcs, 3, 0, q_dc, q_dc, q_ac)) {
                rv34_inv_transform_noround(block16);
            } else {
                rv34_inv_transform_dc_noround(block16);
            }

            q_ac = rv34_qscale_tab[qscale];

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

            cur_vlcs = choose_vlc_set(si.quant, si.vlc_set, 1);
        } else {
            q_ac = rv34_qscale_tab[qscale];

            for (j = 0; j < 4; j++) {
                for (i = 0; i < 4; i++, cbp >>= 1) {
                    if (!(cbp & 1)) {
                        continue;
                    }

                    process_block(dst + 4 * i, linesize, luma_vlc, 0, q_ac, q_ac);
                }
                dst += 4 * linesize;
            }
        }

        q_dc = rv34_qscale_tab[rv34_chroma_quant[1][qscale]];
        q_ac = rv34_qscale_tab[rv34_chroma_quant[0][qscale]];

        for (j = 1; j < 3; j++) {
            dst = dest[j];
            for (i = 0; i < 4; i++, cbp >>= 1) {
                uint8_t* pdst;
                if (!(cbp & 1)) {
                    continue;
                }
                pdst = dst + (i & 1) * 4 + (i & 2) * 2 * uvlinesize;

                process_block(pdst, uvlinesize, chroma_vlc, 1, q_dc, q_ac);
            }
        }

        return 0;
    }

    static int is_mv_diff_gt_3(int16_t (*motion_val)[2], int step)
    {
        int d;
        d = motion_val[0][0] - motion_val[-step][0];
        if (d < -3 || d > 3) {
            return 1;
        }
        d = motion_val[0][1] - motion_val[-step][1];
        if (d < -3 || d > 3) {
            return 1;
        }
        return 0;
    }

    int set_deblock_coef()
    {
        int hmvmask = 0, vmvmask = 0, i, j;
        int midx = mb_x * 2 + mb_y * 2 * b8_stride;
        int16_t (*motion_val)[2] = &cur_pic->motion_val[0][midx];
        for (j = 0; j < 16; j += 8) {
            for (i = 0; i < 2; i++) {
                if (is_mv_diff_gt_3(motion_val + i, 1)) {
                    vmvmask |= 0x11 << (j + i * 2);
                }
                if ((j || mb_y) && is_mv_diff_gt_3(motion_val + i, b8_stride)) {
                    hmvmask |= 0x03 << (j + i * 2);
                }
            }
            motion_val += b8_stride;
        }
        if (first_slice_line) {
            hmvmask &= ~0x000F;
        }
        if (!mb_x) {
            vmvmask &= ~0x1111;
        }
        if (rv30) { // RV30 marks both subblocks on the edge for filtering
            vmvmask |= (vmvmask & 0x4444) >> 1;
            hmvmask |= (hmvmask & 0x0F00) >> 4;
            if (mb_x) {
                deblock_coefs[mb_x - 1 + mb_y * mb_stride] |= (vmvmask & 0x1111) << 3;
            }
            if (!first_slice_line) {
                deblock_coefs[mb_x + (mb_y - 1) * mb_stride] |= (hmvmask & 0xF) << 12;
            }
        }
        return hmvmask | vmvmask;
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

    // Decode inter macroblock header and return CBP in case of success, -1 otherwise.
    int decode_inter_mb_header(int8_t* intra_types_mb)
    {
        int mb_pos = mb_x + mb_y * mb_stride;
        int i, t;

        block_type = decode_mb_info(this);
        if (block_type == -1) {
            return -1;
        }
        cur_pic->mb_type[mb_pos] = rv34_mb_type_to_lavc[block_type];
        mb_type[mb_pos] = block_type;
        if (block_type == RV34_MB_SKIP) {
            if (pict_type == PICT_TYPE_P) {
                mb_type[mb_pos] = RV34_MB_P_16x16;
            }
            if (pict_type == PICT_TYPE_B) {
                mb_type[mb_pos] = RV34_MB_B_DIRECT;
            }
        }
        is16 = !!RV34_IS_INTRA16x16(cur_pic->mb_type[mb_pos]);
        if (decode_mv(block_type) < 0) {
            return -1;
        }
        if (block_type == RV34_MB_SKIP) {
            for (i = 0; i < 4; i++) {
                memset(intra_types_mb + i * intra_types_stride, 0, 4);
            }
            return 0;
        }
        chroma_vlc = 1;
        luma_vlc   = 0;

        if (RV34_IS_INTRA(cur_pic->mb_type[mb_pos])) {
            if (is16) {
                t = get_bits(&gb, 2);
                for (i = 0; i < 4; i++) {
                    memset(intra_types_mb + i * intra_types_stride, t, 4);
                }
                luma_vlc = 2;
            } else {
                if (decode_intra_types(this, &gb, intra_types_mb) < 0) {
                    return -1;
                }
                luma_vlc = 1;
            }
            chroma_vlc = 0;
            cur_vlcs = choose_vlc_set(si.quant, si.vlc_set, 0);
        } else {
            for (i = 0; i < 16; i++) {
                intra_types_mb[(i & 3) + (i >> 2) * intra_types_stride] = 0;
            }
            cur_vlcs = choose_vlc_set(si.quant, si.vlc_set, 1);
            if (mb_type[mb_pos] == RV34_MB_P_MIX16x16) {
                is16 = 1;
                chroma_vlc = 1;
                luma_vlc   = 2;
                cur_vlcs = choose_vlc_set(si.quant, si.vlc_set, 0);
            }
        }

        return rv34_decode_cbp(&gb, cur_vlcs, is16);
    }

    // ---- motion vectors: prediction, reconstruction, motion compensation --------------------------

    // Decode motion vector differences and perform motion vector reconstruction and motion compensation.
    int decode_mv(int block_type)
    {
        int i, j, k, l;
        int mv_pos = mb_x * 2 + mb_y * 2 * b8_stride;
        int next_bt;

        memset(dmv, 0, sizeof(dmv));
        for (i = 0; i < num_mvs[block_type]; i++) {
            dmv[i][0] = get_interleaved_se_golomb(&gb);
            dmv[i][1] = get_interleaved_se_golomb(&gb);
            if (dmv[i][0] == (int)INVALID_VLC || dmv[i][1] == (int)INVALID_VLC) {
                dmv[i][0] = dmv[i][1] = 0;
                return RV34_ERR_DATA;
            }
        }
        switch (block_type) {
        case RV34_MB_TYPE_INTRA:
        case RV34_MB_TYPE_INTRA16x16:
            ZERO8x2(cur_pic->motion_val[0] + mv_pos, b8_stride);
            return 0;
        case RV34_MB_SKIP:
            if (pict_type == PICT_TYPE_P) {
                ZERO8x2(cur_pic->motion_val[0] + mv_pos, b8_stride);
                mc_1mv(block_type, 0, 0, 0, 2, 2, 0);
                break;
            }
            // fall through
        case RV34_MB_B_DIRECT:
            // surprisingly, it uses motion scheme from next reference frame
            next_bt = next_pic->mb_type[mb_x + mb_y * mb_stride];
            if (RV34_IS_INTRA(next_bt) || RV34_IS_SKIP(next_bt)) {
                ZERO8x2(cur_pic->motion_val[0] + mv_pos, b8_stride);
                ZERO8x2(cur_pic->motion_val[1] + mv_pos, b8_stride);
            } else {
                for (j = 0; j < 2; j++) {
                    for (i = 0; i < 2; i++) {
                        for (k = 0; k < 2; k++) {
                            for (l = 0; l < 2; l++) {
                                cur_pic->motion_val[l][mv_pos + i + j * b8_stride][k] = calc_add_mv(l, next_pic->motion_val[0][mv_pos + i + j * b8_stride][k]);
                            }
                        }
                    }
                }
            }
            if (!(RV34_IS_16X8(next_bt) || RV34_IS_8X16(next_bt) || RV34_IS_8X8(next_bt))) { // we can use whole macroblock MC
                mc_2mv(block_type);
            } else {
                mc_2mv_skip();
            }
            ZERO8x2(cur_pic->motion_val[0] + mv_pos, b8_stride);
            break;
        case RV34_MB_P_16x16:
        case RV34_MB_P_MIX16x16:
            pred_mv(block_type, 0, 0);
            mc_1mv(block_type, 0, 0, 0, 2, 2, 0);
            break;
        case RV34_MB_B_FORWARD:
        case RV34_MB_B_BACKWARD:
            dmv[1][0] = dmv[0][0];
            dmv[1][1] = dmv[0][1];
            if (rv30) {
                pred_mv_rv3(block_type, block_type == RV34_MB_B_BACKWARD);
            } else {
                pred_mv_b(block_type, block_type == RV34_MB_B_BACKWARD);
            }
            mc_1mv(block_type, 0, 0, 0, 2, 2, block_type == RV34_MB_B_BACKWARD);
            break;
        case RV34_MB_P_16x8:
        case RV34_MB_P_8x16:
            pred_mv(block_type, 0, 0);
            pred_mv(block_type, 1 + (block_type == RV34_MB_P_16x8), 1);
            if (block_type == RV34_MB_P_16x8) {
                mc_1mv(block_type, 0, 0, 0,         2, 1, 0);
                mc_1mv(block_type, 0, 8, b8_stride, 2, 1, 0);
            }
            if (block_type == RV34_MB_P_8x16) {
                mc_1mv(block_type, 0, 0, 0, 1, 2, 0);
                mc_1mv(block_type, 8, 0, 1, 1, 2, 0);
            }
            break;
        case RV34_MB_B_BIDIR:
            pred_mv_b(block_type, 0);
            pred_mv_b(block_type, 1);
            mc_2mv(block_type);
            break;
        case RV34_MB_P_8x8:
            for (i = 0; i < 4; i++) {
                pred_mv(block_type, i, i);
                mc_1mv(block_type, (i & 1) << 3, (i & 2) << 2, (i & 1) + (i >> 1) * b8_stride, 1, 1, 0);
            }
            break;
        }

        return 0;
    }

    /*
     * Motion vector prediction.
     *
     * Motion prediction performed for the block by using median prediction of motion vectors from the
     * left, top and right top blocks but in corner cases some other vectors may be used instead.
     */
    void pred_mv(int block_type, int subblock_no, int dmv_no)
    {
        int mv_pos = mb_x * 2 + mb_y * 2 * b8_stride;
        int A[2] = {0}, B[2], C[2];
        int i, j;
        int mx, my;
        uint32_t* avail = avail_cache + avail_indexes[subblock_no];
        int c_off = part_sizes_w[block_type];
        int16_t (*motion_val)[2] = cur_pic->motion_val[0];

        mv_pos += (subblock_no & 1) + (subblock_no >> 1) * b8_stride;
        if (subblock_no == 3) {
            c_off = -1;
        }

        if (avail[-1]) {
            A[0] = motion_val[mv_pos - 1][0];
            A[1] = motion_val[mv_pos - 1][1];
        }
        if (avail[-4]) {
            B[0] = motion_val[mv_pos - b8_stride][0];
            B[1] = motion_val[mv_pos - b8_stride][1];
        } else {
            B[0] = A[0];
            B[1] = A[1];
        }
        if (!avail[c_off - 4]) {
            if (avail[-4] && (avail[-1] || rv30)) {
                C[0] = motion_val[mv_pos - b8_stride - 1][0];
                C[1] = motion_val[mv_pos - b8_stride - 1][1];
            } else {
                C[0] = A[0];
                C[1] = A[1];
            }
        } else {
            C[0] = motion_val[mv_pos - b8_stride + c_off][0];
            C[1] = motion_val[mv_pos - b8_stride + c_off][1];
        }
        mx = mid_pred(A[0], B[0], C[0]);
        my = mid_pred(A[1], B[1], C[1]);
        mx += dmv[dmv_no][0];
        my += dmv[dmv_no][1];
        for (j = 0; j < part_sizes_h[block_type]; j++) {
            for (i = 0; i < part_sizes_w[block_type]; i++) {
                motion_val[mv_pos + i + j * b8_stride][0] = mx;
                motion_val[mv_pos + i + j * b8_stride][1] = my;
            }
        }
    }

    // Calculate motion vector component that should be added for direct blocks.
    int calc_add_mv(int dir, int val)
    {
        int mul = dir ? -mv_weight2 : mv_weight1;

        return (int)(val * (unsigned)mul + 0x2000) >> 14;
    }

    // Predict motion vector for B-frame macroblock.
    static inline void pred_b_vector(int A[2], int B[2], int C[2], int A_avail, int B_avail, int C_avail, int* mx, int* my)
    {
        if (A_avail + B_avail + C_avail != 3) {
            *mx = A[0] + B[0] + C[0];
            *my = A[1] + B[1] + C[1];
            if (A_avail + B_avail + C_avail == 2) {
                *mx /= 2;
                *my /= 2;
            }
        } else {
            *mx = mid_pred(A[0], B[0], C[0]);
            *my = mid_pred(A[1], B[1], C[1]);
        }
    }

    // Motion vector prediction for B-frames.
    void pred_mv_b(int block_type, int dir)
    {
        int mb_pos = mb_x + mb_y * mb_stride;
        int mv_pos = mb_x * 2 + mb_y * 2 * b8_stride;
        int A[2] = { 0 }, B[2] = { 0 }, C[2] = { 0 };
        int has_A = 0, has_B = 0, has_C = 0;
        int mx, my;
        int i, j;
        const int mask = dir ? MB_TYPE_BACKWARD_MV : MB_TYPE_FORWARD_MV;
        int type = cur_pic->mb_type[mb_pos];

        if ((avail_cache[6 - 1] & type) & mask) {
            A[0] = cur_pic->motion_val[dir][mv_pos - 1][0];
            A[1] = cur_pic->motion_val[dir][mv_pos - 1][1];
            has_A = 1;
        }
        if ((avail_cache[6 - 4] & type) & mask) {
            B[0] = cur_pic->motion_val[dir][mv_pos - b8_stride][0];
            B[1] = cur_pic->motion_val[dir][mv_pos - b8_stride][1];
            has_B = 1;
        }
        if (avail_cache[6 - 4] && (avail_cache[6 - 2] & type) & mask) {
            C[0] = cur_pic->motion_val[dir][mv_pos - b8_stride + 2][0];
            C[1] = cur_pic->motion_val[dir][mv_pos - b8_stride + 2][1];
            has_C = 1;
        } else if ((mb_x + 1) == mb_width && (avail_cache[6 - 5] & type) & mask) {
            C[0] = cur_pic->motion_val[dir][mv_pos - b8_stride - 1][0];
            C[1] = cur_pic->motion_val[dir][mv_pos - b8_stride - 1][1];
            has_C = 1;
        }

        pred_b_vector(A, B, C, has_A, has_B, has_C, &mx, &my);

        mx += dmv[dir][0];
        my += dmv[dir][1];

        for (j = 0; j < 2; j++) {
            for (i = 0; i < 2; i++) {
                cur_pic->motion_val[dir][mv_pos + i + j * b8_stride][0] = mx;
                cur_pic->motion_val[dir][mv_pos + i + j * b8_stride][1] = my;
            }
        }
        if (block_type == RV34_MB_B_BACKWARD || block_type == RV34_MB_B_FORWARD) {
            ZERO8x2(cur_pic->motion_val[!dir] + mv_pos, b8_stride);
        }
    }

    // Motion vector prediction - RV3 version. (rv34.c's takes the block type and direction and uses neither.)
    void pred_mv_rv3(int block_type, int dir)
    {
        int mv_pos = mb_x * 2 + mb_y * 2 * b8_stride;
        int A[2] = {0}, B[2], C[2];
        int i, j, k;
        int mx, my;
        uint32_t* avail = avail_cache + avail_indexes[0];

        (void)block_type;
        (void)dir;
        if (avail[-1]) {
            A[0] = cur_pic->motion_val[0][mv_pos - 1][0];
            A[1] = cur_pic->motion_val[0][mv_pos - 1][1];
        }
        if (avail[-4]) {
            B[0] = cur_pic->motion_val[0][mv_pos - b8_stride][0];
            B[1] = cur_pic->motion_val[0][mv_pos - b8_stride][1];
        } else {
            B[0] = A[0];
            B[1] = A[1];
        }
        if (!avail[-4 + 2]) {
            if (avail[-4] && (avail[-1])) {
                C[0] = cur_pic->motion_val[0][mv_pos - b8_stride - 1][0];
                C[1] = cur_pic->motion_val[0][mv_pos - b8_stride - 1][1];
            } else {
                C[0] = A[0];
                C[1] = A[1];
            }
        } else {
            C[0] = cur_pic->motion_val[0][mv_pos - b8_stride + 2][0];
            C[1] = cur_pic->motion_val[0][mv_pos - b8_stride + 2][1];
        }
        mx = mid_pred(A[0], B[0], C[0]);
        my = mid_pred(A[1], B[1], C[1]);
        mx += dmv[0][0];
        my += dmv[0][1];
        for (j = 0; j < 2; j++) {
            for (i = 0; i < 2; i++) {
                for (k = 0; k < 2; k++) {
                    cur_pic->motion_val[k][mv_pos + i + j * b8_stride][0] = mx;
                    cur_pic->motion_val[k][mv_pos + i + j * b8_stride][1] = my;
                }
            }
        }
    }

    /*
     * Generic motion compensation function.
     *
     * block_type: type of the current block
     * xoff, yoff: offset from the start of the current block
     * mv_off:     offset to the motion vector information
     * width, height: size of the current partition in 8x8 blocks
     * dir:        motion compensation direction (i.e. from the last or the next reference frame)
     * thirdpel:   motion vectors are specified in 1/3 of pixel
     * qpel_mc:    a set of functions used to perform luma motion compensation
     * chroma_mc:  a set of functions used to perform chroma motion compensation
     */
    inline void mc(const int block_type, const int xoff, const int yoff, int mv_off,
                   const int width, const int height, int dir, const int thirdpel, int weighted,
                   const qpel_mc_func (*qpel_mc)[16], const h264_chroma_mc_func* chroma_mc)
    {
        uint8_t *Y, *U, *V;
        const uint8_t *srcY, *srcU, *srcV;
        int dxy, mx, my, umx, umy, lx, ly, uvmx, uvmy, src_x, src_y, uvsrc_x, uvsrc_y;
        int mv_pos = mb_x * 2 + mb_y * 2 * b8_stride + mv_off;
        int is16x16 = 1;
        int emu = 0;
        int16_t* motion_val = cur_pic->motion_val[dir][mv_pos];
        const Picture* ref = dir ? next_pic : last_pic;

        if (thirdpel) {
            int chroma_mx, chroma_my;
            mx = (motion_val[0] + (3 << 24)) / 3 - (1 << 24);
            my = (motion_val[1] + (3 << 24)) / 3 - (1 << 24);
            lx = (motion_val[0] + (3 << 24)) % 3;
            ly = (motion_val[1] + (3 << 24)) % 3;
            chroma_mx = motion_val[0] / 2;
            chroma_my = motion_val[1] / 2;
            umx = (chroma_mx + (3 << 24)) / 3 - (1 << 24);
            umy = (chroma_my + (3 << 24)) / 3 - (1 << 24);
            uvmx = chroma_coeffs[(chroma_mx + (3 << 24)) % 3];
            uvmy = chroma_coeffs[(chroma_my + (3 << 24)) % 3];
        } else {
            int cx, cy;
            mx = motion_val[0] >> 2;
            my = motion_val[1] >> 2;
            lx = motion_val[0] & 3;
            ly = motion_val[1] & 3;
            cx = motion_val[0] / 2;
            cy = motion_val[1] / 2;
            umx = cx >> 2;
            umy = cy >> 2;
            uvmx = (cx & 3) << 1;
            uvmy = (cy & 3) << 1;
            // due to some flaw RV40 uses the same MC compensation routine for H2V2 and H3V3
            if (uvmx == 6 && uvmy == 6) {
                uvmx = uvmy = 4;
            }
        }

        dxy = ly * 4 + lx;
        srcY = ref->data[0];
        srcU = ref->data[1];
        srcV = ref->data[2];
        src_x = mb_x * 16 + xoff + mx;
        src_y = mb_y * 16 + yoff + my;
        uvsrc_x = mb_x * 8 + (xoff >> 1) + umx;
        uvsrc_y = mb_y * 8 + (yoff >> 1) + umy;
        srcY += src_y * linesize + src_x;
        srcU += uvsrc_y * uvlinesize + uvsrc_x;
        srcV += uvsrc_y * uvlinesize + uvsrc_x;
        if (h_edge_pos - (width << 3) < 6 || v_edge_pos - (height << 3) < 6 ||
            (unsigned)(src_x - !!lx * 2) > (unsigned)(h_edge_pos - !!lx * 2 - (width  << 3) - 4) ||
            (unsigned)(src_y - !!ly * 2) > (unsigned)(v_edge_pos - !!ly * 2 - (height << 3) - 4)) {
            srcY -= 2 + 2 * linesize;
            svq3_emulated_edge_mc(edge_emu_buffer, srcY, linesize, linesize,
                                  (width << 3) + 6, (height << 3) + 5,
                                  src_x - 2, src_y - 2, h_edge_pos, v_edge_pos);
            srcY = edge_emu_buffer + 2 + 2 * linesize;
            emu = 1;
        }
        if (!weighted) {
            Y = dest[0] + xoff        + yoff        * linesize;
            U = dest[1] + (xoff >> 1) + (yoff >> 1) * uvlinesize;
            V = dest[2] + (xoff >> 1) + (yoff >> 1) * uvlinesize;
        } else {
            Y = tmp_b_block_y [dir]         +  xoff       +  yoff       * linesize;
            U = tmp_b_block_uv[dir * 2]     + (xoff >> 1) + (yoff >> 1) * uvlinesize;
            V = tmp_b_block_uv[dir * 2 + 1] + (xoff >> 1) + (yoff >> 1) * uvlinesize;
        }

        if (block_type == RV34_MB_P_16x8) {
            qpel_mc[1][dxy](Y, srcY, linesize);
            Y    += 8;
            srcY += 8;
        } else if (block_type == RV34_MB_P_8x16) {
            qpel_mc[1][dxy](Y, srcY, linesize);
            Y    += 8 * linesize;
            srcY += 8 * linesize;
        }
        is16x16 = (block_type != RV34_MB_P_8x8) && (block_type != RV34_MB_P_16x8) && (block_type != RV34_MB_P_8x16);
        qpel_mc[!is16x16][dxy](Y, srcY, linesize);
        if (emu) {
            uint8_t* uvbuf = edge_emu_buffer;

            svq3_emulated_edge_mc(uvbuf, srcU, uvlinesize, uvlinesize,
                                  (width << 2) + 1, (height << 2) + 1,
                                  uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
            srcU = uvbuf;
            uvbuf += 9 * uvlinesize;

            svq3_emulated_edge_mc(uvbuf, srcV, uvlinesize, uvlinesize,
                                  (width << 2) + 1, (height << 2) + 1,
                                  uvsrc_x, uvsrc_y, h_edge_pos >> 1, v_edge_pos >> 1);
            srcV = uvbuf;
        }
        chroma_mc[2 - width](U, srcU, uvlinesize, height * 4, uvmx, uvmy);
        chroma_mc[2 - width](V, srcV, uvlinesize, height * 4, uvmx, uvmy);
    }

    void mc_1mv(const int block_type, const int xoff, const int yoff, int mv_off, const int width, const int height, int dir)
    {
        mc(block_type, xoff, yoff, mv_off, width, height, dir, rv30, 0, rdsp->put_pixels_tab, rdsp->put_chroma_pixels_tab);
    }

    void rv4_weight()
    {
        rdsp->rv40_weight_pixels_tab[scaled_weight][0](dest[0], tmp_b_block_y[0],  tmp_b_block_y[1],  weight1, weight2, linesize);
        rdsp->rv40_weight_pixels_tab[scaled_weight][1](dest[1], tmp_b_block_uv[0], tmp_b_block_uv[2], weight1, weight2, uvlinesize);
        rdsp->rv40_weight_pixels_tab[scaled_weight][1](dest[2], tmp_b_block_uv[1], tmp_b_block_uv[3], weight1, weight2, uvlinesize);
    }

    void mc_2mv(const int block_type)
    {
        int weighted = !rv30 && block_type != RV34_MB_B_BIDIR && weight1 != 8192;

        mc(block_type, 0, 0, 0, 2, 2, 0, rv30, weighted, rdsp->put_pixels_tab, rdsp->put_chroma_pixels_tab);
        if (!weighted) {
            mc(block_type, 0, 0, 0, 2, 2, 1, rv30, 0, rdsp->avg_pixels_tab, rdsp->avg_chroma_pixels_tab);
        } else {
            mc(block_type, 0, 0, 0, 2, 2, 1, rv30, 1, rdsp->put_pixels_tab, rdsp->put_chroma_pixels_tab);
            rv4_weight();
        }
    }

    void mc_2mv_skip()
    {
        int i, j;
        int weighted = !rv30 && weight1 != 8192;

        for (j = 0; j < 2; j++) {
            for (i = 0; i < 2; i++) {
                mc(RV34_MB_P_8x8, i * 8, j * 8, i + j * b8_stride, 1, 1, 0, rv30, weighted,
                   rdsp->put_pixels_tab, rdsp->put_chroma_pixels_tab);
                mc(RV34_MB_P_8x8, i * 8, j * 8, i + j * b8_stride, 1, 1, 1, rv30, weighted,
                   weighted ? rdsp->put_pixels_tab : rdsp->avg_pixels_tab,
                   weighted ? rdsp->put_chroma_pixels_tab : rdsp->avg_chroma_pixels_tab);
            }
        }
        if (weighted) {
            rv4_weight();
        }
    }

    // Zeroes the four motion vectors of a macroblock (rv34.c's ZERO8x2).
    static inline void ZERO8x2(int16_t (*mv)[2], int stride)
    {
        memset(mv, 0, 2 * sizeof(*mv));
        memset(mv + stride, 0, 2 * sizeof(*mv));
    }

    static inline int mid_pred(int a, int b, int c)
    {
        if (a > b) {
            if (c > b) {
                if (c > a) b = a;
                else       b = c;
            }
        } else {
            if (b > c) {
                if (c > a) b = c;
                else       b = a;
            }
        }
        return b;
    }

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
    // ff_mpv_alloc_dummy_frames: a P picture with no reference gets a gray one (which is then output,
    // as FFmpeg outputs it), a B picture with no next reference an empty one.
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

        if (!last_pic && pict_type != PICT_TYPE_I) {
            last_pic = dummy_picture(0x80);
            if (!last_pic) {
                return false;
            }
        }
        if (!next_pic && pict_type == PICT_TYPE_B) {
            next_pic = dummy_picture(0);
            if (!next_pic) {
                return false;
            }
        }
        return true;
    }

    // A picture none of cur_pic, last_pic and next_pic is using, its macroblock arrays cleared and its
    // planes zero with the picture area (not the padding to whole macroblocks) at `fill`.
    Picture* dummy_picture(int fill)
    {
        Picture* p = nullptr;
        for (int i = 0; i < 3 && !p; i++) {
            if (&pool[i] != cur_pic && &pool[i] != last_pic && &pool[i] != next_pic) {
                p = &pool[i];
            }
        }
        if (!p) {
            return nullptr;
        }
        free_picture(p);
        if (!alloc_picture(p)) {
            return nullptr;
        }
        p->width = width;
        p->height = height;
        p->pict_type = PICT_TYPE_P;
        if (fill) {
            for (int y = 0; y < height; y++) {
                memset(p->data[0] + y * linesize, fill, width);
            }
            for (int y = 0; y < (height + 1) >> 1; y++) {
                memset(p->data[1] + y * uvlinesize, 0x80, (width + 1) >> 1);
                memset(p->data[2] + y * uvlinesize, 0x80, (width + 1) >> 1);
            }
        }
        return p;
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
        h_edge_pos = mb_width * 16;
        v_edge_pos = mb_height * 16;
        linesize = h_edge_pos < 32 ? 32 : h_edge_pos;   // the edge emulation writes rows of up to 22
        uvlinesize = linesize >> 1;

        intra_types_stride = mb_width * 4 + 4;
        cbp_chroma       = (uint8_t*)calloc(mb_stride * mb_height, sizeof(*cbp_chroma));
        cbp_luma         = (uint16_t*)calloc(mb_stride * mb_height, sizeof(*cbp_luma));
        deblock_coefs    = (uint16_t*)calloc(mb_stride * mb_height, sizeof(*deblock_coefs));
        intra_types_hist = (int8_t*)malloc(intra_types_stride * 4 * 2 * sizeof(*intra_types_hist));
        mb_type          = (int*)calloc(mb_stride * mb_height, sizeof(*mb_type));
        tmp_b_block_base = (uint8_t*)malloc(linesize * 48);
        edge_emu_buffer  = (uint8_t*)malloc(linesize * 24);
        if (!(cbp_chroma && cbp_luma && deblock_coefs && intra_types_hist && mb_type && tmp_b_block_base && edge_emu_buffer)) {
            free_arrays();
            return false;
        }
        intra_types = intra_types_hist + intra_types_stride * 4;
        for (int i = 0; i < 2; i++) {
            tmp_b_block_y[i] = tmp_b_block_base + i * 16 * linesize;
        }
        for (int i = 0; i < 4; i++) {
            tmp_b_block_uv[i] = tmp_b_block_base + 32 * linesize + i * 8 * uvlinesize;
        }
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
        free(tmp_b_block_base);
        free(edge_emu_buffer);
        tmp_b_block_base = edge_emu_buffer = nullptr;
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
        rv34_mc_init();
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

    // translation of RV30/40 macroblock types to lavc ones
    static constexpr int rv34_mb_type_to_lavc[12] = {
        MB_TYPE_INTRA,
        MB_TYPE_INTRA16x16              | MB_TYPE_SEPARATE_DC,
        MB_TYPE_16x16   | MB_TYPE_FORWARD_MV,
        MB_TYPE_8x8     | MB_TYPE_FORWARD_MV,
        MB_TYPE_16x16   | MB_TYPE_FORWARD_MV,
        MB_TYPE_16x16   | MB_TYPE_BACKWARD_MV,
        MB_TYPE_SKIP,
        MB_TYPE_DIRECT2 | MB_TYPE_16x16,
        MB_TYPE_16x8    | MB_TYPE_FORWARD_MV,
        MB_TYPE_8x16    | MB_TYPE_FORWARD_MV,
        MB_TYPE_16x16   | MB_TYPE_BIDIR_MV,
        MB_TYPE_16x16   | MB_TYPE_FORWARD_MV | MB_TYPE_SEPARATE_DC,
    };

    // macroblock partition width and height in 8x8 blocks
    static constexpr uint8_t part_sizes_w[RV34_MB_TYPES] = { 2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 2, 2 };
    static constexpr uint8_t part_sizes_h[RV34_MB_TYPES] = { 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2 };

    // availability index for subblocks
    static constexpr uint8_t avail_indexes[4] = { 6, 7, 10, 11 };

    // number of motion vectors in each macroblock type
    static constexpr int num_mvs[RV34_MB_TYPES] = { 0, 0, 1, 4, 1, 1, 0, 0, 2, 2, 2, 1 };

    static constexpr int chroma_coeffs[3] = { 0, 3, 5 };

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

// golomb.h, the non-cached reader's branch.
static inline int get_interleaved_se_golomb(GetBits* gb)
{
    unsigned int buf = get_cache(gb);

    if (buf & 0xAA800000) {
        buf >>= 32 - 8;
        skip_bits(gb, ff_interleaved_golomb_vlc_len[buf]);

        return ff_interleaved_se_golomb_vlc_code[buf];
    } else {
        int log;
        skip_bits(gb, 8);
        buf |= 1 | (get_cache(gb) >> 8);

        if ((buf & 0xAAAAAAAA) == 0) {
            return (int)INVALID_VLC;
        }

        for (log = 31; (buf & 0x80000000) == 0; log--) {
            buf = (buf << 2) - ((buf << log) >> (log - 1)) + (buf >> 30);
        }

        skip_bits(gb, 63 - 2 * log - 8);

        return (signed)(((((buf << log) >> log) - 1) ^ -(buf & 0x1)) + 1) >> 1;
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
