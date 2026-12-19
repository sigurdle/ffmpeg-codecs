/*
    RealVideo 1.0 (RV10) and RealVideo 2.0 (RV20) -- C++ transcription of FFmpeg release/8.1
    libavcodec/rv10.c, with the pieces of ituh263dec.c, h263.c, h263dsp.c, h263data.c, mpeg4video.c,
    mpegvideo_dec.c and mpegvideo_unquantize.c it runs on that this folder's MPEG-4 / H.263 decoder
    (mp4_decode.h) does not already have: the RV picture headers, the RV10 DC VLC, H.263 long vectors,
    Advanced Intra Coding (AIC prediction, the AIC RL table), modified quantization, the H.263 loop
    filter, and H.263 B pictures with direct mode.

    Copyright (c) 2000, 2001 Fabrice Bellard; Copyright (c) 2002-2004 Michael Niedermayer (rv10.c and
    the H.263 files); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    It shares the H.263 core of mp4_decode.h (the VLC/RL tables, motion vector decode helpers, half-pel
    motion compensation, the IDCT, the planes and prediction grids) and lives in the same wasm binary.

    Input is FFmpeg's RealVideo packet (what libavformat/rmdec.c and fileformats/helpers/RealMediaDemux.js
    give): the slice count less one, then per slice a 32-bit little-endian flag and offset, then the slices.

    Departures from rv10.c:
      - Error resilience (ff_er_frame_end) is not run: a slice that fails to decode leaves the rest of its
        picture as it was, and that picture is not output, as in FFmpeg. FFmpeg conceals the hole when the
        picture is used as a reference; this decoder does not.
      - RV10 with OBMC (sub-id micro version 2) refuses: no sample has it.
      - lowres is not supported (FFmpeg's default is off).
*/

#ifndef MPEG4_RV10_DECODE_H
#define MPEG4_RV10_DECODE_H

#include "mp4_decode.h"

namespace mp4 {

enum { RV_CODEC_RV10 = 1, RV_CODEC_RV20 = 2 };

// ff_h263_decode_mb returns (h263dec.h SLICE_*), plus AVERROR_INVALIDDATA from its bit-count check.
enum { RV_SLICE_OK = 0, RV_SLICE_ERROR = -1, RV_SLICE_END = -2, RV_SLICE_INVALID = -4 };

enum {
    RV_OK           = 0,
    RV_ERR_DATA     = -1,
    RV_ERR_UNSUP    = -2,
    RV_ERR_SKIP     = -3,     // rv10.c ERROR_SKIP_FRAME: a B picture out of order, dropped
};

// What the last decode call output (rv_out_*).
enum { RV_OUT_NONE = 0, RV_OUT_CUR = 1, RV_OUT_LAST = 2, RV_OUT_B = 3 };

// Per-macroblock flags of the picture being decoded (cur_pic.mb_type as the loop filter and direct mode read it).
enum { RV_MB_SKIP = 1, RV_MB_8X8 = 2 };

// h263_mb_type_b_map as flags.
enum { RVB_DIRECT = 1, RVB_FORWARD = 2, RVB_BACKWARD = 4, RVB_CBP = 8, RVB_QUANT = 16, RVB_INTRA = 32 };

// MV_DIR_*
enum { RV_DIR_FORWARD = 1, RV_DIR_BACKWARD = 2 };

#define RV_GET_MAJOR_VER(x) ((x) >> 28)
#define RV_GET_MINOR_VER(x) (((x) >> 20) & 0xFF)
#define RV_GET_MICRO_VER(x) (((x) >> 12) & 0xFF)

#define RV_DIRECT_TAB_SIZE 64
#define RV_DIRECT_TAB_BIAS 32

struct RvDecoder {
    Mp4Decoder m;                   // the H.263 state: planes, grids, the MB being decoded, the bit reader

    int codec;                      // RV_CODEC_RV10 or RV_CODEC_RV20
    uint32_t sub_id;                // extradata[4..7], big-endian
    int orig_width, orig_height;    // the container's picture size (rv->orig_width)
    uint8_t extradata[64];
    int extradata_size;

    int rv10_version;               // RV10: 3 when the micro version is set (DC VLC in I pictures), else 1
    int long_vectors;               // h263_long_vectors: extradata[3] & 1
    int modified_quant;             // RV20
    int loop_filter;
    int aic;                        // h263_aic: RV20 I pictures
    int aic_dir;                    // h263_aic_dir of the current MB
    int low_delay;                  // 0 for RV20 minor version >= 2, which has B pictures
    const uint8_t* chroma_qscale_table;
    const uint8_t* dc_scale_table;  // y_dc_scale_table == c_dc_scale_table

    int last_dc[3];
    int first_dc_coded[3];

    int64_t time, last_non_b_time;
    uint16_t pp_time, pb_time;
    int16_t direct_scale_mv[2][RV_DIRECT_TAB_SIZE];

    int mb_num;
    int mb_num_left;

    // Pictures (FFmpeg's last_pic / next_pic / cur_pic): m.refY.. is last_pic, m.y.. is next_pic (and the I/P
    // picture being decoded), m.bY.. the B picture being decoded.
    int have_last, have_next;
    int cur_active;                 // a picture is begun and not finished (cur_pic.ptr)
    int cur_pict_type;
    int out_kind;                   // RV_OUT_*

    uint8_t* mb_flags;              // RV_MB_* of the current picture, [mb_y * mb_stride + mb_x]
    uint8_t* mb_qscale;             // cur_pic.qscale_table
    int16_t* mot1_base;             // cur_pic.motion_val[1] (B backward MVs), same layout as m.mot_val
    int16_t* mot1_val;
    int mb_tab_elems, grid_elems;
};

// -- tables (h263data.c, rv10.c, h263dsp.c, mpegvideodata.c) --------------------------------------------

static const uint8_t rv_mpeg1_dc_scale_table[32] = {
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
};
static const uint8_t rv_aic_dc_scale_table[32] = {
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
};
static const uint8_t rv_default_chroma_qscale_table[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};
static const uint8_t rv_h263_chroma_qscale_table[32] = {
    0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15,
};
static const uint8_t rv_modified_quant_tab[2][32] = {
    { 0, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 },
    { 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 31, 31, 26 },
};
static const uint16_t rv_mba_max[6] = { 47, 98, 395, 1583, 6335, 9215 };
static const uint8_t rv_mba_length[7] = { 6, 7, 9, 11, 13, 14, 14 };
static const uint8_t rv_loop_filter_strength[32] = {
    0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12,
};

static const uint8_t rv_mbtype_b_tab[15][2] = {
    { 1, 1 }, { 3, 3 }, { 1, 5 }, { 4, 4 }, { 5, 4 }, { 6, 6 }, { 2, 4 }, { 3, 4 },
    { 7, 6 }, { 4, 6 }, { 5, 6 }, { 1, 6 }, { 1, 10 }, { 1, 7 }, { 1, 8 },
};
static const uint8_t rv_mbtype_b_map[15] = {
    RVB_DIRECT | RVB_FORWARD | RVB_BACKWARD,
    RVB_DIRECT | RVB_FORWARD | RVB_BACKWARD | RVB_CBP,
    RVB_DIRECT | RVB_FORWARD | RVB_BACKWARD | RVB_CBP | RVB_QUANT,
    RVB_FORWARD,
    RVB_FORWARD | RVB_CBP,
    RVB_FORWARD | RVB_CBP | RVB_QUANT,
    RVB_BACKWARD,
    RVB_BACKWARD | RVB_CBP,
    RVB_BACKWARD | RVB_CBP | RVB_QUANT,
    RVB_FORWARD | RVB_BACKWARD,
    RVB_FORWARD | RVB_BACKWARD | RVB_CBP,
    RVB_FORWARD | RVB_BACKWARD | RVB_CBP | RVB_QUANT,
    0,                              // stuffing
    RVB_INTRA | RVB_CBP,
    RVB_INTRA | RVB_CBP | RVB_QUANT,
};
static const uint8_t rv_cbpc_b_tab[4][2] = { { 0, 1 }, { 2, 2 }, { 7, 3 }, { 6, 3 } };

// ff_rl_intra_aic
static const uint16_t rv_intra_vlc_aic[103][2] = {
    {  0x2,  2 }, {  0x6,  3 }, {  0xe,  4 }, {  0xc,  5 }, {  0xd,  5 }, { 0x10,  6 }, { 0x11,  6 }, { 0x12,  6 },
    { 0x16,  7 }, { 0x1b,  8 }, { 0x20,  9 }, { 0x21,  9 }, { 0x1a,  9 }, { 0x1b,  9 }, { 0x1c,  9 }, { 0x1d,  9 },
    { 0x1e,  9 }, { 0x1f,  9 }, { 0x23, 11 }, { 0x22, 11 }, { 0x57, 12 }, { 0x56, 12 }, { 0x55, 12 }, { 0x54, 12 },
    { 0x53, 12 }, {  0xf,  4 }, { 0x14,  6 }, { 0x14,  7 }, { 0x1e,  8 }, {  0xf, 10 }, { 0x21, 11 }, { 0x50, 12 },
    {  0xb,  5 }, { 0x15,  7 }, {  0xe, 10 }, {  0x9, 10 }, { 0x15,  6 }, { 0x1d,  8 }, {  0xd, 10 }, { 0x51, 12 },
    { 0x13,  6 }, { 0x23,  9 }, {  0x7, 11 }, { 0x17,  7 }, { 0x22,  9 }, { 0x52, 12 }, { 0x1c,  8 }, {  0xc, 10 },
    { 0x1f,  8 }, {  0xb, 10 }, { 0x25,  9 }, {  0xa, 10 }, { 0x24,  9 }, {  0x6, 11 }, { 0x21, 10 }, { 0x20, 10 },
    {  0x8, 10 }, { 0x20, 11 }, {  0x7,  4 }, {  0xc,  6 }, { 0x10,  7 }, { 0x13,  8 }, { 0x11,  9 }, { 0x12,  9 },
    {  0x4, 10 }, { 0x27, 11 }, { 0x26, 11 }, { 0x5f, 12 }, {  0xf,  6 }, { 0x13,  9 }, {  0x5, 10 }, { 0x25, 11 },
    {  0xe,  6 }, { 0x14,  9 }, { 0x24, 11 }, {  0xd,  6 }, {  0x6, 10 }, { 0x5e, 12 }, { 0x11,  7 }, {  0x7, 10 },
    { 0x13,  7 }, { 0x5d, 12 }, { 0x12,  7 }, { 0x5c, 12 }, { 0x14,  8 }, { 0x5b, 12 }, { 0x15,  8 }, { 0x1a,  8 },
    { 0x19,  8 }, { 0x18,  8 }, { 0x17,  8 }, { 0x16,  8 }, { 0x19,  9 }, { 0x15,  9 }, { 0x16,  9 }, { 0x18,  9 },
    { 0x17,  9 }, {  0x4, 11 }, {  0x5, 11 }, { 0x58, 12 }, { 0x59, 12 }, { 0x5a, 12 }, {  0x3,  7 },
};
static const int8_t rv_intra_run_aic[102] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  1,  1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  3,  3,  3,  3,  4,  4,  4,  5,  5,  5,  6,  6,
     7,  7,  8,  8,  9,  9, 10, 11, 12, 13,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,
     2,  2,  2,  3,  3,  3,  4,  4,  5,  5,  6,  6,  7,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23,
};
static const int8_t rv_intra_level_aic[102] = {
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25,  1,  2,  3,  4,  5,  6,  7,  1,  2,  3,  4,  1,  2,  3,  4,  1,  2,  3,  1,  2,  3,  1,  2,
     1,  2,  1,  2,  1,  2,  1,  1,  1,  1,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10,  1,  2,  3,  4,
     1,  2,  3,  1,  2,  3,  1,  2,  1,  2,  1,  2,  1,  2,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
     1,  1,  1,  1,  1,  1,
};

// rv10.c: (run, length) of the DC symbols, and the count of codes of each length from 2 on.
static const uint8_t rv_sym_run_len[][2] = {
    {   0,   0 }, {   1,   0 }, { 255,   0 }, {   3,   1 }, { 254,   1 },
    {   7,   3 }, { 252,   3 }, {  15,   7 }, { 248,   7 }, {  31,  15 },
    { 240,  15 }, {  63,  31 }, { 224,  31 }, { 127,  63 }, { 192,  63 },
    { 255, 127 }, { 128, 127 }, { 127, 255 }, { 128, 255 },
};
static const uint16_t rv_lum_len_count[15] = { 1, 0, 2, 4, 8, 16, 32, 0, 64, 0, 128, 0, 256, 0, 512 };
static const uint16_t rv_chrom_len_count[15] = { 1, 2, 4, 0, 8, 0, 16, 0, 32, 0, 64, 0, 128, 0, 256 };

// The DC VLCs as flat 16-bit tables (the longest code is 16 bits; FFmpeg's are 9-bit two-level, same decode).
#define RV_DC_VLC_BITS 16
static VLCElem s_rv_dc_lum[1 << RV_DC_VLC_BITS];
static VLCElem s_rv_dc_chrom[1 << RV_DC_VLC_BITS];
static RL_VLC_ELEM s_rv_rl_aic[1 << 12];
static VLCElem s_rv_mbtype_b[1 << 10];
static VLCElem s_rv_cbpc_b[1 << 3];
static RlTab g_rv_rl_aic;
static VlcTab g_rv_mbtype_b;
static VlcTab g_rv_cbpc_b;
static bool g_rv_tables_inited = false;

// -- frame decode (rv10_decode_frame) ----------------------------------------------------------------------

static inline int rv_decode_packet(RvDecoder* rv, const uint8_t* buf, int buf_size, int buf_size2, int whole_size);
static inline void rv_finish_picture(RvDecoder* rv);

static inline uint32_t rv_rl32(const uint8_t* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// One packet: decodes its slices; at the picture's end sets out_kind to the picture to show (FFmpeg's
// got_frame). The caller pads the input with >= 8 zero bytes past buf_size.
static inline int rv_decode_frame(RvDecoder* rv, const uint8_t* buf, int buf_size)
{
    Mp4Decoder* d = &rv->m;
    rv->out_kind = RV_OUT_NONE;
    if (buf_size == 0) {
        return RV_OK;
    }
    int slice_count = buf[0] + 1;
    buf++;
    buf_size--;
    if (buf_size <= 8 * slice_count) {
        return RV_ERR_DATA;
    }
    const uint8_t* slices_hdr = buf + 4;
    buf += 8 * slice_count;
    buf_size -= 8 * slice_count;

    for (int i = 0; i < slice_count; i++) {
        unsigned offset = rv_rl32(slices_hdr + i * 8);
        int size, size2;
        if (offset >= (unsigned)buf_size) {
            return RV_ERR_DATA;
        }
        if (i + 1 == slice_count) {
            size = buf_size - (int)offset;
        } else {
            size = (int)rv_rl32(slices_hdr + (i + 1) * 8) - (int)offset;
        }
        if (i + 2 >= slice_count) {
            size2 = buf_size - (int)offset;
        } else {
            size2 = (int)rv_rl32(slices_hdr + (i + 2) * 8) - (int)offset;
        }
        if (size <= 0 || size2 <= 0 || offset + (unsigned)(size > size2 ? size : size2) > (unsigned)buf_size) {
            return RV_ERR_DATA;
        }
        int ret = rv_decode_packet(rv, buf + offset, size, size2, buf_size);
        if (ret < 0) {
            return ret;
        }
        if (ret > 8 * size) {
            i++;
        }
    }

    if (rv->cur_active && d->mb_y >= d->mb_height) {
        rv_finish_picture(rv);
        if (d->pict_type == PICT_B || rv->low_delay) {
            rv->out_kind = d->pict_type == PICT_B ? RV_OUT_B : RV_OUT_CUR;
        } else if (rv->have_last) {
            rv->out_kind = RV_OUT_LAST;
        }
    }
    return RV_OK;
}

// -- slice decode (rv10_decode_packet) ---------------------------------------------------------------------

static inline int rv10_decode_picture_header(RvDecoder* rv);
static inline int rv20_decode_picture_header(RvDecoder* rv, int whole_size);
static inline int rv_frame_start(RvDecoder* rv);
static inline void rv_set_qscale(RvDecoder* rv, int qscale);
static inline int rv_decode_mb(RvDecoder* rv);
static inline void rv_update_motion_val(RvDecoder* rv);
static inline void rv_reconstruct_mb(RvDecoder* rv);
static inline void rv_loop_filter(RvDecoder* rv);

static inline int rv_decode_packet(RvDecoder* rv, const uint8_t* buf, int buf_size, int buf_size2, int whole_size)
{
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    init_get_bits(gb, buf, buf_size > buf_size2 ? buf_size : buf_size2);
    int active_bits_size = buf_size * 8;
    int mb_count = rv->codec == RV_CODEC_RV10 ? rv10_decode_picture_header(rv) : rv20_decode_picture_header(rv, whole_size);
    if (mb_count < 0) {
        return mb_count == RV_ERR_SKIP ? RV_ERR_SKIP : (mb_count == RV_ERR_UNSUP ? RV_ERR_UNSUP : RV_ERR_DATA);
    }
    if (d->mb_x >= d->mb_width || d->mb_y >= d->mb_height) {
        return RV_ERR_DATA;
    }
    int mb_pos = d->mb_y * d->mb_width + d->mb_x;
    int left = d->mb_width * d->mb_height - mb_pos;
    if (mb_count > left) {
        return RV_ERR_DATA;
    }
    if (whole_size < d->mb_width * d->mb_height / 8) {
        return RV_ERR_DATA;
    }

    if ((d->mb_x == 0 && d->mb_y == 0) || !rv->cur_active) {
        if (rv->cur_active) {
            rv_finish_picture(rv);
            d->mb_x = d->mb_y = d->resync_mb_x = d->resync_mb_y = 0;
        }
        int r = rv_frame_start(rv);
        if (r < 0) {
            return r;
        }
    } else if (rv->cur_pict_type != d->pict_type) {
        return RV_ERR_DATA;      // slice type mismatch
    }

    if (rv->codec == RV_CODEC_RV10) {
        if (d->mb_y == 0) {
            d->first_slice_line = 1;
        }
    } else {
        d->first_slice_line = 1;
        d->resync_mb_x = d->mb_x;
    }
    d->resync_mb_y = d->mb_y;

    rv_set_qscale(rv, d->qscale);

    rv->first_dc_coded[0] = rv->first_dc_coded[1] = rv->first_dc_coded[2] = 0;

    for (rv->mb_num_left = mb_count; rv->mb_num_left > 0; rv->mb_num_left--) {
        mp4_init_block_index(d);
        d->mv_dir = RV_DIR_FORWARD;
        d->mv_type = 0;
        int ret = rv_decode_mb(rv);

        // The slice end check of ff_h263_decode_mb again, against the slice's own size.
        if (ret != RV_SLICE_ERROR && active_bits_size >= get_bits_count(gb)) {
            unsigned v = show_bits(gb, 16);
            if (get_bits_count(gb) + 16 > active_bits_size) {
                v >>= get_bits_count(gb) + 16 - active_bits_size;
            }
            if (!v) {
                ret = RV_SLICE_END;
            }
        }
        if (ret != RV_SLICE_ERROR && active_bits_size < get_bits_count(gb) && 8 * buf_size2 >= get_bits_count(gb)) {
            active_bits_size = buf_size2 * 8;
            ret = RV_SLICE_OK;
        }
        if (ret == RV_SLICE_ERROR || active_bits_size < get_bits_count(gb)) {
            return RV_ERR_DATA;
        }
        if (d->pict_type != PICT_B) {
            rv_update_motion_val(rv);
        }
        rv_reconstruct_mb(rv);
        if (rv->loop_filter) {
            rv_loop_filter(rv);
        }

        if (++d->mb_x == d->mb_width) {
            d->mb_x = 0;
            d->mb_y++;
        }
        if (d->mb_x == d->resync_mb_x) {
            d->first_slice_line = 0;
        }
        if (ret == RV_SLICE_END) {
            break;
        }
    }
    return active_bits_size;
}

// -- picture headers ---------------------------------------------------------------------------------------

static inline int rv_decode_dc(RvDecoder* rv, int n);
static inline int rv_resize(RvDecoder* rv, int width, int height);
static inline int rv_decode_mba(RvDecoder* rv);

// rv10_decode_picture_header: returns the MB count of the slice, or < 0.
static inline int rv10_decode_picture_header(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    skip_bits1(gb);     // marker ("marker missing" is only logged)
    d->pict_type = get_bits1(gb) ? PICT_P : PICT_I;
    int pb_frame = (int)get_bits1(gb);
    if (pb_frame) {
        return RV_ERR_UNSUP;    // FFmpeg asks for a sample too
    }
    d->qscale = (int)get_bits(gb, 5);
    if (d->qscale == 0) {
        return RV_ERR_DATA;
    }
    if (d->pict_type == PICT_I && rv->rv10_version == 3) {
        // specific MPEG like DC coding not used
        rv->last_dc[0] = (int)get_bits(gb, 8);
        rv->last_dc[1] = (int)get_bits(gb, 8);
        rv->last_dc[2] = (int)get_bits(gb, 8);
    }
    // where several packets make one picture, the position of the slice's first MB
    int mb_count;
    int mb_xy = d->mb_x + d->mb_y * d->mb_width;
    if (show_bits(gb, 12) == 0 || (mb_xy && mb_xy < rv->mb_num)) {
        d->mb_x = (int)get_bits(gb, 6);
        d->mb_y = (int)get_bits(gb, 6);
        mb_count = (int)get_bits(gb, 12);
    } else {
        d->mb_x = 0;
        d->mb_y = 0;
        mb_count = d->mb_width * d->mb_height;
    }
    skip_bits(gb, 3);   // ignored
    return mb_count;
}

// rv20_decode_picture_header: returns the MB count from the slice's first MB to the picture's end, or < 0.
static inline int rv20_decode_picture_header(RvDecoder* rv, int whole_size)
{
    static const int pict_types[4] = { PICT_I, PICT_I, PICT_P, PICT_B };
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    int minor = (int)RV_GET_MINOR_VER(rv->sub_id);

    d->pict_type = pict_types[get_bits(gb, 2)];
    if (rv->low_delay && d->pict_type == PICT_B) {
        return RV_ERR_DATA;     // low delay B
    }
    if (!rv->have_last && d->pict_type == PICT_B) {
        return RV_ERR_DATA;     // early B-frame
    }
    if (get_bits1(gb)) {
        return RV_ERR_DATA;     // reserved bit set
    }
    d->qscale = (int)get_bits(gb, 5);
    if (d->qscale == 0) {
        return RV_ERR_DATA;
    }
    if (minor >= 2) {
        rv->loop_filter = (int)get_bits1(gb);
    }
    int seq;
    if (minor <= 1) {
        seq = (int)get_bits(gb, 8) << 7;
    } else {
        seq = (int)get_bits(gb, 13) << 2;
    }

    int rpr_max = rv->extradata[1] & 7;
    if (rpr_max) {
        int rpr_bits = mp4_av_log2((unsigned)rpr_max) + 1;
        int f = (int)get_bits(gb, rpr_bits);
        int new_w, new_h;
        if (f) {
            if (rv->extradata_size < 8 + 2 * f) {
                return RV_ERR_DATA;
            }
            new_w = 4 * rv->extradata[6 + 2 * f];
            new_h = 4 * rv->extradata[7 + 2 * f];
        } else {
            new_w = rv->orig_width;
            new_h = rv->orig_height;
        }
        if (new_w != d->width || new_h != d->height) {
            if (new_w <= 0 || new_h <= 0) {
                return RV_ERR_DATA;
            }
            if (whole_size < (new_w + 15) / 16 * ((new_h + 15) / 16) / 8) {
                return RV_ERR_DATA;
            }
            if (rv_resize(rv, new_w, new_h) < 0) {
                return RV_ERR_DATA;
            }
        }
    }

    int mb_pos = rv_decode_mba(rv);

    int64_t seq64 = (int64_t)(int32_t)(seq | (int32_t)(rv->time & ~(int64_t)0x7FFF));
    if (seq64 - rv->time > 0x4000) {
        seq64 -= 0x8000;
    }
    if (seq64 - rv->time < -0x4000) {
        seq64 += 0x8000;
    }
    if (seq64 != rv->time) {
        if (d->pict_type != PICT_B) {
            rv->time = seq64;
            rv->pp_time = (uint16_t)(rv->time - rv->last_non_b_time);
            rv->last_non_b_time = rv->time;
        } else {
            rv->time = seq64;
            rv->pb_time = (uint16_t)(rv->pp_time - (rv->last_non_b_time - rv->time));
        }
    }
    if (d->pict_type == PICT_B) {
        int pp = rv->pp_time, pb = rv->pb_time;
        if (pp <= pb || pp <= pp - pb || pp <= 0) {
            return RV_ERR_SKIP;     // messed up order, possibly from seeking: the B picture is skipped
        }
        for (int i = 0; i < RV_DIRECT_TAB_SIZE; i++) {     // ff_mpeg4_init_direct_mv
            rv->direct_scale_mv[0][i] = (int16_t)((i - RV_DIRECT_TAB_BIAS) * pb / pp);
            rv->direct_scale_mv[1][i] = (int16_t)((i - RV_DIRECT_TAB_BIAS) * (pb - pp) / pp);
        }
    }

    d->no_rounding = (int)get_bits1(gb);

    if (minor <= 1 && d->pict_type == PICT_B) {
        skip_bits(gb, 5);   // the binary decoder reads 3+2 bits here but they don't seem to be used
    }

    rv->aic = d->pict_type == PICT_I;
    rv->dc_scale_table = rv->aic ? rv_aic_dc_scale_table : rv_mpeg1_dc_scale_table;
    rv->loop_filter = 1;

    return d->mb_width * d->mb_height - mb_pos;
}

// ff_h263_decode_mba
static inline int rv_decode_mba(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    int i;
    for (i = 0; i < 6; i++) {
        if (rv->mb_num - 1 <= rv_mba_max[i]) {
            break;
        }
    }
    int mb_pos = (int)get_bits(&d->gb, rv_mba_length[i]);
    d->mb_x = mb_pos % d->mb_width;
    d->mb_y = mb_pos / d->mb_width;
    return mb_pos;
}

// -- pictures (ff_mpv_frame_start, ff_mpv_frame_end, ff_mpv_alloc_dummy_frames) ---------------------------

static inline void rv_fill_gray(uint8_t* p, size_t n) { memset(p, 0x80, n); }

static inline int rv_frame_start(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    if (d->pict_type != PICT_B) {
        // last_pic = next_pic; next_pic = cur_pic (the buffer last_pic gave up)
        uint8_t* t;
        t = d->y; d->y = d->refY; d->refY = t;
        t = d->u; d->u = d->refU; d->refU = t;
        t = d->v; d->v = d->refV; d->refV = t;
        rv->have_last = rv->have_next;
        rv->have_next = 1;
    }
    size_t ySize = (size_t)d->yStride * d->codedH;
    size_t cSize = (size_t)d->cStride * (d->codedH >> 1);
    if (!rv->have_last && d->pict_type != PICT_I) {
        // a dummy last picture, mid-gray (luma 0x80: not FLV or H.263)
        rv_fill_gray(d->refY, ySize);
        rv_fill_gray(d->refU, cSize);
        rv_fill_gray(d->refV, cSize);
        rv->have_last = 1;
    }
    if (!rv->have_next && d->pict_type == PICT_B) {
        rv_fill_gray(d->y, ySize);
        rv_fill_gray(d->u, cSize);
        rv_fill_gray(d->v, cSize);
        rv->have_next = 1;
    }
    memset(d->mot_base, 0, (size_t)rv->grid_elems * 2 * sizeof(int16_t));
    memset(rv->mot1_base, 0, (size_t)rv->grid_elems * 2 * sizeof(int16_t));
    rv->cur_active = 1;
    rv->cur_pict_type = d->pict_type;
    return RV_OK;
}

// The end of a picture: an I or P picture becomes next_pic, whose MB types and MVs direct mode reads.
static inline void rv_finish_picture(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    if (rv->cur_pict_type != PICT_B) {
        memcpy(d->bwd_mot, d->mot_base, (size_t)rv->grid_elems * 2 * sizeof(int16_t));
        for (int i = 0; i < rv->mb_tab_elems; i++) {
            d->bwd_is8x8[i] = (rv->mb_flags[i] & RV_MB_8X8) ? 1 : 0;
        }
    }
    rv->cur_active = 0;
}

// (Re)size the planes and tables (ff_mpv_common_end + ff_mpv_common_init): the pictures are dropped.
static inline int rv_resize(RvDecoder* rv, int width, int height)
{
    Mp4Decoder* d = &rv->m;
    d->width = width;
    d->height = height;
    if (mp4_alloc(d) != MP4_OK) {
        return RV_ERR_DATA;
    }
    rv->mb_num = d->mb_width * d->mb_height;
    int mbtab = d->mb_stride * (d->mb_height + 1);
    if (mbtab != rv->mb_tab_elems || d->grid_elems != rv->grid_elems) {
        free(rv->mb_flags); free(rv->mb_qscale); free(rv->mot1_base);
        rv->mb_flags = (uint8_t*)calloc((size_t)mbtab, 1);
        rv->mb_qscale = (uint8_t*)calloc((size_t)mbtab, 1);
        rv->mot1_base = (int16_t*)calloc((size_t)d->grid_elems * 2, sizeof(int16_t));
        if (!rv->mb_flags || !rv->mb_qscale || !rv->mot1_base) {
            return RV_ERR_DATA;
        }
        rv->mb_tab_elems = mbtab;
        rv->grid_elems = d->grid_elems;
    }
    rv->mot1_val = rv->mot1_base + (d->mot_val - d->mot_base);
    // dc_val starts at 1024 and ac_val at 0 (ff_mpv_init_context_frame); RV never cleans them after.
    for (int i = 0; i < d->grid_elems; i++) {
        d->dc_base[i] = 1024;
    }
    memset(d->ac_base, 0, (size_t)d->grid_elems * 16 * sizeof(int16_t));
    memset(d->bwd_mot, 0, (size_t)d->grid_elems * 2 * sizeof(int16_t));
    memset(d->bwd_is8x8, 0, (size_t)mbtab);
    rv->have_last = rv->have_next = 0;
    rv->cur_active = 0;
    return RV_OK;
}

// ff_set_qscale with the RV tables
static inline void rv_set_qscale(RvDecoder* rv, int qscale)
{
    Mp4Decoder* d = &rv->m;
    if (qscale < 1) {
        qscale = 1;
    } else if (qscale > 31) {
        qscale = 31;
    }
    d->qscale = qscale;
    d->chroma_qscale = rv->chroma_qscale_table[qscale];
    d->y_dc_scale = rv->dc_scale_table[qscale];
    d->c_dc_scale = rv->dc_scale_table[d->chroma_qscale];
}

// -- macroblock decode (ff_h263_decode_mb, without PB frames, UMV, alternative inter VLC or OBMC) -----------

static inline int rv_decode_block(RvDecoder* rv, int16_t* block, int n, int coded);
static inline int rv_decode_motion(RvDecoder* rv, int pred);
static inline int16_t* rv_pred_motion(RvDecoder* rv, int16_t* grid, int block, int* px, int* py);
static inline void rv_decode_dquant(RvDecoder* rv);
static inline void rv_set_direct_mv(RvDecoder* rv);

static inline int rv_decode_mb(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    const int xy = d->mb_x + d->mb_y * d->mb_stride;
    int cbpc, cbpy, cbp, dquant, pred_x, pred_y, mx, my;

    if (d->pict_type == PICT_P) {
        do {
            if (get_bits1(gb)) {
                // skipped MB
                d->mb_intra = 0;
                for (int i = 0; i < 6; i++) {
                    d->block_last_index[i] = -1;
                }
                d->mv_dir = RV_DIR_FORWARD;
                d->mv_type = 0;
                rv->mb_flags[xy] = RV_MB_SKIP;
                d->mv[0][0][0] = 0;
                d->mv[0][0][1] = 0;
                d->mb_skipped = !rv->loop_filter;
                goto end;
            }
            cbpc = get_vlc2(gb, g_inter_mcbpc.table, g_inter_mcbpc.bits);
            if (cbpc < 0) {
                return RV_SLICE_ERROR;
            }
        } while (cbpc == 20);

        memset(d->block, 0, sizeof(d->block));
        dquant = cbpc & 8;
        d->mb_intra = (cbpc & 4) != 0;
        if (d->mb_intra) {
            goto intra;
        }
        cbpy = get_vlc2(gb, g_cbpy.table, g_cbpy.bits);
        if (cbpy < 0) {
            return RV_SLICE_ERROR;
        }
        cbpy ^= 0xF;
        cbp = (cbpc & 3) | (cbpy << 2);
        if (dquant) {
            rv_decode_dquant(rv);
        }
        d->mv_dir = RV_DIR_FORWARD;
        if ((cbpc & 16) == 0) {
            rv->mb_flags[xy] = 0;
            d->mv_type = 0;
            rv_pred_motion(rv, d->mot_val, 0, &pred_x, &pred_y);
            mx = rv_decode_motion(rv, pred_x);
            if (mx >= 0xffff) {
                return RV_SLICE_ERROR;
            }
            my = rv_decode_motion(rv, pred_y);
            if (my >= 0xffff) {
                return RV_SLICE_ERROR;
            }
            d->mv[0][0][0] = mx;
            d->mv[0][0][1] = my;
        } else {
            rv->mb_flags[xy] = RV_MB_8X8;
            d->mv_type = 1;
            for (int i = 0; i < 4; i++) {
                int16_t* mot_val = rv_pred_motion(rv, d->mot_val, i, &pred_x, &pred_y);
                mx = rv_decode_motion(rv, pred_x);
                if (mx >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                my = rv_decode_motion(rv, pred_y);
                if (my >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                d->mv[0][i][0] = mx;
                d->mv[0][i][1] = my;
                mot_val[0] = (int16_t)mx;
                mot_val[1] = (int16_t)my;
            }
        }
    } else if (d->pict_type == PICT_B) {
        const int stride = d->b8_stride;
        const int b0 = d->block_index[0];
        int16_t* mot_val0 = d->mot_val + b0 * 2;
        int16_t* mot_val1 = rv->mot1_val + b0 * 2;
        // FIXME ugly (FFmpeg's): the MB's MVs of both directions start at 0
        for (int k = 0; k < 4; k++) {
            mot_val0[k] = mot_val0[k + 2 * stride] = 0;
            mot_val1[k] = mot_val1[k + 2 * stride] = 0;
        }
        int mb_type;
        do {
            int code = get_vlc2(gb, g_rv_mbtype_b.table, g_rv_mbtype_b.bits);
            if (code < 0) {
                return RV_SLICE_ERROR;
            }
            mb_type = rv_mbtype_b_map[code];
        } while (!mb_type);

        rv->mb_flags[xy] = 0;
        d->mb_intra = (mb_type & RVB_INTRA) != 0;
        if (mb_type & RVB_CBP) {
            memset(d->block, 0, sizeof(d->block));
            cbpc = get_vlc2(gb, g_rv_cbpc_b.table, g_rv_cbpc_b.bits);
            if (d->mb_intra) {
                dquant = mb_type & RVB_QUANT;
                goto intra;
            }
            cbpy = get_vlc2(gb, g_cbpy.table, g_cbpy.bits);
            if (cbpy < 0) {
                return RV_SLICE_ERROR;
            }
            cbpy ^= 0xF;
            cbp = (cbpc & 3) | (cbpy << 2);
        } else {
            cbp = 0;
        }
        if (mb_type & RVB_QUANT) {
            rv_decode_dquant(rv);
        }
        if (mb_type & RVB_DIRECT) {
            d->mv_dir = RV_DIR_FORWARD | RV_DIR_BACKWARD;
            rv_set_direct_mv(rv);
        } else {
            d->mv_dir = 0;
            d->mv_type = 0;
            if (mb_type & RVB_FORWARD) {
                int16_t* mot_val = rv_pred_motion(rv, d->mot_val, 0, &pred_x, &pred_y);
                d->mv_dir = RV_DIR_FORWARD;
                mx = rv_decode_motion(rv, pred_x);
                if (mx >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                my = rv_decode_motion(rv, pred_y);
                if (my >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                d->mv[0][0][0] = mx;
                d->mv[0][0][1] = my;
                mot_val[0] = mot_val[2] = mot_val[0 + 2 * stride] = mot_val[2 + 2 * stride] = (int16_t)mx;
                mot_val[1] = mot_val[3] = mot_val[1 + 2 * stride] = mot_val[3 + 2 * stride] = (int16_t)my;
            }
            if (mb_type & RVB_BACKWARD) {
                int16_t* mot_val = rv_pred_motion(rv, rv->mot1_val, 0, &pred_x, &pred_y);
                d->mv_dir |= RV_DIR_BACKWARD;
                mx = rv_decode_motion(rv, pred_x);
                if (mx >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                my = rv_decode_motion(rv, pred_y);
                if (my >= 0xffff) {
                    return RV_SLICE_ERROR;
                }
                d->mv[1][0][0] = mx;
                d->mv[1][0][1] = my;
                mot_val[0] = mot_val[2] = mot_val[0 + 2 * stride] = mot_val[2 + 2 * stride] = (int16_t)mx;
                mot_val[1] = mot_val[3] = mot_val[1 + 2 * stride] = mot_val[3 + 2 * stride] = (int16_t)my;
            }
        }
    } else {
        // I picture
        do {
            cbpc = get_vlc2(gb, g_intra_mcbpc.table, g_intra_mcbpc.bits);
            if (cbpc < 0) {
                return RV_SLICE_ERROR;
            }
        } while (cbpc == 8);
        memset(d->block, 0, sizeof(d->block));
        dquant = cbpc & 4;
        d->mb_intra = 1;
intra:
        rv->mb_flags[xy] = 0;
        if (rv->aic) {
            d->ac_pred = (int)get_bits1(gb);
            if (d->ac_pred) {
                rv->aic_dir = (int)get_bits1(gb);
            }
        } else {
            d->ac_pred = 0;
        }
        cbpy = get_vlc2(gb, g_cbpy.table, g_cbpy.bits);
        if (cbpy < 0) {
            return RV_SLICE_ERROR;
        }
        cbp = (cbpc & 3) | (cbpy << 2);
        if (dquant) {
            rv_decode_dquant(rv);
        }
    }

    for (int i = 0; i < 6; i++) {
        if (rv_decode_block(rv, d->block[i], i, cbp & 32) < 0) {
            return RV_SLICE_ERROR;
        }
        cbp += cbp;
    }
end:
    if (get_bits_left(gb) < 0) {
        return RV_SLICE_INVALID;
    }
    {
        // per-MB end of slice check
        unsigned v = show_bits(gb, 16);
        if (get_bits_left(gb) < 16) {
            v >>= 16 - get_bits_left(gb);
        }
        if (v == 0) {
            return RV_SLICE_END;
        }
    }
    return RV_SLICE_OK;
}

// h263_decode_dquant
static inline void rv_decode_dquant(RvDecoder* rv)
{
    static const int8_t quant_tab[4] = { -1, -2, 1, 2 };
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    int qscale;
    if (rv->modified_quant) {
        if (get_bits1(gb)) {
            qscale = rv_modified_quant_tab[get_bits1(gb)][d->qscale];
        } else {
            qscale = (int)get_bits(gb, 5);
        }
    } else {
        qscale = d->qscale + quant_tab[get_bits(gb, 2)];
    }
    rv_set_qscale(rv, qscale);
}

// ff_h263_decode_motion with f_code 1, and H.263 long vectors where the extradata asks for them.
static inline int rv_decode_motion(RvDecoder* rv, int pred)
{
    GetBits* gb = &rv->m.gb;
    int code = get_vlc2(gb, g_mv.table, g_mv.bits);
    if (code == 0) {
        return pred;
    }
    if (code < 0) {
        return 0xffff;
    }
    int sign = (int)get_bits1(gb);
    int val = code;
    if (sign) {
        val = -val;
    }
    val += pred;
    if (!rv->long_vectors) {
        val = mp4_sign_extend(val, 6);
    } else {
        // horrible H.263 long vector mode
        if (pred < -31 && val < -63) {
            val += 64;
        }
        if (pred > 32 && val > 63) {
            val -= 64;
        }
    }
    return val;
}

// ff_h263_pred_motion (h263_pred 0) over a motion_val grid; returns the block's entry.
static inline int16_t* rv_pred_motion(RvDecoder* rv, int16_t* grid, int block, int* px, int* py)
{
    static const int off[4] = { 2, 1, 1, -1 };
    Mp4Decoder* d = &rv->m;
    const int wrap = d->b8_stride;
    int16_t* mot_val = grid + d->block_index[block] * 2;
    int16_t* A = mot_val - 2;
    int16_t* B;
    int16_t* C;
    if (d->first_slice_line && block < 3) {
        if (block == 0) {
            if (d->mb_x == d->resync_mb_x) {
                *px = *py = 0;
            } else {
                *px = A[0];
                *py = A[1];
            }
        } else if (block == 1) {
            *px = A[0];
            *py = A[1];
        } else {
            B = mot_val - wrap * 2;
            C = mot_val + (off[block] - wrap) * 2;
            if (d->mb_x == d->resync_mb_x) {
                A[0] = A[1] = 0;
            }
            *px = mp4_mid_pred(A[0], B[0], C[0]);
            *py = mp4_mid_pred(A[1], B[1], C[1]);
        }
    } else {
        B = mot_val - wrap * 2;
        C = mot_val + (off[block] - wrap) * 2;
        *px = mp4_mid_pred(A[0], B[0], C[0]);
        *py = mp4_mid_pred(A[1], B[1], C[1]);
    }
    return mot_val;
}

// ff_h263_update_motion_val (no field MVs here)
static inline void rv_update_motion_val(RvDecoder* rv)
{
    mp4_update_motion_val(&rv->m);
}

// set_direct_mv (ituh263dec.c): from next_pic's MVs, scaled by the B picture's distance.
static inline void rv_set_one_direct_mv(RvDecoder* rv, int i)
{
    Mp4Decoder* d = &rv->m;
    const int xy = d->block_index[i];
    const uint16_t time_pp = rv->pp_time;
    const uint16_t time_pb = rv->pb_time;
    int p_mx = d->bwd_mot_val[xy * 2];
    if ((unsigned)(p_mx + RV_DIRECT_TAB_BIAS) < RV_DIRECT_TAB_SIZE) {
        d->mv[0][i][0] = rv->direct_scale_mv[0][p_mx + RV_DIRECT_TAB_BIAS];
        d->mv[1][i][0] = rv->direct_scale_mv[1][p_mx + RV_DIRECT_TAB_BIAS];
    } else {
        d->mv[0][i][0] = p_mx * time_pb / time_pp;
        d->mv[1][i][0] = p_mx * (time_pb - time_pp) / time_pp;
    }
    int p_my = d->bwd_mot_val[xy * 2 + 1];
    if ((unsigned)(p_my + RV_DIRECT_TAB_BIAS) < RV_DIRECT_TAB_SIZE) {
        d->mv[0][i][1] = rv->direct_scale_mv[0][p_my + RV_DIRECT_TAB_BIAS];
        d->mv[1][i][1] = rv->direct_scale_mv[1][p_my + RV_DIRECT_TAB_BIAS];
    } else {
        d->mv[0][i][1] = p_my * time_pb / time_pp;
        d->mv[1][i][1] = p_my * (time_pb - time_pp) / time_pp;
    }
}

static inline void rv_set_direct_mv(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    const int mb_index = d->mb_x + d->mb_y * d->mb_stride;
    if (d->bwd_is8x8[mb_index]) {
        for (int i = 0; i < 4; i++) {
            rv_set_one_direct_mv(rv, i);
        }
    } else {
        rv_set_one_direct_mv(rv, 0);
        for (int i = 1; i < 4; i++) {
            d->mv[0][i][0] = d->mv[0][0][0];
            d->mv[0][i][1] = d->mv[0][0][1];
            d->mv[1][i][0] = d->mv[1][0][0];
            d->mv[1][i][1] = d->mv[1][0][1];
        }
    }
    d->mv_type = 1;     // MV_TYPE_8X8 either way, which the chroma MV rounding sees
}

// -- block decode (h263_decode_block, h263_pred_acdc, ff_rv_decode_dc) --------------------------------------

static inline void rv_pred_acdc(RvDecoder* rv, int16_t* block, int n);

static inline int rv_decode_block(RvDecoder* rv, int16_t* block, int n, int coded)
{
    Mp4Decoder* d = &rv->m;
    GetBits* gb = &d->gb;
    const RL_VLC_ELEM* rl_vlc = g_rl_inter[0].table;
    int rl_bits = g_rl_inter[0].bits;
    const uint8_t* scan_table = d->intra_scan;
    int level, i, run;

    if (rv->aic && d->mb_intra) {
        i = 0;
        if (!coded) {
            rv_pred_acdc(rv, block, n);
            d->block_last_index[n] = 0;
            return 0;
        }
        rl_vlc = g_rv_rl_aic.table;
        rl_bits = g_rv_rl_aic.bits;
        if (d->ac_pred) {
            scan_table = rv->aic_dir ? d->v_scan : d->h_scan;   // left : top
        }
    } else if (d->mb_intra) {
        // DC coefficient
        if (rv->codec == RV_CODEC_RV10 && rv->rv10_version == 3 && d->pict_type == PICT_I) {
            int component = n <= 3 ? 0 : n - 4 + 1;
            level = rv->last_dc[component];
            if (rv->first_dc_coded[component]) {
                int diff = rv_decode_dc(rv, n);
                if (diff < 0) {
                    return -1;
                }
                level += diff;
                level = level & 0xff;   // handle wrap round
                rv->last_dc[component] = level;
            } else {
                rv->first_dc_coded[component] = 1;
            }
        } else {
            level = (int)get_bits(gb, 8);
            if (level == 255) {
                level = 128;
            }
        }
        block[0] = (int16_t)level;
        i = 1;
    } else {
        i = 0;
    }
    if (!coded) {
        d->block_last_index[n] = i - 1;
        return 0;
    }

    i--;    // offset by -1 to allow direct indexing of scan_table
    for (;;) {
        get_rl_vlc(gb, rl_vlc, rl_bits, &level, &run);
        if (run == 66) {
            if (level) {
                return -1;      // illegal ac vlc code
            }
            // escape
            run = (int)get_bits(gb, 7) + 1;
            level = (int8_t)get_bits(gb, 8);
            if (level == -128) {
                if (rv->codec == RV_CODEC_RV10) {
                    level = get_sbits(gb, 12);
                } else {
                    int lo = (int)get_bits(gb, 5);
                    level = lo | (get_sbits(gb, 6) * (1 << 5));
                }
            }
        } else {
            if (get_bits1(gb)) {
                level = -level;
            }
        }
        i += run;
        if (i >= 64) {
            // redo update without last flag, revert -1 offset
            i = i - run + ((run - 1) & 63) + 1;
            if (i < 64) {
                block[scan_table[i]] = (int16_t)level;     // only last marker, no overrun
                break;
            }
            return -1;          // run overflow
        }
        block[scan_table[i]] = (int16_t)level;
    }
    if (d->mb_intra && rv->aic) {
        rv_pred_acdc(rv, block, n);
    }
    d->block_last_index[n] = i;
    return 0;
}

// h263_pred_acdc
static inline void rv_pred_acdc(RvDecoder* rv, int16_t* block, int n)
{
    Mp4Decoder* d = &rv->m;
    const int xy = d->block_index[n];
    int16_t* dc_val = d->dc_val + xy;
    int16_t* ac_val = d->ac_val + xy * 16;
    int wrap, scale, pred_dc;
    if (n < 4) {
        wrap = d->b8_stride;
        scale = d->y_dc_scale;
    } else {
        wrap = d->mb_stride;
        scale = d->c_dc_scale;
    }
    // B C
    // A X
    int a = dc_val[-1];
    int c = dc_val[-wrap];
    // no prediction outside the GOB boundary
    if (d->first_slice_line && n != 3) {
        if (n != 2) {
            c = 1024;
        }
        if (n != 1 && d->mb_x == d->resync_mb_x) {
            a = 1024;
        }
    }
    if (d->ac_pred) {
        pred_dc = 1024;
        if (rv->aic_dir) {
            // left prediction
            if (a != 1024) {
                const int16_t* ac_val2 = ac_val - 16;
                for (int i = 1; i < 8; i++) {
                    block[i << 3] += ac_val2[i];
                }
                pred_dc = a;
            }
        } else {
            // top prediction
            if (c != 1024) {
                const int16_t* ac_val2 = ac_val - 16 * wrap;
                for (int i = 1; i < 8; i++) {
                    block[i] += ac_val2[i + 8];
                }
                pred_dc = c;
            }
        }
    } else {
        // just DC prediction
        if (a != 1024 && c != 1024) {
            pred_dc = (a + c) >> 1;
        } else if (a != 1024) {
            pred_dc = a;
        } else {
            pred_dc = c;
        }
    }
    // we assume pred is positive
    int dc = block[0] * scale + pred_dc;
    if (dc < 0) {
        dc = 0;
    } else {
        dc |= 1;
    }
    block[0] = (int16_t)dc;
    *dc_val = block[0];
    for (int i = 1; i < 8; i++) {
        ac_val[i] = block[i << 3];      // left copy
    }
    for (int i = 1; i < 8; i++) {
        ac_val[8 + i] = block[i];       // top copy
    }
}

// ff_rv_decode_dc
static inline int rv_decode_dc(RvDecoder* rv, int n)
{
    GetBits* gb = &rv->m.gb;
    if (n < 4) {
        return get_vlc2(gb, s_rv_dc_lum, RV_DC_VLC_BITS);
    }
    int code = get_vlc2(gb, s_rv_dc_chrom, RV_DC_VLC_BITS);
    return code < 0 ? -1 : code;
}

// -- reconstruction (ff_mpv_reconstruct_mb for H.263, dct_unquantize_h263_*) -----------------------------------

static inline void rv_dequant_intra(RvDecoder* rv, int16_t* block, int n, int qscale)
{
    Mp4Decoder* d = &rv->m;
    int qmul = qscale << 1;
    int qadd;
    if (!rv->aic) {
        block[0] = (int16_t)(block[0] * (n < 4 ? d->y_dc_scale : d->c_dc_scale));
        qadd = (qscale - 1) | 1;
    } else {
        qadd = 0;
    }
    int nCoeffs = d->ac_pred ? 63 : d->intra_raster_end[d->block_last_index[n]];
    for (int i = 1; i <= nCoeffs; i++) {
        int level = block[i];
        if (level) {
            block[i] = (int16_t)(level < 0 ? level * qmul - qadd : level * qmul + qadd);
        }
    }
}

static inline void rv_dequant_inter(RvDecoder* rv, int16_t* block, int n, int qscale)
{
    Mp4Decoder* d = &rv->m;
    int qadd = (qscale - 1) | 1;
    int qmul = qscale << 1;
    int nCoeffs = d->intra_raster_end[d->block_last_index[n]];
    for (int i = 0; i <= nCoeffs; i++) {
        int level = block[i];
        if (level) {
            block[i] = (int16_t)(level < 0 ? level * qmul - qadd : level * qmul + qadd);
        }
    }
}

static inline void rv_reconstruct_mb(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    const int is_b = d->pict_type == PICT_B;
    uint8_t* dY = is_b ? d->bY : d->y;
    uint8_t* dU = is_b ? d->bU : d->u;
    uint8_t* dV = is_b ? d->bV : d->v;
    rv->mb_qscale[d->mb_y * d->mb_stride + d->mb_x] = (uint8_t)d->qscale;
    d->mb_skipped = 0;
    if (!d->mb_intra) {
        // B pictures predict with rounding; P with no_rounding as the header says
        int rnd = is_b ? 1 : !d->no_rounding;
        int avg = 0;
        if (d->mv_dir & RV_DIR_FORWARD) {
            mp4_mc_pred(d, dY, dU, dV, d->refY, d->refU, d->refV, d->mv[0], d->mv_type, rnd, rnd, 0);
            avg = 1;
        }
        if (d->mv_dir & RV_DIR_BACKWARD) {
            mp4_mc_pred(d, dY, dU, dV, d->y, d->u, d->v, d->mv[1], d->mv_type, rnd, rnd, avg);
        }
        for (int n = 0; n < 6; n++) {
            if (d->block_last_index[n] < 0) {
                continue;
            }
            rv_dequant_inter(rv, d->block[n], n, n < 4 ? d->qscale : d->chroma_qscale);
            uint8_t* dest; int stride;
            mp4_block_dest_in(d, dY, dU, dV, n, &dest, &stride);
            MP4_IDCT8_ADD(dest, stride, d->block[n]);
        }
    } else {
        for (int n = 0; n < 6; n++) {
            rv_dequant_intra(rv, d->block[n], n, n < 4 ? d->qscale : d->chroma_qscale);
            uint8_t* dest; int stride;
            mp4_block_dest_in(d, dY, dU, dV, n, &dest, &stride);
            MP4_IDCT8_PUT(dest, stride, d->block[n]);
        }
    }
}

// -- loop filter (ff_h263_loop_filter, h263_h/v_loop_filter_c) -------------------------------------------------

static inline int rv_clip(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// One filter tap set across an edge: p0 p1 | p2 p3, `step` apart, 8 times `along` apart.
static inline void rv_edge_filter(uint8_t* src, int step, int along, int qscale)
{
    const int strength = rv_loop_filter_strength[qscale];
    for (int k = 0; k < 8; k++) {
        uint8_t* s = src + k * along;
        int p0 = s[-2 * step];
        int p1 = s[-1 * step];
        int p2 = s[0];
        int p3 = s[step];
        int dd = (p0 - p3 + 4 * (p2 - p1)) / 8;
        int d1;
        if (dd < -2 * strength) {
            d1 = 0;
        } else if (dd < -strength) {
            d1 = -2 * strength - dd;
        } else if (dd < strength) {
            d1 = dd;
        } else if (dd < 2 * strength) {
            d1 = 2 * strength - dd;
        } else {
            d1 = 0;
        }
        p1 += d1;
        p2 -= d1;
        if (p1 & 256) {
            p1 = ~(p1 >> 31);
        }
        if (p2 & 256) {
            p2 = ~(p2 >> 31);
        }
        s[-1 * step] = (uint8_t)p1;
        s[0] = (uint8_t)p2;
        int ad1 = (d1 < 0 ? -d1 : d1) >> 1;
        int d2 = rv_clip((p0 - p3) / 4, -ad1, ad1);
        s[-2 * step] = (uint8_t)(p0 - d2);
        s[step] = (uint8_t)(p3 + d2);
    }
}

// h263_h_loop_filter: a vertical edge at src (pixels left and right of it), 8 rows
static inline void rv_h_filter(uint8_t* src, int stride, int qscale) { rv_edge_filter(src, 1, stride, qscale); }
// h263_v_loop_filter: a horizontal edge at src (pixels above and below it), 8 columns
static inline void rv_v_filter(uint8_t* src, int stride, int qscale) { rv_edge_filter(src, stride, 1, qscale); }

static inline void rv_loop_filter(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    const int is_b = d->pict_type == PICT_B;
    const int linesize = d->yStride;
    const int uvlinesize = d->cStride;
    const int xy = d->mb_y * d->mb_stride + d->mb_x;
    uint8_t* dest_y = (is_b ? d->bY : d->y) + (size_t)d->mb_y * 16 * linesize + d->mb_x * 16;
    uint8_t* dest_cb = (is_b ? d->bU : d->u) + (size_t)d->mb_y * 8 * uvlinesize + d->mb_x * 8;
    uint8_t* dest_cr = (is_b ? d->bV : d->v) + (size_t)d->mb_y * 8 * uvlinesize + d->mb_x * 8;
    const uint8_t* cqt = rv->chroma_qscale_table;
    int qp_c;

    // Diag Top
    // Left Center
    if (!(rv->mb_flags[xy] & RV_MB_SKIP)) {
        qp_c = d->qscale;
        rv_v_filter(dest_y + 8 * linesize, linesize, qp_c);
        rv_v_filter(dest_y + 8 * linesize + 8, linesize, qp_c);
    } else {
        qp_c = 0;
    }

    if (d->mb_y) {
        int qp_dt, qp_tt, qp_tc;
        if (rv->mb_flags[xy - d->mb_stride] & RV_MB_SKIP) {
            qp_tt = 0;
        } else {
            qp_tt = rv->mb_qscale[xy - d->mb_stride];
        }
        qp_tc = qp_c ? qp_c : qp_tt;
        if (qp_tc) {
            const int chroma_qp = cqt[qp_tc];
            rv_v_filter(dest_y, linesize, qp_tc);
            rv_v_filter(dest_y + 8, linesize, qp_tc);
            rv_v_filter(dest_cb, uvlinesize, chroma_qp);
            rv_v_filter(dest_cr, uvlinesize, chroma_qp);
        }
        if (qp_tt) {
            rv_h_filter(dest_y - 8 * linesize + 8, linesize, qp_tt);
        }
        if (d->mb_x) {
            if (qp_tt || (rv->mb_flags[xy - 1 - d->mb_stride] & RV_MB_SKIP)) {
                qp_dt = qp_tt;
            } else {
                qp_dt = rv->mb_qscale[xy - 1 - d->mb_stride];
            }
            if (qp_dt) {
                const int chroma_qp = cqt[qp_dt];
                rv_h_filter(dest_y - 8 * linesize, linesize, qp_dt);
                rv_h_filter(dest_cb - 8 * uvlinesize, uvlinesize, chroma_qp);
                rv_h_filter(dest_cr - 8 * uvlinesize, uvlinesize, chroma_qp);
            }
        }
    }

    if (qp_c) {
        rv_h_filter(dest_y + 8, linesize, qp_c);
        if (d->mb_y + 1 == d->mb_height) {
            rv_h_filter(dest_y + 8 * linesize + 8, linesize, qp_c);
        }
    }

    if (d->mb_x) {
        int qp_lc;
        if (qp_c || (rv->mb_flags[xy - 1] & RV_MB_SKIP)) {
            qp_lc = qp_c;
        } else {
            qp_lc = rv->mb_qscale[xy - 1];
        }
        if (qp_lc) {
            rv_h_filter(dest_y, linesize, qp_lc);
            if (d->mb_y + 1 == d->mb_height) {
                const int chroma_qp = cqt[qp_lc];
                rv_h_filter(dest_y + 8 * linesize, linesize, qp_lc);
                rv_h_filter(dest_cb, uvlinesize, chroma_qp);
                rv_h_filter(dest_cr, uvlinesize, chroma_qp);
            }
        }
    }
}

// -- setup (rv10_decode_init, rv10_init_static) ------------------------------------------------------------

// rv10_build_vlc as a flat table: canonical codes from the lengths, in order (ff_vlc_init_from_lengths).
static inline void rv_build_dc_vlc(VLCElem* table, const uint16_t len_count[15], int sym_rl_elems)
{
    uint16_t syms[1023];
    uint8_t lens[1023];
    unsigned nb_syms = 0, nb_lens = 0;
    for (int i = 0; i < sym_rl_elems; i++) {
        unsigned cur_sym = rv_sym_run_len[i][0];
        for (unsigned tmp = nb_syms + rv_sym_run_len[i][1]; nb_syms <= tmp; nb_syms++) {
            syms[nb_syms] = (uint16_t)(0xFF & cur_sym--);
        }
    }
    for (int i = 0; i < 15; i++) {
        for (unsigned tmp = nb_lens + len_count[i]; nb_lens < tmp; nb_lens++) {
            lens[nb_lens] = (uint8_t)(i + 2);
        }
    }
    const int size = 1 << RV_DC_VLC_BITS;
    for (int i = 0; i < size; i++) {
        table[i].sym = -1;
        table[i].len = 0;
    }
    uint64_t code = 0;
    for (unsigned i = 0; i < nb_lens; i++) {
        int len = lens[i];
        uint32_t base = (uint32_t)(code >> (32 - RV_DC_VLC_BITS));
        int n = 1 << (RV_DC_VLC_BITS - len);
        for (int k = 0; k < n; k++) {
            table[base + k].sym = (int16_t)syms[i];
            table[base + k].len = (int16_t)len;
        }
        code += (uint64_t)1 << (32 - len);
    }
}

static inline void rv_init_tables()
{
    if (g_rv_tables_inited) {
        return;
    }
    mp4_init_tables();
    const int n_sym_rl = (int)(sizeof(rv_sym_run_len) / sizeof(rv_sym_run_len[0]));
    rv_build_dc_vlc(s_rv_dc_lum, rv_lum_len_count, n_sym_rl);
    // All codes beginning with 0x7F have the same length and value (FFmpeg patches its table the same way).
    for (int i = 0; i < 1 << (RV_DC_VLC_BITS - 7); i++) {
        s_rv_dc_lum[(0x7F << (RV_DC_VLC_BITS - 7)) + i].sym = 255;
        s_rv_dc_lum[(0x7F << (RV_DC_VLC_BITS - 7)) + i].len = 18;
    }
    rv_build_dc_vlc(s_rv_dc_chrom, rv_chrom_len_count, n_sym_rl - 2);
    for (int i = 0; i < 1 << (RV_DC_VLC_BITS - 9); i++) {
        s_rv_dc_chrom[(0x1FE << (RV_DC_VLC_BITS - 9)) + i].sym = 255;
        s_rv_dc_chrom[(0x1FE << (RV_DC_VLC_BITS - 9)) + i].len = 18;
    }

    build_rl(&g_rv_rl_aic, s_rv_rl_aic, 102, 58, rv_intra_vlc_aic, rv_intra_run_aic, rv_intra_level_aic, 1, 0);

    int b = mp4_max_len(&rv_mbtype_b_tab[0][1], 15, 2, 1);
    build_flat_vlc(s_rv_mbtype_b, b, 15, &rv_mbtype_b_tab[0][0], 2, 1, &rv_mbtype_b_tab[0][1], 2, 1, NULL);
    g_rv_mbtype_b.table = s_rv_mbtype_b;
    g_rv_mbtype_b.bits = b;

    b = mp4_max_len(&rv_cbpc_b_tab[0][1], 4, 2, 1);
    build_flat_vlc(s_rv_cbpc_b, b, 4, &rv_cbpc_b_tab[0][0], 2, 1, &rv_cbpc_b_tab[0][1], 2, 1, NULL);
    g_rv_cbpc_b.table = s_rv_cbpc_b;
    g_rv_cbpc_b.bits = b;

    g_rv_tables_inited = true;
}

// rv10_decode_init. `width`/`height` are the container's (MDPR) picture size.
static inline int rv_open(RvDecoder* rv, int codec, const uint8_t* extradata, int extradata_size, int width, int height)
{
    if (extradata_size < 8 || width <= 0 || height <= 0 || width > 4096 || height > 4096) {
        return RV_ERR_DATA;
    }
    rv_init_tables();
    Mp4Decoder* d = &rv->m;
    mp4_init_decoder(d);
    d->is_h263 = 1;
    d->configured = 1;
    d->progressive_sequence = 1;
    d->edge_clip = 1;
    rv->codec = codec;
    rv->extradata_size = extradata_size < (int)sizeof(rv->extradata) ? extradata_size : (int)sizeof(rv->extradata);
    memcpy(rv->extradata, extradata, (size_t)rv->extradata_size);
    rv->orig_width = width;
    rv->orig_height = height;
    rv->long_vectors = extradata[3] & 1;
    rv->sub_id = ((uint32_t)extradata[4] << 24) | ((uint32_t)extradata[5] << 16) | ((uint32_t)extradata[6] << 8) | extradata[7];
    rv->chroma_qscale_table = rv_default_chroma_qscale_table;
    rv->dc_scale_table = rv_mpeg1_dc_scale_table;
    rv->low_delay = 1;
    if (codec == RV_CODEC_RV20) {
        rv->modified_quant = 1;
        rv->chroma_qscale_table = rv_h263_chroma_qscale_table;
    }
    int major = (int)RV_GET_MAJOR_VER(rv->sub_id);
    int minor = (int)RV_GET_MINOR_VER(rv->sub_id);
    int micro = (int)RV_GET_MICRO_VER(rv->sub_id);
    if (major == 1) {
        rv->rv10_version = micro ? 3 : 1;
        if (micro == 2) {
            return RV_ERR_UNSUP;    // OBMC
        }
    } else if (major == 2) {
        if (minor >= 2) {
            rv->low_delay = 0;
        }
    } else {
        return RV_ERR_UNSUP;        // unknown header
    }
    return rv_resize(rv, width, height);
}

// ff_mpeg_flush: the pictures go; the next picture starts afresh.
static inline void rv_flush(RvDecoder* rv)
{
    Mp4Decoder* d = &rv->m;
    rv->have_last = rv->have_next = 0;
    rv->cur_active = 0;
    d->mb_x = d->mb_y = 0;
}

static inline void rv_free(RvDecoder* rv)
{
    mp4_free(&rv->m);
    free(rv->mb_flags);
    free(rv->mb_qscale);
    free(rv->mot1_base);
}

static inline uint8_t* rv_out_plane(RvDecoder* rv, int plane)
{
    Mp4Decoder* d = &rv->m;
    switch (rv->out_kind) {
    case RV_OUT_CUR:  return plane == 0 ? d->y : plane == 1 ? d->u : d->v;
    case RV_OUT_LAST: return plane == 0 ? d->refY : plane == 1 ? d->refU : d->refV;
    case RV_OUT_B:    return plane == 0 ? d->bY : plane == 1 ? d->bU : d->bV;
    default:          return NULL;
    }
}

} // namespace mp4

#endif // MPEG4_RV10_DECODE_H
