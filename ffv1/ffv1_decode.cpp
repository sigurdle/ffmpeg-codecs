/*
 * FFV1 video decoder, versions 0, 1, 2, 3 and 4 (range coder and Golomb-Rice, slices, CRC, half and full float).
 *
 * Ported from FFmpeg (libavcodec/ffv1.c, ffv1.h, ffv1_parse.c, ffv1_template.c, ffv1dec.c,
 * ffv1dec_template.c, rangecoder.c, rangecoder.h and get_ur_golomb of golomb.h, release 8.1):
 *
 *   Copyright (c) 2003-2013 Michael Niedermayer <michaelni@gmx.at>	(ffv1*.c, ffv1.h)
 *   Copyright (c) 2004 Michael Niedermayer <michaelni@gmx.at>		(rangecoder.c, rangecoder.h)
 *   Copyright (c) 2003 Michael Niedermayer <michaelni@gmx.at>
 *   Copyright (c) 2004 Alex Beregszaszi				(golomb.h)
 *
 * This file is part of a port of FFmpeg and is licensed under the GNU Lesser General Public
 * License, version 2.1 or later (LGPL-2.1+). Its corresponding source is published at
 * https://github.com/sigurdle/ffmpeg-codecs.
 *
 * FFmpeg is free software; you can redistribute it and/or modify it under the terms of the
 * GNU Lesser General Public License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version. FFmpeg is distributed
 * in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
 * warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser
 * General Public License for more details.
 *
 * The libavcodec framework is replaced by a self-contained handle (Ffv1) that owns this picture and the one before it.
 * The planes hold what FFmpeg's do, sample for sample: 8 bit RGB as R, G, B, A bytes in plane 0, all else planar
 * (Y Cb Cr A, gray and alpha, or G B R A) in 1, 2 or 4 bytes a sample. ffv1_pack makes what the readers take of them.
 *
 * Beyond FFmpeg: a frame whose chain of slice sizes is broken, as a cut one's is (the sizes stand behind the slices),
 * is decoded from its front, and each slice then tells where the next begins. A slice that is damaged shows the picture before, as
 * in FFmpeg, and stays so until the next keyframe; without one it shows the rows that were read.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
	CONTEXT_SIZE = 32,
	MAX_QUANT_TABLES = 8,
	MAX_CONTEXT_INPUTS = 5,
	MAX_PLANES = 4,
	MAX_SLICES = 1024,
	MAX_OVERREAD = 2,
	MAX_SIDE = 65535,
	PADDING = 64,			// zeroed bytes behind the packet
};

static const uint8_t log2_run[41] = {
	 0,  0,  0,  0,  1,  1,  1,  1,
	 2,  2,  2,  2,  3,  3,  3,  3,
	 4,  4,  5,  5,  6,  6,  7,  7,
	 8,  9, 10, 11, 12, 13, 14, 15,
	16, 17, 18, 19, 20, 21, 22, 23,
	24,
};

enum { AC_GOLOMB_RICE = 0, AC_RANGE_CUSTOM_TAB = 2 };

// What ffv1_open, ffv1_probe and ffv1_decode return. FFV1_DAMAGED: there is a picture, not all of it as it was.
enum { FFV1_OK = 0, FFV1_INVALID = -1, FFV1_UNSUPPORTED = -2, FFV1_NO_MEMORY = -3, FFV1_DAMAGED = -4 };

// What ffv1_pack writes; ffv1_decode_core.js has the same numbers. The first four are the readers' chromaFormat.
enum { OUT_YCBCR420, OUT_YCBCR422, OUT_YCBCR444, OUT_YCBCR410, OUT_GRAY8, OUT_GRAY16, OUT_RGBA8, OUT_RGBA16, OUT_RGBA16F, OUT_RGBA32F };

struct RangeCoder {
	int low;
	int range;
	int overread;
	const uint8_t *start, *pos, *end;
	uint8_t zero_state[256];
	uint8_t one_state[256];
};

struct BitReader {
	const uint8_t *data;
	int64_t pos, size;		// in bits
};

struct VlcState {
	uint32_t error_sum;
	int16_t drift;
	int8_t bias;
	uint8_t count;
};

struct PlaneContext {
	int quant_table_index;
	int context_count;
	uint8_t (*state)[CONTEXT_SIZE];
	VlcState *vlc_state;
};

struct Slice {
	int x, y, width, height;
	int run_index;
	int coding_mode, rct_by_coef, rct_ry_coef;
	int remap;
	int reset_contexts;
	int damaged;			// in this frame
	int lost;			// until the next keyframe
	int remap_count[4];
	PlaneContext plane[MAX_PLANES];
	RangeCoder c;
};

struct Picture {
	uint8_t *plane[4];
	int stride[4];			// in bytes
	int rows[4];
};

struct Ffv1 {
	int width, height;
	int version, micro_version, combined_version;
	int ac, colorspace, bits;
	int chroma_planes, chroma_h_shift, chroma_v_shift, transparency, plane_count;
	int num_h_slices, num_v_slices, slice_count, max_slice_count;
	int ec, flt;
	uint32_t crcref;
	int key_frame, key_frame_ok;
	int quant_table_count;
	int context_count[MAX_QUANT_TABLES];
	int16_t quant_tables[MAX_QUANT_TABLES][MAX_CONTEXT_INPUTS][256];
	uint8_t (*initial_states[MAX_QUANT_TABLES])[CONTEXT_SIZE];
	uint8_t state_transition[256];
	int format_known;
	int sample_bytes;		// 1, 2 or 4
	int is_rgba8;			// plane 0 is R, G, B, A bytes

	Slice *slices;
	int32_t *samples;		// the two rows of each plane that the prediction needs, for the 16 bit code too
	uint32_t *fltmap[4];
	size_t fltmap_size[4];

	Picture picture, last;
	int has_picture, has_last;

	uint8_t *input;
	size_t input_capacity;
	uint8_t *out;
	size_t out_capacity;
	uint32_t crc_table[256];
};

static int parse_extra_header(Ffv1 *f, const uint8_t *data, int size);
static int decode_header(Ffv1 *f, RangeCoder *c, const uint8_t *buf, int size, int *intact);
static int decode_slice(Ffv1 *f, Slice *sc, int index, const uint8_t **slice_end);
static void init_range_decoder(RangeCoder *c, const uint8_t *buf, int size);
static uint32_t crc32_be(const Ffv1 *f, const uint8_t *data, int size);
static int init_slices(Ffv1 *f);
static int alloc_picture(Ffv1 *f, Picture *p);
static void fill_neutral(Ffv1 *f, Picture *p);
static void copy_rect(const Ffv1 *f, const Slice *sc);
static void nominal_rect(const Ffv1 *f, Slice *sc, int index);
static int output_format(const Ffv1 *f);
template <int FORMAT> static void pack_ycbcr8(const Ffv1 *f, uint8_t *out);
static void pack_gray(const Ffv1 *f, int format, uint8_t *out);
static void pack_rgba(const Ffv1 *f, int format, uint8_t *out);
static int pack_from_ycbcr(const Ffv1 *f, uint16_t *out, float kr, float kb, int full_range);

static inline uint32_t rb24(const uint8_t *p) { return (uint32_t)p[0] << 16 | p[1] << 8 | p[2]; }
static inline int min_int(int a, int b) { return a < b ? a : b; }
static inline int max_int(int a, int b) { return a > b ? a : b; }
static inline int log2_floor(uint32_t v) { return 31 - __builtin_clz(v | 1); }
static inline int log2_ceil(uint32_t v) { return v <= 1 ? 0 : 32 - __builtin_clz(v - 1); }
static inline int ceil_shift(int v, int shift) { return (v + (1 << shift) - 1) >> shift; }

extern "C" {

void ffv1_close(Ffv1 *f)
{
	if (!f) return;
	if (f->slices) {
		for (int i = 0; i < f->max_slice_count; i++) {
			for (int p = 0; p < MAX_PLANES; p++) {
				free(f->slices[i].plane[p].state);
				free(f->slices[i].plane[p].vlc_state);
			}
		}
	}
	free(f->slices);
	free(f->samples);
	for (int i = 0; i < MAX_QUANT_TABLES; i++) free(f->initial_states[i]);
	for (int i = 0; i < 4; i++) {
		free(f->fltmap[i]);
		free(f->picture.plane[i]);
		free(f->last.plane[i]);
	}
	free(f->input);
	free(f->out);
	free(f);
}

Ffv1 *ffv1_open(int width, int height)
{
	if (width <= 0 || height <= 0 || width > MAX_SIDE || height > MAX_SIDE) return nullptr;
	Ffv1 *f = (Ffv1 *)calloc(1, sizeof(Ffv1));
	if (!f) return nullptr;
	f->width = width;
	f->height = height;
	f->num_h_slices = f->num_v_slices = 1;
	for (int i = 0; i < 256; i++) {
		uint32_t v = (uint32_t)i << 24;
		for (int k = 0; k < 8; k++) v = v & 0x80000000u ? v << 1 ^ 0x04C11DB7u : v << 1;
		f->crc_table[i] = v;
	}
	return f;
}

// Where the caller puts `size` bytes of a packet or of the extradata, or null.
uint8_t *ffv1_input(Ffv1 *f, int size)
{
	if (size < 0) return nullptr;
	const size_t need = (size_t)size + PADDING;
	if (need > f->input_capacity) {
		free(f->input);
		f->input = (uint8_t *)malloc(need);
		f->input_capacity = f->input ? need : 0;
		if (!f->input) return nullptr;
	}
	memset(f->input + size, 0, PADDING);
	return f->input;
}

// The global header, which versions 2 and up have outside of the frames; before the first frame, once.
int ffv1_extradata(Ffv1 *f, int size)
{
	return parse_extra_header(f, f->input, size);
}

// The format of the pictures, out of a keyframe's header.
int ffv1_probe(Ffv1 *f, int size)
{
	RangeCoder c;
	int intact;
	return f->input && size > 0 ? decode_header(f, &c, f->input, size, &intact) : FFV1_INVALID;
}

int ffv1_decode(Ffv1 *f, int size)
{
	if (!f->input || size <= 0) return FFV1_INVALID;
	const uint8_t *const buf = f->input;
	const uint8_t *buf_end = buf + size;
	RangeCoder c;
	int intact;
	int ret = decode_header(f, &c, buf, size, &intact);
	if (ret >= 0 && (!f->picture.plane[0] || !f->last.plane[0])) {
		ret = alloc_picture(f, &f->picture);
		if (ret >= 0) ret = alloc_picture(f, &f->last);
	}
	if (ret < 0) {
		// The coder's state has missed a frame, so the frames up to the next keyframe cannot be right.
		if (f->slices) {
			for (int i = 0; i < f->max_slice_count; i++) f->slices[i].lost = 1;
		}
		return ret;
	}

	const Picture previous = f->last;
	f->last = f->picture;
	f->picture = previous;
	f->has_last = f->has_picture;
	f->has_picture = 1;
	if (!f->has_last) fill_neutral(f, &f->picture);

	const int trailer = 3 + 5 * !!f->ec;
	int damaged = !intact;
	if (intact) {
		for (int i = f->slice_count - 1; i >= 0; i--) {
			Slice *sc = &f->slices[i];
			int len = (int)(buf_end - buf);
			if (i || f->version > 2) len = rb24(buf_end - trailer) + trailer;
			const uint8_t *pos = i ? buf_end - len : buf;
			buf_end -= len;
			sc->damaged = sc->lost || (f->ec && crc32_be(f, pos, len));
			if (i) {
				init_range_decoder(&sc->c, pos, len);
			} else {
				sc->c = c;
				sc->c.end = c.end < pos + len ? c.end : pos + len;
			}
		}
		for (int i = 0; i < f->slice_count; i++) {
			if (decode_slice(f, &f->slices[i], i, nullptr) < 0) f->slices[i].damaged = 1;
		}
	} else {
		const uint8_t *pos = buf;
		for (int i = 0; i < f->slice_count; i++) {
			Slice *sc = &f->slices[i];
			sc->damaged = 1;
			if (!pos || buf_end - pos <= trailer) {
				nominal_rect(f, sc, i);
				pos = nullptr;
				continue;
			}
			sc->damaged = sc->lost;
			if (i) init_range_decoder(&sc->c, pos, (int)(buf_end - pos));
			else sc->c = c;
			const uint8_t *end = nullptr;
			const int slice_ret = decode_slice(f, sc, i, &end);
			if (slice_ret < 0 || !end || end > buf_end || end - pos < trailer || (int)rb24(end - trailer) + trailer != end - pos ||
				(f->ec && crc32_be(f, pos, (int)(end - pos)))) {
				sc->damaged = 1;
				end = nullptr;
			}
			pos = end;
		}
	}

	for (int i = 0; i < f->slice_count; i++) {
		Slice *sc = &f->slices[i];
		if (!sc->damaged) continue;
		damaged = 1;
		sc->lost = 1;
		if (f->has_last) copy_rect(f, sc);
	}
	return damaged ? FFV1_DAMAGED : FFV1_OK;
}

// Before a frame that does not follow the last one: the picture before is not its neighbor.
void ffv1_reset(Ffv1 *f)
{
	f->key_frame_ok = 0;
	f->has_picture = 0;
}

// int32[12]: format_known, output format, version, bits, colorspace, chroma planes, h shift, v shift, alpha, float,
// bytes per sample, has a picture.
void ffv1_info(const Ffv1 *f, int32_t *out)
{
	out[0] = f->format_known;
	out[1] = f->format_known ? output_format(f) : 0;
	out[2] = f->version;
	out[3] = f->bits;
	out[4] = f->colorspace;
	out[5] = f->chroma_planes;
	out[6] = f->chroma_h_shift;
	out[7] = f->chroma_v_shift;
	out[8] = f->transparency;
	out[9] = f->flt;
	out[10] = f->sample_bytes;
	out[11] = f->has_picture;
}

const uint8_t *ffv1_plane(const Ffv1 *f, int i) { return i >= 0 && i < 4 ? f->picture.plane[i] : nullptr; }
int ffv1_stride(const Ffv1 *f, int i) { return i >= 0 && i < 4 ? f->picture.stride[i] : 0; }

// The picture in its output format, tight, or null. YCbCr that the readers' 8 bit planes cannot hold becomes RGBA16 through
// the matrix with luma coefficients kr, kb.
uint8_t *ffv1_pack(Ffv1 *f, float kr, float kb, int full_range)
{
	if (!f->has_picture) return nullptr;
	const int format = output_format(f);
	const size_t pixels = (size_t)f->width * f->height;
	size_t need;
	if (format == OUT_YCBCR420) need = pixels + (size_t)ceil_shift(f->width, 1) * ceil_shift(f->height, 1) * 2;
	else if (format == OUT_YCBCR422) need = pixels + (size_t)ceil_shift(f->width, 1) * f->height * 2;
	else if (format == OUT_YCBCR410) need = pixels + (size_t)ceil_shift(f->width, 2) * ceil_shift(f->height, 2) * 2;
	else if (format == OUT_GRAY8) need = pixels;
	else if (format == OUT_GRAY16) need = pixels * 2;
	else if (format == OUT_YCBCR444 || format == OUT_RGBA8) need = pixels * 4;
	else if (format == OUT_RGBA32F) need = pixels > SIZE_MAX / 16 ? SIZE_MAX : pixels * 16;
	else need = pixels > SIZE_MAX / 8 ? SIZE_MAX : pixels * 8;
	if (need > f->out_capacity) {
		free(f->out);
		f->out = (uint8_t *)malloc(need);
		f->out_capacity = f->out ? need : 0;
		if (!f->out) return nullptr;
	}
	switch (format) {
	case OUT_YCBCR420: pack_ycbcr8<OUT_YCBCR420>(f, f->out); break;
	case OUT_YCBCR422: pack_ycbcr8<OUT_YCBCR422>(f, f->out); break;
	case OUT_YCBCR444: pack_ycbcr8<OUT_YCBCR444>(f, f->out); break;
	case OUT_YCBCR410: pack_ycbcr8<OUT_YCBCR410>(f, f->out); break;
	case OUT_GRAY8:
	case OUT_GRAY16: pack_gray(f, format, f->out); break;
	default:
		if (f->colorspace == 0 && f->chroma_planes) {
			if (pack_from_ycbcr(f, (uint16_t *)f->out, kr, kb, full_range) < 0) return nullptr;
		} else {
			pack_rgba(f, format, f->out);
		}
	}
	return f->out;
}

}	// extern "C"

// ---------------------------------------------------------------- range coder (rangecoder.c, rangecoder.h)

static void build_rac_states(RangeCoder *c)
{
	const int factor = (int)(0.05 * (1LL << 32)), max_p = 256 - 8;
	const int64_t one = 1LL << 32;
	int64_t p = one / 2;
	int last_p8 = 0;

	memset(c->zero_state, 0, sizeof(c->zero_state));
	memset(c->one_state, 0, sizeof(c->one_state));

	for (int i = 0; i < 128; i++) {
		int p8 = (int)((256 * p + one / 2) >> 32);
		if (p8 <= last_p8) p8 = last_p8 + 1;
		if (last_p8 && last_p8 < 256 && p8 <= max_p) c->one_state[last_p8] = p8;
		p += ((one - p) * factor + one / 2) >> 32;
		last_p8 = p8;
	}
	for (int i = 256 - max_p; i <= max_p; i++) {
		if (c->one_state[i]) continue;
		p = (i * one + 128) >> 8;
		p += ((one - p) * factor + one / 2) >> 32;
		int p8 = (int)((256 * p + one / 2) >> 32);
		if (p8 <= i) p8 = i + 1;
		if (p8 > max_p) p8 = max_p;
		c->one_state[i] = p8;
	}
	for (int i = 1; i < 255; i++) c->zero_state[i] = 256 - c->one_state[256 - i];
}

// Reads two bytes whatever size says: the input has its padding.
static void init_range_decoder(RangeCoder *c, const uint8_t *buf, int size)
{
	build_rac_states(c);
	c->start = buf;
	c->end = buf + size;
	c->range = 0xFF00;
	c->low = buf[0] << 8 | buf[1];
	c->pos = buf + 2;
	c->overread = 0;
	if (c->low >= 0xFF00) {
		c->low = 0xFF00;
		c->end = c->pos;
	}
}

static inline void refill(RangeCoder *c)
{
	c->range <<= 8;
	c->low <<= 8;
	if (c->pos < c->end) c->low += *c->pos++;
	else c->overread++;
}

static inline int get_rac(RangeCoder *c, uint8_t *state)
{
	const int range1 = (c->range * (*state)) >> 8;
	c->range -= range1;
	if (c->low < c->range) {
		*state = c->zero_state[*state];
		if (c->range < 0x100) refill(c);
		return 0;
	}
	c->low -= c->range;
	*state = c->one_state[*state];
	c->range = range1;
	if (c->range < 0x100) refill(c);
	return 1;
}

static inline int get_symbol(RangeCoder *c, uint8_t *state, int is_signed)
{
	if (get_rac(c, state)) return 0;
	int e = 0;
	while (get_rac(c, state + 1 + min_int(e, 9))) {	// 1..10
		if (++e > 31) return FFV1_INVALID;
	}
	unsigned a = 1;
	for (int i = e - 1; i >= 0; i--) a += a + get_rac(c, state + 22 + min_int(i, 9));	// 22..31
	const int sign = -(is_signed && get_rac(c, state + 11 + min_int(e, 10)));	// 11..21
	return (int)((a ^ sign) - sign);
}

// ---------------------------------------------------------------- bit reader (get_bits.h, golomb.h)

// 32 bits from the current position; zeros behind the end.
static inline uint32_t show32(const BitReader *gb)
{
	const int64_t byte = gb->pos >> 3, size = gb->size >> 3;
	uint64_t v = 0;
	if (byte + 5 <= size) {
		const uint8_t *p = gb->data + byte;
		v = (uint64_t)p[0] << 32 | (uint64_t)p[1] << 24 | p[2] << 16 | p[3] << 8 | p[4];
	} else {
		for (int i = 0; i < 5; i++) v = v << 8 | (byte + i < size ? gb->data[byte + i] : 0);
	}
	return (uint32_t)(v >> (8 - (gb->pos & 7)));
}

static inline uint32_t get_bits(BitReader *gb, int n)
{
	if (!n) return 0;
	const uint32_t v = show32(gb) >> (32 - n);
	gb->pos += n;
	return v;
}

static inline int get_sr_golomb(BitReader *gb, int k, int limit, int esc_len)
{
	uint32_t buf = show32(gb);
	const int log = log2_floor(buf);
	if (log > 31 - limit) {
		buf >>= log - k;
		buf += (30U - log) << k;
		gb->pos += 32 + k - log;
	} else {
		gb->pos += limit;
		buf = get_bits(gb, esc_len) + limit - 1;
	}
	return (int)(buf >> 1 ^ -(buf & 1));
}

static inline int get_vlc_symbol(BitReader *gb, VlcState *state, int bits)
{
	int k = 0;
	for (uint32_t i = state->count; i < state->error_sum && k < bits; i += i) k++;

	int v = get_sr_golomb(gb, k, 12, bits);
	v ^= (2 * state->drift + state->count) >> 31;
	const int ret = (int)((uint32_t)(v + state->bias) << (32 - bits)) >> (32 - bits);

	int drift = state->drift, count = state->count;
	state->error_sum += v < 0 ? -v : v;
	drift += v;
	if (count == 128) {
		count >>= 1;
		drift >>= 1;
		state->error_sum >>= 1;
	}
	count++;
	if (drift <= -count) {
		state->bias = max_int(state->bias - 1, -128);
		drift = max_int(drift + count, -count + 1);
	} else if (drift > 0) {
		state->bias = min_int(state->bias + 1, 127);
		drift = min_int(drift - count, 0);
	}
	state->drift = drift;
	state->count = count;
	return ret;
}

// ---------------------------------------------------------------- headers (ffv1_parse.c, ffv1dec.c)

static uint32_t crc32_be(const Ffv1 *f, const uint8_t *data, int size)
{
	uint32_t crc = f->crcref;
	for (int i = 0; i < size; i++) crc = crc << 8 ^ f->crc_table[crc >> 24 ^ data[i]];
	return crc ^ f->crcref;
}

static int read_quant_table(RangeCoder *c, int16_t *quant_table, int scale)
{
	uint8_t state[CONTEXT_SIZE];
	memset(state, 128, sizeof(state));
	int v = 0;
	for (int i = 0; i < 128; v++) {
		unsigned len = get_symbol(c, state, 0) + 1U;
		if (len > 128U - i || !len) return FFV1_INVALID;
		while (len--) quant_table[i++] = scale * v;
	}
	for (int i = 1; i < 128; i++) quant_table[256 - i] = -quant_table[i];
	quant_table[128] = -quant_table[127];
	return 2 * v - 1;
}

static int read_quant_tables(RangeCoder *c, int16_t quant_table[MAX_CONTEXT_INPUTS][256])
{
	int context_count = 1;
	for (int i = 0; i < MAX_CONTEXT_INPUTS; i++) {
		const int ret = read_quant_table(c, quant_table[i], context_count);
		if (ret < 0) return ret;
		context_count *= ret;
		if (context_count > 32768) return FFV1_INVALID;
	}
	return (context_count + 1) / 2;
}

// ff_ffv1_parse_header's choice of a pixel format: which combinations there are, and how the planes hold them.
static int settle_format(Ffv1 *f)
{
	const int bits = f->bits;
	const int is_common = bits <= 8 || bits == 9 || bits == 10 || bits == 12 || bits == 14 || bits == 16;
	f->format_known = 0;
	if (bits < 0) return FFV1_INVALID;
	if (f->colorspace == 0) {
		if (bits > 16) return FFV1_UNSUPPORTED;
		if (f->chroma_planes) {
			if (!is_common || f->flt) return FFV1_UNSUPPORTED;
		} else if (f->transparency) {
			if (f->flt ? bits != 16 : bits > 8) return FFV1_UNSUPPORTED;
		} else if (f->flt && bits != 16) {
			return FFV1_UNSUPPORTED;
		}
	} else if (f->colorspace == 1) {
		if (f->chroma_h_shift || f->chroma_v_shift) return FFV1_INVALID;
		if (f->flt ? bits != 16 && bits != 32 : !is_common || (bits == 9 && f->transparency)) return FFV1_UNSUPPORTED;
	} else {
		return FFV1_UNSUPPORTED;
	}
	f->sample_bytes = bits <= 8 ? 1 : bits <= 16 ? 2 : 4;
	f->is_rgba8 = f->colorspace == 1 && bits <= 8;
	f->format_known = 1;
	return FFV1_OK;
}

static int parse_extra_header(Ffv1 *f, const uint8_t *data, int size)
{
	RangeCoder c;
	uint8_t state[CONTEXT_SIZE], state2[CONTEXT_SIZE][CONTEXT_SIZE];
	memset(state, 128, sizeof(state));
	memset(state2, 128, sizeof(state2));
	if (f->slices || f->version) return FFV1_INVALID;
	if (!data || size < 4) return FFV1_INVALID;

	init_range_decoder(&c, data, size);
	const int version = get_symbol(&c, state, 0);
	if (version < 2) return FFV1_INVALID;
	if (version > 4) return FFV1_UNSUPPORTED;
	f->version = version;
	f->combined_version = version << 16;
	if (version > 2) {
		if (c.end > data + size - 4) c.end = data + size - 4;
		f->micro_version = get_symbol(&c, state, 0);
		if (f->micro_version < 0 || f->micro_version > 65535) return FFV1_INVALID;
		f->combined_version += f->micro_version;
	}
	f->ac = get_symbol(&c, state, 0);
	for (int i = 1; i < 256; i++) {
		f->state_transition[i] = (f->ac == AC_RANGE_CUSTOM_TAB ? get_symbol(&c, state, 1) : 0) + c.one_state[i];
	}

	f->colorspace = get_symbol(&c, state, 0);
	f->bits = get_symbol(&c, state, 0);
	f->chroma_planes = get_rac(&c, state);
	f->chroma_h_shift = get_symbol(&c, state, 0);
	f->chroma_v_shift = get_symbol(&c, state, 0);
	f->transparency = get_rac(&c, state);
	f->plane_count = 1 + (f->chroma_planes || version < 4) + f->transparency;
	f->num_h_slices = (int)(1U + get_symbol(&c, state, 0));
	f->num_v_slices = (int)(1U + get_symbol(&c, state, 0));

	if ((unsigned)f->chroma_h_shift > 4 || (unsigned)f->chroma_v_shift > 4) return FFV1_INVALID;
	if (f->num_h_slices <= 0 || f->num_h_slices > f->width || f->num_v_slices <= 0 || f->num_v_slices > f->height) return FFV1_INVALID;
	if (f->num_h_slices > MAX_SLICES / f->num_v_slices) return FFV1_UNSUPPORTED;

	const int quant_table_count = get_symbol(&c, state, 0);
	if (quant_table_count <= 0 || quant_table_count > MAX_QUANT_TABLES) return FFV1_INVALID;
	for (int i = 0; i < quant_table_count; i++) {
		f->context_count[i] = read_quant_tables(&c, f->quant_tables[i]);
		if (f->context_count[i] < 0) return FFV1_INVALID;
	}
	for (int i = 0; i < quant_table_count; i++) {
		f->initial_states[i] = (uint8_t (*)[CONTEXT_SIZE])malloc((size_t)f->context_count[i] * CONTEXT_SIZE);
		if (!f->initial_states[i]) return FFV1_NO_MEMORY;
		memset(f->initial_states[i], 128, (size_t)f->context_count[i] * CONTEXT_SIZE);
	}
	f->quant_table_count = quant_table_count;
	for (int i = 0; i < quant_table_count; i++) {
		if (!get_rac(&c, state)) continue;
		for (int j = 0; j < f->context_count[i]; j++) {
			for (int k = 0; k < CONTEXT_SIZE; k++) {
				const int pred = j ? f->initial_states[i][j - 1][k] : 128;
				f->initial_states[i][j][k] = pred + get_symbol(&c, state2[k], 1);
			}
		}
	}

	if (version > 2) {
		f->ec = get_symbol(&c, state, 0);
		if (f->ec >= 2) f->crcref = 0x79408c7a;	// FFmpeg's 0x7a8c4079: its CRC has the bytes the other way around
		if (f->combined_version >= 0x30003) get_symbol(&c, state, 0);	// intra
		if (f->combined_version >= 0x40004) f->flt = get_symbol(&c, state, 0);
		if (crc32_be(f, data, size)) return FFV1_INVALID;
	}
	return settle_format(f);
}

// Versions 0 and 1 say it all in each keyframe.
static int parse_frame_header(Ffv1 *f, RangeCoder *c, uint8_t *state)
{
	const int version = get_symbol(c, state, 0);
	if (version < 0 || version >= 2) return FFV1_INVALID;
	f->version = version;
	f->ac = get_symbol(c, state, 0);
	for (int i = 1; i < 256; i++) {
		const int st = (f->ac == AC_RANGE_CUSTOM_TAB ? get_symbol(c, state, 1) : 0) + c->one_state[i];
		if (f->ac == AC_RANGE_CUSTOM_TAB && (st < 1 || st > 255)) return FFV1_INVALID;
		f->state_transition[i] = st;
	}

	const int colorspace = get_symbol(c, state, 0);
	const int bits = version > 0 ? get_symbol(c, state, 0) : f->bits;
	const int chroma_planes = get_rac(c, state);
	const int chroma_h_shift = get_symbol(c, state, 0);
	const int chroma_v_shift = get_symbol(c, state, 0);
	const int transparency = get_rac(c, state);
	if (f->plane_count && (colorspace != f->colorspace || bits != f->bits || chroma_planes != f->chroma_planes ||
		chroma_h_shift != f->chroma_h_shift || chroma_v_shift != f->chroma_v_shift || transparency != f->transparency)) {
		return FFV1_INVALID;
	}
	if ((unsigned)chroma_h_shift > 4 || (unsigned)chroma_v_shift > 4) return FFV1_INVALID;
	f->colorspace = colorspace;
	f->bits = bits;
	f->chroma_planes = chroma_planes;
	f->chroma_h_shift = chroma_h_shift;
	f->chroma_v_shift = chroma_v_shift;
	f->transparency = transparency;
	const int ret = settle_format(f);
	if (ret < 0) return ret;
	f->plane_count = 2 + transparency;
	return FFV1_OK;
}

static int read_header(Ffv1 *f, RangeCoder *c, int *intact)
{
	uint8_t state[CONTEXT_SIZE];
	memset(state, 128, sizeof(state));
	int context_count = -1;

	if (f->version < 2) {
		const int ret = parse_frame_header(f, c, state);
		if (ret < 0) return ret;
		context_count = read_quant_tables(c, f->quant_tables[0]);
		if (context_count < 0) return FFV1_INVALID;
	} else if (!f->format_known) {
		return FFV1_UNSUPPORTED;
	}
	if (!f->slices) {
		const int ret = init_slices(f);
		if (ret < 0) return ret;
	}

	if (f->version < 2) f->slice_count = f->max_slice_count;
	else if (f->version == 2) f->slice_count = get_symbol(c, state, 0);
	else f->slice_count = *intact ? *intact : f->max_slice_count;
	if (f->slice_count <= 0 || f->slice_count > f->max_slice_count) return FFV1_INVALID;

	for (int j = 0; j < f->max_slice_count; j++) {
		Slice *sc = &f->slices[j];
		sc->lost = 0;
		if (j < f->slice_count && f->version == 2) {
			const int sx = get_symbol(c, state, 0);
			const int sy = get_symbol(c, state, 0);
			const int sw = (int)(get_symbol(c, state, 0) + 1U);
			const int sh = (int)(get_symbol(c, state, 0) + 1U);
			if (sx < 0 || sy < 0 || sw <= 0 || sh <= 0) return FFV1_INVALID;
			if (sx > f->num_h_slices - sw || sy > f->num_v_slices - sh) return FFV1_INVALID;
			sc->x = sx * f->width / f->num_h_slices;
			sc->y = sy * f->height / f->num_v_slices;
			sc->width = (sx + sw) * f->width / f->num_h_slices - sc->x;
			sc->height = (sy + sh) * f->height / f->num_v_slices - sc->y;
		}
		for (int i = 0; i < MAX_PLANES; i++) {
			PlaneContext *p = &sc->plane[i];
			free(p->state);
			free(p->vlc_state);
			memset(p, 0, sizeof(*p));
			if (j >= f->slice_count || i >= f->plane_count) continue;
			if (f->version == 2) {
				const int idx = get_symbol(c, state, 0);
				if (idx < 0 || idx >= f->quant_table_count) return FFV1_INVALID;
				p->quant_table_index = idx;
				context_count = f->context_count[idx];
			}
			if (f->version <= 2) p->context_count = context_count;
		}
	}
	return FFV1_OK;
}

// How many slices the sizes behind them lead through, from the end of the frame to its very start; 0 where they do not.
static int count_slices(const Ffv1 *f, const uint8_t *buf, int size)
{
	const int trailer = 3 + 5 * !!f->ec;
	int count = 0;
	while (size > trailer && count < f->max_slice_count) {
		const int64_t len = (int64_t)rb24(buf + size - trailer) + trailer;
		if (len > size) return 0;
		size -= (int)len;
		count++;
	}
	return size ? 0 : count;
}

// *intact: whether the slices can be found from the end of the frame.
static int decode_header(Ffv1 *f, RangeCoder *c, const uint8_t *buf, int size, int *intact)
{
	uint8_t keystate = 128;
	init_range_decoder(c, buf, size);
	*intact = 1;
	if (f->version > 2) {
		if (!f->slices && f->format_known) {
			const int ret = init_slices(f);
			if (ret < 0) return ret;
		}
		*intact = count_slices(f, buf, size);
	}

	f->key_frame = get_rac(c, &keystate);
	if (f->key_frame) {
		f->key_frame_ok = 0;
		const int ret = read_header(f, c, intact);
		if (ret < 0) return ret;
		f->key_frame_ok = 1;
	} else {
		if (!f->key_frame_ok) return FFV1_INVALID;
		if (f->version > 2 && *intact != f->slice_count) *intact = 0;
	}
	if (f->version == 2) {
		// Each slice but the first has its size behind it.
		int left = size;
		for (int i = f->slice_count - 1; i > 0; i--) {
			const int64_t len = left < 3 ? left + 1 : (int64_t)rb24(buf + left - 3) + 3;
			if (len > left) return FFV1_INVALID;
			left -= (int)len;
		}
	}

	if (f->ac != AC_GOLOMB_RICE) {
		if ((int64_t)size < (int64_t)f->width * f->height / (128 * 8)) return FFV1_INVALID;
	} else {
		int w = f->width, i;
		for (i = 0; w > 1 << log2_run[i]; i++) w -= log2_run[i];
		if (size < (f->height + i + 6) / 8) return FFV1_INVALID;
	}
	return FFV1_OK;
}

// ---------------------------------------------------------------- slices (ffv1.c, ffv1dec.c)

static int slice_coord(const Ffv1 *f, int width, int sx, int num_h_slices, int chroma_shift)
{
	const int mpw = 1 << chroma_shift;
	const int awidth = (width + mpw - 1) & -mpw;
	if (f->combined_version <= 0x40002) return width * sx / num_h_slices;
	sx = (int)((2LL * awidth * sx + num_h_slices * mpw) / (2 * num_h_slices * mpw) * mpw);
	return sx == awidth ? width : sx;
}

static void slice_rect(const Ffv1 *f, Slice *sc, int sx, int sy, int sw, int sh)
{
	sc->x = min_int(slice_coord(f, f->width, sx, f->num_h_slices, f->chroma_h_shift), f->width);
	sc->y = min_int(slice_coord(f, f->height, sy, f->num_v_slices, f->chroma_v_shift), f->height);
	sc->width = min_int(slice_coord(f, f->width, sx + sw, f->num_h_slices, f->chroma_h_shift), f->width) - sc->x;
	sc->height = min_int(slice_coord(f, f->height, sy + sh, f->num_v_slices, f->chroma_v_shift), f->height) - sc->y;
}

// Where encoders put slice `index`, for one whose own header cannot be read.
static void nominal_rect(const Ffv1 *f, Slice *sc, int index)
{
	slice_rect(f, sc, index % f->num_h_slices, index / f->num_h_slices, 1, 1);
}

static int init_slices(Ffv1 *f)
{
	const int count = f->num_h_slices * f->num_v_slices;
	f->samples = (int32_t *)malloc((size_t)(f->width + 6) * 2 * MAX_PLANES * sizeof(int32_t));
	if (!f->samples) return FFV1_NO_MEMORY;
	f->slices = (Slice *)calloc(count, sizeof(Slice));
	if (!f->slices) {
		free(f->samples);
		f->samples = nullptr;
		return FFV1_NO_MEMORY;
	}
	f->max_slice_count = count;
	for (int i = 0; i < count; i++) nominal_rect(f, &f->slices[i], i);
	return FFV1_OK;
}

static int init_slice_state(const Ffv1 *f, Slice *sc)
{
	for (int j = 0; j < f->plane_count; j++) {
		PlaneContext *p = &sc->plane[j];
		if (f->ac != AC_GOLOMB_RICE) {
			if (!p->state) p->state = (uint8_t (*)[CONTEXT_SIZE])calloc(p->context_count, CONTEXT_SIZE);
			if (!p->state) return FFV1_NO_MEMORY;
		} else if (!p->vlc_state) {
			p->vlc_state = (VlcState *)calloc(p->context_count, sizeof(VlcState));
			if (!p->vlc_state) return FFV1_NO_MEMORY;
			for (int i = 0; i < p->context_count; i++) {
				p->vlc_state[i].error_sum = 4;
				p->vlc_state[i].count = 1;
			}
		}
	}
	return FFV1_OK;
}

static void clear_slice_state(const Ffv1 *f, Slice *sc)
{
	for (int i = 0; i < f->plane_count; i++) {
		PlaneContext *p = &sc->plane[i];
		if (f->ac != AC_GOLOMB_RICE) {
			if (f->initial_states[p->quant_table_index]) {
				memcpy(p->state, f->initial_states[p->quant_table_index], (size_t)CONTEXT_SIZE * p->context_count);
			} else {
				memset(p->state, 128, (size_t)CONTEXT_SIZE * p->context_count);
			}
		} else {
			for (int j = 0; j < p->context_count; j++) p->vlc_state[j] = {4, 0, 0, 1};
		}
	}
}

static int decode_slice_header(const Ffv1 *f, Slice *sc)
{
	RangeCoder *c = &sc->c;
	uint8_t state[CONTEXT_SIZE];
	memset(state, 128, sizeof(state));
	const int sx = get_symbol(c, state, 0);
	const int sy = get_symbol(c, state, 0);
	const int sw = (int)(get_symbol(c, state, 0) + 1U);
	const int sh = (int)(get_symbol(c, state, 0) + 1U);
	if (sx < 0 || sy < 0 || sw <= 0 || sh <= 0) return FFV1_INVALID;
	if (sx > f->num_h_slices - sw || sy > f->num_v_slices - sh) return FFV1_INVALID;
	slice_rect(f, sc, sx, sy, sw, sh);
	if (sc->width <= 0 || sc->height <= 0) return FFV1_INVALID;

	for (int i = 0; i < f->plane_count; i++) {
		PlaneContext *p = &sc->plane[i];
		const int idx = get_symbol(c, state, 0);
		if (idx < 0 || idx >= f->quant_table_count) return FFV1_INVALID;
		p->quant_table_index = idx;
		if (p->context_count < f->context_count[idx]) {
			free(p->state);
			free(p->vlc_state);
			p->state = nullptr;
			p->vlc_state = nullptr;
		}
		p->context_count = f->context_count[idx];
	}
	get_symbol(c, state, 0);	// field order
	get_symbol(c, state, 0);	// sample aspect ratio
	get_symbol(c, state, 0);

	if (f->version > 3) {
		sc->reset_contexts = get_rac(c, state);
		sc->coding_mode = get_symbol(c, state, 0);
		if (sc->coding_mode != 1 && f->colorspace == 1) {
			sc->rct_by_coef = get_symbol(c, state, 0);
			sc->rct_ry_coef = get_symbol(c, state, 0);
			if ((uint64_t)sc->rct_by_coef + (uint64_t)sc->rct_ry_coef > 4) return FFV1_INVALID;
		}
		if (f->combined_version >= 0x40004) {
			sc->remap = get_symbol(c, state, 0);
			if ((unsigned)sc->remap > 2 || (sc->remap && !f->flt)) return FFV1_INVALID;
		}
	}
	return f->bits == 32 && !sc->remap ? FFV1_INVALID : FFV1_OK;
}

// The table of the float values a slice has, each sample being an index into it.
static int decode_remap(Ffv1 *f, Slice *sc)
{
	const unsigned end = (unsigned)((1LL << f->bits) - 1);
	const unsigned flip = sc->remap == 2 ? end >> 1 : 0;
	const unsigned sign = end <= 0xFFFF ? 0x8000u : 0x80000000u;

	for (int p = 0; p < 1 + 2 * f->chroma_planes + f->transparency; p++) {
		uint8_t state[2][3][CONTEXT_SIZE];
		int mul[4096 + 1];
		const int64_t pixels = (int64_t)sc->width * sc->height;
		const int pixel_num = (int)(pixels < end + 1LL ? pixels : end + 1LL);
		const size_t capacity = (size_t)1 << log2_ceil(pixel_num);

		if (capacity > f->fltmap_size[p]) {
			free(f->fltmap[p]);
			f->fltmap[p] = (uint32_t *)malloc(capacity * sizeof(uint32_t));
			f->fltmap_size[p] = f->fltmap[p] ? capacity : 0;
			if (!f->fltmap[p]) return FFV1_NO_MEMORY;
		}
		uint32_t *const map = f->fltmap[p];

		memset(state, 128, sizeof(state));
		const int mul_count = get_symbol(&sc->c, state[0][0], 0);
		if ((unsigned)mul_count > 4096) return FFV1_INVALID;
		for (int i = 0; i < mul_count; i++) mul[i] = -1;
		mul[mul_count] = 1;

		memset(state, 128, sizeof(state));
		int j = 0, lu = 0, current_mul = 1;
		for (int64_t i = 0; i <= end;) {
			const unsigned run = get_symbol(&sc->c, state[lu][0], 0);
			const unsigned run0 = lu ? 0 : run;
			unsigned run1 = lu ? run : 1;
			i += run0 * current_mul;
			while (run1--) {
				if (current_mul > 1) {
					const int delta = get_symbol(&sc->c, state[lu][1], 1);
					if (delta <= -current_mul || delta > current_mul / 2) return FFV1_INVALID;
					i += current_mul - 1 + delta;
				}
				if (i - 1 >= end) break;
				if (j >= pixel_num) return FFV1_INVALID;
				map[j++] = (uint32_t)i ^ (i & sign ? 0 : flip);
				i++;
				const int ndx = (int)((i * mul_count) >> 32);
				if (mul[ndx] < 0) mul[ndx] = get_symbol(&sc->c, state[0][2], 0) & 0x3FFFFFFF;
				current_mul = mul[ndx];
			}
			if (lu) i += current_mul;
			lu ^= !run;
		}
		if (!j) return FFV1_INVALID;
		sc->remap_count[p] = j;
		memset(map + j, 0, (((size_t)1 << log2_ceil(j)) - j) * sizeof(uint32_t));
	}
	return FFV1_OK;
}

static inline int is_input_end(const RangeCoder *c, const BitReader *gb, int ac)
{
	return ac != AC_GOLOMB_RICE ? c->overread > MAX_OVERREAD : gb->pos >= gb->size;
}

template <typename T> static inline int predict(const T *src, const T *last)
{
	const int LT = last[-1], T0 = last[0], L = src[-1];
	const int grad = L + T0 - LT;
	const int lo = min_int(L, T0), hi = max_int(L, T0);
	return grad < lo ? lo : grad > hi ? hi : grad;
}

template <typename T> static inline int get_context(const int16_t quant_table[MAX_CONTEXT_INPUTS][256], const T *src, const T *last, const T *last2)
{
	const int LT = last[-1], T0 = last[0], RT = last[1], L = src[-1];
	int context = quant_table[0][(L - LT) & 255] + quant_table[1][(LT - T0) & 255] + quant_table[2][(T0 - RT) & 255];
	if (quant_table[3][127] || quant_table[4][127]) {
		context += quant_table[3][(src[-2] - L) & 255] + quant_table[4][(last2[0] - T0) & 255];
	}
	return context;
}

// sample[0] is the row above, sample[1] this one, which still holds the one above that.
template <typename T> static int decode_line(const Ffv1 *f, Slice *sc, BitReader *gb, int w, T *const sample[2], int plane_index, int bits, int ac)
{
	PlaneContext *const p = &sc->plane[plane_index];
	RangeCoder *const c = &sc->c;
	const int16_t (*quant_table)[256] = f->quant_tables[p->quant_table_index];
	const T *const last = sample[0];
	T *const row = sample[1];
	const uint32_t mask = bits >= 32 ? 0xFFFFFFFFu : (1u << bits) - 1;
	int run_count = 0, run_mode = 0, run_index = sc->run_index;

	if (bits == 0) {
		memset(row, 0, w * sizeof(T));
		return FFV1_OK;
	}
	if (is_input_end(c, gb, ac)) return FFV1_INVALID;

	if (sc->coding_mode == 1) {
		for (int x = 0; x < w; x++) {
			int v = 0;
			for (int i = 0; i < bits; i++) {
				uint8_t state = 128;
				v += v + get_rac(c, &state);
			}
			row[x] = v;
		}
		return FFV1_OK;
	}

	for (int x = 0; x < w; x++) {
		if (!(x & 1023) && is_input_end(c, gb, ac)) return FFV1_INVALID;

		int context = get_context(quant_table, row + x, last + x, row + x);
		const int sign = context < 0;
		if (sign) context = -context;

		int diff;
		if (ac != AC_GOLOMB_RICE) {
			diff = get_symbol(c, p->state[context], 1);
		} else {
			if (context == 0 && run_mode == 0) run_mode = 1;
			if (run_mode) {
				if (run_count == 0 && run_mode == 1) {
					if (get_bits(gb, 1)) {
						run_count = 1 << log2_run[run_index];
						if (x + run_count <= w) run_index++;
					} else {
						run_count = get_bits(gb, log2_run[run_index]);
						if (run_index) run_index--;
						run_mode = 2;
					}
				}
				if (row[x - 1] == last[x - 1]) {
					while (run_count > 1 && w - x > 1) {
						row[x] = last[x];
						x++;
						run_count--;
					}
				} else {
					while (run_count > 1 && w - x > 1) {
						row[x] = predict(row + x, last + x);
						x++;
						run_count--;
					}
				}
				run_count--;
				if (run_count < 0) {
					run_mode = 0;
					run_count = 0;
					diff = get_vlc_symbol(gb, &p->vlc_state[context], bits);
					if (diff >= 0) diff++;
				} else {
					diff = 0;
				}
			} else {
				diff = get_vlc_symbol(gb, &p->vlc_state[context], bits);
			}
		}
		if (sign) diff = -(unsigned)diff;
		row[x] = (predict(row + x, last + x) + (unsigned)diff) & mask;
	}
	sc->run_index = run_index;
	return FFV1_OK;
}

// Before version 4.3 a slice may begin inside a chroma sample, and the last one then ends a sample short of the plane:
// that column or row, which FFmpeg leaves as it was, takes its neighbor's samples.
static void extend_chroma(Ffv1 *f, const Slice *sc, int plane, int w, int h)
{
	const int stride = f->picture.stride[plane], bytes = f->sample_bytes, columns = stride / bytes;
	const int x = sc->x >> f->chroma_h_shift, y = sc->y >> f->chroma_v_shift;
	uint8_t *const data = f->picture.plane[plane];
	if (sc->x + sc->width == f->width && x + w < columns) {
		for (int r = y; r < y + h; r++) {
			uint8_t *const row = data + (size_t)r * stride;
			for (int c = x + w; c < columns; c++) memcpy(row + c * bytes, row + (x + w - 1) * bytes, bytes);
		}
	}
	if (sc->y + sc->height == f->height) {
		const size_t length = (sc->x + sc->width == f->width ? columns - x : w) * bytes;
		uint8_t *const last = data + (size_t)(y + h - 1) * stride + x * bytes;
		for (int r = y + h; r < f->picture.rows[plane]; r++) memcpy(data + (size_t)r * stride + x * bytes, last, length);
	}
}

static int decode_plane(Ffv1 *f, Slice *sc, BitReader *gb, int plane, int plane_index, int remap_index, int ac)
{
	const int is_chroma = f->chroma_planes && (plane == 1 || plane == 2);
	const int hs = is_chroma ? f->chroma_h_shift : 0, vs = is_chroma ? f->chroma_v_shift : 0;
	const int w = ceil_shift(sc->width, hs), h = ceil_shift(sc->height, vs);
	const int stride = f->picture.stride[plane];
	const int depth = f->bits;
	const uint32_t *const map = sc->remap ? f->fltmap[remap_index] : nullptr;
	const int bits = depth <= 8 ? 8 : map ? log2_ceil(sc->remap_count[remap_index]) : depth;
	const unsigned mask = (1u << bits) - 1;
	uint8_t *dst = f->picture.plane[plane] + (sc->x >> hs) * f->sample_bytes + (size_t)(sc->y >> vs) * stride;
	int16_t *const samples = (int16_t *)f->samples;
	int16_t *sample[2] = {samples + 3, samples + w + 6 + 3};

	sc->run_index = 0;
	memset(samples, 0, 2 * (w + 6) * sizeof(int16_t));
	for (int y = 0; y < h; y++, dst += stride) {
		int16_t *const temp = sample[0];
		sample[0] = sample[1];
		sample[1] = temp;
		sample[1][-1] = sample[0][0];
		sample[0][w] = sample[0][w - 1];
		const int ret = decode_line(f, sc, gb, w, sample, plane_index, bits, ac);
		if (ret < 0) return ret;

		const int16_t *const row = sample[1];
		uint16_t *const out = (uint16_t *)dst;
		if (depth <= 8) {
			for (int x = 0; x < w; x++) dst[x] = row[x];
		} else if (map) {
			for (int x = 0; x < w; x++) out[x] = map[row[x] & mask];
		} else {
			for (int x = 0; x < w; x++) out[x] = row[x];
		}
	}
	if (is_chroma) extend_chroma(f, sc, plane, w, h);
	return FFV1_OK;
}

static void compute_bits_per_plane(const Ffv1 *f, Slice *sc, int bits[4], int *offset, unsigned mask[4])
{
	if (!sc->remap) {
		for (int p = 0; p < 4; p++) sc->remap_count[p] = 1 << (f->bits > 0 ? f->bits : 8);
	}
	for (int p = 0; p < 3 + f->transparency; p++) {
		bits[p] = log2_ceil(sc->remap_count[p]);
		mask[p] = (1u << bits[p]) - 1;
	}
	*offset = 0;
	if (sc->coding_mode == 0) {
		const int *n = sc->remap_count;
		*offset = n[0];
		bits[0] = log2_ceil(max_int(n[0], max_int(n[1], n[2])));
		bits[1] = log2_ceil(n[0] + n[1]);
		bits[2] = log2_ceil(n[0] + n[2]);
		if (f->combined_version < 0x40008) {
			bits[0]++;
			if (f->transparency) bits[3]++;
		}
	}
}

template <typename T> static int decode_rgb(Ffv1 *f, Slice *sc, BitReader *gb, int ac)
{
	const int w = sc->width, h = sc->height, depth = f->bits, transparency = f->transparency;
	const int bytes = f->is_rgba8 ? 4 : f->sample_bytes;
	T *const samples = (T *)f->samples;
	T *sample[4][2];
	int bits[4], offset;
	unsigned mask[4];
	uint8_t *dst[4];

	compute_bits_per_plane(f, sc, bits, &offset, mask);
	for (int p = 0; p < 4; p++) {
		sample[p][0] = samples + p * 2 * (w + 6) + 3;
		sample[p][1] = samples + (p * 2 + 1) * (w + 6) + 3;
		dst[p] = f->picture.plane[p] ? f->picture.plane[p] + sc->x * bytes + (size_t)sc->y * f->picture.stride[p] : nullptr;
	}
	sc->run_index = 0;
	memset(samples, 0, (size_t)8 * (w + 6) * sizeof(T));

	for (int y = 0; y < h; y++) {
		for (int p = 0; p < 3 + transparency; p++) {
			T *const temp = sample[p][0];
			sample[p][0] = sample[p][1];
			sample[p][1] = temp;
			sample[p][1][-1] = sample[p][0][0];
			sample[p][0][w] = sample[p][0][w - 1];
			const int ret = decode_line(f, sc, gb, w, sample[p], (p + 1) / 2, bits[p], ac);
			if (ret < 0) return ret;
		}
		for (int x = 0; x < w; x++) {
			int g = sample[0][1][x], b = sample[1][1][x], r = sample[2][1][x], a = sample[3][1][x];
			if (sc->coding_mode != 1) {
				b -= offset;
				r -= offset;
				g -= (b * sc->rct_by_coef + r * sc->rct_ry_coef) >> 2;
				b += g;
				r += g;
			}
			if (sc->remap) {
				g = f->fltmap[0][g & mask[0]];
				b = f->fltmap[1][b & mask[1]];
				r = f->fltmap[2][r & mask[2]];
				if (transparency) a = f->fltmap[3][a & mask[3]];
			}
			if (f->is_rgba8) {
				const uint32_t v = b + ((unsigned)g << 8) + ((unsigned)r << 16) + ((unsigned)a << 24);
				uint8_t *const out = dst[0] + x * 4;
				out[0] = v >> 16;
				out[1] = v >> 8;
				out[2] = v;
				out[3] = transparency ? v >> 24 : 255;
			} else if (depth == 32) {
				((uint32_t *)dst[0])[x] = g;
				((uint32_t *)dst[1])[x] = b;
				((uint32_t *)dst[2])[x] = r;
				if (transparency) ((uint32_t *)dst[3])[x] = a;
			} else {
				// 9 to 14 bits without alpha are coded with G and B exchanged.
				const int is_exchanged = sizeof(T) == 2 && !transparency;
				((uint16_t *)dst[0])[x] = is_exchanged ? b : g;
				((uint16_t *)dst[1])[x] = is_exchanged ? g : b;
				((uint16_t *)dst[2])[x] = r;
				if (transparency) ((uint16_t *)dst[3])[x] = a;
			}
		}
		for (int p = 0; p < 4; p++) {
			if (dst[p]) dst[p] += f->picture.stride[p];
		}
	}
	return FFV1_OK;
}

// slice_end, where given, gets the end of the slice as the coder found it, its trailer included.
static int decode_slice(Ffv1 *f, Slice *sc, int index, const uint8_t **slice_end)
{
	BitReader gb = {nullptr, 0, 0};
	sc->rct_by_coef = 1;
	sc->rct_ry_coef = 1;

	if (f->ac == AC_RANGE_CUSTOM_TAB) {
		for (int j = 1; j < 256; j++) {
			sc->c.one_state[j] = f->state_transition[j];
			sc->c.zero_state[256 - j] = 256 - f->state_transition[j];
		}
	}
	if (f->version > 2 && decode_slice_header(f, sc) < 0) {
		nominal_rect(f, sc, index);
		return FFV1_INVALID;
	}
	if (init_slice_state(f, sc) < 0) return FFV1_NO_MEMORY;
	if (f->key_frame || sc->reset_contexts) clear_slice_state(f, sc);
	else if (sc->damaged) return FFV1_INVALID;

	const int ac = f->ac || sc->coding_mode == 1;
	if (sc->remap) {
		const int ret = decode_remap(f, sc);
		if (ret < 0) return ret;
	}
	if (ac == AC_GOLOMB_RICE) {
		uint8_t state = 129;
		if (f->combined_version >= 0x30002) get_rac(&sc->c, &state);
		const int64_t skip = f->version > 2 || (!sc->x && !sc->y) ? sc->c.pos - sc->c.start - 1 : 0;
		gb.data = sc->c.start + skip;
		gb.size = (sc->c.end - gb.data) * 8;
	}

	int ret = FFV1_OK;
	if (f->colorspace == 0) {
		ret = decode_plane(f, sc, &gb, 0, 0, 0, ac);
		if (f->chroma_planes) {
			if (ret >= 0) ret = decode_plane(f, sc, &gb, 1, 1, 1, ac);
			if (ret >= 0) ret = decode_plane(f, sc, &gb, 2, 1, 2, ac);
			if (ret >= 0 && f->transparency) ret = decode_plane(f, sc, &gb, 3, 2, 3, ac);
		} else if (f->transparency && ret >= 0) {
			ret = decode_plane(f, sc, &gb, 3, 1, 1, ac);
		}
	} else if (f->bits >= 16) {
		ret = decode_rgb<int32_t>(f, sc, &gb, ac);
	} else {
		ret = decode_rgb<int16_t>(f, sc, &gb, ac);
	}
	if (ret < 0) return ret;

	const int trailer = 3 + 5 * !!f->ec;
	if (ac != AC_GOLOMB_RICE) {
		if (f->version > 2) {
			uint8_t state = 129;
			get_rac(&sc->c, &state);
			const uint8_t *const end = sc->c.pos + trailer - 1;
			if (slice_end) *slice_end = end;
			else if (end != sc->c.end) return FFV1_INVALID;
		} else if (sc->c.overread > MAX_OVERREAD) {
			return FFV1_INVALID;
		}
	} else {
		if (gb.pos > gb.size) return FFV1_INVALID;
		if (slice_end) *slice_end = gb.data + ((gb.pos + 7) >> 3) + trailer;
	}
	return FFV1_OK;
}

// ---------------------------------------------------------------- pictures

static int alloc_picture(Ffv1 *f, Picture *p)
{
	const int count = f->is_rgba8 ? 1 : 4;
	for (int i = 0; i < count; i++) {
		const int is_chroma = f->colorspace == 0 && (i == 1 || i == 2);
		if ((is_chroma && !f->chroma_planes) || (i == 3 && !f->transparency)) continue;
		const int w = ceil_shift(f->width, is_chroma ? f->chroma_h_shift : 0), h = ceil_shift(f->height, is_chroma ? f->chroma_v_shift : 0);
		p->stride[i] = w * (f->is_rgba8 ? 4 : f->sample_bytes);
		p->rows[i] = h;
		if (!p->plane[i]) p->plane[i] = (uint8_t *)calloc(h, p->stride[i]);
		if (!p->plane[i]) {
			free(p->plane[0]);	// plane 0 says whether the picture is there
			p->plane[0] = nullptr;
			return FFV1_NO_MEMORY;
		}
	}
	return FFV1_OK;
}

// Black, for the parts of a first picture that cannot be read.
static void fill_neutral(Ffv1 *f, Picture *p)
{
	for (int i = 0; i < 4; i++) {
		if (!p->plane[i]) continue;
		const size_t samples = (size_t)p->stride[i] * p->rows[i] / f->sample_bytes;
		int v = i == 3 ? 255 : 0;
		if (f->colorspace == 0 && f->chroma_planes && i < 3) v = i == 0 ? 16 : 128;
		if (f->sample_bytes == 1) {
			memset(p->plane[i], v, samples);
		} else if (f->sample_bytes == 2) {
			const uint16_t v16 = v == 255 && f->flt ? 0x3C00 : v == 255 ? (1 << f->bits) - 1 : v << (f->bits - 8);
			for (size_t k = 0; k < samples; k++) ((uint16_t *)p->plane[i])[k] = v16;
		} else {
			for (size_t k = 0; k < samples; k++) ((uint32_t *)p->plane[i])[k] = v ? 0x3F800000u : 0;
		}
	}
	if (f->is_rgba8) {
		for (size_t k = 3; k < (size_t)p->stride[0] * p->rows[0]; k += 4) p->plane[0][k] = 255;
	}
}

static void copy_rect(const Ffv1 *f, const Slice *sc)
{
	for (int i = 0; i < 4; i++) {
		if (!f->picture.plane[i]) continue;
		const int is_chroma = f->colorspace == 0 && (i == 1 || i == 2);
		const int hs = is_chroma ? f->chroma_h_shift : 0, vs = is_chroma ? f->chroma_v_shift : 0;
		const int bytes = f->is_rgba8 ? 4 : f->sample_bytes, stride = f->picture.stride[i];
		const size_t at = (size_t)(sc->y >> vs) * stride + (sc->x >> hs) * bytes;
		for (int y = 0; y < ceil_shift(sc->height, vs); y++) {
			memcpy(f->picture.plane[i] + at + (size_t)y * stride, f->last.plane[i] + at + (size_t)y * stride, ceil_shift(sc->width, hs) * bytes);
		}
	}
}

// ---------------------------------------------------------------- output

static int output_format(const Ffv1 *f)
{
	if (f->flt) return f->bits == 32 ? OUT_RGBA32F : OUT_RGBA16F;
	if (f->colorspace == 1) return f->bits <= 8 ? OUT_RGBA8 : OUT_RGBA16;
	if (!f->chroma_planes) return f->transparency ? OUT_RGBA8 : f->bits <= 8 ? OUT_GRAY8 : OUT_GRAY16;
	if (f->bits <= 8 && !f->transparency) {
		switch (f->chroma_h_shift << 4 | f->chroma_v_shift) {
		case 0x00:
		case 0x01: return OUT_YCBCR444;		// 4:4:0 has its chroma rows doubled
		case 0x10:
		case 0x20: return OUT_YCBCR422;		// 4:1:1 has its chroma columns doubled
		case 0x11: return OUT_YCBCR420;
		case 0x22: return OUT_YCBCR410;
		}
	}
	return OUT_RGBA16;
}

// Y, then interleaved Cb and Cr; 4:4:4 is Y, Cb, Cr, 255 a pixel.
template <int FORMAT> static void pack_ycbcr8(const Ffv1 *f, uint8_t *out)
{
	const int w = f->width, h = f->height;
	const Picture *p = &f->picture;
	if (FORMAT == OUT_YCBCR444) {
		for (int y = 0; y < h; y++) {
			const uint8_t *Y = p->plane[0] + (size_t)y * p->stride[0];
			const uint8_t *U = p->plane[1] + (size_t)(y >> f->chroma_v_shift) * p->stride[1];
			const uint8_t *V = p->plane[2] + (size_t)(y >> f->chroma_v_shift) * p->stride[2];
			for (int x = 0; x < w; x++, out += 4) {
				out[0] = Y[x];
				out[1] = U[x];
				out[2] = V[x];
				out[3] = 255;
			}
		}
		return;
	}
	memcpy(out, p->plane[0], (size_t)w * h);
	out += (size_t)w * h;
	const int cw = ceil_shift(w, FORMAT == OUT_YCBCR410 ? 2 : 1);
	const int doubled = FORMAT == OUT_YCBCR422 && f->chroma_h_shift == 2;
	for (int y = 0; y < p->rows[1]; y++) {
		const uint8_t *U = p->plane[1] + (size_t)y * p->stride[1], *V = p->plane[2] + (size_t)y * p->stride[2];
		for (int x = 0; x < cw; x++, out += 2) {
			out[0] = U[x >> doubled];
			out[1] = V[x >> doubled];
		}
	}
}

// A sample of `bits` bits in all 16, to the nearest.
static inline uint16_t widen(uint32_t v, uint32_t max)
{
	return (v * 65535u + max / 2) / max;
}

static void pack_gray(const Ffv1 *f, int format, uint8_t *out)
{
	const size_t count = (size_t)f->width * f->height;
	if (format == OUT_GRAY8) {
		memcpy(out, f->picture.plane[0], count);
		return;
	}
	const uint32_t max = (1u << f->bits) - 1;
	const uint16_t *src = (const uint16_t *)f->picture.plane[0];
	for (size_t i = 0; i < count; i++) ((uint16_t *)out)[i] = widen(src[i] & max, max);
}

// RGB, and gray that has alpha or is float.
static void pack_rgba(const Ffv1 *f, int format, uint8_t *out)
{
	const size_t count = (size_t)f->width * f->height;
	uint8_t *const *plane = f->picture.plane;
	if (f->is_rgba8) {
		memcpy(out, plane[0], count * 4);
		return;
	}
	const int is_gray = f->colorspace == 0;
	const uint8_t *r = plane[is_gray ? 0 : 2], *g = plane[0], *b = plane[is_gray ? 0 : 1], *a = f->transparency ? plane[3] : nullptr;
	if (format == OUT_RGBA8) {
		for (size_t i = 0; i < count; i++, out += 4) {
			out[0] = r[i];
			out[1] = g[i];
			out[2] = b[i];
			out[3] = a ? a[i] : 255;
		}
	} else if (format == OUT_RGBA32F) {
		uint32_t *o = (uint32_t *)out;
		for (size_t i = 0; i < count; i++, o += 4) {
			o[0] = ((const uint32_t *)r)[i];
			o[1] = ((const uint32_t *)g)[i];
			o[2] = ((const uint32_t *)b)[i];
			o[3] = a ? ((const uint32_t *)a)[i] : 0x3F800000u;
		}
	} else {
		uint16_t *o = (uint16_t *)out;
		const uint16_t *r16 = (const uint16_t *)r, *g16 = (const uint16_t *)g, *b16 = (const uint16_t *)b, *a16 = (const uint16_t *)a;
		const uint32_t max = (1u << f->bits) - 1;
		const int is_float = format == OUT_RGBA16F;
		for (size_t i = 0; i < count; i++, o += 4) {
			if (is_float) {
				o[0] = r16[i];
				o[1] = g16[i];
				o[2] = b16[i];
				o[3] = a16 ? a16[i] : 0x3C00;
			} else {
				o[0] = widen(r16[i] & max, max);
				o[1] = widen(g16[i] & max, max);
				o[2] = widen(b16[i] & max, max);
				o[3] = a16 ? widen(a16[i] & max, max) : 65535;
			}
		}
	}
}

// One row of a chroma plane at the picture's own size. Columns are co-sited with the first luma column of their group,
// rows lie in the middle of theirs; linear between.
static void upsample_row(const Ffv1 *f, int plane, int y, float *out)
{
	const int hs = f->chroma_h_shift, vs = f->chroma_v_shift, w = f->width;
	const int cw = ceil_shift(w, hs), rows = f->picture.rows[plane];
	const float at = vs ? (y + 0.5f) / (1 << vs) - 0.5f : (float)y;
	const int r0 = at < 0 ? 0 : (int)at, r1 = min_int(r0 + 1, rows - 1);
	const float ty = at < 0 ? 0 : at - r0;
	const uint8_t *p0 = f->picture.plane[plane] + (size_t)r0 * f->picture.stride[plane];
	const uint8_t *p1 = f->picture.plane[plane] + (size_t)r1 * f->picture.stride[plane];
	const int is16 = f->sample_bytes == 2, mask = (1 << hs) - 1;
	const float unit = 1.0f / (1 << hs);
	auto sample = [&](int c) {
		const float a = is16 ? ((const uint16_t *)p0)[c] : p0[c], b = is16 ? ((const uint16_t *)p1)[c] : p1[c];
		return a + (b - a) * ty;
	};
	float left = sample(0), right = sample(min_int(1, cw - 1));
	for (int x = 0; x < w; x++) {
		const int part = x & mask;
		if (x && !part) {
			left = right;
			right = sample(min_int((x >> hs) + 1, cw - 1));
		}
		out[x] = left + (right - left) * (part * unit);
	}
}

static int pack_from_ycbcr(const Ffv1 *f, uint16_t *out, float kr, float kb, int full_range)
{
	const int w = f->width, h = f->height, is16 = f->sample_bytes == 2;
	const int bits = max_int(f->bits, 8);
	float *chroma = (float *)malloc((size_t)w * 2 * sizeof(float));
	if (!chroma) return FFV1_NO_MEMORY;
	float *const u = chroma, *const v = chroma + w;

	const float kg = 1.0f - kr - kb, unit = (float)(1 << (bits - 8)), max = (float)((1 << bits) - 1);
	const float y_off = full_range ? 0.0f : 16.0f * unit, y_scale = full_range ? 1.0f / max : 1.0f / (219.0f * unit);
	const float c_off = 128.0f * unit, c_scale = full_range ? 1.0f / max : 1.0f / (224.0f * unit);
	const float cr_to_r = 2.0f * (1.0f - kr), cb_to_b = 2.0f * (1.0f - kb);
	const float cr_to_g = -cr_to_r * kr / kg, cb_to_g = -cb_to_b * kb / kg;
	auto quantize = [](float x) { return (uint16_t)((x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x) * 65535.0f + 0.5f); };

	for (int y = 0; y < h; y++) {
		const uint8_t *Y = f->picture.plane[0] + (size_t)y * f->picture.stride[0];
		const uint8_t *A = f->transparency ? f->picture.plane[3] + (size_t)y * f->picture.stride[3] : nullptr;
		upsample_row(f, 1, y, u);
		upsample_row(f, 2, y, v);
		for (int x = 0; x < w; x++, out += 4) {
			const float l = ((is16 ? ((const uint16_t *)Y)[x] : Y[x]) - y_off) * y_scale;
			const float cb = (u[x] - c_off) * c_scale, cr = (v[x] - c_off) * c_scale;
			out[0] = quantize(l + cr_to_r * cr);
			out[1] = quantize(l + cb_to_g * cb + cr_to_g * cr);
			out[2] = quantize(l + cb_to_b * cb);
			out[3] = A ? quantize((is16 ? ((const uint16_t *)A)[x] : A[x]) / max) : 65535;
		}
	}
	free(chroma);
	return FFV1_OK;
}
