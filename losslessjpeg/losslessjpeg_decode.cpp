/*
 * Lossless JPEG (SOF3) and JPEG-LS (SOF55) decoder
 *
 * Copyright (c) 2000, 2001 Fabrice Bellard
 * Copyright (c) 2003 Alex Beregszaszi
 * Copyright (c) 2003-2004 Michael Niedermayer
 * Copyright (c) 2006 Konstantin Shishkov
 *
 * A port of FFmpeg's decoder (libavcodec, release/8.1): of mjpegdec.c the markers and the two scans of lossless JPEG, and
 * jpeglsdec.c, with what they take from mjpegdec_common.c, jpegls.c, jpegls.h, golomb.h, mjpeg.h, jpegtabs.h and mathtables.c.
 * The libavcodec framework is replaced by a self-contained handle (LosslessJpeg).
 *
 * This file is part of a work derived from FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 *
 * Where it differs from FFmpeg: every packet begins from the standard Huffman tables and parameters (FFmpeg keeps those of
 * the packet before, which a seek would miss); the two fields of an interlaced packet are predicted each from its own rows;
 * samples of fewer bits than they are stored in are widened to the full range by losslessjpeg_pack, not before.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PADDING 16
#define MAX_COMPONENTS 4

enum { LJ_OK = 0, LJ_INVALID = -1, LJ_UNSUPPORTED = -2, LJ_NO_MEMORY = -3, LJ_DAMAGED = -4 };

// What losslessjpeg_pack writes; losslessjpeg_decode_core.js has the same numbers. The first three are the readers' chromaFormat.
enum { OUT_YCBCR420, OUT_YCBCR422, OUT_YCBCR444, OUT_GRAY8, OUT_GRAY16, OUT_RGBA8, OUT_RGBA16 };

// How a picture is stored: RGB is one plane of 3 or 4 samples a pixel, the others a plane for each component.
enum { KIND_GRAY, KIND_YCBCR, KIND_RGB_PLANES, KIND_RGB };

enum {
	SOF0 = 0xC0, SOF2 = 0xC2, SOF3 = 0xC3, DHT = 0xC4, SOF15 = 0xCF, RST0 = 0xD0, RST7 = 0xD7, SOI = 0xD8, EOI = 0xD9,
	SOS = 0xDA, DRI = 0xDD, APP0 = 0xE0, SOF55 = 0xF7, LSE = 0xF8, COM = 0xFE,
};

struct BitReader {
	const uint8_t *data;	// PADDING zero bytes behind it
	uint32_t size, at;		// in bytes; at: the next to load
	uint64_t cache;			// the next bits, from the top
	int count;				// how many of them
};

#define VLC_BITS 10
struct Vlc {
	uint16_t table[1 << VLC_BITS];	// length << 8 | symbol, 0 for a longer code
	uint32_t limit[17];				// per length: the first code, left-justified in 16 bits, that is too large for it
	int first[17];					// per length: the index of its first symbol, less its first code
	uint8_t values[256];
	int is_set;
};

struct JlsState {
	int T1, T2, T3;
	int A[367], B[367], C[367], N[367];
	int limit, reset, bpp, qbpp, maxval, range;
	int near, twonear;
	int run_index[4];
};

struct Picture {
	uint8_t *data;
	size_t capacity;
	uint8_t *plane[MAX_COMPONENTS];
	size_t stride[MAX_COMPONENTS];		// in bytes
	int plane_width[MAX_COMPONENTS], plane_height[MAX_COMPONENTS];	// whole MCUs
	int width, height;
	int kind, nb_components, bits, sample_bytes;
	int shift;							// the unused bits below each sample
	int chroma_h_shift, chroma_v_shift;
	int flipped, studio_range;
	int has_palette, palette_alpha;
	uint32_t palette[256];				// A R G B from the top
};

struct LosslessJpeg {
	int container_height;
	uint8_t *input;
	size_t input_capacity;
	const uint8_t *ptr, *end;			// what is left of the packet

	// Of the packet
	Vlc dc[4];
	int restart_interval;
	int xfrm, pegasus_rct, adobe_transform, cs_itu601, flipped, interlace_polarity;
	int maxval, t1, t2, t3, reset;		// LSE, 0 = not set
	int palette_index;
	int64_t ls_decoded_height;

	// Of the image, which is one field where the packet has two
	int ls, bits, width, height, nb_components, h_max, v_max, rct;
	int component_id[MAX_COMPONENTS], h_count[MAX_COMPONENTS], v_count[MAX_COMPONENTS];
	int cur_scan, got_picture;
	int interlaced, field;				// field: 0 the first of the packet

	// Of the scan
	int nb_components_sos, comp_index[MAX_COMPONENTS], dc_index[MAX_COMPONENTS], h_scount[MAX_COMPONENTS], v_scount[MAX_COMPONENTS];
	int Ss, Se, Al, mb_width, mb_height, restart_count;
	BitReader gb;
	uint8_t *buffer;					// the scan without its stuffing
	size_t buffer_capacity;
	uint16_t *line;						// of the RGB scan, 4 samples a pixel; the zero row of JPEG-LS
	size_t line_capacity;
	JlsState jls;

	Picture picture;
	int has_picture;
	uint8_t *out;
	size_t out_capacity;
};

static int decode_packet(LosslessJpeg *s, int size);
static int output_format(const Picture *p);
template <int FORMAT> static void pack_ycbcr8(const Picture *p, uint8_t *out);
static void pack_gray(const Picture *p, uint8_t *out, int is16);
static void pack_palette(const Picture *p, uint8_t *out);
static void pack_rgb(const Picture *p, uint8_t *out, int is16);
static int pack_from_ycbcr(const Picture *p, uint16_t *out, float kr, float kb, int full_range);
static int build_vlc(Vlc *vlc, const uint8_t *lengths, const uint8_t *values);

static inline int min_int(int a, int b) { return a < b ? a : b; }
static inline int max_int(int a, int b) { return a > b ? a : b; }
static inline int abs_int(int a) { return a < 0 ? -a : a; }
static inline int clip(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int log2_floor(uint32_t v) { return 31 - __builtin_clz(v | 1); }
static inline int ceil_shift(int v, int shift) { return (v + (1 << shift) - 1) >> shift; }
static inline int rb16(const uint8_t *p) { return p[0] << 8 | p[1]; }
static inline uint32_t rb32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

static int ensure(void **ptr, size_t *capacity, uint64_t bytes)
{
	if (bytes <= *capacity) return 1;
	free(*ptr);
	*ptr = bytes <= SIZE_MAX / 2 ? malloc((size_t)bytes) : nullptr;
	*capacity = *ptr ? (size_t)bytes : 0;
	return *ptr != nullptr;
}

extern "C" {

// container_height: a packet of images clearly lower than it has two fields. 0: not known.
LosslessJpeg *losslessjpeg_open(int container_height)
{
	LosslessJpeg *s = (LosslessJpeg *)calloc(1, sizeof(LosslessJpeg));
	if (s) s->container_height = container_height;
	return s;
}

void losslessjpeg_close(LosslessJpeg *s)
{
	free(s->input);
	free(s->buffer);
	free(s->line);
	free(s->picture.data);
	free(s->out);
	free(s);
}

// Where the packet goes, or null.
uint8_t *losslessjpeg_input(LosslessJpeg *s, int size)
{
	return size >= 0 && ensure((void **)&s->input, &s->input_capacity, (uint64_t)size + PADDING) ? s->input : nullptr;
}

int losslessjpeg_decode(LosslessJpeg *s, int size) { return decode_packet(s, size); }

// int32[12]: has a picture, output format, width, height, bits, alpha, YCbCr, studio range, and of the image last read (for
// a refusal) JPEG-LS, bits, components, their sampling factors as FFmpeg's pix_fmt_id.
void losslessjpeg_info(const LosslessJpeg *s, int32_t *out)
{
	const Picture *p = &s->picture;
	out[0] = s->has_picture;
	out[1] = s->has_picture ? output_format(p) : 0;
	out[2] = p->width;
	out[3] = p->height;
	out[4] = p->bits;
	out[5] = s->has_picture && (p->has_palette ? p->palette_alpha : p->nb_components == 4);
	out[6] = p->kind == KIND_YCBCR;
	out[7] = p->studio_range;
	out[8] = s->ls;
	out[9] = s->bits;
	out[10] = s->nb_components;
	uint32_t factors = 0;
	for (int i = 0; i < MAX_COMPONENTS; i++) factors = factors << 8 | s->h_count[i] << 4 | s->v_count[i];
	out[11] = (int32_t)factors;
}

// Plane i as it was decoded, and its stride in bytes.
const uint8_t *losslessjpeg_plane(const LosslessJpeg *s, int i) { return s->has_picture && i >= 0 && i < 4 ? s->picture.plane[i] : nullptr; }
int losslessjpeg_stride(const LosslessJpeg *s, int i) { return i >= 0 && i < 4 ? (int)s->picture.stride[i] : 0; }

// The picture in its output format, tight, or null. YCbCr that the readers' 8 bit planes cannot hold becomes RGBA16 through
// the matrix with luma coefficients kr, kb.
uint8_t *losslessjpeg_pack(LosslessJpeg *s, float kr, float kb, int full_range)
{
	if (!s->has_picture) return nullptr;
	const Picture *p = &s->picture;
	const int format = output_format(p);
	const uint64_t pixels = (uint64_t)p->width * p->height;
	uint64_t need;
	if (format == OUT_YCBCR420) need = pixels + (uint64_t)ceil_shift(p->width, 1) * ceil_shift(p->height, 1) * 2;
	else if (format == OUT_YCBCR422) need = pixels + (uint64_t)ceil_shift(p->width, 1) * p->height * 2;
	else if (format == OUT_GRAY8) need = pixels;
	else if (format == OUT_GRAY16) need = pixels * 2;
	else if (format == OUT_RGBA16) need = pixels * 8;
	else need = pixels * 4;
	if (!ensure((void **)&s->out, &s->out_capacity, need)) return nullptr;
	switch (format) {
	case OUT_YCBCR420: pack_ycbcr8<OUT_YCBCR420>(p, s->out); break;
	case OUT_YCBCR422: pack_ycbcr8<OUT_YCBCR422>(p, s->out); break;
	case OUT_YCBCR444: pack_ycbcr8<OUT_YCBCR444>(p, s->out); break;
	case OUT_GRAY8: pack_gray(p, s->out, 0); break;
	case OUT_GRAY16: pack_gray(p, s->out, 1); break;
	default:
		if (p->has_palette) pack_palette(p, s->out);
		else if (p->kind != KIND_YCBCR) pack_rgb(p, s->out, format == OUT_RGBA16);
		else if (pack_from_ycbcr(p, (uint16_t *)s->out, kr, kb, full_range) < 0) return nullptr;
	}
	return s->out;
}

}	// extern "C"

// ---------------------------------------------------------------- bits

static void init_bits(BitReader *gb, const uint8_t *data, uint32_t size)
{
	gb->data = data;
	gb->size = size;
	gb->at = 0;
	gb->cache = 0;
	gb->count = 0;
}

// At least 32 bits after it; zeros behind the end.
static inline void refill(BitReader *gb)
{
	if (gb->count >= 32) return;
	uint32_t v = 0;
	if (gb->at < gb->size) {
		memcpy(&v, gb->data + gb->at, 4);
		v = __builtin_bswap32(v);
	}
	gb->at += 4;
	gb->cache |= (uint64_t)v << (32 - gb->count);
	gb->count += 32;
}

static inline void skip_bits(BitReader *gb, int n)
{
	gb->cache <<= n;
	gb->count -= n;
}

// n from 0 to 32, that many bits being there.
static inline uint32_t take_bits(BitReader *gb, int n)
{
	const uint32_t v = (uint32_t)(gb->cache >> 32 >> (32 - n));
	skip_bits(gb, n);
	return v;
}

static inline int64_t bits_left(const BitReader *gb) { return ((int64_t)gb->size - gb->at) * 8 + gb->count; }

// ---------------------------------------------------------------- Huffman tables

// As ff_vlc_init_from_lengths: codes in order, no more of them than there can be.
static int build_vlc(Vlc *vlc, const uint8_t *lengths, const uint8_t *values)
{
	uint32_t code = 0;
	int index = 0;
	vlc->is_set = 0;
	memset(vlc->table, 0, sizeof(vlc->table));
	for (int len = 1; len <= 16; len++) {
		const int n = lengths[len - 1];
		const uint32_t unit = 1u << (16 - len);
		vlc->first[len] = index - (int)(code >> (16 - len));
		for (int i = 0; i < n; i++, index++) {
			if (code + unit > 1u << 16) return LJ_INVALID;
			vlc->values[index] = values[index];
			if (len <= VLC_BITS) {
				const int at = code >> (16 - VLC_BITS);
				for (int j = 0; j < 1 << (VLC_BITS - len); j++) vlc->table[at + j] = len << 8 | values[index];
			}
			code += unit;
		}
		vlc->limit[len] = code;
	}
	vlc->is_set = 1;
	return LJ_OK;
}

// mjpeg_decode_dc; a code that is none gives NO_DIFFERENCE. A length of 16 has 16 bits behind it, as FFmpeg reads it.
#define NO_DIFFERENCE INT32_MIN
static inline int decode_dc(BitReader *gb, const Vlc *vlc)
{
	refill(gb);
	const uint32_t head = (uint32_t)(gb->cache >> 48);
	const int entry = vlc->table[head >> (16 - VLC_BITS)];
	int len = entry >> 8, n = entry & 255;
	if (!entry) {
		for (len = VLC_BITS + 1; len <= 16 && head >= vlc->limit[len]; len++);
		if (len > 16) return NO_DIFFERENCE;
		n = vlc->values[vlc->first[len] + (int)(head >> (16 - len))];
	}
	if (n > 16) return NO_DIFFERENCE;
	skip_bits(gb, len);
	if (!n) return 0;
	const int v = (int)take_bits(gb, n);
	return v >> (n - 1) ? v : v - (1 << n) + 1;
}

static int decode_dht(LosslessJpeg *s, const uint8_t *p, int len)
{
	while (len > 0) {
		if (len < 17) return LJ_INVALID;
		const int tc = p[0] >> 4, index = p[0] & 15;
		if (tc >= 2 || index >= 4) return LJ_INVALID;
		int n = 0;
		for (int i = 1; i <= 16; i++) n += p[i];
		if (n > 256 || len - 17 < n) return LJ_INVALID;
		if (tc == 0 && build_vlc(&s->dc[index], p + 1, p + 17) < 0) return LJ_INVALID;
		p += 17 + n;
		len -= 17 + n;
	}
	return LJ_OK;
}

// ---------------------------------------------------------------- scan data

// Takes the scan up to the next marker out of the packet, without its stuffing (ff_mjpeg_unescape_sos).
static int unescape_sos(LosslessJpeg *s)
{
	const uint8_t *src = s->ptr, *ptr = src, *const end = s->end;
	if (!ensure((void **)&s->buffer, &s->buffer_capacity, (uint64_t)(end - src) + PADDING)) return LJ_NO_MEMORY;
	uint8_t *dst = s->buffer;
	int shift = 0;				// JPEG-LS: the bits in dst[0]; a stuffed bit is none of a byte's eight
	for (;;) {
		const uint8_t *ff = ptr < end ? (const uint8_t *)memchr(ptr, 0xff, end - ptr) : nullptr;
		const uint8_t *stop = ff && ff + 1 < end ? ff : end;
		if (!shift) {
			memcpy(dst, src, stop - src);
			dst += stop - src;
		} else {
			unsigned held = dst[0];
			for (; src < stop; src++) {
				*dst++ = held | *src >> shift;
				held = (uint8_t)(*src << (8 - shift));
			}
			dst[0] = held;
		}
		ptr = stop;
		if (stop == end) break;
		ptr++;
		int x = *ptr++;
		while (x == 0xff && ptr < end) x = *ptr++;
		src = ptr;
		if (!s->ls ? x == 0 : !(x & 0x80)) {
			if (!s->ls) {
				*dst++ = 0xff;
				continue;
			}
			// 15 bits: 0xff and the lower seven of x
			const uint32_t v = (uint32_t)((shift ? dst[0] : 0) << 16) | (0x7f80u | x) << (9 - shift);
			dst[0] = v >> 16;
			dst[1] = v >> 8;
			if (shift) dst[2] = v;
			dst += (shift + 15) >> 3;
			shift = (shift + 15) & 7;
			continue;
		}
		if (x < RST0 || x > RST7) ptr -= 2;
		break;
	}
	if (shift) dst++;
	memset(dst, 0, PADDING);
	s->ptr = ptr;
	init_bits(&s->gb, s->buffer, (uint32_t)(dst - s->buffer));
	return LJ_OK;
}

// ff_mjpeg_handle_restart: 1 where a part begins.
static inline int handle_restart(LosslessJpeg *s)
{
	if (s->restart_interval) {
		if (s->restart_count > 0) {
			s->restart_count--;
			return 0;
		}
		s->restart_count = s->restart_interval - 1;
	} else {
		if (s->restart_count >= 0) return 0;
		s->restart_count = 0;
	}
	const int ret = unescape_sos(s);
	return ret < 0 ? ret : 1;
}

// ---------------------------------------------------------------- lossless JPEG

static inline int predict(int predictor, int topleft, int top, int left)
{
	switch (predictor) {
	case 0: return 0;
	case 1: return left;
	case 2: return top;
	case 3: return topleft;
	case 4: return left + top - topleft;
	case 5: return left + ((top - topleft) >> 1);
	case 6: return top + ((left - topleft) >> 1);
	default: return (left + top) >> 1;
	}
}

// The first row of a plane that this field has, and the step from one to the next.
static inline uint8_t *field_plane(const LosslessJpeg *s, int c, size_t *stride)
{
	const Picture *p = &s->picture;
	*stride = p->stride[c] << s->interlaced;
	return p->plane[c] + (s->interlaced && (s->field ^ s->interlace_polarity) ? p->stride[c] : 0);
}

// The samples of one row, in the components' order, to a row of the picture.
template <typename T> static void put_rgb_row(const LosslessJpeg *s, const uint16_t (*buffer)[4], T *out)
{
	const int w = s->width, n = s->nb_components;
	if (s->rct || s->pegasus_rct) {
		const int bias = s->pegasus_rct ? 0 : 0x200;
		for (int x = 0; x < w; x++, out += n) {
			const uint8_t g = buffer[x][0] - ((buffer[x][1] + buffer[x][2] - bias) >> 2);
			out[0] = (uint8_t)(buffer[x][2] + g);
			out[1] = g;
			out[2] = (uint8_t)(buffer[x][1] + g);
			if (n == 4) out[3] = (uint8_t)buffer[x][3];
		}
		return;
	}
	for (int i = 0; i < s->nb_components_sos; i++) {
		T *o = out + s->comp_index[i];
		for (int x = 0; x < w; x++, o += n) *o = (T)buffer[x][i];
	}
}

template <typename T> static int decode_rgb_scan(LosslessJpeg *s)
{
	const int nb_components = s->nb_components_sos, width = s->width, middle = 1 << (s->bits - 1);
	const unsigned mask = ((1u << s->bits) - 1) << s->Al;
	int left[4], top[4], topleft[4];
	int resync_mb_x = 0, resync_mb_y = 0;
	size_t stride;
	BitReader gb = {};
	uint8_t *row = field_plane(s, 0, &stride);

	if ((s->rct || s->pegasus_rct) && nb_components != s->nb_components) return LJ_DAMAGED;
	if (!ensure((void **)&s->line, &s->line_capacity, (uint64_t)width * 4 * sizeof(uint16_t))) return LJ_NO_MEMORY;
	uint16_t (*buffer)[4] = (uint16_t (*)[4])s->line;
	memset(buffer, 0, (size_t)width * 4 * sizeof(uint16_t));
	for (int i = 0; i < 4; i++) buffer[0][i] = middle;
	s->restart_count = -1;

	for (int mb_y = 0; mb_y < s->height; mb_y++, row += stride) {
		for (int i = 0; i < 4; i++) top[i] = left[i] = topleft[i] = buffer[0][i];
		for (int mb_x = 0; mb_x < width; mb_x++) {
			const int restart = handle_restart(s);
			if (restart < 0) return restart;
			if (restart) {
				gb = s->gb;
				resync_mb_x = mb_x;
				resync_mb_y = mb_y;
				for (int i = 0; i < 4; i++) top[i] = left[i] = topleft[i] = middle;
			}
			if (bits_left(&gb) < 1) return LJ_DAMAGED;
			const int predictor = mb_y == resync_mb_y || (mb_y == resync_mb_y + 1 && mb_x < resync_mb_x) || !mb_x ? 1 : s->Ss;
			for (int i = 0; i < nb_components; i++) {
				topleft[i] = top[i];
				top[i] = buffer[mb_x][i];
				const int dc = decode_dc(&gb, &s->dc[s->dc_index[i]]);
				if (dc == NO_DIFFERENCE) return LJ_DAMAGED;
				left[i] = buffer[mb_x][i] = mask & (predict(predictor, topleft[i], top[i], left[i]) + ((unsigned)dc << s->Al));
			}
		}
		put_rgb_row<T>(s, buffer, (T *)row);
	}
	return LJ_OK;
}

// Of the scan's component i, what the loops need.
struct ScanPlane {
	uint8_t *data;
	size_t stride;
	int h, v, width, height;
	const Vlc *vlc;
};

// A unit at the picture's first row or column, or where the rows above belong to another restart interval.
template <typename T> static int decode_edge_unit(const LosslessJpeg *s, BitReader *gb, const ScanPlane *planes, int mb_x, int mb_y, int toprow, int leftcol, int shift)
{
	const unsigned mask = ((1u << s->bits) - 1) << shift;
	for (int i = 0; i < s->nb_components_sos; i++) {
		const ScanPlane *q = planes + i;
		const ptrdiff_t stride = q->stride / sizeof(T);
		for (int y = 0; y < q->v; y++) {
			for (int x = 0; x < q->h; x++) {
				const int dc = decode_dc(gb, q->vlc);
				if (dc == NO_DIFFERENCE) return LJ_DAMAGED;
				if (q->h * mb_x + x >= q->width || q->v * mb_y + y >= q->height) continue;
				T *ptr = (T *)(q->data + q->stride * (q->v * mb_y + y)) + q->h * mb_x + x;
				int pred;
				if (y == 0 && toprow) pred = x == 0 && leftcol ? 1 << (sizeof(T) * 8 - 1) : ptr[-1];
				else if (x == 0 && leftcol) pred = ptr[-stride];
				else pred = predict(s->Ss, ptr[-stride - 1], ptr[-stride], ptr[-1]);
				*ptr = (T)((pred & mask) + ((unsigned)dc << shift));
			}
		}
	}
	return LJ_OK;
}

template <typename T, int PREDICTOR> static inline int decode_unit(int count, unsigned mask, BitReader *gb, const ScanPlane *planes, int mb_x, int mb_y, int shift)
{
	for (int i = 0; i < count; i++) {
		const ScanPlane *q = planes + i;
		const ptrdiff_t stride = q->stride / sizeof(T);
		T *row = (T *)(q->data + q->stride * (q->v * mb_y)) + q->h * mb_x;
		for (int y = 0; y < q->v; y++, row += stride) {
			for (int x = 0; x < q->h; x++) {
				const int dc = decode_dc(gb, q->vlc);
				if (dc == NO_DIFFERENCE) return LJ_DAMAGED;
				if (q->h * mb_x + x >= q->width || q->v * mb_y + y >= q->height) continue;
				T *ptr = row + x;
				const int pred = predict(PREDICTOR, ptr[-stride - 1], ptr[-stride], ptr[-1]);
				*ptr = (T)((pred & mask) + ((unsigned)dc << shift));
			}
		}
	}
	return LJ_OK;
}

template <typename T, int PREDICTOR> static int decode_yuv_units(LosslessJpeg *s, const ScanPlane *planes)
{
	const int shift = s->Al + (int)sizeof(T) * 8 - s->bits;
	const unsigned mask = ((1u << s->bits) - 1) << shift;
	const int count = s->nb_components_sos;
	int resync_mb_x = 0, resync_mb_y = 0;
	BitReader gb = {};			// a local, which no store to the picture can alias
	s->restart_count = -1;
	for (int mb_y = 0; mb_y < s->mb_height; mb_y++) {
		for (int mb_x = 0; mb_x < s->mb_width; mb_x++) {
			const int restart = handle_restart(s);
			if (restart < 0) return restart;
			if (restart) {
				gb = s->gb;
				resync_mb_x = mb_x;
				resync_mb_y = mb_y;
			}
			if (bits_left(&gb) < 1) return LJ_DAMAGED;
			const int toprow = mb_y == resync_mb_y || (mb_y == resync_mb_y + 1 && mb_x < resync_mb_x);
			const int leftcol = !mb_x || (mb_y == resync_mb_y && mb_x == resync_mb_x);
			const int ret = toprow || leftcol ? decode_edge_unit<T>(s, &gb, planes, mb_x, mb_y, toprow, leftcol, shift)
				: decode_unit<T, PREDICTOR>(count, mask, &gb, planes, mb_x, mb_y, shift);
			if (ret < 0) return ret;
		}
	}
	return LJ_OK;
}

template <typename T> static int decode_yuv_scan(LosslessJpeg *s)
{
	ScanPlane planes[MAX_COMPONENTS];
	for (int i = 0; i < s->nb_components_sos; i++) {
		const int c = s->comp_index[i];
		planes[i].data = field_plane(s, c, &planes[i].stride);
		planes[i].h = s->h_scount[i];
		planes[i].v = s->v_scount[i];
		planes[i].width = s->picture.plane_width[c];
		planes[i].height = s->picture.plane_height[c] >> s->interlaced;
		planes[i].vlc = &s->dc[s->dc_index[i]];
	}
	switch (s->Ss) {
	case 0: return decode_yuv_units<T, 0>(s, planes);
	case 1: return decode_yuv_units<T, 1>(s, planes);
	case 2: return decode_yuv_units<T, 2>(s, planes);
	case 3: return decode_yuv_units<T, 3>(s, planes);
	case 4: return decode_yuv_units<T, 4>(s, planes);
	case 5: return decode_yuv_units<T, 5>(s, planes);
	case 6: return decode_yuv_units<T, 6>(s, planes);
	default: return decode_yuv_units<T, 7>(s, planes);
	}
}

// ---------------------------------------------------------------- JPEG-LS

static const uint8_t log2_run[41] = {
	0,  0,  0,  0,  1,  1,  1,  1,
	2,  2,  2,  2,  3,  3,  3,  3,
	4,  4,  5,  5,  6,  6,  7,  7,
	8,  9, 10, 11, 12, 13, 14, 15,
	16, 17, 18, 19, 20, 21, 22, 23,
	24,
};

static inline int iso_clip(int v, int vmin, int vmax) { return v > vmax || v < vmin ? vmin : v; }

// ff_jpegls_reset_coding_parameters: what LSE left out
static void reset_coding_parameters(JlsState *s)
{
	const int basic_t1 = 3, basic_t2 = 7, basic_t3 = 21;
	if (s->maxval == 0) s->maxval = (1 << s->bpp) - 1;
	if (s->maxval >= 128) {
		const int factor = (min_int(s->maxval, 4095) + 128) >> 8;
		if (s->T1 == 0) s->T1 = iso_clip(factor * (basic_t1 - 2) + 2 + 3 * s->near, s->near + 1, s->maxval);
		if (s->T2 == 0) s->T2 = iso_clip(factor * (basic_t2 - 3) + 3 + 5 * s->near, s->T1, s->maxval);
		if (s->T3 == 0) s->T3 = iso_clip(factor * (basic_t3 - 4) + 4 + 7 * s->near, s->T2, s->maxval);
	} else {
		const int factor = 256 / (s->maxval + 1);
		if (s->T1 == 0) s->T1 = iso_clip(max_int(2, basic_t1 / factor + 3 * s->near), s->near + 1, s->maxval);
		if (s->T2 == 0) s->T2 = iso_clip(max_int(3, basic_t2 / factor + 5 * s->near), s->T1, s->maxval);
		if (s->T3 == 0) s->T3 = iso_clip(max_int(4, basic_t3 / factor + 7 * s->near), s->T2, s->maxval);
	}
	if (s->reset == 0) s->reset = 64;
}

static void init_state(JlsState *s)
{
	s->twonear = s->near * 2 + 1;
	s->range = (s->maxval + s->twonear - 1) / s->twonear + 1;
	for (s->qbpp = 0; (1 << s->qbpp) < s->range; s->qbpp++);
	s->bpp = max_int(log2_floor(s->maxval) + 1, 2);
	s->limit = 2 * (s->bpp + max_int(s->bpp, 8)) - s->qbpp;
	for (int i = 0; i < 367; i++) {
		s->A[i] = max_int((s->range + 32) >> 6, 2);
		s->N[i] = 1;
	}
	memset(s->B, 0, sizeof(s->B));
	memset(s->C, 0, sizeof(s->C));
	memset(s->run_index, 0, sizeof(s->run_index));
}

static inline int quantize(const JlsState *s, int v)
{
	if (v == 0) return 0;
	if (v < 0) {
		if (v <= -s->T3) return -4;
		if (v <= -s->T2) return -3;
		if (v <= -s->T1) return -2;
		if (v < -s->near) return -1;
		return 0;
	}
	if (v <= s->near) return 0;
	if (v < s->T1) return 1;
	if (v < s->T2) return 2;
	if (v < s->T3) return 3;
	return 4;
}

static inline void downscale_state(JlsState *s, int Q)
{
	if (s->N[Q] == s->reset) {
		s->A[Q] >>= 1;
		s->B[Q] >>= 1;
		s->N[Q] >>= 1;
	}
	s->N[Q]++;
}

static inline int update_state_regular(JlsState *s, int Q, int err)
{
	if (abs_int(err) > 0xFFFF || abs_int(err) > INT32_MAX - s->A[Q]) return -0x10000;
	s->A[Q] += abs_int(err);
	err *= s->twonear;
	s->B[Q] += err;
	downscale_state(s, Q);
	if (s->B[Q] <= -s->N[Q]) {
		s->B[Q] = max_int(s->B[Q] + s->N[Q], 1 - s->N[Q]);
		if (s->C[Q] > -128) s->C[Q]--;
	} else if (s->B[Q] > 0) {
		s->B[Q] = min_int(s->B[Q] - s->N[Q], 0);
		if (s->C[Q] < 127) s->C[Q]++;
	}
	return err;
}

// get_ur_golomb_jpegls: -1 for a code longer than `limit`
static inline int get_golomb(BitReader *gb, int k, int limit, int esc_len)
{
	refill(gb);
	const uint32_t head = (uint32_t)(gb->cache >> 32);
	int zeros = __builtin_clz(head | 1);
	if (zeros < limit - 1 && head) {
		skip_bits(gb, zeros + 1);
		refill(gb);
		return (int)(((unsigned)zeros << k) + take_bits(gb, k));
	}
	for (zeros = 0; zeros < limit; zeros++) {
		refill(gb);
		if (gb->cache >> 63) break;
		skip_bits(gb, 1);
	}
	refill(gb);
	skip_bits(gb, 1);
	refill(gb);
	if (zeros < limit - 1) return (int)(((unsigned)zeros << k) + take_bits(gb, k));
	if (esc_len && zeros == limit - 1) return (int)take_bits(gb, esc_len) + 1;
	return -1;
}

// The Golomb parameter: the least k with N << k not below a.
static inline int golomb_k(int N, int a)
{
	int k = 0;
	while (k < 31 && ((unsigned)N << k) < (unsigned)a) k++;
	return k;
}

static inline int get_code_regular(BitReader *gb, JlsState *s, int Q)
{
	const int k = golomb_k(s->N[Q], s->A[Q]);
	int ret = get_golomb(gb, k, s->limit, s->qbpp);
	if (ret & 1) ret = -((ret + 1) >> 1);
	else ret >>= 1;
	// for NEAR = 0, k = 0 and 2 * B[Q] <= -N[Q] the mapping is reversed
	if (!s->near && !k && 2 * s->B[Q] <= -s->N[Q]) ret = -(ret + 1);
	return update_state_regular(s, Q, ret);
}

static inline int get_code_runterm(BitReader *gb, JlsState *s, int RItype, int limit_add)
{
	const int Q = 365 + RItype;
	const int k = golomb_k(s->N[Q], s->A[Q] + (RItype ? s->N[Q] >> 1 : 0));
	int ret = get_golomb(gb, k, s->limit - limit_add - 1, s->qbpp);
	if (ret < 0) return -0x10000;
	const int map = !k && (RItype || ret) && 2 * s->B[Q] < s->N[Q];
	ret += RItype + map;
	if (ret & 1) {
		ret = map - ((ret + 1) >> 1);
		s->B[Q]++;
	} else {
		ret >>= 1;
	}
	if (abs_int(ret) > 0xFFFF) return -0x10000;
	s->A[Q] += abs_int(ret) - RItype;
	ret *= s->twonear;
	downscale_state(s, Q);
	return ret;
}

// ls_decode_line: every stride-th sample of the w at dst
template <typename T> static inline int decode_line_from(JlsState *state, BitReader *gb, const T *last, T *dst, int last2, int w, int stride, int comp)
{
	const int near = state->near;
	int *const run_index = &state->run_index[comp];
	int x = 0;
	while (x < w) {
		int err, pred;
		if (bits_left(gb) <= 0) return LJ_DAMAGED;
		const int Ra = x ? dst[x - stride] : last[x];
		int Rb = last[x];
		const int Rc = x ? last[x - stride] : last2;
		const int Rd = x >= w - stride ? last[x] : last[x + stride];
		const int D0 = Rd - Rb, D1 = Rb - Rc, D2 = Rc - Ra;
		if (abs_int(D0) <= near && abs_int(D1) <= near && abs_int(D2) <= near) {
			// run mode: full runs, then the rest of one
			int r;
			for (;;) {
				refill(gb);
				if (!take_bits(gb, 1)) break;
				r = 1 << log2_run[*run_index];
				const int is_whole = (int64_t)x + (int64_t)r * stride <= w;
				if (!is_whole) r = (w - x) / stride;
				for (int i = 0; i < r; i++, x += stride) dst[x] = Ra;
				if (!is_whole) return LJ_OK;
				if (*run_index < 31) ++*run_index;
				if (x + stride > w) return LJ_OK;
			}
			r = log2_run[*run_index];
			if (r) {
				refill(gb);
				r = take_bits(gb, r);
			}
			if ((int64_t)x + (int64_t)r * stride > w) r = (w - x) / stride;
			for (int i = 0; i < r; i++, x += stride) dst[x] = Ra;
			if (x >= w) return LJ_DAMAGED;		// a run past the row's end
			Rb = last[x];
			const int RItype = abs_int(Ra - Rb) <= near ? 1 : 0;
			err = get_code_runterm(gb, state, RItype, log2_run[*run_index]);
			if (*run_index) --*run_index;
			if (near && RItype) pred = Ra + err;
			else pred = Rb < Ra ? Rb - err : Rb + err;
		} else {
			int context = quantize(state, D0) * 81 + quantize(state, D1) * 9 + quantize(state, D2);
			const int gradient = Ra + Rb - Rc;		// the median of Ra, Rb and this
			pred = max_int(min_int(Ra, Rb), min_int(max_int(Ra, Rb), gradient));
			if (context < 0) {
				context = -context;
				pred = clip(pred - state->C[context], 0, state->maxval);
				err = -get_code_regular(gb, state, context);
			} else {
				pred = clip(pred + state->C[context], 0, state->maxval);
				err = get_code_regular(gb, state, context);
			}
			pred += err;
		}
		if (near) {
			if (pred < -near) pred += state->range * state->twonear;
			else if (pred > state->maxval + near) pred -= state->range * state->twonear;
			pred = clip(pred, 0, state->maxval);
		}
		dst[x] = (T)(pred & state->maxval);
		x += stride;
	}
	return LJ_OK;
}

// The reader in a local, which no store to the picture can alias.
template <typename T> static int decode_line(JlsState *state, BitReader *from, const T *last, T *dst, int last2, int w, int stride, int comp)
{
	BitReader gb = *from;
	const int ret = stride == 1 ? decode_line_from<T>(state, &gb, last, dst, last2, w, 1, comp) : decode_line_from<T>(state, &gb, last, dst, last2, w, 3, comp);
	*from = gb;
	return ret;
}

// The color transforms of Hewlett-Packard's encoder, undone.
static void undo_xfrm(int xfrm, uint8_t *src, int width)
{
	for (int i = 0; i < width; i++, src += 3) {
		if (xfrm == 1) {
			src[0] += src[1] + 128;
			src[2] += src[1] + 128;
		} else if (xfrm == 2) {
			src[0] += src[1] + 128;
			src[2] += ((src[0] + src[1]) >> 1) + 128;
		} else if (xfrm == 3) {
			const int g = src[0] - ((src[2] + src[1]) >> 2) + 64;
			src[0] = src[2] + g + 128;
			src[2] = src[1] + g + 128;
			src[1] = g;
		} else if (xfrm == 4) {
			const int r = src[0] - ((359 * (src[2] - 128) + 490) >> 8);
			const int g = src[0] - ((88 * (src[1] - 128) - 183 * (src[2] - 128) + 30) >> 8);
			const int b = src[0] + ((454 * (src[1] - 128) + 574) >> 8);
			src[0] = clip(r, 0, 255);
			src[1] = clip(g, 0, 255);
			src[2] = clip(b, 0, 255);
		}
	}
}

// ff_jpegls_decode_picture: planes one scan each (interleave mode 0) or the components of a row after each other (1)
template <typename T> static int decode_ls_scan(LosslessJpeg *s)
{
	JlsState *state = &s->jls;
	const int stride = s->nb_components > 1 ? 3 : 1, width = s->width * stride;
	const int is_line_interleaved = s->Se == 1 && stride == 3;
	size_t row_bytes;
	uint8_t *const first = field_plane(s, 0, &row_bytes);

	// One scan a component at the most, twice that for files that are odd: a damaged one could hold thousands of them.
	if (s->ls_decoded_height > (s->height << s->interlaced) * 2LL * MAX_COMPONENTS) return LJ_INVALID;
	if (s->Se > 1) return LJ_UNSUPPORTED;

	state->near = s->Ss;
	state->bpp = max_int(s->bits, 2);
	state->maxval = s->maxval;
	state->T1 = s->t1;
	state->T2 = s->t2;
	state->T3 = s->t3;
	state->reset = s->reset;
	reset_coding_parameters(state);
	const int shift = s->Al + (int)sizeof(T) * 8 - s->bits;
	if (state->maxval >= 1 << state->bpp || state->T1 > state->T2 || state->T2 > state->T3 || state->T3 > state->maxval ||
		state->reset > max_int(255, state->maxval) || shift >= 16) {
		return LJ_DAMAGED;
	}
	if (!is_line_interleaved && s->cur_scan > s->nb_components) return LJ_DAMAGED;
	if (!ensure((void **)&s->line, &s->line_capacity, (uint64_t)width * sizeof(uint16_t))) return LJ_NO_MEMORY;
	memset(s->line, 0, (size_t)width * sizeof(uint16_t));
	const T *const zero = (const T *)s->line;

	const int off = is_line_interleaved ? 0 : s->cur_scan - 1, lines = is_line_interleaved ? stride : 1;
	const T *last = zero;
	uint8_t *row = first;
	int above_left[3] = {0, 0, 0};
	int ret = LJ_OK, y = 0;
	s->restart_count = -1;
	for (; y < s->height; y++) {
		const int restart = handle_restart(s);
		if (restart < 0) return restart;
		if (restart) {
			init_state(state);
			memset(above_left, 0, sizeof(above_left));
			last = zero;
		}
		T *cur = (T *)row + off;
		for (int j = 0; j < lines && ret == LJ_OK; j++) {
			ret = decode_line<T>(state, &s->gb, last + j, cur + j, above_left[j], width, stride, off + j);
			above_left[j] = last[j];
		}
		if (ret < 0) break;
		last = cur;
		row += row_bytes;
	}
	s->ls_decoded_height += y;

	row = first;
	for (int i = 0; i < y; i++, row += row_bytes) {
		if (s->xfrm && sizeof(T) == 1 && (is_line_interleaved || off == 2)) undo_xfrm(s->xfrm, row, s->width);
		if (shift) {
			for (int x = off; x < width; x += is_line_interleaved ? 1 : stride) ((T *)row)[x] <<= shift;
		}
	}
	return ret;
}

static int decode_lse(LosslessJpeg *s, const uint8_t *p, int len)
{
	if (len < 1) return LJ_INVALID;
	const int id = p[0];
	if (id == 1) {
		if (len < 11) return LJ_INVALID;
		s->maxval = rb16(p + 1);
		s->t1 = rb16(p + 3);
		s->t2 = rb16(p + 5);
		s->t3 = rb16(p + 7);
		s->reset = rb16(p + 9);
		return LJ_OK;
	}
	if (id == 4) return LJ_UNSUPPORTED;	// a picture of more than 65535 a side
	if (id != 2 && id != 3) return LJ_INVALID;
	if (id == 2) s->palette_index = 0;
	if (len < 3) return LJ_INVALID;
	const int wt = p[2];
	int maxtab = s->maxval ? s->maxval : 255;
	if (wt < 1 || wt > MAX_COMPONENTS || maxtab >= 256) return LJ_UNSUPPORTED;
	Picture *pic = &s->picture;
	if (!s->got_picture || pic->kind != KIND_GRAY || pic->sample_bytes != 1) return LJ_OK;
	int shift = 0;
	if (s->bits < 8) {
		maxtab = min_int(maxtab, (1 << s->bits) - 1);
		shift = 8 - s->bits;
	}
	pic->has_palette = 1;
	pic->palette_alpha = wt == 4;
	p += 3;
	for (len -= 3; len >= wt && s->palette_index <= maxtab; len -= wt) {
		uint32_t color = wt < 4 ? 0xFF000000 : 0;
		for (int j = 0; j < wt; j++) color |= (uint32_t)*p++ << (8 * (wt - j - 1));
		pic->palette[(uint8_t)(s->palette_index++ << shift)] = color;
	}
	return LJ_OK;
}

// ---------------------------------------------------------------- markers

// The picture for the frame that decode_sof has read, neutral.
static int alloc_picture(LosslessJpeg *s, int kind)
{
	Picture *p = &s->picture;
	const int sample_bytes = s->bits > 8 && !s->rct && !s->pegasus_rct ? 2 : 1, planes = kind == KIND_RGB ? 1 : s->nb_components;
	const int units_x = (s->width + s->h_max - 1) / s->h_max, units_y = (s->height + s->v_max - 1) / s->v_max;
	uint64_t offset[MAX_COMPONENTS], total = 0;

	memset(p->plane, 0, sizeof(p->plane));
	memset(p->stride, 0, sizeof(p->stride));
	for (int i = 0; i < planes; i++) {
		p->plane_width[i] = kind == KIND_RGB ? s->width * s->nb_components : units_x * s->h_count[i];
		p->plane_height[i] = (kind == KIND_RGB ? s->height : units_y * s->v_count[i]) << s->interlaced;
		p->stride[i] = (size_t)p->plane_width[i] * sample_bytes;
		offset[i] = total;
		total += (uint64_t)p->stride[i] * p->plane_height[i];
	}
	if (!ensure((void **)&p->data, &p->capacity, total)) return LJ_NO_MEMORY;
	for (int i = 0; i < planes; i++) {
		p->plane[i] = p->data + offset[i];
		const size_t count = (size_t)p->plane_width[i] * p->plane_height[i];
		const int value = kind != KIND_YCBCR || i == 0 ? 0 : i == 3 ? 0xff : 0x80;
		if (sample_bytes == 1 || value != 0x80) memset(p->plane[i], value, count * sample_bytes);
		else for (size_t j = 0; j < count; j++) ((uint16_t *)p->plane[i])[j] = 0x8000;
	}
	p->width = s->width;
	p->height = s->height << s->interlaced;
	p->kind = kind;
	p->nb_components = s->nb_components;
	p->bits = s->rct || s->pegasus_rct ? 8 : s->bits;
	p->sample_bytes = sample_bytes;
	p->shift = kind == KIND_RGB && !s->ls ? 0 : sample_bytes * 8 - p->bits;
	p->has_palette = 0;
	memset(p->palette, 0, sizeof(p->palette));
	return LJ_OK;
}

// The kind of picture that ff_mjpeg_decode_sof makes of the components and their sampling factors, or -1. Those whose planes
// it stretches afterwards are left out: no encoder of lossless JPEG is known to write them.
static int settle_format(LosslessJpeg *s)
{
	Picture *p = &s->picture;
	const int n = s->nb_components, *h = s->h_count, *v = s->v_count;
	p->chroma_h_shift = p->chroma_v_shift = 0;
	if (n == 1) return h[0] <= 4 && v[0] <= 4 && !s->pegasus_rct ? KIND_GRAY : -1;
	if (n == 2 || (n == 4 && (s->ls || s->pegasus_rct))) return -1;
	if (s->h_max == 1 && s->v_max == 1) return KIND_RGB;
	if (s->pegasus_rct || h[1] != h[2] || v[1] != v[2] || h[1] > 2 || v[1] > 2 || v[0] > 2) return -1;
	const int hs = h[0] == h[1] ? 0 : h[1] != 1 ? -1 : h[0] == 2 ? 1 : h[0] == 4 ? 2 : -1;
	const int vs = v[0] == v[1] ? 0 : v[1] == 1 ? 1 : -1;
	if (hs < 0 || vs < 0) return -1;
	p->chroma_h_shift = hs;
	p->chroma_v_shift = vs;
	if (n == 4) {
		const int is_cmyk = s->component_id[0] == 'C' && s->component_id[1] == 'M' && s->component_id[2] == 'Y' && s->component_id[3] == 'K';
		const int is_adobe = is_cmyk || s->adobe_transform == 0 || s->adobe_transform == 2;		// inks, or colors multiplied by the fourth
		return h[3] == h[0] && v[3] == v[0] && hs == vs && !(is_adobe && s->bits <= 8) ? KIND_YCBCR : -1;
	}
	const int is_named_rgb = s->component_id[0] == 'R' && s->component_id[1] == 'G' && s->component_id[2] == 'B';
	if (!hs && !vs) return is_named_rgb || s->adobe_transform == 0 ? KIND_RGB_PLANES : KIND_YCBCR;
	if (hs == 2 && vs) return -1;
	if (is_named_rgb && hs + vs == 1) return -1;
	return s->bits > 8 && (hs == 2 || !hs) ? -1 : KIND_YCBCR;
}

static int decode_sof(LosslessJpeg *s, const uint8_t *p, int len, int packet_size)
{
	if (len < 6) return LJ_INVALID;
	const int bits = p[0], height = rb16(p + 1), width = rb16(p + 3), n = p[5];
	if (bits < 1 || bits > 16 || !width || !height || n < 1 || n > MAX_COMPONENTS || len != 6 + 3 * n) return LJ_INVALID;
	const int is_second_field = s->interlaced && s->field == 1;
	if (is_second_field && (width != s->width || abs_int(height - s->height) > 1 || n != s->nb_components || bits != s->bits)) return LJ_INVALID;

	s->cur_scan = 0;
	s->bits = s->pegasus_rct ? 9 : bits;
	s->width = width;
	if (!is_second_field) s->height = height;
	s->nb_components = n;
	s->h_max = s->v_max = 1;
	int h_count[MAX_COMPONENTS] = {0}, v_count[MAX_COMPONENTS] = {0};
	for (int i = 0; i < n; i++) {
		const uint8_t *q = p + 6 + 3 * i;
		s->component_id[i] = q[0];
		h_count[i] = q[1] >> 4;
		v_count[i] = q[1] & 15;
		if (!h_count[i] || !v_count[i]) return LJ_INVALID;
		s->h_max = max_int(s->h_max, h_count[i]);
		s->v_max = max_int(s->v_max, v_count[i]);
	}
	s->rct = bits == 9 && !s->pegasus_rct && !s->ls && n >= 3 && s->h_max == 1 && s->v_max == 1;
	if (is_second_field && (memcmp(h_count, s->h_count, sizeof(h_count)) || memcmp(v_count, s->v_count, sizeof(v_count)))) return LJ_INVALID;
	memcpy(s->h_count, h_count, sizeof(h_count));
	memcpy(s->v_count, v_count, sizeof(v_count));

	if (s->ls) {
		if ((bits > 8 && n > 1) || s->h_max > 1 || s->v_max > 1) return LJ_UNSUPPORTED;
		// a row takes a bit or more
		if ((int64_t)height * n > packet_size * 8LL) return LJ_INVALID;
	} else if (((width + 7) / 8) * (int64_t)((height + 7) / 8) > packet_size * 4LL) {
		return LJ_INVALID;
	}
	if (is_second_field) return LJ_OK;
	s->has_picture = 0;		// the one before: its format is overwritten from here on
	const int kind = settle_format(s);
	if (kind < 0) return LJ_UNSUPPORTED;
	s->interlaced = height < s->container_height * 3 / 4;
	return alloc_picture(s, kind);
}

static int decode_sos(LosslessJpeg *s, const uint8_t *p, int len)
{
	if (len < 1) return LJ_INVALID;
	const int n = p[0];
	if (n < 1 || n > MAX_COMPONENTS || len != 4 + 2 * n) return LJ_INVALID;
	s->nb_components_sos = n;
	for (int i = 0; i < n; i++) {
		int index = 0;
		while (index < s->nb_components && s->component_id[index] != p[1 + 2 * i]) index++;
		if (index == s->nb_components) return LJ_DAMAGED;
		s->comp_index[i] = index;
		s->h_scount[i] = s->h_count[index];
		s->v_scount[i] = s->v_count[index];
		s->dc_index[i] = p[2 + 2 * i] >> 4;
		if (!s->ls && (s->dc_index[i] >= 4 || !s->dc[s->dc_index[i]].is_set)) return LJ_DAMAGED;
	}
	p += 1 + 2 * n;
	s->Ss = p[0];		// lossless JPEG: the predictor; JPEG-LS: NEAR
	s->Se = p[1];		// JPEG-LS: the interleave mode
	s->Al = p[2] & 15;
	s->has_picture = 1;
	if (s->ls) return s->bits <= 8 ? decode_ls_scan<uint8_t>(s) : decode_ls_scan<uint16_t>(s);

	if (n > 1) {
		s->mb_width = (s->width + s->h_max - 1) / s->h_max;
		s->mb_height = (s->height + s->v_max - 1) / s->v_max;
	} else {
		const int h = s->h_max / s->h_scount[0], v = s->v_max / s->v_scount[0];
		s->mb_width = (s->width + h - 1) / h;
		s->mb_height = (s->height + v - 1) / v;
		s->h_scount[0] = s->v_scount[0] = 1;
	}
	if (s->picture.kind == KIND_RGB) return s->picture.sample_bytes == 1 ? decode_rgb_scan<uint8_t>(s) : decode_rgb_scan<uint16_t>(s);
	return s->bits <= 8 ? decode_yuv_scan<uint8_t>(s) : decode_yuv_scan<uint16_t>(s);
}

static void decode_app(LosslessJpeg *s, const uint8_t *p, int len)
{
	if (len < 5) return;
	const uint32_t id = rb32(p);
	if (id == rb32((const uint8_t *)"mrfx")) {
		s->xfrm = p[4];
	} else if (id == rb32((const uint8_t *)"Adob") && len >= 12 && p[4] == 'e' && memcmp(p + 4, "e_CM", 4)) {
		s->adobe_transform = p[11];
	} else if (id == rb32((const uint8_t *)"LJIF") && len >= 13 && !s->got_picture) {
		s->pegasus_rct = p[12] == 2;
	}
}

static void decode_com(LosslessJpeg *s, const uint8_t *p, int len)
{
	if (len >= 13 && !memcmp(p, "AVID", 4)) {
		if (p[12] == 1) s->interlace_polarity = 1;		// NTSC: the bottom field first
	} else if ((len == 9 || (len == 10 && (p[9] == 0 || p[9] == '\n'))) && !memcmp(p, "CS=ITU601", 9)) {
		s->cs_itu601 = 1;
	} else if ((len >= 32 && !memcmp(p, "Intel(R) JPEG Library, version 1", 32)) || (len >= 20 && !memcmp(p, "Metasoft MJPEG Codec", 20))) {
		s->flipped = 1;
	}
}

static void begin_packet(LosslessJpeg *s)
{
	static const uint8_t dc_luminance[16] = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
	static const uint8_t dc_chrominance[16] = {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
	static const uint8_t dc_values[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
	build_vlc(&s->dc[0], dc_luminance, dc_values);
	build_vlc(&s->dc[1], dc_chrominance, dc_values);
	s->dc[2].is_set = s->dc[3].is_set = 0;
	s->restart_interval = 0;
	s->xfrm = s->pegasus_rct = s->cs_itu601 = s->flipped = s->interlace_polarity = 0;
	s->adobe_transform = -1;
	s->maxval = s->t1 = s->t2 = s->t3 = s->reset = s->palette_index = 0;
	s->ls_decoded_height = 0;
	s->ls = s->interlaced = s->field = s->got_picture = s->cur_scan = 0;
}

// ff_mjpeg_decode_frame_from_buf. What a damaged scan gave stays; the first error is returned when the picture is over.
static int decode_packet(LosslessJpeg *s, int size)
{
	int result = LJ_OK, ret;
	s->ptr = s->input;
	s->end = s->input + size;
	memset(s->input + size, 0, PADDING);
	begin_packet(s);
	while (s->ptr < s->end) {
		const uint8_t *ff = (const uint8_t *)memchr(s->ptr, 0xff, s->end - s->ptr);
		if (!ff) break;
		while (ff < s->end && *ff == 0xff) ff++;
		if (ff >= s->end) break;
		const int marker = *ff++;
		s->ptr = ff;
		if (marker < SOF0 || marker == 0xff || (marker >= RST0 && marker <= RST7)) continue;
		if (marker == SOI) {
			s->restart_interval = 0;
			continue;
		}
		if (marker == EOI) {
			if (!s->got_picture) continue;
			if (s->interlaced && s->field == 0) {
				s->field = 1;
				s->cur_scan = 0;
				s->got_picture = 0;
				continue;
			}
			break;
		}
		if (s->end - s->ptr < 2) return LJ_INVALID;
		const int len = rb16(s->ptr) - 2;
		const uint8_t *const segment = s->ptr + 2;
		if (len < 0 || s->end - segment < len) {
			if (s->cur_scan) result = result ? result : LJ_DAMAGED;
			else result = LJ_INVALID;
			break;
		}
		s->ptr = segment + len;
		if (marker >= APP0 && marker < APP0 + 16) {
			decode_app(s, segment, len);
		} else if (marker == COM) {
			decode_com(s, segment, len);
		} else if (marker == DHT) {
			if (decode_dht(s, segment, len) < 0) result = LJ_DAMAGED;
		} else if (marker == DRI) {
			if (len != 2) result = LJ_DAMAGED;
			else s->restart_interval = rb16(segment);
		} else if (marker == LSE) {
			if ((ret = decode_lse(s, segment, len)) == LJ_UNSUPPORTED) return ret;
			if (ret < 0) result = LJ_DAMAGED;
		} else if (marker == SOF3 || marker == SOF55) {
			if (s->got_picture) {		// a second picture without an end of the first
				result = LJ_DAMAGED;
				break;
			}
			s->ls = marker == SOF55;
			if ((ret = decode_sof(s, segment, len, size)) < 0) {
				if (s->field == 0) return ret;
				result = LJ_DAMAGED;
				break;
			}
			s->got_picture = 1;
		} else if (marker >= SOF0 && marker <= SOF15) {
			return LJ_UNSUPPORTED;
		} else if (marker == SOS && s->got_picture) {
			s->cur_scan++;
			ret = decode_sos(s, segment, len);
			if (ret == LJ_NO_MEMORY || ret == LJ_UNSUPPORTED) {
				s->has_picture = 0;
				return ret;
			}
			if (ret < 0) result = LJ_DAMAGED;
		}
	}
	if (!s->has_picture || (!s->cur_scan && s->field == 0)) return LJ_INVALID;
	s->picture.flipped = s->flipped && s->picture.kind != KIND_RGB;
	s->picture.studio_range = s->cs_itu601;
	// the second field is missing
	if (s->interlaced && !(s->field == 1 && s->cur_scan)) return LJ_DAMAGED;
	return result;
}

// ---------------------------------------------------------------- output

static int output_format(const Picture *p)
{
	const int is16 = p->sample_bytes == 2;
	if (p->has_palette) return OUT_RGBA8;
	if (p->kind == KIND_GRAY) return is16 ? OUT_GRAY16 : OUT_GRAY8;
	if (p->kind != KIND_YCBCR) return is16 ? OUT_RGBA16 : OUT_RGBA8;
	if (is16 || p->nb_components == 4) return OUT_RGBA16;
	if (!p->chroma_h_shift) return OUT_YCBCR444;		// 4:4:0 has its chroma rows doubled
	return p->chroma_v_shift ? OUT_YCBCR420 : OUT_YCBCR422;		// 4:1:1 has its chroma columns doubled
}

// Row y of the shown picture in a plane with `rows` of them.
static inline const uint8_t *shown_row(const Picture *p, int plane, int y, int rows)
{
	return p->plane[plane] + (size_t)(p->flipped ? rows - 1 - y : y) * p->stride[plane];
}

// Y, then interleaved Cb and Cr; 4:4:4 is Y, Cb, Cr, 255 a pixel.
template <int FORMAT> static void pack_ycbcr8(const Picture *p, uint8_t *out)
{
	const int w = p->width, h = p->height, hs = p->chroma_h_shift, vs = p->chroma_v_shift, chroma_rows = ceil_shift(h, vs);
	if (FORMAT == OUT_YCBCR444) {
		for (int y = 0; y < h; y++) {
			const uint8_t *Y = shown_row(p, 0, y, h);
			const uint8_t *U = shown_row(p, 1, y >> vs, chroma_rows), *V = shown_row(p, 2, y >> vs, chroma_rows);
			for (int x = 0; x < w; x++, out += 4) {
				out[0] = Y[x];
				out[1] = U[x];
				out[2] = V[x];
				out[3] = 255;
			}
		}
		return;
	}
	for (int y = 0; y < h; y++, out += w) memcpy(out, shown_row(p, 0, y, h), w);
	const int cw = ceil_shift(w, 1), doubled = hs - 1;
	for (int y = 0; y < chroma_rows; y++) {
		const uint8_t *U = shown_row(p, 1, y, chroma_rows), *V = shown_row(p, 2, y, chroma_rows);
		for (int x = 0; x < cw; x++, out += 2) {
			out[0] = U[x >> doubled];
			out[1] = V[x >> doubled];
		}
	}
}

// A sample of `max` at the most in the whole range of T, to the nearest.
template <typename T> static inline T widen(uint32_t v, uint32_t max)
{
	const uint32_t full = (T)~0;
	return max == full ? (T)v : (T)((v * full + max / 2) / max);
}

template <typename T> static void widen_row(const Picture *p, const T *src, int step, T *out, int out_step)
{
	const int w = p->width, shift = p->shift;
	const uint32_t max = (1u << p->bits) - 1;
	for (int x = 0; x < w; x++) out[x * out_step] = widen<T>((src[x * step] >> shift) & max, max);
}

static void pack_gray(const Picture *p, uint8_t *out, int is16)
{
	const int w = p->width, h = p->height;
	for (int y = 0; y < h; y++) {
		const uint8_t *src = shown_row(p, 0, y, h);
		if (is16) widen_row<uint16_t>(p, (const uint16_t *)src, 1, (uint16_t *)out + (size_t)y * w, 1);
		else widen_row<uint8_t>(p, src, 1, out + (size_t)y * w, 1);
	}
}

static void pack_palette(const Picture *p, uint8_t *out)
{
	for (int y = 0; y < p->height; y++) {
		const uint8_t *src = shown_row(p, 0, y, p->height);
		for (int x = 0; x < p->width; x++, out += 4) {
			const uint32_t color = p->palette[src[x]];
			out[0] = color >> 16;
			out[1] = color >> 8;
			out[2] = color;
			out[3] = color >> 24;
		}
	}
}

template <typename T> static void pack_rgb_rows(const Picture *p, T *out)
{
	const int w = p->width, h = p->height, n = p->nb_components, is_packed = p->kind == KIND_RGB;
	for (int y = 0; y < h; y++, out += (size_t)w * 4) {
		for (int c = 0; c < n; c++) {
			const T *src = (const T *)shown_row(p, is_packed ? 0 : c, y, h);
			widen_row<T>(p, is_packed ? src + c : src, is_packed ? n : 1, out + c, 4);
		}
		if (n == 3) for (int x = 0; x < w; x++) out[x * 4 + 3] = (T)~0;
	}
}

static void pack_rgb(const Picture *p, uint8_t *out, int is16)
{
	if (is16) pack_rgb_rows<uint16_t>(p, (uint16_t *)out);
	else pack_rgb_rows<uint8_t>(p, out);
}

// One row of a chroma plane at the picture's own size: JPEG's chroma lies in the middle of its luma samples; linear between.
static void upsample_row(const Picture *p, int plane, int y, float *out)
{
	const int hs = p->chroma_h_shift, vs = p->chroma_v_shift, w = p->width, shift = p->shift;
	const int cw = ceil_shift(w, hs), rows = ceil_shift(p->height, vs);
	const float at_y = max_int(0, 2 * y + 1 - (1 << vs)) / (float)(2 << vs);
	const int r0 = (int)at_y, r1 = min_int(r0 + 1, rows - 1);
	const float ty = at_y - r0;
	const uint8_t *p0 = shown_row(p, plane, r0, rows), *p1 = shown_row(p, plane, r1, rows);
	const int is16 = p->sample_bytes == 2;
	for (int x = 0; x < w; x++) {
		const float at_x = max_int(0, 2 * x + 1 - (1 << hs)) / (float)(2 << hs);
		const int c0 = (int)at_x, c1 = min_int(c0 + 1, cw - 1);
		const float tx = at_x - c0;
		float a, b, c, d;
		if (is16) {
			const uint16_t *q0 = (const uint16_t *)p0, *q1 = (const uint16_t *)p1;
			a = q0[c0] >> shift, b = q0[c1] >> shift, c = q1[c0] >> shift, d = q1[c1] >> shift;
		} else {
			a = p0[c0], b = p0[c1], c = p1[c0], d = p1[c1];
		}
		const float upper = a + (b - a) * tx, lower = c + (d - c) * tx;
		out[x] = upper + (lower - upper) * ty;
	}
}

static int pack_from_ycbcr(const Picture *p, uint16_t *out, float kr, float kb, int full_range)
{
	const int w = p->width, h = p->height, is16 = p->sample_bytes == 2, shift = is16 ? p->shift : 0;
	const int bits = max_int(p->bits, 8);
	float *chroma = (float *)malloc((size_t)w * 2 * sizeof(float));
	if (!chroma) return LJ_NO_MEMORY;
	float *const u = chroma, *const v = chroma + w;

	const float kg = 1.0f - kr - kb, unit = (float)(1 << (bits - 8)), max = (float)((1 << bits) - 1);
	const float y_off = full_range ? 0.0f : 16.0f * unit, y_scale = full_range ? 1.0f / max : 1.0f / (219.0f * unit);
	const float c_off = 128.0f * unit, c_scale = full_range ? 1.0f / max : 1.0f / (224.0f * unit);
	const float cr_to_r = 2.0f * (1.0f - kr), cb_to_b = 2.0f * (1.0f - kb);
	const float cr_to_g = -cr_to_r * kr / kg, cb_to_g = -cb_to_b * kb / kg;
	auto quantized = [](float x) { return (uint16_t)((x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x) * 65535.0f + 0.5f); };

	for (int y = 0; y < h; y++) {
		const uint8_t *Y = shown_row(p, 0, y, h), *A = p->nb_components == 4 ? shown_row(p, 3, y, h) : nullptr;
		upsample_row(p, 1, y, u);
		upsample_row(p, 2, y, v);
		for (int x = 0; x < w; x++, out += 4) {
			const float l = ((is16 ? ((const uint16_t *)Y)[x] >> shift : Y[x]) - y_off) * y_scale;
			const float cb = (u[x] - c_off) * c_scale, cr = (v[x] - c_off) * c_scale;
			out[0] = quantized(l + cr_to_r * cr);
			out[1] = quantized(l + cb_to_g * cb + cr_to_g * cr);
			out[2] = quantized(l + cb_to_b * cb);
			out[3] = A ? quantized((is16 ? ((const uint16_t *)A)[x] >> shift : A[x]) / max) : 65535;
		}
	}
	free(chroma);
	return LJ_OK;
}
