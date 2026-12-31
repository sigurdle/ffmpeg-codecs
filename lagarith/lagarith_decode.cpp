/*
 * Lagarith lossless decoder
 * Copyright (c) 2009 Nathan Caldwell <saintdev (at) gmail.com>
 * Copyright (c) 2009 David Conrad
 *
 * Ported from FFmpeg (release/8.1): libavcodec/lagarith.c, lagarithrac.c, lagarithrac.h and the C functions of
 * lossless_videodsp.c they call.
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
 * Different from FFmpeg:
 *   - A plane that breaks off keeps the rows before the break, and the frame is returned as damaged; FFmpeg drops it.
 *   - A zero run left over at the end of a plane is dropped; FFmpeg carries it into the next plane or frame.
 *   - A solid gray frame has alpha only where the stream states 32 bits; FFmpeg gives it one at any depth but 24.
 *   - Planes are tight, so a plane narrower than the 4:2:2 predictor's head is clipped to its width.
 *
 * FFmpeg decodes neither raw frames (type 1), the RGB coding from before version 1.1.0 (type 7), nor reduced
 * resolution (type 11), and neither does this.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <emscripten.h>

// The input buffer must have this many zero bytes behind the frame. lagarith_decode_core.js has the same number.
#define INPUT_PADDING 16

enum FrameType {
	FRAME_RAW = 1,
	FRAME_U_RGB24 = 2,
	FRAME_ARITH_YUY2 = 3,
	FRAME_ARITH_RGB24 = 4,
	FRAME_SOLID_GRAY = 5,
	FRAME_SOLID_COLOR = 6,
	FRAME_OLD_ARITH_RGB = 7,
	FRAME_ARITH_RGBA = 8,
	FRAME_SOLID_RGBA = 9,
	FRAME_ARITH_YV12 = 10,
	FRAME_REDUCED_RES = 11,
};

// What the last frame holds, and lag_decode's results. lagarith_decode_core.js has the same numbers.
enum { FMT_NONE = -1, FMT_YCBCR420 = 0, FMT_YCBCR422 = 1, FMT_RGB = 2, FMT_RGBA = 3 };
enum { DECODED = 0, DECODED_DAMAGED = 1, ERR_DAMAGED = -1, ERR_UNSUPPORTED = -2 };

struct Lagarith {
	int width, height;
	int bits;		// of a pixel, as the container states them
	int format;		// FMT_*
	int solid;		// the frame is one color
	int zeros;		// number of consecutive zero bytes encountered
	int zeros_rem;	// number of zero bytes remaining to output
	uint8_t *planes;	// Y, Cb, Cr or R, G, B, A, tight, one behind the other
	uint8_t *out;
};

static int decode_frame(Lagarith *l, const uint8_t *buf, uint32_t size);
static void output_rgba(const Lagarith *l);
static int output_ycbcr(const Lagarith *l, int chroma_format);

extern "C" {

EMSCRIPTEN_KEEPALIVE Lagarith *lag_open(int width, int height, int bits)
{
	if (width <= 0 || height <= 0) {
		return nullptr;
	}
	const uint64_t bytes = (uint64_t)width * height * 4;
	if (bytes > 0x7fffffff) {
		return nullptr;
	}
	Lagarith *l = (Lagarith *)calloc(1, sizeof(Lagarith));
	if (!l) {
		return nullptr;
	}
	l->width = width;
	l->height = height;
	l->bits = bits;
	l->format = FMT_NONE;
	l->planes = (uint8_t *)malloc(bytes);
	l->out = (uint8_t *)malloc(bytes);
	if (!l->planes || !l->out) {
		free(l->planes);
		free(l->out);
		free(l);
		return nullptr;
	}
	return l;
}

EMSCRIPTEN_KEEPALIVE void lag_close(Lagarith *l)
{
	free(l->planes);
	free(l->out);
	free(l);
}

// Decodes one frame of `size` bytes, INPUT_PADDING zero bytes behind it. Below 0 the frame before stays.
EMSCRIPTEN_KEEPALIVE int lag_decode(Lagarith *l, const uint8_t *buf, uint32_t size)
{
	return size ? decode_frame(l, buf, size) : ERR_DAMAGED;
}

EMSCRIPTEN_KEEPALIVE int lag_format(const Lagarith *l) { return l->format; }

// The frame as RGBA. Null before the first one.
EMSCRIPTEN_KEEPALIVE const uint8_t *lag_rgba(Lagarith *l)
{
	if (l->format == FMT_NONE) {
		return nullptr;
	}
	output_rgba(l);
	return l->out;
}

// The frame as Y, then Cb and Cr interleaved, in its own sampling; a solid RGB frame in chroma_format. Null for any other RGB.
EMSCRIPTEN_KEEPALIVE const uint8_t *lag_ycbcr(Lagarith *l, int chroma_format)
{
	return l->format != FMT_NONE && output_ycbcr(l, chroma_format) ? l->out : nullptr;
}

}

// ---- bits ----

struct Bits {
	const uint8_t *buf;
	uint32_t size, pos;		// size in bytes, pos in bits
};

// The next 32 bits, zeros past the end.
static uint32_t show_bits32(const Bits *gb)
{
	const uint32_t at = gb->pos >> 3;
	uint64_t v = 0;
	for (uint32_t i = 0; i < 5; i++) {
		v = v << 8 | (at + i < gb->size ? gb->buf[at + i] : 0);
	}
	return (uint32_t)(v >> (8 - (gb->pos & 7)));
}

static void skip_bits(Bits *gb, uint32_t n)
{
	gb->pos += n;
	if (gb->pos > gb->size * 8) {
		gb->pos = gb->size * 8;
	}
}

static inline uint32_t rl32(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, 4);
	return v;
}

static inline int log2i(uint32_t v) { return 31 - __builtin_clz(v | 1); }

// ---- range decoder ----

#define MAX_OVERREAD 4

struct Rac {
	uint32_t low;
	uint32_t range;
	uint32_t scale;			// number of bits of precision in range
	uint32_t hash_shift;	// number of bits to shift to calculate the hash for radix search
	const uint8_t *bytestream;
	const uint8_t *bytestream_end;
	int overread;
	uint32_t prob[258];		// cumulative probability of each symbol
	uint8_t range_hash[1024];	// maps the upper byte to an approximate symbol
};

static void rac_init(Rac *l, const Bits *gb)
{
	// The first byte is garbage: low takes its upper bits only.
	l->bytestream = gb->buf + ((gb->pos + 7) >> 3);
	l->bytestream_end = gb->buf + gb->size;
	l->range = 0x80;
	l->low = *l->bytestream >> 1;
	l->hash_shift = (l->scale > 10 ? l->scale : 10) - 10;
	l->overread = 0;

	for (uint32_t i = 0, j = 0; i < 1024; i++) {
		const uint32_t r = i << l->hash_shift;
		while (l->prob[j + 1] <= r) {
			j++;
		}
		l->range_hash[i] = j;
	}
}

static inline uint8_t rac_get(Rac *l)
{
	while (l->range <= 0x800000) {
		l->low <<= 8;
		l->range <<= 8;
		l->low |= 0xff & ((l->bytestream[0] << 8 | l->bytestream[1]) >> 1);
		if (l->bytestream < l->bytestream_end) {
			l->bytestream++;
		} else {
			l->overread++;
		}
	}

	const uint32_t range_scaled = l->range >> l->scale;
	int val;
	if (l->low < range_scaled * l->prob[255]) {
		// 0 is frequent enough to deserve a shortcut
		if (l->low < range_scaled * l->prob[1]) {
			val = 0;
		} else {
			val = l->range_hash[l->low / (range_scaled << l->hash_shift)];
			while (l->low >= range_scaled * l->prob[val + 1]) {
				val++;
			}
		}
		l->range = range_scaled * (l->prob[val + 1] - l->prob[val]);
	} else {
		val = 255;
		l->range -= range_scaled * l->prob[255];
	}

	if (!l->range) {
		l->range = 0x80;
	}
	l->low -= range_scaled * l->prob[val];
	return val;
}

// ---- probabilities ----

#define VLC_BITS 7

struct VlcTable {
	uint8_t bits[1 << VLC_BITS];	// 0 for a code there is none of
	uint8_t symbol[1 << VLC_BITS];
	VlcTable();
};
extern const VlcTable lag_tab;

/**
 * Compute the 52-bit mantissa of 1/(double)denom.
 * This crazy format uses floats in an entropy coder and we have to match x86
 * rounding exactly, thus ordinary floats aren't portable enough.
 */
static uint64_t softfloat_reciprocal(uint32_t denom)
{
	const int shift = log2i(denom - 1) + 1;
	uint64_t ret = (1ULL << 52) / denom;
	uint64_t err = (1ULL << 52) - ret * denom;
	ret <<= shift;
	err <<= shift;
	err += denom / 2;
	return ret + err / denom;
}

// (uint32_t)(x*f), where f has the given mantissa, and exponent 0
static uint32_t softfloat_mul(uint32_t x, uint64_t mantissa)
{
	uint64_t l = x * (mantissa & 0xffffffff);
	uint64_t h = x * (mantissa >> 32);
	h += l >> 32;
	l &= 0xffffffff;
	l += 1LL << log2i((uint32_t)(h >> 21));
	h += l >> 32;
	return (uint32_t)(h >> 20);
}

static int decode_prob(Bits *gb, uint32_t *value)
{
	*value = 0;
	const uint32_t code = show_bits32(gb) >> (32 - VLC_BITS);
	const uint32_t length = lag_tab.bits[code], bits = lag_tab.symbol[code];
	if (!length || bits > 31) {
		return 0;
	}
	skip_bits(gb, length);
	if (bits) {
		*value = (show_bits32(gb) >> (32 - bits) | 1U << bits) - 1;
		skip_bits(gb, bits);
	}
	return 1;
}

// Returns 0 where the table is not a valid one.
static int read_prob_header(Rac *rac, Bits *gb)
{
	uint32_t *prob = rac->prob;
	uint32_t cumul_prob = 0, scaled_cumul_prob = 0;
	int nnz = 0;

	prob[0] = 0;
	prob[257] = UINT32_MAX;
	for (int i = 1; i < 257; i++) {
		if (!decode_prob(gb, &prob[i]) || (uint64_t)cumul_prob + prob[i] > UINT32_MAX) {
			return 0;
		}
		cumul_prob += prob[i];
		if (prob[i]) {
			nnz++;
			continue;
		}
		uint32_t run;
		if (!decode_prob(gb, &run)) {
			return 0;
		}
		if (run > (uint32_t)(256 - i)) {
			run = 256 - i;
		}
		memset(prob + i + 1, 0, run * sizeof(uint32_t));
		i += run;
	}

	if (!cumul_prob || (nnz == 1 && (show_bits32(gb) & 0xFFFFFF))) {
		return 0;
	}

	// Scale probabilities so cumulative probability is an even power of 2.
	uint32_t scale_factor = log2i(cumul_prob);
	if (cumul_prob & (cumul_prob - 1)) {
		const uint64_t mul = softfloat_reciprocal(cumul_prob);
		int i;
		for (i = 1; i <= 128; i++) {
			prob[i] = softfloat_mul(prob[i], mul);
			scaled_cumul_prob += prob[i];
		}
		if (!scaled_cumul_prob) {
			return 0;
		}
		for (; i < 257; i++) {
			prob[i] = softfloat_mul(prob[i], mul);
			scaled_cumul_prob += prob[i];
		}

		scale_factor++;
		if (scale_factor >= 32) {
			return 0;
		}
		const uint32_t cumulative_target = 1U << scale_factor;
		if (scaled_cumul_prob > cumulative_target) {
			return 0;
		}

		// Only the first 128 symbols take what is left over: the original encoder's own slip, now part of the format.
		scaled_cumul_prob = cumulative_target - scaled_cumul_prob;
		for (i = 1; scaled_cumul_prob; i = (i & 0x7f) + 1) {
			if (prob[i]) {
				prob[i]++;
				scaled_cumul_prob--;
			}
		}
	}

	if (scale_factor > 23) {
		return 0;
	}
	rac->scale = scale_factor;
	for (int i = 1; i < 257; i++) {
		prob[i] += prob[i - 1];
	}
	return 1;
}

// ---- prediction ----

static inline int mid_pred(int a, int b, int c)
{
	if (a > b) {
		const int t = a;
		a = b;
		b = t;
	}
	return c < a ? a : c > b ? b : c;
}

static void add_left_pred(uint8_t *buf, int w)
{
	uint8_t acc = 0;
	for (int i = 0; i < w; i++) {
		buf[i] = acc += buf[i];
	}
}

// MASK: HuffYUV's gradient, reduced to a byte. Lagarith's own is not, but for 4:2:2.
template<int MASK>
static void add_median_pred(uint8_t *buf, const uint8_t *above, int w, uint8_t l, uint8_t lt)
{
	for (int i = 0; i < w; i++) {
		const int gradient = l + above[i] - lt;
		l = mid_pred(l, above[i], MASK ? gradient & 0xFF : gradient) + buf[i];
		lt = above[i];
		buf[i] = l;
	}
}

static void pred_line(uint8_t *buf, int width, ptrdiff_t stride, int line, int is420)
{
	if (!line) {
		// Left prediction only for first line
		add_left_pred(buf, width);
		return;
	}
	// Left pixel is actually prev_row[width]
	const uint8_t *above = buf - stride;
	const uint8_t left = above[width - 1];
	// Second line: the first pixel is left predicted, for RGB top predicted. After that, top left is 2 rows back, last pixel.
	const uint8_t top_left = line > 1 ? (above - stride)[width - 1] : is420 ? above[0] : left;
	add_median_pred<0>(buf, above, width, left, top_left);
}

static void pred_line_yuy2(uint8_t *buf, int width, int line, int is_luma)
{
	if (!line) {
		const uint8_t first = buf[0];
		if (is_luma) {
			buf[0] = 0;
		}
		add_left_pred(buf, width);
		if (is_luma) {
			buf[0] = first;
		}
		return;
	}
	const uint8_t *above = buf - width;
	uint8_t left = above[width - 1];
	if (line > 1) {
		add_median_pred<1>(buf, above, width, left, (above - width)[width - 1]);
		return;
	}
	int head = is_luma ? 4 : 2;
	if (head > width) {
		head = width;
	}
	for (int i = 0; i < head; i++) {
		buf[i] = left += buf[i];
	}
	add_median_pred<1>(buf + head, above + head, width - head, left, above[head - 1]);
}

// ---- planes ----

static uint8_t calc_zero_run(int8_t x) { return (x * 2) ^ (x >> 7); }

static void decode_line(Lagarith *l, Rac *rac, uint8_t *dst, int width, int esc_count)
{
	int i = 0;
	if (!esc_count) {
		esc_count = -1;
	}
	for (;;) {
		// Any zeros remaining from the previous run
		if (l->zeros_rem) {
			const int count = l->zeros_rem < width - i ? l->zeros_rem : width - i;
			memset(dst + i, 0, count);
			i += count;
			l->zeros_rem -= count;
		}
		for (;;) {
			if (i >= width) {
				return;
			}
			const uint8_t v = dst[i++] = rac_get(rac);
			l->zeros = v ? 0 : l->zeros + 1;
			if (l->zeros == esc_count) {
				l->zeros = 0;
				l->zeros_rem = calc_zero_run(rac_get(rac));
				break;
			}
		}
	}
}

// A line with zero runs and no range coding. Returns the bytes read, -1 for a damaged line.
static int decode_zero_run_line(Lagarith *l, uint8_t *dst, const uint8_t *src, const uint8_t *src_end, int width, int esc_count)
{
	const uint8_t *src_start = src;
	const uint8_t mask1 = -(esc_count < 2);
	const uint8_t mask2 = -(esc_count < 3);
	uint8_t *end = dst + (width - 2);

	memset(dst, 0, width);
	for (;;) {
		if (l->zeros_rem && end - dst < l->zeros_rem) {
			return -1;
		}
		dst += l->zeros_rem;
		l->zeros_rem = 0;

		int zero_run = 0;
		while (dst < end && !zero_run) {
			int i = 0;
			while (!zero_run && dst + i < end) {
				i++;
				if (i + 2 >= src_end - src) {
					return -1;
				}
				zero_run = !(src[i] | (src[i + 1] & mask1) | (src[i + 2] & mask2));
			}
			if (zero_run) {
				i += esc_count;
				if (i > end - dst || i >= src_end - src) {
					return -1;
				}
				memcpy(dst, src, i);
				dst += i;
				l->zeros_rem = calc_zero_run(src[i]);
				src += i + 1;
			} else {
				memcpy(dst, src, i);
				src += i;
				dst += i;
			}
		}
		if (!zero_run) {
			return (int)(src - src_start);
		}
	}
}

// The rows of a plane as they are coded, before prediction. Returns how many there are, -1 for a solid plane.
static int decode_rows(Lagarith *l, uint8_t *dst, int width, int height, ptrdiff_t stride, const uint8_t *src, uint32_t size)
{
	l->zeros = l->zeros_rem = 0;
	if (size < 2) {
		return 0;
	}
	int esc_count = src[0];
	if (esc_count == 0xff) {
		for (int i = 0; i < height; i++) {
			memset(dst + i * stride, src[1], width);
		}
		return -1;
	}
	if (esc_count >= 8) {
		return 0;
	}
	if (esc_count < 4) {
		if (size < 5) {
			return 0;
		}
		const uint32_t offset = esc_count && rl32(src + 1) < (uint32_t)width * height ? 5 : 1;
		Bits gb = {src + offset, size - offset, 0};
		Rac rac;
		if (!read_prob_header(&rac, &gb)) {
			return 0;
		}
		rac_init(&rac, &gb);
		for (int i = 0; i < height; i++) {
			if (rac.overread > MAX_OVERREAD) {
				return i - 1;	// the row before ran past the end
			}
			decode_line(l, &rac, dst + i * stride, width, esc_count);
		}
		return height;
	}
	const uint8_t *src_end = src + size;
	src++;
	esc_count -= 4;
	for (int i = 0; i < height; i++) {
		if (esc_count) {
			const int read = decode_zero_run_line(l, dst + i * stride, src, src_end, width, esc_count);
			if (read < 0) {
				return i;
			}
			src += read;
		} else {
			if (src_end - src < width) {
				return i;
			}
			memcpy(dst + i * stride, src, width);
			src += width;
		}
	}
	return height;
}

// Returns whether the whole plane was there. `blank` fills the rows that were not.
static int decode_plane(Lagarith *l, uint8_t *dst, int width, int height, ptrdiff_t stride,
	const uint8_t *buf, uint32_t size, uint32_t offset, int blank)
{
	const int rows = offset < size ? decode_rows(l, dst, width, height, stride, buf + offset, size - offset) : 0;
	if (rows < 0) {
		return 1;
	}
	for (int i = 0; i < rows; i++) {
		if (l->format == FMT_YCBCR422) {
			pred_line_yuy2(dst + i * stride, width, i, width == l->width);
		} else {
			pred_line(dst + i * stride, width, stride, i, l->format == FMT_YCBCR420);
		}
	}
	for (int i = rows; i < height; i++) {
		memset(dst + i * stride, blank, width);
	}
	return rows == height;
}

// ---- frames ----

static int decode_frame(Lagarith *l, const uint8_t *buf, uint32_t size)
{
	const int type = buf[0], width = l->width, height = l->height;
	const uint32_t offset_gu = rl32(buf + 1), offset_bv = rl32(buf + 5);
	const size_t pixels = (size_t)width * height;
	uint8_t *plane = l->planes;

	switch (type) {
	case FRAME_SOLID_GRAY:
	case FRAME_SOLID_COLOR:
	case FRAME_SOLID_RGBA: {
		const int gray = type == FRAME_SOLID_GRAY;
		const int alpha = type == FRAME_SOLID_RGBA ? buf[4] : l->bits != 32 ? 255 : gray ? buf[1] : 255;
		l->format = type == FRAME_SOLID_RGBA || l->bits == 32 ? FMT_RGBA : FMT_RGB;
		l->solid = 1;
		memset(plane, gray ? buf[1] : buf[3], pixels);
		memset(plane + pixels, gray ? buf[1] : buf[2], pixels);
		memset(plane + 2 * pixels, buf[1], pixels);
		memset(plane + 3 * pixels, alpha, pixels);
		return size < (gray ? 2u : type == FRAME_SOLID_COLOR ? 4u : 5u) ? DECODED_DAMAGED : DECODED;
	}
	case FRAME_ARITH_RGBA:
	case FRAME_ARITH_RGB24:
	case FRAME_U_RGB24: {
		const int rgba = type == FRAME_ARITH_RGBA;
		l->format = rgba ? FMT_RGBA : FMT_RGB;
		l->solid = 0;
		uint8_t *r = plane, *g = plane + pixels, *b = plane + 2 * pixels, *a = plane + 3 * pixels;
		// Stored from the bottom row up.
		const ptrdiff_t last = pixels - width;
		int whole = decode_plane(l, r + last, width, height, -width, buf, size, offset_bv, 0);
		whole &= decode_plane(l, g + last, width, height, -width, buf, size, offset_gu, 0);
		whole &= decode_plane(l, b + last, width, height, -width, buf, size, rgba ? 13 : 9, 0);
		if (rgba) {
			whole &= decode_plane(l, a + last, width, height, -width, buf, size, rl32(buf + 9), 255);
		}
		for (size_t i = 0; i < pixels; i++) {
			r[i] += g[i];
			b[i] += g[i];
		}
		return whole ? DECODED : DECODED_DAMAGED;
	}
	case FRAME_ARITH_YUY2:
	case FRAME_ARITH_YV12: {
		const int is422 = type == FRAME_ARITH_YUY2;
		const int cw = (width + 1) >> 1, ch = is422 ? height : (height + 1) >> 1;
		l->format = is422 ? FMT_YCBCR422 : FMT_YCBCR420;
		l->solid = 0;
		uint8_t *cb = plane + pixels, *cr = cb + (size_t)cw * ch;
		int whole = decode_plane(l, plane, width, height, width, buf, size, 9, 16);
		// YUY2 has Cb first, YV12 Cr.
		whole &= decode_plane(l, is422 ? cb : cr, cw, ch, cw, buf, size, offset_gu, 128);
		whole &= decode_plane(l, is422 ? cr : cb, cw, ch, cw, buf, size, offset_bv, 128);
		return whole ? DECODED : DECODED_DAMAGED;
	}
	case FRAME_RAW:
	case FRAME_OLD_ARITH_RGB:
	case FRAME_REDUCED_RES:
		return ERR_UNSUPPORTED;
	default:
		return ERR_DAMAGED;
	}
}

static inline uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

// YCbCr goes through BT.601, studio range: only for a stream that began as RGB.
static void output_rgba(const Lagarith *l)
{
	const int width = l->width, height = l->height;
	const size_t pixels = (size_t)width * height;
	const uint8_t *p = l->planes;
	uint8_t *out = l->out;
	if (l->format >= FMT_RGB) {
		const int alpha = l->format == FMT_RGBA;
		for (size_t i = 0; i < pixels; i++) {
			out[i * 4] = p[i];
			out[i * 4 + 1] = p[pixels + i];
			out[i * 4 + 2] = p[2 * pixels + i];
			out[i * 4 + 3] = alpha ? p[3 * pixels + i] : 255;
		}
		return;
	}
	const int cw = (width + 1) >> 1, shift = l->format == FMT_YCBCR420, ch = (height + shift) >> shift;
	for (int y = 0; y < height; y++) {
		const uint8_t *cb = p + pixels + (size_t)(y >> shift) * cw, *cr = cb + (size_t)cw * ch;
		for (int x = 0; x < width; x++, p++, out += 4) {
			const int luma = 76309 * (*p - 16) + 32768, u = cb[x >> 1] - 128, v = cr[x >> 1] - 128;
			out[0] = clip8((luma + 104597 * v) >> 16);
			out[1] = clip8((luma - 25675 * u - 53279 * v) >> 16);
			out[2] = clip8((luma + 132201 * u) >> 16);
			out[3] = 255;
		}
	}
}

static int output_ycbcr(const Lagarith *l, int chroma_format)
{
	const int width = l->width, height = l->height;
	const size_t pixels = (size_t)width * height;
	const uint8_t *p = l->planes;
	const int rgb = l->format >= FMT_RGB;
	if (rgb && !l->solid) {
		return 0;
	}
	const int is420 = (rgb ? chroma_format : l->format) == FMT_YCBCR420;
	const size_t count = (size_t)((width + 1) >> 1) * (is420 ? (height + 1) >> 1 : height);
	uint8_t *chroma = l->out + pixels;
	if (rgb) {
		const int r = p[0], g = p[pixels], b = p[2 * pixels];
		memset(l->out, 16 + ((16829 * r + 33039 * g + 6416 * b + 32768) >> 16), pixels);
		const uint8_t cb = 128 + ((-9714 * r - 19070 * g + 28784 * b + 32768) >> 16);
		const uint8_t cr = 128 + ((28784 * r - 24103 * g - 4681 * b + 32768) >> 16);
		for (size_t i = 0; i < count; i++) {
			chroma[2 * i] = cb;
			chroma[2 * i + 1] = cr;
		}
		return 1;
	}
	memcpy(l->out, p, pixels);
	const uint8_t *cb = p + pixels, *cr = cb + count;
	for (size_t i = 0; i < count; i++) {
		chroma[2 * i] = cb[i];
		chroma[2 * i + 1] = cr[i];
	}
	return 1;
}

// ---- tables ----

static const uint8_t lag_bits[] = {
	7, 7, 2, 7, 3, 4, 5, 6, 7, 7, 7, 7, 7, 6, 7, 4, 5, 7, 7, 7, 7,
	5, 6, 7, 7, 7, 7, 7, 7, 6, 7, 7, 7, 7, 7, 6, 7, 7, 7, 7, 7, 7, 7,
	7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
};

static const uint8_t lag_codes[] = {
	0x01, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x04, 0x05,
	0x08, 0x09, 0x0A, 0x0B, 0x0B, 0x0B, 0x0B, 0x10, 0x11, 0x12, 0x13,
	0x13, 0x13, 0x14, 0x15, 0x20, 0x21, 0x22, 0x23, 0x23, 0x24, 0x25,
	0x28, 0x29, 0x2A, 0x2B, 0x2B, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45,
	0x48, 0x49, 0x4A, 0x4B, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55,
};

static const uint8_t lag_symbols[] = {
	20, 12, 0, 12, 1, 2, 4, 7, 7, 28, 4, 25, 17,
	10, 17, 3, 6, 2, 23, 15, 15, 5, 9, 10, 31, 1, 22,
	14, 14, 8, 9, 30, 6, 27, 19, 11, 19, 0, 21, 13, 13,
	8, 29, 5, 26, 18, 18, 3, 24, 16, 16, 11, 32,
};

VlcTable::VlcTable()
{
	memset(bits, 0, sizeof(bits));
	memset(symbol, 0, sizeof(symbol));
	for (size_t i = 0; i < sizeof(lag_bits); i++) {
		const int spare = VLC_BITS - lag_bits[i], first = lag_codes[i] << spare;
		memset(bits + first, lag_bits[i], (size_t)1 << spare);
		memset(symbol + first, lag_symbols[i], (size_t)1 << spare);
	}
}

const VlcTable lag_tab;
