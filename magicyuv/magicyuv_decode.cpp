/*
 * MagicYUV decoder: a port of FFmpeg's libavcodec/magicyuv.c, with the prediction kernels of lossless_videodsp.c and the
 * code assignment of vlc.c (release/8.1).
 *
 * Copyright (c) 2016 Paul B Mahol
 * vlc.c: Copyright (c) 2000, 2001 Fabrice Bellard, Copyright (c) 2002-2004 Michael Niedermayer,
 *        Copyright (c) 2010 Loren Merritt
 *
 * This library is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General
 * Public License as published by the Free Software Foundation; either version 2.1 of the License, or (at your option)
 * any later version.
 *
 * This library is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
 * warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
 * details.
 *
 * Every frame is intra and says all about itself: the pixel format, the size, the matrix and range, a prefix code per plane.
 * The planes are cut into slices of whole rows that decode alone, each with a prediction of its own (left, gradient, median)
 * or its samples stored plainly. RGB is B - G, G, R - G in the stream.
 *
 * Differs from FFmpeg:
 *   - The size must be the one the decoder was opened with.
 *   - A damaged frame is not refused: what a slice does not hold is neutral (luma and RGB 0, chroma in the middle, alpha
 *     opaque), and a frame whose offsets or codes are wrong keeps its good planes.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Results. magicyuv_decode_core.js has the same numbers, and those of the output formats.
enum { MAGY_OK = 0, MAGY_INVALID = -1, MAGY_UNSUPPORTED = -2, MAGY_NO_MEMORY = -3, MAGY_DAMAGED = -4, MAGY_OTHER_SIZE = -5 };

// What magicyuv_pack writes. The first three are the readers' chromaFormat.
enum { OUT_YCBCR420, OUT_YCBCR422, OUT_YCBCR444, OUT_GRAY8, OUT_GRAY16, OUT_RGBA8, OUT_RGBA16 };

enum { PRED_LEFT = 1, PRED_GRADIENT, PRED_MEDIAN };
enum { MAX_PLANES = 4, MAX_SYMBOLS = 1 << 14, VLC_BITS = 12, PROLOGUE = 36 };

struct Format {
	uint8_t code, bits, planes, rgb, hshift, vshift;
};

struct Frame {
	const Format* format;
	uint32_t header_size;	// the slice offsets count from here
	int matrix;				// 1: BT.601, 2: BT.709
	int full_range, interlaced;
	int slice_height, slices;
	const uint8_t* offsets;	// planes x slices
	const uint8_t* lengths;	// the code lengths of all planes, in runs
	const uint8_t* lengths_end;
};

// What VLC_BITS bits start with: up to 4 symbols of 8 bits or 2 of 16. count 0: a code that is longer, symbols is then the
// index of the first such code | the number of others << 16; or no code, length 0.
struct VlcEntry {
	uint32_t symbols;
	uint8_t count;
	uint8_t length;			// of all the symbols
	uint8_t first_length;	// of the first one
};

struct Vlc {
	VlcEntry table[1 << VLC_BITS];
	uint32_t start[MAX_SYMBOLS];	// the first code of each symbol, left-aligned, ascending
	uint16_t symbol[MAX_SYMBOLS];
	uint8_t  length[MAX_SYMBOLS];
	uint64_t end;					// the first code past the last symbol's
};

struct Plane {
	uint8_t* pixels;		// uint16_t above 8 bits; no padding
	int width, height;
};

struct MagicYuv {
	int width, height;
	const Format* format;	// of the planes
	int version, format_code, format_known;	// as the last header has them, for a refusal
	int matrix, full_range, interlaced;
	int has_picture;
	Plane plane[MAX_PLANES];
	Vlc vlc;
	uint8_t code_length[MAX_SYMBOLS];
	uint16_t widened[MAX_SYMBOLS];
	uint8_t* out;
	uint32_t out_capacity;
};

// From the top bit of each byte down. Past the end come zeros that count does not include.
struct Bits {
	const uint8_t* at;
	const uint8_t* end;
	uint64_t cache;
	int count;
};

static int  parse_header(MagicYuv* m, Frame* f, const uint8_t* data, uint32_t size);
static int  take_format(MagicYuv* m, const Format* format);
static const uint8_t* read_lengths(MagicYuv* m, const Frame* f, const uint8_t* at);
static bool build_vlc(Vlc* v, const uint8_t* lengths, int symbols, int bits);
template <typename T> static bool decode_plane(MagicYuv* m, const Frame* f, int i, bool coded, const uint8_t* data, uint32_t size);
template <typename T> static void add_green(MagicYuv* m);
static bool slice_range(const Frame* f, int plane, int slice, uint32_t size, uint32_t* start, uint32_t* stop);
static int  output_format(const Format* f);
static void pack_ycbcr8(const MagicYuv* m, int format, uint8_t* out);
static void pack_rgba8(const MagicYuv* m, uint8_t* out);
static void pack_rgba16(const MagicYuv* m, uint16_t* out);
static bool rgba16_pack(const MagicYuv* m, uint16_t* out, float kr, float kb, int full_range);

extern "C" {

void magicyuv_close(MagicYuv* m)
{
	if (!m) return;
	for (int i = 0; i < MAX_PLANES; i++) free(m->plane[i].pixels);
	free(m->out);
	free(m);
}

MagicYuv* magicyuv_open(int width, int height)
{
	if (width <= 0 || height <= 0 || width > 65535 || height > 65535) return nullptr;
	MagicYuv* m = (MagicYuv*)calloc(1, sizeof(MagicYuv));
	if (!m) return nullptr;
	m->width = width;
	m->height = height;
	return m;
}

// Learns the format from a frame's header.
int magicyuv_probe(MagicYuv* m, const uint8_t* data, uint32_t size)
{
	Frame f;
	const int result = parse_header(m, &f, data, size);
	return result == MAGY_OK ? take_format(m, f.format) : result;
}

// MAGY_OK, MAGY_DAMAGED (a part of the picture is there), or another code, and the picture before stays.
int magicyuv_decode(MagicYuv* m, const uint8_t* data, uint32_t size)
{
	Frame f;
	int result = parse_header(m, &f, data, size);
	if (result != MAGY_OK) return result;
	uint32_t start, stop;
	if (!slice_range(&f, 0, 0, size, &start, &stop) && start >= size) return MAGY_INVALID;	// cut before the first slice
	if ((result = take_format(m, f.format)) != MAGY_OK) return result;

	const uint8_t* at = f.lengths;
	for (int i = 0; i < f.format->planes; i++) {
		at = at ? read_lengths(m, &f, at) : nullptr;
		const bool coded = at && build_vlc(&m->vlc, m->code_length, 1 << f.format->bits, f.format->bits);
		const bool whole = f.format->bits == 8 ? decode_plane<uint8_t>(m, &f, i, coded, data, size) : decode_plane<uint16_t>(m, &f, i, coded, data, size);
		if (!whole) result = MAGY_DAMAGED;
	}
	if (f.format->rgb) {
		if (f.format->bits == 8) add_green<uint8_t>(m); else add_green<uint16_t>(m);
	}
	m->has_picture = 1;
	return result;
}

void magicyuv_info(const MagicYuv* m, int32_t* out)
{
	const Format* f = m->format;
	out[0] = f != nullptr;
	out[1] = f ? output_format(f) : 0;
	out[2] = f ? f->bits : 0;
	out[3] = f ? f->planes : 0;
	out[4] = f ? f->rgb : 0;
	out[5] = m->matrix;
	out[6] = m->full_range;
	out[7] = m->interlaced;
	out[8] = m->version;
	out[9] = m->format_code;
	out[10] = m->has_picture;
	out[11] = m->format_known;
}

// Plane i as it is decoded, without padding: Y, Cb, Cr, A or B, G, R, A; uint16_t above 8 bits.
const uint8_t* magicyuv_plane(const MagicYuv* m, int i) { return i >= 0 && i < MAX_PLANES ? m->plane[i].pixels : nullptr; }

// The picture in its output format, or null. YCbCr that the readers' 8 bit planes cannot hold becomes RGBA16 through the
// matrix with luma coefficients kr, kb.
uint8_t* magicyuv_pack(MagicYuv* m, float kr, float kb, int full_range)
{
	if (!m->has_picture) return nullptr;
	const int format = output_format(m->format);
	const uint64_t pixels = (uint64_t)m->width * m->height;
	const uint64_t chroma = m->format->planes > 1 ? (uint64_t)m->plane[1].width * m->plane[1].height : 0;
	const uint64_t need = format <= OUT_YCBCR422 ? pixels + 2 * chroma : format == OUT_GRAY8 ? pixels : format == OUT_GRAY16 ? pixels * 2
		: format == OUT_RGBA16 ? pixels * 8 : pixels * 4;
	if (need > m->out_capacity) {
		free(m->out);
		m->out = need <= 0x7FFFFFFF ? (uint8_t*)malloc((size_t)need) : nullptr;
		m->out_capacity = m->out ? (uint32_t)need : 0;
		if (!m->out) return nullptr;
	}
	if (format <= OUT_YCBCR444) {
		pack_ycbcr8(m, format, m->out);
	} else if (format == OUT_GRAY8) {
		memcpy(m->out, m->plane[0].pixels, (size_t)pixels);
	} else if (format == OUT_GRAY16) {
		const uint16_t* y = (const uint16_t*)m->plane[0].pixels;
		for (size_t i = 0; i < pixels; i++) ((uint16_t*)m->out)[i] = m->widened[y[i]];
	} else if (format == OUT_RGBA8) {
		pack_rgba8(m, m->out);
	} else if (m->format->rgb) {
		pack_rgba16(m, (uint16_t*)m->out);
	} else if (!rgba16_pack(m, (uint16_t*)m->out, kr, kb, full_range)) {
		return nullptr;
	}
	return m->out;
}

}

// code, bits, planes, rgb, hshift, vshift
static const Format FORMATS[] = {
	{ 0x65,  8, 3, 1, 0, 0 },	// GBRP
	{ 0x66,  8, 4, 1, 0, 0 },	// GBRAP
	{ 0x67,  8, 3, 0, 0, 0 },	// YUV444P
	{ 0x68,  8, 3, 0, 1, 0 },	// YUV422P
	{ 0x69,  8, 3, 0, 1, 1 },	// YUV420P
	{ 0x6a,  8, 4, 0, 0, 0 },	// YUVA444P
	{ 0x6b,  8, 1, 0, 0, 0 },	// GRAY8
	{ 0x6c, 10, 3, 0, 1, 0 },	// YUV422P10
	{ 0x76, 10, 3, 0, 0, 0 },	// YUV444P10
	{ 0x6d, 10, 3, 1, 0, 0 },	// GBRP10
	{ 0x6e, 10, 4, 1, 0, 0 },	// GBRAP10
	{ 0x6f, 12, 3, 1, 0, 0 },	// GBRP12
	{ 0x70, 12, 4, 1, 0, 0 },	// GBRAP12
	{ 0x71, 14, 3, 1, 0, 0 },	// GBRP14
	{ 0x72, 14, 4, 1, 0, 0 },	// GBRAP14
	{ 0x73, 10, 1, 0, 0, 0 },	// GRAY10
	{ 0x7b, 10, 3, 0, 1, 1 },	// YUV420P10
};

static int output_format(const Format* f)
{
	if (f->planes == 1) return f->bits == 8 ? OUT_GRAY8 : OUT_GRAY16;
	if (f->rgb) return f->bits == 8 ? OUT_RGBA8 : OUT_RGBA16;
	if (f->bits > 8 || f->planes == 4) return OUT_RGBA16;
	return f->vshift ? OUT_YCBCR420 : f->hshift ? OUT_YCBCR422 : OUT_YCBCR444;
}

// ---------------------------------------------------------------- the frame's structure

static inline uint32_t rl32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static inline int ceil_shift(int v, int shift) { return (v + (1 << shift) - 1) >> shift; }

static int parse_header(MagicYuv* m, Frame* f, const uint8_t* data, uint32_t size)
{
	if (size < PROLOGUE || memcmp(data, "MAGY", 4)) return MAGY_INVALID;
	f->header_size = rl32(data + 4);
	if (f->header_size < 32 || f->header_size >= size) return MAGY_INVALID;

	m->version = data[8];
	m->format_code = data[9];
	f->format = nullptr;
	for (const Format& format : FORMATS) {
		if (format.code == data[9]) f->format = &format;
	}
	m->format_known = f->format != nullptr;
	if (m->version != 7 || !f->format) return MAGY_UNSUPPORTED;

	f->matrix = data[11];
	f->interlaced = data[12] >> 1 & 1;
	f->full_range = data[12] >> 2 & 1;
	const uint32_t width = rl32(data + 16), height = rl32(data + 20), slice_width = rl32(data + 24), slice_height = rl32(data + 28);
	if (width != (uint32_t)m->width || height != (uint32_t)m->height) return MAGY_OTHER_SIZE;
	if (slice_width != width) return MAGY_UNSUPPORTED;

	const int vshift = f->format->vshift;
	if (slice_height == 0 || slice_height > 0x7FFFFFFF - height || (slice_height & ((1 << vshift) - 1))) return MAGY_INVALID;
	f->slice_height = (int)slice_height;
	f->slices = (int)((height + slice_height - 1) / slice_height);
	if ((f->slice_height >> vshift) <= f->interlaced) return MAGY_INVALID;
	const int last = (int)(height % slice_height);
	if (f->interlaced && last && (last >> vshift) < 2) return MAGY_INVALID;

	const uint32_t entries = (uint32_t)f->slices * f->format->planes;	// at most 4 x 65535
	if (size - PROLOGUE <= entries * 5) return MAGY_INVALID;
	f->offsets = data + PROLOGUE;
	const uint8_t* at = f->offsets + 4 * entries;
	if (*at != f->format->planes) return MAGY_INVALID;
	f->lengths = at + 1 + entries;		// behind a byte per slice that says the order they were written in
	const uint64_t stop = (uint64_t)f->header_size + rl32(f->offsets);
	f->lengths_end = data + (stop < size ? (uint32_t)stop : size);
	if (f->lengths_end - f->lengths < 2) return MAGY_INVALID;

	m->matrix = f->matrix;
	m->full_range = f->full_range;
	m->interlaced = f->interlaced;
	return MAGY_OK;
}

// The planes of a format.
static int take_format(MagicYuv* m, const Format* format)
{
	if (m->format == format) return MAGY_OK;
	m->format = nullptr;
	m->has_picture = 0;
	for (int i = 0; i < MAX_PLANES; i++) {
		Plane* p = &m->plane[i];
		free(p->pixels);
		p->pixels = nullptr;
	}
	for (int i = 0; i < format->planes; i++) {
		Plane* p = &m->plane[i];
		const bool chroma = i == 1 || i == 2;
		p->width = chroma ? ceil_shift(m->width, format->hshift) : m->width;
		p->height = chroma ? ceil_shift(m->height, format->vshift) : m->height;
		const uint64_t bytes = (uint64_t)p->width * p->height * (format->bits > 8 ? 2 : 1);
		p->pixels = bytes <= 0x7FFFFFFF ? (uint8_t*)malloc((size_t)bytes) : nullptr;
		if (!p->pixels) return MAGY_NO_MEMORY;
	}
	const uint32_t max = (1u << format->bits) - 1;
	for (uint32_t v = 0; v <= max; v++) m->widened[v] = (v * 65535u + max / 2) / max;
	m->format = format;
	return MAGY_OK;
}

// Where a slice lies in the packet. False where its offset, the one behind it or the packet's end cannot be right; what is
// between start and stop is still to be tried, and stop is not over size.
static bool slice_range(const Frame* f, int plane, int slice, uint32_t size, uint32_t* start, uint32_t* stop)
{
	const uint8_t* at = f->offsets + 4 * ((size_t)plane * f->slices + slice);
	const uint64_t from = (uint64_t)f->header_size + rl32(at);
	// The last slice of a plane runs to the packet's end as far as this table says.
	const uint64_t to = slice < f->slices - 1 ? (uint64_t)f->header_size + rl32(at + 4) : size;
	*start = from < size ? (uint32_t)from : size;
	*stop = to < *start ? *start : to < size ? (uint32_t)to : size;
	return from < size && to >= from + 2 && to <= size;
}

// ---------------------------------------------------------------- the prefix code

// The code lengths of the next plane, each 1 to 32. Returns where the ones of the plane behind it begin, or null.
static const uint8_t* read_lengths(MagicYuv* m, const Frame* f, const uint8_t* at)
{
	const uint8_t* end = f->lengths_end;
	const int symbols = 1 << f->format->bits;
	int j = 0;
	while (j < symbols) {
		if (at >= end) return nullptr;
		const int length = *at & 0x7F;
		int run = 1;
		if (*at++ & 0x80) {
			if (at >= end) return nullptr;
			run += *at++;
		}
		if (j + run > symbols || length == 0 || length > 32) return nullptr;
		memset(m->code_length + j, length, run);
		j += run;
	}
	return at;
}

// Longer codes come first, and among those of a length the lower symbol. False: not a code.
static bool build_vlc(Vlc* v, const uint8_t* lengths, int symbols, int bits)
{
	int at[34] = { 0 };
	for (int i = 0; i < symbols; i++) at[lengths[i]]++;
	for (int i = 32; i >= 1; i--) at[i] += at[i + 1];
	for (int i = symbols; i-- > 0;) {
		const int k = --at[lengths[i]];
		v->symbol[k] = i;
		v->length[k] = lengths[i];
	}

	uint64_t code = 0;
	memset(v->table, 0, sizeof(v->table));
	for (int k = 0; k < symbols; k++) {
		const int length = v->length[k];
		const uint64_t step = 1ull << (32 - length);
		if ((code & (step - 1)) || code + step > 1ull << 32) return false;
		v->start[k] = (uint32_t)code;
		VlcEntry* entry = &v->table[code >> (32 - VLC_BITS)];
		if (length <= VLC_BITS) {
			for (int i = 0; i < 1 << (VLC_BITS - length); i++) entry[i] = { v->symbol[k], 1, (uint8_t)length, (uint8_t)length };
		} else if (!entry->length) {
			*entry = { (uint32_t)k, 0, 255, 0 };
		} else {
			entry->symbols += 1 << 16;
		}
		code += step;
	}
	v->end = code;

	// The further symbols. Whatever the order, an entry that is looked up still has its first symbol and the length of it.
	const int fits = bits == 8 ? 4 : 2, width = 32 / fits;
	const uint32_t mask = bits == 8 ? 0xFF : 0xFFFF;
	for (int i = 0; i < 1 << VLC_BITS; i++) {
		VlcEntry* entry = &v->table[i];
		while (entry->count && entry->count < fits) {
			const VlcEntry* next = &v->table[i << entry->length & ((1 << VLC_BITS) - 1)];
			if (!next->count || entry->length + next->first_length > VLC_BITS) break;
			entry->symbols |= (next->symbols & mask) << (entry->count * width);
			entry->length += next->first_length;
			entry->count++;
		}
	}
	return true;
}

// The next symbol, whose code is longer than the table's, or -1.
static int long_symbol(const Vlc* v, const VlcEntry* entry, Bits* b)
{
	const uint32_t code = (uint32_t)(b->cache >> 32);
	if (!entry->length || code >= v->end) return -1;
	int low = entry->symbols & 0xFFFF, high = low + (entry->symbols >> 16);
	while (low < high) {
		const int mid = (low + high + 1) >> 1;
		if (v->start[mid] <= code) low = mid; else high = mid - 1;
	}
	if (v->length[low] > b->count) return -1;
	b->cache <<= v->length[low];
	b->count -= v->length[low];
	return v->symbol[low];
}

static inline uint64_t rb64(const uint8_t* p)
{
	uint64_t v;
	memcpy(&v, p, 8);
	return __builtin_bswap64(v);
}

// One row of residuals. False where the data ends or holds no code: the rest of the row is zero.
template <typename T> static bool read_row(const Vlc* v, Bits* bits, T* row, int width)
{
	enum { GROUP = 4 / sizeof(T), LOOKUPS = 4 };
	Bits b = *bits;
	int i = 0;
	while (i + GROUP * LOOKUPS <= width && b.end - b.at >= 8) {
		b.cache |= rb64(b.at) >> b.count;
		b.at += (63 - b.count) >> 3;
		b.count |= 56;		// 4 lookups of 12 bits, or one code of 32
		for (int k = 0; k < LOOKUPS; k++) {
			const VlcEntry* entry = &v->table[b.cache >> (64 - VLC_BITS)];
			if (!entry->count) {
				if (b.count < 32) break;
				const int symbol = long_symbol(v, entry, &b);
				if (symbol < 0) goto bad;
				row[i++] = symbol;
				break;
			}
			memcpy(row + i, &entry->symbols, 4);
			i += entry->count;
			b.cache <<= entry->length;
			b.count -= entry->length;
		}
	}
	while (i < width) {
		while (b.count < 56 && b.at < b.end) {
			b.cache |= (uint64_t)*b.at++ << (56 - b.count);
			b.count += 8;
		}
		const VlcEntry* entry = &v->table[b.cache >> (64 - VLC_BITS)];
		if (entry->count) {
			if (entry->first_length > b.count) goto bad;
			row[i++] = entry->symbols;
			b.cache <<= entry->first_length;
			b.count -= entry->first_length;
		} else {
			const int symbol = long_symbol(v, entry, &b);
			if (symbol < 0) goto bad;
			row[i++] = symbol;
		}
	}
	*bits = b;
	return true;
bad:
	memset(row + i, 0, (width - i) * sizeof(T));
	return false;
}

// A row stored plainly: `depth` bits a sample.
template <typename T> static bool read_plain_row(Bits* b, T* row, int width, int depth)
{
	if (sizeof(T) == 1) {
		if (b->end - b->at < width) {
			const int left = (int)(b->end - b->at);
			memcpy(row, b->at, left);
			memset(row + left, 0, width - left);
			return false;
		}
		memcpy(row, b->at, width);
		b->at += width;
		return true;
	}
	for (int i = 0; i < width; i++) {
		while (b->count < depth && b->at < b->end) {
			b->cache |= (uint64_t)*b->at++ << (56 - b->count);
			b->count += 8;
		}
		if (b->count < depth) {
			memset(row + i, 0, (width - i) * sizeof(T));
			return false;
		}
		row[i] = b->cache >> (64 - depth);
		b->cache <<= depth;
		b->count -= depth;
	}
	return true;
}

// ---------------------------------------------------------------- prediction

template <typename T> static void left_row(T* row, int width, unsigned acc, unsigned mask)
{
	for (int i = 0; i < width; i++) row[i] = acc = (acc + row[i]) & mask;
}

// left + above - above left is above plus the sum of the row's residuals so far.
template <typename T> static void gradient_row(T* row, const T* top, int width, unsigned mask)
{
	unsigned sum = 0;
	for (int i = 0; i < width; i++) {
		sum += row[i];
		row[i] = (top[i] + sum) & mask;
	}
}

static inline int mid_pred(int a, int b, int c)
{
	const int low = a < b ? a : b, high = a < b ? b : a;
	return c < low ? low : c > high ? high : c;
}

// Above 8 bits the gradient is not brought into the samples' range before the median.
template <typename T> static void median_row(T* row, const T* top, int width, int mask)
{
	int left = 0, corner = 0;		// the first pixel's median is the one above it, whatever these are, being equal
	for (int i = 0; i < width; i++) {
		const int t = top[i], gradient = left + t - corner;
		row[i] = left = (mid_pred(left, t, sizeof(T) == 1 ? gradient & 0xFF : gradient) + row[i]) & mask;
		corner = t;
	}
}

// Reads every slice of a plane and undoes its prediction. False where some of it was not right.
template <typename T> static bool decode_plane(MagicYuv* m, const Frame* f, int i, bool coded, const uint8_t* data, uint32_t size)
{
	const Plane* p = &m->plane[i];
	const int width = p->width, depth = f->format->bits;
	const bool chroma = i == 1 || i == 2, alpha = i == 3;
	const int mask = (1 << depth) - 1;
	const int slice_rows = chroma ? f->slice_height >> f->format->vshift : f->slice_height;
	const int above = 1 + f->interlaced;		// a row's neighbor above is in its own field
	const T missing = alpha ? mask : chroma && !f->format->rgb ? (mask + 1) >> 1 : 0;
	bool whole = true;

	for (int s = 0; s < f->slices; s++) {
		const int first = s * slice_rows;
		const int stop_row = s == f->slices - 1 ? p->height : first + slice_rows;
		uint32_t start, stop;
		whole &= slice_range(f, i, s, size, &start, &stop);
		const bool there = stop - start >= 2;
		const int flags = there ? data[start] : 0, pred = there ? data[start + 1] : 0;
		const bool plain = flags & 1;
		if (there && (pred < PRED_LEFT || pred > PRED_MEDIAN)) whole = false;	// shown without prediction, as FFmpeg does
		Bits bits = { data + start + 2, data + stop, 0, 0 };
		bool good = there && (plain || coded);
		whole &= good;

		for (int y = first; y < stop_row; y++) {
			T* row = (T*)p->pixels + (size_t)y * width;
			const bool begun = good;
			if (good) good = plain ? read_plain_row(&bits, row, width, depth) : read_row(&m->vlc, &bits, row, width);
			if (!good) {
				whole = false;
				if (!begun || y == first || alpha) {	// but the row that was begun is shown
					for (int x = 0; x < width; x++) row[x] = missing;
					continue;
				}
			}
			const T* top = row - (size_t)above * width;
			if (y < first + above) {
				if (pred >= PRED_LEFT && pred <= PRED_MEDIAN) left_row(row, width, 0, mask);
			} else if (pred == PRED_LEFT) {
				left_row(row, width, top[0], mask);
			} else if (pred == PRED_GRADIENT) {
				gradient_row(row, top, width, mask);
			} else if (pred == PRED_MEDIAN) {
				median_row(row, top, width, mask);
			}
		}
	}
	return whole;
}

// The stream has blue and red without the green.
template <typename T> static void add_green(MagicYuv* m)
{
	const size_t count = (size_t)m->width * m->height;
	const int mask = (1 << m->format->bits) - 1;
	const T* g = (const T*)m->plane[1].pixels;
	for (int i = 0; i <= 2; i += 2) {
		T* d = (T*)m->plane[i].pixels;
		for (size_t k = 0; k < count; k++) d[k] = (d[k] + g[k]) & mask;
	}
}

// ---------------------------------------------------------------- output

static void pack_ycbcr8(const MagicYuv* m, int format, uint8_t* out)
{
	const size_t count = (size_t)m->width * m->height;
	const uint8_t *y = m->plane[0].pixels, *u = m->plane[1].pixels, *v = m->plane[2].pixels;
	if (format == OUT_YCBCR444) {
		for (size_t i = 0; i < count; i++, out += 4) {
			out[0] = y[i];
			out[1] = u[i];
			out[2] = v[i];
			out[3] = 255;
		}
		return;
	}
	memcpy(out, y, count);
	out += count;
	const size_t chroma = (size_t)m->plane[1].width * m->plane[1].height;
	for (size_t i = 0; i < chroma; i++, out += 2) {
		out[0] = u[i];
		out[1] = v[i];
	}
}

static void pack_rgba8(const MagicYuv* m, uint8_t* out)
{
	const size_t count = (size_t)m->width * m->height;
	const uint8_t *b = m->plane[0].pixels, *g = m->plane[1].pixels, *r = m->plane[2].pixels, *a = m->plane[3].pixels;
	for (size_t i = 0; i < count; i++, out += 4) {
		out[0] = r[i];
		out[1] = g[i];
		out[2] = b[i];
		out[3] = a ? a[i] : 255;
	}
}

static void pack_rgba16(const MagicYuv* m, uint16_t* out)
{
	const size_t count = (size_t)m->width * m->height;
	const uint16_t *b = (const uint16_t*)m->plane[0].pixels, *g = (const uint16_t*)m->plane[1].pixels;
	const uint16_t *r = (const uint16_t*)m->plane[2].pixels, *a = (const uint16_t*)m->plane[3].pixels;
	for (size_t i = 0; i < count; i++, out += 4) {
		out[0] = m->widened[r[i]];
		out[1] = m->widened[g[i]];
		out[2] = m->widened[b[i]];
		out[3] = a ? m->widened[a[i]] : 65535;
	}
}

// One row of a chroma plane at the picture's own size. Columns are co-sited with the even luma columns, rows lie midway
// between two luma rows; linear in between.
template <typename T> static void upsample_row(const Plane* p, const Format* f, int y, int width, float* out)
{
	const int near = f->vshift ? y >> 1 : y;
	int far = f->vshift ? near + (y & 1 ? 1 : -1) : y;
	far = far < 0 ? 0 : far > p->height - 1 ? p->height - 1 : far;
	const T *a = (const T*)p->pixels + (size_t)near * p->width, *b = (const T*)p->pixels + (size_t)far * p->width;
	if (!f->hshift) {
		for (int x = 0; x < width; x++) out[x] = a[x];
		return;
	}
	for (int x = 0; x < width; x++) {
		const int k = x >> 1, n = (x & 1) && k < p->width - 1 ? k + 1 : k;
		out[x] = (3 * (a[k] + a[n]) + b[k] + b[n]) * 0.125f;
	}
}

static inline uint16_t quantize(float v) { return (uint16_t)((v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v) * 65535.0f + 0.5f); }

template <typename T> static void rgba16_rows(const MagicYuv* m, uint16_t* out, float* u, float* v, float kr, float kb, int full_range)
{
	const int bits = m->format->bits, width = m->width;
	const float kg = 1.0f - kr - kb, unit = (float)(1 << (bits - 8)), max = (float)((1 << bits) - 1);
	const float y_off = full_range ? 0.0f : 16.0f * unit, y_scale = full_range ? 1.0f / max : 1.0f / (219.0f * unit);
	const float c_off = 128.0f * unit, c_scale = full_range ? 1.0f / max : 1.0f / (224.0f * unit);
	const float cr_to_r = 2.0f * (1.0f - kr), cb_to_b = 2.0f * (1.0f - kb);
	const float cr_to_g = -cr_to_r * kr / kg, cb_to_g = -cb_to_b * kb / kg;
	const T *luma = (const T*)m->plane[0].pixels, *alpha = (const T*)m->plane[3].pixels;

	for (int y = 0; y < m->height; y++, luma += width) {
		upsample_row<T>(&m->plane[1], m->format, y, width, u);
		upsample_row<T>(&m->plane[2], m->format, y, width, v);
		for (int x = 0; x < width; x++, out += 4) {
			const float l = (luma[x] - y_off) * y_scale, cb = (u[x] - c_off) * c_scale, cr = (v[x] - c_off) * c_scale;
			out[0] = quantize(l + cr_to_r * cr);
			out[1] = quantize(l + cb_to_g * cb + cr_to_g * cr);
			out[2] = quantize(l + cb_to_b * cb);
			out[3] = alpha ? m->widened[alpha[x]] : 65535;
		}
		if (alpha) alpha += width;
	}
}

// YCbCr of more than 8 bits, or with alpha, to RGBA16. False: no memory.
static bool rgba16_pack(const MagicYuv* m, uint16_t* out, float kr, float kb, int full_range)
{
	float* chroma = (float*)malloc((size_t)m->width * 2 * sizeof(float));
	if (!chroma) return false;
	if (m->format->bits == 8) rgba16_rows<uint8_t>(m, out, chroma, chroma + m->width, kr, kb, full_range);
	else rgba16_rows<uint16_t>(m, out, chroma, chroma + m->width, kr, kb, full_range);
	free(chroma);
	return true;
}
