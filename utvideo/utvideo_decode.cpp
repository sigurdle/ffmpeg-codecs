/*
 * Ut Video decoder: a port of FFmpeg's libavcodec/utvideodec.c and utvideodsp.c, with the prediction kernels of
 * lossless_videodsp.c and the code assignment of vlc.c (release/8.1).
 *
 * Copyright (c) 2011 Konstantin Shishkov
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
 * Three streams, every frame intra and every plane cut into slices that decode alone:
 *   classic (UL*)   8 bits, a prefix code per plane; none, left, gradient or median prediction; may be interlaced
 *   pro (UQ*)       10 bits, a prefix code per plane; none or left prediction
 *   packed (UM*)    8 bits, groups of 8 residuals at 2 to 8 bits each; gradient prediction
 *
 * Differs from FFmpeg:
 *   - A damaged frame is not refused: a slice that ends early goes on with zero residuals, a plane that is not there is
 *     neutral, alpha that is not there is opaque.
 *   - A packed slice codes whole rows with their padding. FFmpeg takes its own frame buffer's row length for that,
 *     which depends on the machine; here the size of the control streams says it (packed_stride).
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { FMT_420, FMT_422, FMT_444, FMT_RGB, FMT_RGBA };
enum { KIND_CLASSIC, KIND_PRO, KIND_PACKED };
enum { PRED_NONE, PRED_LEFT, PRED_GRADIENT, PRED_MEDIAN };
enum { FRAME_OK = 0, FRAME_DAMAGED = 1, FRAME_NONE = -1 };

enum { MAX_PLANES = 4, MAX_SLICES = 256, MAX_SYMBOLS = 1024, VLC_BITS = 12, ROW_ALIGN = 64 };

// A prefix code. An entry of `table` holds the one or two symbols that VLC_BITS bits start with: symbol, symbol << 10,
// length of the first << 20, length of all << 24, two symbols << 28. 0: a longer code, found among `start`, or none.
struct Vlc {
	uint32_t table[1 << VLC_BITS];
	uint32_t start[MAX_SYMBOLS];	// the first code of each symbol, left-aligned, ascending
	uint16_t symbol[MAX_SYMBOLS];
	uint8_t  length[MAX_SYMBOLS];
	int      count;
	uint64_t end;			// the first code past the last symbol's
	int      fill;			// the only symbol of a plane without data, else -1
};

struct Slice {
	const uint8_t* data;
	uint32_t size;
	const uint8_t* control;	// packed only
	uint32_t controlSize;
};

struct Plane {
	uint8_t* pixels;		// uint16_t in a pro stream
	int width, height, stride;	// in samples
	const uint8_t* lengths;	// the code lengths, null where the plane is not there
	Slice slice[MAX_SLICES];
	int badRow[MAX_SLICES];	// the first row of the slice that was not read
	bool damaged;
};

struct UtVideo {
	int kind, format, width, height;
	int planes, slices, interlaced;
	int prediction;			// -1 until a frame has said it
	Plane plane[MAX_PLANES];
	Vlc vlc;
	uint8_t* output;
	uint32_t outputSize;
};

// Words of 32 bits, little-endian, each read from its top bit down, so a cut last word is of no use. Zeros follow the end.
struct Bits {
	const uint8_t* at;
	const uint8_t* end;
	uint64_t cache;
	int count;
	int64_t left;			// bits of the slice not yet used; below zero past its end
};

static int  parse_classic(UtVideo* c, const uint8_t* data, uint32_t size);
static int  parse_pro(UtVideo* c, const uint8_t* data, uint32_t size);
static int  parse_packed(UtVideo* c, const uint8_t* data, uint32_t size);
static bool decode_plane(UtVideo* c, Plane* p, int row_mask);
static bool decode_plane10(UtVideo* c, Plane* p);
static bool decode_packed(UtVideo* c, Plane* p);
static void restore_gradient(UtVideo* c, Plane* p, int row_mask);
static void restore_median(UtVideo* c, Plane* p, int row_mask);
static void make_opaque(UtVideo* c, Plane* p, int row_mask);
static void output_ycbcr(UtVideo* c);
static void output_rgb(UtVideo* c);
static void output_rgb10(UtVideo* c);
static void output_ycbcr10(UtVideo* c);

extern "C" {

void utvideo_close(UtVideo* c)
{
	if (!c) return;
	for (int i = 0; i < MAX_PLANES; i++) free(c->plane[i].pixels);
	free(c->output);
	free(c);
}

// slices: of a pro stream each frame says it.
UtVideo* utvideo_open(int kind, int format, int width, int height, int slices, int interlaced)
{
	if (width <= 0 || height <= 0 || width > 65535 || height > 65535 || slices < 1 || slices > MAX_SLICES) return nullptr;
	if ((format <= FMT_422 && (width & 1)) || (format == FMT_420 && (height & 1))) return nullptr;
	UtVideo* c = (UtVideo*)calloc(1, sizeof(UtVideo));
	if (!c) return nullptr;
	c->kind = kind;
	c->format = format;
	c->width = width;
	c->height = height;
	c->slices = slices;
	c->interlaced = interlaced;
	c->planes = format == FMT_RGBA ? 4 : 3;
	c->prediction = -1;

	const int sample = kind == KIND_PRO ? 2 : 1;
	for (int i = 0; i < c->planes; i++) {
		Plane* p = &c->plane[i];
		p->width = i && format <= FMT_422 ? width >> 1 : width;
		p->height = i && format == FMT_420 ? height >> 1 : height;
		p->stride = p->width;
		const uint64_t bytes = (uint64_t)((p->width + ROW_ALIGN - 1) & -ROW_ALIGN) * p->height * sample + 16;
		p->pixels = bytes <= 0x7FFFFFFF ? (uint8_t*)calloc(1, (size_t)bytes) : nullptr;
		if (!p->pixels) {
			utvideo_close(c);
			return nullptr;
		}
		// The rows that no slice of an interlaced plane covers.
		if (kind != KIND_PRO) memset(p->pixels, 0x80, (size_t)bytes);
	}
	const uint64_t pixels = (uint64_t)width * height;
	const uint64_t bytes = kind == KIND_PRO ? pixels * 8 : format == FMT_420 ? pixels * 3 / 2 : format == FMT_422 ? pixels * 2 : pixels * 4;
	c->output = bytes <= 0x7FFFFFFF ? (uint8_t*)malloc((size_t)bytes) : nullptr;
	c->outputSize = (uint32_t)bytes;
	if (!c->output) {
		utvideo_close(c);
		return nullptr;
	}
	return c;
}

static int parse(UtVideo* c, const uint8_t* data, uint32_t size)
{
	for (int i = 0; i < c->planes; i++) {
		c->plane[i].lengths = nullptr;
		memset(c->plane[i].slice, 0, sizeof(c->plane[i].slice));
	}
	return c->kind == KIND_PACKED ? parse_packed(c, data, size) : c->kind == KIND_PRO ? parse_pro(c, data, size) : parse_classic(c, data, size);
}

// Learns the prediction from a frame without decoding it: a classic frame says it in its last bytes, which a cut one lacks.
void utvideo_probe(UtVideo* c, const uint8_t* data, uint32_t size)
{
	parse(c, data, size);
}

// Decodes one frame into the output buffer: FRAME_OK, FRAME_DAMAGED (a part of it is there) or FRAME_NONE (the output is as before).
int utvideo_decode(UtVideo* c, const uint8_t* data, uint32_t size)
{
	int result = parse(c, data, size);
	if (result == FRAME_NONE || c->prediction < 0) return FRAME_NONE;

	bool any = false;
	for (int i = 0; i < c->planes; i++) {
		Plane* p = &c->plane[i];
		if (c->kind == KIND_PRO) {
			any |= decode_plane10(c, p);
			if (p->damaged) result = FRAME_DAMAGED;
			continue;
		}
		const int luma420 = c->format == FMT_420 && i == 0;
		const int row_mask = c->interlaced ? ~(1 + 2 * luma420) : ~luma420;
		any |= c->kind == KIND_PACKED ? decode_packed(c, p) : decode_plane(c, p, row_mask);
		if (c->prediction == PRED_GRADIENT) {
			restore_gradient(c, p, row_mask);
		} else if (c->prediction == PRED_MEDIAN) {
			restore_median(c, p, row_mask);
		}
		if (p->damaged) {
			result = FRAME_DAMAGED;
			if (i == 3) make_opaque(c, p, row_mask);
		}
	}
	if (!any) return FRAME_NONE;

	if (c->kind == KIND_PRO) {
		if (c->format >= FMT_RGB) output_rgb10(c); else output_ycbcr10(c);
	} else {
		if (c->format >= FMT_RGB) output_rgb(c); else output_ycbcr(c);
	}
	return result;
}

// 8 bits: Y then interleaved Cb, Cr (4:2:0, 4:2:2), Y, Cb, Cr, 255 (4:4:4) or R, G, B, A. 10 bits: R, G, B, A of 16 bits.
uint8_t* utvideo_output(UtVideo* c) { return c->output; }
uint32_t utvideo_output_size(UtVideo* c) { return c->outputSize; }

// A decoded plane of a pro stream, before the conversion to RGB: uint16_t without padding, in the stream's order.
uint8_t* utvideo_plane(UtVideo* c, int i) { return c->plane[i].pixels; }

}

// ---------------------------------------------------------------- the frame's structure

static inline uint32_t rl32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

// The slices of a plane from their table of end offsets. Returns where the plane's data ends, or null where the table is
// wrong or the data stops before: the slices that are there are set, and no plane can be found behind them.
static const uint8_t* parse_slices(Plane* p, int slices, const uint8_t* table, const uint8_t* end)
{
	const uint8_t* data = table + 4 * slices;
	const uint32_t left = (uint32_t)(end - data);
	uint32_t start = 0;
	for (int j = 0; j < slices; j++) {
		const uint32_t stop = rl32(table + 4 * j);
		if (stop < start) return nullptr;
		p->slice[j].data = data + start;
		p->slice[j].size = (stop < left ? stop : left) - start;
		if (stop > left) return nullptr;
		start = stop;
	}
	return data + start;
}

static int parse_classic(UtVideo* c, const uint8_t* data, uint32_t size)
{
	const uint8_t* end = data + size;
	for (int i = 0; i < c->planes; i++) {
		if (end - data < 256 + 4 * c->slices) return i ? FRAME_DAMAGED : FRAME_NONE;
		c->plane[i].lengths = data;
		data = parse_slices(&c->plane[i], c->slices, data + 256, end);
		if (!data) return FRAME_DAMAGED;
	}
	if (end - data < 4) return FRAME_DAMAGED;
	c->prediction = rl32(data) >> 8 & 3;
	return FRAME_OK;
}

static int parse_pro(UtVideo* c, const uint8_t* data, uint32_t size)
{
	const uint8_t* end = data + size;
	if (size < 4) return FRAME_NONE;
	const uint32_t info = rl32(data);
	data += 4;
	c->prediction = info >> 8 & 3;
	c->slices = (info >> 16 & 0xFF) + 1;
	for (int i = 0; i < c->planes; i++) {
		// The code lengths stand behind the data, so a plane that is cut cannot be read.
		if (end - data < 1024 + 4 * c->slices) return i ? FRAME_DAMAGED : FRAME_NONE;
		data = parse_slices(&c->plane[i], c->slices, data, end - 1024);
		if (!data) return i ? FRAME_DAMAGED : FRAME_NONE;
		c->plane[i].lengths = data;
		data += 1024;
	}
	return FRAME_OK;
}

// How long the coded rows are: the widest padding whose groups, 3 bits each, the control streams of all slices hold.
static int packed_stride(const Plane* p, int slices)
{
	for (int align = ROW_ALIGN; align >= 8; align >>= 1) {
		const int stride = (p->width + align - 1) & -align;
		bool fits = true;
		for (int j = 0, row = 0; j < slices && fits; j++) {
			const int stop = p->height * (j + 1) / slices;
			fits = 3 * (((uint64_t)stride * (stop - row) + 7) >> 3) <= (uint64_t)p->slice[j].controlSize * 8;
			row = stop;
		}
		if (fits) return stride;
	}
	return p->width;
}

static int parse_packed(UtVideo* c, const uint8_t* data, uint32_t size)
{
	c->prediction = PRED_GRADIENT;
	if (size < 12 || data[0] != 1) return FRAME_NONE;
	const uint32_t offset = rl32(data + 4);
	if (offset > size - 12) return FRAME_NONE;
	const uint8_t* table = data + 8 + offset;
	const uint32_t controls = rl32(table);
	table += 4;
	if (controls > offset || size - 12 - offset < 8u * c->planes * c->slices) return FRAME_NONE;

	const uint8_t* at = data + 8;
	const uint8_t* control = at + (offset - controls);
	uint32_t left = offset - controls;
	for (int i = 0; i < c->planes; i++) {
		for (int j = 0; j < c->slices; j++, table += 4) {
			const uint32_t bytes = rl32(table);
			if (bytes > left) return FRAME_NONE;
			c->plane[i].slice[j].data = at;
			c->plane[i].slice[j].size = bytes;
			at += bytes;
			left -= bytes;
		}
	}
	left = (uint32_t)(data + size - control);
	for (int i = 0; i < c->planes; i++) {
		for (int j = 0; j < c->slices; j++, table += 4) {
			const uint32_t bytes = rl32(table);
			if (bytes > left) return FRAME_NONE;
			c->plane[i].slice[j].control = control;
			c->plane[i].slice[j].controlSize = bytes;
			control += bytes;
			left -= bytes;
		}
		c->plane[i].stride = packed_stride(&c->plane[i], c->slices);
	}
	return FRAME_OK;
}

// ---------------------------------------------------------------- the prefix code

// Longer codes come first, and among those of a length the higher symbol. False: not a code.
static bool build_vlc(Vlc* v, const uint8_t* lengths, int symbols)
{
	int at[34] = { 0 };
	v->fill = -1;
	v->count = 0;
	for (int i = 0; i < symbols; i++) {
		if (lengths[i] == 0) {
			v->fill = i;
			return true;
		}
		if (lengths[i] == 255) continue;
		if (lengths[i] > 32) return false;
		at[lengths[i]]++;
		v->count++;
	}
	if (!v->count) return false;
	for (int i = 32; i >= 1; i--) at[i] += at[i + 1];
	for (int i = 0; i < symbols; i++) {
		if (lengths[i] == 255) continue;
		const int k = --at[lengths[i]];
		v->symbol[k] = i;
		v->length[k] = lengths[i];
	}

	uint64_t code = 0;
	memset(v->table, 0, sizeof(v->table));
	for (int k = 0; k < v->count; k++) {
		const int length = v->length[k];
		const uint64_t step = 1ull << (32 - length);
		if ((code & (step - 1)) || code + step > 1ull << 32) return false;
		v->start[k] = (uint32_t)code;
		if (length <= VLC_BITS) {
			const uint32_t entry = v->symbol[k] | length << 20 | length << 24;
			const uint32_t first = (uint32_t)(code >> (32 - VLC_BITS)), n = 1u << (VLC_BITS - length);
			for (uint32_t i = 0; i < n; i++) v->table[first + i] = entry;
		}
		code += step;
	}
	v->end = code;

	// The second symbol, from the top down: what an entry looks up has the first symbol's bits shifted out. The first
	// symbol of an entry stays where it was, so an entry that has its second already serves as well.
	for (int i = 0; i < 1 << VLC_BITS; i++) {
		const uint32_t entry = v->table[i];
		if (!entry) continue;
		const int length = entry >> 20 & 15;
		const uint32_t next = v->table[i << length & ((1 << VLC_BITS) - 1)];
		const int second = next >> 20 & 15;
		if (next && length + second <= VLC_BITS) {
			v->table[i] = (entry & 0x3FF) | (next & 0x3FF) << 10 | length << 20 | (length + second) << 24 | 1u << 28;
		}
	}
	return true;
}

static void open_bits(Bits* b, const Slice* s)
{
	b->at = s->data;
	b->end = s->data + (s->size & ~3);
	b->cache = 0;
	b->count = 0;
	b->left = (int64_t)(s->size & ~3) * 8;
}

// At least 32 bits in the cache.
static inline void refill(Bits* b)
{
	if (b->count >= 32) return;
	uint32_t word = 0;
	if (b->at < b->end) {
		memcpy(&word, b->at, 4);
		b->at += 4;
	}
	b->cache |= (uint64_t)word << (32 - b->count);
	b->count += 32;
}

static inline void skip(Bits* b, int n)
{
	b->cache <<= n;
	b->count -= n;
	b->left -= n;
}

// A symbol whose code is longer than the table's, or -1.
static int long_symbol(const Vlc* v, Bits* b)
{
	const uint32_t code = (uint32_t)(b->cache >> 32);
	if (code >= v->end) return -1;
	int low = 0, high = v->count - 1;
	while (low < high) {
		const int mid = (low + high + 1) >> 1;
		if (v->start[mid] <= code) low = mid; else high = mid - 1;
	}
	skip(b, v->length[low]);
	return v->symbol[low];
}

// One row of residuals. False where the data ends or holds no code: the rest of the row is zero.
template <typename T> static bool read_row(const Vlc* v, Bits* b, T* row, int width)
{
	int i = 0;
	while (i < width) {
		refill(b);
		const uint32_t entry = v->table[b->cache >> (64 - VLC_BITS)];
		if (entry >> 28 && i + 1 < width) {
			row[i] = entry & 0x3FF;
			row[i + 1] = entry >> 10 & 0x3FF;
			skip(b, entry >> 24 & 15);
			i += 2;
		} else if (entry) {
			row[i++] = entry & 0x3FF;
			skip(b, entry >> 20 & 15);
		} else {
			const int symbol = long_symbol(v, b);
			if (symbol < 0) break;
			row[i++] = symbol;
		}
		if (b->left < 0) {
			i = 0;	// how much of the row was real is not known
			break;
		}
	}
	if (i == width) return true;
	memset(row + i, 0, (width - i) * sizeof(T));
	return false;
}

// ---------------------------------------------------------------- the planes

template <typename T> static void left_row(T* row, int width, unsigned* left, unsigned mask)
{
	unsigned acc = *left;
	for (int i = 0; i < width; i++) row[i] = acc = (acc + row[i]) & mask;
	*left = acc;
}

// The rows of every slice: residuals, or pixels for left prediction. Returns whether any of the plane was read.
template <typename T> static bool decode_rows(UtVideo* c, Plane* p, int row_mask, int symbols, unsigned neutral)
{
	const unsigned mask = symbols - 1;
	const int width = p->width;
	const bool coded = p->lengths && build_vlc(&c->vlc, p->lengths, symbols);
	bool any = false;
	p->damaged = !coded;
	int stop = 0;
	for (int s = 0; s < c->slices; s++) {
		const int start = stop;
		stop = (p->height * (s + 1) / c->slices) & row_mask;
		unsigned left = neutral;
		bool good = coded;
		Bits bits;
		if (good && c->vlc.fill < 0) {
			good = p->slice[s].size > 0 || start == stop;
			open_bits(&bits, &p->slice[s]);
		}
		p->badRow[s] = stop;
		for (int y = start; y < stop; y++) {
			T* row = (T*)p->pixels + (size_t)y * p->stride;
			bool whole = good;
			if (good && c->vlc.fill < 0) {
				whole = read_row(&c->vlc, &bits, row, width);
			} else {
				const T value = good ? c->vlc.fill : 0;
				for (int x = 0; x < width; x++) row[x] = value;
			}
			any |= whole;
			if (!whole) {
				if (p->badRow[s] == stop) p->badRow[s] = y;
				p->damaged = true;
				good = false;
			}
			if (c->prediction == PRED_LEFT) {
				left_row(row, width, &left, mask);
			} else if (!whole && c->prediction == PRED_NONE) {
				for (int x = 0; x < width; x++) row[x] = neutral;
			}
		}
	}
	return any;
}

static bool decode_plane(UtVideo* c, Plane* p, int row_mask) { return decode_rows<uint8_t>(c, p, row_mask, 256, 0x80); }
static bool decode_plane10(UtVideo* c, Plane* p) { return decode_rows<uint16_t>(c, p, ~0, 1024, 0x200); }

// Groups of 8 residuals: 3 bits in the control stream say how many bits each has, less one; 0: all are zero.
static bool decode_packed(UtVideo* c, Plane* p)
{
	bool any = false;
	int stop = 0;
	p->damaged = false;
	for (int s = 0; s < c->slices; s++) {
		const int start = stop;
		stop = p->height * (s + 1) / c->slices;
		const Slice* slice = &p->slice[s];
		uint8_t* out = p->pixels + (size_t)start * p->stride;
		const uint64_t groups = ((uint64_t)(stop - start) * p->stride + 7) >> 3;
		const uint8_t* at = slice->data;
		const uint8_t* end = at + slice->size;
		uint64_t g = 0;
		if (3 * groups <= (uint64_t)slice->controlSize * 8) {
			uint32_t control = 0;
			int have = 0, next = 0;
			for (; g < groups; g++) {
				if (have < 3) {
					control |= slice->control[next++] << have;
					have += 8;
				}
				const int bits = control & 7;
				control >>= 3;
				have -= 3;
				uint8_t* d = out + g * 8;
				if (bits == 0) {
					memset(d, 0, 8);
					continue;
				}
				// 8 values of bits + 1 bits are bits + 1 bytes.
				if (end - at < bits + 1) break;
				uint64_t packed = 0;
				memcpy(&packed, at, bits + 1);
				at += bits + 1;
				const int half = 1 << bits, mask = 2 * half - 1;
				for (int k = 0; k < 8; k++) {
					d[k] = (int)(packed & mask) - half;
					packed >>= bits;
					packed >>= 1;
				}
			}
		}
		any |= g > 0 || groups == 0;
		p->badRow[s] = stop;
		if (g < groups) {
			memset(out + g * 8, 0, (size_t)(groups - g) * 8);
			p->badRow[s] = start + (int)(g * 8 / p->stride);
			p->damaged = true;
		}
	}
	return any;
}

// ---------------------------------------------------------------- prediction across rows

// An interlaced plane counts two rows as one long line, so each of these runs on from the first row into the second.

static void restore_gradient(UtVideo* c, Plane* p, int row_mask)
{
	const int rows = c->interlaced ? 2 : 1;
	const int above = rows * p->stride;
	int stop = 0;
	for (int s = 0; s < c->slices; s++) {
		const int start = stop;
		stop = (p->height * (s + 1) / c->slices) & row_mask;
		uint8_t* line = p->pixels + (size_t)start * p->stride;
		for (int y = start; y + rows <= stop; y += rows, line += above) {
			// left + above - above left is above plus the sum of the line's residuals so far.
			unsigned sum = y == start ? 0x80 : 0;
			for (int r = 0; r < rows; r++) {
				uint8_t* row = line + r * p->stride;
				if (y == start) {
					left_row(row, p->width, &sum, 0xFF);
					continue;
				}
				const uint8_t* top = row - above;
				for (int x = 0; x < p->width; x++) {
					sum += row[x];
					row[x] = top[x] + sum;
				}
			}
		}
	}
}

static inline int mid_pred(int a, int b, int c)
{
	const int low = a < b ? a : b, high = a < b ? b : a;
	return c < low ? low : c > high ? high : c;
}

static void restore_median(UtVideo* c, Plane* p, int row_mask)
{
	const int rows = c->interlaced ? 2 : 1;
	const int above = rows * p->stride, width = p->width;
	int stop = 0;
	for (int s = 0; s < c->slices; s++) {
		const int start = stop;
		stop = (p->height * (s + 1) / c->slices) & row_mask;
		uint8_t* line = p->pixels + (size_t)start * p->stride;
		uint8_t left = 0, corner = 0;
		for (int y = start; y + rows <= stop; y += rows, line += above) {
			if (y == start) {
				unsigned acc = 0x80;
				for (int r = 0; r < rows; r++) left_row(line + r * p->stride, width, &acc, 0xFF);
				continue;
			}
			for (int r = 0; r < rows; r++) {
				uint8_t* row = line + r * p->stride;
				const uint8_t* top = row - above;
				int x = 0;
				if (y == start + rows && r == 0) {
					// The first median line begins with the pixel above alone; the ones behind it go on from the line's end.
					row[0] = left = row[0] + top[0];
					corner = width == 1 ? left : top[0];
					x = 1;
				}
				for (; x < width; x++) {
					const uint8_t t = top[x];
					row[x] = left = mid_pred(left, t, (uint8_t)(left + t - corner)) + row[x];
					corner = t;
				}
			}
		}
	}
}

static void make_opaque(UtVideo* c, Plane* p, int row_mask)
{
	for (int s = 0; s < c->slices; s++) {
		const int stop = (p->height * (s + 1) / c->slices) & row_mask;
		for (int y = p->badRow[s]; y < stop; y++) memset(p->pixels + (size_t)y * p->stride, 0xFF, p->width);
	}
}

// ---------------------------------------------------------------- output

static void output_ycbcr(UtVideo* c)
{
	const Plane *y = &c->plane[0], *u = &c->plane[1], *v = &c->plane[2];
	uint8_t* out = c->output;
	if (c->format == FMT_444) {
		for (int j = 0; j < y->height; j++) {
			const uint8_t *sy = y->pixels + (size_t)j * y->stride, *su = u->pixels + (size_t)j * u->stride, *sv = v->pixels + (size_t)j * v->stride;
			for (int i = 0; i < y->width; i++, out += 4) {
				out[0] = sy[i];
				out[1] = su[i];
				out[2] = sv[i];
				out[3] = 255;
			}
		}
		return;
	}
	for (int j = 0; j < y->height; j++, out += y->width) memcpy(out, y->pixels + (size_t)j * y->stride, y->width);
	for (int j = 0; j < u->height; j++) {
		const uint8_t *su = u->pixels + (size_t)j * u->stride, *sv = v->pixels + (size_t)j * v->stride;
		for (int i = 0; i < u->width; i++, out += 2) {
			out[0] = su[i];
			out[1] = sv[i];
		}
	}
}

// The planes are G, B - G, R - G, A.
static void output_rgb(UtVideo* c)
{
	const Plane* p = c->plane;
	uint8_t* out = c->output;
	for (int j = 0; j < c->height; j++) {
		const uint8_t *g = p[0].pixels + (size_t)j * p[0].stride, *b = p[1].pixels + (size_t)j * p[1].stride, *r = p[2].pixels + (size_t)j * p[2].stride;
		const uint8_t* a = c->planes == 4 ? p[3].pixels + (size_t)j * p[3].stride : nullptr;
		for (int i = 0; i < c->width; i++, out += 4) {
			out[0] = r[i] + g[i] - 0x80;
			out[1] = g[i];
			out[2] = b[i] + g[i] - 0x80;
			out[3] = a ? a[i] : 255;
		}
	}
}

// 10 bits to 16, 1023 to 65535.
static inline uint16_t widen(int v) { return v << 6 | v >> 4; }

static void output_rgb10(UtVideo* c)
{
	const Plane* p = c->plane;
	uint16_t* out = (uint16_t*)c->output;
	int slice = 0;
	for (int j = 0; j < c->height; j++) {
		const size_t at = (size_t)j * c->width;
		const uint16_t *g = (uint16_t*)p[0].pixels + at, *b = (uint16_t*)p[1].pixels + at, *r = (uint16_t*)p[2].pixels + at;
		const uint16_t* a = c->planes == 4 ? (uint16_t*)p[3].pixels + at : nullptr;
		if (a && p[3].damaged) {
			while (j >= c->height * (slice + 1) / c->slices) slice++;
			if (j >= p[3].badRow[slice]) a = nullptr;
		}
		for (int i = 0; i < c->width; i++, out += 4) {
			out[0] = widen((r[i] + g[i] - 0x200) & 0x3FF);
			out[1] = widen(g[i]);
			out[2] = widen((b[i] + g[i] - 0x200) & 0x3FF);
			out[3] = a ? widen(a[i]) : 65535;
		}
	}
}

static inline uint16_t quantize(float v) { return (uint16_t)((v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v) * 65535.0f + 0.5f); }

// Limited range BT.709. Chroma stands on the even luma columns and, in 4:2:0, midway between two rows; linear in between.
static void output_ycbcr10(UtVideo* c)
{
	const float kr = 0.2126f, kb = 0.0722f, kg = 1.0f - kr - kb;
	const float crToR = 2.0f * (1.0f - kr), cbToB = 2.0f * (1.0f - kb);
	const float crToG = -crToR * kr / kg, cbToG = -cbToB * kb / kg;
	const Plane *luma = &c->plane[0], *cb = &c->plane[1], *cr = &c->plane[2];
	const int lastColumn = cb->width - 1, lastRow = cb->height - 1;
	uint16_t* out = (uint16_t*)c->output;
	for (int j = 0; j < c->height; j++) {
		// Weights in eighths: 3/4 and 1/4 of the two rows, times 1/2 and 1/2 of the two columns.
		const int near = c->format == FMT_420 ? j >> 1 : j;
		int far = c->format == FMT_420 ? near + (j & 1 ? 1 : -1) : j;
		far = far < 0 ? 0 : far > lastRow ? lastRow : far;
		const uint16_t* y = (uint16_t*)luma->pixels + (size_t)j * luma->stride;
		const uint16_t *u0 = (uint16_t*)cb->pixels + (size_t)near * cb->stride, *u1 = (uint16_t*)cb->pixels + (size_t)far * cb->stride;
		const uint16_t *v0 = (uint16_t*)cr->pixels + (size_t)near * cr->stride, *v1 = (uint16_t*)cr->pixels + (size_t)far * cr->stride;
		for (int i = 0; i < c->width; i++, out += 4) {
			const int k = i >> 1, n = (i & 1) && k < lastColumn ? k + 1 : k;
			const float u = ((3 * (u0[k] + u0[n]) + u1[k] + u1[n]) * 0.125f - 512.0f) * (1.0f / 896.0f);
			const float v = ((3 * (v0[k] + v0[n]) + v1[k] + v1[n]) * 0.125f - 512.0f) * (1.0f / 896.0f);
			const float l = (y[i] - 64) * (1.0f / 876.0f);
			out[0] = quantize(l + crToR * v);
			out[1] = quantize(l + crToG * v + cbToG * u);
			out[2] = quantize(l + cbToB * u);
			out[3] = 65535;
		}
	}
}
