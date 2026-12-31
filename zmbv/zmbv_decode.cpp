/*
 * Zip Motion Blocks Video (ZMBV) decoder, DOSBox's capture codec.
 * Copyright (c) 2006 Konstantin Shishkov
 *
 * A port of FFmpeg's libavcodec/zmbv.c (release/8.1) to a self-contained WASM module.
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
 * A frame is a byte of flags, at a keyframe six bytes of header, then data: stored, or a zlib stream that runs on from
 * frame to frame until the next keyframe. A keyframe holds the pixels, top row first; another frame holds a motion
 * vector per block and the XOR of the blocks that differ from where the vector points. 8 bit pixels have a palette of R,G,B in
 * front of the keyframe's pixels, and the XOR of it in front of a frame that changes it.
 *
 * What differs from zmbv.c:
 *  - One block loop on bytes serves the four pixel sizes.
 *  - 24 bit pixels are decoded; zmbv.c has them behind ZMBV_ENABLE_24BPP, which is not defined.
 *  - A damaged frame draws the part of it that is there. When its data was compressed the zlib stream has lost its
 *    place, so the picture then stays until the next keyframe.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#define EXPORT extern "C" __attribute__((used))

enum { ZMBV_KEYFRAME = 1, ZMBV_DELTAPAL = 2 };

enum { FMT_8BPP = 4, FMT_15BPP = 5, FMT_16BPP = 6, FMT_24BPP = 7, FMT_32BPP = 8 };

/* What a decode returns; zmbv_decode_core.js has the same numbers. */
enum { ZMBV_OK = 0, ZMBV_DAMAGED = -1, ZMBV_BAD_VERSION = -2, ZMBV_BAD_BLOCKS = -3, ZMBV_BAD_COMPRESSION = -4, ZMBV_BAD_FORMAT = -5, ZMBV_NO_MEMORY = -6 };

enum { PALETTE_BYTES = 768 };

struct Zmbv {
	int width, height;
	int fmt, comp, bytesPerPixel;
	int bw, bh;               /* a block's size */
	uint32_t vectorBytes;     /* of the motion vectors, with their padding */
	int gotKeyframe;          /* 0 until the first, and after a frame that lost the zlib stream's place */
	int hasPicture;
	uint8_t *cur, *prev;      /* prev is the picture shown last */
	uint8_t *data;            /* a frame's data, inflated */
	uint32_t dataCapacity;
	uint8_t *rgba;
	uint8_t pal[PALETTE_BYTES];
	z_stream zstream;
};

static int decode_keyframe_header(Zmbv *c, const uint8_t *buf);
static uint32_t frame_data(Zmbv *c, const uint8_t *buf, uint32_t len, int *whole);
static int decode_xor(Zmbv *c, const uint8_t *src, const uint8_t *end);

EXPORT Zmbv *zmbv_open(int width, int height)
{
	if (width <= 0 || height <= 0 || (width + 255ULL) * (height + 64ULL) > INT32_MAX / 4)
		return NULL;
	Zmbv *c = (Zmbv *)calloc(1, sizeof(Zmbv));
	if (!c)
		return NULL;
	c->width = width;
	c->height = height;
	if (inflateInit(&c->zstream) != Z_OK) {
		free(c);
		return NULL;
	}
	return c;
}

EXPORT void zmbv_close(Zmbv *c)
{
	if (!c)
		return;
	inflateEnd(&c->zstream);
	free(c->cur);
	free(c->prev);
	free(c->data);
	free(c->rgba);
	free(c);
}

EXPORT int zmbv_has_picture(const Zmbv *c) { return c->hasPicture; }

EXPORT int zmbv_decode_frame(Zmbv *c, const uint8_t *buf, uint32_t len)
{
	if (len < 1)
		return ZMBV_DAMAGED;
	const int flags = *buf++;
	const int key = flags & ZMBV_KEYFRAME;
	len--;
	if (key) {
		c->gotKeyframe = 0;
		if (len < 6)
			return ZMBV_DAMAGED;
		const int error = decode_keyframe_header(c, buf);
		if (error)
			return error;
		buf += 6;
		len -= 6;
		c->gotKeyframe = 1;
	}
	if (!c->gotKeyframe)
		return ZMBV_DAMAGED;

	int whole;
	const uint32_t size = frame_data(c, buf, len, &whole);
	const uint8_t *src = c->data;
	const uint32_t paletteBytes = c->fmt == FMT_8BPP && (flags & (ZMBV_KEYFRAME | ZMBV_DELTAPAL)) ? PALETTE_BYTES : 0;
	const uint32_t pixelBytes = (uint32_t)c->width * c->height * c->bytesPerPixel;
	const uint32_t expected = paletteBytes + (key ? pixelBytes : c->vectorBytes);

	if (size < expected || (key && size > expected))
		whole = 0;
	if (!whole && c->comp)
		c->gotKeyframe = 0;
	if (size < (key ? paletteBytes + 1 : expected))
		return ZMBV_DAMAGED;	/* nothing to draw */

	if (key) {
		memcpy(c->pal, src, paletteBytes);
		const uint32_t have = size - paletteBytes;
		memcpy(c->cur, src + paletteBytes, have < pixelBytes ? have : pixelBytes);
	} else {
		for (uint32_t i = 0; i < paletteBytes; i++)
			c->pal[i] ^= src[i];
		if (!decode_xor(c, src + paletteBytes, src + size)) {
			whole = 0;
			if (c->comp)
				c->gotKeyframe = 0;
		}
	}
	uint8_t *shown = c->cur;
	c->cur = c->prev;
	c->prev = shown;
	c->hasPicture = 1;
	return whole ? ZMBV_OK : ZMBV_DAMAGED;
}

/* The picture as R,G,B,255, tight, until the next call; NULL without a picture or the memory for it. */
EXPORT const uint8_t *zmbv_rgba(Zmbv *c)
{
	const uint32_t count = (uint32_t)c->width * c->height;
	if (!c->hasPicture)
		return NULL;
	if (!c->rgba && !(c->rgba = (uint8_t *)malloc(count * 4)))
		return NULL;
	const uint8_t *src = c->prev;
	uint32_t *out = (uint32_t *)c->rgba;

	switch (c->fmt) {
	case FMT_8BPP: {
		uint32_t colors[256];
		for (int i = 0; i < 256; i++)
			colors[i] = 0xFF000000u | c->pal[i * 3 + 2] << 16 | c->pal[i * 3 + 1] << 8 | c->pal[i * 3];
		for (uint32_t i = 0; i < count; i++)
			out[i] = colors[src[i]];
		break;
	}
	case FMT_15BPP: {
		const uint16_t *pixels = (const uint16_t *)src;
		for (uint32_t i = 0; i < count; i++) {
			const uint32_t r = pixels[i] >> 10 & 31, g = pixels[i] >> 5 & 31, b = pixels[i] & 31;
			out[i] = 0xFF000000u | (b << 3 | b >> 2) << 16 | (g << 3 | g >> 2) << 8 | (r << 3 | r >> 2);
		}
		break;
	}
	case FMT_16BPP: {
		const uint16_t *pixels = (const uint16_t *)src;
		for (uint32_t i = 0; i < count; i++) {
			const uint32_t r = pixels[i] >> 11, g = pixels[i] >> 5 & 63, b = pixels[i] & 31;
			out[i] = 0xFF000000u | (b << 3 | b >> 2) << 16 | (g << 2 | g >> 4) << 8 | (r << 3 | r >> 2);
		}
		break;
	}
	case FMT_24BPP:
		for (uint32_t i = 0; i < count; i++, src += 3)
			out[i] = 0xFF000000u | src[0] << 16 | src[1] << 8 | src[2];
		break;
	case FMT_32BPP: {
		const uint32_t *pixels = (const uint32_t *)src;
		for (uint32_t i = 0; i < count; i++) {
			const uint32_t v = pixels[i];
			out[i] = 0xFF000000u | (v & 0xFF) << 16 | (v & 0xFF00) | (v >> 16 & 0xFF);
		}
		break;
	}
	}
	return c->rgba;
}

/* Reads the header, resets the zlib stream and clears the picture to draw. Nothing changes when it returns an error, but for ZMBV_NO_MEMORY. */
static int decode_keyframe_header(Zmbv *c, const uint8_t *buf)
{
	const int comp = buf[2], fmt = buf[3], bw = buf[4], bh = buf[5];
	if (buf[0] != 0 || buf[1] != 1)
		return ZMBV_BAD_VERSION;
	if (bw == 0 || bh == 0)
		return ZMBV_BAD_BLOCKS;
	if (comp != 0 && comp != 1)
		return ZMBV_BAD_COMPRESSION;
	if (fmt < FMT_8BPP || fmt > FMT_32BPP)
		return ZMBV_BAD_FORMAT;

	const int bytesPerPixel = fmt == FMT_8BPP ? 1 : fmt <= FMT_16BPP ? 2 : fmt == FMT_24BPP ? 3 : 4;
	const uint32_t pixelBytes = (uint32_t)c->width * c->height * bytesPerPixel;
	const uint32_t bx = (c->width + bw - 1) / bw, by = (c->height + bh - 1) / bh;
	const uint32_t vectorBytes = (bx * by * 2 + 3) & ~3u;

	/* zmbv.c's size, or what the smallest blocks can take where that is more */
	uint32_t capacity = (uint32_t)(c->width + 255) * 4 * (c->height + 64);
	if (capacity < PALETTE_BYTES + vectorBytes + pixelBytes + 1)
		capacity = PALETTE_BYTES + vectorBytes + pixelBytes + 1;
	if (capacity > c->dataCapacity) {
		free(c->data);
		c->data = (uint8_t *)malloc(capacity);
		c->dataCapacity = c->data ? capacity : 0;
		if (!c->data)
			return ZMBV_NO_MEMORY;
	}
	if (bytesPerPixel != c->bytesPerPixel) {
		free(c->cur);
		free(c->prev);
		c->hasPicture = 0;
		c->cur = (uint8_t *)calloc(1, pixelBytes);
		c->prev = (uint8_t *)calloc(1, pixelBytes);
		c->bytesPerPixel = c->cur && c->prev ? bytesPerPixel : 0;
		if (!c->bytesPerPixel)
			return ZMBV_NO_MEMORY;
	}
	memset(c->cur, 0, pixelBytes);
	c->comp = comp;
	c->fmt = fmt;
	c->bw = bw;
	c->bh = bh;
	c->vectorBytes = vectorBytes;
	inflateReset(&c->zstream);
	return ZMBV_OK;
}

/* Puts the frame's data in c->data and returns its size; *whole is 0 when some of it could not be had. */
static uint32_t frame_data(Zmbv *c, const uint8_t *buf, uint32_t len, int *whole)
{
	if (!c->comp) {
		const uint32_t size = len < c->dataCapacity ? len : c->dataCapacity;
		memcpy(c->data, buf, size);
		*whole = size == len;
		return size;
	}
	z_stream *z = &c->zstream;
	z->total_in = z->total_out = 0;
	z->next_in = (Bytef *)buf;
	z->avail_in = len;
	z->next_out = c->data;
	z->avail_out = c->dataCapacity;
	const int error = inflate(z, Z_SYNC_FLUSH);
	*whole = error == Z_OK || error == Z_STREAM_END;
	return z->total_out;
}

/* The vectors, then the blocks' XOR data, from src to end. Returns 0 when data ran out; those blocks are only moved. */
static int decode_xor(Zmbv *c, const uint8_t *src, const uint8_t *end)
{
	const int bpp = c->bytesPerPixel, width = c->width, height = c->height;
	const size_t stride = (size_t)width * bpp;
	const int8_t *mvec = (const int8_t *)src;
	int whole = 1;
	src += c->vectorBytes;

	for (int y = 0; y < height; y += c->bh) {
		const int bh = height - y > c->bh ? c->bh : height - y;
		for (int x = 0; x < width; x += c->bw, mvec += 2) {
			const int bw = width - x > c->bw ? c->bw : width - x;
			const int mx = x + (mvec[0] >> 1), my = y + (mvec[1] >> 1);
			const size_t rowBytes = (size_t)bw * bpp;
			uint8_t *const block = c->cur + y * stride + (size_t)x * bpp;

			/* What the vector takes from outside the picture is zero: columns left to right are inside it. */
			const int left = mx < 0 ? -mx : 0;
			const int right = width - mx < bw ? width - mx : bw;
			uint8_t *out = block;
			for (int j = 0; j < bh; j++, out += stride) {
				if (my + j < 0 || my + j >= height || left >= right) {
					memset(out, 0, rowBytes);
					continue;
				}
				const uint8_t *from = c->prev + (my + j) * stride + (size_t)(mx + left) * bpp;
				if (left)
					memset(out, 0, (size_t)left * bpp);
				memcpy(out + left * bpp, from, (size_t)(right - left) * bpp);
				if (right < bw)
					memset(out + right * bpp, 0, (size_t)(bw - right) * bpp);
			}

			if (mvec[0] & 1) {
				if ((size_t)(end - src) < rowBytes * bh) {
					whole = 0;
					src = end;
					continue;
				}
				out = block;
				for (int j = 0; j < bh; j++, out += stride, src += rowBytes)
					for (size_t i = 0; i < rowBytes; i++)
						out[i] ^= src[i];
			}
		}
	}
	return whole;
}
