/*
 * CineForm HD (CFHD) video decoder: YCbCr 4:2:2 in 10 bits, RGB and RGBA in 12, frame by frame or in groups of two.
 *
 * Ported from FFmpeg (libavcodec/cfhd.c, cfhd.h, cfhddata.c and cfhddsp.c, release 8.1):
 *
 *   Copyright (c) 2015-2016 Kieran Kunhya <kieran@kunhya.com>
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
 * The libavcodec framework is replaced by a self-contained handle (CineForm). The planes hold what FFmpeg's do, sample for
 * sample: Y Cb Cr, or G B R A. cineform_pack makes the RGBA16 the readers take.
 *
 * A packet is a row of (tag, value) pairs of 16 bits each, which set the decoder up; behind some of them lie the coefficients
 * of a wavelet band. Three wavelet levels make a picture. A group (transform type 2) has two pictures in one packet, with a
 * temporal level between them; the second picture's own packet, a P sample, says little more than that it is to be shown.
 *
 * Apart from FFmpeg:
 *   - a damaged packet, which FFmpeg drops, shows the bands that were read; what is missing counts as zero
 *   - the coefficients behind a band's end code are zero, where FFmpeg leaves what the buffer held
 *   - a packet that is no P sample says its own transform type; FFmpeg stays with type 2 once it has met it
 *   - a P sample has the bit depth of its group; FFmpeg takes it for 10 bits unless it says otherwise
 *   - Bayer pictures are refused
 *
 * Without a real sample (FFmpeg's encoder writes none of it, and no file here has it): groups and their P samples, interlaced
 * pictures, the peak table, band encoding 5 (lossless), the second pass of a band, difference coding, codebook 0. They agree
 * with FFmpeg on made-up streams (tests/samples/cineform/make_syn.py), which show the port right, not that encoders write such.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
	SAMPLE_TYPE = 1, SAMPLE_INDEX_TABLE = 2, BITSTREAM_MARKER = 4, TRANSFORM_TYPE = 10, CHANNEL_COUNT = 12, SUBBAND_COUNT = 14,
	FRAME_TYPE = 19, IMAGE_WIDTH = 20, IMAGE_HEIGHT = 21, FRAME_INDEX = 23, LOWPASS_WIDTH = 27, LOWPASS_HEIGHT = 28,
	HIGHPASS_WIDTH = 41, HIGHPASS_HEIGHT = 42, SUBBAND_NUMBER = 48, BAND_WIDTH = 49, BAND_HEIGHT = 50, SUBBAND_BAND = 51,
	BAND_ENCODING = 52, QUANTIZATION = 53, BAND_HEADER = 55, CHANNEL_NUMBER = 62, SAMPLE_FLAGS = 68, PRECISION = 70,
	INPUT_FORMAT = 71, BAND_CODING_FLAGS = 72, PEAK_LEVEL = 74, PEAK_OFFSET_LOW = 75, PEAK_OFFSET_HIGH = 76,
	BAND_SECOND_PASS = 82, ENCODED_FORMAT = 84, DISPLAY_HEIGHT = 85,
};
enum { COEFFICIENT_SEGMENT = 0x0F0F };		// the value of BITSTREAM_MARKER before the lowpass band

enum {
	BANDS = 10, BANDS_GROUP = 17,
	LEVELS = 3, LEVELS_GROUP = 6,
	NO_BAND = 255,				// a SUBBAND_BAND that has no coefficients
	PADDING = 64,				// zeroed bytes behind the packet
	MAX_SIDE = 65535,
	VLC_BITS = 12,				// codes up to this long are found in one step
};

// The numbers of the first four are the stream's.
enum { FORMAT_NONE = 0, FORMAT_YCBCR422 = 1, FORMAT_BAYER = 2, FORMAT_RGB = 3, FORMAT_RGBA = 4 };

// What the decode returns; cineform_decode_core.js has the same numbers. CFHD_DAMAGED: there is a picture, not all of it as it was.
enum { CFHD_OK = 0, CFHD_INVALID = -1, CFHD_UNSUPPORTED = -2, CFHD_NO_MEMORY = -3, CFHD_DAMAGED = -4 };

// Why a packet is unsupported.
enum { WHY_NONE = 0, WHY_BAYER, WHY_FORMAT, WHY_CHANNELS, WHY_SUBBANDS, WHY_TRANSFORM };

// An entry: the code's length in the low 5 bits, above it 9 bits of level + 255, above them the run, 0 for the end of the band.
struct Vlc {
	uint32_t fast[1 << VLC_BITS];		// 0: a code longer than VLC_BITS
	int count;
	uint32_t start[528];			// the codes in rising order, from the top bit down
	uint32_t code[528];
};

struct RunLevel { uint16_t run; uint8_t level, length; };

struct Band {
	int width, height, stride;
	int max_width, max_height;		// what the buffer has room for
	int read;
};

struct Plane {
	int width, height, stride;		// of the wavelets
	int16_t *coefficients;
	int16_t *temp;
	size_t size;				// of each, in samples
	int16_t *band_data[BANDS_GROUP];
	int16_t *l_h[10];			// what the vertical filters leave, and in a group the lowpass pictures
	Band band[LEVELS_GROUP][4];
	uint16_t *picture;
	int picture_stride, picture_width;	// in samples
};

struct Peak { int level, offset, base; };

struct CineForm {
	int width, height;			// the container's
	const uint8_t *data;			// the packet
	int size, pos;

	// This packet
	int planes, frame_type, frame_index, sample_type, transform_type;
	int coded_width, coded_height, coded_format, cropped_height;
	int bits, band_encoding, channel, quantization, codebook, difference_coding;
	int subband, level, band_index;		// SUBBAND_NUMBER, its level, SUBBAND_BAND
	int has_header;
	Peak peak;
	int why, why_value;

	// From packet to packet
	int progressive;
	int a_width, a_height, a_format, a_transform_type;	// what the buffers are for
	int shown_height;
	int picture_bits;
	int has_picture;
	Plane plane[4];

	int16_t dequant[2][511];		// by level + 255
	Vlc vlc9, vlc18;

	uint8_t *input;
	size_t input_capacity;
	uint16_t *out;
	size_t out_capacity;
};

static int read_packet(CineForm *f);
static int start_picture(CineForm *f);
static int read_lowpass(CineForm *f);
static int read_band(CineForm *f, int second_pass);
static int is_p_sample(const uint8_t *data, int size);
static int alloc_buffers(CineForm *f);
static void free_buffers(CineForm *f);
static int is_complete(const CineForm *f);
static void complete_bands(Plane *p);
static int reconstruct_frame(CineForm *f, Plane *p, Plane *dst, int is_alpha);
static int reconstruct_group(CineForm *f, Plane *p, Plane *dst, int second);
static void fill_plane(const CineForm *f, Plane *p, int index);
static void build_vlc(Vlc *vlc, const RunLevel *codes, int count);
static void pack_rgb(const CineForm *f, uint16_t *out);
static int pack_from_ycbcr(const CineForm *f, uint16_t *out, float kr, float kb, int full_range);
extern const RunLevel codes9[74], codes18[264];

static inline int rb16(const uint8_t *p) { return p[0] << 8 | p[1]; }
static inline uint32_t rb32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return __builtin_bswap32(v); }
static inline int align(int v, int a) { return (v + a - 1) & ~(a - 1); }
static inline int min_int(int a, int b) { return a < b ? a : b; }
static inline int clip_bits(int v, int bits) { const int max = (1 << bits) - 1; return v < 0 ? 0 : v > max ? max : v; }
static inline int plane_count(int format) { return format == FORMAT_RGBA || format == FORMAT_BAYER ? 4 : 3; }
// The channels come as Y Cr Cb and G R B; the planes are Y Cb Cr and G B R.
static inline int plane_of_channel(int channel) { return channel == 1 ? 2 : channel == 2 ? 1 : channel; }

extern "C" {

void cineform_close(CineForm *f)
{
	if (!f) return;
	free_buffers(f);
	free(f->input);
	free(f->out);
	free(f);
}

// width, height: the container's, the size of what cineform_pack returns.
CineForm *cineform_open(int width, int height)
{
	if (width <= 0 || height <= 0 || width > MAX_SIDE || height > MAX_SIDE) return nullptr;
	CineForm *f = (CineForm *)calloc(1, sizeof(CineForm));
	if (!f) return nullptr;
	f->width = width;
	f->height = height;
	f->a_transform_type = f->transform_type = -1;

	for (int i = 0; i < 64; i++) {
		int v = i;
		if (v >= 40) {
			if (v >= 54) v = ((v - 54) << 2) + 54;
			v = ((v - 40) << 2) + 40;
		}
		f->dequant[0][255 + i] = v;
		f->dequant[0][255 - i] = -v;
	}
	for (int i = 0; i < 256; i++) {
		const int v = i + (int)((768LL * i * i * i) / (256 * 256 * 256));
		f->dequant[1][255 + i] = v;
		f->dequant[1][255 - i] = -v;
	}
	build_vlc(&f->vlc9, codes9, 74);
	build_vlc(&f->vlc18, codes18, 264);
	return f;
}

// Where the caller puts `size` bytes of a packet, or null.
uint8_t *cineform_input(CineForm *f, int size)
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

// The format a packet's header states, FORMAT_NONE where it has none. Decodes nothing.
int cineform_probe(const CineForm *f, int size)
{
	if (!f->input) return FORMAT_NONE;
	int format = FORMAT_YCBCR422;
	for (int pos = 0; pos + 4 <= size; pos += 4) {
		const int tag = rb16(f->input + pos), value = rb16(f->input + pos + 2);
		if (tag == SAMPLE_INDEX_TABLE) {
			if (value > (size - pos) / 4) return FORMAT_NONE;
			pos += value * 4;
		} else if (tag == INPUT_FORMAT && format == FORMAT_YCBCR422) {
			format = value >= 100 && value <= 105 ? FORMAT_BAYER : value >= 122 && value <= 128 ? FORMAT_RGB : value == 30 ? FORMAT_RGBA : format;
		} else if (tag == ENCODED_FORMAT) {
			format = value >= FORMAT_YCBCR422 && value <= FORMAT_RGBA ? value : FORMAT_NONE;
		} else if (tag == BITSTREAM_MARKER && value == COEFFICIENT_SEGMENT) {
			return format;
		}
	}
	return FORMAT_NONE;
}

int cineform_decode(CineForm *f, int size)
{
	f->why = WHY_NONE;
	if (!f->input || size < 4) return CFHD_INVALID;
	f->data = f->input;
	f->size = size;
	f->pos = 0;

	const int is_p = is_p_sample(f->data, size);
	int ret = read_packet(f);
	if (ret == CFHD_UNSUPPORTED && (f->has_picture || f->has_header)) ret = CFHD_INVALID;	// what decoded so far is damaged
	if (ret == CFHD_UNSUPPORTED || ret == CFHD_NO_MEMORY || !f->has_header) return ret < 0 ? ret : CFHD_INVALID;

	const int complete = is_complete(f);
	int damaged = ret < 0 || !complete;
	const int planes = plane_count(f->a_format);
	if (f->a_transform_type == 2) {
		// Two pictures hang on these bands: one of another group is better than half of one.
		if (!complete) return CFHD_INVALID;
		for (int i = 0; i < planes; i++) {
			if (!reconstruct_group(f, &f->plane[i], &f->plane[plane_of_channel(i)], is_p)) return CFHD_INVALID;
		}
	} else {
		if (is_p) return CFHD_INVALID;
		for (int i = 0; i < planes; i++) {
			const int to = plane_of_channel(i);
			if (!complete) complete_bands(&f->plane[i]);
			if (!f->plane[i].band[0][0].read || !reconstruct_frame(f, &f->plane[i], &f->plane[to], f->a_format == FORMAT_RGBA && i == 3)) {
				fill_plane(f, &f->plane[to], to);
				damaged = 1;
			}
		}
	}
	f->picture_bits = f->bits;
	f->has_picture = 1;
	return damaged ? CFHD_DAMAGED : CFHD_OK;
}

// int32[8]: format, coded width, coded height, height shown, bits, has a picture, why unsupported and the value that is.
void cineform_info(const CineForm *f, int32_t *out)
{
	out[0] = f->a_format;
	out[1] = f->a_width;
	out[2] = f->a_height;
	out[3] = f->shown_height;
	out[4] = f->picture_bits;
	out[5] = f->has_picture;
	out[6] = f->why;
	out[7] = f->why_value;
}

const uint16_t *cineform_plane(const CineForm *f, int i) { return i >= 0 && i < 4 ? f->plane[i].picture : nullptr; }
int cineform_stride(const CineForm *f, int i) { return i >= 0 && i < 4 ? f->plane[i].picture_stride : 0; }

// The picture as RGBA16 of the container's size, or null. kr, kb: the luma coefficients of the YCbCr. A coded picture may be
// wider or higher than the container's, which is cut off; what it lacks is black.
uint16_t *cineform_pack(CineForm *f, float kr, float kb, int full_range)
{
	if (!f->has_picture || !f->plane[0].picture) return nullptr;
	const size_t need = (size_t)f->width * f->height * 4;
	if (need > SIZE_MAX / 2) return nullptr;
	if (need > f->out_capacity) {
		free(f->out);
		f->out = (uint16_t *)malloc(need * 2);
		f->out_capacity = f->out ? need : 0;
		if (!f->out) return nullptr;
	}
	if (f->a_width < f->width || f->shown_height < f->height) {
		for (size_t i = 0; i < need; i += 4) {
			f->out[i] = f->out[i + 1] = f->out[i + 2] = 0;
			f->out[i + 3] = 65535;
		}
	}
	if (f->a_format != FORMAT_YCBCR422) pack_rgb(f, f->out);
	else if (pack_from_ycbcr(f, f->out, kr, kb, full_range) < 0) return nullptr;
	return f->out;
}

}	// extern "C"

// ---------------------------------------------------------------- the packet (cfhd.c)

// The second picture of a group: SAMPLE_TYPE, a packet's first tag, is 1.
static int is_p_sample(const uint8_t *data, int size)
{
	return size >= 4 && rb16(data) == SAMPLE_TYPE && rb16(data + 2) == 1;
}

static void start_channel(CineForm *f, int channel)
{
	f->channel = channel;
	f->subband = f->level = f->band_index = 0;
}

static int unsupported(CineForm *f, int why, int value)
{
	f->why = why;
	f->why_value = value;
	return CFHD_UNSUPPORTED;
}

static inline Band *this_band(CineForm *f) { return &f->plane[f->channel].band[f->level][f->subband]; }

// The tags of f->data and the bands behind them.
static int read_packet(CineForm *f)
{
	f->coded_width = f->coded_height = f->cropped_height = 0;
	f->coded_format = FORMAT_YCBCR422;
	f->planes = 3;
	f->bits = 10;
	f->quantization = 1;
	f->codebook = f->difference_coding = f->band_encoding = 0;
	f->frame_type = f->sample_type = f->frame_index = 0;
	f->has_header = 0;
	f->peak.level = f->peak.offset = f->peak.base = 0;
	start_channel(f, 0);
	f->transform_type = is_p_sample(f->data, f->size) ? f->a_transform_type : -1;

	while (f->size - f->pos >= 4) {
		const int tag = (int16_t)rb16(f->data + f->pos), value = rb16(f->data + f->pos + 2);
		const int abs_tag = tag < 0 ? -tag : tag;
		f->pos += 4;
		int band_pass = 0;

		switch (tag) {
		case SAMPLE_FLAGS: f->progressive = value & 1; break;
		case SAMPLE_TYPE: f->sample_type = value; break;
		case FRAME_TYPE: f->frame_type = value; break;
		case FRAME_INDEX: f->frame_index = value; break;
		case IMAGE_WIDTH: f->coded_width = value; break;
		case IMAGE_HEIGHT: f->coded_height = value; break;
		case -DISPLAY_HEIGHT: f->cropped_height = value; break;
		case CHANNEL_COUNT:
			if (value > 4) return unsupported(f, WHY_CHANNELS, value);
			break;
		case SUBBAND_COUNT:
			if (value != BANDS && value != BANDS_GROUP) return unsupported(f, WHY_SUBBANDS, value);
			break;
		case TRANSFORM_TYPE:
			if (value > 2) return CFHD_INVALID;
			if (value == 1) return unsupported(f, WHY_TRANSFORM, value);
			if (f->transform_type == -1) f->transform_type = value;	// the first one counts
			break;
		case SAMPLE_INDEX_TABLE:
			if (value > (f->size - f->pos) / 4) return CFHD_INVALID;
			f->pos += value * 4;
			break;
		case INPUT_FORMAT:
			if (f->coded_format == FORMAT_NONE || f->coded_format == FORMAT_YCBCR422) {
				f->coded_format = value >= 100 && value <= 105 ? FORMAT_BAYER : value >= 122 && value <= 128 ? FORMAT_RGB
					: value == 30 ? FORMAT_RGBA : FORMAT_YCBCR422;
				f->planes = plane_count(f->coded_format);
			}
			break;
		case ENCODED_FORMAT:
			if (value < FORMAT_YCBCR422 || value > FORMAT_RGBA) return unsupported(f, WHY_FORMAT, value);
			f->coded_format = value;
			f->planes = plane_count(value);
			break;
		case PRECISION:
			if (value != 10 && value != 12) return CFHD_INVALID;
			f->bits = value;
			break;

		case CHANNEL_NUMBER: start_channel(f, value); break;
		case LOWPASS_WIDTH: f->plane[f->channel].band[0][0].width = f->plane[f->channel].band[0][0].stride = value; break;
		case LOWPASS_HEIGHT: f->plane[f->channel].band[0][0].height = value; break;
		case SUBBAND_NUMBER:
			if (f->subband != 0 && value == 1 && f->transform_type >= 0) {
				const int levels = f->transform_type == 0 ? LEVELS : LEVELS_GROUP;
				if (f->level + 1 >= levels) return CFHD_INVALID;
				f->level++;
			}
			if (value > 3) return CFHD_INVALID;
			f->subband = value;
			break;
		case SUBBAND_BAND:
			if (value >= (f->transform_type == 2 ? BANDS_GROUP : BANDS) && !(f->transform_type == 2 && value == NO_BAND)) return CFHD_INVALID;
			if (f->transform_type >= 0) f->band_index = value;
			break;
		case HIGHPASS_WIDTH:
		case BAND_WIDTH:
			if (value < 3) return CFHD_INVALID;
			this_band(f)->width = value;
			this_band(f)->stride = align(value, 8);
			break;
		case HIGHPASS_HEIGHT:
		case BAND_HEIGHT:
			if (value < 3) return CFHD_INVALID;
			this_band(f)->height = value;
			break;
		case BAND_ENCODING:
			if (!value || value > 5) return CFHD_INVALID;
			f->band_encoding = value;
			break;
		case QUANTIZATION: f->quantization = value; break;
		case BAND_CODING_FLAGS:
			f->codebook = value & 15;
			f->difference_coding = value >> 4 & 1;
			break;
		case -PEAK_OFFSET_LOW:
		case -PEAK_OFFSET_HIGH:
			f->peak.offset = tag == -PEAK_OFFSET_LOW ? (int)((uint32_t)f->peak.offset & 0xFFFF0000u) | value
				: (int)((uint32_t)value << 16 | ((uint32_t)f->peak.offset & 0xFFFF));
			f->peak.base = f->pos;
			f->peak.level = 0;
			break;
		case -PEAK_LEVEL:
			if (f->peak.offset) {
				f->peak.level = value;
				if (f->peak.offset < 4 - f->peak.base || f->peak.offset > 4 + f->size - f->peak.base) {
					f->peak.level = 0;
					return CFHD_INVALID;
				}
				f->peak.base += f->peak.offset - 4;
			}
			break;
		case BAND_HEADER: band_pass = 1; break;
		case BAND_SECOND_PASS: band_pass = 2; break;
		default:
			if (abs_tag >= 0x4000 && abs_tag <= 0x40FF) {	// a chunk to skip, `value` long
				if (abs_tag == 0x4001) f->peak.level = 0;
				f->pos = min_int(f->size, f->pos + value * 4);
			}
		}

		if (f->channel >= f->planes) return CFHD_INVALID;
		if (f->has_header && (f->coded_width || f->coded_height || f->coded_format != FORMAT_NONE)) return CFHD_INVALID;

		const int is_lowpass = tag == BITSTREAM_MARKER && value == COEFFICIENT_SEGMENT;
		if (is_lowpass && f->coded_format != FORMAT_NONE) {
			const int ret = start_picture(f);
			if (ret < 0) return ret;
		} else if (tag == FRAME_INDEX && value == 1 && f->sample_type == 1 && f->frame_type == 2) {
			// A P sample: its picture came with the group before it.
			if (f->a_transform_type != 2) return CFHD_INVALID;
			f->bits = f->picture_bits;
			f->has_header = 1;
			f->coded_width = f->coded_height = 0;
			f->coded_format = FORMAT_NONE;
		}

		if (f->band_index == NO_BAND || !(is_lowpass || band_pass)) continue;
		if (!f->has_header || f->transform_type != f->a_transform_type) return CFHD_INVALID;
		const int ret = is_lowpass ? read_lowpass(f) : read_band(f, band_pass == 2);
		if (ret < 0) return ret;
	}
	return CFHD_OK;
}

// The header is over: the first band of the first channel begins.
static int start_picture(CineForm *f)
{
	if (f->coded_format == FORMAT_BAYER) return unsupported(f, WHY_BAYER, 0);
	if (f->transform_type < 0) return CFHD_INVALID;
	const Band *lowpass = &f->plane[f->channel].band[0][0];
	if (!f->coded_width) f->coded_width = f->a_width ? f->a_width : lowpass->width * 8;
	if (!f->coded_height) f->coded_height = f->a_height ? f->a_height : lowpass->height * 8;

	if (f->a_width != f->coded_width || f->a_height != f->coded_height || f->a_format != f->coded_format || f->a_transform_type != f->transform_type) {
		// The lowpass band has 2 bytes for 64 pixels, uncompressed: a size far beyond that is a damaged one, not to be allocated.
		if (f->coded_width > MAX_SIDE || f->coded_height > MAX_SIDE || f->coded_width < 16 || f->coded_height < 16 ||
			(int64_t)f->coded_width * f->coded_height > 64LL * f->size) return CFHD_INVALID;
		free_buffers(f);
		if (!alloc_buffers(f)) {
			free_buffers(f);
			return CFHD_NO_MEMORY;
		}
	}
	if (f->cropped_height > f->a_height) return CFHD_INVALID;
	f->shown_height = f->cropped_height ? f->cropped_height : f->a_height;
	for (int i = 0; i < 4; i++) {
		for (int level = 0; level < LEVELS_GROUP; level++) {
			for (int o = 0; o < 4; o++) f->plane[i].band[level][o].read = 0;
		}
	}
	f->coded_width = f->coded_height = 0;
	f->coded_format = FORMAT_NONE;
	f->has_header = 1;
	return CFHD_OK;
}

// FFmpeg repeats the last row of an odd height, but behind the rows it has read, where the next bands go.
static int read_lowpass(CineForm *f)
{
	Band *band = &f->plane[f->channel].band[0][0];
	int16_t *out = f->plane[f->channel].band_data[f->band_index];
	const int width = band->width, height = band->height;
	if (width < 3 || width > band->max_width || height < 3 || height > band->max_height) return CFHD_INVALID;

	const int count = width * height, there = min_int(count, (f->size - f->pos) / 2);
	const uint8_t *in = f->data + f->pos;
	for (int i = 0; i < there; i++) out[i] = (int16_t)rb16(in + i * 2);
	for (int i = there; i < count; i++) out[i] = i < width ? 0 : out[i - width];	// cut: the row above goes on
	f->pos += there * 2;
	f->pos = min_int(f->size, f->pos + (f->pos & 3));
	band->read = 1;
	return there == count ? CFHD_OK : CFHD_INVALID;
}

static inline uint32_t find_code(const Vlc *vlc, uint32_t bits)
{
	const uint32_t fast = vlc->fast[bits >> (32 - VLC_BITS)];
	if (fast) return fast;
	int low = 0, high = vlc->count - 1;
	while (low < high) {
		const int middle = (low + high + 1) >> 1;
		if (vlc->start[middle] <= bits) low = middle;
		else high = middle - 1;
	}
	return vlc->code[low];
}

// The coefficients of f->band_index: runs and levels up to an end code. The second pass of a band adds the high bytes.
static int read_band(CineForm *f, int second_pass)
{
	Plane *plane = &f->plane[f->channel];
	Band *band = this_band(f);
	int16_t *const first = plane->band_data[f->band_index];
	if (band->height > band->max_height || band->width > band->max_width || band->width < 3 || band->height < 3 ||
		(int64_t)band->height * band->stride > (int64_t)band->max_height * band->max_width) return CFHD_INVALID;
	const int expected = band->height * band->stride;
	if (second_pass && !band->read) memset(first, 0, expected * sizeof(*first));

	if (f->codebook == 0 && f->transform_type == 2 && f->band_index == 7) f->codebook = 1;
	const Vlc *vlc = f->codebook ? &f->vlc18 : &f->vlc9;
	const uint16_t q = (uint16_t)f->quantization;
	int16_t values[511];
	for (int i = 0; i < 511; i++) {
		const int level = f->band_encoding == 5 ? i - 255 : f->codebook <= 1 ? f->dequant[f->codebook][i] * q : (i - 255) * q;
		values[i] = (int16_t)level;
	}

	const uint8_t *const in = f->data + f->pos;
	const uint8_t *next = in, *const end = f->data + f->size;
	uint64_t cache = 0;			// the next bits, from the top
	int cached = 0, count = 0, ret = CFHD_OK;
	for (;;) {
		if (cached < 32) {
			if (next >= end + 8) { ret = CFHD_INVALID; break; }	// the padding: an end inside it is found below
			cache |= (uint64_t)rb32(next) << (32 - cached);
			next += 4;
			cached += 32;
		}
		const uint32_t code = find_code(vlc, (uint32_t)(cache >> 32));
		const int length = code & 31, run = code >> 14;
		cache <<= length;
		cached -= length;
		if (!run) break;
		if (run > expected - count) { ret = CFHD_INVALID; break; }
		const int16_t value = values[code >> 5 & 511];
		if (second_pass) {
			for (int i = 0; i < run; i++, count++) {
				first[count] = (int16_t)((uint32_t)(int16_t)(first[count] | (int16_t)((uint32_t)value << 8)) * q);
			}
		} else if (run == 1) {
			first[count++] = value;
		} else {
			for (int i = 0; i < run; i++) first[count + i] = value;
			count += run;
		}
	}
	if (!second_pass) memset(first + count, 0, (expected - count) * sizeof(*first));
	band->read = 1;
	if (ret < 0) return ret;

	if (f->peak.level) {
		for (int i = 0; i < count; i++) {
			if (abs(first[i]) <= f->peak.level) continue;
			const int there = f->size - f->peak.base >= 2;
			first[i] = there ? (int16_t)(f->data[f->peak.base] | f->data[f->peak.base + 1] << 8) : 0;
			if (there) f->peak.base += 2;
		}
	}
	if (f->difference_coding) {	// FFmpeg takes the rows as `width` apart, not as `stride`
		int16_t *row = first;
		for (int y = 0; y < band->height; y++, row += band->width) {
			for (int x = 1; x < band->width; x++) row[x] = (int16_t)(row[x] + row[x - 1]);
		}
	}
	f->codebook = 0;

	const int64_t bytes = (((next - in) * 8 - cached + 7) / 8 + 3) & ~3LL;
	if (bytes > f->size - f->pos) {
		f->pos = f->size;
		return CFHD_INVALID;
	}
	f->pos += (int)bytes;
	return CFHD_OK;
}

static int is_complete(const CineForm *f)
{
	const int group = f->a_transform_type == 2;
	for (int i = 0; i < plane_count(f->a_format); i++) {
		for (int level = 0; level < (group ? LEVELS_GROUP : LEVELS); level++) {
			if (group && (level == 2 || level == 5)) continue;
			for (int o = level ? 1 : 0; o < 4; o++) {
				if (!f->plane[i].band[level][o].read) return 0;
			}
		}
	}
	return 1;
}

// A damaged frame: zeros for the bands that were not read, of the size that follows from the level below.
static void complete_bands(Plane *p)
{
	int width = p->band[0][0].width, height = p->band[0][0].height;
	for (int level = 0; level < LEVELS; level++) {
		Band *band = p->band[level];
		if (!band[1].read) {
			band[1].width = min_int(width, band[1].max_width);
			band[1].height = min_int(height, band[1].max_height);
			band[1].stride = align(band[1].width, 8);
		}
		for (int o = 1; o < 4; o++) {
			if (!band[o].read) memset(p->band_data[level * 3 + o], 0, (size_t)band[o].max_width * band[o].max_height * sizeof(int16_t));
		}
		width = band[1].width * 2;
		height = band[1].height * 2;
	}
}

static void free_buffers(CineForm *f)
{
	for (int i = 0; i < 4; i++) {
		Plane *p = &f->plane[i];
		free(p->coefficients);
		free(p->temp);
		free(p->picture);
		p->coefficients = p->temp = nullptr;
		p->picture = nullptr;
		for (int level = 0; level < LEVELS_GROUP; level++) {
			for (int o = 0; o < 4; o++) p->band[level][o].max_width = p->band[level][o].max_height = p->band[level][o].read = 0;
		}
	}
	f->a_width = f->a_height = f->a_format = 0;
	f->a_transform_type = -1;
	f->has_picture = 0;
}

static int alloc_buffers(CineForm *f)
{
	const int group = f->transform_type == 2;
	f->a_transform_type = f->transform_type;
	f->a_width = f->coded_width;
	f->a_height = f->coded_height;
	f->a_format = f->coded_format;

	for (int i = 0; i < plane_count(f->a_format); i++) {
		Plane *p = &f->plane[i];
		const int halved = i && f->a_format == FORMAT_YCBCR422;
		p->width = f->a_width >> halved;
		p->height = f->a_height;
		const size_t w8 = align(p->width / 8, 8) + 64, h8 = align(p->height, 8) / 8;
		const size_t w4 = w8 * 2, h4 = h8 * 2, w2 = w4 * 2, h2 = h4 * 2;
		p->stride = (int)w8 * 8;
		p->size = h8 * 8 * p->stride * (group ? 2 : 1);
		p->coefficients = (int16_t *)calloc(p->size, sizeof(int16_t));
		p->temp = (int16_t *)calloc(p->size, sizeof(int16_t));
		p->picture_width = (f->a_width + halved) >> halved;
		p->picture_stride = align(p->picture_width, 16);
		p->picture = (uint16_t *)malloc((size_t)p->picture_stride * p->height * sizeof(uint16_t));
		if (!p->coefficients || !p->temp || !p->picture) return 0;
		fill_plane(f, p, i);

		int16_t **band = p->band_data, *const base = p->coefficients;
		band[0] = base;
		band[1] = base + 2 * w8 * h8;
		band[2] = base + 1 * w8 * h8;
		band[3] = base + 3 * w8 * h8;
		band[4] = base + 2 * w4 * h4;
		band[5] = base + 1 * w4 * h4;
		band[6] = base + 3 * w4 * h4;
		if (group) {
			int16_t *const second = base + 4 * w2 * h2;
			band[7] = second;
			band[8] = second + 2 * w4 * h4;
			band[9] = second + 1 * w4 * h4;
			band[10] = second + 3 * w4 * h4;
			band[11] = second + 2 * w2 * h2;
			band[12] = second + 1 * w2 * h2;
			band[13] = second + 3 * w2 * h2;
			band[14] = base + 2 * w2 * h2;
			band[15] = base + 1 * w2 * h2;
			band[16] = base + 3 * w2 * h2;
		} else {
			band[7] = base + 2 * w2 * h2;
			band[8] = base + 1 * w2 * h2;
			band[9] = base + 3 * w2 * h2;
		}
		for (int level = 0; level < (group ? LEVELS_GROUP : LEVELS); level++) {
			const int shift = !group ? level : level < 1 ? 0 : level < 3 ? 1 : 2;
			for (int o = 0; o < 4; o++) {
				p->band[level][o].max_width = (int)w8 << shift;
				p->band[level][o].max_height = (int)h8 << shift;
			}
		}
		p->l_h[0] = p->l_h[3] = p->l_h[6] = p->temp;	// 2 and 5 are the bands' own memory
		p->l_h[1] = p->temp + 2 * w8 * h8;
		p->l_h[4] = p->temp + 2 * w4 * h4;
		p->l_h[7] = p->temp + 2 * w2 * h2;
		if (group) {
			p->l_h[8] = p->temp + 4 * w2 * h2;
			p->l_h[9] = p->temp + 6 * w2 * h2;
		}
	}
	return 1;
}

// Where nothing was read: gray in YCbCr, black in RGB, opaque.
static void fill_plane(const CineForm *f, Plane *p, int index)
{
	const uint16_t value = f->a_format == FORMAT_YCBCR422 ? (index ? 1 << (f->bits - 1) : 1 << (f->bits - 4)) : index == 3 ? (1 << f->bits) - 1 : 0;
	const size_t count = (size_t)p->picture_stride * p->height;
	for (size_t i = 0; i < count; i++) p->picture[i] = value;
}

// ---------------------------------------------------------------- the wavelet (cfhddsp.c)

// Two rows out of each row of low and high, height >= 3.
static void vert_filter(int16_t *out, int out_stride, const int16_t *low, int low_stride, const int16_t *high, int high_stride, int width, int height)
{
	for (int y = 0; y < height; y++) {
		const int16_t *__restrict l = low + (size_t)y * low_stride, *__restrict h = high + (size_t)y * high_stride;
		int16_t *__restrict even = out + (size_t)y * 2 * out_stride, *__restrict odd = even + out_stride;
		if (y == 0) {
			const int16_t *l1 = l + low_stride, *l2 = l1 + low_stride;
			for (int x = 0; x < width; x++) {
				even[x] = ((int16_t)((11 * l[x] - 4 * l1[x] + l2[x] + 4) >> 3) + h[x]) >> 1;
				odd[x] = ((int16_t)((5 * l[x] + 4 * l1[x] - l2[x] + 4) >> 3) - h[x]) >> 1;
			}
		} else if (y == height - 1) {
			const int16_t *l1 = l - low_stride, *l2 = l1 - low_stride;
			for (int x = 0; x < width; x++) {
				even[x] = ((int16_t)((5 * l[x] + 4 * l1[x] - l2[x] + 4) >> 3) + h[x]) >> 1;
				odd[x] = ((int16_t)((11 * l[x] - 4 * l1[x] + l2[x] + 4) >> 3) - h[x]) >> 1;
			}
		} else {
			const int16_t *before = l - low_stride, *after = l + low_stride;
			for (int x = 0; x < width; x++) {
				even[x] = (((before[x] - after[x] + 4) >> 3) + l[x] + h[x]) >> 1;
				odd[x] = (((after[x] - before[x] + 4) >> 3) + l[x] - h[x]) >> 1;
			}
		}
	}
}

// One row twice as wide as low and high, width >= 3. bits: clip to that many, 0 for the inner levels.
template <bool CLIP> static void horiz_row(int16_t *__restrict out, const int16_t *__restrict low, const int16_t *__restrict high, int width, int bits)
{
	const int max = (1 << bits) - 1;
	auto store = [&](int v) {
		v = (int16_t)(v >> 1);
		if (CLIP) v = v < 0 ? 0 : v > max ? max : v;
		return (int16_t)v;
	};
	out[0] = store((int16_t)((11 * low[0] - 4 * low[1] + low[2] + 4) >> 3) + high[0]);
	out[1] = store((int16_t)((5 * low[0] + 4 * low[1] - low[2] + 4) >> 3) - high[0]);
	for (int i = 1; i < width - 1; i++) {
		out[2 * i] = store(((low[i - 1] - low[i + 1] + 4) >> 3) + low[i] + high[i]);
		out[2 * i + 1] = store(((low[i + 1] - low[i - 1] + 4) >> 3) + low[i] - high[i]);
	}
	const int i = width - 1;
	out[2 * i] = store((int16_t)((5 * low[i] + 4 * low[i - 1] - low[i - 2] + 4) >> 3) + high[i]);
	out[2 * i + 1] = store((int16_t)((11 * low[i] - 4 * low[i - 1] + low[i - 2] + 4) >> 3) - high[i]);
}

// out_stride: of low's rows; a row of the output takes two.
static void horiz_filter(int16_t *out, int out_stride, const int16_t *low, int low_stride, const int16_t *high, int high_stride, int width, int height)
{
	for (int y = 0; y < height; y++) {
		horiz_row<false>(out, low, high, width, 0);
		out += out_stride * 2;
		low += low_stride;
		high += high_stride;
	}
}

static void times_four(int16_t *data, int stride, int width, int height)
{
	for (int y = 0; y < height; y++, data += stride) {
		for (int x = 0; x < width; x++) data[x] = (int16_t)(data[x] * 4);
	}
}

// The lowpass picture of the next level: band[0..3] are the lowpass band and the three beside it, as they lie in band_data.
static void inverse_level(Plane *p, int16_t *out, int16_t *low, int low_stride, int first, int l_h, const Band *band, int width, int height)
{
	const int stride = band->max_width;
	int16_t *const l = p->l_h[l_h], *const h = p->l_h[l_h + 1];
	vert_filter(l, stride, low, low_stride, p->band_data[first + 1], band->stride, width, height);
	vert_filter(h, stride, p->band_data[first], band->stride, p->band_data[first + 2], band->stride, width, height);
	horiz_filter(out, stride, l, stride, h, stride, width, height * 2);
}

static int fits(const Band *band, int width, int height)
{
	return width >= 3 && height >= 3 && width <= band->max_width && height <= band->max_height && band->stride && band->width <= band->max_width &&
		(int64_t)height * band->stride <= (int64_t)band->max_width * band->max_height;
}

// The rows of dst out of the two halves the vertical filter left.
static void write_progressive(const CineForm *f, Plane *dst, const int16_t *low, const int16_t *high, int stride, int width, int is_alpha)
{
	int16_t *out = (int16_t *)dst->picture;
	for (int y = 0; y < dst->height; y++) {
		horiz_row<true>(out, low, high, width, f->bits);
		if (is_alpha) {
			for (int x = 0; x < width * 2; x++) out[x] = clip_bits((out[x] - 256) * 8 * 9400 >> 16, 12);
		}
		low += stride;
		high += stride;
		out += dst->picture_stride;
	}
}

// Two fields, whose sum and difference the last level is. FFmpeg clips to 10 bits here, of 12 too.
static void write_interlaced(Plane *dst, const int16_t *low, const int16_t *high, int stride, int width)
{
	uint16_t *out = dst->picture;
	for (int y = 0; y < dst->height / 2; y++) {
		uint16_t *const odd = out + dst->picture_stride;
		for (int x = 0; x < width * 2; x++) {
			out[x] = clip_bits((int16_t)((low[x] - high[x]) / 2), 10);
			odd[x] = clip_bits((int16_t)((low[x] + high[x]) / 2), 10);
		}
		low += stride * 2;
		high += stride * 2;
		out += dst->picture_stride * 2;
	}
}

static int reconstruct_frame(CineForm *f, Plane *p, Plane *dst, int is_alpha)
{
	int16_t *const lowpass = p->band_data[0];
	const Band *band = &p->band[0][1];
	int width = p->band[0][0].width, height = p->band[0][0].height;
	if (!fits(band, width, height)) return 0;
	inverse_level(p, lowpass, lowpass, width, 1, 0, band, width, height);
	if (f->bits == 12) times_four(lowpass, band->max_width * 2, width * 2, height * 2);

	band = &p->band[1][1];
	width = band->width;
	height = band->height;
	if (!fits(band, width, height)) return 0;
	inverse_level(p, lowpass, lowpass, band->max_width, 4, 3, band, width, height);
	times_four(lowpass, band->max_width * 2, width * 2, height * 2);

	band = &p->band[2][1];
	width = band->width;
	height = band->height;
	if (!fits(band, width, height) || width * 2 > p->width) return 0;
	const int stride = band->max_width, high_stride = band->stride;
	int16_t *const low = p->l_h[6], *const high = p->l_h[7];
	if (f->progressive) {
		vert_filter(low, stride, lowpass, stride, p->band_data[8], high_stride, width, height);
		vert_filter(high, stride, p->band_data[7], high_stride, p->band_data[9], high_stride, width, height);
		write_progressive(f, dst, low, high, stride, width, is_alpha);
	} else {
		horiz_filter(low, stride, lowpass, stride, p->band_data[7], high_stride, width, height);
		horiz_filter(high, stride, p->band_data[8], high_stride, p->band_data[9], high_stride, width, height);
		write_interlaced(dst, low, high, stride, width);
	}
	return 1;
}

// One of the two pictures of a group. Without a real sample: as FFmpeg has it.
static int reconstruct_group(CineForm *f, Plane *p, Plane *dst, int second)
{
	const Band *band = &p->band[0][1];
	int width = p->band[0][0].width, height = p->band[0][0].height;
	if (!fits(band, width, height)) return 0;
	inverse_level(p, p->l_h[7], p->band_data[0], width, 1, 0, band, width, height);
	if (f->bits == 12) times_four(p->l_h[7], band->max_width * 2, width * 2, height * 2);

	band = &p->band[1][1];
	width = band->width;
	height = band->height;
	if (!fits(band, width, height)) return 0;
	inverse_level(p, p->l_h[7], p->l_h[7], band->max_width, 4, 3, band, width, height);
	times_four(p->l_h[7], band->max_width * 2, width * 2, height * 2);

	// The difference of the two pictures has a level of its own, all four of its bands in the packet.
	const int half_stride = band->max_width, half_high = band->stride;
	vert_filter(p->l_h[3], half_stride, p->band_data[7], half_high, p->band_data[9], half_high, width, height);
	vert_filter(p->l_h[4], half_stride, p->band_data[8], half_high, p->band_data[10], half_high, width, height);
	horiz_filter(p->l_h[9], half_stride, p->l_h[3], half_stride, p->l_h[4], half_stride, width, height * 2);

	band = &p->band[4][1];
	width = band->width;
	height = band->height;
	if (!fits(band, width, height) || width * 2 > p->width) return 0;
	const int stride = band->max_width, high_stride = band->stride;
	for (int y = 0; y < height; y++) {
		int16_t *const a = p->l_h[7] + (size_t)y * stride, *const b = p->l_h[9] + (size_t)y * stride;
		for (int x = 0; x < width; x++) {
			const int even = (a[x] - b[x]) / 2, odd = (a[x] + b[x]) / 2;
			a[x] = (int16_t)even;
			b[x] = (int16_t)odd;
		}
	}

	// The last level's bands: across, down, both. FFmpeg works out both pictures here; the bands stay, so the other can wait.
	const int first = second ? 11 : 14;
	int16_t *const lowpass = p->l_h[second ? 9 : 7], *const low = p->l_h[second ? 8 : 6], *const high = lowpass;
	if (f->progressive) {
		vert_filter(low, stride, lowpass, stride, p->band_data[first + 1], high_stride, width, height);
		vert_filter(high, stride, p->band_data[first], high_stride, p->band_data[first + 2], high_stride, width, height);
		write_progressive(f, dst, low, high, stride, width, 0);
	} else {
		horiz_filter(low, stride, lowpass, stride, p->band_data[first], high_stride, width, height);
		horiz_filter(high, stride, p->band_data[first + 1], high_stride, p->band_data[first + 2], high_stride, width, height);
		write_interlaced(dst, low, high, stride, width);
	}
	return 1;
}

// ---------------------------------------------------------------- the pictures for the readers

static void pack_rgb(const CineForm *f, uint16_t *out)
{
	const int width = min_int(f->width, f->a_width), height = min_int(f->height, f->shown_height);
	const int up = 16 - f->picture_bits, down = f->picture_bits - up;
	const int has_alpha = f->a_format == FORMAT_RGBA;
	for (int y = 0; y < height; y++) {
		const uint16_t *g = f->plane[0].picture + (size_t)y * f->plane[0].picture_stride;
		const uint16_t *b = f->plane[1].picture + (size_t)y * f->plane[1].picture_stride;
		const uint16_t *r = f->plane[2].picture + (size_t)y * f->plane[2].picture_stride;
		uint16_t *__restrict o = out + (size_t)y * f->width * 4;
		if (has_alpha) {
			const uint16_t *a = f->plane[3].picture + (size_t)y * f->plane[3].picture_stride;
			const int max = (1 << f->picture_bits) - 1;	// FFmpeg's alpha is of 12 bits, whatever the others
			for (int x = 0; x < width; x++) {
				const int v = a[x] > max ? max : a[x];
				o[x * 4] = r[x] << up | r[x] >> down;
				o[x * 4 + 1] = g[x] << up | g[x] >> down;
				o[x * 4 + 2] = b[x] << up | b[x] >> down;
				o[x * 4 + 3] = v << up | v >> down;
			}
		} else {
			for (int x = 0; x < width; x++) {
				o[x * 4] = r[x] << up | r[x] >> down;
				o[x * 4 + 1] = g[x] << up | g[x] >> down;
				o[x * 4 + 2] = b[x] << up | b[x] >> down;
				o[x * 4 + 3] = 65535;
			}
		}
	}
}

// Chroma stands on the even columns; linear between.
static int pack_from_ycbcr(const CineForm *f, uint16_t *out, float kr, float kb, int full_range)
{
	const int width = min_int(f->width, f->a_width), height = min_int(f->height, f->shown_height);
	const int pairs = (width + 1) >> 1, last = f->plane[1].picture_width - 1, bits = f->picture_bits;
	float *const rows = (float *)malloc((size_t)pairs * 4 * sizeof(float));
	if (!rows) return CFHD_NO_MEMORY;
	float *const __restrict u = rows, *const __restrict v = rows + pairs * 2;

	const float kg = 1.0f - kr - kb, unit = (float)(1 << (bits - 8)), max = (float)((1 << bits) - 1);
	const float y_off = full_range ? 0.0f : 16.0f * unit, y_scale = 65535.0f * (full_range ? 1.0f / max : 1.0f / (219.0f * unit));
	const float c_off = 128.0f * unit, c_scale = 65535.0f * (full_range ? 1.0f / max : 1.0f / (224.0f * unit));
	const float cr_to_r = 2.0f * (1.0f - kr), cb_to_b = 2.0f * (1.0f - kb);
	const float cr_to_g = -cr_to_r * kr / kg, cb_to_g = -cb_to_b * kb / kg;
	auto quantize = [](float x) { return (uint16_t)(int)((x < 0.0f ? 0.0f : x > 65535.0f ? 65535.0f : x) + 0.5f); };

	for (int y = 0; y < height; y++) {
		const uint16_t *luma = f->plane[0].picture + (size_t)y * f->plane[0].picture_stride;
		const uint16_t *cb = f->plane[1].picture + (size_t)y * f->plane[1].picture_stride;
		const uint16_t *cr = f->plane[2].picture + (size_t)y * f->plane[2].picture_stride;
		for (int i = 0; i < pairs - 1; i++) {
			u[2 * i] = (cb[i] - c_off) * c_scale;
			u[2 * i + 1] = ((cb[i] + cb[i + 1]) * 0.5f - c_off) * c_scale;
			v[2 * i] = (cr[i] - c_off) * c_scale;
			v[2 * i + 1] = ((cr[i] + cr[i + 1]) * 0.5f - c_off) * c_scale;
		}
		const int i = pairs - 1, next = min_int(pairs, last);
		u[2 * i] = (cb[i] - c_off) * c_scale;
		u[2 * i + 1] = ((cb[i] + cb[next]) * 0.5f - c_off) * c_scale;
		v[2 * i] = (cr[i] - c_off) * c_scale;
		v[2 * i + 1] = ((cr[i] + cr[next]) * 0.5f - c_off) * c_scale;

		uint16_t *__restrict o = out + (size_t)y * f->width * 4;
		for (int x = 0; x < width; x++) {
			const float l = (luma[x] - y_off) * y_scale;
			o[x * 4] = quantize(l + cr_to_r * v[x]);
			o[x * 4 + 1] = quantize(l + cb_to_g * u[x] + cr_to_g * v[x]);
			o[x * 4 + 2] = quantize(l + cb_to_b * u[x]);
			o[x * 4 + 3] = 65535;
		}
	}
	free(rows);
	return CFHD_OK;
}

// ---------------------------------------------------------------- the codes (cfhddata.c)

// Each code is the next in value after the one before it in the table; a level other than 0 has its sign behind it.
static void build_vlc(Vlc *vlc, const RunLevel *codes, int count)
{
	uint64_t next = 0;
	auto add = [&](int run, int level, int length) {
		const uint32_t entry = (uint32_t)run << 14 | (uint32_t)(level + 255) << 5 | length;
		vlc->start[vlc->count] = (uint32_t)next;
		vlc->code[vlc->count++] = entry;
		if (length <= VLC_BITS) {
			const int at = (int)(next >> (32 - VLC_BITS));
			for (int i = 0; i < 1 << (VLC_BITS - length); i++) vlc->fast[at + i] = entry;
		}
		next += 1ULL << (32 - length);
	};
	for (int i = 0; i < count; i++) {
		const RunLevel &c = codes[i];
		if (c.level && c.run) {
			add(c.run, c.level, c.length + 1);
			add(c.run, -c.level, c.length + 1);
		} else {
			add(c.run, c.level, c.length);
		}
	}
}

// run, level, length; run 0 ends a band
extern const RunLevel codes9[74] = {
	{1, 0, 1}, {1, 1, 2}, {1, 2, 4}, {1, 3, 5}, {1, 6, 7}, {1, 15, 11}, {1, 26, 14}, {1, 27, 14},
	{1, 23, 13}, {1, 36, 16}, {1, 40, 17}, {1, 41, 17}, {1, 32, 15}, {1, 48, 19}, {1, 49, 19}, {1, 51, 20},
	{1, 52, 20}, {1, 50, 19}, {1, 42, 17}, {1, 37, 16}, {1, 33, 15}, {1, 24, 13}, {1, 13, 10}, {1, 10, 9},
	{1, 8, 8}, {1, 5, 6}, {80, 0, 8}, {1, 16, 11}, {1, 19, 12}, {1, 20, 12}, {1, 14, 10}, {120, 0, 9},
	{320, 0, 8}, {1, 11, 9}, {1, 28, 14}, {1, 29, 14}, {1, 25, 13}, {1, 21, 12}, {1, 17, 11}, {1, 34, 15},
	{1, 45, 18}, {1, 46, 18}, {1, 47, 18}, {1, 57, 23}, {1, 58, 23}, {1, 59, 23}, {1, 62, 24}, {1, 63, 24},
	{1, 56, 22}, {1, 60, 23}, {1, 61, 24}, {1, 64, 25}, {0, 64, 26}, {1, 64, 26}, {1, 53, 20}, {1, 54, 20},
	{1, 55, 20}, {1, 38, 16}, {1, 30, 14}, {1, 31, 14}, {1, 43, 17}, {1, 44, 17}, {1, 39, 16}, {1, 35, 15},
	{1, 22, 12}, {1, 18, 11}, {32, 0, 6}, {12, 0, 5}, {1, 4, 5}, {160, 0, 6}, {1, 7, 7}, {1, 9, 8},
	{100, 0, 9}, {1, 12, 9},
};

// run, level, length; run 0 ends a band
extern const RunLevel codes18[264] = {
	{1, 0, 1}, {1, 1, 2}, {1, 4, 6}, {1, 14, 10}, {1, 23, 12}, {1, 41, 15}, {1, 54, 17}, {1, 69, 19},
	{1, 77, 20}, {1, 85, 21}, {1, 108, 24}, {1, 237, 25}, {1, 238, 25}, {1, 101, 23}, {1, 172, 25}, {1, 173, 25},
	{1, 170, 25}, {1, 171, 25}, {1, 227, 25}, {1, 162, 25}, {1, 156, 25}, {1, 157, 25}, {1, 243, 25}, {1, 134, 25},
	{1, 135, 25}, {1, 136, 25}, {1, 128, 25}, {1, 129, 25}, {1, 247, 25}, {1, 127, 25}, {1, 178, 25}, {1, 179, 25},
	{1, 214, 25}, {1, 118, 25}, {1, 204, 25}, {1, 205, 25}, {1, 198, 25}, {1, 199, 25}, {1, 245, 25}, {1, 246, 25},
	{1, 242, 25}, {1, 244, 25}, {1, 230, 25}, {1, 119, 25}, {1, 193, 25}, {1, 194, 25}, {1, 186, 25}, {1, 187, 25},
	{1, 211, 25}, {1, 190, 25}, {1, 163, 25}, {1, 164, 25}, {1, 220, 25}, {1, 221, 25}, {1, 216, 25}, {1, 217, 25},
	{1, 212, 25}, {1, 213, 25}, {1, 206, 25}, {1, 208, 25}, {1, 209, 25}, {1, 210, 25}, {1, 122, 25}, {1, 248, 25},
	{1, 235, 25}, {1, 148, 25}, {1, 253, 25}, {1, 254, 25}, {1, 123, 25}, {1, 124, 25}, {1, 215, 25}, {1, 117, 25},
	{1, 234, 25}, {1, 236, 25}, {1, 142, 25}, {1, 143, 25}, {1, 153, 25}, {1, 154, 25}, {1, 176, 25}, {1, 177, 25},
	{1, 174, 25}, {1, 175, 25}, {1, 184, 25}, {1, 185, 25}, {1, 240, 25}, {1, 241, 25}, {1, 239, 25}, {1, 141, 25},
	{1, 139, 25}, {1, 140, 25}, {1, 125, 25}, {1, 126, 25}, {1, 130, 25}, {1, 131, 25}, {1, 228, 25}, {1, 229, 25},
	{1, 232, 25}, {1, 233, 25}, {1, 132, 25}, {1, 133, 25}, {1, 137, 25}, {1, 138, 25}, {1, 255, 25}, {1, 116, 26},
	{0, 255, 26}, {1, 249, 25}, {1, 250, 25}, {1, 251, 25}, {1, 252, 25}, {1, 120, 25}, {1, 121, 25}, {1, 222, 25},
	{1, 224, 25}, {1, 218, 25}, {1, 219, 25}, {1, 200, 25}, {1, 201, 25}, {1, 191, 25}, {1, 192, 25}, {1, 149, 25},
	{1, 150, 25}, {1, 151, 25}, {1, 152, 25}, {1, 146, 25}, {1, 147, 25}, {1, 144, 25}, {1, 145, 25}, {1, 165, 25},
	{1, 166, 25}, {1, 167, 25}, {1, 168, 25}, {1, 158, 25}, {1, 159, 25}, {1, 223, 25}, {1, 169, 25}, {1, 207, 25},
	{1, 197, 25}, {1, 202, 25}, {1, 203, 25}, {1, 188, 25}, {1, 189, 25}, {1, 225, 25}, {1, 226, 25}, {1, 195, 25},
	{1, 196, 25}, {1, 182, 25}, {1, 183, 25}, {1, 231, 25}, {1, 155, 25}, {1, 160, 25}, {1, 161, 25}, {1, 48, 16},
	{1, 36, 14}, {1, 30, 13}, {1, 19, 11}, {1, 11, 9}, {32, 0, 9}, {1, 15, 10}, {1, 24, 12}, {1, 42, 15},
	{1, 62, 18}, {1, 70, 19}, {1, 94, 22}, {1, 180, 25}, {1, 181, 25}, {1, 109, 24}, {1, 102, 23}, {1, 86, 21},
	{1, 78, 20}, {1, 55, 17}, {1, 49, 16}, {1, 37, 14}, {1, 31, 13}, {1, 25, 12}, {1, 43, 15}, {1, 63, 18},
	{1, 71, 19}, {1, 79, 20}, {1, 87, 21}, {1, 88, 21}, {1, 56, 17}, {1, 50, 16}, {1, 38, 14}, {180, 0, 13},
	{1, 6, 7}, {1, 3, 5}, {1, 12, 9}, {1, 20, 11}, {100, 0, 11}, {60, 0, 10}, {20, 0, 8}, {12, 0, 7},
	{1, 9, 8}, {1, 16, 10}, {1, 32, 13}, {1, 44, 15}, {1, 64, 18}, {1, 72, 19}, {1, 80, 20}, {1, 95, 22},
	{1, 96, 22}, {1, 110, 24}, {1, 111, 24}, {1, 103, 23}, {1, 104, 23}, {1, 105, 23}, {1, 57, 17}, {1, 65, 18},
	{1, 73, 19}, {1, 81, 20}, {1, 89, 21}, {1, 97, 22}, {1, 98, 22}, {1, 58, 17}, {1, 39, 14}, {1, 26, 12},
	{1, 21, 11}, {1, 13, 9}, {1, 7, 7}, {1, 5, 6}, {1, 10, 8}, {1, 33, 13}, {1, 51, 16}, {1, 66, 18},
	{1, 74, 19}, {1, 82, 20}, {1, 90, 21}, {1, 91, 21}, {1, 59, 17}, {1, 45, 15}, {1, 52, 16}, {1, 67, 18},
	{1, 75, 19}, {1, 83, 20}, {1, 112, 24}, {1, 113, 24}, {1, 106, 23}, {1, 99, 22}, {1, 92, 21}, {1, 68, 18},
	{1, 76, 19}, {1, 84, 20}, {1, 107, 23}, {1, 114, 24}, {1, 115, 24}, {1, 100, 22}, {1, 93, 21}, {1, 46, 15},
	{1, 27, 12}, {1, 34, 13}, {320, 0, 13}, {1, 28, 12}, {1, 17, 10}, {1, 22, 11}, {1, 40, 14}, {1, 53, 16},
	{1, 60, 17}, {1, 61, 17}, {1, 47, 15}, {1, 35, 13}, {1, 29, 12}, {1, 18, 10}, {1, 8, 7}, {1, 2, 3},
};
