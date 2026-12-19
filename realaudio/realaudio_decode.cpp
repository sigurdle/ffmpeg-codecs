/*
 * RealAudio 1.0 (14.4K), RealAudio 2.0 (28.8K) and SIPR / ACELP.NET decoders, for WebAssembly.
 *
 * A port of FFmpeg release/8.1 libavcodec:
 *   ra144.c, ra144dec.c                  Copyright (c) 2003 The FFmpeg project
 *   ra288.c, g728_template.c             Copyright (c) 2003 The FFmpeg project
 *   sipr.c, sipr16k.c                    Copyright (c) 2008 Vladimir Voroshilov, (c) 2009 Vitor Sessak
 *   celp_filters.c, acelp_filters.c, acelp_vectors.c, acelp_pitch_delay.c, lsp.c
 *                                        Copyright (c) 2008 Vladimir Voroshilov and others
 *   lpc_functions.h (compute_lpc_coefs), libavutil/float_scalarproduct.c, mathops.h (ff_sqrt)
 * with the tables of ra144.c, ra288.h, siprdata.h and sipr16kdata.h committed beside it as they are
 * (ra144_tables.h, ra288_tables.h, sipr_tables.h, sipr16k_tables.h).
 *
 * This file is part of a derivative of FFmpeg, and like it is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License as published by the Free Software
 * Foundation; either version 2.1 of the License, or (at your option) any later version. It is distributed in
 * the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
 * details. The source is published at https://github.com/sigurdle/ffmpeg-codecs (realaudio/).
 *
 * One handle decodes one stream of one codec. Each ra_decode call takes ONE codec frame (ra_frame_bytes bytes)
 * at ra_input_ptr and leaves ra_frame_samples mono float samples at ra_output_ptr: 14.4 gives 160 (its int16
 * output divided by 32768, as FFmpeg's conversion to float does), 28.8 gives 160, sipr 160 (16k), 144 (8k5),
 * 288 (6k5, two frames per packet) or 480 (5k0, two frames per packet). The decoders keep their history
 * across frames: feed frames in order, ra_reset at a seek.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <emscripten/emscripten.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define M_LN10 2.30258509299404568402
#define M_LN2 0.69314718055994530942
#define M_LOG2_10 3.32192809488736234787

#define FFMIN(a, b) ((a) > (b) ? (b) : (a))
#define FFMAX(a, b) ((a) > (b) ? (a) : (b))
#define FFSWAP(type, a, b) do { type SWAP_tmp = b; b = a; a = SWAP_tmp; } while (0)
#define FFALIGN(x, a) (((x) + (a) - 1) & ~((a) - 1))
#define DECLARE_ALIGNED(n, t, v) alignas(n) t v

#include "ra144_tables.h"
#include "ra288_tables.h"
#include "sipr_tables.h"
#include "sipr16k_tables.h"

enum { KIND_RA144 = 0, KIND_RA288 = 1, KIND_SIPR = 2 };

static inline int av_clip(int a, int amin, int amax) { return a < amin ? amin : a > amax ? amax : a; }
static inline int av_clip_int16(int a) { return a < -32768 ? -32768 : a > 32767 ? 32767 : a; }
static inline float av_clipf(float a, float amin, float amax) { return a < amin ? amin : a > amax ? amax : a; }

/* ---- bit readers: get_bits.h, big-endian (14.4) and BITSTREAM_READER_LE (28.8, sipr) ---- */

struct BitReader {
	const uint8_t *buf;
	int index;
	int sizeBits;
};

static void init_bits(BitReader *gb, const uint8_t *buf, int bits)
{
	gb->buf = buf;
	gb->index = 0;
	gb->sizeBits = bits;
}

static unsigned get_bits_be(BitReader *gb, int n)
{
	unsigned v = 0;
	for (int k = 0; k < n; k++) {
		int i = gb->index < gb->sizeBits ? gb->index : gb->sizeBits;	// the reader stops at the end
		unsigned bit = i < gb->sizeBits ? (gb->buf[i >> 3] >> (7 - (i & 7))) & 1 : 0;
		v = (v << 1) | bit;
		gb->index++;
	}
	return v;
}

static unsigned get_bits_le(BitReader *gb, int n)
{
	unsigned v = 0;
	for (int k = 0; k < n; k++) {
		int i = gb->index;
		unsigned bit = i < gb->sizeBits ? (gb->buf[i >> 3] >> (i & 7)) & 1 : 0;
		v |= bit << k;
		gb->index++;
	}
	return v;
}

/* ---- shared helpers ---- */

/** libavutil/float_scalarproduct.c */
static float scalarproduct_float(const float *v1, const float *v2, int len)
{
	float p = 0.0;
	for (int i = 0; i < len; i++)
		p += v1[i] * v2[i];
	return p;
}

/** mathops.h ff_sqrt, with mathtables.c ff_sqrt_tab */
static const uint8_t ff_sqrt_tab[256] = {
  0, 16, 23, 28, 32, 36, 40, 43, 46, 48, 51, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 77, 79, 80, 82, 84, 85, 87, 88, 90,
 91, 92, 94, 95, 96, 98, 99,100,102,103,104,105,107,108,109,110,111,112,114,115,116,117,118,119,120,121,122,123,124,125,126,127,
128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,144,145,146,147,148,149,150,151,151,152,153,154,155,156,156,
157,158,159,160,160,161,162,163,164,164,165,166,167,168,168,169,170,171,171,172,173,174,174,175,176,176,177,178,179,179,180,181,
182,182,183,184,184,185,186,186,187,188,188,189,190,190,191,192,192,193,194,194,195,196,196,197,198,198,199,200,200,201,202,202,
203,204,204,205,205,206,207,207,208,208,209,210,210,211,212,212,213,213,214,215,215,216,216,217,218,218,219,219,220,220,221,222,
222,223,223,224,224,225,226,226,227,227,228,228,229,230,230,231,231,232,232,233,233,234,235,235,236,236,237,237,238,238,239,239,
240,240,241,242,242,243,243,244,244,245,245,246,246,247,247,248,248,249,249,250,250,251,251,252,252,253,253,254,254,255,255,255
};

static inline int av_log2_16bit(unsigned v) { return 31 - __builtin_clz(v | 1); }

static unsigned ff_sqrt(unsigned a)
{
	unsigned b;

	if (a < 255) return (ff_sqrt_tab[a + 1] - 1) >> 4;
	else if (a < (1 << 12)) b = ff_sqrt_tab[a >> 4] >> 2;
	else if (a < (1 << 14)) b = ff_sqrt_tab[a >> 6] >> 1;
	else if (a < (1 << 16)) b = ff_sqrt_tab[a >> 8];
	else {
		int s = av_log2_16bit(a >> 16) >> 1;
		unsigned c = a >> (s + 2);
		b = ff_sqrt_tab[c >> (s + 8)];
		b = c / b + (b << s);
	}

	return b - (a < b * b);
}

/** celp_filters.c ff_celp_lp_synthesis_filter */
static int celp_lp_synthesis_filter(int16_t *out, const int16_t *filter_coeffs, const int16_t *in, int buffer_length,
                                    int filter_length, int stop_on_overflow, int shift, int rounder)
{
	for (int n = 0; n < buffer_length; n++) {
		int sum = rounder, sum1;
		for (int i = 1; i <= filter_length; i++)
			sum = (int)((unsigned)sum - (unsigned)(filter_coeffs[i - 1] * out[n - i]));

		sum1 = ((sum >> 12) + in[n]) >> shift;
		sum = av_clip_int16(sum1);

		if (stop_on_overflow && sum != sum1)
			return 1;

		out[n] = sum;
	}
	return 0;
}

/** celp_filters.c ff_celp_lp_synthesis_filterf, the unrolled path FFmpeg builds */
static void celp_lp_synthesis_filterf(float *out, const float *filter_coeffs, const float *in, int buffer_length,
                                      int filter_length)
{
	int i, n;
	float out0, out1, out2, out3;
	float old_out0, old_out1, old_out2, old_out3;
	float a, b, c;

	a = filter_coeffs[0];
	b = filter_coeffs[1];
	c = filter_coeffs[2];
	b -= filter_coeffs[0] * filter_coeffs[0];
	c -= filter_coeffs[1] * filter_coeffs[0];
	c -= filter_coeffs[0] * b;

	old_out0 = out[-4];
	old_out1 = out[-3];
	old_out2 = out[-2];
	old_out3 = out[-1];
	for (n = 0; n <= buffer_length - 4; n += 4) {
		float tmp0, tmp1, tmp2;
		float val;

		out0 = in[0];
		out1 = in[1];
		out2 = in[2];
		out3 = in[3];

		out0 -= filter_coeffs[2] * old_out1;
		out1 -= filter_coeffs[2] * old_out2;
		out2 -= filter_coeffs[2] * old_out3;

		out0 -= filter_coeffs[1] * old_out2;
		out1 -= filter_coeffs[1] * old_out3;

		out0 -= filter_coeffs[0] * old_out3;

		val = filter_coeffs[3];

		out0 -= val * old_out0;
		out1 -= val * old_out1;
		out2 -= val * old_out2;
		out3 -= val * old_out3;

		for (i = 5; i < filter_length; i += 2) {
			old_out3 = out[-i];
			val = filter_coeffs[i - 1];

			out0 -= val * old_out3;
			out1 -= val * old_out0;
			out2 -= val * old_out1;
			out3 -= val * old_out2;

			old_out2 = out[-i - 1];

			val = filter_coeffs[i];

			out0 -= val * old_out2;
			out1 -= val * old_out3;
			out2 -= val * old_out0;
			out3 -= val * old_out1;

			FFSWAP(float, old_out0, old_out2);
			old_out1 = old_out3;
		}

		tmp0 = out0;
		tmp1 = out1;
		tmp2 = out2;

		out3 -= a * tmp2;
		out2 -= a * tmp1;
		out1 -= a * tmp0;

		out3 -= b * tmp1;
		out2 -= b * tmp0;

		out3 -= c * tmp0;

		out[0] = out0;
		out[1] = out1;
		out[2] = out2;
		out[3] = out3;

		old_out0 = out0;
		old_out1 = out1;
		old_out2 = out2;
		old_out3 = out3;

		out += 4;
		in += 4;
	}

	out -= n;
	in -= n;
	for (; n < buffer_length; n++) {
		out[n] = in[n];
		for (i = 1; i <= filter_length; i++)
			out[n] -= filter_coeffs[i - 1] * out[n - i];
	}
}

/** celp_filters.c ff_celp_lp_zero_synthesis_filterf */
static void celp_lp_zero_synthesis_filterf(float *out, const float *filter_coeffs, const float *in, int buffer_length,
                                           int filter_length)
{
	for (int n = 0; n < buffer_length; n++) {
		out[n] = in[n];
		for (int i = 1; i <= filter_length; i++)
			out[n] += filter_coeffs[i - 1] * in[n - i];
	}
}

/* ================================================================================================ */
/* RealAudio 1.0 (14.4K): ra144.c, ra144dec.c                                                       */
/* ================================================================================================ */

#define NBLOCKS         4
#define BLOCKSIZE       40
#define BUFFERSIZE      146
#define FRAME_SIZE      20
#define LPC_ORDER       10

struct RA144Context {
	unsigned old_energy;
	unsigned lpc_tables[2][10];
	unsigned *lpc_coef[2];
	unsigned lpc_refl_rms[2];
	int16_t curr_sblock[50];
	int16_t adapt_cb[146 + 2];
	int16_t buffer_a[48];
};

static void add_wav(int16_t *dest, int n, int skip_first, int *m, const int16_t *s1, const int8_t *s2, const int8_t *s3)
{
	int i;
	int v[3];

	v[0] = 0;
	for (i = !skip_first; i < 3; i++)
		v[i] = (ff_gain_val_tab[n][i] * (unsigned)m[i]) >> ff_gain_exp_tab[n];

	if (v[0]) {
		for (i = 0; i < BLOCKSIZE; i++)
			dest[i] = (int)((s1[i] * (unsigned)v[0]) + s2[i] * v[1] + s3[i] * v[2]) >> 12;
	} else {
		for (i = 0; i < BLOCKSIZE; i++)
			dest[i] = (s2[i] * v[1] + s3[i] * v[2]) >> 12;
	}
}

static void copy_and_dup(int16_t *target, const int16_t *source, int offset)
{
	source += BUFFERSIZE - offset;

	memcpy(target, source, FFMIN(BLOCKSIZE, offset) * sizeof(*target));
	if (offset < BLOCKSIZE)
		memcpy(target + offset, source, (BLOCKSIZE - offset) * sizeof(*target));
}

static int eval_refl(int *refl, const int16_t *coefs)
{
	int b, i, j;
	int buffer1[LPC_ORDER];
	int buffer2[LPC_ORDER];
	int *bp1 = buffer1;
	int *bp2 = buffer2;

	for (i = 0; i < LPC_ORDER; i++)
		buffer2[i] = coefs[i];

	refl[LPC_ORDER - 1] = bp2[LPC_ORDER - 1];

	if ((unsigned)bp2[LPC_ORDER - 1] + 0x1000 > 0x1fff)
		return 1;		// "Overflow. Broken sample?"

	for (i = LPC_ORDER - 2; i >= 0; i--) {
		b = 0x1000 - ((bp2[i + 1] * bp2[i + 1]) >> 12);

		if (!b)
			b = -2;

		b = 0x1000000 / b;
		for (j = 0; j <= i; j++)
			bp1[j] = (int)((bp2[j] - ((int)(refl[i + 1] * (unsigned)bp2[i - j]) >> 12)) * (unsigned)b) >> 12;

		if ((unsigned)bp1[i] + 0x1000 > 0x1fff)
			return 1;

		refl[i] = bp1[i];

		FFSWAP(int *, bp1, bp2);
	}
	return 0;
}

static void eval_coefs(int *coefs, const int *refl)
{
	int buffer[LPC_ORDER];
	int *b1 = buffer;
	int *b2 = coefs;
	int i, j;

	for (i = 0; i < LPC_ORDER; i++) {
		b1[i] = refl[i] * 16;

		for (j = 0; j < i; j++)
			b1[j] = ((int)(refl[i] * (unsigned)b2[i - j - 1]) >> 12) + b2[j];

		FFSWAP(int *, b1, b2);
	}

	for (i = 0; i < LPC_ORDER; i++)
		coefs[i] >>= 4;
}

static void int_to_int16(int16_t *out, const int *inp)
{
	for (int i = 0; i < LPC_ORDER; i++)
		*out++ = *inp++;
}

static int t_sqrt(unsigned x)
{
	int s = 2;
	while (x > 0xfff) {
		s++;
		x >>= 2;
	}

	return ff_sqrt(x << 20) << s;
}

static unsigned ra144_rms(const int *data)
{
	unsigned res = 0x10000;
	int b = LPC_ORDER;

	for (int i = 0; i < LPC_ORDER; i++) {
		res = (((0x1000000 - data[i] * data[i]) >> 12) * res) >> 12;

		if (res == 0)
			return 0;

		while (res <= 0x3fff) {
			b++;
			res <<= 2;
		}
	}

	return t_sqrt(res) >> b;
}

static unsigned rescale_rms(unsigned rms, unsigned energy)
{
	return (rms * energy) >> 10;
}

static int ra144_interp(RA144Context *ractx, int16_t *out, int a, int copyold, int energy)
{
	int work[LPC_ORDER];
	int b = NBLOCKS - a;

	for (int i = 0; i < LPC_ORDER; i++)
		out[i] = (a * ractx->lpc_coef[0][i] + b * ractx->lpc_coef[1][i]) >> 2;

	if (eval_refl(work, out)) {
		int_to_int16(out, (const int *)ractx->lpc_coef[copyold]);
		return rescale_rms(ractx->lpc_refl_rms[copyold], energy);
	} else {
		return rescale_rms(ra144_rms(work), energy);
	}
}

static unsigned scalarproduct_int16(const int16_t *v1, const int16_t *v2, int order)
{
	unsigned res = 0;
	while (order--)
		res += *v1++ * *v2++;
	return res;
}

static int irms(const int16_t *data)
{
	unsigned sum = scalarproduct_int16(data, data, BLOCKSIZE);

	if (sum == 0)
		return 0;

	return 0x20000000 / (t_sqrt(sum) >> 8);
}

static void subblock_synthesis(RA144Context *ractx, const int16_t *lpc_coefs, int cba_idx, int cb1_idx, int cb2_idx,
                               int gval, int gain)
{
	int16_t *block;
	int m[3];

	if (cba_idx) {
		cba_idx += BLOCKSIZE / 2 - 1;
		copy_and_dup(ractx->buffer_a, ractx->adapt_cb, cba_idx);
		m[0] = (irms(ractx->buffer_a) * (unsigned)gval) >> 12;
	} else {
		m[0] = 0;
	}
	m[1] = (ff_cb1_base[cb1_idx] * gval) >> 8;
	m[2] = (ff_cb2_base[cb2_idx] * gval) >> 8;
	memmove(ractx->adapt_cb, ractx->adapt_cb + BLOCKSIZE, (BUFFERSIZE - BLOCKSIZE) * sizeof(*ractx->adapt_cb));

	block = ractx->adapt_cb + BUFFERSIZE - BLOCKSIZE;

	add_wav(block, gain, cba_idx, m, cba_idx ? ractx->buffer_a : NULL, ff_cb1_vects[cb1_idx], ff_cb2_vects[cb2_idx]);

	memcpy(ractx->curr_sblock, ractx->curr_sblock + BLOCKSIZE, LPC_ORDER * sizeof(*ractx->curr_sblock));

	if (celp_lp_synthesis_filter(ractx->curr_sblock + LPC_ORDER, lpc_coefs, block, BLOCKSIZE, LPC_ORDER, 1, 0, 0xfff))
		memset(ractx->curr_sblock, 0, (LPC_ORDER + BLOCKSIZE) * sizeof(*ractx->curr_sblock));
}

static void ra144_init(RA144Context *ractx)
{
	memset(ractx, 0, sizeof(*ractx));
	ractx->lpc_coef[0] = ractx->lpc_tables[0];
	ractx->lpc_coef[1] = ractx->lpc_tables[1];
}

static void do_output_subblock(RA144Context *ractx, const int16_t *lpc_coefs, int gval, BitReader *gb)
{
	int cba_idx = get_bits_be(gb, 7);
	int gain = get_bits_be(gb, 8);
	int cb1_idx = get_bits_be(gb, 7);
	int cb2_idx = get_bits_be(gb, 7);

	subblock_synthesis(ractx, lpc_coefs, cba_idx, cb1_idx, cb2_idx, gval, gain);
}

/** ra144dec.c ra144_decode_frame: 20 bytes to 160 samples. */
static void ra144_decode_frame(RA144Context *ractx, const uint8_t *buf, float *out)
{
	static const uint8_t sizes[LPC_ORDER] = {6, 5, 5, 4, 4, 3, 3, 3, 3, 2};
	unsigned refl_rms[NBLOCKS];
	int16_t block_coefs[NBLOCKS][LPC_ORDER];
	unsigned lpc_refl[LPC_ORDER];
	unsigned energy;
	BitReader gb;

	init_bits(&gb, buf, FRAME_SIZE * 8);

	for (int i = 0; i < LPC_ORDER; i++)
		lpc_refl[i] = ff_lpc_refl_cb[i][get_bits_be(&gb, sizes[i])];

	eval_coefs((int *)ractx->lpc_coef[0], (const int *)lpc_refl);
	ractx->lpc_refl_rms[0] = ra144_rms((const int *)lpc_refl);

	energy = ff_energy_tab[get_bits_be(&gb, 5)];

	refl_rms[0] = ra144_interp(ractx, block_coefs[0], 1, 1, ractx->old_energy);
	refl_rms[1] = ra144_interp(ractx, block_coefs[1], 2, energy <= ractx->old_energy,
	                           t_sqrt(energy * ractx->old_energy) >> 12);
	refl_rms[2] = ra144_interp(ractx, block_coefs[2], 3, 0, energy);
	refl_rms[3] = rescale_rms(ractx->lpc_refl_rms[0], energy);

	int_to_int16(block_coefs[3], (const int *)ractx->lpc_coef[0]);

	for (int i = 0; i < NBLOCKS; i++) {
		do_output_subblock(ractx, block_coefs[i], refl_rms[i], &gb);

		for (int j = 0; j < BLOCKSIZE; j++)
			*out++ = av_clip_int16(ractx->curr_sblock[j + 10] * (1 << 2)) * (1.0f / 32768.0f);
	}

	ractx->old_energy = energy;
	ractx->lpc_refl_rms[1] = ractx->lpc_refl_rms[0];

	FFSWAP(unsigned *, ractx->lpc_coef[0], ractx->lpc_coef[1]);
}

/* ================================================================================================ */
/* RealAudio 2.0 (28.8K): ra288.c, g728_template.c, lpc_functions.h                                 */
/* ================================================================================================ */

#define MAX_BACKWARD_FILTER_ORDER  36
#define MAX_BACKWARD_FILTER_LEN    40
#define MAX_BACKWARD_FILTER_NONREC 35
#define ATTEN 0.5625
#define RA288_BLOCK_SIZE        5
#define RA288_BLOCKS_PER_FRAME 32

struct RA288Context {
	float sp_lpc[36];
	float gain_lpc[10];
	float sp_hist[111];
	float sp_rec[37];
	float gain_hist[38];
	float gain_rec[11];
};

static void convolve(float *tgt, const float *src, int len, int n)
{
	for (; n >= 0; n--)
		tgt[n] = scalarproduct_float(src, src - n, len);
}

static void do_hybrid_window(int order, int n, int non_rec, float *out, const float *hist, float *out2,
                             const float *window)
{
	float buffer1[MAX_BACKWARD_FILTER_ORDER + 1];
	float buffer2[MAX_BACKWARD_FILTER_ORDER + 1];
	float work[MAX_BACKWARD_FILTER_ORDER + MAX_BACKWARD_FILTER_LEN + MAX_BACKWARD_FILTER_NONREC];

	// vector_fmul over FFALIGN(order + n + non_rec, 16) in FFmpeg: the products past order + n + non_rec are not read.
	for (int i = 0; i < order + n + non_rec; i++)
		work[i] = window[i] * hist[i];

	convolve(buffer1, work + order, n, order);
	convolve(buffer2, work + order + n, non_rec, order);

	for (int i = 0; i <= order; i++) {
		out2[i] = out2[i] * ATTEN + buffer1[i];
		out[i] = out2[i] + buffer2[i];
	}

	*out *= 257.0 / 256.0;
}

/** lpc_functions.h compute_lpc_coefs, float, normalize and fail set, no stride. */
static int compute_lpc_coefs(const float *autoc, int max_order, float *lpc)
{
	float err = *autoc++;

	if (autoc[max_order - 1] == 0 || err <= 0)
		return -1;

	for (int i = 0; i < max_order; i++) {
		float r = -autoc[i];

		for (int j = 0; j < i; j++)
			r -= lpc[j] * autoc[i - j - 1];

		if (err)
			r /= err;
		err *= 1.0f - (r * r);

		lpc[i] = r;

		for (int j = 0; j < (i + 1) >> 1; j++) {
			float f = lpc[j];
			float b = lpc[i - 1 - j];
			lpc[j] = f + r * b;
			lpc[i - 1 - j] = b + r * f;
		}

		if (err < 0)
			return -1;
	}
	return 0;
}

static void ra288_decode_block(RA288Context *ractx, float gain, int cb_coef)
{
	int i;
	double sumsum;
	float sum, buffer[5];
	float *block = ractx->sp_hist + 70 + 36;
	float *gain_block = ractx->gain_hist + 28;

	memmove(ractx->sp_hist + 70, ractx->sp_hist + 75, 36 * sizeof(*block));

	sum = 32.0;
	for (i = 0; i < 10; i++)
		sum -= gain_block[9 - i] * ractx->gain_lpc[i];

	sum = av_clipf(sum, 0, 60);

	sumsum = exp(sum * 0.1151292546497) * gain * (1.0 / (1 << 23));

	for (i = 0; i < 5; i++)
		buffer[i] = codetable[cb_coef][i] * sumsum;

	sum = scalarproduct_float(buffer, buffer, 5);

	sum = FFMAX(sum, 5.0 / (1 << 24));

	memmove(gain_block, gain_block + 1, 9 * sizeof(*gain_block));

	gain_block[9] = 10 * log10(sum) + (10 * log10(((1 << 24) / 5.)) - 32);

	celp_lp_synthesis_filterf(block, ractx->sp_lpc, buffer, 5, 36);
}

static void backward_filter(float *hist, float *rec, const float *window, float *lpc, const float *tab, int order, int n,
                            int non_rec, int move_size)
{
	float temp[MAX_BACKWARD_FILTER_ORDER + 1];

	do_hybrid_window(order, n, non_rec, temp, hist, rec, window);

	if (!compute_lpc_coefs(temp, order, lpc)) {
		for (int i = 0; i < order; i++)
			lpc[i] *= tab[i];
	}

	memmove(hist, hist + n, move_size * sizeof(*hist));
}

/** ra288.c ra288_decode_frame: 38 bytes to 160 samples. */
static void ra288_decode_frame(RA288Context *ractx, const uint8_t *buf, int blockAlign, float *out)
{
	BitReader gb;
	init_bits(&gb, buf, blockAlign * 8);

	for (int i = 0; i < RA288_BLOCKS_PER_FRAME; i++) {
		float gain = amptable[get_bits_le(&gb, 3)];
		int cb_coef = get_bits_le(&gb, 6 + (i & 1));

		ra288_decode_block(ractx, gain, cb_coef);

		memcpy(out, &ractx->sp_hist[70 + 36], RA288_BLOCK_SIZE * sizeof(*out));
		out += RA288_BLOCK_SIZE;

		if ((i & 7) == 3) {
			backward_filter(ractx->sp_hist, ractx->sp_rec, syn_window, ractx->sp_lpc, syn_bw_tab, 36, 40, 35, 70);
			backward_filter(ractx->gain_hist, ractx->gain_rec, gain_window, ractx->gain_lpc, gain_bw_tab, 10, 8, 20, 28);
		}
	}
}

/* ================================================================================================ */
/* SIPR / ACELP.NET: sipr.c, sipr16k.c, and the ACELP helpers they call                             */
/* ================================================================================================ */

#define LP_FILTER_ORDER_16k  16
#define L_SUBFR_16k          80
#define PITCH_MIN            30
#define PITCH_MAX            281
#define LSFQ_DIFF_MIN        (0.0125 * M_PI)
#define LP_FILTER_ORDER      10
#define L_INTERPOL           (LP_FILTER_ORDER + 1)
#define SUBFR_SIZE           48
#define SUBFRAME_COUNT_16k   2
#define MAX_SUBFRAME_COUNT   5
#define PITCH_DELAY_MIN      20
#define PITCH_DELAY_MAX      143
#define MAX_LP_HALF_ORDER    10

enum SiprMode { MODE_16k, MODE_8k5, MODE_6k5, MODE_5k0, MODE_COUNT };

struct SiprModeParam {
	uint16_t bits_per_frame;
	uint8_t subframe_count;
	uint8_t frames_per_packet;
	float pitch_sharp_factor;
	uint8_t number_of_fc_indexes;
	uint8_t ma_predictor_bits;
	uint8_t vq_indexes_bits[5];
	uint8_t pitch_delay_bits[5];
	uint8_t gp_index_bits;
	uint8_t fc_index_bits[10];
	uint8_t gc_index_bits;
};

static const SiprModeParam modes[MODE_COUNT] = {
	/* 16k */ {160, SUBFRAME_COUNT_16k, 1, 0.00, 10, 1, {7, 8, 7, 7, 7}, {9, 6}, 4, {4, 5, 4, 5, 4, 5, 4, 5, 4, 5}, 5},
	/* 8k5 */ {152, 3, 1, 0.8, 3, 0, {6, 7, 7, 7, 5}, {8, 5, 5}, 0, {9, 9, 9}, 7},
	/* 6k5 */ {232, 3, 2, 0.8, 3, 0, {6, 7, 7, 7, 5}, {8, 5, 5}, 0, {5, 5, 5}, 7},
	/* 5k0 */ {296, 5, 2, 0.85, 1, 0, {6, 7, 7, 7, 5}, {8, 5, 8, 5, 5}, 0, {10}, 7},
};

struct SiprParameters {
	int ma_pred_switch;
	int vq_indexes[5];
	int pitch_delay[5];
	int gp_index[5];
	int16_t fc_indexes[5][10];
	int gc_index[5];
};

struct SiprContext {
	SiprMode mode;

	float past_pitch_gain;
	float lsf_history[LP_FILTER_ORDER_16k];

	float excitation[L_INTERPOL + PITCH_MAX + 2 * L_SUBFR_16k];

	float synth_buf[LP_FILTER_ORDER + 5 * SUBFR_SIZE + 6];

	float lsp_history[LP_FILTER_ORDER];
	float gain_mem;
	float energy_history[4];
	float highpass_filt_mem[2];
	float postfilter_mem[PITCH_DELAY_MAX + LP_FILTER_ORDER];

	float tilt_mem;
	float postfilter_agc;
	float postfilter_mem5k0[PITCH_DELAY_MAX + LP_FILTER_ORDER];
	float postfilter_syn5k0[LP_FILTER_ORDER + SUBFR_SIZE * 5];

	int pitch_lag_prev;
	float iir_mem[LP_FILTER_ORDER_16k + 1];
	float filt_buf[2][LP_FILTER_ORDER_16k + 1];
	float *filt_mem[2];
	float mem_preemph[LP_FILTER_ORDER_16k];
	float synth[LP_FILTER_ORDER_16k];
	double lsp_history_16k[16];
};

struct AMRFixed {
	int n;
	int x[10];
	float y[10];
	int no_repeat_mask;
	int pitch_lag;
	float pitch_fac;
};

/* acelp_vectors.c tables */
static const uint8_t ff_fc_4pulses_8bits_tracks_13[16] = {
	0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
};

static const float ff_pow_0_7[10] = {
	0.700000, 0.490000, 0.343000, 0.240100, 0.168070,
	0.117649, 0.082354, 0.057648, 0.040354, 0.028248
};

static const float ff_pow_0_75[10] = {
	0.750000, 0.562500, 0.421875, 0.316406, 0.237305,
	0.177979, 0.133484, 0.100113, 0.075085, 0.056314
};

static const float ff_pow_0_55[10] = {
	0.550000, 0.302500, 0.166375, 0.091506, 0.050328,
	0.027681, 0.015224, 0.008373, 0.004605, 0.002533
};

static const float ff_b60_sinc[61] = {
 0.898529  ,  0.865051  ,  0.769257  ,  0.624054  ,  0.448639  ,  0.265289   ,
 0.0959167 , -0.0412598 , -0.134338  , -0.178986  , -0.178528  , -0.142609   ,
-0.0849304 , -0.0205078 ,  0.0369568 ,  0.0773926 ,  0.0955200 ,  0.0912781  ,
 0.0689392 ,  0.0357056 ,  0.0       , -0.0305481 , -0.0504150 , -0.0570068  ,
-0.0508423 , -0.0350037 , -0.0141602 ,  0.00665283,  0.0230713 ,  0.0323486  ,
 0.0335388 ,  0.0275879 ,  0.0167847 ,  0.00411987, -0.00747681, -0.0156860  ,
-0.0193481 , -0.0183716 , -0.0137634 , -0.00704956,  0.0       ,  0.00582886 ,
 0.00939941,  0.0103760 ,  0.00903320,  0.00604248,  0.00238037, -0.00109863 ,
-0.00366211, -0.00497437, -0.00503540, -0.00402832, -0.00241089, -0.000579834,
 0.00103760,  0.00222778,  0.00277710,  0.00271606,  0.00213623,  0.00115967 ,
 0.
};

/* sipr.c */
static const float ff_pow_0_5[] = {
	1.0 / (1 << 1), 1.0 / (1 << 2), 1.0 / (1 << 3), 1.0 / (1 << 4),
	1.0 / (1 << 5), 1.0 / (1 << 6), 1.0 / (1 << 7), 1.0 / (1 << 8),
	1.0 / (1 << 9), 1.0 / (1 << 10), 1.0 / (1 << 11), 1.0 / (1 << 12),
	1.0 / (1 << 13), 1.0 / (1 << 14), 1.0 / (1 << 15), 1.0 / (1 << 16)
};

static void decode_10_pulses_35bits(const int16_t *fixed_index, AMRFixed *fixed_sparse, const uint8_t *gray_decode,
                                    int half_pulse_count, int bits)
{
	int mask = (1 << bits) - 1;

	fixed_sparse->no_repeat_mask = 0;
	fixed_sparse->n = 2 * half_pulse_count;
	for (int i = 0; i < half_pulse_count; i++) {
		const int pos1 = gray_decode[fixed_index[2 * i + 1] & mask] + i;
		const int pos2 = gray_decode[fixed_index[2 * i] & mask] + i;
		const float sign = (fixed_index[2 * i + 1] & (1 << bits)) ? -1.0 : 1.0;
		fixed_sparse->x[2 * i + 1] = pos1;
		fixed_sparse->x[2 * i] = pos2;
		fixed_sparse->y[2 * i + 1] = sign;
		fixed_sparse->y[2 * i] = pos2 < pos1 ? -sign : sign;
	}
}

static void weighted_vector_sumf(float *out, const float *in_a, const float *in_b, float weight_coeff_a,
                                 float weight_coeff_b, int length)
{
	for (int i = 0; i < length; i++)
		out[i] = weight_coeff_a * in_a[i] + weight_coeff_b * in_b[i];
}

static void adaptive_gain_control(float *out, const float *in, float speech_energ, int size, float alpha, float *gain_mem)
{
	float postfilter_energ = scalarproduct_float(in, in, size);
	float gain_scale_factor = 1.0;
	float mem = *gain_mem;

	if (postfilter_energ)
		gain_scale_factor = sqrt(speech_energ / postfilter_energ);

	gain_scale_factor *= 1.0 - alpha;

	for (int i = 0; i < size; i++) {
		mem = alpha * mem + gain_scale_factor;
		out[i] = in[i] * mem;
	}

	*gain_mem = mem;
}

static void set_fixed_vector(float *out, const AMRFixed *in, float scale, int size)
{
	for (int i = 0; i < in->n; i++) {
		int x = in->x[i], repeats = !((in->no_repeat_mask >> i) & 1);
		float y = in->y[i] * scale;

		if (in->pitch_lag > 0) {
			if (x >= size)
				continue;		// av_assert0 in FFmpeg; the 16k positions are below 80
			do {
				out[x] += y;
				y *= in->pitch_fac;
				x += in->pitch_lag;
			} while (x < size && repeats);
		}
	}
}

/** acelp_pitch_delay.c */
static float amr_set_fixed_gain(float fixed_gain_factor, float fixed_mean_energy, float *prediction_error,
                                float energy_mean, const float *pred_table)
{
	float val = fixed_gain_factor *
		exp2(M_LOG2_10 * (0.05 * (scalarproduct_float(pred_table, prediction_error, 4) + energy_mean))) /
		sqrtf(fixed_mean_energy ? fixed_mean_energy : 1.0);

	memmove(&prediction_error[0], &prediction_error[1], 3 * sizeof(prediction_error[0]));
	prediction_error[3] = 20.0 * log10f(fixed_gain_factor);

	return val;
}

static void decode_pitch_lag(int *lag_int, int *lag_frac, int pitch_index, const int prev_lag_int, const int subframe,
                             int third_as_first, int resolution)
{
	if (subframe == 0 || (subframe == 2 && third_as_first)) {
		if (pitch_index < 197)
			pitch_index += 59;
		else
			pitch_index = 3 * pitch_index - 335;
	} else {
		if (resolution == 4) {
			int search_range_min = av_clip(prev_lag_int - 5, PITCH_DELAY_MIN, PITCH_DELAY_MAX - 9);

			if (pitch_index < 4) {
				pitch_index = 3 * (pitch_index + search_range_min) + 1;
			} else if (pitch_index < 12) {
				pitch_index += 3 * search_range_min + 7;
			} else {
				pitch_index = 3 * (pitch_index + search_range_min - 6) + 1;
			}
		} else {
			pitch_index--;

			if (resolution == 5) {
				pitch_index += 3 * av_clip(prev_lag_int - 10, PITCH_DELAY_MIN, PITCH_DELAY_MAX - 19);
			} else
				pitch_index += 3 * av_clip(prev_lag_int - 5, PITCH_DELAY_MIN, PITCH_DELAY_MAX - 9);
		}
	}
	*lag_int = pitch_index * 10923 >> 15;
	*lag_frac = pitch_index - 3 * *lag_int - 1;
}

/** acelp_filters.c */
static void acelp_interpolatef(float *out, const float *in, const float *filter_coeffs, int precision, int frac_pos,
                               int filter_length, int length)
{
	for (int n = 0; n < length; n++) {
		int idx = 0;
		float v = 0;

		for (int i = 0; i < filter_length;) {
			v += in[n + i] * filter_coeffs[idx + frac_pos];
			idx += precision;
			i++;
			v += in[n - i] * filter_coeffs[idx - frac_pos];
		}
		out[n] = v;
	}
}

static void acelp_apply_order_2_transfer_function(float *out, const float *in, const float zero_coeffs[2],
                                                  const float pole_coeffs[2], float gain, float mem[2], int n)
{
	float tmp;

	for (int i = 0; i < n; i++) {
		tmp = gain * in[i] - pole_coeffs[0] * mem[0] - pole_coeffs[1] * mem[1];
		out[i] = tmp + zero_coeffs[0] * mem[0] + zero_coeffs[1] * mem[1];

		mem[1] = mem[0];
		mem[0] = tmp;
	}
}

static void tilt_compensation(float *mem, float tilt, float *samples, int size)
{
	float new_tilt_mem = samples[size - 1];

	for (int i = size - 1; i > 0; i--)
		samples[i] -= tilt * samples[i - 1];

	samples[0] -= tilt * *mem;
	*mem = new_tilt_mem;
}

/** lsp.c */
static void set_min_dist_lsf(float *lsf, double min_spacing, int size)
{
	float prev = 0.0;
	for (int i = 0; i < size; i++)
		prev = lsf[i] = FFMAX(lsf[i], prev + min_spacing);
}

static void lsp2polyf(const double *lsp, double *f, int lp_half_order)
{
	f[0] = 1.0;
	f[1] = -2 * lsp[0];
	lsp -= 2;
	for (int i = 2; i <= lp_half_order; i++) {
		double val = -2 * lsp[2 * i];
		f[i] = val * f[i - 1] + 2 * f[i - 2];
		for (int j = i - 1; j > 1; j--)
			f[j] += f[j - 1] * val + f[j - 2];
		f[1] += val;
	}
}

static void amrwb_lsp2lpc(const double *lsp, float *lp, int lp_order)
{
	int lp_half_order = lp_order >> 1;
	double buf[MAX_LP_HALF_ORDER + 1];
	double pa[MAX_LP_HALF_ORDER + 1];
	double *qa = buf + 1;
	int i, j;

	qa[-1] = 0.0;

	lsp2polyf(lsp, pa, lp_half_order);
	lsp2polyf(lsp + 1, qa, lp_half_order - 1);

	for (i = 1, j = lp_order - 1; i < lp_half_order; i++, j--) {
		double paf = pa[i] * (1 + lsp[lp_order - 1]);
		double qaf = (qa[i] - qa[i - 2]) * (1 - lsp[lp_order - 1]);
		lp[i - 1] = (paf + qaf) * 0.5;
		lp[j - 1] = (paf - qaf) * 0.5;
	}

	lp[lp_half_order - 1] = (1.0 + lsp[lp_order - 1]) * pa[lp_half_order] * 0.5;

	lp[lp_order - 1] = lsp[lp_order - 1];
}

static void acelp_lspd2lpc(const double *lsp, float *lpc, int lp_half_order)
{
	double pa[MAX_LP_HALF_ORDER + 1], qa[MAX_LP_HALF_ORDER + 1];
	float *lpc2 = lpc + (lp_half_order << 1) - 1;

	lsp2polyf(lsp, pa, lp_half_order);
	lsp2polyf(lsp + 1, qa, lp_half_order);

	while (lp_half_order--) {
		double paf = pa[lp_half_order + 1] + pa[lp_half_order];
		double qaf = qa[lp_half_order + 1] - qa[lp_half_order];

		lpc[lp_half_order] = 0.5 * (paf + qaf);
		lpc2[-lp_half_order] = 0.5 * (paf - qaf);
	}
}

static void sort_nearly_sorted_floats(float *vals, int len)
{
	for (int i = 0; i < len - 1; i++)
		for (int j = i; j >= 0 && vals[j] > vals[j + 1]; j--)
			FFSWAP(float, vals[j], vals[j + 1]);
}

/* ---- sipr.c ---- */

static void sipr_dequant(float *out, const int *idx, const float * const cbs[])
{
	int stride = 2;
	int num_vec = 5;

	for (int i = 0; i < num_vec; i++)
		memcpy(out + stride * i, cbs[i] + stride * idx[i], stride * sizeof(float));
}

static void lsf_decode_fp(float *lsfnew, float *lsf_history, const SiprParameters *parm)
{
	int i;
	float lsf_tmp[LP_FILTER_ORDER];

	sipr_dequant(lsf_tmp, parm->vq_indexes, lsf_codebooks);

	for (i = 0; i < LP_FILTER_ORDER; i++)
		lsfnew[i] = lsf_history[i] * 0.33 + lsf_tmp[i] + mean_lsf[i];

	sort_nearly_sorted_floats(lsfnew, LP_FILTER_ORDER - 1);

	set_min_dist_lsf(lsfnew, LSFQ_DIFF_MIN, LP_FILTER_ORDER - 1);
	lsfnew[9] = FFMIN(lsfnew[LP_FILTER_ORDER - 1], 1.3 * M_PI);

	memcpy(lsf_history, lsf_tmp, LP_FILTER_ORDER * sizeof(*lsf_history));

	for (i = 0; i < LP_FILTER_ORDER - 1; i++)
		lsfnew[i] = cos(lsfnew[i]);
	lsfnew[LP_FILTER_ORDER - 1] *= 6.153848 / M_PI;
}

static void pitch_sharpening(int pitch_lag_int, float beta, float *fixed_vector)
{
	for (int i = pitch_lag_int; i < SUBFR_SIZE; i++)
		fixed_vector[i] += beta * fixed_vector[i - pitch_lag_int];
}

static void decode_parameters(SiprParameters *parms, BitReader *pgb, const SiprModeParam *p)
{
	if (p->ma_predictor_bits)
		parms->ma_pred_switch = get_bits_le(pgb, p->ma_predictor_bits);

	for (int i = 0; i < 5; i++)
		parms->vq_indexes[i] = get_bits_le(pgb, p->vq_indexes_bits[i]);

	for (int i = 0; i < p->subframe_count; i++) {
		parms->pitch_delay[i] = get_bits_le(pgb, p->pitch_delay_bits[i]);
		if (p->gp_index_bits)
			parms->gp_index[i] = get_bits_le(pgb, p->gp_index_bits);

		for (int j = 0; j < p->number_of_fc_indexes; j++)
			parms->fc_indexes[i][j] = get_bits_le(pgb, p->fc_index_bits[j]);

		parms->gc_index[i] = get_bits_le(pgb, p->gc_index_bits);
	}
}

static void sipr_decode_lp(float *lsfnew, const float *lsfold, float *Az, int num_subfr)
{
	double lsfint[LP_FILTER_ORDER];
	float t, t0 = 1.0 / num_subfr;

	t = t0 * 0.5;
	for (int i = 0; i < num_subfr; i++) {
		for (int j = 0; j < LP_FILTER_ORDER; j++)
			lsfint[j] = lsfold[j] * (1 - t) + t * lsfnew[j];

		amrwb_lsp2lpc(lsfint, Az, LP_FILTER_ORDER);
		Az += LP_FILTER_ORDER;
		t += t0;
	}
}

static void eval_ir(const float *Az, int pitch_lag, float *freq, float pitch_sharp_factor)
{
	float tmp1[SUBFR_SIZE + 1], tmp2[LP_FILTER_ORDER + 1];

	tmp1[0] = 1.0;
	for (int i = 0; i < LP_FILTER_ORDER; i++) {
		tmp1[i + 1] = Az[i] * ff_pow_0_55[i];
		tmp2[i] = Az[i] * ff_pow_0_7[i];
	}
	memset(tmp1 + 11, 0, 37 * sizeof(float));

	celp_lp_synthesis_filterf(freq, tmp2, tmp1, SUBFR_SIZE, LP_FILTER_ORDER);

	pitch_sharpening(pitch_lag, pitch_sharp_factor, freq);
}

static void convolute_with_sparse(float *out, const AMRFixed *pulses, const float *shape, int length)
{
	memset(out, 0, length * sizeof(float));
	for (int i = 0; i < pulses->n; i++)
		for (int j = pulses->x[i]; j < length; j++)
			out[j] += pulses->y[i] * shape[j - pulses->x[i]];
}

static void postfilter_5k0(SiprContext *ctx, const float *lpc, float *samples)
{
	float buf[SUBFR_SIZE + LP_FILTER_ORDER];
	float *pole_out = buf + LP_FILTER_ORDER;
	float lpc_n[LP_FILTER_ORDER];
	float lpc_d[LP_FILTER_ORDER];

	for (int i = 0; i < LP_FILTER_ORDER; i++) {
		lpc_d[i] = lpc[i] * ff_pow_0_75[i];
		lpc_n[i] = lpc[i] * ff_pow_0_5[i];
	}

	memcpy(pole_out - LP_FILTER_ORDER, ctx->postfilter_mem, LP_FILTER_ORDER * sizeof(float));

	celp_lp_synthesis_filterf(pole_out, lpc_d, samples, SUBFR_SIZE, LP_FILTER_ORDER);

	memcpy(ctx->postfilter_mem, pole_out + SUBFR_SIZE - LP_FILTER_ORDER, LP_FILTER_ORDER * sizeof(float));

	tilt_compensation(&ctx->tilt_mem, 0.4, pole_out, SUBFR_SIZE);

	memcpy(pole_out - LP_FILTER_ORDER, ctx->postfilter_mem5k0, LP_FILTER_ORDER * sizeof(*pole_out));

	memcpy(ctx->postfilter_mem5k0, pole_out + SUBFR_SIZE - LP_FILTER_ORDER, LP_FILTER_ORDER * sizeof(*pole_out));

	celp_lp_zero_synthesis_filterf(samples, lpc_n, pole_out, SUBFR_SIZE, LP_FILTER_ORDER);
}

static void decode_fixed_sparse(AMRFixed *fixed_sparse, const int16_t *pulses, SiprMode mode, int low_gain)
{
	int i;

	switch (mode) {
	case MODE_6k5:
		for (i = 0; i < 3; i++) {
			fixed_sparse->x[i] = 3 * (pulses[i] & 0xf) + i;
			fixed_sparse->y[i] = pulses[i] & 0x10 ? -1 : 1;
		}
		fixed_sparse->n = 3;
		break;
	case MODE_8k5:
		for (i = 0; i < 3; i++) {
			fixed_sparse->x[2 * i] = 3 * ((pulses[i] >> 4) & 0xf) + i;
			fixed_sparse->x[2 * i + 1] = 3 * (pulses[i] & 0xf) + i;

			fixed_sparse->y[2 * i] = (pulses[i] & 0x100) ? -1.0 : 1.0;

			fixed_sparse->y[2 * i + 1] =
				(fixed_sparse->x[2 * i + 1] < fixed_sparse->x[2 * i]) ? -fixed_sparse->y[2 * i] : fixed_sparse->y[2 * i];
		}

		fixed_sparse->n = 6;
		break;
	case MODE_5k0:
	default:
		if (low_gain) {
			int offset = (pulses[0] & 0x200) ? 2 : 0;
			int val = pulses[0];

			for (i = 0; i < 3; i++) {
				int index = (val & 0x7) * 6 + 4 - i * 2;

				fixed_sparse->y[i] = (offset + index) & 0x3 ? -1 : 1;
				fixed_sparse->x[i] = index;

				val >>= 3;
			}
			fixed_sparse->n = 3;
		} else {
			int pulse_subset = (pulses[0] >> 8) & 1;

			fixed_sparse->x[0] = ((pulses[0] >> 4) & 15) * 3 + pulse_subset;
			fixed_sparse->x[1] = (pulses[0] & 15) * 3 + pulse_subset + 1;

			fixed_sparse->y[0] = pulses[0] & 0x200 ? -1 : 1;
			fixed_sparse->y[1] = -fixed_sparse->y[0];
			fixed_sparse->n = 2;
		}
		break;
	}
}

/** sipr.c decode_frame: the 8k5, 6k5 and 5k0 modes. */
static void sipr_decode_frame_lowrate(SiprContext *ctx, SiprParameters *params, float *out_data)
{
	int i, j;
	int subframe_count = modes[ctx->mode].subframe_count;
	int frame_size = subframe_count * SUBFR_SIZE;
	float Az[LP_FILTER_ORDER * MAX_SUBFRAME_COUNT];
	float *excitation;
	float ir_buf[SUBFR_SIZE + LP_FILTER_ORDER];
	float lsf_new[LP_FILTER_ORDER];
	float *impulse_response = ir_buf + LP_FILTER_ORDER;
	float *synth = ctx->synth_buf + 16;
	int t0_first = 0;
	AMRFixed fixed_cb;

	memset(ir_buf, 0, LP_FILTER_ORDER * sizeof(float));
	lsf_decode_fp(lsf_new, ctx->lsf_history, params);

	sipr_decode_lp(lsf_new, ctx->lsp_history, Az, subframe_count);

	memcpy(ctx->lsp_history, lsf_new, LP_FILTER_ORDER * sizeof(float));

	excitation = ctx->excitation + PITCH_DELAY_MAX + L_INTERPOL;

	for (i = 0; i < subframe_count; i++) {
		float *pAz = Az + i * LP_FILTER_ORDER;
		float fixed_vector[SUBFR_SIZE];
		int T0, T0_frac;
		float pitch_gain, gain_code, avg_energy;

		decode_pitch_lag(&T0, &T0_frac, params->pitch_delay[i], t0_first, i, ctx->mode == MODE_5k0, 6);

		if (i == 0 || (i == 2 && ctx->mode == MODE_5k0))
			t0_first = T0;

		acelp_interpolatef(excitation, excitation - T0 + (T0_frac <= 0), ff_b60_sinc, 6, 2 * ((2 + T0_frac) % 3 + 1),
		                   LP_FILTER_ORDER, SUBFR_SIZE);

		decode_fixed_sparse(&fixed_cb, params->fc_indexes[i], ctx->mode, ctx->past_pitch_gain < 0.8);

		eval_ir(pAz, T0, impulse_response, modes[ctx->mode].pitch_sharp_factor);

		convolute_with_sparse(fixed_vector, &fixed_cb, impulse_response, SUBFR_SIZE);

		avg_energy = (0.01 + scalarproduct_float(fixed_vector, fixed_vector, SUBFR_SIZE)) / SUBFR_SIZE;

		ctx->past_pitch_gain = pitch_gain = gain_cb[params->gc_index[i]][0];

		gain_code = amr_set_fixed_gain(gain_cb[params->gc_index[i]][1], avg_energy, ctx->energy_history,
		                               34 - 15.0 / (0.05 * M_LN10 / M_LN2), pred);

		weighted_vector_sumf(excitation, excitation, fixed_vector, pitch_gain, gain_code, SUBFR_SIZE);

		pitch_gain *= 0.5 * pitch_gain;
		pitch_gain = FFMIN(pitch_gain, 0.4);

		ctx->gain_mem = 0.7 * ctx->gain_mem + 0.3 * pitch_gain;
		ctx->gain_mem = FFMIN(ctx->gain_mem, pitch_gain);
		gain_code *= ctx->gain_mem;

		for (j = 0; j < SUBFR_SIZE; j++)
			fixed_vector[j] = excitation[j] - gain_code * fixed_vector[j];

		if (ctx->mode == MODE_5k0) {
			postfilter_5k0(ctx, pAz, fixed_vector);

			celp_lp_synthesis_filterf(ctx->postfilter_syn5k0 + LP_FILTER_ORDER + i * SUBFR_SIZE, pAz, excitation,
			                          SUBFR_SIZE, LP_FILTER_ORDER);
		}

		celp_lp_synthesis_filterf(synth + i * SUBFR_SIZE, pAz, fixed_vector, SUBFR_SIZE, LP_FILTER_ORDER);

		excitation += SUBFR_SIZE;
	}

	memcpy(synth - LP_FILTER_ORDER, synth + frame_size - LP_FILTER_ORDER, LP_FILTER_ORDER * sizeof(float));

	if (ctx->mode == MODE_5k0) {
		for (i = 0; i < subframe_count; i++) {
			float energy = scalarproduct_float(ctx->postfilter_syn5k0 + LP_FILTER_ORDER + i * SUBFR_SIZE,
			                                   ctx->postfilter_syn5k0 + LP_FILTER_ORDER + i * SUBFR_SIZE, SUBFR_SIZE);
			adaptive_gain_control(&synth[i * SUBFR_SIZE], &synth[i * SUBFR_SIZE], energy, SUBFR_SIZE, 0.9,
			                      &ctx->postfilter_agc);
		}

		memcpy(ctx->postfilter_syn5k0, ctx->postfilter_syn5k0 + frame_size, LP_FILTER_ORDER * sizeof(float));
	}
	memmove(ctx->excitation, excitation - PITCH_DELAY_MAX - L_INTERPOL, (PITCH_DELAY_MAX + L_INTERPOL) * sizeof(float));

	static const float zeros[2] = {-1.99997, 1.000000000};
	static const float poles[2] = {-1.93307352, 0.935891986};
	acelp_apply_order_2_transfer_function(out_data, synth, zeros, poles, 0.939805806, ctx->highpass_filt_mem, frame_size);
}

/* ---- sipr16k.c ---- */

static void lsf2lsp(const float *lsf, double *lsp)
{
	for (int i = 0; i < LP_FILTER_ORDER_16k; i++)
		lsp[i] = cosf(lsf[i]);
}

static void dequant_16k(float *out, const int *idx, const float * const cbs[])
{
	for (int i = 0; i < 4; i++)
		memcpy(out + 3 * i, cbs[i] + 3 * idx[i], 3 * sizeof(float));

	memcpy(out + 12, cbs[4] + 4 * idx[4], 4 * sizeof(float));
}

static void lsf_decode_fp_16k(float *lsf_history, float *isp_new, const int *parm, int ma_pred)
{
	float isp_q[LP_FILTER_ORDER_16k];

	dequant_16k(isp_q, parm, lsf_codebooks_16k);

	for (int i = 0; i < LP_FILTER_ORDER_16k; i++) {
		isp_new[i] = (1 - qu[ma_pred]) * isp_q[i] + qu[ma_pred] * lsf_history[i] + mean_lsf_16k[i];
	}

	memcpy(lsf_history, isp_q, LP_FILTER_ORDER_16k * sizeof(float));
}

static int dec_delay3_1st(int index)
{
	if (index < 390) {
		return index + 88;
	} else
		return 3 * index - 690;
}

static int dec_delay3_2nd(int index, int pit_min, int pit_max, int pitch_lag_prev)
{
	if (index < 62) {
		int pitch_delay_min = av_clip(pitch_lag_prev - 10, pit_min, pit_max - 19);
		return 3 * pitch_delay_min + index - 2;
	} else
		return 3 * pitch_lag_prev;
}

static void postfilter_16k(float *out_data, float *synth, float *iir_mem, float *filt_mem[2], float *mem_preemph)
{
	float buf[30 + LP_FILTER_ORDER_16k];
	float *tmpbuf = buf + LP_FILTER_ORDER_16k;
	float s;
	int i;

	for (i = 0; i < LP_FILTER_ORDER_16k; i++)
		filt_mem[0][i] = iir_mem[i] * ff_pow_0_5[i];

	memcpy(tmpbuf - LP_FILTER_ORDER_16k, mem_preemph, LP_FILTER_ORDER_16k * sizeof(*buf));

	celp_lp_synthesis_filterf(tmpbuf, filt_mem[1], synth, 30, LP_FILTER_ORDER_16k);

	memcpy(synth - LP_FILTER_ORDER_16k, mem_preemph, LP_FILTER_ORDER_16k * sizeof(*synth));

	celp_lp_synthesis_filterf(synth, filt_mem[0], synth, 30, LP_FILTER_ORDER_16k);

	memcpy(out_data + 30 - LP_FILTER_ORDER_16k, synth + 30 - LP_FILTER_ORDER_16k, LP_FILTER_ORDER_16k * sizeof(*synth));

	celp_lp_synthesis_filterf(out_data + 30, filt_mem[0], synth + 30, 2 * L_SUBFR_16k - 30, LP_FILTER_ORDER_16k);

	memcpy(mem_preemph, out_data + 2 * L_SUBFR_16k - LP_FILTER_ORDER_16k, LP_FILTER_ORDER_16k * sizeof(*synth));

	FFSWAP(float *, filt_mem[0], filt_mem[1]);
	for (i = 0, s = 0; i < 30; i++, s += 1.0 / 30)
		out_data[i] = tmpbuf[i] + s * (synth[i] - tmpbuf[i]);
}

static void acelp_lp_decodef(float *lp_1st, float *lp_2nd, const double *lsp_2nd, const double *lsp_prev)
{
	double lsp_1st[LP_FILTER_ORDER_16k];

	for (int i = 0; i < LP_FILTER_ORDER_16k; i++)
		lsp_1st[i] = (lsp_2nd[i] + lsp_prev[i]) * 0.5;

	acelp_lspd2lpc(lsp_1st, lp_1st, LP_FILTER_ORDER_16k >> 1);

	acelp_lspd2lpc(lsp_2nd, lp_2nd, LP_FILTER_ORDER_16k >> 1);
}

static float acelp_decode_gain_codef(float gain_corr_factor, const float *fc_v, float mr_energy, const float *quant_energy,
                                     const float *ma_prediction_coeff, int subframe_size, int ma_pred_order)
{
	mr_energy += scalarproduct_float(quant_energy, ma_prediction_coeff, ma_pred_order);

	mr_energy = gain_corr_factor * exp(M_LN10 / 20. * mr_energy) /
		sqrt((0.01 + scalarproduct_float(fc_v, fc_v, subframe_size)));
	return mr_energy;
}

#define DIVIDE_BY_3(x) ((x) * 10923 >> 15)

static void sipr_decode_frame_16k(SiprContext *ctx, SiprParameters *params, float *out_data)
{
	int frame_size = SUBFRAME_COUNT_16k * L_SUBFR_16k;
	float *synth = ctx->synth_buf + LP_FILTER_ORDER_16k;
	float lsf_new[LP_FILTER_ORDER_16k];
	double lsp_new[LP_FILTER_ORDER_16k];
	float Az[2][LP_FILTER_ORDER_16k];
	float fixed_vector[L_SUBFR_16k];
	float pitch_fac, gain_code;

	int pitch_delay_3x;

	float *excitation = ctx->excitation + 292;

	lsf_decode_fp_16k(ctx->lsf_history, lsf_new, params->vq_indexes, params->ma_pred_switch);

	set_min_dist_lsf(lsf_new, LSFQ_DIFF_MIN / 2, LP_FILTER_ORDER_16k);

	lsf2lsp(lsf_new, lsp_new);

	acelp_lp_decodef(Az[0], Az[1], lsp_new, ctx->lsp_history_16k);

	memcpy(ctx->lsp_history_16k, lsp_new, LP_FILTER_ORDER_16k * sizeof(double));

	memcpy(synth - LP_FILTER_ORDER_16k, ctx->synth, LP_FILTER_ORDER_16k * sizeof(*synth));

	for (int i = 0; i < SUBFRAME_COUNT_16k; i++) {
		int i_subfr = i * L_SUBFR_16k;
		AMRFixed f;
		float gain_corr_factor;
		int pitch_delay_int;
		int pitch_delay_frac;

		if (!i) {
			pitch_delay_3x = dec_delay3_1st(params->pitch_delay[i]);
		} else
			pitch_delay_3x = dec_delay3_2nd(params->pitch_delay[i], PITCH_MIN, PITCH_MAX, ctx->pitch_lag_prev);

		pitch_fac = gain_pitch_cb_16k[params->gp_index[i]];
		f.pitch_fac = FFMIN(pitch_fac, 1.0);
		f.pitch_lag = DIVIDE_BY_3(pitch_delay_3x + 1);
		ctx->pitch_lag_prev = f.pitch_lag;

		pitch_delay_int = DIVIDE_BY_3(pitch_delay_3x + 2);
		pitch_delay_frac = pitch_delay_3x + 2 - 3 * pitch_delay_int;

		acelp_interpolatef(&excitation[i_subfr], &excitation[i_subfr] - pitch_delay_int + 1, sinc_win, 3,
		                   pitch_delay_frac + 1, LP_FILTER_ORDER, L_SUBFR_16k);

		memset(fixed_vector, 0, sizeof(fixed_vector));

		decode_10_pulses_35bits(params->fc_indexes[i], &f, ff_fc_4pulses_8bits_tracks_13, 5, 4);

		set_fixed_vector(fixed_vector, &f, 1.0, L_SUBFR_16k);

		gain_corr_factor = gain_cb_16k[params->gc_index[i]];
		gain_code = gain_corr_factor *
			acelp_decode_gain_codef(sqrt(L_SUBFR_16k), fixed_vector, 19.0 - 15.0 / (0.05 * M_LN10 / M_LN2), pred_16k,
			                        ctx->energy_history, L_SUBFR_16k, 2);

		ctx->energy_history[1] = ctx->energy_history[0];
		ctx->energy_history[0] = 20.0 * log10f(gain_corr_factor);

		weighted_vector_sumf(&excitation[i_subfr], &excitation[i_subfr], fixed_vector, pitch_fac, gain_code, L_SUBFR_16k);

		celp_lp_synthesis_filterf(synth + i_subfr, Az[i], &excitation[i_subfr], L_SUBFR_16k, LP_FILTER_ORDER_16k);
	}
	memcpy(ctx->synth, synth + frame_size - LP_FILTER_ORDER_16k, LP_FILTER_ORDER_16k * sizeof(*synth));

	memmove(ctx->excitation, ctx->excitation + 2 * L_SUBFR_16k, (L_INTERPOL + PITCH_MAX) * sizeof(float));

	postfilter_16k(out_data, synth, ctx->iir_mem, ctx->filt_mem, ctx->mem_preemph);

	memcpy(ctx->iir_mem, Az[1], LP_FILTER_ORDER_16k * sizeof(float));
}

/** sipr.c sipr_decoder_init, the mode from block_align (the demux always gives one of the four). */
static int sipr_init(SiprContext *ctx, int blockAlign)
{
	memset(ctx, 0, sizeof(*ctx));
	switch (blockAlign) {
	case 20: ctx->mode = MODE_16k; break;
	case 19: ctx->mode = MODE_8k5; break;
	case 29: ctx->mode = MODE_6k5; break;
	case 37: ctx->mode = MODE_5k0; break;
	default: return 0;
	}

	if (ctx->mode == MODE_16k) {
		for (int i = 0; i < LP_FILTER_ORDER_16k; i++)
			ctx->lsp_history_16k[i] = cos((i + 1) * M_PI / (LP_FILTER_ORDER_16k + 1));

		ctx->filt_mem[0] = ctx->filt_buf[0];
		ctx->filt_mem[1] = ctx->filt_buf[1];

		ctx->pitch_lag_prev = 180;
	}

	for (int i = 0; i < LP_FILTER_ORDER; i++)
		ctx->lsp_history[i] = cos((i + 1) * M_PI / (LP_FILTER_ORDER + 1));

	for (int i = 0; i < 4; i++)
		ctx->energy_history[i] = -14;

	return 1;
}

/** sipr.c sipr_decode_frame: one packet, one or two frames. */
static void sipr_decode_packet(SiprContext *ctx, const uint8_t *buf, float *samples)
{
	const SiprModeParam *mode_par = &modes[ctx->mode];
	int subframe_size = ctx->mode == MODE_16k ? L_SUBFR_16k : SUBFR_SIZE;
	SiprParameters parm;
	BitReader gb;

	memset(&parm, 0, sizeof(parm));
	init_bits(&gb, buf, mode_par->bits_per_frame);

	for (int i = 0; i < mode_par->frames_per_packet; i++) {
		decode_parameters(&parm, &gb, mode_par);

		if (ctx->mode == MODE_16k)
			sipr_decode_frame_16k(ctx, &parm, samples);
		else
			sipr_decode_frame_lowrate(ctx, &parm, samples);

		samples += subframe_size * mode_par->subframe_count;
	}
}

/* ================================================================================================ */
/* The handle and its exports                                                                       */
/* ================================================================================================ */

#define INPUT_CAPACITY 64

struct RealAudioHandle {
	int kind;
	int blockAlign;
	int frameBytes;
	int frameSamples;
	RA144Context ra144;
	RA288Context ra288;
	SiprContext sipr;
	uint8_t input[INPUT_CAPACITY + 8];
	float output[480];
};

static int handle_init(RealAudioHandle *h)
{
	switch (h->kind) {
	case KIND_RA144:
		ra144_init(&h->ra144);
		h->frameBytes = FRAME_SIZE;
		h->frameSamples = NBLOCKS * BLOCKSIZE;
		return 1;
	case KIND_RA288:
		if (h->blockAlign != 38)
			return 0;		// "unsupported block align"
		memset(&h->ra288, 0, sizeof(h->ra288));
		h->frameBytes = h->blockAlign;
		h->frameSamples = RA288_BLOCK_SIZE * RA288_BLOCKS_PER_FRAME;
		return 1;
	case KIND_SIPR: {
		if (!sipr_init(&h->sipr, h->blockAlign))
			return 0;
		const SiprModeParam *m = &modes[h->sipr.mode];
		h->frameBytes = m->bits_per_frame >> 3;
		h->frameSamples = m->frames_per_packet * m->subframe_count * (h->sipr.mode == MODE_16k ? L_SUBFR_16k : SUBFR_SIZE);
		return 1;
	}
	}
	return 0;
}

extern "C" {

/** A handle for codec `kind` (0 14.4, 1 28.8, 2 sipr) with the container's block_align; 0 where FFmpeg's init refuses. */
EMSCRIPTEN_KEEPALIVE RealAudioHandle *ra_open(int kind, int blockAlign)
{
	RealAudioHandle *h = (RealAudioHandle *)calloc(1, sizeof(RealAudioHandle));
	if (!h)
		return 0;
	h->kind = kind;
	h->blockAlign = blockAlign;
	if (!handle_init(h)) {
		free(h);
		return 0;
	}
	return h;
}

EMSCRIPTEN_KEEPALIVE void ra_close(RealAudioHandle *h) { free(h); }

/** Back to the state after open: a seek. FFmpeg has no flush for these decoders. */
EMSCRIPTEN_KEEPALIVE void ra_reset(RealAudioHandle *h) { handle_init(h); }

EMSCRIPTEN_KEEPALIVE int ra_frame_bytes(RealAudioHandle *h) { return h->frameBytes; }
EMSCRIPTEN_KEEPALIVE int ra_frame_samples(RealAudioHandle *h) { return h->frameSamples; }
EMSCRIPTEN_KEEPALIVE uint8_t *ra_input_ptr(RealAudioHandle *h) { return h->input; }
EMSCRIPTEN_KEEPALIVE float *ra_output_ptr(RealAudioHandle *h) { return h->output; }

/** Decode the ra_frame_bytes bytes at ra_input_ptr: the samples at ra_output_ptr. */
EMSCRIPTEN_KEEPALIVE int ra_decode_frame(RealAudioHandle *h)
{
	memset(h->input + h->frameBytes, 0, 8);
	switch (h->kind) {
	case KIND_RA144: ra144_decode_frame(&h->ra144, h->input, h->output); break;
	case KIND_RA288: ra288_decode_frame(&h->ra288, h->input, h->blockAlign, h->output); break;
	case KIND_SIPR: sipr_decode_packet(&h->sipr, h->input, h->output); break;
	default: return -1;
	}
	return h->frameSamples;
}

}
