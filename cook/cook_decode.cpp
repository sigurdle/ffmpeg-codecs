/*
	Cook (RealAudio G2 / RealAudio 8, FourCC "cook") audio decoder -- WASM C++.

	A direct port of FFmpeg's Cook decoder (libavcodec, release/8.1):
	  cook.c / cookdata.h (as cook_tables.h) / sinewin_tablegen.h's ff_sine_window_init
	  + the inverse MDCT of libavutil/tx_template.c (ff_tx_mdct_inv, ff_tx_mdct_inv_full), libavutil/lfg.c's
	    generator and audiodsp.c's vector_clipf

	This file is part of a derivative of FFmpeg. FFmpeg is free software; you can
	redistribute it and/or modify it under the terms of the GNU Lesser General Public
	License as published by the Free Software Foundation; either version 2.1 of the
	License, or (at your option) any later version. It is distributed in the hope that it
	will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
	License for more details. Copyright (c) 2003 Sascha Sommer, 2005 Benjamin Larsson (cook.c);
	this port 2026 Sigurd Lerstad. The corresponding source is published at
	github.com/sigurdle/ffmpeg-codecs.

	Scope -- all of cook.c: mono, stereo (two halves of a frame), joint stereo (coupled
	subbands), and multichannel Cook (up to 5 subpackets, each mono or joint stereo, the
	channel mask from the extradata); 256, 512 or 1024 samples per channel; float output.

	Differences from FFmpeg, all behavior-preserving for that scope:
	  - The surrounding framework (AVCodecContext / AVFrame / the DSP function pointers) is
	    replaced by a self-contained handle; a frame's samples go to the handle's own planar
	    buffer, one per channel in subpacket order, as FFmpeg's planar output.
	  - The inverse MDCT runs its own complex FFT, in double, in place of libavutil/tx (the
	    same transform as plugins/wma, copied from it); cook_test_imdct checks it against a
	    direct O(N^2) evaluation of the definition. FFmpeg computes in float, so the PCM
	    differs from `ffmpeg -f f32le` by float round-off (tests/RealAudio.test.js).
	  - The VLCs are canonical (ff_vlc_init_from_lengths over lengths in ascending order), read
	    a bit at a time against each length's first code rather than through vlc_init's
	    tables. Every Cook table is complete, so no code is invalid.
	  - decode_bytes XORs byte by byte; where the packet's 4-byte alignment would place the
	    key, the handle places it from the subpacket's offset in the frame (FFmpeg's packets
	    are 64-byte aligned), so the bytes and the stale tail of the buffer are FFmpeg's.
	  - The bit reader clamps at 8 bits past the subpacket's end, as FFmpeg's checked reader
	    does; a code of more than one table level read past that clamp takes its later bits
	    from the unclamped position, which no stream that decodes reaches.

	Seek: cook_reset clears the overlap and the gains a frame takes from the one before, and
	keeps the noise generator where it is: its place is the count of noise-coded coefficients
	before the frame, which only a decode from the start knows. FFmpeg has no flush for Cook.

	Boundary (extern "C", prefixed _ on the JS side; see cook_decode_core.js):
	  CookContext* cook_open(void)
	  void    cook_close(CookContext*)
	  int     cook_configure(CookContext*, int channels, int blockAlign, uint8_t* extradata,
	            int extradataSize, int info[2])   info = {samplesPerChannel, channels};
	            1, 0 when FFmpeg's init refuses the parameters
	  uint8_t* cook_input_ptr(CookContext*)       blockAlign bytes of the frame go here
	  void    cook_reset(CookContext*, int frame) frame 0 restarts the stream as at open
	  int     cook_decode_frame(CookContext*)     the samples per channel it gave (0 for one of
	            the first two frames, which FFmpeg drops), -1 on error
	  float*  cook_channel_ptr(CookContext*, int ch)
	  int     cook_test_imdct(int bits)           max error x 1e9 against the definition
*/

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cook_tables.h"

/* the different Cook versions */
#define MONO            0x1000001
#define STEREO          0x1000002
#define JOINT_STEREO    0x1000003
#define MC_COOK         0x2000000

#define SUBBAND_SIZE    20
#define MAX_SUBPACKETS   5
#define MAX_CHANNELS    (2 * MAX_SUBPACKETS)

#define AV_INPUT_BUFFER_PADDING_SIZE 64
#define MLT_MIN_BITS 8
#define MLT_MAX_BITS 10
#define MLT_MAX_SIZE (1 << MLT_MAX_BITS)

#define DECODE_BYTES_PAD1(bytes) (3 - ((bytes) + 3) % 4)

///////////////////////////////////////////////////////////////////////////////
// Bit reader (get_bits.h, checked)

struct GetBits {
	const uint8_t* buf;
	int index;
	int size_in_bits;
	int size_plus8;
};

static void init_get_bits(GetBits* gb, const uint8_t* buf, int bits)
{
	gb->buf = buf;
	gb->index = 0;
	gb->size_in_bits = bits;
	gb->size_plus8 = bits + 8;
}

/** The `n` bits (1..25) at the reader's position, unread. */
static inline unsigned show_bits(const GetBits* gb, int n)
{
	const uint8_t* p = gb->buf + (gb->index >> 3);
	const uint32_t w = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
	return (w << (gb->index & 7)) >> (32 - n);
}

static inline void skip_bits(GetBits* gb, int n)
{
	const int next = gb->index + n;
	gb->index = next < gb->size_plus8 ? next : gb->size_plus8;
}

static inline unsigned get_bits(GetBits* gb, int n)
{
	const unsigned v = show_bits(gb, n);
	skip_bits(gb, n);
	return v;
}

static inline unsigned get_bits1(GetBits* gb) { return get_bits(gb, 1); }
static inline int get_bits_count(const GetBits* gb) { return gb->index; }
static inline int get_bits_left(const GetBits* gb) { return gb->size_in_bits - gb->index; }

static int get_unary(GetBits* gb, int stop, int len)
{
	int i;
	for (i = 0; i < len && (int)get_bits1(gb) != stop; i++) {
	}
	return i;
}

///////////////////////////////////////////////////////////////////////////////
// Canonical VLC (build_vlc over ff_vlc_init_from_lengths)

struct VLC {
	int first[17];		// per length, the first code
	int count[17];		// per length, the codes of it
	int start[17];		// per length, its first symbol's index
	int symbols[MAX_COOK_VLC_ENTRIES];
	int max_len;
};

/** cook.c's build_vlc: `counts[i]` codes of length i + 1, the symbols in that order, `offset` added to each. */
static void build_vlc(VLC* vlc, const uint8_t counts[16], const void* syms, int symbol_size, int offset)
{
	unsigned num = 0;
	int code = 0;
	vlc->max_len = 0;
	for (int len = 1; len <= 16; len++) {
		const int n = counts[len - 1];
		vlc->first[len] = code;
		vlc->count[len] = n;
		vlc->start[len] = (int)num;
		for (int k = 0; k < n; k++, num++) {
			vlc->symbols[num] = (symbol_size == 2 ? ((const uint16_t*)syms)[num] : ((const uint8_t*)syms)[num]) + offset;
		}
		if (n) vlc->max_len = len;
		code = (code + n) << 1;
	}
}

static int get_vlc(GetBits* gb, const VLC* vlc)
{
	const unsigned bits = show_bits(gb, vlc->max_len);
	for (int len = 1; len <= vlc->max_len; len++) {
		const int code = (int)(bits >> (vlc->max_len - len));
		const int k = code - vlc->first[len];
		if (k >= 0 && k < vlc->count[len]) {
			skip_bits(gb, len);
			return vlc->symbols[vlc->start[len] + k];
		}
	}
	return -1;
}

///////////////////////////////////////////////////////////////////////////////
// Noise generator: libavutil's lagged Fibonacci generator, av_lfg_init(0)'s state (from plugins/ac3)

static const uint32_t LFG_INIT_STATE[64] = {
	0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
	993487710u, 4117489507u, 3416434684u, 2538713799u, 1528817306u, 2248869295u, 723931338u, 2460581808u,
	1930815723u, 2338490275u, 769382579u, 487165090u, 1785050232u, 3383897524u, 2520251343u, 3561126196u,
	3012616885u, 2460503346u, 554741894u, 631838767u, 596809201u, 3338159863u, 1549482577u, 3869751860u,
	3596186405u, 2771903455u, 3414222132u, 3941397212u, 2612751313u, 782810385u, 2349256288u, 1750707997u,
	4049204814u, 3256073478u, 710768517u, 3860978772u, 3100351118u, 3869544952u, 2245517093u, 2440927982u,
	2975253779u, 1540958685u, 4138326705u, 3287047978u, 1377116941u, 3803609047u, 1881028327u, 1409671879u,
	3721083618u, 2511890154u, 514931866u, 879118018u, 2342815014u, 3005606335u, 703626569u, 3381055288u,
};

struct LFG {
	uint32_t state[64];
	unsigned index;
};

static void lfg_init(LFG* c)
{
	memcpy(c->state, LFG_INIT_STATE, sizeof(c->state));
	c->index = 0;
}

static inline uint32_t lfg_get(LFG* c)
{
	const uint32_t a = c->state[c->index & 63] = c->state[(c->index - 24) & 63] + c->state[(c->index - 55) & 63];
	c->index += 1u;
	return a;
}

///////////////////////////////////////////////////////////////////////////////
// Tables computed at start-up

struct Cpx { double re, im; };

static float pow2tab[127];
static float rootpow2tab[127];
static VLC g_envelope_quant_index[13];
static VLC g_sqvh[7];
static VLC g_channel_coupling[5];		// by js_vlc_bits - 2
/** Per transform size (log2 8..10), ff_tx_mdct_gen_exp's rotation for a scale of 1/32768. */
static Cpx g_mdct_exp[MLT_MAX_BITS + 1][MLT_MAX_SIZE / 2];
static Cpx g_fft_tw[MLT_MAX_SIZE / 4];
static int g_tables_ready;

/* table generator */
static void init_pow2table(void)
{
	/* fast way of computing 2^i and 2^(0.5*i) for -63 <= i < 64 */
	static const float exp2_tab[2] = {1, (float)M_SQRT2};
	float exp2_val = powf(2, -63);
	float root_val = powf(2, -32);
	for (int i = -63; i < 64; i++) {
		if (!(i & 1))
			root_val *= 2;
		pow2tab[63 + i] = exp2_val;
		rootpow2tab[63 + i] = root_val * exp2_tab[i & 1];
		exp2_val *= 2;
	}
}

static void mdct_exp_init(Cpx* exp, int len, double scale)
{
	// ff_tx_mdct_gen_exp: a scale whose root goes on each of the pre- and post-rotation.
	const int len2 = len >> 1;
	const double theta = (scale < 0 ? len2 : 0) + 1.0 / 8.0;
	const double root = sqrt(fabs(scale));
	for (int i = 0; i < len2; i++) {
		const double alpha = M_PI_2 * (i + theta) / len2;
		exp[i].re = cos(alpha) * root;
		exp[i].im = sin(alpha) * root;
	}
}

static void tables_init(void)
{
	if (g_tables_ready) return;
	init_pow2table();
	for (int i = 0; i < 13; i++)
		build_vlc(&g_envelope_quant_index[i], envelope_quant_index_huffcounts[i], envelope_quant_index_huffsyms[i], 1, -12);
	for (int i = 0; i < 7; i++)
		build_vlc(&g_sqvh[i], cvh_huffcounts[i], cvh_huffsyms[i], 1 + (i == 3), 0);
	for (int i = 0; i < 5; i++)
		build_vlc(&g_channel_coupling[i], ccpl_huffcounts[i], ccpl_huffsyms[i], 1, 0);
	for (int bits = MLT_MIN_BITS; bits <= MLT_MAX_BITS; bits++)
		mdct_exp_init(g_mdct_exp[bits], 1 << bits, 1.0 / 32768.0);
	for (int i = 0; i < MLT_MAX_SIZE / 4; i++) {
		const double ang = 2.0 * M_PI * i / (MLT_MAX_SIZE / 2);
		g_fft_tw[i].re = cos(ang);
		g_fft_tw[i].im = sin(ang);
	}
	g_tables_ready = 1;
}

///////////////////////////////////////////////////////////////////////////////
// IMDCT: ff_tx_mdct_inv over a radix-2 inverse FFT, and ff_tx_mdct_inv_full around it (as plugins/wma).
// `len` coefficients go in and 2*len samples come out.

static void fft_inverse(Cpx* z, int n)
{
	for (int i = 1, j = 0; i < n; i++) {
		int bit = n >> 1;
		for (; j & bit; bit >>= 1) j ^= bit;
		j ^= bit;
		if (i < j) { const Cpx t = z[i]; z[i] = z[j]; z[j] = t; }
	}
	for (int size = 2; size <= n; size <<= 1) {
		const int half = size >> 1;
		const int stride = (MLT_MAX_SIZE / 2) / size;
		for (int i = 0; i < n; i += size) {
			for (int j = 0; j < half; j++) {
				const Cpx w = g_fft_tw[j * stride];
				Cpx* a = &z[i + j];
				Cpx* b = &z[i + j + half];
				const double vr = b->re * w.re - b->im * w.im;
				const double vi = b->re * w.im + b->im * w.re;
				b->re = a->re - vr;
				b->im = a->im - vi;
				a->re += vr;
				a->im += vi;
			}
		}
	}
}

static void imdct_half(float* dst, const float* src, int len, const Cpx* exp)
{
	static Cpx z[MLT_MAX_SIZE / 2];
	const int len2 = len >> 1;
	const int len4 = len >> 2;

	for (int i = 0; i < len2; i++) {
		const double re = src[len - 1 - 2 * i];
		const double im = src[2 * i];
		z[i].re = re * exp[i].re - im * exp[i].im;
		z[i].im = re * exp[i].im + im * exp[i].re;
	}

	fft_inverse(z, len2);

	for (int i = 0; i < len4; i++) {
		const int i0 = len4 + i, i1 = len4 - i - 1;
		const Cpx src1 = { z[i1].im, z[i1].re };
		const Cpx src0 = { z[i0].im, z[i0].re };

		z[i1].re = src1.re * exp[i1].im - src1.im * exp[i1].re;
		z[i0].im = src1.re * exp[i1].re + src1.im * exp[i1].im;
		z[i0].re = src0.re * exp[i0].im - src0.im * exp[i0].re;
		z[i1].im = src0.re * exp[i0].re + src0.im * exp[i0].im;
	}

	for (int i = 0; i < len2; i++) {
		dst[2 * i] = (float)z[i].re;
		dst[2 * i + 1] = (float)z[i].im;
	}
}

/** ff_tx_mdct_inv_full: the half transform in the middle, the outer quarters mirrored from it. */
static void imdct_full(float* dst, const float* src, int len_bits)
{
	const int n = 1 << len_bits;
	imdct_half(dst + n / 2, src, n, g_mdct_exp[len_bits]);
	const int len = n << 1, len2 = n, len4 = n >> 1;
	for (int i = 0; i < len4; i++) {
		dst[i] = -dst[len2 - i - 1];
		dst[len - i - 1] = dst[len2 + i];
	}
}

///////////////////////////////////////////////////////////////////////////////
// Context

struct cook_gains {
	int* now;
	int* previous;
};

struct COOKSubpacket {
	int ch_idx;
	int size;
	int offset;			// in the frame: where FFmpeg's decode_bytes finds it, 4-byte aligned or not
	int num_channels;
	int cookversion;
	int subbands;
	int js_subband_start;
	int js_vlc_bits;
	int samples_per_channel;
	int log2_numvector_size;
	unsigned int channel_mask;
	int joint_stereo;
	int bits_per_subpacket;
	int bits_per_subpdiv;
	int total_subbands;
	int numvector_size;		// 1 << log2_numvector_size;

	float mono_previous_buffer1[1024];
	float mono_previous_buffer2[1024];

	cook_gains gains1;
	cook_gains gains2;
	int gain_1[9];
	int gain_2[9];
	int gain_3[9];
	int gain_4[9];
};

struct CookContext {
	GetBits gb;
	int channels;
	int block_align;
	/* stream data */
	int num_vectors;
	int samples_per_channel;
	int mlt_bits;
	/* states */
	LFG random_state;
	int discarded_packets;

	float mlt_window[MLT_MAX_SIZE];

	/* generate tables and related variables */
	int gain_size_factor;
	float gain_table[31];

	/* data buffers */
	uint8_t* input;				// block_align bytes and FFmpeg's packet padding
	uint8_t* decoded_bytes_buffer;
	float mono_mdct_output[2048];
	float decode_buffer_1[1024];
	float decode_buffer_2[1024];
	float decode_buffer_0[1060];	/* static allocation for joint decode */

	int num_subpackets;
	COOKSubpacket subpacket[MAX_SUBPACKETS];

	float samples[MAX_CHANNELS][MLT_MAX_SIZE];
};

/* table generator */
static void init_gain_table(CookContext* q)
{
	q->gain_size_factor = q->samples_per_channel / 8;
	for (int i = 0; i < 31; i++)
		q->gain_table[i] = (float)pow(pow2tab[i + 48], (1.0 / (double)q->gain_size_factor));
}

static void init_cook_mlt(CookContext* q)
{
	const int mlt_size = q->samples_per_channel;
	/* Initialize the MLT window: simple sine window (ff_sine_window_init). */
	for (int j = 0; j < mlt_size; j++) {
		q->mlt_window[j] = sinf((float)((j + 0.5) * (M_PI / (2.0 * mlt_size))));
		q->mlt_window[j] = (float)(q->mlt_window[j] * sqrt(2.0 / q->samples_per_channel));
	}
	q->mlt_bits = 0;
	while ((1 << q->mlt_bits) < mlt_size) q->mlt_bits++;
}

/**
 * Cook indata decoding, every 32 bits are XORed with 0x37c511f2, as FFmpeg's decode_bytes: from the 4-byte boundary at or
 * before the subpacket (`off` bytes back), whole words up to `bytes` + 3 past it. Returns `off`, where the bits start.
 */
static int decode_bytes(const uint8_t* inbuffer, int offset, uint8_t* out, int bytes)
{
	static const uint8_t key[4] = {0x37, 0xc5, 0x11, 0xf2};
	const int off = offset & 3;
	const uint8_t* buf = inbuffer + offset - off;
	const int words = (bytes + 3 + off) / 4;
	for (int k = 0; k < 4 * words; k++)
		out[k] = buf[k] ^ key[(k - off) & 3];
	return off;
}

/**
 * Fill the gain array for the timedomain quantization.
 */
static void decode_gain_info(GetBits* gb, int* gaininfo)
{
	int i, n;

	n = get_unary(gb, 0, get_bits_left(gb));	// amount of elements*2 to update

	i = 0;
	while (n--) {
		const int index = get_bits(gb, 3);
		const int gain = get_bits1(gb) ? (int)get_bits(gb, 4) - 7 : -1;

		while (i <= index)
			gaininfo[i++] = gain;
	}
	while (i <= 8)
		gaininfo[i++] = 0;
}

/**
 * Create the quant index table needed for the envelope.
 */
static int decode_envelope(CookContext* q, COOKSubpacket* p, int* quant_index_table)
{
	quant_index_table[0] = (int)get_bits(&q->gb, 6) - 6;	// This is used later in categorize

	for (int i = 1; i < p->total_subbands; i++) {
		int vlc_index = i;
		if (i >= p->js_subband_start * 2) {
			vlc_index -= p->js_subband_start;
		} else {
			vlc_index /= 2;
			if (vlc_index < 1)
				vlc_index = 1;
		}
		if (vlc_index > 13)
			vlc_index = 13;	// the VLC tables >13 are identical to No. 13

		const int j = get_vlc(&q->gb, &g_envelope_quant_index[vlc_index - 1]);
		quant_index_table[i] = quant_index_table[i - 1] + j;	// differential encoding
		if (quant_index_table[i] > 63 || quant_index_table[i] < -63)
			return -1;	// "Invalid quantizer"
	}

	return 0;
}

static inline int clip_uintp2(int a, int p)
{
	if (a & ~((1 << p) - 1)) return (~a) >> 31 & ((1 << p) - 1);
	return a;
}

/**
 * Calculate the category and category_index vector.
 */
static void categorize(CookContext* q, COOKSubpacket* p, const int* quant_index_table, int* category, int* category_index)
{
	int exp_idx, bias, tmpbias1, tmpbias2, bits_left, num_bits, index, v, i, j;
	int exp_index2[102] = { 0 };
	int exp_index1[102] = { 0 };

	int tmp_categorize_array[128 * 2] = { 0 };
	int tmp_categorize_array1_idx = p->numvector_size;
	int tmp_categorize_array2_idx = p->numvector_size;

	bits_left = p->bits_per_subpacket - get_bits_count(&q->gb);

	if (bits_left > q->samples_per_channel)
		bits_left = q->samples_per_channel + ((bits_left - q->samples_per_channel) * 5) / 8;

	bias = -32;

	/* Estimate bias. */
	for (i = 32; i > 0; i = i / 2) {
		num_bits = 0;
		index = 0;
		for (j = p->total_subbands; j > 0; j--) {
			exp_idx = clip_uintp2((i - quant_index_table[index] + bias) / 2, 3);
			index++;
			num_bits += expbits_tab[exp_idx];
		}
		if (num_bits >= bits_left - 32)
			bias += i;
	}

	/* Calculate total number of bits. */
	num_bits = 0;
	for (i = 0; i < p->total_subbands; i++) {
		exp_idx = clip_uintp2((bias - quant_index_table[i]) / 2, 3);
		num_bits += expbits_tab[exp_idx];
		exp_index1[i] = exp_idx;
		exp_index2[i] = exp_idx;
	}
	tmpbias1 = tmpbias2 = num_bits;

	for (j = 1; j < p->numvector_size; j++) {
		if (tmpbias1 + tmpbias2 > 2 * bits_left) {	/* ---> */
			int max = -999999;
			index = -1;
			for (i = 0; i < p->total_subbands; i++) {
				if (exp_index1[i] < 7) {
					v = (-2 * exp_index1[i]) - quant_index_table[i] + bias;
					if (v >= max) {
						max = v;
						index = i;
					}
				}
			}
			if (index == -1)
				break;
			tmp_categorize_array[tmp_categorize_array1_idx++] = index;
			tmpbias1 -= expbits_tab[exp_index1[index]] - expbits_tab[exp_index1[index] + 1];
			++exp_index1[index];
		} else {	/* <--- */
			int min = 999999;
			index = -1;
			for (i = 0; i < p->total_subbands; i++) {
				if (exp_index2[i] > 0) {
					v = (-2 * exp_index2[i]) - quant_index_table[i] + bias;
					if (v < min) {
						min = v;
						index = i;
					}
				}
			}
			if (index == -1)
				break;
			tmp_categorize_array[--tmp_categorize_array2_idx] = index;
			tmpbias2 -= expbits_tab[exp_index2[index]] - expbits_tab[exp_index2[index] - 1];
			--exp_index2[index];
		}
	}

	for (i = 0; i < p->total_subbands; i++)
		category[i] = exp_index2[i];

	for (i = 0; i < p->numvector_size - 1; i++)
		category_index[i] = tmp_categorize_array[tmp_categorize_array2_idx++];
}

/**
 * Expand the category vector.
 */
static inline void expand_category(CookContext* q, int* category, int* category_index)
{
	for (int i = 0; i < q->num_vectors; i++) {
		const int idx = category_index[i];
		if (++category[idx] >= (int)(sizeof(dither_tab) / sizeof(dither_tab[0])))
			--category[idx];
	}
}

/**
 * The real requantization of the mltcoefs
 */
static void scalar_dequant_float(CookContext* q, int index, int quant_index, int* subband_coef_index,
	int* subband_coef_sign, float* mlt_p)
{
	float f1;

	for (int i = 0; i < SUBBAND_SIZE; i++) {
		if (subband_coef_index[i]) {
			f1 = quant_centroid_tab[index][subband_coef_index[i]];
			if (subband_coef_sign[i])
				f1 = -f1;
		} else {
			/* noise coding where subband_coef_index[i] is 0 */
			f1 = dither_tab[index];
			if (lfg_get(&q->random_state) < 0x80000000u)
				f1 = -f1;
		}
		mlt_p[i] = f1 * rootpow2tab[quant_index + 63];
	}
}

/**
 * Unpack the subband_coef_index and subband_coef_sign vectors.
 */
static int unpack_SQVH(CookContext* q, COOKSubpacket* p, int category, int* subband_coef_index, int* subband_coef_sign)
{
	int i, j;
	int vlc, vd, tmp, result;

	vd = vd_tab[category];
	result = 0;
	for (i = 0; i < vpr_tab[category]; i++) {
		vlc = get_vlc(&q->gb, &g_sqvh[category]);
		if (p->bits_per_subpacket < get_bits_count(&q->gb)) {
			vlc = 0;
			result = 1;
		}
		for (j = vd - 1; j >= 0; j--) {
			tmp = (vlc * invradix_tab[category]) / 0x100000;
			subband_coef_index[vd * i + j] = vlc - tmp * (kmax_tab[category] + 1);
			vlc = tmp;
		}
		for (j = 0; j < vd; j++) {
			if (subband_coef_index[i * vd + j]) {
				if (get_bits_count(&q->gb) < p->bits_per_subpacket) {
					subband_coef_sign[i * vd + j] = get_bits1(&q->gb);
				} else {
					result = 1;
					subband_coef_sign[i * vd + j] = 0;
				}
			} else {
				subband_coef_sign[i * vd + j] = 0;
			}
		}
	}
	return result;
}

/**
 * Fill the mlt_buffer with mlt coefficients.
 */
static void decode_vectors(CookContext* q, COOKSubpacket* p, int* category, int* quant_index_table, float* mlt_buffer)
{
	/* A zero in this table means that the subband coefficient is random noise coded. */
	int subband_coef_index[SUBBAND_SIZE];
	/* A zero in this table means that the subband coefficient is a positive multiplicator. */
	int subband_coef_sign[SUBBAND_SIZE];

	for (int band = 0; band < p->total_subbands; band++) {
		int index = category[band];
		if (category[band] < 7) {
			if (unpack_SQVH(q, p, category[band], subband_coef_index, subband_coef_sign)) {
				index = 7;
				for (int j = 0; j < p->total_subbands; j++)
					category[band + j] = 7;
			}
		}
		if (index >= 7) {
			memset(subband_coef_index, 0, sizeof(subband_coef_index));
			memset(subband_coef_sign, 0, sizeof(subband_coef_sign));
		}
		scalar_dequant_float(q, index, quant_index_table[band], subband_coef_index, subband_coef_sign,
			&mlt_buffer[band * SUBBAND_SIZE]);
	}
}

static int mono_decode(CookContext* q, COOKSubpacket* p, float* mlt_buffer)
{
	int category_index[128] = { 0 };
	int category[128] = { 0 };
	int quant_index_table[102];
	int res;

	if ((res = decode_envelope(q, p, quant_index_table)) < 0)
		return res;
	q->num_vectors = get_bits(&q->gb, p->log2_numvector_size);
	categorize(q, p, quant_index_table, category, category_index);
	expand_category(q, category, category_index);
	for (int i = 0; i < p->total_subbands; i++) {
		if (category[i] > 7)
			return -1;
	}
	decode_vectors(q, p, category, quant_index_table, mlt_buffer);

	return 0;
}

/**
 * the actual requantization of the timedomain samples
 */
static void interpolate_float(CookContext* q, float* buffer, int gain_index, int gain_index_next)
{
	float fc1, fc2;
	fc1 = pow2tab[gain_index + 63];

	if (gain_index == gain_index_next) {	// static gain
		for (int i = 0; i < q->gain_size_factor; i++)
			buffer[i] *= fc1;
	} else {	// smooth gain
		fc2 = q->gain_table[15 + (gain_index_next - gain_index)];
		for (int i = 0; i < q->gain_size_factor; i++) {
			buffer[i] *= fc1;
			fc1 *= fc2;
		}
	}
}

/**
 * Apply transform window, overlap buffers.
 */
static void imlt_window_float(CookContext* q, float* inbuffer, cook_gains* gains_ptr, float* previous_buffer)
{
	const float fc = pow2tab[gains_ptr->previous[0] + 63];
	/* The weird thing here, is that the two halves of the time domain
	 * buffer are swapped. Also, the newest data, that we save away for
	 * next frame, has the wrong sign. Hence the subtraction below.
	 * Almost sounds like a complex conjugate/reverse data/FFT effect.
	 */

	/* Apply window and overlap */
	for (int i = 0; i < q->samples_per_channel; i++)
		inbuffer[i] = inbuffer[i] * fc * q->mlt_window[i] - previous_buffer[i] * q->mlt_window[q->samples_per_channel - 1 - i];
}

/**
 * The modulated lapped transform, this takes transform coefficients
 * and transforms them into timedomain samples.
 * Apply transform window, overlap buffers, apply gain profile
 * and buffer management.
 */
static void imlt_gain(CookContext* q, float* inbuffer, cook_gains* gains_ptr, float* previous_buffer)
{
	float* buffer0 = q->mono_mdct_output;
	float* buffer1 = q->mono_mdct_output + q->samples_per_channel;

	/* Inverse modified discrete cosine transform */
	imdct_full(q->mono_mdct_output, inbuffer, q->mlt_bits);

	imlt_window_float(q, buffer1, gains_ptr, previous_buffer);

	/* Apply gain profile */
	for (int i = 0; i < 8; i++)
		if (gains_ptr->now[i] || gains_ptr->now[i + 1])
			interpolate_float(q, &buffer1[q->gain_size_factor * i], gains_ptr->now[i], gains_ptr->now[i + 1]);

	/* Save away the current to be previous block. */
	memcpy(previous_buffer, buffer0, q->samples_per_channel * sizeof(*previous_buffer));
}

/**
 * function for getting the jointstereo coupling information
 */
static int decouple_info(CookContext* q, COOKSubpacket* p, int* decouple_tab)
{
	const int vlc = get_bits1(&q->gb);
	const int start = cplband[p->js_subband_start];
	const int end = cplband[p->subbands - 1];
	const int length = end - start + 1;

	if (start > end)
		return 0;

	if (vlc) {
		for (int i = 0; i < length; i++)
			decouple_tab[start + i] = get_vlc(&q->gb, &g_channel_coupling[p->js_vlc_bits - 2]);
	} else {
		for (int i = 0; i < length; i++) {
			const int v = get_bits(&q->gb, p->js_vlc_bits);
			if (v == (1 << p->js_vlc_bits) - 1)
				return -1;	// "decouple value too large"
			decouple_tab[start + i] = v;
		}
	}
	return 0;
}

/**
 * function decouples a pair of signals from a single signal via multiplication.
 */
static void decouple_float(COOKSubpacket* p, int subband, float f1, float f2, float* decode_buffer, float* mlt_buffer1,
	float* mlt_buffer2)
{
	for (int j = 0; j < SUBBAND_SIZE; j++) {
		const int tmp_idx = ((p->js_subband_start + subband) * SUBBAND_SIZE) + j;
		mlt_buffer1[SUBBAND_SIZE * subband + j] = f1 * decode_buffer[tmp_idx];
		mlt_buffer2[SUBBAND_SIZE * subband + j] = f2 * decode_buffer[tmp_idx];
	}
}

/**
 * function for decoding joint stereo data
 */
static int joint_decode(CookContext* q, COOKSubpacket* p, float* mlt_buffer_left, float* mlt_buffer_right)
{
	int res;
	int decouple_tab[SUBBAND_SIZE] = { 0 };
	float* decode_buffer = q->decode_buffer_0;

	memset(decode_buffer, 0, sizeof(q->decode_buffer_0));

	/* Make sure the buffers are zeroed out. */
	memset(mlt_buffer_left, 0, 1024 * sizeof(*mlt_buffer_left));
	memset(mlt_buffer_right, 0, 1024 * sizeof(*mlt_buffer_right));
	if ((res = decouple_info(q, p, decouple_tab)) < 0)
		return res;
	if ((res = mono_decode(q, p, decode_buffer)) < 0)
		return res;
	/* The two channels are stored interleaved in decode_buffer. */
	for (int i = 0; i < p->js_subband_start; i++) {
		for (int j = 0; j < SUBBAND_SIZE; j++) {
			mlt_buffer_left[i * 20 + j] = decode_buffer[i * 40 + j];
			mlt_buffer_right[i * 20 + j] = decode_buffer[i * 40 + 20 + j];
		}
	}

	/* When we reach js_subband_start (the higher frequencies)
	   the coefficients are stored in a coupling scheme. */
	int idx = (1 << p->js_vlc_bits) - 1;
	for (int i = p->js_subband_start; i < p->subbands; i++) {
		const int cpl_tmp = cplband[i];
		idx -= decouple_tab[cpl_tmp];
		const float* cplscale = cplscales[p->js_vlc_bits - 2];	// choose decoupler table
		const float f1 = cplscale[decouple_tab[cpl_tmp] + 1];
		const float f2 = cplscale[idx];
		decouple_float(p, i, f1, f2, decode_buffer, mlt_buffer_left, mlt_buffer_right);
		idx = (1 << p->js_vlc_bits) - 1;
	}

	return 0;
}

/**
 * First part of subpacket decoding:
 *  decode raw stream bytes and read gain info.
 */
static inline void decode_bytes_and_gain(CookContext* q, COOKSubpacket* p, int offset, cook_gains* gains_ptr)
{
	const int off = decode_bytes(q->input, offset, q->decoded_bytes_buffer, p->bits_per_subpacket / 8);
	init_get_bits(&q->gb, q->decoded_bytes_buffer + off, p->bits_per_subpacket);
	decode_gain_info(&q->gb, gains_ptr->now);

	/* Swap current and previous gains */
	int* t = gains_ptr->now;
	gains_ptr->now = gains_ptr->previous;
	gains_ptr->previous = t;
}

/**
 * Saturate the output signal (vector_clipf).
 */
static void saturate_output_float(CookContext* q, float* out)
{
	const float* src = q->mono_mdct_output + q->samples_per_channel;
	for (int i = 0; i < q->samples_per_channel; i++) {
		const float v = src[i];
		out[i] = v > 1.0f ? 1.0f : (v < -1.0f ? -1.0f : v);
	}
}

/**
 * Final part of subpacket decoding:
 *  Apply modulated lapped transform, gain compensation, clip.
 */
static inline void mlt_compensate_output(CookContext* q, float* decode_buffer, cook_gains* gains_ptr,
	float* previous_buffer, float* out)
{
	imlt_gain(q, decode_buffer, gains_ptr, previous_buffer);
	if (out)
		saturate_output_float(q, out);
}

/**
 * Cook subpacket decoding. This function returns one decoded subpacket, usually 1024 samples per channel.
 */
static int decode_subpacket(CookContext* q, COOKSubpacket* p, int offset, int output)
{
	const int sub_packet_size = p->size;
	int res;

	memset(q->decode_buffer_1, 0, sizeof(q->decode_buffer_1));
	decode_bytes_and_gain(q, p, offset, &p->gains1);

	if (p->joint_stereo) {
		if ((res = joint_decode(q, p, q->decode_buffer_1, q->decode_buffer_2)) < 0)
			return res;
	} else {
		if ((res = mono_decode(q, p, q->decode_buffer_1)) < 0)
			return res;

		if (p->num_channels == 2) {
			decode_bytes_and_gain(q, p, offset + sub_packet_size / 2, &p->gains2);
			if ((res = mono_decode(q, p, q->decode_buffer_2)) < 0)
				return res;
		}
	}

	mlt_compensate_output(q, q->decode_buffer_1, &p->gains1, p->mono_previous_buffer1,
		output ? q->samples[p->ch_idx] : NULL);

	if (p->num_channels == 2) {
		mlt_compensate_output(q, q->decode_buffer_2, p->joint_stereo ? &p->gains1 : &p->gains2, p->mono_previous_buffer2,
			output ? q->samples[p->ch_idx + 1] : NULL);
	}

	return 0;
}

static int decode_frame(CookContext* q)
{
	const uint8_t* buf = q->input;
	int offset = 0;
	int chidx = 0;
	const int output = q->discarded_packets >= 2;

	/* estimate subpacket sizes */
	q->subpacket[0].size = q->block_align;

	for (int i = 1; i < q->num_subpackets; i++) {
		q->subpacket[i].size = 2 * buf[q->block_align - q->num_subpackets + i];
		q->subpacket[0].size -= q->subpacket[i].size + 1;
		if (q->subpacket[0].size < 0)
			return -1;	// "frame subpacket size total > avctx->block_align!"
	}

	/* decode supbackets */
	for (int i = 0; i < q->num_subpackets; i++) {
		COOKSubpacket* p = &q->subpacket[i];
		p->bits_per_subpacket = (p->size * 8) >> p->bits_per_subpdiv;
		p->ch_idx = chidx;
		if (decode_subpacket(q, p, offset, output) < 0)
			return -1;
		offset += p->size;
		chidx += p->num_channels;
	}

	/* Discard the first two frames: no valid audio. */
	if (q->discarded_packets < 2) {
		q->discarded_packets++;
		return 0;
	}
	return q->samples_per_channel;
}

/**
 * Cook initialization: cook_decode_init's checks, from the extradata the container gives.
 */
static int configure(CookContext* q, int channels, int block_align, const uint8_t* extradata, int extradata_size)
{
	int s = 0;
	unsigned int channel_mask = 0;
	int samples_per_frame = 0;
	int total_channels = 0;
	int pos = 0;

	if (extradata_size < 8)
		return 0;	// "Necessary extradata missing!"
	if (!channels || channels > MAX_CHANNELS)
		return 0;
	if (block_align <= 0 || block_align >= 0x7fffffff / 8)
		return 0;

	q->channels = channels;
	q->block_align = block_align;
	q->num_subpackets = 0;
	q->samples_per_channel = 0;

	/* Initialize RNG. */
	lfg_init(&q->random_state);

	// bytestream2: a read past the end gives 0s and leaves nothing.
	auto be16 = [&]() -> unsigned {
		if (extradata_size - pos < 2) { pos = extradata_size; return 0; }
		const unsigned v = ((unsigned)extradata[pos] << 8) | extradata[pos + 1];
		pos += 2;
		return v;
	};
	auto be32 = [&]() -> unsigned {
		if (extradata_size - pos < 4) { pos = extradata_size; return 0; }
		const unsigned v = ((unsigned)extradata[pos] << 24) | ((unsigned)extradata[pos + 1] << 16) |
			((unsigned)extradata[pos + 2] << 8) | extradata[pos + 3];
		pos += 4;
		return v;
	};

	while (pos < extradata_size) {
		if (s >= (MAX_SUBPACKETS < block_align ? MAX_SUBPACKETS : block_align))
			return 0;	// "subpackets > %d"
		COOKSubpacket* p = &q->subpacket[s];
		memset(p, 0, sizeof(*p));
		/* 8 for mono, 16 for stereo, ? for multichannel */
		p->cookversion = (int)be32();
		samples_per_frame = (int)be16();
		p->subbands = (int)be16();
		be32();	// Unknown unused
		p->js_subband_start = (int)be16();
		if (p->js_subband_start >= 51)
			return 0;	// "js_subband_start %d is too large"
		p->js_vlc_bits = (int)be16();

		/* Initialize extradata related variables. */
		p->samples_per_channel = samples_per_frame / channels;
		p->bits_per_subpacket = block_align * 8;

		/* Initialize default data states. */
		p->log2_numvector_size = 5;
		p->total_subbands = p->subbands;
		p->num_channels = 1;

		/* Initialize version-dependent variables */
		p->joint_stereo = 0;
		switch (p->cookversion) {
		case MONO:
			if (channels != 1)
				return 0;	// "Container channels" not 1
			break;
		case STEREO:
			if (channels != 1) {
				p->bits_per_subpdiv = 1;
				p->num_channels = 2;
			}
			break;
		case JOINT_STEREO:
			if (channels != 2)
				return 0;	// "Container channels" not 2
			if (extradata_size >= 16) {
				p->total_subbands = p->subbands + p->js_subband_start;
				p->joint_stereo = 1;
				p->num_channels = 2;
			}
			if (p->samples_per_channel > 256)
				p->log2_numvector_size = 6;
			if (p->samples_per_channel > 512)
				p->log2_numvector_size = 7;
			break;
		case MC_COOK:
			channel_mask |= p->channel_mask = be32();

			if (__builtin_popcount(p->channel_mask) > 1) {
				p->total_subbands = p->subbands + p->js_subband_start;
				p->joint_stereo = 1;
				p->num_channels = 2;
				p->samples_per_channel = samples_per_frame >> 1;

				if (p->samples_per_channel > 256)
					p->log2_numvector_size = 6;
				if (p->samples_per_channel > 512)
					p->log2_numvector_size = 7;
			} else {
				p->samples_per_channel = samples_per_frame;
			}
			break;
		default:
			return 0;	// "Cook version %d"
		}

		// FFmpeg's test is s > 1, so the second subpacket's count is never compared.
		if (s > 1 && p->samples_per_channel != q->samples_per_channel)
			return 0;	// "different number of samples per channel!"
		else
			q->samples_per_channel = q->subpacket[0].samples_per_channel;

		/* Initialize variable relations */
		p->numvector_size = (1 << p->log2_numvector_size);

		/* Try to catch some obviously faulty streams, otherwise it might be exploitable */
		if (p->total_subbands > 53)
			return 0;
		if (p->joint_stereo && p->js_subband_start > p->subbands)
			return 0;
		if ((p->js_vlc_bits > 6) || (p->js_vlc_bits < 2 * p->joint_stereo))
			return 0;
		if (p->subbands > 50)
			return 0;
		if (p->subbands == 0)
			return 0;
		p->gains1.now = p->gain_1;
		p->gains1.previous = p->gain_2;
		p->gains2.now = p->gain_3;
		p->gains2.previous = p->gain_4;

		if (total_channels + p->num_channels > channels)
			return 0;	// "Too many subpacket channels"
		total_channels += p->num_channels;

		q->num_subpackets++;
		s++;
	}

	if (channel_mask && __builtin_popcount(channel_mask) != total_channels)
		return 0;	// "Channel mask 0x%x does not match %d subpacket channels"

	/* Try to catch some obviously faulty streams, otherwise it might be exploitable */
	if (q->samples_per_channel != 256 && q->samples_per_channel != 512 && q->samples_per_channel != 1024)
		return 0;

	/* Generate tables */
	tables_init();
	init_gain_table(q);

	/* Pad the databuffer with:
	   DECODE_BYTES_PAD1 or DECODE_BYTES_PAD2 for decode_bytes(),
	   AV_INPUT_BUFFER_PADDING_SIZE, for the bitstreamreader. */
	free(q->decoded_bytes_buffer);
	free(q->input);
	q->decoded_bytes_buffer = (uint8_t*)calloc(block_align + DECODE_BYTES_PAD1(block_align) + AV_INPUT_BUFFER_PADDING_SIZE, 1);
	q->input = (uint8_t*)calloc(block_align + AV_INPUT_BUFFER_PADDING_SIZE, 1);
	if (!q->decoded_bytes_buffer || !q->input)
		return 0;

	/* Initialize transform. */
	init_cook_mlt(q);

	q->discarded_packets = 0;
	return 1;
}

extern "C" {

CookContext* cook_open(void) { return (CookContext*)calloc(1, sizeof(CookContext)); }

void cook_close(CookContext* q)
{
	if (!q) return;
	free(q->decoded_bytes_buffer);
	free(q->input);
	free(q);
}

int cook_configure(CookContext* q, int channels, int block_align, const uint8_t* extradata, int extradata_size, int* info)
{
	const int ok = configure(q, channels, block_align, extradata, extradata_size);
	info[0] = ok ? q->samples_per_channel : 0;
	info[1] = ok ? q->channels : 0;
	return ok;
}

uint8_t* cook_input_ptr(CookContext* q) { return q->input; }

void cook_reset(CookContext* q, int frame)
{
	for (int s = 0; s < q->num_subpackets; s++) {
		COOKSubpacket* p = &q->subpacket[s];
		memset(p->mono_previous_buffer1, 0, sizeof(p->mono_previous_buffer1));
		memset(p->mono_previous_buffer2, 0, sizeof(p->mono_previous_buffer2));
		memset(p->gain_1, 0, sizeof(p->gain_1));
		memset(p->gain_2, 0, sizeof(p->gain_2));
		memset(p->gain_3, 0, sizeof(p->gain_3));
		memset(p->gain_4, 0, sizeof(p->gain_4));
		p->gains1.now = p->gain_1;
		p->gains1.previous = p->gain_2;
		p->gains2.now = p->gain_3;
		p->gains2.previous = p->gain_4;
	}
	q->discarded_packets = frame < 2 ? frame : 2;
	if (frame == 0) {
		lfg_init(&q->random_state);
		if (q->decoded_bytes_buffer)
			memset(q->decoded_bytes_buffer, 0, q->block_align + DECODE_BYTES_PAD1(q->block_align) + AV_INPUT_BUFFER_PADDING_SIZE);
	}
}

int cook_decode_frame(CookContext* q) { return decode_frame(q); }

float* cook_channel_ptr(CookContext* q, int ch) { return q->samples[ch]; }

/** Max abs error x 1e9 of imdct_full against the definition, for a transform of 1 << bits; random input. */
int cook_test_imdct(int bits)
{
	if (bits < MLT_MIN_BITS || bits > MLT_MAX_BITS) return -1;
	tables_init();
	static float in[MLT_MAX_SIZE], out[MLT_MAX_SIZE * 2];
	const int n = 1 << bits;
	unsigned seed = 12345;
	for (int k = 0; k < n; k++) {
		seed = seed * 1664525 + 1013904223;
		in[k] = (float)((int)(seed >> 8) - (1 << 23)) / (1 << 23) * 32768.0f;
	}
	imdct_full(out, in, bits);
	// y[i] = -scale * sum_k x[k] cos(pi / n * (i + 0.5 + n / 2) * (k + 0.5)), lavu's inverse MDCT
	double max_err = 0;
	for (int i = 0; i < 2 * n; i++) {
		double sum = 0;
		for (int k = 0; k < n; k++) sum += in[k] * cos(M_PI / n * (i + 0.5 + n / 2.0) * (k + 0.5));
		const double err = fabs(sum / 32768.0 + out[i]);
		if (err > max_err) max_err = err;
	}
	return (int)(max_err * 1e9);
}

}
