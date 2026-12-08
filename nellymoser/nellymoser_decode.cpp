/*
 * NellyMoser audio decoder
 * Copyright (c) 2007 a840bda5870ba11f19698ff6eb9581dfb0f95fa5,
 *                    539459aeb7d425140b62a3ec7dbf6dc8e408a306, and
 *                    520e17cd55896441042b14df2566a6eb610ed444
 * Copyright (c) 2007 Loic Minier <lool at dooz.org>
 *                    Benjamin Larsson
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/*
	Nellymoser Asao audio decoder, for WebAssembly.

	A port of FFmpeg's libavcodec/nellymoserdec.c and nellymoser.c (the notice above is theirs:
	the three alphanumeric names are md5 sums of the original implementers', whose code was
	nelly2pcm). Both files are MIT-licensed. What comes from elsewhere in FFmpeg, LGPL-2.1+:
	  + av_lfg_get of libavutil/lfg.h (the additive lagged Fibonacci generator) and the state
	    av_lfg_init(seed 0) of libavutil/lfg.c leaves, as a table (extract_tables.mjs makes it)
	  + vector_fmul_window of libavutil/float_dsp.c
	  + the inverse MDCT as libavutil/tx_template.c defines it (ff_tx_mdct_naive_inv)
	  + the sine window of libavcodec/sinewin_tablegen.h

	The format: mono; a 64-byte block is 23 band powers (6 bits, then 22 deltas of 5), then two
	halves of 198 bits, each 124 coefficients whose bit counts are derived from the powers. A
	coefficient with no bits is noise of its band's power with a random sign. Each half is a
	128-point inverse MDCT overlapped with the half before, so a block gives 256 samples and
	the blocks of a stream go through one context, in order.

	Differences from FFmpeg:
	  - The inverse MDCT is the definition evaluated directly from a table of cosines (128
	    multiply-adds per sample, in double) in place of libavutil/tx's FFT: one size, and no
	    FFT to get wrong. The output differs from FFmpeg's by float round-off
	    (tests/Nellymoser.test.js).

	Boundary (extern "C", prefixed _ on the JS side; see nellymoser_decode_core.js):
	  NellyContext* nelly_open(void)
	  void     nelly_close(NellyContext*)
	  void     nelly_reset(NellyContext*)     clears the overlap and reseeds the noise generator
	  uint8_t* nelly_input_ptr(NellyContext*) the 64 bytes the next block is written to
	  float*   nelly_decode_block(NellyContext*)   decodes that block; its 256 samples
*/

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NELLY_BANDS       23
#define NELLY_BLOCK_LEN   64
#define NELLY_HEADER_BITS 116
#define NELLY_DETAIL_BITS 198
#define NELLY_BUF_LEN     128
#define NELLY_FILL_LEN    124
#define NELLY_BIT_CAP     6
#define NELLY_BASE_OFF    4228
#define NELLY_BASE_SHIFT  19
#define NELLY_SAMPLES     (2 * NELLY_BUF_LEN)

#define FFMAX(a, b) ((a) > (b) ? (a) : (b))
#define FFABS(a) ((a) >= 0 ? (a) : (-(a)))

extern const float    nelly_dequantization_table[127];
extern const uint8_t  nelly_band_sizes_table[NELLY_BANDS];
extern const uint16_t nelly_init_table[64];
extern const int16_t  nelly_delta_table[32];
extern const uint32_t nelly_lfg_seed0_state[64];

struct NellyContext {
	uint32_t lfg_state[64];
	int      lfg_index;
	float    scale_bias;
	float    imdct_buf[2][NELLY_BUF_LEN];
	float*   imdct_out;
	float*   imdct_prev;
	uint8_t  block[NELLY_BLOCK_LEN];
	float    audio[NELLY_SAMPLES];
};

struct GetBits {
	const uint8_t* data;
	int index;
};

static void tables_init(void);
static void get_sample_bits(const float* buf, int* bits);
static void imdct_half(float* dst, const float* src);
static void vector_fmul_window(float* dst, const float* src0, const float* src1, const float* win, int len);
static unsigned lfg_get(NellyContext* s);
static unsigned get_bits(GetBits* gb, int n);

static float g_sine_128[NELLY_BUF_LEN];

static void nelly_decode_block_into(NellyContext* s, const unsigned char block[NELLY_BLOCK_LEN], float audio[NELLY_SAMPLES])
{
	int i, j;
	float buf[NELLY_FILL_LEN], pows[NELLY_FILL_LEN];
	float *aptr, *bptr, *pptr, val, pval;
	int bits[NELLY_BUF_LEN];
	unsigned char v;
	GetBits gb = {block, 0};

	bptr = buf;
	pptr = pows;
	val = nelly_init_table[get_bits(&gb, 6)];
	for (i = 0; i < NELLY_BANDS; i++) {
		if (i > 0)
			val += nelly_delta_table[get_bits(&gb, 5)];
		pval = -exp2(val / 2048) * s->scale_bias;
		for (j = 0; j < nelly_band_sizes_table[i]; j++) {
			*bptr++ = val;
			*pptr++ = pval;
		}
	}

	get_sample_bits(buf, bits);

	for (i = 0; i < 2; i++) {
		aptr = audio + i * NELLY_BUF_LEN;

		gb.index = NELLY_HEADER_BITS + i * NELLY_DETAIL_BITS;

		for (j = 0; j < NELLY_FILL_LEN; j++) {
			if (bits[j] <= 0) {
				aptr[j] = M_SQRT1_2 * pows[j];
				if (lfg_get(s) & 1)
					aptr[j] *= -1.0;
			} else {
				v = get_bits(&gb, bits[j]);
				aptr[j] = nelly_dequantization_table[(1 << bits[j]) - 1 + v] * pows[j];
			}
		}
		memset(&aptr[NELLY_FILL_LEN], 0, (NELLY_BUF_LEN - NELLY_FILL_LEN) * sizeof(float));

		imdct_half(s->imdct_out, aptr);
		vector_fmul_window(aptr, s->imdct_prev + NELLY_BUF_LEN / 2, s->imdct_out, g_sine_128, NELLY_BUF_LEN / 2);
		float* swap = s->imdct_out;
		s->imdct_out = s->imdct_prev;
		s->imdct_prev = swap;
	}
}

// ---- the boundary ----

extern "C" {

void nelly_reset(NellyContext* s)
{
	memcpy(s->lfg_state, nelly_lfg_seed0_state, sizeof(s->lfg_state));
	s->lfg_index = 0;
	memset(s->imdct_buf, 0, sizeof(s->imdct_buf));
	s->imdct_out = s->imdct_buf[0];
	s->imdct_prev = s->imdct_buf[1];
}

NellyContext* nelly_open(void)
{
	tables_init();
	NellyContext* s = (NellyContext*)calloc(1, sizeof(NellyContext));
	if (!s) return 0;
	s->scale_bias = 1.0 / (32768 * 8);
	nelly_reset(s);
	return s;
}

void nelly_close(NellyContext* s) { free(s); }

uint8_t* nelly_input_ptr(NellyContext* s) { return s->block; }

float* nelly_decode_block(NellyContext* s)
{
	nelly_decode_block_into(s, s->block, s->audio);
	return s->audio;
}

}	// extern "C"

// ---- the bit allocation (nellymoser.c) ----

static inline int av_clip(int a, int amin, int amax)
{
	if (a < amin) return amin;
	if (a > amax) return amax;
	return a;
}

static inline int av_log2(unsigned v) { return 31 - __builtin_clz(v | 1); }

static inline int signed_shift(int i, int shift)
{
	if (shift > 0)
		return (unsigned)i << shift;
	return i >> -shift;
}

static int sum_bits(short* buf, short shift, short off)
{
	int i, ret = 0;

	for (i = 0; i < NELLY_FILL_LEN; i++) {
		int b = buf[i] - off;
		b = ((b >> (shift - 1)) + 1) >> 1;
		ret += av_clip(b, 0, NELLY_BIT_CAP);
	}

	return ret;
}

static int headroom(int* la)
{
	int l;
	if (*la == 0) {
		return 31;
	}
	l = 30 - av_log2(FFABS(*la));
	*la *= 1 << l;
	return l;
}

static void get_sample_bits(const float* buf, int* bits)
{
	int i, j;
	short sbuf[128];
	int bitsum = 0, last_bitsum, small_bitsum, big_bitsum;
	short shift, shift_saved;
	int max, sum, last_off, tmp;
	int big_off, small_off;
	int off;

	max = 0;
	for (i = 0; i < NELLY_FILL_LEN; i++) {
		max = FFMAX(max, buf[i]);
	}
	shift = -16;
	shift += headroom(&max);

	sum = 0;
	for (i = 0; i < NELLY_FILL_LEN; i++) {
		sbuf[i] = signed_shift(buf[i], shift);
		sbuf[i] = (3 * sbuf[i]) >> 2;
		sum += sbuf[i];
	}

	shift += 11;
	shift_saved = shift;
	sum -= NELLY_DETAIL_BITS << shift;
	shift += headroom(&sum);
	small_off = (NELLY_BASE_OFF * (sum >> 16)) >> 15;
	shift = shift_saved - (NELLY_BASE_SHIFT + shift - 31);

	small_off = signed_shift(small_off, shift);

	bitsum = sum_bits(sbuf, shift_saved, small_off);

	if (bitsum != NELLY_DETAIL_BITS) {
		off = bitsum - NELLY_DETAIL_BITS;

		for (shift = 0; FFABS(off) <= 16383; shift++)
			off *= 2;

		off = (off * NELLY_BASE_OFF) >> 15;
		shift = shift_saved - (NELLY_BASE_SHIFT + shift - 15);

		off = signed_shift(off, shift);

		for (j = 1; j < 20; j++) {
			last_off = small_off;
			small_off += off;
			last_bitsum = bitsum;

			bitsum = sum_bits(sbuf, shift_saved, small_off);

			if ((bitsum - NELLY_DETAIL_BITS) * (last_bitsum - NELLY_DETAIL_BITS) <= 0)
				break;
		}

		if (bitsum > NELLY_DETAIL_BITS) {
			big_off = small_off;
			small_off = last_off;
			big_bitsum = bitsum;
			small_bitsum = last_bitsum;
		} else {
			big_off = last_off;
			big_bitsum = last_bitsum;
			small_bitsum = bitsum;
		}

		while (bitsum != NELLY_DETAIL_BITS && j <= 19) {
			off = (big_off + small_off) >> 1;
			bitsum = sum_bits(sbuf, shift_saved, off);
			if (bitsum > NELLY_DETAIL_BITS) {
				big_off = off;
				big_bitsum = bitsum;
			} else {
				small_off = off;
				small_bitsum = bitsum;
			}
			j++;
		}

		if (abs(big_bitsum - NELLY_DETAIL_BITS) >= abs(small_bitsum - NELLY_DETAIL_BITS)) {
			bitsum = small_bitsum;
		} else {
			small_off = big_off;
			bitsum = big_bitsum;
		}
	}

	for (i = 0; i < NELLY_FILL_LEN; i++) {
		tmp = sbuf[i] - small_off;
		tmp = ((tmp >> (shift_saved - 1)) + 1) >> 1;
		bits[i] = av_clip(tmp, 0, NELLY_BIT_CAP);
	}

	if (bitsum > NELLY_DETAIL_BITS) {
		tmp = i = 0;
		while (tmp < NELLY_DETAIL_BITS) {
			tmp += bits[i];
			i++;
		}

		bits[i - 1] -= tmp - NELLY_DETAIL_BITS;
		for (; i < NELLY_FILL_LEN; i++)
			bits[i] = 0;
	}
}

// ---- the transform, the window, the noise, the bits ----

/** g_imdct_cos[n][j]: the weight of coefficient j in output sample n, sign included (ff_tx_mdct_naive_inv). */
static double g_imdct_cos[NELLY_BUF_LEN][NELLY_BUF_LEN];
static int g_tables_ready = 0;

static void tables_init(void)
{
	if (g_tables_ready) return;
	// ff_sine_window_init
	for (int i = 0; i < NELLY_BUF_LEN; i++)
		g_sine_128[i] = sinf((i + 0.5) * (M_PI / (2.0 * NELLY_BUF_LEN)));

	const int len = NELLY_BUF_LEN >> 1;
	const int len2 = len * 2;
	const double phase = M_PI / (4.0 * len2);
	for (int i = 0; i < len; i++) {
		double i_d = phase * (4 * len - 2 * i - 1);
		double i_u = phase * (3 * len2 + 2 * i + 1);
		for (int j = 0; j < len2; j++) {
			double a = (2 * j + 1);
			g_imdct_cos[i][j] = cos(a * i_d);
			g_imdct_cos[i + len][j] = -cos(a * i_u);
		}
	}
	g_tables_ready = 1;
}

/** The half-length inverse MDCT of 128 coefficients, scale 1: 128 samples. */
static void imdct_half(float* dst, const float* src)
{
	for (int n = 0; n < NELLY_BUF_LEN; n++) {
		const double* w = g_imdct_cos[n];
		double sum = 0.0;
		for (int j = 0; j < NELLY_FILL_LEN; j++)	// the coefficients past NELLY_FILL_LEN are 0
			sum += w[j] * src[j];
		dst[n] = (float)sum;
	}
}

static void vector_fmul_window(float* dst, const float* src0, const float* src1, const float* win, int len)
{
	int i, j;

	dst  += len;
	win  += len;
	src0 += len;

	for (i = -len, j = len - 1; i < 0; i++, j--) {
		float s0 = src0[i];
		float s1 = src1[j];
		float wi = win[i];
		float wj = win[j];
		dst[i] = s0 * wj - s1 * wi;
		dst[j] = s0 * wi + s1 * wj;
	}
}

/** av_lfg_get */
static unsigned lfg_get(NellyContext* s)
{
	unsigned a = s->lfg_state[s->lfg_index & 63] = s->lfg_state[(s->lfg_index - 24) & 63] + s->lfg_state[(s->lfg_index - 55) & 63];
	s->lfg_index += 1U;
	return a;
}

/** get_bits of a little-endian reader (BITSTREAM_READER_LE): 1 to 6 bits, never past the block's 512. */
static unsigned get_bits(GetBits* gb, int n)
{
	const int at = gb->index >> 3;
	unsigned word = gb->data[at];
	if (at + 1 < NELLY_BLOCK_LEN)
		word |= gb->data[at + 1] << 8;
	gb->index += n;
	return (word >> ((gb->index - n) & 7)) & ((1u << n) - 1);
}

// ---- tables (nellymoser.c) ----

const float nelly_dequantization_table[127] = {
 0.0000000000,

-0.8472560048, 0.7224709988,

-1.5247479677,-0.4531480074, 0.3753609955, 1.4717899561,

-1.9822579622,-1.1929379702,-0.5829370022,-0.0693780035, 0.3909569979, 0.9069200158, 1.4862740040, 2.2215409279,

-2.3887870312,-1.8067539930,-1.4105420113,-1.0773609877,-0.7995010018,-0.5558109879,-0.3334020078,-0.1324490011,
 0.0568020009, 0.2548770010, 0.4773550034, 0.7386850119, 1.0443060398, 1.3954459429, 1.8098750114, 2.3918759823,

-2.3893830776,-1.9884680510,-1.7514040470,-1.5643119812,-1.3922129869,-1.2164649963,-1.0469499826,-0.8905100226,
-0.7645580173,-0.6454579830,-0.5259280205,-0.4059549868,-0.3029719889,-0.2096900046,-0.1239869967,-0.0479229987,
 0.0257730000, 0.1001340002, 0.1737180054, 0.2585540116, 0.3522900045, 0.4569880068, 0.5767750144, 0.7003160119,
 0.8425520062, 1.0093879700, 1.1821349859, 1.3534560204, 1.5320819616, 1.7332619429, 1.9722349644, 2.3978140354,

-2.5756309032,-2.0573320389,-1.8984919786,-1.7727810144,-1.6662600040,-1.5742180347,-1.4993319511,-1.4316639900,
-1.3652280569,-1.3000990152,-1.2280930281,-1.1588579416,-1.0921250582,-1.0135740042,-0.9202849865,-0.8287050128,
-0.7374889851,-0.6447759867,-0.5590940118,-0.4857139885,-0.4110319912,-0.3459700048,-0.2851159871,-0.2341620028,
-0.1870580018,-0.1442500055,-0.1107169986,-0.0739680007,-0.0365610011,-0.0073290002, 0.0203610007, 0.0479039997,
 0.0751969963, 0.0980999991, 0.1220389977, 0.1458999962, 0.1694349945, 0.1970459968, 0.2252430022, 0.2556869984,
 0.2870100141, 0.3197099864, 0.3525829911, 0.3889069855, 0.4334920049, 0.4769459963, 0.5204820037, 0.5644530058,
 0.6122040153, 0.6685929894, 0.7341650128, 0.8032159805, 0.8784040213, 0.9566209912, 1.0397069454, 1.1293770075,
 1.2211159468, 1.3080279827, 1.4024800062, 1.5056819916, 1.6227730513, 1.7724959850, 1.9430880547, 2.2903931141
};

const uint8_t nelly_band_sizes_table[NELLY_BANDS] = {
2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 8, 9, 10, 12, 14, 15
};

const uint16_t nelly_init_table[64] = {
3134, 5342, 6870, 7792, 8569, 9185, 9744, 10191, 10631, 11061, 11434, 11770,
12116, 12513, 12925, 13300, 13674, 14027, 14352, 14716, 15117, 15477, 15824,
16157, 16513, 16804, 17090, 17401, 17679, 17948, 18238, 18520, 18764, 19078,
19381, 19640, 19921, 20205, 20500, 20813, 21162, 21465, 21794, 22137, 22453,
22756, 23067, 23350, 23636, 23926, 24227, 24521, 24819, 25107, 25414, 25730,
26120, 26497, 26895, 27344, 27877, 28463, 29426, 31355
};

const int16_t nelly_delta_table[32] = {
-11725, -9420, -7910, -6801, -5948, -5233, -4599, -4039, -3507, -3030, -2596,
-2170, -1774, -1383, -1016, -660, -329, -1, 337, 696, 1085, 1512, 1962, 2433,
2968, 3569, 4314, 5279, 6622, 8154, 10076, 12975
};

/**
 * The state av_lfg_init(seed 0) leaves: entries 8 to 63 from chained MD5 sums, entries 0 to 7
 * zero as the codec's zeroed context has them. extract_tables.mjs prints it.
 */
const uint32_t nelly_lfg_seed0_state[64] = {
	0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
	0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
	0x3B376B5Eu, 0xF56BE763u, 0xCBA2A7FCu, 0x9751B2C7u,
	0x5B1FE69Au, 0x860B05AFu, 0x2B2650CAu, 0x92A97FB0u,
	0x7315E8EBu, 0x8B6287A3u, 0x2DDBD8B3u, 0x1D098CA2u,
	0x6A65B478u, 0xC9B22DB4u, 0x9637FBCFu, 0xD4427934u,
	0xB390E2B5u, 0x92A84D32u, 0x2110B086u, 0x25A9182Fu,
	0x239295F1u, 0xC6F846F7u, 0x5C5B3A51u, 0xE6A7BA34u,
	0xD6597325u, 0xA537E3DFu, 0xCB80E534u, 0xEAECF2DCu,
	0x9BBB6BD1u, 0x2EA8BD11u, 0x8C06CE60u, 0x6859AF1Du,
	0xF159F64Eu, 0xC213BD06u, 0x2A5D7785u, 0xE621DC54u,
	0xB8CB9A8Eu, 0xE6A491F8u, 0x85D7DF25u, 0x917D9AEEu,
	0xB156C513u, 0x5BD929DDu, 0xF6A9DAB1u, 0xC3EC5F2Au,
	0x5215230Du, 0xE2B677D7u, 0x701E36E7u, 0x5405E2C7u,
	0xDDCB3AE2u, 0x95B866EAu, 0x1EB13C9Au, 0x346646C2u,
	0x8BA48526u, 0xB325E9BFu, 0x29F07D49u, 0xC986CF38u,
};
