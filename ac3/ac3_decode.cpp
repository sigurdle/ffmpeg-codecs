/*
	AC-3 and E-AC-3 (Dolby Digital and Dolby Digital Plus, ATSC A/52) audio decoder — WASM C++.

	This is a direct port of FFmpeg's AC-3 decoder (libavcodec, release/8.1, LGPL):
	  ac3dec.c / ac3dec_float.c / ac3.c / ac3tab.c / ac3dsp.c / ac3dec_data.c /
	  ac3_parser.c / eac3dec.c / eac3_data.c / kbdwin.c + libavutil/lfg.c + libavutil/float_dsp.c
	The algorithm (header parse, exponent decode, bit allocation, mantissa decode,
	coupling, rematrixing, dither, IMDCT, windowed overlap-add) is lifted from those
	files; the surrounding libavcodec framework (AVCodecContext / AVFrame / AVPacket /
	the DSP function-pointer dispatch / AVTXContext / threading / AVERROR) has been
	replaced by a self-contained handle (AC3Ctx) that owns its own planar float
	output buffer.

	It REPLACES the earlier from-spec JavaScript decoder (helpers/mpeg/ac3decode.js),
	which was AI-written from ATSC A/52 rather than ported, and which evaluated the
	IMDCT as a direct O(N^2) cosine sum. Deleting it follows the VP6 precedent: an
	AI-derived reimplementation is not an independent oracle, so FFmpeg itself is the
	oracle and we port FFmpeg directly.

	Scope, as FFmpeg's:
	  - AC-3 (bsid <= 10, with the low-sample-rate shift of bsid 9 and 10) and E-AC-3 (Annex E, bsid 11 to 16) with spectral
	    extension (SPX), the adaptive hybrid transform (AHT) and frames of 1, 2, 3 or 6 blocks.
	  - A dependent substream adds to or replaces the channels of the frame before it (7.1), an AC-3 one too, as on Blu-ray.
	    Only the first is taken, of program 0. The objects of Dolby Atmos are not read: such a stream plays its channels.
	  - Refused, as FFmpeg refuses them for want of a sample: enhanced coupling and the reduced sample rates (fscod 3).
	    Transient pre-noise processing is read past.
	  - No fixed-point path (USE_FIXED); float only.

	Differences from FFmpeg, all behavior-preserving for that scope but the last two:
	  - Output is always the stream's own channel count. FFmpeg's optional downmix to
	    mono/stereo (set_downmix_coeffs / ac3_upmix_delay / ff_ac3dsp_downmix) is
	    dropped, so out_channels == channels, `downmix_output` is always false and the
	    two arms of the block-switch branch collapse to a single do_imdct() call.
	    Channels are still emitted in FFmpeg's output order via ff_ac3_dec_channel_map
	    (5.1 coded L,C,R,Ls,Rs,LFE -> FL,FR,FC,LFE,SL,SR), so PCM is directly
	    comparable to `ffmpeg -f f32le` reference output.
	  - The IMDCT is computed here as a DCT-IV via a complex FFT (see imdct_core)
	    instead of FFmpeg's generic libavutil/tx codelet framework, which would be far
	    larger than the whole decoder. The transform is the plain A/52 7.9.4
	    definition; ac3_test_imdct() checks it against a direct O(N^2) evaluation of
	    that definition, and the decoder as a whole is checked against FFmpeg's PCM.
	  - av_lfg_init(0) needs MD5, so the dither RNG's seed-0 state is embedded as a
	    constant table (LFG_INIT_STATE) instead of being derived at run time. FFmpeg
	    only ever seeds this generator with 0 here, and it leaves state[0..7] zero —
	    that quirk is reproduced, because dithered bins must match bit-for-bit.
	  - A dependent substream's channels go where its channel map says also when it has an LFE, and the channels it does not
	    replace keep their speakers: FFmpeg looks the first up through the output order of 5.1, which is its own inverse
	    only without an LFE, and leaves the second at their old index, where another speaker stands once it adds one.
	  - A block that does not decode is silent; FFmpeg repeats the last good one.

	Boundary (extern "C", prefixed _ on the JS side; see ac3_decode_core.js):
	  AC3Ctx*  ac3_open(void)
	  void     ac3_close(AC3Ctx*)
	  void     ac3_reset(AC3Ctx*)                    drop overlap-add delay (seek)
	  void     ac3_set_drc_scale(AC3Ctx*, float)     0 = no DRC (ffmpeg -drc_scale)
	  void     ac3_set_dither(AC3Ctx*, int)          0 = zero bap=0 bins instead
	  int      ac3_probe_frame(const uint8_t*, int, int info[7])
	             parse just the syncinfo/bsi; info = {frameSize, sampleRate, channels,
	             bitRate, bsid, acmod, samples}; returns 1/0 without touching decoder state. Where the
	             frame's dependent one follows it in the buffer, channels counts its channels too
	  int      ac3_decode_frame(AC3Ctx*, const uint8_t*, int, int info[5])
	             decode ONE frame, with the dependent one behind it; info = {frameSize, sampleRate, channels, samples,
	             shortBlocks}; returns 1/0
	  float*   ac3_channel_ptr(AC3Ctx*, int ch)      planar output, info's samples
*/

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ─── limits (ac3defs.h) ──────────────────────────────────────────────────────
#define AC3_MAX_CHANNELS   7	// including the coupling channel at index 0
#define CPL_CH             0
#define AC3_MAX_COEFS      256
#define AC3_BLOCK_SIZE     256
#define AC3_MAX_BLOCKS     6
#define AC3_FRAME_SIZE     (AC3_MAX_BLOCKS * AC3_BLOCK_SIZE)	// 1536
#define AC3_CRITICAL_BANDS 50
#define AC3_MAX_CPL_BANDS  18
#define AC3_OUTPUT_LFEON   8
#define EAC3_MAX_CHANNELS  16
#define SPX_MAX_BANDS      17
#define DEPENDENT          AC3_MAX_CHANNELS	// where a dependent frame's channels start in delay and out

#define EAC3_FRAME_TYPE_INDEPENDENT 0
#define EAC3_FRAME_TYPE_DEPENDENT   1
#define EAC3_FRAME_TYPE_AC3_CONVERT 2
#define EAC3_FRAME_TYPE_RESERVED    3

#define EXP_REUSE 0
#define EXP_D15   1
#define EXP_D25   2
#define EXP_D45   3

#define DBA_REUSE    0
#define DBA_NEW      1
#define DBA_NONE     2
#define DBA_RESERVED 3

#define AC3_CHMODE_DUALMONO 0
#define AC3_CHMODE_MONO     1
#define AC3_CHMODE_STEREO   2
#define AC3_CHMODE_3F       3
#define AC3_CHMODE_2F1R     4
#define AC3_CHMODE_3F1R     5
#define AC3_CHMODE_2F2R     6
#define AC3_CHMODE_3F2R     7

static inline int FFMIN(int a, int b) { return a < b ? a : b; }
static inline int FFMAX(int a, int b) { return a > b ? a : b; }

// libavutil av_clip_uintp2(a, 6): clamp to [0, 63].
static inline int clip_uintp2_6(int a) { return a & ~63 ? (~a) >> 31 & 63 : a; }

// ─── bit reader (libavcodec/get_bits.h, MSB-first) ───────────────────────────
// Reads past the end yield zero bits rather than reading out of bounds; FFmpeg
// gets the same effect from AV_INPUT_BUFFER_PADDING_SIZE on the input buffer.
struct GetBits {
	const uint8_t* buf;
	int size_in_bits;
	int index;
};

static void init_get_bits(GetBits* g, const uint8_t* buf, int byte_size)
{
	g->buf = buf;
	g->size_in_bits = byte_size * 8;
	g->index = 0;
}

static inline unsigned get_bits(GetBits* g, int n)
{
	unsigned v = 0;
	for (int i = 0; i < n; i++) {
		int idx = g->index++;
		unsigned bit = 0;
		if (idx < g->size_in_bits)
			bit = (g->buf[idx >> 3] >> (7 - (idx & 7))) & 1;
		v = (v << 1) | bit;
	}
	return v;
}

static inline unsigned get_bits1(GetBits* g) { return get_bits(g, 1); }
static inline void skip_bits(GetBits* g, int n) { g->index += n; }

// Signed n-bit value, MSB-first (get_sbits).
static inline int get_sbits(GetBits* g, int n)
{
	unsigned v = get_bits(g, n);
	unsigned sign = 1u << (n - 1);
	return (int)((v ^ sign) - sign);
}

// show_bits without consuming.
static inline unsigned show_bits(GetBits* g, int n)
{
	int save = g->index;
	unsigned v = get_bits(g, n);
	g->index = save;
	return v;
}

#include "ac3_tables.h"
#include "eac3_tables.h"

///////////////////////////////////////////////////////////////////////////////
// Transform: IMDCT (A/52 7.9.4) as a DCT-IV via a complex FFT.
//
// FFmpeg routes this through libavutil/tx (av_tx_init(AV_TX_FLOAT_MDCT, ...)), a
// generic codelet framework much larger than this whole decoder, whose imdct_half
// output is in a folded order that vector_fmul_window then unfolds. We instead
// compute the transform in its plain spec form
//
//   z[n] = sum_k X[k] * cos((pi/M) * (n + 0.5 + M/2) * (k + 0.5)),  n = 0..2M-1
//
// and do the windowed overlap-add directly on it. Writing the core as a DCT-IV:
// substituting n = M/2 + p and using cos(pi*(k+1/2)) = 0 gives
//
//   z[M/2 + p] = -DCTIV(X)[M-1-p],   DCTIV(X)[q] = sum_k X[k] cos((pi/M)(q+.5)(k+.5))
//
// and the two standard MDCT symmetries recover the rest:
//   z[j]        = -z[M-1-j]      for j < M/2      (antisymmetric about M/2)
//   z[3M/2 + n] =  z[3M/2 -1 -n]                  (symmetric about 3M/2)
//
// ac3_test_imdct() checks this against a direct O(N^2) evaluation of the formula
// above, so the FFT factoring is verified against the definition it optimizes.

struct Cpx { double re, im; };

// Iterative radix-2 complex DFT, out-of-place-safe (operates in place on buf).
// len must be a power of two <= 128. Sign convention: exp(-2*pi*i*j*m/len).
static void fft_dit(Cpx* buf, int len)
{
	// bit-reversal permutation
	for (int i = 1, j = 0; i < len; i++) {
		int bit = len >> 1;
		for (; j & bit; bit >>= 1) j ^= bit;
		j ^= bit;
		if (i < j) { Cpx t = buf[i]; buf[i] = buf[j]; buf[j] = t; }
	}
	for (int size = 2; size <= len; size <<= 1) {
		double ang = -2.0 * M_PI / size;
		double wr = cos(ang), wi = sin(ang);
		for (int i = 0; i < len; i += size) {
			double cr = 1.0, ci = 0.0;
			for (int j = 0; j < size / 2; j++) {
				Cpx u = buf[i + j];
				Cpx v = buf[i + j + size / 2];
				double vr = v.re * cr - v.im * ci;
				double vi = v.re * ci + v.im * cr;
				buf[i + j].re            = u.re + vr;
				buf[i + j].im            = u.im + vi;
				buf[i + j + size / 2].re = u.re - vr;
				buf[i + j + size / 2].im = u.im - vi;
				double ncr = cr * wr - ci * wi;
				ci = cr * wi + ci * wr;
				cr = ncr;
			}
		}
	}
}

// DCT-IV of size N (N = 256 or 128 here) via an N/2-point complex FFT:
//   c[j]        = (x[2j] + i*x[N-1-2j]) * exp(-i*pi*(4j+1)/(4N))
//   C           = DFT_{N/2}(c)
//   y[m]        = C[m] * exp(-i*pi*m/N)
//   out[2m]     =  Re(y[m])
//   out[N-1-2m] = -Im(y[m])
//
// The three phases must sum to exactly pi*(4m+1)(4j+1)/(4N), which is DCT-IV's
// kernel: the DFT contributes 16jm, the pre-twiddle 4j+1 and the post-twiddle 4m.
// Splitting the constant 1 across BOTH twiddles (the tempting symmetric form
// exp(-i*pi*(4m+1)/(4N))) over-rotates by pi/(4N) and is subtly wrong everywhere.
static void dct4(const double* x, double* out, int N)
{
	const int L = N / 2;
	Cpx c[128];

	for (int j = 0; j < L; j++) {
		double a = x[2 * j];
		double b = x[N - 1 - 2 * j];
		double ang = -M_PI * (4.0 * j + 1.0) / (4.0 * N);
		double wr = cos(ang), wi = sin(ang);
		c[j].re = a * wr - b * wi;
		c[j].im = a * wi + b * wr;
	}

	fft_dit(c, L);

	for (int m = 0; m < L; m++) {
		double ang = -M_PI * (double)m / (double)N;
		double wr = cos(ang), wi = sin(ang);
		double yr = c[m].re * wr - c[m].im * wi;
		double yi = c[m].re * wi + c[m].im * wr;
		out[2 * m]         =  yr;
		out[N - 1 - 2 * m] = -yi;
	}
}

/*
	The independent core of the IMDCT: core[p] = z[M/2 + p], p = 0..M-1.

	Of the 2M outputs only these M are independent (the two symmetries above recover
	the rest), and this is also exactly what FFmpeg's av_tx MDCT-inverse of length M
	returns — which is why the short-block path below is written in terms of cores
	rather than full transforms.
*/
static void imdct_core(const double* X, double* core, int M)
{
	double dc[256];
	dct4(X, dc, M);
	for (int p = 0; p < M; p++)
		core[p] = -dc[M - 1 - p];
}

// Full IMDCT: M coefficients in, 2M time samples out (A/52 7.9.4).
static void imdct(const double* X, double* z, int M)
{
	double core[256];
	imdct_core(X, core, M);

	const int half = M / 2;
	for (int j = 0; j < half; j++)      z[j] = -core[half - 1 - j];
	for (int p = 0; p < M; p++)         z[half + p] = core[p];
	for (int n = 0; n < half; n++)      z[half + M + n] = core[M - 1 - n];
}

///////////////////////////////////////////////////////////////////////////////
// Kaiser-Bessel-derived window (libavcodec/kbdwin.c, alpha = 5, n = 256).
// These 256 values are the RISING half of the 512-sample A/52 window; the falling
// half is w[511-n], which is how the overlap-add below indexes it.

static double bessel_i0(double x)
{
	double sum = 1.0, term = 1.0;
	const double x2 = x * x / 4.0;
	for (int k = 1; k < 200; k++) {
		term *= x2 / ((double)k * (double)k);
		sum += term;
		if (term < sum * 1e-20) break;
	}
	return sum;
}

static void kbd_window_init(double* window, double alpha, int n)
{
	double temp[257];
	double sum = 0.0, scale = 0.0;
	const double alpha2 = 4.0 * (alpha * M_PI / n) * (alpha * M_PI / n);

	for (int i = 0; i <= n / 2; i++) {
		double tmp = (double)i * (double)(n - i) * alpha2;
		temp[i] = bessel_i0(sqrt(tmp));
		scale += temp[i] * (1 + (i && i < n / 2));
	}
	scale = 1.0 / (scale + 1);

	int i = 0;
	for (; i <= n / 2; i++) {
		sum += temp[i];
		window[i] = sqrt(sum * scale);
	}
	for (; i < n; i++) {
		sum += temp[n - i];
		window[i] = sqrt(sum * scale);
	}
}

///////////////////////////////////////////////////////////////////////////////
// Dither RNG — libavutil's lagged Fibonacci generator (av_lfg_get):
//   state[i] = state[i-24] + state[i-55]  (mod 2^32)
// The A/52 dither for zero-bit (bap=0) mantissas is decoder-defined, so matching
// FFmpeg's generator exactly is what lets dithered bins compare bit-for-bit.

struct LFG {
	uint32_t state[64];
	unsigned index;
};

static inline void lfg_init(LFG* c)
{
	memcpy(c->state, LFG_INIT_STATE, sizeof(c->state));
	c->index = 0;
}

static inline uint32_t lfg_get(LFG* c)
{
	uint32_t a = c->state[c->index & 63] =
		c->state[(c->index - 24) & 63] + c->state[(c->index - 55) & 63];
	c->index += 1u;
	return a;
}

///////////////////////////////////////////////////////////////////////////////
// Decoder context (FFmpeg's AC3DecodeContext, minus the downmix machinery -- see
// the file header for why that is gone).

struct AC3Ctx {
	GetBits gbc;

	// bit stream information
	int frame_size, bit_rate, sample_rate, num_blocks;
	int bitstream_id, bitstream_mode, channel_mode, lfe_on;
	int dialog_normalization[2], compression_exists[2];
	double heavy_dynamic_range[2];

	// E-AC-3: what a frame's header says of its blocks. An AC-3 frame sets the same, so one block decoder reads both.
	int eac3, frame_type;
	int snr_offset_strategy, block_switch_syntax, dither_flag_syntax, bit_allocation_syntax;
	int fast_gain_syntax, dba_syntax, skip_syntax;
	int cpl_strategy_exists[AC3_MAX_BLOCKS];

	// spectral extension
	int spx_in_use, channel_uses_spx[AC3_MAX_CHANNELS], spx_atten_code[AC3_MAX_CHANNELS];
	int spx_src_start_freq, spx_dst_start_freq, spx_dst_end_freq;
	int num_spx_bands;
	uint8_t spx_band_struct[SPX_MAX_BANDS], spx_band_sizes[SPX_MAX_BANDS];
	int first_spx_coords[AC3_MAX_CHANNELS];
	float spx_noise_blend[AC3_MAX_CHANNELS][SPX_MAX_BANDS], spx_signal_blend[AC3_MAX_CHANNELS][SPX_MAX_BANDS];

	// adaptive hybrid transform
	int channel_uses_aht[AC3_MAX_CHANNELS];
	int pre_mantissa[AC3_MAX_CHANNELS][AC3_MAX_COEFS][AC3_MAX_BLOCKS];

	// bit allocation parameters
	int sr_code, sr_shift;
	int slow_gain, slow_decay, fast_decay, db_per_bit, floor_;
	int cpl_fast_leak, cpl_slow_leak;

	// coupling
	int cpl_in_use[AC3_MAX_BLOCKS];
	int channel_in_cpl[AC3_MAX_CHANNELS];
	int phase_flags_in_use, phase_flags[AC3_MAX_CPL_BANDS];
	int num_cpl_bands;
	uint8_t cpl_band_struct[AC3_MAX_CPL_BANDS];
	uint8_t cpl_band_sizes[AC3_MAX_CPL_BANDS];
	int first_cpl_coords[AC3_MAX_CHANNELS];
	int cpl_coords[AC3_MAX_CHANNELS][AC3_MAX_CPL_BANDS];
	int first_cpl_leak;

	// channels
	int fbw_channels, channels, lfe_ch, out_channels;

	// dynamic range
	double dynamic_range[2];
	float drc_scale;
	int heavy_compression;

	// bandwidth
	int start_freq[AC3_MAX_CHANNELS], end_freq[AC3_MAX_CHANNELS];

	// rematrixing
	int num_rematrixing_bands, rematrixing_flags[4];

	// exponents. dexps is written at [start_freq + 1 .. ] in groups, so it carries a
	// little slack past AC3_MAX_COEFS: decode_exponents fills ngrps*3*group_size
	// entries and the last group can run a few bins past end_freq.
	int num_exp_groups[AC3_MAX_CHANNELS];
	int8_t dexps[AC3_MAX_CHANNELS][AC3_MAX_COEFS + 16];
	int exp_strategy[AC3_MAX_BLOCKS][AC3_MAX_CHANNELS];

	// bit allocation
	int snr_offset[AC3_MAX_CHANNELS], fast_gain[AC3_MAX_CHANNELS];
	uint8_t bap[AC3_MAX_CHANNELS][AC3_MAX_COEFS];
	int16_t psd[AC3_MAX_CHANNELS][AC3_MAX_COEFS];
	int16_t band_psd[AC3_MAX_CHANNELS][AC3_CRITICAL_BANDS];
	int16_t mask[AC3_MAX_CHANNELS][AC3_CRITICAL_BANDS];
	int dba_mode[AC3_MAX_CHANNELS], dba_nsegs[AC3_MAX_CHANNELS];
	uint8_t dba_offsets[AC3_MAX_CHANNELS][8];
	uint8_t dba_lengths[AC3_MAX_CHANNELS][8];
	uint8_t dba_values[AC3_MAX_CHANNELS][8];

	// dither
	int dither_flag[AC3_MAX_CHANNELS];
	int dither_enabled;
	LFG dith_state;

	// See ac3_upmix_delay(). Starts at 1, exactly as FFmpeg's ac3_decode_init does.
	int downmixed;

	// transform
	int block_switch[AC3_MAX_CHANNELS];
	// Count of block-switched (short) channel-blocks in the frame just decoded.
	// Reported through info[4] so a conformance run can prove it actually exercised
	// the short transform rather than only the long one.
	int short_blocks;
	int32_t fixed_coeffs[AC3_MAX_CHANNELS][AC3_MAX_COEFS];
	double transform_coeffs[AC3_MAX_CHANNELS][AC3_MAX_COEFS];
	double delay[2 * AC3_MAX_CHANNELS][AC3_BLOCK_SIZE];	// a dependent frame's from DEPENDENT on
	double window[AC3_BLOCK_SIZE];

	// planar float output, AC3_FRAME_SIZE samples per channel: the frame's own in FFmpeg's channel order, a dependent
	// frame's from DEPENDENT on as coded, the rest silent
	float out[EAC3_MAX_CHANNELS][AC3_FRAME_SIZE];
	int output_map[EAC3_MAX_CHANNELS];	// the channel of `out` each output channel is
};

// Grouped mantissas for 3-, 5- and 11-level quantization (FFmpeg mant_groups).
struct MantGroups {
	int b1_mant[2], b2_mant[2], b4_mant;
	int b1, b2, b4;
};

///////////////////////////////////////////////////////////////////////////////
// Frame header — syncinfo + bsi (libavcodec/ac3_parser.c).

// Mix level code tables (A/52 5.4.2.4 / 5.4.2.6). Parsed for bitstream fidelity;
// we never downmix, so the values themselves go unused.
static const uint8_t center_levels[4]   = { 4, 5, 6, 5 };
static const uint8_t surround_levels[4] = { 4, 6, 7, 6 };

#define AC3_PARSE_OK              0
#define AC3_PARSE_ERROR_SYNC     -1
#define AC3_PARSE_ERROR_BSID     -2
#define AC3_PARSE_ERROR_SR       -3
#define AC3_PARSE_ERROR_FRAMESZ  -4
#define AC3_PARSE_ERROR_FRAME_TYPE -5
#define AC3_PARSE_ERROR_CHANNEL_MAP -6

struct AC3Header {
	int sr_code, sr_shift, sample_rate, bit_rate, frame_size;
	int bitstream_id, bitstream_mode, channel_mode, lfe_on, channels;
	int center_mix_level, surround_mix_level;
	int dialog_normalization[2], compression_exists[2], heavy_dynamic_range[2];
	int num_blocks, frame_type, substreamid;
	int channel_map;	// a dependent frame's: which speakers its channels are, bit 15 first; 0 without one
};

// Find the 0x0B77 syncword, tolerating the byte-swapped 0x770B form's alignment
// (ff_ac3_find_syncword). Returns the offset, or -1.
static int ac3_find_syncword(const uint8_t* buf, int buf_size)
{
	int i;
	for (i = 1; i < buf_size; i += 2) {
		if (buf[i] == 0x77 || buf[i] == 0x0B) {
			if ((buf[i] ^ buf[i - 1]) == (0x77 ^ 0x0B)) { i--; break; }
			else if (i + 1 < buf_size && (buf[i] ^ buf[i + 1]) == (0x77 ^ 0x0B)) break;
		}
	}
	if (i >= buf_size) return -1;
	return i;
}

// Speakers in the order of WAVE's channel mask and FFmpeg's AV_CH_* bits, which is the order of the output.
#define CH_FL  (1ULL << 0)
#define CH_FR  (1ULL << 1)
#define CH_FC  (1ULL << 2)
#define CH_LFE (1ULL << 3)
#define CH_BL  (1ULL << 4)
#define CH_BR  (1ULL << 5)
#define CH_BC  (1ULL << 8)
#define CH_SL  (1ULL << 9)
#define CH_SR  (1ULL << 10)

// ff_ac3_channel_layout_tab, by acmod.
static const uint64_t channel_layout_tab[8] = {
	CH_FL | CH_FR, CH_FC, CH_FL | CH_FR, CH_FL | CH_FR | CH_FC, CH_FL | CH_FR | CH_BC, CH_FL | CH_FR | CH_FC | CH_BC,
	CH_FL | CH_FR | CH_SL | CH_SR, CH_FL | CH_FR | CH_FC | CH_SL | CH_SR,
};

// ff_eac3_custom_channel_map_locations: the one or two speakers of each bit of a channel map, bit 15 first (Table E2.5).
static const uint64_t channel_map_locations[EAC3_MAX_CHANNELS] = {
	CH_FL, CH_FC, CH_FR, CH_SL, CH_SR,
	1ULL << 6 | 1ULL << 7,		// Lc/Rc
	CH_BL | CH_BR,				// Lrs/Rrs
	CH_BC,						// Cs
	1ULL << 11,					// Ts
	1ULL << 33 | 1ULL << 34,	// Lsd/Rsd
	1ULL << 31 | 1ULL << 32,	// Lw/Rw
	1ULL << 12 | 1ULL << 14,	// Lvh/Rvh
	1ULL << 13,					// Cvh
	1ULL << 15 | 1ULL << 17,	// Lts/Rts
	1ULL << 35,					// LFE2
	CH_LFE,
};

static uint64_t channel_map_layout(int channel_map)
{
	uint64_t layout = 0;
	for (int i = 0; i < EAC3_MAX_CHANNELS; i++)
		if (channel_map & (1 << (EAC3_MAX_CHANNELS - i - 1))) layout |= channel_map_locations[i];
	return layout;
}

static uint64_t header_layout(const AC3Header* h)
{
	return channel_layout_tab[h->channel_mode] | (h->lfe_on ? CH_LFE : 0);
}

static const uint8_t eac3_blocks[4] = { 1, 2, 3, 6 };

// The bit stream information of an E-AC-3 frame (E.1.2.2) past its lfeon bit. The mixing levels are read past: no downmix.
static int parse_eac3_bsi(GetBits* gbc, AC3Header* h)
{
	const int programs = h->channel_mode ? 1 : 2;

	if (h->substreamid) return AC3_PARSE_ERROR_FRAME_TYPE;	// another program

	skip_bits(gbc, 5);		// bsid, already read
	for (int i = 0; i < programs; i++) {
		h->dialog_normalization[i] = -(int)get_bits(gbc, 5);
		h->compression_exists[i] = get_bits1(gbc);
		if (h->compression_exists[i])
			h->heavy_dynamic_range[i] = get_bits(gbc, 8);
	}

	if (h->frame_type == EAC3_FRAME_TYPE_DEPENDENT && get_bits1(gbc)) {
		h->channel_map = get_bits(gbc, 16);
		if (__builtin_popcountll(channel_map_layout(h->channel_map)) > EAC3_MAX_CHANNELS)
			return AC3_PARSE_ERROR_CHANNEL_MAP;
	}

	// mixing metadata
	if (get_bits1(gbc)) {
		if (h->channel_mode > AC3_CHMODE_STEREO) {
			skip_bits(gbc, 2);								// dmixmod
			if (h->channel_mode & 1) skip_bits(gbc, 6);		// center mix levels
			if (h->channel_mode & 4) skip_bits(gbc, 6);		// surround mix levels
		}
		if (h->lfe_on && get_bits1(gbc)) skip_bits(gbc, 5);	// LFE mix level
		if (h->frame_type == EAC3_FRAME_TYPE_INDEPENDENT) {
			for (int i = 0; i < programs; i++)
				if (get_bits1(gbc)) skip_bits(gbc, 6);		// program scale factor
			if (get_bits1(gbc)) skip_bits(gbc, 6);			// external program scale factor
			switch (get_bits(gbc, 2)) {						// mixing parameter data
			case 1: skip_bits(gbc, 5);  break;
			case 2: skip_bits(gbc, 12); break;
			case 3: { int bytes = get_bits(gbc, 5) + 2; skip_bits(gbc, 8 * bytes); break; }
			}
			if (h->channel_mode < AC3_CHMODE_STEREO) {
				for (int i = 0; i < programs; i++)
					if (get_bits1(gbc)) skip_bits(gbc, 14);	// pan information, ETSI TS 102 366 E.1.3.1.25
			}
			if (get_bits1(gbc)) {							// mixing configuration
				for (int i = 0; i < h->num_blocks; i++)
					if (h->num_blocks == 1 || get_bits1(gbc)) skip_bits(gbc, 5);
			}
		}
	}

	// informational metadata
	if (get_bits1(gbc)) {
		h->bitstream_mode = get_bits(gbc, 3);
		skip_bits(gbc, 2);			// copyright + original bitstream
		if (h->channel_mode == AC3_CHMODE_STEREO) skip_bits(gbc, 4);	// dsurmod, dheadphonmod
		if (h->channel_mode >= AC3_CHMODE_2F2R)   skip_bits(gbc, 2);	// dsurexmod
		for (int i = 0; i < programs; i++)
			if (get_bits1(gbc)) skip_bits(gbc, 8);	// mix level, room type, A/D converter type
		skip_bits(gbc, 1);			// source sample rate code; a reduced rate, without one, is refused
	}

	if (h->frame_type == EAC3_FRAME_TYPE_INDEPENDENT && h->num_blocks != 6)
		skip_bits(gbc, 1);			// converter synchronization flag
	if (h->frame_type == EAC3_FRAME_TYPE_AC3_CONVERT && (h->num_blocks == 6 || get_bits1(gbc)))
		skip_bits(gbc, 6);			// the frame size code of the AC-3 frame it was

	if (get_bits1(gbc)) {			// additional bitstream info
		int bytes = get_bits(gbc, 6) + 1;
		skip_bits(gbc, 8 * bytes);
	}
	return AC3_PARSE_OK;
}

static int parse_frame_header(GetBits* gbc, AC3Header* h)
{
	memset(h, 0, sizeof(*h));

	if (get_bits(gbc, 16) != 0x0B77)
		return AC3_PARSE_ERROR_SYNC;

	// read ahead to bsid to tell AC-3 from E-AC-3
	h->bitstream_id = show_bits(gbc, 29) & 0x1F;
	if (h->bitstream_id > 16)  return AC3_PARSE_ERROR_BSID;

	if (h->bitstream_id > 10) {
		h->frame_type = get_bits(gbc, 2);
		if (h->frame_type == EAC3_FRAME_TYPE_RESERVED) return AC3_PARSE_ERROR_FRAME_TYPE;
		h->substreamid = get_bits(gbc, 3);
		h->frame_size  = (get_bits(gbc, 11) + 1) << 1;
		if (h->frame_size < 7) return AC3_PARSE_ERROR_FRAMESZ;
		h->sr_code = get_bits(gbc, 2);
		if (h->sr_code == 3) return AC3_PARSE_ERROR_SR;		// a reduced rate: the standard leaves its bit allocation open
		h->num_blocks   = eac3_blocks[get_bits(gbc, 2)];
		h->sample_rate  = ff_ac3_sample_rate_tab[h->sr_code];
		h->channel_mode = get_bits(gbc, 3);
		h->lfe_on       = get_bits1(gbc);
		h->bit_rate     = (int)(8LL * h->frame_size * h->sample_rate / (h->num_blocks * AC3_BLOCK_SIZE));
		h->channels     = ff_ac3_channels_tab[h->channel_mode] + h->lfe_on;
		return parse_eac3_bsi(gbc, h);
	}

	h->num_blocks = AC3_MAX_BLOCKS;
	h->frame_type = EAC3_FRAME_TYPE_AC3_CONVERT;

	// defaults
	h->center_mix_level   = 5;	// -4.5 dB
	h->surround_mix_level = 6;	// -6.0 dB

	skip_bits(gbc, 16);		// crc1
	h->sr_code = get_bits(gbc, 2);
	if (h->sr_code == 3) return AC3_PARSE_ERROR_SR;

	int frame_size_code = get_bits(gbc, 6);
	if (frame_size_code > 37) return AC3_PARSE_ERROR_FRAMESZ;
	int bit_rate_code = frame_size_code >> 1;

	skip_bits(gbc, 5);		// bsid, already read above
	h->bitstream_mode = get_bits(gbc, 3);
	h->channel_mode   = get_bits(gbc, 3);

	if (h->channel_mode == AC3_CHMODE_STEREO) {
		skip_bits(gbc, 2);	// dsurmod
	} else {
		if ((h->channel_mode & 1) && h->channel_mode != AC3_CHMODE_MONO)
			h->center_mix_level = center_levels[get_bits(gbc, 2)];
		if (h->channel_mode & 4)
			h->surround_mix_level = surround_levels[get_bits(gbc, 2)];
	}
	h->lfe_on = get_bits1(gbc);

	h->sr_shift    = FFMAX(h->bitstream_id, 8) - 8;
	h->sample_rate = ff_ac3_sample_rate_tab[h->sr_code] >> h->sr_shift;
	h->bit_rate    = (ff_ac3_bitrate_tab[bit_rate_code] * 1000) >> h->sr_shift;
	h->channels    = ff_ac3_channels_tab[h->channel_mode] + h->lfe_on;
	h->frame_size  = ff_ac3_frame_size_tab[frame_size_code][h->sr_code] * 2;

	// rest of the bsi; read twice in dual-mono
	for (int i = 0; i < (h->channel_mode ? 1 : 2); i++) {
		h->dialog_normalization[i] = -(int)get_bits(gbc, 5);
		h->compression_exists[i] = get_bits1(gbc);
		if (h->compression_exists[i])
			h->heavy_dynamic_range[i] = get_bits(gbc, 8);
		if (get_bits1(gbc)) skip_bits(gbc, 8);	// language code
		if (get_bits1(gbc)) skip_bits(gbc, 7);	// audio production info
	}

	skip_bits(gbc, 2);	// copyright + original bitstream

	if (h->bitstream_id != 6) {
		if (get_bits1(gbc)) skip_bits(gbc, 14);	// timecode1
		if (get_bits1(gbc)) skip_bits(gbc, 14);	// timecode2
	} else {
		// Alternate Bit Stream Syntax (A/52 Annex D)
		if (get_bits1(gbc)) {
			skip_bits(gbc, 2);					// dmixmod
			skip_bits(gbc, 3);					// ltrtcmixlev
			skip_bits(gbc, 3);					// ltrtsurmixlev
			h->center_mix_level   = get_bits(gbc, 3);
			h->surround_mix_level = get_bits(gbc, 3);
		}
		if (get_bits1(gbc)) skip_bits(gbc, 14);	// dsurexmod, dheadphonmod, +10
	}

	// additional bitstream info
	if (get_bits1(gbc)) {
		int i = get_bits(gbc, 6);
		do { skip_bits(gbc, 8); } while (i--);
	}

	return AC3_PARSE_OK;
}

// The dependent frame behind the frame `h` of `buf`: its header in *dep, with gbc at what follows it. False without one that
// fits, as a frame of another rate or length does not.
static bool find_dependent(const uint8_t* buf, int len, const AC3Header* h, GetBits* gbc, AC3Header* dep)
{
	const int left = len - h->frame_size;
	if (h->frame_type == EAC3_FRAME_TYPE_DEPENDENT || left < 8) return false;
	init_get_bits(gbc, buf + h->frame_size, left);
	return parse_frame_header(gbc, dep) == AC3_PARSE_OK && dep->frame_type == EAC3_FRAME_TYPE_DEPENDENT &&
		dep->num_blocks == h->num_blocks && dep->sample_rate == h->sample_rate &&
		__builtin_popcountll(header_layout(h) | channel_map_layout(dep->channel_map)) <= EAC3_MAX_CHANNELS;
}

///////////////////////////////////////////////////////////////////////////////
// Exponents (A/52 7.1.3), bit allocation (A/52 7.2) — ac3dec.c / ac3.c / ac3dsp.c

static int decode_exponents(GetBits* gbc, int exp_strategy, int ngrps,
                            uint8_t absexp, int8_t* dexps)
{
	int dexp[256];
	int group_size = exp_strategy + (exp_strategy == EXP_D45);

	if (ngrps < 0 || ngrps * 3 > 256) return -1;

	for (int grp = 0, i = 0; grp < ngrps; grp++) {
		int expacc = get_bits(gbc, 7);
		if (expacc >= 125) return -1;
		dexp[i++] = ff_ac3_ungroup_3_in_7_bits_tab[expacc][0];
		dexp[i++] = ff_ac3_ungroup_3_in_7_bits_tab[expacc][1];
		dexp[i++] = ff_ac3_ungroup_3_in_7_bits_tab[expacc][2];
	}

	int prevexp = absexp;
	for (int i = 0, j = 0; i < ngrps * 3; i++) {
		prevexp += dexp[i] - 2;
		if ((unsigned)prevexp > 24u) return -1;
		switch (group_size) {
		case 4: dexps[j++] = prevexp;
		        dexps[j++] = prevexp;
		        // fall through
		case 2: dexps[j++] = prevexp;
		        // fall through
		case 1: dexps[j++] = prevexp;
		}
	}
	return 0;
}

static void bit_alloc_calc_psd(int8_t* exp_, int start, int end, int16_t* psd, int16_t* band_psd)
{
	for (int bin = start; bin < end; bin++)
		psd[bin] = (int16_t)(3072 - (exp_[bin] << 7));

	int bin = start;
	int band = ff_ac3_bin_to_band_tab[start];
	do {
		int v = psd[bin++];
		int band_end = FFMIN(ff_ac3_band_start_tab[band + 1], end);
		for (; bin < band_end; bin++) {
			int mx = FFMAX(v, psd[bin]);
			int adr = FFMIN(mx - ((v + psd[bin] + 1) >> 1), 255);
			v = mx + ac3_log_add_tab[adr];
		}
		band_psd[band++] = (int16_t)v;
	} while (end > ff_ac3_band_start_tab[band]);
}

static inline int calc_lowcomp1(int a, int b0, int b1, int c)
{
	if ((b0 + 256) == b1)   a = c;
	else if (b0 > b1)       a = FFMAX(a - 64, 0);
	return a;
}

static inline int calc_lowcomp(int a, int b0, int b1, int bin)
{
	if (bin < 7)       return calc_lowcomp1(a, b0, b1, 384);
	else if (bin < 20) return calc_lowcomp1(a, b0, b1, 320);
	else               return FFMAX(a - 128, 0);
}

static int bit_alloc_calc_mask(AC3Ctx* s, int16_t* band_psd, int start, int end,
                               int fast_gain, int is_lfe, int dba_mode, int dba_nsegs,
                               uint8_t* dba_offsets, uint8_t* dba_lengths,
                               uint8_t* dba_values, int16_t* mask)
{
	int16_t excite[AC3_CRITICAL_BANDS];
	int band, band_start, band_end, begin, end1;
	int lowcomp, fastleak, slowleak;

	if (end <= 0) return -1;

	band_start = ff_ac3_bin_to_band_tab[start];
	band_end   = ff_ac3_bin_to_band_tab[end - 1] + 1;

	if (band_start == 0) {
		lowcomp = 0;
		lowcomp = calc_lowcomp1(lowcomp, band_psd[0], band_psd[1], 384);
		excite[0] = (int16_t)(band_psd[0] - fast_gain - lowcomp);
		lowcomp = calc_lowcomp1(lowcomp, band_psd[1], band_psd[2], 384);
		excite[1] = (int16_t)(band_psd[1] - fast_gain - lowcomp);
		begin = 7;
		fastleak = slowleak = 0;
		for (band = 2; band < 7; band++) {
			if (!(is_lfe && band == 6))
				lowcomp = calc_lowcomp1(lowcomp, band_psd[band], band_psd[band + 1], 384);
			fastleak = band_psd[band] - fast_gain;
			slowleak = band_psd[band] - s->slow_gain;
			excite[band] = (int16_t)(fastleak - lowcomp);
			if (!(is_lfe && band == 6)) {
				if (band_psd[band] <= band_psd[band + 1]) { begin = band + 1; break; }
			}
		}

		end1 = FFMIN(band_end, 22);
		for (band = begin; band < end1; band++) {
			if (!(is_lfe && band == 6))
				lowcomp = calc_lowcomp(lowcomp, band_psd[band], band_psd[band + 1], band);
			fastleak = FFMAX(fastleak - s->fast_decay, band_psd[band] - fast_gain);
			slowleak = FFMAX(slowleak - s->slow_decay, band_psd[band] - s->slow_gain);
			excite[band] = (int16_t)FFMAX(fastleak - lowcomp, slowleak);
		}
		begin = 22;
	} else {
		// coupling channel
		begin = band_start;
		fastleak = (s->cpl_fast_leak << 8) + 768;
		slowleak = (s->cpl_slow_leak << 8) + 768;
	}

	for (band = begin; band < band_end; band++) {
		fastleak = FFMAX(fastleak - s->fast_decay, band_psd[band] - fast_gain);
		slowleak = FFMAX(slowleak - s->slow_decay, band_psd[band] - s->slow_gain);
		excite[band] = (int16_t)FFMAX(fastleak, slowleak);
	}

	for (band = band_start; band < band_end; band++) {
		int tmp = s->db_per_bit - band_psd[band];
		if (tmp > 0) excite[band] += tmp >> 2;
		mask[band] = (int16_t)FFMAX(ac3_hearing_threshold_tab[band >> s->sr_shift][s->sr_code], excite[band]);
	}

	if (dba_mode == DBA_REUSE || dba_mode == DBA_NEW) {
		if (dba_nsegs > 8) return -1;
		band = band_start;
		for (int seg = 0; seg < dba_nsegs; seg++) {
			band += dba_offsets[seg];
			if (band >= AC3_CRITICAL_BANDS || dba_lengths[seg] > AC3_CRITICAL_BANDS - band)
				return -1;
			int delta = (dba_values[seg] >= 4) ? (dba_values[seg] - 3) * 128
			                                   : (dba_values[seg] - 4) * 128;
			for (int i = 0; i < dba_lengths[seg]; i++)
				mask[band++] += delta;
		}
	}
	return 0;
}

static void bit_alloc_calc_bap(int16_t* mask, int16_t* psd, int start, int end,
                               int snr_offset, int floor_, const uint8_t* bap_tab, uint8_t* bap)
{
	// special case: snr offset of -960 means every bap is zero
	if (snr_offset == -960) { memset(bap, 0, AC3_MAX_COEFS); return; }

	int bin = start;
	int band = ff_ac3_bin_to_band_tab[start];
	int band_end;
	do {
		int m = (FFMAX(mask[band] - snr_offset - floor_, 0) & 0x1FE0) + floor_;
		band_end = ff_ac3_band_start_tab[++band];
		band_end = FFMIN(band_end, end);
		for (; bin < band_end; bin++) {
			int address = clip_uintp2_6((psd[bin] - m) >> 5);
			bap[bin] = bap_tab[address];
		}
	} while (end > band_end);
}

///////////////////////////////////////////////////////////////////////////////
// Mantissas (A/52 7.3), coupling (A/52 7.4), rematrixing (A/52 7.5) — ac3dec.c

// libavcodec/mathops.h MULH: high 32 bits of a 32x32 -> 64 signed product.
static inline int MULH(int a, int b) { return (int)(((int64_t)a * (int64_t)b) >> 32); }

// A/52 7.4.3: rebuild coupled channels from the coupling channel and coordinates.
static void calc_transform_coeffs_cpl(AC3Ctx* s)
{
	int bin = s->start_freq[CPL_CH];
	for (int band = 0; band < s->num_cpl_bands; band++) {
		int band_start = bin;
		int band_end = bin + s->cpl_band_sizes[band];
		if (band_end > AC3_MAX_COEFS) band_end = AC3_MAX_COEFS;
		for (int ch = 1; ch <= s->fbw_channels; ch++) {
			if (s->channel_in_cpl[ch]) {
				int cpl_coord = s->cpl_coords[ch][band] << 5;
				for (bin = band_start; bin < band_end; bin++)
					s->fixed_coeffs[ch][bin] = MULH(s->fixed_coeffs[CPL_CH][bin] * (1 << 4), cpl_coord);
				if (ch == 2 && s->phase_flags[band]) {
					for (bin = band_start; bin < band_end; bin++)
						s->fixed_coeffs[2][bin] = -s->fixed_coeffs[2][bin];
				}
			}
		}
		bin = band_end;
	}
}

static void ac3_decode_transform_coeffs_ch(AC3Ctx* s, int ch_index, MantGroups* m)
{
	int start_freq = s->start_freq[ch_index];
	int end_freq   = s->end_freq[ch_index];
	uint8_t* baps   = s->bap[ch_index];
	int8_t*  exps   = s->dexps[ch_index];
	int32_t* coeffs = s->fixed_coeffs[ch_index];
	int dither = (ch_index == CPL_CH) || s->dither_flag[ch_index];
	GetBits* gbc = &s->gbc;

	for (int freq = start_freq; freq < end_freq; freq++) {
		int bap = baps[freq];
		int mantissa;
		switch (bap) {
		case 0:
			// random noise, approximately -0.707 .. 0.707
			if (dither && s->dither_enabled)
				mantissa = (int)((((lfg_get(&s->dith_state) >> 8) * 181) >> 8)) - 5931008;
			else
				mantissa = 0;
			break;
		case 1:
			if (m->b1) { m->b1--; mantissa = m->b1_mant[m->b1]; }
			else {
				int bits = get_bits(gbc, 5);
				mantissa      = ff_ac3_bap1_mantissas[bits][0];
				m->b1_mant[1] = ff_ac3_bap1_mantissas[bits][1];
				m->b1_mant[0] = ff_ac3_bap1_mantissas[bits][2];
				m->b1 = 2;
			}
			break;
		case 2:
			if (m->b2) { m->b2--; mantissa = m->b2_mant[m->b2]; }
			else {
				int bits = get_bits(gbc, 7);
				mantissa      = ff_ac3_bap2_mantissas[bits][0];
				m->b2_mant[1] = ff_ac3_bap2_mantissas[bits][1];
				m->b2_mant[0] = ff_ac3_bap2_mantissas[bits][2];
				m->b2 = 2;
			}
			break;
		case 3:
			mantissa = ff_ac3_bap3_mantissas[get_bits(gbc, 3)];
			break;
		case 4:
			if (m->b4) { m->b4 = 0; mantissa = m->b4_mant; }
			else {
				int bits = get_bits(gbc, 7);
				mantissa   = ff_ac3_bap4_mantissas[bits][0];
				m->b4_mant = ff_ac3_bap4_mantissas[bits][1];
				m->b4 = 1;
			}
			break;
		case 5:
			mantissa = ff_ac3_bap5_mantissas[get_bits(gbc, 4)];
			break;
		default:	// 6..15: plain signed mantissa, left-justified into 24 bits
			if (bap > 15) bap = 15;
			mantissa = (int)((unsigned)get_sbits(gbc, ff_ac3_quantization_tab[bap])
			                 << (24 - ff_ac3_quantization_tab[bap]));
			break;
		}
		coeffs[freq] = mantissa >> exps[freq];
	}
}

// 6-point IDCT of the pre-mantissas, in 24-bit fixed point (E.2.2.4).
static void idct6(int* pre_mant)
{
	const int64_t COEFF_0 = 10273905;	// lrint(M_SQRT2*cos(2*M_PI/12)*(1<<23))
	const int64_t COEFF_1 = 11863283;	// lrint(M_SQRT2*(1<<23))
	const int64_t COEFF_2 = 3070444;	// lrint(M_SQRT2*cos(5*M_PI/12)*(1<<23))

	int odd1  = pre_mant[1] - pre_mant[3] - pre_mant[5];
	int even2 = (int)((pre_mant[2] * COEFF_0) >> 23);
	int tmp   = (int)((pre_mant[4] * COEFF_1) >> 23);
	int odd0  = (int)(((pre_mant[1] + pre_mant[5]) * COEFF_2) >> 23);

	int even0 = pre_mant[0] + (tmp >> 1);
	int even1 = pre_mant[0] - tmp;

	tmp = even0;
	even0 = tmp + even2;
	even2 = tmp - even2;

	tmp = odd0;
	odd0 = tmp + pre_mant[1] + pre_mant[3];
	int odd2 = tmp + pre_mant[5] - pre_mant[3];

	pre_mant[0] = even0 + odd0;
	pre_mant[1] = even1 + odd1;
	pre_mant[2] = even2 + odd2;
	pre_mant[3] = even2 - odd2;
	pre_mant[4] = even1 - odd1;
	pre_mant[5] = even0 - odd0;
}

// The mantissas of all six blocks of a channel that uses the adaptive hybrid transform, which stand in the frame's first
// block (E.2.2.3): vector quantized, or scalar with gain adaptive quantization.
static void decode_transform_coeffs_aht_ch(AC3Ctx* s, int ch)
{
	GetBits* gbc = &s->gbc;
	const uint8_t* bap = s->bap[ch];
	const int start = s->start_freq[ch], end = s->end_freq[ch];
	int gaq_gain[AC3_MAX_COEFS + 2];

	const int gaq_mode = get_bits(gbc, 2);			// none, gains 1 and 2, 1 and 4, or 1, 2 and 4
	const int end_bap = gaq_mode < 2 ? 12 : 17;

	int gs = 0;
	if (gaq_mode == 1 || gaq_mode == 2) {
		for (int bin = start; bin < end; bin++)
			if (bap[bin] > 7 && bap[bin] < end_bap) gaq_gain[gs++] = get_bits1(gbc) << (gaq_mode - 1);
	} else if (gaq_mode == 3) {						// three gains in 5 bits
		int gc = 2;
		for (int bin = start; bin < end; bin++) {
			if (bap[bin] > 7 && bap[bin] < 17 && gc++ == 2) {
				int group_code = FFMIN(get_bits(gbc, 5), 26);
				gaq_gain[gs++] = ff_ac3_ungroup_3_in_5_bits_tab[group_code][0];
				gaq_gain[gs++] = ff_ac3_ungroup_3_in_5_bits_tab[group_code][1];
				gaq_gain[gs++] = ff_ac3_ungroup_3_in_5_bits_tab[group_code][2];
				gc = 0;
			}
		}
	}

	gs = 0;
	for (int bin = start; bin < end; bin++) {
		const int hebap = bap[bin];
		const int bits = ff_eac3_bits_vs_hebap[hebap];
		int* pre = s->pre_mantissa[ch][bin];
		if (!hebap) {
			for (int blk = 0; blk < 6; blk++)
				pre[blk] = s->dither_enabled ? (int)(lfg_get(&s->dith_state) & 0x7FFFFF) - 0x400000 : 0;
		} else if (hebap < 8) {
			const int16_t* vector = ff_eac3_mantissa_vq[hebap][get_bits(gbc, bits)];
			for (int blk = 0; blk < 6; blk++)
				pre[blk] = vector[blk] * (1 << 8);
		} else {
			const int log_gain = gaq_mode != 0 && hebap < end_bap ? gaq_gain[gs++] : 0;
			const int gbits = bits - log_gain;
			for (int blk = 0; blk < 6; blk++) {
				int mant = get_sbits(gbc, gbits);
				if (log_gain && mant == -(1 << (gbits - 1))) {	// the escape before a large mantissa
					const int mbits = bits - (2 - log_gain);
					mant = (int)((unsigned)get_sbits(gbc, mbits) << (23 - (mbits - 1)));
					const int b = mant >= 0 ? 1 << (23 - log_gain) : ff_eac3_gaq_remap_2_4_b[hebap - 8][log_gain - 1] * (1 << 8);
					mant += (int)((ff_eac3_gaq_remap_2_4_a[hebap - 8][log_gain - 1] * (int64_t)mant) >> 15) + b;
				} else {
					mant *= 1 << (24 - bits);
					if (!log_gain) mant += (int)((ff_eac3_gaq_remap_1[hebap - 8] * (int64_t)mant) >> 15);
				}
				pre[blk] = mant;
			}
		}
		idct6(pre);
	}
}

static void decode_transform_coeffs_ch(AC3Ctx* s, int blk, int ch, MantGroups* m)
{
	if (!s->channel_uses_aht[ch]) {
		ac3_decode_transform_coeffs_ch(s, ch, m);
		return;
	}
	if (!blk) decode_transform_coeffs_aht_ch(s, ch);
	for (int bin = s->start_freq[ch]; bin < s->end_freq[ch]; bin++)
		s->fixed_coeffs[ch][bin] = s->pre_mantissa[ch][bin][blk] >> s->dexps[ch][bin];
}

// A/52 7.3.4: coupled channels that do not dither must not inherit the coupling
// channel's dithered zero-bit bins.
static void remove_dithering(AC3Ctx* s)
{
	for (int ch = 1; ch <= s->fbw_channels; ch++) {
		if (!s->dither_flag[ch] && s->channel_in_cpl[ch]) {
			for (int i = s->start_freq[CPL_CH]; i < s->end_freq[CPL_CH]; i++)
				if (!s->bap[CPL_CH][i]) s->fixed_coeffs[ch][i] = 0;
		}
	}
}

static void decode_transform_coeffs(AC3Ctx* s, int blk)
{
	MantGroups m;
	int got_cplchan = 0;
	m.b1 = m.b2 = m.b4 = 0;

	for (int ch = 1; ch <= s->channels; ch++) {
		int end;
		decode_transform_coeffs_ch(s, blk, ch, &m);
		// the coupling channel's coefficients follow the first coupled channel's
		if (s->channel_in_cpl[ch]) {
			if (!got_cplchan) {
				decode_transform_coeffs_ch(s, blk, CPL_CH, &m);
				calc_transform_coeffs_cpl(s);
				got_cplchan = 1;
			}
			end = s->end_freq[CPL_CH];
		} else {
			end = s->end_freq[ch];
		}
		do { s->fixed_coeffs[ch][end] = 0; } while (++end < 256);
	}

	remove_dithering(s);
}

// A/52 7.5.4 stereo rematrixing.
static void do_rematrixing(AC3Ctx* s)
{
	int end = FFMIN(s->end_freq[1], s->end_freq[2]);

	for (int bnd = 0; bnd < s->num_rematrixing_bands; bnd++) {
		if (s->rematrixing_flags[bnd]) {
			int bndend = FFMIN(end, ff_ac3_rematrix_band_tab[bnd + 1]);
			for (int i = ff_ac3_rematrix_band_tab[bnd]; i < bndend; i++) {
				int tmp0 = s->fixed_coeffs[1][i];
				s->fixed_coeffs[1][i] += s->fixed_coeffs[2][i];
				s->fixed_coeffs[2][i]  = tmp0 - s->fixed_coeffs[2][i];
			}
		}
	}
}

///////////////////////////////////////////////////////////////////////////////
// Coupling strategy / coordinates and band structure (A/52 7.4) — ac3dec.c.
// Only enhanced coupling's arm is gone, which FFmpeg refuses too.

// Table E2.16 Default Coupling Banding Structure.
static const uint8_t ff_ac3_default_cpl_band_struct[18] = {
	0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1
};

static void decode_band_structure(GetBits* gbc, int blk, int eac3, int start_subband, int end_subband,
                                  const uint8_t* default_band_struct, int* num_bands,
                                  uint8_t* band_sizes, uint8_t* band_struct, int band_struct_size)
{
	uint8_t bnd_sz[22];
	int n_subbands = end_subband - start_subband;
	int n_bands = 0;

	if (!blk) memcpy(band_struct, default_band_struct, band_struct_size);
	band_struct += start_subband + 1;

	// E-AC-3 may leave it at the default
	if (!eac3 || get_bits1(gbc)) {
		for (int subbnd = 0; subbnd < n_subbands - 1; subbnd++)
			band_struct[subbnd] = get_bits1(gbc);
	}

	if (num_bands || band_sizes) {
		n_bands = n_subbands;
		bnd_sz[0] = 12;
		for (int bnd = 0, subbnd = 1; subbnd < n_subbands; subbnd++) {
			if (band_struct[subbnd - 1]) { n_bands--; bnd_sz[bnd] += 12; }
			else                         { bnd_sz[++bnd] = 12; }
		}
	}
	if (num_bands)  *num_bands = n_bands;
	if (band_sizes) memcpy(band_sizes, bnd_sz, n_bands);
}

// Spectral extension (E.2.2.2): which channels, and the bins above their coded ones they fill with copies of those.
static int spx_strategy(AC3Ctx* s, int blk)
{
	GetBits* bc = &s->gbc;

	if (s->channel_mode == AC3_CHMODE_MONO) {
		s->channel_uses_spx[1] = 1;
	} else {
		for (int ch = 1; ch <= s->fbw_channels; ch++) s->channel_uses_spx[ch] = get_bits1(bc);
	}

	int dst_start_freq = get_bits(bc, 2) * 12 + 25;
	int start_subband  = get_bits(bc, 3) + 2;
	if (start_subband > 7) start_subband += start_subband - 7;
	int end_subband    = get_bits(bc, 3) + 5;
	if (end_subband > 7)   end_subband += end_subband - 7;
	int src_start_freq = start_subband * 12 + 25;

	if (start_subband >= end_subband || dst_start_freq >= src_start_freq) return -1;

	s->spx_dst_start_freq = dst_start_freq;
	s->spx_src_start_freq = src_start_freq;
	s->spx_dst_end_freq   = end_subband * 12 + 25;

	decode_band_structure(bc, blk, s->eac3, start_subband, end_subband, ff_eac3_default_spx_band_struct,
	                      &s->num_spx_bands, s->spx_band_sizes, s->spx_band_struct, sizeof(s->spx_band_struct));
	return 0;
}

// Per band, how much of the copy and how much noise.
static void spx_coordinates(AC3Ctx* s)
{
	GetBits* bc = &s->gbc;

	for (int ch = 1; ch <= s->fbw_channels; ch++) {
		if (!s->channel_uses_spx[ch]) {
			s->first_spx_coords[ch] = 1;
			continue;
		}
		if (!s->first_spx_coords[ch] && !get_bits1(bc)) continue;

		s->first_spx_coords[ch] = 0;
		float spx_blend = get_bits(bc, 5) * (1.0f / 32);
		int master_spx_coord = get_bits(bc, 2) * 3;
		int bin = s->spx_src_start_freq;
		for (int bnd = 0; bnd < s->num_spx_bands; bnd++) {
			int bandsize = s->spx_band_sizes[bnd];
			float nratio = (float)(bin + (bandsize >> 1)) / s->spx_dst_end_freq - spx_blend;
			nratio = nratio < 0.0f ? 0.0f : nratio > 1.0f ? 1.0f : nratio;
			float nblend = sqrtf(3.0f * nratio);	// noise is scaled by sqrt(3) to give unity variance
			float sblend = sqrtf(1.0f - nratio);
			bin += bandsize;

			int spx_coord_exp  = get_bits(bc, 4);
			int spx_coord_mant = get_bits(bc, 2);
			if (spx_coord_exp == 15) spx_coord_mant <<= 1;
			else                     spx_coord_mant += 4;
			spx_coord_mant <<= 25 - spx_coord_exp - master_spx_coord;

			float spx_coord = spx_coord_mant * (1.0f / (1 << 23));
			s->spx_noise_blend[ch][bnd]  = nblend * spx_coord;
			s->spx_signal_blend[ch][bnd] = sblend * spx_coord;
		}
	}
}

// Fills the extension bands from the transform coefficients below them (ff_eac3_apply_spectral_extension).
static void apply_spectral_extension(AC3Ctx* s)
{
	uint8_t wrapflag[SPX_MAX_BANDS] = { 1 };
	int copy_sizes[2 * SPX_MAX_BANDS], num_copy_sections = 0;
	const int dst_start = s->spx_dst_start_freq, src_start = s->spx_src_start_freq;

	// The copy starts over where the coded bins end; a band where it does gets the notch filter below.
	int bin = dst_start;
	for (int bnd = 0; bnd < s->num_spx_bands; bnd++) {
		int copysize, bandsize = s->spx_band_sizes[bnd];
		if (bin + bandsize > src_start) {
			copy_sizes[num_copy_sections++] = bin - dst_start;
			bin = dst_start;
			wrapflag[bnd] = 1;
		}
		for (int i = 0; i < bandsize; i += copysize) {
			if (bin == src_start) {
				copy_sizes[num_copy_sections++] = bin - dst_start;
				bin = dst_start;
			}
			copysize = FFMIN(bandsize - i, src_start - bin);
			bin += copysize;
		}
	}
	copy_sizes[num_copy_sections++] = bin - dst_start;

	for (int ch = 1; ch <= s->fbw_channels; ch++) {
		if (!s->channel_uses_spx[ch]) continue;
		double* coeffs = s->transform_coeffs[ch];

		bin = src_start;
		for (int i = 0; i < num_copy_sections; i++) {
			memcpy(coeffs + bin, coeffs + dst_start, copy_sizes[i] * sizeof(double));
			bin += copy_sizes[i];
		}

		double rms_energy[SPX_MAX_BANDS];
		bin = src_start;
		for (int bnd = 0; bnd < s->num_spx_bands; bnd++) {
			double accum = 0.0;
			for (int i = 0; i < s->spx_band_sizes[bnd]; i++, bin++) accum += coeffs[bin] * coeffs[bin];
			rms_energy[bnd] = sqrt(accum / s->spx_band_sizes[bnd]);
		}

		// a notch at the start of the extension and at every wrap
		if (s->spx_atten_code[ch] >= 0) {
			const float* atten = ff_eac3_spx_atten_tab[s->spx_atten_code[ch]];
			bin = src_start - 2;
			for (int bnd = 0; bnd < s->num_spx_bands; bnd++) {
				if (wrapflag[bnd]) {
					coeffs[bin]     *= atten[0];
					coeffs[bin + 1] *= atten[1];
					coeffs[bin + 2] *= atten[2];
					coeffs[bin + 3] *= atten[1];
					coeffs[bin + 4] *= atten[0];
				}
				bin += s->spx_band_sizes[bnd];
			}
		}

		bin = src_start;
		for (int bnd = 0; bnd < s->num_spx_bands; bnd++) {
			const double nscale = s->dither_enabled ? s->spx_noise_blend[ch][bnd] * rms_energy[bnd] * (-1.0 / 2147483648.0) : 0.0;
			const double sscale = s->spx_signal_blend[ch][bnd];
			for (int i = 0; i < s->spx_band_sizes[bnd]; i++, bin++)
				coeffs[bin] = coeffs[bin] * sscale + nscale * (int32_t)lfg_get(&s->dith_state);
		}
	}
}

static int coupling_strategy(AC3Ctx* s, int blk, uint8_t* bit_alloc_stages)
{
	GetBits* bc = &s->gbc;

	memset(bit_alloc_stages, 3, AC3_MAX_CHANNELS);
	if (!s->eac3) s->cpl_in_use[blk] = get_bits1(bc);	// an E-AC-3 frame's header has it

	if (s->cpl_in_use[blk]) {
		if (s->channel_mode < AC3_CHMODE_STEREO)
			return -1;	// coupling is not allowed in mono or dual-mono

		if (s->eac3 && get_bits1(bc)) return -1;	// enhanced coupling, of which no stream is known

		for (int ch = 1; ch <= s->fbw_channels; ch++)
			s->channel_in_cpl[ch] = s->eac3 && s->channel_mode == AC3_CHMODE_STEREO ? 1 : get_bits1(bc);

		if (s->channel_mode == AC3_CHMODE_STEREO)
			s->phase_flags_in_use = get_bits1(bc);

		int cpl_start_subband = get_bits(bc, 4);
		int cpl_end_subband   = s->spx_in_use ? (s->spx_src_start_freq - 37) / 12 : (int)get_bits(bc, 4) + 3;
		if (cpl_start_subband >= cpl_end_subband) return -1;

		s->start_freq[CPL_CH] = cpl_start_subband * 12 + 37;
		s->end_freq[CPL_CH]   = cpl_end_subband   * 12 + 37;

		decode_band_structure(bc, blk, s->eac3, cpl_start_subband, cpl_end_subband,
		                      ff_ac3_default_cpl_band_struct,
		                      &s->num_cpl_bands, s->cpl_band_sizes,
		                      s->cpl_band_struct, sizeof(s->cpl_band_struct));
	} else {
		for (int ch = 1; ch <= s->fbw_channels; ch++) {
			s->channel_in_cpl[ch] = 0;
			s->first_cpl_coords[ch] = 1;
		}
		s->first_cpl_leak = s->eac3;
		s->phase_flags_in_use = 0;
	}
	return 0;
}

static int coupling_coordinates(AC3Ctx* s, int blk)
{
	GetBits* bc = &s->gbc;
	int cpl_coords_exist = 0;

	for (int ch = 1; ch <= s->fbw_channels; ch++) {
		if (s->channel_in_cpl[ch]) {
			if ((s->eac3 && s->first_cpl_coords[ch]) || get_bits1(bc)) {
				s->first_cpl_coords[ch] = 0;
				cpl_coords_exist = 1;
				int master_cpl_coord = 3 * get_bits(bc, 2);
				for (int bnd = 0; bnd < s->num_cpl_bands; bnd++) {
					int cpl_coord_exp  = get_bits(bc, 4);
					int cpl_coord_mant = get_bits(bc, 4);
					if (cpl_coord_exp == 15) s->cpl_coords[ch][bnd] = cpl_coord_mant << 22;
					else                     s->cpl_coords[ch][bnd] = (cpl_coord_mant + 16) << 21;
					s->cpl_coords[ch][bnd] >>= (cpl_coord_exp + master_cpl_coord);
				}
			} else if (!blk) {
				return -1;	// new coupling coordinates must be present in block 0
			}
		} else {
			s->first_cpl_coords[ch] = 1;
		}
	}

	if (s->channel_mode == AC3_CHMODE_STEREO && cpl_coords_exist) {
		for (int bnd = 0; bnd < s->num_cpl_bands; bnd++)
			s->phase_flags[bnd] = s->phase_flags_in_use ? get_bits1(bc) : 0;
	}
	return 0;
}

///////////////////////////////////////////////////////////////////////////////
// Transform + windowed overlap-add (A/52 7.9.4)

/*
	Coefficient headroom scale (A/52 7.3.3 mantissas are 24-bit fixed point).

	FFmpeg multiplies the integer mantissas by `dynrng * 1/4194304` (2^-22) and feeds
	them to av_tx. Our transform is instead the plain A/52 7.9.4 form, whose leading
	-(2/N) factor imdct_channel() applies as -(1/M). Composing the two, a long block
	(M=256) ends up scaling the integer mantissas by

	    2^-14 * (1/256) = 2^-22

	which is exactly FFmpeg's headroom factor — i.e. av_tx's IMDCT already carries the
	spec's -(1/M), and this constant is not a fudge factor but the 2^-22 written as
	the part that does NOT depend on the transform length. Measured against FFmpeg's
	reference PCM the least-squares scale is 1.0 (tests/AC3.test.js asserts it to
	within 5%, so a drift here fails loudly rather than quietly changing loudness).

	Because the length-dependent half lives in imdct_channel(), long (M=256) and short
	(M=128) blocks automatically get the 2:1 relative level A/52 7.9.4 gives them. The
	superseded JS decoder folded everything into one constant used for both, which was
	only ever exercised on long blocks.
*/
static const double AC3_COEFF_SCALE = 1.0 / 16384.0;	// 2^-14

// One channel's IMDCT + KBD window + overlap-add into `pcm` (256 samples).
static void imdct_channel(AC3Ctx* s, int ch, double* delay, float* pcm)
{
	double z[512];
	const double* w = s->window;

	/*
		A/52 7.9.4's leading -(2/N) factor. N is the WINDOW length, 512, for both
		block types — not the transform's coefficient count — so short blocks use the
		same -1/256 as long ones. (Cross-check: FFmpeg passes scale=1.0 to both
		av_tx_init(len=128) and av_tx_init(len=256) and applies the same 2^-22
		coefficient gain either way, so its IMDCT gain is length-independent too.)

		Getting this wrong is nearly invisible: a per-length -(1/M) still gives
		bit-exact output on any stream without block switching, and FFmpeg's AC-3
		ENCODER never emits short blocks, so no stream it produces can catch it. It
		took real Dolby-encoded DVD audio to expose — hence the short-block coverage
		assertion in tests/AC3.test.js.
	*/
	const double norm = -1.0 / 256.0;

	if (s->block_switch[ch]) {
		/*
			Two interleaved 128-coefficient transforms tile the 512-sample window: the
			EVEN coefficients supply the half that is windowed against the previous
			block's tail, the ODD ones the half carried into the next block (A/52
			7.9.4.2 — and exactly FFmpeg's two tx_128 calls, one into tmp_output and
			one straight into delay[]).

			These must be spliced as CORES, not as two full 256-sample transforms
			concatenated. A 128-coefficient transform's 256 outputs are antisymmetric
			about 63.5 and symmetric about 191.5, whereas z[0..255] here has to be
			antisymmetric about 127.5 — a different structure, so concatenating the
			full transforms silently produces the wrong signal in exactly the frames
			that use block switching.
		*/
		double even[128], odd[128], ce[128], co[128];
		for (int k = 0; k < 128; k++) {
			even[k] = s->transform_coeffs[ch][2 * k];
			odd[k]  = s->transform_coeffs[ch][2 * k + 1];
		}
		imdct_core(even, ce, 128);
		imdct_core(odd,  co, 128);
		for (int n = 0; n < 128; n++) {
			z[n]       = -ce[127 - n];
			z[128 + n] =  ce[n];
			z[256 + n] =  co[n];
			z[384 + n] =  co[127 - n];
		}
	} else {
		imdct(s->transform_coeffs[ch], z, 256);
	}
	for (int n = 0; n < 512; n++) z[n] *= norm;

	for (int n = 0; n < 256; n++)
		pcm[n] = (float)(w[n] * z[n] + delay[n]);
	for (int n = 0; n < 256; n++)
		delay[n] = w[255 - n] * z[256 + n];
}

/*
	FFmpeg's ac3_upmix_delay() — reproduced deliberately, quirk and all.

	FFmpeg sets `downmixed = 1` in ac3_decode_init() unconditionally, meaning "the
	overlap-add delay currently holds downmixed channels". The first block that mixes
	long and short transforms then "upmixes" the delay back before transforming:

	    if (different_transforms) {
	        if (s->downmixed) { s->downmixed = 0; ac3_upmix_delay(s); }

	When no downmix is configured — our case, and FFmpeg's own default for 5.1 out —
	the delay was never downmixed, so this zeroes and shuffles a block of real audio
	history exactly once per stream, at the first block-switching block. It is an
	upstream bug, but it is audible in the reference decoder's output, so matching it
	is what makes bit-exactness a meaningful claim: without it one frame per stream
	sits ~45 dB below the reference while every other frame is exact.

	To prefer clean audio over reference fidelity, drop the call — nothing else
	depends on `downmixed`. FFmpeg indexes delay[ch-1]; ours is 1-based, hence the
	shifted indices.
*/
static void ac3_upmix_delay(AC3Ctx* s)
{
	const size_t n = sizeof(s->delay[0]);
	switch (s->channel_mode) {
	case AC3_CHMODE_DUALMONO:
	case AC3_CHMODE_STEREO:
		memcpy(s->delay[2], s->delay[1], n);	// upmix mono to stereo
		break;
	case AC3_CHMODE_2F2R:
		memset(s->delay[4], 0, n);
		// fall through
	case AC3_CHMODE_2F1R:
		memset(s->delay[3], 0, n);
		break;
	case AC3_CHMODE_3F2R:
		memset(s->delay[5], 0, n);
		// fall through
	case AC3_CHMODE_3F1R:
		memset(s->delay[4], 0, n);
		// fall through
	case AC3_CHMODE_3F:
		memcpy(s->delay[3], s->delay[2], n);
		memset(s->delay[2], 0, n);
		break;
	}
}

///////////////////////////////////////////////////////////////////////////////
// One audio block (A/52 5.4.2 audblk) — ac3dec.c decode_audio_block(). `offset`
// is where the frame's channels start in delay: 0, or DEPENDENT.

static int decode_audio_block(AC3Ctx* s, int blk, int offset, float* const* outch)
{
	GetBits* gbc = &s->gbc;
	int fbw_channels = s->fbw_channels;
	int channel_mode = s->channel_mode;
	uint8_t bit_alloc_stages[AC3_MAX_CHANNELS] = { 0 };
	int i, bnd, seg, ch;

	// block switch flags
	int different_transforms = 0;
	if (s->block_switch_syntax) {
		for (ch = 1; ch <= fbw_channels; ch++) {
			s->block_switch[ch] = get_bits1(gbc);
			if (ch > 1 && s->block_switch[ch] != s->block_switch[1])
				different_transforms = 1;
		}
	}

	// dither flags
	if (s->dither_flag_syntax) {
		for (ch = 1; ch <= fbw_channels; ch++)
			s->dither_flag[ch] = get_bits1(gbc);
	}

	// dynamic range (A/52 7.7.1); read twice in dual-mono
	i = !s->channel_mode;
	do {
		if (get_bits1(gbc)) {
			int range_bits = get_bits(gbc, 8);
			double range = dynamic_range_tab[range_bits];
			// asymmetric DRC is allowed when drc_scale > 1 (quiet sounds boosted)
			if (range_bits <= 127 || s->drc_scale <= 1.0f)
				s->dynamic_range[i] = pow(range, (double)s->drc_scale);
			else
				s->dynamic_range[i] = range;
		} else if (blk == 0) {
			s->dynamic_range[i] = 1.0;
		}
	} while (i--);

	// spectral extension
	if (s->eac3 && (!blk || get_bits1(gbc))) {
		s->spx_in_use = get_bits1(gbc);
		if (s->spx_in_use && spx_strategy(s, blk) < 0) return -1;
	}
	if (!s->eac3 || !s->spx_in_use) {
		s->spx_in_use = 0;
		for (ch = 1; ch <= fbw_channels; ch++) {
			s->channel_uses_spx[ch] = 0;
			s->first_spx_coords[ch] = 1;
		}
	}
	if (s->spx_in_use) spx_coordinates(s);

	// coupling strategy
	if (s->eac3 ? s->cpl_strategy_exists[blk] : (int)get_bits1(gbc)) {
		if (coupling_strategy(s, blk, bit_alloc_stages) < 0) return -1;
	} else if (!s->eac3) {
		if (!blk) return -1;	// new coupling strategy must be present in block 0
		s->cpl_in_use[blk] = s->cpl_in_use[blk - 1];
	}
	int cpl_in_use = s->cpl_in_use[blk];

	// coupling coordinates
	if (cpl_in_use) {
		if (coupling_coordinates(s, blk) < 0) return -1;
	}

	// stereo rematrixing strategy
	if (channel_mode == AC3_CHMODE_STEREO) {
		if ((s->eac3 && !blk) || get_bits1(gbc)) {
			s->num_rematrixing_bands = 4;
			if (cpl_in_use && s->start_freq[CPL_CH] <= 61)
				s->num_rematrixing_bands -= 1 + (s->start_freq[CPL_CH] == 37);
			else if (s->spx_in_use && s->spx_src_start_freq <= 61)
				s->num_rematrixing_bands--;
			for (bnd = 0; bnd < s->num_rematrixing_bands; bnd++)
				s->rematrixing_flags[bnd] = get_bits1(gbc);
		} else if (!blk) {
			s->num_rematrixing_bands = 0;
		}
	}

	// exponent strategies
	for (ch = !cpl_in_use; ch <= s->channels; ch++) {
		if (!s->eac3) s->exp_strategy[blk][ch] = get_bits(gbc, 2 - (ch == s->lfe_ch));
		if (s->exp_strategy[blk][ch] != EXP_REUSE) bit_alloc_stages[ch] = 3;
	}

	// channel bandwidth
	for (ch = 1; ch <= fbw_channels; ch++) {
		s->start_freq[ch] = 0;
		if (s->exp_strategy[blk][ch] != EXP_REUSE) {
			int prev = s->end_freq[ch];
			if (s->channel_in_cpl[ch]) {
				s->end_freq[ch] = s->start_freq[CPL_CH];
			} else if (s->channel_uses_spx[ch]) {
				s->end_freq[ch] = s->spx_src_start_freq;
			} else {
				int bandwidth_code = get_bits(gbc, 6);
				if (bandwidth_code > 60) return -1;
				s->end_freq[ch] = bandwidth_code * 3 + 73;
			}
			int group_size = 3 << (s->exp_strategy[blk][ch] - 1);
			s->num_exp_groups[ch] = (s->end_freq[ch] + group_size - 4) / group_size;
			if (blk > 0 && s->end_freq[ch] != prev)
				memset(bit_alloc_stages, 3, AC3_MAX_CHANNELS);
		}
	}
	if (cpl_in_use && s->exp_strategy[blk][CPL_CH] != EXP_REUSE) {
		s->num_exp_groups[CPL_CH] = (s->end_freq[CPL_CH] - s->start_freq[CPL_CH]) /
		                            (3 << (s->exp_strategy[blk][CPL_CH] - 1));
	}

	// exponents
	for (ch = !cpl_in_use; ch <= s->channels; ch++) {
		if (s->exp_strategy[blk][ch] != EXP_REUSE) {
			s->dexps[ch][0] = (int8_t)(get_bits(gbc, 4) << !ch);
			if (decode_exponents(gbc, s->exp_strategy[blk][ch], s->num_exp_groups[ch],
			                     s->dexps[ch][0], &s->dexps[ch][s->start_freq[ch] + !!ch]))
				return -1;
			if (ch != CPL_CH && ch != s->lfe_ch)
				skip_bits(gbc, 2);	// gainrng
		}
	}

	// bit allocation parameters
	if (!s->bit_allocation_syntax) {
		// the frame's header set the defaults
	} else if (get_bits1(gbc)) {
		s->slow_decay = ff_ac3_slow_decay_tab[get_bits(gbc, 2)] >> s->sr_shift;
		s->fast_decay = ff_ac3_fast_decay_tab[get_bits(gbc, 2)] >> s->sr_shift;
		s->slow_gain  = ff_ac3_slow_gain_tab[get_bits(gbc, 2)];
		s->db_per_bit = ff_ac3_db_per_bit_tab[get_bits(gbc, 2)];
		s->floor_     = ff_ac3_floor_tab[get_bits(gbc, 3)];
		for (ch = !cpl_in_use; ch <= s->channels; ch++)
			bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 2);
	} else if (!blk) {
		return -1;	// new bit allocation info must be present in block 0
	}

	// SNR offsets; in AC-3 each with its channel's fast gain
	if (!s->eac3 || !blk) {
		if (s->snr_offset_strategy && get_bits1(gbc)) {
			int snr = 0;
			int csnr = ((int)get_bits(gbc, 6) - 15) << 4;
			for (i = ch = !cpl_in_use; ch <= s->channels; ch++) {
				if (ch == i || s->snr_offset_strategy == 2)
					snr = (csnr + (int)get_bits(gbc, 4)) << 2;
				if (blk && s->snr_offset[ch] != snr)
					bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 1);
				s->snr_offset[ch] = snr;

				if (!s->eac3) {
					int prev = s->fast_gain[ch];
					s->fast_gain[ch] = ff_ac3_fast_gain_tab[get_bits(gbc, 3)];
					if (blk && prev != s->fast_gain[ch])
						bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 2);
				}
			}
		} else if (!s->eac3 && !blk) {
			return -1;	// new snr offsets must be present in block 0
		}
	}

	// fast gains of E-AC-3
	if (s->fast_gain_syntax && get_bits1(gbc)) {
		for (ch = !cpl_in_use; ch <= s->channels; ch++) {
			int prev = s->fast_gain[ch];
			s->fast_gain[ch] = ff_ac3_fast_gain_tab[get_bits(gbc, 3)];
			if (blk && prev != s->fast_gain[ch])
				bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 2);
		}
	} else if (s->eac3 && !blk) {
		for (ch = !cpl_in_use; ch <= s->channels; ch++)
			s->fast_gain[ch] = ff_ac3_fast_gain_tab[4];
	}

	// SNR offset for a converter to AC-3
	if (s->frame_type == EAC3_FRAME_TYPE_INDEPENDENT && get_bits1(gbc))
		skip_bits(gbc, 10);

	// coupling leak information
	if (cpl_in_use) {
		if (s->first_cpl_leak || get_bits1(gbc)) {
			int fl = get_bits(gbc, 3);
			int sl = get_bits(gbc, 3);
			if (blk && (fl != s->cpl_fast_leak || sl != s->cpl_slow_leak))
				bit_alloc_stages[CPL_CH] = (uint8_t)FFMAX(bit_alloc_stages[CPL_CH], 2);
			s->cpl_fast_leak = fl;
			s->cpl_slow_leak = sl;
		} else if (!s->eac3 && !blk) {
			return -1;	// new coupling leak info must be present in block 0
		}
		s->first_cpl_leak = 0;
	}

	// delta bit allocation
	if (s->dba_syntax && get_bits1(gbc)) {
		for (ch = !cpl_in_use; ch <= fbw_channels; ch++) {
			s->dba_mode[ch] = get_bits(gbc, 2);
			if (s->dba_mode[ch] == DBA_RESERVED) return -1;
			bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 2);
		}
		for (ch = !cpl_in_use; ch <= fbw_channels; ch++) {
			if (s->dba_mode[ch] == DBA_NEW) {
				s->dba_nsegs[ch] = get_bits(gbc, 3) + 1;
				for (seg = 0; seg < s->dba_nsegs[ch]; seg++) {
					s->dba_offsets[ch][seg] = get_bits(gbc, 5);
					s->dba_lengths[ch][seg] = get_bits(gbc, 4);
					s->dba_values[ch][seg]  = get_bits(gbc, 3);
				}
				bit_alloc_stages[ch] = (uint8_t)FFMAX(bit_alloc_stages[ch], 2);
			}
		}
	} else if (blk == 0) {
		for (ch = 0; ch <= s->channels; ch++) s->dba_mode[ch] = DBA_NONE;
	}

	// bit allocation
	for (ch = !cpl_in_use; ch <= s->channels; ch++) {
		if (bit_alloc_stages[ch] > 2)
			bit_alloc_calc_psd(s->dexps[ch], s->start_freq[ch], s->end_freq[ch],
			                   s->psd[ch], s->band_psd[ch]);
		if (bit_alloc_stages[ch] > 1) {
			if (bit_alloc_calc_mask(s, s->band_psd[ch], s->start_freq[ch], s->end_freq[ch],
			                        s->fast_gain[ch], (ch == s->lfe_ch),
			                        s->dba_mode[ch], s->dba_nsegs[ch], s->dba_offsets[ch],
			                        s->dba_lengths[ch], s->dba_values[ch], s->mask[ch]))
				return -1;
		}
		if (bit_alloc_stages[ch] > 0)
			bit_alloc_calc_bap(s->mask[ch], s->psd[ch], s->start_freq[ch], s->end_freq[ch],
			                   s->snr_offset[ch], s->floor_,
			                   s->channel_uses_aht[ch] ? ff_eac3_hebap_tab : ff_ac3_bap_tab, s->bap[ch]);
	}

	// skipped dummy data
	if (s->skip_syntax && get_bits1(gbc)) {
		int skipl = get_bits(gbc, 9);
		skip_bits(gbc, 8 * skipl);
	}

	// mantissas (this also uncouples channels when coupling is in use)
	decode_transform_coeffs(s, blk);

	if (channel_mode == AC3_CHMODE_STEREO)
		do_rematrixing(s);

	// scale coefficients (headroom + dynrng), then transform
	for (ch = 1; ch <= s->channels; ch++) {
		int audio_channel = 0;
		if (channel_mode == AC3_CHMODE_DUALMONO && ch <= 2) audio_channel = 2 - ch;
		double gain = (s->heavy_compression && s->compression_exists[audio_channel])
		            ? s->heavy_dynamic_range[audio_channel]
		            : s->dynamic_range[audio_channel];
		gain *= AC3_COEFF_SCALE;
		for (i = 0; i < AC3_MAX_COEFS; i++)
			s->transform_coeffs[ch][i] = (double)s->fixed_coeffs[ch][i] * gain;
	}

	if (s->spx_in_use) apply_spectral_extension(s);

	// The delay samples have already been "downmixed", so upmix them before the
	// transform — see ac3_upmix_delay() for why this fires once even with no downmix.
	if (different_transforms && s->downmixed) {
		s->downmixed = 0;
		ac3_upmix_delay(s);
	}

	for (ch = 1; ch <= s->channels; ch++) {
		if (s->block_switch[ch]) s->short_blocks++;
		imdct_channel(s, ch, s->delay[offset + ch], outch[ch - 1] + blk * AC3_BLOCK_SIZE);
	}

	return 0;
}

///////////////////////////////////////////////////////////////////////////////
// Frame decode and the extern "C" boundary

// The audio frame part of an E-AC-3 frame (E.1.2.3 audfrm): what its blocks leave out and what they share
// (ff_eac3_parse_header).
static void parse_eac3_audfrm(AC3Ctx* s)
{
	GetBits* gbc = &s->gbc;
	int ac3_exponent_strategy = 1, parse_aht_info = 0;	// all there is with fewer than 6 blocks
	int blk, ch;

	if (s->num_blocks == 6) {
		ac3_exponent_strategy = get_bits1(gbc);
		parse_aht_info        = get_bits1(gbc);
	}
	s->snr_offset_strategy = get_bits(gbc, 2);
	const int parse_transient_proc_info = get_bits1(gbc);

	s->block_switch_syntax = get_bits1(gbc);
	if (!s->block_switch_syntax) memset(s->block_switch, 0, sizeof(s->block_switch));

	s->dither_flag_syntax = get_bits1(gbc);
	if (!s->dither_flag_syntax)
		for (ch = 1; ch <= s->fbw_channels; ch++) s->dither_flag[ch] = 1;
	s->dither_flag[CPL_CH] = s->dither_flag[s->lfe_ch] = 0;

	s->bit_allocation_syntax = get_bits1(gbc);
	if (!s->bit_allocation_syntax) {
		s->slow_decay = ff_ac3_slow_decay_tab[2];
		s->fast_decay = ff_ac3_fast_decay_tab[1];
		s->slow_gain  = ff_ac3_slow_gain_tab[1];
		s->db_per_bit = ff_ac3_db_per_bit_tab[2];
		s->floor_     = ff_ac3_floor_tab[7];
	}

	s->fast_gain_syntax = get_bits1(gbc);
	s->dba_syntax       = get_bits1(gbc);
	s->skip_syntax      = get_bits1(gbc);
	const int parse_spx_atten_data = get_bits1(gbc);

	int num_cpl_blocks = 0;
	if (s->channel_mode > 1) {
		for (blk = 0; blk < s->num_blocks; blk++) {
			s->cpl_strategy_exists[blk] = !blk || get_bits1(gbc);
			s->cpl_in_use[blk] = s->cpl_strategy_exists[blk] ? (int)get_bits1(gbc) : s->cpl_in_use[blk - 1];
			num_cpl_blocks += s->cpl_in_use[blk];
		}
	} else {
		memset(s->cpl_in_use, 0, sizeof(s->cpl_in_use));
	}

	// exponent strategies, per block or by one of 32 patterns a channel
	if (ac3_exponent_strategy) {
		for (blk = 0; blk < s->num_blocks; blk++)
			for (ch = !s->cpl_in_use[blk]; ch <= s->fbw_channels; ch++)
				s->exp_strategy[blk][ch] = get_bits(gbc, 2);
	} else {
		for (ch = !(s->channel_mode > 1 && num_cpl_blocks); ch <= s->fbw_channels; ch++) {
			const uint8_t* pattern = ff_eac3_frm_expstr[get_bits(gbc, 5)];
			for (blk = 0; blk < 6; blk++) s->exp_strategy[blk][ch] = pattern[blk];
		}
	}
	if (s->lfe_on)
		for (blk = 0; blk < s->num_blocks; blk++) s->exp_strategy[blk][s->lfe_ch] = get_bits1(gbc);
	// those a converter to AC-3 takes
	if (s->frame_type == EAC3_FRAME_TYPE_INDEPENDENT && (s->num_blocks == 6 || get_bits1(gbc)))
		skip_bits(gbc, 5 * s->fbw_channels);

	// A channel can use AHT when its blocks all have the exponents of the first; the coupling channel, when they all have
	// its one strategy too.
	memset(s->channel_uses_aht, 0, sizeof(s->channel_uses_aht));
	if (parse_aht_info) {
		for (ch = num_cpl_blocks != 6; ch <= s->channels; ch++) {
			int use_aht = 1;
			for (blk = 1; blk < 6; blk++)
				if (s->exp_strategy[blk][ch] != EXP_REUSE || (!ch && s->cpl_strategy_exists[blk])) use_aht = 0;
			s->channel_uses_aht[ch] = use_aht && get_bits1(gbc);
		}
	}

	if (!s->snr_offset_strategy) {
		int csnroffst = ((int)get_bits(gbc, 6) - 15) << 4;
		int snroffst = (csnroffst + (int)get_bits(gbc, 4)) << 2;
		for (ch = 0; ch <= s->channels; ch++) s->snr_offset[ch] = snroffst;
	}

	if (parse_transient_proc_info)
		for (ch = 1; ch <= s->fbw_channels; ch++)
			if (get_bits1(gbc)) skip_bits(gbc, 18);		// where the transient is, and how long

	for (ch = 1; ch <= s->fbw_channels; ch++)
		s->spx_atten_code[ch] = parse_spx_atten_data && get_bits1(gbc) ? (int)get_bits(gbc, 5) : -1;

	// block start information, E.1.3.2.27: (numblks - 1) * (4 + ceiling(log2(words_per_frame))) bits
	if (s->num_blocks > 1 && get_bits1(gbc))
		skip_bits(gbc, (s->num_blocks - 1) * (4 + 31 - __builtin_clz((s->frame_size - 2) | 1)));

	for (ch = 1; ch <= s->fbw_channels; ch++) {
		s->first_spx_coords[ch] = 1;
		s->first_cpl_coords[ch] = 1;
	}
	s->first_cpl_leak = 1;
}

// Decodes the frame whose header `h` is read and whose rest gbc stands at, its channels to `out` from `offset` on. False
// where a block does not decode: it and those after it are silent.
static bool decode_syncframe(AC3Ctx* s, const AC3Header* h, int offset)
{
	float* outch[AC3_MAX_CHANNELS];

	s->sr_code       = h->sr_code;
	s->sr_shift      = h->sr_shift;
	s->bitstream_id  = h->bitstream_id;
	s->bitstream_mode= h->bitstream_mode;
	s->channel_mode  = h->channel_mode;
	s->lfe_on        = h->lfe_on;
	s->sample_rate   = h->sample_rate;
	s->bit_rate      = h->bit_rate;
	s->channels      = h->channels;
	s->fbw_channels  = s->channels - s->lfe_on;
	s->lfe_ch        = s->fbw_channels + 1;
	s->frame_size    = h->frame_size;
	s->num_blocks    = h->num_blocks;
	s->frame_type    = h->frame_type;

	if (s->lfe_on) {
		s->start_freq[s->lfe_ch]     = 0;
		s->end_freq[s->lfe_ch]       = 7;
		s->num_exp_groups[s->lfe_ch] = 2;
		s->channel_in_cpl[s->lfe_ch] = 0;
	}

	for (int i = 0; i < (s->channel_mode ? 1 : 2); i++) {
		s->dialog_normalization[i] = h->dialog_normalization[i] ? h->dialog_normalization[i] : -31;
		s->compression_exists[i]   = h->compression_exists[i];
		if (s->compression_exists[i])
			s->heavy_dynamic_range[i] = heavy_dynamic_range_tab[h->heavy_dynamic_range[i]];
	}
	if (s->bitstream_id > 10) {
		s->eac3 = 1;
		parse_eac3_audfrm(s);
	} else {
		s->eac3                  = 0;
		s->snr_offset_strategy   = 2;
		s->block_switch_syntax   = 1;
		s->dither_flag_syntax    = 1;
		s->bit_allocation_syntax = 1;
		s->fast_gain_syntax      = 0;
		s->first_cpl_leak        = 0;
		s->dba_syntax            = 1;
		s->skip_syntax           = 1;
		memset(s->channel_uses_aht, 0, sizeof(s->channel_uses_aht));
	}
	s->block_switch[s->lfe_ch] = 0;		// a frame of more channels may have left one there

	// No downmix: out_channels == channels. A frame's own channels go to FFmpeg's output order (ff_ac3_dec_channel_map); a
	// dependent one's stay as coded, and output_map places them.
	const uint8_t* channel_map = ff_ac3_dec_channel_map[s->channel_mode][s->lfe_on];
	for (int slot = 0; slot < s->channels; slot++)
		outch[offset ? slot : channel_map[slot]] = s->out[offset + slot];

	for (int blk = 0; blk < s->num_blocks; blk++) {
		if (decode_audio_block(s, blk, offset, outch)) {
			for (int ch = 0; ch < s->channels; ch++)
				memset(s->out[offset + ch] + blk * AC3_BLOCK_SIZE, 0, (s->num_blocks - blk) * AC3_BLOCK_SIZE * sizeof(float));
			return false;
		}
	}
	return true;
}

// Where a dependent frame's channels go among the channels `layout` of the frame before it: output_map. Returns how many
// there are.
static int place_dependent(AC3Ctx* s, uint64_t layout, const AC3Header* dep)
{
	const uint64_t whole = layout | channel_map_layout(dep->channel_map);
	for (int ch = 0; ch < EAC3_MAX_CHANNELS; ch++) s->output_map[ch] = EAC3_MAX_CHANNELS - 1;	// a silent one
	int own = 0;
	for (uint64_t left = layout; left; left &= left - 1) {
		const uint64_t speaker = left & (~left + 1);
		s->output_map[__builtin_popcountll(whole & (speaker - 1))] = own++;
	}
	int coded = 0;
	for (int i = 0; i < EAC3_MAX_CHANNELS; i++) {
		if (!(dep->channel_map & (1 << (EAC3_MAX_CHANNELS - i - 1)))) continue;
		for (uint64_t left = channel_map_locations[i]; left && coded < dep->channels; left &= left - 1) {
			const uint64_t speaker = left & (~left + 1);
			s->output_map[__builtin_popcountll(whole & (speaker - 1))] = DEPENDENT + coded++;
		}
	}
	return __builtin_popcountll(whole);
}

extern "C" {

AC3Ctx* ac3_open(void)
{
	ac3_init_static();
	AC3Ctx* s = (AC3Ctx*)calloc(1, sizeof(AC3Ctx));
	if (!s) return 0;
	kbd_window_init(s->window, 5.0, AC3_BLOCK_SIZE);
	lfg_init(&s->dith_state);
	s->drc_scale = 1.0f;
	s->dither_enabled = 1;
	s->downmixed = 1;		// FFmpeg ac3_decode_init(); see ac3_upmix_delay()
	return s;
}

void ac3_close(AC3Ctx* s) { free(s); }

// Drop inter-frame state (the overlap-add delay and the dither RNG) — used on seek
// so a new position does not inherit the previous one's tail. Mirrors FFmpeg's
// ac3_decode_flush().
void ac3_reset(AC3Ctx* s)
{
	if (!s) return;
	memset(s->delay, 0, sizeof(s->delay));
	memset(s->cpl_in_use, 0, sizeof(s->cpl_in_use));
	memset(s->channel_in_cpl, 0, sizeof(s->channel_in_cpl));
	memset(s->exp_strategy, 0, sizeof(s->exp_strategy));
	memset(s->dexps, 0, sizeof(s->dexps));
	memset(s->channel_uses_aht, 0, sizeof(s->channel_uses_aht));
	lfg_init(&s->dith_state);
	s->downmixed = 1;
}

void ac3_set_drc_scale(AC3Ctx* s, float scale) { if (s) s->drc_scale = scale; }
void ac3_set_dither(AC3Ctx* s, int on)         { if (s) s->dither_enabled = !!on; }

// Parse just the syncinfo/bsi of the frame at `buf`, without touching decoder state.
// info = { frameSize, sampleRate, channels, bitRate, bitstreamId, channelMode, samplesPerChannel };
// channels counts those of a dependent frame too, where it is in the buffer.
int ac3_probe_frame(const uint8_t* buf, int len, int* info)
{
	GetBits gbc;
	AC3Header h;

	if (!buf || len < 8) return 0;
	init_get_bits(&gbc, buf, len);
	if (parse_frame_header(&gbc, &h) != AC3_PARSE_OK) return 0;

	info[0] = h.frame_size;
	info[1] = h.sample_rate;
	info[2] = h.channels;
	info[3] = h.bit_rate;
	info[4] = h.bitstream_id;
	info[5] = h.channel_mode;
	info[6] = h.num_blocks * AC3_BLOCK_SIZE;

	AC3Header dep;
	if (find_dependent(buf, len, &h, &gbc, &dep)) {
		info[2] = __builtin_popcountll(header_layout(&h) | channel_map_layout(dep.channel_map));
		info[3] += dep.bit_rate;
	}
	return 1;
}

// Decode ONE frame starting at buf[0] (which must be the 0x0B77 syncword), and the dependent frame behind it where the
// buffer has one. info = { frameSize, sampleRate, channels, samplesPerChannel, shortBlocks }. Returns 1 on success. On a
// mid-frame error the already-decoded blocks are kept and the remaining ones are zeroed, and 0 is returned; a dependent
// frame that does not decode only leaves its channels silent.
int ac3_decode_frame(AC3Ctx* s, const uint8_t* buf, int len, int* info)
{
	AC3Header h, dep;
	GetBits dep_gbc;

	if (!s || !buf || len < 8) return 0;

	init_get_bits(&s->gbc, buf, len);
	if (parse_frame_header(&s->gbc, &h) != AC3_PARSE_OK || h.frame_type == EAC3_FRAME_TYPE_DEPENDENT) return 0;
	if (h.frame_size > len) return 0;	// incomplete frame

	s->short_blocks = 0;
	const bool ok = decode_syncframe(s, &h, 0);

	for (int ch = 0; ch < EAC3_MAX_CHANNELS; ch++) s->output_map[ch] = ch;
	s->out_channels = h.channels;
	if (ok && find_dependent(buf, len, &h, &dep_gbc, &dep) && h.frame_size + dep.frame_size <= len) {
		s->gbc = dep_gbc;
		decode_syncframe(s, &dep, DEPENDENT);
		s->out_channels = place_dependent(s, header_layout(&h), &dep);
	}

	info[0] = h.frame_size;
	info[1] = h.sample_rate;
	info[2] = s->out_channels;
	info[3] = h.num_blocks * AC3_BLOCK_SIZE;
	info[4] = s->short_blocks;
	return ok;
}

float* ac3_channel_ptr(AC3Ctx* s, int ch)
{
	if (!s || ch < 0 || ch >= EAC3_MAX_CHANNELS) return 0;
	return s->out[s->output_map[ch]];
}

/*
	Self-check for the FFT factoring of the IMDCT.

	Fills M coefficients from a fixed PRNG, evaluates the transform both ways — the
	direct O(N^2) sum straight out of A/52 7.9.4 and the DCT-IV/FFT path imdct() uses
	— and returns the largest absolute difference over all 2M outputs, scaled by 1e9
	so it can cross the WASM boundary as an int. Anything above a few ULPs of the
	sum's own magnitude means the factoring is wrong.
*/
int ac3_test_imdct(int M)
{
	double X[256], z[512];
	if (M != 128 && M != 256) return -1;

	uint32_t st = 12345u;
	for (int k = 0; k < M; k++) {
		st = st * 1664525u + 1013904223u;
		X[k] = (double)(int32_t)st / 2147483648.0;
	}

	imdct(X, z, M);

	double maxerr = 0.0;
	for (int n = 0; n < 2 * M; n++) {
		double ref = 0.0;
		for (int k = 0; k < M; k++)
			ref += X[k] * cos((M_PI / M) * (n + 0.5 + M / 2.0) * (k + 0.5));
		double e = fabs(ref - z[n]);
		if (e > maxerr) maxerr = e;
	}
	return (int)(maxerr * 1e9);
}

} // extern "C"
