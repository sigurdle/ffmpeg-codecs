/*
 * Copyright 2002-2008  Xiph.org Foundation
 * Copyright 2002-2008  Jean-Marc Valin
 * Copyright 2005-2007  Analog Devices Inc.
 * Copyright 2005-2008  Commonwealth Scientific and Industrial Research Organisation (CSIRO)
 * Copyright 1993, 2002, 2006 David Rowe
 * Copyright 2003       EpicGames
 * Copyright 1992-1994  Jutta Degener, Carsten Bormann

 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:

 * - Redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer.

 * - Redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution.

 * - Neither the name of the Xiph.org Foundation nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.

 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * This file is part of FFmpeg.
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
 */

/*
	Speex audio decoder: a JavaScript port of FFmpeg's native decoder, libavcodec/speexdec.c, with its tables in
	codecs/speexdata.js. The file carries Xiph's BSD notice and FFmpeg's LGPL notice both, above; it is published at
	sigurdle/ffmpeg-codecs with the other FFmpeg ports (ROOT_MANIFEST in tools/publish-ffmpeg-codecs.mjs).

	Speex reaches us three ways:
	  - Ogg (.spx): the first packet is the 80-byte Speex header (rate, mode, channels, frames per packet); it is the
	    `extradata` here, as in FFmpeg. Each Ogg packet is one push.
	  - FLV audio tags and SWF sounds, SoundFormat 11: no header. Flash Speex is wideband, 16 kHz mono, whatever the
	    tag's rate and stereo bits say (the FLV and SWF specifications; FFmpeg's flvdec.c fixes the rate at 16000).
	    Each FLV tag, SWF DefineSound or SoundStreamBlock is one push.

	A packet is a run of frames packed bitwise: a frame need not end on a byte, so nothing sizes a frame short of
	decoding it, and the unit a push, a scan and a seek deal in is the packet. A packet decodes as FFmpeg's decode
	loop does it: up to `framesPerPacket` frames (64 without a header), stopping where fewer than 5 bits are left or a
	terminator follows; what is left of the packet past the byte the decode reached decodes again the same way. A frame
	that fails drops the rest of its packet, and the frames decoded since the packet's start or its last restart with
	it, as FFmpeg's decode does.

	SpeexCodec implements the push/pull contract in codecs/audiostream.js; each push must be one whole packet. The
	decoder state (excitation history, filter memories, the noise seed) runs on from packet to packet, so packets go in
	order and reset() starts it over at a seek.

	Departures from FFmpeg:
	  - Stereo with more than one frame in a packet: FFmpeg writes each frame's stereo pair over the next frame's
	    place (speex_decode_stereo at dst + i * frame_size of an interleaved buffer); here each frame keeps its own.
	  - FFmpeg's in-band innovation of a null narrowband frame below a wideband layer is whatever the frame buffer held;
	    here it is silence.
	  - The SPXN codec tag (Speex in some MP4 and FLV muxers' private mapping) is not read: no container here gives one.
*/

import { StreamingAudioDecoder } from "./audiostream.js";
import {
	CDBK_NB, CDBK_NB_HIGH1, CDBK_NB_HIGH2, CDBK_NB_LOW1, CDBK_NB_LOW2, E_RATIO_QUANT, EXC_10_16_TABLE, EXC_10_32_TABLE,
	EXC_20_32_TABLE, EXC_5_256_TABLE, EXC_5_64_TABLE, EXC_8_128_TABLE, EXC_GAIN_QUANT_SCAL1, EXC_GAIN_QUANT_SCAL3,
	GAIN_CDBK_LBR, GAIN_CDBK_NB, GC_QUANT_BOUND, H0, HEXC_10_32_TABLE, HEXC_TABLE, HIGH_LSP_CDBK, HIGH_LSP_CDBK2,
	SHIFT_FILT, WB_SKIP_TABLE,
} from "./speexdata.js";

/**
 * @param {object} desc
 * @param {Uint8Array} [desc.extradata] the Speex header (Ogg's first packet); without one the rest describe the stream
 * @param {number} [desc.soundFormat] the FLV or SWF SoundFormat: 11 fixes wideband 16 kHz mono
 * @param {number} [desc.sampleRate] without a header or a SoundFormat: 8000 is narrowband, 16000 wideband, else ultra-wideband
 * @param {number} [desc.channels] likewise, 1 or 2
 * @param {number} [desc.framesPerPacket] without a header, the frames a packet may hold: FFmpeg's 64 by default;
 *   Infinity for a SWF sound, whose DefineSound holds all its frames in one packet
 * @returns {SpeexCodec}
 */
export default function speex_init(desc)
{
	return new SpeexCodec(speexConfig(desc));
}

/** The decoder's parameters from a header or a container's description; a string says why the stream is refused. */
export function speexConfig(desc)
{
	if (desc.extradata?.length >= SPEEX_HEADER_BYTES) {
		return speexHeaderInfo(desc.extradata);
	}
	const framesPerPacket = desc.framesPerPacket ?? MAX_FRAMES_PER_PACKET;
	if (desc.soundFormat === FLASH_SOUND_FORMAT_SPEEX) {
		return configOfRate(FLASH_SPEEX_RATE, 1, framesPerPacket);
	}
	if (!(desc.sampleRate > 0) || !(desc.channels === 1 || desc.channels === 2)) {
		return "Speex needs a sample rate and one or two channels";
	}
	return configOfRate(desc.sampleRate, desc.channels, framesPerPacket);
}

/**
 * parse_speex_extradata: the Speex header at the start of `header`, as {sampleRate, channelCount, mode, frameSize,
 * framesPerPacket, headerFramesPerPacket}, or a string that says why not.
 */
export function speexHeaderInfo(header)
{
	const at = findMagic(header);
	if (at < 0 || header.length - at < SPEEX_HEADER_BYTES) {
		return "Not a valid Speex header";
	}
	const view = new DataView(header.buffer, header.byteOffset + at, SPEEX_HEADER_BYTES);
	const field = (offset) => view.getInt32(offset, true);
	const sampleRate = field(HEADER_RATE);
	const mode = field(HEADER_MODE);
	const channelCount = field(HEADER_CHANNELS);
	if (sampleRate <= 0 || mode < 0 || mode >= SPEEX_NB_MODES || field(HEADER_BITSTREAM_VERSION) !== 4
		|| channelCount <= 0 || channelCount > 2) {
		return "Not a valid Speex header";
	}
	const wide = mode > 1 ? 1 : 0;
	let frameSize = field(HEADER_FRAME_SIZE);
	if (frameSize < NB_FRAME_SIZE << wide || frameSize > 0x7FFFFFFF >> wide) {
		return "Not a valid Speex header";
	}
	frameSize = Math.min(frameSize << wide, NB_FRAME_SIZE << mode);
	const framesPerPacket = field(HEADER_FRAMES_PER_PACKET);
	if (framesPerPacket <= 0 || framesPerPacket > MAX_FRAMES_PER_PACKET) {
		return "Not a valid Speex header";
	}
	return {sampleRate, channelCount, mode, frameSize, framesPerPacket, headerFramesPerPacket: framesPerPacket};
}

export class SpeexCodec extends StreamingAudioDecoder
{
	/** @param {object|string} config what speexConfig returns; a string is a refused stream, `configAccepted` false */
	constructor(config)
	{
		const accepted = typeof config !== "string";
		super("speex", accepted ? config.sampleRate : 0, accepted ? config.channelCount : 0);
		/** False when the header or description was refused: nothing decodes. */
		this.configAccepted = accepted;
		this.refusal = accepted ? null : config;
		this._decoder = accepted ? new SpeexDecoder(config) : null;
		this._prerollPackets = accepted && config.headerFramesPerPacket ? Math.ceil(PREROLL_FRAMES / config.headerFramesPerPacket)
			: PREROLL_FRAMES;
		// The byte in everything pushed at which each pushed packet ends, head first.
		this._packetEnds = [];
		this._packetHead = 0;
		this._probedSize = 0;
	}

	/** One push is one packet. */
	push(bytes)
	{
		if (!bytes || !bytes.length) {
			return;
		}
		super.push(bytes);
		this._packetEnds.push(this._pushed);
	}

	/** The rest of the pushed packet `pos` is in. */
	_probe(buf, pos, avail)
	{
		if (!this._decoder) {
			return -1;
		}
		const position = this._pushed - (this._end - pos);
		while (this._packetEnds[this._packetHead] <= position) {
			++this._packetHead;
		}
		if (this._packetHead > 1024) {
			this._packetEnds.splice(0, this._packetHead);
			this._packetHead = 0;
		}
		this._probedSize = this._packetEnds[this._packetHead] - position;
		return this._probedSize;
	}

	/** A packet's samples are known only by decoding it: the scanner decodes, with its own state, as read() does. */
	_frameSampleCount()
	{
		return this._decoder.decodePacket(this._buf, this._pos, this._pos + this._probedSize);
	}

	_decodeFrame(buf, pos, size)
	{
		const sampleCount = this._decoder.decodePacket(buf, pos, pos + size);
		if (!sampleCount) {
			return null;
		}
		return {
			channelData: this._decoder.output.slice(0, this.channelCount).map((channel) => channel.subarray(0, sampleCount)),
			sampleRate: this.sampleRate,
			channelCount: this.channelCount,
			sampleCount,
			format: "speex",
		};
	}

	/**
	 * The packets that hold PREROLL_FRAMES frames: by the header's frames per packet, one a packet without a header (a
	 * Flash tag holds one or a few). A reset decoder's output converges on what a decode from the start gives, never to
	 * the bit: the pitch predictor feeds the excitation back through itself with a gain near 1 in voiced speech, so what
	 * the reset took away decays slowly. MEASURED on libspeex output of a steady periodic tone, the worst case: after
	 * 16 frames 3e-2 is left, after 32 1e-3, after 64 1e-6, the round-off of the whole decode. Frames that carry noise
	 * (DTX's null frames, the 2.15 kbps vocoder mode) draw it from a seed a reset starts over, so after a seek that noise
	 * is other noise at the same level.
	 */
	prerollFrames(frameSize, frame)
	{
		return Math.min(frame, this._prerollPackets);
	}

	/** Seek: drop buffered bytes; the decoder state starts over. */
	reset()
	{
		super.reset();
		this._packetEnds.length = 0;
		this._packetHead = 0;
		this._decoder?.reset();
	}
}

/** SpeexContext: the per-stream state, and the decode of one packet. */
class SpeexDecoder
{
	constructor({sampleRate, channelCount, mode, frameSize, framesPerPacket})
	{
		this.rate = sampleRate;
		this.channelCount = channelCount;
		this.mode = mode;
		this.frameSize = frameSize;
		this.framesPerPacket = framesPerPacket;

		this.gb = new BitReader();
		/** The decoded samples of the last packet, one Float32Array per channel; grows. */
		this.output = [new Float32Array(frameSize), new Float32Array(frameSize)];
		// One frame's working buffer: the low band, the high band and the innovation the layers share (out in FFmpeg).
		this.frame = new Float32Array(MAX_FRAME_SIZE);
		this.st = [null, null, null];
		this.stereo = new Float32Array(STEREO_STATE_SIZE);
		this.reset();
	}

	/** speex_decode_init's state. */
	reset()
	{
		for (let m = 0; m < SPEEX_NB_MODES; ++m) {
			this.st[m] = m <= this.mode ? new DecoderState(SPEEX_MODES[m]) : null;
		}
		this.stereo[STEREO_BALANCE] = 1;
		this.stereo[STEREO_E_RATIO] = 0.5;
		this.stereo[STEREO_SMOOTH_LEFT] = 1;
		this.stereo[STEREO_SMOOTH_RIGHT] = 1;
	}

	/**
	 * Decodes buf[start, end) into `output`, as FFmpeg's decode loop calls speex_decode_frame on what each call leaves.
	 * @returns {number} the samples per channel
	 */
	decodePacket(buf, start, end)
	{
		let samples = 0;
		let pos = start;
		while (pos < end) {
			const consumed = this.decodeCall(buf, pos, end, samples);
			if (consumed < 0) {
				break;
			}
			samples += this.callSamples;
			pos += consumed;
		}
		return samples;
	}

	/**
	 * speex_decode_frame on buf[start, end): its frames go to `output` from sample `at`, their count to callSamples.
	 * @returns {number} the bytes it consumed, -1 for a frame that failed (callSamples then 0)
	 */
	decodeCall(buf, start, end, at)
	{
		const gb = this.gb;
		gb.init(buf, start, end);
		this.callSamples = 0;
		const frameSize = this.frameSize;
		const stereo = this.channelCount === 2;
		const decode = SPEEX_MODES[this.mode].decode;
		const out = this.frame;
		let frames = 0;
		for (let i = 0; i < this.framesPerPacket; ++i) {
			out.fill(0);
			if (!decode(this, this.st[this.mode], gb, this.framesPerPacket - i)) {
				return -1;
			}
			const to = at + i * frameSize;
			this.reserve(to + frameSize);
			const [left, right] = this.output;
			if (stereo) {
				this.decodeStereo(out, frameSize, left, right, to);
			}
			else {
				for (let j = 0; j < frameSize; ++j) {
					left[to + j] = out[j] * OUTPUT_SCALE;
				}
			}
			frames = i + 1;
			if (gb.bitsLeft() < 5 || gb.showBits(5) === 15) {
				break;
			}
		}
		this.callSamples = frames * frameSize;
		return (gb.bitsCount() + 7) >> 3;
	}

	/** speex_decode_stereo, into planar channels, scaled. */
	decodeStereo(data, frameSize, left, right, to)
	{
		const s = this.stereo;
		const balance = s[STEREO_BALANCE];
		const eRatio = s[STEREO_E_RATIO];
		const eRight = Math.fround(1 / Math.sqrt(eRatio * (1 + balance)));
		const eLeft = Math.fround(Math.sqrt(balance) * eRight);
		for (let i = frameSize - 1; i >= 0; --i) {
			const tmp = data[i];
			s[STEREO_SMOOTH_LEFT] = Math.fround(s[STEREO_SMOOTH_LEFT] * F_098) + Math.fround(eLeft * F_002);
			s[STEREO_SMOOTH_RIGHT] = Math.fround(s[STEREO_SMOOTH_RIGHT] * F_098) + Math.fround(eRight * F_002);
			left[to + i] = Math.fround(s[STEREO_SMOOTH_LEFT] * tmp) * OUTPUT_SCALE;
			right[to + i] = Math.fround(s[STEREO_SMOOTH_RIGHT] * tmp) * OUTPUT_SCALE;
		}
	}

	/** Room in `output` for `samples` per channel, keeping what is there. */
	reserve(samples)
	{
		if (this.output[0].length >= samples) {
			return;
		}
		const size = Math.max(samples, this.output[0].length * 2);
		this.output = this.output.map((channel) => {
			const grown = new Float32Array(size);
			grown.set(channel);
			return grown;
		});
	}
}

/** DecoderState: one band's decoder, decoder_init's values. */
class DecoderState
{
	constructor(mode)
	{
		this.mode = mode;
		this.modeID = mode.modeID;
		this.first = 1;
		this.fullFrameSize = (1 + (mode.modeID > 0 ? 1 : 0)) * mode.frameSize;
		this.isWideband = mode.modeID > 0 ? 1 : 0;
		this.countLost = 0;
		this.frameSize = mode.frameSize;
		this.subframeSize = mode.subframeSize;
		this.nbSubframes = mode.frameSize / mode.subframeSize;
		this.lpcSize = mode.lpcSize;
		this.lastOlGain = 0;
		/** Where in the frame buffer the innovation is copied, -1 for nowhere (innov_save). */
		this.innovSave = -1;
		this.lastPitch = 40;
		this.lastPitchGain = 0;
		this.seed = 1000;
		this.encodeSubmode = 1;
		this.submodes = mode.submodes;
		this.submodeID = mode.defaultSubmode;
		this.lpcEnhEnabled = 1;
		this.vocM1 = 0;
		this.vocM2 = 0;
		this.vocMean = 0;
		this.vocOffset = 0;
		this.dtxEnabled = 0;
		this.highpassEnabled = mode.modeID === 0 ? 1 : 0;
		/** The start of the excitation frame in excBuf (exc). */
		this.exc = 0;
		this.memHp = new Float32Array(2);
		this.excBuf = new Float32Array(NB_DEC_BUFFER);
		this.oldQlsp = new Float32Array(NB_ORDER);
		this.interpQlpc = new Float32Array(NB_ORDER);
		this.memSp = new Float32Array(NB_ORDER);
		this.g0Mem = new Float32Array(QMF_ORDER);
		this.g1Mem = new Float32Array(QMF_ORDER);
		this.piGain = new Float32Array(NB_NB_SUBFRAMES);
		this.excRms = new Float32Array(NB_NB_SUBFRAMES);
	}
}

/** GetBitContext, checked: MSB first, reads past the end give zeros, the position stops 8 bits past it. */
class BitReader
{
	constructor()
	{
		this.buf = null;
		this.start = 0;
		this.index = 0;
		this.sizeInBits = 0;
	}

	init(buf, start, end)
	{
		this.buf = buf;
		this.start = start;
		this.index = 0;
		this.sizeInBits = (end - start) * 8;
	}

	getBits(n)
	{
		let value = 0;
		for (let i = 0; i < n; ++i) {
			value = (value << 1) | this.bitAt(this.index + i);
		}
		this.skip(n);
		return value;
	}

	getBits1()
	{
		return this.getBits(1);
	}

	showBits(n)
	{
		let value = 0;
		for (let i = 0; i < n; ++i) {
			value = (value << 1) | this.bitAt(this.index + i);
		}
		return value;
	}

	skip(n)
	{
		this.index = Math.min(this.index + n, this.sizeInBits + 8);
	}

	bitsLeft()
	{
		return this.sizeInBits - this.index;
	}

	bitsCount()
	{
		return this.index;
	}

	bitAt(bit)
	{
		if (bit >= this.sizeInBits) {
			return 0;
		}
		return (this.buf[this.start + (bit >> 3)] >> (7 - (bit & 7))) & 1;
	}
}

// ---- narrowband ----

/** nb_decode: one 160-sample narrowband frame into out[0, 160). False for a frame that fails. */
function nbDecode(s, st, gb)
{
	const out = s.frame;
	let olGain = 0, olPitchCoef = 0, bestPitchGain = 0, pitchAverage = 0;
	let olPitch = 0, bestPitch = 40;
	let m = 0;
	const innov = NB_INNOV;
	const exc32 = NB_EXC32;
	const interpQlsp = NB_INTERP_QLSP;
	const qlsp = NB_QLSP;
	const ak = NB_AK;
	const pitchGain = NB_PITCH_GAIN;
	pitchGain.fill(0);

	st.exc = 2 * NB_PITCH_END + NB_SUBFRAME_SIZE + 6;
	const excBuf = st.excBuf;

	if (st.encodeSubmode) {
		do {	// the next narrowband block: requests handled, wideband blocks skipped
			if (gb.bitsLeft() < 5) {
				return false;
			}
			let wideband = gb.getBits1();
			if (wideband) {	// skip a wideband block, for compatibility
				let submode = gb.getBits(SB_SUBMODE_BITS);
				let advance = WB_SKIP_TABLE[submode] - (SB_SUBMODE_BITS + 1);
				if (advance < 0) {
					return false;
				}
				gb.skip(advance);

				if (gb.bitsLeft() < 5) {
					return false;
				}
				wideband = gb.getBits1();
				if (wideband) {
					submode = gb.getBits(SB_SUBMODE_BITS);
					advance = WB_SKIP_TABLE[submode] - (SB_SUBMODE_BITS + 1);
					if (advance < 0) {
						return false;
					}
					gb.skip(advance);
					wideband = gb.getBits1();
					if (wideband) {	// more than two wideband layers
						return false;
					}
				}
			}
			if (gb.bitsLeft() < 4) {
				return false;
			}
			m = gb.getBits(4);
			if (m === 15) {	// a terminator
				return false;
			}
			else if (m === 14) {	// Speex in-band request
				speexInbandHandler(gb, s.stereo);
			}
			else if (m === 13) {	// user in-band request: skipped
				const reqSize = gb.getBits(4);
				gb.skip(5 + 8 * reqSize);
			}
			else if (m > 8) {	// invalid mode
				return false;
			}
		} while (m > 8);

		st.submodeID = m;
	}

	// Shift all buffers by one frame.
	excBuf.copyWithin(0, NB_FRAME_SIZE, NB_FRAME_SIZE + 2 * NB_PITCH_END + NB_SUBFRAME_SIZE + 12);

	const submode = st.submodes[st.submodeID];
	if (submode === null) {	// null mode, no transmission: comfort noise through the last filter
		const lpc = NB_LPC;
		bwLpc(0.93, st.interpQlpc, lpc, NB_ORDER);
		const innovGain = computeRms(excBuf, st.exc, NB_FRAME_SIZE);
		for (let i = 0; i < NB_FRAME_SIZE; ++i) {
			excBuf[st.exc + i] = speexRand(innovGain, st);
		}
		iirMem(excBuf, st.exc, lpc, out, 0, NB_FRAME_SIZE, NB_ORDER, st.memSp);
		st.countLost = 0;
		return true;
	}

	submode.lspUnquant(qlsp, NB_ORDER, gb);

	// Damp the memory if a frame was lost and the LSPs changed too much.
	if (st.countLost) {
		let lspDist = 0;
		for (let i = 0; i < NB_ORDER; ++i) {
			lspDist += Math.abs(st.oldQlsp[i] - qlsp[i]);
		}
		const fact = 0.6 * Math.exp(-0.2 * lspDist);
		for (let i = 0; i < NB_ORDER; ++i) {
			st.memSp[i] = fact * st.memSp[i];
		}
	}

	// The first frame, and the lost-packet case.
	if (st.first || st.countLost) {
		st.oldQlsp.set(qlsp);
	}

	// Open-loop pitch, for low bit-rate pitch coding.
	if (submode.lbrPitch !== -1) {
		olPitch = NB_PITCH_START + gb.getBits(7);
	}
	if (submode.forcedPitchGain) {
		olPitchCoef = Math.fround(0.066667 * gb.getBits(4));
	}

	// The global excitation gain.
	olGain = Math.fround(Math.exp(gb.getBits(5) / 3.5));

	if (st.submodeID === 1) {
		st.dtxEnabled = gb.getBits(4) === 15 ? 1 : 0;
	}
	if (st.submodeID > 1) {
		st.dtxEnabled = 0;
	}

	for (let sub = 0; sub < NB_NB_SUBFRAMES; ++sub) {
		const offset = NB_SUBFRAME_SIZE * sub;
		const exc = st.exc + offset;
		const innovSave = st.innovSave >= 0 ? st.innovSave + offset : -1;

		excBuf.fill(0, exc, exc + NB_SUBFRAME_SIZE);

		// The adaptive codebook, within the pitch constraints if any.
		let pitMin, pitMax;
		if (submode.lbrPitch !== -1) {
			const margin = submode.lbrPitch;
			if (margin) {
				pitMin = Math.max(olPitch - margin + 1, NB_PITCH_START);
				pitMax = Math.min(olPitch + margin, NB_PITCH_START);
			}
			else {
				pitMin = pitMax = olPitch;
			}
		}
		else {
			pitMin = NB_PITCH_START;
			pitMax = NB_PITCH_END;
		}

		const pitch = submode.ltpUnquant(excBuf, exc, exc32, pitMin, pitMax, olPitchCoef, submode.ltpParam,
			NB_SUBFRAME_SIZE, pitchGain, gb, st.countLost, offset, st.lastPitchGain, 0);

		sanitizeValues(exc32, -32000, 32000, NB_SUBFRAME_SIZE);

		const tmp = gain3tapTo1tap(pitchGain);

		pitchAverage += tmp;
		if ((tmp > bestPitchGain
				&& Math.abs(2 * bestPitch - pitch) >= 3
				&& Math.abs(3 * bestPitch - pitch) >= 4
				&& Math.abs(4 * bestPitch - pitch) >= 5)
			|| (tmp > 0.6 * bestPitchGain
				&& (Math.abs(bestPitch - 2 * pitch) < 3
					|| Math.abs(bestPitch - 3 * pitch) < 4
					|| Math.abs(bestPitch - 4 * pitch) < 5))
			|| ((0.67 * tmp) > bestPitchGain
				&& (Math.abs(2 * bestPitch - pitch) < 3
					|| Math.abs(3 * bestPitch - pitch) < 4
					|| Math.abs(4 * bestPitch - pitch) < 5))) {
			bestPitch = pitch;
			if (tmp > bestPitchGain) {
				bestPitchGain = tmp;
			}
		}

		innov.fill(0);

		// The sub-frame gain correction.
		let ener;
		if (submode.haveSubframeGain === 3) {
			ener = Math.fround(EXC_GAIN_QUANT_SCAL3[gb.getBits(3)] * olGain);
		}
		else if (submode.haveSubframeGain === 1) {
			ener = Math.fround(EXC_GAIN_QUANT_SCAL1[gb.getBits1()] * olGain);
		}
		else {
			ener = olGain;
		}

		// The fixed codebook, de-normalized.
		submode.innovationUnquant(innov, 0, submode.innovationParams, NB_SUBFRAME_SIZE, gb, st);
		signalMul(innov, 0, innov, 0, ener, NB_SUBFRAME_SIZE);

		// The second codebook, of some modes.
		if (submode.doubleCodebook) {
			const innov2 = NB_INNOV2;
			innov2.fill(0);
			submode.innovationUnquant(innov2, 0, submode.innovationParams, NB_SUBFRAME_SIZE, gb, st);
			signalMul(innov2, 0, innov2, 0, Math.fround(0.454545 * ener), NB_SUBFRAME_SIZE);
			for (let i = 0; i < NB_SUBFRAME_SIZE; ++i) {
				innov[i] += innov2[i];
			}
		}
		for (let i = 0; i < NB_SUBFRAME_SIZE; ++i) {
			excBuf[exc + i] = exc32[i] + innov[i];
		}
		if (innovSave >= 0) {
			out.set(innov, innovSave);
		}

		// The vocoder mode.
		if (st.submodeID === 1) {
			const g = Math.fround(clip(1.5 * (olPitchCoef - 0.2), 0, 1));

			excBuf.fill(0, exc, exc + NB_SUBFRAME_SIZE);
			while (st.vocOffset < NB_SUBFRAME_SIZE) {
				if (st.vocOffset >= 0) {
					excBuf[exc + st.vocOffset] = Math.sqrt(2 * olPitch) * Math.fround(g * olGain);
				}
				st.vocOffset += olPitch;
			}
			st.vocOffset -= NB_SUBFRAME_SIZE;

			for (let i = 0; i < NB_SUBFRAME_SIZE; ++i) {
				const exci = excBuf[exc + i];
				excBuf[exc + i] = (0.7 * exci + 0.3 * st.vocM1) + ((1 - 0.85 * g) * innov[i]) - 0.15 * g * st.vocM2;
				st.vocM1 = exci;
				st.vocM2 = innov[i];
				st.vocMean = Math.fround(0.8 * st.vocMean + 0.2 * excBuf[exc + i]);
				excBuf[exc + i] -= st.vocMean;
			}
		}
	}

	if (st.lpcEnhEnabled && submode.combGain > 0 && !st.countLost) {
		multicomb(excBuf, st.exc - NB_SUBFRAME_SIZE, out, 0, 2 * NB_SUBFRAME_SIZE, bestPitch, 40, submode.combGain);
		multicomb(excBuf, st.exc + NB_SUBFRAME_SIZE, out, 2 * NB_SUBFRAME_SIZE, 2 * NB_SUBFRAME_SIZE, bestPitch, 40,
			submode.combGain);
	}
	else {
		out.set(excBuf.subarray(st.exc - NB_SUBFRAME_SIZE, st.exc - NB_SUBFRAME_SIZE + NB_FRAME_SIZE), 0);
	}

	// After a lost packet, the excitation scaled to the energy ol_gain gives.
	if (st.countLost) {
		const excEner = computeRms(excBuf, st.exc, NB_FRAME_SIZE);
		const gain = Math.min(olGain / (excEner + 1), 2);
		for (let i = 0; i < NB_FRAME_SIZE; ++i) {
			excBuf[st.exc + i] *= gain;
			out[i] = excBuf[st.exc + i - NB_SUBFRAME_SIZE];
		}
	}

	for (let sub = 0; sub < NB_NB_SUBFRAMES; ++sub) {
		const offset = NB_SUBFRAME_SIZE * sub;
		let piG = 1;

		lspInterpolate(st.oldQlsp, qlsp, interpQlsp, NB_ORDER, sub, NB_NB_SUBFRAMES, 0.002);
		lspToLpc(interpQlsp, ak, NB_ORDER);

		for (let i = 0; i < NB_ORDER; i += 2) {	// the analysis filter at w = pi
			piG = Math.fround(piG + Math.fround(ak[i + 1] - ak[i]));
		}
		st.piGain[sub] = piG;
		st.excRms[sub] = computeRms(excBuf, st.exc + offset, NB_SUBFRAME_SIZE);

		iirMem(out, offset, st.interpQlpc, out, offset, NB_SUBFRAME_SIZE, NB_ORDER, st.memSp);

		st.interpQlpc.set(ak);
	}

	if (st.highpassEnabled) {
		highpass(out, NB_FRAME_SIZE, st.memHp, st.isWideband);
	}

	// The LSPs, for the next frame's interpolation.
	st.oldQlsp.set(qlsp);

	st.countLost = 0;
	st.lastPitch = bestPitch;
	st.lastPitchGain = Math.fround(0.25 * pitchAverage);
	st.lastOlGain = olGain;
	st.first = 0;
	return true;
}

// ---- wideband ----

/** sb_decode: the band below decoded into out's low half, this band above it, both joined by the QMF. */
function sbDecode(s, st, gb, packetsLeft)
{
	const out = s.frame;
	const mode = st.mode;
	const lowInnovAlias = st.frameSize;
	const lowPiGain = SB_LOW_PI_GAIN;
	const lowExcRms = SB_LOW_EXC_RMS;
	const interpQlsp = SB_INTERP_QLSP;
	const qlsp = SB_QLSP;
	const ak = SB_AK;

	if (st.modeID > 0) {
		if (packetsLeft * s.frameSize < 2 * st.frameSize) {
			return false;
		}
		const low = s.st[st.modeID - 1];
		low.innovSave = lowInnovAlias;
		if (!SPEEX_MODES[st.modeID - 1].decode(s, low, gb, packetsLeft)) {
			return false;
		}
	}

	if (st.encodeSubmode) {	// the "wideband bit"
		const wideband = gb.bitsLeft() > 0 ? gb.showBits(1) : 0;
		if (wideband) {	// a regular wideband frame: its submode
			gb.getBits1();
			st.submodeID = gb.getBits(SB_SUBMODE_BITS);
		}
		else {	// a narrowband frame: the null submode
			st.submodeID = 0;
		}
		if (st.submodeID !== 0 && (st.submodeID >= st.submodes.length || st.submodes[st.submodeID] === null)) {
			return false;
		}
	}

	const submode = st.submodes[st.submodeID];
	if (submode === null) {	// null mode, no transmission
		out.fill(1e-15, st.frameSize, 2 * st.frameSize);
		st.first = 1;
		iirMem(out, st.frameSize, st.interpQlpc, out, st.frameSize, st.frameSize, st.lpcSize, st.memSp);
		qmfSynth(out, 0, out, st.frameSize, H0, out, st.fullFrameSize, QMF_ORDER, st.g0Mem, st.g1Mem);
		return true;
	}

	const low = s.st[st.modeID - 1];
	lowPiGain.set(low.piGain);
	lowExcRms.set(low.excRms);

	submode.lspUnquant(qlsp, st.lpcSize, gb);

	if (st.first) {
		st.oldQlsp.set(qlsp.subarray(0, st.lpcSize));
	}

	const exc = SB_EXC;
	for (let sub = 0; sub < st.nbSubframes; ++sub) {
		const offset = st.subframeSize * sub;
		const sp = st.frameSize + offset;
		let innovSave = -1;
		if (st.innovSave >= 0) {	// saving the innovation for the band above
			innovSave = st.innovSave + 2 * offset;
			out.fill(0, innovSave, innovSave + 2 * st.subframeSize);
		}

		lspInterpolate(st.oldQlsp, qlsp, interpQlsp, st.lpcSize, sub, st.nbSubframes, 0.05);
		lspToLpc(interpQlsp, ak, st.lpcSize);

		// The response ratio of the low and high filters in the middle of the band (4000 Hz).
		st.piGain[sub] = 1;
		let rh = 1;
		for (let i = 0; i < st.lpcSize; i += 2) {
			rh = Math.fround(rh + Math.fround(ak[i + 1] - ak[i]));
			st.piGain[sub] += Math.fround(ak[i] + ak[i + 1]);
		}

		const rl = lowPiGain[sub];
		const filterRatio = Math.fround((rl + 0.01) / (rh + 0.01));

		exc.fill(0, 0, st.subframeSize);
		if (submode.innovationUnquant === null) {	// folding: the low band's innovation, mirrored
			const x = gb.getBits(5);
			const g = Math.fround(Math.fround(Math.exp(0.125 * (x - 10))) / filterRatio);
			const folding = mode.foldingGain;
			for (let i = 0; i < st.subframeSize; i += 2) {
				exc[i] = Math.fround(folding * out[lowInnovAlias + offset + i]) * g;
				exc[i + 1] = Math.fround(-folding * out[lowInnovAlias + offset + i + 1]) * g;
			}
		}
		else {
			const el = lowExcRms[sub];
			let gc = Math.fround(0.87360 * GC_QUANT_BOUND[gb.getBits(4)]);
			if (st.subframeSize === 80) {
				gc = Math.fround(gc * Math.SQRT2);
			}
			const scale = Math.fround(Math.fround(gc * el) / filterRatio);
			submode.innovationUnquant(exc, 0, submode.innovationParams, st.subframeSize, gb, st);
			signalMul(exc, 0, exc, 0, scale, st.subframeSize);
			if (submode.doubleCodebook) {
				const innov2 = SB_INNOV2;
				innov2.fill(0, 0, st.subframeSize);
				submode.innovationUnquant(innov2, 0, submode.innovationParams, st.subframeSize, gb, st);
				signalMul(innov2, 0, innov2, 0, Math.fround(0.4 * scale), st.subframeSize);
				for (let i = 0; i < st.subframeSize; ++i) {
					exc[i] += innov2[i];
				}
			}
		}

		if (st.innovSave >= 0) {
			for (let i = 0; i < st.subframeSize; ++i) {
				out[innovSave + 2 * i] = exc[i];
			}
		}

		iirMem(st.excBuf, 0, st.interpQlpc, out, sp, st.subframeSize, st.lpcSize, st.memSp);
		st.excBuf.set(exc);
		st.interpQlpc.set(ak.subarray(0, NB_ORDER));
		st.excRms[sub] = computeRms(st.excBuf, 0, st.subframeSize);
	}

	qmfSynth(out, 0, out, st.frameSize, H0, out, st.fullFrameSize, QMF_ORDER, st.g0Mem, st.g1Mem);
	st.oldQlsp.set(qlsp.subarray(0, st.lpcSize));

	st.first = 0;
	return true;
}

/** qmf_synth: the two bands x1 and x2 (N / 2 each) into y (N); y may be x1. */
function qmfSynth(x1, x1Off, x2, x2Off, a, y, N, M, mem1, mem2)
{
	const M2 = M >> 1, N2 = N >> 1;
	const xx1 = QMF_XX1, xx2 = QMF_XX2;

	for (let i = 0; i < N2; ++i) {
		xx1[i] = x1[x1Off + N2 - 1 - i];
	}
	for (let i = 0; i < M2; ++i) {
		xx1[N2 + i] = mem1[2 * i + 1];
	}
	for (let i = 0; i < N2; ++i) {
		xx2[i] = x2[x2Off + N2 - 1 - i];
	}
	for (let i = 0; i < M2; ++i) {
		xx2[N2 + i] = mem2[2 * i + 1];
	}

	for (let i = 0; i < N2; i += 2) {
		let y0 = 0, y1 = 0, y2 = 0, y3 = 0;
		let x10 = xx1[N2 - 2 - i];
		let x20 = xx2[N2 - 2 - i];

		for (let j = 0; j < M2; j += 2) {
			let a0 = a[2 * j];
			let a1 = a[2 * j + 1];
			const x11 = xx1[N2 - 1 + j - i];
			const x21 = xx2[N2 - 1 + j - i];

			y0 = Math.fround(y0 + Math.fround(a0 * Math.fround(x11 - x21)));
			y1 = Math.fround(y1 + Math.fround(a1 * Math.fround(x11 + x21)));
			y2 = Math.fround(y2 + Math.fround(a0 * Math.fround(x10 - x20)));
			y3 = Math.fround(y3 + Math.fround(a1 * Math.fround(x10 + x20)));
			a0 = a[2 * j + 2];
			a1 = a[2 * j + 3];
			x10 = xx1[N2 + j - i];
			x20 = xx2[N2 + j - i];

			y0 = Math.fround(y0 + Math.fround(a0 * Math.fround(x10 - x20)));
			y1 = Math.fround(y1 + Math.fround(a1 * Math.fround(x10 + x20)));
			y2 = Math.fround(y2 + Math.fround(a0 * Math.fround(x11 - x21)));
			y3 = Math.fround(y3 + Math.fround(a1 * Math.fround(x11 + x21)));
		}
		y[2 * i] = 2 * y0;
		y[2 * i + 1] = 2 * y1;
		y[2 * i + 2] = 2 * y2;
		y[2 * i + 3] = 2 * y3;
	}

	for (let i = 0; i < M2; ++i) {
		mem1[2 * i + 1] = xx1[i];
	}
	for (let i = 0; i < M2; ++i) {
		mem2[2 * i + 1] = xx2[i];
	}
}

// ---- LSP and LTP unquantizers, innovation codebooks ----

function lspUnquantLbr(lsp, order, gb)
{
	for (let i = 0; i < order; ++i) {
		lsp[i] = lspLinear(i);
	}
	let id = gb.getBits(6);
	for (let i = 0; i < 10; ++i) {
		lsp[i] += LSP_DIV_256 * CDBK_NB[id * 10 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i] += LSP_DIV_512 * CDBK_NB_LOW1[id * 5 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i + 5] += LSP_DIV_512 * CDBK_NB_HIGH1[id * 5 + i];
	}
}

function lspUnquantNb(lsp, order, gb)
{
	for (let i = 0; i < order; ++i) {
		lsp[i] = lspLinear(i);
	}
	let id = gb.getBits(6);
	for (let i = 0; i < 10; ++i) {
		lsp[i] += LSP_DIV_256 * CDBK_NB[id * 10 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i] += LSP_DIV_512 * CDBK_NB_LOW1[id * 5 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i] += LSP_DIV_1024 * CDBK_NB_LOW2[id * 5 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i + 5] += LSP_DIV_512 * CDBK_NB_HIGH1[id * 5 + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < 5; ++i) {
		lsp[i + 5] += LSP_DIV_1024 * CDBK_NB_HIGH2[id * 5 + i];
	}
}

function lspUnquantHigh(lsp, order, gb)
{
	for (let i = 0; i < order; ++i) {
		lsp[i] = 0.3125 * i + 0.75;
	}
	let id = gb.getBits(6);
	for (let i = 0; i < order; ++i) {
		lsp[i] += LSP_DIV_256 * HIGH_LSP_CDBK[id * order + i];
	}
	id = gb.getBits(6);
	for (let i = 0; i < order; ++i) {
		lsp[i] += LSP_DIV_512 * HIGH_LSP_CDBK2[id * order + i];
	}
}

/** forced_pitch_unquant: returns the pitch. */
function forcedPitchUnquant(exc, excOff, excOut, start, end, pitchCoef, par, nsf, gainVal)
{
	pitchCoef = Math.min(pitchCoef, F_099);
	for (let i = 0; i < nsf; ++i) {
		excOut[i] = exc[excOff + i - start] * pitchCoef;
		exc[excOff + i] = excOut[i];
	}
	gainVal[0] = gainVal[2] = 0;
	gainVal[1] = pitchCoef;
	return start;
}

/** pitch_unquant_3tap: returns the pitch. */
function pitchUnquant3tap(exc, excOff, excOut, start, end, pitchCoef, par, nsf, gainVal, gb, countLost, subframeOffset,
	lastPitchGain, cdbkOffset)
{
	const gain = PITCH_GAIN;
	const gainCdbkSize = 1 << par.gainBits;
	const cdbk = par.gainCdbk;
	const cdbkBase = 4 * gainCdbkSize * cdbkOffset;

	let pitch = getBitsz(gb, par.pitchBits);
	pitch += start;
	const gainIndex = getBitsz(gb, par.gainBits);
	gain[0] = 0.015625 * cdbk[cdbkBase + gainIndex * 4] + 0.5;
	gain[1] = 0.015625 * cdbk[cdbkBase + gainIndex * 4 + 1] + 0.5;
	gain[2] = 0.015625 * cdbk[cdbkBase + gainIndex * 4 + 2] + 0.5;

	if (countLost && pitch > subframeOffset) {
		let tmp = countLost < 4 ? lastPitchGain : 0.5 * lastPitchGain;
		tmp = Math.min(tmp, F_095);
		const gainSum = gain3tapTo1tap(gain);
		if (gainSum > tmp && gainSum > 0) {
			const fact = tmp / gainSum;
			for (let i = 0; i < 3; ++i) {
				gain[i] *= fact;
			}
		}
	}

	gainVal[0] = gain[0];
	gainVal[1] = gain[1];
	gainVal[2] = gain[2];
	excOut.fill(0, 0, nsf);

	for (let i = 0; i < 3; ++i) {
		const pp = pitch + 1 - i;
		const g = gain[2 - i];
		const tmp1 = Math.min(nsf, pp);
		for (let j = 0; j < tmp1; ++j) {
			excOut[j] += g * exc[excOff + j - pp];
		}
		const tmp3 = Math.min(nsf, pp + pitch);
		for (let j = tmp1; j < tmp3; ++j) {
			excOut[j] += g * exc[excOff + j - pp - pitch];
		}
	}
	return pitch;
}

function noiseCodebookUnquant(exc, excOff, par, nsf, gb, st)
{
	for (let i = 0; i < nsf; ++i) {
		exc[excOff + i] = speexRand(1, st);
	}
}

function splitCbShapeSignUnquant(exc, excOff, par, nsf, gb)
{
	const {subvectSize, nbSubvect, shapeCb, shapeBits, haveSign} = par;
	const signs = SPLIT_SIGNS, ind = SPLIT_IND;

	// The codewords and signs.
	for (let i = 0; i < nbSubvect; ++i) {
		signs[i] = haveSign ? gb.getBits1() : 0;
		ind[i] = getBitsz(gb, shapeBits);
	}
	// The excitation they give.
	for (let i = 0; i < nbSubvect; ++i) {
		const sign = signs[i] ? -1 : 1;
		for (let j = 0; j < subvectSize; ++j) {
			exc[excOff + subvectSize * i + j] += sign * 0.03125 * shapeCb[ind[i] * subvectSize + j];
		}
	}
}

// ---- in-band requests ----

/** speex_inband_handler: stereo parameters are kept, other requests skipped. */
function speexInbandHandler(gb, stereo)
{
	const id = gb.getBits(4);
	if (id === SPEEX_INBAND_STEREO) {
		const sign = gb.getBits1() ? -1 : 1;
		stereo[STEREO_BALANCE] = Math.exp(sign * 0.25 * gb.getBits(5));
		stereo[STEREO_E_RATIO] = E_RATIO_QUANT[gb.getBits(2)];
		return;
	}
	let adv;
	if (id < 2) {
		adv = 1;
	}
	else if (id < 8) {
		adv = 4;
	}
	else if (id < 10) {
		adv = 8;
	}
	else if (id < 12) {
		adv = 16;
	}
	else if (id < 14) {
		adv = 32;
	}
	else {
		adv = 64;
	}
	gb.skip(adv);
}

// ---- signal helpers ----

function getBitsz(gb, n)
{
	return n ? gb.getBits(n) : 0;
}

function lspLinear(i)
{
	return 0.25 * i + 0.25;
}

function clip(value, min, max)
{
	return value < min ? min : value > max ? max : value;
}

function gain3tapTo1tap(g)
{
	return Math.fround(Math.abs(g[1]) + (g[0] > 0 ? g[0] : -0.5 * g[0]) + (g[2] > 0 ? g[2] : -0.5 * g[2]));
}

/** speex_rand: a float in [-std / 2, std / 2) of the seed's 23 low bits, and the seed stepped. */
function speexRand(std, st)
{
	st.seed = (Math.imul(1664525, st.seed) + 1013904223) >>> 0;
	const fran = 1 + (st.seed & 0x7FFFFF) / 0x800000 - 1.5;
	return Math.fround(fran * std);
}

function computeRms(x, off, len)
{
	let sum = 0;
	for (let i = 0; i < len; ++i) {
		sum = Math.fround(sum + Math.fround(x[off + i] * x[off + i]));
	}
	return Math.fround(Math.sqrt(0.1 + sum / len));
}

function bwLpc(gamma, lpcIn, lpcOut, order)
{
	let tmp = gamma;
	for (let i = 0; i < order; ++i) {
		lpcOut[i] = tmp * lpcIn[i];
		tmp = Math.fround(tmp * gamma);
	}
}

/** iir_mem: x[xOff, xOff + N) through 1 / A(z) into y[yOff, ...); y may be x. */
function iirMem(x, xOff, den, y, yOff, N, ord, mem)
{
	for (let i = 0; i < N; ++i) {
		const yi = Math.fround(x[xOff + i] + mem[0]);
		const nyi = -yi;
		for (let j = 0; j < ord - 1; ++j) {
			mem[j] = mem[j + 1] + den[j] * nyi;
		}
		mem[ord - 1] = den[ord - 1] * nyi;
		y[yOff + i] = yi;
	}
}

/** highpass, in place on x[0, len). */
function highpass(x, len, mem, wide)
{
	const den = HIGHPASS_POLES[wide];
	const num = HIGHPASS_ZEROS[wide];
	for (let i = 0; i < len; ++i) {
		const xi = x[i];
		const yi = Math.fround(Math.fround(num[0] * xi) + mem[0]);
		mem[0] = mem[1] + num[1] * xi + -den[1] * yi;
		mem[1] = num[2] * xi + -den[2] * yi;
		x[i] = yi;
	}
}

function sanitizeValues(vec, minVal, maxVal, len)
{
	for (let i = 0; i < len; ++i) {
		const v = vec[i];
		if (!Number.isFinite(v) || Math.abs(v) < F_1E_8) {
			vec[i] = 0;
		}
		else {
			vec[i] = clip(v, minVal, maxVal);
		}
	}
}

function signalMul(x, xOff, y, yOff, scale, len)
{
	for (let i = 0; i < len; ++i) {
		y[yOff + i] = scale * x[xOff + i];
	}
}

/** inner_prod: in eights, each summed apart, as FFmpeg's. */
function innerProd(x, xOff, y, yOff, len)
{
	let sum = 0;
	for (let i = 0; i < len; i += 8) {
		let part = 0;
		for (let k = 0; k < 8; ++k) {
			part = Math.fround(part + Math.fround(x[xOff + i + k] * y[yOff + i + k]));
		}
		sum = Math.fround(sum + part);
	}
	return sum;
}

/** interp_pitch: the excitation at a fractional pitch near `pitch`, into interp[iOff, iOff + len). */
function interpPitch(exc, excOff, interp, iOff, pitch, len)
{
	const corr = INTERP_CORR;	// 4 x 7
	for (let i = 0; i < 7; ++i) {
		corr[i] = innerProd(exc, excOff, exc, excOff - pitch - 3 + i, len);
	}
	for (let i = 0; i < 3; ++i) {
		for (let j = 0; j < 7; ++j) {
			const i1 = Math.max(3 - j, 0);
			const i2 = Math.min(10 - j, 7);
			let tmp = 0;
			for (let k = i1; k < i2; ++k) {
				tmp = Math.fround(tmp + Math.fround(SHIFT_FILT[i * 7 + k] * corr[j + k - 3]));
			}
			corr[(i + 1) * 7 + j] = tmp;
		}
	}
	let maxi = 0, maxj = 0;
	let maxcorr = corr[0];
	for (let i = 0; i < 4; ++i) {
		for (let j = 0; j < 7; ++j) {
			if (corr[i * 7 + j] > maxcorr) {
				maxcorr = corr[i * 7 + j];
				maxi = i;
				maxj = j;
			}
		}
	}
	const lag = pitch - maxj + 3;
	for (let i = 0; i < len; ++i) {
		let tmp = 0;
		if (maxi > 0) {
			for (let k = 0; k < 7; ++k) {
				tmp = Math.fround(tmp + Math.fround(exc[excOff + i - lag + k - 3] * SHIFT_FILT[(maxi - 1) * 7 + k]));
			}
		}
		else {
			tmp = exc[excOff + i - lag];
		}
		interp[iOff + i] = tmp;
	}
	return lag;
}

/** multicomb: the comb-filter enhancer on exc[excOff, excOff + nsf) into newExc[nOff, ...). */
function multicomb(exc, excOff, newExc, nOff, nsf, pitch, maxPitch, combGain)
{
	const iexc = MULTICOMB_IEXC;
	const corrPitch = pitch;

	interpPitch(exc, excOff, iexc, 0, corrPitch, 80);
	if (corrPitch > maxPitch) {
		interpPitch(exc, excOff, iexc, nsf, 2 * corrPitch, 80);
	}
	else {
		interpPitch(exc, excOff, iexc, nsf, -corrPitch, 80);
	}

	const iexc0Mag = Math.fround(Math.sqrt(1000 + innerProd(iexc, 0, iexc, 0, nsf)));
	const iexc1Mag = Math.fround(Math.sqrt(1000 + innerProd(iexc, nsf, iexc, nsf, nsf)));
	const excMag = Math.fround(Math.sqrt(1 + innerProd(exc, excOff, exc, excOff, nsf)));
	const corr0 = innerProd(iexc, 0, exc, excOff, nsf);
	const corr1 = innerProd(iexc, nsf, exc, excOff, nsf);
	const pgain1 = corr0 > iexc0Mag * excMag ? 1 : Math.fround(Math.fround(corr0 / excMag) / iexc0Mag);
	const pgain2 = corr1 > iexc1Mag * excMag ? 1 : Math.fround(Math.fround(corr1 / excMag) / iexc1Mag);
	const gg1 = Math.fround(excMag / iexc0Mag);
	const gg2 = Math.fround(excMag / iexc1Mag);
	let c1, c2;
	if (combGain > 0) {
		c1 = Math.fround(0.4 * combGain + 0.07);
		c2 = Math.fround(0.5 + 1.72 * (c1 - 0.07));
	}
	else {
		c1 = c2 = 0;
	}
	let g1 = Math.fround(1 - c2 * pgain1 * pgain1);
	let g2 = Math.fround(1 - c2 * pgain2 * pgain2);
	g1 = Math.max(g1, c1);
	g2 = Math.max(g2, c1);
	g1 = Math.fround(c1 / g1);
	g2 = Math.fround(c1 / g2);

	let gain0, gain1;
	if (corrPitch > maxPitch) {
		gain0 = Math.fround(0.7 * g1 * gg1);
		gain1 = Math.fround(0.3 * g2 * gg2);
	}
	else {
		gain0 = Math.fround(0.6 * g1 * gg1);
		gain1 = Math.fround(0.6 * g2 * gg2);
	}
	for (let i = 0; i < nsf; ++i) {
		newExc[nOff + i] = exc[excOff + i] + (gain0 * iexc[i]) + (gain1 * iexc[i + nsf]);
	}
	let newEner = computeRms(newExc, nOff, nsf);
	let oldEner = computeRms(exc, excOff, nsf);

	oldEner = Math.max(oldEner, 1);
	newEner = Math.max(newEner, 1);
	oldEner = Math.min(oldEner, newEner);
	const ngain = Math.fround(oldEner / newEner);

	for (let i = 0; i < nsf; ++i) {
		newExc[nOff + i] *= ngain;
	}
}

function lspInterpolate(oldLsp, newLsp, lsp, len, subframe, nbSubframes, margin)
{
	const tmp = Math.fround((1 + subframe) / nbSubframes);
	const fMargin = Math.fround(margin);
	const top = Math.fround(Math.PI - fMargin);
	for (let i = 0; i < len; ++i) {
		lsp[i] = (1 - tmp) * oldLsp[i] + tmp * newLsp[i];
		lsp[i] = clip(lsp[i], fMargin, top);
	}
	for (let i = 1; i < len - 1; ++i) {
		lsp[i] = Math.max(lsp[i], lsp[i - 1] + fMargin);
		if (lsp[i] > lsp[i + 1] - fMargin) {
			lsp[i] = 0.5 * (lsp[i] + lsp[i + 1] - fMargin);
		}
	}
}

/** lsp_to_lpc: P(z) and Q(z) rebuilt by cascading second-order polynomials 1 - 2xz^-1 + z^-2, x the LSP's cosine. */
function lspToLpc(freq, ak, lpcrdr)
{
	const pw = LSP_WP;
	const xFreq = LSP_X_FREQ;
	const m = lpcrdr >> 1;
	pw.fill(0);

	let xin1 = 1, xin2 = 1;
	for (let i = 0; i < lpcrdr; ++i) {
		xFreq[i] = -Math.cos(freq[i]);
	}

	let n0 = 0;
	for (let j = 0; j <= lpcrdr; ++j) {
		let i2 = 0;
		for (let i = 0; i < m; ++i, i2 += 2) {
			n0 = i * 4;
			const xout1 = Math.fround(Math.fround(xin1 + Math.fround(2 * xFreq[i2] * pw[n0])) + pw[n0 + 1]);
			const xout2 = Math.fround(Math.fround(xin2 + Math.fround(2 * xFreq[i2 + 1] * pw[n0 + 2])) + pw[n0 + 3]);
			pw[n0 + 1] = pw[n0];
			pw[n0 + 3] = pw[n0 + 2];
			pw[n0] = xin1;
			pw[n0 + 2] = xin2;
			xin1 = xout1;
			xin2 = xout2;
		}
		const xout1 = Math.fround(xin1 + pw[n0 + 4]);
		const xout2 = Math.fround(xin2 - pw[n0 + 5]);
		if (j > 0) {
			ak[j - 1] = (xout1 + xout2) * 0.5;
		}
		pw[n0 + 4] = xin1;
		pw[n0 + 5] = xin2;

		xin1 = 0;
		xin2 = 0;
	}
}

/** The narrowband magic at the start of `header` or later in it, av_strnstr's; -1 without. */
function findMagic(header)
{
	for (let at = 0; at + SPEEX_MAGIC.length <= header.length; ++at) {
		let i = 0;
		while (i < SPEEX_MAGIC.length && header[at + i] === SPEEX_MAGIC.charCodeAt(i)) {
			++i;
		}
		if (i === SPEEX_MAGIC.length) {
			return at;
		}
	}
	return -1;
}

/** speex_decode_init without extradata: the mode of the rate; FFmpeg's 64 frames a packet at most unless told. */
function configOfRate(sampleRate, channelCount, framesPerPacket)
{
	const mode = sampleRate === 8000 ? 0 : sampleRate === 16000 ? 1 : 2;
	return {sampleRate, channelCount, mode, frameSize: NB_FRAME_SIZE << mode, framesPerPacket, headerFramesPerPacket: 0};
}

// ---- constants and tables ----

/** The SoundFormat of Speex in FLV and SWF, and the one way Flash codes it: wideband, 16 kHz, mono. */
export const FLASH_SOUND_FORMAT_SPEEX = 11;
export const FLASH_SPEEX_RATE = 16000;

const SPEEX_MAGIC = "Speex   ";
/** The Speex header, and its little-endian 32-bit fields. */
const SPEEX_HEADER_BYTES = 80;
const HEADER_RATE = 36;
const HEADER_MODE = 40;
const HEADER_BITSTREAM_VERSION = 44;
const HEADER_CHANNELS = 48;
const HEADER_FRAME_SIZE = 56;
const HEADER_FRAMES_PER_PACKET = 64;
const MAX_FRAMES_PER_PACKET = 64;

/** The frames a seek decodes before the one asked for: SpeexCodec.prerollFrames says why so many. */
const PREROLL_FRAMES = 64;

const SPEEX_NB_MODES = 3;
const SPEEX_INBAND_STEREO = 9;
const QMF_ORDER = 64;
const NB_ORDER = 10;
const NB_FRAME_SIZE = 160;
const SB_SUBMODE_BITS = 3;
const NB_SUBFRAME_SIZE = 40;
const NB_NB_SUBFRAMES = 4;
const NB_PITCH_START = 17;
const NB_PITCH_END = 144;
const NB_DEC_BUFFER = NB_FRAME_SIZE + 2 * NB_PITCH_END + NB_SUBFRAME_SIZE + 12;
/** An ultra-wideband frame, and the innovation the bands below save past it. */
const MAX_FRAME_SIZE = 4 * NB_FRAME_SIZE;
const OUTPUT_SCALE = 1 / 32768;

const LSP_DIV_256 = 0.00390625;
const LSP_DIV_512 = 0.001953125;
const LSP_DIV_1024 = 0.0009765625;
/** C's float constants, as floats. */
const F_099 = Math.fround(0.99);
const F_095 = Math.fround(0.95);
const F_1E_8 = Math.fround(1e-8);
const F_098 = Math.fround(0.98);
const F_002 = Math.fround(0.02);

const STEREO_BALANCE = 0;
const STEREO_E_RATIO = 1;
const STEREO_SMOOTH_LEFT = 2;
const STEREO_SMOOTH_RIGHT = 3;
const STEREO_STATE_SIZE = 4;

const HIGHPASS_POLES = [new Float32Array([1.00000, -1.92683, 0.93071]), new Float32Array([1.00000, -1.97226, 0.97332])];
const HIGHPASS_ZEROS = [new Float32Array([0.96446, -1.92879, 0.96446]), new Float32Array([0.98645, -1.97277, 0.98645])];

const LTP_PARAMS_VLBR = {gainCdbk: GAIN_CDBK_LBR, gainBits: 5, pitchBits: 0};
const LTP_PARAMS_LBR = {gainCdbk: GAIN_CDBK_LBR, gainBits: 5, pitchBits: 7};
const LTP_PARAMS_MED = {gainCdbk: GAIN_CDBK_LBR, gainBits: 5, pitchBits: 7};
const LTP_PARAMS_NB = {gainCdbk: GAIN_CDBK_NB, gainBits: 7, pitchBits: 7};

function splitCodebook(subvectSize, nbSubvect, shapeCb, shapeBits, haveSign)
{
	return {subvectSize, nbSubvect, shapeCb, shapeBits, haveSign};
}

const SPLIT_CB_NB_ULBR = splitCodebook(20, 2, EXC_20_32_TABLE, 5, 0);
const SPLIT_CB_NB_VLBR = splitCodebook(10, 4, EXC_10_16_TABLE, 4, 0);
const SPLIT_CB_NB_LBR = splitCodebook(10, 4, EXC_10_32_TABLE, 5, 0);
const SPLIT_CB_NB_MED = splitCodebook(8, 5, EXC_8_128_TABLE, 7, 0);
const SPLIT_CB_NB = splitCodebook(5, 8, EXC_5_64_TABLE, 6, 0);
const SPLIT_CB_SB = splitCodebook(5, 8, EXC_5_256_TABLE, 8, 0);
const SPLIT_CB_HIGH = splitCodebook(8, 5, HEXC_TABLE, 7, 1);
const SPLIT_CB_HIGH_LBR = splitCodebook(10, 4, HEXC_10_32_TABLE, 5, 0);

function submode(lbrPitch, forcedPitchGain, haveSubframeGain, doubleCodebook, lspUnquant, ltpUnquant, ltpParam,
	innovationUnquant, innovationParams, combGain)
{
	return {
		lbrPitch, forcedPitchGain, haveSubframeGain, doubleCodebook, lspUnquant, ltpUnquant, ltpParam,
		innovationUnquant, innovationParams, combGain: Math.fround(combGain),
	};
}

const NB_SUBMODES = [
	null,
	// 2150 bps "vocoder-like" mode, for comfort noise
	submode(0, 1, 0, 0, lspUnquantLbr, forcedPitchUnquant, null, noiseCodebookUnquant, null, -1),
	// 5.95 kbps very low bit-rate
	submode(0, 0, 0, 0, lspUnquantLbr, pitchUnquant3tap, LTP_PARAMS_VLBR, splitCbShapeSignUnquant, SPLIT_CB_NB_VLBR, 0.6),
	// 8 kbps low bit-rate
	submode(-1, 0, 1, 0, lspUnquantLbr, pitchUnquant3tap, LTP_PARAMS_LBR, splitCbShapeSignUnquant, SPLIT_CB_NB_LBR, 0.55),
	// 11 kbps medium bit-rate
	submode(-1, 0, 1, 0, lspUnquantLbr, pitchUnquant3tap, LTP_PARAMS_MED, splitCbShapeSignUnquant, SPLIT_CB_NB_MED, 0.45),
	// 15 kbps high bit-rate
	submode(-1, 0, 3, 0, lspUnquantNb, pitchUnquant3tap, LTP_PARAMS_NB, splitCbShapeSignUnquant, SPLIT_CB_NB, 0.25),
	// 18.2 kbps high bit-rate
	submode(-1, 0, 3, 0, lspUnquantNb, pitchUnquant3tap, LTP_PARAMS_NB, splitCbShapeSignUnquant, SPLIT_CB_SB, 0.15),
	// 24.6 kbps high bit-rate
	submode(-1, 0, 3, 1, lspUnquantNb, pitchUnquant3tap, LTP_PARAMS_NB, splitCbShapeSignUnquant, SPLIT_CB_NB, 0.05),
	// 3.95 kbps very low bit-rate
	submode(0, 1, 0, 0, lspUnquantLbr, forcedPitchUnquant, null, splitCbShapeSignUnquant, SPLIT_CB_NB_ULBR, 0.5),
];

const WB_SUBMODE1 = submode(0, 0, 1, 0, lspUnquantHigh, null, null, null, null, -1);
const WB_SUBMODES = [
	null,
	WB_SUBMODE1,
	submode(0, 0, 1, 0, lspUnquantHigh, null, null, splitCbShapeSignUnquant, SPLIT_CB_HIGH_LBR, -1),
	submode(0, 0, 1, 0, lspUnquantHigh, null, null, splitCbShapeSignUnquant, SPLIT_CB_HIGH, -1),
	submode(0, 0, 1, 1, lspUnquantHigh, null, null, splitCbShapeSignUnquant, SPLIT_CB_HIGH, -1),
	null, null, null,
];
const UWB_SUBMODES = [null, WB_SUBMODE1, null, null, null, null, null, null];

/** speex_modes: narrowband, wideband (narrowband below a 4-8 kHz band), ultra-wideband (wideband below an 8-16 kHz band). */
const SPEEX_MODES = [
	{
		modeID: 0, decode: nbDecode, frameSize: NB_FRAME_SIZE, subframeSize: NB_SUBFRAME_SIZE, lpcSize: NB_ORDER,
		foldingGain: 0, submodes: NB_SUBMODES, defaultSubmode: 5,
	},
	{
		modeID: 1, decode: sbDecode, frameSize: NB_FRAME_SIZE, subframeSize: NB_SUBFRAME_SIZE, lpcSize: 8,
		foldingGain: Math.fround(0.9), submodes: WB_SUBMODES, defaultSubmode: 3,
	},
	{
		modeID: 2, decode: sbDecode, frameSize: 320, subframeSize: 80, lpcSize: 8,
		foldingGain: Math.fround(0.7), submodes: UWB_SUBMODES, defaultSubmode: 1,
	},
];

// Scratch arrays of the decode, which runs to the end synchronously (the C locals).
const NB_INNOV = new Float32Array(NB_SUBFRAME_SIZE);
const NB_INNOV2 = new Float32Array(NB_SUBFRAME_SIZE);
const NB_EXC32 = new Float32Array(NB_SUBFRAME_SIZE);
const NB_INTERP_QLSP = new Float32Array(NB_ORDER);
const NB_QLSP = new Float32Array(NB_ORDER);
const NB_AK = new Float32Array(NB_ORDER);
const NB_LPC = new Float32Array(NB_ORDER);
const NB_PITCH_GAIN = new Float32Array(3);
const PITCH_GAIN = new Float32Array(3);
const SB_LOW_PI_GAIN = new Float32Array(NB_NB_SUBFRAMES);
const SB_LOW_EXC_RMS = new Float32Array(NB_NB_SUBFRAMES);
const SB_INTERP_QLSP = new Float32Array(NB_ORDER);
const SB_QLSP = new Float32Array(NB_ORDER);
const SB_AK = new Float32Array(NB_ORDER);
const SB_EXC = new Float32Array(80);
const SB_INNOV2 = new Float32Array(80);
const QMF_XX1 = new Float32Array(352);
const QMF_XX2 = new Float32Array(352);
const SPLIT_SIGNS = new Int32Array(10);
const SPLIT_IND = new Int32Array(10);
const INTERP_CORR = new Float32Array(4 * 7);
const MULTICOMB_IEXC = new Float32Array(4 * NB_SUBFRAME_SIZE);
const LSP_WP = new Float32Array(4 * NB_ORDER + 2);
const LSP_X_FREQ = new Float32Array(NB_ORDER);
