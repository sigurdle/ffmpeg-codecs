/*
 * RealMedia (.rm, .rmvb, "RMF") and RealAudio (.ra, ".ra\xfd" versions 3, 4 and 5): the headers, the packets of each stream,
 * and the whole codec frames a decoder takes -- a RealVideo picture assembled from its slices, a RealAudio frame taken out of
 * its interleaved block. It decodes nothing. The format as read, field by field, is fileformats/docs/REALMEDIA.md.
 *
 * A port of FFmpeg's libavformat/rmdec.c (release/8.1), with its tables from rm.c and the sipr nibble swap from rmsipr.c:
 * rm_read_header and ff_rm_read_mdpr_codecdata, rm_read_audio_stream_info, rm_read_multi, rm_read_index,
 * rm_assemble_video_frame, ff_rm_parse_packet and ff_rm_retrieve_cache, ff_rm_reorder_sipr_data. The frames it gives are
 * the bytes of FFmpeg's packets, so a decoder ported from libavcodec takes them as they are.
 *
 * Copyright (c) 2000, 2001 Fabrice Bellard (rmdec.c); this port 2026 Sigurd Lerstad.
 *
 * This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or modify it under the
 * terms of the GNU Lesser General Public License as published by the Free Software Foundation; either version 2.1 of the
 * License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser
 * General Public License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.
 *
 * Departures from rmdec.c:
 *   - The data packets are walked by their length fields inside the DATA chunk, and on through its next-data-header link;
 *     rm_sync scans byte by byte for anything that looks like a version-0 packet header. A clean file reads the same.
 *   - A version-1 data packet (13-byte header) is read; rm_sync cannot sync on one and passes over it. None is in a sample.
 *   - A video packet the assembly cannot use ("Insufficient remaining len", "Impossibly sized packet", a slice past the
 *     picture's count) drops the rest of that packet; rmdec.c reads on in it as if it were a new sub-packet header.
 *   - An unfinished picture is dropped when the next begins, as rmdec.c does ("FIXME this should be output").
 *   - A bare .ra's dnet (AC-3) is read in whole frames of codedFrameSize x subPacketH bytes, rmdec.c's pieces are half that.
 *     The bytes are FFmpeg's (its AC-3 parser joins the halves); a half that is odd in length (deschien.ra, 139 bytes)
 *     could not be byte-swapped alone.
 */

import * as io from "@sigurd/core/io.js";
import {ChunkedFileReader} from "./ChunkedFileReader.js";

/** The headers and packets of one RealMedia or RealAudio file. `open` reads the headers; the packets are walked on first ask. */
export class RealMediaDemux
{
	constructor(file)
	{
		this.file = file;
		this.reader = new ChunkedFileReader(file);
		this.oldFormat = false;		// a bare ".ra\xfd" file: one audio stream and no packet headers
		this.version = 0;			// the RMF chunk version (0, or 2 for the 64-bit index offset), or the .ra version (3, 4, 5)
		this.streams = [];			// RealMediaStream, in MDPR order
		this.meta = {};				// title, creator, copyright, comment
		this.fileInfo = {};			// the logical-fileinfo properties, by the names the file gives them
		this.duration = 0;			// ms, PROP's
		this.preroll = 0;
		this.maxBitRate = 0;
		this.avgBitRate = 0;
		this.declaredPackets = 0;	// PROP's packet count
		this.flags = 0;				// PROP's flags: 1 save allowed, 2 perfect play, 4 live
		this.indexOffset = 0;
		this.dataOffset = 0;		// the DATA chunk, or for a .ra the first audio byte
		this.walked = false;
	}

	/** Reads the headers. False where the file is neither RMF nor .ra; throws on a header FFmpeg would refuse. */
	open()
	{
		const stream = new io.Stream(this.file, 0);
		stream.filePos = 0;
		if (this.file.size < 8) {
			return false;
		}
		stream.fillBuffer(8);
		const tag = stream.readFourcc();
		if (tag === TAG_RA) {
			this.oldFormat = true;
			const ra = new RealMediaStream();
			stream.fillBuffer(Math.min(OLD_HEADER_BYTES, this.file.size - stream.filePos));
			readAudioStreamInfo(stream, ra, true, this.meta);
			this.version = ra.raVersion;
			this.dataOffset = stream.filePos;
			this.streams.push(ra);
			return true;
		}
		if (tag !== TAG_RMF && tag !== TAG_RMP) {
			return false;
		}
		const headerSize = stream.readUint32();
		let pos = headerSize;
		for (;;) {
			if (pos + 10 > this.file.size) {
				throw new Error("This RealMedia file ends before its DATA chunk.");
			}
			stream.filePos = pos;
			stream.fillBuffer(10);
			const chunk = stream.readFourcc();
			const size = stream.readUint32();
			const version = stream.readUint16();
			if ((size < 10 && chunk !== TAG_DATA) || (version !== 0 && version !== 2)) {
				throw new Error(`This RealMedia file has a bad ${io.fourccToString(chunk)} chunk (size ${size}, version ${version}).`);
			}
			if (chunk === TAG_DATA) {
				this.dataOffset = pos;
				break;
			}
			stream.fillBuffer(Math.min(size - 10, this.file.size - stream.filePos));
			if (chunk === TAG_PROP) {
				this.version = version;
				this.maxBitRate = stream.readUint32();
				this.avgBitRate = stream.readUint32();
				stream.readUint32();	// max packet size
				stream.readUint32();	// avg packet size
				this.declaredPackets = stream.readUint32();
				this.duration = stream.readUint32();
				this.preroll = stream.readUint32();
				this.indexOffset = version === 0 ? stream.readUint32() : Number(stream.readUint64());
				stream.readUint32();	// data offset: the walk finds DATA itself
				stream.readUint16();	// stream count
				this.flags = stream.readUint16();
			} else if (chunk === TAG_CONT) {
				readMetadata(stream, true, this.meta);
			} else if (chunk === TAG_MDPR) {
				this.readMediaProperties(stream);
			}
			pos += size;
		}
		if (this.indexOffset) {
			this.readIndex(this.indexOffset);
		}
		return true;
	}

	/** An MDPR chunk: one stream, or none for logical-fileinfo, or several for an MLTI. */
	readMediaProperties(stream)
	{
		const st = new RealMediaStream();
		st.number = stream.readUint16();
		st.maxBitRate = stream.readUint32();
		st.avgBitRate = stream.readUint32();
		st.maxPacketSize = stream.readUint32();
		st.avgPacketSize = stream.readUint32();
		st.startTime = stream.readUint32();
		st.preroll = stream.readUint32();
		st.duration = stream.readUint32();
		st.description = readString(stream, stream.readUint8());
		st.mime = readString(stream, stream.readUint8());
		const size = stream.readUint32();
		if (size === 0) {
			this.streams.push(st);
			return;
		}
		const start = stream.pos;
		if (stream.getFourcc(start) === TAG_MLTI) {
			stream.skipBytes(4);
			const count = stream.readUint16();
			stream.skipBytes(2 * count);	// the rule-to-MDPR map
			const mdprCount = stream.readUint16();
			for (let i = 0; i < mdprCount; i++) {
				const sub = i === 0 ? st : st.cloneForMulti(i);
				const subSize = stream.readUint32();
				const subStart = stream.pos;
				this.readTypeSpecific(stream, sub, subSize, "");
				stream.pos = subStart + subSize;
			}
		} else {
			this.readTypeSpecific(stream, st, size, st.mime);
		}
		stream.pos = start + size;
	}

	/** The type-specific data of an MDPR (ff_rm_read_mdpr_codecdata): RealAudio, RealVideo, lossless, or the file's properties. */
	readTypeSpecific(stream, st, size, mime)
	{
		if (size === 0) {
			this.streams.push(st);
			return;
		}
		const start = stream.pos;
		const v = stream.getFourcc(start);
		if (v === TAG_RA) {
			stream.skipBytes(4);
			readAudioStreamInfo(stream, st, false, this.meta);
		} else if (v === TAG_LSD) {
			st.kind = KIND_AUDIO;
			st.fourcc = TAG_LSD;
			st.extradata = stream.readBufferView(size).slice();
		} else if (mime === "logical-fileinfo") {
			stream.skipBytes(4);	// the object's size
			readFileInfo(stream, this.fileInfo);
			return;		// not a stream: FFmpeg removes it
		} else {
			stream.skipBytes(4);
			if (stream.readFourcc() === TAG_VIDO) {
				st.fourcc = stream.readFourcc();
				if (CODEC_NAMES.has(st.fourcc)) {
					st.kind = KIND_VIDEO;
					st.width = stream.readUint16();
					st.height = stream.readUint16();
					stream.skipBytes(6);	// bits per sample, and 4 bytes always zero
					st.fps = stream.readUint32() / 0x10000;
					st.extradata = stream.readBufferView(size - (stream.pos - start)).slice();
				}
			}
		}
		this.streams.push(st);
	}

	/** The INDX chunks from `offset` on, each stream's entries into its `index`. */
	readIndex(offset)
	{
		const stream = new io.Stream(this.file, 0);
		let next = offset;
		while (next && next + 20 <= this.file.size) {
			stream.filePos = next;
			stream.fillBuffer(20);
			if (stream.readFourcc() !== TAG_INDX) {
				return;
			}
			stream.readUint32();	// size
			const version = stream.readUint16();
			if (version !== 0 && version !== 2) {
				return;
			}
			const count = stream.readUint32();
			const number = stream.readUint16();
			next = stream.readUint32();
			const entryBytes = version === 0 ? 14 : 18;
			const at = stream.filePos + (version === 2 ? 4 : 0);
			const st = this.streams.find((s) => s.id === number);
			if (st && (this.file.size - at) / entryBytes >= count) {
				stream.filePos = at;
				stream.fillBuffer(count * entryBytes);
				for (let n = 0; n < count; n++) {
					stream.readUint16();	// version
					const timestamp = stream.readUint32();
					const position = version === 0 ? stream.readUint32() : Number(stream.readUint64());
					const packetNumber = stream.readUint32();
					st.index.push({timestamp, position, packetNumber});
				}
			}
		}
	}

	/** Every data packet of the file, into its stream's `packets`, and from them the stream's frames. Once. */
	walk()
	{
		if (this.walked) {
			return;
		}
		this.walked = true;
		if (this.oldFormat) {
			this.walkOldFormat();
		} else {
			this.walkData();
		}
		for (const st of this.streams) {
			if (st.kind === KIND_VIDEO) {
				assembleVideoFrames(this.reader, st);
			} else if (st.kind === KIND_AUDIO) {
				collectAudioFrames(this.reader, st);
			}
		}
	}

	/** The DATA chunks' packets, by their length fields. */
	walkData()
	{
		const size = this.file.size;
		let chunk = this.dataOffset;
		const visited = new Set();
		while (chunk && chunk + 18 <= size && !visited.has(chunk)) {
			visited.add(chunk);
			const head = this.reader.read(chunk, 18);
			if (readU32(head, 0) !== TAG_DATA) {
				return;
			}
			const chunkSize = readU32(head, 4);
			const version = readU16(head, 8);
			const nextChunk = readU32(head, version === 2 ? 26 : 14);
			let pos = chunk + (version === 2 ? 30 : 18);
			// A chunk size of 0 or short of its own header means "to the end"; so does a live file's.
			const end = chunkSize > 18 ? Math.min(chunk + chunkSize, size) : size;
			while (pos + 12 <= end) {
				const ph = this.reader.read(pos, 13);
				const packetVersion = readU16(ph, 0);
				const length = readU16(ph, 2);
				if (packetVersion > 1 || length < 12) {
					break;
				}
				const headerBytes = packetVersion === 0 ? 12 : 13;
				const number = readU16(ph, 4);
				const timestamp = readU32(ph, 6);
				// Version 0: the low byte of the reserved/rule pair names the MLTI substream as (n + 1) << 1, then the flags.
				const multi = packetVersion === 0 ? Math.max((ph[10] >> 1) - 1, 0) << 16 : 0;
				const flags = packetVersion === 0 ? ph[11] : ph[12];
				const st = this.streams.find((s) => s.id === multi + number);
				if (pos + length > size) {
					// The file ends inside this packet. An audio one still counts, its missing bytes zeros (rmdec.c's
					// readfull): it can be the one that completes an interleaver block (fate-suite sipr/sipr_16k.rm).
					if (st?.kind === KIND_AUDIO && size - pos > headerBytes) {
						st.packets.push({offset: pos + headerBytes, length: size - pos - headerBytes, timestamp, flags});
					}
					break;
				}
				if (st) {
					st.packets.push({offset: pos + headerBytes, length: length - headerBytes, timestamp, flags});
				}
				pos += length;
			}
			chunk = nextChunk;
		}
	}

	/** A bare .ra: no packet headers, the audio read in fixed pieces to the end (rm_read_packet's old_format branch). */
	walkOldFormat()
	{
		const st = this.streams[0];
		// dnet reads whole AC-3 frames: a half frame is odd in length where the frame is (deschien.ra, 278 bytes), and its
		// 16-bit words would not swap within it.
		const len = !st.frameSize ? RAW_PACKET_SIZE :
			st.fourcc === FOURCC("dnet") ? st.codedFrameSize * st.subPacketH : st.codedFrameSize * st.subPacketH / 2;
		if (len <= 0) {
			return;
		}
		// Each read of rm_read_packet starts a block: the first piece of every block is flagged as a keyframe.
		const blockPieces = st.interleaver === DEINT_INT0 ? 1 : st.subPacketH;
		let n = 0;
		for (let pos = this.dataOffset; pos < this.file.size; pos += len, n++) {
			st.packets.push({offset: pos, length: Math.min(len, this.file.size - pos), timestamp: -1, flags: n % blockPieces === 0 ? 2 : 0});
		}
	}

	/** The stream's frame `index` as FFmpeg's packet bytes, null past the last. */
	frameData(st, index)
	{
		this.walk();
		const frame = st.frames[index];
		if (!frame) {
			return null;
		}
		return st.kind === KIND_VIDEO ? videoFrameBytes(this.reader, frame) : audioFrameBytes(this.reader, st, frame);
	}
}

/** One stream: what its MDPR (or the .ra header) declares, its packets and its frames. */
export class RealMediaStream
{
	constructor()
	{
		this.number = 0;		// the MDPR's stream number
		this.multi = 0;			// which MDPR of an MLTI (0 for the first, or a plain stream)
		this.kind = KIND_DATA;
		this.fourcc = 0;		// the codec's: FOURCC("RV40"), FOURCC("cook"), ...; lpcJ for a version 3 .ra; 0 for none
		this.description = "";
		this.mime = "";
		this.maxBitRate = 0;
		this.avgBitRate = 0;
		this.maxPacketSize = 0;
		this.avgPacketSize = 0;
		this.startTime = 0;
		this.preroll = 0;
		this.duration = 0;
		// Video
		this.width = 0;
		this.height = 0;
		this.fps = 0;
		// Audio
		this.raVersion = 0;
		this.flavor = 0;
		this.codedFrameSize = 0;
		this.subPacketH = 0;
		this.frameSize = 0;		// rmdec.c's audio_framesize: the bytes of one interleaved row
		this.subPacketSize = 0;
		this.blockAlign = 0;	// the bytes of one frame handed to the decoder
		this.sampleRate = 0;
		this.sampleBits = 0;
		this.channels = 0;
		this.interleaver = 0;	// DEINT_*
		this.bytesPerMinute = 0;
		// Both
		this.extradata = null;	// the codec's own data (RealVideo's, cook's, AAC's config), or null
		this.index = [];		// {timestamp, position, packetNumber} from INDX
		this.packets = [];		// {offset, length, timestamp, flags} of the payload, in file order
		this.frames = [];		// video {pieces, sliceOffsets, timestamp, keyframe, firstByte}; audio {offset, length, block, timestamp, keyframe}
	}

	/** The stream id the data packets name: the MDPR's number, with an MLTI's substream above bit 16. */
	get id()
	{
		return this.number + (this.multi << 16);
	}

	/** The `i`th substream of an MLTI MDPR: the MDPR's header, its own type-specific data to come. */
	cloneForMulti(i)
	{
		const st = new RealMediaStream();
		for (const key of ["number", "description", "mime", "maxBitRate", "avgBitRate", "maxPacketSize", "avgPacketSize", "startTime", "preroll", "duration"]) {
			st[key] = this[key];
		}
		st.multi = i;
		return st;
	}

	/** The codec's name as the user sees it: "RealVideo 4 (RV40)". */
	get codecName()
	{
		return CODEC_NAMES.get(this.fourcc) ?? (this.fourcc ? `RealMedia codec ${io.fourccToString(this.fourcc)}` : "an unknown RealMedia codec");
	}
}

/**
 * The ".ra\xfd" header (rm_read_audio_stream_info) from just past its tag. `readAll` is a bare .ra file's: the version 4 and 5
 * codec data is not there, and the metadata follows.
 */
function readAudioStreamInfo(stream, st, readAll, meta)
{
	st.kind = KIND_AUDIO;
	st.raVersion = stream.readUint16();
	if (st.raVersion === 3) {
		const headerSize = stream.readUint16();
		const start = stream.pos;
		stream.skipBytes(8);
		st.bytesPerMinute = stream.readUint16();
		stream.skipBytes(4);
		readMetadata(stream, false, meta);
		if (start + headerSize >= stream.pos + 2) {
			stream.readUint8();
			st.fourcc = readTag(stream);	// lpcJ
		}
		st.fourcc ||= FOURCC("lpcJ");
		stream.pos = Math.max(stream.pos, start + headerSize);
		st.sampleRate = 8000;
		st.channels = 1;
		st.interleaver = DEINT_INT0;
		return;
	}
	if (st.raVersion !== 4 && st.raVersion !== 5) {
		throw new Error(`RealAudio version ${st.raVersion} is not supported.`);
	}
	stream.skipBytes(2);	// unused
	stream.readUint32();	// ".ra4" or ".ra5"
	stream.readUint32();	// data size
	stream.readUint16();	// version 2
	stream.readUint32();	// header size
	st.flavor = stream.readUint16();
	st.codedFrameSize = stream.readUint32();
	stream.readUint32();
	st.bytesPerMinute = stream.readUint32();
	stream.readUint32();
	st.subPacketH = stream.readUint16();
	st.frameSize = stream.readUint16();
	st.subPacketSize = stream.readUint16();
	stream.readUint16();
	if (st.raVersion === 5) {
		stream.skipBytes(6);
	}
	st.sampleRate = stream.readUint16();
	stream.readUint16();
	st.sampleBits = stream.readUint16();
	st.channels = stream.readUint16();
	if (st.raVersion === 5) {
		st.interleaver = stream.readFourcc();
		st.fourcc = stream.readFourcc();
	} else {
		st.interleaver = readTag(stream);
		st.fourcc = readTag(stream);
	}

	st.blockAlign = st.frameSize;
	const codecDataLength = () => {
		stream.skipBytes(st.raVersion === 5 ? 4 : 3);
		return stream.readUint32();
	};
	if (st.fourcc === FOURCC("28_8")) {
		st.blockAlign = st.codedFrameSize;
	} else if (st.fourcc === FOURCC("cook") || st.fourcc === FOURCC("atrc") || st.fourcc === FOURCC("sipr")) {
		const length = readAll ? 0 : codecDataLength();
		if (st.fourcc === FOURCC("sipr")) {
			if (st.flavor > 3) {
				throw new Error(`This RealAudio sipr stream has a bad flavor ${st.flavor}.`);
			}
			st.blockAlign = SIPR_SUBPACKET_SIZE[st.flavor];
		} else {
			if (st.subPacketSize <= 0) {
				throw new Error("This RealAudio stream has no sub-packet size.");
			}
			st.blockAlign = st.subPacketSize;
		}
		st.extradata = length ? stream.readBufferView(length).slice() : null;
	} else if (st.fourcc === FOURCC("raac") || st.fourcc === FOURCC("racp")) {
		const length = codecDataLength();
		if (length >= 1) {
			stream.readUint8();		// the config's kind: 2 for an AudioSpecificConfig
			st.extradata = stream.readBufferView(length - 1).slice();
		}
	}
	checkInterleaver(st);
	if (readAll) {
		stream.skipBytes(3);
		readMetadata(stream, false, meta);
	}
}

/** The interleaver's parameters, refused where rmdec.c refuses them. */
function checkInterleaver(st)
{
	const h = st.subPacketH;
	const w = st.frameSize;
	if (st.interleaver === DEINT_INT4) {
		if (st.codedFrameSize > w || h <= 1 || st.codedFrameSize * h !== 2 * w) {
			throw new Error("This RealAudio stream's Int4 interleaver has parameters FFmpeg refuses too.");
		}
	} else if (st.interleaver === DEINT_GENR) {
		if (st.subPacketSize <= 0 || st.subPacketSize > w || w % st.subPacketSize) {
			throw new Error("This RealAudio stream's genr interleaver has parameters FFmpeg refuses too.");
		}
	} else if (st.interleaver !== DEINT_SIPR && st.interleaver !== DEINT_INT0 && st.interleaver !== DEINT_VBRS &&
		st.interleaver !== DEINT_VBRF) {
		throw new Error(`This RealAudio stream's interleaver ${io.fourccToString(st.interleaver)} is unknown.`);
	}
	if (isBlockInterleaver(st.interleaver) && (st.blockAlign <= 0 || w * h < st.blockAlign)) {
		throw new Error("This RealAudio stream's block size is bad.");
	}
}

/** Title, creator, copyright, comment: 16-bit lengths in CONT, 8-bit in a .ra header. */
function readMetadata(stream, wide, meta)
{
	for (const key of METADATA_KEYS) {
		const length = wide ? stream.readUint16() : stream.readUint8();
		if (length > 0) {
			meta[key] = readString(stream, length);
		}
	}
}

/** The logical-fileinfo MDPR's properties: each string one into `fileInfo` under its own name. */
function readFileInfo(stream, fileInfo)
{
	if (stream.readUint16() !== 0) {
		return;
	}
	const streamCount = stream.readUint16();
	stream.skipBytes(6 * streamCount);
	const ruleCount = stream.readUint16();
	stream.skipBytes(2 * ruleCount);
	const count = stream.readUint16();
	for (let i = 0; i < count; i++) {
		stream.readUint32();	// size
		if (stream.readUint16() !== 0) {
			return;
		}
		const name = readString(stream, stream.readUint8());
		const type = stream.readUint32();
		const length = stream.readUint16();
		if (type === 2) {
			fileInfo[name] = readString(stream, length);
		} else {
			stream.skipBytes(length);
		}
	}
}

/**
 * The stream's pictures from its packets (rm_assemble_video_frame). Each packet holds sub-packets, each with a header byte
 * whose top two bits say what follows: 0 a slice of a picture, 1 a whole picture, 2 the last slice of a picture, 3 a whole
 * picture among others in the packet.
 */
function assembleVideoFrames(reader, st)
{
	const frames = st.frames;
	let pic = null;			// the picture being assembled: {pieces, sliceOffsets, size, slices, picNum, timestamp, keyframe}
	let curPicNum = -1;
	for (const packet of st.packets) {
		const bytes = reader.read(packet.offset, packet.length).slice();
		let p = 0;
		let timestamp = packet.timestamp;
		let flags = packet.flags;
		while (p < bytes.length) {
			let len = bytes.length - p;
			const hdr = bytes[p++]; len--;
			const type = hdr >> 6;
			let seq = 0;
			let len2 = 0;
			let pos = 0;
			let picNum = 0;
			if (type !== 3) {
				seq = bytes[p++]; len--;
			}
			if (type !== 1) {
				[len2, p, len] = readNum(bytes, p, len);
				[pos, p, len] = readNum(bytes, p, len);
				picNum = bytes[p++]; len--;
			}
			if (len < 0) {
				break;
			}
			if (type & 1) {
				let frameLen = len;
				let frameTimestamp = timestamp;
				if (type === 3) {
					frameLen = len2;
					frameTimestamp = pos;
				}
				if (len < frameLen) {
					break;
				}
				frames.push({pieces: [{offset: packet.offset + p, length: frameLen}], sliceOffsets: [0], timestamp: frameTimestamp,
					keyframe: (flags & 2) !== 0, firstByte: reader.read(packet.offset + p, 1)[0] ?? 0});
				p += frameLen;
			} else {
				if ((seq & 0x7F) === 1 || curPicNum !== picNum) {
					if (len2 > reader.size - packet.offset) {
						break;
					}
					pic = {pieces: [], sliceOffsets: [], size: 0, total: len2, slices: ((hdr & 0x3F) << 1) + 1, timestamp,
						keyframe: (flags & 2) !== 0, firstByte: reader.read(packet.offset + p, 1)[0] ?? 0};
					curPicNum = picNum;
				}
				if (type === 2) {
					len = Math.min(len, pos);
				}
				if (!pic || pic.sliceOffsets.length >= pic.slices || pic.size + len > pic.total) {
					break;
				}
				pic.sliceOffsets.push(pic.size);
				pic.pieces.push({offset: packet.offset + p, length: len});
				pic.size += len;
				p += len;
				if (type === 2 || pic.size === pic.total) {
					frames.push({pieces: pic.pieces, sliceOffsets: pic.sliceOffsets, timestamp: pic.timestamp, keyframe: pic.keyframe,
						firstByte: pic.firstByte});
					pic = null;
				}
			}
			// What follows in the packet is a sub-packet of its own, with no timestamp of the packet's.
			timestamp = -1;
			flags = 0;
		}
	}
}

/** rmdec.c's get_num: 2 bytes, or 4 where the top bits of the first two do not say "short". */
function readNum(bytes, p, len)
{
	const n = ((bytes[p] << 8) | bytes[p + 1]) & 0x7FFF;
	if (n >= 0x4000) {
		return [n - 0x4000, p + 2, len - 2];
	}
	const n1 = (bytes[p + 2] << 8) | bytes[p + 3];
	return [(n << 16) | n1, p + 4, len - 4];
}

/**
 * A picture as FFmpeg's packet: the slice count less one, then per slice a little-endian 1 and the slice's offset, then the
 * slices one after another.
 */
function videoFrameBytes(reader, frame)
{
	const slices = frame.sliceOffsets.length;
	let size = 0;
	for (const piece of frame.pieces) {
		size += piece.length;
	}
	const out = new Uint8Array(1 + 8 * slices + size);
	const view = new DataView(out.buffer);
	out[0] = slices - 1;
	for (let i = 0; i < slices; i++) {
		view.setUint32(1 + 8 * i, 1, true);
		view.setUint32(5 + 8 * i, frame.sliceOffsets[i], true);
	}
	let p = 1 + 8 * slices;
	for (const piece of frame.pieces) {
		out.set(reader.read(piece.offset, piece.length), p);
		p += piece.length;
	}
	return out;
}

/**
 * The stream's audio frames from its packets (ff_rm_parse_packet, ff_rm_retrieve_cache). Int4, genr and sipr fill a block of
 * subPacketH packets, read back in frames of blockAlign bytes; vbrs and vbrf packets hold a count of frames and their
 * lengths; anything else is a frame a packet. A block whose packets hold less than its rows is left out, but for the last
 * packet of a file cut short: a frame there is only for bytes there are.
 */
function collectAudioFrames(reader, st)
{
	const frames = st.frames;
	if (isBlockInterleaver(st.interleaver)) {
		const h = st.subPacketH;
		const perBlock = h * st.frameSize / st.blockAlign;
		let rows = [];
		let blockTimestamp = -1;
		st.blocks = [];
		for (const packet of st.packets) {
			if (packet.flags & 2) {
				rows = [];
			}
			if (rows.length === 0) {
				blockTimestamp = packet.timestamp;
			}
			rows.push(packet);
			if (rows.length < h) {
				continue;
			}
			const held = rows.reduce((sum, row) => sum + row.length, 0);
			if (held < (packet === st.packets.at(-1) ? h - 1 : h) * st.frameSize || held === 0) {
				rows = [];
				continue;
			}
			const block = st.blocks.length;
			st.blocks.push(rows);
			for (let k = 0; k < perBlock; k++) {
				frames.push({offset: k * st.blockAlign, length: st.blockAlign, block, timestamp: k === 0 ? blockTimestamp : -1,
					keyframe: k === 0 && blockTimestamp !== -1});
			}
			rows = [];
		}
	} else if (st.interleaver === DEINT_VBRS || st.interleaver === DEINT_VBRF) {
		for (const packet of st.packets) {
			const bytes = reader.read(packet.offset, Math.min(packet.length, 2 + 2 * 15));
			const count = (readU16(bytes, 0) & 0xF0) >> 4;
			let p = packet.offset + 2 + 2 * count;
			for (let x = 0; x < count; x++) {
				const length = readU16(bytes, 2 + 2 * x);
				frames.push({offset: p, length, block: -1, timestamp: x === 0 ? packet.timestamp : -1, keyframe: x === 0});
				p += length;
			}
		}
	} else {
		for (const packet of st.packets) {
			frames.push({offset: packet.offset, length: packet.length, block: -1, timestamp: packet.timestamp,
				keyframe: (packet.flags & 2) !== 0});
		}
	}
}

/** An audio frame's bytes: from its block, deinterleaved once and kept while frames of it are asked for, or from the file. */
function audioFrameBytes(reader, st, frame)
{
	if (frame.block < 0) {
		const bytes = reader.read(frame.offset, Math.min(frame.length, reader.size - frame.offset)).slice();
		if (st.fourcc === FOURCC("dnet")) {		// AC-3 with its 16-bit words byte-swapped
			for (let j = 0; j + 1 < bytes.length; j += 2) {
				const t = bytes[j]; bytes[j] = bytes[j + 1]; bytes[j + 1] = t;
			}
		}
		return bytes;
	}
	if (st.cachedBlock !== frame.block) {
		st.cachedBlockBytes = deinterleaveBlock(reader, st, st.blocks[frame.block]);
		st.cachedBlock = frame.block;
	}
	return st.cachedBlockBytes.slice(frame.offset, frame.offset + frame.length);
}

/** One block of an Int4, genr or sipr stream, its packets `rows` put back in order. A packet cut short reads as zeros. */
function deinterleaveBlock(reader, st, rows)
{
	const h = st.subPacketH;
	const w = st.frameSize;
	const cfs = st.codedFrameSize;
	const sps = st.subPacketSize;
	const out = new Uint8Array(h * w);
	rows.forEach((packet, y) => {
		const data = new Uint8Array(packet.length < w ? Math.max(w, cfs * h / 2) : packet.length);
		data.set(reader.read(packet.offset, Math.min(packet.length, reader.size - packet.offset)));
		if (st.interleaver === DEINT_INT4) {
			for (let x = 0; x < h / 2; x++) {
				out.set(data.subarray(x * cfs, (x + 1) * cfs), x * 2 * w + y * cfs);
			}
		} else if (st.interleaver === DEINT_GENR) {
			for (let x = 0; x < w / sps; x++) {
				out.set(data.subarray(x * sps, (x + 1) * sps), sps * (h * x + ((h + 1) >> 1) * (y & 1) + (y >> 1)));
			}
		} else {
			out.set(data.subarray(0, w), y * w);
		}
	});
	if (st.interleaver === DEINT_SIPR) {
		reorderSiprData(out, h, w);
	}
	return out;
}

/** rmsipr.c's ff_rm_reorder_sipr_data: 38 pairs of nibble runs swapped. */
function reorderSiprData(buf, subPacketH, frameSize)
{
	const bs = Math.trunc(subPacketH * frameSize * 2 / 96);	// nibbles per run
	for (const [a, b] of SIPR_SWAPS) {
		let i = bs * a;
		let o = bs * b;
		for (let j = 0; j < bs; j++, i++, o++) {
			const x = (buf[i >> 1] >> (4 * (i & 1))) & 0xF;
			const y = (buf[o >> 1] >> (4 * (o & 1))) & 0xF;
			buf[o >> 1] = (x << (4 * (o & 1))) | (buf[o >> 1] & (0xF << (4 * (1 - (o & 1)))));
			buf[i >> 1] = (y << (4 * (i & 1))) | (buf[i >> 1] & (0xF << (4 * (1 - (i & 1)))));
		}
	}
}

function isBlockInterleaver(id)
{
	return id === DEINT_INT4 || id === DEINT_GENR || id === DEINT_SIPR;
}

/** `length` bytes as text up to the first NUL; Windows-1252, as RealProducer wrote them. */
function readString(stream, length)
{
	if (length === 0) {
		return "";
	}
	const bytes = stream.readBufferView(length);
	const end = bytes.indexOf(0);
	return latin1.decode(end < 0 ? bytes : bytes.subarray(0, end));
}

/** A tag stored behind its length byte, as FOURCC gives it: a shorter one ends in zeros, 0 for none. */
function readTag(stream)
{
	const bytes = stream.readBufferView(stream.readUint8());
	return bytes.length ? ((bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3]) >>> 0 : 0;
}

function readU16(bytes, p)
{
	return (bytes[p] << 8) | bytes[p + 1];
}

function readU32(bytes, p)
{
	return ((bytes[p] << 24) | (bytes[p + 1] << 16) | (bytes[p + 2] << 8) | bytes[p + 3]) >>> 0;
}

const latin1 = new TextDecoder("windows-1252");

export const KIND_VIDEO = 0;
export const KIND_AUDIO = 1;
export const KIND_DATA = 2;
export const KIND_NAMES = ["video", "audio", "data"];

const TAG_RMF = FOURCC(".RMF");
const TAG_RMP = FOURCC(".RMP");
const TAG_RA = FOURCC(".ra\xfd");
const TAG_PROP = FOURCC("PROP");
const TAG_CONT = FOURCC("CONT");
const TAG_MDPR = FOURCC("MDPR");
const TAG_DATA = FOURCC("DATA");
const TAG_INDX = FOURCC("INDX");
const TAG_MLTI = FOURCC("MLTI");
const TAG_LSD = FOURCC("LSD:");
const TAG_VIDO = FOURCC("VIDO");

export const DEINT_INT0 = FOURCC("Int0");
export const DEINT_INT4 = FOURCC("Int4");
export const DEINT_GENR = FOURCC("genr");
export const DEINT_SIPR = FOURCC("sipr");
export const DEINT_VBRS = FOURCC("vbrs");
export const DEINT_VBRF = FOURCC("vbrf");

/** Bytes read for a bare .ra's header: the version 4 and 5 headers, and the four metadata strings of 255 bytes at most. */
const OLD_HEADER_BYTES = 2048;

/** rm_read_packet's piece of a version 3 .ra: 50 RealAudio 14.4 frames of 20 bytes. */
const RAW_PACKET_SIZE = 1000;

/** rm.c's ff_rm_metadata: the order of the CONT and .ra strings, by the names of `meta`. */
const METADATA_KEYS = ["title", "creator", "copyright", "comment"];

/** rmsipr.c's ff_sipr_subpk_size, by flavor. */
const SIPR_SUBPACKET_SIZE = [29, 19, 37, 20];

/** rmsipr.c's sipr_swaps. */
const SIPR_SWAPS = [
	[0, 63], [1, 22], [2, 44], [3, 90], [5, 81], [7, 31], [8, 86], [9, 58], [10, 36], [12, 68], [13, 39], [14, 73], [15, 53],
	[16, 69], [17, 57], [19, 88], [20, 34], [21, 71], [24, 46], [25, 94], [26, 54], [28, 75], [29, 50], [32, 70], [33, 92],
	[35, 74], [38, 85], [40, 56], [42, 87], [43, 65], [45, 59], [48, 79], [49, 93], [51, 89], [55, 95], [61, 76], [67, 83],
	[77, 80],
];

/** rm.c's ff_rm_codec_tags, by the names the user sees. */
export const CODEC_NAMES = new Map([
	[FOURCC("RV10"), "RealVideo 1 (RV10)"],
	[FOURCC("RV20"), "RealVideo 2 (RV20)"],
	[FOURCC("RVTR"), "RealVideo 2 (RVTR)"],
	[FOURCC("RV30"), "RealVideo 3 (RV30)"],
	[FOURCC("RV40"), "RealVideo 4 (RV40)"],
	[FOURCC("RV60"), "RealVideo 6 (RV60)"],
	[FOURCC("CLV1"), "Clear Video (CLV1)"],
	[FOURCC("dnet"), "RealAudio dnet (AC-3)"],
	[FOURCC("lpcJ"), "RealAudio 14.4 (lpcJ)"],
	[FOURCC("28_8"), "RealAudio 28.8 (28_8)"],
	[FOURCC("cook"), "RealAudio cook"],
	[FOURCC("atrc"), "RealAudio ATRAC3 (atrc)"],
	[FOURCC("sipr"), "RealAudio sipr"],
	[FOURCC("raac"), "RealAudio AAC (raac)"],
	[FOURCC("racp"), "RealAudio HE-AAC (racp)"],
	[FOURCC("LSD:"), "RealAudio Lossless (LSD:)"],
]);
