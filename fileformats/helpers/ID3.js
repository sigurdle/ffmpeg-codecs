import * as io from "@sigurd/core/io.js";
import {fillSoundTag, fillTrack, genreName, id3Genres} from "./soundTags.js";

/*
 * ID3 tags, the text of an MP3 file, into a reader's flat `meta`: title, creator, copyright and description, the keys of
 * every other audio reader, which the one merge turns into doc.metadata; and album, track, genre and date (soundTags.js), which are
 * columns only. Each read fills only what `meta` lacks, so the tag read first wins field by field.
 *
 * ID3v2 follows FFmpeg's libavformat/id3v2.c, with its answer to files whose ID3v2.4 frame sizes are not syncsafe. Three
 * departures:
 *   - A frame compressed with zlib is skipped; FFmpeg inflates it. No sample holds one.
 *   - ID3v2.3's compression and encryption flags are its own bits (0x80, 0x40), as in the spec and mutagen: FFmpeg tests
 *     ID3v2.4's bits there.
 *   - A frame ending exactly at the tag's end is a frame: FFmpeg looks for a next id in the audio, and stops.
 * An attached picture (APIC, ID3v2.2's PIC) is returned as its place in the file, not read: the front cover, else the first.
 * A COMM frame with a description is a program's own data (iTunes' iTunNORM), not the comment: FFmpeg files it apart too.
 * A TXXX frame named "comment" is one: FFmpeg writes its own comments that way.
 */

const FLAG_UNSYNCHRONIZED = 0x80;
const FLAG_V22_COMPRESSED = 0x40;
const FLAG_EXTENDED_HEADER = 0x40;

const FRAME_V23_COMPRESSED_OR_ENCRYPTED = 0x00C0;
const FRAME_V24_COMPRESSED_OR_ENCRYPTED = 0x000C;
const FRAME_V24_UNSYNCHRONIZED = 0x0002;
const FRAME_V24_DATA_LENGTH = 0x0001;

const FRAME_HEADER_V22_BYTES = 6;
const FRAME_HEADER_BYTES = 10;
const FRAME_FLAGS_BYTES = 2;
const DATA_LENGTH_BYTES = 4;
const EXTENDED_SIZE_BYTES = 4;
// A comment's text encoding and language, before its description.
const COMMENT_DESCRIPTION_OFFSET = 1 + 3;

// ID3v2.2's picture type stands behind the encoding and a three-letter format; a MIME type ending in a NUL takes its place later.
const PICTURE_TYPE_OFFSET_V22 = 1 + 3;
const PICTURE_FRONT_COVER = 3;
// Where a picture's own bytes start is looked for: past its MIME type and description.
const PICTURE_HEAD_BYTES = 1024;

const ENCODING_UTF16_BOM = 1;
const ENCODING_UTF16_BE = 2;
/** The decoder of each ID3v2 text encoding, by its number. */
const ENCODING_LABELS = ["latin1", "utf-16be", "utf-16be", "utf-8"];
const ENCODING_LATIN1 = 0;
const BOM_BIG_ENDIAN = 0xFEFF;
const BOM_LITTLE_ENDIAN = 0xFFFE;

/** The text frames `meta` holds. ID3v2.2's ids have three letters; they end in a space here. */
const TEXT_FRAMES = new Map([
	[FOURCC("TIT2"), "title"],
	[FOURCC("TT2 "), "title"],
	[FOURCC("TPE1"), "creator"],
	[FOURCC("TP1 "), "creator"],
	[FOURCC("TCOP"), "copyright"],
	[FOURCC("TCR "), "copyright"],
]);
/** The text frames of soundTags.js: album and track. */
const SOUND_FRAMES = new Map([
	[FOURCC("TALB"), "album"],
	[FOURCC("TAL "), "album"],
	[FOURCC("TRCK"), "track"],
	[FOURCC("TRK "), "track"],
]);
const GENRE_FRAMES = [FOURCC("TCON"), FOURCC("TCO ")];
/** The frames a date comes from. A date is told at the end of the tag: the recording's, else the release's, else the year and its day (DDMM). */
const DATE_FRAMES = new Map([
	[FOURCC("TDRC"), "recorded"],
	[FOURCC("TDRL"), "released"],
	[FOURCC("TYER"), "year"],
	[FOURCC("TYE "), "year"],
	[FOURCC("TDAT"), "dayMonth"],
	[FOURCC("TDA "), "dayMonth"],
]);
const COMMENT_FRAMES = [FOURCC("COMM"), FOURCC("COM ")];
const PICTURE_FRAMES = [FOURCC("APIC"), FOURCC("PIC ")];
const USER_TEXT_FRAMES = [FOURCC("TXXX"), FOURCC("TXX ")];

export const ID3V2_HEADER_BYTES = 10;
const ID3V2_FOOTER_FLAG = 0x10;
export const ID3V1_BYTES = 128;

/** The fields of an ID3v1 tag: [meta key, first byte, past-last byte]. */
const ID3V1_FIELDS = [["title", 3, 33], ["creator", 33, 63], ["description", 97, 127]];
const ID3V1_SOUND_FIELDS = [["album", 63, 93], ["releaseDate", 93, 97]];
// ID3v1.1: a 0 here says that the next byte is the track.
const ID3V1_TRACK_MARK = 125;
const ID3V1_GENRE = 127;

/**
 * The NUL-ended string at `start` of a frame's `bytes`, as FFmpeg's decode_str reads it.
 *
 * @returns {{text: string, end: number}|null} `end` is where the next string starts; null when it cannot be read
 */
function readString(bytes, start, encoding)
{
	let label = ENCODING_LABELS[encoding];
	if (!label) {
		return null;
	}
	let first = start;
	if (encoding === ENCODING_UTF16_BOM) {
		const bom = (bytes[first] << 8) | bytes[first + 1];
		if (bom === 0) {
			return {text: "", end: first + 2};
		}
		if (bom !== BOM_BIG_ENDIAN && bom !== BOM_LITTLE_ENDIAN) {
			return null;
		}
		label = bom === BOM_LITTLE_ENDIAN ? "utf-16le" : label;
		first += 2;
	}
	const wide = encoding === ENCODING_UTF16_BOM || encoding === ENCODING_UTF16_BE;
	let stop = first;
	while (stop < bytes.length && (bytes[stop] || (wide && bytes[stop + 1]))) {
		stop += wide ? 2 : 1;
	}
	return {text: new TextDecoder(label).decode(bytes.subarray(first, stop)).trim(), end: stop + (wide ? 2 : 1)};
}

/** The strings of a genre frame, with a NUL between them, as one text. */
function readGenres(body, encoding)
{
	const names = [];
	let string;
	for (let at = 1; at < body.length && (string = readString(body, at, encoding)); at = string.end) {
		names.push(...id3Genres(string.text));
	}
	return [...new Set(names)].join("; ");
}

/** The date of a tag from the texts of its DATE_FRAMES. */
function dateOf({recorded, released, year, dayMonth})
{
	const hasDay = /^\d{4}$/.test(year ?? "") && /^\d{4}$/.test(dayMonth ?? "");
	return recorded || released || (hasDay ? year + "-" + dayMonth.slice(2) + "-" + dayMonth.slice(0, 2) : year) || "";
}

/** Whether readFrame takes frame `id`. */
function isTextFrame(id)
{
	return TEXT_FRAMES.has(id) || SOUND_FRAMES.has(id) || DATE_FRAMES.has(id) || GENRE_FRAMES.includes(id)
		|| COMMENT_FRAMES.includes(id) || USER_TEXT_FRAMES.includes(id);
}

/** Frame `id`'s text, into `meta`; that of a date frame into `dates`, by its name in DATE_FRAMES. */
function readFrame(id, body, meta, dates)
{
	const encoding = body[0];
	const field = TEXT_FRAMES.get(id);
	if (field) {
		const value = readString(body, 1, encoding);
		if (value?.text) {
			meta[field] ??= value.text;
		}
		return;
	}
	if (GENRE_FRAMES.includes(id)) {
		fillSoundTag(meta, "genre", readGenres(body, encoding));
		return;
	}
	if (DATE_FRAMES.has(id)) {
		dates[DATE_FRAMES.get(id)] ??= readString(body, 1, encoding)?.text;
		return;
	}
	if (SOUND_FRAMES.has(id)) {
		fillSoundTag(meta, SOUND_FRAMES.get(id), readString(body, 1, encoding)?.text ?? "");
		return;
	}
	const isComment = COMMENT_FRAMES.includes(id);
	const description = readString(body, isComment ? COMMENT_DESCRIPTION_OFFSET : 1, encoding);
	if (description && (isComment ? !description.text : description.text.toLowerCase() === "comment")) {
		const value = readString(body, description.end, encoding);
		if (value?.text) {
			meta.description ??= value.text;
		}
	}
}

/** A picture frame's type and the byte of `body` its image starts at; null when it holds none. */
function locatePicture(body, version, unsynchronized)
{
	const head = unsynchronized ? withoutUnsynchronization(body.subarray(0, PICTURE_HEAD_BYTES)) : body.subarray(0, PICTURE_HEAD_BYTES);
	const at = version === 2 ? PICTURE_TYPE_OFFSET_V22 : head.indexOf(0, 1) + 1;
	const description = at > 0 && at < head.length ? readString(head, at + 1, head[0]) : null;
	if (!description || description.end >= head.length) {
		return null;
	}
	let start = description.end;
	if (unsynchronized) {
		// Back to the stored bytes: one more for each 0 that was taken out before it.
		for (let i = 0; i < start; ++i) {
			if (body[i] === 0xFF && body[i + 1] === 0) {
				++start;
				++i;
			}
		}
	}
	return {type: head[at], start};
}

/** The bytes with the 0 that follows each 0xFF gone. */
export function withoutUnsynchronization(bytes)
{
	const out = new Uint8Array(bytes.length);
	let length = 0;
	for (let i = 0; i < bytes.length; ++i) {
		out[length++] = bytes[i];
		if (bytes[i] === 0xFF && bytes[i + 1] === 0) {
			++i;
		}
	}
	return out.subarray(0, length);
}

/** Whether a frame, or the padding after the last, can start at `at`: FFmpeg's check_tag. */
function isFrameStart(bytes, at)
{
	if (at === bytes.length) {
		return true;
	}
	if (at + 4 > bytes.length) {
		return false;
	}
	const id = bytes.subarray(at, at + 4);
	return id.every((byte) => byte === 0)
		|| id.every((byte) => (byte >= 0x41 && byte <= 0x5A) || (byte >= 0x30 && byte <= 0x39));
}

/** The four 7-bit groups of a syncsafe size, as a number. */
function syncsafeValue(size)
{
	return (size & 0x7F) + ((size & 0x7F00) >> 1) + ((size & 0x7F0000) >> 2) + ((size & 0x7F000000) >>> 3);
}

/**
 * An ID3v2.4 frame's size, at the stream's position. Some writers put ID3v2.3's plain size there: the size under which a
 * frame follows is the true one. Negative when neither gives one.
 */
function readFrameSizeV24(stream, bytes, bytesLeft)
{
	const size = stream.readUint32BE();
	if (size <= 0x7F) {
		return size;
	}
	const syncsafe = syncsafeValue(size);
	if (size >= bytesLeft) {
		return syncsafe;
	}
	const data = stream.filePos + FRAME_FLAGS_BYTES;
	if (isFrameStart(bytes, data + syncsafe)) {
		return syncsafe;
	}
	return isFrameStart(bytes, data + size) ? size : -1;
}

/** Whether `header`, the first ID3V2_HEADER_BYTES of a tag or fewer at a file's end, opens an ID3v2 tag. */
export function isID3v2(header)
{
	return header.length === ID3V2_HEADER_BYTES && header[0] === 0x49 && header[1] === 0x44 && header[2] === 0x33;
}

/** The bytes between an ID3v2 tag's `header` and its footer, if it has one. */
export function id3v2BodyBytes(header)
{
	return (header[6] & 0x7F) << 21 | (header[7] & 0x7F) << 14 | (header[8] & 0x7F) << 7 | (header[9] & 0x7F);
}

/** The bytes of a whole ID3v2 tag, from its `header`. */
export function id3v2TagBytes(header)
{
	return ID3V2_HEADER_BYTES + id3v2BodyBytes(header) + (header[5] & ID3V2_FOOTER_FLAG ? ID3V2_HEADER_BYTES : 0);
}

/** Whether an ID3v1 tag stands at `at` of `bytes`. */
export function isID3v1(bytes, at)
{
	return at >= 0 && bytes[at] === 0x54 && bytes[at + 1] === 0x41 && bytes[at + 2] === 0x47;
}

/**
 * The text of one ID3v2 tag, into `meta`, and where its picture stands.
 *
 * @param {Uint8Array} header the tag's 10 bytes of header
 * @param {Uint8Array} bytes what its header's size covers
 * @param {Object} meta
 * @param {number} fileOffset where `bytes` stand in the file
 * @returns {{offset: number, size: number, unsynchronized: boolean}|null} the picture (coverArt.js), null for none
 */
export function readID3v2(header, bytes, meta, fileOffset)
{
	let cover = null;
	let coverType = -1;
	const dates = {recorded: undefined, released: undefined, year: undefined, dayMonth: undefined};
	const version = header[3];
	const flags = header[5];
	if (version < 2 || version > 4 || (version === 2 && flags & FLAG_V22_COMPRESSED)) {
		return null;
	}

	const stream = new io.Stream(bytes);
	if (version > 2 && flags & FLAG_EXTENDED_HEADER && bytes.length >= EXTENDED_SIZE_BYTES) {
		const size = syncsafeValue(stream.readUint32BE());
		const rest = version === 4 ? size - EXTENDED_SIZE_BYTES : size;
		if (rest < 0) {
			return null;
		}
		stream.filePos += rest;
	}

	const headerBytes = version === 2 ? FRAME_HEADER_V22_BYTES : FRAME_HEADER_BYTES;
	// Padding fills what is left: a frame's id never starts with a 0.
	while (stream.filePos + headerBytes <= bytes.length && bytes[stream.filePos] !== 0) {
		const frameStart = stream.filePos;
		let id;
		let size;
		let frameFlags = 0;
		if (version === 2) {
			id = ((stream.readUint16BE() << 16) | (stream.readUint8() << 8) | 0x20) >>> 0;
			size = (stream.readUint16BE() << 8) | stream.readUint8();
		} else {
			id = stream.readFourcc();
			size = version === 3 ? stream.readUint32BE() : readFrameSizeV24(stream, bytes, bytes.length - frameStart);
			frameFlags = stream.readUint16BE();
		}
		const data = stream.filePos;
		if (size < 0 || data + size > bytes.length) {
			break;
		}
		stream.filePos = data + size;

		const hidden = version === 3 ? FRAME_V23_COMPRESSED_OR_ENCRYPTED : FRAME_V24_COMPRESSED_OR_ENCRYPTED;
		const isPicture = PICTURE_FRAMES.includes(id);
		if (size && !(frameFlags & hidden) && (isPicture || isTextFrame(id))) {
			const v24Flags = version === 4 ? frameFlags : 0;
			const bodyStart = data + (v24Flags & FRAME_V24_DATA_LENGTH ? DATA_LENGTH_BYTES : 0);
			const body = bytes.subarray(bodyStart, data + size);
			const unsynchronized = (flags & FLAG_UNSYNCHRONIZED) !== 0 || (v24Flags & FRAME_V24_UNSYNCHRONIZED) !== 0;
			if (!isPicture) {
				readFrame(id, unsynchronized ? withoutUnsynchronization(body) : body, meta, dates);
			} else if (coverType !== PICTURE_FRONT_COVER) {
				const picture = locatePicture(body, version, unsynchronized);
				if (picture && (!cover || picture.type === PICTURE_FRONT_COVER)) {
					cover = {offset: fileOffset + bodyStart + picture.start, size: body.length - picture.start, unsynchronized};
					coverType = picture.type;
				}
			}
		}
	}
	fillSoundTag(meta, "releaseDate", dateOf(dates));
	return cover;
}

/** The text of an ID3v1 tag's 128 bytes, into `meta`. */
export function readID3v1(bytes, meta)
{
	for (const [field, start, end] of ID3V1_FIELDS) {
		const {text} = readString(bytes.subarray(start, end), 0, ENCODING_LATIN1);
		if (text) {
			meta[field] ??= text;
		}
	}
	for (const [field, start, end] of ID3V1_SOUND_FIELDS) {
		fillSoundTag(meta, field, readString(bytes.subarray(start, end), 0, ENCODING_LATIN1).text);
	}
	if (bytes[ID3V1_TRACK_MARK] === 0) {
		fillTrack(meta, bytes[ID3V1_TRACK_MARK + 1], 0);
	}
	fillSoundTag(meta, "genre", genreName(bytes[ID3V1_GENRE]));
}
