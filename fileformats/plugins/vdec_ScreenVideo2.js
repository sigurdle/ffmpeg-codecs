import {inflateSync} from "fflate";
import {unzlibInto} from "@sigurd/core/deflate.js";
import ScreenVideoDecoder from "./vdec_ScreenVideo.js";

// Screen Video 2 (FLV/SWF codec 6) -- SCREENV2VIDEOPACKET
//
// Ported from FFmpeg's libavcodec/flashsv.c (the flashsv2 decoder), LGPL-2.1 or later:
// Copyright (C) 2004 Alex Beregszaszi, (C) 2006 Benjamin Larsson; Daniel Verkamp, Konstantin Shishkov.
// Published as LGPL source at https://github.com/sigurdle/ffmpeg-codecs (tools/publish-ffmpeg-codecs.mjs).
//
// The v1 layout (a grid of blocks, bottom-left first, rows bottom-up, each block a UB[16] size and a zlib
// stream) with, per frame, a flags byte after the header (UB[6] reserved, IFrameImage, HasPaletteInfo) and,
// per coded block, a flags byte (UB[3] reserved, ColorDepth UB[2], HasDiffBlocks, ZlibPrimeCompressCurrent,
// ZlibPrimeCompressPrevious):
// - ColorDepth 0 is 24-bit BGR as in v1; 2 is the hybrid 15-bit RGB / 7-bit palette (a byte with the top bit
//   clear indexes the default palette, a big-endian UI16 with it set is 5:5:5 RGB).
// - HasDiffBlocks: UI8 start, UI8 height -- the block is the last keyframe's, with only `height` rows from
//   row `start` (counted from the bottom) coded.
// - ZlibPrimeCompressPrevious: the block's zlib stream continues one whose output was the last keyframe's
//   same block: a raw deflate stream with that output as its dictionary.
// The last keyframe is the container's: FLV's frame type; SWF's VideoFrame has none (screenVideo2StandsAlone).
//
// Left undecoded as FFmpeg leaves them (it asks for a sample): a frame with IFrameImage or HasPaletteInfo set
// (the frame is skipped) and a block with ZlibPrimeCompressCurrent (the frame stops there). A block's zlib error
// skips that block; FFmpeg tries inflateSync to resync first.
export default class ScreenVideo2Decoder extends ScreenVideoDecoder
{
	/** @param callbacks getFrameData(frameNumber), and isKeyframe(frameNumber): the container's keyframe flag */
	constructor(callbacks) {
		super(callbacks);

		this.keyImage = null;	// the frame after the last keyframe (RGBA, top-down): diff blocks start from it
		this.keyBlocks = [];	// per block index, the last keyframe's inflated block: the priming dictionary
		this.blockWidth = this.blockHeight = 0;	// the block size of the frame decoded last
	}

	parseFrame(frameNumber)
	{
		const bytes = this.callbacks.getFrameData(frameNumber);
		if (!bytes || bytes.length < 5) return;	// no frame (or too short for one): the picture stays
		const {imageWidth, imageHeight, blockWidth, blockHeight} = readHeader(bytes);

		if (this.width && (this.width !== imageWidth || this.height !== imageHeight)){
			throw new Error("ScreenVideo2: image size changed mid-stream");
		}
		this.width = imageWidth;
		this.height = imageHeight;

		this.frames[frameNumber] = {
			frameNumber,
			width: imageWidth,
			height: imageHeight,
			blockWidth,
			blockHeight,
			keyframe: this.callbacks.isKeyframe(frameNumber),
		};
	}

	_decodeFrame(frameNumber)
	{
		const bytes = this.callbacks.getFrameData(frameNumber);
		if (!bytes?.length) return;	// a frame id no VideoFrame tag carries: the picture stays
		if (bytes.length < 5) throw new Error("packet too short");
		const {imageWidth, imageHeight, blockWidth, blockHeight} = readHeader(bytes);
		if (imageWidth !== this.width || imageHeight !== this.height){
			throw new Error("frame size differs from the first frame");
		}
		const frameFlags = bytes[4];
		if (frameFlags & 2) throw new Error("IFrameImage is not decoded (FFmpeg has no sample either)");
		if (frameFlags & 1) throw new Error("a custom palette is not decoded (FFmpeg has no sample either)");

		const cols = Math.ceil(imageWidth / blockWidth);
		const rows = Math.ceil(imageHeight / blockHeight);
		// FFmpeg's check counts only the whole blocks
		if (Math.floor(imageWidth / blockWidth) * Math.floor(imageHeight / blockHeight) * 2 > bytes.length - 5){
			throw new Error("packet too short for its blocks");
		}

		if (!this.frame){
			this.frame = new Uint8Array(imageWidth * imageHeight * 4);
		}
		const maxBlockBytes = blockWidth * blockHeight * 3;
		if (!this.blockBuffer || this.blockBuffer.length < maxBlockBytes){
			this.blockBuffer = new Uint8Array(maxBlockBytes);
		}
		// A new block size drops the priming data, as FFmpeg does
		if (blockWidth !== this.blockWidth || blockHeight !== this.blockHeight){
			this.blockWidth = blockWidth;
			this.blockHeight = blockHeight;
			this.keyBlocks = new Array(cols * rows).fill(null);
		}
		const keyframe = !!this.frames[frameNumber]?.keyframe;
		if (keyframe){
			this.keyBlocks.fill(null);
		}

		let pos = 5;
		for (let row = 0; row < rows; ++row){	// bottom row of blocks first
			const yMin = row * blockHeight;		// distance from the bottom of the image
			const curHeight = Math.min(blockHeight, imageHeight - yMin);

			for (let col = 0; col < cols; ++col){
				const xMin = col * blockWidth;
				const curWidth = Math.min(blockWidth, imageWidth - xMin);

				// Past the end reads as size 0 (FFmpeg's bit reader returns zeros)
				let size = pos + 2 <= bytes.length ? (bytes[pos] << 8) | bytes[pos + 1] : 0;
				pos += 2;
				if (size > bytes.length - pos){
					throw new Error("block data runs past the packet");
				}

				let colorDepth = 0, hasDiff = false, primePrevious = false;
				let diffStart = 0, diffHeight = curHeight;
				if (size){
					const flags = bytes[pos++];
					colorDepth = (flags >> 3) & 3;
					hasDiff = (flags & 4) !== 0;
					const primeCurrent = (flags & 2) !== 0;
					primePrevious = (flags & 1) !== 0;

					if (colorDepth !== 0 && colorDepth !== 2){
						throw new Error("invalid color depth " + colorDepth);
					}
					if (hasDiff){
						if (size < 3) throw new Error("block too small for its diff rows");
						if (!this.keyImage) throw new Error("a diff block with no keyframe before it");
						diffStart = bytes[pos];
						diffHeight = bytes[pos + 1];
						pos += 2;
						if (diffStart + diffHeight > curHeight){
							throw new Error("diff rows " + diffStart + " + " + diffHeight + " past the block's " + curHeight);
						}
						size -= 2;
					}
					if (primeCurrent){
						throw new Error("ZlibPrimeCompressCurrent is not decoded (FFmpeg has no sample either)");
					}
					size--;	// the flags byte
				}

				if (hasDiff){
					copyBlock(this.keyImage, this.frame, imageWidth, imageHeight, xMin, yMin, curWidth, curHeight);
				}
				if (size){
					try {
						this.decodeBlock(bytes.subarray(pos, pos + size), row * cols + col, keyframe, colorDepth, primePrevious,
							xMin, yMin + diffStart, curWidth, diffHeight);
					} catch (e) {
						console.warn("ScreenVideo2: frame #" + frameNumber + " block " + col + "x" + row + " not decoded:", e?.message ?? e);
					}
					pos += size;
				}
			}
		}

		if (keyframe){
			this.keyImage ??= new Uint8Array(this.frame.length);
			this.keyImage.set(this.frame);
		}
	}

	/**
	 * Inflates one block's zlib data and writes its `height` rows, from `y` (counted from the bottom of the image),
	 * into the frame. A keyframe's inflated block is kept as the dictionary of later primed blocks.
	 */
	decodeBlock(zdata, blockIndex, keyframe, colorDepth, primePrevious, x, y, width, height)
	{
		const out = this.blockBuffer.subarray(0, this.blockWidth * this.blockHeight * 3);
		let raw;
		if (primePrevious){
			const dictionary = this.keyBlocks[blockIndex];
			if (!dictionary) throw new Error("no keyframe block to prime from");
			raw = inflateSync(zdata, {out, dictionary});	// libdeflate takes no dictionary
		} else {
			raw = out.subarray(0, unzlibInto(zdata, out));
		}
		if (keyframe){
			this.keyBlocks[blockIndex] = raw.slice();
		}

		const data = this.frame;
		const imageWidth = this.width;
		const imageHeight = this.height;
		if (colorDepth === 0){
			if (raw.length < width * 3 * height){
				throw new Error("inflated " + raw.length + " bytes, " + (width * 3 * height) + " needed");
			}
			let src = 0;
			for (let r = 0; r < height; ++r){
				// block row r counts from the bottom; the canvas is top-down
				let dst = ((imageHeight - 1 - (y + r)) * imageWidth + x) * 4;
				for (let i = 0; i < width; ++i){
					data[dst]     = raw[src + 2];	// R
					data[dst + 1] = raw[src + 1];	// G
					data[dst + 2] = raw[src];		// B
					data[dst + 3] = 255;
					src += 3;
					dst += 4;
				}
			}
			return;
		}

		// Hybrid 15-bit RGB / 7-bit palette: the pixels written before the data runs out stay, as FFmpeg's do
		const end = raw.length;
		let src = 0;
		for (let r = 0; r < height; ++r){
			let dst = ((imageHeight - 1 - (y + r)) * imageWidth + x) * 4;
			for (let i = 0; i < width; ++i){
				if (src >= end) throw new Error("hybrid block data ends early");
				const b0 = raw[src];
				if (b0 & 0x80){
					if (src + 2 > end) throw new Error("hybrid block data ends early");
					const c = ((b0 & 0x7F) << 8) | raw[src + 1];
					const red = c >> 10, green = (c >> 5) & 0x1F, blue = c & 0x1F;
					data[dst]     = (red << 3) | (red >> 2);
					data[dst + 1] = (green << 3) | (green >> 2);
					data[dst + 2] = (blue << 3) | (blue >> 2);
					src += 2;
				} else {
					const c = DEFAULT_PALETTE[b0];
					data[dst]     = c >> 16;
					data[dst + 1] = (c >> 8) & 0xFF;
					data[dst + 2] = c & 0xFF;
					src += 1;
				}
				data[dst + 3] = 255;
				dst += 4;
			}
		}
	}
}

/**
 * Whether a Screen Video 2 packet stands alone: every block coded, none a diff block or primed. SWF's VideoFrame
 * carries no keyframe flag (FLV's tag does), so SWF takes such a frame as the keyframe the later frames' diff and
 * primed blocks refer to -- inferred, no SWF sample with Screen Video 2 is on file. A packet with a palette, which
 * is not decoded, never stands alone.
 */
export function screenVideo2StandsAlone(bytes)
{
	if (!bytes || bytes.length < 5 || (bytes[4] & 3) !== 0) return false;
	const {imageWidth, imageHeight, blockWidth, blockHeight} = readHeader(bytes);
	const count = Math.ceil(imageWidth / blockWidth) * Math.ceil(imageHeight / blockHeight);
	let pos = 5;
	for (let i = 0; i < count; ++i){
		if (pos + 3 > bytes.length) return false;
		const size = (bytes[pos] << 8) | bytes[pos + 1];
		if (size === 0 || (bytes[pos + 2] & 7) !== 0) return false;
		pos += 2 + size;
	}
	return true;
}

/** The packet header: UB[4] block width / 16 - 1, UB[12] image width, the same for the height. */
function readHeader(bytes)
{
	return {
		blockWidth: ((bytes[0] >> 4) + 1) << 4,
		imageWidth: ((bytes[0] & 0xF) << 8) | bytes[1],
		blockHeight: ((bytes[2] >> 4) + 1) << 4,
		imageHeight: ((bytes[2] & 0xF) << 8) | bytes[3],
	};
}

/** Copies a block (its bottom row `yMin` from the bottom of the image) from one RGBA top-down image to another. */
function copyBlock(from, to, imageWidth, imageHeight, xMin, yMin, width, height)
{
	for (let r = 0; r < height; ++r){
		const start = ((imageHeight - 1 - (yMin + r)) * imageWidth + xMin) * 4;
		to.set(from.subarray(start, start + width * 4), start);
	}
}

// The default palette of the 7-bit colors, 0xRRGGBB (FFmpeg's ff_flashsv2_default_palette)
const DEFAULT_PALETTE = new Uint32Array([
	0x000000, 0x333333, 0x666666, 0x999999, 0xCCCCCC, 0xFFFFFF,
	0x330000, 0x660000, 0x990000, 0xCC0000, 0xFF0000, 0x003300,
	0x006600, 0x009900, 0x00CC00, 0x00FF00, 0x000033, 0x000066,
	0x000099, 0x0000CC, 0x0000FF, 0x333300, 0x666600, 0x999900,
	0xCCCC00, 0xFFFF00, 0x003333, 0x006666, 0x009999, 0x00CCCC,
	0x00FFFF, 0x330033, 0x660066, 0x990099, 0xCC00CC, 0xFF00FF,
	0xFFFF33, 0xFFFF66, 0xFFFF99, 0xFFFFCC, 0xFF33FF, 0xFF66FF,
	0xFF99FF, 0xFFCCFF, 0x33FFFF, 0x66FFFF, 0x99FFFF, 0xCCFFFF,
	0xCCCC33, 0xCCCC66, 0xCCCC99, 0xCCCCFF, 0xCC33CC, 0xCC66CC,
	0xCC99CC, 0xCCFFCC, 0x33CCCC, 0x66CCCC, 0x99CCCC, 0xFFCCCC,
	0x999933, 0x999966, 0x9999CC, 0x9999FF, 0x993399, 0x996699,
	0x99CC99, 0x99FF99, 0x339999, 0x669999, 0xCC9999, 0xFF9999,
	0x666633, 0x666699, 0x6666CC, 0x6666FF, 0x663366, 0x669966,
	0x66CC66, 0x66FF66, 0x336666, 0x996666, 0xCC6666, 0xFF6666,
	0x333366, 0x333399, 0x3333CC, 0x3333FF, 0x336633, 0x339933,
	0x33CC33, 0x33FF33, 0x663333, 0x993333, 0xCC3333, 0xFF3333,
	0x003366, 0x336600, 0x660033, 0x006633, 0x330066, 0x663300,
	0x336699, 0x669933, 0x993366, 0x339966, 0x663399, 0x996633,
	0x6699CC, 0x99CC66, 0xCC6699, 0x66CC99, 0x9966CC, 0xCC9966,
	0x99CCFF, 0xCCFF99, 0xFF99CC, 0x99FFCC, 0xCC99FF, 0xFFCC99,
	0x111111, 0x222222, 0x444444, 0x555555, 0xAAAAAA, 0xBBBBBB,
	0xDDDDDD, 0xEEEEEE,
]);
