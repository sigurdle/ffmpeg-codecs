/*
	Prints the table nelly_lfg_seed0_state of nellymoser_decode.cpp: the state FFmpeg's
	av_lfg_init(seed 0) leaves (libavutil/lfg.c), which the Nellymoser decoder draws its noise
	signs from. Entries 8 to 63 come from MD5 sums, each over the sum before with the seed in
	its first four bytes and the entry's index in the fifth; entries 0 to 7 stay zero.

	Usage: node extract_tables.mjs
*/

import crypto from "node:crypto";

const SEED = 0;

const tmp = Buffer.alloc(16);
const state = new Uint32Array(64);
for (let i = 8; i < 64; i += 4) {
	tmp.writeUInt32LE(SEED, 0);
	tmp[4] = i;
	crypto.createHash("md5").update(tmp).digest().copy(tmp);
	for (let k = 0; k < 4; ++k) {
		state[i + k] = tmp.readUInt32LE(k * 4);
	}
}
let out = "";
for (let i = 0; i < 64; i += 4) {
	out += "\t" + [...state.subarray(i, i + 4)].map((v) => "0x" + v.toString(16).padStart(8, "0").toUpperCase() + "u").join(", ") + ",\n";
}
process.stdout.write(out);
