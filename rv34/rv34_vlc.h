/*
    Two-level VLC tables for the RealVideo 3/4 decoder: what FFmpeg release/8.1 libavcodec/vlc.c builds
    (ff_vlc_init_sparse, ff_vlc_init_from_lengths) and get_bits.h's get_vlc2 reads, written for the codes
    this decoder has (at most 16 bits, read with a first table of at most 9 bits and one level of subtables).

    Copyright (c) 2000, 2001 Fabrice Bellard; Copyright (c) 2002-2004 Michael Niedermayer; Copyright (c) 2010
    Loren Merritt (vlc.c); this port 2026 Sigurd Lerstad.

    This file is part of a work derived from FFmpeg. It is free software; you can redistribute it and/or
    modify it under the terms of the GNU Lesser General Public License as published by the Free Software
    Foundation; either version 2.1 of the License, or (at your option) any later version. It is
    distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
    warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public
    License for more details. The corresponding source is published at github.com/sigurdle/ffmpeg-codecs.

    Departure from vlc.c: a bit pattern no code has decodes as symbol 0 of length 1 (FFmpeg: symbol -1 of
    length 0), so a damaged stream cannot index a table with -1 or stop advancing. Every table here is a
    complete code, so no valid stream reaches such an entry.
*/

#ifndef RV34_VLC_H
#define RV34_VLC_H

#include <stdint.h>
#include <stdlib.h>
#include "../mpeg4/mp4_bits.h"

namespace rv34 {

using mp4::GetBits;
using mp4::init_get_bits;
using mp4::get_bits;
using mp4::get_bits1;
using mp4::show_bits;
using mp4::skip_bits;
using mp4::skip_bits1;
using mp4::get_bits_left;
using mp4::get_cache;

// A first-table entry with len < 0 points at a subtable: sym is its offset, -len its bits.
struct VlcElem { int16_t sym; int16_t len; };
struct Vlc { const VlcElem* table; int bits; };
struct VlcCode { uint32_t code; int len; int sym; };       // code right-aligned, len 1..16

// get_vlc2 with max_depth 2.
static inline int get_vlc(GetBits* gb, const Vlc* vlc)
{
    const VlcElem* table = vlc->table;
    unsigned index = show_bits(gb, vlc->bits);
    int sym = table[index].sym;
    int n = table[index].len;
    if (n < 0) {
        skip_bits(gb, vlc->bits);
        index = show_bits(gb, -n) + sym;
        sym = table[index].sym;
        n = table[index].len;
    }
    skip_bits(gb, n);
    return sym;
}

// Builds the tables for `n` codes with a first table of `bits` bits. False where memory or the 16-bit
// subtable offsets run out.
static bool vlc_build(Vlc* out, const VlcCode* codes, int n, int bits)
{
    if (bits < 1) {
        bits = 1;
    }
    const int size = 1 << bits;
    uint8_t* subbits = (uint8_t*)calloc(size, 1);
    int* suboff = (int*)calloc(size, sizeof(int));
    if (!subbits || !suboff) {
        free(subbits);
        free(suboff);
        return false;
    }
    for (int i = 0; i < n; i++) {
        const int rem = codes[i].len - bits;
        if (rem > 0) {
            const unsigned prefix = codes[i].code >> rem;
            if (rem > subbits[prefix]) {
                subbits[prefix] = (uint8_t)rem;
            }
        }
    }
    int total = size;
    for (int p = 0; p < size; p++) {
        if (subbits[p]) {
            suboff[p] = total;
            total += 1 << subbits[p];
        }
    }
    VlcElem* table = total <= 32768 ? (VlcElem*)malloc(total * sizeof(VlcElem)) : nullptr;
    if (!table) {
        free(subbits);
        free(suboff);
        return false;
    }
    for (int i = 0; i < total; i++) {
        table[i].sym = 0;
        table[i].len = 1;
    }
    for (int p = 0; p < size; p++) {
        if (subbits[p]) {
            table[p].sym = (int16_t)suboff[p];
            table[p].len = (int16_t)-subbits[p];
        }
    }
    for (int i = 0; i < n; i++) {
        const int len = codes[i].len;
        int base, count, n_bits;
        if (len <= bits) {
            base = (int)(codes[i].code << (bits - len));
            count = 1 << (bits - len);
            n_bits = len;
        } else {
            const int rem = len - bits;
            const unsigned prefix = codes[i].code >> rem;
            const int sb = subbits[prefix];
            base = suboff[prefix] + (int)((codes[i].code & ((1u << rem) - 1)) << (sb - rem));
            count = 1 << (sb - rem);
            n_bits = rem;
        }
        for (int k = 0; k < count; k++) {
            table[base + k].sym = (int16_t)codes[i].sym;
            table[base + k].len = (int16_t)n_bits;
        }
    }
    free(subbits);
    free(suboff);
    out->table = table;
    out->bits = bits;
    return true;
}

// ff_vlc_init_from_lengths: the codes are assigned in the order given, each taking the next free code
// of its length; a negative length leaves that much code space unused. `scratch` holds nb_codes entries.
// Symbols are bytes (syms8) or 16-bit words (syms16), `syms_wrap` bytes apart.
static bool vlc_from_lengths(Vlc* out, int nb_bits, int nb_codes, const int8_t* lens, int lens_wrap,
                             const uint8_t* syms8, const uint16_t* syms16, int syms_wrap, VlcCode* scratch)
{
    uint64_t code = 0;
    int j = 0;
    for (int i = 0; i < nb_codes; i++, lens += lens_wrap) {
        int len = *lens;
        if (len > 0) {
            scratch[j].len = len;
            scratch[j].sym = syms8 ? syms8[i * syms_wrap] : *(const uint16_t*)((const uint8_t*)syms16 + i * syms_wrap);
            scratch[j++].code = (uint32_t)(code >> (32 - len));
        } else if (len < 0) {
            len = -len;
        } else {
            continue;
        }
        if (len > 16 || (code & ((1u << (32 - len)) - 1))) {
            return false;
        }
        code += 1u << (32 - len);
        if (code > 0x100000000ULL) {
            return false;
        }
    }
    return vlc_build(out, scratch, j, nb_bits);
}

} // namespace rv34

#endif // RV34_VLC_H
