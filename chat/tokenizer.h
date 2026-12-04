// Qwen byte-level BPE tokenizer (reads assets/tokenizer.bin written by pc/export_chat.py).
#ifndef CHAT_TOKENIZER_H
#define CHAT_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

// The file is read in place: each token is a flag byte (1: added/special), its length (2 bytes) and its bytes, and
// the merges are 12 bytes each (a, b, merged) by rank. Besides the file only the tokens' offsets (4 bytes a token) and
// the merges' hash (4 bytes a slot) are kept: ~3.6 MB for Qwen's 248K tokens and 248K merges.
typedef struct {
    uint32_t n_vocab, n_merges;
    const uint8_t* data;         // the file
    const uint32_t* byte_id;     // [256] token id of each raw byte
    uint32_t* raw_off;           // [n_vocab] where each token's bytes are in data
    const uint8_t* merges;       // [n_merges] 12 bytes each: a, b, the token they make; lower ranks merge first
    uint32_t* slot;              // merge hash: rank + 1 of the merge there, 0 = empty
    uint32_t mask;
} Tokenizer;

// raw bytes, length and special flag of token i (i < n_vocab)
static inline const uint8_t* tok_raw(const Tokenizer* t, uint32_t i) { return t->data + t->raw_off[i]; }
static inline int tok_len(const Tokenizer* t, uint32_t i) {
    const uint8_t* p = t->data + t->raw_off[i];
    return p[-2] | p[-1] << 8;
}
static inline int tok_special(const Tokenizer* t, uint32_t i) { return t->data[t->raw_off[i] - 3]; }

// data must stay alive while the tokenizer is used; returns 0 on success (-3: no memory)
int tok_load(Tokenizer* t, const uint8_t* data, size_t size);
// plain text (no special tokens) -> ids; returns the number of ids written (at most max)
int tok_encode(const Tokenizer* t, const char* utf8, uint32_t* out, int max);
// raw bytes of one token (may be part of a UTF-8 character); special tokens give 0 bytes
int tok_piece(const Tokenizer* t, uint32_t id, const uint8_t** bytes);

#endif
