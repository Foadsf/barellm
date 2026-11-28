#include "barellm_internal.h"

#define BTOK_HDR_BYTES 1056u
#define BTOK_MAX_PIECE 512u

static uint32_t rd_u32(const uint8_t *p) {
    return ((uint32_t)p[0])       |
           ((uint32_t)p[1] << 8)  |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint32_t pair_hash(uint32_t left, uint32_t right) {
    uint64_t k = ((uint64_t)left << 32) | (uint64_t)right;
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDULL;
    k ^= k >> 33;
    k *= 0xC4CEB9FE1A85EC53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static uint32_t lookup_merge(const bare_tokenizer_t *tok, uint32_t left,
                             uint32_t right, uint32_t *merged_out) {
    if (tok->n_merges == 0u) {
        return 0xFFFFFFFFu;
    }
    uint32_t slot = pair_hash(left, right) & tok->merge_ht_mask;
    for (;;) {
        uint32_t entry = tok->merge_ht[slot];
        if (entry == 0u) {
            return 0xFFFFFFFFu;
        }
        uint32_t rank = entry - 1u;
        const uint8_t *m = tok->merges_le + (size_t)rank * 12u;
        if (rd_u32(m + 0) == left && rd_u32(m + 4) == right) {
            *merged_out = rd_u32(m + 8);
            return rank;
        }
        slot = (slot + 1u) & tok->merge_ht_mask;
    }
}

bare_status_t bare_tok_init(bare_tokenizer_t *tok, bare_arena_t *arena,
                            const uint8_t *blob, size_t blob_bytes) {
    if (!tok || !arena || !blob || blob_bytes < BTOK_HDR_BYTES) {
        return BARE_ERR_ARG;
    }
    if (rd_u32(blob + 0) != BTOK_MAGIC || rd_u32(blob + 4) != BTOK_VERSION) {
        return BARE_ERR_FORMAT;
    }
    bare_memset(tok, 0, sizeof(*tok));
    tok->raw            = blob;
    tok->vocab_size     = rd_u32(blob + 8);
    tok->n_merges       = rd_u32(blob + 12);
    tok->n_special      = rd_u32(blob + 16);
    tok->str_pool_bytes = rd_u32(blob + 20);
    tok->bos_id         = rd_u32(blob + 24);
    tok->eos_id         = rd_u32(blob + 28);

    for (uint32_t b = 0; b < 256u; ++b) {
        tok->byte_to_id[b] = rd_u32(blob + 32u + (size_t)b * 4u);
    }

    size_t off = BTOK_HDR_BYTES;
    size_t sz_off  = (size_t)tok->vocab_size * 4u;
    size_t sz_len  = (size_t)tok->vocab_size * 4u;
    size_t sz_mrg  = (size_t)tok->n_merges * 12u;
    size_t sz_spec = (size_t)tok->n_special * 4u;
    size_t total   = off + sz_off + sz_len + sz_mrg + sz_spec + (size_t)tok->str_pool_bytes;
    if (total > blob_bytes) {
        return BARE_ERR_FORMAT;
    }

    tok->token_off_le   = blob + off; off += sz_off;
    tok->token_len_le   = blob + off; off += sz_len;
    tok->merges_le      = blob + off; off += sz_mrg;
    tok->special_ids_le = blob + off; off += sz_spec;
    tok->str_pool       = blob + off;

    uint32_t ht_cap = 16u;
    while (ht_cap < tok->n_merges * 2u + 8u) {
        ht_cap <<= 1;
    }
    tok->merge_ht = (uint32_t *)bare_arena_alloc(
        arena, (size_t)ht_cap * sizeof(uint32_t), BLLM_ALIGN_BYTES);
    if (!tok->merge_ht) {
        return BARE_ERR_OOM;
    }
    bare_memset(tok->merge_ht, 0, (size_t)ht_cap * sizeof(uint32_t));
    tok->merge_ht_mask = ht_cap - 1u;

    for (uint32_t r = 0; r < tok->n_merges; ++r) {
        const uint8_t *m = tok->merges_le + (size_t)r * 12u;
        uint32_t slot = pair_hash(rd_u32(m + 0), rd_u32(m + 4)) & tok->merge_ht_mask;
        while (tok->merge_ht[slot] != 0u) {
            slot = (slot + 1u) & tok->merge_ht_mask;
        }
        tok->merge_ht[slot] = r + 1u;
    }
    return BARE_OK;
}

const uint8_t *bare_tok_decode(const bare_tokenizer_t *tok, uint32_t id,
                               uint32_t *out_len) {
    if (!tok || id >= tok->vocab_size) {
        if (out_len) *out_len = 0u;
        return NULL;
    }
    uint32_t off = rd_u32(tok->token_off_le + (size_t)id * 4u);
    uint32_t len = rd_u32(tok->token_len_le + (size_t)id * 4u);
    if (off > tok->str_pool_bytes || len > tok->str_pool_bytes - off) {
        if (out_len) *out_len = 0u;
        return NULL;
    }
    if (out_len) *out_len = len;
    return tok->str_pool + off;
}

static int is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
static int is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static int is_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80u;
}
static uint8_t ascii_lower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32u) : c; }

static size_t match_contraction(const uint8_t *s, size_t len) {
    if (len < 2u || s[0] != '\'') return 0u;
    uint8_t c1 = ascii_lower(s[1]);
    if (len >= 3u) {
        uint8_t c2 = ascii_lower(s[2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3u;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2u;
    }
    return 0u;
}

static size_t next_piece(const uint8_t *s, size_t len) {
    if (len == 0u) return 0u;
    size_t clen = match_contraction(s, len);
    if (clen > 0u) return clen;

    size_t i = 0u;
    if (s[0] == ' ' && len > 1u && !is_space(s[1]) && !is_digit(s[1])) {
        i = 1u;
    }
    if (is_digit(s[i])) {
        return 1u;
    }
    if (is_letter(s[i])) {
        while (i < len && is_letter(s[i]) && i < BTOK_MAX_PIECE) ++i;
        return i;
    }
    if (!is_space(s[i])) {
        while (i < len && !is_space(s[i]) && !is_letter(s[i]) && !is_digit(s[i]) &&
               i < BTOK_MAX_PIECE) {
            ++i;
        }
        return i;
    }
    while (i < len && is_space(s[i]) && i < BTOK_MAX_PIECE) {
        if (s[i] == '\n' || s[i] == '\r') {
            if (i == 0u) {
                ++i;
                if (i < len && s[0] == '\r' && s[1] == '\n') ++i;
            }
            break;
        }
        ++i;
    }
    if (i > 1u && i < len && s[i - 1u] == ' ' && !is_space(s[i]) && !is_digit(s[i])) {
        --i;
    }
    return i;
}

static size_t bpe_encode_piece(const bare_tokenizer_t *tok, const uint8_t *piece,
                               size_t plen, uint32_t *out, size_t max_out) {
    uint32_t ids[BTOK_MAX_PIECE];
    if (plen > BTOK_MAX_PIECE) plen = BTOK_MAX_PIECE;
    for (size_t i = 0; i < plen; ++i) {
        ids[i] = tok->byte_to_id[piece[i]];
    }
    size_t n = plen;
    while (n >= 2u) {
        uint32_t best_rank   = 0xFFFFFFFFu;
        uint32_t best_merged = 0u;
        size_t   best_pos    = 0u;
        for (size_t i = 0; i + 1u < n; ++i) {
            uint32_t merged = 0u;
            uint32_t r = lookup_merge(tok, ids[i], ids[i + 1u], &merged);
            if (r < best_rank) {
                best_rank   = r;
                best_merged = merged;
                best_pos    = i;
            }
        }
        if (best_rank == 0xFFFFFFFFu) {
            break;
        }
        ids[best_pos] = best_merged;
        for (size_t i = best_pos + 1u; i + 1u < n; ++i) {
            ids[i] = ids[i + 1u];
        }
        --n;
    }
    size_t emit = (n < max_out) ? n : max_out;
    for (size_t i = 0; i < emit; ++i) {
        out[i] = ids[i];
    }
    return emit;
}

static int match_special(const bare_tokenizer_t *tok, const uint8_t *s, size_t rem,
                         uint32_t *id_out, uint32_t *len_out) {
    for (uint32_t i = 0; i < tok->n_special; ++i) {
        uint32_t sid = rd_u32(tok->special_ids_le + (size_t)i * 4u);
        uint32_t slen = 0u;
        const uint8_t *sp = bare_tok_decode(tok, sid, &slen);
        if (!sp || slen == 0u || slen > rem) continue;
        int eq = 1;
        for (uint32_t k = 0; k < slen; ++k) {
            if (s[k] != sp[k]) { eq = 0; break; }
        }
        if (eq) {
            *id_out  = sid;
            *len_out = slen;
            return 1;
        }
    }
    return 0;
}

size_t bare_tok_encode(const bare_tokenizer_t *tok, const uint8_t *text,
                       size_t text_len, uint32_t *out_ids, size_t max_out) {
    if (!tok || !text || !out_ids || max_out == 0u) {
        return 0u;
    }
    size_t n_out = 0u;
    size_t i = 0u;
    while (i < text_len && n_out < max_out) {
        uint32_t sid = 0u, slen = 0u;
        if (match_special(tok, text + i, text_len - i, &sid, &slen)) {
            out_ids[n_out++] = sid;
            i += slen;
            continue;
        }
        size_t span_end = i + 1u;
        while (span_end < text_len) {
            uint32_t dummy_id = 0u, dummy_len = 0u;
            if (match_special(tok, text + span_end, text_len - span_end,
                              &dummy_id, &dummy_len)) {
                break;
            }
            ++span_end;
        }
        size_t p = i;
        while (p < span_end && n_out < max_out) {
            size_t plen = next_piece(text + p, span_end - p);
            n_out += bpe_encode_piece(tok, text + p, plen, out_ids + n_out, max_out - n_out);
            p += plen;
        }
        i = span_end;
    }
    return n_out;
}
