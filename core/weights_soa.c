#include "barellm_internal.h"

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])       |
           ((uint32_t)p[1] << 8)  |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v;
    v.u = read_u32_le(p);
    return v.f;
}

static size_t align64(size_t off) {
    return (off + (BLLM_ALIGN_BYTES - 1u)) & ~(size_t)(BLLM_ALIGN_BYTES - 1u);
}

bare_status_t bare_header_peek(const uint8_t *blob, size_t blob_bytes,
                               bare_config_t *cfg_out, size_t *cpu_arena_bytes_out) {
    if (!blob || blob_bytes < BLLM_HEADER_BYTES || !cfg_out) {
        return BARE_ERR_ARG;
    }
    if (read_u32_le(blob + 0) != BLLM_MAGIC || read_u32_le(blob + 4) != BLLM_VERSION) {
        return BARE_ERR_FORMAT;
    }
    bare_config_t c;
    c.dim         = read_u32_le(blob + 8);
    c.hidden_dim  = read_u32_le(blob + 12);
    c.n_layers    = read_u32_le(blob + 16);
    c.n_heads     = read_u32_le(blob + 20);
    c.n_kv_heads  = read_u32_le(blob + 24);
    c.head_dim    = read_u32_le(blob + 28);
    c.vocab_size  = read_u32_le(blob + 32);
    c.max_seq_len = read_u32_le(blob + 36);
    c.flags       = read_u32_le(blob + 40);
    c.rms_eps     = read_f32_le(blob + 44);
    c.rope_theta  = read_f32_le(blob + 48);

    uint32_t q_dim  = c.n_heads * c.head_dim;
    uint32_t kv_dim = c.n_kv_heads * c.head_dim;
    if (c.n_layers == 0u || c.n_kv_heads == 0u || c.n_heads == 0u ||
        (c.n_heads % c.n_kv_heads) != 0u || (c.head_dim & 1u) != 0u ||
        (c.dim % BLLM_Q8_BLOCK) != 0u || (c.hidden_dim % BLLM_Q8_BLOCK) != 0u ||
        (q_dim % BLLM_Q8_BLOCK) != 0u || (kv_dim % BLLM_Q8_BLOCK) != 0u) {
        return BARE_ERR_FORMAT;
    }
    *cfg_out = c;

    if (cpu_arena_bytes_out) {
        size_t kv_bytes = 2u * (size_t)c.n_layers * (size_t)c.max_seq_len *
                          (size_t)kv_dim * sizeof(float);
        size_t act_bytes = (3u * (size_t)c.dim + 2u * (size_t)q_dim + 2u * (size_t)kv_dim +
                            3u * (size_t)c.hidden_dim + (size_t)c.vocab_size +
                            (size_t)c.n_heads * (size_t)c.max_seq_len) * sizeof(float);
        /* Add 8 MiB headroom for layer tables, alignment, and BPE merge hash table */
        *cpu_arena_bytes_out = kv_bytes + act_bytes + (8u * 1024u * 1024u);
    }
    return BARE_OK;
}

static bare_status_t slice_buf(const bare_backend_t *be, const uint8_t *blob,
                               size_t blob_bytes, size_t *off, size_t bytes,
                               bare_buf_t *out) {
    size_t start = align64(*off);
    if (start > blob_bytes || bytes > blob_bytes - start) {
        return BARE_ERR_FORMAT;
    }
    *out = be->alloc_ro_buf(be->ctx, bytes, blob + start);
    if (out->bytes != bytes) {
        return BARE_ERR_OOM;
    }
    *off = align64(start + bytes);
    return BARE_OK;
}

static bare_status_t slice_q8(const bare_backend_t *be, const uint8_t *blob,
                              size_t blob_bytes, size_t *off,
                              uint32_t rows, uint32_t cols,
                              bare_q8_tensor_t *out) {
    if (cols == 0u || (cols % BLLM_Q8_BLOCK) != 0u) {
        return BARE_ERR_FORMAT;
    }
    size_t q_bytes = (size_t)rows * (size_t)cols;
    size_t s_bytes = (size_t)rows * (size_t)(cols / BLLM_Q8_BLOCK) * sizeof(float);
    bare_status_t st = slice_buf(be, blob, blob_bytes, off, q_bytes, &out->quants);
    if (st != BARE_OK) return st;
    st = slice_buf(be, blob, blob_bytes, off, s_bytes, &out->scales);
    if (st != BARE_OK) return st;
    out->rows = rows;
    out->cols = cols;
    return BARE_OK;
}

bare_status_t bare_model_load(bare_model_t *m, bare_arena_t *host_arena,
                              const bare_backend_t *be,
                              const uint8_t *blob, size_t blob_bytes) {
    if (!m || !host_arena || !be || !blob) {
        return BARE_ERR_ARG;
    }
    bare_status_t st = bare_header_peek(blob, blob_bytes, &m->cfg, NULL);
    if (st != BARE_OK) return st;

    const bare_config_t *c = &m->cfg;
    uint32_t q_dim  = c->n_heads * c->head_dim;
    uint32_t kv_dim = c->n_kv_heads * c->head_dim;

    uint64_t tok_off   = read_u64_le(blob + 52);
    uint32_t tok_bytes = read_u32_le(blob + 60);
    m->tok_blob  = NULL;
    m->tok_bytes = 0u;
    if (tok_bytes > 0u) {
        if (tok_off > blob_bytes || (uint64_t)tok_bytes > blob_bytes - tok_off) {
            return BARE_ERR_FORMAT;
        }
        m->tok_blob  = blob + (size_t)tok_off;
        m->tok_bytes = tok_bytes;
    }

    m->layers = (bare_layer_weights_t *)bare_arena_alloc(
        host_arena, (size_t)c->n_layers * sizeof(bare_layer_weights_t), BLLM_ALIGN_BYTES);
    if (!m->layers) {
        return BARE_ERR_OOM;
    }

    size_t off = BLLM_HEADER_BYTES;
    if ((st = slice_q8(be, blob, blob_bytes, &off, c->vocab_size, c->dim, &m->tok_emb)) != BARE_OK) return st;

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        bare_layer_weights_t *lw = &m->layers[l];
        if ((st = slice_buf(be, blob, blob_bytes, &off, (size_t)c->dim * 4u, &lw->rms_att_w)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, q_dim, c->dim, &lw->wq)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, kv_dim, c->dim, &lw->wk)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, kv_dim, c->dim, &lw->wv)) != BARE_OK) return st;
        if ((c->flags & BLLM_FLAG_QK_NORM) != 0u) {
            if ((st = slice_buf(be, blob, blob_bytes, &off, (size_t)c->head_dim * 4u, &lw->q_norm_w)) != BARE_OK) return st;
            if ((st = slice_buf(be, blob, blob_bytes, &off, (size_t)c->head_dim * 4u, &lw->k_norm_w)) != BARE_OK) return st;
        }
        if ((st = slice_q8(be, blob, blob_bytes, &off, c->dim, q_dim, &lw->wo)) != BARE_OK) return st;
        if ((st = slice_buf(be, blob, blob_bytes, &off, (size_t)c->dim * 4u, &lw->rms_ffn_w)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, c->hidden_dim, c->dim, &lw->w_gate)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, c->hidden_dim, c->dim, &lw->w_up)) != BARE_OK) return st;
        if ((st = slice_q8(be, blob, blob_bytes, &off, c->dim, c->hidden_dim, &lw->w_down)) != BARE_OK) return st;
    }

    if ((st = slice_buf(be, blob, blob_bytes, &off, (size_t)c->dim * 4u, &m->rms_final_w)) != BARE_OK) return st;
    if ((c->flags & BLLM_FLAG_TIE_EMB) != 0u) {
        m->lm_head = m->tok_emb;
    } else {
        if ((st = slice_q8(be, blob, blob_bytes, &off, c->vocab_size, c->dim, &m->lm_head)) != BARE_OK) return st;
    }
    return BARE_OK;
}
