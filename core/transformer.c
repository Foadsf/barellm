#include "barellm_internal.h"

static bare_status_t alloc_f32(const bare_backend_t *be, size_t n, bare_buf_t *out) {
    *out = be->alloc_rw_buf(be->ctx, n * sizeof(float));
    return (out->bytes == n * sizeof(float)) ? BARE_OK : BARE_ERR_OOM;
}

static uint32_t max_u32(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

bare_status_t bare_engine_init(bare_engine_t *eng, bare_pal_t *pal,
                               const bare_backend_t *be) {
    if (!eng || !pal || !be) {
        return BARE_ERR_ARG;
    }
    bare_memset(eng, 0, sizeof(*eng));
    eng->backend = *be;

    bare_status_t st = bare_model_load(&eng->model, &pal->work_arena, be,
                                       pal->weight_blob, pal->weight_bytes);
    if (st != BARE_OK) return st;

    const bare_config_t *c = &eng->model.cfg;
    uint32_t q_dim   = c->n_heads * c->head_dim;
    uint32_t kv_dim  = c->n_kv_heads * c->head_dim;
    uint32_t max_act = max_u32(c->dim, max_u32(q_dim, c->hidden_dim));

    eng->log_rope_theta = bare_logf(c->rope_theta);

    if ((st = alloc_f32(be, c->dim, &eng->x)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->dim, &eng->xb)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->dim, &eng->xb2)) != BARE_OK) return st;
    if ((st = alloc_f32(be, q_dim, &eng->q)) != BARE_OK) return st;
    if ((st = alloc_f32(be, kv_dim, &eng->k)) != BARE_OK) return st;
    if ((st = alloc_f32(be, kv_dim, &eng->v)) != BARE_OK) return st;
    if ((st = alloc_f32(be, q_dim, &eng->att_out)) != BARE_OK) return st;
    if ((st = alloc_f32(be, (size_t)c->n_heads * (size_t)c->max_seq_len, &eng->att_scratch)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->hidden_dim, &eng->gate)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->hidden_dim, &eng->up)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->hidden_dim, &eng->hb)) != BARE_OK) return st;
    if ((st = alloc_f32(be, c->vocab_size, &eng->logits)) != BARE_OK) return st;

    eng->act_q8.quants = be->alloc_rw_buf(be->ctx, (size_t)max_act);
    eng->act_q8.scales = be->alloc_rw_buf(be->ctx, (size_t)(max_act / BLLM_Q8_BLOCK) * sizeof(float));
    eng->act_q8.rows   = 1u;
    eng->act_q8.cols   = max_act;
    if (eng->act_q8.quants.bytes == 0u || eng->act_q8.scales.bytes == 0u) {
        return BARE_ERR_OOM;
    }

    eng->k_cache = (bare_buf_t *)bare_arena_alloc(
        &pal->work_arena, (size_t)c->n_layers * sizeof(bare_buf_t), BLLM_ALIGN_BYTES);
    eng->v_cache = (bare_buf_t *)bare_arena_alloc(
        &pal->work_arena, (size_t)c->n_layers * sizeof(bare_buf_t), BLLM_ALIGN_BYTES);
    if (!eng->k_cache || !eng->v_cache) {
        return BARE_ERR_OOM;
    }

    size_t kv_layer_elems = (size_t)c->max_seq_len * (size_t)kv_dim;
    for (uint32_t l = 0; l < c->n_layers; ++l) {
        if ((st = alloc_f32(be, kv_layer_elems, &eng->k_cache[l])) != BARE_OK) return st;
        if ((st = alloc_f32(be, kv_layer_elems, &eng->v_cache[l])) != BARE_OK) return st;
    }
    return BARE_OK;
}

bare_status_t bare_engine_forward(bare_engine_t *eng, uint32_t token_in,
                                  uint32_t pos, uint32_t *token_out) {
    const bare_config_t *c = &eng->model.cfg;
    const bare_backend_t *be = &eng->backend;
    if (!eng || !token_out || token_in >= c->vocab_size || pos >= c->max_seq_len) {
        return BARE_ERR_RANGE;
    }

    uint32_t q_dim  = c->n_heads * c->head_dim;
    uint32_t kv_dim = c->n_kv_heads * c->head_dim;

    be->embed_lookup(be->ctx, eng->x, &eng->model.tok_emb, token_in);

    for (uint32_t l = 0; l < c->n_layers; ++l) {
        const bare_layer_weights_t *lw = &eng->model.layers[l];

        be->rmsnorm(be->ctx, eng->xb, eng->x, lw->rms_att_w, c->dim, 1u, c->rms_eps);
        eng->act_q8.cols = c->dim;
        be->quantize_q8(be->ctx, &eng->act_q8, eng->xb, c->dim);
        be->gemv_q8(be->ctx, eng->q, &lw->wq, &eng->act_q8);
        be->gemv_q8(be->ctx, eng->k, &lw->wk, &eng->act_q8);
        be->gemv_q8(be->ctx, eng->v, &lw->wv, &eng->act_q8);

        if ((c->flags & BLLM_FLAG_QK_NORM) != 0u) {
            be->rmsnorm(be->ctx, eng->q, eng->q, lw->q_norm_w, c->head_dim, c->n_heads, c->rms_eps);
            be->rmsnorm(be->ctx, eng->k, eng->k, lw->k_norm_w, c->head_dim, c->n_kv_heads, c->rms_eps);
        }

        be->rope_qk(be->ctx, eng->q, eng->k, pos, c->n_heads, c->n_kv_heads,
                    c->head_dim, eng->log_rope_theta);
        be->kv_update(be->ctx, eng->k_cache[l], eng->v_cache[l], eng->k, eng->v, pos, kv_dim);
        be->gqa_attention(be->ctx, eng->att_out, eng->att_scratch, eng->q,
                          eng->k_cache[l], eng->v_cache[l], pos, c->max_seq_len,
                          c->n_heads, c->n_kv_heads, c->head_dim);

        eng->act_q8.cols = q_dim;
        be->quantize_q8(be->ctx, &eng->act_q8, eng->att_out, q_dim);
        be->gemv_q8(be->ctx, eng->xb2, &lw->wo, &eng->act_q8);
        be->vec_add(be->ctx, eng->x, eng->xb2, c->dim);

        be->rmsnorm(be->ctx, eng->xb, eng->x, lw->rms_ffn_w, c->dim, 1u, c->rms_eps);
        eng->act_q8.cols = c->dim;
        be->quantize_q8(be->ctx, &eng->act_q8, eng->xb, c->dim);
        be->gemv_q8(be->ctx, eng->gate, &lw->w_gate, &eng->act_q8);
        be->gemv_q8(be->ctx, eng->up,   &lw->w_up,   &eng->act_q8);
        be->swiglu_mul(be->ctx, eng->hb, eng->gate, eng->up, c->hidden_dim);

        eng->act_q8.cols = c->hidden_dim;
        be->quantize_q8(be->ctx, &eng->act_q8, eng->hb, c->hidden_dim);
        be->gemv_q8(be->ctx, eng->xb2, &lw->w_down, &eng->act_q8);
        be->vec_add(be->ctx, eng->x, eng->xb2, c->dim);
    }

    be->rmsnorm(be->ctx, eng->xb, eng->x, eng->model.rms_final_w, c->dim, 1u, c->rms_eps);
    eng->act_q8.cols = c->dim;
    be->quantize_q8(be->ctx, &eng->act_q8, eng->xb, c->dim);
    be->gemv_q8(be->ctx, eng->logits, &eng->model.lm_head, &eng->act_q8);

    *token_out = be->argmax_u32(be->ctx, eng->logits, c->vocab_size);
    return BARE_OK;
}
