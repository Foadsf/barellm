#ifndef BARELLM_INTERNAL_H
#define BARELLM_INTERNAL_H

#include "barellm_types.h"
#include "barellm_pal.h"
#include "barellm_backend.h"

void  bare_memset(void *dst, uint8_t val, size_t n);
void  bare_memcpy(void *dst, const void *src, size_t n);
void *bare_arena_alloc(bare_arena_t *arena, size_t bytes, size_t align);

float bare_fabsf(float x);
float bare_rsqrtf(float x);
float bare_expf(float x);
float bare_logf(float x);
void  bare_sincosf(float x, float *sin_out, float *cos_out);

typedef struct {
    const uint8_t *raw;
    uint32_t       vocab_size;
    uint32_t       n_merges;
    uint32_t       n_special;
    uint32_t       str_pool_bytes;
    uint32_t       bos_id;
    uint32_t       eos_id;
    uint32_t       byte_to_id[256];
    const uint8_t *token_off_le;
    const uint8_t *token_len_le;
    const uint8_t *merges_le;
    const uint8_t *special_ids_le;
    const uint8_t *str_pool;
    uint32_t      *merge_ht;
    uint32_t       merge_ht_mask;
} bare_tokenizer_t;

bare_status_t  bare_tok_init(bare_tokenizer_t *tok, bare_arena_t *arena,
                             const uint8_t *blob, size_t blob_bytes);
size_t         bare_tok_encode(const bare_tokenizer_t *tok, const uint8_t *text,
                               size_t text_len, uint32_t *out_ids, size_t max_out);
const uint8_t *bare_tok_decode(const bare_tokenizer_t *tok, uint32_t id,
                               uint32_t *out_len);

typedef struct {
    bare_buf_t       rms_att_w;
    bare_q8_tensor_t wq;
    bare_q8_tensor_t wk;
    bare_q8_tensor_t wv;
    bare_buf_t       q_norm_w;
    bare_buf_t       k_norm_w;
    bare_q8_tensor_t wo;
    bare_buf_t       rms_ffn_w;
    bare_q8_tensor_t w_gate;
    bare_q8_tensor_t w_up;
    bare_q8_tensor_t w_down;
} bare_layer_weights_t;

typedef struct {
    bare_config_t         cfg;
    bare_q8_tensor_t      tok_emb;
    bare_layer_weights_t *layers;
    bare_buf_t            rms_final_w;
    bare_q8_tensor_t      lm_head;
    const uint8_t        *tok_blob;
    uint32_t              tok_bytes;
} bare_model_t;

typedef struct {
    bare_model_t   model;
    bare_backend_t backend;
    float          log_rope_theta;

    bare_buf_t       x;
    bare_buf_t       xb;
    bare_buf_t       xb2;
    bare_buf_t       q;
    bare_buf_t       k;
    bare_buf_t       v;
    bare_buf_t       att_out;
    bare_buf_t       att_scratch;
    bare_buf_t       gate;
    bare_buf_t       up;
    bare_buf_t       hb;
    bare_buf_t       logits;
    bare_q8_tensor_t act_q8;
    bare_buf_t      *k_cache;
    bare_buf_t      *v_cache;
} bare_engine_t;

bare_status_t bare_header_peek(const uint8_t *blob, size_t blob_bytes,
                               bare_config_t *cfg_out, size_t *cpu_arena_bytes_out);

bare_status_t bare_model_load(bare_model_t *m, bare_arena_t *host_arena,
                              const bare_backend_t *be,
                              const uint8_t *blob, size_t blob_bytes);

bare_status_t bare_engine_init(bare_engine_t *eng, bare_pal_t *pal,
                               const bare_backend_t *be);

bare_status_t bare_engine_forward(bare_engine_t *eng, uint32_t token_in,
                                  uint32_t pos, uint32_t *token_out);

#endif
