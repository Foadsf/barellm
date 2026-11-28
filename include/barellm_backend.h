#ifndef BARELLM_BACKEND_H
#define BARELLM_BACKEND_H

#include "barellm_types.h"
#include "barellm_pal.h"

typedef struct {
    void *ctx;

    bare_buf_t (*alloc_ro_buf)(void *ctx, size_t bytes, const void *init_data);
    bare_buf_t (*alloc_rw_buf)(void *ctx, size_t bytes);

    void (*embed_lookup)(void *ctx, bare_buf_t dst_f32, const bare_q8_tensor_t *emb,
                         uint32_t token_id);
    void (*quantize_q8)(void *ctx, bare_q8_tensor_t *dst_q8, bare_buf_t src_f32,
                        uint32_t n);
    void (*gemv_q8)(void *ctx, bare_buf_t y_f32, const bare_q8_tensor_t *w_q8,
                    const bare_q8_tensor_t *x_q8);
    void (*rmsnorm)(void *ctx, bare_buf_t y_f32, bare_buf_t x_f32, bare_buf_t gamma_f32,
                    uint32_t n, uint32_t n_groups, float eps);
    void (*rope_qk)(void *ctx, bare_buf_t q_f32, bare_buf_t k_f32, uint32_t pos,
                    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                    float log_theta);
    void (*kv_update)(void *ctx, bare_buf_t k_cache, bare_buf_t v_cache,
                      bare_buf_t k_f32, bare_buf_t v_f32, uint32_t pos, uint32_t kv_dim);
    void (*gqa_attention)(void *ctx, bare_buf_t out_f32, bare_buf_t att_scratch,
                          bare_buf_t q_f32, bare_buf_t k_cache, bare_buf_t v_cache,
                          uint32_t pos, uint32_t max_seq, uint32_t n_heads,
                          uint32_t n_kv_heads, uint32_t head_dim);
    void (*swiglu_mul)(void *ctx, bare_buf_t y_f32, bare_buf_t gate_f32,
                       bare_buf_t up_f32, uint32_t n);
    void (*vec_add)(void *ctx, bare_buf_t dst_f32, bare_buf_t src_f32, uint32_t n);

    uint32_t (*argmax_u32)(void *ctx, bare_buf_t logits_f32, uint32_t n);
    void     (*read_f32)(void *ctx, float *host_dst, bare_buf_t src_f32, uint32_t n);
} bare_backend_t;

typedef struct {
    bare_pal_t *pal;
} bare_cpu_ctx_t;

void bare_backend_cpu_init(bare_backend_t *out, bare_cpu_ctx_t *ctx, bare_pal_t *pal);

bare_status_t bare_backend_ocl_init(bare_backend_t *out, void **ctx_out, const char *cl_path);
void          bare_backend_ocl_destroy(void *ctx);

bare_status_t bare_backend_vk_init(bare_backend_t *out, void **ctx_out, const char *spv_path);
void          bare_backend_vk_destroy(void *ctx);

#endif
