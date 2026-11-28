#include "barellm_internal.h"

static bare_buf_t cpu_alloc_ro(void *vctx, size_t bytes, const void *init_data) {
    (void)vctx;
    bare_buf_t b = { NULL, init_data, bytes, 0u };
    return b;
}

static bare_buf_t cpu_alloc_rw(void *vctx, size_t bytes) {
    bare_cpu_ctx_t *ctx = (bare_cpu_ctx_t *)vctx;
    void *p = bare_arena_alloc(&ctx->pal->work_arena, bytes, BLLM_ALIGN_BYTES);
    bare_buf_t b = { p, p, p ? bytes : 0u, 0u };
    return b;
}

static void cpu_embed_lookup(void *vctx, bare_buf_t dst_f32,
                             const bare_q8_tensor_t *emb, uint32_t token_id) {
    (void)vctx;
    float *dst = (float *)dst_f32.rw;
    uint32_t cols = emb->cols;
    uint32_t n_blocks = cols / BLLM_Q8_BLOCK;
    const int8_t *q = (const int8_t *)emb->quants.ro + (size_t)token_id * cols;
    const float  *s = (const float  *)emb->scales.ro + (size_t)token_id * n_blocks;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        float sc = s[b];
        const int8_t *qb = q + (size_t)b * BLLM_Q8_BLOCK;
        float *db = dst + (size_t)b * BLLM_Q8_BLOCK;
        for (uint32_t i = 0; i < BLLM_Q8_BLOCK; ++i) {
            db[i] = (float)qb[i] * sc;
        }
    }
}

static void cpu_quantize_q8(void *vctx, bare_q8_tensor_t *dst_q8,
                            bare_buf_t src_f32, uint32_t n) {
    (void)vctx;
    const float *src = (const float *)src_f32.ro;
    int8_t *dq = (int8_t *)dst_q8->quants.rw;
    float  *ds = (float  *)dst_q8->scales.rw;
    uint32_t n_blocks = n / BLLM_Q8_BLOCK;

    for (uint32_t b = 0; b < n_blocks; ++b) {
        const float *x = src + (size_t)b * BLLM_Q8_BLOCK;
        float amax = 0.0f;
        for (uint32_t i = 0; i < BLLM_Q8_BLOCK; ++i) {
            float a = bare_fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float scale = amax * (1.0f / 127.0f);
        float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        ds[b] = scale;
        int8_t *qb = dq + (size_t)b * BLLM_Q8_BLOCK;
        for (uint32_t i = 0; i < BLLM_Q8_BLOCK; ++i) {
            float v = x[i] * inv_s;
            int32_t iv = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            qb[i] = (int8_t)iv;
        }
    }
}

static float dot_q8_row(const int8_t *restrict w_q, const float *restrict w_s,
                        const int8_t *restrict x_q, const float *restrict x_s,
                        uint32_t n_blocks) {
    float total = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const int8_t *restrict w = w_q + (size_t)b * BLLM_Q8_BLOCK;
        const int8_t *restrict x = x_q + (size_t)b * BLLM_Q8_BLOCK;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (uint32_t i = 0; i < BLLM_Q8_BLOCK; i += 4u) {
            a0 += (int32_t)w[i + 0u] * (int32_t)x[i + 0u];
            a1 += (int32_t)w[i + 1u] * (int32_t)x[i + 1u];
            a2 += (int32_t)w[i + 2u] * (int32_t)x[i + 2u];
            a3 += (int32_t)w[i + 3u] * (int32_t)x[i + 3u];
        }
        total += (float)(a0 + a1 + a2 + a3) * (w_s[b] * x_s[b]);
    }
    return total;
}

typedef struct {
    float        *y;
    const int8_t *w_q;
    const float  *w_s;
    const int8_t *x_q;
    const float  *x_s;
    uint32_t      cols;
    uint32_t      n_blocks;
} gemv_job_t;

static void gemv_worker(void *vjob, size_t start, size_t end) {
    const gemv_job_t *j = (const gemv_job_t *)vjob;
    for (size_t r = start; r < end; ++r) {
        j->y[r] = dot_q8_row(
            j->w_q + r * j->cols,
            j->w_s + r * j->n_blocks,
            j->x_q, j->x_s, j->n_blocks);
    }
}

static void cpu_gemv_q8(void *vctx, bare_buf_t y_f32, const bare_q8_tensor_t *w_q8,
                        const bare_q8_tensor_t *x_q8) {
    bare_cpu_ctx_t *ctx = (bare_cpu_ctx_t *)vctx;
    gemv_job_t job;
    job.y        = (float *)y_f32.rw;
    job.w_q      = (const int8_t *)w_q8->quants.ro;
    job.w_s      = (const float  *)w_q8->scales.ro;
    job.x_q      = (const int8_t *)x_q8->quants.ro;
    job.x_s      = (const float  *)x_q8->scales.ro;
    job.cols     = w_q8->cols;
    job.n_blocks = w_q8->cols / BLLM_Q8_BLOCK;

    if (ctx->pal->parallel_for) {
        ctx->pal->parallel_for(ctx->pal->ctx, w_q8->rows, 16u, gemv_worker, &job);
    } else {
        gemv_worker(&job, 0u, w_q8->rows);
    }
}

static void cpu_rmsnorm(void *vctx, bare_buf_t y_f32, bare_buf_t x_f32,
                        bare_buf_t gamma_f32, uint32_t n, uint32_t n_groups, float eps) {
    (void)vctx;
    float *y = (float *)y_f32.rw;
    const float *x = (const float *)x_f32.ro;
    const float *g = (const float *)gamma_f32.ro;
    float inv_n = 1.0f / (float)n;

    for (uint32_t grp = 0; grp < n_groups; ++grp) {
        const float *xg = x + (size_t)grp * n;
        float *yg = y + (size_t)grp * n;
        float ss = 0.0f;
        for (uint32_t i = 0; i < n; ++i) {
            ss += xg[i] * xg[i];
        }
        float inv_rms = bare_rsqrtf(ss * inv_n + eps);
        for (uint32_t i = 0; i < n; ++i) {
            yg[i] = xg[i] * inv_rms * g[i];
        }
    }
}

static void cpu_rope_qk(void *vctx, bare_buf_t q_f32, bare_buf_t k_f32, uint32_t pos,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        float log_theta) {
    (void)vctx;
    float *q = (float *)q_f32.rw;
    float *k = (float *)k_f32.rw;
    uint32_t half = head_dim / 2u;
    float inv_hd = 1.0f / (float)head_dim;

    for (uint32_t i = 0; i < half; ++i) {
        float inv_freq = bare_expf(-((float)(2u * i) * inv_hd) * log_theta);
        float s, c;
        bare_sincosf((float)pos * inv_freq, &s, &c);

        for (uint32_t h = 0; h < n_heads; ++h) {
            float *qh = q + (size_t)h * head_dim;
            float v0 = qh[i];
            float v1 = qh[i + half];
            qh[i]        = v0 * c - v1 * s;
            qh[i + half] = v0 * s + v1 * c;
        }
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            float *kh = k + (size_t)h * head_dim;
            float v0 = kh[i];
            float v1 = kh[i + half];
            kh[i]        = v0 * c - v1 * s;
            kh[i + half] = v0 * s + v1 * c;
        }
    }
}

static void cpu_kv_update(void *vctx, bare_buf_t k_cache, bare_buf_t v_cache,
                          bare_buf_t k_f32, bare_buf_t v_f32, uint32_t pos,
                          uint32_t kv_dim) {
    (void)vctx;
    float *kc = (float *)k_cache.rw + (size_t)pos * kv_dim;
    float *vc = (float *)v_cache.rw + (size_t)pos * kv_dim;
    bare_memcpy(kc, k_f32.ro, (size_t)kv_dim * sizeof(float));
    bare_memcpy(vc, v_f32.ro, (size_t)kv_dim * sizeof(float));
}

typedef struct {
    float       *out;
    float       *att_scratch;
    const float *q;
    const float *k_cache;
    const float *v_cache;
    uint32_t     pos;
    uint32_t     max_seq;
    uint32_t     n_heads;
    uint32_t     n_kv_heads;
    uint32_t     head_dim;
    float        inv_sqrt_hd;
} gqa_job_t;

static void gqa_worker(void *vjob, size_t start, size_t end) {
    const gqa_job_t *j = (const gqa_job_t *)vjob;
    uint32_t kv_mul = j->n_heads / j->n_kv_heads;
    uint32_t kv_dim = j->n_kv_heads * j->head_dim;

    for (size_t h = start; h < end; ++h) {
        const float *qh = j->q + h * j->head_dim;
        float *att = j->att_scratch + h * j->max_seq;
        uint32_t kv_h = (uint32_t)h / kv_mul;

        float max_s = -3.4028234e38f;
        for (uint32_t t = 0; t <= j->pos; ++t) {
            const float *kt = j->k_cache + (size_t)t * kv_dim + (size_t)kv_h * j->head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0; d < j->head_dim; ++d) {
                dot += qh[d] * kt[d];
            }
            float sc = dot * j->inv_sqrt_hd;
            att[t] = sc;
            if (sc > max_s) max_s = sc;
        }

        float sum = 0.0f;
        for (uint32_t t = 0; t <= j->pos; ++t) {
            float e = bare_expf(att[t] - max_s);
            att[t] = e;
            sum += e;
        }
        float inv_sum = 1.0f / sum;
        float *oh = j->out + h * j->head_dim;
        for (uint32_t d = 0; d < j->head_dim; ++d) {
            oh[d] = 0.0f;
        }
        for (uint32_t t = 0; t <= j->pos; ++t) {
            float w = att[t] * inv_sum;
            const float *vt = j->v_cache + (size_t)t * kv_dim + (size_t)kv_h * j->head_dim;
            for (uint32_t d = 0; d < j->head_dim; ++d) {
                oh[d] += w * vt[d];
            }
        }
    }
}

static void cpu_gqa_attention(void *vctx, bare_buf_t out_f32, bare_buf_t att_scratch,
                              bare_buf_t q_f32, bare_buf_t k_cache, bare_buf_t v_cache,
                              uint32_t pos, uint32_t max_seq, uint32_t n_heads,
                              uint32_t n_kv_heads, uint32_t head_dim) {
    bare_cpu_ctx_t *ctx = (bare_cpu_ctx_t *)vctx;
    gqa_job_t job;
    job.out         = (float *)out_f32.rw;
    job.att_scratch = (float *)att_scratch.rw;
    job.q           = (const float *)q_f32.ro;
    job.k_cache     = (const float *)k_cache.ro;
    job.v_cache     = (const float *)v_cache.ro;
    job.pos         = pos;
    job.max_seq     = max_seq;
    job.n_heads     = n_heads;
    job.n_kv_heads  = n_kv_heads;
    job.head_dim    = head_dim;
    job.inv_sqrt_hd = bare_rsqrtf((float)head_dim);

    if (ctx->pal->parallel_for) {
        ctx->pal->parallel_for(ctx->pal->ctx, n_heads, 1u, gqa_worker, &job);
    } else {
        gqa_worker(&job, 0u, n_heads);
    }
}

static void cpu_swiglu_mul(void *vctx, bare_buf_t y_f32, bare_buf_t gate_f32,
                           bare_buf_t up_f32, uint32_t n) {
    (void)vctx;
    float *y = (float *)y_f32.rw;
    const float *g = (const float *)gate_f32.ro;
    const float *u = (const float *)up_f32.ro;
    for (uint32_t i = 0; i < n; ++i) {
        float gv = g[i];
        float silu = gv / (1.0f + bare_expf(-gv));
        y[i] = silu * u[i];
    }
}

static void cpu_vec_add(void *vctx, bare_buf_t dst_f32, bare_buf_t src_f32, uint32_t n) {
    (void)vctx;
    float *d = (float *)dst_f32.rw;
    const float *s = (const float *)src_f32.ro;
    for (uint32_t i = 0; i < n; ++i) {
        d[i] += s[i];
    }
}

static uint32_t cpu_argmax_u32(void *vctx, bare_buf_t logits_f32, uint32_t n) {
    (void)vctx;
    const float *l = (const float *)logits_f32.ro;
    uint32_t best_i = 0u;
    float best_v = l[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (l[i] > best_v) {
            best_v = l[i];
            best_i = i;
        }
    }
    return best_i;
}

static void cpu_read_f32(void *vctx, float *host_dst, bare_buf_t src_f32, uint32_t n) {
    (void)vctx;
    bare_memcpy(host_dst, src_f32.ro, (size_t)n * sizeof(float));
}

void bare_backend_cpu_init(bare_backend_t *out, bare_cpu_ctx_t *ctx, bare_pal_t *pal) {
    ctx->pal           = pal;
    out->ctx           = ctx;
    out->alloc_ro_buf  = cpu_alloc_ro;
    out->alloc_rw_buf  = cpu_alloc_rw;
    out->embed_lookup  = cpu_embed_lookup;
    out->quantize_q8   = cpu_quantize_q8;
    out->gemv_q8       = cpu_gemv_q8;
    out->rmsnorm       = cpu_rmsnorm;
    out->rope_qk       = cpu_rope_qk;
    out->kv_update     = cpu_kv_update;
    out->gqa_attention = cpu_gqa_attention;
    out->swiglu_mul    = cpu_swiglu_mul;
    out->vec_add       = cpu_vec_add;
    out->argmax_u32    = cpu_argmax_u32;
    out->read_f32      = cpu_read_f32;
}
