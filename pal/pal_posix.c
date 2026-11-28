#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "barellm_internal.h"

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t      *threads;
    uint32_t        n_workers;
    uint64_t        job_gen;
    bare_work_fn    fn;
    void           *fn_ctx;
    size_t          total_tasks;
    size_t          tile_size;
    size_t          next_task;
    uint32_t        workers_active;
    int             shutdown;
} posix_pool_t;

static void *worker_entry(void *arg) {
    posix_pool_t *p = (posix_pool_t *)arg;
    uint64_t my_gen = 0u;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->job_gen == my_gen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        my_gen = p->job_gen;
        bare_work_fn fn = p->fn;
        void *fctx      = p->fn_ctx;
        size_t total    = p->total_tasks;
        size_t tile     = p->tile_size;

        for (;;) {
            if (p->next_task >= total) break;
            size_t start = p->next_task;
            size_t end   = start + tile;
            if (end > total) end = total;
            p->next_task = end;
            pthread_mutex_unlock(&p->mu);
            fn(fctx, start, end);
            pthread_mutex_lock(&p->mu);
        }
        if (--p->workers_active == 0u) {
            pthread_cond_signal(&p->cv_done);
        }
    }
    return NULL;
}

static void posix_pool_init(posix_pool_t *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    if (n_threads > 1u) {
        p->n_workers = n_threads - 1u;
        p->threads = (pthread_t *)calloc(p->n_workers, sizeof(pthread_t));
        for (uint32_t i = 0; i < p->n_workers; ++i) {
            pthread_create(&p->threads[i], NULL, worker_entry, p);
        }
    }
}

static void posix_pool_destroy(posix_pool_t *p) {
    if (p->n_workers > 0u) {
        pthread_mutex_lock(&p->mu);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0; i < p->n_workers; ++i) {
            pthread_join(p->threads[i], NULL);
        }
        free(p->threads);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
}

static void posix_parallel_for(void *vctx, size_t n_tasks, size_t tile_size,
                               bare_work_fn fn, void *fn_ctx) {
    posix_pool_t *p = (posix_pool_t *)vctx;
    if (!p || p->n_workers == 0u || n_tasks <= tile_size) {
        fn(fn_ctx, 0u, n_tasks);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->fn             = fn;
    p->fn_ctx         = fn_ctx;
    p->total_tasks    = n_tasks;
    p->tile_size      = tile_size;
    p->next_task      = 0u;
    p->workers_active = p->n_workers;
    p->job_gen++;
    pthread_cond_broadcast(&p->cv_start);

    for (;;) {
        if (p->next_task >= n_tasks) break;
        size_t start = p->next_task;
        size_t end   = start + tile_size;
        if (end > n_tasks) end = n_tasks;
        p->next_task = end;
        pthread_mutex_unlock(&p->mu);
        fn(fn_ctx, start, end);
        pthread_mutex_lock(&p->mu);
    }
    while (p->workers_active > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

static void posix_putc(void *vctx, char c) {
    (void)vctx;
    putchar((int)(unsigned char)c);
}

static uint64_t posix_ticks(void *vctx) {
    (void)vctx;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t posix_freq(void *vctx) {
    (void)vctx;
    return 1000000000ULL;
}

static uint8_t *load_file(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + BLLM_ALIGN_BYTES);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static uint8_t *read_stdin_all(size_t *out_len) {
    size_t cap = 4096u, len = 0u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) return NULL;
    for (;;) {
        if (len + 1024u > cap) {
            cap *= 2u;
            uint8_t *nb = (uint8_t *)realloc(buf, cap);
            if (!nb) { free(buf); return NULL; }
            buf = nb;
        }
        size_t n = fread(buf + len, 1u, cap - len, stdin);
        len += n;
        if (n == 0u) break;
    }
    *out_len = len;
    return buf;
}

static size_t unescape_cli_prompt(const char *src, uint8_t *dst, size_t max_dst) {
    size_t j = 0u;
    for (size_t i = 0u; src[i] != '\0' && j < max_dst; ++i) {
        if (src[i] == '\\' && src[i + 1u] != '\0') {
            char nxt = src[i + 1u];
            if (nxt == 'n')      { dst[j++] = '\n'; ++i; continue; }
            else if (nxt == 't') { dst[j++] = '\t'; ++i; continue; }
            else if (nxt == 'r') { dst[j++] = '\r'; ++i; continue; }
            else if (nxt == '\\'){ dst[j++] = '\\'; ++i; continue; }
        }
        dst[j++] = (uint8_t)src[i];
    }
    return j;
}

int main(int argc, char **argv) {
    const char *model_path   = NULL;
    const char *backend_name = "cpu";
    const char *cl_path      = "kernels/q8_0_ops.cl";
    const char *spv_path     = "kernels/q8_0_ops.spv";
    const char *dump_path    = NULL;
    const char *prompt_arg   = NULL;
    uint32_t steps           = 32u;
    uint32_t threads         = 1u;
    uint32_t start_tok       = 1u;
    size_t   arena_mb        = 0u; /* 0 = auto-size from header */
    int      quiet           = 0;
    int      tok_test_only   = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc)        model_path = argv[++i];
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend_name = argv[++i];
        else if (strcmp(argv[i], "--cl-path") == 0 && i + 1 < argc) cl_path = argv[++i];
        else if (strcmp(argv[i], "--spv-path") == 0 && i + 1 < argc) spv_path = argv[++i];
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)   steps = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc)   start_tok = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc)  prompt_arg = argv[++i];
        else if (strcmp(argv[i], "--arena-mb") == 0 && i + 1 < argc) arena_mb = (size_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (strcmp(argv[i], "--quiet") == 0)                   quiet = 1;
        else if (strcmp(argv[i], "--tok-roundtrip") == 0)           tok_test_only = 1;
    }
    if (!model_path) {
        fprintf(stderr,
                "Usage: %s --model file.bllm [--backend cpu|ocl|vk] [--threads T]\n"
                "          [--steps N] [--prompt TEXT|-] [--token ID] [--arena-mb M]\n"
                "          [--dump-logits out.f32] [--quiet]\n", argv[0]);
        return 1;
    }

    size_t blob_bytes = 0u;
    uint8_t *blob = load_file(model_path, &blob_bytes);
    if (!blob) { fprintf(stderr, "Failed to read %s\n", model_path); return 1; }

    bare_config_t peek_cfg;
    size_t auto_arena = 0u;
    if (bare_header_peek(blob, blob_bytes, &peek_cfg, &auto_arena) != BARE_OK) {
        fprintf(stderr, "Invalid .bllm header in %s\n", model_path);
        free(blob);
        return 1;
    }

    int use_gpu = (strcmp(backend_name, "ocl") == 0 || strcmp(backend_name, "vk") == 0);
    size_t arena_cap = (arena_mb > 0u) ? (arena_mb * 1024u * 1024u)
                                       : (use_gpu ? (16u * 1024u * 1024u) : auto_arena);
    uint8_t *arena_mem = (uint8_t *)malloc(arena_cap);
    if (!arena_mem) { fprintf(stderr, "Arena OOM (%zu bytes)\n", arena_cap); free(blob); return 1; }

    posix_pool_t pool;
    posix_pool_init(&pool, threads);

    bare_pal_t pal;
    pal.ctx                 = &pool;
    pal.work_arena.base     = arena_mem;
    pal.work_arena.capacity = arena_cap;
    pal.work_arena.offset   = 0u;
    pal.weight_blob         = blob;
    pal.weight_bytes        = blob_bytes;
    pal.parallel_for        = posix_parallel_for;
    pal.console_putc        = posix_putc;
    pal.monotonic_ticks     = posix_ticks;
    pal.tick_freq_hz        = posix_freq;

    bare_cpu_ctx_t cpu_ctx;
    bare_backend_t be;
    void *gpu_ctx = NULL;
    (void)gpu_ctx;
    bare_status_t bst = BARE_OK;

    if (strcmp(backend_name, "cpu") == 0) {
        bare_backend_cpu_init(&be, &cpu_ctx, &pal);
    } else if (strcmp(backend_name, "ocl") == 0) {
#ifdef BARE_ENABLE_OCL
        bst = bare_backend_ocl_init(&be, &gpu_ctx, cl_path);
#else
        (void)cl_path;
        fprintf(stderr, "OpenCL backend not compiled in (rebuild with -DBARE_ENABLE_OCL)\n");
        bst = BARE_ERR_ARG;
#endif
    } else if (strcmp(backend_name, "vk") == 0) {
#ifdef BARE_ENABLE_VK
        bst = bare_backend_vk_init(&be, &gpu_ctx, spv_path);
#else
        (void)spv_path;
        fprintf(stderr, "Vulkan backend not compiled in (rebuild with -DBARE_ENABLE_VK)\n");
        bst = BARE_ERR_ARG;
#endif
    } else {
        fprintf(stderr, "Unknown backend: %s\n", backend_name);
        bst = BARE_ERR_ARG;
    }

    if (bst != BARE_OK) {
        fprintf(stderr, "Backend '%s' init failed: %d\n", backend_name, (int)bst);
        posix_pool_destroy(&pool); free(arena_mem); free(blob);
        return 2;
    }

    bare_engine_t eng;
    bare_status_t st = bare_engine_init(&eng, &pal, &be);
    if (st != BARE_OK) {
        fprintf(stderr, "bare_engine_init failed: %d\n", (int)st);
        goto cleanup_err;
    }

    bare_tokenizer_t tok;
    int has_tok = 0;
    if (eng.model.tok_blob && eng.model.tok_bytes > 0u) {
        if (bare_tok_init(&tok, &pal.work_arena, eng.model.tok_blob, eng.model.tok_bytes) == BARE_OK) {
            has_tok = 1;
        }
    }

    if (tok_test_only) {
        if (!has_tok || !prompt_arg) {
            fprintf(stderr, "--tok-roundtrip requires embedded BTOK and --prompt\n");
            goto cleanup_err;
        }
        size_t plen = strlen(prompt_arg);
        uint8_t *pbuf = (uint8_t *)malloc(plen + 1u);
        size_t ulen = unescape_cli_prompt(prompt_arg, pbuf, plen);
        uint32_t ids[2048];
        size_t n_ids = bare_tok_encode(&tok, pbuf, ulen, ids, 2048u);
        printf("ids:");
        for (size_t i = 0; i < n_ids; ++i) printf(" %u", ids[i]);
        printf("\ndecoded:");
        for (size_t i = 0; i < n_ids; ++i) {
            uint32_t dlen = 0u;
            const uint8_t *s = bare_tok_decode(&tok, ids[i], &dlen);
            if (s && dlen > 0u) fwrite(s, 1u, dlen, stdout);
        }
        printf("\n");
        free(pbuf);
        goto cleanup_ok;
    }

    if (prompt_arg && has_tok) {
        uint8_t *pbuf = NULL;
        size_t plen = 0u;
        if (strcmp(prompt_arg, "-") == 0) {
            pbuf = read_stdin_all(&plen);
        } else {
            size_t raw_len = strlen(prompt_arg);
            pbuf = (uint8_t *)malloc(raw_len + 1u);
            if (pbuf) plen = unescape_cli_prompt(prompt_arg, pbuf, raw_len);
        }
        if (!pbuf || plen == 0u) {
            fprintf(stderr, "Empty prompt\n");
            free(pbuf);
            goto cleanup_err;
        }

        uint32_t max_p = eng.model.cfg.max_seq_len;
        uint32_t *pids = (uint32_t *)malloc((size_t)max_p * sizeof(uint32_t));
        size_t n_prompt = bare_tok_encode(&tok, pbuf, plen, pids, max_p);
        free(pbuf);
        if (n_prompt == 0u) {
            fprintf(stderr, "Prompt encoded to 0 tokens\n");
            free(pids);
            goto cleanup_err;
        }

        uint64_t t_pre0 = pal.monotonic_ticks(pal.ctx);
        uint32_t next_tok = 0u;
        uint32_t pos = 0u;
        for (size_t i = 0; i < n_prompt && pos < max_p; ++i, ++pos) {
            st = bare_engine_forward(&eng, pids[i], pos, &next_tok);
            if (st != BARE_OK) { free(pids); goto cleanup_err; }
        }
        uint64_t t_pre1 = pal.monotonic_ticks(pal.ctx);
        free(pids);

        uint32_t gen_count = 0u;
        uint64_t t_gen0 = pal.monotonic_ticks(pal.ctx);
        for (; gen_count < steps && pos < max_p; ++gen_count, ++pos) {
            if (next_tok == tok.eos_id) break;
            uint32_t dlen = 0u;
            const uint8_t *piece = bare_tok_decode(&tok, next_tok, &dlen);
            if (piece && dlen > 0u) {
                fwrite(piece, 1u, dlen, stdout);
                fflush(stdout);
            }
            if (gen_count + 1u < steps && pos + 1u < max_p) {
                st = bare_engine_forward(&eng, next_tok, pos, &next_tok);
                if (st != BARE_OK) goto cleanup_err;
            }
        }
        uint64_t t_gen1 = pal.monotonic_ticks(pal.ctx);
        if (!quiet) {
            double pre_s = (double)(t_pre1 - t_pre0) / (double)pal.tick_freq_hz(pal.ctx);
            double gen_s = (double)(t_gen1 - t_gen0) / (double)pal.tick_freq_hz(pal.ctx);
            fprintf(stderr, "\n[BareLLM backend=%s] prefill=%zu tok (%.1f tok/s) | decode=%u tok (%.1f tok/s)\n",
                    backend_name, n_prompt, (double)n_prompt / (pre_s > 0.0 ? pre_s : 1e-9),
                    gen_count, (double)gen_count / (gen_s > 0.0 ? gen_s : 1e-9));
        }
    } else {
        uint64_t t0 = pal.monotonic_ticks(pal.ctx);
        uint32_t tok_id = start_tok;
        if (!quiet) printf("tokens:");
        for (uint32_t pos = 0; pos < steps; ++pos) {
            uint32_t next_tok = 0u;
            st = bare_engine_forward(&eng, tok_id, pos, &next_tok);
            if (st != BARE_OK) {
                fprintf(stderr, "\nforward failed at pos=%u: %d\n", pos, (int)st);
                goto cleanup_err;
            }
            printf(" %u", next_tok);
            if (pos == 0u && dump_path) {
                uint32_t v = eng.model.cfg.vocab_size;
                float *tmp = (float *)malloc((size_t)v * sizeof(float));
                if (tmp) {
                    be.read_f32(be.ctx, tmp, eng.logits, v);
                    FILE *df = fopen(dump_path, "wb");
                    if (df) { fwrite(tmp, sizeof(float), v, df); fclose(df); }
                    free(tmp);
                }
            }
            tok_id = next_tok;
        }
        uint64_t t1 = pal.monotonic_ticks(pal.ctx);
        double sec = (double)(t1 - t0) / (double)pal.tick_freq_hz(pal.ctx);
        if (!quiet) {
            printf("\nbackend=%s steps=%u threads=%u time_ms=%.3f tok_s=%.2f arena_used_kb=%.1f\n",
                   backend_name, steps, threads, sec * 1000.0,
                   (double)steps / (sec > 0.0 ? sec : 1e-9),
                   (double)pal.work_arena.offset / 1024.0);
        }
    }

cleanup_ok:
#ifdef BARE_ENABLE_OCL
    if (strcmp(backend_name, "ocl") == 0) bare_backend_ocl_destroy(gpu_ctx);
#endif
#ifdef BARE_ENABLE_VK
    if (strcmp(backend_name, "vk") == 0) bare_backend_vk_destroy(gpu_ctx);
#endif
    posix_pool_destroy(&pool);
    free(arena_mem);
    free(blob);
    return 0;

cleanup_err:
#ifdef BARE_ENABLE_OCL
    if (strcmp(backend_name, "ocl") == 0) bare_backend_ocl_destroy(gpu_ctx);
#endif
#ifdef BARE_ENABLE_VK
    if (strcmp(backend_name, "vk") == 0) bare_backend_vk_destroy(gpu_ctx);
#endif
    posix_pool_destroy(&pool);
    free(arena_mem);
    free(blob);
    return 3;
}
