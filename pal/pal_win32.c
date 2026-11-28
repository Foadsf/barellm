#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "barellm_internal.h"

typedef struct {
    CRITICAL_SECTION   cs;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE            *threads;
    uint32_t           n_workers;
    uint64_t           job_gen;
    bare_work_fn       fn;
    void              *fn_ctx;
    size_t             total_tasks;
    size_t             tile_size;
    size_t             next_task;
    uint32_t           workers_active;
    int                shutdown;
} win32_pool_t;

static DWORD WINAPI win32_worker(LPVOID arg) {
    win32_pool_t *p = (win32_pool_t *)arg;
    uint64_t my_gen = 0u;
    EnterCriticalSection(&p->cs);
    for (;;) {
        while (!p->shutdown && p->job_gen == my_gen) {
            SleepConditionVariableCS(&p->cv_start, &p->cs, INFINITE);
        }
        if (p->shutdown) {
            LeaveCriticalSection(&p->cs);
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
            LeaveCriticalSection(&p->cs);
            fn(fctx, start, end);
            EnterCriticalSection(&p->cs);
        }
        if (--p->workers_active == 0u) {
            WakeConditionVariable(&p->cv_done);
        }
    }
    return 0;
}

static void win32_pool_init(win32_pool_t *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    InitializeCriticalSection(&p->cs);
    InitializeConditionVariable(&p->cv_start);
    InitializeConditionVariable(&p->cv_done);
    if (n_threads > 1u) {
        p->n_workers = n_threads - 1u;
        p->threads = (HANDLE *)calloc(p->n_workers, sizeof(HANDLE));
        for (uint32_t i = 0; i < p->n_workers; ++i) {
            p->threads[i] = CreateThread(NULL, 0, win32_worker, p, 0, NULL);
        }
    }
}

static void win32_pool_destroy(win32_pool_t *p) {
    if (p->n_workers > 0u) {
        EnterCriticalSection(&p->cs);
        p->shutdown = 1;
        WakeAllConditionVariable(&p->cv_start);
        LeaveCriticalSection(&p->cs);
        WaitForMultipleObjects(p->n_workers, p->threads, TRUE, INFINITE);
        for (uint32_t i = 0; i < p->n_workers; ++i) CloseHandle(p->threads[i]);
        free(p->threads);
    }
    DeleteCriticalSection(&p->cs);
}

static void win32_parallel_for(void *vctx, size_t n_tasks, size_t tile_size,
                               bare_work_fn fn, void *fn_ctx) {
    win32_pool_t *p = (win32_pool_t *)vctx;
    if (!p || p->n_workers == 0u || n_tasks <= tile_size) {
        fn(fn_ctx, 0u, n_tasks);
        return;
    }
    EnterCriticalSection(&p->cs);
    p->fn             = fn;
    p->fn_ctx         = fn_ctx;
    p->total_tasks    = n_tasks;
    p->tile_size      = tile_size;
    p->next_task      = 0u;
    p->workers_active = p->n_workers;
    p->job_gen++;
    WakeAllConditionVariable(&p->cv_start);

    for (;;) {
        if (p->next_task >= n_tasks) break;
        size_t start = p->next_task;
        size_t end   = start + tile_size;
        if (end > n_tasks) end = n_tasks;
        p->next_task = end;
        LeaveCriticalSection(&p->cs);
        fn(fn_ctx, start, end);
        EnterCriticalSection(&p->cs);
    }
    while (p->workers_active > 0u) {
        SleepConditionVariableCS(&p->cv_done, &p->cs, INFINITE);
    }
    LeaveCriticalSection(&p->cs);
}

static void win32_putc(void *vctx, char c) { (void)vctx; putchar((int)(unsigned char)c); }

static uint64_t win32_ticks(void *vctx) {
    (void)vctx;
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
}

static uint64_t win32_freq(void *vctx) {
    (void)vctx;
    LARGE_INTEGER li;
    QueryPerformanceFrequency(&li);
    return (uint64_t)li.QuadPart;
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
    const char *cl_path      = "kernels\\q8_0_ops.cl";
    const char *spv_path     = "kernels\\q8_0_ops.spv";
    const char *dump_path    = NULL;
    const char *prompt_arg   = NULL;
    uint32_t steps           = 32u;
    uint32_t threads         = 1u;
    uint32_t start_tok       = 1u;
    size_t   arena_mb        = 0u;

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
    }
    if (!model_path) {
        fprintf(stderr, "Usage: barellm.exe --model file.bllm [--backend cpu|ocl|vk] [--threads T] [--steps N] [--prompt TEXT]\n");
        return 1;
    }

    size_t blob_bytes = 0u;
    uint8_t *blob = load_file(model_path, &blob_bytes);
    if (!blob) { fprintf(stderr, "Failed to read %s\n", model_path); return 1; }

    bare_config_t peek_cfg;
    size_t auto_arena = 0u;
    if (bare_header_peek(blob, blob_bytes, &peek_cfg, &auto_arena) != BARE_OK) {
        fprintf(stderr, "Invalid .bllm header\n"); free(blob); return 1;
    }

    int use_gpu = (strcmp(backend_name, "ocl") == 0 || strcmp(backend_name, "vk") == 0);
    size_t arena_cap = (arena_mb > 0u) ? (arena_mb * 1024u * 1024u)
                                       : (use_gpu ? (16u * 1024u * 1024u) : auto_arena);
    uint8_t *arena_mem = (uint8_t *)malloc(arena_cap);
    if (!arena_mem) { fprintf(stderr, "Arena OOM\n"); free(blob); return 1; }

    win32_pool_t pool;
    win32_pool_init(&pool, threads);

    bare_pal_t pal;
    pal.ctx                 = &pool;
    pal.work_arena.base     = arena_mem;
    pal.work_arena.capacity = arena_cap;
    pal.work_arena.offset   = 0u;
    pal.weight_blob         = blob;
    pal.weight_bytes        = blob_bytes;
    pal.parallel_for        = win32_parallel_for;
    pal.console_putc        = win32_putc;
    pal.monotonic_ticks     = win32_ticks;
    pal.tick_freq_hz        = win32_freq;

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
        (void)cl_path; bst = BARE_ERR_ARG;
#endif
    } else if (strcmp(backend_name, "vk") == 0) {
#ifdef BARE_ENABLE_VK
        bst = bare_backend_vk_init(&be, &gpu_ctx, spv_path);
#else
        (void)spv_path; bst = BARE_ERR_ARG;
#endif
    } else {
        bst = BARE_ERR_ARG;
    }

    if (bst != BARE_OK) {
        fprintf(stderr, "Backend '%s' init failed: %d\n", backend_name, (int)bst);
        win32_pool_destroy(&pool); free(arena_mem); free(blob);
        return 2;
    }

    bare_engine_t eng;
    if (bare_engine_init(&eng, &pal, &be) != BARE_OK) {
        fprintf(stderr, "bare_engine_init failed\n");
        win32_pool_destroy(&pool); free(arena_mem); free(blob);
        return 3;
    }

    bare_tokenizer_t tok;
    int has_tok = (eng.model.tok_blob && eng.model.tok_bytes > 0u &&
                   bare_tok_init(&tok, &pal.work_arena, eng.model.tok_blob, eng.model.tok_bytes) == BARE_OK);

    if (prompt_arg && has_tok) {
        size_t raw_len = strlen(prompt_arg);
        uint8_t *pbuf = (uint8_t *)malloc(raw_len + 1u);
        size_t plen = unescape_cli_prompt(prompt_arg, pbuf, raw_len);
        uint32_t max_p = eng.model.cfg.max_seq_len;
        uint32_t *pids = (uint32_t *)malloc((size_t)max_p * sizeof(uint32_t));
        size_t n_prompt = bare_tok_encode(&tok, pbuf, plen, pids, max_p);
        free(pbuf);
        uint32_t next_tok = 0u, pos = 0u;
        for (size_t i = 0; i < n_prompt && pos < max_p; ++i, ++pos) {
            bare_engine_forward(&eng, pids[i], pos, &next_tok);
        }
        free(pids);
        for (uint32_t g = 0; g < steps && pos < max_p; ++g, ++pos) {
            if (next_tok == tok.eos_id) break;
            uint32_t dlen = 0u;
            const uint8_t *piece = bare_tok_decode(&tok, next_tok, &dlen);
            if (piece && dlen > 0u) { fwrite(piece, 1u, dlen, stdout); fflush(stdout); }
            if (g + 1u < steps && pos + 1u < max_p) {
                bare_engine_forward(&eng, next_tok, pos, &next_tok);
            }
        }
        printf("\n");
    } else {
        uint64_t t0 = pal.monotonic_ticks(pal.ctx);
        uint32_t tok_id = start_tok;
        printf("tokens:");
        for (uint32_t pos = 0; pos < steps; ++pos) {
            uint32_t next_tok = 0u;
            bare_engine_forward(&eng, tok_id, pos, &next_tok);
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
        printf("\nbackend=%s steps=%u threads=%u time_ms=%.3f tok_s=%.2f\n",
               backend_name, steps, threads, sec * 1000.0,
               (double)steps / (sec > 0.0 ? sec : 1e-9));
    }

#ifdef BARE_ENABLE_OCL
    if (strcmp(backend_name, "ocl") == 0) bare_backend_ocl_destroy(gpu_ctx);
#endif
#ifdef BARE_ENABLE_VK
    if (strcmp(backend_name, "vk") == 0) bare_backend_vk_destroy(gpu_ctx);
#endif
    win32_pool_destroy(&pool);
    free(arena_mem);
    free(blob);
    return 0;
}
