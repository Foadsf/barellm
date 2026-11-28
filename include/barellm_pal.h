#ifndef BARELLM_PAL_H
#define BARELLM_PAL_H

#include "barellm_types.h"

typedef void (*bare_work_fn)(void *ctx, size_t start, size_t end);

typedef struct {
    void          *ctx;
    bare_arena_t   work_arena;
    const uint8_t *weight_blob;
    size_t         weight_bytes;
    void     (*parallel_for)(void *pal_ctx, size_t n_tasks, size_t tile_size,
                             bare_work_fn fn, void *fn_ctx);
    void     (*console_putc)(void *pal_ctx, char c);
    uint64_t (*monotonic_ticks)(void *pal_ctx);
    uint64_t (*tick_freq_hz)(void *pal_ctx);
} bare_pal_t;

#endif
