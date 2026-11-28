#include "barellm_internal.h"

void bare_memset(void *dst, uint8_t val, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) {
        p[i] = val;
    }
}

void bare_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

void *bare_arena_alloc(bare_arena_t *arena, size_t bytes, size_t align) {
    if (!arena || !arena->base || bytes == 0u) {
        return NULL;
    }
    if (align < 8u) {
        align = 8u;
    }
    uintptr_t cur = (uintptr_t)(arena->base + arena->offset);
    uintptr_t aligned = (cur + (align - 1u)) & ~(uintptr_t)(align - 1u);
    size_t pad = (size_t)(aligned - cur);
    if (pad > arena->capacity - arena->offset ||
        bytes > arena->capacity - arena->offset - pad) {
        return NULL;
    }
    arena->offset += pad + bytes;
    return (void *)aligned;
}
