#ifndef BARELLM_TYPES_H
#define BARELLM_TYPES_H

#include <stddef.h>
#include <stdint.h>

#define BLLM_MAGIC         0x4D4C4C42u /* "BLLM" little-endian */
#define BLLM_VERSION       1u
#define BLLM_HEADER_BYTES  64u
#define BLLM_ALIGN_BYTES   64u
#define BLLM_Q8_BLOCK      32u

#define BLLM_FLAG_QK_NORM  (1u << 0)
#define BLLM_FLAG_TIE_EMB  (1u << 1)

#define BTOK_MAGIC         0x4B4F5442u /* "BTOK" little-endian */
#define BTOK_VERSION       1u

typedef enum {
    BARE_OK = 0,
    BARE_ERR_ARG = -1,
    BARE_ERR_FORMAT = -2,
    BARE_ERR_OOM = -3,
    BARE_ERR_RANGE = -4
} bare_status_t;

typedef struct {
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t flags;
    float    rms_eps;
    float    rope_theta;
} bare_config_t;

typedef struct {
    uint8_t *base;
    size_t   capacity;
    size_t   offset;
} bare_arena_t;

typedef struct {
    void       *rw;
    const void *ro;
    size_t      bytes;
    uint64_t    device_id;
} bare_buf_t;

typedef struct {
    bare_buf_t quants; /* int8_t[rows * cols]       */
    bare_buf_t scales; /* float[rows * (cols / 32)] */
    uint32_t   rows;
    uint32_t   cols;
} bare_q8_tensor_t;

#endif
