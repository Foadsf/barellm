/* Single-source OpenCL 1.2 + Vulkan SPIR-V (via clspv) kernels for BareLLM.
   Q8_0 quant buffers are stored as packed little-endian int32 (4x int8 per word,
   8 words = 32 elements = 1 Q8_0 block). */

static inline int sdot_packed4(int w, int x) {
    int w0 = (w << 24) >> 24, x0 = (x << 24) >> 24;
    int w1 = (w << 16) >> 24, x1 = (x << 16) >> 24;
    int w2 = (w <<  8) >> 24, x2 = (x <<  8) >> 24;
    int w3 =  w        >> 24, x3 =  x        >> 24;
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_embed_lookup(__global float *dst,
                    __global const int *emb_q,
                    __global const float *emb_s,
                    uint token_id, uint cols) {
    uint wid = (uint)get_global_id(0);
    uint n_words = cols >> 2;
    if (wid >= n_words) return;

    uint n_blocks = cols >> 5;
    uint block_id = wid >> 3;
    int  w = emb_q[token_id * n_words + wid];
    float sc = emb_s[token_id * n_blocks + block_id];

    uint out_i = wid << 2;
    dst[out_i + 0u] = (float)((w << 24) >> 24) * sc;
    dst[out_i + 1u] = (float)((w << 16) >> 24) * sc;
    dst[out_i + 2u] = (float)((w <<  8) >> 24) * sc;
    dst[out_i + 3u] = (float)( w        >> 24) * sc;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_quantize_q8(__global int *dst_q,
                   __global float *dst_s,
                   __global const float *src,
                   uint n_blocks) {
    uint b = (uint)get_global_id(0);
    if (b >= n_blocks) return;

    uint base = b << 5;
    float amax = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        amax = fmax(amax, fabs(src[base + i]));
    }
    float scale = amax * (1.0f / 127.0f);
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst_s[b] = scale;

    uint wbase = b << 3;
    for (uint w = 0u; w < 8u; ++w) {
        uint idx = base + (w << 2);
        int packed = 0;
        for (uint k = 0u; k < 4u; ++k) {
            float v = src[idx + k] * inv_s;
            int iv = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            iv = clamp(iv, -127, 127);
            packed |= (iv & 0xFF) << (k << 3);
        }
        dst_q[wbase + w] = packed;
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_gemv_q8(__global float *y,
               __global const int *w_q,
               __global const float *w_s,
               __global const int *x_q,
               __global const float *x_s,
               uint rows, uint n_blocks) {
    __local float smem[64];
    uint lid = (uint)get_local_id(0);
    uint n_words_row = n_blocks << 3;

    for (uint r = (uint)get_group_id(0); r < rows; r += (uint)get_num_groups(0)) {
        uint wq_row = r * n_words_row;
        uint ws_row = r * n_blocks;
        float acc = 0.0f;
        for (uint b = lid; b < n_blocks; b += 64u) {
            uint wb = wq_row + (b << 3);
            uint xb = b << 3;
            int isum = 0;
            for (uint k = 0u; k < 8u; ++k) {
                isum += sdot_packed4(w_q[wb + k], x_q[xb + k]);
            }
            acc += (float)isum * (w_s[ws_row + b] * x_s[b]);
        }
        smem[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint s = 32u; s > 0u; s >>= 1) {
            if (lid < s) smem[lid] += smem[lid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0u) {
            y[r] = smem[0];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_rmsnorm(__global float *y,
               __global const float *x,
               __global const float *g,
               uint n, uint n_groups, float eps) {
    __local float smem[64];
    uint grp = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    if (grp >= n_groups) return;

    uint base = grp * n;
    float ss = 0.0f;
    for (uint i = lid; i < n; i += 64u) {
        float v = x[base + i];
        ss += v * v;
    }
    smem[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_rms = rsqrt(smem[0] / (float)n + eps);
    for (uint i = lid; i < n; i += 64u) {
        y[base + i] = x[base + i] * inv_rms * g[i];
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_rope_qk(__global float *q,
               __global float *k,
               uint pos, uint n_heads, uint n_kv_heads, uint head_dim,
               float log_theta) {
    uint i = (uint)get_global_id(0);
    uint half_hd = head_dim >> 1;
    if (i >= half_hd) return;

    float inv_freq = exp(-((float)(2u * i) / (float)head_dim) * log_theta);
    float ang = (float)pos * inv_freq;
    float s = sin(ang);
    float c = cos(ang);

    for (uint h = 0u; h < n_heads; ++h) {
        uint base = h * head_dim;
        float v0 = q[base + i];
        float v1 = q[base + i + half_hd];
        q[base + i]           = v0 * c - v1 * s;
        q[base + i + half_hd] = v0 * s + v1 * c;
    }
    for (uint h = 0u; h < n_kv_heads; ++h) {
        uint base = h * head_dim;
        float v0 = k[base + i];
        float v1 = k[base + i + half_hd];
        k[base + i]           = v0 * c - v1 * s;
        k[base + i + half_hd] = v0 * s + v1 * c;
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_kv_update(__global float *k_cache,
                 __global float *v_cache,
                 __global const float *k,
                 __global const float *v,
                 uint pos, uint kv_dim) {
    uint i = (uint)get_global_id(0);
    if (i >= kv_dim) return;
    uint off = pos * kv_dim + i;
    k_cache[off] = k[i];
    v_cache[off] = v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_gqa_attention(__global float *out,
                     __global float *att_scratch,
                     __global const float *q,
                     __global const float *k_cache,
                     __global const float *v_cache,
                     uint pos, uint max_seq, uint n_heads,
                     uint n_kv_heads, uint head_dim) {
    __local float smem[64];
    uint h = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    if (h >= n_heads) return;

    uint kv_mul = n_heads / n_kv_heads;
    uint kv_h   = h / kv_mul;
    uint kv_dim = n_kv_heads * head_dim;
    uint q_base = h * head_dim;
    uint a_base = h * max_seq;
    float inv_sqrt_hd = rsqrt((float)head_dim);

    float local_max = -3.4028234e38f;
    for (uint t = lid; t <= pos; t += 64u) {
        uint k_base = t * kv_dim + kv_h * head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < head_dim; ++d) {
            dot += q[q_base + d] * k_cache[k_base + d];
        }
        float sc = dot * inv_sqrt_hd;
        att_scratch[a_base + t] = sc;
        local_max = fmax(local_max, sc);
    }
    smem[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (lid < s) smem[lid] = fmax(smem[lid], smem[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_s = smem[0];

    float local_sum = 0.0f;
    for (uint t = lid; t <= pos; t += 64u) {
        float e = exp(att_scratch[a_base + t] - max_s);
        att_scratch[a_base + t] = e;
        local_sum += e;
    }
    smem[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 32u; s > 0u; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sum = 1.0f / smem[0];

    for (uint d = lid; d < head_dim; d += 64u) {
        float acc = 0.0f;
        for (uint t = 0u; t <= pos; ++t) {
            float w = att_scratch[a_base + t] * inv_sum;
            acc += w * v_cache[t * kv_dim + kv_h * head_dim + d];
        }
        out[q_base + d] = acc;
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_swiglu_mul(__global float *y,
                  __global const float *gate,
                  __global const float *up,
                  uint n) {
    uint i = (uint)get_global_id(0);
    if (i >= n) return;
    float g = gate[i];
    y[i] = (g / (1.0f + exp(-g))) * up[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_vec_add(__global float *dst,
               __global const float *src,
               uint n) {
    uint i = (uint)get_global_id(0);
    if (i >= n) return;
    dst[i] += src[i];
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void k_argmax_u32(__global uint *out_id,
                  __global const float *logits,
                  uint n) {
    __local float s_val[256];
    __local uint  s_idx[256];
    uint lid = (uint)get_local_id(0);

    float best_v = -3.4028234e38f;
    uint  best_i = 0u;
    for (uint i = lid; i < n; i += 256u) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[lid] = best_v;
    s_idx[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (lid < s) {
            if (s_val[lid + s] > s_val[lid] ||
                (s_val[lid + s] == s_val[lid] && s_idx[lid + s] < s_idx[lid])) {
                s_val[lid] = s_val[lid + s];
                s_idx[lid] = s_idx[lid + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        out_id[0] = s_idx[0];
    }
}
