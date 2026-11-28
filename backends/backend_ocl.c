#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  typedef HMODULE dyn_lib_t;
  #define DYN_OPEN(name)      LoadLibraryA(name)
  #define DYN_SYM(lib, sym)   GetProcAddress((lib), (sym))
  #define DYN_CLOSE(lib)      FreeLibrary(lib)
  #define CL_API_CALL         __stdcall
#else
  #include <dlfcn.h>
  typedef void *dyn_lib_t;
  #define DYN_OPEN(name)      dlopen((name), RTLD_NOW | RTLD_LOCAL)
  #define DYN_SYM(lib, sym)   dlsym((lib), (sym))
  #define DYN_CLOSE(lib)      dlclose(lib)
  #define CL_API_CALL
#endif

#include "barellm_backend.h"

typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_mem;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_event;

#define CL_DEVICE_TYPE_GPU      (1ULL << 2)
#define CL_DEVICE_TYPE_ALL      0xFFFFFFFFULL
#define CL_DEVICE_NAME          0x102Bu
#define CL_MEM_READ_WRITE       (1ULL << 0)
#define CL_MEM_READ_ONLY        (1ULL << 2)
#define CL_MEM_ALLOC_HOST_PTR   (1ULL << 4)
#define CL_MEM_COPY_HOST_PTR    (1ULL << 5)
#define CL_PROGRAM_BUILD_LOG    0x1183u

typedef cl_int (CL_API_CALL *pfn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (CL_API_CALL *pfn_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (CL_API_CALL *pfn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (CL_API_CALL *pfn_clCreateContext)(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (CL_API_CALL *pfn_clCreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_mem (CL_API_CALL *pfn_clCreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_program (CL_API_CALL *pfn_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (CL_API_CALL *pfn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (CL_API_CALL *pfn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel (CL_API_CALL *pfn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_int (CL_API_CALL *pfn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_API_CALL *pfn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *pfn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *pfn_clFinish)(cl_command_queue);
typedef cl_int (CL_API_CALL *pfn_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_API_CALL *pfn_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_API_CALL *pfn_clReleaseProgram)(cl_program);
typedef cl_int (CL_API_CALL *pfn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (CL_API_CALL *pfn_clReleaseContext)(cl_context);

enum {
    OCL_K_EMBED = 0, OCL_K_QUANT, OCL_K_GEMV, OCL_K_RMS, OCL_K_ROPE,
    OCL_K_KV, OCL_K_GQA, OCL_K_SWIGLU, OCL_K_ADD, OCL_K_ARGMAX, OCL_K_COUNT
};
static const char *const k_names[OCL_K_COUNT] = {
    "k_embed_lookup", "k_quantize_q8", "k_gemv_q8", "k_rmsnorm", "k_rope_qk",
    "k_kv_update", "k_gqa_attention", "k_swiglu_mul", "k_vec_add", "k_argmax_u32"
};

#define OCL_MAX_BUFS 2048u

typedef struct {
    dyn_lib_t        lib;
    cl_context       ctx;
    cl_command_queue q;
    cl_program       prog;
    cl_kernel        k[OCL_K_COUNT];
    cl_mem           bufs[OCL_MAX_BUFS];
    uint32_t         n_bufs;
    cl_mem           argmax_mem;
    pfn_clGetPlatformIDs          clGetPlatformIDs;
    pfn_clGetDeviceIDs            clGetDeviceIDs;
    pfn_clGetDeviceInfo           clGetDeviceInfo;
    pfn_clCreateContext           clCreateContext;
    pfn_clCreateCommandQueue      clCreateCommandQueue;
    pfn_clCreateBuffer            clCreateBuffer;
    pfn_clCreateProgramWithSource clCreateProgramWithSource;
    pfn_clBuildProgram            clBuildProgram;
    pfn_clGetProgramBuildInfo     clGetProgramBuildInfo;
    pfn_clCreateKernel            clCreateKernel;
    pfn_clSetKernelArg            clSetKernelArg;
    pfn_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
    pfn_clEnqueueReadBuffer       clEnqueueReadBuffer;
    pfn_clFinish                  clFinish;
    pfn_clReleaseMemObject        clReleaseMemObject;
    pfn_clReleaseKernel           clReleaseKernel;
    pfn_clReleaseProgram          clReleaseProgram;
    pfn_clReleaseCommandQueue     clReleaseCommandQueue;
    pfn_clReleaseContext          clReleaseContext;
} bare_ocl_ctx_t;

static cl_mem ocl_mem(const bare_ocl_ctx_t *c, bare_buf_t b) {
    return c->bufs[b.device_id - 1u];
}

static size_t round_up(size_t n, size_t m) { return ((n + m - 1u) / m) * m; }

static bare_buf_t ocl_alloc_common(bare_ocl_ctx_t *c, size_t bytes,
                                   const void *init_data, cl_bitfield rw_flag) {
    bare_buf_t out = { NULL, NULL, 0u, 0u };
    if (c->n_bufs >= OCL_MAX_BUFS || bytes == 0u) return out;
    cl_int err = 0;
    void *host_copy = NULL;
    if (init_data) {
        host_copy = malloc(bytes);
        if (!host_copy) return out;
        memcpy(host_copy, init_data, bytes);
    }
    cl_bitfield flags = rw_flag | CL_MEM_ALLOC_HOST_PTR | (host_copy ? CL_MEM_COPY_HOST_PTR : 0ULL);
    cl_mem m = c->clCreateBuffer(c->ctx, flags, bytes, host_copy, &err);
    if (err != 0 || !m) {
        flags = rw_flag | (host_copy ? CL_MEM_COPY_HOST_PTR : 0ULL);
        m = c->clCreateBuffer(c->ctx, flags, bytes, host_copy, &err);
    }
    free(host_copy);
    if (err != 0 || !m) return out;
    c->bufs[c->n_bufs++] = m;
    out.bytes     = bytes;
    out.device_id = c->n_bufs;
    return out;
}

static bare_buf_t ocl_alloc_ro(void *vctx, size_t bytes, const void *init_data) {
    return ocl_alloc_common((bare_ocl_ctx_t *)vctx, bytes, init_data, CL_MEM_READ_ONLY);
}

static bare_buf_t ocl_alloc_rw(void *vctx, size_t bytes) {
    return ocl_alloc_common((bare_ocl_ctx_t *)vctx, bytes, NULL, CL_MEM_READ_WRITE);
}

static void ocl_run(bare_ocl_ctx_t *c, int kid, size_t gsize, size_t lsize) {
    c->clEnqueueNDRangeKernel(c->q, c->k[kid], 1u, NULL, &gsize, &lsize, 0u, NULL, NULL);
}

static void ocl_embed_lookup(void *vctx, bare_buf_t dst, const bare_q8_tensor_t *emb, uint32_t tok) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, dst), b1 = ocl_mem(c, emb->quants), b2 = ocl_mem(c, emb->scales);
    uint32_t cols = emb->cols;
    c->clSetKernelArg(c->k[OCL_K_EMBED], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_EMBED], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_EMBED], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_EMBED], 3u, sizeof(uint32_t), &tok);
    c->clSetKernelArg(c->k[OCL_K_EMBED], 4u, sizeof(uint32_t), &cols);
    ocl_run(c, OCL_K_EMBED, round_up(cols >> 2, 64u), 64u);
}

static void ocl_quantize_q8(void *vctx, bare_q8_tensor_t *dst_q8, bare_buf_t src, uint32_t n) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, dst_q8->quants), b1 = ocl_mem(c, dst_q8->scales), b2 = ocl_mem(c, src);
    uint32_t nb = n / BLLM_Q8_BLOCK;
    c->clSetKernelArg(c->k[OCL_K_QUANT], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_QUANT], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_QUANT], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_QUANT], 3u, sizeof(uint32_t), &nb);
    ocl_run(c, OCL_K_QUANT, round_up(nb, 64u), 64u);
}

static void ocl_gemv_q8(void *vctx, bare_buf_t y, const bare_q8_tensor_t *w, const bare_q8_tensor_t *x) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, y), b1 = ocl_mem(c, w->quants), b2 = ocl_mem(c, w->scales);
    cl_mem b3 = ocl_mem(c, x->quants), b4 = ocl_mem(c, x->scales);
    uint32_t rows = w->rows, nb = w->cols / BLLM_Q8_BLOCK;
    c->clSetKernelArg(c->k[OCL_K_GEMV], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 3u, sizeof(cl_mem), &b3);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 4u, sizeof(cl_mem), &b4);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 5u, sizeof(uint32_t), &rows);
    c->clSetKernelArg(c->k[OCL_K_GEMV], 6u, sizeof(uint32_t), &nb);
    size_t groups = rows < 32768u ? rows : 32768u;
    ocl_run(c, OCL_K_GEMV, groups * 64u, 64u);
}

static void ocl_rmsnorm(void *vctx, bare_buf_t y, bare_buf_t x, bare_buf_t g,
                        uint32_t n, uint32_t n_groups, float eps) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, y), b1 = ocl_mem(c, x), b2 = ocl_mem(c, g);
    c->clSetKernelArg(c->k[OCL_K_RMS], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_RMS], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_RMS], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_RMS], 3u, sizeof(uint32_t), &n);
    c->clSetKernelArg(c->k[OCL_K_RMS], 4u, sizeof(uint32_t), &n_groups);
    c->clSetKernelArg(c->k[OCL_K_RMS], 5u, sizeof(float), &eps);
    ocl_run(c, OCL_K_RMS, (size_t)n_groups * 64u, 64u);
}

static void ocl_rope_qk(void *vctx, bare_buf_t q, bare_buf_t k, uint32_t pos,
                        uint32_t nh, uint32_t nkvh, uint32_t hd, float log_theta) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, q), b1 = ocl_mem(c, k);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 2u, sizeof(uint32_t), &pos);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 3u, sizeof(uint32_t), &nh);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 4u, sizeof(uint32_t), &nkvh);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 5u, sizeof(uint32_t), &hd);
    c->clSetKernelArg(c->k[OCL_K_ROPE], 6u, sizeof(float), &log_theta);
    ocl_run(c, OCL_K_ROPE, round_up(hd >> 1, 64u), 64u);
}

static void ocl_kv_update(void *vctx, bare_buf_t kc, bare_buf_t vc, bare_buf_t k,
                          bare_buf_t v, uint32_t pos, uint32_t kv_dim) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, kc), b1 = ocl_mem(c, vc), b2 = ocl_mem(c, k), b3 = ocl_mem(c, v);
    c->clSetKernelArg(c->k[OCL_K_KV], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_KV], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_KV], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_KV], 3u, sizeof(cl_mem), &b3);
    c->clSetKernelArg(c->k[OCL_K_KV], 4u, sizeof(uint32_t), &pos);
    c->clSetKernelArg(c->k[OCL_K_KV], 5u, sizeof(uint32_t), &kv_dim);
    ocl_run(c, OCL_K_KV, round_up(kv_dim, 64u), 64u);
}

static void ocl_gqa_attention(void *vctx, bare_buf_t out, bare_buf_t att, bare_buf_t q,
                              bare_buf_t kc, bare_buf_t vc, uint32_t pos, uint32_t max_seq,
                              uint32_t nh, uint32_t nkvh, uint32_t hd) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, out), b1 = ocl_mem(c, att), b2 = ocl_mem(c, q);
    cl_mem b3 = ocl_mem(c, kc),  b4 = ocl_mem(c, vc);
    c->clSetKernelArg(c->k[OCL_K_GQA], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_GQA], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_GQA], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_GQA], 3u, sizeof(cl_mem), &b3);
    c->clSetKernelArg(c->k[OCL_K_GQA], 4u, sizeof(cl_mem), &b4);
    c->clSetKernelArg(c->k[OCL_K_GQA], 5u, sizeof(uint32_t), &pos);
    c->clSetKernelArg(c->k[OCL_K_GQA], 6u, sizeof(uint32_t), &max_seq);
    c->clSetKernelArg(c->k[OCL_K_GQA], 7u, sizeof(uint32_t), &nh);
    c->clSetKernelArg(c->k[OCL_K_GQA], 8u, sizeof(uint32_t), &nkvh);
    c->clSetKernelArg(c->k[OCL_K_GQA], 9u, sizeof(uint32_t), &hd);
    ocl_run(c, OCL_K_GQA, (size_t)nh * 64u, 64u);
}

static void ocl_swiglu_mul(void *vctx, bare_buf_t y, bare_buf_t g, bare_buf_t u, uint32_t n) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, y), b1 = ocl_mem(c, g), b2 = ocl_mem(c, u);
    c->clSetKernelArg(c->k[OCL_K_SWIGLU], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_SWIGLU], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_SWIGLU], 2u, sizeof(cl_mem), &b2);
    c->clSetKernelArg(c->k[OCL_K_SWIGLU], 3u, sizeof(uint32_t), &n);
    ocl_run(c, OCL_K_SWIGLU, round_up(n, 64u), 64u);
}

static void ocl_vec_add(void *vctx, bare_buf_t dst, bare_buf_t src, uint32_t n) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b0 = ocl_mem(c, dst), b1 = ocl_mem(c, src);
    c->clSetKernelArg(c->k[OCL_K_ADD], 0u, sizeof(cl_mem), &b0);
    c->clSetKernelArg(c->k[OCL_K_ADD], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_ADD], 2u, sizeof(uint32_t), &n);
    ocl_run(c, OCL_K_ADD, round_up(n, 64u), 64u);
}

static uint32_t ocl_argmax_u32(void *vctx, bare_buf_t logits, uint32_t n) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    cl_mem b1 = ocl_mem(c, logits);
    c->clSetKernelArg(c->k[OCL_K_ARGMAX], 0u, sizeof(cl_mem), &c->argmax_mem);
    c->clSetKernelArg(c->k[OCL_K_ARGMAX], 1u, sizeof(cl_mem), &b1);
    c->clSetKernelArg(c->k[OCL_K_ARGMAX], 2u, sizeof(uint32_t), &n);
    ocl_run(c, OCL_K_ARGMAX, 256u, 256u);
    uint32_t out = 0u;
    c->clEnqueueReadBuffer(c->q, c->argmax_mem, 1u, 0u, sizeof(uint32_t), &out, 0u, NULL, NULL);
    return out;
}

static void ocl_read_f32(void *vctx, float *host_dst, bare_buf_t src, uint32_t n) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    c->clEnqueueReadBuffer(c->q, ocl_mem(c, src), 1u, 0u, (size_t)n * sizeof(float),
                           host_dst, 0u, NULL, NULL);
}

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    char *s = (char *)malloc((size_t)sz + 1u);
    if (!s || fread(s, 1u, (size_t)sz, f) != (size_t)sz) {
        free(s); fclose(f); return NULL;
    }
    s[sz] = '\0';
    fclose(f);
    *out_len = (size_t)sz;
    return s;
}

#define LOAD_CL(fn) do { \
    void *sym_ = (void *)(uintptr_t)DYN_SYM(c->lib, #fn); \
    if (!sym_) return BARE_ERR_FORMAT; \
    memcpy(&c->fn, &sym_, sizeof(c->fn)); \
} while (0)

bare_status_t bare_backend_ocl_init(bare_backend_t *out, void **ctx_out, const char *cl_path) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)calloc(1u, sizeof(*c));
    if (!c) return BARE_ERR_OOM;

#if defined(_WIN32)
    c->lib = DYN_OPEN("OpenCL.dll");
#else
    c->lib = DYN_OPEN("libOpenCL.so.1");
    if (!c->lib) c->lib = DYN_OPEN("libOpenCL.so");
#endif
    if (!c->lib) { free(c); return BARE_ERR_FORMAT; }

    LOAD_CL(clGetPlatformIDs); LOAD_CL(clGetDeviceIDs); LOAD_CL(clGetDeviceInfo);
    LOAD_CL(clCreateContext); LOAD_CL(clCreateCommandQueue); LOAD_CL(clCreateBuffer);
    LOAD_CL(clCreateProgramWithSource); LOAD_CL(clBuildProgram); LOAD_CL(clGetProgramBuildInfo);
    LOAD_CL(clCreateKernel); LOAD_CL(clSetKernelArg); LOAD_CL(clEnqueueNDRangeKernel);
    LOAD_CL(clEnqueueReadBuffer); LOAD_CL(clFinish); LOAD_CL(clReleaseMemObject);
    LOAD_CL(clReleaseKernel); LOAD_CL(clReleaseProgram); LOAD_CL(clReleaseCommandQueue);
    LOAD_CL(clReleaseContext);

    cl_platform_id plats[8]; cl_uint n_plats = 0u;
    if (c->clGetPlatformIDs(8u, plats, &n_plats) != 0 || n_plats == 0u) return BARE_ERR_FORMAT;
    cl_device_id dev = NULL; cl_uint n_devs = 0u;
    for (cl_uint p = 0; p < n_plats && !dev; ++p) {
        if (c->clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 1u, &dev, &n_devs) == 0 && n_devs > 0u) break;
    }
    if (!dev) {
        c->clGetDeviceIDs(plats[0], CL_DEVICE_TYPE_ALL, 1u, &dev, &n_devs);
    }
    if (!dev) return BARE_ERR_FORMAT;

    char dname[128] = {0};
    c->clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname) - 1u, dname, NULL);
    fprintf(stderr, "[OpenCL] Device: %s\n", dname);

    cl_int err = 0;
    c->ctx = c->clCreateContext(NULL, 1u, &dev, NULL, NULL, &err);
    if (err != 0) return BARE_ERR_FORMAT;
    c->q = c->clCreateCommandQueue(c->ctx, dev, 0ULL, &err);
    if (err != 0) return BARE_ERR_FORMAT;

    size_t src_len = 0u;
    char *src = read_text_file(cl_path ? cl_path : "kernels/q8_0_ops.cl", &src_len);
    if (!src) return BARE_ERR_FORMAT;
    const char *srcs[1] = { src };
    c->prog = c->clCreateProgramWithSource(c->ctx, 1u, srcs, &src_len, &err);
    free(src);
    if (err != 0) return BARE_ERR_FORMAT;

    err = c->clBuildProgram(c->prog, 1u, &dev, "-cl-std=CL1.2 -cl-mad-enable", NULL, NULL);
    if (err != 0) {
        size_t log_sz = 0u;
        c->clGetProgramBuildInfo(c->prog, dev, CL_PROGRAM_BUILD_LOG, 0u, NULL, &log_sz);
        char *log = (char *)calloc(1u, log_sz + 1u);
        if (log) {
            c->clGetProgramBuildInfo(c->prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log, NULL);
            fprintf(stderr, "[OpenCL] Build log:\n%s\n", log);
            free(log);
        }
        return BARE_ERR_FORMAT;
    }
    for (int i = 0; i < OCL_K_COUNT; ++i) {
        c->k[i] = c->clCreateKernel(c->prog, k_names[i], &err);
        if (err != 0) return BARE_ERR_FORMAT;
    }
    c->argmax_mem = c->clCreateBuffer(c->ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err);
    if (err != 0) return BARE_ERR_OOM;

    out->ctx           = c;
    out->alloc_ro_buf  = ocl_alloc_ro;
    out->alloc_rw_buf  = ocl_alloc_rw;
    out->embed_lookup  = ocl_embed_lookup;
    out->quantize_q8   = ocl_quantize_q8;
    out->gemv_q8       = ocl_gemv_q8;
    out->rmsnorm       = ocl_rmsnorm;
    out->rope_qk       = ocl_rope_qk;
    out->kv_update     = ocl_kv_update;
    out->gqa_attention = ocl_gqa_attention;
    out->swiglu_mul    = ocl_swiglu_mul;
    out->vec_add       = ocl_vec_add;
    out->argmax_u32    = ocl_argmax_u32;
    out->read_f32      = ocl_read_f32;
    *ctx_out = c;
    return BARE_OK;
}

void bare_backend_ocl_destroy(void *vctx) {
    bare_ocl_ctx_t *c = (bare_ocl_ctx_t *)vctx;
    if (!c) return;
    c->clFinish(c->q);
    for (uint32_t i = 0; i < c->n_bufs; ++i) c->clReleaseMemObject(c->bufs[i]);
    if (c->argmax_mem) c->clReleaseMemObject(c->argmax_mem);
    for (int i = 0; i < OCL_K_COUNT; ++i) if (c->k[i]) c->clReleaseKernel(c->k[i]);
    if (c->prog) c->clReleaseProgram(c->prog);
    if (c->q)    c->clReleaseCommandQueue(c->q);
    if (c->ctx)  c->clReleaseContext(c->ctx);
    if (c->lib)  DYN_CLOSE(c->lib);
    free(c);
}
