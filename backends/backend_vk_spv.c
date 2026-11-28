#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  typedef HMODULE vk_lib_t;
  #define VK_OPEN()         LoadLibraryA("vulkan-1.dll")
  #define VK_SYM(lib, sym)  GetProcAddress((lib), (sym))
  #define VK_CLOSE(lib)     FreeLibrary(lib)
#else
  #include <dlfcn.h>
  typedef void *vk_lib_t;
  #define VK_OPEN()         dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL)
  #define VK_SYM(lib, sym)  dlsym((lib), (sym))
  #define VK_CLOSE(lib)     dlclose(lib)
#endif

#include "barellm_backend.h"
#ifdef BARE_EMBED_SPV
#include "q8_0_spv_blobs.h"
#endif

enum {
    VK_K_EMBED = 0, VK_K_QUANT, VK_K_GEMV, VK_K_RMS, VK_K_ROPE,
    VK_K_KV, VK_K_GQA, VK_K_SWIGLU, VK_K_ADD, VK_K_ARGMAX, VK_K_COUNT
};
static const char *const vk_k_names[VK_K_COUNT] = {
    "k_embed_lookup", "k_quantize_q8", "k_gemv_q8", "k_rmsnorm", "k_rope_qk",
    "k_kv_update", "k_gqa_attention", "k_swiglu_mul", "k_vec_add", "k_argmax_u32"
};
static const uint32_t vk_k_nbufs[VK_K_COUNT] = { 3, 3, 5, 3, 2, 4, 5, 3, 2, 2 };
static const uint32_t vk_k_pc_sz[VK_K_COUNT] = { 8, 4, 8, 12, 20, 8, 20, 4, 4, 4 };

#define VK_MAX_BUFS 2048u

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    size_t         bytes;
    void          *mapped;
} vk_buf_rec_t;

typedef struct {
    vk_lib_t               lib;
    VkInstance             inst;
    VkPhysicalDevice       pdev;
    VkDevice               dev;
    VkQueue                queue;
    uint32_t               qfam;
    VkCommandPool          cpool;
    VkCommandBuffer        cmd;
    VkFence                fence;
    VkDescriptorPool       dpool;
    VkShaderModule         shader;
    VkDescriptorSetLayout  dsl[VK_K_COUNT];
    VkPipelineLayout       pl[VK_K_COUNT];
    VkPipeline             pipe[VK_K_COUNT];
    VkPhysicalDeviceMemoryProperties mem_props;
    vk_buf_rec_t           bufs[VK_MAX_BUFS];
    uint32_t               n_bufs;
    vk_buf_rec_t           argmax_dev;
    vk_buf_rec_t           readback_host;
    int                    cmd_recording;

    PFN_vkGetInstanceProcAddr                  vkGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr                    vkGetDeviceProcAddr;
    PFN_vkCreateInstance                       vkCreateInstance;
    PFN_vkDestroyInstance                      vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices             vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties          vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties    vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkCreateDevice                         vkCreateDevice;
    PFN_vkDestroyDevice                        vkDestroyDevice;
    PFN_vkGetDeviceQueue                       vkGetDeviceQueue;
    PFN_vkCreateCommandPool                    vkCreateCommandPool;
    PFN_vkDestroyCommandPool                   vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers               vkAllocateCommandBuffers;
    PFN_vkBeginCommandBuffer                   vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer                     vkEndCommandBuffer;
    PFN_vkResetCommandBuffer                   vkResetCommandBuffer;
    PFN_vkQueueSubmit                          vkQueueSubmit;
    PFN_vkCreateFence                          vkCreateFence;
    PFN_vkDestroyFence                         vkDestroyFence;
    PFN_vkWaitForFences                        vkWaitForFences;
    PFN_vkResetFences                          vkResetFences;
    PFN_vkCreateBuffer                         vkCreateBuffer;
    PFN_vkDestroyBuffer                        vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements          vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory                       vkAllocateMemory;
    PFN_vkFreeMemory                           vkFreeMemory;
    PFN_vkBindBufferMemory                     vkBindBufferMemory;
    PFN_vkMapMemory                            vkMapMemory;
    PFN_vkUnmapMemory                          vkUnmapMemory;
    PFN_vkCreateShaderModule                   vkCreateShaderModule;
    PFN_vkDestroyShaderModule                  vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout            vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout           vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout                 vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines               vkCreateComputePipelines;
    PFN_vkDestroyPipeline                      vkDestroyPipeline;
    PFN_vkCreateDescriptorPool                 vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool                  vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets               vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                 vkUpdateDescriptorSets;
    PFN_vkCmdBindPipeline                      vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets                vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants                     vkCmdPushConstants;
    PFN_vkCmdDispatch                          vkCmdDispatch;
    PFN_vkCmdPipelineBarrier                   vkCmdPipelineBarrier;
    PFN_vkCmdCopyBuffer                        vkCmdCopyBuffer;
} bare_vk_ctx_t;

static uint32_t find_mem_type(const bare_vk_ctx_t *c, uint32_t type_bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (c->mem_props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return 0xFFFFFFFFu;
}

static int vk_create_buf_rec(bare_vk_ctx_t *c, size_t bytes, VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags pref, VkMemoryPropertyFlags fallback,
                             int map_it, vk_buf_rec_t *out) {
    memset(out, 0, sizeof(*out));
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0,
                               (VkDeviceSize)bytes, usage, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
    if (c->vkCreateBuffer(c->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    c->vkGetBufferMemoryRequirements(c->dev, out->buf, &mr);
    uint32_t mt = find_mem_type(c, mr.memoryTypeBits, pref);
    if (mt == 0xFFFFFFFFu) mt = find_mem_type(c, mr.memoryTypeBits, fallback);
    if (mt == 0xFFFFFFFFu) return 0;

    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, mt };
    if (c->vkAllocateMemory(c->dev, &mai, NULL, &out->mem) != VK_SUCCESS) return 0;
    c->vkBindBufferMemory(c->dev, out->buf, out->mem, 0);
    out->bytes = bytes;
    if (map_it && (c->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        c->vkMapMemory(c->dev, out->mem, 0, (VkDeviceSize)bytes, 0, &out->mapped);
    }
    return 1;
}

static void vk_ensure_recording(bare_vk_ctx_t *c) {
    if (!c->cmd_recording) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
        c->vkResetCommandBuffer(c->cmd, 0);
        c->vkBeginCommandBuffer(c->cmd, &bi);
        c->cmd_recording = 1;
    }
}

static void vk_flush_and_wait(bare_vk_ctx_t *c) {
    if (!c->cmd_recording) return;
    c->vkEndCommandBuffer(c->cmd);
    c->cmd_recording = 0;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &c->cmd, 0, NULL };
    c->vkResetFences(c->dev, 1, &c->fence);
    c->vkQueueSubmit(c->queue, 1, &si, c->fence);
    c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    c->vkResetDescriptorPool(c->dev, c->dpool, 0);
}

static bare_buf_t vk_alloc_buf(bare_vk_ctx_t *c, size_t bytes, const void *init_data) {
    bare_buf_t out = { NULL, NULL, 0u, 0u };
    if (c->n_bufs >= VK_MAX_BUFS || bytes == 0u) return out;
    vk_buf_rec_t *rec = &c->bufs[c->n_bufs];

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkMemoryPropertyFlags unified = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!vk_create_buf_rec(c, bytes, usage, unified, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, rec)) {
        return out;
    }

    if (init_data) {
        if (rec->mapped) {
            memcpy(rec->mapped, init_data, bytes);
        } else {
            vk_buf_rec_t stg;
            VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (!vk_create_buf_rec(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, host, 1, &stg)) {
                return out;
            }
            memcpy(stg.mapped, init_data, bytes);
            vk_ensure_recording(c);
            VkBufferCopy region = { 0, 0, (VkDeviceSize)bytes };
            c->vkCmdCopyBuffer(c->cmd, stg.buf, rec->buf, 1, &region);
            vk_flush_and_wait(c);
            c->vkDestroyBuffer(c->dev, stg.buf, NULL);
            c->vkFreeMemory(c->dev, stg.mem, NULL);
        }
    }
    c->n_bufs++;
    out.bytes     = bytes;
    out.device_id = c->n_bufs;
    return out;
}

static bare_buf_t vk_alloc_ro(void *vctx, size_t bytes, const void *init_data) {
    return vk_alloc_buf((bare_vk_ctx_t *)vctx, bytes, init_data);
}
static bare_buf_t vk_alloc_rw(void *vctx, size_t bytes) {
    return vk_alloc_buf((bare_vk_ctx_t *)vctx, bytes, NULL);
}

static void vk_dispatch(bare_vk_ctx_t *c, int kid, const vk_buf_rec_t *const *bufs,
                        const void *pc_data, uint32_t gx) {
    vk_ensure_recording(c);
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, c->dpool, 1, &c->dsl[kid]
    };
    c->vkAllocateDescriptorSets(c->dev, &dsai, &ds);

    VkDescriptorBufferInfo dbis[5];
    VkWriteDescriptorSet writes[5];
    uint32_t nb = vk_k_nbufs[kid];
    for (uint32_t i = 0; i < nb; ++i) {
        dbis[i].buffer = bufs[i]->buf;
        dbis[i].offset = 0;
        dbis[i].range  = (VkDeviceSize)bufs[i]->bytes;
        writes[i].sType            = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].pNext            = NULL;
        writes[i].dstSet           = ds;
        writes[i].dstBinding       = i;
        writes[i].dstArrayElement  = 0;
        writes[i].descriptorCount  = 1;
        writes[i].descriptorType   = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pImageInfo       = NULL;
        writes[i].pBufferInfo      = &dbis[i];
        writes[i].pTexelBufferView = NULL;
    }
    c->vkUpdateDescriptorSets(c->dev, nb, writes, 0, NULL);

    c->vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe[kid]);
    c->vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl[kid], 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(c->cmd, c->pl[kid], VK_SHADER_STAGE_COMPUTE_BIT, 0, vk_k_pc_sz[kid], pc_data);
    c->vkCmdDispatch(c->cmd, gx, 1u, 1u);

    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    c->vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static const vk_buf_rec_t *vk_rec(const bare_vk_ctx_t *c, bare_buf_t b) {
    return &c->bufs[b.device_id - 1u];
}

static void vk_embed_lookup(void *vctx, bare_buf_t dst, const bare_q8_tensor_t *emb, uint32_t tok) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[3] = { vk_rec(c, dst), vk_rec(c, emb->quants), vk_rec(c, emb->scales) };
    uint32_t pc[2] = { tok, emb->cols };
    vk_dispatch(c, VK_K_EMBED, b, pc, ((emb->cols >> 2) + 63u) / 64u);
}

static void vk_quantize_q8(void *vctx, bare_q8_tensor_t *dst_q8, bare_buf_t src, uint32_t n) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[3] = { vk_rec(c, dst_q8->quants), vk_rec(c, dst_q8->scales), vk_rec(c, src) };
    uint32_t nb = n / BLLM_Q8_BLOCK;
    vk_dispatch(c, VK_K_QUANT, b, &nb, (nb + 63u) / 64u);
}

static void vk_gemv_q8(void *vctx, bare_buf_t y, const bare_q8_tensor_t *w, const bare_q8_tensor_t *x) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[5] = { vk_rec(c, y), vk_rec(c, w->quants), vk_rec(c, w->scales),
                                 vk_rec(c, x->quants), vk_rec(c, x->scales) };
    uint32_t pc[2] = { w->rows, w->cols / BLLM_Q8_BLOCK };
    vk_dispatch(c, VK_K_GEMV, b, pc, w->rows < 32768u ? w->rows : 32768u);
}

static void vk_rmsnorm(void *vctx, bare_buf_t y, bare_buf_t x, bare_buf_t g,
                       uint32_t n, uint32_t n_groups, float eps) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[3] = { vk_rec(c, y), vk_rec(c, x), vk_rec(c, g) };
    struct { uint32_t n, ng; float eps; } pc = { n, n_groups, eps };
    vk_dispatch(c, VK_K_RMS, b, &pc, n_groups);
}

static void vk_rope_qk(void *vctx, bare_buf_t q, bare_buf_t k, uint32_t pos,
                       uint32_t nh, uint32_t nkvh, uint32_t hd, float log_theta) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[2] = { vk_rec(c, q), vk_rec(c, k) };
    struct { uint32_t pos, nh, nkvh, hd; float lt; } pc = { pos, nh, nkvh, hd, log_theta };
    vk_dispatch(c, VK_K_ROPE, b, &pc, ((hd >> 1) + 63u) / 64u);
}

static void vk_kv_update(void *vctx, bare_buf_t kc, bare_buf_t vc, bare_buf_t k,
                         bare_buf_t v, uint32_t pos, uint32_t kv_dim) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[4] = { vk_rec(c, kc), vk_rec(c, vc), vk_rec(c, k), vk_rec(c, v) };
    uint32_t pc[2] = { pos, kv_dim };
    vk_dispatch(c, VK_K_KV, b, pc, (kv_dim + 63u) / 64u);
}

static void vk_gqa_attention(void *vctx, bare_buf_t out, bare_buf_t att, bare_buf_t q,
                             bare_buf_t kc, bare_buf_t vc, uint32_t pos, uint32_t max_seq,
                             uint32_t nh, uint32_t nkvh, uint32_t hd) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[5] = { vk_rec(c, out), vk_rec(c, att), vk_rec(c, q),
                                 vk_rec(c, kc), vk_rec(c, vc) };
    uint32_t pc[5] = { pos, max_seq, nh, nkvh, hd };
    vk_dispatch(c, VK_K_GQA, b, pc, nh);
}

static void vk_swiglu_mul(void *vctx, bare_buf_t y, bare_buf_t g, bare_buf_t u, uint32_t n) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[3] = { vk_rec(c, y), vk_rec(c, g), vk_rec(c, u) };
    vk_dispatch(c, VK_K_SWIGLU, b, &n, (n + 63u) / 64u);
}

static void vk_vec_add(void *vctx, bare_buf_t dst, bare_buf_t src, uint32_t n) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[2] = { vk_rec(c, dst), vk_rec(c, src) };
    vk_dispatch(c, VK_K_ADD, b, &n, (n + 63u) / 64u);
}

static uint32_t vk_argmax_u32(void *vctx, bare_buf_t logits, uint32_t n) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    const vk_buf_rec_t *b[2] = { &c->argmax_dev, vk_rec(c, logits) };
    vk_dispatch(c, VK_K_ARGMAX, b, &n, 1u);

    VkMemoryBarrier tb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT };
    c->vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &tb, 0, NULL, 0, NULL);

    VkBufferCopy reg = { 0, 0, sizeof(uint32_t) };
    c->vkCmdCopyBuffer(c->cmd, c->argmax_dev.buf, c->readback_host.buf, 1, &reg);
    vk_flush_and_wait(c);
    return *(const uint32_t *)c->readback_host.mapped;
}

static void vk_read_f32(void *vctx, float *host_dst, bare_buf_t src, uint32_t n) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    size_t bytes = (size_t)n * sizeof(float);
    const vk_buf_rec_t *sr = vk_rec(c, src);
    vk_flush_and_wait(c);
    if (sr->mapped) {
        memcpy(host_dst, sr->mapped, bytes);
        return;
    }
    vk_buf_rec_t stg;
    VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!vk_create_buf_rec(c, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, host, 1, &stg)) return;
    vk_ensure_recording(c);
    VkBufferCopy reg = { 0, 0, (VkDeviceSize)bytes };
    c->vkCmdCopyBuffer(c->cmd, sr->buf, stg.buf, 1, &reg);
    vk_flush_and_wait(c);
    memcpy(host_dst, stg.mapped, bytes);
    c->vkDestroyBuffer(c->dev, stg.buf, NULL);
    c->vkFreeMemory(c->dev, stg.mem, NULL);
}

#define LOAD_VI(fn) do { \
    PFN_vkVoidFunction sym_ = c->vkGetInstanceProcAddr(c->inst, #fn); \
    if (!sym_) return BARE_ERR_FORMAT; \
    memcpy(&c->fn, &sym_, sizeof(c->fn)); \
} while (0)

#define LOAD_VD(fn) do { \
    PFN_vkVoidFunction sym_ = c->vkGetDeviceProcAddr(c->dev, #fn); \
    if (!sym_) return BARE_ERR_FORMAT; \
    memcpy(&c->fn, &sym_, sizeof(c->fn)); \
} while (0)

bare_status_t bare_backend_vk_init(bare_backend_t *out, void **ctx_out, const char *spv_path) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)calloc(1u, sizeof(*c));
    if (!c) return BARE_ERR_OOM;

    c->lib = VK_OPEN();
    if (!c->lib) { free(c); return BARE_ERR_FORMAT; }
    {
        void *sym_ = (void *)(uintptr_t)VK_SYM(c->lib, "vkGetInstanceProcAddr");
        if (!sym_) { VK_CLOSE(c->lib); free(c); return BARE_ERR_FORMAT; }
        memcpy(&c->vkGetInstanceProcAddr, &sym_, sizeof(c->vkGetInstanceProcAddr));
    }

    {
        PFN_vkVoidFunction sym_ = c->vkGetInstanceProcAddr(NULL, "vkCreateInstance");
        if (!sym_) return BARE_ERR_FORMAT;
        memcpy(&c->vkCreateInstance, &sym_, sizeof(c->vkCreateInstance));
    }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "BareLLM", 1, "BareLLM", 1, VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
    if (c->vkCreateInstance(&ici, NULL, &c->inst) != VK_SUCCESS) return BARE_ERR_FORMAT;

    LOAD_VI(vkDestroyInstance); LOAD_VI(vkEnumeratePhysicalDevices);
    LOAD_VI(vkGetPhysicalDeviceProperties); LOAD_VI(vkGetPhysicalDeviceMemoryProperties);
    LOAD_VI(vkGetPhysicalDeviceQueueFamilyProperties); LOAD_VI(vkCreateDevice);
    LOAD_VI(vkGetDeviceProcAddr);

    uint32_t np = 0;
    c->vkEnumeratePhysicalDevices(c->inst, &np, NULL);
    if (np == 0u) return BARE_ERR_FORMAT;
    VkPhysicalDevice pdevs[8];
    if (np > 8u) np = 8u;
    c->vkEnumeratePhysicalDevices(c->inst, &np, pdevs);

    c->pdev = pdevs[0];
    for (uint32_t i = 0; i < np; ++i) {
        VkPhysicalDeviceProperties pr;
        c->vkGetPhysicalDeviceProperties(pdevs[i], &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { c->pdev = pdevs[i]; break; }
    }
    VkPhysicalDeviceProperties chosen;
    c->vkGetPhysicalDeviceProperties(c->pdev, &chosen);
    fprintf(stderr, "[Vulkan] Device: %s\n", chosen.deviceName);
    c->vkGetPhysicalDeviceMemoryProperties(c->pdev, &c->mem_props);

    uint32_t nqf = 0;
    c->vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &nqf, NULL);
    VkQueueFamilyProperties qfps[16];
    if (nqf > 16u) nqf = 16u;
    c->vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &nqf, qfps);
    c->qfam = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->qfam = i; break; }
    }
    if (c->qfam == 0xFFFFFFFFu) return BARE_ERR_FORMAT;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, c->qfam, 1, &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qci, 0, NULL, 0, NULL, NULL };
    if (c->vkCreateDevice(c->pdev, &dci, NULL, &c->dev) != VK_SUCCESS) return BARE_ERR_FORMAT;

    LOAD_VD(vkDestroyDevice); LOAD_VD(vkGetDeviceQueue); LOAD_VD(vkCreateCommandPool);
    LOAD_VD(vkDestroyCommandPool); LOAD_VD(vkAllocateCommandBuffers); LOAD_VD(vkBeginCommandBuffer);
    LOAD_VD(vkEndCommandBuffer); LOAD_VD(vkResetCommandBuffer); LOAD_VD(vkQueueSubmit);
    LOAD_VD(vkCreateFence); LOAD_VD(vkDestroyFence); LOAD_VD(vkWaitForFences); LOAD_VD(vkResetFences);
    LOAD_VD(vkCreateBuffer); LOAD_VD(vkDestroyBuffer); LOAD_VD(vkGetBufferMemoryRequirements);
    LOAD_VD(vkAllocateMemory); LOAD_VD(vkFreeMemory); LOAD_VD(vkBindBufferMemory);
    LOAD_VD(vkMapMemory); LOAD_VD(vkUnmapMemory); LOAD_VD(vkCreateShaderModule);
    LOAD_VD(vkDestroyShaderModule); LOAD_VD(vkCreateDescriptorSetLayout);
    LOAD_VD(vkDestroyDescriptorSetLayout); LOAD_VD(vkCreatePipelineLayout);
    LOAD_VD(vkDestroyPipelineLayout); LOAD_VD(vkCreateComputePipelines); LOAD_VD(vkDestroyPipeline);
    LOAD_VD(vkCreateDescriptorPool); LOAD_VD(vkDestroyDescriptorPool); LOAD_VD(vkResetDescriptorPool);
    LOAD_VD(vkAllocateDescriptorSets); LOAD_VD(vkUpdateDescriptorSets); LOAD_VD(vkCmdBindPipeline);
    LOAD_VD(vkCmdBindDescriptorSets); LOAD_VD(vkCmdPushConstants); LOAD_VD(vkCmdDispatch);
    LOAD_VD(vkCmdPipelineBarrier); LOAD_VD(vkCmdCopyBuffer);

    c->vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, c->qfam };
    c->vkCreateCommandPool(c->dev, &cpci, NULL, &c->cpool);
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL,
                                         c->cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    c->vkAllocateCommandBuffers(c->dev, &cbai, &c->cmd);
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0 };
    c->vkCreateFence(c->dev, &fci, NULL, &c->fence);

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384u };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 4096u, 1, &ps };
    c->vkCreateDescriptorPool(c->dev, &dpci, NULL, &c->dpool);

#ifdef BARE_EMBED_SPV
    (void)spv_path;
    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                      sizeof(bare_q8_spv_words), bare_q8_spv_words };
    if (c->vkCreateShaderModule(c->dev, &smci, NULL, &c->shader) != VK_SUCCESS) return BARE_ERR_FORMAT;
#else
    FILE *f = fopen(spv_path ? spv_path : "kernels/q8_0_ops.spv", "rb");
    if (!f) { fprintf(stderr, "[Vulkan] Missing SPIR-V file (run kernels/gen_spv.sh)\n"); return BARE_ERR_FORMAT; }
    fseek(f, 0, SEEK_END);
    long spv_sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *spv_words = (uint32_t *)malloc((size_t)spv_sz);
    if (!spv_words || fread(spv_words, 1u, (size_t)spv_sz, f) != (size_t)spv_sz) {
        free(spv_words); fclose(f); return BARE_ERR_FORMAT;
    }
    fclose(f);
    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0,
                                      (size_t)spv_sz, spv_words };
    VkResult vr = c->vkCreateShaderModule(c->dev, &smci, NULL, &c->shader);
    free(spv_words);
    if (vr != VK_SUCCESS) return BARE_ERR_FORMAT;
#endif

    for (int i = 0; i < VK_K_COUNT; ++i) {
        VkDescriptorSetLayoutBinding binds[5];
        for (uint32_t b = 0; b < vk_k_nbufs[i]; ++b) {
            binds[b].binding            = b;
            binds[b].descriptorType     = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[b].descriptorCount    = 1;
            binds[b].stageFlags         = VK_SHADER_STAGE_COMPUTE_BIT;
            binds[b].pImmutableSamplers = NULL;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, vk_k_nbufs[i], binds
        };
        c->vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &c->dsl[i]);

        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, vk_k_pc_sz[i] };
        VkPipelineLayoutCreateInfo plci = {
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &c->dsl[i], 1, &pcr
        };
        c->vkCreatePipelineLayout(c->dev, &plci, NULL, &c->pl[i]);

        VkComputePipelineCreateInfo cp = {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
              VK_SHADER_STAGE_COMPUTE_BIT, c->shader, vk_k_names[i], NULL },
            c->pl[i], VK_NULL_HANDLE, -1
        };
        if (c->vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cp, NULL, &c->pipe[i]) != VK_SUCCESS) {
            return BARE_ERR_FORMAT;
        }
    }

    VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    vk_create_buf_rec(c, sizeof(uint32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host, 0, &c->argmax_dev);
    vk_create_buf_rec(c, sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      host, host, 1, &c->readback_host);

    out->ctx           = c;
    out->alloc_ro_buf  = vk_alloc_ro;
    out->alloc_rw_buf  = vk_alloc_rw;
    out->embed_lookup  = vk_embed_lookup;
    out->quantize_q8   = vk_quantize_q8;
    out->gemv_q8       = vk_gemv_q8;
    out->rmsnorm       = vk_rmsnorm;
    out->rope_qk       = vk_rope_qk;
    out->kv_update     = vk_kv_update;
    out->gqa_attention = vk_gqa_attention;
    out->swiglu_mul    = vk_swiglu_mul;
    out->vec_add       = vk_vec_add;
    out->argmax_u32    = vk_argmax_u32;
    out->read_f32      = vk_read_f32;
    *ctx_out = c;
    return BARE_OK;
}

void bare_backend_vk_destroy(void *vctx) {
    bare_vk_ctx_t *c = (bare_vk_ctx_t *)vctx;
    if (!c) return;
    vk_flush_and_wait(c);
    for (uint32_t i = 0; i < c->n_bufs; ++i) {
        c->vkDestroyBuffer(c->dev, c->bufs[i].buf, NULL);
        c->vkFreeMemory(c->dev, c->bufs[i].mem, NULL);
    }
    c->vkDestroyBuffer(c->dev, c->argmax_dev.buf, NULL);
    c->vkFreeMemory(c->dev, c->argmax_dev.mem, NULL);
    c->vkDestroyBuffer(c->dev, c->readback_host.buf, NULL);
    c->vkFreeMemory(c->dev, c->readback_host.mem, NULL);
    for (int i = 0; i < VK_K_COUNT; ++i) {
        c->vkDestroyPipeline(c->dev, c->pipe[i], NULL);
        c->vkDestroyPipelineLayout(c->dev, c->pl[i], NULL);
        c->vkDestroyDescriptorSetLayout(c->dev, c->dsl[i], NULL);
    }
    c->vkDestroyShaderModule(c->dev, c->shader, NULL);
    c->vkDestroyDescriptorPool(c->dev, c->dpool, NULL);
    c->vkDestroyFence(c->dev, c->fence, NULL);
    c->vkDestroyCommandPool(c->dev, c->cpool, NULL);
    c->vkDestroyDevice(c->dev, NULL);
    c->vkDestroyInstance(c->inst, NULL);
    VK_CLOSE(c->lib);
    free(c);
}
