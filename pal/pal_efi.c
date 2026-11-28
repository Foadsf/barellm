#include "barellm_internal.h"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
  #define EFIAPI __attribute__((ms_abi))
#else
  #define EFIAPI
#endif

#if defined(_WIN32) || defined(_MSC_VER)
/* Required by PE/COFF x86-64/ARM64 freestanding builds with floating point and -nostdlib */
int _fltused = 0;
#endif

#ifdef BARE_EFI_HAS_AARCH64_ASM
extern uint64_t bare_aarch64_cntvct(void);
extern uint64_t bare_aarch64_cntfrq(void);
extern uint64_t bare_aarch64_spin_loop(uint64_t iters);
#endif

typedef uint64_t efi_status_t;
typedef void    *efi_handle_t;

typedef struct {
    uint32_t d1; uint16_t d2; uint16_t d3; uint8_t d4[8];
} efi_guid_t;

typedef struct {
    uint64_t signature; uint32_t revision; uint32_t header_size;
    uint32_t crc32; uint32_t reserved;
} efi_table_hdr_t;

typedef struct {
    void *reset;
    efi_status_t (EFIAPI *output_string)(void *self, const uint16_t *str);
} efi_text_out_t;

typedef struct efi_file_s efi_file_t;
struct efi_file_s {
    uint64_t revision;
    efi_status_t (EFIAPI *open)(efi_file_t *self, efi_file_t **new_h, const uint16_t *name,
                                uint64_t mode, uint64_t attrs);
    efi_status_t (EFIAPI *close)(efi_file_t *self);
    efi_status_t (EFIAPI *del)(efi_file_t *self);
    efi_status_t (EFIAPI *read)(efi_file_t *self, uint64_t *buf_size, void *buf);
    efi_status_t (EFIAPI *write)(efi_file_t *self, uint64_t *buf_size, const void *buf);
    efi_status_t (EFIAPI *get_pos)(efi_file_t *self, uint64_t *pos);
    efi_status_t (EFIAPI *set_pos)(efi_file_t *self, uint64_t pos);
    void *get_info;
    void *set_info;
    efi_status_t (EFIAPI *flush)(efi_file_t *self);
};

typedef struct {
    uint64_t revision;
    efi_status_t (EFIAPI *open_volume)(void *self, efi_file_t **root);
} efi_sfs_t;

typedef struct {
    efi_table_hdr_t hdr;
    void *fn0, *fn1;
    efi_status_t (EFIAPI *allocate_pages)(uint32_t type, uint32_t mem_type,
                                          uint64_t pages, uint64_t *memory);
    void *fn3, *fn4, *fn5;
    efi_status_t (EFIAPI *free_pool)(void *buf);
    void *fn7, *fn8, *fn9, *fn10, *fn11, *fn12;
    void *fn13, *fn14, *fn15;
    efi_status_t (EFIAPI *handle_protocol)(efi_handle_t handle, const efi_guid_t *guid,
                                           void **iface);
    void *fn17, *fn18, *fn19, *fn20, *fn21;
    void *fn22, *fn23, *fn24, *fn25, *fn26, *fn27;
    efi_status_t (EFIAPI *stall)(uint64_t microseconds);
    efi_status_t (EFIAPI *set_watchdog)(uint64_t timeout, uint64_t code,
                                        uint64_t data_size, uint16_t *data);
    void *fn30, *fn31, *fn32, *fn33, *fn34, *fn35;
    efi_status_t (EFIAPI *locate_handle_buffer)(uint32_t search_type, const efi_guid_t *guid,
                                                void *search_key, uint64_t *n_handles,
                                                efi_handle_t **handles);
    efi_status_t (EFIAPI *locate_protocol)(const efi_guid_t *guid, void *reg, void **iface);
} efi_boot_services_t;

typedef struct {
    efi_table_hdr_t hdr;
    uint16_t *fw_vendor; uint32_t fw_rev;
    efi_handle_t con_in_h; void *con_in;
    efi_handle_t con_out_h; efi_text_out_t *con_out;
    efi_handle_t stderr_h; void *stderr_p;
    void *rt_services;
    efi_boot_services_t *bs;
} efi_system_table_t;

typedef struct {
    uint32_t revision;
    efi_handle_t parent_handle;
    efi_system_table_t *system_table;
    efi_handle_t device_handle;
} efi_loaded_image_t;

void *memset(void *dst, int c, size_t n) { bare_memset(dst, (uint8_t)c, n); return dst; }
void *memcpy(void *dst, const void *src, size_t n) { bare_memcpy(dst, src, n); return dst; }

static uint8_t g_log_buf[16384];
static size_t  g_log_len = 0u;

static void log_append_byte(uint8_t b) {
    if (g_log_len < sizeof(g_log_buf)) {
        g_log_buf[g_log_len++] = b;
    }
}

static void efi_puts(efi_text_out_t *con, const char *s) {
    uint16_t buf[2] = { 0u, 0u };
    for (size_t i = 0; s[i] != '\0'; ++i) {
        log_append_byte((uint8_t)s[i]);
        if (s[i] == '\n') { buf[0] = (uint16_t)'\r'; con->output_string(con, buf); }
        buf[0] = (uint16_t)(uint8_t)s[i];
        con->output_string(con, buf);
    }
}

static void efi_put_bytes(efi_text_out_t *con, const uint8_t *s, uint32_t n) {
    uint16_t buf[2] = { 0u, 0u };
    for (uint32_t i = 0; i < n; ++i) {
        log_append_byte(s[i]);
        if (s[i] == '\n') { buf[0] = (uint16_t)'\r'; con->output_string(con, buf); }
        buf[0] = (uint16_t)s[i];
        con->output_string(con, buf);
    }
}

static void efi_write_log_file(efi_file_t *root) {
    if (!root || g_log_len == 0u) return;
    const uint16_t log_name[] = {
        '\\','b','a','r','e','l','l','m','_','r','u','n','.','l','o','g', 0
    };
    efi_file_t *old_f = NULL;
    if (root->open(root, &old_f, log_name, 3u, 0u) == 0u && old_f) {
        old_f->del(old_f);
    }
    efi_file_t *lf = NULL;
    const uint64_t mode_rwc = 0x8000000000000003ULL; /* READ | WRITE | CREATE */
    if (root->open(root, &lf, log_name, mode_rwc, 0u) == 0u && lf) {
        uint64_t sz = (uint64_t)g_log_len;
        lf->write(lf, &sz, g_log_buf);
        lf->flush(lf);
        lf->close(lf);
    }
}

static void efi_put_u64(efi_text_out_t *con, uint64_t v) {
    char tmp[24], out[24];
    int n = 0;
    if (v == 0u) { efi_puts(con, "0"); return; }
    while (v > 0u) { tmp[n++] = (char)('0' + (v % 10u)); v /= 10u; }
    for (int i = 0; i < n; ++i) out[i] = tmp[n - 1 - i];
    out[n] = '\0';
    efi_puts(con, out);
}

static void efi_putc_cb(void *vctx, char c) {
    char s[2] = { c, '\0' };
    efi_puts((efi_text_out_t *)vctx, s);
}

static efi_file_t *efi_try_open_model(efi_boot_services_t *bs, efi_handle_t dev_handle,
                                      const efi_guid_t *sfs_guid, const uint16_t *fname,
                                      efi_file_t **root_out) {
    void *sfs_raw = NULL;
    if (bs->handle_protocol(dev_handle, sfs_guid, &sfs_raw) != 0u || !sfs_raw) {
        return NULL;
    }
    efi_sfs_t *sfs = (efi_sfs_t *)sfs_raw;
    efi_file_t *root = NULL, *file = NULL;
    if (sfs->open_volume(sfs, &root) != 0u || !root) {
        return NULL;
    }
    if (root->open(root, &file, fname, 1u, 0u) != 0u || !file) {
        root->close(root);
        return NULL;
    }
    *root_out = root;
    return file;
}

efi_status_t EFIAPI efi_main(efi_handle_t image, efi_system_table_t *st) {
    efi_boot_services_t *bs = st->bs;
    efi_text_out_t *con = st->con_out;

    bs->set_watchdog(0u, 0u, 0u, NULL);
    efi_puts(con, "BareLLM v0.2 UEFI (Freestanding ISO C99)\n");

#ifdef BARE_EFI_HAS_AARCH64_ASM
    uint64_t cnt_freq = bare_aarch64_cntfrq();
    /* VER-03: Audit EDK2 boot CPU frequency via CNTVCT_EL0 / CNTFRQ_EL0 */
    {
        uint64_t iters = 50000000ULL;
        uint64_t t0 = bare_aarch64_cntvct();
        (void)bare_aarch64_spin_loop(iters);
        uint64_t t1 = bare_aarch64_cntvct();
        uint64_t dt = (t1 > t0) ? (t1 - t0) : 1u;
        /* Each spin iteration executes 1 dependent SUBS + B.NE (~1 cycle on A78/A76) */
        uint64_t est_mhz = (iters * cnt_freq) / (dt * 1000000ULL);
        efi_puts(con, "[VER-03] CNTFRQ_EL0="); efi_put_u64(con, cnt_freq);
        efi_puts(con, " Hz | Est. CPU Clock="); efi_put_u64(con, est_mhz);
        efi_puts(con, " MHz\n");
    }
#endif

    const efi_guid_t loaded_image_guid = {
        0x5b1b31a1u, 0x9562u, 0x11d2u,
        { 0x8eu, 0x3fu, 0x00u, 0xa0u, 0xc9u, 0x69u, 0x72u, 0x3bu }
    };
    const efi_guid_t sfs_guid = {
        0x964e5b22u, 0x6459u, 0x11d2u,
        { 0x8eu, 0x39u, 0x00u, 0xa0u, 0xc9u, 0x69u, 0x72u, 0x3bu }
    };
    const uint16_t fname[] = { '\\','m','o','d','e','l','.','b','l','l','m', 0 };

    efi_file_t *root = NULL, *file = NULL;

    /* Prefer the exact ESP/partition this BOOTAA64.EFI was launched from */
    void *li_raw = NULL;
    if (bs->handle_protocol(image, &loaded_image_guid, &li_raw) == 0u && li_raw) {
        efi_loaded_image_t *li = (efi_loaded_image_t *)li_raw;
        if (li->device_handle) {
            file = efi_try_open_model(bs, li->device_handle, &sfs_guid, fname, &root);
        }
    }

    /* Fallback: scan all SimpleFileSystem volumes (multi-disk UFS + SD/USB safe) */
    if (!file) {
        uint64_t n_handles = 0u;
        efi_handle_t *handles = NULL;
        if (bs->locate_handle_buffer(2u, &sfs_guid, NULL, &n_handles, &handles) == 0u && handles) {
            for (uint64_t i = 0u; i < n_handles && !file; ++i) {
                file = efi_try_open_model(bs, handles[i], &sfs_guid, fname, &root);
            }
            bs->free_pool(handles);
        }
    }

    if (!file) {
        efi_puts(con, "ERR: \\model.bllm not found on any UEFI volume\n");
        bs->stall(5000000u);
        return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
    }

    uint64_t fsize = 0u;
    file->set_pos(file, 0xFFFFFFFFFFFFFFFFULL);
    file->get_pos(file, &fsize);
    file->set_pos(file, 0u);

    efi_puts(con, "[INFO] Found \\model.bllm ("); efi_put_u64(con, fsize);
    efi_puts(con, " bytes). Reading");

    uint64_t weight_addr = 0u;
    uint64_t weight_pages = (fsize + 4095u) / 4096u;
    if (bs->allocate_pages(0u, 2u, weight_pages, &weight_addr) != 0u) {
        efi_puts(con, "\nERR: AllocatePages(weights) failed\n");
        file->close(file);
        efi_write_log_file(root);
        root->close(root);
        bs->stall(5000000u);
        return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
    }

    uint64_t done = 0u;
    uint64_t dot_step = 32u * 1024u * 1024u;
    uint64_t next_dot = dot_step;
    while (done < fsize) {
        uint64_t chunk = fsize - done;
        if (chunk > (4u * 1024u * 1024u)) chunk = 4u * 1024u * 1024u;
        uint64_t got = chunk;
        if (file->read(file, &got, (uint8_t *)(uintptr_t)weight_addr + done) != 0u || got == 0u) {
            efi_puts(con, "\nERR: File read failed at byte "); efi_put_u64(con, done);
            efi_puts(con, "\n");
            file->close(file);
            efi_write_log_file(root);
            root->close(root);
            bs->stall(5000000u);
            return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
        }
        done += got;
        while (done >= next_dot) {
            efi_puts(con, ".");
            next_dot += dot_step;
        }
    }
    efi_puts(con, " ok\n");
    file->close(file);

    bare_config_t peek_cfg;
    size_t arena_bytes = 0u;
    if (bare_header_peek((const uint8_t *)(uintptr_t)weight_addr, (size_t)fsize,
                         &peek_cfg, &arena_bytes) != BARE_OK) {
        efi_puts(con, "ERR: Invalid \\model.bllm header\n");
        efi_write_log_file(root);
        root->close(root);
        bs->stall(5000000u);
        return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
    }
    efi_puts(con, "[INFO] Model: layers="); efi_put_u64(con, peek_cfg.n_layers);
    efi_puts(con, " dim="); efi_put_u64(con, peek_cfg.dim);
    efi_puts(con, " vocab="); efi_put_u64(con, peek_cfg.vocab_size);
    efi_puts(con, " arena="); efi_put_u64(con, (uint64_t)arena_bytes);
    efi_puts(con, " B\n");

    uint64_t arena_addr = 0u;
    uint64_t arena_pages = ((uint64_t)arena_bytes + 4095u) / 4096u;
    if (bs->allocate_pages(0u, 2u, arena_pages, &arena_addr) != 0u) {
        efi_puts(con, "ERR: AllocatePages(arena) failed\n");
        efi_write_log_file(root);
        root->close(root);
        bs->stall(5000000u);
        return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
    }

    bare_pal_t pal;
    pal.ctx                 = con;
    pal.work_arena.base     = (uint8_t *)(uintptr_t)arena_addr;
    pal.work_arena.capacity = (size_t)(arena_pages * 4096u);
    pal.work_arena.offset   = 0u;
    pal.weight_blob         = (const uint8_t *)(uintptr_t)weight_addr;
    pal.weight_bytes        = (size_t)fsize;
    pal.parallel_for        = NULL;
    pal.console_putc        = efi_putc_cb;
    pal.monotonic_ticks     = NULL;
    pal.tick_freq_hz        = NULL;

    bare_cpu_ctx_t cpu_ctx;
    bare_backend_t be;
    bare_backend_cpu_init(&be, &cpu_ctx, &pal);

    bare_engine_t eng;
    if (bare_engine_init(&eng, &pal, &be) != BARE_OK) {
        efi_puts(con, "ERR: bare_engine_init failed\n");
        efi_write_log_file(root);
        root->close(root);
        bs->stall(5000000u);
        return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
    }

    bare_tokenizer_t tok;
    int has_tok = (eng.model.tok_blob && eng.model.tok_bytes > 0u &&
                   bare_tok_init(&tok, &pal.work_arena, eng.model.tok_blob, eng.model.tok_bytes) == BARE_OK);

    uint32_t pos = 0u;
    uint32_t next_tok = 1u;
    uint32_t gen_steps = 16u;

    if (has_tok) {
        const char *prompt = "The capital of France is";
        size_t plen = 0u;
        while (prompt[plen] != '\0') ++plen;
        uint32_t prompt_ids[64];
        size_t n_prompt = bare_tok_encode(&tok, (const uint8_t *)prompt, plen, prompt_ids, 64u);
        efi_puts(con, "Prompt ("); efi_put_u64(con, (uint64_t)n_prompt);
        efi_puts(con, " tokens): "); efi_puts(con, prompt);
        for (size_t i = 0u; i < n_prompt; ++i) {
            bare_engine_forward(&eng, prompt_ids[i], pos++, &next_tok);
        }
        gen_steps = 24u;
    } else {
        efi_puts(con, "Loaded \\model.bllm. Generating 16 greedy steps:\ntokens:");
    }

#ifdef BARE_EFI_HAS_AARCH64_ASM
    uint64_t t_gen0 = bare_aarch64_cntvct();
#endif
    uint32_t produced = 0u;
    for (uint32_t step = 0u; step < gen_steps; ++step) {
        uint32_t cur = next_tok;
        if (has_tok) {
            if (cur == tok.eos_id) break;
            uint32_t dlen = 0u;
            const uint8_t *piece = bare_tok_decode(&tok, cur, &dlen);
            if (piece && dlen > 0u) efi_put_bytes(con, piece, dlen);
            produced++;
            if (step + 1u < gen_steps) {
                bare_engine_forward(&eng, cur, pos++, &next_tok);
            }
        } else {
            bare_engine_forward(&eng, cur, pos++, &next_tok);
            efi_puts(con, " ");
            efi_put_u64(con, next_tok);
            produced++;
        }
    }
#ifdef BARE_EFI_HAS_AARCH64_ASM
    uint64_t t_gen1 = bare_aarch64_cntvct();
    uint64_t gen_ms = (cnt_freq > 0u) ? (((t_gen1 - t_gen0) * 1000ULL) / cnt_freq) : 0u;
    efi_puts(con, "\n[PERF] Generated "); efi_put_u64(con, produced);
    efi_puts(con, " tokens in "); efi_put_u64(con, gen_ms);
    efi_puts(con, " ms\n");
#else
    efi_puts(con, "\n");
#endif
    efi_puts(con, "Done. Log saved to \\barellm_run.log. Returning to UEFI in 5s...\n");
    efi_write_log_file(root);
    root->close(root);
    bs->stall(5000000u);
    return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
}
