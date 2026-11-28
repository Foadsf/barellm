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
extern uint64_t bare_aarch64_current_el(void);
extern uint64_t bare_aarch64_mpidr(void);
extern uint64_t bare_aarch64_midr(void);
extern uint64_t bare_aarch64_at_read(uint64_t va);
extern void     bare_aarch64_save_mmu(uint64_t out5[5]);
extern void     bare_aarch64_dcache_clean(uint64_t addr, uint64_t len);
extern void     bare_aarch64_sev(void);
extern void     bare_aarch64_wfe(void);
extern int64_t  bare_psci_cpu_on_smc(uint64_t target_mpidr, uint64_t entry_addr, uint64_t ctx_id);
extern void     bare_psci_secondary_entry(void);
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
    efi_status_t (EFIAPI *create_event)(uint32_t type, uint64_t notify_tpl,
                                        void *notify_fn, void *notify_ctx, void **event);
    void *fn8;
    efi_status_t (EFIAPI *wait_for_event)(uint64_t n_events, void **events, uint64_t *index);
    void *fn10;
    efi_status_t (EFIAPI *close_event)(void *event);
    void *fn12;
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
    efi_status_t (EFIAPI *get_number_of_processors)(void *self, uint64_t *n_procs,
                                                    uint64_t *n_enabled);
    efi_status_t (EFIAPI *get_processor_info)(void *self, uint64_t proc_num, void *info_buf);
    efi_status_t (EFIAPI *startup_all_aps)(void *self, void (EFIAPI *proc)(void *arg),
                                           uint8_t single_thread, void *wait_event,
                                           uint64_t timeout_us, void *arg,
                                           uint64_t **failed_list);
    efi_status_t (EFIAPI *startup_this_ap)(void *self, void (EFIAPI *proc)(void *arg),
                                           uint64_t proc_num, void *wait_event,
                                           uint64_t timeout_us, void *arg,
                                           uint8_t *finished);
} efi_mp_services_t;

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

static void efi_put_hex(efi_text_out_t *con, uint64_t v) {
    static const char hx[] = "0123456789abcdef";
    char out[19];
    out[0] = '0'; out[1] = 'x';
    int started = 0, pos = 2;
    for (int shift = 60; shift >= 0; shift -= 4) {
        uint8_t d = (uint8_t)((v >> shift) & 0xFu);
        if (d != 0u || started || shift == 0) {
            started = 1;
            out[pos++] = hx[d];
        }
    }
    out[pos] = '\0';
    efi_puts(con, out);
}

#ifdef BARE_EFI_HAS_AARCH64_ASM
static uint64_t efi_measure_cpu_mhz(uint64_t cnt_freq) {
    uint64_t iters = 50000000ULL;
    uint64_t t0 = bare_aarch64_cntvct();
    (void)bare_aarch64_spin_loop(iters);
    uint64_t t1 = bare_aarch64_cntvct();
    uint64_t dt = (t1 > t0) ? (t1 - t0) : 1u;
    /* Cortex-A55 (MIDR part 0xD05) executes SUBS+B.NE in 2 cycles/iter; A78/A76 (0xD41/0xD0B) in 1 cycle/iter */
    uint64_t part = (bare_aarch64_midr() >> 4) & 0xFFFu;
    uint64_t cpi = (part == 0xD05u) ? 2ULL : 1ULL;
    return (iters * cpi * cnt_freq) / (dt * 1000000ULL);
}

/* Qualcomm QCS6490/SC7280 EPSS (qcom,cpufreq-epss) MMIO boost:
   Domain 0 (A55 cpu0..3): 0x18591000
   Domain 1 (A78 cpu4..6): 0x18592000
   Domain 2 (A78 cpu7):    0x18593000
   Protected by AT S1E1R/S1E2R translation probe so unmapped MMIO never faults. */
static void efi_boost_qcom_epss(efi_text_out_t *con, efi_boot_services_t *bs) {
    static const uint64_t domains[3] = { 0x18591000ULL, 0x18592000ULL, 0x18593000ULL };
    for (uint32_t d = 0u; d < 3u; ++d) {
        uint64_t base = domains[d];
        uint64_t par = bare_aarch64_at_read(base);
        if ((par & 1ULL) != 0ULL) {
            efi_puts(con, "[EPSS] dom"); efi_put_u64(con, d);
            efi_puts(con, " @ "); efi_put_hex(con, base);
            efi_puts(con, " unmapped in UEFI MMU (PAR="); efi_put_hex(con, par);
            efi_puts(con, ")\n");
            continue;
        }
        volatile uint32_t *regs = (volatile uint32_t *)(uintptr_t)base;
        uint32_t en = regs[0x00u / 4u];
        if ((en & 1u) == 0u) {
            efi_puts(con, "[EPSS] dom"); efi_put_u64(con, d);
            efi_puts(con, " disabled (REG_ENABLE="); efi_put_hex(con, en);
            efi_puts(con, ")\n");
            continue;
        }
        uint32_t max_idx = 0u, max_lval = 0u, prev_val = 0u, n_opps = 0u;
        for (uint32_t i = 0u; i < 40u; ++i) {
            uint32_t val = regs[(0x100u + i * 4u) / 4u];
            uint32_t lval = val & 0xFFu;
            if (lval == 0u || (i > 0u && val == prev_val)) break;
            prev_val = val;
            n_opps = i + 1u;
            if (lval >= max_lval) {
                max_lval = lval;
                max_idx = i;
            }
        }
        uint32_t st_before = regs[0x20u / 4u] & 0xFFu;
        if (n_opps > 0u) {
            regs[0x320u / 4u] = max_idx;
            bs->stall(2000u);
        }
        uint32_t st_after = regs[0x20u / 4u] & 0xFFu;
        uint64_t max_mhz = (19200000ULL * (uint64_t)max_lval) / 1000000ULL;
        efi_puts(con, "[EPSS] dom"); efi_put_u64(con, d);
        efi_puts(con, " opps="); efi_put_u64(con, n_opps);
        efi_puts(con, " target_idx="); efi_put_u64(con, max_idx);
        efi_puts(con, " ("); efi_put_u64(con, max_mhz);
        efi_puts(con, " MHz) state="); efi_put_u64(con, st_before);
        efi_puts(con, "->"); efi_put_u64(con, st_after);
        efi_puts(con, "\n");
    }
}

/* PSCI multi-core SMP worker block (offsets 0..48 match psci_aarch64.S!) */
typedef struct {
    uint64_t mair;          /* +0  */
    uint64_t tcr;           /* +8  */
    uint64_t ttbr0;         /* +16 */
    uint64_t sctlr;         /* +24 */
    uint64_t vbar;          /* +32 */
    uint64_t stack_top;     /* +40 */
    uint64_t entry_c;       /* +48 */
    uint64_t cnt_freq;      /* +56 */
    uint64_t mpidr;         /* +64 */
    uint64_t midr;          /* +72 */
    uint64_t est_mhz;       /* +80 */
    uint32_t ready;         /* +88 */
    uint32_t shutdown;      /* +92 */
    uint32_t epoch;         /* +96 */
    uint32_t done_epoch;    /* +100 */
    bare_work_fn fn;
    void        *fn_ctx;
    size_t       start;
    size_t       end;
    uint8_t      pad[64];
} bare_smp_worker_t;

static bare_smp_worker_t g_workers[4];
static uint32_t g_online_slots[4];
static uint32_t g_n_workers = 0u;
static uint32_t g_job_epoch = 0u;
static efi_mp_services_t *g_mp_proto = NULL;
static void *g_mp_event = NULL;
static uint32_t g_mp_mode = 0u; /* 0=none, 1=psci, 2=mp_async, 3=mp_blocking */
static uint64_t g_cnt_freq_global = 0u;

static void bare_efi_worker_loop(void *arg) {
    bare_smp_worker_t *w = (bare_smp_worker_t *)arg;
    w->midr = bare_aarch64_midr();
    w->est_mhz = efi_measure_cpu_mhz(w->cnt_freq);
    __atomic_store_n(&w->ready, 1u, __ATOMIC_RELEASE);
    bare_aarch64_sev();

    uint32_t seen = 0u;
    for (;;) {
        uint32_t ep = __atomic_load_n(&w->epoch, __ATOMIC_ACQUIRE);
        if (ep == seen) {
            bare_aarch64_wfe();
            continue;
        }
        seen = ep;
        if (__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE) != 0u) {
            __atomic_store_n(&w->done_epoch, ep, __ATOMIC_RELEASE);
            bare_aarch64_sev();
            return;
        }
        if (w->fn && w->end > w->start) {
            w->fn(w->fn_ctx, w->start, w->end);
        }
        __atomic_store_n(&w->done_epoch, ep, __ATOMIC_RELEASE);
        bare_aarch64_sev();
    }
}

static void EFIAPI efi_mp_persistent_cb(void *arg) {
    (void)arg;
    uint64_t mpidr = bare_aarch64_mpidr() & 0xFF00FFFFFFULL;
    if (mpidr == 0x400ULL || mpidr == 0x500ULL || mpidr == 0x600ULL || mpidr == 0x700ULL) {
        uint32_t slot = (uint32_t)((mpidr >> 8) - 4u);
        g_workers[slot].mpidr = mpidr;
        g_workers[slot].cnt_freq = g_cnt_freq_global;
        bare_efi_worker_loop(&g_workers[slot]);
    }
}

static void EFIAPI efi_mp_probe_cb(void *arg) {
    (void)arg;
    uint64_t mpidr = bare_aarch64_mpidr() & 0xFF00FFFFFFULL;
    if (mpidr == 0x400ULL || mpidr == 0x500ULL || mpidr == 0x600ULL || mpidr == 0x700ULL) {
        uint32_t slot = (uint32_t)((mpidr >> 8) - 4u);
        g_workers[slot].mpidr = mpidr;
        g_workers[slot].midr = bare_aarch64_midr();
        g_workers[slot].est_mhz = efi_measure_cpu_mhz(g_cnt_freq_global);
        __atomic_store_n(&g_workers[slot].ready, 1u, __ATOMIC_RELEASE);
    }
}

static void EFIAPI efi_mp_blocking_cb(void *arg) {
    (void)arg;
    uint64_t mpidr = bare_aarch64_mpidr() & 0xFF00FFFFFFULL;
    if (mpidr == 0x400ULL || mpidr == 0x500ULL || mpidr == 0x600ULL || mpidr == 0x700ULL) {
        uint32_t slot = (uint32_t)((mpidr >> 8) - 4u);
        bare_smp_worker_t *w = &g_workers[slot];
        if (w->fn && w->end > w->start) {
            w->fn(w->fn_ctx, w->start, w->end);
        }
    }
}

static void efi_parallel_for(void *pal_ctx, size_t n_tasks, size_t tile_size,
                             bare_work_fn fn, void *fn_ctx) {
    (void)pal_ctx;
    if (!fn || n_tasks == 0u) return;
    uint32_t nw = g_n_workers;
    if (nw == 0u || n_tasks <= tile_size) {
        fn(fn_ctx, 0u, n_tasks);
        return;
    }

    if (g_mp_mode == 3u && g_mp_proto) {
        size_t chunk = (n_tasks + nw - 1u) / nw;
        for (uint32_t i = 0u; i < 4u; ++i) { g_workers[i].fn = NULL; g_workers[i].start = 0u; g_workers[i].end = 0u; }
        for (uint32_t i = 0u; i < nw; ++i) {
            bare_smp_worker_t *w = &g_workers[g_online_slots[i]];
            size_t s = (size_t)i * chunk;
            size_t e = s + chunk;
            if (s > n_tasks) s = n_tasks;
            if (e > n_tasks) e = n_tasks;
            w->fn = fn;
            w->fn_ctx = fn_ctx;
            w->start = s;
            w->end = e;
        }
        g_mp_proto->startup_all_aps(g_mp_proto, efi_mp_blocking_cb, 0u, NULL, 0u, NULL, NULL);
        return;
    }

    uint32_t ep = ++g_job_epoch;
    if (nw >= 2u) {
        /* Dispatch strictly across the fast Cortex-A78 workers (zero A55 straggler) */
        size_t chunk = (n_tasks + nw - 1u) / nw;
        for (uint32_t i = 0u; i < nw; ++i) {
            bare_smp_worker_t *w = &g_workers[g_online_slots[i]];
            size_t s = (size_t)i * chunk;
            size_t e = s + chunk;
            if (s > n_tasks) s = n_tasks;
            if (e > n_tasks) e = n_tasks;
            w->fn = fn;
            w->fn_ctx = fn_ctx;
            w->start = s;
            w->end = e;
            __atomic_store_n(&w->epoch, ep, __ATOMIC_RELEASE);
        }
        bare_aarch64_sev();
        for (uint32_t i = 0u; i < nw; ++i) {
            bare_smp_worker_t *w = &g_workers[g_online_slots[i]];
            while (__atomic_load_n(&w->done_epoch, __ATOMIC_ACQUIRE) != ep) {
                bare_aarch64_wfe();
            }
        }
    } else {
        /* Only 1 secondary core online: split 50/50 with BSP */
        bare_smp_worker_t *w = &g_workers[g_online_slots[0]];
        size_t mid = n_tasks / 2u;
        w->fn = fn;
        w->fn_ctx = fn_ctx;
        w->start = mid;
        w->end = n_tasks;
        __atomic_store_n(&w->epoch, ep, __ATOMIC_RELEASE);
        bare_aarch64_sev();
        fn(fn_ctx, 0u, mid);
        while (__atomic_load_n(&w->done_epoch, __ATOMIC_ACQUIRE) != ep) {
            bare_aarch64_wfe();
        }
    }
}

static void efi_smp_init(efi_text_out_t *con, efi_boot_services_t *bs, uint64_t cnt_freq) {
    uint64_t el = bare_aarch64_current_el();
    uint64_t bsp_mpidr = bare_aarch64_mpidr() & 0xFF00FFFFFFULL;
    uint64_t bsp_midr = bare_aarch64_midr();
    efi_puts(con, "[SMP] BSP EL="); efi_put_u64(con, el);
    efi_puts(con, " MPIDR="); efi_put_hex(con, bsp_mpidr);
    efi_puts(con, " MIDR="); efi_put_hex(con, bsp_midr);
    efi_puts(con, "\n");

    bare_memset(g_workers, 0, sizeof(g_workers));
    g_n_workers = 0u;
    g_job_epoch = 0u;
    g_mp_proto = NULL;
    g_mp_event = NULL;
    g_mp_mode = 0u;
    g_cnt_freq_global = cnt_freq;

    /* Path 1: UEFI EFI_MP_SERVICES_PROTOCOL (canonical when EDK2 already powered on APs) */
    const efi_guid_t mp_guid = {
        0x3fdda605u, 0xa76eu, 0x4f46u,
        { 0xadu, 0x29u, 0x12u, 0xf4u, 0x53u, 0x1bu, 0x3du, 0x08u }
    };
    void *mp_raw = NULL;
    if (bs->locate_protocol(&mp_guid, NULL, &mp_raw) == 0u && mp_raw) {
        g_mp_proto = (efi_mp_services_t *)mp_raw;
        uint64_t n_procs = 0u, n_enabled = 0u;
        g_mp_proto->get_number_of_processors(g_mp_proto, &n_procs, &n_enabled);
        efi_puts(con, "[SMP] EFI_MP_SERVICES found: procs="); efi_put_u64(con, n_procs);
        efi_puts(con, " enabled="); efi_put_u64(con, n_enabled);
        efi_puts(con, "\n");

        /* Try non-blocking persistent worker pool first (zero per-matmul UEFI overhead!) */
        if (bs->create_event(0u, 8u, NULL, NULL, &g_mp_event) == 0u && g_mp_event) {
            efi_status_t st = g_mp_proto->startup_all_aps(
                g_mp_proto, efi_mp_persistent_cb, 0u, g_mp_event, 0u, NULL, NULL);
            if (st == 0u) {
                for (uint32_t ms = 0u; ms < 500u; ++ms) {
                    uint32_t cnt = 0u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        if (__atomic_load_n(&g_workers[s].ready, __ATOMIC_ACQUIRE) != 0u) cnt++;
                    }
                    if (cnt == 4u) break;
                    bs->stall(1000u);
                }
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (__atomic_load_n(&g_workers[s].ready, __ATOMIC_ACQUIRE) != 0u) {
                        g_online_slots[g_n_workers++] = s;
                        efi_puts(con, "[SMP] MP-Async Core "); efi_put_hex(con, g_workers[s].mpidr);
                        efi_puts(con, " ONLINE | MIDR="); efi_put_hex(con, g_workers[s].midr);
                        efi_puts(con, " | Est. Clock="); efi_put_u64(con, g_workers[s].est_mhz);
                        efi_puts(con, " MHz\n");
                    }
                }
                if (g_n_workers > 0u) {
                    g_mp_mode = 2u;
                    efi_puts(con, "[SMP] Active A78 workers="); efi_put_u64(con, g_n_workers);
                    efi_puts(con, " (EFI_MP_SERVICES async pool)\n");
                    return;
                }
                bs->close_event(g_mp_event);
                g_mp_event = NULL;
            } else {
                efi_puts(con, "[SMP] MP-Async StartupAllAPs rc="); efi_put_hex(con, st);
                efi_puts(con, "; trying blocking mode\n");
                bs->close_event(g_mp_event);
                g_mp_event = NULL;
            }
        }

        /* Fallback: blocking StartupAllAPs */
        bare_memset(g_workers, 0, sizeof(g_workers));
        efi_status_t st2 = g_mp_proto->startup_all_aps(
            g_mp_proto, efi_mp_probe_cb, 0u, NULL, 0u, NULL, NULL);
        if (st2 == 0u) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (__atomic_load_n(&g_workers[s].ready, __ATOMIC_ACQUIRE) != 0u) {
                    g_online_slots[g_n_workers++] = s;
                    efi_puts(con, "[SMP] MP-Block Core "); efi_put_hex(con, g_workers[s].mpidr);
                    efi_puts(con, " ONLINE | MIDR="); efi_put_hex(con, g_workers[s].midr);
                    efi_puts(con, " | Est. Clock="); efi_put_u64(con, g_workers[s].est_mhz);
                    efi_puts(con, " MHz\n");
                }
            }
            if (g_n_workers > 0u) {
                g_mp_mode = 3u;
                efi_puts(con, "[SMP] Active A78 workers="); efi_put_u64(con, g_n_workers);
                efi_puts(con, " (EFI_MP_SERVICES blocking)\n");
                return;
            }
        } else {
            efi_puts(con, "[SMP] MP-Block StartupAllAPs rc="); efi_put_hex(con, st2);
            efi_puts(con, "\n");
        }
    } else {
        efi_puts(con, "[SMP] EFI_MP_SERVICES not present; trying PSCI CPU_ON\n");
    }

    /* Path 2: Raw ARM64 PSCI CPU_ON (when secondary cores are powered off) */
    uint64_t entry_va = (uint64_t)(uintptr_t)&bare_psci_secondary_entry;
    uint64_t entry_par = bare_aarch64_at_read(entry_va);
    uint64_t entry_pa = (entry_par & 0x0000FFFFFFFFF000ULL) | (entry_va & 0xFFFULL);
    if ((entry_par & 1ULL) != 0ULL || entry_pa != entry_va) {
        efi_puts(con, "[SMP] Non-identity MMU map; skipping PSCI SMP\n");
        return;
    }

    uint64_t mmu[5];
    bare_aarch64_save_mmu(mmu);
    bare_aarch64_dcache_clean(entry_va, 4096u);

    static const uint64_t a78_mpidrs[4] = { 0x400ULL, 0x500ULL, 0x600ULL, 0x700ULL };
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint64_t target = a78_mpidrs[i];
        if (target == bsp_mpidr) continue;

        uint64_t stack_addr = 0u;
        if (bs->allocate_pages(0u, 2u, 16u, &stack_addr) != 0u) continue;
        bare_smp_worker_t *w = &g_workers[i];
        w->mair      = mmu[0];
        w->tcr       = mmu[1];
        w->ttbr0     = mmu[2];
        w->sctlr     = mmu[3];
        w->vbar      = mmu[4];
        w->stack_top = (stack_addr + 16u * 4096u) & ~15ULL;
        w->entry_c   = (uint64_t)(uintptr_t)&bare_efi_worker_loop;
        w->cnt_freq  = cnt_freq;
        w->mpidr     = target;
        bare_aarch64_dcache_clean((uint64_t)(uintptr_t)w, sizeof(*w));

        int64_t rc = bare_psci_cpu_on_smc(target, entry_pa, (uint64_t)(uintptr_t)w);
        if (rc != 0) {
            efi_puts(con, "[SMP] PSCI CPU_ON "); efi_put_hex(con, target);
            efi_puts(con, " failed rc="); efi_put_hex(con, (uint64_t)rc);
            efi_puts(con, "\n");
            continue;
        }
        uint32_t ok = 0u;
        for (uint32_t ms = 0u; ms < 500u; ++ms) {
            if (__atomic_load_n(&w->ready, __ATOMIC_ACQUIRE) != 0u) { ok = 1u; break; }
            bs->stall(1000u);
        }
        if (ok) {
            g_online_slots[g_n_workers++] = i;
            efi_puts(con, "[SMP] PSCI Core "); efi_put_hex(con, target);
            efi_puts(con, " ONLINE | MIDR="); efi_put_hex(con, w->midr);
            efi_puts(con, " | Est. Clock="); efi_put_u64(con, w->est_mhz);
            efi_puts(con, " MHz\n");
        }
    }
    if (g_n_workers > 0u) g_mp_mode = 1u;
    efi_puts(con, "[SMP] Active A78 workers="); efi_put_u64(con, g_n_workers);
    efi_puts(con, "\n");
}

static void efi_smp_shutdown(efi_text_out_t *con, efi_boot_services_t *bs) {
    if (g_n_workers == 0u) return;
    if (g_mp_mode == 3u) {
        g_n_workers = 0u;
        return;
    }
    uint32_t ep = ++g_job_epoch;
    for (uint32_t i = 0u; i < g_n_workers; ++i) {
        bare_smp_worker_t *w = &g_workers[g_online_slots[i]];
        __atomic_store_n(&w->shutdown, 1u, __ATOMIC_RELEASE);
        __atomic_store_n(&w->epoch, ep, __ATOMIC_RELEASE);
    }
    bare_aarch64_sev();
    for (uint32_t ms = 0u; ms < 500u; ++ms) {
        uint32_t all_done = 1u;
        for (uint32_t i = 0u; i < g_n_workers; ++i) {
            bare_smp_worker_t *w = &g_workers[g_online_slots[i]];
            if (__atomic_load_n(&w->done_epoch, __ATOMIC_ACQUIRE) != ep) all_done = 0u;
        }
        if (all_done) break;
        bs->stall(1000u);
    }
    if (g_mp_mode == 2u && g_mp_event) {
        uint64_t idx = 0u;
        bs->wait_for_event(1u, &g_mp_event, &idx);
        bs->close_event(g_mp_event);
        g_mp_event = NULL;
        efi_puts(con, "[SMP] APs cleanly returned to EFI_MP_SERVICES\n");
    } else if (g_mp_mode == 1u) {
        bs->stall(20000u);
        efi_puts(con, "[SMP] Secondary A78 cores powered off via PSCI CPU_OFF\n");
    }
    g_n_workers = 0u;
}
#endif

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
    /* VER-03: Audit EDK2 boot CPU frequency BEFORE EPSS boost */
    {
        uint64_t mhz_before = efi_measure_cpu_mhz(cnt_freq);
        efi_puts(con, "[VER-03] CNTFRQ_EL0="); efi_put_u64(con, cnt_freq);
        efi_puts(con, " Hz | Boot CPU Clock (before EPSS)="); efi_put_u64(con, mhz_before);
        efi_puts(con, " MHz\n");
    }
    /* Boost all 3 Qualcomm QCS6490 EPSS clock domains (A55 / A78 / A78 Prime) */
    efi_boost_qcom_epss(con, bs);
    {
        uint64_t mhz_after = efi_measure_cpu_mhz(cnt_freq);
        efi_puts(con, "[VER-03] Boot CPU Clock (after EPSS)="); efi_put_u64(con, mhz_after);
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
#ifdef BARE_EFI_HAS_AARCH64_ASM
    efi_smp_init(con, bs, cnt_freq);
    pal.parallel_for        = (g_n_workers > 0u) ? efi_parallel_for : NULL;
#else
    pal.parallel_for        = NULL;
#endif
    pal.console_putc        = efi_putc_cb;
    pal.monotonic_ticks     = NULL;
    pal.tick_freq_hz        = NULL;

    bare_cpu_ctx_t cpu_ctx;
    bare_backend_t be;
    bare_backend_cpu_init(&be, &cpu_ctx, &pal);

    bare_engine_t eng;
    if (bare_engine_init(&eng, &pal, &be) != BARE_OK) {
        efi_puts(con, "ERR: bare_engine_init failed\n");
#ifdef BARE_EFI_HAS_AARCH64_ASM
        efi_smp_shutdown(con, bs);
#endif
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
    efi_smp_shutdown(con, bs);
#else
    efi_puts(con, "\n");
#endif
    efi_puts(con, "Done. Log saved to \\barellm_run.log. Returning to UEFI in 5s...\n");
    efi_write_log_file(root);
    root->close(root);
    bs->stall(5000000u);
    return 0x8000000000000015ULL; /* EFI_ABORTED: continue BootOrder to UFS Linux */
}
