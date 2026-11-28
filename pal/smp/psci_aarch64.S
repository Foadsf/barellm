/* AArch64 bare-metal UEFI hardware primitives:
   - VER-03 clock audit (CNTVCT_EL0, CNTFRQ_EL0, 1-cycle dependency spin loop)
   - MMU translation probe (AT S1E1R/S1E2R + PAR_EL1) for crash-proof MMIO checks
   - System register capture (CurrentEL, MPIDR_EL1, MIDR_EL1, MAIR/TCR/TTBR0/SCTLR/VBAR)
   - Cache clean to PoC (DC CVAC) before waking secondary cores
   - PSCI CPU_ON / CPU_OFF (SMC/HVC) + MMU-cloning secondary core trampoline */

.text
.align 2

.global bare_aarch64_cntvct
bare_aarch64_cntvct:
    isb
    mrs x0, cntvct_el0
    ret

.global bare_aarch64_cntfrq
bare_aarch64_cntfrq:
    mrs x0, cntfrq_el0
    ret

.align 4
.global bare_aarch64_spin_loop
bare_aarch64_spin_loop:
1:
    subs x0, x0, #1
    b.ne 1b
    ret

.global bare_aarch64_current_el
bare_aarch64_current_el:
    mrs x0, CurrentEL
    lsr x0, x0, #2
    ret

.global bare_aarch64_mpidr
bare_aarch64_mpidr:
    mrs x0, mpidr_el1
    ret

.global bare_aarch64_midr
bare_aarch64_midr:
    mrs x0, midr_el1
    ret

/* Returns PAR_EL1 after AT S1E1R/S1E2R(addr). Bit 0 == 0 means mapped! */
.global bare_aarch64_at_read
bare_aarch64_at_read:
    mrs x1, CurrentEL
    lsr x1, x1, #2
    cmp x1, #2
    b.eq 1f
    at s1e1r, x0
    b 2f
1:
    at s1e2r, x0
2:
    isb
    mrs x0, par_el1
    ret

/* Capture BSP MMU registers into uint64_t out[5] = {mair, tcr, ttbr0, sctlr, vbar} */
.global bare_aarch64_save_mmu
bare_aarch64_save_mmu:
    mrs x1, CurrentEL
    lsr x1, x1, #2
    cmp x1, #2
    b.eq 1f
    mrs x2, mair_el1
    mrs x3, tcr_el1
    mrs x4, ttbr0_el1
    mrs x5, sctlr_el1
    mrs x6, vbar_el1
    b 2f
1:
    mrs x2, mair_el2
    mrs x3, tcr_el2
    mrs x4, ttbr0_el2
    mrs x5, sctlr_el2
    mrs x6, vbar_el2
2:
    str x2, [x0, #0]
    str x3, [x0, #8]
    str x4, [x0, #16]
    str x5, [x0, #24]
    str x6, [x0, #32]
    ret

/* Clean D-cache range [addr, addr + len) to PoC so MMU-off secondary cores see it */
.global bare_aarch64_dcache_clean
bare_aarch64_dcache_clean:
    add x1, x0, x1
    bic x0, x0, #63
1:
    cmp x0, x1
    b.hs 2f
    dc cvac, x0
    add x0, x0, #64
    b 1b
2:
    dsb sy
    isb
    ret

.global bare_aarch64_sev
bare_aarch64_sev:
    dsb ish
    sev
    ret

.global bare_aarch64_wfe
bare_aarch64_wfe:
    wfe
    ret

/* int64_t bare_psci_cpu_on_smc(uint64_t target_mpidr, uint64_t entry_addr, uint64_t ctx_id) */
.global bare_psci_cpu_on_smc
bare_psci_cpu_on_smc:
    mov x3, x2
    mov x2, x1
    mov x1, x0
    movz x0, #0x0003
    movk x0, #0xC400, lsl #16   /* PSCI_0_2_FN64_CPU_ON = 0xC4000003 */
    smc #0
    ret

/* int64_t bare_psci_cpu_on_hvc(uint64_t target_mpidr, uint64_t entry_addr, uint64_t ctx_id) */
.global bare_psci_cpu_on_hvc
bare_psci_cpu_on_hvc:
    mov x3, x2
    mov x2, x1
    mov x1, x0
    movz x0, #0x0003
    movk x0, #0xC400, lsl #16
    hvc #0
    ret

/* void bare_psci_cpu_off_smc(void) */
.global bare_psci_cpu_off_smc
bare_psci_cpu_off_smc:
    dsb sy
    isb
    movz x0, #0x0002
    movk x0, #0x8400, lsl #16   /* PSCI_0_2_FN_CPU_OFF = 0x84000002 */
    smc #0
1:
    wfe
    b 1b

/* Secondary core entry point from PSCI_CPU_ON:
   x0 = bare_smp_worker_t *ctx (identity-mapped physical == virtual address):
     +0:  mair
     +8:  tcr
     +16: ttbr0
     +24: sctlr
     +32: vbar
     +40: stack_top
     +48: entry_c (void (*)(void *ctx)) */
.global bare_psci_secondary_entry
bare_psci_secondary_entry:
    mov x19, x0
    msr daifset, #0xf
    mrs x1, CurrentEL
    lsr x1, x1, #2
    cmp x1, #2
    b.eq 2f

    /* EL1 bringup: enable FP/NEON + clone BSP MMU/caches */
    movz x2, #0x0030, lsl #16   /* CPACR_EL1.FPEN = 0b11 (bits 21:20) */
    msr cpacr_el1, x2
    isb

    ldr x2, [x19, #0]
    msr mair_el1, x2
    ldr x2, [x19, #8]
    msr tcr_el1, x2
    ldr x2, [x19, #16]
    msr ttbr0_el1, x2
    ldr x2, [x19, #32]
    msr vbar_el1, x2
    dsb sy
    tlbi vmalle1
    dsb sy
    isb
    ldr x2, [x19, #24]
    msr sctlr_el1, x2
    isb
    b 3f

2:
    /* EL2 bringup: enable FP/NEON + clone BSP MMU/caches */
    msr cptr_el2, xzr
    isb

    ldr x2, [x19, #0]
    msr mair_el2, x2
    ldr x2, [x19, #8]
    msr tcr_el2, x2
    ldr x2, [x19, #16]
    msr ttbr0_el2, x2
    ldr x2, [x19, #32]
    msr vbar_el2, x2
    dsb sy
    tlbi alle2
    dsb sy
    isb
    ldr x2, [x19, #24]
    msr sctlr_el2, x2
    isb

3:
    ldr x2, [x19, #40]
    mov sp, x2
    mov x0, x19
    ldr x2, [x19, #48]
    blr x2
    b bare_psci_cpu_off_smc
