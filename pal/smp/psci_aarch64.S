/* Minimal AArch64 bare-metal helpers:
   - VER-03 clock audit (CNTVCT_EL0, CNTFRQ_EL0, 1-cycle dependency spin loop)
   - PSCI CPU_ON (SMC/HVC) for Stage-3 bare-metal multi-core bringup on Q6A / RPi 5 */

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

.global bare_aarch64_spin_loop
bare_aarch64_spin_loop:
1:
    subs x0, x0, #1
    b.ne 1b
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
