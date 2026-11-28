# BareLLM

Cross-platform, toolchain-agnostic, freestanding ISO C99 LLM inference engine with swappable CPU (`SoA Q8_0`), dynamic OpenCL 1.2, dynamic Vulkan 1.1 + SPIR-V, and zero-EDK2 bare-metal UEFI (`BOOTAA64.EFI` / `BOOTX64.EFI`) targets.

- **License:** MIT (`LICENSE`)
- **Canonical Architecture Specification:** [`architecture/barellm.sysml`](architecture/barellm.sysml) (SysML v2)

## Architecture

| Layer | Directory | Constraints & Responsibilities |
| :--- | :--- | :--- |
| **Inference Core** | `core/`, `include/` | Strict freestanding ISO C99 (`-std=c99 -pedantic-errors -ffreestanding -fno-builtin`); zero `libc`, zero `libm`, zero `malloc`, zero `#ifdef`. Flat arena allocator, minimax IEEE-754 math, SoA `Q8_0` loader, embedded `BTOK` byte-level BPE tokenizer, Qwen3 transformer graph (GQA, QK-RMSNorm, NeoX RoPE, SwiGLU, KV cache). |
| **Platform Adapters** | `pal/` | Thin target adapters supplying arena, weight blob, work-stealing `parallel_for`, console I/O, and monotonic timer: `pal_posix.c` (Linux/macOS/SBCs), `pal_win32.c` (Windows), `pal_efi.c` + `pal/smp/psci_aarch64.S` (zero-EDK2 bare-metal UEFI + ARM PSCI `CPU_ON` & `CNTVCT_EL0` clock audit). |
| **Compute Backends** | `backends/`, `kernels/` | 10-op device-resident `bare_backend_t` vtable: portable C99 `SoA Q8_0` (`backend_cpu_c99.c`, auto-vectorizes to ARMv8.2 `sdot` under Clang 18), single-source OpenCL C kernels (`kernels/q8_0_ops.cl`), zero-SDK dynamic OpenCL 1.2 (`backend_ocl.c`), and single-command-buffer dynamic Vulkan 1.1 + `clspv` SPIR-V (`backend_vk_spv.c`). |
| **Offline Tools** | `tools/` | Zero-PyTorch HuggingFace Qwen3 BF16/FP16/FP32 safetensors → `.bllm` converter (`export_qwen3_bllm.py`) and numerical/BPE reference verifier (`verify_mvp.py`). |

## Verified Hardware Results

| Target & Check | Command | Measured Result |
| :--- | :--- | :--- |
| **x86-64 Linux (`VER-01` & `VER-02`)** | `make verify-mvp` | `VER-01 PASS` (`0` undefined external symbols); `VER-02 PASS` (16/16 greedy tokens bit-exact across 1T, 4T, FP32; logit cosine `0.999740`; BTOK exact) |
| **Radxa Dragon Q6A (QCS6490, Clang 18 `SDOT`)** | `make ocl CC=clang ARCH="-march=armv8.2-a+dotprod+fp16"` | `VER-01 PASS` (`0` undef symbols); `objdump -d barellm \| grep sdot` emits `sdot v1.4s, v5.16b, v4.16b` & `sdot v1.4s, v3.16b, v2.16b`; `VER-02 PASS` (logit cosine `0.999741`) |
| **Radxa Dragon Q6A Adreno 643 OpenCL GPU** | `./barellm --model tiny_qwen3.bllm --backend ocl --steps 16 --dump-logits logits_ocl.f32` | `[OpenCL] Device: QUALCOMM Adreno(TM) 635`; 16/16 tokens bit-exact vs CPU & FP32; CPU vs GPU logit cosine `1.000000` (`MAX_DIFF = 4.768372e-07`) |
| **Bare-Metal AArch64 UEFI (`BOOTAA64.EFI`) — Live on Dragon Q6A** | Booted `BOOTAA64.EFI` + `Qwen/Qwen3-0.6B-Base` (`674754176` bytes, `--max-seq 256`) from FAT32 USB ESP | Loaded `layers=28 dim=1024 vocab=151936 arena=67806720 B` with zero OS/libc; generated `"The capital of France is Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. The"` (`24 tokens in 7113 ms` single-core BSP `MIDR=0x412fd050`); logged `\barellm_run.log` and returned cleanly to Linux |
| **Q6A Real `Qwen3-0.6B-Base` (Linux CPU 1T, `cpu7` @ 2.71 GHz)** | `taskset -c 7 ./barellm --model model.bllm --backend cpu --threads 1 --steps 24` | `prefill=5 tok (4.8 tok/s) \| decode=24 tok (4.9 tok/s)` |
| **Q6A Real `Qwen3-0.6B-Base` (Linux CPU 4T, `cpu4-7` @ 2.4–2.7 GHz)** | `taskset -c 4-7 ./barellm --model model.bllm --backend cpu --threads 4 --steps 24` | `prefill=5 tok (14.8 tok/s) \| decode=24 tok (15.2 tok/s)` |
| **Q6A Real `Qwen3-0.6B-Base` (Linux Adreno 643 OpenCL GPU)** | `./barellm --model model.bllm --backend ocl --steps 24` | `[OpenCL] Device: QUALCOMM Adreno(TM) 635`; `prefill=5 tok (6.8 tok/s) \| decode=24 tok (7.3 tok/s)` (identical greedy text) |

### Qualcomm QCS6490 / Dragon Q6A Bare-Metal UEFI Hardware Findings
- **EPSS Clocks (`0x18591000`, `0x18592000`, `0x18593000`):** Mapped in EDK2 MMU and already at maximum OPP at UEFI handoff (`dom0` A55 `1958 MHz` `state=102`, `dom1` A78 `2400 MHz` `state=125`, `dom2` A78 Prime `2707 MHz` `state=141`).
- **SMP Bringup (`PSCI_CPU_ON`):** Before `ExitBootServices()`, Qualcomm `QcomPkg` EDK2 does not expose `EFI_MP_SERVICES_PROTOCOL` and keeps secondary cores `0x400..0x700` powered on internally (`PSCI_CPU_ON` returns `-4` / `PSCI_ALREADY_ON`). Calling `ExitBootServices()` triggers `QcomPkg` to power off APs so `PSCI_CPU_ON` succeeds — after which UEFI `SimpleFileSystem` and runtime `SetVariable` (`qcom_qseecom.uefisecapp.0`) are unavailable, requiring HDMI GOP framebuffer or GENI UART console output.
- **GPU / NPU in UEFI:** `qcom,adreno-635.0` and `qcom,sc7280-cdsp-pas` (`cdsp.mbn`) sit behind TrustZone PAS signed-firmware authentication and Arm SMMU; on the Dragon Q6A, GPU compute is driven canonically via the hosted Linux `backend_ocl.c` (`make ocl`) backend.

## Quick Start (`VER-01` & `VER-02`)

```bash
make verify-mvp
```

## Radxa Dragon Q6A (ARMv8.2-A `SDOT` + Adreno 643 OpenCL)

```bash
# 1. Build CPU + dynamic OpenCL binary with Clang 18 (emits ARMv8.2 SDOT, zero -lOpenCL link dep)
make ocl CC=clang ARCH="-march=armv8.2-a+dotprod+fp16"

# 2. Verify auto-vectorized AArch64 SDOT emission
objdump -d barellm | grep -m 5 sdot

# 3. Export HuggingFace Qwen3-0.6B -> single self-contained .bllm (stdlib + NumPy only)
python3 tools/export_qwen3_bllm.py ./Qwen3-0.6B qwen3-0.6b.bllm --max-seq 2048

# 4. Run on 4x Cortex-A78 big cluster (avoids A55 big.LITTLE stragglers)
taskset -c 4-7 ./barellm --model qwen3-0.6b.bllm --backend cpu --threads 4 \
    --prompt "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"

# 5. Run on Adreno 643 GPU via dynamic OpenCL 1.2
./barellm --model qwen3-0.6b.bllm --backend ocl \
    --prompt "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
```

## Single-Source Vulkan 1.1 + SPIR-V (`VER-04`)

```bash
./kernels/gen_spv.sh
make gpu
./barellm --model tiny_qwen3.bllm --backend cpu --steps 16 --dump-logits logits_cpu.f32
./barellm --model tiny_qwen3.bllm --backend ocl --steps 16 --dump-logits logits_ocl.f32
./barellm --model tiny_qwen3.bllm --backend vk  --steps 16 --dump-logits logits_vk.f32
```

## Windows (MSVC Developer Prompt)

```bat
build.bat          # CPU only
build.bat ocl      # CPU + dynamic OpenCL
build.bat gpu      # CPU + dynamic OpenCL + dynamic Vulkan
```

## Bare-Metal UEFI (`BOOTAA64.EFI` / `BOOTX64.EFI`)

```bash
make efi-aarch64
mkdir -p esp/EFI/BOOT
cp BOOTAA64.EFI esp/EFI/BOOT/BOOTAA64.EFI
cp tiny_qwen3.bllm esp/model.bllm

# Test in QEMU AAVMF before copying to a FAT32 SD card
qemu-system-aarch64 -M virt -cpu cortex-a76 -m 2G \
    -bios /usr/share/AAVMF/AAVMF_CODE.fd \
    -drive format=raw,file=fat:rw:esp -nographic
```
