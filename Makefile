CC      ?= cc
PYTHON  ?= python3
CFLAGS  := -std=c99 -pedantic-errors -Wall -Wextra -Werror -O3 -Iinclude -Icore
ARCH    ?= -march=native

CORE_SRCS := core/arena.c core/math_ieee754.c core/weights_soa.c \
             core/tokenizer_bpe.c core/transformer.c backends/backend_cpu_c99.c

.PHONY: all cpu ocl vk gpu verify-freestanding verify-mvp efi-aarch64 efi-x64 clean

all: cpu

cpu:
	$(CC) $(CFLAGS) $(ARCH) $(CORE_SRCS) pal/pal_posix.c -lpthread -o barellm

ocl:
	$(CC) $(CFLAGS) $(ARCH) -DBARE_ENABLE_OCL $(CORE_SRCS) \
	      backends/backend_ocl.c pal/pal_posix.c -lpthread -ldl -o barellm

vk:
	$(CC) $(CFLAGS) $(ARCH) -DBARE_ENABLE_VK $(CORE_SRCS) \
	      backends/backend_vk_spv.c pal/pal_posix.c -lpthread -ldl -o barellm

gpu:
	$(CC) $(CFLAGS) $(ARCH) -DBARE_ENABLE_OCL -DBARE_ENABLE_VK $(CORE_SRCS) \
	      backends/backend_ocl.c backends/backend_vk_spv.c pal/pal_posix.c \
	      -lpthread -ldl -o barellm

# VER-01: Must output zero undefined external symbols
NO_LOOP_DIST := $(shell $(CC) -fno-tree-loop-distribute-patterns -x c -c /dev/null -o /dev/null 2>/dev/null && echo -fno-tree-loop-distribute-patterns)

verify-freestanding:
	rm -rf build_fs && mkdir -p build_fs
	for f in $(CORE_SRCS); do \
	  $(CC) $(CFLAGS) -ffreestanding -fno-builtin $(NO_LOOP_DIST) \
	        -c $$f -o build_fs/$$(basename $$f .c).o; \
	done
	ld -r build_fs/*.o -o build_fs/core_bundle.o
	@UNDEF=$$(nm -u build_fs/core_bundle.o); \
	if [ -n "$$UNDEF" ]; then \
	  echo "VER-01 FAIL: Undefined external symbols found:"; \
	  echo "$$UNDEF"; exit 1; \
	else \
	  echo "VER-01 PASS: 0 undefined external symbols in freestanding C99 core."; \
	fi

verify-mvp: verify-freestanding cpu
	$(PYTHON) tools/verify_mvp.py ./barellm

# Bare-metal UEFI for Radxa Dragon Q6A / Raspberry Pi 5 / QEMU AAVMF
efi-aarch64:
	clang --target=aarch64-unknown-windows -std=c99 -O3 -march=armv8.2-a+dotprod \
	      -ffreestanding -fno-builtin -nostdlib -DBARE_EFI_HAS_AARCH64_ASM \
	      -fuse-ld=lld -Wl,-entry:efi_main,-subsystem:efi_application \
	      -Iinclude -Icore $(CORE_SRCS) pal/pal_efi.c pal/smp/psci_aarch64.S \
	      -o BOOTAA64.EFI

# Bare-metal UEFI for x86-64 / QEMU OVMF
efi-x64:
	clang --target=x86_64-unknown-windows -std=c99 -O3 -mavx2 -mfma \
	      -ffreestanding -fno-builtin -nostdlib -mno-stack-arg-probe \
	      -fuse-ld=lld -Wl,-entry:efi_main,-subsystem:efi_application \
	      -Iinclude -Icore $(CORE_SRCS) pal/pal_efi.c -o BOOTX64.EFI

clean:
	rm -rf barellm BOOTAA64.EFI BOOTX64.EFI build_fs tiny_qwen3.bllm logits_*.f32
