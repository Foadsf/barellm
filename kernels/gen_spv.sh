#!/usr/bin/env bash
set -euo pipefail

clspv -cl-std=CL1.2 --int8=0 --cluster-pod-kernel-args=1 --pod-pushconstant \
      --no-inline-single -O3 kernels/q8_0_ops.cl -o kernels/q8_0_ops.spv

python3 - <<'EOF'
import struct
with open("kernels/q8_0_ops.spv", "rb") as f:
    data = f.read()
assert len(data) % 4 == 0
words = struct.unpack(f"<{len(data)//4}I", data)
with open("include/q8_0_spv_blobs.h", "w", encoding="utf-8") as out:
    out.write("#ifndef BARELLM_Q8_SPV_BLOBS_H\n#define BARELLM_Q8_SPV_BLOBS_H\n#include <stdint.h>\n")
    out.write(f"static const uint32_t bare_q8_spv_words[{len(words)}] = {{\n")
    for i in range(0, len(words), 8):
        out.write("    " + ", ".join(f"0x{w:08x}u" for w in words[i:i+8]) + ",\n")
    out.write("};\n#endif\n")
print(f"Generated include/q8_0_spv_blobs.h ({len(words) * 4} bytes SPIR-V)")
EOF
