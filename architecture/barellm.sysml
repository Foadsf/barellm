package BareLLM_Architecture {
    private import ScalarValues::*;

    package Requirements {
        requirement def <'REQ-01'> FreestandingC99Core {
            doc /* The inference core and BPE tokenizer shall conform strictly to
                   freestanding ISO C99 (-std=c99 -pedantic-errors -ffreestanding
                   -fno-builtin -nostdlib) with zero libc, zero libm, zero malloc/free,
                   and zero ISA- or OS-specific #ifdef directives. */
        }
        requirement def <'REQ-02'> ToolchainAndHostAgnosticism {
            doc /* The core and platform adapters shall compile cleanly via single-command
                   invocations across GCC, Clang, MSVC, and TinyCC (tcc), targeting
                   bare-metal UEFI (x86-64, AArch64, RISC-V) and hosted OSes
                   (Linux, Windows, macOS, Android). */
        }
        requirement def <'REQ-03'> PortableBinaryWeightContract {
            doc /* Weights shall use an explicit little-endian 64-byte header, Structure-of-Arrays
                   (SoA) Q8_0 layout (contiguous int8 quants + separate FP32 block scales,
                   block_size = 32), and an optional embedded BTOK byte-level BPE section. */
        }
        requirement def <'REQ-04'> NumericalFidelity {
            doc /* Greedy decoding shall remain bit-exact across CPU thread counts and
                   achieve cosine similarity >= 0.9995 on output logits against the
                   FP32 reference. */
            attribute minCosineSimilarity : Real = 0.9995;
        }
        requirement def <'REQ-05'> CoarseGrainedHeterogeneousOffload {
            doc /* All weights, activations, and KV-cache tensors shall remain resident
                   inside the active compute backend for an entire forward pass; only
                   input token IDs enter and a single 4-byte output token ID returns
                   per decode step. */
        }
        requirement def <'REQ-06'> AsymmetricTopologySafety {
            doc /* Multi-core CPU execution shall prevent big.LITTLE straggler stalls
                   (e.g., QCS6490 1+3x Cortex-A78 + 4x Cortex-A55) via dynamic
                   work-stealing tiles or explicit big-cluster pinning. */
        }
        requirement def <'REQ-07'> SingleSourceGPUKernels {
            doc /* GPU compute kernels shall be authored once in OpenCL C (kernels/q8_0_ops.cl)
                   using 32-bit packed int8 loads and consumed both natively by OpenCL 1.2
                   and offline-compiled via clspv into SPIR-V for Vulkan 1.1. */
        }
    }

    package DataContracts {
        attribute def ModelHyperparams {
            attribute dim         : Integer = 1024;
            attribute hiddenDim   : Integer = 3072;
            attribute nLayers     : Integer = 28;
            attribute nHeads      : Integer = 16;
            attribute nKvHeads    : Integer = 8;
            attribute headDim     : Integer = 128;
            attribute vocabSize   : Integer = 151936;
            attribute maxSeqLen   : Integer = 2048;
            attribute q8BlockSize : Integer = 32;
            attribute rmsEps      : Real    = 1.0e-6;
            attribute ropeTheta   : Real    = 1000000.0;
        }
        item def SoA_Q8_0_Tensor {
            attribute rows        : Integer;
            attribute cols        : Integer;
            attribute quantsBytes : Integer;
            attribute scalesBytes : Integer;
        }
        item def FlatArena {
            attribute baseAddr   : Integer;
            attribute capacityB  : Integer;
            attribute offsetB    : Integer;
            attribute alignmentB : Integer = 64;
        }
        item def BackendBufHandle {
            attribute opaqueId  : Integer;
            attribute sizeBytes : Integer;
            attribute zeroCopy  : Boolean;
        }
        item def TokenId {
            attribute id : Integer;
        }
    }

    package Interfaces {
        private import DataContracts::*;
        port def PlatformPort {
            out item workArena      : FlatArena;
            out item weightBlob     : FlatArena;
            in  item consoleOutByte : Integer;
            out item monotonicTicks : Integer;
            out item tickFreqHz     : Integer;
            attribute supportsWorkStealing : Boolean;
        }
        port def ComputeBackendPort {
            in  item allocReq   : SoA_Q8_0_Tensor;
            out item bufHandle  : BackendBufHandle;
            in  item inputToken : TokenId;
            out item nextToken  : TokenId;
        }
        port def ShaderArtifactPort {
            out item openclSourceText : String;
            out item spirvWordArray   : Integer;
        }
        interface def CoreToPlatformIf {
            end coreEnd : ~PlatformPort;
            end palEnd  : PlatformPort;
        }
        interface def CoreToBackendIf {
            end coreEnd    : ~ComputeBackendPort;
            end backendEnd : ComputeBackendPort;
        }
    }

    package Structure {
        private import DataContracts::*;
        private import Interfaces::*;

        part def ArenaAllocator;
        part def WeightHeaderParser;
        part def FreestandingIEEE754Math;
        part def BPETokenizer;
        part def TransformerOrchestrator;

        part def InferenceCore {
            attribute params : ModelHyperparams;
            port pal     : ~PlatformPort;
            port backend : ~ComputeBackendPort;
            part arenaAlloc  : ArenaAllocator;
            part weightParse : WeightHeaderParser;
            part mathLib     : FreestandingIEEE754Math;
            part tokenizer   : BPETokenizer;
            part graph       : TransformerOrchestrator;
        }

        abstract part def PlatformAdapter { port service : PlatformPort; }
        part def OptionalArchSMPStub;
        part def PAL_UEFI_BareMetal :> PlatformAdapter { part smpStub : OptionalArchSMPStub; }
        part def PAL_POSIX :> PlatformAdapter;
        part def PAL_Win32 :> PlatformAdapter;

        abstract part def ComputeBackend { port compute : ComputeBackendPort; }
        part def Backend_CPU_C99 :> ComputeBackend { port palDispatch : ~PlatformPort; }
        part def Backend_OpenCL_Dynamic :> ComputeBackend { port shaders : ~ShaderArtifactPort; }
        part def Backend_Vulkan_SPIRV :> ComputeBackend { port shaders : ~ShaderArtifactPort; }
        part def SingleSourceKernelPack { port artifacts : ShaderArtifactPort; }

        part def BareLLMSystem {
            part core    : InferenceCore;
            part pal     : PlatformAdapter;
            part backend : ComputeBackend;
            interface : CoreToPlatformIf connect core.pal to pal.service;
            interface : CoreToBackendIf  connect core.backend to backend.compute;
        }
    }

    package Verification {
        private import Requirements::*;
        private import Structure::*;

        verification def <'VER-01'> AuditFreestandingSymbols {
            doc /* nm -u core_bundle.o must emit zero undefined external symbols. */
            objective { verify FreestandingC99Core; }
        }
        verification def <'VER-02'> VerifyLogitCosineAndBitExactness {
            doc /* Cosine >= 0.9995 vs FP32 reference; bit-exact across thread counts;
                   BTOK BPE round-trip verified. */
            objective { verify NumericalFidelity; }
        }
        verification def <'VER-03'> AuditBareMetalDVFSClock {
            doc /* Measure effective AArch64 CPU MHz at UEFI handoff via CNTVCT_EL0. */
            objective { verify AsymmetricTopologySafety; }
        }
        verification def <'VER-04'> VerifySingleSourceShaderEquivalence {
            doc /* Assert max|CPU - OCL| and max|CPU - VK| < 1e-4 on identical Q8_0 model. */
            objective { verify SingleSourceGPUKernels; }
        }
        satisfy FreestandingC99Core               by Structure::InferenceCore;
        satisfy PortableBinaryWeightContract      by Structure::WeightHeaderParser;
        satisfy CoarseGrainedHeterogeneousOffload by Structure::ComputeBackend;
        satisfy SingleSourceGPUKernels            by Structure::SingleSourceKernelPack;
    }
}
