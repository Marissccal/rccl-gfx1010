# RCCL for gfx1010 (AMD RDNA1) — Multi-GPU AllReduce on RX 5700 / RX 5700 XT

**RCCL compiled from source with gfx1010 support, enabling 3-GPU tensor parallelism on consumer AMD cards.**

By [Hernan Sebastian Abeldaño](https://www.linkedin.com/in/hernan-abelda%C3%B1o/) — Researcher in AI, Blockchain Technologies and Cybersecurity

---

## Why This Exists

AMD's official ROCm stack does **not** support gfx1010 (RDNA1) in RCCL. Without RCCL, multi-GPU collective operations (AllReduce) fail, making true tensor parallelism impossible on RX 5700 / RX 5700 XT cards.

This repo contains:
- **`rccl-gfx1010-rocm63-compat.patch`** — compatibility patch to compile RCCL's `develop_deprecated` branch against ROCm 6.3
- **Step-by-step build guide**
- **PCIe topology requirements** (critical — this is the hidden failure mode)
- **Test scripts** to verify AllReduce works

---

## Hardware Tested

- 3x AMD RX 5700 XT (gfx1010, 8 GB VRAM each = 24 GB total)
- AMD Ryzen 7 5700G (B550 chipset)
- Ubuntu 22.04, ROCm 6.3
- **AllReduce 3-GPU: PASS ✓**

---

## ⚠️ PCIe Topology Requirement (Read This First)

**This is the most common failure mode.** RCCL requires all GPUs to be connected **CPU-direct**, not via chipset.

Check your topology:
```bash
lspci -vv | grep -A 3 "VGA\|Display" | grep "LnkSta"
```

| Link | Result |
|------|--------|
| `Speed 8GT/s (ok), Width x16` | ✓ CPU-direct, will work |
| `Speed 5GT/s (downgraded), Width x1 (downgraded)` | ✗ Chipset-connected, WILL FAIL |

**On AMD B550/X570 boards**: the physical "PCIe x4" slot near the bottom is typically wired to the chipset (400 Series PCIe port), not the CPU. It runs at x1 Gen2 (~0.5 GB/s) — insufficient for RCCL.

**Solution**: Use the M.2 Socket 3 (M-key, CPU PCIe x4) with an M.2-to-PCIe adapter. Even if it negotiates x1 electrically, CPU-direct x1 Gen3 (~1 GB/s) is sufficient for RCCL.

---

## The Patch

**File**: `rccl-gfx1010-rocm63-compat.patch`

**What it does**: Adds a compatibility stub for `hipStreamBatchMemOpParams` — a HIP type added in ROCm 6.4 that RCCL references in `ce_coll.cc` (Copy Engine collectives for NVLink/NVLS). This code path is **never executed** on consumer PCIe GPUs, so the stub safely returns `hipSuccess`.

```c
// rocmwrap.h — add inside the include guard, before any usage
struct hipStreamBatchMemOpWaitValueParams_st {
    unsigned int flags;
    hipDeviceptr_t address;
    uint32_t value;
    uint32_t mask;
    uint32_t value64;
};
struct hipStreamBatchMemOpWriteValueParams_st {
    unsigned int flags;
    hipDeviceptr_t address;
    uint32_t value;
    uint32_t mask;
    uint32_t value64;
};
union hipStreamBatchMemOpParams {
    enum hipStreamBatchMemOpType operation;
    struct hipStreamBatchMemOpWaitValueParams_st waitValue;
    struct hipStreamBatchMemOpWriteValueParams_st writeValue;
};
static inline hipError_t hipStreamBatchMemOp(
    hipStream_t stream, unsigned int count,
    hipStreamBatchMemOpParams* paramArray, unsigned int flags) {
    return hipSuccess;
}
#define CU_STREAM_WAIT_VALUE_EQ 0x1
#define CU_STREAM_WRITE_VALUE_DEFAULT 0x0
```

---

## Build Instructions

### 1. System Dependencies

```bash
sudo apt install git-lfs libopenmpi3 roctracer-dev miopen-hip hipblas \
  hipsparse hipsolver rocrand rocfft rccl hipfft hipsparselt libfmt-dev

# Add ROCm 6.4 repo (for hipify-clang only)
# See: https://rocm.docs.amd.com/en/latest/deploy/linux/os-native/install.html
sudo apt install hipify-clang

# CRITICAL: use ROCm-version of rocm-device-libs, NOT Ubuntu's (5.0.0 breaks build)
sudo apt install rocm-device-libs=1.0.0.60300-39~22.04
```

### 2. GRUB — IOMMU Passthrough (mandatory)

```bash
sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT=.*/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash iommu=pt"/' /etc/default/grub
sudo update-grub
sudo reboot
```

Without `iommu=pt`, RCCL will init correctly but fail at the first collective with `hipErrorIllegalState`.

### 3. Clone and Patch RCCL

```bash
git clone https://github.com/ROCm/rccl ~/rccl
cd ~/rccl
git checkout develop_deprecated
patch -p1 < /path/to/rccl-gfx1010-rocm63-compat.patch
```

### 4. Build

```bash
export PATH=/opt/rocm-6.4.0/bin:/opt/rocm-6.3.0/bin:/usr/bin:$PATH
export ROCM_PATH=/opt/rocm-6.3.0
export ROCM_DIR=/opt/rocm-6.3.0

cd ~/rccl
nohup ./install.sh --amdgpu_targets gfx1010 --jobs $(nproc) > ~/rccl-build.log 2>&1 &
# Takes ~2-4 hours
```

### 5. Install

```bash
mkdir -p ~/torch-gfx1010/lib
cp ~/rccl/build/release/librccl.so.1.0 ~/torch-gfx1010/lib/librccl.so.1.0.gfx1010
cd ~/torch-gfx1010/lib
ln -sf librccl.so.1.0.gfx1010 librccl.so.1
ln -sf librccl.so.1 librccl.so
```

### 6. Test AllReduce

```bash
# Build test binary
hipcc --offload-arch=gfx1010 \
  -o /tmp/rccl_test test/rccl_allreduce_test.cpp \
  -L~/torch-gfx1010/lib -lrccl -lpthread

# Run
LD_LIBRARY_PATH=~/torch-gfx1010/lib:/opt/rocm-6.3.0/lib /tmp/rccl_test
# Expected: [rank 0/1/2] PASS: [6.0, 6.0, 6.0, 6.0]
```

---

## Note on `roc-obj-ls` False Negative

`roc-obj-ls librccl.so.1.0` may return empty — this is a **false negative**. The tool doesn't handle the CCOB compressed format used in ROCm 6.x. Manual extraction (`.hip_fatbin` → CCOB header → zstd decompress) confirms the gfx1010 code objects are present:
```
amdgcn-amd-amdhsa--gfx1010
hipv4-amdgcn-amd-amdhsa--gfx1010
```

---

## Beyond RCCL: running LLMs on gfx1010 (layer-split)

The RCCL patch above unlocks **tensor parallelism** (`--split-mode row`, AllReduce every token).
It works, but on consumer RDNA1 it's a research-grade path — slow, and dependent on CPU-direct
PCIe topology. For day-to-day LLM inference the reliable engine is **layer-split** llama.cpp,
which does *not* use RCCL but hits a different gfx1010 wall: **no peer-to-peer copy**.

Two sibling directories document that path (added after bringing up Qwen3.8-27B, a thinking +
tool-calling model, across all four cards):

- **[`llama.cpp-gfx1010/`](./llama.cpp-gfx1010/)** — the two-line peer-copy fix
  (`cudaMemcpyPeerAsync` → `hipMemcpyAsync(..., hipMemcpyDefault, ...)`), a durable
  locate-and-apply procedure that survives `master` drift, a reproducible build script, and
  notes on loading new architectures (qwen35 + MTP).
- **[`rocm-6.3.0-pin/`](./rocm-6.3.0-pin/)** — why gfx1010 must stay on ROCm 6.3.0 and how to
  pin the **entire** toolchain (compilers included, ~58 packages). A runtime-only hold lets the
  dev packages escape to 6.4.0, which breaks gfx1010 — invisibly, until you next recompile.

Measured on the 4-GPU box: dense 27B (Q4_K_M) ~10 tok/s, 30B-MoE (Qwen3-Coder) up to ~32 tok/s,
both via layer-split.

---

## Related Projects

- [Efenstor/PyTorch-ROCm-gfx1010](https://github.com/Efenstor/PyTorch-ROCm-gfx1010) — PyTorch wheels with gfx1010 support (required for ExLlamaV2)
- [ROCm/rccl](https://github.com/ROCm/rccl) — upstream RCCL
- [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) — inference frontend
- [turboderp/exllamav2](https://github.com/turboderp/exllamav2) — tensor parallelism backend

---

## Context

This work originated from the need to run a self-hosted AI agent ([openclaw](https://github.com/openclaw)) without cloud API dependency. Starting from Claude Haiku (Anthropic API), then migrating to local Ollama on a single GPU, and progressively scaling to a 3-GPU setup — the missing piece was always multi-GPU collective communications for consumer AMD hardware.

Full story: [Medium article (EN)](https://medium.com/p/d14d3de1625a) | [Artículo en español](https://medium.com/@hernanabeldano)

---

## Author

**Hernan Sebastian Abeldaño**
Researcher in AI, Blockchain Technologies and Cybersecurity
- GitHub: [@Marissccal](https://github.com/Marissccal)
- LinkedIn: [hernan-abeldaño](https://www.linkedin.com/in/hernan-abelda%C3%B1o/)
- Email: explotacionesalfa@gmail.com
- Medium: [@hernanabeldano](https://medium.com/@hernanabeldano)

---

*If this helped you, a ⭐ on the repo goes a long way.*
