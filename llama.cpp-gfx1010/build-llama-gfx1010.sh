#!/usr/bin/env bash
# Build llama.cpp for gfx1010 (RX 5700 / RX 5700 XT) with the pinned ROCm 6.3.0 toolchain.
#
# Prereqs:
#   - ROCm 6.3.0 installed and HELD at /opt/rocm-6.3.0 (see ../rocm-6.3.0-pin/). On 6.4 the
#     gfx1010 kernels break, so the whole toolchain (compilers included) must be pinned.
#   - A llama.cpp worktree off current `master` (new archs like qwen35+MTP need the tip).
#   - The two-line peer-copy fix applied first (see peer-copy-fix.md) — consumer RDNA1 has no
#     P2P, so the multi-GPU copies must be routed through the host.
#
# Usage:
#   git worktree add -b gfx1010-tip ../llama.cpp-gfx1010-build origin/master
#   # ... apply peer-copy-fix.md to ggml/src/ggml-cuda/ggml-cuda.cu ...
#   cd ../llama.cpp-gfx1010-build && bash /path/to/build-llama-gfx1010.sh
set -euo pipefail

ROCM=/opt/rocm-6.3.0
export ROCM_PATH="$ROCM" HIP_PATH="$ROCM" HIP_PLATFORM=amd
export PATH="$ROCM/bin:$ROCM/lib/llvm/bin:$PATH"

# Sanity: the compiler must be the pinned 6.3.0 clang (on 6.4 gfx1010 explodes).
"$ROCM/lib/llvm/bin/clang++" --version | grep -q "roc-6.3" \
  || { echo "ERROR: clang++ is not roc-6.3.0 — check the ROCm pin (../rocm-6.3.0-pin/)"; exit 1; }

cmake -S . -B build \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1010 -DGPU_TARGETS=gfx1010 \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
  -DCMAKE_PREFIX_PATH="$ROCM" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA_FA=ON \
  -DGGML_HIP_MMQ_MFMA=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_NATIVE=ON \
  -DGGML_HIP_ROCWMMA_FATTN=OFF \
  -DGGML_HIP_GRAPHS=OFF \
  -DGGML_RPC=OFF \
  -DLLAMA_CURL=OFF

make -C build -j"$(nproc)" llama-server   # ~15-20 min (HIP kernels)

cat <<EOF

Build done: build/bin/llama-server

Run it with the held 6.3.0 runtime, e.g. a dense 27B split across 4 GPUs:

  LD_LIBRARY_PATH=$ROCM/lib build/bin/llama-server \\
    -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \\
    --host 0.0.0.0 --port 8081 \\
    -ngl 99 --split-mode layer --tensor-split 8,8,8,3 \\
    -c 8192 -fa

Notes:
  - --split-mode layer is the reliable multi-GPU path here (row/tensor-parallel needs RCCL;
    see the repo root).
  - Cap single generations at <= ~1024-2048 tokens on RDNA1 to avoid the thermal/compute hang.
  - A thinking model (qwen35) separates reasoning_content from content — give it a generous
    max_tokens or trivial answers come back with an empty content field.
EOF
