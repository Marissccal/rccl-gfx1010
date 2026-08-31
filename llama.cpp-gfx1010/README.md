# llama.cpp on gfx1010 (RX 5700 / RX 5700 XT) — multi-GPU LLM inference via layer-split

This directory covers the path that actually runs large language models on consumer RDNA1
day to day: **`llama.cpp` with GGUF and layer-split across the GPUs**, patched for `gfx1010`.

> **How this relates to the RCCL patch in the repo root.**
> The RCCL build in the repo root enables true **tensor parallelism** (`--split-mode row`,
> RCCL AllReduce every token). It works, but on this hardware it is a research-grade path:
> slow, and dependent on CPU-direct PCIe topology (see the root README).
> For real work the reliable engine is **layer-split** (`--split-mode layer`, the default),
> where each GPU holds a slice of the layers and tensors are copied GPU→GPU at the layer
> boundary. Layer-split does **not** use RCCL — but on consumer RDNA1 it hits a *different*
> wall: no peer-to-peer copy. That is what the patch here fixes.

Tested on 4× RX 5700 XT (gfx1010, 8 GB each = 32 GB), Ryzen 7 5700G, ROCm 6.3.0, Ubuntu 22.04.
Runs dense 27B (Qwen3.8-27B, Q4_K_M) and 30B-MoE (Qwen3-Coder) at ~10–32 tok/s.

---

## The wall: consumer RDNA1 has no P2P

RDNA1 consumer cards cannot DMA directly into each other's VRAM (no peer access). llama.cpp's
multi-GPU layer-split path copies tensors across GPUs with `cudaMemcpyPeerAsync` (HIP-mapped),
which **fails** between these cards. The result is either an error or silently wrong output.

The official escape hatch, `GGML_CUDA_NO_PEER_COPY`, is **not** a fix: it makes the copy a
no-op (`return false`), so multi-GPU inference produces garbage / dies. You need the copy to
actually happen — just staged through host memory instead of peer DMA.

## The fix (two lines)

In `ggml/src/ggml-cuda/ggml-cuda.cu`, replace each peer copy

```c
cudaMemcpyPeerAsync(dst->data, dst_dev, src->data, src_dev, ggml_nbytes(src), stream);
```

with a default-kind async copy that HIP routes through the host:

```c
hipMemcpyAsync(dst->data, src->data, ggml_nbytes(src), hipMemcpyDefault, stream);
```

Notes:
- It is **`hipMemcpyDefault`**, not `cudaMemcpyDefault` (that macro does not exist here).
- On a current `master` there are **two** such call sites in the layer-split path. Older
  trees (early 2025) had ~5, but the extras — the `op_mul_mat` `src1` copies — no longer
  exist; the tip uses a different mechanism there.
- See [`peer-copy-fix.md`](./peer-copy-fix.md) for the exact locate-and-apply procedure that
  survives `master` drift (line numbers move; the call shape does not).

## Build

Use the pinned ROCm 6.3.0 toolchain (see [`../rocm-6.3.0-pin/`](../rocm-6.3.0-pin/) — on 6.4
the gfx1010 kernels break). Reproducible recipe: [`build-llama-gfx1010.sh`](./build-llama-gfx1010.sh).

```bash
# in a fresh worktree off upstream master (needed for new archs like qwen35 + MTP):
git worktree add -b gfx1010-tip ../llama.cpp-gfx1010-build origin/master
# apply the two-line peer-copy fix (see peer-copy-fix.md), then run build-llama-gfx1010.sh
```

Always run the resulting binary with `LD_LIBRARY_PATH=/opt/rocm-6.3.0/lib` so it loads the
held 6.3.0 runtime.

## Running a new architecture (qwen35 / Qwen3.8, MTP)

Newer model families ship layers an older `llama.cpp` build doesn't know. Qwen3.8-27B is the
`qwen35` hybrid (SSM/delta-net attention + **multi-token-prediction**); a build from mid-2025
fails to load it with `missing tensor blk.NN.ssm_conv1d` (the MTP / `nextn` block). Do **not**
hand-patch the old tree — each fix uncovers another. Build from current `master`, which has
`qwen35` + MTP support, and apply the two-line peer-copy fix on top.

---

*Part of [rccl-gfx1010](../README.md) by Hernán Abeldaño. RDNA1 is unsupported by AMD ROCm;
everything here is compiled from source and measured on the hardware above.*
