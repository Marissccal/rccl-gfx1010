# The gfx1010 peer-copy fix — locate and apply

`llama.cpp`'s layer-split multi-GPU path copies tensors GPU→GPU with `cudaMemcpyPeerAsync`
(HIP-mapped). Consumer RDNA1 (`gfx1010`) has **no peer access**, so those copies fail. The fix
is to route the copy through host memory with `hipMemcpyAsync(..., hipMemcpyDefault, ...)`.

Because upstream `master` moves constantly, a hard `.patch` with fixed line numbers rots fast.
This is the durable procedure: find the calls by shape, replace them, rebuild.

## 1. Locate the peer copies

```bash
cd <llama.cpp worktree>
grep -n "cudaMemcpyPeerAsync\|hipMemcpyPeerAsync" ggml/src/ggml-cuda/ggml-cuda.cu
```

On a current tree this returns **two** call sites, both in the layer-split copy path. Each looks
like (arguments wrapped for readability):

```c
cudaMemcpyPeerAsync(dst->data, id_dst,
                    src->data, id_src,
                    ggml_nbytes(src), stream);
```

## 2. Replace each with a default-kind async copy

```c
hipMemcpyAsync(dst->data, src->data, ggml_nbytes(src), hipMemcpyDefault, stream);
```

`hipMemcpyDefault` lets the HIP runtime pick the direction and stage through the host when peer
DMA is unavailable — which is exactly the RDNA1-consumer case. It always completes; it is just
slower than a true peer DMA (irrelevant here, since peer DMA does not exist on this card).

**Do not** use `cudaMemcpyDefault` — that macro is not defined in this build and will not
compile. It must be the `hip*` spelling.

## 3. Why not `GGML_CUDA_NO_PEER_COPY`

That upstream option is meant for "no peer" hardware, but its implementation makes the copy a
**no-op** (`return false` without copying). Tensors then never cross GPUs and multi-GPU output
is garbage. It disables the copy; we need the copy to *happen*, via host staging. Hence the
source edit above rather than the flag.

## 4. Rebuild

Rebuild with the pinned 6.3.0 toolchain — see [`build-llama-gfx1010.sh`](./build-llama-gfx1010.sh).
Verify multi-GPU coherence with a short generation across ≥2 GPUs; incoherent tokens
(`"STprooundownethegound…"`-style) mean a copy is still not landing.

---

## Historical note

An early-2025 tree had ~5 peer-copy sites; the extra ones were the `op_mul_mat` `src1`
staging copies, which the current tip has replaced with a different mechanism. If your `grep`
returns more than two, you are on an older base — the same replacement applies to each site
that carries the `(dst, id_dst, src, id_src, nbytes, stream)` signature.
