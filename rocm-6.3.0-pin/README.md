# Pinning the ROCm toolchain at 6.3.0 for gfx1010

**On ROCm 6.4 the `gfx1010` kernels break.** RDNA1 must stay on ROCm **6.3.0** — and not just
the runtime: the **compilers** too. This directory documents the trap and the fix.

## The trap: a runtime pin is not a toolchain pin

A common setup holds only the runtime core (`hip-runtime-amd`, `rocm-core`,
`rocm-hip-runtime`, `rocminfo`) at 6.3.0. That is **not enough**. A routine `apt upgrade` then
bumps the ~35 ROCm *development* packages — `rocm-llvm`, `hipcc`, `rocblas`, `hipblaslt`,
`miopen-hip`, `hipfft`, `rocsolver`, `hip-dev`, … — to **6.4.0**, because they were never held.

The symptom is delayed and confusing:

- Already-**compiled** binaries keep running. An executable does not use the compiler, so a
  frozen llama.cpp / ollama build works fine on the drifted stack for months.
- The day you need to **recompile** (new model architecture, a patch), the 6.3.0 clang at
  `/opt/rocm-6.3.0/lib/llvm/bin/clang++` is **gone**, and building for `gfx1010` on the 6.4
  toolchain produces broken kernels.

So the drift is invisible until it costs you a full rebuild — of everything.

## The fix: downgrade the escapees + hold the *entire* stack

[`hold-rocm-toolchain.sh`](./hold-rocm-toolchain.sh) does both:

1. Finds every installed ROCm/HIP package sitting at a 6.4.x version and downgrades it to the
   matching 6.3.0 version (`--allow-downgrades`).
2. Puts an `apt-mark hold` on the **whole** ROCm/HIP/MIOpen/rocm-llvm surface — compilers
   included — so the next `apt upgrade` cannot move any of it.

On the reference box this ends at **~58 held packages** (the runtime-only hold was ~4). After
running it:

```bash
clang++ --version | grep roc-6.3          # -> roc-6.3.0 present
apt-mark showhold | grep -c -E 'rocm|hip|miopen|roc'   # -> ~58
ls -d /opt/rocm-6.4* 2>/dev/null || echo "no 6.4 tree (good)"
apt-get -s upgrade | grep -i rocm         # -> ROCm shown as "kept back"
```

Requires a ROCm 6.3 apt repo configured (e.g. `repo.radeon.com/rocm/apt/6.3`). Run the
downgrade with `-s` (simulate) first; on the reference box it was clean (35 to downgrade,
0 to remove).

> Lesson, in one line: **pin the whole toolchain, not just the runtime.** A held runtime under
> an unheld compiler is a trap that springs the day you rebuild.
