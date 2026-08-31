#!/usr/bin/env bash
# Pin the ENTIRE ROCm/HIP toolchain at 6.3.0 for gfx1010 (RX 5700 / RX 5700 XT).
#
# Why: on ROCm 6.4 the gfx1010 kernels break. A runtime-only hold lets the ~35 dev packages
# (rocm-llvm, hipcc, rocblas, hipblaslt, miopen-hip, hipfft, rocsolver, hip-dev, ...) escape to
# 6.4.0 on the next `apt upgrade`. Already-compiled binaries keep working, so the drift stays
# invisible until you need to recompile — and the 6.3.0 clang is gone.
#
# This script (1) downgrades any ROCm package sitting at 6.4.x back to 6.3.0, then (2) holds the
# whole ROCm/HIP surface, compilers included.
#
# Prereqs: a ROCm 6.3 apt repo configured (e.g. repo.radeon.com/rocm/apt/6.3). Needs sudo.
# Recommended: run once in simulate mode to review, then for real.
set -euo pipefail

SIMULATE="${1:-}"   # pass --dry to simulate the downgrade

echo "== ROCm packages currently at 6.4.x (would be downgraded to 6.3.0) =="
LIST=""
for p in $(dpkg -l | awk '/^ii/ && $3 ~ /60400/ {print $2}'); do
  v="$(apt-cache madison "$p" 2>/dev/null | grep 60300 | head -1 | awk '{print $3}')"
  if [ -n "$v" ]; then
    echo "  $p  ->  $v"
    LIST="$LIST $p=$v"
  else
    echo "  $p  ->  (no 6.3.0 candidate found in configured repos!)"
  fi
done

if [ -z "$LIST" ]; then
  echo "  (none — nothing at 6.4.x)"
else
  if [ "$SIMULATE" = "--dry" ]; then
    echo "== DRY RUN: simulating downgrade =="
    sudo apt-get install -s -y --allow-downgrades $LIST
  else
    echo "== Downgrading escaped packages to 6.3.0 =="
    sudo apt-get install -y --allow-downgrades $LIST
  fi
fi

echo "== Holding the ENTIRE ROCm/HIP/MIOpen stack (toolchain included) =="
HOLD="$(dpkg -l | awk '/^ii/ && ($2 ~ /rocm|hip|miopen|roc/) {print $2}')"
if [ "$SIMULATE" = "--dry" ]; then
  echo "$HOLD" | tr ' ' '\n' | sed 's/^/  would hold: /'
else
  sudo apt-mark hold $HOLD
fi

echo "== Verify =="
clang++ --version 2>/dev/null | grep -q roc-6.3 && echo "  clang++ roc-6.3.0: OK" || echo "  clang++ roc-6.3.0: MISSING"
echo "  held ROCm packages: $(apt-mark showhold | grep -c -E 'rocm|hip|miopen|roc' || true)"
ls -d /opt/rocm-6.4* >/dev/null 2>&1 && echo "  WARNING: a /opt/rocm-6.4* tree exists" || echo "  no /opt/rocm-6.4* tree: OK"
