"""
AllReduce test for RCCL gfx1010 (AMD RDNA1)
Usage:
  LD_LIBRARY_PATH=~/torch-gfx1010/lib:/opt/rocm-6.3.0/lib \
    python3 test_allreduce.py

Expected output:
  [rank 0] PASS: [6.0, 6.0, 6.0, 6.0]
  [rank 1] PASS: [6.0, 6.0, 6.0, 6.0]
  [rank 2] PASS: [6.0, 6.0, 6.0, 6.0]
"""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import os
import sys


def run_allreduce(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["NCCL_DEBUG"] = "WARN"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    # Sanity check: matmul before allreduce
    a = torch.randn(64, 64, device=f"cuda:{rank}")
    b = (a @ a.T).sum().item()
    print(f"[rank {rank}] matmul OK ({b:.2f})")

    # Each rank contributes a tensor of value (rank+1)
    # After AllReduce sum: all ranks should see world_size*(world_size+1)/2
    # For 3 GPUs: 1+2+3 = 6
    tensor = torch.ones(4, device=f"cuda:{rank}") * (rank + 1)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    expected = sum(range(1, world_size + 1))
    result = tensor.tolist()
    status = "PASS" if all(abs(v - expected) < 1e-3 for v in result) else "FAIL"
    print(f"[rank {rank}] {status}: {result}")

    dist.destroy_process_group()


if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    print(f"Detected {world_size} GPU(s)")
    if world_size < 2:
        print("Need at least 2 GPUs. Exiting.")
        sys.exit(1)
    mp.spawn(run_allreduce, args=(world_size,), nprocs=world_size, join=True)
