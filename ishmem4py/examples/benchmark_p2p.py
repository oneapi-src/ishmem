# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import time

import torch
import triton
import triton.language as tl

import ishmem4py as ishmem


@triton.jit
def init_kernel(data, count, offset, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < count
    tl.store(data + idx, offset + idx, mask=mask)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark and verify pairwise XPU puts")
    parser.add_argument("--nbytes", type=int, default=512 * 1024 * 1024)
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.nbytes <= 0 or args.nbytes % 4:
        parser.error("--nbytes must be a positive multiple of four")
    ishmem.init()

    my_pe = ishmem.my_pe()
    npes = ishmem.n_pes()

    nbytes = args.nbytes

    count = nbytes // torch.float32.itemsize

    src = ishmem.tensor((count,), dtype=torch.float32)
    dst = ishmem.tensor((count,), dtype=torch.float32)

    dst.zero_()

    block_size = 1024
    grid = (triton.cdiv(count, block_size),)
    init_kernel[grid](src, count, my_pe, BLOCK_SIZE=block_size)
    torch.xpu.synchronize()

    ishmem.barrier_all()

    for source_rank in range(npes):
        for dest_rank in range(npes):
            if my_pe == source_rank and source_rank != dest_rank:
                begin = time.time()
                ishmem.put(dst, src, pe=dest_rank)
                ishmem.quiet()
                end = time.time()
                duration = end - begin
                bytes_s = nbytes / duration
                gbytes_s = bytes_s * 1e-9
                print(f"{source_rank} -> {dest_rank} ({gbytes_s} GB/s)", flush=True)

            ishmem.barrier_all()
            # Validate outside the timed interval. A second barrier keeps the
            # next sender from overwriting dst while its contents are checked.
            if my_pe == dest_rank and source_rank != dest_rank:
                expected = (torch.arange(count, dtype=torch.int32, device="xpu") + source_rank).to(
                    torch.float32
                )
                torch.testing.assert_close(dst, expected, rtol=0, atol=0)
                del expected
            ishmem.barrier_all()

    ishmem.free(dst)
    ishmem.free(src)

    ishmem.finalize()


if __name__ == "__main__":
    main()
