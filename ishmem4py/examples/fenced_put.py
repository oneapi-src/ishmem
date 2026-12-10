# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause


import torch
import triton
import triton.language as tl

import ishmem4py as ishmem


@triton.jit
def init_kernel(local_data, count, offset, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < count
    tl.store(local_data + idx, offset + idx, mask=mask)


def main() -> None:
    ishmem.init()

    my_pe = ishmem.my_pe()
    npes = ishmem.n_pes()

    count = 1024

    signal_data = ishmem.tensor((1,), dtype=torch.uint64)
    signal_value = torch.ones_like(signal_data)

    local_data = ishmem.tensor((count,), dtype=torch.float32)
    remote_data = ishmem.tensor((count,), dtype=torch.float32)

    signal_data.zero_()
    remote_data.zero_()

    block_size = 1024
    grid = (triton.cdiv(count, block_size),)
    init_kernel[grid](local_data, count, my_pe, BLOCK_SIZE=block_size)
    torch.xpu.synchronize()

    ishmem.barrier_all()

    dest_rank = (my_pe + 1) % npes

    ishmem.put(remote_data, local_data, pe=dest_rank)

    ishmem.fence()

    ishmem.put(signal_data, signal_value, pe=dest_rank)

    while signal_data.item() != 1:
        pass

    source_rank = (my_pe - 1) % npes
    expected_data = torch.arange(count, dtype=torch.float32, device="xpu") + source_rank

    torch.testing.assert_close(remote_data, expected_data, rtol=0, atol=0)

    print("OK!")

    ishmem.barrier()

    ishmem.free(signal_data)
    ishmem.free(local_data)
    ishmem.free(remote_data)

    ishmem.finalize()


if __name__ == "__main__":
    main()
