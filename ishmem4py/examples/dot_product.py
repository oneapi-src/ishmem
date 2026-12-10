# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

import torch
import triton
import triton.language as tl

import ishmem4py as ishmem


@triton.jit
def add_kernel(a_vector, b_vector, count, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < count
    a = tl.load(a_vector + idx, mask=mask, other=0.0)
    b = tl.load(b_vector + idx, mask=mask, other=0.0)
    tl.store(a_vector + idx, a * b, mask=mask)


@triton.jit
def reduce_kernel(vector, result, count, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < count

    x = tl.load(vector + offsets, mask=mask, other=0.0)
    res = tl.sum(x, axis=0)
    tl.store(result, res)


def main() -> None:
    ishmem.init()

    my_pe = ishmem.my_pe()
    npes = ishmem.n_pes()

    count_per_pe = 1024
    global_count = count_per_pe * npes

    a_vector_data = ishmem.tensor((count_per_pe,), dtype=torch.float32)
    b_vector_data = ishmem.tensor((count_per_pe,), dtype=torch.float32)

    # This PE's partial sum, and the global sum reduced across every PE.
    partial = ishmem.tensor((1,), dtype=torch.float32)
    total = ishmem.tensor((1,), dtype=torch.float32)

    if my_pe == 0:
        generator = torch.Generator(device="xpu").manual_seed(1234)
        global_vector_a = torch.rand(
            (global_count,),
            dtype=torch.float32,
            device="xpu",
            generator=generator,
        )

        global_vector_b = torch.rand(
            (global_count,),
            dtype=torch.float32,
            device="xpu",
            generator=generator,
        )

        torch.xpu.synchronize()

        for remote_pe in range(npes):
            ishmem.put(
                a_vector_data,
                global_vector_a[remote_pe * count_per_pe : remote_pe * count_per_pe + count_per_pe],
                pe=remote_pe,
            )
            ishmem.put(
                b_vector_data,
                global_vector_b[remote_pe * count_per_pe : remote_pe * count_per_pe + count_per_pe],
                pe=remote_pe,
            )

    # The puts above are one-sided, so every PE has to wait for its slice to
    # land before touching it. barrier_all also completes outstanding RMA.
    ishmem.barrier_all()

    block_size = 1024
    grid = (triton.cdiv(count_per_pe, block_size),)
    add_kernel[grid](a_vector_data, b_vector_data, count_per_pe, BLOCK_SIZE=block_size)

    # reduce_kernel is single-block, so its BLOCK_SIZE has to cover the whole
    # slice and be a power of two.
    reduce_kernel[(1,)](
        a_vector_data,
        partial,
        count_per_pe,
        BLOCK_SIZE=triton.next_power_of_2(count_per_pe),
    )

    torch.xpu.synchronize()

    ishmem.reduce("sum", total, partial, dtype="float32")

    if my_pe == 0:
        # add_kernel overwrote a_vector_data, so check against the originals.
        expected = torch.dot(global_vector_a, global_vector_b).reshape(1)
        torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-4)

        print(f"OK! dot product = {total.item()}")

    ishmem.barrier()

    ishmem.free(a_vector_data)
    ishmem.free(b_vector_data)
    ishmem.free(partial)
    ishmem.free(total)

    ishmem.finalize()


if __name__ == "__main__":
    main()
