# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Queue-based RMA driven by ishmem4py's own SYCL queue, without PyTorch."""

from __future__ import annotations

import sys

from utils import expect_equal, expect_raises, expect_true, pack_int32, unpack_int32

import ishmem4py as ishmem


def ring_through_queue(queue, label: str) -> None:
    """Send this PE's rank to its neighbour over ``queue`` and read it back."""
    my_pe = ishmem.my_pe()
    npes = ishmem.n_pes()
    next_pe = (my_pe + 1) % npes
    prev_pe = (my_pe + npes - 1) % npes

    src = ishmem.buffer(4)
    dst = ishmem.buffer(4, zero=True)
    try:
        src.write(pack_int32(my_pe))
        ishmem.barrier_all()

        ishmem.put(dst, src, pe=next_pe, queue=queue)
        ishmem.quiet(queue=queue)
        queue.wait()
        ishmem.barrier_all()

        expect_equal(f"{label} put ring result", unpack_int32(dst.read(4)), prev_pe)

        recv = ishmem.buffer(4, zero=True)
        try:
            ishmem.get(recv, src, pe=next_pe, queue=queue)
            ishmem.quiet(queue=queue)
            queue.wait()
            expect_equal(f"{label} get ring result", unpack_int32(recv.read(4)), next_pe)
        finally:
            ishmem.free(recv)

        ishmem.barrier_all()
    finally:
        ishmem.free(dst)
        ishmem.free(src)


def main() -> int:
    expect_raises("Queue before init", ishmem.IshmemStateError, ishmem.Queue)

    ishmem.init()
    try:
        if ishmem.n_pes() < 2:
            raise RuntimeError("queue_test.py requires at least 2 PEs")

        in_order = ishmem.Queue()
        expect_true("default queue is in-order", in_order.in_order)
        expect_true("queue handle is non-null", in_order.sycl_queue != 0)

        out_of_order = ishmem.Queue(in_order=False)
        expect_true("out-of-order queue reports so", not out_of_order.in_order)
        expect_true(
            "distinct queues have distinct handles",
            in_order.sycl_queue != out_of_order.sycl_queue,
        )

        # Assignment aliases the queue rather than copying it, so the handle is
        # shared and the queue outlives neither name individually.
        alias = in_order
        expect_equal("alias shares the handle", alias.sycl_queue, in_order.sycl_queue)
        del alias
        in_order.wait()

        ring_through_queue(in_order, "in-order")
        ring_through_queue(out_of_order, "out-of-order")

        # quiet_queue_test.cpp covers releasing a queue with pending work.
        # It retains a completion event, which the Python API does not expose;
        # no-argument quiet() cannot wait for unfinished queue submissions.

        expect_raises("non-queue rejected", TypeError, lambda: ishmem.quiet(queue=object()))
        expect_raises("integer handle rejected", TypeError, lambda: ishmem.quiet(queue=1))
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
