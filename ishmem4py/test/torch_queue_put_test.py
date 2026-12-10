# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import sys

from utils import expect_equal, require_torch_xpu

import ishmem4py as ishmem

torch = require_torch_xpu()


def main() -> int:
    ishmem.init()
    try:
        my_pe = ishmem.my_pe()
        npes = ishmem.n_pes()
        if npes < 2:
            raise RuntimeError("torch_queue_put_test.py requires at least 2 PEs")

        next_pe = (my_pe + 1) % npes
        prev_pe = (my_pe + npes - 1) % npes

        src = ishmem.tensor((4,), dtype=torch.float32)
        dst = ishmem.tensor((4,), dtype=torch.float32)
        try:
            src.fill_(float(my_pe + 10))
            dst.zero_()
            torch.xpu.synchronize()

            ishmem.barrier_all()

            stream = torch.xpu.Stream()
            ishmem.put(dst, src, pe=next_pe, queue=stream)
            ishmem.quiet(queue=stream)
            stream.synchronize()

            ishmem.barrier_all()
            torch.xpu.synchronize()
            expect_equal(
                "queued symmetric tensor put ring", dst.cpu().tolist(), [float(prev_pe + 10)] * 4
            )
        finally:
            ishmem.free(dst)
            ishmem.free(src)
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
