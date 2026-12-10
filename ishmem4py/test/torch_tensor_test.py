# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import sys

from utils import expect_equal, expect_true, require_torch_xpu

import ishmem4py as ishmem

torch = require_torch_xpu()


def main() -> int:
    ishmem.init()
    try:
        tensor = ishmem.tensor((4,), dtype=torch.float32)
        mirror = ishmem.tensor((4,), dtype=torch.float32)
        try:
            tensor.fill_(3.0)
            torch.xpu.synchronize()

            expect_true("tensor allocation is symmetric", ishmem.is_symmetric_tensor(tensor))
            expect_true(
                "tensor base returns self for base allocation", ishmem.tensor_base(tensor) is tensor
            )
            expect_equal("tensor contents", tensor.cpu().tolist(), [3.0, 3.0, 3.0, 3.0])

            stream = torch.xpu.Stream()
            ishmem.put(mirror, tensor, pe=ishmem.my_pe(), queue=stream)
            ishmem.quiet(queue=stream)
            stream.synchronize()
            expect_equal("queued self put", mirror.cpu().tolist(), [3.0, 3.0, 3.0, 3.0])

            recv = ishmem.tensor((4,), dtype=torch.float32)
            try:
                stream = torch.xpu.Stream()
                with torch.xpu.stream(stream):
                    recv.zero_()
                ishmem.get(recv, tensor, pe=ishmem.my_pe(), queue=stream)
                ishmem.quiet(queue=stream)
                stream.synchronize()
                expect_equal("queued self get", recv.cpu().tolist(), [3.0, 3.0, 3.0, 3.0])
            finally:
                ishmem.free(recv)
        finally:
            ishmem.free(mirror)
            ishmem.free(tensor)
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
