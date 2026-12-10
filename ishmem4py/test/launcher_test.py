# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Run with torchrun or mpirun + ishmrun; verify ranks, XPU binding, and queue RMA."""

import os

from utils import require_torch_xpu

import ishmem4py as ishmem

torch = require_torch_xpu()


def main() -> None:
    torchrun = "TORCHELASTIC_RUN_ID" in os.environ
    expected_rank = int(os.environ["RANK" if torchrun else "PMI_RANK"])
    expected_size = int(os.environ["WORLD_SIZE" if torchrun else "PMI_SIZE"])
    expected_device = int(os.environ["LOCAL_RANK"]) if torchrun else 0
    assert expected_size >= 2, "launch at least two workers"

    ishmem.init()
    try:
        assert ishmem.my_pe() == expected_rank
        assert ishmem.n_pes() == expected_size
        assert torch.xpu.current_device() == expected_device
        src = ishmem.tensor((8,), dtype=torch.float32)
        dst = ishmem.tensor((8,), dtype=torch.float32)
        try:
            assert src.device.index == dst.device.index == expected_device
            src.fill_(expected_rank + 1)
            dst.zero_()
            torch.xpu.synchronize()
            ishmem.barrier_all()
            stream = torch.xpu.current_stream()
            ishmem.put(dst, src, pe=(expected_rank + 1) % expected_size, queue=stream)
            ishmem.quiet(queue=stream)
            stream.synchronize()
            ishmem.barrier_all()
            expected_value = (expected_rank - 1) % expected_size + 1
            assert dst.cpu().tolist() == [float(expected_value)] * 8
            print(
                f"PASS rank={expected_rank}/{expected_size} device=xpu:{expected_device}",
                flush=True,
            )
        finally:
            ishmem.free(dst)
            ishmem.free(src)
    finally:
        ishmem.finalize()


if __name__ == "__main__":
    main()
