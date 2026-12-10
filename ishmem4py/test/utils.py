# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import struct


def optional_torch_xpu():
    """Return usable Torch/XPU support, or None when it is unavailable.

    A broken installation must still fail: only a missing top-level torch
    module is optional, not a missing dependency inside an installed torch.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return None
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return None
    return torch


def require_torch_xpu():
    """Skip a Torch test before native initialization if its dependency is absent."""
    torch = optional_torch_xpu()
    if torch is None:
        print("SKIP: this test requires PyTorch with an available XPU", flush=True)
        raise SystemExit(77)
    return torch


def expect_equal(label: str, actual, expected) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def expect_true(label: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(label)


def expect_raises(label: str, exc_type, call) -> None:
    try:
        call()
    except exc_type:
        return
    except Exception as exc:
        raise AssertionError(f"{label}: expected {exc_type.__name__}, got {exc!r}") from exc
    raise AssertionError(f"{label}: expected {exc_type.__name__}, nothing was raised")


def pack_int32(*values: int) -> bytes:
    return struct.pack(f"={len(values)}i", *values)


def pack_uint32(*values: int) -> bytes:
    return struct.pack(f"={len(values)}I", *values)


def unpack_int32(data: bytes) -> int:
    return struct.unpack("=i", data)[0]


def unpack_uint32(data: bytes) -> int:
    return struct.unpack("=I", data)[0]


def unpack_int32_list(data: bytes) -> list[int]:
    if len(data) % 4 != 0:
        raise ValueError("int32 payload size must be a multiple of 4 bytes")
    count = len(data) // 4
    return list(struct.unpack(f"={count}i", data))


def unpack_uint32_list(data: bytes) -> list[int]:
    if len(data) % 4 != 0:
        raise ValueError("uint32 payload size must be a multiple of 4 bytes")
    count = len(data) // 4
    return list(struct.unpack(f"={count}I", data))
