#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Check that symmetric tensors and symmetric buffers name one allocation.

Runs on a single PE. The ring and queue tests cover RMA on symmetric tensors;
this one covers the tensor/Buffer bridging that sits underneath them.
"""

from __future__ import annotations

import gc
import struct
import sys
from unittest.mock import patch

from utils import expect_equal, expect_raises, expect_true, require_torch_xpu

import ishmem4py as ishmem
from ishmem4py import BufferKind

torch = require_torch_xpu()


def check_tensor_to_buffer() -> None:
    tensor = ishmem.tensor((8,), dtype=torch.float32)
    try:
        tensor.copy_(torch.arange(8, dtype=torch.float32))
        torch.xpu.synchronize()

        buf = ishmem.buffer_of(tensor)
        expect_equal("a tensor's buffer is a symmetric allocation", buf.kind, BufferKind.SYMMETRIC)
        expect_equal("the buffer covers the tensor", buf.size, 8 * 4)
        expect_equal("the buffer starts at the tensor", buf.ptr, tensor.data_ptr())
        expect_true("buffer_of is stable", ishmem.buffer_of(tensor) is buf)
        expect_equal(
            "the buffer sees the tensor's data",
            struct.unpack("=8f", buf.read()),
            tuple(float(i) for i in range(8)),
        )

        # Writing through the buffer is visible to the tensor: one allocation.
        buf.write(struct.pack("=8f", *[9.0] * 8))
        torch.xpu.synchronize()
        expect_equal("a buffer write reaches the tensor", tensor.cpu().tolist(), [9.0] * 8)
    finally:
        ishmem.free(tensor)


def check_tensor_view_to_buffer() -> None:
    tensor = ishmem.tensor((8,), dtype=torch.float32)
    try:
        tensor.copy_(torch.arange(8, dtype=torch.float32))
        torch.xpu.synchronize()

        base = ishmem.buffer_of(tensor)
        sliced = ishmem.buffer_of(tensor[2:6])
        expect_equal("a tensor slice resolves to a view", sliced.kind, BufferKind.LOCAL)
        expect_equal("the view starts at the slice", sliced.handle, base.handle + 2 * 4)
        expect_equal("the view covers the slice", sliced.size, 4 * 4)
        expect_true("the view keeps the allocation as its base", sliced.base is base)
        expect_equal(
            "the view sees the slice's data",
            struct.unpack("=4f", sliced.read()),
            (2.0, 3.0, 4.0, 5.0),
        )
    finally:
        ishmem.free(tensor)


def check_tensor_metadata_changes() -> None:
    """In-place metadata changes must not leave RMA using the original span."""
    tensor = ishmem.tensor((8,), dtype=torch.float32)
    base = ishmem.buffer_of(tensor)
    try:
        tensor.copy_(torch.arange(8, dtype=torch.float32))
        torch.xpu.synchronize()
        tensor.as_strided_((2,), (1,), storage_offset=2)
        span = ishmem.buffer_of(tensor)
        expect_equal("updated tensor pointer", span.ptr, tensor.data_ptr())
        expect_equal("updated tensor extent", span.size, 2 * 4)
        expect_true("updated span retains the original allocation", span.base is base)

        host = bytearray(2 * 4)
        ishmem.get(host, tensor, pe=ishmem.my_pe())
        ishmem.quiet()
        expect_equal("get uses the updated span", struct.unpack("=2f", host), (2.0, 3.0))
        ishmem.put(tensor, struct.pack("=2f", 9.0, 10.0), pe=ishmem.my_pe())
        ishmem.quiet()
        expect_equal(
            "put preserves bytes outside the updated span",
            struct.unpack("=8f", base.read()),
            (0.0, 1.0, 9.0, 10.0, 4.0, 5.0, 6.0, 7.0),
        )

        tensor.as_strided_((2, 2), (1, 2), storage_offset=0)
        expect_raises(
            "in-place noncontiguous buffer lookup", ValueError, lambda: ishmem.buffer_of(tensor)
        )
        expect_raises(
            "in-place noncontiguous RMA operand",
            ValueError,
            lambda: ishmem.get(bytearray(16), tensor, pe=ishmem.my_pe()),
        )

        replacement = torch.zeros(8, dtype=torch.float32, device=tensor.device)
        tensor.set_(replacement)
        expect_true("replaced storage is not symmetric", not ishmem.is_symmetric_tensor(tensor))
        expect_raises(
            "replaced storage cannot resolve to the old allocation",
            ishmem.IshmemStateError,
            lambda: ishmem.buffer_of(tensor),
        )
    finally:
        ishmem.free(base)


def check_buffer_to_tensor() -> None:
    buf = ishmem.buffer(4 * 4, zero=True)
    try:
        tensor = buf.as_tensor((2, 2), dtype=torch.float32)
        expect_equal("as_tensor shape", tuple(tensor.shape), (2, 2))
        expect_equal("as_tensor dtype", tensor.dtype, torch.float32)
        expect_equal("as_tensor device", tensor.device.type, "xpu")
        expect_equal("as_tensor aliases the buffer", tensor.data_ptr(), buf.ptr)
        expect_true("as_tensor round trips", ishmem.buffer_of(tensor) is buf)

        tensor.fill_(2.5)
        torch.xpu.synchronize()
        expect_equal(
            "a tensor write reaches the buffer",
            struct.unpack("=4f", buf.read()),
            (2.5, 2.5, 2.5, 2.5),
        )

        flat = buf.as_tensor(dtype=torch.float32)
        expect_equal("as_tensor without a shape spans the buffer", tuple(flat.shape), (4,))
    finally:
        ishmem.free(buf)


def check_dtypes() -> None:
    dtypes = [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bool,
        torch.bfloat16,
    ]
    buf = ishmem.buffer(64, zero=True)
    try:
        for dtype in dtypes:
            itemsize = torch.empty((), dtype=dtype).element_size()
            tensor = buf.as_tensor(dtype=dtype)
            expect_equal(f"as_tensor spans the buffer for {dtype}", tensor.numel(), 64 // itemsize)
            expect_equal(f"as_tensor aliases the buffer for {dtype}", tensor.data_ptr(), buf.ptr)
    finally:
        ishmem.free(buf)


def check_symmetry_queries() -> None:
    tensor = ishmem.tensor((8,), dtype=torch.float32)
    try:
        expect_true("a symmetric tensor is symmetric", ishmem.is_symmetric_tensor(tensor))
        expect_true("a slice of one is symmetric", ishmem.is_symmetric_tensor(tensor[2:6]))
        expect_true(
            "an ordinary tensor is not",
            not ishmem.is_symmetric_tensor(torch.zeros(8, device="xpu")),
        )
        expect_true("a non-tensor is not", not ishmem.is_symmetric_tensor(object()))
        expect_true("tensor_base of the allocation is itself", ishmem.tensor_base(tensor) is tensor)
        expect_true(
            "tensor_base of a slice is the allocation", ishmem.tensor_base(tensor[2:6]) is tensor
        )
    finally:
        ishmem.free(tensor)
    expect_true("a freed tensor is no longer symmetric", not ishmem.is_symmetric_tensor(tensor))


def check_collective_operands() -> None:
    """Symmetric tensors are accepted anywhere a symmetric Buffer is."""
    n_pes = ishmem.n_pes()
    src = ishmem.tensor((4,), dtype=torch.float32)
    dest = ishmem.tensor((4 * n_pes,), dtype=torch.float32)
    try:
        src.fill_(float(ishmem.my_pe() + 1))
        dest.zero_()
        torch.xpu.synchronize()
        ishmem.barrier_all()

        ishmem.fcollect(dest, src)
        ishmem.barrier_all()
        torch.xpu.synchronize()
        expected = [float(pe + 1) for pe in range(n_pes) for _ in range(4)]
        expect_equal("fcollect over symmetric tensors", dest.cpu().tolist(), expected)

        # And a slice of one, which resolves to a view of the allocation.
        dest.zero_()
        torch.xpu.synchronize()
        ishmem.barrier_all()
        ishmem.broadcast(dest[:2], src[:2], root=0)
        ishmem.barrier_all()
        torch.xpu.synchronize()
        expect_equal("broadcast over symmetric tensor slices", dest[:2].cpu().tolist(), [1.0, 1.0])

        ishmem.barrier_all()
        expect_raises(
            "a non-symmetric operand",
            TypeError,
            lambda: ishmem.fcollect(dest, torch.zeros(4, device="xpu")),
        )
    finally:
        ishmem.free(dest)
        ishmem.free(src)


def check_as_tensor_errors() -> None:
    buf = ishmem.buffer(6)
    try:
        # 6 bytes is not a whole number of float32s, with or without a shape.
        expect_raises(
            "as_tensor over a ragged buffer", ValueError, lambda: buf.as_tensor(dtype=torch.float32)
        )
        expect_raises(
            "as_tensor over a ragged buffer with a shape",
            ValueError,
            lambda: buf.as_tensor((1,), dtype=torch.float32),
        )
    finally:
        ishmem.free(buf)

    tensor = ishmem.tensor((8,), dtype=torch.float32)
    try:
        expect_raises(
            "buffer_of a strided tensor", ValueError, lambda: ishmem.buffer_of(tensor[::2])
        )
        expect_raises("buffer_of a non-tensor", TypeError, lambda: ishmem.buffer_of(object()))
    finally:
        ishmem.free(tensor)


def check_tensor_closed_by_free() -> None:
    """free() must leave nothing usable pointing at the released storage."""
    tensor = ishmem.tensor((8,), dtype=torch.float32)
    tensor.fill_(1.0)
    torch.xpu.synchronize()
    ishmem.free(tensor)

    expect_equal("free() empties the tensor", tensor.numel(), 0)
    expect_equal("free() nulls the tensor's address", tensor.data_ptr(), 0)
    # Which is what makes this harmless rather than a write into freed memory.
    tensor.fill_(2.0)
    torch.xpu.synchronize()
    expect_equal("writing an emptied tensor touches nothing", tensor.numel(), 0)

    # A tensor autograd is tracking has to be emptied too, though it takes more
    # than a bare set_() to repoint it.
    grad_tensor = ishmem.tensor((4,), dtype=torch.float32, requires_grad=True)
    ishmem.free(grad_tensor)
    expect_equal("free() empties a requires_grad tensor", grad_tensor.numel(), 0)
    expect_equal("free() nulls a requires_grad tensor's address", grad_tensor.data_ptr(), 0)


def check_tensor_construction_errors() -> None:
    """Invalid arguments and construction failures must not strand allocations."""
    from ishmem4py._common import _live_allocations
    from ishmem4py._dlpack import _live_exports

    gc.collect()
    before = dict(_live_allocations)
    exports_before = len(_live_exports)
    for dtype in (torch.int32, torch.bool):
        with patch("ishmem4py.memory.buffer", wraps=ishmem.buffer) as allocate:
            expect_raises(
                f"{dtype} cannot require gradients",
                ValueError,
                lambda dtype=dtype: ishmem.tensor((4,), dtype=dtype, requires_grad=True),
            )
            allocate.assert_not_called()

    # Exercise failures both before and after the DLPack storage is adopted.
    for target in ("torch.utils.dlpack.from_dlpack", "torch.Tensor.requires_grad_"):
        with patch(target, side_effect=RuntimeError("injected tensor construction failure")):
            expect_raises(
                f"construction failure in {target}",
                RuntimeError,
                lambda: ishmem.tensor((4,), dtype=torch.float32, requires_grad=True),
            )
        expect_equal("failed construction releases its allocation", _live_allocations, before)
        # The injected exception's traceback retains the partially built tensor.
        gc.collect()
        expect_equal(
            "failed construction releases its DLPack export", len(_live_exports), exports_before
        )


def check_no_export_leak() -> None:
    """Symmetric tensors must not accumulate DLPack exports across a run.

    Every symmetric tensor is adopted through DLPack, and an export that nothing
    releases pins its descriptor -- and, if it retained the exporting buffer, a
    tensor over memory that has already been freed -- for the life of the
    process.
    """
    from ishmem4py._dlpack import _live_exports

    before = len(_live_exports)
    for _ in range(32):
        tensor = ishmem.tensor((256,), dtype=torch.float32)
        ishmem.free(tensor)
        del tensor
    gc.collect()
    expect_equal("alloc/free cycles leave no live exports", len(_live_exports), before)

    # The same for a buffer adopted as a tensor and then dropped.
    buf = ishmem.buffer(256)
    tensor = buf.as_tensor(dtype=torch.float32)
    del tensor
    gc.collect()
    expect_equal("a dropped as_tensor releases its export", len(_live_exports), before)
    ishmem.free(buf)


def check_free_paths() -> None:
    # free() and free_tensor() are the same call, and both take either form.
    tensor = ishmem.tensor((4,), dtype=torch.float32)
    ishmem.free_tensor(tensor)
    expect_true("free_tensor releases the allocation", not ishmem.is_symmetric_tensor(tensor))

    tensor = ishmem.tensor((4,), dtype=torch.float32)
    ishmem.free(ishmem.buffer_of(tensor))
    expect_true("freeing the buffer releases the tensor", not ishmem.is_symmetric_tensor(tensor))

    # A live symmetric tensor must block finalize, now that one registry sees
    # buffers and tensors alike.
    tensor = ishmem.tensor((4,), dtype=torch.float32)
    try:
        ishmem.finalize()
    except ishmem.IshmemStateError:
        pass
    else:
        raise AssertionError("finalize() should refuse to run with a symmetric tensor still live")
    ishmem.free(tensor)


def check_freed_tensor_lookup() -> None:
    for size in (0, 4):
        tensor = ishmem.tensor((size,), dtype=torch.float32)
        buf = ishmem.buffer_of(tensor)
        expect_true("a live tensor resolves to a live buffer", not buf.freed)
        ishmem.free(tensor)
        expect_true("free closes the tensor's buffer", buf.freed)
        expect_raises(
            "buffer_of rejects a freed tensor",
            ishmem.IshmemStateError,
            lambda tensor=tensor: ishmem.buffer_of(tensor),
        )
        expect_raises(
            "free rejects an already freed tensor",
            ishmem.IshmemStateError,
            lambda tensor=tensor: ishmem.free(tensor),
        )


def check_peer_through_tensor() -> None:
    tensor = ishmem.tensor((4,), dtype=torch.float32)
    try:
        window = ishmem.buffer_of(tensor).peer(ishmem.my_pe())
        if window is None:
            print("Note: this PE is not directly addressable from itself; skipping peer check")
            return
        expect_equal("a peer window reached through a tensor", window.kind, BufferKind.PEER)
        expect_equal("the peer window covers the tensor", window.size, 4 * 4)
    finally:
        ishmem.free(tensor)


def main() -> int:
    ishmem.init()
    try:
        check_tensor_to_buffer()
        check_tensor_view_to_buffer()
        check_tensor_metadata_changes()
        check_buffer_to_tensor()
        check_dtypes()
        check_symmetry_queries()
        check_peer_through_tensor()
        check_as_tensor_errors()
        check_collective_operands()
        check_tensor_closed_by_free()
        check_tensor_construction_errors()
        check_no_export_leak()
        check_free_paths()
        check_freed_tensor_lookup()
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
