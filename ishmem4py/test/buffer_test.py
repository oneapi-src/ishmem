#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the Buffer object: views, peer windows, lifetime, and DLPack.

Runs on a single PE and needs no PyTorch, so it covers everything about Buffer
that is not Torch interop. See torch_buffer_test.py for the tensor bridging.
"""

from __future__ import annotations

import sys

from ishmem4py._common import _check_can_finalize, _find_allocation
from utils import expect_equal, expect_raises, expect_true

import ishmem4py as ishmem
from ishmem4py import BufferKind


def check_allocation() -> None:
    buf = ishmem.buffer(32, zero=True)
    try:
        expect_equal("allocation kind", buf.kind, BufferKind.SYMMETRIC)
        expect_equal("allocation size", buf.size, 32)
        expect_equal("len() is the size", len(buf), 32)
        expect_true("an allocation owns its storage", buf.owner is None)
        expect_equal("an allocation is its own base", buf.base, buf)
        expect_equal("ptr aliases handle", buf.ptr, buf.handle)
        expect_equal("int() is the address", int(buf), buf.handle)
        expect_true("a sized allocation is truthy", bool(buf))
        expect_true("a live allocation is not freed", not buf.freed)
        expect_equal("zero=True zeroes the storage", buf.read(), b"\x00" * 32)
    finally:
        ishmem.free(buf)


def check_memory_resource() -> None:
    """The symmetric-heap resource layer behind every allocation."""
    buf = ishmem.buffer(32)
    other = ishmem.buffer(8)
    try:
        heap = buf.memory_resource
        expect_true(
            "an allocation carries its memory resource",
            isinstance(heap, ishmem.IshmemMemoryResource),
        )
        expect_equal("the resource device matches the buffer", heap.device_id, buf.device_id)
        expect_true("one resource per PE", other.memory_resource is heap)
        expect_true("a view keeps the resource", buf[:8].memory_resource is heap)

        expect_true("symmetric memory is device accessible", heap.is_device_accessible)
        expect_true("the symmetric heap is not shared USM", not heap.is_managed)
        # Follows ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP, which this suite does not
        # set, so the heap is device USM and its addresses are device-only.
        expect_true("host accessibility is a bool", isinstance(heap.is_host_accessible, bool))
        expect_equal(
            "the buffer agrees with its heap", buf.is_host_accessible, heap.is_host_accessible
        )

        expect_true("a buffer is device accessible", buf.is_device_accessible)
        expect_true("a buffer is not managed", not buf.is_managed)
        expect_true("an allocation is not a mapping", not buf.is_mapped)
    finally:
        ishmem.free(other)
        ishmem.free(buf)


def check_from_handle() -> None:
    """Buffers are made through from_handle, not by calling the class."""
    expect_raises("direct construction", NotImplementedError, lambda: ishmem.Buffer(0, 0))

    buf = ishmem.buffer(32)
    try:
        buf.write(bytes(range(32)))
        wrapped = ishmem.Buffer.from_handle(buf.handle, buf.size, buf.memory_resource, buf)
        expect_equal("from_handle keeps the address", wrapped.handle, buf.handle)
        expect_equal("from_handle keeps the size", wrapped.size, buf.size)
        expect_true("from_handle records the owner", wrapped.owner is buf)
        expect_equal("from_handle reads the same bytes", wrapped.read(), bytes(range(32)))

        bare = ishmem.Buffer.from_handle(buf.handle, buf.size)
        expect_true("from_handle without a resource has none", bare.memory_resource is None)
        expect_true("from_handle without an owner owns itself", bare.owner is None)
        expect_equal("a resourceless buffer still knows its device", bare.device_id, buf.device_id)
        expect_true("a resourceless buffer is not host accessible", not bare.is_host_accessible)
    finally:
        ishmem.free(buf)


def check_wrapper_release() -> None:
    """Closing an unowned wrapper must preserve the real allocation's tracking."""
    for release in (ishmem.free, ishmem.Buffer.close):
        buf = ishmem.buffer(32)
        address = buf.handle
        try:
            wrapper = ishmem.Buffer.from_handle(address, buf.size)
            release(wrapper)
            expect_true("the wrapper is closed", wrapper.freed)
            expect_true("the allocation is still live", not buf.freed)
            expect_true("base lookup still finds the owner", _find_allocation(address, 32) is buf)
            expect_true(
                "interior lookup still finds the owner", _find_allocation(address + 8, 8) is buf
            )
            expect_raises(
                "the live allocation still blocks finalize",
                ishmem.IshmemStateError,
                _check_can_finalize,
            )
        finally:
            ishmem.free(buf)
        expect_true("freeing the owner removes its entry", _find_allocation(address, 32) is None)


def check_copy_and_fill() -> None:
    src = ishmem.buffer(32)
    dst = ishmem.buffer(32, zero=True)
    try:
        src.write(bytes(range(32)))

        src.copy_to(dst)
        ishmem.quiet()
        expect_equal("copy_to moves the bytes", dst.read(), bytes(range(32)))

        dst.fill(0)
        ishmem.quiet()
        expect_equal("fill with a byte value", dst.read(), b"\x00" * 32)

        dst.copy_from(src[8:16])
        ishmem.quiet()
        expect_equal("copy_from fills the front", dst.read(8), bytes(range(8, 16)))

        dst.fill(b"\xde\xad")
        ishmem.quiet()
        expect_equal("fill with a pattern", dst.read(), b"\xde\xad" * 16)

        expect_raises("fill with an out-of-range byte", ValueError, lambda: dst.fill(256))
        expect_raises("fill with an empty pattern", ValueError, lambda: dst.fill(b""))
        expect_raises(
            "fill with a pattern that does not tile", ValueError, lambda: dst.fill(b"\x00" * 5)
        )
        expect_raises(
            "copy_to a buffer that is too small", ValueError, lambda: src.copy_to(dst[:8])
        )
        expect_raises(
            "copy_from a buffer that is too large", ValueError, lambda: dst[:8].copy_from(src)
        )
    finally:
        ishmem.free(dst)
        ishmem.free(src)


def check_views() -> None:
    buf = ishmem.buffer(32)
    try:
        buf.write(bytes(range(32)))

        view = buf.view(8, 16)
        expect_equal("view kind", view.kind, BufferKind.LOCAL)
        expect_equal("view size", view.size, 16)
        expect_equal("view address", view.handle, buf.handle + 8)
        expect_true("a view borrows from the allocation", view.owner is buf)
        expect_true("view keeps the allocation as its base", view.base is buf)
        expect_equal("view contents", view.read(), bytes(range(8, 24)))

        tail = buf.view(24)
        expect_equal("view without a size runs to the end", tail.size, 8)
        expect_equal("view to the end contents", tail.read(), bytes(range(24, 32)))

        sliced = buf[16:24]
        expect_equal("slice size", sliced.size, 8)
        expect_equal("slice address", sliced.handle, buf.handle + 16)
        expect_equal("slice contents", sliced.read(), bytes(range(16, 24)))
        expect_equal("negative slice bounds", buf[-4:].read(), bytes(range(28, 32)))

        nested = view.view(4, 4)
        expect_equal("nested view address is absolute", nested.handle, buf.handle + 12)
        expect_equal("nested view resolves to the allocation", nested.base, buf)
        expect_equal("nested view contents", nested.read(), bytes(range(12, 16)))

        view.write(b"\xff" * 16)
        expect_equal(
            "a write through a view lands in the allocation",
            buf.read(),
            bytes(range(8)) + b"\xff" * 16 + bytes(range(24, 32)),
        )

        expect_raises("view past the end", ValueError, lambda: buf.view(0, 33))
        expect_raises("view from a negative offset", ValueError, lambda: buf.view(-1))
        expect_raises("strided slice", ValueError, lambda: buf[::2])
        expect_raises("index instead of slice", TypeError, lambda: buf[0])
    finally:
        ishmem.free(buf)


def check_peer_window() -> None:
    buf = ishmem.buffer(16)
    try:
        buf.write(b"peer-window-data")
        window = ishmem.get_peer_buffer(buf, pe=ishmem.my_pe())
        if window is None:
            print("Note: this PE is not directly addressable from itself; skipping peer checks")
            return

        expect_equal("peer window kind", window.kind, BufferKind.PEER)
        expect_equal("peer window size", window.size, buf.size)
        expect_true("peer window borrows from the local allocation", window.owner is buf)
        expect_true("peer window keeps the local allocation as its base", window.base is buf)
        expect_true("a peer window is a mapping", window.is_mapped)
        expect_true("a peer window is never host accessible", not window.is_host_accessible)
        expect_equal("peer window contents", buf.read(pe=ishmem.my_pe()), b"peer-window-data")
        expect_equal(
            "Buffer.peer() agrees with get_peer_buffer",
            buf.peer(ishmem.my_pe()).handle,
            window.handle,
        )
        expect_equal("ptr() alias", ishmem.ptr(buf, pe=ishmem.my_pe()).handle, window.handle)
        expect_equal(
            "ishmem_ptr() alias", ishmem.ishmem_ptr(buf, pe=ishmem.my_pe()).handle, window.handle
        )

        peer_view = window[4:8]
        expect_equal(
            "a view of a peer window is still a peer window", peer_view.kind, BufferKind.PEER
        )
        expect_equal(
            "peer window view contents", buf[4:8].read(pe=ishmem.my_pe()), b"peer-window-data"[4:8]
        )

        # A window is a device-side address, not a symmetric operand, so host
        # RMA on one raises; nor is it a local allocation another window can
        # come from.
        expect_raises("peer window host read", ValueError, lambda: window.read())
        expect_raises("peer window host write", ValueError, lambda: window.write(b"x"))
        expect_raises("peer window fill", ValueError, lambda: window.fill(0))
        expect_raises("peer window copy_to", ValueError, lambda: window.copy_to(buf))
        expect_raises(
            "peer window of a peer window", ValueError, lambda: window.peer(ishmem.my_pe())
        )

        # Freeing a peer window does nothing; the peer owns the storage.
        ishmem.free(window)
        expect_true("free() on a peer window leaves the allocation alone", not buf.freed)
    finally:
        ishmem.free(buf)


def check_lifetime() -> None:
    buf = ishmem.buffer(16)
    view = buf[4:12]
    window = ishmem.get_peer_buffer(buf, pe=ishmem.my_pe())

    ishmem.free(view)  # freeing through a view releases the whole allocation
    expect_true("the allocation is freed", buf.freed)
    expect_true("the view reports freed with its base", view.freed)
    if window is not None:
        expect_true("the peer window reports freed with its base", window.freed)
        expect_raises("a stale peer window raises", ishmem.IshmemStateError, window.read)
    expect_raises("use after free", ishmem.IshmemStateError, lambda: buf.read(4))
    expect_raises("double free", ishmem.IshmemStateError, lambda: ishmem.free(buf))
    expect_raises("view of a freed allocation", ishmem.IshmemStateError, lambda: buf.view(0, 4))
    expect_raises("free() of a non-buffer", TypeError, lambda: ishmem.free(object()))


def check_closed_handle() -> None:
    """A freed handle must not hand out an address that no longer means anything."""
    buf = ishmem.buffer(32)
    view = buf[8:16]
    ishmem.free(buf)

    for label, handle in (("allocation", buf), ("view", view)):
        expect_raises(
            f"handle of a freed {label}", ishmem.IshmemStateError, lambda h=handle: h.handle
        )
        expect_raises(f"ptr of a freed {label}", ishmem.IshmemStateError, lambda h=handle: h.ptr)
        expect_raises(f"int() of a freed {label}", ishmem.IshmemStateError, lambda h=handle: int(h))
        expect_raises(
            f"DLPack device of a freed {label}", ishmem.IshmemStateError, handle.__dlpack_device__
        )
        expect_equal(f"a freed {label} has size 0", handle.size, 0)
        expect_equal(f"len() of a freed {label} is 0", len(handle), 0)
        expect_true(f"a freed {label} is falsy", not handle)
        expect_true(f"a freed {label} still reports freed", handle.freed)

    # repr keeps reporting the address it had, which is what makes it useful in
    # a leak or use-after-free report; it is labelled as freed.
    expect_true("repr of a freed allocation says so", "state=freed" in repr(buf))


def check_close_and_context_manager() -> None:
    buf = ishmem.buffer(16)
    buf.close()
    expect_true("close() releases the allocation", buf.freed)
    buf.close()  # idempotent, so a with block over an explicitly freed buffer is safe

    with ishmem.buffer(16) as managed:
        expect_true("a managed allocation starts live", not managed.freed)
        managed.write(b"context-manager!")
        expect_equal("a managed allocation is usable", managed.read(), b"context-manager!")
    expect_true("leaving the with block releases the allocation", managed.freed)

    with ishmem.buffer(16) as outer:
        view = outer[:8]
        view.close()
        expect_true("close() on a view leaves the allocation alone", not outer.freed)


def check_dlpack() -> None:
    buf = ishmem.buffer(16)
    try:
        device_type, device_id = buf.__dlpack_device__()
        expect_equal("DLPack device type is kDLOneAPI", device_type, 14)
        expect_equal("DLPack device id matches the buffer", device_id, buf.device_id)

        capsule = buf.__dlpack__()
        expect_equal("DLPack export is a capsule", type(capsule).__name__, "PyCapsule")
        del capsule

        expect_raises(
            "DLPack export with copy=True", BufferError, lambda: buf.__dlpack__(copy=True)
        )
        expect_raises(
            "DLPack export onto another device",
            BufferError,
            lambda: buf.__dlpack__(dl_device=(1, 0)),
        )
    finally:
        ishmem.free(buf)

    expect_raises("DLPack export of a freed buffer", ishmem.IshmemStateError, buf.__dlpack__)


def check_empty_allocation() -> None:
    buf = ishmem.buffer(0)
    expect_equal("an empty allocation has size 0", buf.size, 0)
    expect_true("an empty allocation is falsy", not buf)
    expect_equal("an empty allocation reads as empty", buf.read(), b"")
    ishmem.free(buf)
    expect_true("an empty allocation can be freed", buf.freed)


def main() -> int:
    ishmem.init()
    try:
        check_allocation()
        check_memory_resource()
        check_from_handle()
        check_wrapper_release()
        check_copy_and_fill()
        check_views()
        check_peer_window()
        check_lifetime()
        check_closed_handle()
        check_close_and_context_manager()
        check_dlpack()
        check_empty_allocation()
    finally:
        ishmem.finalize()

    return 0


if __name__ == "__main__":
    sys.exit(main())
