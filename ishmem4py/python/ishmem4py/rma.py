# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Host-initiated one-sided RMA operations."""

from __future__ import annotations

import ctypes
import functools

from ._common import (
    Buffer,
    _normalize_span,
    _pointer_from_local_buffer,
    _require_initialized,
    _symmetric_target,
)
from ._lib import RUNTIME

__all__ = [
    "fence",
    "get",
    "getmem",
    "put",
    "putmem",
    "quiet",
]


def _queue_handle(queue) -> int:
    if queue is None:
        raise ValueError("queue must not be None")
    if hasattr(queue, "sycl_queue"):
        handle = int(queue.sycl_queue)
    else:
        raise TypeError("queue must be a torch.xpu.Stream or an ishmem4py.Queue")
    if handle == 0:
        raise ValueError("queue pointer must be non-zero")
    return handle


def fence() -> None:
    """Order previously issued put-like operations.

    Guarantees that puts issued by this PE before the fence become visible to a
    given destination PE before any puts issued after it. Ordering is per
    destination PE; it says nothing about completion. Use :func:`quiet` when
    you need the operations to have finished.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    RUNTIME.ishmem4py_fence()


def quiet(queue=None) -> None:
    """Complete previously issued RMA operations, optionally through a queue.

    With no queue, calls native ``ishmem_quiet`` immediately on the calling
    thread and blocks until outstanding operations complete locally and
    remotely. This does not wait for unfinished queue submissions.

    With a queue, calls native ``ishmemx_quiet_on_queue`` and returns
    without waiting for completion. Queued quiet follows earlier Intel SHMEM
    operations on that queue and precedes later ones, including on out-of-order
    queues. Ordering with other application work is automatic on in-order
    queues; out-of-order queues require explicit synchronization.

    For host-visible completion, call ``queue.wait()`` (an :class:`~ishmem4py.Queue`)
    or ``queue.synchronize()`` (a ``torch.xpu.Stream``) after this call, before
    reading results, invoking dependent host collectives, freeing buffers, or
    finalizing Intel SHMEM.

    Args:
        queue: Optional ``torch.xpu.Stream`` or :class:`~ishmem4py.Queue`
            on which to enqueue quiet. ``None`` calls host quiet directly.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        TypeError: If ``queue`` is not a ``torch.xpu.Stream`` or
            :class:`~ishmem4py.Queue`.
        ValueError: If ``queue`` resolves to a null handle.
        IshmemError: If native queue submission fails. Later execution errors
            on an ishmem4py queue are reported by :meth:`Queue.wait`.
        MemoryError: If native host allocation fails during queue submission.
        RuntimeError: If a queue is passed but the native queue bridge
            (``_ishmem4py_queue.so``) is unavailable.
    """
    _require_initialized()
    if queue is not None:
        RUNTIME.ishmem4py_quiet_on_queue(ctypes.c_void_p(_queue_handle(queue)))
        return
    RUNTIME.ishmem4py_quiet()


def put(
    dest: Buffer,
    src,
    *,
    pe: int,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
    queue=None,
) -> int:
    """Copy bytes from a local buffer into symmetric memory on ``pe``.

    One-sided: the destination PE does not participate. The transfer is not
    complete when this returns — call :func:`quiet` before relying on the data
    being visible, and :func:`fence` if you only need ordering.
    With ``queue``, enqueue :func:`quiet` on the same queue and wait for that
    queue before relying on completion on the host.

    Queued transfers borrow the supplied storage without retaining Python
    references until completion. The caller must keep both backing allocations
    alive without freeing, resizing, or replacing their storage. Do not modify
    the source or read or write the destination while the transfer uses it,
    including through aliases. See :ref:`ishmem4py_queued_buffer_lifetime`.
    For nonempty queued transfers, the native bridge checks that the local
    storage is accessible to the queue's device. Compatible device, host, and
    shared USM allocations are accepted. Ordinary CPU memory requires device
    support for system allocations; otherwise omit ``queue`` to use it.

    Args:
        dest: Symmetric destination, from :func:`~ishmem4py.buffer` or
            :func:`~ishmem4py.torch.tensor`.
        src: Any contiguous buffer to copy from — ``bytes``, ``bytearray``,
            ``memoryview``, a :class:`~ishmem4py.Buffer`, or a
            symmetric tensor. Read-only Python buffers are copied internally
            only when ``queue`` is omitted; queued transfers reject them.
        pe: Destination PE rank in :data:`~ishmem4py.TEAM_WORLD`.
        size: Number of bytes to transfer. ``None`` transfers as much as both
            sides allow after applying the offsets.
        dest_offset: Byte offset into ``dest`` to write at.
        src_offset: Byte offset into ``src`` to read from.
        queue: Optional ``torch.xpu.Stream`` or :class:`~ishmem4py.Queue`.
            When given, the transfer is enqueued rather than issued on the
            host.

    Returns:
        int: The number of bytes transferred.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or ``dest`` has
            been freed.
        IshmemError: If the queued local buffer is not accessible to the queue's
            device, or native queue submission fails. Later execution errors
            on an ishmem4py queue are reported by :meth:`Queue.wait`.
        MemoryError: If native host allocation fails during queue submission.
        TypeError: If ``dest`` is not symmetric, ``src`` is not buffer-like,
            or queued source conversion would require a temporary copy.
        ValueError: If an offset is negative, ``size`` is negative, the span
            extends past either side, or ``src`` is a read-only buffer used
            where a writable one is required.

    Example:
        .. code-block:: python

           buf = ishmem.buffer(16)
           ishmem.put(buf, b"abcd", pe=(ishmem.my_pe() + 1) % ishmem.n_pes())
           ishmem.quiet()
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src_info = _pointer_from_local_buffer(
        src, writable=False, offset=src_offset, allow_copy=queue is None
    )
    dest_size = _normalize_span(dest, size=None, offset=dest_offset)
    nbytes = min(dest_size, src_info.size) if size is None else size

    if nbytes < 0:
        raise ValueError("size must be >= 0")
    if nbytes > dest_size:
        raise ValueError("size extends past the destination symmetric object")
    if nbytes > src_info.size:
        raise ValueError("size extends past the source buffer")

    # An empty transfer is a no-op, but it is not a harmless one to hand to the
    # runtime: a zero-length allocation and an empty Python buffer can both have
    # a null address, and a copy from or to null aborts inside the Level Zero
    # memory manager on some drivers rather than returning an error. Validation
    # above still runs, so an out-of-range empty request is still rejected.
    if nbytes == 0:
        return 0

    if queue is None:
        RUNTIME.ishmem4py_putmem(
            ctypes.c_void_p(dest.ptr + dest_offset),
            ctypes.c_void_p(src_info.ptr),
            nbytes,
            pe,
        )
    else:
        RUNTIME.ishmem4py_putmem_on_queue(
            ctypes.c_void_p(dest.ptr + dest_offset),
            ctypes.c_void_p(src_info.ptr),
            nbytes,
            pe,
            ctypes.c_void_p(_queue_handle(queue)),
        )
    return nbytes


def get(
    dest,
    src: Buffer,
    *,
    pe: int,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
    queue=None,
) -> int:
    """Copy bytes from symmetric memory on ``pe`` into a local buffer.

    One-sided: the source PE does not participate. As with :func:`put`, the
    transfer is not complete when this returns; call :func:`quiet` before
    reading ``dest``.
    With ``queue``, enqueue :func:`quiet` on the same queue and wait for that
    queue before reading ``dest`` on the host.

    Queued transfers borrow the supplied storage without retaining Python
    references until completion. The caller must keep both backing allocations
    alive without freeing, resizing, or replacing their storage. Do not modify
    the source or read or write the destination while the transfer uses it,
    including through aliases. See :ref:`ishmem4py_queued_buffer_lifetime`.
    For nonempty queued transfers, the native bridge checks that the local
    storage is accessible to the queue's device. Compatible device, host, and
    shared USM allocations are accepted. Ordinary CPU memory requires device
    support for system allocations; otherwise omit ``queue`` to use it.

    Args:
        dest: Any contiguous writable buffer to copy into — ``bytearray``, a
            writable ``memoryview``, a :class:`~ishmem4py.Buffer`, or
            a symmetric tensor.
        src: Symmetric source, from :func:`~ishmem4py.buffer` or
            :func:`~ishmem4py.torch.tensor`.
        pe: Source PE rank in :data:`~ishmem4py.TEAM_WORLD`.
        size: Number of bytes to transfer. ``None`` transfers as much as both
            sides allow after applying the offsets.
        dest_offset: Byte offset into ``dest`` to write at.
        src_offset: Byte offset into ``src`` to read from.
        queue: Optional ``torch.xpu.Stream`` or :class:`~ishmem4py.Queue`.
            When given, the transfer is enqueued rather than issued on the
            host.

    Returns:
        int: The number of bytes transferred.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or ``src`` has
            been freed.
        IshmemError: If the queued local buffer is not accessible to the queue's
            device, or native queue submission fails. Later execution errors
            on an ishmem4py queue are reported by :meth:`Queue.wait`.
        MemoryError: If native host allocation fails during queue submission.
        TypeError: If ``src`` is not symmetric or ``dest`` is not buffer-like.
        ValueError: If an offset is negative, ``size`` is negative, the span
            extends past either side, or ``dest`` is not writable.

    Example:
        .. code-block:: python

           host = bytearray(16)
           ishmem.get(host, buf, pe=(ishmem.my_pe() + 1) % ishmem.n_pes())
           ishmem.quiet()
    """
    _require_initialized()
    src = _symmetric_target(src)
    dest_info = _pointer_from_local_buffer(
        dest, writable=True, offset=dest_offset, allow_copy=queue is None
    )
    src_size = _normalize_span(src, size=None, offset=src_offset)
    nbytes = min(dest_info.size, src_size) if size is None else size

    if nbytes < 0:
        raise ValueError("size must be >= 0")
    if nbytes > dest_info.size:
        raise ValueError("size extends past the destination buffer")
    if nbytes > src_size:
        raise ValueError("size extends past the source symmetric object")

    # See the matching note in put(): an empty transfer is skipped rather than
    # handed to the runtime, because either address may legitimately be null.
    if nbytes == 0:
        return 0

    if queue is None:
        RUNTIME.ishmem4py_getmem(
            ctypes.c_void_p(dest_info.ptr),
            ctypes.c_void_p(src.ptr + src_offset),
            nbytes,
            pe,
        )
    else:
        RUNTIME.ishmem4py_getmem_on_queue(
            ctypes.c_void_p(dest_info.ptr),
            ctypes.c_void_p(src.ptr + src_offset),
            nbytes,
            pe,
            ctypes.c_void_p(_queue_handle(queue)),
        )
    return nbytes


# ``assigned`` is narrowed so these keep their own name and docstring; the
# point of wrapping is ``__wrapped__``, which is what lets the documented
# signature follow the routine each one forwards to.
@functools.wraps(put, assigned=("__module__",))
def putmem(*args, **kwargs) -> int:
    """Alias for :func:`put`, matching Intel SHMEM's ``ishmem_putmem`` naming.

    Accepts exactly the arguments :func:`put` accepts.

    Returns:
        int: The number of bytes transferred.
    """
    return put(*args, **kwargs)


@functools.wraps(get, assigned=("__module__",))
def getmem(*args, **kwargs) -> int:
    """Alias for :func:`get`, matching Intel SHMEM's ``ishmem_getmem`` naming.

    Accepts exactly the arguments :func:`get` accepts.

    Returns:
        int: The number of bytes transferred.
    """
    return get(*args, **kwargs)
