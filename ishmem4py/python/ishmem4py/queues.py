# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""SYCL queues for queue-based RMA, without requiring PyTorch."""

from __future__ import annotations

import ctypes

from ._common import _require_initialized
from ._lib import RUNTIME

__all__ = [
    "Queue",
]


class Queue:
    """A SYCL queue on this PE's device, for use as ``queue=`` in RMA calls.

    The queue-based forms of :func:`~ishmem4py.put`, :func:`~ishmem4py.get`,
    and :func:`~ishmem4py.quiet` take any object exposing a ``sycl_queue``
    handle, which is what a ``torch.xpu.Stream`` provides. This class provides
    the same thing without PyTorch, so queue-based RMA is available to callers
    that do not have — or do not want — a Torch dependency::

        q = ishmem4py.Queue()
        ishmem4py.put(dst, src, pe=peer, queue=q)
        ishmem4py.quiet(queue=q)
        q.wait()

    The queue is always created on the device Intel SHMEM selected at
    :func:`~ishmem4py.init`, because that is the only device the on-queue
    routines accept. There is no device argument for that reason.

    Lifetime is ordinary Python reference counting: ``q2 = q1`` is another name
    for the same queue, not a second one, and the Python wrapper is released
    once its last reference goes away. Releasing it is non-blocking and does not
    disturb operations already submitted — a SYCL queue is a reference-counted
    handle, so both submitted work and the copy Intel SHMEM holds in its
    on-queue event map keep the underlying queue alive for as long as they need
    it. There is deliberately no ``destroy`` method: ``del q``, or letting it
    fall out of scope, is the release mechanism. Released native queues are
    retained until :func:`~ishmem4py.finalize` drains them, so their asynchronous
    handlers remain alive even if pending work subsequently fails. Unobserved
    errors from released queues are reported by finalization.

    Queue lifetime does not extend the lifetime of buffers passed to RMA.
    The caller must keep their backing allocations alive without freeing,
    resizing, or replacing the storage until completion, including uses through
    views and aliases. Releasing a queue is not a completion wait. See
    :ref:`ishmem4py_queued_buffer_lifetime` for the buffer contract.

    Intel SHMEM chains its own on-queue operations per queue, so successive RMA
    calls on one queue stay ordered against each other whether or not the queue
    is in-order. What ``in_order`` governs is the queue's ordering of *your*
    work, kernels included. Note that Intel SHMEM's event map retains an entry
    per queue it has seen until :func:`~ishmem4py.finalize`, so queues are best
    created once and reused rather than made per operation.

    Args:
        in_order: When ``True`` (the default), operations submitted to the
            queue execute in submission order, matching how a
            ``torch.xpu.Stream`` behaves. ``False`` creates an out-of-order
            queue, which may overlap independent work at the cost of having to
            express dependencies yourself.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        IshmemError: If SYCL queue creation or querying fails.
        MemoryError: If native host allocation fails.
        RuntimeError: If the native queue bridge (``_ishmem4py_queue.so``) is
            unavailable.
    """

    __slots__ = ("_handle", "_in_order", "_sycl_queue")

    def __init__(self, *, in_order: bool = True) -> None:
        _require_initialized()
        handle = ctypes.c_void_p()
        queue = ctypes.c_void_p()
        RUNTIME.ishmem4py_queue_create(
            1 if in_order else 0, ctypes.byref(handle), ctypes.byref(queue)
        )
        self._handle = handle.value
        self._sycl_queue = queue.value
        in_order_result = ctypes.c_int()
        RUNTIME.ishmem4py_queue_is_in_order(handle, ctypes.byref(in_order_result))
        self._in_order = bool(in_order_result.value)

    @property
    def sycl_queue(self) -> int:
        """int: The underlying ``sycl::queue`` pointer.

        The attribute the RMA routines read to reach the native queue, named to
        match ``torch.xpu.Stream.sycl_queue``. Valid for as long as this object
        is.
        """
        return self._sycl_queue

    @property
    def in_order(self) -> bool:
        """bool: Whether the queue executes submissions in order.

        Read back from the queue itself rather than echoing the constructor
        argument.
        """
        return self._in_order

    def wait(self) -> None:
        """Block until work submitted to this queue has completed.

        Reports pending asynchronous execution errors as Python exceptions.
        Call this explicitly to receive errors; queue destruction cannot report
        them to the caller. An error does not imply the queue is safe to reuse.

        To guarantee remote RMA completion as well, enqueue
        :func:`~ishmem4py.quiet` with this queue before calling ``wait()``.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized.
            IshmemError: If waiting fails or the queue reports asynchronous
                execution errors. The message includes native error details.
            MemoryError: If native host allocation fails.
        """
        _require_initialized()
        RUNTIME.ishmem4py_queue_wait(ctypes.c_void_p(self._handle))

    def __repr__(self) -> str:
        order = "in-order" if self._in_order else "out-of-order"
        return f"Queue({order}, sycl_queue=0x{self._sycl_queue:x})"

    def __del__(self) -> None:
        # Reached during interpreter shutdown as well, where the runtime proxy
        # or ctypes itself may already be torn down. Nothing here is worth an
        # "exception ignored in __del__" warning to the user.
        try:  # noqa: SIM105 - contextlib may already be torn down at this point
            RUNTIME.ishmem4py_queue_destroy(ctypes.c_void_p(self._handle))
        except Exception:
            pass
