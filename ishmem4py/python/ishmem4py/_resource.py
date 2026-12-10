# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""The Intel SHMEM symmetric heap, presented as a memory resource."""

from __future__ import annotations

import ctypes
from typing import ClassVar

from ._common import (
    Buffer,
    IshmemError,
    _register_allocation,
    _require_initialized,
    _selected_device_id,
)
from ._lib import RUNTIME

__all__ = ["IshmemMemoryResource"]


class IshmemMemoryResource:
    """Allocator for this PE's Intel SHMEM symmetric heap.

    It turns sizes into :class:`~ishmem4py.Buffer` objects, releases them again,
    and describes what kind of memory the heap is made of. Every buffer carries
    the resource it came from as :attr:`Buffer.memory_resource
    <ishmem4py.Buffer.memory_resource>`.

    There is one resource per PE, and :func:`~ishmem4py.buffer` uses it for
    you, so this is a handle to reach for rather than an object to construct:
    ``ishmem.buffer(n).memory_resource`` is the usual way to get one. Asking for
    the resource twice returns the same instance. Its device is fixed by
    :func:`~ishmem4py.init`; constructing a resource requires initialization.

    :meth:`allocate` and :meth:`deallocate` are **collective**.
    Every PE must call them the same number of times, in the same
    order, with the same sizes — that is what places allocations at matching
    offsets across PEs and makes them addressable as remote targets. Nothing here
    is stream-ordered, and no allocation is ever released implicitly, because a
    free that ran on one PE and not another would hang the job.

    Example:
        .. code-block:: python

           buf = ishmem.buffer(1024)
           heap = buf.memory_resource
           if heap.is_host_accessible:
               ...  # ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP is set
    """

    #: Every symmetric allocation in the process shares the initialized heap.
    _instance: ClassVar[IshmemMemoryResource | None] = None

    def __new__(cls) -> IshmemMemoryResource:
        ordinal = _selected_device_id()
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._device_id = ordinal
        return cls._instance

    def allocate(self, size: int, *, zero: bool = False, queue=None) -> Buffer:
        """Allocate ``size`` bytes of symmetric memory.

        Collective; see the class docstring. This is what
        :func:`~ishmem4py.buffer` calls.

        Args:
            size: Number of bytes to allocate. Zero is valid and yields an empty
                allocation.
            zero: When ``True``, the storage is zero-filled, as
                ``ishmem_calloc`` does.
            queue: Accepted and ignored. Symmetric allocation is a collective
                host operation and is not ordered against a queue.

        Returns:
            Buffer: A :attr:`~ishmem4py.BufferKind.SYMMETRIC` handle owning the
            new allocation, to be released with :func:`~ishmem4py.free`.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized.
            ValueError: If ``size`` is negative.
            IshmemError: If the symmetric heap could not satisfy the request.
        """
        _require_initialized()
        if size < 0:
            raise ValueError("size must be >= 0")

        size = int(size)
        if zero:
            address = int(RUNTIME.ishmem4py_calloc(1, size) or 0)
            call = f"ishmem_calloc(1, {size})"
        else:
            address = int(RUNTIME.ishmem4py_malloc(size) or 0)
            call = f"ishmem_malloc({size})"
        if size > 0 and not address:
            raise IshmemError(f"{call} returned NULL")

        result = Buffer.from_handle(address, size, self)
        _register_allocation(result)
        return result

    def deallocate(self, ptr: int, size: int, *, queue=None) -> None:
        """Release the symmetric allocation at ``ptr``.

        Collective; see the class docstring. This is the raw release, without
        the handle bookkeeping :func:`~ishmem4py.free` and
        :meth:`Buffer.close <ishmem4py.Buffer.close>` do around it — prefer
        those, which also close views onto the allocation and empty any
        symmetric tensor over it.

        Args:
            ptr: Address returned by :meth:`allocate`.
            size: Size the allocation was made with. Recorded by ``ishmem_free``
                itself, so this argument is unused.
            queue: Accepted and ignored, as in :meth:`allocate`.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized.
        """
        _require_initialized()
        # A zero-byte allocation may never have gotten an address to release.
        if ptr:
            RUNTIME.ishmem4py_free(ctypes.c_void_p(int(ptr)))

    @property
    def device_id(self) -> int:
        """XPU device ordinal this resource allocates on."""
        return self._device_id

    @property
    def is_device_accessible(self) -> bool:
        """Always ``True``. The symmetric heap exists to be read by kernels."""
        return True

    @property
    def is_host_accessible(self) -> bool:
        """``True`` when the heap is host USM, and so host-dereferenceable.

        Follows ``ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP``. The default is device
        USM, where a :attr:`Buffer.ptr <ishmem4py.Buffer.ptr>` is a valid address
        only on the device — which is why :meth:`Buffer.read
        <ishmem4py.Buffer.read>` and :meth:`Buffer.write
        <ishmem4py.Buffer.write>` go through RMA rather than dereferencing it.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized. The heap does
                not exist, and the setting has not been read, until then.
            RuntimeError: If the native queue bridge is unavailable.
        """
        _require_initialized()
        return bool(RUNTIME.ishmem4py_heap_is_host_accessible())

    @property
    def is_managed(self) -> bool:
        """Always ``False``. The heap is never shared USM."""
        return False

    def __repr__(self) -> str:
        return f"IshmemMemoryResource(device_id={self._device_id})"


def _resource_for() -> IshmemMemoryResource:
    """Return the resource for this PE's initialized heap."""
    return IshmemMemoryResource()
