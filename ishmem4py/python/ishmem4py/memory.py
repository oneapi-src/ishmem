# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetric memory allocation and address helpers."""

from __future__ import annotations

import ctypes

from ._common import (
    Buffer,
    BufferKind,
    _require_active,
    _require_initialized,
)
from ._lib import RUNTIME
from ._resource import IshmemMemoryResource, _resource_for

__all__ = [
    "Buffer",
    "BufferKind",
    "IshmemMemoryResource",
    "buffer",
    "free",
    "get_peer_buffer",
    "ishmem_ptr",
    "ptr",
]


def buffer(size: int, *, zero: bool = False) -> Buffer:
    """Allocate ``size`` bytes from the symmetric heap.

    Symmetric allocation is collective: every PE must call this the same number
    of times, in the same order, with the same sizes. The resulting allocations
    are at matching offsets on every PE, which is what makes them addressable
    as remote targets.

    Shorthand for :meth:`IshmemMemoryResource.allocate
    <ishmem4py.IshmemMemoryResource.allocate>` on this PE's initialized heap,
    and the allocator to reach for; the resource is there when you want to ask
    the heap about itself. The device is selected by :func:`~ishmem4py.init`
    and cannot be changed by an allocation.

    Args:
        size: Number of bytes to allocate. Zero is valid and yields an empty
            allocation.
        zero: When ``True``, the storage is zero-filled, as ``ishmem_calloc``
            does. The default leaves the contents uninitialized.

    Returns:
        Buffer: A :attr:`~ishmem4py.BufferKind.SYMMETRIC` handle to the new
        allocation, to be released with :func:`free`.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        ValueError: If ``size`` is negative.
        IshmemError: If the symmetric heap could not satisfy the request.

    Example:
        .. code-block:: python

           buf = ishmem.buffer(16)
           counters = ishmem.buffer(4 * 8, zero=True)
    """
    _require_initialized()
    return _resource_for().allocate(size, zero=zero)


def free(obj) -> None:
    """Free a symmetric allocation previously returned by :func:`buffer`.

    Collective, like allocation: every PE must free the same allocations in the
    same order. All symmetric allocations must be freed before
    :func:`~ishmem4py.finalize`.

    Every handle onto the allocation is closed by this, including views and peer
    windows derived from it: they report :attr:`~ishmem4py.Buffer.freed`, and
    using one — or reading its :attr:`~ishmem4py.Buffer.ptr` — raises. A
    symmetric tensor backed by the allocation is emptied in place, so that it
    cannot be read or written through afterwards. Tensor *views* the caller took
    of it cannot be reached from here and are left dangling; do not use them
    after freeing.

    Args:
        obj: The allocation to release. A view of an allocation is accepted and
            releases the whole allocation it belongs to, as is a symmetric
            tensor. Passing a :attr:`~ishmem4py.BufferKind.PEER` window does
            nothing, since the peer owns that storage.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or the allocation
            has already been freed.
        TypeError: If ``obj`` is neither a :class:`~ishmem4py.Buffer` nor a
            symmetric tensor.
    """
    _require_initialized()
    buf = _as_buffer(obj)
    if buf.kind is BufferKind.PEER:
        return
    base = buf.base
    _require_active(base)
    base._release()


def _detach_tensor(base: Buffer) -> None:
    """Empty the symmetric tensor ``base`` backs, before the storage goes away.

    Repointing that tensor at an empty storage is what makes a freed allocation
    unreachable through the tensor that named it, rather than leaving a live
    tensor over released memory.
    """
    try:
        from . import torch as _ishmem_torch
    except Exception:
        return
    _ishmem_torch._detach_tensor(base)


def _as_buffer(obj) -> Buffer:
    """Resolve ``obj`` to the :class:`~ishmem4py.Buffer` it denotes."""
    if isinstance(obj, Buffer):
        return obj

    try:
        from . import torch as _ishmem_torch
    except Exception:
        _ishmem_torch = None
    if _ishmem_torch is not None:
        # Preserve the state error for a second free of a symmetric tensor;
        # the live-memory lookup deliberately ignores its freed buffer.
        torch = _ishmem_torch._torch
        if torch is not None and isinstance(obj, torch.Tensor):
            direct = getattr(obj, "_ishmem_buffer", None)
            if isinstance(direct, Buffer):
                _require_active(direct)
        resolved = _ishmem_torch._buffer_from_tensor(obj)
        if resolved is not None:
            return resolved

    raise TypeError("expected a Buffer instance or a live ishmem4py symmetric tensor")


def get_peer_buffer(buf: Buffer, pe: int) -> Buffer | None:
    """Return a directly addressable window onto ``pe``'s copy of ``buf``.

    Some PE pairs — typically ranks sharing a node or a device — can address
    each other's symmetric memory directly, which lets you bypass
    :func:`~ishmem4py.put` and :func:`~ishmem4py.get` and simply load and store.
    Whether that is possible depends on the runtime and the topology, so this is
    an optimization to probe for, never something to depend on.

    The window borrows the peer's storage, so it does not need to be freed. It
    stops being usable when the local allocation it was derived from is freed.

    Args:
        buf: A live local symmetric allocation, or a view of one.
        pe: PE whose copy of ``buf`` should be addressed.

    Returns:
        Buffer | None: A :attr:`~ishmem4py.BufferKind.PEER` buffer covering the
        same span on ``pe``, or ``None`` when it is not directly addressable
        from this PE.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or ``buf`` has
            already been freed.
        TypeError: If ``buf`` is not a :class:`~ishmem4py.Buffer`.
        ValueError: If ``buf`` is itself a :attr:`~ishmem4py.BufferKind.PEER`
            window. Only a local allocation has a peer to resolve.

    Example:
        .. code-block:: python

           window = ishmem.get_peer_buffer(buf, pe=1)
           if window is not None:
               window.write(payload)
    """
    _require_initialized()
    _require_active(buf)
    if buf.kind is BufferKind.PEER:
        raise ValueError(
            "this Buffer is already a peer window; take the peer window from the local allocation "
            "it came from instead"
        )
    address = int(RUNTIME.ishmem4py_ptr(ctypes.c_void_p(buf.handle), pe) or 0)
    if address == 0:
        return None
    return Buffer.from_handle(
        address, buf.size, buf.memory_resource, buf.base, kind=BufferKind.PEER
    )


def ptr(symm: Buffer, *, pe: int) -> Buffer | None:
    """Alias for :func:`get_peer_buffer`, matching ``ishmem_ptr``'s role.

    Args:
        symm: A live local symmetric allocation.
        pe: PE whose copy of ``symm`` should be addressed.

    Returns:
        Buffer | None: Whatever :func:`get_peer_buffer` returns.
    """
    return get_peer_buffer(symm, pe)


def ishmem_ptr(symm: Buffer, *, pe: int) -> Buffer | None:
    """Alias for :func:`get_peer_buffer`, matching Intel SHMEM's ``ishmem_ptr`` naming.

    Args:
        symm: A live local symmetric allocation.
        pe: PE whose copy of ``symm`` should be addressed.

    Returns:
        Buffer | None: Whatever :func:`get_peer_buffer` returns.
    """
    return get_peer_buffer(symm, pe)
