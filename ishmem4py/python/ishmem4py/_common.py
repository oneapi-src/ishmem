# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Shared types and validation helpers for the public ``ishmem4py`` API."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum


class IshmemError(RuntimeError):
    """Base exception for ``ishmem4py`` failures.

    Raised when a native Intel SHMEM routine reports a nonzero status, or when
    an allocation the runtime was expected to satisfy comes back ``NULL``, or
    the queue bridge catches a native exception. SYCL failures include the
    native error category, code, and diagnostic in their message.
    """


class IshmemStateError(IshmemError):
    """Raised when Intel SHMEM is used in an invalid process state.

    The common cases are calling an API before :func:`~ishmem4py.init`, calling
    :func:`~ishmem4py.init` twice, finalizing while symmetric allocations are
    still live, and using a :class:`Buffer` whose allocation has already been
    freed.
    """


class InitStatus(IntEnum):
    """Process-local Intel SHMEM initialization state.

    Returned by :func:`~ishmem4py.init_status`. The state is tracked per
    process, and Intel SHMEM cannot be reinitialized after finalization, so
    ``FINALIZED`` is terminal.
    """

    #: :func:`~ishmem4py.init` has not been called yet.
    UNINITIALIZED = 0
    #: Intel SHMEM is initialized and the API is usable.
    INITIALIZED = 1
    #: :func:`~ishmem4py.finalize` has been called; the API is unusable.
    FINALIZED = 2


@dataclass(frozen=True)
class Version:
    """Intel SHMEM library version metadata.

    Returned by :func:`~ishmem4py.get_version`. Every field is a string so that
    the values can be reported verbatim; parse them if you need to compare
    versions numerically. The ``ishmem4py`` package's own version is available
    separately as ``ishmem4py.__version__``.
    """

    #: Version of the Intel SHMEM library the bindings were built against, as
    #: ``"major.minor.patch"``.
    libishmem_version: str
    #: Vendor string reported by the library, for example ``"Intel(R) SHMEM"``.
    vendor_name: str


@dataclass(frozen=True)
class Team:
    """Python wrapper for an Intel SHMEM team handle.

    Teams are value objects: they wrap the integer handle Intel SHMEM uses and
    carry an optional name for readable reprs. Anywhere the API accepts a
    ``team`` argument it also accepts a bare :class:`int` handle, or ``None``
    to mean :data:`~ishmem4py.TEAM_WORLD`.
    """

    #: Native Intel SHMEM team handle. ``-1`` denotes an invalid team.
    handle: int
    #: Optional display name used in ``repr()`` output.
    name: str | None = None

    def __int__(self) -> int:
        return self.handle

    @property
    def valid(self) -> bool:
        """``True`` unless this is :data:`~ishmem4py.TEAM_INVALID`."""
        return self.handle != -1

    def __repr__(self) -> str:
        label = self.name if self.name is not None else f"TEAM_{self.handle}"
        return f"Team(handle={self.handle}, name={label!r})"


class BufferKind(IntEnum):
    """What a :class:`Buffer` handle refers to.

    Reported by :attr:`Buffer.kind`. Only a ``SYMMETRIC`` buffer owns storage;
    the other two borrow it from :attr:`Buffer.base` and become unusable once
    that allocation is freed.
    """

    #: An allocation of this PE's symmetric heap, from
    #: :func:`~ishmem4py.buffer`. Releasing it releases the storage.
    SYMMETRIC = 0
    #: A directly addressable window onto a peer PE's copy of a symmetric
    #: allocation, from :func:`~ishmem4py.get_peer_buffer`. Loads and stores
    #: through it reach the peer without any RMA call. Releasing it does
    #: nothing; the peer owns the storage.
    PEER = 1
    #: A sub-range of another buffer, from :meth:`Buffer.view` or a slice.
    #: Releasing it releases the whole :attr:`~Buffer.base` allocation.
    LOCAL = 2


@dataclass(frozen=True)
class _DTypeInfo:
    name: str
    code: int
    itemsize: int


_DTYPES = {
    "int32": _DTypeInfo("int32", 0, 4),
    "int64": _DTypeInfo("int64", 1, 8),
    "uint32": _DTypeInfo("uint32", 2, 4),
    "uint64": _DTypeInfo("uint64", 3, 8),
    "float32": _DTypeInfo("float32", 4, 4),
    "float64": _DTypeInfo("float64", 5, 8),
}

_DTYPE_ALIASES = {
    "i": "int32",
    "int": "int32",
    "int32": "int32",
    "l": "int64",
    "q": "int64",
    "long": "int64",
    "int64": "int64",
    "i4": "int32",
    "i8": "int64",
    "u": "uint32",
    "I": "uint32",
    "uint": "uint32",
    "uint32": "uint32",
    "Q": "uint64",
    "L": "uint64",
    "ulong": "uint64",
    "uint64": "uint64",
    "u4": "uint32",
    "u8": "uint64",
    "f": "float32",
    "float": "float32",
    "float32": "float32",
    "f4": "float32",
    "d": "float64",
    "double": "float64",
    "float64": "float64",
    "f8": "float64",
}

_CTYPE_ALIASES = {
    ctypes.c_int32: "int32",
    ctypes.c_int64: "int64",
    ctypes.c_uint32: "uint32",
    ctypes.c_uint64: "uint64",
    ctypes.c_float: "float32",
    ctypes.c_double: "float64",
}

_REDUCTION_DTYPES = {
    "sum": frozenset(_DTYPES),
    "prod": frozenset(_DTYPES),
    "and": frozenset({"int32", "int64", "uint32", "uint64"}),
    "or": frozenset({"int32", "int64", "uint32", "uint64"}),
    "xor": frozenset({"int32", "int64", "uint32", "uint64"}),
    "min": frozenset(_DTYPES),
    "max": frozenset(_DTYPES),
}
_REDUCTION_CODES = {
    "sum": 0,
    "prod": 1,
    "and": 2,
    "or": 3,
    "xor": 4,
    "min": 5,
    "max": 6,
}


class Buffer:
    """A handle to a span of Intel SHMEM symmetric memory.

    Records an address, a size, and the :attr:`memory_resource` that produced
    them. Constructed through :meth:`from_handle` rather than by calling the
    class. Symmetric memory is not
    exposed as a Python buffer because it may not be host-dereferenceable in
    every runtime mode; move data with :meth:`read`, :meth:`write`,
    :meth:`copy_to`, and :meth:`copy_from`, or pass the object to
    :func:`~ishmem4py.put`, :func:`~ishmem4py.get`, and the collectives.

    What a handle refers to is given by :attr:`kind`.
    Only a :attr:`~ishmem4py.BufferKind.SYMMETRIC` buffer
    owns storage; views and peer windows borrow it from their :attr:`owner` and
    report :attr:`freed` as soon as that allocation is released.

    Symmetric allocation and release are **collective**: a free that ran on
    one PE and not another would hang the job. So nothing here is released
    implicitly. Every allocation must be released with :func:`~ishmem4py.free` —
    or :meth:`close`, or a ``with`` block — before :func:`~ishmem4py.finalize`,
    which reports anything still live.

    Releasing an allocation closes every handle onto it. A closed handle keeps
    answering :attr:`freed` and ``repr()``, and reports a :attr:`size` of zero,
    but every operation on it raises :class:`~ishmem4py.IshmemStateError` — and
    so does reading :attr:`handle`, rather than handing out an address that no
    longer refers to anything.

    Example:
        .. code-block:: python

           with ishmem.buffer(64) as buf:
               buf[:16].write(payload)
               window = buf.peer(pe=1)
    """

    __slots__ = ("_freed", "_kind", "_mr", "_owner", "_ptr", "_size", "_tensor")

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "directly creating a Buffer is ambiguous; allocate one with ishmem4py.buffer(), "
            "or wrap an existing symmetric address with Buffer.from_handle()"
        )

    @staticmethod
    def from_handle(
        ptr: int,
        size: int,
        mr=None,
        owner: Buffer | None = None,
        *,
        kind: BufferKind = BufferKind.SYMMETRIC,
    ) -> Buffer:
        """Wrap an existing symmetric address as a :class:`Buffer`.

        Nothing is allocated or validated: the caller is asserting that
        ``[ptr, ptr + size)`` is symmetric memory that will outlive the handle.
        Allocating instead —
        :func:`~ishmem4py.buffer`, or
        :meth:`IshmemMemoryResource.allocate
        <ishmem4py.IshmemMemoryResource.allocate>` — is almost always what you
        want; this exists for memory that reached Python by another route.

        Args:
            ptr: Address of the span, in the calling PE's address space.
            size: Length of the span in bytes.
            mr: The :class:`~ishmem4py.IshmemMemoryResource` this memory came
                from, which is also what makes the buffer releasable: without
                one, :func:`~ishmem4py.free` and :meth:`close` close the handle
                but free nothing, since there is no allocator to hand the
                storage back to. ``None`` also makes :attr:`device_id` fall back
                to the device :func:`~ishmem4py.init` bound.
            owner: The allocation this span borrows from, for a view or a peer
                window. ``None`` means the buffer owns its own storage.
            kind: Which :class:`~ishmem4py.BufferKind` of handle to make. An
                ``ishmem4py`` extension; the default owns its storage and is
                released by :func:`~ishmem4py.free`.

        Returns:
            Buffer: The new handle.
        """
        self = object.__new__(Buffer)
        self._ptr = int(ptr)
        self._size = int(size)
        self._kind = BufferKind(kind)
        self._owner = owner
        self._mr = mr
        self._freed = False
        # Canonical tensor for this allocation, when it was made to back one.
        # Set by the Torch interop layer; read by ``tensor_base``.
        self._tensor = None
        return self

    @property
    def handle(self) -> int:
        """Address of this span in the calling PE's address space.

        Raises:
            IshmemStateError: If the underlying allocation has been freed. The
                address would dangle, so a closed handle refuses to produce one
                rather than let it reach a kernel or a native call.
        """
        _require_active(self)
        return self._ptr

    @property
    def ptr(self) -> int:
        """Alias for :attr:`handle`, matching Intel SHMEM's pointer naming."""
        return self.handle

    @property
    def size(self) -> int:
        """Size of this span in bytes, or zero once it has been freed."""
        return 0 if self.freed else self._size

    @property
    def kind(self) -> BufferKind:
        """Which :class:`~ishmem4py.BufferKind` of handle this is."""
        return self._kind

    @property
    def memory_resource(self):
        """The :class:`~ishmem4py.IshmemMemoryResource` this span came from.

        ``None`` for a buffer built by :meth:`from_handle` without one.
        """
        return self._mr

    @property
    def owner(self) -> Buffer | None:
        """The allocation this span borrows storage from.

        ``None`` when this buffer owns its own storage. A view or a peer window
        reports the allocation it came from. See
        :attr:`base` for the same relation resolved to a buffer in every case.
        """
        return self._owner

    @property
    def base(self) -> Buffer:
        """The owning allocation this span belongs to, or ``self`` if it is one.

        :attr:`owner` with ``self`` substituted for ``None``, so that
        ``buf.base`` always names the allocation whose lifetime governs this
        handle.
        """
        return self if self._owner is None else self._owner

    @property
    def device_id(self) -> int:
        """XPU device ordinal this memory lives on.

        Taken from the buffer's :attr:`memory_resource`, falling back to the
        device :func:`~ishmem4py.init` selected when there is none.
        """
        if self._mr is None:
            return _selected_device_id()
        return self._mr.device_id

    @property
    def is_device_accessible(self) -> bool:
        """Always ``True``. The symmetric heap exists to be read by kernels."""
        return True

    @property
    def is_host_accessible(self) -> bool:
        """``True`` when this buffer's address can be dereferenced on the host.

        Follows the heap's :attr:`IshmemMemoryResource.is_host_accessible
        <ishmem4py.IshmemMemoryResource.is_host_accessible>` — that is,
        ``ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP``. Two cases answer ``False``
        without asking: a :attr:`~ishmem4py.BufferKind.PEER` window, whose
        address is mapped for device kernels only, and a buffer with no
        :attr:`memory_resource`, which has no heap to answer for it.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized.
            RuntimeError: If the native queue bridge is unavailable.
        """
        if self._kind is BufferKind.PEER or self._mr is None:
            return False
        return self._mr.is_host_accessible

    @property
    def is_managed(self) -> bool:
        """Always ``False``. The symmetric heap is never shared USM."""
        return False

    @property
    def is_mapped(self) -> bool:
        """``True`` for a peer window, which is a mapping of a peer's storage."""
        return self._kind is BufferKind.PEER

    @property
    def freed(self) -> bool:
        """``True`` once the underlying allocation has been released."""
        if self._owner is not None:
            return self._owner.freed
        return self._freed

    def _mark_freed(self) -> None:
        self._freed = True
        # Drop the canonical tensor with the storage it names. Holding it any
        # longer would keep a tensor over released memory reachable, and would
        # pin this buffer's DLPack export for the life of the process.
        self._tensor = None

    def _release(self) -> None:
        """Release this allocation's storage and close every handle onto it.

        Assumes the caller has already established that this is a live
        :attr:`~ishmem4py.BufferKind.SYMMETRIC` allocation.
        """
        from .memory import _detach_tensor

        _detach_tensor(self)
        if self._mr is not None:
            self._mr.deallocate(self._ptr, self._size)
        _unregister_allocation(self)
        self._mark_freed()

    def view(self, offset: int = 0, size: int | None = None) -> Buffer:
        """Return a handle to a sub-range of this buffer, without copying.

        The view borrows this buffer's storage: it does not need to be freed,
        and it stops being usable when the underlying allocation is. A view of a
        :attr:`~ishmem4py.BufferKind.PEER` window is itself a peer window.

        Args:
            offset: Byte offset into this buffer where the view starts.
            size: Length of the view in bytes. ``None`` runs to the end.

        Returns:
            Buffer: The sub-range.

        Raises:
            IshmemStateError: If the underlying allocation has been freed.
            ValueError: If ``offset`` is negative or the span extends past the
                end of this buffer.
        """
        _require_active(self)
        length = _normalize_span(self, size=size, offset=offset)
        kind = BufferKind.PEER if self._kind is BufferKind.PEER else BufferKind.LOCAL
        return Buffer.from_handle(self._ptr + offset, length, self._mr, self.base, kind=kind)

    def __getitem__(self, key) -> Buffer:
        """Return ``self.view(...)`` for a contiguous byte slice."""
        if not isinstance(key, slice):
            raise TypeError(
                "Buffer supports slicing only; use view(offset, size) for a single span"
            )
        start, stop, step = key.indices(self._size)
        if step != 1:
            raise ValueError("Buffer slices must be contiguous, so the step must be 1")
        return self.view(start, max(0, stop - start))

    def peer(self, pe: int) -> Buffer | None:
        """Return a directly addressable window onto ``pe``'s copy of this span.

        See :func:`~ishmem4py.get_peer_buffer`, which this forwards to.

        Args:
            pe: PE whose copy of this allocation should be addressed.

        Returns:
            Buffer | None: A :attr:`~ishmem4py.BufferKind.PEER` buffer, or
            ``None`` when ``pe`` is not directly addressable from this PE.
        """
        from .memory import get_peer_buffer

        return get_peer_buffer(self, pe)

    def as_tensor(self, shape=None, dtype=None):
        """View this buffer's storage as a ``torch.Tensor``, without copying.

        The inverse of :func:`~ishmem4py.torch.buffer_of`. The tensor aliases the
        symmetric memory rather than owning it, so it dangles if the allocation
        is freed while the tensor is still in use.

        Args:
            shape: Tensor shape, as an ``int`` or an iterable of ``int``.
                ``None`` gives a one-dimensional tensor spanning the buffer.
            dtype: Element type. Defaults to ``torch.get_default_dtype()``.

        Returns:
            torch.Tensor: An XPU tensor over this buffer's storage.

        Raises:
            IshmemStateError: If the underlying allocation has been freed.
            RuntimeError: If PyTorch is not installed.
            ValueError: If ``shape`` and ``dtype`` need more bytes than the
                buffer holds, or the buffer does not hold a whole number of
                elements.
        """
        from .torch import _tensor_from_buffer

        return _tensor_from_buffer(self, shape=shape, dtype=dtype)

    def read(self, size: int | None = None, *, offset: int = 0, pe: int | None = None) -> bytes:
        """Fetch bytes from this buffer into a new ``bytes`` object.

        Args:
            size: Number of bytes to read. ``None`` reads from ``offset`` to
                the end of the buffer.
            offset: Byte offset into this buffer to read from.
            pe: PE to read from. Defaults to the calling PE, which makes this a
                local read; pass a peer rank to fetch remote data.

        Returns:
            bytes: The bytes that were read.

        Note:
            A :attr:`~ishmem4py.BufferKind.PEER` window cannot be read from the
            host: its :attr:`ptr` is addressable from device kernels, but it is
            not a symmetric operand. Read the local allocation the window came
            from, naming the peer explicitly with ``pe``.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized, or the
                underlying allocation has already been freed.
            ValueError: If ``offset`` is negative, the requested span extends
                past the end of the buffer, or this is a peer window.
        """
        from .init_fini import my_pe
        from .rma import get

        _require_active(self)
        _require_symmetric_operand(self, "read")
        length = _normalize_span(self, size=size, offset=offset)
        dst = bytearray(length)
        get(
            dst,
            self,
            pe=my_pe() if pe is None else pe,
            size=length,
            dest_offset=0,
            src_offset=offset,
        )
        return bytes(dst)

    def write(self, data, *, offset: int = 0, pe: int | None = None) -> int:
        """Store bytes from a Python buffer into this buffer.

        Args:
            data: Any contiguous buffer to copy from — ``bytes``,
                ``bytearray``, ``memoryview``, another :class:`Buffer`, or a
                symmetric tensor.
            offset: Byte offset into this buffer to write at.
            pe: PE to write to. Defaults to the calling PE, which makes this a
                local write; pass a peer rank to push data remotely.

        Returns:
            int: The number of bytes written.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized, or the
                underlying allocation has already been freed.
            ValueError: If ``offset`` is negative, ``data`` extends past the end
                of the buffer, or this is a peer window.

        Note:
            A :attr:`~ishmem4py.BufferKind.PEER` window cannot be written from
            the host: its :attr:`ptr` is addressable from device kernels, but it
            is not a symmetric operand. Write the local allocation the window
            came from, naming the peer explicitly with ``pe``.
        """
        from .init_fini import my_pe
        from .rma import put

        _require_active(self)
        _require_symmetric_operand(self, "written")
        return put(self, data, pe=my_pe() if pe is None else pe, dest_offset=offset)

    def copy_to(self, dst: Buffer | None = None, *, pe: int | None = None, queue=None) -> Buffer:
        """Copy this buffer's contents into ``dst``, without going through the host.

        ``pe`` says whose copy of ``dst`` to write into, and defaults to the
        calling PE.

        Args:
            dst: Destination buffer. Must be at least :attr:`size` bytes.
                ``None`` allocates one from this buffer's
                :attr:`memory_resource` — which is **collective**, so every PE
                must reach that call together; pass an existing ``dst`` if that
                is not what you want.
            pe: PE whose copy of ``dst`` to write into. Defaults to the calling
                PE, which makes this a local copy.
            queue: Optional ``torch.xpu.Stream`` or
                :class:`~ishmem4py.Queue`. When given, the copy is enqueued
                rather than issued on the host.

        Returns:
            Buffer: ``dst``, or the buffer that was allocated for it.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized, or either
                buffer has been freed.
            ValueError: If ``dst`` is too small, or either side is a peer window.
        """
        from .init_fini import my_pe
        from .rma import put

        _require_active(self)
        _require_symmetric_operand(self, "used as a copy source")
        if dst is None:
            if self._mr is None:
                raise ValueError(
                    "copy_to() cannot allocate a destination for a buffer with no memory resource; "
                    "pass dst= explicitly"
                )
            dst = self._mr.allocate(self._size)
        _require_active(dst)
        _require_symmetric_operand(dst, "used as a copy destination")
        if dst.size < self.size:
            raise ValueError(
                f"destination holds {dst.size} bytes, which cannot take this buffer's {self.size}"
            )
        put(dst, self, pe=my_pe() if pe is None else pe, size=self.size, queue=queue)
        return dst

    def copy_from(self, src: Buffer, *, pe: int | None = None, queue=None) -> None:
        """Copy ``src``'s contents into this buffer, without going through the host.

        The mirror of :meth:`copy_to`, and the direction that reads remotely:
        ``pe`` names whose copy of ``src`` to pull from.

        Args:
            src: Source buffer. Must be no larger than :attr:`size`.
            pe: PE whose copy of ``src`` to read. Defaults to the calling PE.
            queue: Optional ``torch.xpu.Stream`` or
                :class:`~ishmem4py.Queue`. When given, the copy is enqueued
                rather than issued on the host.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized, or either
                buffer has been freed.
            ValueError: If ``src`` is too large, or either side is a peer window.
        """
        from .init_fini import my_pe
        from .rma import get

        _require_active(self)
        _require_symmetric_operand(self, "used as a copy destination")
        _require_active(src)
        _require_symmetric_operand(src, "used as a copy source")
        if src.size > self.size:
            raise ValueError(
                f"source holds {src.size} bytes, which does not fit this buffer's {self.size}"
            )
        get(self, src, pe=my_pe() if pe is None else pe, size=src.size, queue=queue)

    def fill(self, value, *, pe: int | None = None) -> None:
        """Fill this buffer with a repeating byte pattern.

        The pattern is built on the host and written with a single
        :func:`~ishmem4py.put`, so there is no queue to order it against.

        Args:
            value: An ``int`` in ``range(256)``, or a contiguous byte pattern
                that divides this buffer's :attr:`size` evenly.
            pe: PE whose copy of this buffer to fill. Defaults to the calling PE.

        Raises:
            IshmemStateError: If Intel SHMEM is not initialized, or the
                underlying allocation has been freed.
            ValueError: If ``value`` is out of range, empty, or does not tile
                this buffer exactly, or this is a peer window.
        """
        _require_active(self)
        _require_symmetric_operand(self, "filled")
        if isinstance(value, int):
            if not 0 <= value <= 255:
                raise ValueError("an integer fill value must be a byte in range(256)")
            pattern = bytes((value,))
        else:
            pattern = bytes(_ensure_contiguous_memoryview(value, writable=False))
            if not pattern:
                raise ValueError("a fill pattern must not be empty")

        length = self.size
        if length % len(pattern):
            raise ValueError(
                f"a {len(pattern)}-byte pattern does not tile a {length}-byte buffer exactly"
            )
        if length:
            self.write(pattern * (length // len(pattern)), pe=pe)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """Export this buffer to a DLPack consumer, without copying.

        The buffer is described as a one-dimensional ``uint8`` array on its
        :attr:`device_id`, which the consumer reinterprets:

        .. code-block:: python

           tensor = torch.utils.dlpack.from_dlpack(buf).view(torch.float32)

        Args:
            stream: Accepted and ignored. Intel SHMEM completion is host-driven,
                so order device work with :func:`~ishmem4py.quiet` and the
                framework's own stream APIs rather than through DLPack.
            max_version: Accepted and ignored; this exporter always produces an
                unversioned ``dltensor`` capsule, which consumers must accept as
                the fallback.
            dl_device: Must be ``None`` or this buffer's own device; symmetric
                memory cannot be exported onto a different one.
            copy: Must be ``None`` or ``False``. Exporting is always a view.

        Returns:
            A ``dltensor`` ``PyCapsule``.

        Raises:
            IshmemStateError: If the underlying allocation has been freed.
            BufferError: If ``dl_device`` or ``copy`` ask for something this
                exporter cannot do.
        """
        from ._dlpack import DLPACK_DEVICE_ONEAPI, export_buffer

        _require_active(self)
        if copy:
            raise BufferError(
                "ishmem4py exports symmetric memory as a view; copy=True is unsupported"
            )
        if dl_device is not None and tuple(dl_device) != (DLPACK_DEVICE_ONEAPI, self.device_id):
            raise BufferError(
                f"symmetric memory lives on oneAPI device {self.device_id} and cannot be exported "
                f"to {tuple(dl_device)}"
            )
        return export_buffer(self)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Return the DLPack ``(device_type, device_id)`` for this buffer.

        Returns:
            tuple[int, int]: ``kDLOneAPI`` (14) and the XPU ordinal.

        Raises:
            IshmemStateError: If the underlying allocation has been freed.
        """
        from ._dlpack import DLPACK_DEVICE_ONEAPI

        _require_active(self)
        return (DLPACK_DEVICE_ONEAPI, self.device_id)

    def close(self, queue=None) -> None:
        """Release this buffer's allocation if it owns one.

        A no-op for views and peer windows, which borrow their storage, and for
        an allocation that is already freed. This is what ``with`` blocks call,
        and it is equivalent to :func:`~ishmem4py.free` for a
        :attr:`~ishmem4py.BufferKind.SYMMETRIC` buffer.

        Collective, like every symmetric release: every PE must close the same
        allocations in the same order. ``ishmem4py`` never releases storage
        from the buffer's finalizer, because a free that ran on one PE and not
        another would hang the job.

        Args:
            queue: Accepted and ignored. Symmetric release is a collective host
                operation and is not ordered against a queue.
        """
        if self._kind is not BufferKind.SYMMETRIC or self.freed:
            return
        _require_initialized()
        self._release()

    def __enter__(self) -> Buffer:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __len__(self) -> int:
        return self.size

    def __int__(self) -> int:
        return self.handle

    def __repr__(self) -> str:
        state = "freed" if self.freed else "active"
        fields = [f"handle=0x{self._ptr:x}", f"size={self._size}", f"kind={self._kind.name}"]
        fields.append(f"state={state}")
        return f"Buffer({', '.join(fields)})"


#: Sentinel :class:`Team` denoting an invalid or nonexistent team. Team
#: routines return this rather than raising when a team does not exist.
TEAM_INVALID = Team(-1, "TEAM_INVALID")
#: Team containing every PE in the job. Used whenever ``team`` is ``None``.
TEAM_WORLD = Team(0, "TEAM_WORLD")
#: Team containing the PEs that share a physical node with the calling PE.
TEAM_SHARED = Team(1, "TEAM_SHARED")


_initialized = False
_finalized = False
_init_device_id: int | None = None

#: Live symmetric allocations, keyed by base address. Symmetric tensors land
#: here too, so that leak reporting and pointer lookups see one set of
#: allocations rather than one per allocation route.
_live_allocations: dict[int, Buffer] = {}


def _register_allocation(buf: Buffer) -> None:
    # A zero-byte allocation may come back as NULL, and several of them would
    # collide on the same key. They own nothing, so leave them untracked.
    if buf._ptr:
        _live_allocations[buf._ptr] = buf


def _unregister_allocation(buf: Buffer) -> None:
    # The raw address, so that this works either side of ``_mark_freed``.
    # A resource-less wrapper may share the address without owning the entry.
    if _live_allocations.get(buf._ptr) is buf:
        del _live_allocations[buf._ptr]


def _find_allocation(ptr: int, size: int = 0) -> Buffer | None:
    """Return the live allocation containing ``[ptr, ptr + size)``, if any."""
    for allocation in _live_allocations.values():
        start = allocation._ptr
        end = start + allocation._size
        if start <= ptr <= end and ptr + size <= end:
            return allocation
    return None


def _selected_device_id() -> int:
    """Visible XPU ordinal selected at initialization for this PE's heap."""
    _require_initialized()
    assert _init_device_id is not None
    return _init_device_id


def _require_initialized() -> None:
    if not _initialized:
        raise IshmemStateError("Intel SHMEM is not initialized")


def _set_initialized(device_id: int) -> None:
    global _initialized, _init_device_id
    _initialized = True
    _init_device_id = device_id


def _set_finalized() -> None:
    global _initialized, _finalized
    _initialized = False
    _finalized = True


def _get_init_status() -> InitStatus:
    if _initialized:
        return InitStatus.INITIALIZED
    if _finalized:
        return InitStatus.FINALIZED
    return InitStatus.UNINITIALIZED


def _check_can_init() -> None:
    if _initialized:
        raise IshmemStateError("Intel SHMEM is already initialized")
    if _finalized:
        raise IshmemStateError(
            "Intel SHMEM has already been finalized in this process and cannot be reinitialized"
        )


def _check_can_finalize() -> None:
    if not _initialized:
        raise IshmemStateError("Intel SHMEM is not initialized")
    leaked_ptrs = [f"0x{ptr:x}" for ptr in sorted(_live_allocations)]
    if leaked_ptrs:
        leaked = ", ".join(leaked_ptrs)
        raise IshmemStateError(
            f"cannot finalize while symmetric allocations are still live; free them first: {leaked}"
        )


def _require_active(buf: Buffer) -> None:
    if not isinstance(buf, Buffer):
        raise TypeError("expected a Buffer instance")
    if buf.freed:
        raise IshmemStateError("symmetric allocation has already been freed")


def _require_symmetric_operand(buf: Buffer, verb: str) -> None:
    """Reject a peer window where RMA or a collective needs a symmetric operand.

    A window's address is directly addressable from device kernels, but it is
    not part of the calling PE's symmetric heap, so it cannot serve as a
    symmetric operand. A window no longer records which PE it
    points at either, so there is nothing to reissue the transfer against.
    """
    if buf.kind is BufferKind.PEER:
        raise ValueError(
            f"a peer window is not a local symmetric operand and cannot be {verb}; "
            "use the local allocation it came from and, for RMA, name the peer with pe="
        )


def _normalize_span(obj, *, size: int | None, offset: int) -> int:
    if offset < 0:
        raise ValueError("offset must be >= 0")

    available = obj.size - offset
    if available < 0:
        raise ValueError("offset is past the end of the object")

    if size is None:
        return available
    if size < 0:
        raise ValueError("size must be >= 0")
    if size > available:
        raise ValueError("requested size extends past the end of the object")
    return size


def _ensure_contiguous_memoryview(obj, *, writable: bool):
    mv = memoryview(obj)
    if not mv.contiguous:
        raise ValueError("buffer must be contiguous")
    if writable and mv.readonly:
        raise ValueError("destination buffer must be writable")
    return mv


@dataclass(frozen=True)
class _PointerInfo:
    ptr: int
    size: int
    keepalive: object


def _pointer_from_local_buffer(
    obj, *, writable: bool, offset: int = 0, allow_copy: bool = True
) -> _PointerInfo:
    if isinstance(obj, Buffer):
        _require_active(obj)
        size = _normalize_span(obj, size=None, offset=offset)
        return _PointerInfo(ptr=obj.ptr + offset, size=size, keepalive=obj)

    # Only the import is guarded: a tensor that cannot be used as it stands --
    # strided, or not writable -- must report why rather than fall through to
    # the memoryview path, which would fail on device memory for another reason.
    try:
        from . import torch as _ishmem_torch
    except Exception:
        _ishmem_torch = None
    if _ishmem_torch is not None:
        tensor_info = _ishmem_torch._pointer_from_tensor(obj, writable=writable, offset=offset)
        if tensor_info is not None:
            return tensor_info

    mv = _ensure_contiguous_memoryview(obj, writable=writable)

    if offset < 0:
        raise ValueError("offset must be >= 0")
    if offset > mv.nbytes:
        raise ValueError("offset is past the end of the buffer")

    if mv.readonly:
        if writable:
            raise ValueError("destination buffer must be writable")
        if not allow_copy:
            # The caller can retain obj, but cannot retain our internal copy
            # after the submitting function returns.
            raise TypeError(
                "queued RMA cannot use a read-only Python buffer that requires a temporary copy"
            )
        copied = (ctypes.c_char * mv.nbytes).from_buffer_copy(mv)
        return _PointerInfo(
            ptr=ctypes.addressof(copied) + offset, size=mv.nbytes - offset, keepalive=copied
        )

    raw = (ctypes.c_char * mv.nbytes).from_buffer(mv)
    return _PointerInfo(
        ptr=ctypes.addressof(raw) + offset, size=mv.nbytes - offset, keepalive=(mv, raw)
    )


def _symmetric_target(obj):
    if isinstance(obj, Buffer):
        _require_active(obj)
        _require_symmetric_operand(obj, "used as a symmetric operand")
        return obj

    try:
        from . import torch as _ishmem_torch
    except Exception:
        _ishmem_torch = None
    if _ishmem_torch is not None:
        target = _ishmem_torch._symmetric_tensor_target(obj)
        if target is not None:
            # A tensor still names its allocation after that allocation is
            # freed, so the resolved target is checked like a Buffer argument.
            _require_active(target)
            _require_symmetric_operand(target, "used as a symmetric operand")
            return target

    raise TypeError("expected a Buffer instance or a live ishmem4py symmetric tensor")


def _check_status(status: int | None, opname: str) -> None:
    if status not in (0, None):
        raise IshmemError(f"{opname} failed with status {status}")


def _normalize_team(team: Team | int | None) -> int:
    if team is None:
        return TEAM_WORLD.handle
    if isinstance(team, Team):
        return team.handle
    return int(team)


def _normalize_dtype(dtype) -> _DTypeInfo:
    if isinstance(dtype, _DTypeInfo):
        return dtype
    if dtype in _CTYPE_ALIASES:
        return _DTYPES[_CTYPE_ALIASES[dtype]]

    if isinstance(dtype, str):
        alias = dtype.strip()
        if alias.startswith("="):
            alias = alias[1:]
        normalized = _DTYPE_ALIASES.get(alias, _DTYPE_ALIASES.get(alias.lower()))
        if normalized is not None:
            return _DTYPES[normalized]

    raise TypeError("unsupported dtype; use one of int32, int64, uint32, uint64, float32, float64")


def _require_reduction_dtype(op: str, dtype) -> _DTypeInfo:
    normalized_op = op.strip().lower()
    if normalized_op not in _REDUCTION_CODES:
        supported = ", ".join(sorted(_REDUCTION_CODES))
        raise ValueError(f"unsupported reduction op {op!r}; supported ops: {supported}")

    info = _normalize_dtype(dtype)
    allowed = _REDUCTION_DTYPES[normalized_op]
    if info.name not in allowed:
        supported = ", ".join(sorted(allowed))
        raise TypeError(
            f"reduction {normalized_op!r} does not support dtype {info.name}; "
            f"supported dtypes: {supported}"
        )
    return info


def _normalize_reduction_op(op: str) -> int:
    return _REDUCTION_CODES[op.strip().lower()]


def _dtype_element_count(
    src: Buffer, dest: Buffer, dtype, count: int | None
) -> tuple[_DTypeInfo, int]:
    info = _normalize_dtype(dtype)
    available = min(src.size, dest.size) // info.itemsize
    if count is None:
        return info, available
    if count < 0:
        raise ValueError("count must be >= 0")
    if count > available:
        raise ValueError("count exceeds the available symmetric storage")
    return info, count
