# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Optional Torch/XPU interoperability helpers for ``ishmem4py``.

A symmetric tensor is just a view over an ordinary symmetric
:class:`~ishmem4py.Buffer`: :func:`tensor` allocates a buffer and adopts its
storage through DLPack, :func:`buffer_of` goes back the other way, and
:meth:`Buffer.as_tensor <ishmem4py.Buffer.as_tensor>` goes forward again. None
of those copy, and all of them name the same allocation, so a tensor can be
passed anywhere a symmetric ``Buffer`` is accepted and released with the same
:func:`~ishmem4py.free`.

These helpers require PyTorch with XPU support, and raise ``RuntimeError`` if it
is missing. They are re-exported from the top level (``ishmem4py.tensor``) and
imported lazily, so ``import ishmem4py`` never pulls in PyTorch on its own.
"""

from __future__ import annotations

from collections.abc import Iterable

from ._common import (
    Buffer,
    IshmemStateError,
    _find_allocation,
    _PointerInfo,
    _require_active,
    _require_initialized,
    _selected_device_id,
)

try:
    import torch as _torch
except Exception:
    _torch = None

__all__ = [
    "buffer_of",
    "free_tensor",
    "is_symmetric_tensor",
    "tensor",
    "tensor_base",
]


def _require_torch() -> None:
    if _torch is None:
        raise RuntimeError("Torch/XPU interop requires PyTorch to be installed")


def _normalize_shape(size) -> tuple[int, ...]:
    if isinstance(size, int):
        return (int(size),)
    if isinstance(size, Iterable):
        return tuple(int(dim) for dim in size)
    raise TypeError("size must be an int or an iterable of ints")


def _tensor_nbytes(tensor: _torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _assert_contiguous_tensor(tensor: _torch.Tensor) -> None:
    if tensor.numel() != 0 and not tensor.is_contiguous():
        raise ValueError("tensor must be contiguous")


def _shape_nbytes(shape: tuple[int, ...], dtype) -> int:
    count = 1
    for dim in shape:
        if dim < 0:
            raise ValueError("tensor dimensions must be >= 0")
        count *= dim
    return count * _torch.empty((), dtype=dtype).element_size()


def _tensor_from_buffer(buf: Buffer, *, shape=None, dtype=None) -> _torch.Tensor:
    """Adopt ``buf``'s storage as a tensor. Backs :meth:`Buffer.as_tensor`."""
    _require_torch()
    _require_active(buf)
    if dtype is None:
        dtype = _torch.get_default_dtype()
    itemsize = _torch.empty((), dtype=dtype).element_size()

    # Checked for either shape, since the buffer is reinterpreted whole below.
    if buf.size % itemsize:
        raise ValueError(
            f"a {buf.size}-byte buffer does not hold a whole number of {dtype} elements"
        )

    if shape is None:
        shape = (buf.size // itemsize,)
    else:
        shape = _normalize_shape(shape)
        needed = _shape_nbytes(shape, dtype)
        if needed > buf.size:
            raise ValueError(
                f"a tensor of shape {shape} and dtype {dtype} needs {needed} bytes, but the "
                f"buffer holds {buf.size}"
            )

    if buf.size == 0:
        return _torch.empty(shape, dtype=dtype, device=_torch.device("xpu", buf.device_id))

    # DLPack hands back a 1-D uint8 tensor over the whole buffer; reinterpret it.
    # DLPack provides tensor interoperability without a PyTorch C++ extension.
    flat = _torch.utils.dlpack.from_dlpack(buf)
    return flat.view(dtype)[: _shape_nbytes(shape, dtype) // itemsize].view(shape)


def _buffer_from_tensor(obj) -> Buffer | None:
    """Resolve a symmetric tensor to the :class:`~ishmem4py.Buffer` behind it.

    Returns ``None`` for anything that is not a tensor over live symmetric
    memory. A tensor covering only part of an allocation resolves to a view.
    """
    if _torch is None or not isinstance(obj, _torch.Tensor):
        return None

    # The attached buffer records ownership, but in-place tensor operations can
    # change the current span or replace its storage entirely.
    direct = getattr(obj, "_ishmem_buffer", None)
    if isinstance(direct, Buffer) and direct.freed:
        return None

    _assert_contiguous_tensor(obj)
    ptr = int(obj.data_ptr())
    nbytes = _tensor_nbytes(obj)
    # Empty allocations have no tensor address to look up in the registry.
    if (
        isinstance(direct, Buffer)
        and nbytes == direct.size
        and (ptr == direct.ptr or (nbytes == 0 and ptr == 0))
    ):
        return direct
    if not ptr:
        return None
    allocation = _find_allocation(ptr, nbytes)
    if allocation is None:
        return None
    if ptr == allocation.ptr and nbytes == allocation.size:
        return allocation
    return allocation.view(ptr - allocation.ptr, nbytes)


def _pointer_from_tensor(tensor, *, writable: bool, offset: int = 0) -> _PointerInfo | None:
    if _torch is None or not isinstance(tensor, _torch.Tensor):
        return None
    _assert_contiguous_tensor(tensor)
    size_bytes = _tensor_nbytes(tensor)
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if offset > size_bytes:
        raise ValueError("offset is past the end of the tensor")
    if writable and not tensor.is_leaf and tensor.requires_grad:
        raise ValueError("destination tensor must be writable")
    return _PointerInfo(
        ptr=int(tensor.data_ptr()) + offset, size=size_bytes - offset, keepalive=tensor
    )


def _symmetric_tensor_target(obj) -> Buffer | None:
    return _buffer_from_tensor(obj)


def _detach_tensor(buf: Buffer) -> None:
    """Empty the symmetric tensor ``buf`` backs, if it was made to back one.

    Called just before the storage is released, so that the tensor that named
    the allocation cannot be read or written through afterwards: ``set_()``
    repoints it at an empty storage, leaving a zero-element tensor with a null
    ``data_ptr()``. ``no_grad`` is needed because the tensor is a view, and an
    autograd-tracked one refuses to be repointed otherwise.
    """
    tensor = buf._tensor
    if tensor is None or _torch is None:
        return
    with _torch.no_grad():
        tensor.set_()


def tensor(
    size,
    *,
    dtype=None,
    requires_grad: bool = False,
):
    """Allocate a symmetric XPU tensor from the Intel SHMEM heap.

    The symmetric-heap counterpart to :func:`~ishmem4py.buffer`, and collective
    in exactly the same way: every PE must call it the same number of times, in
    the same order, with the same shape and dtype. The result is an ordinary
    ``torch.Tensor`` usable with torch operations, and also accepted directly
    by :func:`~ishmem4py.put`, :func:`~ishmem4py.get`, and the collectives.

    Storage is allocated on the device selected by :func:`~ishmem4py.init`.
    Changing PyTorch's current device does not change the symmetric heap's
    device, and this function preserves the caller's current device.

    The tensor is a view over a symmetric :class:`~ishmem4py.Buffer`, which
    :func:`buffer_of` will hand back. Release it with :func:`~ishmem4py.free`
    before :func:`~ishmem4py.finalize`; freeing empties the tensor in place —
    zero elements, null ``data_ptr()`` — so that it cannot be used against
    released memory. Views the caller has taken of it are left dangling, and
    must not be used after the free.

    Args:
        size: Tensor shape, as an ``int`` or an iterable of ``int``.
        dtype: Element type. Defaults to ``torch.get_default_dtype()``.
        requires_grad: When ``True``, mark the resulting tensor as requiring
            gradients. Requires a floating-point or complex dtype.

    Returns:
        torch.Tensor: A tensor whose storage lives in the symmetric heap.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        RuntimeError: If PyTorch is not installed.
        TypeError: If ``size`` is not an int or iterable of ints.
        ValueError: If a tensor dimension is negative, or ``requires_grad``
            is requested for a dtype that cannot require gradients.

    Example:
        .. code-block:: python

           src = ishmem.tensor((4,), dtype=torch.float32)
           src.fill_(7.0)
           stream = torch.xpu.current_stream()
           ishmem.put(dst, src, pe=peer, queue=stream)
           ishmem.quiet(queue=stream)
           stream.synchronize()
    """
    from .memory import buffer as _buffer

    _require_initialized()
    _require_torch()
    shape = _normalize_shape(size)
    if dtype is None:
        dtype = _torch.get_default_dtype()
    nbytes = _shape_nbytes(shape, dtype)
    if requires_grad and not (dtype.is_floating_point or dtype.is_complex):
        raise ValueError("requires_grad=True requires a floating-point or complex dtype")

    with _torch.xpu.device(_selected_device_id()):
        buf = _buffer(nbytes)
        try:
            result = _tensor_from_buffer(buf, shape=shape, dtype=dtype)
            buf._tensor = result
            result._ishmem_buffer = buf  # type: ignore[attr-defined]
            if requires_grad:
                result.requires_grad_(True)
        except Exception:
            buf._release()
            raise

    return result


def buffer_of(tensor) -> Buffer:
    """Return the symmetric :class:`~ishmem4py.Buffer` backing ``tensor``.

    The inverse of :meth:`Buffer.as_tensor <ishmem4py.Buffer.as_tensor>`, and
    the way to reach buffer operations — :meth:`~ishmem4py.Buffer.peer`,
    :meth:`~ishmem4py.Buffer.view`, :meth:`~ishmem4py.Buffer.read` — from a
    tensor. A tensor covering only part of an allocation resolves to a
    :attr:`~ishmem4py.BufferKind.LOCAL` view of the right span, so slices work.

    Args:
        tensor: A symmetric tensor, or a view of one.

    Returns:
        Buffer: The buffer covering exactly this tensor's storage.

    Raises:
        IshmemStateError: If ``tensor`` is not backed by live symmetric memory.
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
        ValueError: If ``tensor`` is not contiguous, and so does not name a
            single span of symmetric memory.

    Example:
        .. code-block:: python

           window = ishmem.buffer_of(t).peer(pe=1)
    """
    _require_torch()
    if not isinstance(tensor, _torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    buf = _buffer_from_tensor(tensor)
    if buf is None:
        raise IshmemStateError("tensor is not backed by ishmem4py symmetric memory")
    return buf


def tensor_base(tensor):
    """Return the base symmetric allocation backing ``tensor``.

    Views and slices of a symmetric tensor share its allocation. This resolves
    such a tensor back to the tensor :func:`tensor` returned.

    Args:
        tensor: Any ``torch.Tensor``.

    Returns:
        torch.Tensor: The base symmetric allocation, or ``tensor`` itself if it
        is not backed by symmetric memory.

    Raises:
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
    """
    if _torch is None or not isinstance(tensor, _torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    buf = _buffer_from_tensor(tensor)
    if buf is None:
        return tensor
    canonical = buf.base._tensor
    return tensor if canonical is None else canonical


def is_symmetric_tensor(tensor) -> bool:
    """Return ``True`` when ``tensor`` references live symmetric memory.

    Useful for routing a tensor to symmetric or ordinary handling without
    tracking its origin. Never raises: anything that is not a symmetric tensor,
    including non-tensors, simply reports ``False``.

    Args:
        tensor: Object to test.

    Returns:
        bool: ``True`` if ``tensor`` is backed by a live symmetric allocation.
    """
    buf = _buffer_from_tensor(tensor)
    return buf is not None and not buf.freed


def free_tensor(tensor) -> None:
    """Alias for :func:`~ishmem4py.free`, kept for symmetry with :func:`tensor`.

    Args:
        tensor: A symmetric tensor, or a view of one.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, if ``tensor`` is
            not backed by symmetric memory, or if it has already been freed.
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
    """
    from .memory import free

    free(tensor)
