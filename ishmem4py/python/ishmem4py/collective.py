# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Host-side collective operations over symmetric allocations.

Every routine here takes its operands as symmetric objects: a
:class:`~ishmem4py.Buffer` from :func:`~ishmem4py.buffer`, a view of one, or a
symmetric tensor from :func:`~ishmem4py.torch.tensor`.
"""

from __future__ import annotations

import ctypes

from ._common import (
    TEAM_WORLD,
    Buffer,
    IshmemError,
    _check_status,
    _dtype_element_count,
    _normalize_reduction_op,
    _normalize_span,
    _normalize_team,
    _require_active,
    _require_initialized,
    _require_reduction_dtype,
    _symmetric_target,
)
from ._lib import RUNTIME
from .rma import quiet
from .teams import team_my_pe, team_n_pes, team_sync

__all__ = [
    "alltoall",
    "barrier",
    "barrier_all",
    "broadcast",
    "collect",
    "fcollect",
    "reduce",
    "reducescatter",
    "sync",
    "sync_all",
]


def _collective_span(
    dest: Buffer,
    src: Buffer,
    *,
    size: int | None,
    dest_offset: int,
    src_offset: int,
) -> tuple[int, int, int]:
    _require_active(dest)
    _require_active(src)
    dest_size = _normalize_span(dest, size=None, offset=dest_offset)
    src_size = _normalize_span(src, size=None, offset=src_offset)
    nbytes = min(dest_size, src_size) if size is None else size
    if nbytes < 0:
        raise ValueError("size must be >= 0")
    if nbytes > dest_size:
        raise ValueError("size extends past the destination symmetric object")
    if nbytes > src_size:
        raise ValueError("size extends past the source symmetric object")
    return dest_size, src_size, nbytes


def barrier_all() -> None:
    """Block until all PEs in :data:`~ishmem4py.TEAM_WORLD` arrive.

    Also completes outstanding RMA operations before returning, which is what
    distinguishes it from :func:`sync_all`.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    RUNTIME.ishmem4py_barrier_all()


def sync_all() -> None:
    """Synchronize all PEs in :data:`~ishmem4py.TEAM_WORLD`.

    A pure rendezvous: unlike :func:`barrier_all` it does not complete
    outstanding RMA operations, so pair it with :func:`~ishmem4py.quiet` when
    the data must also be visible.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    RUNTIME.ishmem4py_sync_all()


def sync(team=None) -> None:
    """Synchronize all PEs in ``team``.

    Args:
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        IshmemError: If the underlying team synchronization fails.
    """
    team_sync(team)


def barrier(team=None) -> None:
    """Block until all PEs in ``team`` arrive.

    Completes outstanding RMA operations before synchronizing the team.
    Dispatches to :func:`barrier_all` for :data:`~ishmem4py.TEAM_WORLD`, and to
    :func:`~ishmem4py.quiet` followed by :func:`~ishmem4py.team_sync` otherwise.

    Args:
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        IshmemError: If the underlying team synchronization fails.
    """
    if team is None or _normalize_team(team) == TEAM_WORLD.handle:
        barrier_all()
        return
    quiet()
    team_sync(team)


def broadcast(
    dest: Buffer,
    src: Buffer,
    *,
    root: int,
    team=None,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
) -> int:
    """Broadcast ``src`` from ``root`` into ``dest`` across ``team``.

    Collective: every PE in ``team`` must call this with equivalent arguments.
    On return, ``dest`` on every PE holds the bytes ``root`` supplied in
    ``src``.

    Args:
        dest: Symmetric destination, present on every PE in ``team``.
        src: Symmetric source. Only the copy on ``root`` is read.
        root: PE that supplies the data, numbered within ``team``.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.
        size: Bytes to broadcast. ``None`` uses as much as both sides allow
            after applying the offsets.
        dest_offset: Byte offset into ``dest``.
        src_offset: Byte offset into ``src``.

    Returns:
        int: The number of bytes broadcast.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        TypeError: If either operand is neither a :class:`~ishmem4py.Buffer`
            nor a symmetric tensor.
        ValueError: If an offset is negative or the span extends past either
            allocation.
        IshmemError: If the native broadcast reports a failure.
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    _, _, nbytes = _collective_span(
        dest, src, size=size, dest_offset=dest_offset, src_offset=src_offset
    )
    status = RUNTIME.ishmem4py_broadcastmem(
        _normalize_team(team),
        ctypes.c_void_p(dest.ptr + dest_offset),
        ctypes.c_void_p(src.ptr + src_offset),
        nbytes,
        root,
    )
    _check_status(status, "ishmem_broadcastmem")
    return nbytes


def collect(
    dest: Buffer,
    src: Buffer,
    *,
    team=None,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
) -> int:
    """Concatenate each PE's contribution from ``src`` into ``dest``.

    Collective. Contributions land in ``dest`` in team rank order. Use
    :func:`fcollect` when every PE contributes the same number of bytes; it is
    the cheaper of the two.

    The caller must provide enough destination storage for the sum of all
    contributions. Only this PE's contribution is checked locally; the sizes
    supplied by other PEs are not known before entering the native collective.

    Args:
        dest: Symmetric destination, large enough for every PE's contribution.
        src: Symmetric source holding this PE's contribution.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.
        size: Bytes this PE contributes, which may differ between PEs.
            ``None`` uses the smaller of the remaining source size and an
            equal share of the remaining destination capacity.
        dest_offset: Byte offset into ``dest``.
        src_offset: Byte offset into ``src``.

    Returns:
        int: The number of bytes this PE contributed.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        TypeError: If either operand is neither a :class:`~ishmem4py.Buffer`
            nor a symmetric tensor.
        ValueError: If an offset or size is negative, or this PE's contribution
            extends past the source or destination span.
        IshmemError: If the native collect reports a failure.
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    participants = team_n_pes(team)
    dest_size = _normalize_span(dest, size=None, offset=dest_offset)
    src_size = _normalize_span(src, size=None, offset=src_offset)
    per_pe = min(src_size, dest_size // max(1, participants)) if size is None else size
    if per_pe < 0:
        raise ValueError("size must be >= 0")
    if per_pe > src_size:
        raise ValueError("size extends past the source symmetric object")
    if per_pe > dest_size:
        raise ValueError("destination symmetric object is too small for collect")
    status = RUNTIME.ishmem4py_collectmem(
        _normalize_team(team),
        ctypes.c_void_p(dest.ptr + dest_offset),
        ctypes.c_void_p(src.ptr + src_offset),
        per_pe,
    )
    _check_status(status, "ishmem_collectmem")
    return per_pe


def fcollect(
    dest: Buffer,
    src: Buffer,
    *,
    team=None,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
) -> int:
    """Concatenate equally sized contributions from ``src`` into ``dest``.

    Collective, and the fixed-size counterpart to :func:`collect`: every PE
    must contribute the same number of bytes, which lets Intel SHMEM skip
    exchanging sizes. Contributions land in team rank order.

    Args:
        dest: Symmetric destination, large enough for every PE's contribution.
        src: Symmetric source holding this PE's contribution.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.
        size: Bytes each PE contributes. ``None`` derives the largest value
            that fits in both allocations.
        dest_offset: Byte offset into ``dest``.
        src_offset: Byte offset into ``src``.

    Returns:
        int: The number of bytes this PE contributed.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        TypeError: If either operand is neither a :class:`~ishmem4py.Buffer`
            nor a symmetric tensor.
        ValueError: If an offset is negative, or ``dest`` is too small to hold
            every PE's contribution.
        IshmemError: If the native collect reports a failure.
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    participants = team_n_pes(team)
    dest_size = _normalize_span(dest, size=None, offset=dest_offset)
    src_size = _normalize_span(src, size=None, offset=src_offset)
    per_pe = min(src_size, dest_size // max(1, participants)) if size is None else size
    if per_pe < 0:
        raise ValueError("size must be >= 0")
    if per_pe > src_size:
        raise ValueError("size extends past the source symmetric object")
    if per_pe * max(1, participants) > dest_size:
        raise ValueError("destination symmetric object is too small for fcollect")
    status = RUNTIME.ishmem4py_fcollectmem(
        _normalize_team(team),
        ctypes.c_void_p(dest.ptr + dest_offset),
        ctypes.c_void_p(src.ptr + src_offset),
        per_pe,
    )
    _check_status(status, "ishmem_fcollectmem")
    return per_pe


def alltoall(
    dest: Buffer,
    src: Buffer,
    *,
    team=None,
    size: int | None = None,
    dest_offset: int = 0,
    src_offset: int = 0,
) -> int:
    """Exchange equally sized blocks among all PEs in ``team``.

    Collective. PE *i* sends the *j*-th block of its ``src`` to PE *j*, which
    stores it as the *i*-th block of its ``dest``. Both allocations must hold
    one block per PE in ``team``.

    Args:
        dest: Symmetric destination holding one block per PE.
        src: Symmetric source holding one block per PE.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.
        size: Bytes per block. ``None`` derives the largest block size that
            fits in both allocations.
        dest_offset: Byte offset into ``dest``.
        src_offset: Byte offset into ``src``.

    Returns:
        int: The block size in bytes.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        TypeError: If either operand is neither a :class:`~ishmem4py.Buffer`
            nor a symmetric tensor.
        ValueError: If an offset is negative, or either allocation is too small
            to hold one block per PE.
        IshmemError: If ``team`` is invalid, or the native exchange reports a
            failure.
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    participants = team_n_pes(team)
    if participants <= 0:
        raise IshmemError("alltoall requires a valid team")
    dest_size = _normalize_span(dest, size=None, offset=dest_offset)
    src_size = _normalize_span(src, size=None, offset=src_offset)
    per_pe = min(src_size // participants, dest_size // participants) if size is None else size
    if per_pe < 0:
        raise ValueError("size must be >= 0")
    if per_pe * participants > src_size:
        raise ValueError("source symmetric object is too small for alltoall")
    if per_pe * participants > dest_size:
        raise ValueError("destination symmetric object is too small for alltoall")
    status = RUNTIME.ishmem4py_alltoallmem(
        _normalize_team(team),
        ctypes.c_void_p(dest.ptr + dest_offset),
        ctypes.c_void_p(src.ptr + src_offset),
        per_pe,
    )
    _check_status(status, "ishmem_alltoallmem")
    return per_pe


def reduce(
    op: str,
    dest: Buffer,
    src: Buffer,
    *,
    dtype,
    count: int | None = None,
    team=None,
) -> int:
    """Reduce ``src`` into ``dest`` across ``team`` using ``op`` and ``dtype``.

    Collective. Element *i* of ``dest`` on every PE receives ``op`` applied
    across element *i* of every PE's ``src``.

    Args:
        op: Reduction operator: ``"sum"``, ``"prod"``, ``"min"``, ``"max"``,
            ``"and"``, ``"or"``, or ``"xor"``. The bitwise operators are
            restricted to integer types.
        dest: Symmetric destination for the reduced values.
        src: Symmetric source holding this PE's contribution.
        dtype: Element type, as a name (``"int32"``, ``"int64"``, ``"uint32"``,
            ``"uint64"``, ``"float32"``, ``"float64"``), a common alias such as
            ``"float"`` or ``"i8"``, or a ``ctypes`` scalar type.
        count: Number of elements to reduce. ``None`` uses as many as both
            allocations hold.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: The number of elements reduced.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        ValueError: If ``op`` is unknown or ``count`` is negative or too large.
        TypeError: If ``dtype`` is unsupported, unsupported for ``op``, or an
            operand is neither a :class:`~ishmem4py.Buffer` nor a symmetric
            tensor.
        IshmemError: If the native reduction reports a failure.

    Example:
        .. code-block:: python

           src = ishmem.buffer(4)
           dst = ishmem.buffer(4, zero=True)
           src.write((ishmem.my_pe() + 1).to_bytes(4, "little", signed=True))
           ishmem.reduce("sum", dst, src, dtype="int32")
    """
    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    info = _require_reduction_dtype(op, dtype)
    _, count = _dtype_element_count(src, dest, info, count)
    status = RUNTIME.ishmem4py_reduce(
        _normalize_reduction_op(op),
        info.code,
        _normalize_team(team),
        ctypes.c_void_p(dest.ptr),
        ctypes.c_void_p(src.ptr),
        count,
    )
    _check_status(status, f"ishmem_{info.name}_{op}_reduce")
    return count


def reducescatter(
    op: str,
    dest: Buffer,
    src: Buffer,
    *,
    dtype,
    count: int | None = None,
    team=None,
) -> int:
    """Reduce ``src`` across ``team`` and return this PE's block in ``dest``.

    Collective. Equivalent to a :func:`reduce` over ``count * n_pes`` elements
    followed by each PE keeping the ``count`` elements at its own team rank.

    Intel SHMEM does not currently expose a host-side reducescatter routine.
    ``ishmem4py`` therefore implements the operation as a small software
    fallback: perform a full :func:`reduce` into a temporary symmetric buffer,
    then copy the local team's slice into ``dest``. That temporary allocation
    makes this call collective in the allocation sense too — every PE must
    reach it the same number of times and in the same order.

    Args:
        op: Reduction operator, as for :func:`reduce`.
        dest: Symmetric destination for this PE's ``count`` elements.
        src: Symmetric source holding ``count * n_pes`` elements.
        dtype: Element type, as for :func:`reduce`.
        count: Elements each PE receives. ``None`` derives the largest value
            both allocations support.
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: The number of elements written to ``dest``.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or either
            allocation has been freed.
        ValueError: If ``op`` is unknown, or ``count`` is negative or exceeds
            what either allocation holds.
        TypeError: If ``dtype`` is unsupported, unsupported for ``op``, or an
            operand is neither a :class:`~ishmem4py.Buffer` nor a symmetric
            tensor.
        IshmemError: If ``team`` is invalid, or the underlying reduction
            reports a failure.
    """
    from .init_fini import my_pe
    from .memory import buffer as _buffer
    from .memory import free
    from .rma import get

    _require_initialized()
    dest = _symmetric_target(dest)
    src = _symmetric_target(src)
    info = _require_reduction_dtype(op, dtype)
    participants = team_n_pes(team)
    if participants <= 0:
        raise IshmemError("reducescatter requires a valid team")

    dest_available = dest.size // info.itemsize
    src_available = src.size // info.itemsize
    if count is None:
        count = min(dest_available, src_available // participants)
    if count < 0:
        raise ValueError("count must be >= 0")
    if count > dest_available:
        raise ValueError("count exceeds the available destination symmetric storage")

    total_count = count * participants
    if total_count > src_available:
        raise ValueError("count exceeds the available source symmetric storage for reducescatter")

    scratch = _buffer(total_count * info.itemsize)
    try:
        reduce(op, scratch, src, dtype=info, count=total_count, team=team)
        get(
            dest,
            scratch,
            pe=my_pe(),
            size=count * info.itemsize,
            src_offset=team_my_pe(team) * count * info.itemsize,
        )
    finally:
        free(scratch)

    return count
