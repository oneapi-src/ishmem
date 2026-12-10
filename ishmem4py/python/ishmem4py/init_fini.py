# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Initialization, finalization, and runtime queries."""

from __future__ import annotations

import ctypes
import os
from typing import Any

from ._common import (
    InitStatus,
    Version,
    _check_can_finalize,
    _check_can_init,
    _get_init_status,
    _require_initialized,
    _set_finalized,
    _set_initialized,
)
from ._lib import RUNTIME

_INFO_NAME_BYTES = 256

__all__ = [
    "InitStatus",
    "Version",
    "finalize",
    "get_version",
    "info_get_name",
    "init",
    "init_status",
    "my_pe",
    "n_pes",
]


def init(*, device_id: Any = None, launcher: str = "auto") -> None:
    """Initialize Intel SHMEM for the current process.

    Must be called by every PE before any other routine that touches the
    runtime, and may be called only once per process. The launcher and the
    ``ISHMEM_RUNTIME`` environment variable determine which runtime (MPI,
    OpenSHMEM, or PMI) Intel SHMEM bootstraps against.

    Each PE binds one device for the lifetime of Intel SHMEM. All symmetric
    buffers and tensors are allocated on that device, regardless of subsequent
    changes to PyTorch's current device.

    Args:
        device_id: Visible XPU device to bind this PE to. Accepts an integer
            device ordinal, an XPU device string such as ``"xpu"`` or
            ``"xpu:3"``, or a ``torch.device`` of type ``xpu``. When given,
            Intel SHMEM selects that device through ``ishmemx_init_attr``. The
            default ``None`` selects ``LOCAL_RANK`` under torchrun, and otherwise
            selects the first visible device. Native launchers should mask
            devices per PE or pass an explicit ordinal. The native sentinel
            ``-1`` also selects the first visible device.
        launcher: ``"auto"`` detects torchrun via ``TORCHELASTIC_RUN_ID``.
            ``"torchrun"`` explicitly uses its ``RANK``, ``WORLD_SIZE``, and
            ``LOCAL_RANK`` environment variables for UID-based initialization.
            ``"native"`` keeps the normal MPI/OpenSHMEM launcher initialization.
            Under torchrun, this also sets PyTorch's current XPU to ``device_id``
            (or ``LOCAL_RANK``). No torch.distributed process group is created.

    Torchrun requires a UID-capable Intel SHMEM build. The OpenSHMEM backend
    starts an embedded PMI server; Intel® MPI Library uses MPCP (MPI >=2021.18). Both
    use a separate bootstrap port, default 35555, on ``MASTER_ADDR``. Override
    it with ``I_SHMEM_PMI_SERVER_PORT`` or ``I_MPI_MPCP_SERVER_PORT`` respectively;
    it must differ from torchrun's ``MASTER_PORT`` and other jobs' ports.

    Raises:
        IshmemStateError: If Intel SHMEM is already initialized, or was
            finalized earlier in this process.
        TypeError: If ``device_id`` is not an int, XPU device string,
            ``torch.device``, or ``None``.
        ValueError: If ``device_id`` names a negative ordinal or a non-XPU
            device.
        RuntimeError: If resolving the current XPU device requires PyTorch and
            it is not installed.

    Example:
        .. code-block:: python

           local_rank = int(os.environ["MPI_LOCALRANKID"])
           ishmem.init(device_id=local_rank)
    """
    _check_can_init()
    if launcher not in ("auto", "native", "torchrun"):
        raise ValueError("launcher must be 'auto', 'native', or 'torchrun'")
    normalized_device_id = _normalize_device_id(device_id)
    use_torchrun = launcher == "torchrun" or (
        launcher == "auto" and "TORCHELASTIC_RUN_ID" in os.environ
    )
    if use_torchrun:
        rank, world_size, local_rank = _torchrun_ranks()
        runtime = os.environ.get("ISHMEM_RUNTIME", "OPENSHMEM").upper()
        if runtime not in ("MPI", "OPENSHMEM"):
            raise ValueError("torchrun requires ISHMEM_RUNTIME=mpi or openshmem")
        if not os.environ.get("MASTER_ADDR"):
            raise ValueError("torchrun initialization requires MASTER_ADDR")
        if normalized_device_id is None:
            normalized_device_id = local_rank
        torch = _import_torch()
        if torch is None:
            raise RuntimeError("torchrun initialization requires PyTorch with XPU support")
        count = torch.xpu.device_count()
        if not 0 <= normalized_device_id < count:
            raise ValueError(
                f"XPU device {normalized_device_id} is out of range for {count} visible devices. "
                "Launch at most one worker per visible XPU, or pass an explicit device_id "
                "when devices are masked per worker."
            )
        torch.xpu.set_device(normalized_device_id)
        RUNTIME.ishmem4py_init_from_launcher(normalized_device_id, rank, world_size)
    elif normalized_device_id is None:
        RUNTIME.ishmem4py_init()
    else:
        RUNTIME.ishmem4py_init_with_device(normalized_device_id)
    # Native initialization resolves both None and -1 to the first visible
    # device. Record that choice once; PyTorch's current device can change.
    selected_device_id = 0 if normalized_device_id in (None, -1) else normalized_device_id
    _set_initialized(selected_device_id)


def _torchrun_ranks() -> tuple[int, int, int]:
    values = []
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        try:
            values.append(int(os.environ[name]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"torchrun initialization requires an integer {name}") from exc
    rank, world_size, local_rank = values
    if not 0 <= rank < world_size <= 2**31 - 1:
        raise ValueError("torchrun requires 0 <= RANK < WORLD_SIZE <= 2147483647")
    if not 0 <= local_rank < world_size:
        raise ValueError("torchrun requires 0 <= LOCAL_RANK < WORLD_SIZE")
    return rank, world_size, local_rank


def _normalize_device_id(device_id: Any) -> int | None:
    if device_id is None:
        return None

    if isinstance(device_id, bool):
        raise TypeError("device_id must be an int, an XPU device string, a torch.device, or None")

    if isinstance(device_id, int):
        if device_id < -1:
            raise ValueError("device_id must be >= -1")
        return int(device_id)

    if isinstance(device_id, str):
        if device_id == "xpu":
            return _current_torch_xpu_device()
        if device_id.startswith("xpu:"):
            index_str = device_id.split(":", 1)[1]
            if not index_str:
                raise ValueError("device string 'xpu:' is missing a device index")
            try:
                index = int(index_str)
            except ValueError as exc:
                raise ValueError(f"invalid XPU device string: {device_id!r}") from exc
            if index < 0:
                raise ValueError("device_id must be >= -1")
            return index
        raise ValueError(f"unsupported device string for ishmem.init: {device_id!r}")

    torch = _import_torch()
    if torch is not None and isinstance(device_id, torch.device):
        if device_id.type != "xpu":
            raise ValueError(f"unsupported torch.device for ishmem.init: {device_id}")
        if device_id.index is None:
            return _current_torch_xpu_device()
        if device_id.index < 0:
            raise ValueError("device_id must be >= -1")
        return int(device_id.index)

    raise TypeError("device_id must be an int, an XPU device string, a torch.device, or None")


def _import_torch():
    try:
        import torch
    except Exception:
        return None
    return torch


def _current_torch_xpu_device() -> int:
    torch = _import_torch()
    if torch is None:
        raise RuntimeError("normalizing an XPU device requires PyTorch to be installed")
    return int(torch.xpu.current_device())


def finalize() -> None:
    """Finalize Intel SHMEM for the current process.

    Collective across all PEs. Every symmetric allocation must be released
    first, with :func:`~ishmem4py.free` or
    :func:`~ishmem4py.torch.free_tensor`; leaked allocations are reported rather than
    silently reclaimed. Intel SHMEM cannot be reinitialized afterwards.

    Released queues are drained before native finalization. If an unobserved
    queue error is raised, Intel SHMEM remains initialized; handle the error
    and retry finalization. Synchronize queues before freeing their buffers.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized, or symmetric
            allocations are still live.
        IshmemError: If a released queue reports an unobserved native failure.
        MemoryError: If draining a released queue reports a host allocation failure.
    """
    _check_can_finalize()
    RUNTIME.drain_released_queues()
    RUNTIME.ishmem4py_finalize()
    _set_finalized()


def init_status() -> InitStatus:
    """Return the process-local initialization state.

    Safe to call at any time, including before :func:`init` and after
    :func:`finalize`.

    Returns:
        InitStatus: The current state of this process.
    """
    return _get_init_status()


def my_pe() -> int:
    """Return the calling PE's global rank.

    Returns:
        int: This PE's rank in :data:`~ishmem4py.TEAM_WORLD`, in
        ``[0, n_pes())``.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    return int(RUNTIME.ishmem4py_my_pe())


def n_pes() -> int:
    """Return the number of PEs in :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: The total number of PEs in the job.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    return int(RUNTIME.ishmem4py_n_pes())


def info_get_name() -> str:
    """Return the runtime vendor name.

    Queries the loaded library directly. Use
    :attr:`Version.vendor_name <ishmem4py.Version.vendor_name>` from
    :func:`get_version` instead if you need the vendor name before
    :func:`init`.

    Returns:
        str: The vendor string, for example ``"Intel(R) SHMEM"``.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    name = ctypes.create_string_buffer(_INFO_NAME_BYTES)
    RUNTIME.ishmem4py_info_get_name(ctypes.cast(name, ctypes.c_void_p))
    return name.value.decode("utf-8")


def get_version() -> Version:
    """Return Intel SHMEM library version metadata.

    The metadata comes from the native version shim, which is compiled against
    the same headers as the library it ships with. Nothing here enters the
    Intel SHMEM library itself, so this routine may be called before
    :func:`init`. For the ``ishmem4py`` package's own version, read
    ``ishmem4py.__version__``.

    Returns:
        Version: The Intel SHMEM library version and vendor name.

    Raises:
        RuntimeError: If the native version shim (``_ishmem4py_version.so``)
            could not be located. Build Intel SHMEM with
            ``-DBUILD_PYTHON_BINDINGS=ON``, install the generated package, or
            set ``ISHMEM4PY_VERSION_LIBRARY``.

    Example:
        .. code-block:: python

           version = ishmem.get_version()
           print(f"Intel SHMEM {version.libishmem_version}")
    """
    lib_major = ctypes.c_int()
    lib_minor = ctypes.c_int()
    lib_patch = ctypes.c_int()
    RUNTIME.ishmem4py_vendor_get_version(
        ctypes.byref(lib_major),
        ctypes.byref(lib_minor),
        ctypes.byref(lib_patch),
    )

    name = ctypes.create_string_buffer(_INFO_NAME_BYTES)
    RUNTIME.ishmem4py_vendor_get_name(name, _INFO_NAME_BYTES)

    return Version(
        libishmem_version=f"{lib_major.value}.{lib_minor.value}.{lib_patch.value}",
        vendor_name=name.value.decode("utf-8"),
    )
