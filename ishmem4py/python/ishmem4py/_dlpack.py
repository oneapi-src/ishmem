# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""DLPack export for symmetric memory.

Lets a :class:`~ishmem4py.Buffer` be adopted, without copying, by any framework
that consumes DLPack — ``torch.utils.dlpack.from_dlpack``, ``dpctl``,
``numba-dpex``. A buffer exports as a one-dimensional ``uint8`` array on the
oneAPI device, which the consumer then reinterprets:

.. code-block:: python

   tensor = torch.utils.dlpack.from_dlpack(buf).view(torch.float32).view(shape)

This uses ``ctypes`` and does not require a framework-specific native extension.
"""

from __future__ import annotations

import ctypes

#: ``kDLOneAPI`` from ``dlpack.h``. SYCL/Level Zero device memory.
DLPACK_DEVICE_ONEAPI = 14

_DLPACK_UINT = 1

_CAPSULE_NAME = b"dltensor"

_pythonapi = ctypes.pythonapi


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


# The callbacks below take the pointer as a bare ``c_void_p`` rather than a
# typed pointer or ``py_object``. Both fire during deallocation, and letting
# ctypes build a ``py_object`` there would touch the refcount of an object that
# is already being destroyed.
_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_CAPSULE_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER),
]

_pythonapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _CAPSULE_DESTRUCTOR]
_pythonapi.PyCapsule_New.restype = ctypes.py_object
_pythonapi.PyCapsule_IsValid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_pythonapi.PyCapsule_IsValid.restype = ctypes.c_int
_pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p

#: Exported tensors that nothing has released yet, keyed by the address of the
#: ``DLManagedTensor``. This is what keeps the descriptor and its shape array
#: alive for as long as a consumer might reach them; the entry is dropped by
#: whichever of the two callbacks below runs.
#:
#: Deliberately does *not* retain the exporting :class:`~ishmem4py.Buffer`. The
#: storage stays valid until an explicit :func:`~ishmem4py.free`, never by
#: refcount, so the export needs nothing from the buffer object -- while
#: retaining it would pin any buffer that also refers back to the tensor built
#: on the export, and neither could ever be collected.
_live_exports: dict[int, tuple] = {}


@_DELETER
def _delete_managed_tensor(managed_address: int) -> None:
    """Release an export the consumer has finished with."""
    _live_exports.pop(managed_address, None)


@_CAPSULE_DESTRUCTOR
def _destroy_capsule(capsule: int) -> None:
    """Release an export nobody ever consumed.

    A consumer takes ownership by renaming the capsule to ``used_dltensor``, at
    which point it is responsible for calling the deleter and this must not.
    """
    if not _pythonapi.PyCapsule_IsValid(capsule, _CAPSULE_NAME):
        return
    managed_address = _pythonapi.PyCapsule_GetPointer(capsule, _CAPSULE_NAME)
    if managed_address:
        _live_exports.pop(int(managed_address), None)


def export_buffer(buf, *, device_type: int = DLPACK_DEVICE_ONEAPI):
    """Wrap ``buf`` in a DLPack capsule as a 1-D ``uint8`` array.

    Args:
        buf: The :class:`~ishmem4py.Buffer` to export.
        device_type: DLPack device type to advertise. Only override this to
            export host-resident memory in a test.

    Returns:
        A ``PyCapsule`` named ``dltensor``, owning a ``DLManagedTensor`` that
        points at ``buf``'s storage.
    """
    shape = (ctypes.c_int64 * 1)(buf.size)

    managed = _DLManagedTensor()
    managed.dl_tensor.data = ctypes.c_void_p(buf.ptr)
    managed.dl_tensor.device = _DLDevice(device_type, buf.device_id)
    managed.dl_tensor.ndim = 1
    managed.dl_tensor.dtype = _DLDataType(_DLPACK_UINT, 8, 1)
    managed.dl_tensor.shape = shape
    # NULL strides means "C-contiguous", which a 1-D byte span always is.
    managed.dl_tensor.strides = None
    managed.dl_tensor.byte_offset = 0
    managed.manager_ctx = None
    managed.deleter = _delete_managed_tensor

    managed_address = ctypes.addressof(managed)
    _live_exports[managed_address] = (managed, shape)
    try:
        return _pythonapi.PyCapsule_New(managed_address, _CAPSULE_NAME, _destroy_capsule)
    except Exception:
        _live_exports.pop(managed_address, None)
        raise
