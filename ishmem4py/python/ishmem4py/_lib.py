# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path

from ._common import IshmemError

_LIBRARY_ENVVAR = "ISHMEM4PY_LIBRARY"
_QUEUE_BRIDGE_ENVVAR = "ISHMEM4PY_QUEUE_LIBRARY"
_VERSION_SHIM_ENVVAR = "ISHMEM4PY_VERSION_LIBRARY"
_LEGACY_RUNTIME_ENVVAR = "ISHMEM4PY_RUNTIME_LIBRARY"

_ISHMEMX_RUNTIME_MPI = 0
_ISHMEMX_RUNTIME_OPENSHMEM = 1
_ISHMEMX_RUNTIME_PMI = 2

_LIBRARY_BASENAMES = (
    "libishmem_host.so",
    "libishmem_host.dylib",
    "ishmem_host.dll",
)
_QUEUE_BRIDGE_BASENAMES = (
    "_ishmem4py_queue.so",
    "_ishmem4py_queue.dylib",
    "_ishmem4py_queue.pyd",
)
_VERSION_SHIM_BASENAMES = (
    "_ishmem4py_version.so",
    "_ishmem4py_version.dylib",
    "_ishmem4py_version.pyd",
)


class _IshmemxUniqueId(ctypes.Structure):
    _fields_ = [("uniqueid", ctypes.c_char * 128)]


class _IshmemxAttr(ctypes.Structure):
    _fields_ = [
        ("runtime", ctypes.c_uint8),
        ("initialize_runtime", ctypes.c_bool),
        ("gpu", ctypes.c_bool),
        ("device_idx", ctypes.c_int),
        ("use_uid", ctypes.c_bool),
        ("nranks", ctypes.c_int),
        ("rank", ctypes.c_int),
        ("uid", ctypes.c_void_p),
        ("mpi_comm", ctypes.c_void_p),
    ]


_DIRECT_SYMBOLS = {
    "ishmem4py_init": ("_Z11ishmem_initv", [], None),
    "ishmem4py_finalize": ("_Z15ishmem_finalizev", [], None),
    "ishmem4py_my_pe": ("_Z12ishmem_my_pev", [], ctypes.c_int),
    "ishmem4py_n_pes": ("_Z12ishmem_n_pesv", [], ctypes.c_int),
    "ishmem4py_info_get_name": ("_Z20ishmem_info_get_namePc", [ctypes.c_void_p], None),
    "ishmem4py_barrier_all": ("_Z18ishmem_barrier_allv", [], None),
    "ishmem4py_sync_all": ("_Z15ishmem_sync_allv", [], None),
    "ishmem4py_fence": ("_Z12ishmem_fencev", [], None),
    "ishmem4py_quiet": ("_Z12ishmem_quietv", [], None),
    "ishmem4py_malloc": ("_Z13ishmem_mallocm", [ctypes.c_size_t], ctypes.c_void_p),
    "ishmem4py_calloc": (
        "_Z13ishmem_callocmm",
        [ctypes.c_size_t, ctypes.c_size_t],
        ctypes.c_void_p,
    ),
    "ishmem4py_free": ("_Z11ishmem_freePv", [ctypes.c_void_p], None),
    "ishmem4py_putmem": (
        "_Z13ishmem_putmemPvPKvmi",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
        None,
    ),
    "ishmem4py_getmem": (
        "_Z13ishmem_getmemPvPKvmi",
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
        None,
    ),
    "ishmem4py_ptr": (
        "_Z10ishmem_ptrPKvi",
        [ctypes.c_void_p, ctypes.c_int],
        ctypes.c_void_p,
    ),
    "ishmem4py_team_my_pe": ("_Z17ishmem_team_my_pei", [ctypes.c_int], ctypes.c_int),
    "ishmem4py_team_n_pes": ("_Z17ishmem_team_n_pesi", [ctypes.c_int], ctypes.c_int),
    "ishmem4py_team_translate_pe": (
        "_Z24ishmem_team_translate_peiii",
        [ctypes.c_int, ctypes.c_int, ctypes.c_int],
        ctypes.c_int,
    ),
    "ishmem4py_team_sync": ("_Z16ishmem_team_synci", [ctypes.c_int], ctypes.c_int),
    "ishmem4py_team_split_strided": (
        "_Z25ishmem_team_split_stridediiiiPK20ishmem_team_config_tlPi",
        [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int),
        ],
        ctypes.c_int,
    ),
    "ishmem4py_team_split_2d": (
        "_Z20ishmem_team_split_2diiPK20ishmem_team_config_tlPiS1_lS2_",
        [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int),
        ],
        ctypes.c_int,
    ),
    "ishmem4py_team_destroy": ("_Z19ishmem_team_destroyi", [ctypes.c_int], None),
    "ishmem4py_broadcastmem": (
        "_Z19ishmem_broadcastmemiPvPKvmi",
        [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int],
        ctypes.c_int,
    ),
    "ishmem4py_collectmem": (
        "_Z17ishmem_collectmemiPvPKvm",
        [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
        ctypes.c_int,
    ),
    "ishmem4py_fcollectmem": (
        "_Z18ishmem_fcollectmemiPvPKvm",
        [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
        ctypes.c_int,
    ),
    "ishmem4py_alltoallmem": (
        "_Z18ishmem_alltoallmemiPvPKvm",
        [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
        ctypes.c_int,
    ),
}

_REDUCE_SYMBOLS = {
    (0, 0): "_Z23ishmem_int32_sum_reduceiPiPKim",
    (0, 1): "_Z23ishmem_int64_sum_reduceiPlPKlm",
    (0, 2): "_Z24ishmem_uint32_sum_reduceiPjPKjm",
    (0, 3): "_Z24ishmem_uint64_sum_reduceiPmPKmm",
    (0, 4): "_Z23ishmem_float_sum_reduceiPfPKfm",
    (0, 5): "_Z24ishmem_double_sum_reduceiPdPKdm",
    (1, 0): "_Z24ishmem_int32_prod_reduceiPiPKim",
    (1, 1): "_Z24ishmem_int64_prod_reduceiPlPKlm",
    (1, 2): "_Z25ishmem_uint32_prod_reduceiPjPKjm",
    (1, 3): "_Z25ishmem_uint64_prod_reduceiPmPKmm",
    (1, 4): "_Z24ishmem_float_prod_reduceiPfPKfm",
    (1, 5): "_Z25ishmem_double_prod_reduceiPdPKdm",
    (2, 0): "_Z23ishmem_int32_and_reduceiPiPKim",
    (2, 1): "_Z23ishmem_int64_and_reduceiPlPKlm",
    (2, 2): "_Z24ishmem_uint32_and_reduceiPjPKjm",
    (2, 3): "_Z24ishmem_uint64_and_reduceiPmPKmm",
    (3, 0): "_Z22ishmem_int32_or_reduceiPiPKim",
    (3, 1): "_Z22ishmem_int64_or_reduceiPlPKlm",
    (3, 2): "_Z23ishmem_uint32_or_reduceiPjPKjm",
    (3, 3): "_Z23ishmem_uint64_or_reduceiPmPKmm",
    (4, 0): "_Z23ishmem_int32_xor_reduceiPiPKim",
    (4, 1): "_Z23ishmem_int64_xor_reduceiPlPKlm",
    (4, 2): "_Z24ishmem_uint32_xor_reduceiPjPKjm",
    (4, 3): "_Z24ishmem_uint64_xor_reduceiPmPKmm",
    (5, 0): "_Z23ishmem_int32_min_reduceiPiPKim",
    (5, 1): "_Z23ishmem_int64_min_reduceiPlPKlm",
    (5, 2): "_Z24ishmem_uint32_min_reduceiPjPKjm",
    (5, 3): "_Z24ishmem_uint64_min_reduceiPmPKmm",
    (5, 4): "_Z23ishmem_float_min_reduceiPfPKfm",
    (5, 5): "_Z24ishmem_double_min_reduceiPdPKdm",
    (6, 0): "_Z23ishmem_int32_max_reduceiPiPKim",
    (6, 1): "_Z23ishmem_int64_max_reduceiPlPKlm",
    (6, 2): "_Z24ishmem_uint32_max_reduceiPjPKjm",
    (6, 3): "_Z24ishmem_uint64_max_reduceiPmPKmm",
    (6, 4): "_Z23ishmem_float_max_reduceiPfPKfm",
    (6, 5): "_Z24ishmem_double_max_reduceiPdPKdm",
}

_QUEUE_BRIDGE_ABI_VERSION = 2
_QUEUE_BRIDGE_SYMBOLS = {
    "ishmem4py_putmem_on_queue": (
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
        ctypes.c_int,
    ),
    "ishmem4py_getmem_on_queue": (
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p],
        ctypes.c_int,
    ),
    "ishmem4py_quiet_on_queue": ([ctypes.c_void_p], ctypes.c_int),
    "ishmem4py_queue_create": (
        [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int,
    ),
    "ishmem4py_queue_destroy": ([ctypes.c_void_p], ctypes.c_int),
    "ishmem4py_queue_drain": ([], ctypes.c_int),
    "ishmem4py_queue_wait": ([ctypes.c_void_p], ctypes.c_int),
    "ishmem4py_queue_is_in_order": (
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)],
        ctypes.c_int,
    ),
    "ishmem4py_queue_last_error": ([ctypes.c_char_p, ctypes.c_size_t], ctypes.c_size_t),
    "ishmem4py_heap_is_host_accessible": ([], ctypes.c_int),
}


def _queue_error_checker(last_error):
    """Translate a bridge status on the calling thread, before another call."""

    def check(status, function, arguments):
        if status == 0:
            return status
        size = int(last_error(None, 0))
        buffer = ctypes.create_string_buffer(size + 1)
        last_error(buffer, len(buffer))
        detail = buffer.value.decode("utf-8", "replace") or "unknown native error"
        exception = MemoryError if status == 2 else IshmemError
        raise exception(f"{function.__name__} failed: {detail}")

    return check


_VERSION_SHIM_SYMBOLS = {
    "ishmem4py_vendor_get_version": (
        [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)],
        None,
    ),
    "ishmem4py_vendor_get_name": ([ctypes.c_char_p, ctypes.c_size_t], None),
}


def _candidate_libraries():
    env_path = os.environ.get(_LIBRARY_ENVVAR)
    if env_path:
        yield env_path, True

    legacy_path = os.environ.get(_LEGACY_RUNTIME_ENVVAR)
    if legacy_path:
        path = Path(legacy_path)
        if path.name.startswith("_ishmem4py_runtime"):
            for basename in _LIBRARY_BASENAMES:
                yield str(path.with_name(basename)), False
        yield legacy_path, False

    package_dir = Path(__file__).resolve().parent
    for basename in _LIBRARY_BASENAMES:
        yield str(package_dir / basename), False

    found = ctypes.util.find_library("ishmem_host")
    if found:
        yield found, False

    for basename in _LIBRARY_BASENAMES:
        yield basename, False


def _candidate_shims(basenames, envvar: str, native_library_path: str):
    env_path = os.environ.get(envvar)
    if env_path:
        yield env_path, True

    package_dir = Path(__file__).resolve().parent
    for basename in basenames:
        yield str(package_dir / basename), False

    if _looks_like_path(native_library_path):
        native_path = Path(native_library_path)
        for basename in basenames:
            yield str(native_path.with_name(basename)), False


def _looks_like_path(candidate: str) -> bool:
    path = Path(candidate)
    return path.is_absolute() or path.parent != Path(".")


def _runtime_from_environment() -> int:
    value = os.environ.get("ISHMEM_RUNTIME", "").strip().lower()
    if value == "mpi":
        return _ISHMEMX_RUNTIME_MPI
    if value in ("openshmem", "open_shmem", "shmem"):
        return _ISHMEMX_RUNTIME_OPENSHMEM
    if value == "pmi":
        return _ISHMEMX_RUNTIME_PMI
    return _ISHMEMX_RUNTIME_OPENSHMEM


class _NativeRuntime:
    def __init__(self, library: ctypes.CDLL, path: str):
        self._library = library
        self.path = path
        self.queue_bridge_path: str | None = None
        self.version_shim_path: str | None = None
        self._ishmemx_init_attr = self._bind(
            "_ishmemx_init_attr",
            "_Z17ishmemx_init_attrP14ishmemx_attr_t",
            [ctypes.POINTER(_IshmemxAttr)],
            None,
        )
        for name, (symbol, argtypes, restype) in _DIRECT_SYMBOLS.items():
            self._bind(name, symbol, argtypes, restype)
        self._reduce_functions = {
            key: self._bind_reduce(symbol) for key, symbol in _REDUCE_SYMBOLS.items()
        }
        self._load_queue_bridge()
        self._load_version_shim()

    def _bind(self, name: str, symbol: str, argtypes, restype):
        try:
            func = getattr(self._library, symbol)
        except AttributeError as exc:
            raise RuntimeError(
                f"Intel SHMEM native shared library {self.path!r} does not export {symbol}"
            ) from exc
        func.argtypes = argtypes
        func.restype = restype
        setattr(self, name, func)
        return func

    def _bind_reduce(self, symbol: str):
        try:
            func = getattr(self._library, symbol)
        except AttributeError as exc:
            raise RuntimeError(
                f"Intel SHMEM native shared library {self.path!r} does not export {symbol}"
            ) from exc
        func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        func.restype = ctypes.c_int
        return func

    def _bind_missing_shim(self, name: str, message: str, last_error: BaseException | None) -> None:
        def missing_shim(*args):
            raise RuntimeError(message) from last_error

        setattr(self, name, missing_shim)

    def _load_shim(self, basenames, envvar, symbols, description: str, *, abi_version=None):
        """Bind ``symbols`` from the first loadable shim library.

        Returns ``(shim, path, None)`` on success, or ``(None, None, last_error)``
        when no candidate provided the symbols.
        """
        last_error: BaseException | None = None
        for candidate, is_explicit in _candidate_shims(basenames, envvar, self.path):
            if _looks_like_path(candidate) and not Path(candidate).exists():
                if is_explicit:
                    last_error = RuntimeError(
                        f"{envvar} points to a missing {description}: {candidate}"
                    )
                    break
                continue

            try:
                shim = ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            except OSError as exc:
                last_error = exc
                if is_explicit:
                    break
                continue

            try:
                # Validate before binding any changed function signatures.
                if abi_version is not None:
                    try:
                        version = shim.ishmem4py_queue_abi_version
                    except AttributeError as exc:
                        raise RuntimeError(
                            "incompatible ishmem4py queue bridge: missing ABI version; "
                            "rebuild the bridge with this Python package"
                        ) from exc
                    version.argtypes = []
                    version.restype = ctypes.c_int
                    actual = version()
                    if actual != abi_version:
                        raise RuntimeError(
                            f"incompatible ishmem4py queue bridge ABI {actual}; "
                            f"expected {abi_version}. Rebuild the bridge with this Python package"
                        )
                functions = {}
                for name, (argtypes, restype) in symbols.items():
                    func = getattr(shim, name)
                    func.argtypes = argtypes
                    func.restype = restype
                    functions[name] = func
            except (AttributeError, RuntimeError) as exc:
                last_error = exc
                if is_explicit:
                    break
                continue

            for name, func in functions.items():
                setattr(self, name, func)
            return shim, candidate, None

        return None, None, last_error

    def _load_queue_bridge(self) -> None:
        bridge, path, error = self._load_shim(
            _QUEUE_BRIDGE_BASENAMES,
            _QUEUE_BRIDGE_ENVVAR,
            _QUEUE_BRIDGE_SYMBOLS,
            "queue bridge",
            abi_version=_QUEUE_BRIDGE_ABI_VERSION,
        )
        if bridge is not None:
            self._queue_bridge = bridge
            self.queue_bridge_path = path
            check = _queue_error_checker(bridge.ishmem4py_queue_last_error)
            for name in _QUEUE_BRIDGE_SYMBOLS:
                if name not in {"ishmem4py_queue_last_error", "ishmem4py_heap_is_host_accessible"}:
                    getattr(self, name).errcheck = check
            return

        message = (
            "queue-based RMA and symmetric heap properties require the ishmem4py queue bridge "
            f"({', '.join(_QUEUE_BRIDGE_BASENAMES)}). Build Intel SHMEM with "
            "-DBUILD_PYTHON_BINDINGS=ON, install the generated ishmem4py package, "
            f"or set {_QUEUE_BRIDGE_ENVVAR}=/path/to/_ishmem4py_queue.so."
        )
        for name in _QUEUE_BRIDGE_SYMBOLS:
            self._bind_missing_shim(name, message, error)

    def _load_version_shim(self) -> None:
        shim, path, error = self._load_shim(
            _VERSION_SHIM_BASENAMES, _VERSION_SHIM_ENVVAR, _VERSION_SHIM_SYMBOLS, "version shim"
        )
        if shim is not None:
            self._version_shim = shim
            self.version_shim_path = path
            return

        message = (
            "version queries require the ishmem4py version shim "
            f"({', '.join(_VERSION_SHIM_BASENAMES)}), which carries the Intel SHMEM version "
            "macros. Build Intel SHMEM with -DBUILD_PYTHON_BINDINGS=ON, install the generated "
            f"ishmem4py package, or set {_VERSION_SHIM_ENVVAR}=/path/to/_ishmem4py_version.so."
        )
        for name in _VERSION_SHIM_SYMBOLS:
            self._bind_missing_shim(name, message, error)

    def drain_released_queues(self) -> None:
        # Host-only use is supported without the optional queue bridge.
        if getattr(self, "_queue_bridge", None) is not None:
            self.ishmem4py_queue_drain()

    def ishmem4py_init_with_device(self, device_id: int) -> None:
        attr = _IshmemxAttr(
            runtime=_runtime_from_environment(),
            initialize_runtime=True,
            gpu=True,
            device_idx=int(device_id),
            use_uid=False,
            nranks=-1,
            rank=-1,
            uid=None,
            mpi_comm=None,
        )
        self._ishmemx_init_attr(ctypes.byref(attr))

    def ishmem4py_init_from_launcher(self, device_id: int, rank: int, world_size: int) -> None:
        # Bind lazily so ordinary mpirun initialization still works with native
        # libraries that predate launcher-independent initialization.
        get_uniqueid = self._bind(
            "_ishmemx_get_uniqueid",
            "_Z20ishmemx_get_uniqueidP18ishmemx_uniqueid_t",
            [ctypes.POINTER(_IshmemxUniqueId)],
            ctypes.c_int,
        )
        uid = _IshmemxUniqueId()
        if get_uniqueid(ctypes.byref(uid)) != 0:
            raise RuntimeError(
                "Could not obtain an Intel SHMEM bootstrap UID. Check ISHMEM_RUNTIME, "
                "MASTER_ADDR, and the separate PMI/MPCP server port."
            )
        attr = _IshmemxAttr(
            runtime=_runtime_from_environment(),
            initialize_runtime=True,
            gpu=True,
            device_idx=device_id,
            use_uid=True,
            nranks=world_size,
            rank=rank,
            uid=ctypes.cast(ctypes.pointer(uid), ctypes.c_void_p),
            mpi_comm=None,
        )
        self._ishmemx_init_attr(ctypes.byref(attr))

    def ishmem4py_reduce(self, op: int, dtype: int, team: int, dest, src, count: int) -> int:
        try:
            func = self._reduce_functions[(int(op), int(dtype))]
        except KeyError as exc:
            raise ValueError(
                f"unsupported reduction op/dtype combination: op={op}, dtype={dtype}"
            ) from exc
        return int(func(int(team), dest, src, int(count)))


def _load_runtime():
    last_error: BaseException | None = None
    for candidate, is_explicit in _candidate_libraries():
        if _looks_like_path(candidate) and not Path(candidate).exists():
            if is_explicit:
                raise RuntimeError(
                    f"{_LIBRARY_ENVVAR} points to a missing Intel SHMEM library: {candidate}"
                )
            continue

        try:
            library = ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            last_error = exc
            if is_explicit:
                break
            continue

        try:
            return _NativeRuntime(library, candidate)
        except RuntimeError as exc:
            last_error = exc
            if is_explicit:
                break

    raise RuntimeError(
        "Could not locate or load Intel SHMEM's native shared library "
        f"({', '.join(_LIBRARY_BASENAMES)}). Build Intel SHMEM with "
        "-DBUILD_PYTHON_BINDINGS=ON, install the generated ishmem4py package, "
        f"or set {_LIBRARY_ENVVAR}=/path/to/libishmem_host.so."
    ) from last_error


class _RuntimeProxy:
    def __init__(self):
        self._runtime = None

    def _get_runtime(self):
        if self._runtime is None:
            self._runtime = _load_runtime()
        return self._runtime

    def __getattr__(self, name):
        return getattr(self._get_runtime(), name)


RUNTIME = _RuntimeProxy()
