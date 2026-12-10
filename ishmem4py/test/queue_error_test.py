# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise native exception translation in a separate CTest/launcher process."""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from ishmem4py._lib import RUNTIME, _NativeRuntime, _queue_error_checker
from utils import expect_equal, expect_true

import ishmem4py as ishmem


def expect_error(exception, text, call):
    try:
        call()
    except exception as error:
        expect_true(f"expected {text!r} in {error!r}", text in str(error))
        return str(error)
    raise AssertionError(f"expected {exception.__name__}: {text}")


def bind_helper(path):
    helper = ctypes.CDLL(str(Path(path).resolve()))
    helper.ishmem4py_test_last_error.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    helper.ishmem4py_test_last_error.restype = ctypes.c_size_t
    check = _queue_error_checker(helper.ishmem4py_test_last_error)
    for name, arguments in {
        "ishmem4py_test_fail": [ctypes.c_int],
        "ishmem4py_test_submit_failure": [ctypes.c_void_p, ctypes.c_int, ctypes.c_int],
        "ishmem4py_test_wait_copy": [ctypes.c_void_p],
    }.items():
        function = getattr(helper, name)
        function.argtypes = arguments
        function.restype = ctypes.c_int
        function.errcheck = check
    return helper


def test_native_errors(helper):
    for kind, exception, text in (
        (1, ishmem.IshmemError, "SYCL"),
        (2, MemoryError, "bad_alloc"),
        (3, ishmem.IshmemError, "injected standard failure"),
        (4, ishmem.IshmemError, "unknown C++ exception"),
        (5, ishmem.IshmemError, "[truncated]"),
    ):
        message = expect_error(exception, text, lambda kind=kind: helper.ishmem4py_test_fail(kind))
        expect_true("operation included", "ishmem4py_test_fail failed:" in message)
        helper.ishmem4py_test_fail(0)
        expect_equal("success clears old error", helper.ishmem4py_test_last_error(None, 0), 0)

    # Delay reading until both threads have recorded different failures. Using
    # [] obtains a separate ctypes function without the automatic errcheck.
    raw_fail = helper["ishmem4py_test_fail"]
    raw_fail.argtypes = [ctypes.c_int]
    raw_fail.restype = ctypes.c_int
    barrier = threading.Barrier(2)

    def worker(kind):
        status = raw_fail(kind)
        barrier.wait(timeout=10)
        buffer = ctypes.create_string_buffer(4096)
        helper.ishmem4py_test_last_error(buffer, len(buffer))
        return status, buffer.value.decode()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker, 2)
        second = pool.submit(worker, 3)
        expect_equal("allocation status isolated", first.result()[0], 2)
        expect_equal("runtime status isolated", second.result()[0], 1)
        expect_true("allocation message isolated", "bad_alloc" in first.result()[1])
        expect_equal("runtime message isolated", second.result()[1], "injected standard failure")


def test_abi_rejection():
    # Reject old/mismatched bridges before looking up or invoking changed APIs.
    class OldBridge:
        pass

    class WrongBridge:
        @staticmethod
        def ishmem4py_queue_abi_version():
            return -1

    runtime = object.__new__(_NativeRuntime)
    runtime.path = "unused"
    for bridge in (OldBridge(), WrongBridge()):
        with (
            patch("ishmem4py._lib._candidate_shims", return_value=[("old-bridge", True)]),
            patch("ishmem4py._lib.ctypes.CDLL", return_value=bridge),
        ):
            runtime._load_queue_bridge()
        expect_error(RuntimeError, "queue bridge", lambda: runtime.ishmem4py_queue_wait(None))
        expect_true("no partially bound functions", not hasattr(runtime, "_queue_bridge"))
        runtime.drain_released_queues()  # Host-only finalization needs no bridge.


def test_queue_errors(helper):
    # Real public methods exercise ctypes errcheck on production bridge calls.
    for in_order in (True, False):
        q = ishmem.Queue(in_order=in_order)
        healthy = ishmem.Queue(in_order=in_order)
        helper.ishmem4py_test_submit_failure(q.sycl_queue, 1, 2)
        healthy.wait()  # Errors from q must not contaminate another queue.
        message = expect_error(ishmem.IshmemError, "asynchronous SYCL", q.wait)
        expect_true("both failures reported", "2 asynchronous" in message)
        expect_true("original message preserved", "injected SYCL failure" in message)
        expect_true("native code preserved", "SYCL sycl:" in message)
        q.wait()  # Consumed errors must not be raised a second time.

        helper.ishmem4py_test_submit_failure(q.sycl_queue, 1, 1)
        helper.ishmem4py_test_wait_copy(q.sycl_queue)
        healthy.wait()
        expect_error(ishmem.IshmemError, "injected SYCL failure", q.wait)
        q.wait()

        # No Python exception can be delivered by __del__, but pending async
        # failures must not invoke the default terminating SYCL handler.
        doomed = ishmem.Queue(in_order=in_order)
        helper.ishmem4py_test_submit_failure(doomed.sycl_queue, 1, 1)
        del doomed
        gc.collect()

    class NullQueue:
        sycl_queue = 0

    for name, args in (
        ("ishmem4py_queue_wait", (None,)),
        ("ishmem4py_queue_is_in_order", (None, ctypes.byref(ctypes.c_int()))),
        ("ishmem4py_queue_create", (1, None, None)),
        ("ishmem4py_quiet_on_queue", (None,)),
        ("ishmem4py_putmem_on_queue", (None, None, 0, 0, None)),
        ("ishmem4py_getmem_on_queue", (None, None, 0, 0, None)),
    ):
        expect_error(
            ishmem.IshmemError, name, lambda name=name, args=args: getattr(RUNTIME, name)(*args)
        )
    expect_error(ValueError, "non-zero", lambda: ishmem.quiet(queue=NullQueue()))
    healthy.wait()
    expect_equal(
        "successful bridge call clears old error", RUNTIME.ishmem4py_queue_last_error(None, 0), 0
    )


def main():
    helper = bind_helper(sys.argv[1])
    test_native_errors(helper)
    test_abi_rejection()
    ishmem.init()
    try:
        test_queue_errors(helper)
    finally:
        # Errors from the discarded queues are reported here, after draining
        # all of them. A retry must finalize successfully without stale errors.
        expect_error(ishmem.IshmemError, "injected SYCL failure", ishmem.finalize)
        expect_equal(
            "failed drain leaves runtime initialized",
            ishmem.init_status(),
            ishmem.InitStatus.INITIALIZED,
        )
        ishmem.finalize()
    print("Queue exception tests passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
