# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Check queued buffer borrowing without submitting host pointers to a GPU."""

from __future__ import annotations

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ishmem4py import Buffer, rma


class QueueCopyTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Mock()
        runtime_patch = patch.object(rma, "RUNTIME", self.runtime)
        init_patch = patch.object(rma, "_require_initialized")
        runtime_patch.start()
        init_patch.start()
        self.addCleanup(runtime_patch.stop)
        self.addCleanup(init_patch.stop)
        # Borrowed symmetric handle; the mocked runtime never dereferences it.
        self.symmetric = Buffer.from_handle(4096, 16)
        self.queue = SimpleNamespace(sycl_queue=1234)

    def test_queued_readonly_sources_rejected_before_submission(self):
        sources = (
            b"abcd",
            memoryview(b"abcd"),
            memoryview(bytearray(b"abcd")).toreadonly(),
        )
        for operation in (rma.put, rma.putmem):
            for source in sources:
                for size in (0, 4):
                    with (
                        self.subTest(operation=operation.__name__, source=source, size=size),
                        self.assertRaisesRegex(TypeError, "temporary copy"),
                    ):
                        operation(self.symmetric, source, pe=0, size=size, queue=self.queue)
        self.assertEqual(self.runtime.mock_calls, [])

    def test_host_readonly_source_copy_valid_during_call(self):
        def consume(dest, src, size, pe):
            self.assertEqual(ctypes.string_at(src.value, size), b"bcd")

        self.runtime.ishmem4py_putmem.side_effect = consume
        for operation in (rma.put, rma.putmem):
            for source in (b"abcd", memoryview(bytearray(b"abcd")).toreadonly()):
                self.assertEqual(operation(self.symmetric, source, pe=0, src_offset=1), 3)
        self.assertEqual(self.runtime.ishmem4py_putmem.call_count, 4)

    def test_queued_writable_source_borrows_original_storage(self):
        storage = bytearray(b"abcd")
        address = ctypes.addressof((ctypes.c_char * len(storage)).from_buffer(storage))
        for operation in (rma.put, rma.putmem):
            for source in (storage, memoryview(storage)):
                with self.subTest(operation=operation.__name__, source=source):
                    self.assertEqual(
                        operation(self.symmetric, source, pe=0, src_offset=1, queue=self.queue),
                        3,
                    )
                    args = self.runtime.ishmem4py_putmem_on_queue.call_args.args
                    self.assertEqual((args[1].value, args[2]), (address + 1, 3))

    def test_queued_get_borrows_writable_destination(self):
        storage = bytearray(4)
        for operation in (rma.get, rma.getmem):
            self.assertEqual(
                operation(
                    memoryview(storage), self.symmetric, pe=0, dest_offset=1, queue=self.queue
                ),
                3,
            )
            args = self.runtime.ishmem4py_getmem_on_queue.call_args.args
            # Simulate completion after the Python wrapper has returned. The
            # caller still holds storage, so writes must reach that allocation.
            ctypes.memmove(args[0].value, b"xyz", args[2])
            self.assertEqual(storage, b"\x00xyz")
        with self.assertRaisesRegex(ValueError, "writable"):
            rma.get(b"abcd", self.symmetric, pe=0, queue=self.queue)

    def test_queued_symmetric_sources_and_empty_noop(self):
        for operation in (rma.put, rma.putmem):
            self.assertEqual(
                operation(self.symmetric, self.symmetric, pe=0, src_offset=4, queue=self.queue),
                12,
            )
            args = self.runtime.ishmem4py_putmem_on_queue.call_args.args
            self.assertEqual((args[1].value, args[2]), (4100, 12))
        self.runtime.reset_mock()
        self.assertEqual(rma.put(self.symmetric, bytearray(), pe=0, queue=self.queue), 0)
        self.assertEqual(rma.get(bytearray(), self.symmetric, pe=0, queue=self.queue), 0)
        self.assertEqual(self.runtime.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
