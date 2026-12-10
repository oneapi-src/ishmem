# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Check allocation device selection without initializing a native runtime."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ishmem4py as ishmem
from ishmem4py import _common, _resource, init_fini, memory
from ishmem4py import torch as torch_interop


class AllocationDeviceTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Mock()
        self.runtime.ishmem4py_malloc.return_value = 4096
        for target, name, value in (
            (init_fini, "RUNTIME", self.runtime),
            (_resource, "RUNTIME", self.runtime),
            (_common, "_initialized", False),
            (_common, "_finalized", False),
            (_common, "_init_device_id", None),
            (_common, "_live_allocations", {}),
            (_resource.IshmemMemoryResource, "_instance", None),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def check_allocation_device(self, expected):
        buf = ishmem.buffer(16)
        try:
            self.assertEqual(buf.device_id, expected)
            self.assertEqual(buf.__dlpack_device__(), (14, expected))
            self.assertIs(buf.memory_resource, ishmem.IshmemMemoryResource())
            borrowed = ishmem.Buffer.from_handle(buf.ptr, buf.size)
            self.assertEqual(borrowed.device_id, expected)
        finally:
            ishmem.free(buf)

    def test_native_default_without_torch(self):
        with patch.object(init_fini, "_import_torch", side_effect=AssertionError("imports torch")):
            ishmem.init(launcher="native")
            self.check_allocation_device(0)
        self.runtime.ishmem4py_init.assert_called_once_with()

    def test_native_negative_default(self):
        ishmem.init(device_id=-1, launcher="native")
        self.check_allocation_device(0)
        self.runtime.ishmem4py_init_with_device.assert_called_once_with(-1)

    def test_native_explicit_device(self):
        ishmem.init(device_id=3, launcher="native")
        self.check_allocation_device(3)
        self.runtime.ishmem4py_init_with_device.assert_called_once_with(3)

    def test_torchrun_device(self):
        torch = SimpleNamespace(xpu=Mock())
        torch.xpu.device_count.return_value = 4
        env = {
            "RANK": "1",
            "WORLD_SIZE": "4",
            "LOCAL_RANK": "1",
            "MASTER_ADDR": "127.0.0.1",
            "ISHMEM_RUNTIME": "openshmem",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(init_fini, "_import_torch", return_value=torch),
        ):
            ishmem.init(launcher="torchrun")
            torch.xpu.set_device.assert_called_once_with(1)
            torch.xpu.current_device.return_value = 2
            self.check_allocation_device(1)
        self.runtime.ishmem4py_init_from_launcher.assert_called_once_with(1, 1, 4)

    def test_allocation_device_arguments_rejected_before_allocation(self):
        for allocate in (ishmem.tensor, torch_interop.tensor):
            with self.subTest(allocate=allocate), self.assertRaises(TypeError):
                allocate(4, device="xpu:1")
        for allocate in (ishmem.buffer, memory.buffer):
            with self.subTest(allocate=allocate), self.assertRaises(TypeError):
                allocate(4, device_id=1)
        with self.assertRaises(TypeError):
            ishmem.IshmemMemoryResource(device_id=1)
        with self.assertRaises(TypeError):
            ishmem.IshmemMemoryResource(1)
        self.assertEqual(self.runtime.mock_calls, [])

    def test_resource_requires_initialization(self):
        with self.assertRaises(ishmem.IshmemStateError):
            ishmem.IshmemMemoryResource()


if __name__ == "__main__":
    unittest.main()
