# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Invalid launch configuration must fail before entering native collectives."""

import os
import unittest
from unittest.mock import patch

import ishmem4py as ishmem


class LauncherValidationTest(unittest.TestCase):
    def test_invalid_launcher(self):
        with self.assertRaisesRegex(ValueError, "launcher must"):
            ishmem.init(launcher="invalid")

    def test_invalid_environment(self):
        valid = {
            "TORCHELASTIC_RUN_ID": "test",
            "RANK": "0",
            "WORLD_SIZE": "2",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "ISHMEM_RUNTIME": "openshmem",
        }
        cases = [
            ("RANK", None, "integer RANK"),
            ("WORLD_SIZE", "abc", "integer WORLD_SIZE"),
            ("RANK", "-1", "RANK < WORLD_SIZE"),
            ("RANK", "2", "RANK < WORLD_SIZE"),
            ("WORLD_SIZE", "0", "RANK < WORLD_SIZE"),
            ("WORLD_SIZE", str(2**31), "RANK < WORLD_SIZE"),
            ("LOCAL_RANK", "-1", "LOCAL_RANK < WORLD_SIZE"),
            ("LOCAL_RANK", "2", "LOCAL_RANK < WORLD_SIZE"),
            ("MASTER_ADDR", "", "requires MASTER_ADDR"),
            ("ISHMEM_RUNTIME", "pmi", "requires ISHMEM_RUNTIME"),
        ]
        for key, value, message in cases:
            env = valid.copy()
            if value is None:
                del env[key]
            else:
                env[key] = value
            with self.subTest(key=key, value=value), patch.dict(os.environ, env, clear=True):
                with self.assertRaisesRegex(ValueError, message):
                    ishmem.init()
                self.assertEqual(ishmem.init_status(), ishmem.InitStatus.UNINITIALIZED)


if __name__ == "__main__":
    unittest.main()
