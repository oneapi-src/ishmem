# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise optional dependencies without initializing SHMEM or a GPU."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from utils import optional_torch_xpu, require_torch_xpu

TEST_DIR = Path(__file__).resolve().parent
TORCH_TESTS = (
    "torch_buffer_test.py",
    "torch_queue_get_test.py",
    "torch_queue_put_test.py",
    "torch_ring_tensor_test.py",
    "torch_tensor_test.py",
    "launcher_test.py",
)


class TestDependenciesTest(unittest.TestCase):
    def check_torch_scripts_unavailable(self, torch_module):
        # Override any real torch installation so these checks work on both
        # GPU workers and machines without PyTorch. Use real test entry points
        # to verify that the guard runs before imports or native initialization
        # can fail for unrelated reasons.
        import ishmem4py

        with tempfile.TemporaryDirectory() as temporary:
            Path(temporary, "torch.py").write_text(torch_module)
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                (temporary, str(Path(ishmem4py.__file__).resolve().parent.parent))
            )
            for script in TORCH_TESTS:
                for strict in (False, True):
                    with self.subTest(script=script, strict=strict):
                        result = subprocess.run(
                            [
                                "bash",
                                str(TEST_DIR / "run_python_test.sh"),
                                *(["--strict"] if strict else []),
                                sys.executable,
                                str(TEST_DIR / script),
                            ],
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        self.assertEqual(
                            result.returncode, 1 if strict else 77, result.stdout + result.stderr
                        )
                        self.assertIn("SKIP:", result.stdout)
                        if strict:
                            self.assertIn("ISHMEM4PY_TEST_STRICT", result.stderr)

    def test_missing_torch_skips_scripts(self):
        self.check_torch_scripts_unavailable(
            "raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n"
        )

    def test_unavailable_xpu_skips_scripts(self):
        self.check_torch_scripts_unavailable(
            "from types import SimpleNamespace\nxpu = SimpleNamespace(is_available=lambda: False)\n"
        )

    def test_older_cpu_torch_without_xpu_skips_scripts(self):
        self.check_torch_scripts_unavailable("# CPU-only torch without an xpu attribute\n")

    def test_available_torch_is_returned(self):
        torch = SimpleNamespace(xpu=SimpleNamespace(is_available=lambda: True))
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertIs(require_torch_xpu(), torch)

    def test_broken_torch_is_not_skipped(self):
        for error in (
            ModuleNotFoundError("missing torch dependency", name="torch_backend"),
            ImportError("incompatible torch extension"),
            OSError("missing shared library"),
        ):
            with (
                self.subTest(error=error),
                patch("builtins.__import__", side_effect=error),
                self.assertRaises(type(error)),
            ):
                optional_torch_xpu()

    def test_missing_python(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = str(Path(temporary, "missing python"))
            for strict in (False, True):
                with self.subTest(strict=strict):
                    result = subprocess.run(
                        [
                            "bash",
                            str(TEST_DIR / "run_python_test.sh"),
                            *(["--strict"] if strict else []),
                            missing,
                            "unused.py",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 1 if strict else 77)
                    self.assertIn(missing, result.stdout + result.stderr)

    def test_python_arguments_and_exit_status(self):
        for strict in (False, True):
            for status in (0, 1, 2, 77):
                with self.subTest(strict=strict, status=status):
                    result = subprocess.run(
                        [
                            "bash",
                            str(TEST_DIR / "run_python_test.sh"),
                            *(["--strict"] if strict else []),
                            sys.executable,
                            "-c",
                            "import sys; print(sys.argv[1]); sys.exit(int(sys.argv[2]))",
                            "argument with spaces",
                            str(status),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    expected = 1 if strict and status == 77 else status
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertEqual(result.stdout.strip(), "argument with spaces")


if __name__ == "__main__":
    unittest.main()
