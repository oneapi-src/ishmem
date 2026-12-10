#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Check that every public ishmem4py name is documented in the API reference.

The API reference is a set of hand-maintained pages, so a name added to
``__all__`` without a matching directive silently disappears from the docs.
This test is what keeps the two in sync. It is import-only: it never
initializes Intel SHMEM, so it needs no launcher and no devices.
"""

import re
import sys
from pathlib import Path

import ishmem4py.torch

import ishmem4py

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs" / "programming-guide"

# ``.. autofunction:: name``, ``.. py:data:: name``, and friends.
_DIRECTIVE = re.compile(
    r"^\.\.\s+(?:py:)?(?:auto)?(?:function|class|exception|data|attribute|method)::\s+([\w.]+)",
    re.MULTILINE,
)


def documented_names() -> set[str]:
    """Collect every object name declared by an API reference page."""
    names = set()
    for page in sorted(DOCS_DIR.glob("ishmem4py*.rst")):
        for match in _DIRECTIVE.finditer(page.read_text()):
            names.add(match.group(1).rsplit(".", 1)[-1])
    return names


def main() -> int:
    if not DOCS_DIR.is_dir():
        print(f"SKIP: documentation directory not found at {DOCS_DIR}")
        return 77

    documented = documented_names()
    if not documented:
        print(f"FAIL: no autodoc directives found under {DOCS_DIR}")
        return 1

    public = set(ishmem4py.__all__) - {"__version__"}
    public |= set(ishmem4py.torch.__all__)

    missing = sorted(public - documented)
    for name in missing:
        print(f"FAIL: ishmem4py.{name} is public but not documented in the API reference")

    # A directive naming something that is no longer public is just as broken:
    # the build stays green while the page documents an API nobody can call.
    known_module_names = {"ishmem4py", "torch"}
    stale = sorted(documented - public - known_module_names)
    for name in stale:
        print(f"FAIL: the API reference documents {name}, which is not public")

    if missing or stale:
        return 1

    print(f"PASS: all {len(public)} public names are documented")
    return 0


if __name__ == "__main__":
    sys.exit(main())
