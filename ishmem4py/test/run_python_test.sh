#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

# The build tree can be moved to a test machine without its configured Python.
strict=0
if [[ ${1:-} == --strict ]]; then
    strict=1
    shift
fi
python_executable=$1
shift
if ! command -v "$python_executable" >/dev/null 2>&1; then
    if [[ $strict == 1 ]]; then
        echo "ERROR: Python interpreter is required but unavailable: $python_executable" >&2
        exit 1
    fi
    echo "SKIP: Python interpreter is unavailable: $python_executable"
    exit 77
fi
if [[ $strict == 0 ]]; then
    exec "$python_executable" "$@"
fi

"$python_executable" "$@"
status=$?
if [[ $status == 77 ]]; then
    echo "ERROR: test skipped, but ISHMEM4PY_TEST_STRICT requires it to run: $*" >&2
    exit 1
fi
exit "$status"
