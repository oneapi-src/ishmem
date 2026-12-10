#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

# put_nbi_bw_scaling_bench.sh — NBI PUT BW scaling: 1..MAX_GROUPS WG, each WG one QP
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# BUILD_DIR in the environment selects a build tree unrelated to this script's
# location.  When it is user-supplied and already configured, take the source
# tree from its CMake cache so binaries, sources, and plots stay consistent.
BUILD_DIR_OVERRIDE=0
[[ -n "${BUILD_DIR:-}" ]] && BUILD_DIR_OVERRIDE=1
BUILD_DIR="$(realpath -m "${BUILD_DIR:-${REPO_ROOT}/build}")"
if ((BUILD_DIR_OVERRIDE)) && [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    cached_src="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt")"
    [[ -n "${cached_src}" && -d "${cached_src}" ]] && REPO_ROOT="$(cd "${cached_src}" && pwd)"
fi

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/benchmark_results}"

MAX_GROUPS="${MAX_GROUPS:-256}"
WG_SIZE="${WG_SIZE:-32}"
MIN_BYTES="${MIN_BYTES:-8}"
MAX_BYTES="${MAX_BYTES:-1048576}"
PLOT=0
MODE="${MODE:-both}"
USE_QP=1
UNIT_TEST=""
declare -a TEST_ARGS=()

# Launching, pinning, and the ISHMEM environment live in run_ishmem_test.sh;
# hand it the resolved build and output trees so both scripts agree on them.
RUNNER="${SCRIPT_DIR}/run_ishmem_test.sh"
export BUILD_DIR OUTPUT_DIR MAX_GROUPS

usage() {
    cat <<EOF
Usage: $0 [options]

Run the NBI PUT bandwidth scaling benchmark (QP-specific APIs by default) and
optionally generate PNG plots.

Options:
  --mode MODE       Run ibgda, ibrc, or both (default: ${MODE})
  --qp              Use QP-specific benchmark put_nbi_bw_scaling_qp (default)
  --no-qp           Use original put_nbi_bw_scaling benchmark
  --test NAME       Run test/unit/NAME instead of the benchmark (e.g. ibgda_nbi_put_get);
                    same as scripts/run_ishmem_test.sh --mode MODE NAME
  --plot            Also generate bandwidth PNG plots (needs python3 with matplotlib)
  --no-plot         Run benchmark only; skip PNG generation (default)
  --help            Show this help

Anything after a bare -- is forwarded to the --test binary.

The benchmark must already be built: configure BUILD_DIR with
-DBUILD_PERF_TESTS=ON -DENABLE_IBGDA=ON.

Environment:
  MAX_GROUPS WG_SIZE MIN_BYTES MAX_BYTES OUTPUT_DIR
  BUILD_DIR   Build tree to use (default: ${REPO_ROOT}/build).  May live outside
              the repo; if it is already configured, its CMake cache decides
              which source tree is used.
  TIMEOUT GPU_A GPU_B NIC_A NIC_B HEAP_SIZE NPES DB_BATCH_SIZE ENABLE_IBGDA
  ISHMEM_DEBUG_LEVEL
              Passed through to run_ishmem_test.sh; see its --help.
EOF
}

while (($# > 0)); do
    case "$1" in
    --mode)
        [[ $# -ge 2 ]] || {
            echo "--mode requires a value" >&2
            exit 2
        }
        MODE="$2"
        shift 2
        ;;
    --mode=*)
        MODE="${1#*=}"
        shift
        ;;
    --qp)
        USE_QP=1
        shift
        ;;
    --no-qp)
        USE_QP=0
        shift
        ;;
    --test)
        [[ $# -ge 2 ]] || {
            echo "--test requires a value" >&2
            exit 2
        }
        UNIT_TEST="$2"
        shift 2
        ;;
    --test=*)
        UNIT_TEST="${1#*=}"
        shift
        ;;
    --plot)
        PLOT=1
        shift
        ;;
    --no-plot)
        PLOT=0
        shift
        ;;
    --)
        shift
        TEST_ARGS=("$@")
        break
        ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "Unknown option: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
done

case "${MODE}" in
ibgda) MODES=(ibgda) ;;
ibrc) MODES=(ibrc) ;;
both) MODES=(ibgda ibrc) ;;
*)
    echo "--mode must be ibgda, ibrc, or both" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ -n "${UNIT_TEST}" ]]; then
    exec "${RUNNER}" --mode "${MODE}" "unit/${UNIT_TEST}" -- "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}"
fi

if ((USE_QP)); then
    TEST_TARGET="put_nbi_bw_scaling_qp"
else
    TEST_TARGET="put_nbi_bw_scaling"
fi

# Run one mode, then plot whatever it produced.  A failing run (for example a
# failed correctness check) still gets its plot, and the failure is returned.
run_mode() {
    local mode="$1"
    local result_file="${OUTPUT_DIR}/${TEST_TARGET}_${mode}_output.txt"
    local plot_file="${OUTPUT_DIR}/${TEST_TARGET}_${mode}_bw.png"
    local status=0

    "${RUNNER}" --mode "${mode}" "performance/${TEST_TARGET}" -- \
        --max-groups "${MAX_GROUPS}" -w "${WG_SIZE}" --min "${MIN_BYTES}" -m "${MAX_BYTES}" ||
        status=$?

    if ((PLOT)) && [[ -s "${result_file}" ]]; then
        python3 "${REPO_ROOT}/scripts/plot_put_bw_scaling.py" \
            "${result_file}" "${plot_file}" \
            --max-groups "${MAX_GROUPS}" \
            --title "${TEST_TARGET} with ${mode^^}"
        echo "Bandwidth plot: ${plot_file}"
    fi
    return "${status}"
}

for mode in "${MODES[@]}"; do
    run_mode "${mode}"
done
