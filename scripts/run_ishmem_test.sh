#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

# run_ishmem_test.sh — Run a test/unit, test/performance, or examples binary under
# IBGDA/IBRC with rank/GPU/NIC pinning
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# BUILD_DIR in the environment selects a build tree unrelated to this script's
# location.  When it is user-supplied and already configured, take the source
# tree from its CMake cache so binaries and sources stay consistent.
BUILD_DIR_OVERRIDE=0
[[ -n "${BUILD_DIR:-}" ]] && BUILD_DIR_OVERRIDE=1
BUILD_DIR="$(realpath -m "${BUILD_DIR:-${REPO_ROOT}/build}")"
if ((BUILD_DIR_OVERRIDE)) && [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    cached_src="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt")"
    [[ -n "${cached_src}" && -d "${cached_src}" ]] && REPO_ROOT="$(cd "${cached_src}" && pwd)"
fi

OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/benchmark_results}"

MAX_GROUPS="${MAX_GROUPS:-256}"
TIMEOUT="${TIMEOUT:-600}"
HEAP_SIZE="${HEAP_SIZE:-4294967296}"
GPU_A="${GPU_A:-4}"
GPU_B="${GPU_B:-6}"
NIC_A="${NIC_A:-${GPU_A}}"
NIC_B="${NIC_B:-${GPU_B}}"
MODE="${MODE:-both}"
NPES="${NPES:-2}"
DB_BATCH_SIZE="${DB_BATCH_SIZE:-16}"
ENABLE_IBGDA="${ENABLE_IBGDA:-1}"
ISHMEM_DEBUG_LEVEL="${ISHMEM_DEBUG_LEVEL:-0}"
TEST_DIR="${TEST_DIR:-unit}"
TEST_NAME=""
LIST=0
declare -a TEST_ARGS=()

usage() {
    cat <<EOF
Usage: $0 [options] [DIR/]NAME

Run a test binary under one or both transport modes with rank/GPU/NIC pinning.

Positional:
  [DIR/]NAME        Test to run; DIR prefix overrides --dir
                    (e.g. ibgda_nbi_put_get, performance/put_nbi_bw, examples/4_pi)

Options:
  --dir DIR         Source directory: unit, performance, or examples (default: ${TEST_DIR})
  --test NAME       Same as the positional [DIR/]NAME
  --mode MODE       Run ibgda, ibrc, or both (default: ${MODE})
  --list            List the tests available in DIR and exit
  --help            Show this help

Anything after a bare -- is forwarded to the test binary.

Directories map to test/unit, test/performance, and examples.  The script does
not build anything: configure BUILD_DIR with -DBUILD_UNIT_TESTS=ON,
-DBUILD_PERF_TESTS=ON, or -DBUILD_EXAMPLES=ON (and -DENABLE_IBGDA=ON for the
IBGDA tests) and build it first.

Environment:
  MAX_GROUPS TIMEOUT OUTPUT_DIR TEST_DIR
  GPU_A GPU_B NIC_A NIC_B HEAP_SIZE NPES
  BUILD_DIR           Build tree to use (default: ${REPO_ROOT}/build).  May live
                      outside the repo; if it is already configured, its CMake
                      cache decides which source tree is used.
  GPU_A NIC_A         ZE_AFFINITY_MASK and mlx5_<N> NIC for rank 0
  GPU_B NIC_B         The same for every other rank, so NPES > 2 puts all ranks
                      but rank 0 on one GPU and NIC
  MAX_GROUPS          -> ISHMEM_IBGDA_QPS_PER_PE
  DB_BATCH_SIZE       -> ISHMEM_IBGDA_DB_BATCH_SIZE (default 16)
  ENABLE_IBGDA        -> ISHMEM_IB_ENABLE_IBGDA (default 1; 0 = true IBRC baseline)
  ISHMEM_DEBUG_LEVEL  -> ISHMEM_DEBUG (default 0)

Note: --mode ibrc only flips ISHMEM_IBGDA_DIRECT_DOORBELL to 0, i.e. IBGDA with
the CPU-assisted doorbell.  For a real IBRC baseline set ENABLE_IBGDA=0.
EOF
}

# Resolve a directory key into source dir, build dir, label, and the CMake
# option that builds it.
resolve_dir() {
    case "$1" in
    unit | test/unit)
        SRC_SUBDIR="test/unit"
        BIN_SUBDIR="test/unit"
        DIR_LABEL="Unit test"
        BUILD_OPTION="BUILD_UNIT_TESTS"
        ;;
    perf | performance | test/performance)
        SRC_SUBDIR="test/performance"
        BIN_SUBDIR="test/performance"
        DIR_LABEL="Performance test"
        BUILD_OPTION="BUILD_PERF_TESTS"
        ;;
    example | examples)
        SRC_SUBDIR="examples"
        BIN_SUBDIR="examples"
        DIR_LABEL="Example"
        BUILD_OPTION="BUILD_EXAMPLES"
        ;;
    *)
        echo "Unknown directory: $1 (expected unit, performance, or examples)" >&2
        return 1
        ;;
    esac
}

while (($# > 0)); do
    case "$1" in
    --dir)
        [[ $# -ge 2 ]] || {
            echo "--dir requires a value" >&2
            exit 2
        }
        TEST_DIR="$2"
        shift 2
        ;;
    --dir=*)
        TEST_DIR="${1#*=}"
        shift
        ;;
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
    --test)
        [[ $# -ge 2 ]] || {
            echo "--test requires a value" >&2
            exit 2
        }
        TEST_NAME="$2"
        shift 2
        ;;
    --test=*)
        TEST_NAME="${1#*=}"
        shift
        ;;
    --list)
        LIST=1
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
    -*)
        echo "Unknown option: $1" >&2
        usage >&2
        exit 2
        ;;
    *)
        [[ -z "${TEST_NAME}" ]] || {
            echo "Unexpected argument: $1" >&2
            usage >&2
            exit 2
        }
        TEST_NAME="$1"
        shift
        ;;
    esac
done

# A DIR/ prefix on the name wins over --dir, so `performance/put_nbi_bw` is enough.
if [[ "${TEST_NAME}" == */* ]]; then
    TEST_DIR="${TEST_NAME%/*}"
    TEST_NAME="${TEST_NAME##*/}"
fi
TEST_NAME="${TEST_NAME%.cpp}"

resolve_dir "${TEST_DIR}" || {
    usage >&2
    exit 2
}
SRC_DIR="${REPO_ROOT}/${SRC_SUBDIR}"

# List the tests that are built, not every source file: IBGDA-only sources are
# not built in an ENABLE_IBGDA=OFF tree.
list_tests() {
    local f
    for f in "${SRC_DIR}"/*.cpp; do
        [[ -e "${f}" ]] || continue
        f="$(basename "${f}" .cpp)"
        [[ -x "${BUILD_DIR}/${BIN_SUBDIR}/${f}" ]] && echo "${f}"
    done
    return 0
}

if ((LIST)); then
    echo "Built tests in ${BUILD_DIR}/${BIN_SUBDIR}:"
    list_tests | sed 's/^/  /'
    exit 0
fi

if [[ -z "${TEST_NAME}" ]]; then
    echo "A test name is required" >&2
    usage >&2
    exit 2
fi

TEST_BIN="${BUILD_DIR}/${BIN_SUBDIR}/${TEST_NAME}"
if [[ ! -x "${TEST_BIN}" ]]; then
    if [[ -f "${SRC_DIR}/${TEST_NAME}.cpp" ]]; then
        echo "${TEST_BIN} is not built.  Configure ${BUILD_DIR} with -D${BUILD_OPTION}=ON" >&2
        echo "(plus -DENABLE_IBGDA=ON for IBGDA tests) and build target ${TEST_NAME}." >&2
    else
        echo "No such test: ${SRC_SUBDIR}/${TEST_NAME}.cpp" >&2
        echo "Built tests in ${BUILD_DIR}/${BIN_SUBDIR}:" >&2
        list_tests | sed 's/^/  /' >&2
    fi
    exit 2
fi

mkdir -p "${OUTPUT_DIR}"

# Run one test binary under one transport mode, using rank/GPU/NIC pinning.
#   run_test <test_name> <mode> <direct_doorbell> [test args...]
run_test() {
    local test_name="$1"
    local mode="$2"
    local direct_doorbell="$3"
    shift 3
    local test_bin="${BUILD_DIR}/${BIN_SUBDIR}/${test_name}"
    local result_file="${OUTPUT_DIR}/${test_name}_${mode}_output.txt"

    echo "========================================="
    echo " ${DIR_LABEL} (${test_name}): ${mode^^}"
    echo "========================================="
    echo "GPU: ${GPU_A}/${GPU_B}, NIC: mlx5_${NIC_A}/mlx5_${NIC_B}"
    echo "npes=${NPES} args=${*:-<none>}"
    echo "ibgda=${ENABLE_IBGDA} direct_doorbell=${direct_doorbell} qps_per_pe=${MAX_GROUPS} db_batch=${DB_BATCH_SIZE}"
    echo ""

    local status=0
    timeout "${TIMEOUT}" mpirun -n "${NPES}" \
        -genv ISHMEM_IB_ENABLE_IBGDA "${ENABLE_IBGDA}" \
        -genv ISHMEM_IBGDA_DIRECT_DOORBELL "${direct_doorbell}" \
        -genv ISHMEM_ENABLE_GPU_IPC 0 \
        -genv ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP 0 \
        -genv ISHMEM_SYMMETRIC_SIZE "${HEAP_SIZE}" \
        -genv ZE_ENABLE_PCI_ID_DEVICE_ORDER 1 \
        -genv ISHMEM_IBGDA_QPS_PER_PE "${MAX_GROUPS}" \
        -genv ISHMEM_IBGDA_DB_BATCH_SIZE "${DB_BATCH_SIZE}" \
        -genv I_MPI_FABRICS shm \
        -genv ISHMEM_DEBUG "${ISHMEM_DEBUG_LEVEL}" \
        bash -c '
            if [[ "$PMI_RANK" == "0" ]]; then
                export ZE_AFFINITY_MASK="$1"
                export ISHMEM_IBGDA_NIC="mlx5_$2"
            else
                export ZE_AFFINITY_MASK="$3"
                export ISHMEM_IBGDA_NIC="mlx5_$4"
            fi
            exec "$5" "${@:6}"
        ' run_ishmem_test \
        "${GPU_A}" "${NIC_A}" "${GPU_B}" "${NIC_B}" "${test_bin}" "$@" |
        tee "${result_file}" || status=$?

    echo "Raw output: ${result_file}"
    echo ""
    return "${status}"
}

run_target() { run_test "${TEST_NAME}" "$1" "$2" "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}"; }

case "${MODE}" in
ibgda) run_target ibgda 1 ;;
ibrc) run_target ibrc 0 ;;
both)
    run_target ibgda 1
    run_target ibrc 0
    ;;
*)
    echo "--mode must be ibgda, ibrc, or both" >&2
    usage >&2
    exit 2
    ;;
esac
