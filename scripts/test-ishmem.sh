#!/bin/bash

set -e

BASE_DIR=$(dirname $(dirname $(dirname $(dirname $(realpath "${BASH_SOURCE[0]}")))))
REPO_DIR=$(realpath -m ${REPO_DIR:-${BASE_DIR}/repos})
BUILD_DIR=$(realpath -m ${BUILD_DIR:-${BASE_DIR}/build})
INSTALL_DIR=$(realpath -m ${INSTALL_DIR:-${BASE_DIR}/install})

OFI_SRC=$(realpath -m ${OFI_SRC:-${REPO_DIR}/ofi})
OFI_BUILD=$(realpath -m ${OFI_BUILD:-${BUILD_DIR}/ofi})
OFI_INSTALL=$(realpath -m ${OFI_INSTALL:-${INSTALL_DIR}/ofi})

SOS_SRC=$(realpath -m ${SOS_SRC:-${REPO_DIR}/sos})
SOS_BUILD=$(realpath -m ${SOS_BUILD:-${BUILD_DIR}/sos})
SOS_INSTALL=$(realpath -m ${SOS_INSTALL:-${INSTALL_DIR}/sos})

ISHMEM_SRC=$(realpath -m ${ISHMEM_SRC:-${REPO_DIR}/ishmem})
ISHMEM_BUILD=$(realpath -m ${ISHMEM_BUILD:-${BUILD_DIR}/ishmem})
ISHMEM_INSTALL=$(realpath -m ${ISHMEM_INSTALL:-${INSTALL_DIR}/ishmem})

# Optional test list file: one entry per line: "<s|s2|s3|x> <exact-test-name>"
#   s   = skip  (not run, excluded via ctest -E)
#   s2  = skip, high priority (not run; flag for developers to fix soon)
#   s3  = skip, low priority (not run; flag for developers as backlog)
#   x   = xfail (run but expected to fail; tolerated)
# Blank lines and lines starting with '#' are ignored. Test names are
# matched exactly.
TEST_LIST=${1:-}

FAILED_SUITES=()
SKIP_TESTS=()
XFAIL_TESTS=()

# Parse the per-config test list into SKIP_TESTS and XFAIL_TESTS.
load_test_list() {
    [[ -n ${TEST_LIST} && -f ${TEST_LIST} ]] || return 0
    local flag name
    while read -r flag name _; do
        [[ -z ${flag} || ${flag} == \#* ]] && continue
        case ${flag} in
        s | s2 | s3 | S) SKIP_TESTS+=("${name}") ;;
        x | X) XFAIL_TESTS+=("${name}") ;;
        *)
            echo "::error::${TEST_LIST}: invalid flag '${flag}' for test '${name}' (expected s, s2, s3, or x)"
            exit 1
            ;;
        esac
    done <"${TEST_LIST}"
}

# Build an anchored ctest regex ("^(a|b)$") for exact matches of the given names.
names_to_regex() {
    local joined
    joined=$(printf '%s\n' "$@" | paste -sd '|' -)
    if [[ -n ${joined} ]]; then
        printf '^(%s)$' "${joined}"
    fi
    return 0
}

# Compare ctest failures for a suite against the config's xfail list.
evaluate_results() {
    local test_dir=$1 log=$2 rc=$3
    local status=0

    local failed
    failed=$(grep -E '^[[:space:]]*[0-9]+ - .+ \(.*(Failed|Timeout).*\)' "${log}" |
        sed -E 's/^[[:space:]]*[0-9]+ - (.+) \(.+\)$/\1/' || true)

    # Names of all tests that actually ran in this suite (from ctest progress
    # lines like "1/50 Test #7: 7_uid_mpcp-2 ...").
    local ran
    ran=$(sed -nE 's/^[[:space:]]*[0-9]+\/[0-9]+ Test[[:space:]]+#[0-9]+:[[:space:]]+([^[:space:]]+).*/\1/p' "${log}" || true)

    # ctest failed for a non-test reason (e.g. no tests, launcher error).
    if [[ ${rc} -ne 0 && -z ${failed} ]]; then
        echo "::error::${test_dir}: ctest exited ${rc} with no parsed test failures"
        status=1
    fi

    # Any failure not listed in xfail is a real failure.
    local t entry matched
    while IFS= read -r t; do
        [[ -z ${t} ]] && continue
        matched=0
        for entry in "${XFAIL_TESTS[@]}"; do
            [[ ${t} == "${entry}" ]] && {
                matched=1
                break
            }
        done
        if [[ ${matched} -eq 0 ]]; then
            echo "::error::${test_dir}: unexpected failure: ${t}"
            status=1
        else
            echo "    ${test_dir}: expected failure: ${t}"
        fi
    done <<<"${failed}"

    # Any xfail entry that ran in this suite but did not fail is an unexpected
    # pass. Entries that did not run here belong to other suites, so skip them.
    for entry in "${XFAIL_TESTS[@]}"; do
        grep -qxF -- "${entry}" <<<"${ran}" || continue
        if ! grep -qxF -- "${entry}" <<<"${failed}"; then
            echo "::error::${test_dir}: expected-fail test passed (update xfail list): ${entry}"
            status=1
        fi
    done

    [[ ${status} -ne 0 ]] && FAILED_SUITES+=("${test_dir}")
    return 0
}

run_test() {
    local test_dir=$1
    local timeout=${2:-30}

    echo "::group::${test_dir} test"
    local start_time=$SECONDS

    local ctest_args=(--test-dir "${ISHMEM_BUILD}/${test_dir}" --output-on-failure --timeout "${timeout}")
    local skip_regex
    skip_regex=$(names_to_regex "${SKIP_TESTS[@]}")
    if [[ -n ${skip_regex} ]]; then
        echo "    Skipping tests matching: ${skip_regex}"
        ctest_args+=(-E "${skip_regex}")
    fi

    local log
    log=$(mktemp)
    set +e
    ctest "${ctest_args[@]}" 2>&1 | tee "${log}"
    local rc=${PIPESTATUS[0]}
    set -e

    echo "::endgroup::"
    echo "    ${test_dir} test elapsed: $((SECONDS - start_time))s"

    evaluate_results "${test_dir}" "${log}" "${rc}"
    rm -f "${log}"
}

load_test_list

run_test examples
run_test test/apps/jacobi
run_test test/unit

# Only present when the build enabled BUILD_PYTHON_BINDINGS. These need a longer
# timeout than the compiled suites: each one pays interpreter startup and, for
# the torch tests, the cost of importing torch before ishmem_init runs.
if [[ -d ${ISHMEM_BUILD}/ishmem4py ]]; then
    run_test ishmem4py 300
fi

if [[ ${#FAILED_SUITES[@]} -gt 0 ]]; then
    echo "::error::Test failures in: ${FAILED_SUITES[*]}"
    exit 1
fi

echo "All test suites passed (expected failures tolerated)"
