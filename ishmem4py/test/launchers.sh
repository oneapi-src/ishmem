#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause
# Source the installed stack's environment before running this script.
set -uo pipefail

TEST_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXAMPLES_DIR=$TEST_DIR/../examples
NPROCS=${NPROCS:-2}
TEST_TIMEOUT=${TEST_TIMEOUT:-90}
LOG_DIR=${LOG_DIR:-$(mktemp -d /tmp/ishmem-launchers.XXXXXX)}
mkdir -p "$LOG_DIR"
export SHMEM_SYMMETRIC_SIZE=${SHMEM_SYMMETRIC_SIZE:-512M}
export ISHMEM_SYMMETRIC_SIZE=${ISHMEM_SYMMETRIC_SIZE:-512M}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
failures=0
printf 'runtime\tlauncher\ttest\tstatus\n' >"$LOG_DIR/results.tsv"

for runtime in ${RUNTIMES:-openshmem mpi}; do
    export ISHMEM_RUNTIME=$runtime
    for launcher in ${LAUNCHERS:-torchrun mpirun}; do
        case $launcher in
        torchrun)
            command=(python -m torch.distributed.run --standalone --nnodes=1
                --nproc-per-node="$NPROCS" --max-restarts=0)
            ;;
        mpirun) command=(mpirun -n "$NPROCS" ishmrun python -u) ;;
        *)
            echo "Unknown launcher: $launcher" >&2
            exit 2
            ;;
        esac
        for test in launcher_test init_fini ring_put_get fenced_put dot_product benchmark_p2p; do
            script=$EXAMPLES_DIR/$test.py
            args=()
            [[ $test != launcher_test ]] || script=$TEST_DIR/$test.py
            [[ $test != benchmark_p2p ]] || args=(--nbytes "${BENCHMARK_NBYTES:-4194304}")
            log=$LOG_DIR/$runtime-$launcher-$test.log
            echo "RUN $runtime $launcher $test ($NPROCS workers)"
            timeout --kill-after=5s "${TEST_TIMEOUT}s" "${command[@]}" "$script" "${args[@]}" >"$log" 2>&1
            result=$?
            if ((result == 0)); then
                status=PASS
            else
                status=FAIL:$result
                failures=$((failures + 1))
                tail -15 "$log"
            fi
            echo "$status $runtime $launcher $test"
            printf '%s\t%s\t%s\t%s\n' "$runtime" "$launcher" "$test" "$status" >>"$LOG_DIR/results.tsv"
        done
    done
done
echo "Logs and results: $LOG_DIR"
((failures == 0))
