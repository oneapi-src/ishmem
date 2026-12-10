#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause
#
# run_ibgda_perf_matrix.sh
#
# IBGDA performance test matrix covering:
#   Operations  : put_bw, get_bw, put_nbi_bw, get_nbi_bw, amo_bw
#   Test modes  : device, device_grp1, device_multi_wg
#   Doorbell    : 0 (cpu_assist) and/or 1 (pure_ibgda)
#
# amo_bw only supports "device" mode (BW_TEST_FUNCTION_WORK_GROUP is empty).
# Cross-NIC by default: GPU3+mlx5_2 <-> GPU7+mlx5_6
#
# Usage:
#   bash scripts/run_ibgda_perf_matrix.sh [options]
#
# Options:
#   -B, --perf-dir <dir>      Performance binary directory (default: build/test/performance)
#   -o, --out-dir  <dir>      Output directory (default: build/perf_matrix/<timestamp>)
#   --doorbell <csv>          Comma-separated doorbell values (default: 0,1  both modes)
#                             0=cpu_assist, 1=pure_ibgda
#   --pe0-mask <id>           ZE_AFFINITY_MASK for rank 0 (default: 3)
#   --pe1-mask <id>           ZE_AFFINITY_MASK for rank 1 (default: 7)
#   --nic0 <name>             ISHMEM_IBGDA_NIC for rank 0 (default: mlx5_2)
#   --nic1 <name>             ISHMEM_IBGDA_NIC for rank 1 (default: mlx5_6)
#   --grp1-w <N>              Work-group size for device_grp1 (default: 1024)
#   --multiwg-w <N>           Work-group size for device_multi_wg (default: 256)
#   --multiwg-g <N>           Max groups for device_multi_wg (default: 8)
#   --message-size <bytes>    Message size (-m) for tests (default: 512)
#   --qps-per-pe <N>          ISHMEM_IBGDA_QPS_PER_PE (default: 1)
#   --dry-run                 Print commands only, do not execute
#   -h, --help                Show help

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Defaults ─────────────────────────────────────────────────────────────────
PERF_DIR="${REPO_ROOT}/build/test/performance"
OUT_DIR=""
DOORBELL_CSV="0,1"
PE0_MASK=3
PE1_MASK=7
NIC0="mlx5_2"
NIC1="mlx5_6"
GRP1_W=1024
MULTIWG_W=256
MULTIWG_G=8
MSG_SIZE=512
QPS_PER_PE=8
DRY_RUN=0

usage() {
    sed -n '3,/^$/p' "$0" | sed 's/^# \{0,2\}//'
    exit 0
}

log() { echo "[$(date +%H:%M:%S)] $*"; }
fail() {
    echo "ERROR: $*" >&2
    exit 1
}

# ── Arg parsing ──────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
    -B | --perf-dir)
        PERF_DIR="$2"
        shift 2
        ;;
    -o | --out-dir)
        OUT_DIR="$2"
        shift 2
        ;;
    --doorbell)
        DOORBELL_CSV="$2"
        shift 2
        ;;
    --pe0-mask)
        PE0_MASK="$2"
        shift 2
        ;;
    --pe1-mask)
        PE1_MASK="$2"
        shift 2
        ;;
    --nic0)
        NIC0="$2"
        shift 2
        ;;
    --nic1)
        NIC1="$2"
        shift 2
        ;;
    --grp1-w)
        GRP1_W="$2"
        shift 2
        ;;
    --multiwg-w)
        MULTIWG_W="$2"
        shift 2
        ;;
    --multiwg-g)
        MULTIWG_G="$2"
        shift 2
        ;;
    --message-size)
        MSG_SIZE="$2"
        shift 2
        ;;
    --qps-per-pe)
        QPS_PER_PE="$2"
        shift 2
        ;;
    --dry-run)
        DRY_RUN=1
        shift
        ;;
    -h | --help) usage ;;
    *) fail "Unknown option: $1" ;;
    esac
done

[[ -d "${PERF_DIR}" ]] || fail "Performance directory not found: ${PERF_DIR}"
command -v mpirun >/dev/null 2>&1 || fail "mpirun not found"

STAMP="$(date +%Y%m%d_%H%M%S)"
[[ -z "${OUT_DIR}" ]] && OUT_DIR="${REPO_ROOT}/build/perf_matrix/${STAMP}"
mkdir -p "${OUT_DIR}"

SUMMARY="${OUT_DIR}/summary.csv"
printf "test,mode,doorbell,db_label,status,exit_code,elapsed_sec,log_file\n" >"${SUMMARY}"

# ── Parse doorbell list ──────────────────────────────────────────────────────
IFS=',' read -r -a DOORBELL_LIST <<<"${DOORBELL_CSV}"

# ── Build env string (doorbell is injected per-run) ──────────────────────────
make_env_str() {
    local doorbell="$1"
    local e="I_MPI_OFI_PROVIDER=shm"
    e+=" ISHMEM_IB_ENABLE_IBGDA=1"
    e+=" ISHMEM_IBGDA_DIRECT_DOORBELL=${doorbell}"
    e+=" ISHMEM_IBGDA_STRICT=0"
    e+=" ISHMEM_IBGDA_QPS_PER_PE=${QPS_PER_PE}"
    e+=" ISHMEM_ENABLE_GPU_IPC=0"
    e+=" ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=0"
    e+=" ISHMEM_SYMMETRIC_SIZE=2147483648"
    e+=" ZE_ENABLE_PCI_ID_DEVICE_ORDER=1"
    e+=" ISHMEM_DEBUG=0"
    e+=" ISHMEM_IBGDA_BAR_BACKEND=igub"
    echo "${e}"
}

# ── Test matrix ──────────────────────────────────────────────────────────────
# Format: binary|mode|extra_args

declare -a TEST_MATRIX=()

for op in put_bw get_bw put_nbi_bw get_nbi_bw; do
    TEST_MATRIX+=("${op}|device|")
    TEST_MATRIX+=("${op}|device_grp1|-w ${GRP1_W}")
    TEST_MATRIX+=("${op}|device_multi_wg|-w ${MULTIWG_W} -g ${MULTIWG_G}")
done

# amo_bw: device mode only
TEST_MATRIX+=("amo_bw|device|")

TOTAL=$((${#TEST_MATRIX[@]} * ${#DOORBELL_LIST[@]}))
PASS=0
FAIL_CNT=0
SKIP=0
IDX=0

# ── Runner ───────────────────────────────────────────────────────────────────
run_case() {
    local binary="$1"
    local mode="$2"
    local extra_args="$3"
    local doorbell="$4"
    local db_label="$5"

    local tag="${binary}.${mode}.${db_label}"
    local bin="${PERF_DIR}/${binary}"
    local logf="${OUT_DIR}/${tag}.log"

    ((IDX++)) || true

    if [[ ! -x "${bin}" ]]; then
        log "[${IDX}/${TOTAL}] SKIP ${tag}: binary not found"
        printf "%s,%s,%s,%s,SKIP,0,0,%s\n" "${binary}" "${mode}" "${doorbell}" "${db_label}" "${logf}" >>"${SUMMARY}"
        ((SKIP++)) || true
        return 0
    fi

    local args="--csv --test_modes ${mode} -m ${MSG_SIZE}"
    [[ -n "${extra_args}" ]] && args="${args} ${extra_args}"

    local env_str
    env_str="$(make_env_str "${doorbell}")"

    local cmd
    cmd="env ${env_str} mpirun"
    cmd+=" -np 1 bash -lc 'export ZE_AFFINITY_MASK=${PE0_MASK} ISHMEM_IBGDA_NIC=${NIC0}; exec ${bin} ${args}'"
    cmd+=" : -np 1 bash -lc 'export ZE_AFFINITY_MASK=${PE1_MASK} ISHMEM_IBGDA_NIC=${NIC1}; exec ${bin} ${args}'"

    log "[${IDX}/${TOTAL}] RUN  ${tag}  (mode=${mode}, doorbell=${db_label})"

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log "  CMD: ${cmd}"
        printf "%s,%s,%s,%s,DRYRUN,0,0,%s\n" "${binary}" "${mode}" "${doorbell}" "${db_label}" "${logf}" >>"${SUMMARY}"
        return 0
    fi

    local t0
    t0="$(date +%s)"

    set +e
    bash -lc "${cmd}" >"${logf}" 2>&1
    local rc=$?
    set -e

    local elapsed=$(($(date +%s) - t0))

    local status="FAIL"
    if [[ "${rc}" -eq 0 ]] && grep -q "Test PASSED" "${logf}"; then
        status="PASS"
    fi

    printf "%s,%s,%s,%s,%s,%s,%s,%s\n" "${binary}" "${mode}" "${doorbell}" "${db_label}" "${status}" "${rc}" "${elapsed}" "${logf}" >>"${SUMMARY}"

    if [[ "${status}" == "PASS" ]]; then
        log "  PASS ${tag} (${elapsed}s)"
        ((PASS++)) || true
    else
        log "  FAIL ${tag} (rc=${rc}, ${elapsed}s) → ${logf}"
        ((FAIL_CNT++)) || true
    fi
}

# ── Extract min latency (1-byte row) from a log file ─────────────────────────
# Returns the latency_us from the first csv data row (smallest message size).
extract_min_latency() {
    local logf="$1"
    if [[ ! -f "${logf}" ]]; then
        echo "N/A"
        return
    fi
    # csv header: csv,testname,ipc,npes,type,op,mode,groups,threads,bytes,pe,latency_us,bw_mb
    # Pick the first data row (smallest bytes), column 12 = latency_us
    local lat
    lat=$(grep '^csv,' "${logf}" | tail -n +2 | head -1 | awk -F',' '{print $12}')
    if [[ -z "${lat}" ]]; then
        echo "N/A"
    else
        echo "${lat}"
    fi
}

# ── Extract max BW from a log file ──────────────────────────────────────────
# Returns the best bw_mb across all message sizes.
extract_max_bw() {
    local logf="$1"
    if [[ ! -f "${logf}" ]]; then
        echo "N/A"
        return
    fi
    local bw
    bw=$(grep '^csv,' "${logf}" | tail -n +2 | awk -F',' '{print $13}' | sort -g | tail -1)
    if [[ -z "${bw}" ]]; then
        echo "N/A"
    else
        echo "${bw}"
    fi
}

# ── Main ─────────────────────────────────────────────────────────────────────
log "═══════════════════════════════════════════════════════════════"
log " IBGDA Performance Test Matrix"
log " Perf dir  : ${PERF_DIR}"
log " Output    : ${OUT_DIR}"
log " Cross-NIC : GPU${PE0_MASK}+${NIC0} <-> GPU${PE1_MASK}+${NIC1}"
log " Msg size  : ${MSG_SIZE} bytes"
log " QPs/PE    : ${QPS_PER_PE}"
log " Doorbell  : ${DOORBELL_CSV} (0=cpu_assist, 1=pure_ibgda)"
log " Total     : ${TOTAL} test cases"
log "═══════════════════════════════════════════════════════════════"

for doorbell in "${DOORBELL_LIST[@]}"; do
    db_label="cpu_assist"
    [[ "${doorbell}" == "1" ]] && db_label="pure_ibgda"
    log "──── Doorbell=${doorbell} (${db_label}) ────"

    for entry in "${TEST_MATRIX[@]}"; do
        IFS='|' read -r binary mode extra <<<"${entry}"
        run_case "${binary}" "${mode}" "${extra}" "${doorbell}" "${db_label}"
    done
done

log "═══════════════════════════════════════════════════════════════"
log " Results: PASS=${PASS}  FAIL=${FAIL_CNT}  SKIP=${SKIP}  TOTAL=${TOTAL}"
log " Summary: ${SUMMARY}"
log "═══════════════════════════════════════════════════════════════"

# ── Summary table ────────────────────────────────────────────────────────────
echo ""
printf "%-16s %-18s %-14s %s\n" "TEST" "MODE" "DOORBELL" "STATUS"
printf "%-16s %-18s %-14s %s\n" "────" "────" "────────" "──────"
tail -n +2 "${SUMMARY}" | while IFS=',' read -r test mode _db db_label status _rc _elapsed _log; do
    printf "%-16s %-18s %-14s %s\n" "${test}" "${mode}" "${db_label}" "${status}"
done
echo ""

# ── Performance comparison (cpu_assist vs pure_ibgda) ────────────────────────
# Only generated when both doorbell modes were run.
has_cpu=0
has_pure=0
for db in "${DOORBELL_LIST[@]}"; do
    [[ "${db}" == "0" ]] && has_cpu=1
    [[ "${db}" == "1" ]] && has_pure=1
done

if [[ "${has_cpu}" -eq 1 && "${has_pure}" -eq 1 && "${DRY_RUN}" -eq 0 ]]; then
    COMPARE="${OUT_DIR}/comparison.csv"
    printf "test,mode,cpu_lat_us,ibgda_lat_us,lat_speedup,cpu_bw_mb,ibgda_bw_mb,bw_speedup\n" >"${COMPARE}"

    log ""
    log "═══════════════════════════════════════════════════════════════"
    log " CPU-Assist vs Pure-IBGDA Comparison"
    log "═══════════════════════════════════════════════════════════════"
    echo ""
    printf "%-16s %-18s │ %12s %12s %8s │ %12s %12s %8s\n" \
        "TEST" "MODE" "CPU_lat(μs)" "IBGDA_lat(μs)" "Speedup" "CPU_BW(MB)" "IBGDA_BW(MB)" "Speedup"
    printf "%-16s %-18s │ %12s %12s %8s │ %12s %12s %8s\n" \
        "────" "────" "───────────" "─────────────" "───────" "──────────" "────────────" "───────"

    for entry in "${TEST_MATRIX[@]}"; do
        IFS='|' read -r binary mode _extra <<<"${entry}"

        cpu_log="${OUT_DIR}/${binary}.${mode}.cpu_assist.log"
        ibgda_log="${OUT_DIR}/${binary}.${mode}.pure_ibgda.log"

        cpu_lat=$(extract_min_latency "${cpu_log}")
        ibgda_lat=$(extract_min_latency "${ibgda_log}")
        cpu_bw=$(extract_max_bw "${cpu_log}")
        ibgda_bw=$(extract_max_bw "${ibgda_log}")

        # Compute speedups
        lat_speedup="N/A"
        if [[ "${cpu_lat}" != "N/A" && "${ibgda_lat}" != "N/A" ]]; then
            lat_speedup=$(awk "BEGIN{printf \"%.2fx\", ${cpu_lat}/${ibgda_lat}}")
        fi
        bw_speedup="N/A"
        if [[ "${cpu_bw}" != "N/A" && "${ibgda_bw}" != "N/A" ]]; then
            bw_speedup=$(awk "BEGIN{printf \"%.2fx\", ${ibgda_bw}/${cpu_bw}}")
        fi

        printf "%-16s %-18s │ %12s %12s %8s │ %12s %12s %8s\n" \
            "${binary}" "${mode}" "${cpu_lat}" "${ibgda_lat}" "${lat_speedup}" \
            "${cpu_bw}" "${ibgda_bw}" "${bw_speedup}"

        printf "%s,%s,%s,%s,%s,%s,%s,%s\n" \
            "${binary}" "${mode}" "${cpu_lat}" "${ibgda_lat}" "${lat_speedup}" \
            "${cpu_bw}" "${ibgda_bw}" "${bw_speedup}" >>"${COMPARE}"
    done

    echo ""
    log "Comparison CSV: ${COMPARE}"
fi

if [[ "${FAIL_CNT}" -gt 0 ]]; then
    exit 1
fi
exit 0
