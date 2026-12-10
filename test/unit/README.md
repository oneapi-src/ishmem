# ISHMEM Unit Tests

This directory contains functional unit tests for ISHMEM APIs.

## IBGDA Tests Added

The following IBGDA-focused unit tests were added for the current direct-doorbell bring-up and fallback validation work:

### 1) `ibgda_nbi_put_get`

File: `ibgda_nbi_put_get.cpp`

Purpose:
- Validates bidirectional NBI operations in one round: `put_nbi` to next PE and `get_nbi` from previous PE.
- Verifies correctness across multiple rounds to stress WQ slot reuse/wrap-around behavior.
- Confirms data freshness by embedding `(pe, round, index)` into payload values.

What it checks:
- Correctness of `ishmem_int_put_nbi` + `ishmem_int_get_nbi` + `ishmem_quiet` ordering.
- No stale data from previous rounds.

### 2) `ibgda_staged_path`

File: `ibgda_staged_path.cpp`

Purpose:
- Validates CPU-assisted staged/proxy correctness path.
- Intentionally drives queue pressure to trigger fallback when WQ slots are saturated.

Scenarios:
- Scenario A: basic proxy-path correctness with small payload.
- Scenario B: burst many `put_nbi` calls without intermediate `quiet` to force queue-full fallback, then validate all data after `quiet`.

What it checks:
- Data integrity remains correct when direct path is unavailable or saturated.
- Fallback path still provides correct semantics.

### 3) `ibgda_stats_check`

File: `ibgda_stats_check.cpp`

Purpose:
- Runs deterministic rounds of `put_nbi + get_nbi` and validates payload correctness.
- Emits structured output lines for post-run parsing.

What it checks:
- End-to-end data correctness for both put and get flows.
- Produces stable output for scripts to correlate with IBGDA statistics printed during `ishmem_finalize()` when debug is enabled.

### 4) `ibgda_uc_lane_coverage`

File: `ibgda_uc_lane_coverage.cpp`

Purpose:
- Guards the lane-correctness of the uncached (UC) device helpers in
  `src/ibgda_device_impl.h`, which the WQE emitters use for every field they
  write and every value they poll on.
- Calls the shipped helpers from kernels whose sub-group size is pinned with
  `[[sycl::reqd_sub_group_size]]`, at 16 and at 32.  Pinning is the point: IGC
  otherwise picks the width, and a run at 16 says nothing about SIMD32, which is
  where the earlier fixed-execution-size inline asm dropped lanes 16-31.

What it checks:
- Every lane's `ishmemi_ibgda_uc_store32` landed, and every lane's
  `uc_load16`/`uc_load32`/`uc_load64` returned that lane's own slot.
- All 16 dwords of a per-lane pseudo-WQE built with the segment helpers
  (`..._wqe_raddr_seg`, `..._wqe_inline_u64`, `..._wqe_tail_zero`,
  `..._wqe_ctrl_last`) match host-computed expected values.

Unlike the other tests here it needs no NIC and no ishmem runtime -- the helpers
run against plain device USM -- so it runs on any GPU.  On a device without
32-wide sub-groups it exits 77, which ctest reports as a skip.

### 5) `qp_fence_quiet`

File: `qp_fence_quiet.cpp`

Purpose:
- Covers the per-QP ordering routines: `ishmemx_fence_qp`,
  `ishmemx_fence_work_group_qp`, `ishmemx_fence_subgroup_qp`,
  `ishmemx_quiet_qp`, `ishmemx_quiet_work_group_qp` and
  `ishmemx_quiet_subgroup_qp`.
- Each kernel runs one sender and one receiver group per QP. For 256
  iterations the sender sends `put_nbi` payload, per-QP fence, `put_nbi` flag,
  waits for the receiver's ack, then quiets. Then, without an ack, it sends a
  fresh payload, quiets, and overwrites its source buffer at once.

What it checks:
- Fence: the receiver is already polling, and nothing completes the payload
  between the fence and its check, so it sees the flag as soon as it lands
  and checks that the payload on that QP is already there. This check is
  probabilistic. It can only fail on a transport that can reorder the two puts
  (e.g. MPI RMA through the proxy across nodes). With direct doorbells, a
  fence that does nothing shows up as a hang instead, because the flag's
  doorbell is never rung.
- Quiet: after `ishmem_barrier_all` the fresh payload is intact, so the source
  overwrite that followed the quiet never reached the peer. (The ack in the
  loop already makes each payload land before quiet, so only this last phase
  can catch a quiet that returns early.)

Without IBGDA the routines fall back to the QP-agnostic fence/quiet, so this
test is registered in every build. After `ishmem_init` it exits 77 (ctest
skip) on all PEs if device waits are proxy requests, i.e. without device
atomics (`scripts/ishmrun` turns them off on BMG and CRI) and without IBGDA's
uncached polling, the same condition as `ishmemi_device_polls_locally` in
`src/synchronization.cpp`. There the proxy spins in the receivers' waits, so
the senders' puts in the same kernel would never run.

## Runner Script

Script: `../../scripts/run_ibgda_tests.sh`

Capabilities:
- Runs the 3 IBGDA unit tests under multiple configurations:
  - proxy mode: `ISHMEM_IBGDA_DIRECT_DOORBELL=0`
  - direct mode: `ISHMEM_IBGDA_DIRECT_DOORBELL=1`
  - optional assume-mmio mode: `ISHMEM_IBGDA_ASSUME_UAR_MMIO_MAPPED=1`
- Supports setting launcher (`mpi`/`srun`), PE count, binary path, and optional IGUB library path.
- Generates per-test logs and summary CSV.
- Optional integration with existing `scripts/ibgda_functional_test.sh` via `--run-perf`.

## Typical Usage

From repository root:

```bash
bash scripts/run_ibgda_tests.sh -B build/test/unit -n 2 \
    --igub-lib /path/to/libintel_gpu_uar_bridge.so \
    --assume-mmio
```

Run with performance/functional extension:

```bash
bash scripts/run_ibgda_tests.sh -B build/test/unit -n 2 \
    --igub-lib /path/to/libintel_gpu_uar_bridge.so \
    --run-perf --assume-mmio
```

## Recommended Environment Notes

- Set `ISHMEM_IB_ENABLE_IBGDA=1` when validating IBGDA behavior.
- Set `ISHMEM_DEBUG=1` to print IBGDA statistics during finalize.
- Use at least 2 PEs (`-n 2`) for ring-based validation.
