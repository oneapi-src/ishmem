# IBGDA Environment Setup & Performance Tuning Guide

**Version**: 1.0
**Date**: 2026-07-24
**Purpose**: Quick-start guide for setting up, building, testing, and performance-tuning the ishmem IBGDA subsystem.

---

## Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Software Stack Versions](#2-software-stack-versions)
3. [Building ishmem with IBGDA](#3-building-ishmem-with-ibgda)
4. [Running IBGDA Tests](#4-running-ibgda-tests)
5. [Environment Variables & Performance Parameters](#5-environment-variables--performance-parameters)
6. [Performance Tuning Recipes](#6-performance-tuning-recipes)
7. [Performance Baselines](#7-performance-baselines)

---

## 1. System Requirements

| Component | Requirement |
|-----------|-------------|
| **OS** | Ubuntu 24.04 LTS (Noble Numbat) |
| **Linux Kernel** | 6.19.14+ (requires DMA-BUF P2P, xe GPU driver support) |
| **GPU** | Intel(R) Data Center GPU Max Series (xe-hpc) or Intel(R) Arc(TM) B-Series (xe2) |
| **NIC** | NVIDIA (Mellanox) ConnectX-6 or later, mlx5 driver with DEVX support. Validated: ConnectX-8 (RoCE v2) and a ConnectX-6 Virtual Function (InfiniBand) |
| **Fabric** | RoCE v2 or InfiniBand, detected per NIC port (`ibv_devinfo \| grep link_layer`: `Ethernet` is RoCE, `InfiniBand` is InfiniBand). RoCE v2 (RDMA over Converged Ethernet, an InfiniBand Trade Association standard: Annex A17 of the InfiniBand Architecture Specification, "IP Routable RoCE") carries RDMA in UDP/IP packets (UDP port 4791) and addresses a peer by its GID, which is an IPv6 address or an IPv4-mapped one. IBGDA passes that GID in the verbs address vector (`is_global = 1`, `ah_attr.grh`), from which the NIC builds the packet's IPv4 or IPv6 header; no InfiniBand GRH is on the wire. InfiniBand routes on the LID its subnet manager assigns; IBGDA connects InfiniBand QPs by DLID with no GRH, so all PEs must be in one InfiniBand subnet |
| **PCIe Topology** | GPU and NIC on same PCIe switch recommended for optimal P2P |
| **nic_bar_bridge** | Custom kernel module that maps NIC BAR0 MMIO into GPU VA for the UAR doorbell. Needed only when rdma-core cannot export the UAR as a dma-buf (`mlx5dv_devx_uar_export_dmabuf_fd`, rdma-core v62 or later; Ubuntu 24.04's rdma-core 50.0 and the MLNX OFED 24.10 userspace cannot). The export also needs kernel support (`UVERBS_METHOD_DMABUF_ALLOC` in `ib_uverbs`, implemented by `mlx5_ib`), which the in-tree drivers of Linux 7.0 have; see `ISHMEM_IBGDA_BAR_BACKEND`. Source repository: to be defined. |

---

## 2. Software Stack Versions

Versions of the mlx5 setups IBGDA was validated on: ConnectX-8 over RoCE v2, and a ConnectX-6 Virtual Function over InfiniBand. Broadcom (bnxt) NIC support (`-DISHMEM_IBGDA_NIC_VENDOR=BNXT`) is under development.

| Software | Version | Notes |
|----------|---------|-------|
| **Intel oneAPI DPC++/C++ Compiler** | 2026.2.0 (2026.2.0.20261001) | `icx`/`icpx` |
| **Intel(R) MPI Library** | 2021.19.0 (build 20260929) | Used as host backend |
| **Level Zero loader** | 1.34.0 | `libze1` |
| **GPU compute runtime** | 26.44.40734.8 | `libze-intel-gpu1`, `intel-opencl-icd`; newest [public release](https://github.com/intel/compute-runtime/releases) |
| **rdma-core** | 2607.0.8 | Userspace RDMA infrastructure (not Ubuntu's 50.0 package); exports the UAR as a dma-buf (`mlx5dv_devx_uar_export_dmabuf_fd`) |
| **libibverbs** | 2607.0.8 | IB verbs library (`libibverbs1`, `libibverbs-dev`) |
| **ibverbs-providers** | 2607.0.8 | Userspace provider drivers (includes mlx5) |
| **mlx5_core (kernel driver)** | 2607.0.100 | `/sys/module/mlx5_core/version` |
| **perftest** | 26.07.7 | IB verbs perf tools (`ib_write_bw`, `ib_read_lat`, etc.) |
| **Intel® SHMEM (ishmem)** | 1.6.1 | Built from source |
| **nic_bar_bridge** | Custom kernel module | Not needed with this rdma-core, which exports the UAR as a dma-buf; needed otherwise. |

> **Note**: The mlx5 provider is included in `ibverbs-providers`. DEVX support requires the mlx5_core kernel driver with `mlx5_ib` loaded.

### Verify Installation

```bash
# Compiler
icpx --version

# MPI
mpirun --version

# GPU
xpu-smi discovery   # or: ls /sys/class/drm/card*/device/vendor

# RDMA NICs
ibv_devinfo | grep -E "hca_id|port:|state|link_layer"

# Kernel module (UAR bridge), only when rdma-core cannot export the UAR as a dma-buf
lsmod | grep nic_bar_bridge
```

---

## 3. Building ishmem with IBGDA

### Quick Build (Release + Performance Tests)

```bash
cd /path/to/ishmem_ibgda

mkdir -p build && cd build

cmake .. \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DISHMEM_DEFAULT_RUNTIME=MPI \
  -DENABLE_MPI=ON \
  -DENABLE_IBGDA=1 \
  -DISHMEM_IBGDA_NIC_VENDOR=MLX5 \
  -DMPI_DIR=/opt/intel/oneapi/mpi/latest/ \
  -DCMAKE_INSTALL_PREFIX=/opt/intel/ishmem/ \
  -DBUILD_PERF_TESTS=ON \
  -DBUILD_UNIT_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_AOT_COMPILATION=OFF

make -j$(nproc)
```

For Broadcom NICs, use `-DISHMEM_IBGDA_NIC_VENDOR=BNXT`. If hwloc is installed and found through `pkg-config`, the build uses it to pick the NIC closest to each GPU; otherwise the NIC is chosen from NUMA and sysfs information. No CMake option controls this.

### Key CMake Options

The full list of CMake options is in the programming guide, [CMake Build Options](../programming-guide/building_ishmem.rst#cmake-build-options).

| Option | Description |
|--------|-------------|
| `ENABLE_IBGDA` | Build IBGDA support, and turn it on at run time by default (`ISHMEM_IB_ENABLE_IBGDA`) |
| `ISHMEM_IBGDA_NIC_VENDOR` | NIC vendor, fixed at build time: `MLX5` (NVIDIA Mellanox ConnectX) or `BNXT` (Broadcom) |
| `ISHMEMI_IBGDA_BNXT_NOINLINE` | Broadcom only: keep the send and completion queue helpers out of line, to lower register pressure in large fused kernels that otherwise hang |

For benchmarking, also build with `-DBUILD_PERF_TESTS=ON` and `-DCMAKE_BUILD_TYPE=Release`.

---

## 4. Running IBGDA Tests

### 4.1 Performance Binary Location

After build: `build/test/performance/`

Available binaries:
- `put_bw` / `put_nbi_bw` — PUT bandwidth
- `get_bw` / `get_nbi_bw` — GET bandwidth


### 4.2 Running a Bandwidth Test (put_nbi_bw)

```bash
cd /path/to/ishmem_ibgda

# GPU0 + mlx5_0 ↔ GPU2 + mlx5_2, direct doorbell mode.
# Same QP and batch settings as the baselines in section 7: one QP, and DB_BATCH_SIZE=0.
# In device mode each put is a scalar post, so with 0 the puts ring no doorbell of their own:
# the ishmem_quiet() after the timed puts rings it, or a full send queue does earlier.
# See 6.2 for tuned values.
mpirun -n 2 \
  -genv ISHMEM_IB_ENABLE_IBGDA 1 \
  -genv ISHMEM_IBGDA_DIRECT_DOORBELL 1 \
  -genv ISHMEM_ENABLE_GPU_IPC 0 \
  -genv ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP 0 \
  -genv ISHMEM_SYMMETRIC_SIZE 268435456 \
  -genv ZE_ENABLE_PCI_ID_DEVICE_ORDER 1 \
  -genv ISHMEM_IBGDA_QPS_PER_PE 1 \
  -genv ISHMEM_IBGDA_DB_BATCH_SIZE 0 \
  -genv I_MPI_FABRICS shm \
  bash -c '
    if [ "$PMI_RANK" = "0" ]; then
      export ZE_AFFINITY_MASK=0; export ISHMEM_IBGDA_NIC=mlx5_0
    else
      export ZE_AFFINITY_MASK=2; export ISHMEM_IBGDA_NIC=mlx5_2
    fi
    exec build/test/performance/put_nbi_bw --csv -m 4194304 --test_modes device
  '
```

### 4.3 Running a GET Bandwidth Test

```bash
# Same as above, replace binary:
# ... exec build/test/performance/get_nbi_bw --csv -m 4194304 --test_modes device
```

### 4.4 Running Unit Tests (Correctness)

```bash
mpirun -n 2 \
  -genv ISHMEM_IB_ENABLE_IBGDA 1 \
  -genv ISHMEM_IBGDA_DIRECT_DOORBELL 1 \
  -genv ISHMEM_ENABLE_GPU_IPC 0 \
  -genv ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP 0 \
  -genv ISHMEM_SYMMETRIC_SIZE 268435456 \
  -genv ZE_ENABLE_PCI_ID_DEVICE_ORDER 1 \
  -genv ISHMEM_IBGDA_QPS_PER_PE 1 \
  -genv ISHMEM_IBGDA_DB_BATCH_SIZE 1 \
  -genv I_MPI_FABRICS shm \
  bash -c '
    if [ "$PMI_RANK" = "0" ]; then
      export ZE_AFFINITY_MASK=0; export ISHMEM_IBGDA_NIC=mlx5_0
    else
      export ZE_AFFINITY_MASK=2; export ISHMEM_IBGDA_NIC=mlx5_2
    fi
    exec build/test/unit/ibgda_nbi_put_get
  '
```

### 4.5 Running CPU-Assisted Mode (DD=0)

```bash
# Change DIRECT_DOORBELL to 0 for CPU-assisted proxy mode.  ISHMEM_IBGDA_DB_BATCH_SIZE only
# applies to WQEs the GPU posts in direct doorbell mode, so it is not set here.
mpirun -n 2 \
  -genv ISHMEM_IB_ENABLE_IBGDA 1 \
  -genv ISHMEM_IBGDA_DIRECT_DOORBELL 0 \
  -genv ISHMEM_ENABLE_GPU_IPC 0 \
  -genv ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP 0 \
  -genv ISHMEM_SYMMETRIC_SIZE 268435456 \
  -genv ZE_ENABLE_PCI_ID_DEVICE_ORDER 1 \
  -genv ISHMEM_IBGDA_QPS_PER_PE 1 \
  -genv I_MPI_FABRICS shm \
  bash -c '
    if [ "$PMI_RANK" = "0" ]; then
      export ZE_AFFINITY_MASK=0; export ISHMEM_IBGDA_NIC=mlx5_0
    else
      export ZE_AFFINITY_MASK=2; export ISHMEM_IBGDA_NIC=mlx5_2
    fi
    exec build/test/performance/put_nbi_bw --csv -m 4194304 --test_modes device
  '
```

### 4.6 Test Mode Options

| Mode | Flag | Description |
|------|------|-------------|
| `device` | `--test_modes device` | Single work-item (baseline latency) |
| `device_grp1` | `--test_modes device_grp1 -w 1024` | Single work-group with N work-items |
| `device_multi_wg` | `--test_modes device_multi_wg -w 256 -g 8` | Multiple work-groups |

### 4.7 PCIe P2P (IPC) Test

```bash
# GPU IPC path (no RDMA, direct PCIe P2P)
mpirun -n 2 \
  -genv ISHMEM_ENABLE_GPU_IPC 1 \
  -genv ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP 0 \
  -genv ISHMEM_SYMMETRIC_SIZE 268435456 \
  -genv ZE_ENABLE_PCI_ID_DEVICE_ORDER 1 \
  -genv I_MPI_FABRICS shm \
  bash -c '
    if [ "$PMI_RANK" = "0" ]; then
      export ZE_AFFINITY_MASK=0
    else
      export ZE_AFFINITY_MASK=2
    fi
    exec build/test/performance/put_nbi_bw --csv -m 4194304 --test_modes device
  '
```

---

## 5. Environment Variables & Performance Parameters

The full list of environment variables, with their defaults, is in the programming guide, [Environment Variables](../programming-guide/library_constants.rst#environment-variables).

### 5.1 Core IBGDA Parameters

| Variable | Values | Default | Effect |
|----------|--------|---------|--------|
| `ISHMEM_IB_ENABLE_IBGDA` | 0/1 | 1 if built with `-DENABLE_IBGDA=ON`, else 0 | **Master switch**: enable IBGDA backend |
| `ISHMEM_IBGDA_DIRECT_DOORBELL` | 0/1 | 1 | **1** = GPU rings UAR directly (pure IBGDA), falling back to CPU-assisted mode where it is unavailable; **0** = CPU-assisted proxy mode |
| `ISHMEM_IBGDA_NIC` | mlx5_X | auto | Select specific NIC device (per-rank) |
| `ISHMEM_IBGDA_QPS_PER_PE` | 1–4096 (rounded up to a power of 2) | 2 | Number of RC QPs per PE pair. Operations pick a QP round-robin, or a specific one through the `_qp` APIs. More QPs = more parallelism, at a cost that grows with `n_pes × QPS_PER_PE` (see [6.2](#62-optimize-for-bandwidth-large-messages--64kb)) |
| `ISHMEM_IBGDA_DB_BATCH_SIZE` | 0–256 (rounded up to a power of 2) | 1 | Doorbell batching for non-blocking puts and gets posted by a single work-item in direct doorbell mode (see [Doorbell batching by posting path](#doorbell-batching-by-posting-path)): 1 = ring the doorbell on every WQE; N = ring when the QP's WQE count reaches a multiple of N; 0 = no doorbell when posting |
| `ISHMEM_IBGDA_HOST_RMA` | 0/1 | 1 | **1** = host-initiated RMA, AMOs, signal operations and put-with-signal to remote PEs go over dedicated host QPs on the IBGDA-registered symmetric heap, as do device `p`/`g` and strided operations that fall back to the proxy; **0** = they stay on the host runtime (MPI or OpenSHMEM). With IBGDA on, the MPI window does not cover the symmetric heap, so with 0 these operations fail under MPI; OpenSHMEM is not validated with IBGDA. Must be the same on every PE |
| `ISHMEM_IB_TRAFFIC_CLASS` | 0–255 | 0 | RDMA traffic class / DSCP priority (see [Traffic Class Details](#traffic-class-details) below) |

#### Doorbell batching by posting path

`ISHMEM_IBGDA_DB_BATCH_SIZE` only changes when the scalar posting path rings the doorbell. Which path an operation takes decides whether the setting applies:

| Posting path | Operations | Doorbell |
|---|---|---|
| Scalar | `put_nbi` and `get_nbi` below 128 KiB from a single work-item, and their `_qp` variants | Follows `DB_BATCH_SIZE`. The count is the QP's cumulative WQE index, not the number of puts since the last quiet, so with N = 16, ten puts followed by a quiet leave the next boundary six puts away |
| Chunked GET | `get_nbi` of 128 KiB or more, posted in 512 KiB chunks | With 0, rings once after all chunks are posted, so the transfer can start before quiet. With N, each chunk follows the scalar rule |
| Cooperative PUT | Work-group and sub-group `put_nbi`, including `ishmemx_putmem_nbi_work_group_qp` | Issues a system-scope fence and rings after its own WQEs on every call, whatever `DB_BATCH_SIZE` is. With a QP to itself, a work-group rings once per call |
| Always rings | Blocking puts and gets, `ishmem_p`, signal set, atomics | Rings on every post |

WQEs the scalar path has not rung yet start at the next `ishmem_fence` or `ishmem_quiet`, or earlier when the send queue fills up and the GPU has to flush it to reuse slots.

#### Traffic Class Details

**What is `ISHMEM_IB_TRAFFIC_CLASS`?**

This parameter sets the RoCEv2 Traffic Class field in the QP's address vector. In the source code (`ibgda.cpp`), it is used in two places:
- `ah_attr.grh.traffic_class = traffic_class` — GRH tclass for ibverbs QP path
- `DEVX_SET(ads, ap, tclass, traffic_class)` + `DEVX_SET(ads, ap, dscp, traffic_class >> 2)` — DEVX QP path

The DSCP value is derived as: **DSCP = traffic_class >> 2** (upper 6 bits).

**How to query the correct value for your machine:**

```bash
# 1. Check ECN CNP DSCP value (shows what DSCP the switch/NIC uses for congestion notification)
cat /sys/class/net/<netdev>/ecn/roce_np/cnp_dscp
# Example output: 48  (means CNP uses DSCP 48)

# 2. Check if ECN is enabled per priority
cat /sys/class/net/<netdev>/ecn/roce_np/enable/*

# 3. Find the network device name for your RDMA device
rdma link show
# Example: link mlx5_0/1 state ACTIVE physical_state LINK_UP netdev ens808f0np0

# 4. Check tc qdisc for priority mapping
tc qdisc show dev <netdev> | head -5

# 5. Check DSCP-to-priority mapping via traffic control:
tc qdisc show dev <netdev>
tc class show dev <netdev>
# Shows traffic scheduling classes and priority queues

# 6. Check configfs for default RoCE TOS (if available):
cat /sys/kernel/config/rdma_cm/<ibdev>/ports/1/default_roce_tos
```

**Common traffic class values and their meaning:**

| Traffic Class | DSCP (tc>>2) | Priority | Typical Use |
|--------------|-------------|----------|-------------|
| 0 | 0 | Best Effort | Default, no QoS |
| 96 | 24 | CS3 (Class Selector 3) | High-priority RDMA traffic |
| 104 | 26 | AF31 | Assured Forwarding |
| 128 | 32 | CS4 | Real-time traffic |
| 192 | 48 | CS6 | Network control (matches cnp_dscp=48 on this system) |

**Recommended setting for the current deployment (b70-hq):**

```bash
# This system's ECN CNP DSCP = 48, meaning the switch uses DSCP 48 for congestion signals.
# For RDMA data traffic, use DSCP 24 (traffic_class=96) to get priority scheduling
# while staying below the CNP priority level.

export ISHMEM_IB_TRAFFIC_CLASS=96   # DSCP=24 (CS3), recommended for performance
```

> **Note**: Setting traffic_class=0 (default) means best-effort. On switches with QoS policies,
> traffic_class=96 typically maps to a higher-priority queue, reducing latency under congestion.
> The optimal value depends on your switch and NIC traffic priority settings — consult your network admin.

### 5.2 Memory & Heap Parameters

| Variable | Values | Default | Effect |
|----------|--------|---------|--------|
| `ISHMEM_SYMMETRIC_SIZE` | bytes | 536870912 | Symmetric heap size, in GPU memory (in host memory with `ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=1`). Use 256MB+ for large-message tests |
| `ISHMEM_ENABLE_GPU_IPC` | 0/1 | 1 | Enable GPU IPC (PCIe P2P) for same-node. Must be 0 with IBGDA: the NIC's atomics are not atomic with GPU atomics over IPC. `scripts/ishmrun` sets it to 0 when `ISHMEM_IB_ENABLE_IBGDA` is enabled |
| `ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP` | 0/1 | 0 | **1** = place the symmetric heap in host USM (host memory the GPU reaches over PCIe) instead of GPU memory; this also disables GPU IPC. Keep 0 for IBGDA, so RDMA reads and writes GPU memory directly |

### 5.3 GPU & System Parameters

| Variable | Values | Default | Effect |
|----------|--------|---------|--------|
| `ISHMEM_ENABLE_UC_SYNC` | auto/on/off | auto | Poll `wait_until`/`test`/`signal_wait_until`/`signal_fetch` with uncached loads. `auto` = on for discrete non-datacenter GPUs and whenever IBGDA is active. Not IBGDA-specific: Xe2 client parts need it for plain peer-GPU IPC, because those writes reach LMEM without invalidating L3. **Do not force this**: the two settings fail in opposite directions, and `on` hangs `wait_until` on a Intel(R) Data Center GPU Max Series, where cached polling is what works |
| `ZE_AFFINITY_MASK` | 0–N | all | Pin process to specific GPU device index |
| `ZE_ENABLE_PCI_ID_DEVICE_ORDER` | 0/1 | 0 | Order GPUs by PCI BDF (deterministic mapping) |
| `I_MPI_FABRICS` | shm/ofi/shm:ofi | default | MPI fabric selection; use `shm` for single-node IBGDA |

### 5.4 Debug Parameters

| Variable | Values | Default | Effect |
|----------|--------|---------|--------|
| `ISHMEM_DEBUG` | 0/1 | 0 | Enable debug messages. Disable for benchmarking! |

---

## 6. Performance Tuning Recipes

### 6.1 Optimize for Latency (Small Messages ≤ 4KB)

Small-message latency is dominated by doorbell and fence overhead.

```bash
# Best latency configuration:
export ISHMEM_IB_ENABLE_IBGDA=1
export ISHMEM_IBGDA_DIRECT_DOORBELL=1    # GPU-direct doorbell, bypass CPU
export ISHMEM_IBGDA_QPS_PER_PE=1         # Single QP, minimal contention
export ISHMEM_IBGDA_DB_BATCH_SIZE=1      # Ring the doorbell on every WQE (no batching)
export ISHMEM_ENABLE_GPU_IPC=0           # Disable IPC to force RDMA path
```

**Key insight**: Each additional fence adds ~2–4µs. The `DIRECT_DOORBELL=1` path uses 2 fences per WQE. Current baseline: **~5.8µs** per small-message put_nbi.

### 6.2 Optimize for Bandwidth (Large Messages ≥ 64KB)

Large-message bandwidth is limited by PCIe link and NIC DMA throughput.

```bash
# Best bandwidth configuration:
export ISHMEM_IB_ENABLE_IBGDA=1
export ISHMEM_IBGDA_DIRECT_DOORBELL=1
export ISHMEM_IBGDA_QPS_PER_PE=256       # One QP per concurrently issuing work-group
export ISHMEM_IBGDA_DB_BATCH_SIZE=16     # One doorbell per 16 WQEs on a QP
export ISHMEM_SYMMETRIC_SIZE=2147483648  # 2GB heap for large transfers
export ISHMEM_ENABLE_GPU_IPC=0
export ISHMEM_IB_TRAFFIC_CLASS=96        # High-priority traffic class
```

These are the defaults of `scripts/put_nbi_bw_scaling_bench.sh` (set through `scripts/run_ishmem_test.sh` as `MAX_GROUPS` and `DB_BATCH_SIZE`), which runs `put_nbi_bw_scaling_qp` with up to 256 work-groups. That benchmark pins work-group *g* to QP *g* with `ishmemx_putmem_nbi_work_group_qp`, so `QPS_PER_PE` must be at least the number of work-groups for each one to get its own QP. Current baseline: **~48 GB/s** peak put_nbi_bw.

**Trade-offs**: neither value is free, and they pay off in different cases: `QPS_PER_PE` when many work-groups post on their own QPs at once, `DB_BATCH_SIZE` when single work-items post many puts. Size them to the workload rather than copying them.

- `ISHMEM_IBGDA_QPS_PER_PE=256`
  - *Gain*: a QP has a single send queue. Work-groups sharing it claim WQE slots from the same counter, and the doorbell can only advance over the contiguous run of WQEs that are fully written, so a slow work-group holds back the others. With one QP per work-group, each one posts and rings its doorbell independently. Only the `_qp` APIs guarantee that: the other APIs take a QP from a shared round-robin counter on every call, so work-groups can still share QPs however many there are.
  - *Cost*: QPs are created per PE pair, so each PE holds `n_pes × QPS_PER_PE` QPs, each with its own send queue and CQ. That means more GPU memory, a longer `ishmem_init` (QP creation and connection exchange), and more QP contexts on the NIC, which can lower NIC throughput once they no longer fit its context cache. Every quiet also scans all `n_pes × QPS_PER_PE` QP slots, so quiet gets slower as QPs are added.
  - With fewer concurrent work-groups than QPs, round-robin selection spreads the work over QPs without any gain, and the cost remains. Use 1 for latency, and the number of concurrently issuing work-groups for bandwidth.
- `ISHMEM_IBGDA_DB_BATCH_SIZE=16`
  - *Scope*: only the scalar path batches (see [Doorbell batching by posting path](#doorbell-batching-by-posting-path)). `put_nbi_bw_scaling_qp` posts through the cooperative work-group path, which fences and rings on every call, so this value does not change that benchmark: with a QP per work-group, every put rings its own doorbell.
  - *Gain*, for single work-items posting many puts: a doorbell is a system-scope release fence plus uncached MMIO writes over PCIe (the doorbell record and the UAR), and each fence costs microseconds (see [6.1](#61-optimize-for-latency-small-messages--4kb)). Ringing once per 16 WQEs spreads that cost over 16 messages and raises the posting rate. This matters most for small and medium messages, where posting rather than the link limits bandwidth.
  - *Cost*: WQEs posted since the last boundary wait until the QP's WQE count reaches the next multiple of 16, or the next `ishmem_fence` or `ishmem_quiet`, so the NIC starts them later and latency goes up. Up to 15 WQEs can wait. The count is cumulative per QP, so the next boundary after a quiet can be fewer than 16 puts away. Use 1 for latency-sensitive or sparse puts.

**Chunking clarification**:
- Normal direct NBI PUT encodes the complete message in one WQE; the NIC performs MTU packetization and DMA pipelining.
- `ISHMEMI_IBGDA_NBI_PUT_CHUNK_SIZE=64KiB` applies only to the explicit `ishmemx_putmem_nbi_subgroup()` cooperative path.
- `QPS_PER_PE` increases concurrency between independent WQEs/messages; it does not split one NBI PUT message.
- Automatic large-message chunking is reserved for blocking PUT (64MiB threshold, 4MiB chunks) and GET paths, where completion or READ pipeline behavior justifies multiple WQEs.

On b70-hq-2, direct NBI PUT with one QP and `DB_BATCH_SIZE=0` reached 45.33GB/s at 1MiB, 47.75GB/s at 16MiB, and 47.87GB/s at 32MiB. If a different topology does not reach line rate, first verify GPU-NIC PCIe affinity, RoCE traffic class, and QP concurrency before adding message chunking.

### 6.3 Multi-Work-Group Parallelism

For workloads with many concurrent GPU threads issuing RDMA, give each concurrently issuing work-group its own QP, with the trade-offs described in [6.2](#62-optimize-for-bandwidth-large-messages--64kb). That needs the `_qp` APIs: the other work-group APIs pick a QP round-robin on every call, so work-groups can share QPs even with `QPS_PER_PE` equal to the number of work-groups. `put_nbi_bw_scaling_qp` pins work-group *g* to QP *g*:

```bash
# Multi-WG configuration, up to 256 work-groups, one QP each:
export ISHMEM_IBGDA_QPS_PER_PE=256       # At least the number of work-groups
export ISHMEM_IBGDA_DB_BATCH_SIZE=16     # Scalar posts only; work-group puts ring on every call

mpirun -n 2 ... build/test/performance/put_nbi_bw_scaling_qp \
  --max-groups 256 -w 32 --min 8 -m 1048576
```

`scripts/put_nbi_bw_scaling_bench.sh` runs this benchmark with these settings and plots the results.

`put_nbi_bw` uses the non-`_qp` APIs, so its `device_multi_wg` mode measures the shared round-robin case instead. Its test mode options:
- `device` — single work-item (baseline latency)
- `device_grp1` — single work-group with `-w` work-items
- `device_multi_wg` — multiple work-groups with `-w` WG-size and `-g` max-groups

### 6.4 CPU-Assisted Mode (Proxy Fallback)

When `DIRECT_DOORBELL=0`, the CPU proxy thread handles doorbell ringing:

```bash
export ISHMEM_IBGDA_DIRECT_DOORBELL=0    # CPU proxy mode
export I_MPI_FABRICS=shm:ofi             # Need OFI fabric for proxy path
```

**Trade-off**: Higher latency (~2–5x vs direct doorbell) but better compatibility and support for operations not yet implemented in GPU-direct path.

### 6.5 GPU-NIC Affinity (Critical for Performance!)

Ensure each GPU uses the NIC on the same PCIe switch:

```bash
# Check topology:
ibv_devinfo | grep "hca_id\|phys_port"
xpu-smi topology -m

# Assign per-rank (example: 8-GPU 8-NIC system):
# Rank 0: GPU3 + mlx5_2 (same PCIe switch)
# Rank 1: GPU7 + mlx5_6 (same PCIe switch)
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
# Per-rank in mpirun:
#   Rank 0: ZE_AFFINITY_MASK=3, ISHMEM_IBGDA_NIC=mlx5_2
#   Rank 1: ZE_AFFINITY_MASK=7, ISHMEM_IBGDA_NIC=mlx5_6
```

**Key insight**: Cross-switch GPU-NIC pairing can reduce bandwidth by 30–50% due to PCIe hop penalty.

### 6.6 Parameter Impact Summary

| Parameter | Latency Impact | Bandwidth Impact | Recommendation |
|-----------|---------------|-----------------|----------------|
| `DIRECT_DOORBELL=1` | ↓↓ (bypass CPU) | ↑ (pipeline) | Always ON for perf |
| `QPS_PER_PE` ↑ | neutral; slower init and quiet | ↑↑ (parallelism) with many concurrent WGs | 1 for latency; for BW, one per concurrent WG with the `_qp` APIs (256 for 256 WGs) |
| `DB_BATCH_SIZE` ↑ | ↑ (WQEs wait for the doorbell) | ↑ (amortize doorbell) | Scalar posts only. 1 for latency, 16 for BW with many single work-item puts per QP |
| `SYMMETRIC_SIZE` ↑ | neutral | enables large xfers | 256MB minimum |
| `IB_TRAFFIC_CLASS=96` | ↓ (priority) | ↑ (priority) | Enable on supported switches |
| `GPU_IPC=0` | forces RDMA | forces RDMA | Disable for IBGDA-only bench |
| GPU-NIC affinity | ↓↓ | ↑↑ | MUST match PCIe topology |

---

## 7. Performance Baselines (Reference)

| Test | Small-msg Latency | Peak Bandwidth | Configuration |
|------|------------------|----------------|---------------|
| put_nbi_bw (DD=1) | 5.8 µs | 48 GB/s | QPS=1, batch=0 |
| get_nbi_bw (DD=1) | ~7 µs | 43 GB/s | QPS=1, batch=0 |

*Measured on: 2× Intel(R) Arc(TM) Pro GPU B70, ConnectX-8, same PCIe switch, kernel 6.19.14*

With batch=0, how soon a transfer starts depends on the posting path (see [Doorbell batching by posting path](#doorbell-batching-by-posting-path)): `put_nbi_bw` puts ring no doorbell of their own and wait for quiet, while `get_nbi_bw` GETs of 128 KiB or more ring after posting their chunks.
