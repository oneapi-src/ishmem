# IBGDA (Intel® GPU Direct RDMA) Design Document

**Version**: 2.9
**Date**: 2026-10-20
**Author**: ISHMEM Development Team
**Description**: This document describes in detail the design, implementation, and communication flow of the IBGDA subsystem in ISHMEM.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture Design](#architecture-design)
3. [Memory Allocation Flow](#memory-allocation-flow)
4. [How the NIC Accesses GPU VRAM (DMA-BUF + UMEM Pipeline)](#how-the-nic-accesses-gpu-vram-dma-buf--umem-pipeline)
5. [QP Creation Flow](#qp-creation-flow)
6. [Communication Setup Flow](#communication-setup-flow)
7. [Data Transfer Flow](#data-transfer-flow)
8. [Broadcom Thor2 (bnxt_re) IBGDA Support](#broadcom-thor2-bnxt_re-ibgda-support)
9. [Key Technical Decisions](#key-technical-decisions)
10. [Host-Initiated Operations](#host-initiated-operations)
11. [Automatic NIC/GPU Selection and Affinity](#automatic-nicgpu-selection-and-affinity)
12. [Hot Issues — Performance-Critical Problems and Fix History](#hot-issues--performance-critical-problems-and-fix-history)

---

## Overview

### Goals

IBGDA provides a **direct RDMA communication path** between Intel® GPUs and RDMA NICs (Mellanox mlx5, Broadcom bnxt), bypassing the CPU as an intermediary:

- **Communication path**: GPU local memory ↔ BDF (RDMA NIC) ↔ remote PE GPU memory
- **Bandwidth optimization**: fully leverage PCIe P2P and GPU-direct capabilities, avoiding CPU copies
- **Low latency**: the NIC directly accesses the SQ (Send Queue) / DBR (Doorbell Record) in GPU VRAM

### Core Concepts

| Component | Description |
|------|------|
| **SQ** (Send Queue) | Queue of WQEs (Work Queue Entries) executed by NIC firmware, located in GPU VRAM |
| **SND_DBR** (Send Doorbell Record) | 8-byte buffer; the GPU kernel writes the producer index to notify the NIC that new WQEs are available |
| **UAR** (User Access Region) | NIC BAR0 MMIO page; a GPU write triggers immediate NIC processing (mlx5-specific) |
| **UMEM** (User Memory) | Memory object in mlx5dv used to register CPU/GPU memory with NIC hardware |
| **DMA-buf** | Linux kernel framework that allows a GPU driver (exporter) and NIC driver (importer) to share memory pages |
| **DEVX** | "Device Expose", Mellanox's firmware-level API for custom QP creation and configuration |
| **bnxt_re DV** | Broadcom Thor2 Direct Verb API, similar to mlx5 DEVX, used for GPU-direct QP creation |

---

## Architecture Design

### High-Level Topology

```
┌─────────────────────────────────────────────────────────────┐
│ Process (OpenSHMEM Application)                            │
│  ├─ GPU VRAM (zeMemAllocDevice + DMA-BUF export)          │
│  │  ├─ SQ Buffer (16384 × 64B WQE slots = 1 MiB)          │
│  │  ├─ SND_DBR Buffer (8B doorbell record)                │
│  │  ├─ CQ Buffer (256 × 64B CQE slots)                    │
│  │  └─ Symmetric Heap (SHMEM data)                        │
│  └─ Level Zero Runtime (GPU command submission)           │
└─────────────────────────────────────────────────────────────┘
           │
           │ (dma-buf PRIME export)
           ▼
┌─────────────────────────────────────────────────────────────┐
│ Mellanox MLX5 NIC Driver                                   │
│  ├─ UMEM Registration (DMA-buf P2P path or Host VA path)  │
│  ├─ Create QP (DEVX firmware command)                     │
│  ├─ Hardware Resources:                                   │
│  │  ├─ SQ pointer (maps GPU VRAM physical address via     │
│  │  │   UMEM)                                             │
│  │  ├─ SND_DBR hardware counter (also in GPU VRAM)        │
│  │  ├─ UAR MMIO (BAR0 mapped into GPU VA for doorbell)    │
│  │  └─ Completion Queue (CQ) — VRAM or Host               │
│  └─ QP State Machine (RESET→INIT→RTR→RTS)                 │
└─────────────────────────────────────────────────────────────┘
           │
           │ (RoCEv2 / InfiniBand)
           ▼
┌─────────────────────────────────────────────────────────────┐
│ Remote PE (receiver)                                       │
│  ├─ Symmetric Heap MR (Memory Region)                     │
│  └─ Completion processing                                  │
└─────────────────────────────────────────────────────────────┘
```

### Execution Modes

IBGDA supports two QP creation modes:

| Mode | Method | Use Case |
|------|------|---------|
| **DEVX** | Firmware-level `mlx5dv_devx_obj_create` | ✅ Preferred; direct registration of GPU device memory |
| **IBVerbs** | High-level library `mlx5dv_create_qp` | ✅ Fallback; better compatibility |

---

## Memory Allocation Flow

### Overall Flow Diagram

```
┌─────────────────────────────────────────┐
│ Initialization: ishmemi_ibgda_init_nic_qps_devx() │
└──────────────────┬──────────────────────┘
                   │
     ┌─────────────┴──────────────┐
     │                            │
     ▼ Attempt GPU Device Memory   ▼ Fallback: Host Memory
  (preferred path)              (backup path)
     │                            │
   Step 1a:                      Step 1b:
   zeMemAllocDevice()            zeMemAllocHost()
     + ZE_EXTERNAL_MEMORY        (ishmemi_usm_alloc_host)
       _EXPORT_DESC                  │
     + zeMemAllocDevice              │
       (SQ + DBR)                    │
     │                              │
     ▼ (Device alloc fails           ▼
     │  → fallback to host)         (pinned host memory)
     │                              │
  Step 2a:                       Step 2b:
  zeMemGetAllocProperties        Use CPU VA directly
  + DMA-buf fd export            (no export needed)
     │                            │
     ├────────┬────────┬──────────┤
     │        │        │          │
     ▼        ▼        ▼          ▼
  Step 3: related mlx5dv_devx_umem_reg
  ├─ Device memory:
  │  mlx5dv_devx_umem_reg_ex()
  │  (DMAbuf fd + MLX5DV_UMEM_MASK_DMABUF)
  │
  └─ Host memory:
     mlx5dv_devx_umem_reg()
     (CPU VA path)
     │
     ▼
   UMEM ID
   (registered with NIC hardware)
```

### Step 1: Allocate SQ and DBR Buffers

#### 1a. GPU Device Memory Path (Preferred)

**Requirements**:
- `mlx5dv_devx_umem_reg_ex` must exist (`rdma-core >= 35`)
- The Intel® GPU driver must support DMA-buf PRIME export

**Code flow**:

```cpp
// Declare intent to export DMA-buf
ze_external_memory_export_desc_t ext_exp = {};
ext_exp.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC;
ext_exp.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;

ze_device_mem_alloc_desc_t dev_desc = {};
dev_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
dev_desc.pNext = &ext_exp;  // chain export descriptor

// Allocate SQ and DBR buffers
zeMemAllocDevice(ishmemi_ze_context, &dev_desc,
                 SQ_BUF_BYTES, 64, ishmemi_gpu_device, &sq_buf);
zeMemAllocDevice(ishmemi_ze_context, &dev_desc,
                 DBR_BUF_BYTES, 64, ishmemi_gpu_device, &dbr_buf);

// Zero buffers in a GPU kernel (avoid garbage WQEs)
ze_command_queue_desc_t cq_desc = {};
cq_desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
zeCommandListCreateImmediate(ishmemi_ze_context, ishmemi_gpu_device,
                             &cq_desc, &imm_list);
zeCommandListAppendMemoryFill(imm_list, sq_buf, &zero, 1,
                             SQ_BUF_BYTES, nullptr, 0, nullptr);
zeCommandListAppendMemoryFill(imm_list, dbr_buf, &zero, 1,
                             DBR_BUF_BYTES, nullptr, 0, nullptr);
zeCommandListDestroy(imm_list);

using_device_mem = true;
```

**Advantages**:
- ✅ WQEs generated by the GPU are written at GPU-local bandwidth
- ✅ The NIC accesses them directly over PCIe P2P, with no CPU involvement

**Buffer sizes**:
- SQ: 16384 WQEs × 64B = **1 MiB** (must be a power of two, `log_sq_size=14`)
- SND_DBR: **8 B** (`2×uint32`: `[31:0]=RQ count [63:32]=SQ count`)
- CQ: 256 CQEs × 64B = **16 KiB** (`log_cq_size=8`)
- Actual allocations are rounded up to 64 KiB (`MIN_USM_ALLOC_SIZE`) to satisfy Level Zero DMA-BUF export constraints

#### 1b. Host Memory Path (Fallback)

**Triggers**:
- GPU device memory allocation fails
- DMA-buf API is unavailable (older `rdma-core`)
- The GPU driver does not support export

**Code flow**:

```cpp
// Allocate pinned host memory (shared VA)
ishmemi_usm_alloc_host(&sq_buf, SQ_BUF_BYTES);
ishmemi_usm_alloc_host(&dbr_buf, DBR_BUF_BYTES);

// Zero on the CPU
::memset(sq_buf, 0, SQ_BUF_BYTES);
::memset(dbr_buf, 0, DBR_BUF_BYTES);
```

**Characteristics**:
- CPU and GPU share the virtual address (unified addressing)
- Still usable for RDMA (via the CPU page table)
- Slower than GPU device memory (crosses PCIe)

---

### Step 2: UMEM Registration (NIC Side)

UMEM is a memory object in mlx5 firmware that connects application buffers to NIC hardware.

#### 2a. Device Memory: DMA-buf Path

**Key idea**:
- Export a file descriptor (FD) for GPU memory
- The mlx5 driver acquires the memory pages through the DMA-buf framework
- No CPU page table is required (bypasses `get_user_pages`)

**Code flow**:

```cpp
// Export DMA-buf FD from GPU allocation address
ze_external_memory_export_fd_t exp_fd = {};
exp_fd.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD;
exp_fd.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
exp_fd.fd = -1;

ze_memory_allocation_properties_t mem_props = {};
mem_props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
mem_props.pNext = &exp_fd;

zeMemGetAllocProperties(ishmemi_ze_context, buf, &mem_props, &alloc_dev);
// exp_fd.fd now contains the DMA-buf FD

// Register with the mlx5 NIC
mlx5dv_devx_umem_in umem_in = {};
umem_in.addr = nullptr;  // offset 0 within dmabuf
umem_in.size = bufsz;
umem_in.access = IBV_ACCESS_LOCAL_WRITE;
umem_in.comp_mask = MLX5DV_UMEM_MASK_DMABUF;
umem_in.dmabuf_fd = exp_fd.fd;

mlx5dv_devx_umem *umem = mlx5dv_devx_umem_reg_ex(ctx, &umem_in);

// Do NOT close exp_fd.fd: it belongs to Level Zero (see "DMA-BUF fd ownership" below)
// umem->umem_id is used by create_qp
```

#### 2b. Host Memory: CPU VA Path

**Code flow**:

```cpp
// Register CPU virtual address directly
// The mlx5 driver internally calls get_user_pages()
mlx5dv_devx_umem *umem = mlx5dv_devx_umem_reg(ctx, buf, bufsz,
                                               IBV_ACCESS_LOCAL_WRITE);
// umem->umem_id is used by create_qp
```

**What `get_user_pages()` does**:
1. Walks the application's VMA (Virtual Memory Area)
2. Pins physical page frames to prevent paging
3. Sets up IOMMU mappings for NIC DMA access

---

## How the NIC Accesses GPU VRAM (DMA-BUF + UMEM Pipeline)

### Problem

In mlx5 IBGDA, both SQ and SND_DBR are allocated in **GPU VRAM** (through `ishmemi_usm_alloc_device_dmabuf`).
The GPU kernel writes WQEs and doorbell records at local bandwidth, but the NIC must read them using PCIe P2P DMA.
The question is: how does the NIC firmware learn the physical DMA addresses of the SQ/DBR buffers in GPU VRAM?

### Solution: Linux DMA-BUF Cross-Device Sharing

```
zeMemAllocDevice (GPU VRAM)
    ↓ export
zeMemGetAllocProperties → DMA-BUF fd
    ↓ register
mlx5dv_devx_umem_reg_ex(dmabuf_fd) → umem_id
    ↓ wire into QP
DEVX CREATE_QP(wq_umem_id=sq_umem, dbr_umem_id=dbr_umem)
    ↓
NIC FW uses umem_id to perform PCIe P2P DMA reads/writes on GPU VRAM
```

### Detailed Flow

#### Step 1: Allocate Exportable GPU VRAM

```cpp
// pNext chains ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF
// → tells the Level Zero driver this allocation can be exported as a Linux DMA-BUF
ze_external_memory_export_desc_t export_desc = {
    .flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
};
ze_device_mem_alloc_desc_t device_desc = {
    .pNext = &export_desc,
};
zeMemAllocDevice(ctx, &device_desc, size, 64, gpu, &ptr);
```

Internally, the Level Zero runtime (`compute-runtime`) uses xe DRM `GEM_CREATE` to allocate a VRAM BO,
and marks it exportable through `PRIME_HANDLE_TO_FD`.

#### Step 2: Export DMA-BUF fd → Register as mlx5 UMEM

```cpp
// Get DMA-BUF fd from the Level Zero USM pointer
int fd = -1;
ishmemi_usm_get_dmabuf_fd(ptr, &fd);
// → internally: zeMemGetAllocProperties + PRIME_HANDLE_TO_FD

// Register the DMA-BUF fd as an mlx5 DEVX UMEM
mlx5dv_devx_umem_in umem_in = {};
umem_in.size      = size;
umem_in.dmabuf_fd = fd;                     // ← key: DMA-BUF fd
umem_in.comp_mask = MLX5DV_UMEM_MASK_DMABUF;
umem_in.access    = IBV_ACCESS_LOCAL_WRITE;

mlx5dv_devx_umem *umem = mlx5dv_devx_umem_reg_ex(ctx, &umem_in);
// Do NOT close(fd): it belongs to Level Zero (see "DMA-BUF fd ownership" below)
// umem->umem_id is used in CREATE_QP
```

#### DMA-BUF fd ownership

`ishmemi_usm_get_dmabuf_fd` (`zeMemGetAllocProperties` with an export-fd descriptor) does not
return a new descriptor. It returns the fd that Level Zero keeps for the allocation, which is
also the fd Level Zero later puts in that allocation's IPC handles (`zeMemGetIpcHandle`). The
NIC driver takes its own reference when the fd is registered, but closing the fd breaks Level
Zero's cached handle. Every later IPC handle for the allocation then carries a closed fd, or a
reused number pointing at another object.

The Intel® MPI Library's fast GPU-copy path maps these handles with `mmap` for
collectives on heap buffers. With the heap's
fd closed, the collectives failed with `failed to mmap handle <fd>`, and a reused fd number can
silently map the wrong object. The same applies to every buffer whose fd is registered: the
heap MR, the ibuf MR and the devx umems. ishmem therefore never closes these fds (Hot Issue #8).
Fds that ishmem opens itself, such as the `nic_bar_bridge` export, are still closed.

#### Step 3: Kernel-Level DMA-BUF Attach

Inside the mlx5 kernel driver, `mlx5dv_devx_umem_reg_ex` executes:

```
xe driver (GPU, exporter)                mlx5 driver (NIC, importer)
─────────────────────────                ──────────────────────────────
GEM BO (VRAM)
  → PRIME_HANDLE_TO_FD
    → dma_buf fd ─────────────────→  dma_buf_get(fd)
                                       → dma_buf_attach(dev=mlx5)
                                       → dma_buf_map_attachment()
                                         → xe_dmabuf_map() callback
                                           → returns sg_table of VRAM physical addresses
                                       → umem_reg(sg_table)
                                         → register in NIC FW page table
                                       → NIC can directly do PCIe P2P DMA read/write
```

Key steps:
1. `dma_buf_get(fd)` — the NIC driver acquires a reference to the DMA-BUF object
2. `dma_buf_attach()` — attaches the NIC device to the DMA-BUF
3. `dma_buf_map_attachment()` — triggers the GPU driver's `xe_dmabuf_map()` callback
4. `xe_dmabuf_map()` returns an `sg_table` containing the **physical DMA addresses** of the GPU VRAM
5. The mlx5 driver registers those physical addresses as UMEM, giving NIC firmware direct DMA access

#### Step 4: Runtime NIC Access Pattern

After QP creation, the NIC firmware knows the physical DMA addresses of SQ and DBR (from the UMEM-registered `sg_table`):

| Operation | Direction | Path |
|------|------|------|
| **NIC reads SQ WQE** | NIC ← GPU VRAM | PCIe P2P DMA read from VRAM |
| **NIC reads SND_DBR** | NIC ← GPU VRAM | PCIe P2P DMA polls DBR in VRAM |
| **NIC writes CQE** | NIC → GPU VRAM | PCIe P2P DMA writes CQEs into VRAM |
| **GPU writes WQE** | GPU → VRAM | GPU-local write (full bandwidth) |
| **GPU writes SND_DBR** | GPU → VRAM | GPU-local write (~10 ns) |
| **GPU writes UAR** | GPU → NIC BAR0 | PCIe MMIO write triggers the NIC |

### Comparison with the Host Memory Path

| Feature | GPU VRAM (DMA-BUF) | Host Memory (pinned) |
|------|-------------------|---------------------|
| GPU WQE write bandwidth | GPU-local (~300 GB/s PVC) | Across PCIe (~40 GB/s) |
| NIC WQE read | PCIe P2P DMA | DMA from host DRAM |
| Kernel mechanism | DMA-BUF + `sg_table` | `get_user_pages` + IOMMU |
| Dependencies | `rdma-core ≥ 35` + xe DMA-BUF | Generic (high compatibility) |
| CPU involvement | None | None after pinning |

---

## QP Creation Flow

### Step Overview

```
④ DEVX CREATE_QP ──→ QP Handle (RESET state)
         │
         ├─ Input parameters:
         │  ├─ wq_umem_id (SQ buffer ID)
         │  ├─ dbr_umem_id (DBR buffer ID)
         │  ├─ pdn (Protection Domain number)
         │  ├─ cqn (Completion Queue number)
         │  ├─ uar_page (User Access Region page)
         │  └─ log_sq_size=5 (32 WQEs)
         │
         └─ Output parameters:
            └─ QPN (Queue Pair Number)
                 │
                 ▼ (later in provision_qps)
            ④b. RST→INIT transition (DEVX)
                 │
                 ▼ (remote PE info exchange)
            ④c. INIT→RTR transition (DEVX)
                 │
                 ▼
            ④d. RTR→RTS transition (DEVX)
                 │
                 ▼
                 QP Ready ✓
```

### Step 4: DEVX CREATE_QP (Detailed)

**Purpose**:
- Configure NIC firmware to create a QP on top of the given UMEM buffers
- Unlike the higher-level `mlx5dv_create_qp`, DEVX communicates directly using opaque binary blobs

**Key parameters**:

| Field | Value | Description |
|------|-----|------|
| `opcode` | `MLX5_CMD_OP_CREATE_QP` | Firmware CREATE_QP command |
| `wq_umem_id` | uint32 | ID of the SQ UMEM object |
| `wq_umem_offset` | 0 | Offset of the SQ within the UMEM |
| `wq_umem_valid` | 1 | Enable UMEM-backed SQ |
| `qpc.st` | 0 | QP service type: RC (Reliable Connected) |
| `qpc.pm_state` | 3 | "MIGRATED" (fully operational) |
| `qpc.pd` | pdn | Protection domain number |
| `qpc.uar_page` | uar_id | User Access Region page ID (individually allocated per QP) |
| `qpc.cqn_snd` | slot_cqn | Per-QP DEVX CQ number |
| `qpc.cqn_rcv` | slot_cqn | Receive CQ number (same as `cqn_snd`) |
| `qpc.log_sq_size` | 14 | SQ size = $2^{14}$ = 16384 WQEs |
| `qpc.log_rq_size` | 0 | RQ size = 0 (no receive queue) |
| `qpc.rq_type` | `0x1` (SRQ) | Firmware requires SRQ mode when `log_rq_size=0` |
| `qpc.srqn_rmpn_xrqn` | nic_srqn | Shared SRQ number |
| `qpc.dbr_umem_valid` | 1 | Enable UMEM-backed DBR |
| `qpc.dbr_umem_id` | uint32 | ID of the DBR UMEM object |
| `qpc.dbr_addr` | 0 | Offset of the DBR within the UMEM |

**Code implementation**:

```cpp
uint8_t cr_in[DEVX_ST_SZ_BYTES(create_qp_in)]   = {};
uint8_t cr_out[DEVX_ST_SZ_BYTES(create_qp_out)] = {};

// Set opcode and UMEM information
DEVX_SET(create_qp_in, cr_in, opcode, MLX5_CMD_OP_CREATE_QP);
DEVX_SET(create_qp_in, cr_in, wq_umem_id,
         ishmemi_ibgda_state.nic_sq_umems[pe]->umem_id);
DEVX_SET64(create_qp_in, cr_in, wq_umem_offset, 0);
DEVX_SET(create_qp_in, cr_in, wq_umem_valid, 1);

// Configure QP context (QPC)
void *qpc = DEVX_ADDR_OF(create_qp_in, cr_in, qpc);
DEVX_SET(qpc, qpc, st, 0);               // RC
DEVX_SET(qpc, qpc, pm_state, 3);         // MIGRATED
DEVX_SET(qpc, qpc, pd, pdn);
DEVX_SET(qpc, qpc, uar_page, static_cast<uint32_t>(slot_uar->page_id));
const uint32_t slot_cqn = ishmemi_ibgda_state.nic_cqns[slot];
DEVX_SET(qpc, qpc, cqn_snd, slot_cqn);
DEVX_SET(qpc, qpc, cqn_rcv, slot_cqn);
DEVX_SET(qpc, qpc, log_sq_size, 14);     // 16384 WQEs
DEVX_SET(qpc, qpc, log_rq_size, 0);      // no RQ
// FW requires SRQ mode when log_rq_size=0
DEVX_SET(qpc, qpc, rq_type, 0x1);        // SRQ mode
DEVX_SET(qpc, qpc, srqn_rmpn_xrqn, ishmemi_ibgda_state.nic_srqn);
DEVX_SET(qpc, qpc, dbr_umem_valid, 1);
DEVX_SET(qpc, qpc, dbr_umem_id,
         ishmemi_ibgda_state.nic_dbr_umems[pe]->umem_id);
DEVX_SET64(qpc, qpc, dbr_addr, 0);

// Submit to firmware
mlx5dv_devx_obj *devx_qp = mlx5dv_devx_obj_create(
    ctx, cr_in, sizeof(cr_in), cr_out, sizeof(cr_out));

// Extract QPN (Queue Pair Number)
uint32_t qpn = DEVX_GET(create_qp_out, cr_out, qpn);
ishmemi_ibgda_state.nic_qpns[pe] = qpn;
```

---

## Communication Setup Flow

### Phase Overview

```
Phase 1: Local initialization
  ├─ Register symmetric heap as RDMA MR
  │  ├─ ibv_reg_mr(heap_base, heap_length)
  │  └─ Extract lkey, rkey
  │
  └─ Query port info & GID
     ├─ ibv_query_port (active MTU, link layer)
     └─ ibv_query_gid (RoCEv2, GID index 1)

Phase 2: QP state RESET → INIT (local)
  ├─ (DEVX: done in init_nic_qps_devx)
  └─ (IBVerbs: transition to INIT via ibv_modify_qp)

Phase 3: Exchange topology information
  └─ fcollect: each PE broadcasts its QPN, rkey, port, and GID
     ├─ local_info[pe] = { qpn, rkey, port, gid }
     └─ all PEs obtain the local_info[] array

Phase 4: QP state transitions INIT → RTR → RTS (remote connection)
  Each PE performs for each remote PE:
  ├─ INIT → RTR (Receive Transport Ready)
  │  ├─ Configure primary address path (remote_qpn, MTU, RoCE routing)
  │  └─ mlx5dv_devx_obj_modify(..., init2rtr_qp_in, ...)
  │
  └─ RTR → RTS (Ready To Send)
     ├─ Configure transmit parameters (retry, RNR retry)
     └─ mlx5dv_devx_obj_modify(..., rtr2rts_qp_in, ...)

✓ Communication fully established
```

### Phase 1: Local Initialization

#### 1a. Register Symmetric Heap as RDMA MR

**Purpose**:
Expose shared memory as RDMA-accessible so a remote PE's NIC can write to it (RDMA WRITE)

**Code**:

```cpp
constexpr int mr_access = IBV_ACCESS_LOCAL_WRITE |
                          IBV_ACCESS_REMOTE_WRITE |
                          IBV_ACCESS_REMOTE_READ;

ishmemi_ibgda_state.heap_mr = ibv_reg_mr(
    ishmemi_ibgda_state.mlx5_pd,
    ishmemi_heap_base,
    ishmemi_heap_length,
    mr_access
);

// Extract keys
uint32_t my_lkey = ishmemi_ibgda_state.heap_mr->lkey;  // local
uint32_t my_rkey = ishmemi_ibgda_state.heap_mr->rkey;  // remote
```

**Security/permissions**:
- `LOCAL_WRITE`: the local PE's GPU kernel can read and write the heap
- `REMOTE_WRITE`: a remote PE's NIC can RDMA WRITE into the heap
- `REMOTE_READ`: a remote PE's NIC can RDMA READ from the heap

#### 1b. Query the IB Port and GID

**Purpose**:
Determine RoCE routing parameters (local GID, MTU, port number)

```cpp
const uint8_t IB_PORT = 1;
const int GID_IDX = 1;  // RoCEv2

// Query port attributes
ibv_port_attr port_attr = {};
ibv_query_port(ctx, IB_PORT, &port_attr);
// → port_attr.active_mtu (likely 1024, 2048, 4096)

// Query GID (RoCEv2)
ibv_gid my_gid = {};
if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    ibv_query_gid(ctx, IB_PORT, GID_IDX, &my_gid);
}
```

---

### Phase 2: QP State RESET → INIT

#### DEVX Path (already completed in `init_nic_qps_devx`)

```cpp
// RST2INIT DEVX command (internal flow, not repeated in provision_qps)
uint8_t r2i_in[DEVX_ST_SZ_BYTES(rst2init_qp_in)]   = {};
uint8_t r2i_out[DEVX_ST_SZ_BYTES(rst2init_qp_out)] = {};

DEVX_SET(rst2init_qp_in, r2i_in, opcode, MLX5_CMD_OP_RST2INIT_QP);
DEVX_SET(rst2init_qp_in, r2i_in, qpn, nic_qpns[pe]);

void *r2i_qpc = DEVX_ADDR_OF(rst2init_qp_in, r2i_in, qpc);
DEVX_SET(qpc, r2i_qpc, pm_state, 3);
DEVX_SET(qpc, r2i_qpc, primary_address_path.vhca_port_num, 1);
DEVX_SET(qpc, r2i_qpc, rwe, 1);  // Remote Write Enable
DEVX_SET(qpc, r2i_qpc, rre, 1);  // Remote Read Enable
DEVX_SET(qpc, r2i_qpc, rae, 1);  // Remote Atomic Enable
DEVX_SET(qpc, r2i_qpc, atomic_mode, 1);  // UP_TO_64BIT

mlx5dv_devx_obj_modify(nic_devx_qps[pe], r2i_in, ..., r2i_out, ...);
```

#### IBVerbs Path

```cpp
// If using high-level ibverbs, perform this in provision
for (size_t pe = 0; pe < n_pes; ++pe) {
    ibv_qp *qp = nic_qps[pe];

    // RESET state
    ibv_qp_attr reset_attr = { .qp_state = IBV_QPS_RESET };
    ibv_modify_qp(qp, &reset_attr, IBV_QP_STATE);

    // INIT state
    ibv_qp_attr init_attr = {
        .qp_state = IBV_QPS_INIT,
        .pkey_index = 0,
        .port_num = IB_PORT,
        .qp_access_flags = IBV_ACCESS_REMOTE_WRITE |
                          IBV_ACCESS_REMOTE_READ |
                          IBV_ACCESS_LOCAL_WRITE
    };
    ibv_modify_qp(qp, &init_attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
                                   IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
}
```

---

### Phase 3: Exchange Endpoint Information

**Purpose**:
All PEs collect each other's QPN, RKEY, and GID to establish point-to-point connections

```cpp
// Each PE builds its local information
struct ishmemi_ibgda_qp_info_t {
    uint32_t qpn;          // my QP number
    uint32_t rkey;         // my MR rkey
    uint8_t  port;         // IB port number
    uint8_t  gid[16];      // IPv6 GID
};

ishmemi_ibgda_qp_info_t my_info = {
    .qpn = devx_mode ? nic_qpns[0] : nic_qps[0]->qp_num,
    .rkey = my_rkey,
    .port = IB_PORT
};
::memcpy(my_info.gid, my_gid.raw, 16);

// Broadcast via runtime fcollect
ishmemi_ibgda_qp_info_t *local_info = new ishmemi_ibgda_qp_info_t[n_pes];
ishmemi_runtime->fcollect(local_info, &my_info, sizeof(ishmemi_ibgda_qp_info_t));

// local_info[pe] now contains the information for PE pe
```

---

### Phase 4: QP State Transitions (INIT → RTR → RTS)

Each PE performs this flow for each remote PE:

#### 4a. INIT → RTR (Receive Transport Ready)

**Purpose**:
Configure the local QP to receive traffic from a specific remote QP

**DEVX path**:

```cpp
uint8_t i2r_in[DEVX_ST_SZ_BYTES(init2rtr_qp_in)]   = {};
uint8_t i2r_out[DEVX_ST_SZ_BYTES(init2rtr_qp_out)] = {};

DEVX_SET(init2rtr_qp_in, i2r_in, opcode, MLX5_CMD_OP_INIT2RTR_QP);
DEVX_SET(init2rtr_qp_in, i2r_in, qpn, nic_qpns[pe]);

void *i2r_qpc = DEVX_ADDR_OF(init2rtr_qp_in, i2r_in, qpc);

// Transport parameters
DEVX_SET(qpc, i2r_qpc, mtu, port_attr.active_mtu);
DEVX_SET(qpc, i2r_qpc, log_msg_max, 30);  // max message size ~1GB
DEVX_SET(qpc, i2r_qpc, min_rnr_nak, 12);  // RNR retry interval

// Remote QP identity
const ishmemi_ibgda_qp_info_t &ri = local_info[pe];  // remote info
DEVX_SET(qpc, i2r_qpc, remote_qpn, ri.qpn);
DEVX_SET(qpc, i2r_qpc, next_rcv_psn, 0);

// Access permissions
DEVX_SET(qpc, i2r_qpc, rre, 1);  // Remote Read Enable
DEVX_SET(qpc, i2r_qpc, rwe, 1);  // Remote Write Enable

// Primary address path (RoCE)
void *ap = DEVX_ADDR_OF(qpc, i2r_qpc, primary_address_path);
DEVX_SET(ads, ap, vhca_port_num, IB_PORT);
DEVX_SET(ads, ap, grh, 1);  // Global Routing Header (required by RoCE)
DEVX_SET(ads, ap, src_addr_index, GID_IDX);
DEVX_SET(ads, ap, hop_limit, 64);
::memcpy(DEVX_ADDR_OF(ads, ap, rgid_rip), ri.gid, 16);  // remote GID

mlx5dv_devx_obj_modify(nic_devx_qps[pe], i2r_in, ..., i2r_out, ...);
```

**IBVerbs path**:

```cpp
ibv_qp_attr rtr_attr = {
    .qp_state = IBV_QPS_RTR,
    .path_mtu = port_attr.active_mtu,
    .dest_qp_num = ri.qpn,
    .rq_psn = 0,
    .max_dest_rd_atomic = 1,
    .min_rnr_timer = 12,
    .ah_attr = {
        .is_global = 1,
        .port_num = IB_PORT,
        .grh = { .sgid_index = GID_IDX }
    }
};
::memcpy(rtr_attr.ah_attr.grh.dgid.raw, ri.gid, 16);

ibv_modify_qp(qp, &rtr_attr,
              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
              IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
```

#### 4b. RTR → RTS (Ready To Send)

**Purpose**:
Enable the transmit path so the local QP can send packets to the remote QP

**DEVX path**:

```cpp
uint8_t r2s_in[DEVX_ST_SZ_BYTES(rtr2rts_qp_in)]   = {};
uint8_t r2s_out[DEVX_ST_SZ_BYTES(rtr2rts_qp_out)] = {};

DEVX_SET(rtr2rts_qp_in, r2s_in, opcode, MLX5_CMD_OP_RTR2RTS_QP);
DEVX_SET(rtr2rts_qp_in, r2s_in, qpn, nic_qpns[pe]);

void *r2s_qpc = DEVX_ADDR_OF(rtr2rts_qp_in, r2s_in, qpc);

// Transmit parameters
DEVX_SET(qpc, r2s_qpc, next_send_psn, 0);
DEVX_SET(qpc, r2s_qpc, retry_count, 7);       // 7 retries
DEVX_SET(qpc, r2s_qpc, rnr_retry, 7);         // 7 RNR retries
DEVX_SET(qpc, r2s_qpc, log_ack_req_freq, 0);  // request ACK for every WQE
DEVX_SET(qpc, r2s_qpc, primary_address_path.ack_timeout, 14);  // ~2 seconds

mlx5dv_devx_obj_modify(nic_devx_qps[pe], r2s_in, ..., r2s_out, ...);
```

**IBVerbs path**:

```cpp
ibv_qp_attr rts_attr = {
    .qp_state = IBV_QPS_RTS,
    .timeout = 14,
    .retry_cnt = 7,
    .rnr_retry = 7,
    .sq_psn = 0,
    .max_rd_atomic = 1
};
ibv_modify_qp(qp, &rts_attr,
              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_RD_ATOMIC);
```

**QP state diagram**:

```
RESET ──[RST2INIT]──➜ INIT ──[INIT2RTR]──➜ RTR ──[RTR2RTS]──➜ RTS
  ↑                                                              ↓
  └──────────────────────── [ERROR] ◄──────────────────────────┘
```

---

## Data Transfer Flow

### WQE Transmission

#### Flow Overview

```
┌─────────────────────────────────────────┐
│ OpenSHMEM Application (GPU kernel)     │
│  ishmem_int_put(dst_pe, src_addr,      │
│                 dst_addr, count);      │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│ IBGDA Runtime Library                   │
│  ├─ Build WQE (Work Queue Entry)       │
│  │  ├─ Opcode: RDMA_WRITE              │
│  │  ├─ Local address: src_addr         │
│  │  ├─ Remote address: dst_addr        │
│  │  ├─ Length: count                   │
│  │  └─ Remote rkey: dst_pe.rkey        │
│  │                                      │
│  ├─ Write to SQ (Send Queue) buffer     │
│  │  ├─ GPU/CPU virtual address access   │
│  │  └─ Ring-buffer index = (SQ_idx++)   │
│  │                                      │
│  └─ Send DBR (Doorbell Ring)            │
│     └─ Write SQ index to DBR register   │
└─────────────────┬───────────────────────┘
                  │
                  ▼ (via DMA-buf P2P or Host DRAM)
┌─────────────────────────────────────────────────┐
│ Mellanox MLX5 NIC (Hardware)                    │
│  ├─ Poll SQ (DMA-read WQE)                      │
│  ├─ Parse opcode (RDMA_WRITE)                   │
│  ├─ Build RoCE packet headers                   │
│  │   (including remote addr + rkey)             │
│  └─ Transmit Ethernet frames onto the network   │
└──────────────────┬──────────────────────────────┘
                   │ (RoCEv2 over Ethernet)
                   ▼
        ┌──────────────────────┐
        │ Ethernet network     │
        └───────────┬──────────┘
                    │
                    ▼
        ┌──────────────────────┐
        │ Remote PE's NIC      │
        │  ├─ Receive packet   │
        │  └─ Execute RDMA WRITE │
        │     → Write into Heap │
        └──────────────────────┘
```

#### WQE Format

A Mellanox MLX5 WQE is organized as 64B building blocks (all big-endian):

```
┌─────────────────────────────────────────────────────┐
│ WQE (64B) — RDMA WRITE/READ (RC)                    │
├─────────────────┬───────────────────────────────────┤
│ Ctrl Seg (16B)  │ wqe[0]: (wqe_ctr<<8)|opcode (BE) │
│                 │ wqe[1]: (qpn<<8)|ds=3 (BE)       │
│                 │ wqe[2]: fm_ce_se=0x08            │
│                 │         (CQE on completion)      │
│                 │ wqe[3]: 0 (padding)              │
├─────────────────┼───────────────────────────────────┤
│ RDMA Seg (16B)  │ wqe[4-5]: remote_addr (BE, 64-bit) │
│                 │ wqe[6]: rkey_be (pre-swapped)    │
│                 │ wqe[7]: 0 (padding)              │
├─────────────────┼───────────────────────────────────┤
│ Data Seg (16B)  │ wqe[8]: byte_count (BE)          │
│                 │ wqe[9]: lkey_be (pre-swapped)    │
│                 │ wqe[10-11]: local_addr (BE, 64-bit) │
├─────────────────┼───────────────────────────────────┤
│ Pad (16B)       │ wqe[12-15]: 0 (zero fill)        │
└─────────────────┴───────────────────────────────────┘

Key points:
  ├─ opcode: RDMA_WRITE=0x08, RDMA_READ=0x10
  ├─ ds=3: WQE occupies 3 active 16B segments
  │       (Ctrl+RDMA+Data)
  ├─ All multibyte fields are big-endian
  │   (GPU writes must use htobe32/htobe64 conversion)
  ├─ rkey_be / lkey_be are pre-converted during provision
  │   to avoid byte swapping on the hot path
  └─ wqe_ctr is truncated to 16 bits to prevent overflow
     in long-running kernels
```

### Large-Message PUT and Chunking Policy

A 64B mlx5 WQE is a descriptor, not a 64B payload limit. Its data segment
contains the local address, remote address, keys, and `byte_count` for the
whole registered transfer. The NIC fragments the RDMA WRITE into MTU-sized
network packets after it has consumed the WQE.

#### NBI PUT: one WQE for one message

The normal direct-doorbell NBI PUT path is:

```text
ishmemx_putmem_nbi(_qp)
  -> ishmemi_ibgda_device_post_put_nbi(_qp)
  -> ishmemi_ibgda_device_emit_direct_rdma_wqe()
```

For this path, `nbytes` is encoded in one WQE, regardless of whether the
message is 512B, 4MiB, or larger. NBI completion is deferred to `quiet()`;
the producer only constructs and publishes the WQE. The NIC then performs
packetization and DMA pipelining in hardware.

`ISHMEMI_IBGDA_NBI_PUT_CHUNK_SIZE` is therefore **not** the chunk size of the
normal NBI PUT API. Splitting one large PUT into additional WQEs would add
SQ-slot allocation, WQE construction, commit/fence, doorbell, and CQ pressure
without adding packet-level parallelism that the NIC already provides.

#### 64KiB subgroup cooperative PUT

The 64KiB constant is used by the explicit
`ishmemx_putmem_nbi_subgroup()` path. All active sub-group lanes participate:

```text
leader: atomic fetch_add(number_of_chunks)
all lanes: construct assigned WQE bodies
group barrier
leader: ordered commit and optional doorbell
group barrier
```

This path is intended for cooperative WQE construction or workloads with
multiple lane-level transfers. It is not an automatic large-message policy
for `ishmemx_putmem_nbi_qp()` or `ishmemx_putmem_nbi_work_group_qp()`.
The latter currently uses a leader-only WQE for each API call, which avoids
barrier and ordered-commit overhead for a single message.

#### Blocking PUT and GET use different chunking policies

Blocking operations must wait for completion, and large READs need enough
outstanding WQEs to fill the mlx5 read window. The direct path therefore uses
operation-specific thresholds:

| Operation | Threshold | Chunk size | Purpose |
|---|---:|---:|---|
| NBI PUT | none | one WQE per message | NIC handles packetization; completion is deferred |
| Blocking PUT | 64MiB | 4MiB | Round-robin chunks across available QPs and poll CQ per QP |
| Blocking GET | 64MiB | 16MiB | Keep the read pipeline populated for large blocking reads |
| NBI GET | 128KiB | 512KiB | Provide multiple outstanding READ WQEs without excessive WQE overhead |

The PUT and GET policies must not be conflated: a chunk size that is useful
for a READ pipeline is not automatically useful for a WRITE.

#### How large NBI PUT reaches line rate

For a single large NBI PUT, link utilization comes from the NIC's packet and
DMA pipeline, not from the number of GPU-generated WQEs. If one QP does not
provide enough outstanding work for a particular topology, increase
`ISHMEM_IBGDA_QPS_PER_PE` or use multiple work-groups so that independent
messages can be issued concurrently. This is different from splitting one
message solely because it is large.

The following direct-doorbell result demonstrates the expected behavior on
the b70-hq-2 test system (GPU0/GPU2, `mlx5_0`/`mlx5_2`, traffic class 96,
one QP per PE, no doorbell batching):

| Message size | Direct NBI PUT bandwidth |
|---:|---:|
| 1MiB | 45.33GB/s |
| 16MiB | 47.75GB/s |
| 32MiB | 47.87GB/s |

An experimental work-group chunking implementation was slower than the
leader-only path because it created 4 WQEs for 256KiB and 64 WQEs for 4MiB,
then paid group-barrier and ordered-commit costs. At 4MiB, reverting to one
WQE reduced the WG-QP/device-QP ratio from 1.18x to about 1.00x for blocking
PUT and from 1.18x to about 1.04x for NBI PUT plus `quiet()`.

### Doorbell Mechanism (mlx5 Direct Path)

**Purpose**:
Notify NIC firmware that a new WQE is ready to send

**mlx5 doorbell three-step sequence** (executed by the GPU kernel under `__SYCL_DEVICE_ONLY__`):

```
Step 1: Write SND_DBR (GPU VRAM)
  The GPU kernel writes the new producer index to the SND_DBR buffer (dbr_buf[1])
  → snd_dbr[1] = htobe32(new_prod & 0xFFFF)
  → The NIC reads this VRAM address via PCIe P2P DMA and sees the updated index

Step 2: Release fence (intended; not on every ring path, see below)
  sycl::atomic_fence(release, system)
  → Order the SND_DBR write before the UAR MMIO write
  → It does NOT make other work-items' WQEs visible: each poster flushes its own
    WQE before publishing it (see Direct-Doorbell Posting Protocol below)

Step 3: Write UAR MMIO (NIC BAR0 mapped into GPU VA)
  The GPU kernel writes the first 8B of the WQE header to the UAR MMIO address
  → *uar_mmio = wqe[0] | (wqe[1] << 32)
  → The PCIe MMIO write directly triggers immediate NIC processing of the new WQE
```

**Code implementation**:

```cpp
// Step 1: update SND_DBR (lives in GPU VRAM, NIC reads via P2P DMA)
volatile uint32_t *snd_dbr = reinterpret_cast<volatile uint32_t *>(
    peer_ctx->nic_db_record_addr);  // GPU VA → VRAM
snd_dbr[1] = ishmemi_ibgda_htobe32(new_prod & 0xFFFFu);

// Step 2: Release fence
sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);

// Step 3: write UAR MMIO (NIC BAR0 mapped into GPU VA, triggers NIC immediately)
volatile uint64_t *uar_mmio = reinterpret_cast<volatile uint64_t *>(
    peer_ctx->nic_uar_addr);  // GPU VA → NIC BAR0 MMIO
uint64_t db_val = static_cast<uint64_t>(wqe[0]) |
                  (static_cast<uint64_t>(wqe[1]) << 32u);
*uar_mmio = db_val;  // BlueFlame doorbell
```

**Not every ring fences between SND_DBR and the UAR write.** The backpressure ring, `fence_ready_wqes`, `fence`,
`quiet_pe`, `quiet_qp` and `ring_doorbell_val` do. The two `ishmemi_ibgda_device_ring_doorbell` helpers
(used by the blocking posts, the AMOs, `pcie_flush`, the inline `p` and `signal_set` posts, both put-with-signal
posts and `put_nbi_batch`) do not (in the `peer_ctx` one the fence is commented out),
and the batch-boundary NBI ring and the chunked NBI GET ring fence before the SND_DBR store, not after it. This
is open invariant I9 below.

**Doorbell batching optimization**:

`ISHMEM_IBGDA_DB_BATCH_SIZE` (default 1) batches the doorbells of a work-item's NBI posts: a single-WQE NBI put
or get, and an NBI put-with-signal (`post_put_signal_nbi_qp`, two WQEs, tested on the signal WQE's slot). With
N > 0, such a post rings (SND_DBR and UAR) only when its slot is the last of a group of N
(`(idx & (N-1)) == N-1`); the other posts only publish their WQE (`ready`) and do not touch SND_DBR. With 0,
they never ring; a quiet, a fence or a waiting post rings them. A chunked NBI GET is batched the same way; at
batch 0 it rings the written prefix after its chunks. Batching saves doorbells, not flushes: every PUT WQE is
still flushed before it is published.

A work-group or sub-group NBI put (`put_nbi_batch`) rings the WQEs it has published once no earlier WQE on the
QP is still being written, at the end of its range, at a batch boundary, or with `force_db`; it also rings a
range that `ready` already covers. Blocking posts ring as described below.

**Key properties**:
- ✅ SND_DBR resides in GPU VRAM, and the GPU kernel writes it at local bandwidth
- ✅ UAR MMIO is mapped into GPU VA (through `nic_bar_bridge` or `intel_gpu_uar_bridge`)
- ✅ The NIC uses dual-channel notification: polling SND_DBR plus MMIO-triggered processing
- ✅ No CPU involvement; pure GPU→NIC direct path

---

### Direct-Doorbell Posting Protocol (mlx5)

Many work-items post to the same QP at the same time, without a lock. The SQ is a ring of `nic_wq_slots` WQE slots
(currently 16384, `NUM_WQEBB` in `src/ibgda.cpp`; WQE number `idx` lives in slot `idx & (nic_wq_slots - 1)`), and
four per-QP counters in VRAM coordinate the posters:

| Counter | Meaning | Updated by |
|---|---|---|
| `claimed` | slots handed out | every post (`fetch_add`) |
| `ready` | slots `0..ready-1` are written | the poster after writing its WQE (a CAS from its slot); `put_nbi_batch` for its scanned range; the SQ scanners `fence_ready_wqes`, `fence`, `quiet`, `quiet_pe`, `quiet_qp` and `pcie_flush` for verified slots they ring past |
| `commit` | the doorbell has been rung at least up to here | every ring, with a wrap-safe CAS-max (`seq_lt`; `ishmemi_ibgda_device_raise_counter`, `ishmemi_ibgda_device_counter_raise`); also `refresh_done`, to the completed count, every half SQ. It can lag the last value rung while a ring is between its UAR write and its raise |
| SND_DBR | 16-bit producer index the NIC reads | whoever rings, followed by the UAR MMIO write |

Who trusts what: the NIC executes WQEs up to SND_DBR, reading each WQE's ctrl word first. Inline doorbells ring
up to `ready`. The SQ scanners (`fence_ready_wqes`, `fence`, `quiet`, `quiet_pe`, `quiet_qp`, `put_nbi_batch`)
do not trust `ready` alone: a slot is written when its ctrl word (stored last) carries the slot's 16-bit counter
and is nonzero (every opcode is nonzero, so a zero word is an unwritten slot). Blocking posts trust `commit`.

**NBI post**: claim a slot; if the slot is being reused, wait for the NIC to complete its previous WQE
(backpressure; the wait is guarded by `ctx->vram_cq && nic_cq_buf != 0`, which holds for every QP the mlx5
direct path posts to: its setup creates the GPU-polled CQ of every QP or fails as a whole); write the WQE, ctrl word
last; for a PUT, flush (`atomic_fence(release, system)`); raise `ready`; ring if the slot is a batch boundary.

**Blocking post** (QP-pinned and work-group puts, blocking AMOs, `ishmem_p`, inline `signal_set`,
put-with-signal): claim; backpressure wait (always); write the WQE (for a PUT, flush the source first); raise
`ready`; wait until `commit` reaches the slot (the doorbell is rung in order); ring if `commit == idx`; wait for its own
completion. Blocking posts run one sub-group lane at a time (`post_by_lane`): lanes of a sub-group run in
lockstep, so a lane waiting for an earlier lane's WQE could otherwise never let it proceed.

**Waiting posts ring.** An NBI WQE can be left unrung (batch 0 or > 1, or behind a stalled `ready` at batch 1).
Both waits above (`ishmemi_ibgda_device_wait_commit`, `ishmemi_ibgda_device_wait_sq_slot`) therefore ring the
QP's written prefix themselves (`fence_ready_wqes`) after `ISHMEMI_IBGDA_WAIT_RING_SPINS` (256) reloads without
progress, so nobody waits forever for a WQE nobody else will ring.

**Invariants** the protocol maintains, and where they are enforced:

| | Invariant | Enforced by |
|---|---|---|
| I1 | a WQE, and the source data it reads, is visible to the NIC before anyone can ring past it | partly: flush before `ready` for NBI PUT; flush before a blocking PUT WQE. Open: the scanners trust a slot's ctrl word, not `ready`, and an NBI PUT stores its ctrl word (cached) before its flush, so a scanner on another Xe-core can ring past the slot before the source is flushed; making every ring stop at `ready` closes it |
| I2 | `ready` does not stall below written WQEs | open: single-shot CAS |
| I3 | `commit` never moves backwards | wrap-aware CAS-max on every raise |
| I4 | SND_DBR never moves backwards | open |
| I5 | nobody waits for a WQE that nobody will ring | `>=` commit wait for put-with-signal; waiting posts ring |
| I6 | 32-bit counters are wrap-safe | `seq_lt`/`seq_gt` comparisons and a 64-bit `claimed` |
| I7 | nobody rings or publishes past an unwritten slot | `quiet_qp` publishes only what it rang and saw complete; `pcie_flush` rings only the written prefix; scanners require a nonzero ctrl word; the NBI backpressure ring rings only the published prefix |
| I8 | a quiet waits for the caller's own WQEs | open: for `ishmemx_quiet_work_group` this is a documented usage restriction (programming guide); not yet for `ishmem_quiet` |
| I9 | SND_DBR is visible to the NIC before the UAR write | open: not every ring fences between the two (see Doorbell Mechanism above); also unconfirmed that the fence orders an uncached VRAM store before a UAR MMIO write on CRI |

**The flush on CRI and its cost.** `sycl::atomic_fence(release, system)` and the device-scope fence compile to
`fence.ugm.evict.gpu` plus a wait: the caller's earlier stores become visible GPU-wide, then dirty lines are
written back and clean lines invalidated in the cache it applies to (the Xe-core's L1, as far as we know), for
every work-item using that cache. L3 is not flushed; the design assumes NIC reads of VRAM are coherent with L3. Because the CAS
on `ready` must wait for the flush, a single work-item posting NBI puts back to back is about 5% slower at batch
1 and about 27% at batch 16 than without the flush (main fenced once per doorbell, which was too late);
multi-work-group, multi-QP and GET throughput are unchanged. Neither the fence scope nor a release CAS changes
the generated code.

**Testing these paths.** A test that can hang on unfixed code (for example a blocking post behind an unrung WQE)
must not run on an unfixed build as is: the GPU job watchdog resets the device, and the killed processes can
stay in D state (`uverbs_dmabuf_fd_destroy_uobj`) holding the NICs until reboot. Use a diagnostic build in which
every device spin loop gives up when the host sets a flag (a host watchdog thread, since CRI has no device
clock), so a hang ends the kernel instead.

### Device Context Placement

Every device operation reads the IBGDA device context (`ishmemi_ibgda_device_context_t`: QP counts, heap base, flags, the addresses of the QP control block and descriptors). The host builds it in host USM, where the proxy thread also reads it on every poll. Device code reads a VRAM copy instead, which `ishmemi_ibgda_publish_device_context()` makes once QP provisioning has written the context for the last time; `gpu_info->ibgda_device_ctx` points to that copy. From the GPU, a host USM read after a fence is a PCIe round trip (about 1.35 µs on CRI), and work-groups reading the same line serialize on it, so with the context in host USM a QP-pinned NBI put cost about 3.9 µs and small-message bandwidth stopped scaling between 4 and 32 QPs.

Each side therefore has its own copy, and the context is write-once. Run-time state lives in the VRAM QP control block instead: the flag that GETs were posted since the last PCIe flush is its last word, set by GET posts and cleared by the device quiet. The peer contexts (`peers[]`) are still host USM.

---

### Receive and Completion

#### Completion Queue (CQ)

The NIC generates a CQ entry (CQE) for each completed WQE. IBGDA uses a DEVX CQ rather than a standard ibverbs CQ:

**DEVX CQ properties**:
- Each QP has its own DEVX CQ (`nic_cqns[slot]`) rather than sharing an ibverbs CQ
- The CQ buffer can reside in GPU VRAM (registered with the NIC through DMA-BUF UMEM)
- The NIC writes CQEs directly into GPU VRAM using PCIe P2P DMA
- The GPU kernel reads the `wqe_counter` in the CQE using uncached loads (offset `0x3C`, big-endian)

**GPU-side CQ polling** (for backpressure):

```cpp
// CQE wqe_counter is at CQE offset 0x3C (big-endian 16-bit)
const volatile void *wc_ptr = reinterpret_cast<const volatile void *>(
    peer_ctx->nic_cq_buf + 0x3Cu);
uint16_t target = static_cast<uint16_t>((wqe_idx - num_wqebb) & 0xFFFFu);
while (true) {
    uint16_t completed = ishmemi_ibgda_bswap16(ishmemi_ibgda_uc_load16(wc_ptr));
    int16_t diff = static_cast<int16_t>(completed - target);
    if (diff >= 0) break;  // earlier WQE completed, slot can be reused
}
```

#### Symmetric Heap Update

The remote PE updates the local heap through RDMA WRITE:

```
PE-0 executes ishmem_int_put(pe=1, ...)
  ├─ Build RDMA WRITE WQE
  ├─ Target PE-1 heap address + rkey
  └─ Send through NIC

PE-1's NIC receives the packet
  ├─ Hardware DMA-writes into the local heap
  ├─ Generates a CQ completion entry
  └─ (Optional) raises an interrupt or armed event
```

---

## Broadcom Thor2 (bnxt_re) IBGDA Support

### Overview

In addition to Mellanox mlx5, IBGDA also supports Broadcom Thor2 (BCM57xxx) RDMA NICs
through the `bnxt_re` Direct Verb (DV) API for GPU-direct communication. The main differences
are the doorbell mechanism and WQE byte order.

### mlx5 vs bnxt_re Architectural Comparison

| Feature | mlx5 (ConnectX) | bnxt_re (Thor2) |
|------|----------------|-----------------|
| **SQ/DBR location** | GPU VRAM (`device_dmabuf`) | Host memory (`zeMemAllocHost`) |
| **Doorbell mechanism** | SND_DBR (VRAM) + UAR MMIO (BAR0) | Host-registered DBR page, 64-bit atomic write |
| **Byte order** | Big-endian WQE | **Little-endian** WQE (native for the GPU) |
| **PSN tracking** | Embedded in WQE control segment | MSN (Message Sequence Number) table appended to the end of the SQ |
| **CQ format** | `wqe_counter @ CQE+0x3C` (BE) | `con_indx @ CQE+0x08` (LE), `ncqe=1` |
| **NIC WQE read** | PCIe P2P DMA from VRAM | DMA from host memory |
| **MMIO mapping requirement** | Requires UAR BAR0 → GPU VA | **Not required** (doorbell is a host-memory write) |

### bnxt_re Doorbell Flow

The bnxt_re doorbell is fundamentally different from mlx5: it does not require an MMIO write. Instead,
it performs a 64-bit atomic store to a host-registered doorbell page, which the NIC reads via DMA polling.

```
GPU kernel:
  1. Write WQE (host memory, little-endian, no byte swapping required)
  2. Update MSN table (host memory, for PSN tracking)
  3. 64-bit atomic store to DBR page (host memory)
     → The NIC sees the doorbell value via DMA polling
```

**Doorbell 64-bit format** (little-endian):

```
bits[23:0]  = SQ tail index
bits[25:24] = epoch (toggles each time the SQ wraps)
bits[44:25] = QPN (QP number)
bits[61:60] = type (0=SQ, 1=RQ, 2=SRQ, 3=CQ)
bit[62]     = valid (must be 1)
bit[63]     = reserved
```

**GPU-side ring doorbell implementation**:

```cpp
// ishmemi_ibgda_bnxt_ring_doorbell()
uint64_t db = index | (epoch << 24) | (qpid << 25)
            | (SQ_TYPE << 60) | (1ULL << 62);

sycl::atomic_fence(release, system);  // ensure WQE is visible to the NIC

// 64-bit atomic store into host DBR page (not MMIO)
sycl::atomic_ref<uint64_t, relaxed, system> atomic_dbr(*dbr);
atomic_dbr.store(db);
```

### bnxt_re Initialization Flow

```
1. dlopen("libbnxt_re.so")          → load bnxt DV function pointers
2. dv.cq_mem_alloc() + create_cq()  → create Send/Recv CQs (host memory)
3. dv.qp_mem_alloc()                → compute SQ/RQ/MSN layout
4. zeMemAllocHost() for SQ buffer   → host memory (shared by GPU+NIC)
5. dv.umem_reg() for SQ/CQ          → register UMEM
6. dv.alloc_db_region()             → allocate host doorbell page
7. dv.create_qp()                   → create QP (bind dbr_handle)
8. peer.bnxt_dbr_addr = db_region->dbr → pass to GPU device context
```

### bnxt_re WQE Format (64B, all little-endian)

```
Slot 0 (16B): bsqe header
  wqe[0] = opcode | (flags << 8) | (wqe_size << 16)
  wqe[1-3] = reserved

Slot 1 (16B): rdma segment
  wqe[4] = length (LE)
  wqe[5] = rkey (LE, no swap required)
  wqe[6-7] = remote_va (LE, 64-bit)

Slot 2 (16B): sge segment
  wqe[8-9] = local_va (LE, 64-bit)
  wqe[10] = lkey (LE)
  wqe[11] = length (LE)

Slot 3 (16B): padding
  wqe[12-15] = 0
```

**Advantage**: Intel® GPUs are natively little-endian, so bnxt WQEs require no byte-order conversion.

### Advantages and Disadvantages of bnxt_re

**Advantages**:
- ✅ No need to map NIC BAR MMIO into GPU VA (avoids `nic_bar_bridge` / `intel_gpu_uar_bridge`)
- ✅ Little-endian WQEs, so the GPU does not need byte-swapping instructions
- ✅ Doorbell is a host-memory write, simplifying system requirements

**Disadvantages**:
- ❌ SQ lives in host memory, so GPU WQE writes cross PCIe (~40 GB/s vs. ~300 GB/s in VRAM)
- ❌ Doorbell latency may be slightly higher (NIC DMA polling vs. immediate MMIO trigger)
- ❌ Requires runtime `dlopen` of `libbnxt_re.so`

---

## Key Technical Decisions

### 1. GPU Device Memory vs. Host Memory

| Feature | GPU Device (Preferred) | Host Memory (Fallback) |
|------|-------------------|------------------|
| **GPU WQE write bandwidth** | GPU-local (~300 GB/s PVC) | Across PCIe (~40 GB/s) |
| **NIC WQE read** | PCIe P2P DMA from VRAM | DMA from host DRAM |
| **Registration mechanism** | DMA-buf → `umem_reg_ex` | `get_user_pages` → `umem_reg` |
| **Availability** | Requires Level Zero + DMA-buf + `rdma-core ≥ 35` | ✅ Highly compatible |
| **Use case** | Modern Intel® Arc/PVC GPUs + mlx5 | Older hardware or compatibility-first setups |

**Decision**:
- ✅ **Best-effort on the GPU device memory path**
- ✅ **Automatic fallback to host memory on failure** (transparent to the user)

### 2. DEVX vs. IBVerbs

| Feature | DEVX | IBVerbs |
|------|------|---------|
| **Control granularity** | Firmware-level, fully customizable | High-level library, black box |
| **GPU Memory** | Direct UMEM DMABUF support ✅ | Higher-level MLX5DV wrapper ⚠️ |
| **Debugging difficulty** | Hard (binary blobs) | Easier (clear API surface) |
| **Performance** | ~1-2% advantage (bypasses library overhead) | ✅ Mature and well optimized |

**Decision**:
- ✅ **DEVX is preferred** (supports GPU device memory)
- ✅ **IBVerbs serves as the reliable fallback**

### 3. SQ Size and WQE Budget

```
SQ Size = 16384 WQEs × 64B = 1 MiB
→ large per-PE SQ: supports highly concurrent WQE submission
  by many GPU threads

CQ Size = 256 CQEs × 64B = 16 KiB
→ collapsed CQ mode, NIC overwrites wqe_counter

If the application needs to change SQ depth:
  ├─ adjust ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE in configuration
  ├─ update LOG_SQ_SIZE accordingly
  ├─ keep it a power of two
  └─ recompile libishmem
```

### 4. IOMMU Affinity

When `IOMMU=OFF` or the GPU/NIC are in different IOMMU groups:
- ❌ **This is not a hard P2P blocker**
- ✅ **P2P is still attempted, relying on hardware routing and ACS policy**
- ✅ **A `same_root_port` fallback check can still use PCIe topology**

### 5. RoCEv2 and GID Selection

```
GID Index: dynamically select the best RoCEv2 GID
  ├─ Prefer a RoCEv2 GID with a routable IPv4/IPv6 address
  ├─ Otherwise select a link-local RoCEv2 GID
  ├─ Final fallback is GID index 1
  └─ The GID configuration must be consistent across all NICs
```

### 6. Memory Placement of the WQE Counter (`nic_wq_counters`)

#### Problem Background

In the IBGDA Phase 2 direct path, every WQE issued by the GPU kernel requires an `atomic_fetch_add`
on `nic_wq_counters` to obtain an SQ slot index. This counter is a **GPU-only resource** accessed
exclusively by GPU threads; neither the NIC nor the CPU reads or writes it.

#### Performance Bottleneck Analysis

**Observed issue**: the `get_nbi_bw` test reaches only about 20 GB/s, while `ib_read_bw` can exceed 40 GB/s.

**Root cause**: `nic_wq_counters` was allocated in host USM memory. A GPU `atomic_fetch_add` on host memory
must cross PCIe to complete the atomic operation:

```
GPU atomic_fetch_add on host memory:
  GPU → PCIe bus → CPU memory controller → atomic op → PCIe bus → GPU
  Latency: ~1-3 μs (PCIe round-trip atomic)

GPU atomic_fetch_add on VRAM (device memory):
  GPU → L2 cache / HBM controller → atomic op → GPU
  Latency: ~20 ns (GPU-local atomic)
```

**Performance gap**: PCIe atomic operations are about **50-150x** slower than local VRAM atomics.

Because each RDMA READ WQE submission depends on `atomic_fetch_add` to obtain a slot, the PCIe atomic becomes
the pipeline bottleneck. If WQE injection is limited to roughly ~1M ops/s (`1 μs/op`), and the NIC needs enough
**outstanding RDMA READs** to fill link bandwidth (BDP = bandwidth × latency), the insufficient injection rate
reduces NIC link utilization.

```
Bandwidth bottleneck illustration:

  ib_read_bw (user-space ibverbs, CPU-issued):
    ├─ CPU atomic: ~10 ns (L1/L2 cache)
    ├─ WQE injection rate: not limited
    ├─ Outstanding RDMA READs: sufficient
    └─ Measured bandwidth: ~40+ GB/s ✅

  get_nbi_bw (IBGDA, GPU-issued, host-memory counter):
    ├─ GPU→host atomic: ~1-3 μs (PCIe round-trip)
    ├─ WQE injection rate: limited by PCIe atomic
    ├─ Outstanding RDMA READs: insufficient to saturate the link
    └─ Measured bandwidth: ~20 GB/s ❌

  get_nbi_bw (IBGDA, GPU-issued, VRAM counter):
    ├─ GPU→VRAM atomic: ~20 ns (GPU-local)
    ├─ WQE injection rate: not limited
    ├─ Outstanding RDMA READs: sufficient
    └─ Expected bandwidth: ~40+ GB/s ✅
```

#### Solution

Move `nic_wq_counters` from host memory to GPU VRAM (device memory), and optimize the atomic parameters:

| Change | Before | After |
|--------|--------|--------|
| **Allocation method** | `ishmemi_usm_alloc_host` | `ishmemi_usm_alloc_device` (fallback to host on failure) |
| **Zero initialization** | `::memset` | `ibgda_gpu_memfill` (VRAM) / `::memset` (host fallback) |
| **atomic scope** | `memory_scope::system` | `memory_scope::device` |
| **atomic order** | `memory_order::acq_rel` | `memory_order::relaxed` |

**Why downgrade the scope**: `nic_wq_counters` is only accessed by GPU threads, so system-scope coherence
across PCIe is unnecessary. `device` scope is sufficient as long as it is visible across GPU sub-slices.

**Why downgrade the order**: `fetch_add` is used only to obtain a unique slot index and does not need
acquire-release ordering relative to other memory operations. Visibility of the WQE is guaranteed separately:
the poster flushes its PUT WQE (and the source data) with `atomic_fence(release, system)` before publishing it
through `ready`. A fence on the doorbell path would be too late, because any work-item may ring up to `ready`
(see Direct-Doorbell Posting Protocol).

#### Comparison of Affected Resources

| Resource | Accessed by | Current location | Move to VRAM? | Reason |
|------|--------|----------|--------------|------|
| `nic_wq_counters` | GPU only | ~~Host~~ → **VRAM** | ✅ migrated | GPU-only; PCIe atomics were the bottleneck |
| `doorbell_records` | GPU + CPU proxy | Host | ❌ no | CPU proxy reads via `__atomic_load_n` |
| `tx_wq_heads` | GPU + CPU proxy | Host | ❌ no | CPU proxy reads via `__atomic_load_n` |
| `tx_wq_tails` | GPU + CPU proxy | Host | ❌ no | CPU proxy writes via `__atomic_store_n` |
| `tx_wq_storage` | GPU + CPU proxy | Host | ❌ no | CPU builds staging WQEs |
| `peer_ctx` | GPU + CPU | Host | ❌ no | CPU initializes, GPU reads |

`doorbell_records`, `tx_wq_heads`, and `tx_wq_tails` are GPU↔CPU shared resources used in the Phase 1
staging/proxy path, where the CPU proxy thread must read and write these buffers. Moving them into VRAM would
make them inaccessible to the CPU (device memory is not mapped into CPU VA) and would break proxy functionality.

---

## Troubleshooting and Debugging

### Common Errors and Mitigations

| Error | Cause | Solution |
|------|------|--------|
| `mlx5dv_devx_umem_reg_ex failed` | DMA-buf export failed | ✅ Fallback to host memory |
| `mlx5dv_devx_obj_create failed (EREMOTEIO)` | DEVX unavailable | ✅ Use IBVerbs and ensure `rdma-core ≥ 35` |
| `INIT2RTR failed` | RoCE: invalid remote GID. InfiniBand: an address path with GRH fields but no GRH | RoCE: verify all PEs have consistent GIDs; check network configuration. For any DEVX command, the firmware status and syndrome of its last failure are in `/sys/kernel/debug/mlx5/<pci-bdf>/commands/<command>/last_failed_*` (e.g. `INIT2RTR_QP`; status 3 is BAD_PARAM) |
| `CQ overflow` | Completion events piled up | Increase CQ depth or poll more aggressively |
| `BAR backend unavailable (IBGDA_BAR_BACKEND=nic_bar_bridge), falling back to CPU-assisted IBGDA` | `nic_bar_bridge` module not loaded (it is not reloaded after a reboot) | Load the module; until then `ISHMEM_IBGDA_DIRECT_DOORBELL=1` silently runs CPU-assisted |
| MPI collective fails with `failed to mmap handle <fd>` | A Level Zero-owned dma-buf fd was closed | Do not close fds from `ishmemi_usm_get_dmabuf_fd` (Hot Issue #8) |
| Device `*-device-2` wait tests time out only after a rebuild | Cold JIT compile: the IBGDA device code makes these many-kernel tests take ~136 s | Build with `-DENABLE_AOT_COMPILATION=ON` (CI default), or allow a longer timeout |

### Environment Variables and Debug Flags

```bash
# Enable verbose logging
export ISHMEM_DEBUG=1

# Inspect IOMMU groups (IGUB)
export IGUB_DEBUG=1
export IGUB_P2P_REQUIRE_SAME_IOMMU=1  # strict mode

# Disable GPU device memory (force host path)
export ISHMEM_IBGDA_FORCE_HOST_MEMORY=1

# Check RoCE configuration
ip route show
ip link show
rdma link show
```

---

## Performance Characteristics

### Theoretical Peak

```
Send latency:
  ├─ WQE construction: ~10-50 ns (GPU kernel, local VRAM write)
  ├─ SND_DBR update: ~10 ns (local GPU VRAM write)
  ├─ UAR MMIO write: ~100-300 ns (PCIe P2P to NIC BAR0)
  ├─ NIC processing + DMA WQE read: ~200-500 ns (PCIe P2P from VRAM)
  ├─ Network round trip: ~1-5 µs (intra-node RoCEv2)
  └─ Total: ≈ 1-10 µs (intra-fabric, best case)

Throughput:
  ├─ GPU→NIC (device memory): GPU-local BW (~300 GB/s PVC)
  ├─ DBR→NIC: MMIO BW (~50-100 GB/s)
  ├─ NIC→Network: high-speed Ethernet (200-800 Gbps)
  └─ Network→Remote: limited by port bandwidth
```

### Optimization Recommendations

1. **Batch WQEs**: build multiple WQEs at once to reduce DBR notifications
2. **Polling vs. interrupts**: CQ polling is better for low-latency workloads
3. **Memory alignment**: align SQ/DBR buffers to cache lines (64B)
4. **Message size**: choose sizes aligned with the MTU to avoid fragmentation
5. **Memory placement for GPU atomics**: targets of high-frequency GPU atomic operations must reside in VRAM to avoid PCIe atomic bottlenecks (see "Key Technical Decisions §6")

### Measured Case Study: Moving `nic_wq_counters` to VRAM

**Test environment**: Intel® PVC GPU + Mellanox ConnectX NIC, dual-node `get_nbi_bw` bandwidth test

| Configuration | `get_nbi_bw` peak | `ib_read_bw` peak | Link utilization |
|------|-----------------|-----------------|------------|
| `nic_wq_counters` in host memory + system scope | ~20 GB/s | ~40+ GB/s | ~50% |
| `nic_wq_counters` in VRAM + device scope | ~40+ GB/s (expected) | ~40+ GB/s | ~100% |

**Bottleneck identification method**:
1. Compare the bandwidth gap between `ib_read_bw` (CPU ibverbs) and `get_nbi_bw` (GPU IBGDA)
2. Analyze the cost of PCIe atomics in the WQE injection path
3. Confirm that `nic_wq_counters` is the only GPU-only high-frequency atomic target
4. Verify that SQ/DBR/CQ (NIC DMA access path) already live in VRAM, ruling out data-plane bottlenecks

---

## IBGDA Supported Opcodes and `ishmem` Interface Coverage

### WQE Opcode Definitions (`ibgda_types.h`)

#### Software WQE Opcodes (IBRC Staging Path)

| Constant | Value | Meaning |
|----------|-------|---------|
| `ISHMEMI_IBGDA_WQE_OP_INVALID` | 0 | Invalid / placeholder |
| `ISHMEMI_IBGDA_WQE_OP_PUT` | 1 | RDMA Write |
| `ISHMEMI_IBGDA_WQE_OP_GET` | 2 | RDMA Read |

#### mlx5 Hardware WQE Opcodes (Direct Doorbell Path)

| Constant | Value | Meaning |
|----------|-------|---------|
| `ISHMEMI_IBGDA_MLX5_OPCODE_RDMA_WRITE` | 0x08 | RDMA Write |
| `ISHMEMI_IBGDA_MLX5_OPCODE_RDMA_READ` | 0x10 | RDMA Read |
| `ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS` | 0x11 | Compare-And-Swap (64-bit) |
| `ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA` | 0x12 | Fetch-And-Add (64-bit) |

#### bnxt_re Hardware WQE Opcodes (Direct Doorbell Path)

| Constant | Value | Meaning |
|----------|-------|---------|
| `ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_WRITE` | 0x04 | RDMA Write |
| `ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_READ` | 0x06 | RDMA Read |
| `ISHMEMI_IBGDA_BNXT_OPCODE_ATOMIC_CS` | 0x08 | Compare-And-Swap |
| `ISHMEMI_IBGDA_BNXT_OPCODE_ATOMIC_FA` | 0x0B | Fetch-And-Add |

### `ishmem` Interfaces on the IBGDA Device Fast Path

#### RMA (Remote Memory Access)

| `ishmem` API | IBGDA Device Function | RDMA Operation | Mode |
|------------|----------------------|----------------|------|
| `ishmem_put` | `ishmemi_ibgda_device_post_put()` | RDMA Write (fire-and-forget) | NBI |
| `ishmem_p` | `ishmemi_ibgda_device_post_p_inline()` (8-byte values: `post_signal_set_inline()`) | Inline RDMA Write (value carried in the WQE), CQ poll; one sub-group lane at a time | Blocking |
| `ishmem_put_nbi` | `ishmemi_ibgda_device_post_put_nbi()` | RDMA Write | NBI |
| `ishmem_get` / `ishmem_g` | `ishmemi_ibgda_device_post_get()` | RDMA Read (blocking, poll CQ) | Blocking |
| `ishmem_get_nbi` | `ishmemi_ibgda_device_post_get_nbi()` | RDMA Read | NBI |

#### AMO (Atomic Memory Operations) — All Implemented via RDMA FADD/CAS

| `ishmem` API | IBGDA Supported | Implementation |
|------------|----------------|----------------|
| `ishmem_atomic_fetch` | ✅ | FADD(0) to read |
| `ishmem_atomic_set` | ✅ | 8-byte types: inline RDMA Write (`post_signal_set_inline()`), one sub-group lane at a time; smaller types: FADD(0) + CAS loop (via swap), discard result |
| `ishmem_atomic_swap` | ✅ | FADD(0) + CAS loop |
| `ishmem_atomic_compare_swap` | ✅ | Direct CAS |
| `ishmem_atomic_fetch_inc` | ✅ | FADD(1) |
| `ishmem_atomic_inc` | ✅ | FADD(1), discard result |
| `ishmem_atomic_fetch_add` | ✅ | Direct FADD |
| `ishmem_atomic_add` | ✅ | FADD, discard result |
| `ishmem_atomic_fetch_and` | ✅ | FADD(0) + CAS loop |
| `ishmem_atomic_and` | ✅ | Same as above, discard result |
| `ishmem_atomic_fetch_or` | ✅ | FADD(0) + CAS loop |
| `ishmem_atomic_or` | ✅ | Same as above, discard result |
| `ishmem_atomic_fetch_xor` | ✅ | FADD(0) + CAS loop |
| `ishmem_atomic_xor` | ✅ | Same as above, discard result |
| All `_nbi` variants | ✅ | Same as the fetch versions |

AMO supports both 64-bit and 32-bit types (32-bit values use an 8-byte aligned container + CAS loop).

#### Memory Ordering

| `ishmem` API | IBGDA Device Function | Description |
|------------|----------------------|-------------|
| `ishmem_quiet` | `ishmemi_ibgda_device_quiet()` | Poll CQ completion for all PEs |
| `ishmemx_quiet_pe(pe)` | `ishmemi_ibgda_device_quiet_pe(pe)` | Poll CQ completion for a single PE |
| `ishmemx_quiet_work_group` | Leader calls `quiet` | Cooperative global quiet |
| `ishmemx_quiet_pe_work_group` | Leader calls `quiet_pe` | Cooperative per-PE quiet |

#### QP-Pinned Puts

`ishmemx_putmem_qp`, `ishmemx_putmem_work_group_qp` and `ishmemx_putmem_signal_qp` post on the QP
selected by `qp_id` instead of the round-robin one.

- They need direct doorbell: the QP-pinned post only succeeds when the GPU rings the doorbell
  itself. Without direct doorbell, `ishmemx_putmem_qp` and `ishmemx_putmem_work_group_qp` use the
  proxy put; `ishmemx_putmem_signal_qp` already required direct doorbell.
- There is no data QP to the own PE, so a QP-pinned put to the own PE is a local copy, as the
  QP-pinned nbi put already was.
- Reached from several lanes of a sub-group, the blocking posts run one lane at a time (see the
  lane rule under "Multi-Work-Group Publication Rule" and Hot Issue #12).

#### Signaling

Device-initiated signaling (`src/signaling.cpp`) takes the first path that applies:

1. **Node-local peer with device atomics** (IPC on, `device_atomics`): GPU copy, then a GPU atomic
   on the peer's signal word, no NIC. Put-with-signal takes this path only below the RMA cutover
   (16 KB, 32 KB for the work-group variants); `ishmemx_signal_set` and `ishmemx_signal_add` only
   when all PEs are on one node (`only_intra_node`). `scripts/ishmrun` turns GPU IPC off with
   IBGDA, so with it this path is not used.
2. **Direct doorbell** (`ibgda_enabled && ibgda_direct_doorbell`): GPU-posted WQEs.
3. **CPU-assisted IBGDA** (`ibgda_enabled`): staged WQEs that the proxy executes.
4. **Otherwise**: a proxy request, handled by the IBGDA upcall or the host runtime.

| `ishmem` API | Direct doorbell | CPU-assisted |
|---|---|---|
| `ishmem_put_signal`, `ishmem_putmem_signal` (+ `_work_group`, leader posts) | Blocking `post_put`, then the signal: SET → `post_signal_set_inline` (inline RDMA Write), ADD → `amo_nonfetch<AMO_ADD>` | Staged PUT WQE, then a staged ATOMIC_SET/ATOMIC_ADD WQE (the proxy runs the data before the atomic); waits for the staged head |
| `ishmem_put_signal_nbi` (+ variants) | Same as blocking | Same staged WQEs, without the final wait |
| `ishmemx_signal_set` | `post_signal_set_inline` | Staged ATOMIC_SET, waits for the staged head |
| `ishmemx_signal_add` | `amo_nonfetch<AMO_ADD>` | Staged ATOMIC_ADD, waits for the staged head |
| `ishmem_signal_fetch` | Local load of the own PE's signal word (uncached when `use_uc_sync`) | Same |

Host-initiated put-with-signal and signal set/add go over the host channel QPs (see
"Host-Initiated Operations"): the data put completes before the signal is posted.

**Own PE**: with IBGDA the own PE has no data QP, and its signal word must be updated by the
NIC like the peers' updates (see "AMO Atomicity and the Own PE"). When
`ibgda_own_pe_amo_via_proxy` is set, every device signal entry point with `pe == my_pe` takes a
separate path:

| Own-PE device op | Path |
|---|---|
| `ishmemx_signal_set`, `ishmemx_signal_add` (+ `_nbi`) | Blocking proxy request, executed over the host loopback QP |
| `ishmem_put_signal`, `ishmem_putmem_signal` (+ `_nbi`, `_work_group`) | Local copy of the data, system release fence, then the signal as above |
| The `_qp` variants | Not QP-pinned for the own PE (no QP to pin); they take the path above |

Without the loopback (`ISHMEM_IBGDA_HOST_RMA=0`) the flag is not set and none of this applies.
Test: `signal_own_pe`.

#### Wait/Test

`wait_until`, `test` and `signal_wait_until`, with all their variants, read the own PE's memory;
there is no NIC operation. The device polls locally when `device_atomics` is set, or when IBGDA is
active with uncached sync loads (`use_uc_sync`, set whenever IBGDA is active unless
`ISHMEM_ENABLE_UC_SYNC=off`), even with `ISHMEM_ENABLE_DEVICE_ATOMICS=0` (B-Series). The polling
uses uncached loads when `use_uc_sync` is set (`ishmemi_device_polls_locally()` in
`src/synchronization.cpp`). A device wait then does not occupy the proxy thread, so the own-PE AMO
or signal that satisfies it can run. With IBGDA active, `ISHMEM_ENABLE_UC_SYNC=off` and no device
atomics (`ISHMEM_ENABLE_DEVICE_ATOMICS=0`, which `scripts/ishmrun` sets on B-Series and CRI), device
waits are proxy requests again: the proxy's wait handler spins until the condition holds, and an
own-PE AMO or signal queued behind it cannot run, so the wait can deadlock. Do not combine these
settings with IBGDA. Without IBGDA and without device atomics, the request goes to the proxy, which
polls the heap's host mapping.

### Interfaces NOT on the IBGDA Device Fast Path (Proxy/Runtime Fallback)

| Category | Interfaces |
|----------|-----------|
| **Collectives** | barrier, sync, alltoall, broadcast, collect, fcollect, reduce |
| **Strided** | iput, iget, ibput, ibget |
| **Team** | team_sync, team_my_pe, etc. |

These operations are handled through the ring buffer → proxy → MPI/OFI runtime upcall, or through the IBRC staged WQ path. With IBGDA on, the runtime upcalls for `p`/`g` and strided operations go over the host QPs instead (see [Host-Initiated Operations](#host-initiated-operations)).

**Summary**: The IBGDA device fast path covers **PUT/GET, all 14 AMO variants, put-with-signal, signal set/add and quiet/quiet_pe**: the highest-frequency point-to-point communication primitives. Collectives, strided RMA and team operations still go through the proxy path.

---

## Host-Initiated Operations

With IBGDA on, IBGDA registers the symmetric heap with the NIC, and the MPI window covers only a 1-byte placeholder, so the host runtime cannot reach the heap. Host-initiated operations, and the device operations that the proxy hands to the runtime, therefore go over a separate set of host QPs, the *host channel* (`src/ibgda_host_rma.cpp`). `ISHMEM_IBGDA_HOST_RMA=0` leaves them on the runtime instead.

### Host Channel

- One ibverbs RC QP per remote PE, plus a loopback QP to the own PE, on the IBGDA NIC, sharing one CQ, using the IBGDA heap MR. They are created and connected during IBGDA initialization.
- It is used only if every PE connects all its QPs, the loopback included. The PEs exchange their results, and unless all succeeded, every PE destroys its channel and the operations stay on the runtime.
- A lock serializes access, so host threads and the proxy thread can share it.
- `ISHMEM_IBGDA_HOST_RMA` must have the same value on every PE.

### Operations on the Host Channel

| Operation | Path |
|---|---|
| Host `put`, `get`, `p`, `g`, blocking and nbi; device `p`/`g` handed to the runtime by the proxy | RDMA write or read on the target PE's host QP. Heap buffers are used directly; other buffers (host memory, or device memory outside the heap) are staged through a 1 MiB bounce buffer, and staged transfers wait for completion. The remote buffer must be in the symmetric heap |
| Host strided (`iput`, `iget`, `ibput`, `ibget`), and the same device operations handed to the runtime | One RDMA per block, then a wait for all of them |
| Host AMOs, all operations and types the MPI runtime provides, nbi included | RDMA read, then a compare-and-swap loop on the aligned 8-byte word that holds the target, so 4-byte types and every operation need only the read and CAS verbs. Nbi fetch results are copied out when the fetch buffer is device memory |
| Host `signal_set`, `signal_add` | Host AMO path |
| Host put-with-signal, blocking and nbi | The signal is posted after the data put completes |
| Own PE | RMA is a local copy. AMOs and the signal of a put-with-signal go over the loopback QP, like the peers' (see [AMO Atomicity and the Own PE](#amo-atomicity-and-the-own-pe)) |
| Host `test`, `wait_until`, `signal_wait_until`, all variants | CPU loads on the own PE's heap through its host mapping. Index and status arrays in device memory are staged through host memory |

The proxy's own put, get and quiet entries are unchanged, and so are its AMO, signal and put-with-signal entries: device requests that reach the proxy for those keep their native path.

### AMO Atomicity and the Own PE

The NICs report `atomic_cap = ATOMIC_HCA`: their RDMA atomics are atomic with each other, but not with CPU or GPU atomics on the same word. A remote PE's AMO is executed by the target's NIC, so every AMO on a heap word, the own PE's included, must go through that NIC too, or concurrent updates can be lost.

| Initiator | Own-PE AMO path |
|---|---|
| Host | Loopback QP of the host channel |
| Proxy (device AMOs that reach the proxy) | Own-PE work requests over the loopback QP. With direct doorbell there are no native QPs, so the IBGDA AMO upcalls are registered whenever the loopback is up, and the host channel's QPs carry every PE's AMO work requests |
| Device | Sent to the proxy as a blocking request, when `ishmemi_info_t::ibgda_own_pe_amo_via_proxy` is set (at init, once the proxy's AMO upcalls are registered and the loopback is up). Non-blocking own-PE AMOs become the matching blocking fetching AMO, so they are complete on return and the device writes the result |
| Device signal set/add and put-with-signal to the own PE | The device copies the data locally, then sends the signal to the proxy as a blocking `SIGNAL_SET` or `SIGNAL_ADD`, which runs over the loopback QP |

Without the loopback, own-PE AMOs fall back to CPU atomics (host, proxy) or GPU atomics (device), which are not atomic with the peers' NIC atomics.

The proxy's RDMA AMOs:
- Fetch-add is a compare-and-swap loop, like the other operations, not an RDMA read, local add and RDMA write, which lost updates when two PEs added to the same word. `IBV_WR_ATOMIC_FETCH_AND_ADD` is not used (unreliable on GPU VRAM through ibverbs).
- The result of a non-blocking fetching AMO is written through the heap's host mapping for heap buffers, with `ishmemi_copy` for other device memory, and directly for host memory: the proxy thread cannot store to device memory.

### Completion

- Host `ishmem_quiet` and `ishmem_fence` complete the operations on the host QPs.
- Host `ishmem_barrier_all` completes them before entering the runtime's barrier.
- With direct doorbell, host quiet and barrier also run a one-thread device quiet kernel, which completes WQEs that finished kernels posted to the NIC. The barrier also drains staged WQEs, as quiet does. If the device quiet cannot run, the result is a fatal error.

### Limitations

- Own-PE device AMOs and signals are a proxy round trip instead of a local atomic.
- Without the loopback QP, own-PE AMOs use CPU or GPU atomics and can lose updates when remote PEs update the same word.
- With `ISHMEM_IBGDA_HOST_RMA=0`, or when the host channel is not up, the operations above go to the runtime, and with MPI they fail, because the MPI window does not cover the symmetric heap.
- The OpenSHMEM runtime is not validated with IBGDA.

---

## Automatic NIC/GPU Selection and Affinity

### Overview

The IBGDA subsystem must automatically choose the optimal NIC device for each PE (process),
so that it has the best PCIe-topology affinity with the current GPU. The selection flow includes
three stages: GPU BDF detection, NIC enumeration and scoring, and hwloc topology queries.

### Architectural Flow

```
┌──────────────────────────────────────────────────────────────┐
│                 NIC selection priority chain                 │
│  IB_DEV param > ISHMEM_IB_DEV env > IBGDA_NIC param         │
│  > ISHMEM_IBGDA_NIC env > automatic selection               │
│    (affinity scoring)                                       │
└──────────────────────────────────────────────────────────────┘

┌─────────────────┐     ┌─────────────────┐     ┌──────────────┐
│ detect_gpu_bdf()│────>│ score_nic()     │────>│ Select NIC   │
│  Level-Zero API │     │  NUMA + sysfs   │     │ with highest │
│  UUID fallback  │     │  + hwloc        │     │ score        │
│  env fallback   │     │                 │     │              │
└─────────────────┘     └─────────────────┘     └──────────────┘
```

### GPU BDF Detection (`ishmemi_ibgda_detect_gpu_bdf`)

Detect the PCI Bus-Device-Function address of the GPU used by the current PE. This is later used for NIC affinity scoring.

**Detection priority**:
1. **Level-Zero PCI Extension API** (`zeDevicePciGetPropertiesExt`):
   - Uses `ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES` to directly obtain domain/bus/device/function
   - Most reliable method, correctly filtered by `ZE_AFFINITY_MASK`
   - Requires PCI extension headers at build time

2. **UUID fallback** (Intel® GPU-specific):
   - Extract the BDF from the UUID returned by `zeDeviceGetProperties()`
   - UUID byte layout: `[0:1]=vendor_id, [8]=bus, [9]=dev, [10]=func`
   - Verifies `vendor_id == 0x8086` to confirm an Intel® GPU
   - Compatible with `ZE_AFFINITY_MASK` (the UUID comes from the already-filtered device handle)

3. **Environment variable fallback** (`ISHMEM_IBGDA_GPU_BDF`):
   - User manually specifies the GPU BDF string
   - Used only when all automatic detection methods fail

### NIC Scoring Algorithm (`ishmemi_ibgda_score_nic`)

Each candidate NIC is scored based on PCIe affinity to the current GPU:

| Score component | Value | Detection method | Description |
|----------|-----|---------|------|
| Base score | +1 | Device reachable | NIC exists and can be opened |
| NUMA match | +100 | sysfs `numa_node` | GPU and NIC are on the same NUMA node |
| sysfs path depth | `+(N-4)×10` | `realpath` comparison | `N` = number of common path segments in GPU/NIC sysfs paths |
| hwloc NUMANODE | +100 | hwloc API | Shares a NUMA node ancestor |
| hwloc PACKAGE | +50 | hwloc API | Shares a CPU package ancestor |
| hwloc other | +10 | hwloc API | Shares any other non-I/O ancestor |

**Final score = base score + NUMA match + sysfs depth + hwloc bonus**

### NIC Selection Functions

There are three separate NIC selection/enumeration functions in the system:

| Function | Purpose | Supported NICs |
|------|------|-----------|
| `probe_nic_generic()` | ibverbs NIC selection for CPU-assisted mode | mlx5 + bnxt_re |
| `probe_mlx5dv_uar()` | DEVX NIC selection for direct-doorbell mode | mlx5 only |
| `log_nic_list()` | NIC diagnostic logging in proxy mode | mlx5 + bnxt_re |

**Initialization call flow**:
```
ibgda_init()
 ├─ detect_gpu_bdf()
 ├─ [proxy mode]
 │    ├─ hwloc_init_topo() + log_nic_list() + hwloc_fini_topo()
 │    ├─ probe_nic_generic()                  ← primary selection
 │    └─ probe_mlx5dv_uar()                   ← fallback
 └─ [direct-doorbell mode]
      ├─ probe_mlx5dv_uar()                   ← primary selection
      └─ [on failure] probe_nic_generic()    ← fallback
```

### Known Bugs and Limitations

#### Bug 1: hwloc PCIe bridge detection is ineffective (scores too low)

**Severity**: Medium
**Status**: Open

The comment in `hwloc_nic_score()` claims "+1000: share a PCIe bridge/switch", but the implementation actually uses
`hwloc_get_non_io_ancestor_obj()` to obtain the nearest **non-I/O ancestor**. Since `HWLOC_OBJ_BRIDGE`
is an I/O object, `hwloc_get_non_io_ancestor_obj()` **skips all bridge/switch objects** and goes straight up
to the NUMANODE or PACKAGE level.

```cpp
// Actual code (ibgda.cpp ~line 3750)
hwloc_obj_t gpu_anc = hwloc_get_non_io_ancestor_obj(topo, gpu_obj);
hwloc_obj_t nic_anc = hwloc_get_non_io_ancestor_obj(topo, nic_obj);
// gpu_anc can never be HWLOC_OBJ_BRIDGE → the +1000 score is never applied

// The comment says:
//   +1000 : share a PCIe bridge/switch (HWLOC_OBJ_BRIDGE common ancestor)
// But the actual maximum returned is:
//   +100  : NUMANODE
//   +50   : PACKAGE
//   +10   : other non-I/O ancestor
```

**Impact**: On the same NUMA node, if the GPU and NIC share a PCIe switch but do not directly share a NUMA
ancestor, this critical topology signal is completely ignored. In multi-NIC same-NUMA scenarios, the code cannot
distinguish which NIC is closer in PCIe topology.

**Fix direction**: Use `hwloc_get_common_ancestor_obj()` instead of `hwloc_get_non_io_ancestor_obj()`,
or manually walk the `obj->parent` chain to find a common `HWLOC_OBJ_BRIDGE` ancestor. Be careful with null parent chains.

#### Bug 2: Triple duplication of NIC selection logic (maintenance risk)

**Severity**: Low
**Status**: Open (design defect)

`probe_nic_generic()`, `probe_mlx5dv_uar()`, and `log_nic_list()` contain almost identical NIC
enumeration/scoring loops (about 180 lines of duplicated code in total). Any change to the scoring logic or NIC
filtering rules can easily be missed in one of the other functions.

**Fix direction**: Extract a common `enumerate_and_score_nics()` helper that returns a scored candidate NIC list,
so the three functions only handle context open / UAR allocation / logging.

#### Bug 3: Unknown-vendor NICs are silently skipped

**Severity**: Medium
**Status**: Open

`probe_nic_generic()` skips a NIC if neither the device name nor the `vendor_id` is recognized (line 3937).
`log_nic_list()` also accepts only mlx5 and bnxt_re device names.

Affected NIC types:
- Intel® E810 RoCE
- Huawei HiNIC
- Other third-party RoCE adapters

If the user has one of these NICs and does not override selection with `ISHMEM_IB_DEV`, NIC selection will
**silently fail**, falling back to the runtime upcall path with no warning.

**Fix direction**: Add an `ISHMEMI_NIC_VENDOR_GENERIC` type so unknown-vendor NICs can participate in scoring
as low-priority candidates. At minimum, emit a `WARN_MSG` when skipping an unknown vendor.

#### Bug 4: GPU UUID fallback hardcodes PCI domain = `0000`

**Severity**: Low
**Status**: Open

The UUID fallback path in `detect_gpu_bdf()` hardcodes the PCI domain as `0000`:
```cpp
std::snprintf(gpu_bdf_hint, ..., "0000:%02x:%02x.%x", bus, dev, func);
```

Intel® GPU UUIDs do not encode the PCI domain. On multi-domain systems (some high-end server platforms), the
generated BDF string may not match the real sysfs BDF, causing all NIC scores to degrade to the base score.

**Current impact**: On Intel® PVC platforms, domains are all `0000`, so there is currently no practical impact.

#### Bug 5: `probe_mlx5dv_uar()` does not release the hwloc topology (resource-management inconsistency)

**Severity**: Low
**Status**: Open

`probe_mlx5dv_uar()` calls `hwloc_init_topo()` at line 4093 but does not call `hwloc_fini_topo()`
on any return path. By contrast, `probe_nic_generic()` correctly cleans up at line 3973.

Although `ibgda_fini()` eventually releases it (line 5696), this is inconsistent resource management.
If `probe_mlx5dv_uar()` fails and then `probe_nic_generic()` is called, the latter's `hwloc_init_topo()`
finds that the topology already exists and returns true (by design), and later `hwloc_fini_topo()` releases it correctly.
So this does not leak in practice, but it relies on implicit behavior.

**Fix direction**: Add `hwloc_fini_topo()` on all return paths in `probe_mlx5dv_uar()`.

#### Limitation 1: The sysfs path-depth heuristic is of limited value on PVC

Intel® PVC GPUs often have very deep PCIe topology paths (7-8 levels of switch cascading):
```
GPU:  /sys/devices/pci0000:3a/.../0000:3f:01.0/0000:40:00.0  (depth ~8)
NIC:  /sys/devices/pci0000:4b/.../0000:4d:02.0/0000:56:00.0  (depth ~6)
```

If the GPU and NIC are under different root complexes, `common_path_depth()` returns ~2
(only `/sys/devices/` is shared), so the sysfs-depth score is 0. Then only the NUMA score (+100) remains useful.

When multiple NICs sit on the same NUMA node, the code cannot further distinguish topology proximity — which is precisely
the consequence of Bug 1 (hwloc PCIe bridge detection being ineffective).

#### Limitation 2: `probe_mlx5dv_uar()` only supports mlx5

The direct-doorbell path (`probe_mlx5dv_uar`) filters with `strstr(dev_name, "mlx5")`,
so bnxt_re NICs never participate in DEVX UAR selection. This is a design choice (currently only mlx5 supports DEVX UAR),
but the user should receive a clear message if `ISHMEM_IBGDA_DIRECT_DOORBELL=1` is requested and the system has only bnxt_re NICs.

Current behavior: DEVX probe fails → fallback to CPU-assisted mode → `probe_nic_generic()` selects
bnxt_re → CPU proxy mode works, but the user may not realize that direct-doorbell mode was never enabled.

---

## Hot Issues — Performance-Critical Problems and Fix History

### Issue #1: `nic_wq_counters` PCIe Atomic Bottleneck (Fixed — v2.2)

**Symptom**: `get_nbi_bw` reached only ~20 GB/s, while the native `ib_read_bw` benchmark could exceed 40 GB/s.

**Root cause**: `nic_wq_counters` was allocated in host memory. Each GPU `atomic_fetch_add` required a PCIe round-trip
(~1-3 μs), which is 50-150x slower than a local VRAM atomic (~20 ns), preventing WQE injection from saturating the NIC link.

**Fix**: Move `nic_wq_counters` into VRAM, reduce atomic scope from `system` to `device`, and reduce ordering from
`acq_rel` to `relaxed`.

**Result**: `put_nbi_bw` reaches ~48 GB/s across all message sizes, and `get_nbi_bw` reaches ~44 GB/s for messages ≤131 KB.

See [Key Technical Decisions §6](#6-memory-placement-of-the-wqe-counter-nic_wq_counters).

---

### Issue #2: Single-QP RDMA READ Pipeline Depth Limit (Fixed — v2.3)

#### Problem Symptom

For `get_nbi_bw` (RDMA READ), bandwidth drops sharply from ~44 GB/s to ~21 GB/s when the message size reaches ≥262 KB,
while `put_nbi_bw` (RDMA WRITE) stays near ~48 GB/s across all message sizes.

#### Verification

The native `ib_read_bw` tool confirms the issue:

```
# Single QP — reproduces the ISHMEM bottleneck
ib_read_bw -d mlx5_2 -s 262144 -n 5000
  → BW: ~19 GB/s (50% link rate)

# 4 QPs — removes the bottleneck
ib_read_bw -d mlx5_2 -s 262144 -n 5000 -q 4
  → BW: ~45 GB/s (full link rate)
```

#### Root Cause Analysis

The key difference between RDMA READ and RDMA WRITE is the **NIC pipeline depth limit**:

```
RDMA WRITE (single QP):
  ├─ Once the NIC receives a WQE, it can immediately DMA-read local data and send packets
  ├─ It does not need to wait for a remote response before processing the next WQE
  ├─ Pipeline depth: effectively unlimited (fire-and-forget)
  └─ A single QP can saturate the link ✅

RDMA READ (single QP):
  ├─ The NIC sends an RDMA READ request and must wait for the remote data response
  ├─ The number of simultaneous outstanding READ requests is limited by max_rd_atomic
  ├─ mlx5 default max_rd_atomic = 16
  ├─ When message size ≥256KB:
  │    outstanding_data = 16 × 256KB = 4MB
  │    NIC link RTT ≈ 1μs (same-node cross-NUMA)
  │    Effective BW ≈ 4MB / 1μs = 4 GB/s ... but actual is higher due to pipelining
  │    Bottleneck: the data in 16 requests is still not enough to fill a ~50 GB/s link
  └─ Single-QP bandwidth is capped at ~19-21 GB/s ❌

RDMA READ (multi-QP, qps_per_pe=N):
  ├─ Each QP maintains its own max_rd_atomic = 16
  ├─ Total outstanding READs = N × 16
  ├─ For N=4: 64 outstanding READs → enough to saturate the link
  └─ Multiple QPs saturate the link ✅
```

#### Code-Level Root Cause

All WQE injection paths (`post_put_nbi`, `post_get_nbi`, `post_put`, `post_get`) call:
```c
ishmemi_ibgda_peer_context_t *peer_ctx = ishmemi_ibgda_device_peer_context(ctx, pe);
```
This function **always returns QP slot 0** (`peers[pe * num_qps_per_pe + 0]`), so even if
`ISHMEM_IBGDA_QPS_PER_PE=4` is configured, it has no effect at all — all WQEs pile onto a single QP.

#### Fix

**Add `ishmemi_ibgda_device_peer_context_rr()`** (`ibgda_device_impl.h`):

```c
// When num_qps_per_pe == 1: zero-overhead fast path (equivalent to original peer_context)
// When num_qps_per_pe > 1: atomic fetch_add(1) on slot0->qp_rr_cnt,
//                          lower bits select the QP → evenly distribute WQEs
ISHMEM_DEVICE_ATTRIBUTES inline ishmemi_ibgda_peer_context_t *
ishmemi_ibgda_device_peer_context_rr(ctx, pe)
{
    if (ctx->num_qps_per_pe <= 1)
        return ishmemi_ibgda_device_peer_context(ctx, pe);  // zero overhead

    slot0 = ishmemi_ibgda_device_peer_context(ctx, pe);
    rr = atomic_ref<relaxed, device>(slot0->qp_rr_cnt).fetch_add(1);
    return ishmemi_ibgda_device_peer_context_qp(ctx, pe, rr);
    // rr & (num_qps_per_pe - 1) selects the QP slot
}
```

**Impact of the change**:

| File | Change |
|------|------|
| `ibgda_types.h` | `peer_context_t.reserved` → `qp_rr_cnt` (CL0, no extra cache miss) |
| `ibgda_device_impl.h` | Add `peer_context_rr()`; switch 4 post functions to `_rr()` |
| `test_compare.sh` | `phase2_xnic_env()` now passes `ISHMEM_IBGDA_QPS_PER_PE` |

**Round-robin counter design**:
- Use `qp_rr_cnt` (in slot 0, CL0), not QP0's `nic_wq_cnt`
- Reason: `nic_wq_cnt` increments only when that QP is selected, which causes round-robin to degenerate back to a single QP
- `qp_rr_cnt` increments on every WQE injection, guaranteeing even distribution
- VRAM-local `relaxed/device` atomic overhead is ~20 ns, much smaller than WQE construction + doorbell latency

**AMO path**: unaffected. AMO explicitly uses QP slot 0 because `amo_lock` and `ibuf` are bound to a specific QP.

#### Configuration

```bash
export ISHMEM_IBGDA_QPS_PER_PE=2   # 2 QPs per PE pair (power-of-2, max 4096)
# default is 2 (two QPs per PE pair)
# recommended: 2-4 (covers the max_rd_atomic bottleneck)
```

#### Multi-Work-Group Publication Rule

`nic_wq_cnt` tracks claimed SQ slots; it does not prove that every claimed WQE is ready. A
work-group must not call the PE-global direct `quiet_work_group` while another work-group can still
be constructing a WQE on the same QP, because a SYCL group barrier is not a grid barrier. The quiet
path would ring the claimed PI and can expose a partial WQE to the NIC.

Concurrent work-group leaders use ordered commit for blocking signal AMOs. Generic SIMD-lane AMOs
retain the non-waiting publication path to avoid subgroup reconvergence deadlock. A multi-work-group
algorithm built from blocking put-with-signal calls should omit a redundant per-group quiet and use
a kernel/host synchronization before reusing shared signal storage.

A blocking ordered-commit post spins until every earlier WQE on its QP is committed. If two lanes
of one sub-group run it together, the lane holding the earlier WQE cannot commit while its sibling
spins in the same loop, because the lanes of a sub-group execute in lockstep. Every such post that
can be reached from several lanes therefore runs one lane at a time
(`ishmemi_ibgda_device_post_by_lane`): the inline posters (`post_p_inline`,
`post_signal_set_inline`), the blocking direct posters (`emit_direct_wqe_blocking`,
`emit_direct_put_blocking_chunked`, `emit_direct_get_blocking_chunked`) and `post_put_signal_qp`.
Waiting on WQEs from other sub-groups or work-groups is fine: they run on independent hardware
threads. The cost is that these posts within one sub-group are sequential (Hot Issues #12 and #14).

---

### Issue #3: Redundant System Fence in the WQE Injection Path (Fixed — v2.3)

**Symptom**: `emit_direct_wqe_skeleton()` and `emit_direct_wqe_blocking()` both contained an extra
`sycl::atomic_fence(release, system)` immediately before calling `ring_doorbell()`.

**Analysis**: `ring_doorbell()` already contains `atomic_fence(release, system)` plus the UAR MMIO write.
The outer fence was purely redundant — two consecutive release fences are equivalent to one, but the compiler may not
optimize away a system-scope fence, leaving an unnecessary PCIe flush delay.

**Fix**: Remove the duplicate fence immediately before `ring_doorbell()` in both
`emit_direct_wqe_skeleton()` and `emit_direct_wqe_blocking()`.

---

### Issue #4: CPU-Assisted Latency — tx_wq_tails in Host Memory (Fixed — v2.4)

**Symptom**: CPU-assisted put/get NBI BW latency is ~8us, expected ~6us.

**Root Cause**: In `emit_staged_wqe()`, the GPU performs a `compare_exchange_strong` (CAS) on
`tx_wq_tail` to claim a staging WQ slot. This pointer resided in **host memory**
(`ishmemi_usm_alloc_host`), meaning every CAS was a PCIe round-trip atomic operation costing
~500–800ns. Since each put/get NBI invocation requires one CAS, this single operation added
~0.5–0.8us to every NBI call.

**Analysis**: The proxy thread does NOT read `tx_wq_tail` — it uses `doorbell_record` to detect
available work (comment in proxy.cpp: "Use doorbell_record instead of tx_wq_tail. tx_wq_tail is
CAS'd BEFORE WQE data is written, so it's unreliable."). Therefore `tx_wq_tails` is
GPU-exclusive data.

**Fix**: Move `tx_wq_tails` allocation from `ishmemi_usm_alloc_host` to `ishmemi_usm_alloc_device`
(VRAM) with host fallback. GPU CAS becomes device-local (~20ns). Zero-fill via `ibgda_gpu_memfill`
when allocated in VRAM.

**Result**: Latency reduced from ~8us to ~6.7us (improvement ~1.3us).

---

### Issue #5: CPU-Assisted Latency — Redundant Runtime Quiet Upcall (Fixed — v2.4)

**Symptom**: After `native_flush()` completes all outstanding RDMA operations, the proxy still
calls `ishmemi_upcall_funcs[QUIET]` which invokes the full runtime quiet path
(`ishmemi_level_zero_sync()` + `MPI_Win_flush_all()` + `MPI_Win_sync()` or `shmem_quiet()`).

**Root Cause**: The runtime quiet was designed for the non-IBGDA path where MPI/OpenSHMEM performs
the actual data transfers. In CPU-assisted IBGDA mode, ALL data moves through native QPs —
the runtime has zero pending operations to flush. But the upcall still executes:
- `ishmemi_level_zero_sync()`: mutex lock/unlock + `zeCommandQueueSynchronize` (even if no L0
  commands were submitted)
- `MPI_Win_flush_all()`: internal MPI locking + window state check
- `MPI_Win_sync()`: synchronize private/public window copies

**Fix**: In `proxy.cpp::poll()`, after `native_flush()` succeeds for QUIET/QUIET_PE/FENCE
operations, skip the runtime upcall via fast-path goto. BARRIER/SYNC still call the runtime
since they require inter-PE synchronization.

**Result**: Eliminates ~0.3–0.5us of redundant runtime overhead per quiet.

---

### Issue #6: CPU-Assisted Latency — Unconditional CQ Pre-Poll (Fixed — v2.4)

**Symptom**: Every `ibv_post_send` in `native_post_rdma_batch()` is preceded by an
`ishmemi_ibgda_native_poll_cq_all()` call, even when the SQ is nearly empty.

**Root Cause**: The pre-poll was intended to prevent SQ overflow, but for small-message NBI
workloads (1 WR per call), the SQ is never close to full. Each empty `ibv_poll_cq` call costs
~200–400ns (verbs library + kernel driver CQ access).

**Fix**: Change pre-poll to threshold-based: only call `native_poll_cq_all()` when
`outstanding_wrs > nic_qp_depth / 2`. ENOMEM retry path still handles the rare overflow case.

**Result**: Eliminates ~0.2–0.4us of empty poll overhead per NBI post.

---

### Issue #7: Staged WQ Quiet Path — Eliminate Ring Buffer for Quiet (Attempted & Abandoned — v2.5)

**Status**: Implemented, tested, found to be **slower** than the ring buffer path. Reverted.

**Motivation**: The remaining ~0.7us gap (6.7us vs target 6.0us) comes from the ring buffer
`sendwait()` mechanism for quiet. GPU must:
1. Poll HOST memory to check ring slot availability (~500ns)
2. Write message to ring buffer (HOST, ~200ns posted)
3. Poll HOST memory for completion (~500ns × 2–3 polls)

**Proposed Solution**: Emit QUIET as a special opcode through the staged WQ (same path as NBI):
- GPU CAS on `tx_wq_tail` (VRAM, ~20ns)
- Write QUIET WQE + doorbell (HOST, ~200ns posted)
- Poll `quiet_done_counter` in VRAM (~20ns/poll)
- Proxy detects QUIET WQE → drain → flush → increment VRAM counter (one PCIe write)

**Expected Improvement**: ~1.0–1.5us (from 6.7us to ~5.5us).

#### Implementation Details

**1. QUIET Opcode** (`ibgda_types.h`):
```c
ISHMEMI_IBGDA_WQE_OP_QUIET = 3u  /* After PUT=1, GET=2 */
```

**2. GPU-side `ishmemi_ibgda_device_staged_quiet()`** (`ibgda_device_impl.h`):
```
// Read quiet_done_counter (VRAM) with sycl::atomic_ref<acq_rel, system, global>
// Emit QUIET WQE to first available PE's staged WQ
// Spin-poll counter until proxy increments it (MAX_SPIN=50M)
```

**3. Proxy QUIET handler** (`proxy.cpp::progress_staged_wq`):
```
// Detect QUIET WQE → invalidate + advance head
// Recursively drain all PEs: progress_staged_wq(SIZE_MAX)
// native_flush() → fence all outstanding RDMA
// Write incremented counter to VRAM via _movdir64b (mmap'd VRAM)
```

**4. VRAM counter placement** (`proxy_impl.h`):
- `quiet_done_counter` placed in `ishmemi_info_t` struct (same VRAM allocation as ring buffer
  completions, allocated with `ishmemi_usm_alloc_device`, mmap'd to host via
  `ishmemi_get_mmap_address`)
- CPU writes via `_movdir64b` (non-temporal 64B write through mmap) — same proven mechanism
  as ring buffer completion signaling
- GPU reads via `sycl::atomic_ref<uint32_t, acq_rel, system, global_space>`

**5. Memory ordering cascade** (`memory_ordering.cpp`):
```
ishmem_quiet() {
    direct_ok = ishmemi_ibgda_device_quiet();    // CQ poll for direct doorbell
    if (!direct_ok) {
        if (!ishmemi_ibgda_device_staged_quiet())   // staged WQ quiet
            ishmemi_proxy_blocking_request(req);    // ring buffer fallback
    }
}
```

#### Critical Discovery: USM Host Memory NOT Coherent for GPU

**Initial bug**: `quiet_done_counter` was first allocated in USM host memory
(`ishmemi_usm_alloc_host`). The GPU spin-loop polling this counter **never saw CPU updates**,
causing a hang. This is because the GPU **caches USM host memory reads** — unlike VRAM reads,
there is no coherent snoop protocol for host memory on Intel® GPUs.

**Solution**: Move the counter to VRAM (`ishmemi_info_t` struct, same region as ring buffer
completions). CPU writes via mmap + `_movdir64b`, GPU reads locally. This is the same
mechanism that makes ring buffer completions visible to the GPU.

**Lesson learned**: On Intel discrete GPUs, **only VRAM (device memory)** provides real-time
visibility for CPU→GPU signaling. USM host allocations are convenient for shared data but
cannot be used for low-latency polling from the GPU side.

#### Performance Results

| Configuration | Latency (1B put_nbi_bw) | Delta vs Ring Buffer |
|---|---|---|
| Ring buffer quiet (baseline) | **6.4us** | — |
| Staged quiet + recursive drain | **8.5us** | **+2.1us (33% regression)** |
| Staged quiet without recursive drain | **15.7us** | **+9.3us (PUT not flushed)** |

#### Root Cause Analysis: Why Staged Quiet is Slower

The staged quiet adds latency at three points, totaling ~2us overhead:

**1. GPU-side WQE emission overhead (~0.5–1.0us)**:
- CAS on `tx_wq_tail` (VRAM atomic, ~20ns)
- Write 32B WQE to staged WQ (HOST memory, ~200ns posted)
- Store to doorbell_record (HOST, ~100ns)
- Ring buffer `sendwait()` in comparison: poll HOST + write HOST + poll HOST — similar total
  PCIe cost, but the ring buffer completion mechanism is more tightly coupled

**2. Proxy-side recursive drain overhead (~0.5–1.0us)**:
- QUIET WQE handler must call `progress_staged_wq(SIZE_MAX)` to drain all PEs before flushing
- This scans N PEs × doorbell checks, even when only 1 PE has pending work
- Without recursive drain, the PUT WQE may not have been posted to the NIC yet (15.7us result)

**3. QUIET-to-PUT WQE ordering problem (~0.5us)**:
- GPU emits PUT to PE X, then QUIET to PE Y (first available PE with staged WQ)
- Proxy scans PEs in order: may process QUIET on PE 0 before scanning PE 1's PUT
- Recursive drain fixes correctness but adds overhead
- Ring buffer avoids this: quiet message goes through a single centralized channel

**Fundamental insight**: The staged WQ path was designed for **fire-and-forget NBI** operations
where the GPU doesn't wait for completion. Adding a **synchronous wait** (quiet) on top of it
introduces overhead that the ring buffer's purpose-built request/completion mechanism avoids.
The ring buffer's ~1.5us quiet overhead is already well-optimized: it uses a single centralized
channel (no PE scanning), the proxy processes it in the main poll loop (no extra function call),
and the completion write goes directly to a known VRAM location.

#### Conclusion

The staged WQ quiet approach is **architecturally mismatched** for the quiet use case:
- NBI benefits from staged WQ because it's fire-and-forget (no completion wait)
- Quiet requires synchronous completion signaling, which adds GPU polling + proxy drain overhead
- The ring buffer, despite its HOST memory polls, provides a more direct GPU↔proxy completion path

**Decision**: Reverted to ring buffer quiet path. The QUIET opcode definition is retained in
`ibgda_types.h` for potential future use (e.g., batch quiet that amortizes the overhead over
multiple operations). The staged WQ infrastructure remains for PUT/GET NBI which benefits from it.

**Remaining optimization opportunity**: Instead of replacing the ring buffer, optimize it:
- Reduce ring buffer HOST memory polls (move completion to VRAM like `quiet_done_counter` approach
  but integrated into the existing ring buffer flow)
- Reduce proxy poll interval for quiet requests

---

### Issue #8: Closing Level Zero-Owned dma-buf fds Broke MPI Collectives (Fixed — v2.9)

**Symptom**: With IBGDA on, Intel® MPI Library collectives on heap buffers (`MPI_Alltoall`, `Bcast`,
`Allgather`, `Exscan`, `Scan`) failed with `MPL_gpu_fast_memcpy failed` / `failed to mmap handle 7`.
That took down host, device and team collective tests (3 of 23 passed). The failures came and
went, depending on whether the fd number had been reused.

**Root cause**: After registering the heap MR, the ibuf MR and the devx umems, IBGDA `close()`d the
fd from `ishmemi_usm_get_dmabuf_fd`. That fd is Level Zero's own, also used in the allocation's IPC
handles. A standalone Level Zero program showed the same fd number for the IPC handle and for
every export call, and `Bad file descriptor` on the IPC `mmap` after the close.

**Fix**: Do not close those fds; the function's comment now states that Level Zero owns them. See
"DMA-BUF fd ownership".

**Result**: Collectives and team tests 23/23 with `ISHMEM_IBGDA_DIRECT_DOORBELL=1`.

---

### Issue #9: Own-PE AMOs Were Not Atomic with the Peers' (Fixed — v2.9)

**Symptom**: Contended AMO tests (`amo_add`, `amo_or`, `amo_xor`, `amo_fetch_*`, `int_amos_host`)
lost updates intermittently, in both doorbell modes.

**Root cause**: `ATOMIC_HCA`: the NIC's atomics are not atomic with CPU or GPU atomics. Own-PE
AMOs used a GPU `atomic_ref` (device) or CPU atomics on the heap's host mapping (host, proxy),
while the peers' AMOs on the same word were executed by the NIC. In direct-doorbell mode, AMO
requests that reached the proxy also fell through to the MPI runtime on the 1-byte dummy window,
because the IBGDA AMO upcalls were only registered when native QPs existed.

**Fix**: Route every AMO on a heap word through the target's NIC: a host channel loopback QP to
the own PE, own-PE WRs sent by the proxy over it, the AMO upcalls also registered in
direct-doorbell mode, and own-PE device AMOs sent to the proxy as blocking requests when
`ishmemi_info_t::ibgda_own_pe_amo_via_proxy` is set. See "AMO Atomicity and the Own PE" under
"Host-Initiated Operations".

**Result**: Contended device fetch_add/add from every PE, own PE included (4 PEs × 2000): before,
59–82 (CPU-assisted) and 1–2 (direct doorbell) of 8000 lost; after, 0.

**Cost**: Own-PE device AMOs are a proxy round trip instead of a local atomic.

---

### Issue #10: Proxy Fetch-Add Was a Read-Add-Write (Fixed — v2.9)

**Symptom**: Concurrent remote adds to one word lost updates in CPU-assisted mode.

**Root cause**: `ibgda_rdma_fetch_add64` emulated fetch-add as RDMA READ, local add, RDMA WRITE,
because `IBV_WR_ATOMIC_FETCH_AND_ADD` is unreliable on GPU VRAM through ibverbs. A read-add-write
is not atomic with any concurrent update.

**Fix**: Implement it with `ibgda_cas_loop64`, like the sub-word AMOs.

**Result**: 3 remote writers × 2000 adds on one word of PE 0: 85–159 of 6000 lost before, 0 after.

---

### Issue #11: Proxy `fetch_nbi` Targeted the Fetch Buffer (Fixed — v2.9)

**Symptom**: `amo_fetch_nbi-2` failed every time: `IBGDA AMO: completion error status=5`.

**Root cause**: `ibgda_amo_fetch_op` took the target from `src` for `AMO_FETCH_NBI`. Only
`AMO_FETCH` passes its target as `src`; nbi AMOs pass it as `dst`, and `src` aliases `fetch` in
`ishmemi_request_t`. The RDMA went against the fetch buffer, the QP went into error, and the
next completion was a flush error.

**Fix**: Use `src` as the target for `AMO_FETCH` only.

---

### Issue #12: Inline Posts from Several Lanes of a Sub-Group Deadlocked (Fixed — v2.9)

**Symptom**: `p-2` and `amo_set-2` hung with `ISHMEM_IBGDA_DIRECT_DOORBELL=1`. `ishmem_long_p`
from one work-item worked; from 2, 16 or 32 work-items of one sub-group it hung.

**Root cause**: `post_p_inline` and `post_signal_set_inline` claim a WQE index, then spin until
every earlier WQE on the QP is committed. Lanes of one sub-group execute in lockstep, so the lane
with the earlier index cannot leave the spin to commit while a sibling still spins.

**Fix**: `ishmemi_ibgda_device_post_by_lane` runs the post one lane at a time. A lane claims its
index only after the lower lanes have finished. The callers are unchanged.

**Cost**: Inline posts within a sub-group are sequential. A batched post (one lane claims *n*
slots and rings one doorbell) would be faster.

---

### Issue #13: Proxy nbi AMO Results Stored to Device Memory by the CPU (Fixed — v2.9)

**Symptom**: A device `fetch_nbi` (or any fetching nbi AMO) into `sycl::malloc_device` memory
segfaulted the proxy with `ISHMEM_IBGDA_DIRECT_DOORBELL=0`.

**Root cause**: `ibgda_amo_fetch_op` wrote the result with `*fetch = result_val`; the proxy thread
cannot store to device memory.

**Fix**: `ibgda_amo_store_fetch`: heap buffers through the heap's host mapping, other device
memory through `ishmemi_copy`, host memory as before. Test: `amo_nbi_device_fetch`.

---

### Issue #14: Blocking Ordered-Commit Posts from Several Lanes Deadlocked (Fixed — v2.9)

**Symptom**: Device `ishmem_put_signal`, `ishmemx_putmem_qp` and `ishmemx_putmem_signal_qp` from
2 or more work-items of a sub-group hung with direct doorbell.

**Root cause**: Same as Issue #12, in `emit_direct_wqe_blocking`,
`emit_direct_put_blocking_chunked`, `emit_direct_get_blocking_chunked` and `post_put_signal_qp`.

**Fix**: These run one lane at a time (`ishmemi_ibgda_device_post_by_lane`, moved earlier in the
header). Test: `int_put_signal_lanes`.

**Still open**: with 16 lanes, ADD signals and nbi put-with-signal + `ishmem_quiet` still fail.

---

### Issue #15: `ishmemx_putmem_qp` Hung Without Direct Doorbell (Fixed — v2.9)

**Symptom**: `ishmemx_putmem_qp` and `ishmemx_putmem_work_group_qp` hung with
`ISHMEM_IBGDA_DIRECT_DOORBELL=0`, even from one work-item.

**Root cause**: They took the QP-pinned path whenever IBGDA was on, but `post_put_qp` only posts
with direct doorbell, so the retry loop never ended.

**Fix**: Require direct doorbell, as `ishmemx_putmem_signal_qp` does; otherwise use the proxy put.
Test: `ibgda_qp_lanes` (IBGDA-only).

---

### Issue #16: Small-Message Put Bandwidth Stopped Scaling with QPs on CRI (Fixed — v2.10)

**Symptom**: With direct doorbell, `put_nbi_bw_scaling_qp` (one work-group per QP) gave the same
small-message bandwidth from 4 to 32 QPs on CRI (2 KB: about 2.1 GB/s), and a QP-pinned NBI put
cost about 3.9 µs.

**Root cause**: The device context was host USM. Every put reads it after a fence, which made each
read a PCIe round trip, and work-groups reading the same line serialized on it.

**Fix**: Device code reads a VRAM copy of the context and the host keeps its own (see "Device
Context Placement"); the PCIe flush flag, the context's only run-time state, moved into the QP
control block. On CRI with 2 KB puts: 1 QP 0.51 → 0.67 GB/s, 32 QPs 2.2 → 20.6 GB/s, line rate
from 128 QPs; the CPU-assisted path is unchanged apart from 1–2 QPs (1.3–1.5× faster).

---

## References

- **Mellanox mlx5 Documentation**: https://docs.mellanox.com/
- **RDMA Core Library**: https://github.com/linux-rdma/rdma-core
- **Intel® oneAPI Level Zero**: https://github.com/oneapi-src/level-zero

---

## Revision History

| Version | Date | Key Changes |
|------|------|--------|
| 1.0 | 2026-03-28 | Initial version: memory allocation, QP creation, communication setup, troubleshooting |
| 2.0 | 2026-04-26 | Added the NIC access to GPU VRAM mechanism (DMA-BUF + UMEM pipeline); added Broadcom Thor2 bnxt_re IBGDA support section; corrected SQ size to 16384 WQEs / `log_sq_size=14`; corrected CQ to DEVX CQ (256 CQEs); corrected GID selection to be dynamic; corrected WQE format to the actual 4-segment big-endian layout; corrected doorbell mechanism to the dual-channel model SND_DBR (VRAM) + UAR MMIO; added SRQ, `rae`, and `atomic_mode` parameters |
| 2.1 | 2026-04-28 | Added "IBGDA Supported Opcodes and ishmem Interface Coverage": WQE opcode definitions (software/mlx5/bnxt_re), interface coverage tables for RMA/AMO/Memory Ordering, and list of proxy fallback interfaces |
| 2.2 | 2026-04-29 | Added "Key Technical Decisions §6: WQE Counter Placement in VRAM" — analyzes the PCIe atomic bottleneck caused by `nic_wq_counters` in host memory (`get_nbi_bw ~20 GB/s`); moving it to VRAM removes the bottleneck; also added a measured performance case study and a resource placement comparison table |
| 2.3 | 2026-04-29 | Added "Hot Issues": Issue #2 single-QP RDMA READ pipeline depth limit (fixed via multi-QP round-robin); Issue #3 redundant system fence cleanup; added `peer_context_rr()` for round-robin QP selection |
| 2.4 | 2026-05-07 | Added Hot Issues #4–#6: CPU-assisted latency optimization — tx_wq_tails VRAM placement, runtime quiet bypass, threshold-based CQ pre-poll |
| 2.5 | 2026-05-08 | Updated Hot Issue #7: Staged WQ Quiet — implemented, benchmarked (8.5us vs 6.4us ring buffer), analyzed root cause (GPU emission overhead + proxy recursive drain + WQE ordering), abandoned; retained QUIET opcode for future batch-quiet use |
| 2.4 | 2026-04-30 | Added "Automatic NIC/GPU Selection and Affinity": full analysis of GPU BDF detection (Level-Zero + UUID + env fallback), NIC scoring algorithm (NUMA + sysfs depth + hwloc), and comparison of the three NIC-selection functions; identified 5 bugs and 2 limitations — ineffective hwloc PCIe bridge detection, triple duplication of NIC selection logic, silent skipping of unknown-vendor NICs, hardcoded domain in UUID fallback, and missing hwloc cleanup in `probe_mlx5dv_uar()` |
| 2.6 | 2026-10-16 | Added "Host-Initiated Operations": the host channel (host QPs) that carries host RMA, AMOs, signals, put-with-signal and the proxy's `p`/`g`/strided upcalls when IBGDA is on, host point-to-point synchronization on the heap's host mapping, completion in host quiet and barrier, and limitations |
| 2.7 | 2026-10-17 | "Host-Initiated Operations": loopback QP to the own PE; added "AMO Atomicity and the Own PE" (own-PE host, proxy and device AMOs and device signals through the NIC, proxy fetch-add as a compare-and-swap loop, nbi fetch results into device memory); updated limitations |
| 2.8 | 2026-10-20 | Lane rule for blocking ordered-commit posts (`ishmemi_ibgda_device_post_by_lane`); `ishmem_p` and 8-byte `ishmem_atomic_set` use the inline posters; added "QP-Pinned Puts" (direct doorbell required, proxy fallback, own-PE local copy) |
| 2.9 | 2026-10-20 | Hot Issues #8–#15 (Level Zero-owned dma-buf fds, own-PE AMO atomicity, proxy fetch-add and `fetch_nbi`, multi-lane inline and blocking ordered-commit posts, nbi AMO results into device memory, `ishmemx_putmem_qp` without direct doorbell); added "DMA-BUF fd ownership" and corrected the registration samples; added device "Signaling" and "Wait/Test" sections; removed them from the proxy-only table and updated its summary; three troubleshooting rows (`nic_bar_bridge`, `failed to mmap handle`, JIT timeouts) |
| 2.10 | 2026-10-30 | Added "Device Context Placement" and Hot Issue #16: device code reads a VRAM copy of the device context, the PCIe flush flag moved into the QP control block |
