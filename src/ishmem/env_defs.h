/* Copyright (C) 2025-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Portions derived from Sandia OpenSHMEM (https://github.com/Sandia-OpenSHMEM/SOS)
 * For license and copyright information, see the LICENSE and third-party-programs.txt
 * files in the top level directory of this distribution.
 */

/* General definitions */
ISHMEMI_ENV_DEF(DEBUG, bool, false, "Enable debugging messages")
ISHMEMI_ENV_DEF(ENABLE_VERBOSE_PRINT, bool, false, "Include file and line info in debug messages")
ISHMEMI_ENV_DEF(STACK_PRINT_LIMIT, size_t, 10,
                "How many stack frames to print on RAISE_ERROR can be 10 to 50")
ISHMEMI_ENV_DEF(ENABLE_UC_SYNC, std::string, "auto",
                "Use uncached (UC) loads in device wait/test poll loops: "
                "auto (decide from the GPU class), on, off")

/* IPC definitions */
ISHMEMI_ENV_DEF(ENABLE_GPU_IPC, bool, true, "Enable intra-node inter-GPU IPC implementation")
ISHMEMI_ENV_DEF(ENABLE_GPU_IPC_PIDFD, bool, true,
                "Enable pidfd implementation for IPC handle exchange")

/* Symmetric Heap definitions */
ISHMEMI_ENV_DEF(SYMMETRIC_SIZE, size_t, 512 * 1024 * 1024, "Symmetric heap size")
ISHMEMI_ENV_DEF(ENABLE_ACCESSIBLE_HOST_HEAP, bool, false,
                "Enable shared symmetric heap in host and device")

/* Tuning parameters */
ISHMEMI_ENV_DEF(NBI_COUNT, size_t, 1024, "NBI operations between GC")
ISHMEMI_ENV_DEF(MWAIT_BURST, size_t, 0, "Use UMONITOR UMWAIT in proxy thread, burst count")
#ifndef ISHMEM_IB_ENABLE_IBGDA_DEFAULT
#define ISHMEM_IB_ENABLE_IBGDA_DEFAULT false
#endif
ISHMEMI_ENV_DEF(IB_ENABLE_IBGDA, bool, ISHMEM_IB_ENABLE_IBGDA_DEFAULT,
                "Enable experimental IBGDA-like inter-node mode")
ISHMEMI_ENV_DEF(IBGDA_PROXY_BATCH, size_t, 64,
                "Max upcalls processed per proxy poll while IBGDA-like mode is enabled")
ISHMEMI_ENV_DEF(IBGDA_STRICT, bool, false,
                "Fail initialization if IBGDA-like mode is requested but unavailable")
ISHMEMI_ENV_DEF(IBGDA_DIRECT_DOORBELL, bool, true,
                "Use GPU direct NIC doorbell mode when IBGDA is enabled")
ISHMEMI_ENV_DEF(IBGDA_ASSUME_UAR_MMIO_MAPPED, bool, false,
                "Assume mlx5 UAR MMIO is GPU-mapped; enables direct-doorbell skeleton path")

ISHMEMI_ENV_DEF(IBGDA_AMO_HOST_CQ, bool, false, "Deprecated alias of ISHMEM_IBGDA_HOST_CQ")
ISHMEMI_ENV_DEF(IBGDA_HOST_CQ, bool, false,
                "Place all IBGDA DEVX CQs in host-pinned memory instead of VRAM: "
                "GPU polls CQEs over PCIe, which can lower completion-detection latency")
ISHMEMI_ENV_DEF(IBGDA_QPS_PER_PE, size_t, 2,
                "Number of RC QPs per PE pair (power-of-2, max 4096). "
                "Multiple QPs reduce SQ contention under concurrent put+atomic workloads. "
                "GPU selects QP via round-robin atomic counter")
ISHMEMI_ENV_DEF(IBGDA_DB_BATCH_SIZE, size_t, 1,
                "Doorbell batch size for GPU direct WQE posting. "
                "0 = deferred (quiet or large-GET chain flush); "
                ">0 = ring every N WQEs (power-of-2, e.g. 32)")
ISHMEMI_ENV_DEF(IBGDA_DEBUG_COUNTER_START, size_t, 0,
                "Testing only: start every direct-doorbell SQ counter at this value instead of 0 "
                "(a multiple of 65536, e.g. 4294901760 = 2^32 - 65536 to cross 2^32), so that a "
                "test can check that the SQ counters are handled correctly across the 2^32 wrap")
ISHMEMI_ENV_DEF(IBGDA_HOST_RMA, bool, true,
                "Send host-initiated RMA to remote PEs over dedicated host QPs on the "
                "IBGDA-registered symmetric heap when IBGDA is on, instead of through the "
                "host runtime (MPI or OpenSHMEM). 0 = leave it on the runtime. "
                "Must be the same on every PE")
ISHMEMI_ENV_DEF(IB_TRAFFIC_CLASS, long, 0,
                "RoCE traffic class (0-255); DSCP is derived from bits 7:2")
ISHMEMI_ENV_DEF(IB_DEV, std::string, "",
                "IB device name (e.g. mlx5_2). Empty = auto-select first device")
ISHMEMI_ENV_DEF(
    IBGDA_NIC, std::string, "",
    "Manual NIC device override for IBGDA (e.g., mlx5_3). "
    "When empty, the closest P2P-capable NIC is auto-selected via PCIe topology affinity.")
ISHMEMI_ENV_DEF(IBGDA_BAR_BACKEND, std::string, "nic_bar_bridge",
                "Kernel module backend for NIC BAR-to-GPU mapping. "
                "\"nic_bar_bridge\" = /dev/nic_bar_bridge (default); "
                "\"igub\" = /dev/igub_vmem (intel_gpu_uar_bridge)")

/* Library name definitions */
ISHMEMI_ENV_DEF(SHMEM_LIB_NAME, std::string, "libsma.so", "SHMEM Library name")
ISHMEMI_ENV_DEF(MPI_LIB_NAME, std::string, "libmpi.so", "MPI Library name")
ISHMEMI_ENV_DEF(PMI_LIB_NAME, std::string, "libpmi.so", "PMI Library name")

ISHMEMI_ENV_DEF(TEAMS_MAX, size_t, 64, "Maximum number of teams per PE")
ISHMEMI_ENV_DEF(TEAM_SHARED_ONLY_SELF, bool, false,
                "Include only the self PE in ISHMEM_TEAM_SHARED")

/* Runtime definitions */
ISHMEMI_ENV_DEF(RUNTIME, std::string, ISHMEM_DEFAULT_RUNTIME_STR,
                "The default runtime to use for scale-out communication")
ISHMEMI_ENV_DEF(RUNTIME_USE_OSHMPI, bool, false, "Specify the OpenSHMEM backend as OSHMPI")
ISHMEMI_ENV_DEF(OPENSHMEM_PUT_SIGNAL_STAGING_SIZE, size_t, 16384,
                "Largest put-with-signal source (bytes) in the symmetric heap that the OpenSHMEM "
                "backend copies to host memory; larger sources are passed as device addresses")

/* Atomics definitions */
ISHMEMI_ENV_DEF(
    ENABLE_DEVICE_ATOMICS, bool, true,
    "Specifies if device-initiated atomics are supported or should route through the host")
