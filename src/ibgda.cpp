/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* IBGDA host backend.  This translation unit is only added to the build when
 * cmake is configured with -DENABLE_IBGDA=ON; the guard below is belt-and-braces
 * so that no out-of-band build can preprocess the ibverbs / mlx5dv / bnxt_re
 * provisioning code below. */
#if ISHMEM_ENABLE_IBGDA_BUILD

#include "ibgda.h"
#include "ishmem/err.h"
#include "ishmem/util.h"
#include "accelerator.h"
#include "memory.h"
#include "runtime.h"
#include "proxy_func.h"
#if ISHMEMI_IBGDA_NIC_BNXT
#include "bnxt_re_dv.h"
#include "bnxt_re_hsi.h"
#endif

#include <algorithm>
#include <atomic>
#include <type_traits>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <vector>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <sched.h>
#include <cerrno>

#if __has_include(<infiniband/mlx5dv.h>)
#define ISHMEMI_HAS_MLX5DV_HEADER 1
/* mlx5_ifc.h / mlx5_prm.h must precede mlx5dv.h: the system header only
 * forward-declares mlx5_ifc_*_bits structs while the DEVX macros it defines
 * need sizeof / offsetof on those types.  Including our full definitions
 * first satisfies the forward declarations before the macros are expanded. */
#include "mlx5_ifc.h"
#include "mlx5_prm.h"
#include <infiniband/mlx5dv.h>
/* mlx5dv.h transitively includes verbs.h */
#define ISHMEMI_HAS_IBVERBS_HEADER 1
#else
#define ISHMEMI_HAS_MLX5DV_HEADER 0
/* Even without mlx5dv, we may have standard ibverbs for Broadcom/generic NICs */
#if __has_include(<infiniband/verbs.h>)
#define ISHMEMI_HAS_IBVERBS_HEADER 1
#include <infiniband/verbs.h>
#else
#define ISHMEMI_HAS_IBVERBS_HEADER 0
/* No rdma-core at all.  The stub function-pointer typedefs below still name
 * ::ibv_context, so declare it as an incomplete type.  Until the bnxt_re
 * headers became BNXT-only this declaration arrived by accident, through
 * bnxt_re_dv.h naming `struct ibv_context *` in its own typedefs. */
struct ibv_context;
#endif
#endif

#if __has_include(<hwloc.h>)
#define ISHMEMI_HAS_HWLOC 1
#include <hwloc.h>
#include <hwloc/helper.h>
#else
#define ISHMEMI_HAS_HWLOC 0
#endif

/* xe DRM UAPI for direct GPU page-table binding with explicit PAT control */
#if ISHMEMI_HAS_MLX5DV_HEADER
#if __has_include(<drm/xe_drm.h>) && __has_include(<drm/drm.h>)
#include <drm/xe_drm.h>
#include <drm/drm.h>
#define ISHMEM_HAS_XE_DRM 1
#else
#define ISHMEM_HAS_XE_DRM 0
#endif
#else
#define ISHMEM_HAS_XE_DRM 0
#endif

namespace {

#if ISHMEMI_HAS_IBVERBS_HEADER
    using ibv_get_device_list_fn = ::ibv_device **(*)(int *);
    using ibv_free_device_list_fn = void (*)(::ibv_device **);
    using ibv_get_device_name_fn = const char *(*)(::ibv_device *);
    using ibv_open_device_fn = ::ibv_context *(*)(::ibv_device *);
    using ibv_close_device_fn = int (*)(::ibv_context *);
#else
    using ibv_get_device_list_fn = void **(*)(int *);
    using ibv_free_device_list_fn = void (*)(void **);
    using ibv_get_device_name_fn = const char *(*)(void *);
    using ibv_open_device_fn = void *(*)(void *);
    using ibv_close_device_fn = int (*)(void *);
#endif

/* ── ibverbs function pointer types (vendor-agnostic, available for mlx5 + bnxt_re) ── */
#if ISHMEMI_HAS_IBVERBS_HEADER
    using ibv_alloc_pd_fn = ibv_pd *(*)(::ibv_context *);
    using ibv_dealloc_pd_fn = int (*)(ibv_pd *);
    using ibv_create_cq_fn = ibv_cq *(*)(::ibv_context *, int, void *, ibv_comp_channel *, int);
    using ibv_destroy_cq_fn = int (*)(ibv_cq *);
    using ibv_create_srq_fn = ibv_srq *(*)(ibv_pd *, ibv_srq_init_attr *);
    using ibv_destroy_srq_fn = int (*)(ibv_srq *);
    using ibv_destroy_qp_fn = int (*)(ibv_qp *);
    using ibv_modify_qp_fn = int (*)(ibv_qp *, ibv_qp_attr *, int);
    using ibv_query_qp_fn = int (*)(ibv_qp *, ibv_qp_attr *, int, ibv_qp_init_attr *);
    using ibv_reg_mr_fn = ibv_mr *(*)(ibv_pd *, void *, size_t, int);
    using ibv_reg_dmabuf_mr_fn = ibv_mr *(*)(ibv_pd *, uint64_t, size_t, uint64_t, int, int);
    using ibv_dereg_mr_fn = int (*)(ibv_mr *);
    using ibv_query_port_fn = int (*)(::ibv_context *, uint8_t, ibv_port_attr *);
    using ibv_query_gid_fn = int (*)(::ibv_context *, uint8_t, int, ibv_gid *);
    using ibv_create_ah_fn = ibv_ah *(*)(ibv_pd *, ibv_ah_attr *);
    using ibv_destroy_ah_fn = int (*)(ibv_ah *);
    using ibv_query_device_fn = int (*)(::ibv_context *, ibv_device_attr *);
    using ibv_poll_cq_fn = int (*)(ibv_cq *, int, ibv_wc *);
    /* Standard ibverbs QP creation (vendor-agnostic, used for Broadcom and fallback) */
    using ibv_create_qp_fn = ibv_qp *(*)(ibv_pd *, ibv_qp_init_attr *);
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */

/* ── mlx5-specific function pointer types (DEVX, vendor DV) ── */
#if ISHMEMI_HAS_MLX5DV_HEADER
    using mlx5dv_devx_alloc_uar_fn = mlx5dv_devx_uar *(*)(::ibv_context *, int);
    using mlx5dv_devx_free_uar_fn = void (*)(mlx5dv_devx_uar *);
    using mlx5dv_create_qp_fn = ibv_qp *(*)(::ibv_context *, ibv_qp_init_attr_ex *,
                                            mlx5dv_qp_init_attr *);
    using mlx5dv_init_obj_fn = int (*)(mlx5dv_obj *, uint64_t);
    /* DEVX low-level API — QP/umem management */
    using mlx5dv_devx_umem_reg_fn = mlx5dv_devx_umem *(*)(::ibv_context *, void *, size_t,
                                                          uint32_t);
    /* Extended umem_reg accepting mlx5dv_devx_umem_in (supports DMA-buf path) */
    using mlx5dv_devx_umem_reg_ex_fn = mlx5dv_devx_umem *(*)(::ibv_context *,
                                                             mlx5dv_devx_umem_in *);
    using mlx5dv_devx_umem_dereg_fn = int (*)(mlx5dv_devx_umem *);
    using mlx5dv_devx_obj_create_fn = mlx5dv_devx_obj *(*)(::ibv_context *, const void *, size_t,
                                                           void *, size_t);
    using mlx5dv_devx_obj_destroy_fn = int (*)(mlx5dv_devx_obj *);
    using mlx5dv_devx_obj_modify_fn = int (*)(mlx5dv_devx_obj *, const void *, size_t, void *,
                                              size_t);
    using mlx5dv_devx_query_eqn_fn = int (*)(::ibv_context *, uint32_t, uint32_t *);
    /* New rdma-core UAR DMA-BUF export (available in rdma-core >= v62).
     * Signature: int mlx5dv_devx_uar_export_dmabuf_fd(mlx5dv_devx_uar *uar, size_t *length);
     * Returns a DMA-BUF fd representing the UAR MMIO page, or -1 on error. */
    using mlx5dv_devx_uar_export_dmabuf_fd_fn = int (*)(mlx5dv_devx_uar *, size_t *);
#else
    /* Stub types when mlx5dv header is not available */
    using mlx5dv_devx_alloc_uar_fn = void *(*)(::ibv_context *, int);
    using mlx5dv_devx_free_uar_fn = void (*)(void *);
    using mlx5dv_init_obj_fn = int (*)(void *, uint64_t);
    using mlx5dv_devx_obj_modify_fn = int (*)(void *, const void *, size_t, void *, size_t);
    using mlx5dv_create_qp_fn = void *(*)(::ibv_context *, void *, void *);
    using mlx5dv_devx_uar_export_dmabuf_fd_fn = int (*)(void *, size_t *);
#endif

    constexpr uint32_t ISHMEMI_IBGDA_TX_WQ_STRIDE_BYTES = 64;
    constexpr uint32_t ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE = 16384;
    [[maybe_unused]] constexpr uintptr_t ISHMEMI_IBGDA_MLX5_NC_UAR_SQ_DOORBELL_OFFSET = 0x800u;

    /* NIC vendor identification for multi-vendor IBGDA support */
    enum ishmemi_ibgda_nic_vendor_t {
        ISHMEMI_NIC_VENDOR_UNKNOWN = 0,
        ISHMEMI_NIC_VENDOR_MLX5 = 1, /* Mellanox/NVIDIA ConnectX */
        ISHMEMI_NIC_VENDOR_BNXT = 2, /* Broadcom BCM57xxx / bnxt_re */
    };

    constexpr uint32_t ISHMEMI_IBGDA_BNXT_VENDOR_ID = 0x14E4u; /* Broadcom Inc. PCI vendor ID */
    constexpr uint32_t ISHMEMI_IBGDA_MLX5_VENDOR_ID =
        0x15B3u; /* Mellanox Technologies PCI vendor ID */

    /* Forward declaration — defined further below with other vendor-detection helpers */
    static const char *ishmemi_ibgda_vendor_name(ishmemi_ibgda_nic_vendor_t v);

    struct ishmemi_ibgda_state_t {
        bool requested = false;
        bool strict = false;
        bool enabled = false;
        bool direct_doorbell_requested = false;
        bool direct_doorbell_explicit = false; /* ISHMEM_IBGDA_DIRECT_DOORBELL set by the user */
        bool direct_doorbell_enabled = false;
        bool has_ibverbs = false;
        bool has_ib_devices = false;
        bool has_mlx5dv = false;
        bool has_devx_uar = false;
        bool has_uar_export_dmabuf = false; /* mlx5dv_devx_uar_export_dmabuf_fd available */
        bool uar_mmio_mapped = false;
        ishmemi_ibgda_nic_vendor_t nic_vendor = ISHMEMI_NIC_VENDOR_UNKNOWN;
        size_t proxy_batch_size = 1;
        void *ibverbs_handle = nullptr;
        void *mlx5_handle = nullptr;
#if ISHMEMI_HAS_IBVERBS_HEADER
        ::ibv_context *nic_ctx = nullptr;
#else
        void *nic_ctx = nullptr;
#endif
#if ISHMEMI_HAS_MLX5DV_HEADER
        mlx5dv_devx_uar *mlx5_uar = nullptr;
#else
        void *mlx5_uar = nullptr;
#endif
        uintptr_t mlx5_uar_addr = 0;
        uint32_t mlx5_uar_page_id = 0;
        char nic_ibdev_name[64] = {};
        char nic_bdf[32] = {};
        char gpu_bdf_hint[32] = {};
        bool has_nic_qps = false;
        bool has_provisioned_qps = false;
        bool amo_host_cq_enabled = false; /* host-pinned CQ for all IBGDA QPs */
        uint32_t qps_per_pe = 1;          /* QPs per PE pair (multi-QP mode) */
        uint32_t db_batch_size = 0;       /* 0 = inline doorbell (fast), >0 = batched */

        /* ── ibverbs resources (vendor-agnostic: available for mlx5 + bnxt_re) ── */
#if ISHMEMI_HAS_IBVERBS_HEADER
        ibv_pd *nic_pd = nullptr;
        ibv_cq *nic_cq = nullptr;
        ibv_srq *nic_srq = nullptr; /* shared RQ for DEVX QPs (rq_type=SRQ) */
        uint32_t nic_srqn = 0;      /* SRQ number from mlx5dv_init_obj */
        ibv_qp **nic_qps = nullptr; /* high-level QPs (used only if DEVX unavailable) */
        ibv_mr *heap_mr = nullptr;
#else
        void *nic_pd = nullptr;
        void *nic_cq = nullptr;
        void *nic_srq = nullptr;
        uint32_t nic_srqn = 0;
        void **nic_qps = nullptr;
        void *heap_mr = nullptr;
#endif

        /* ── mlx5-specific DEVX resources (only available with mlx5dv header) ── */
#if ISHMEMI_HAS_MLX5DV_HEADER
        mlx5dv_devx_obj **nic_devx_qps = nullptr;   /* DEVX QP objects */
        mlx5dv_devx_uar **nic_devx_uars = nullptr;  /* DEVX UAR objects, one per PE */
        mlx5dv_devx_umem **nic_sq_umems = nullptr;  /* DEVX umem for SQ bufs */
        mlx5dv_devx_umem **nic_dbr_umems = nullptr; /* DEVX umem for DBR bufs */
        /* Per-PE DEVX CQ resources */
        mlx5dv_devx_obj **nic_devx_cqs = nullptr;      /* DEVX CQ objects */
        mlx5dv_devx_uar *nic_devx_cq_uar = nullptr;    /* Shared CQ UAR */
        mlx5dv_devx_umem **nic_cq_umems = nullptr;     /* UMEM for CQ buf */
        mlx5dv_devx_umem **nic_cq_dbr_umems = nullptr; /* UMEM for CQ DBR */
        uint32_t *nic_cqns = nullptr;                  /* CQN from create_cq output */
#else
        void **nic_devx_qps = nullptr;
        void **nic_devx_uars = nullptr;
        void **nic_sq_umems = nullptr;
        void **nic_dbr_umems = nullptr;
        void **nic_devx_cqs = nullptr;
        void *nic_devx_cq_uar = nullptr;
        void **nic_cq_umems = nullptr;
        void **nic_cq_dbr_umems = nullptr;
        uint32_t *nic_cqns = nullptr;
#endif
        /* VRAM buffers for DEVX NIC QPs (GPU kernel writes directly, NIC reads via PCIe P2P DMA) */
        void **nic_sq_bufs = nullptr;      /* SQ WQE ring, one per PE (VRAM via device_dmabuf) */
        void **nic_dbr_bufs = nullptr;     /* SND_DBR (8B), one per PE (VRAM via device_dmabuf) */
        void **nic_cq_bufs = nullptr;      /* CQ buffer, one per PE (VRAM via DMA-BUF) */
        void **nic_cq_dbr_bufs = nullptr;  /* CQ DBR, one per PE (VRAM via DMA-BUF) */
        void **nic_uar_imports = nullptr;  /* UAR DMA-BUF imported into L0, one per PE */
        void **nic_uar_ipc_ptrs = nullptr; /* UAR DMA-BUF opened as L0 IPC, one per PE */
        uint32_t *nic_qpns = nullptr;      /* QPN extracted from DEVX create_qp output */
        bool devx_qp_mode = false;         /* true when DEVX NIC QPs are in use */
        uint32_t nic_qp_depth = 0;         /* actual SQ depth per QP (clamped to device limit) */
        uint32_t heap_lkey = 0;            /* cached lkey for hot-path (avoids heap_mr deref) */
        /* We would like 64-bit SQ counters, so that they never wrap.  On BMG and CRI GPUs, 64-bit
         * integer operations are not native: the compiler emulates each 64-bit compare and add
         * with several 32-bit instructions, and that cost about 2% on one work-item's NBI puts
         * and gets (50-120 ns per operation).  So done, commit and ready stay 32-bit and are
         * compared wrap-safely (see ishmemi_ibgda_device_seq_lt).  Only claimed is 64-bit: a
         * post must tell the first pass through the SQ (no previous occupant to wait for) from
         * a wrapped index, and it reads the two 32-bit halves (ishmemi_ibgda_device_sq_lapped). */
        uint64_t *nic_wq_counters = nullptr; /* into qp_ctrl_block; claimed SQ index per QP */
        /* GPU-USM; per QP: commit (low 32 bits) and the doorbell lock (high 32 bits), see
         * ishmemi_ibgda_device_ring_monotonic */
        uint64_t *nic_wq_commit_counters = nullptr;
        uint32_t *nic_wq_ready_counters = nullptr;        /* GPU-USM; ready producer index per QP */
        uint32_t *nic_wq_db_locks = nullptr;              /* GPU-USM; doorbell publication locks */
        uint64_t *qp_ctrl_block = nullptr;                /* GPU-USM; owns the three arrays below */
        ishmemi_ibgda_qp_desc_t *qp_desc_block = nullptr; /* GPU-USM; per-QP addresses for quiet */
        size_t qp_ctrl_bytes = 0;                         /* size of qp_ctrl_block */
        uint32_t *nic_wq_done_counters = nullptr;  /* into qp_ctrl_block; quiesced index per QP */
        uint32_t *qp_rr_counters = nullptr;        /* into qp_ctrl_block; round-robin, one per PE */
        uint32_t *nic_wq_slot_sequences = nullptr; /* GPU-USM; full WQE sequence per SQ slot */
        ishmemi_ibgda_device_context_t *device_ctx = nullptr;      /* host USM; the host's copy */
        ishmemi_ibgda_device_context_t *device_ctx_vram = nullptr; /* VRAM; the device's copy */
        ishmemi_ibgda_peer_context_t *peer_ctx = nullptr;
        uint64_t *doorbell_records = nullptr;
        uint32_t *tx_wq_heads = nullptr;
        uint32_t *tx_wq_tails = nullptr;
        uint8_t *tx_wq_storage = nullptr;
        size_t tx_wq_storage_bytes = 0;
        void *igub_handle = nullptr;
        void *igub_ctx = nullptr;
        void *igub_qp_ctx = nullptr;
#if ISHMEMI_HAS_HWLOC
        hwloc_topology_t hwloc_topo = nullptr;
#else
        void *hwloc_topo = nullptr;
#endif
        /* Statistics */
        std::atomic<uint64_t> stats_fast_path_hit = 0;
        std::atomic<uint64_t> stats_queue_full_fallback = 0;
        std::atomic<uint64_t> stats_proxy_staged_processed = 0;
        std::atomic<uint64_t> stats_igub_attempts = 0;
        std::atomic<uint64_t> stats_igub_success = 0;
        std::atomic<uint64_t> stats_igub_fail_symbol = 0;
        std::atomic<uint64_t> stats_igub_fail_ctx = 0;
        std::atomic<uint64_t> stats_igub_fail_qp = 0;
        std::atomic<uint64_t> stats_igub_fail_uar = 0;
        /* Per-PE remote heap base addresses for RDMA address translation */
        uint64_t *peer_heap_bases = nullptr;

        /* Host staging buffer + MR for RDMA atomic AMO operations */
#if ISHMEMI_HAS_IBVERBS_HEADER
        ibv_mr *amo_staging_mr = nullptr;
#else
        void *amo_staging_mr = nullptr;
#endif
        void *amo_staging_buf = nullptr;

        /* GPU-accessible intermediate buffer for GPU-direct RDMA atomic results.
         * Allocated via ishmemi_usm_alloc_device, registered as ibv MR.
         * Each PE gets a small slot array so pure AMO can run concurrently. */
#if ISHMEMI_HAS_IBVERBS_HEADER
        ibv_mr *ibuf_mr = nullptr;
#else
        void *ibuf_mr = nullptr;
#endif
        void *ibuf_buf = nullptr;
        size_t ibuf_alloc_size = 0;

        /* ── bnxt_re DV resources for direct-doorbell mode (BNXT builds only) ── */
#if ISHMEMI_IBGDA_NIC_BNXT
        void *bnxt_dv_handle = nullptr;     /* dlopen handle for libbnxt_re.so */
        ishmemi_bnxt_dv_funcs bnxt_dv = {}; /* DV function pointer table */
        /* Per-PE bnxt DV resources */
        void **bnxt_scq_bufs = nullptr;    /* GPU-alloc CQ buffer per PE */
        void **bnxt_scq_handles = nullptr; /* cq_mem_alloc opaque handles */
        void **bnxt_scq_umems = nullptr;   /* CQ UMEM registration handles */
        void **bnxt_sq_bufs_dv = nullptr;  /* GPU-alloc SQ buffer per PE (DV path) */
        void **bnxt_sq_umems = nullptr;    /* SQ UMEM registration handles */
        void **bnxt_rq_bufs = nullptr;     /* GPU-alloc RQ buffer per PE */
        void **bnxt_rq_umems = nullptr;    /* RQ UMEM registration handles */
        void **bnxt_db_regions = nullptr;  /* bnxt_re_dv_db_region_attr* per PE */
        void **bnxt_rcq_bufs = nullptr;
        void **bnxt_rcq_handles = nullptr;
        void **bnxt_rcq_umems = nullptr;
        void **bnxt_scq_cqs = nullptr; /* ibv_cq* per PE (cast from void*) */
        void **bnxt_rcq_cqs = nullptr; /* ibv_cq* per PE (cast from void*) */
        void *bnxt_qp_mems = nullptr;  /* bnxt_re_dv_qp_mem_info array (opaque) */
        bool bnxt_dv_active = false;   /* true when bnxt DV QPs in use */
#endif                                 /* ISHMEMI_IBGDA_NIC_BNXT */
    };

    ishmemi_ibgda_state_t ishmemi_ibgda_state;

#if ISHMEMI_HAS_IBVERBS_HEADER
    static const char *ishmemi_ibgda_qp_state_name(enum ibv_qp_state st)
    {
        switch (st) {
            case IBV_QPS_RESET:
                return "RESET";
            case IBV_QPS_INIT:
                return "INIT";
            case IBV_QPS_RTR:
                return "RTR";
            case IBV_QPS_RTS:
                return "RTS";
            case IBV_QPS_SQD:
                return "SQD";
            case IBV_QPS_SQE:
                return "SQE";
            case IBV_QPS_ERR:
                return "ERR";
            default:
                return "UNKNOWN";
        }
    }

    /* Query host-side QP states and print suspicious entries.
     * - Always prints QPs in ERR state.
     * - If focus_qpn is set, also prints that specific QP.
     * - If include_non_rts is true, also prints non-RTS states (RTR/INIT/SQD/SQE/...). */
    static bool ishmemi_ibgda_report_qp_state_if_error(const char *reason, uint32_t focus_qpn,
                                                       bool include_non_rts)
    {
        static ibv_query_qp_fn pfn_ibv_query_qp = nullptr;
        static bool query_qp_resolve_attempted = false;

        if (!query_qp_resolve_attempted) {
            query_qp_resolve_attempted = true;
            if (ishmemi_ibgda_state.ibverbs_handle != nullptr) {
                pfn_ibv_query_qp = reinterpret_cast<ibv_query_qp_fn>(
                    dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_qp"));
            }
            if (pfn_ibv_query_qp == nullptr) {
                ISHMEM_WARN_MSG(
                    "IBGDA QP monitor: ibv_query_qp symbol not found, QP state query disabled\n");
                return false;
            }
        }
        if (pfn_ibv_query_qp == nullptr) {
            return false;
        }

        if ((ishmemi_ibgda_state.nic_qps == nullptr) || (ishmemi_n_pes <= 0)) {
            return false;
        }

        const size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        const uint32_t qpp =
            (ishmemi_ibgda_state.qps_per_pe == 0) ? 1u : ishmemi_ibgda_state.qps_per_pe;
        const size_t total_slots = n_pes * static_cast<size_t>(qpp);
        bool found_err = false;

        for (size_t slot = 0; slot < total_slots; ++slot) {
            ibv_qp *qp = ishmemi_ibgda_state.nic_qps[slot];
            if (qp == nullptr) {
                continue;
            }

            ibv_qp_attr attr = {};
            ibv_qp_init_attr init_attr = {};
            int qret = pfn_ibv_query_qp(qp, &attr, IBV_QP_STATE, &init_attr);
            if (qret != 0) {
                if ((focus_qpn != 0u) && (qp->qp_num == focus_qpn)) {
                    ISHMEM_WARN_MSG(
                        "IBGDA QP monitor (%s): query_qp failed qpn=0x%x ret=%d errno=%d (%s)\n",
                        reason, qp->qp_num, qret, errno, strerror(errno));
                }
                continue;
            }

            const bool is_err = (attr.qp_state == IBV_QPS_ERR);
            const bool is_focus = (focus_qpn != 0u) && (qp->qp_num == focus_qpn);
            const bool is_non_rts = (attr.qp_state != IBV_QPS_RTS);
            const bool should_print = is_err || is_focus || (include_non_rts && is_non_rts);
            if (!should_print) {
                continue;
            }

            if (is_err) {
                found_err = true;
            }

            ISHMEM_WARN_MSG(
                "IBGDA QP monitor (%s): slot=%zu pe=%zu qi=%zu qpn=0x%x state=%s(%d)%s\n", reason,
                slot, slot / qpp, slot % qpp, qp->qp_num,
                ishmemi_ibgda_qp_state_name(attr.qp_state), static_cast<int>(attr.qp_state),
                is_err ? " [QP_ERROR]" : "");
        }

        return found_err;
    }
#endif

    /* Per-PE round-robin counter for CPU-assisted multi-QP selection.
     * Uses simple increment (no atomic needed — proxy thread is single-threaded). */
    [[maybe_unused]] static uint32_t *ishmemi_ibgda_native_qp_rr_cnt = nullptr;

    /* Debug helper: validate L0 memory type of a USM pointer */

    bool ishmemi_ibgda_read_symlink(const char *path, char *out, size_t out_size)
    {
        if ((path == nullptr) || (out == nullptr) || (out_size < 2)) {
            return false;
        }
        int n = static_cast<int>(readlink(path, out, out_size - 1));
        if (n <= 0) {
            out[0] = '\0';
            return false;
        }
        out[n] = '\0';
        return true;
    }

    bool ishmemi_ibgda_extract_last_path_elem(const char *path, char *out, size_t out_size)
    {
        if ((path == nullptr) || (out == nullptr) || (out_size < 2)) {
            return false;
        }

        const char *slash = std::strrchr(path, '/');
        const char *base = (slash != nullptr) ? (slash + 1) : path;
        if (base[0] == '\0') {
            out[0] = '\0';
            return false;
        }

        std::snprintf(out, out_size, "%s", base);
        return true;
    }

    bool ishmemi_ibgda_read_nic_bdf(const char *ibdev_name, char *bdf_out, size_t bdf_out_size)
    {
        if ((ibdev_name == nullptr) || (bdf_out == nullptr) || (bdf_out_size < 2)) {
            return false;
        }

        char link_path[256] = {};
        char target[256] = {};
        std::snprintf(link_path, sizeof(link_path), "/sys/class/infiniband/%s/device", ibdev_name);
        if (!ishmemi_ibgda_read_symlink(link_path, target, sizeof(target))) {
            bdf_out[0] = '\0';
            return false;
        }

        if (!ishmemi_ibgda_extract_last_path_elem(target, bdf_out, bdf_out_size)) {
            bdf_out[0] = '\0';
            return false;
        }

        return true;
    }

    const char *ishmemi_ibgda_ze_mem_type_str(ze_memory_type_t mem_type)
    {
        switch (mem_type) {
            case ZE_MEMORY_TYPE_UNKNOWN:
                return "UNKNOWN";
            case ZE_MEMORY_TYPE_HOST:
                return "HOST";
            case ZE_MEMORY_TYPE_DEVICE:
                return "DEVICE";
            case ZE_MEMORY_TYPE_SHARED:
                return "SHARED";
            default:
                return "INVALID";
        }
    }

    [[maybe_unused]] static void ishmemi_ibgda_log_alloc_props(const char *what, size_t pe,
                                                               void *ptr, bool expect_device)
    {
        ze_memory_allocation_properties_t mem_props = {};
        mem_props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
        ze_device_handle_t alloc_dev = nullptr;
        ze_result_t zr = zeMemGetAllocProperties(ishmemi_ze_context, ptr, &mem_props, &alloc_dev);
        if (zr != ZE_RESULT_SUCCESS) {
            ISHMEM_WARN_MSG(
                "IBGDA DEVX NIC QP pe=%zu: %s alloc-props query failed "
                "(ze_ret=0x%x ptr=%p)\n",
                pe, what ? what : "buf", static_cast<unsigned>(zr), ptr);
            return;
        }

        const bool is_device = (mem_props.type == ZE_MEMORY_TYPE_DEVICE);
        ISHMEM_DEBUG_MSG("IBGDA DEVX NIC QP pe=%zu: %s ptr=%p alloc_type=%s(%u) alloc_dev=%p\n", pe,
                         what ? what : "buf", ptr, ishmemi_ibgda_ze_mem_type_str(mem_props.type),
                         static_cast<unsigned>(mem_props.type), static_cast<void *>(alloc_dev));

        if (expect_device && !is_device) {
            ISHMEM_WARN_MSG("IBGDA DEVX NIC QP pe=%zu: %s expected DEVICE memory but got %s\n", pe,
                            what ? what : "buf", ishmemi_ibgda_ze_mem_type_str(mem_props.type));
        }
    }

    void ishmemi_ibgda_reset_state()
    {
        ishmemi_ibgda_state.requested = false;
        ishmemi_ibgda_state.strict = false;
        ishmemi_ibgda_state.enabled = false;
        ishmemi_ibgda_state.direct_doorbell_requested = false;
        ishmemi_ibgda_state.direct_doorbell_explicit = false;
        ishmemi_ibgda_state.direct_doorbell_enabled = false;
        ishmemi_ibgda_state.has_ibverbs = false;
        ishmemi_ibgda_state.has_ib_devices = false;
        ishmemi_ibgda_state.has_mlx5dv = false;
        ishmemi_ibgda_state.has_devx_uar = false;
        ishmemi_ibgda_state.has_uar_export_dmabuf = false;
        ishmemi_ibgda_state.uar_mmio_mapped = false;
        ishmemi_ibgda_state.nic_vendor = ISHMEMI_NIC_VENDOR_UNKNOWN;
        ishmemi_ibgda_state.proxy_batch_size = 1;
        ishmemi_ibgda_state.nic_qp_depth = 0;
        ishmemi_ibgda_state.heap_lkey = 0;
        ishmemi_ibgda_state.ibverbs_handle = nullptr;
        ishmemi_ibgda_state.mlx5_handle = nullptr;
        ishmemi_ibgda_state.nic_ctx = nullptr;
        ishmemi_ibgda_state.mlx5_uar = nullptr;
        ishmemi_ibgda_state.mlx5_uar_addr = 0;
        ishmemi_ibgda_state.mlx5_uar_page_id = 0;
        ishmemi_ibgda_state.nic_ibdev_name[0] = '\0';
        ishmemi_ibgda_state.nic_bdf[0] = '\0';
        ishmemi_ibgda_state.gpu_bdf_hint[0] = '\0';
        ishmemi_ibgda_state.has_nic_qps = false;
        ishmemi_ibgda_state.has_provisioned_qps = false;
        ishmemi_ibgda_state.nic_pd = nullptr;
        ishmemi_ibgda_state.nic_cq = nullptr;
        ishmemi_ibgda_state.nic_qps = nullptr;

        ishmemi_ibgda_state.heap_mr = nullptr;
        ishmemi_ibgda_state.nic_devx_qps = nullptr;
        ishmemi_ibgda_state.nic_devx_uars = nullptr;
        ishmemi_ibgda_state.nic_sq_umems = nullptr;
        ishmemi_ibgda_state.nic_dbr_umems = nullptr;
        ishmemi_ibgda_state.nic_sq_bufs = nullptr;
        ishmemi_ibgda_state.nic_dbr_bufs = nullptr;
        ishmemi_ibgda_state.nic_uar_imports = nullptr;
        ishmemi_ibgda_state.nic_uar_ipc_ptrs = nullptr;
        ishmemi_ibgda_state.nic_qpns = nullptr;
        ishmemi_ibgda_state.devx_qp_mode = false;
        ishmemi_ibgda_state.nic_wq_counters = nullptr;
        ishmemi_ibgda_state.nic_wq_commit_counters = nullptr;
        ishmemi_ibgda_state.nic_wq_ready_counters = nullptr;
        ishmemi_ibgda_state.nic_wq_db_locks = nullptr;
        ishmemi_ibgda_state.qp_ctrl_block = nullptr;
        ishmemi_ibgda_state.qp_desc_block = nullptr;
        ishmemi_ibgda_state.qp_ctrl_bytes = 0;
        ishmemi_ibgda_state.nic_wq_done_counters = nullptr;
        ishmemi_ibgda_state.qp_rr_counters = nullptr;
        ishmemi_ibgda_state.nic_wq_slot_sequences = nullptr;
        ishmemi_ibgda_state.device_ctx = nullptr;
        ishmemi_ibgda_state.device_ctx_vram = nullptr;
        ishmemi_ibgda_state.peer_ctx = nullptr;
        ishmemi_ibgda_state.doorbell_records = nullptr;
        ishmemi_ibgda_state.tx_wq_heads = nullptr;
        ishmemi_ibgda_state.tx_wq_tails = nullptr;
        ishmemi_ibgda_state.tx_wq_storage = nullptr;
        ishmemi_ibgda_state.tx_wq_storage_bytes = 0;
        ishmemi_ibgda_state.igub_handle = nullptr;
        ishmemi_ibgda_state.igub_ctx = nullptr;
        ishmemi_ibgda_state.igub_qp_ctx = nullptr;
        ishmemi_ibgda_state.stats_fast_path_hit.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_queue_full_fallback.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_proxy_staged_processed.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_attempts.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_success.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_fail_symbol.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_fail_ctx.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_fail_qp.store(0, std::memory_order_relaxed);
        ishmemi_ibgda_state.stats_igub_fail_uar.store(0, std::memory_order_relaxed);
    }

    void ishmemi_ibgda_free_direct_resources()
    {
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.tx_wq_storage);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.tx_wq_tails);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.tx_wq_heads);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.doorbell_records);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.nic_wq_commit_counters);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.nic_wq_ready_counters);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.nic_wq_db_locks);
        /* nic_wq_counters / nic_wq_done_counters / qp_rr_counters alias into this block */
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.qp_ctrl_block);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.qp_desc_block);
        ishmemi_ibgda_state.nic_wq_counters = nullptr;
        ishmemi_ibgda_state.nic_wq_done_counters = nullptr;
        ishmemi_ibgda_state.qp_rr_counters = nullptr;
        ishmemi_ibgda_state.qp_ctrl_bytes = 0;
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.nic_wq_slot_sequences);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.peer_ctx);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.device_ctx_vram);
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.device_ctx);
        delete[] ishmemi_ibgda_state.peer_heap_bases;
        ishmemi_ibgda_state.peer_heap_bases = nullptr;
        ishmemi_ibgda_state.tx_wq_storage_bytes = 0;
    }

    /*
     * GPU-side memory fill via Level Zero immediate command list.
     * Used to zero-initialize device (VRAM) buffers that are not CPU-accessible.
     */
    static bool ibgda_gpu_memcpy(void *dst, const void *src, size_t size)
    {
        ze_command_queue_desc_t cq_desc = {};
        cq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        cq_desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        ze_command_list_handle_t cl = nullptr;
        ze_result_t rc =
            zeCommandListCreateImmediate(ishmemi_ze_context, ishmemi_gpu_device, &cq_desc, &cl);
        if (rc != ZE_RESULT_SUCCESS || !cl) {
            ISHMEM_WARN_MSG("ibgda_gpu_memcpy: zeCommandListCreateImmediate failed: 0x%x\n", rc);
            return false;
        }
        rc = zeCommandListAppendMemoryCopy(cl, dst, src, size, nullptr, 0, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            ISHMEM_WARN_MSG("ibgda_gpu_memcpy: zeCommandListAppendMemoryCopy failed: 0x%x\n", rc);
        }
        zeCommandListDestroy(cl);
        return rc == ZE_RESULT_SUCCESS;
    }

    static void ibgda_gpu_memfill(void *dev_ptr, uint8_t val, size_t size)
    {
        ze_command_queue_desc_t cq_desc = {};
        cq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        cq_desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        ze_command_list_handle_t cl = nullptr;
        ze_result_t rc =
            zeCommandListCreateImmediate(ishmemi_ze_context, ishmemi_gpu_device, &cq_desc, &cl);
        if (rc != ZE_RESULT_SUCCESS || !cl) {
            ISHMEM_WARN_MSG("ibgda_gpu_memfill: zeCommandListCreateImmediate failed: 0x%x\n", rc);
            return;
        }
        uint8_t pattern = val;
        rc = zeCommandListAppendMemoryFill(cl, dev_ptr, &pattern, 1, size, nullptr, 0, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            ISHMEM_WARN_MSG("ibgda_gpu_memfill: zeCommandListAppendMemoryFill failed: 0x%x\n", rc);
        }
        zeCommandListDestroy(cl);
    }

    /* Snapshot the peer contexts into the VRAM descriptor array.  Called once all
     * QP addresses are final, since quiet() reads only this copy afterwards. */
    [[maybe_unused]] static void ishmemi_ibgda_publish_qp_descs()
    {
        if ((ishmemi_ibgda_state.qp_desc_block == nullptr) ||
            (ishmemi_ibgda_state.peer_ctx == nullptr) || (ishmemi_n_pes <= 0)) {
            return;
        }
        const uint32_t qps_per_pe =
            (ishmemi_ibgda_state.qps_per_pe == 0) ? 1u : ishmemi_ibgda_state.qps_per_pe;
        const size_t total_qp_slots = static_cast<size_t>(ishmemi_n_pes) * qps_per_pe;

        auto *staging = new (std::nothrow) ishmemi_ibgda_qp_desc_t[total_qp_slots];
        if (staging == nullptr) return;

        for (size_t slot = 0; slot < total_qp_slots; ++slot) {
            const ishmemi_ibgda_peer_context_t &peer = ishmemi_ibgda_state.peer_ctx[slot];
            ishmemi_ibgda_qp_desc_t &d = staging[slot];
            d.nic_wq_base_addr = peer.nic_wq_base_addr;
            d.nic_wq_ready_addr = peer.nic_wq_ready_addr;
            d.remote_vaddr = peer.remote_vaddr;
            d.nic_wq_slots = peer.nic_wq_slots;
            d.sq_num = peer.sq_num;
            d.rkey_be = peer.rkey_be;
            d.lkey_be = peer.lkey_be;
            d.nic_cq_buf = peer.nic_cq_buf;
            d.nic_db_record_addr = peer.nic_db_record_addr;
            d.nic_uar_addr = peer.nic_uar_addr;
            d.nic_wq_commit_addr = peer.nic_wq_commit_addr;
            d.ibuf_lkey_be = peer.ibuf_lkey_be;
            d.pad = 0;
        }

        const size_t bytes = total_qp_slots * sizeof(ishmemi_ibgda_qp_desc_t);
        ze_memory_allocation_properties_t mem_props = {
            .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
            .pNext = nullptr,
            .type = ZE_MEMORY_TYPE_UNKNOWN,
            .id = 0,
            .pageSize = 0};
        ze_device_handle_t tmp_dev = nullptr;
        zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.qp_desc_block, &mem_props,
                                &tmp_dev);
        if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
            ibgda_gpu_memcpy(ishmemi_ibgda_state.qp_desc_block, staging, bytes);
        } else {
            ::memcpy(ishmemi_ibgda_state.qp_desc_block, staging, bytes);
        }
        delete[] staging;
    }

    int ishmemi_ibgda_init_direct_resources()
    {
        int ret = 0;
        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
        size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);
        uint32_t tx_wq_stride_bytes = std::max<uint32_t>(
            ISHMEMI_IBGDA_TX_WQ_STRIDE_BYTES, static_cast<uint32_t>(sizeof(ishmemi_ibgda_wqe_t)));
        size_t per_pe_wq_bytes =
            static_cast<size_t>(tx_wq_stride_bytes) * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE;
        const size_t sequence_count =
            total_qp_slots * static_cast<size_t>(ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);

        if ((ishmemi_n_pes <= 0) || (per_pe_wq_bytes == 0) ||
            (total_qp_slots > (std::numeric_limits<size_t>::max() / per_pe_wq_bytes))) {
            return -1;
        }

        ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.device_ctx,
                                     sizeof(ishmemi_ibgda_device_context_t));
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);
        /* USM allocation runs no constructor: construct in place, so every field starts at its
         * default (sq_counter_start 0, nic_vendor unknown, ...) and no field is left
         * uninitialized. */
        new (ishmemi_ibgda_state.device_ctx) ishmemi_ibgda_device_context_t{};

        ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.peer_ctx,
                                     total_qp_slots * sizeof(ishmemi_ibgda_peer_context_t));
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.doorbell_records,
                                     total_qp_slots * sizeof(uint64_t));
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.tx_wq_heads,
                                     total_qp_slots * sizeof(uint32_t));
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        /* tx_wq_tails: Only CAS'd/written by GPU threads (to claim staging WQ slots).
         * The proxy does NOT read tx_wq_tails (it uses doorbell_record instead).
         * Placing in VRAM avoids PCIe round-trip for every CAS (~500-800ns per NBI),
         * which is the primary cause of elevated latency in CPU-assisted mode. */
        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.tx_wq_tails,
                                       total_qp_slots * sizeof(uint32_t));
        if (ret != 0) {
            ISHMEM_WARN_MSG("IBGDA: VRAM alloc for tx_wq_tails failed, falling back to host\n");
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.tx_wq_tails,
                                         total_qp_slots * sizeof(uint32_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        /* Allocate the GPU-side QP control counters as one contiguous VRAM block:
         *   uint64_t [0 .. slots)        claimed SQ producer index (fetch_add to claim a slot)
         *   then, as uint32_t:
         *            [0 .. slots)        quiesced SQ producer index (published by quiet/AMO)
         *            [slots .. +n_pes)   per-PE round-robin QP selector
         *   then, as uint64_t from ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET (8-byte aligned):
         *            get_head, then get_tail, slots each: PCIe flush tracking of GETs
         *            (see ishmemi_ibgda_device_get_head_ptr)
         * A single base pointer keeps the device context hot fields in one cache
         * line.  VRAM (not host USM) is essential: a PCIe atomic per WQE post costs
         * ~1-3us instead of ~20ns, which halves RDMA READ pipelining and bandwidth. */
        ishmemi_ibgda_state.qp_ctrl_bytes =
            ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET(total_qp_slots, n_pes) +
            2u * total_qp_slots * sizeof(uint64_t);
        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.qp_ctrl_block,
                                       ishmemi_ibgda_state.qp_ctrl_bytes);
        if (ret != 0) {
            /* Fallback to host memory if device allocation fails */
            ISHMEM_WARN_MSG("IBGDA: VRAM alloc for qp_ctrl_block failed, falling back to host\n");
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.qp_ctrl_block,
                                         ishmemi_ibgda_state.qp_ctrl_bytes);
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);
        ishmemi_ibgda_state.nic_wq_counters = ishmemi_ibgda_state.qp_ctrl_block;
        ishmemi_ibgda_state.nic_wq_done_counters =
            reinterpret_cast<uint32_t *>(ishmemi_ibgda_state.qp_ctrl_block + total_qp_slots);
        ishmemi_ibgda_state.qp_rr_counters =
            ishmemi_ibgda_state.nic_wq_done_counters + total_qp_slots;

        /* Per-QP address mirror used by quiet()/fence(); see ishmemi_ibgda_qp_desc_t. */
        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.qp_desc_block,
                                       total_qp_slots * sizeof(ishmemi_ibgda_qp_desc_t));
        if (ret != 0) {
            ISHMEM_WARN_MSG("IBGDA: VRAM alloc for qp_desc_block failed, falling back to host\n");
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.qp_desc_block,
                                         total_qp_slots * sizeof(ishmemi_ibgda_qp_desc_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);
        /* Zeroed until published: a zero nic_wq_base_addr makes quiet skip the slot. */
        {
            ze_memory_allocation_properties_t desc_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t desc_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.qp_desc_block,
                                    &desc_props, &desc_dev);
            const size_t desc_bytes = total_qp_slots * sizeof(ishmemi_ibgda_qp_desc_t);
            if (desc_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.qp_desc_block, 0, desc_bytes);
            } else {
                ::memset(ishmemi_ibgda_state.qp_desc_block, 0, desc_bytes);
            }
        }

        /* Ordered commit counters: tracks how many WQEs have been fully written,
         * used by the blocking path to serialize doorbell rings and prevent the
         * NIC from processing partially-written WQEs from concurrent threads. */
        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.nic_wq_commit_counters,
                                       total_qp_slots * sizeof(uint64_t));
        if (ret != 0) {
            ISHMEM_WARN_MSG(
                "IBGDA: VRAM alloc for nic_wq_commit_counters failed, falling back to host\n");
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.nic_wq_commit_counters,
                                         total_qp_slots * sizeof(uint64_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        /* Ready producer index: highest WQE idx+1 with UC stores flushed to PCIe.
         * Eliminates O(N) ctrl-word scan in quiet/fence — quiet reads this O(1). */
        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.nic_wq_ready_counters,
                                       total_qp_slots * sizeof(uint32_t));
        if (ret != 0) {
            ISHMEM_WARN_MSG(
                "IBGDA: VRAM alloc for nic_wq_ready_counters failed, falling back to host\n");
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.nic_wq_ready_counters,
                                         total_qp_slots * sizeof(uint32_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.nic_wq_db_locks,
                                       total_qp_slots * sizeof(uint32_t));
        if (ret != 0) {
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.nic_wq_db_locks,
                                         total_qp_slots * sizeof(uint32_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        ret = ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.nic_wq_slot_sequences,
                                       sequence_count * sizeof(uint32_t));
        if (ret != 0) {
            ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.nic_wq_slot_sequences,
                                         sequence_count * sizeof(uint32_t));
        }
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        /* Allocate per-PE remote heap base array for RDMA address translation */
        ishmemi_ibgda_state.peer_heap_bases = new (std::nothrow) uint64_t[n_pes]{};
        if (ishmemi_ibgda_state.peer_heap_bases == nullptr) {
            goto fn_fail;
        }

        ishmemi_ibgda_state.tx_wq_storage_bytes = total_qp_slots * per_pe_wq_bytes;
        ret = ishmemi_usm_alloc_host((void **) &ishmemi_ibgda_state.tx_wq_storage,
                                     ishmemi_ibgda_state.tx_wq_storage_bytes);
        ISHMEMI_CHECK_RESULT(ret, 0, fn_fail);

        ::memset(ishmemi_ibgda_state.peer_ctx, 0,
                 total_qp_slots * sizeof(ishmemi_ibgda_peer_context_t));
        ::memset(ishmemi_ibgda_state.doorbell_records, 0, total_qp_slots * sizeof(uint64_t));
        ::memset(ishmemi_ibgda_state.tx_wq_heads, 0, total_qp_slots * sizeof(uint32_t));
        /* Zero-fill tx_wq_tails: use GPU fill for VRAM, CPU memset for host fallback */
        {
            ze_memory_allocation_properties_t mem_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t tmp_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.tx_wq_tails, &mem_props,
                                    &tmp_dev);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.tx_wq_tails, 0,
                                  total_qp_slots * sizeof(uint32_t));
            } else {
                ::memset(ishmemi_ibgda_state.tx_wq_tails, 0, total_qp_slots * sizeof(uint32_t));
            }
        }
        /* Zero-fill WQE counters: use GPU fill for VRAM, CPU memset for host fallback */
        {
            ze_memory_allocation_properties_t mem_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t tmp_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.nic_wq_counters,
                                    &mem_props, &tmp_dev);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.nic_wq_counters, 0,
                                  ishmemi_ibgda_state.qp_ctrl_bytes);
            } else {
                ::memset(ishmemi_ibgda_state.nic_wq_counters, 0, ishmemi_ibgda_state.qp_ctrl_bytes);
            }
        }
        /* Zero-fill commit counters (same pattern as WQE counters) */
        {
            ze_memory_allocation_properties_t mem_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t tmp_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.nic_wq_commit_counters,
                                    &mem_props, &tmp_dev);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.nic_wq_commit_counters, 0,
                                  total_qp_slots * sizeof(uint64_t));
            } else {
                ::memset(ishmemi_ibgda_state.nic_wq_commit_counters, 0,
                         total_qp_slots * sizeof(uint64_t));
            }
        }
        /* Zero-fill ready counters */
        {
            ze_memory_allocation_properties_t mem_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t tmp_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.nic_wq_ready_counters,
                                    &mem_props, &tmp_dev);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.nic_wq_ready_counters, 0,
                                  total_qp_slots * sizeof(uint32_t));
            } else {
                ::memset(ishmemi_ibgda_state.nic_wq_ready_counters, 0,
                         total_qp_slots * sizeof(uint32_t));
            }
        }
        {
            ze_memory_allocation_properties_t mem_props = {
                .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
                .pNext = nullptr,
                .type = ZE_MEMORY_TYPE_UNKNOWN,
                .id = 0,
                .pageSize = 0};
            ze_device_handle_t tmp_dev = nullptr;
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.nic_wq_db_locks,
                                    &mem_props, &tmp_dev);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.nic_wq_db_locks, 0,
                                  total_qp_slots * sizeof(uint32_t));
            } else {
                ::memset(ishmemi_ibgda_state.nic_wq_db_locks, 0, total_qp_slots * sizeof(uint32_t));
            }
            zeMemGetAllocProperties(ishmemi_ze_context, ishmemi_ibgda_state.nic_wq_slot_sequences,
                                    &mem_props, &tmp_dev);
            const size_t sequence_count =
                total_qp_slots * static_cast<size_t>(ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);
            if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
                ibgda_gpu_memfill(ishmemi_ibgda_state.nic_wq_slot_sequences, 0,
                                  sequence_count * sizeof(uint32_t));
            } else {
                ::memset(ishmemi_ibgda_state.nic_wq_slot_sequences, 0,
                         sequence_count * sizeof(uint32_t));
            }
        }
        ::memset(ishmemi_ibgda_state.tx_wq_storage, 0, ishmemi_ibgda_state.tx_wq_storage_bytes);

        /* Testing only: start the SQ counters at ISHMEM_IBGDA_DEBUG_COUNTER_START (claimed at the
         * value, the 32-bit counters at its low 32 bits).  Its low 16 bits must be 0, as the NIC
         * expects the first WQE in SQ slot 0 with WQE counter 0. */
        if (ishmemi_params.IBGDA_DEBUG_COUNTER_START != 0) {
            const uint64_t start = static_cast<uint64_t>(ishmemi_params.IBGDA_DEBUG_COUNTER_START);
            if ((start & 0xFFFFu) != 0) {
                ISHMEM_ERROR_MSG(
                    "ISHMEM_IBGDA_DEBUG_COUNTER_START (%llu) must be a multiple of "
                    "65536\n",
                    static_cast<unsigned long long>(start));
                goto fn_fail;
            }
            std::vector<uint64_t> claimed(total_qp_slots, start);
            std::vector<uint32_t> low(total_qp_slots, static_cast<uint32_t>(start));
            std::vector<uint64_t> commit(total_qp_slots, static_cast<uint32_t>(start));
            if (!ibgda_gpu_memcpy(ishmemi_ibgda_state.nic_wq_counters, claimed.data(),
                                  total_qp_slots * sizeof(uint64_t)) ||
                !ibgda_gpu_memcpy(ishmemi_ibgda_state.nic_wq_done_counters, low.data(),
                                  total_qp_slots * sizeof(uint32_t)) ||
                !ibgda_gpu_memcpy(ishmemi_ibgda_state.nic_wq_commit_counters, commit.data(),
                                  total_qp_slots * sizeof(uint64_t)) ||
                !ibgda_gpu_memcpy(ishmemi_ibgda_state.nic_wq_ready_counters, low.data(),
                                  total_qp_slots * sizeof(uint32_t)) ||
                !ibgda_gpu_memcpy(reinterpret_cast<uint8_t *>(ishmemi_ibgda_state.qp_ctrl_block) +
                                      ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET(total_qp_slots, n_pes),
                                  claimed.data(), total_qp_slots * sizeof(uint64_t)) ||
                !ibgda_gpu_memcpy(reinterpret_cast<uint8_t *>(ishmemi_ibgda_state.qp_ctrl_block) +
                                      ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET(total_qp_slots, n_pes) +
                                      total_qp_slots * sizeof(uint64_t),
                                  claimed.data(), total_qp_slots * sizeof(uint64_t))) {
                goto fn_fail;
            }
            ishmemi_ibgda_state.device_ctx->sq_counter_start = start;
            ISHMEM_WARN_MSG("IBGDA: SQ counters start at %llu (ISHMEM_IBGDA_DEBUG_COUNTER_START)\n",
                            static_cast<unsigned long long>(start));
        }

        for (size_t slot = 0; slot < total_qp_slots; ++slot) {
            uint8_t *wq_base = ishmemi_ibgda_state.tx_wq_storage + (slot * per_pe_wq_bytes);
            ishmemi_ibgda_state.peer_ctx[slot].doorbell_record_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.doorbell_records[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].tx_wq_base_addr =
                reinterpret_cast<uintptr_t>(wq_base);
            ishmemi_ibgda_state.peer_ctx[slot].tx_wq_head_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.tx_wq_heads[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].tx_wq_tail_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.tx_wq_tails[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].tx_wq_slots = ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE;
        }

        ishmemi_ibgda_state.device_ctx->version = ISHMEMI_IBGDA_DEVICE_CTX_VERSION;
        ishmemi_ibgda_state.device_ctx->n_pes = static_cast<uint32_t>(n_pes);
        ishmemi_ibgda_state.device_ctx->num_qps_per_pe = qps_per_pe;
        ishmemi_ibgda_state.device_ctx->db_batch_size = ishmemi_ibgda_state.db_batch_size;
        ishmemi_ibgda_state.device_ctx->tx_wq_stride_bytes = tx_wq_stride_bytes;
        ishmemi_ibgda_state.device_ctx->flags =
            ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY | ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE;
        ishmemi_ibgda_state.device_ctx->peers = ishmemi_ibgda_state.peer_ctx;
        ishmemi_ibgda_state.device_ctx->qp_ctrl_base =
            reinterpret_cast<uintptr_t>(ishmemi_ibgda_state.qp_ctrl_block);
        ishmemi_ibgda_state.device_ctx->qp_desc_base =
            reinterpret_cast<uintptr_t>(ishmemi_ibgda_state.qp_desc_block);
        /* Local heap base for GPU-side remote address translation (local_ptr → offset → remote VA)
         */
        ishmemi_ibgda_state.device_ctx->heap_base = reinterpret_cast<uintptr_t>(ishmemi_heap_base);
        /* Publish NIC vendor to GPU for runtime WQE format dispatch */
        switch (ishmemi_ibgda_state.nic_vendor) {
            case ISHMEMI_NIC_VENDOR_MLX5:
                ishmemi_ibgda_state.device_ctx->nic_vendor = ISHMEMI_IBGDA_NIC_VENDOR_MLX5;
                break;
            case ISHMEMI_NIC_VENDOR_BNXT:
                ishmemi_ibgda_state.device_ctx->nic_vendor = ISHMEMI_IBGDA_NIC_VENDOR_BNXT;
                break;
            default:
                ishmemi_ibgda_state.device_ctx->nic_vendor = ISHMEMI_IBGDA_NIC_VENDOR_UNKNOWN;
                break;
        }

        return 0;

    fn_fail:
        ishmemi_ibgda_free_direct_resources();
        return -1;
    }

/*
 * Exchange layout for QP provisioning.
 * Each PE broadcasts one entry; all PEs collect the full table.
 */
#pragma pack(push, 1)
    struct ishmemi_ibgda_qp_info_t {
        uint32_t qpn;       /* DEVX / main QP number */
        uint32_t proxy_qpn; /* CPU proxy QP number (used by host proxy thread) */
        uint32_t rkey;      /* Remote MR rkey (allows peers to RDMA WRITE/READ to our heap) */
        uint64_t heap_base; /* Address the PE's heap MR is registered at (see heap_iova) */
        uint8_t port;       /* IB port number */
        uint8_t gid[16];    /* RoCE v2 GID (128-bit); zero on InfiniBand */
        uint16_t lid;       /* port LID, which InfiniBand routes on (unused on RoCE) */
    };
#pragma pack(pop)

#if ISHMEMI_HAS_IBVERBS_HEADER
    /* The address the heap MR is registered at, which is what remote RDMA addresses must be
     * relative to: the heap VA for the DMA-BUF MR, the mmap alias for the fallback MR (its
     * mr->addr holds the DMA-BUF offset in the first case, not the iova) */
    static inline uint64_t ishmemi_ibgda_heap_iova()
    {
        const ibv_mr *mr = ishmemi_ibgda_state.heap_mr;
        if (mr != nullptr && ishmemi_mmap_heap_base != nullptr &&
            mr->addr == static_cast<void *>(ishmemi_mmap_heap_base))
            return reinterpret_cast<uint64_t>(ishmemi_mmap_heap_base);
        return reinterpret_cast<uint64_t>(ishmemi_heap_base);
    }
#endif

#if ISHMEMI_HAS_IBVERBS_HEADER
    /* Host-initiated RMA channel, defined with the native AMO helpers below */
    static void ishmemi_ibgda_host_chan_setup(const ishmemi_ibgda_qp_info_t *peer_info,
                                              const ibv_port_attr &port_attr, int gid_index,
                                              const ibv_device_attr &dev_attr, uint8_t ib_port,
                                              bool local_ok);
    static void ishmemi_ibgda_host_chan_destroy();
#endif

    /* Forward declarations for UAR mapping helpers defined later in this file */
    [[maybe_unused]] static int get_nic_bar0_phys(const char *pci_bdf, uint64_t *phys_addr,
                                                  uint64_t *bar_size);
#if ISHMEM_HAS_XE_DRM
    static uintptr_t map_uar_to_gpu_va_xe(uint64_t uar_phys, uint64_t uar_size);
    static uintptr_t map_uar_to_gpu_va_igub(uint64_t uar_phys, uint64_t uar_size,
                                            const char *nic_bdf, uint64_t bar0_phys);
    static uintptr_t map_uar_to_gpu_va_rdma_core(mlx5dv_devx_uar *uar);
#endif

    bool ishmemi_ibgda_provision_qps_impl()
    {
#if !ISHMEMI_HAS_IBVERBS_HEADER
        return false;
#else
        /* Accept both DEVX mode (nic_devx_qps) and ibverbs mode (nic_qps) */
        if (!ishmemi_ibgda_state.has_nic_qps) {
            return false;
        }
        if (!ishmemi_ibgda_state.devx_qp_mode && (ishmemi_ibgda_state.nic_qps == nullptr)) {
            return false;
        }
        if (ishmemi_ibgda_state.devx_qp_mode && (ishmemi_ibgda_state.nic_devx_qps == nullptr)) {
            return false;
        }

        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        int my_pe = ishmemi_my_pe;
        uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
        size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);
        ibv_context *ctx = ishmemi_ibgda_state.nic_ctx;

        auto pfn_ibv_reg_mr = reinterpret_cast<ibv_reg_mr_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_reg_mr"));
        auto pfn_ibv_reg_dmabuf_mr = reinterpret_cast<ibv_reg_dmabuf_mr_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_reg_dmabuf_mr"));
        auto pfn_ibv_modify_qp = reinterpret_cast<ibv_modify_qp_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_modify_qp"));
        auto pfn_ibv_query_port = reinterpret_cast<ibv_query_port_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_port"));
        auto pfn_ibv_query_gid = reinterpret_cast<ibv_query_gid_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_gid"));
        auto pfn_ibv_create_ah = reinterpret_cast<ibv_create_ah_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_create_ah"));
        auto pfn_ibv_destroy_ah = reinterpret_cast<ibv_destroy_ah_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_destroy_ah"));
        auto pfn_ibv_query_device = reinterpret_cast<ibv_query_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_device"));
        /* mlx5dv_init_obj — needed for AH→AV extraction in DEVX INIT2RTR */
        auto pfn_mlx5dv_init_obj = reinterpret_cast<mlx5dv_init_obj_fn>(
            ishmemi_ibgda_state.mlx5_handle
                ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_init_obj")
                : nullptr);
        /* DEVX modify — only needed when devx_qp_mode == true */
        auto pfn_devx_obj_modify = reinterpret_cast<mlx5dv_devx_obj_modify_fn>(
            ishmemi_ibgda_state.mlx5_handle
                ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_obj_modify")
                : nullptr);

        if ((pfn_ibv_reg_mr == nullptr) || (pfn_ibv_query_port == nullptr) ||
            (pfn_ibv_query_gid == nullptr)) {
            ISHMEM_WARN_MSG("IBGDA provision: missing ibverbs symbol(s)\n");
            return false;
        }
        if (!ishmemi_ibgda_state.devx_qp_mode && (pfn_ibv_modify_qp == nullptr)) {
            ISHMEM_WARN_MSG("IBGDA provision: ibv_modify_qp unavailable (ibverbs mode)\n");
            return false;
        }
        if (ishmemi_ibgda_state.devx_qp_mode && (pfn_devx_obj_modify == nullptr)) {
            ISHMEM_WARN_MSG("IBGDA provision: mlx5dv_devx_obj_modify unavailable (DEVX mode)\n");
            return false;
        }

        /* ------------------------------------------------------------------ */
        /* Query device attributes early — needed for MR flags + QP params.   */
        /* ------------------------------------------------------------------ */
        ibv_device_attr dev_attr = {};
        if (pfn_ibv_query_device != nullptr) {
            pfn_ibv_query_device(ctx, &dev_attr);
        }
        ISHMEM_DEBUG_MSG("IBGDA provision: max_qp_rd_atom=%d atomic_cap=%d\n",
                         dev_attr.max_qp_rd_atom, dev_attr.atomic_cap);

        /* ------------------------------------------------------------------ */
        /* Step A: Register symmetric heap as an RDMA MR.                     */
        /*   Single DMA-BUF path via ishmemi_usm_get_dmabuf_fd. */
        /*   Fallback to mmap/heap only if DMA-BUF is truly unavailable.      */
        /* ------------------------------------------------------------------ */
        int mr_access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                        IBV_ACCESS_REMOTE_ATOMIC;
        /* Enable PCIe relaxed ordering for better write throughput on mlx5 */
        if (dev_attr.atomic_cap != IBV_ATOMIC_NONE) {
            ISHMEM_DEBUG_MSG("IBGDA provision: device supports atomics (cap=%d)\n",
                             dev_attr.atomic_cap);
        }
        mr_access |= IBV_ACCESS_RELAXED_ORDERING;
        ISHMEM_DEBUG_MSG("IBGDA provision: enabling IBV_ACCESS_RELAXED_ORDERING\n");
        /* mr_access_no_ro: same flags without RELAXED_ORDERING, used as fallback
         * for NICs (e.g. bnxt_re) that do not support the mlx5-specific flag. */
        const int mr_access_no_ro = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                    IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;

        /* Primary path: DMA-BUF MR */
        if ((ishmemi_ibgda_state.heap_mr == nullptr) && (pfn_ibv_reg_dmabuf_mr != nullptr) &&
            (ishmemi_heap_base != nullptr) && (ishmemi_heap_length > 0)) {
            int dmabuf_fd = -1;
            int dma_ret = ishmemi_usm_get_dmabuf_fd(ishmemi_heap_base, &dmabuf_fd);
            if (dma_ret == 0 && dmabuf_fd >= 0) {
                ishmemi_ibgda_state.heap_mr =
                    pfn_ibv_reg_dmabuf_mr(ishmemi_ibgda_state.nic_pd, 0, /* offset within DMA-BUF */
                                          ishmemi_heap_length,           /* length */
                                          (uint64_t) ishmemi_heap_base, /* iova (GPU VA for RDMA) */
                                          dmabuf_fd, mr_access);
                /* Retry without RELAXED_ORDERING if the first attempt failed.
                 * bnxt_re and other non-mlx5 drivers may reject this flag. */
                if (ishmemi_ibgda_state.heap_mr == nullptr && mr_access != mr_access_no_ro) {
                    ISHMEM_DEBUG_MSG(
                        "IBGDA provision: ibv_reg_dmabuf_mr failed with RELAXED_ORDERING "
                        "(errno=%d); retrying without\n",
                        errno);
                    ishmemi_ibgda_state.heap_mr = pfn_ibv_reg_dmabuf_mr(
                        ishmemi_ibgda_state.nic_pd, 0, ishmemi_heap_length,
                        (uint64_t) ishmemi_heap_base, dmabuf_fd, mr_access_no_ro);
                    if (ishmemi_ibgda_state.heap_mr != nullptr) {
                        mr_access = mr_access_no_ro; /* remember effective flags */
                    }
                }
                if (ishmemi_ibgda_state.heap_mr != nullptr) {
                    ISHMEM_DEBUG_MSG(
                        "IBGDA provision: ibv_reg_dmabuf_mr succeeded "
                        "(heap=%p len=%zu fd=%d lkey=0x%x rkey=0x%x vendor=%s)\n",
                        ishmemi_heap_base, ishmemi_heap_length, dmabuf_fd,
                        ishmemi_ibgda_state.heap_mr->lkey, ishmemi_ibgda_state.heap_mr->rkey,
                        ishmemi_ibgda_vendor_name(ishmemi_ibgda_state.nic_vendor));
                } else {
                    ISHMEM_WARN_MSG(
                        "IBGDA provision: ibv_reg_dmabuf_mr failed (errno=%d %s fd=%d vendor=%s)\n",
                        errno, strerror(errno), dmabuf_fd,
                        ishmemi_ibgda_vendor_name(ishmemi_ibgda_state.nic_vendor));
                }
                /* dmabuf_fd belongs to Level Zero; see ishmemi_usm_get_dmabuf_fd */
            } else {
                ISHMEM_WARN_MSG(
                    "IBGDA provision: DMA-BUF export failed for heap (ret=%d fd=%d vendor=%s). "
                    "Ensure heap was allocated with DMA-BUF export flag.\n",
                    dma_ret, dmabuf_fd, ishmemi_ibgda_vendor_name(ishmemi_ibgda_state.nic_vendor));
            }
        }

        /* Fallback: ibv_reg_mr with mmap host alias (device memory via mmap) */
        if ((ishmemi_ibgda_state.heap_mr == nullptr) && (ishmemi_mmap_heap_base != nullptr)) {
            ishmemi_ibgda_state.heap_mr = pfn_ibv_reg_mr(
                ishmemi_ibgda_state.nic_pd, ishmemi_mmap_heap_base, ishmemi_heap_length, mr_access);
            /* Retry without RELAXED_ORDERING */
            if (ishmemi_ibgda_state.heap_mr == nullptr && mr_access != mr_access_no_ro) {
                ishmemi_ibgda_state.heap_mr =
                    pfn_ibv_reg_mr(ishmemi_ibgda_state.nic_pd, ishmemi_mmap_heap_base,
                                   ishmemi_heap_length, mr_access_no_ro);
                if (ishmemi_ibgda_state.heap_mr != nullptr) {
                    mr_access = mr_access_no_ro;
                }
            }
            if (ishmemi_ibgda_state.heap_mr != nullptr) {
                ISHMEM_DEBUG_MSG(
                    "IBGDA provision: ibv_reg_mr(mmap) succeeded "
                    "(mmap=%p len=%zu)\n",
                    ishmemi_mmap_heap_base, ishmemi_heap_length);
            }
        }

        /* Last resort: ibv_reg_mr with heap VA (host-allocated heaps only) */
        if (ishmemi_ibgda_state.heap_mr == nullptr) {
            ishmemi_ibgda_state.heap_mr = pfn_ibv_reg_mr(
                ishmemi_ibgda_state.nic_pd, ishmemi_heap_base, ishmemi_heap_length, mr_access);
            /* Retry without RELAXED_ORDERING */
            if (ishmemi_ibgda_state.heap_mr == nullptr && mr_access != mr_access_no_ro) {
                ishmemi_ibgda_state.heap_mr =
                    pfn_ibv_reg_mr(ishmemi_ibgda_state.nic_pd, ishmemi_heap_base,
                                   ishmemi_heap_length, mr_access_no_ro);
            }
            if (ishmemi_ibgda_state.heap_mr == nullptr) {
                ISHMEM_WARN_MSG(
                    "IBGDA provision: ibv_reg_mr failed — all paths exhausted "
                    "(heap=%p mmap=%p len=%zu errno=%d %s)\n",
                    ishmemi_heap_base, ishmemi_mmap_heap_base, ishmemi_heap_length, errno,
                    strerror(errno));
                return false;
            }
        }

        uint32_t my_lkey = ishmemi_ibgda_state.heap_mr->lkey;
        uint32_t my_rkey = ishmemi_ibgda_state.heap_mr->rkey;
        ishmemi_ibgda_state.heap_lkey = my_lkey; /* cache for hot-path */

        /* Allocate host staging buffer for RDMA atomic AMO operations.
         * 64 bytes, 64-byte aligned, registered as MR for local DMA access.
         * The proxy thread uses this to stage atomic results from ibv_post_send. */
        if (ishmemi_ibgda_state.amo_staging_buf == nullptr) {
            ishmemi_ibgda_state.amo_staging_buf = ::aligned_alloc(64, 64);
            if (ishmemi_ibgda_state.amo_staging_buf != nullptr) {
                ::memset(ishmemi_ibgda_state.amo_staging_buf, 0, 64);
                ishmemi_ibgda_state.amo_staging_mr = pfn_ibv_reg_mr(
                    ishmemi_ibgda_state.nic_pd, ishmemi_ibgda_state.amo_staging_buf, 64,
                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
                if (ishmemi_ibgda_state.amo_staging_mr == nullptr) {
                    ISHMEM_WARN_MSG(
                        "IBGDA provision: amo_staging MR registration failed "
                        "(errno=%d %s)\n",
                        errno, strerror(errno));
                    ::free(ishmemi_ibgda_state.amo_staging_buf);
                    ishmemi_ibgda_state.amo_staging_buf = nullptr;
                } else {
                    ISHMEM_DEBUG_MSG(
                        "IBGDA provision: AMO staging MR ready "
                        "(buf=%p lkey=0x%x)\n",
                        ishmemi_ibgda_state.amo_staging_buf,
                        ishmemi_ibgda_state.amo_staging_mr->lkey);
                }
            }
        }

        /* Allocate GPU-accessible intermediate buffer (ibuf) for GPU-direct RDMA atomic results.
         * Each PE gets ISHMEMI_IBGDA_AMO_IBUF_SLOTS_PER_PE 8-byte slots so multiple
         * pure-IBGDA atomics can be in flight concurrently per peer.
         * Buffer is device memory (VRAM) registered via DMA-BUF -> ibv_reg_dmabuf_mr.
         * Only needed in direct-doorbell mode; CPU-assist uses amo_staging_buf (host DRAM). */
        if (ishmemi_ibgda_state.ibuf_buf == nullptr && n_pes > 0 &&
            ishmemi_ibgda_state.direct_doorbell_requested) {
            constexpr size_t IBUF_SLOT_SIZE = 8u; /* 8 bytes per 64-bit atomic result */
            constexpr size_t MIN_ALLOC = 65536u;  /* minimum zeMemAlloc size */
            const size_t slots_per_pe = static_cast<size_t>(ISHMEMI_IBGDA_AMO_IBUF_SLOTS_PER_PE);
            /* Each QP gets its own ibuf segment to prevent slot collision when
             * multiple QPs (round-robin) service concurrent AMOs to the same PE.
             * Previously all QPs for the same PE shared the same ibuf memory but
             * had independent bitmaps → concurrent claim of the same physical slot
             * → NIC result overwrites → corrupted return values. */
            const size_t ibuf_data =
                n_pes * static_cast<size_t>(qps_per_pe) * slots_per_pe * IBUF_SLOT_SIZE;
            const size_t ibuf_alloc = std::max(ibuf_data, MIN_ALLOC);
            void *ibuf_ptr = nullptr;
            int ibuf_rc = ishmemi_usm_alloc_device(&ibuf_ptr, ibuf_alloc);
            if (ibuf_rc == 0 && ibuf_ptr != nullptr) {
                ishmemi_ibgda_state.ibuf_buf = ibuf_ptr;
                ishmemi_ibgda_state.ibuf_alloc_size = ibuf_alloc;
                /* Register ibuf as MR via DMA-BUF */
                int ibuf_fd = -1;
                int fd_rc = ishmemi_usm_get_dmabuf_fd(ibuf_ptr, &ibuf_fd);
                if (fd_rc == 0 && ibuf_fd >= 0 && pfn_ibv_reg_dmabuf_mr != nullptr) {
                    ishmemi_ibgda_state.ibuf_mr =
                        pfn_ibv_reg_dmabuf_mr(ishmemi_ibgda_state.nic_pd, 0, ibuf_alloc,
                                              reinterpret_cast<uint64_t>(ibuf_ptr), ibuf_fd,
                                              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                    /* ibuf_fd belongs to Level Zero; see ishmemi_usm_get_dmabuf_fd */
                }
                if (ishmemi_ibgda_state.ibuf_mr == nullptr) {
                    ISHMEM_WARN_MSG(
                        "IBGDA provision: ibuf MR registration failed "
                        "(fd_rc=%d errno=%d)\n",
                        fd_rc, errno);
                } else {
                    uint32_t ibuf_lkey_be = htobe32(ishmemi_ibgda_state.ibuf_mr->lkey);
                    for (size_t pe = 0; pe < n_pes; pe++) {
                        /* Each QP for this PE gets its own ibuf segment */
                        for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                            size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;
                            uintptr_t qp_ibuf_base = reinterpret_cast<uintptr_t>(ibuf_ptr) +
                                                     (slot * slots_per_pe * IBUF_SLOT_SIZE);
                            ishmemi_ibgda_state.peer_ctx[slot].ibuf_base_addr = qp_ibuf_base;
                            ishmemi_ibgda_state.peer_ctx[slot].ibuf_addr = qp_ibuf_base;
                            ishmemi_ibgda_state.peer_ctx[slot].ibuf_lkey_be = ibuf_lkey_be;
                            ishmemi_ibgda_state.peer_ctx[slot].ibuf_num_slots =
                                ISHMEMI_IBGDA_AMO_IBUF_SLOTS_PER_PE;
                            std::memset(
                                ishmemi_ibgda_state.peer_ctx[slot].ibuf_slot_bitmap, 0,
                                sizeof(ishmemi_ibgda_state.peer_ctx[slot].ibuf_slot_bitmap));
                        }
                    }
                    ISHMEM_DEBUG_MSG(
                        "IBGDA provision: ibuf MR ready "
                        "(buf=%p alloc=%zu lkey=0x%x n_pes=%zu qps=%u)\n",
                        ibuf_ptr, ibuf_alloc, ishmemi_ibgda_state.ibuf_mr->lkey, n_pes, qps_per_pe);
                }
            } else {
                ISHMEM_WARN_MSG(
                    "IBGDA provision: ibuf device alloc failed "
                    "(rc=%d alloc=%zu)\n",
                    ibuf_rc, ibuf_alloc);
            }
        }

        /* Fill local rkey/lkey into my own staged peer ctx (all QP slots) */
        for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
            size_t slot = static_cast<size_t>(my_pe) * qps_per_pe + qi;
            ishmemi_ibgda_state.peer_ctx[slot].rkey = my_rkey;
            ishmemi_ibgda_state.peer_ctx[slot].lkey = my_lkey;
        }

        /* ------------------------------------------------------------------ */
        /* Step B: Determine active IB port and local GID.                     */
        /*   Dynamic GID selection: iterate GID table entries to find the      */
        /*   first valid, non-link-local RoCEv2 GID.  Avoids hardcoding       */
        /*   index 1, which is mlx5-specific and may not hold for bnxt_re.    */
        /* ------------------------------------------------------------------ */
        constexpr uint8_t IB_PORT = 1;
        int gid_index = -1; /* dynamically selected */

        ibv_port_attr port_attr = {};
        if (pfn_ibv_query_port(ctx, IB_PORT, &port_attr) != 0) {
            ISHMEM_WARN_MSG("IBGDA provision: ibv_query_port failed\n");
            return false;
        }

        /* Compute log2(max_qp_rd_atom) for DEVX path */
        int log_rra_max = 0;
        if (dev_attr.max_qp_rd_atom > 0) {
            unsigned v = static_cast<unsigned>(dev_attr.max_qp_rd_atom);
            while (v >>= 1)
                ++log_rra_max;
        }
        ISHMEM_DEBUG_MSG(
            "IBGDA provision: max_qp_rd_atom=%d log_rra_max=%d (max outstanding RDMA READs per QP "
            "= %d)\n",
            dev_attr.max_qp_rd_atom, log_rra_max, (1 << log_rra_max));

        ibv_gid my_gid = {};
        if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
            /* Iterate GID table entries [0..gid_tbl_len) to find a valid RoCEv2 GID.
             * GID type is read from sysfs:
             * /sys/class/infiniband/<dev>/ports/<port>/gid_attrs/types/<i> Priority: routable
             * RoCEv2 > link-local RoCEv2 > fallback index 1.
             *
             * Typical mlx5 GID table:
             *   [0] fe80::... v1   [1] fe80::... v2   [2] ::ffff:x.x v1   [3] ::ffff:x.x v2
             * We want index 3 (routable RoCEv2). */
            int best_gid_idx = -1; /* routable RoCEv2 */
            int v2_ll_idx = -1;    /* link-local RoCEv2 (backup) */

            for (int gi = 0; gi < port_attr.gid_tbl_len; ++gi) {
                ibv_gid probe_gid = {};
                if (pfn_ibv_query_gid(ctx, IB_PORT, gi, &probe_gid) != 0) continue;
                /* Skip all-zero GID (unused entry) */
                bool all_zero = true;
                for (int b = 0; b < 16; ++b) {
                    if (probe_gid.raw[b] != 0) {
                        all_zero = false;
                        break;
                    }
                }
                if (all_zero) continue;

                /* Read GID type from sysfs to distinguish v1 (RoCEv1) vs v2 (RoCEv2).
                 * The DEVX firmware path requires RoCEv2 — v1 causes INIT2RTR failure. */
                bool is_v2 = false;
                {
                    char gid_type_path[256];
                    std::snprintf(gid_type_path, sizeof(gid_type_path),
                                  "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
                                  ishmemi_ibgda_state.nic_ibdev_name, IB_PORT, gi);
                    FILE *f = fopen(gid_type_path, "r");
                    if (f) {
                        char type_buf[32] = {};
                        if (fgets(type_buf, sizeof(type_buf), f)) {
                            /* "IB/RoCE v1" or "RoCE v2" */
                            is_v2 = (strstr(type_buf, "v2") != nullptr);
                        }
                        fclose(f);
                    }
                }

                bool is_link_local =
                    (probe_gid.raw[0] == 0xfe && (probe_gid.raw[1] & 0xc0) == 0x80);

                ISHMEM_DEBUG_MSG(
                    "IBGDA provision: GID[%d] %s %s "
                    "(%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x)\n",
                    gi, is_v2 ? "v2" : "v1", is_link_local ? "link-local" : "routable",
                    probe_gid.raw[0], probe_gid.raw[1], probe_gid.raw[2], probe_gid.raw[3],
                    probe_gid.raw[4], probe_gid.raw[5], probe_gid.raw[6], probe_gid.raw[7],
                    probe_gid.raw[8], probe_gid.raw[9], probe_gid.raw[10], probe_gid.raw[11],
                    probe_gid.raw[12], probe_gid.raw[13], probe_gid.raw[14], probe_gid.raw[15]);

                if (!is_v2) continue; /* skip RoCEv1 entries */

                if (is_link_local) {
                    if (v2_ll_idx < 0) v2_ll_idx = gi; /* remember first v2 link-local */
                    continue;
                }
                /* Found a routable RoCEv2 GID — use it */
                best_gid_idx = gi;
                break;
            }
            if (best_gid_idx < 0 && v2_ll_idx >= 0) {
                /* No routable v2 found; use a link-local v2 (works for same-subnet) */
                best_gid_idx = v2_ll_idx;
                ISHMEM_DEBUG_MSG(
                    "IBGDA provision: no routable RoCEv2 GID; using link-local v2 GID[%d]\n",
                    best_gid_idx);
            }
            if (best_gid_idx < 0) {
                /* Fallback: try index 1 (mlx5 RoCEv2 default) */
                ISHMEM_WARN_MSG(
                    "IBGDA provision: no valid RoCEv2 GID found; falling back to index 1\n");
                best_gid_idx = 1;
            }
            gid_index = best_gid_idx;
            if (pfn_ibv_query_gid(ctx, IB_PORT, gid_index, &my_gid) != 0) {
                ISHMEM_WARN_MSG("IBGDA provision: ibv_query_gid(index=%d) failed\n", gid_index);
                return false;
            }
            ISHMEM_DEBUG_MSG("IBGDA provision: using GID index %d (nic_vendor=%d)\n", gid_index,
                             static_cast<int>(ishmemi_ibgda_state.nic_vendor));
        } else {
            /* IB: leave GID zero; use LID-based path for INIT->RTR */
            gid_index = 0;
        }

        /* ------------------------------------------------------------------ */
        /* Step C: QP RESET → INIT for each remote PE.                        */
        /* DEVX mode: RST→INIT already done inside init_nic_qps_devx().       */
        /* ibverbs mode: do RESET→INIT here via ibv_modify_qp.                */
        /* Also do RESET→INIT for proxy QPs (nic_qps[]) when in DEVX mode.   */
        /* ------------------------------------------------------------------ */
        /* Collect QPs to RST→INIT: in non-DEVX mode it's nic_qps[]; in DEVX
         * mode the DEVX QPs are already done, but we also need proxy QPs.    */
        {
            ibv_qp **qps_to_init = ishmemi_ibgda_state.nic_qps; /* proxy QPs in DEVX mode */
            bool do_init = !ishmemi_ibgda_state.devx_qp_mode || /* always for non-DEVX */
                           (qps_to_init != nullptr);            /* proxy QPs in DEVX   */
            if (do_init && (qps_to_init != nullptr) && (pfn_ibv_modify_qp != nullptr)) {
                for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                    ibv_qp *qp = qps_to_init[slot];
                    if (qp == nullptr) continue;

                    ibv_qp_attr reset_attr = {};
                    reset_attr.qp_state = IBV_QPS_RESET;
                    if (pfn_ibv_modify_qp(qp, &reset_attr, IBV_QP_STATE) != 0) {
                        ISHMEM_WARN_MSG("IBGDA provision: proxy QP RESET failed slot=%zu\n", slot);
                        /* Non-fatal: proxy falls back to MPI upcalls */
                        continue;
                    }

                    ibv_qp_attr init_attr = {};
                    init_attr.qp_state = IBV_QPS_INIT;
                    init_attr.pkey_index = 0;
                    init_attr.port_num = IB_PORT;
                    init_attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                                                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_ATOMIC;
                    if (pfn_ibv_modify_qp(qp, &init_attr,
                                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                              IBV_QP_ACCESS_FLAGS) != 0) {
                        ISHMEM_WARN_MSG("IBGDA provision: proxy QP INIT failed slot=%zu\n", slot);
                    }
                }
            }
        }

        /* ------------------------------------------------------------------ */
        /* Step D: Collect QPN + GID from every PE via runtime fcollect.      */
        /* Each PE contributes one ishmemi_ibgda_qp_info_t; result is n_pes   */
        /* entries in order of PE rank.                                       */
        /* ------------------------------------------------------------------ */
        auto *local_info = new (std::nothrow) ishmemi_ibgda_qp_info_t[n_pes]{};
        if (local_info == nullptr) {
            return false;
        }

        auto *my_info = new (std::nothrow) ishmemi_ibgda_qp_info_t{};
        if (my_info == nullptr) {
            delete[] local_info;
            return false;
        }

        /*
         * Publish local QPN, proxy_qpn, rkey, port, and GID so every remote PE can
         * set up RTR to us and knows our MR rkey.
         *
         * NOTE: qpn/proxy_qpn in this struct are placeholders (set to 0).
         * The actual per-peer QPN exchange uses a separate all-to-all fcollect
         * below (all_qpns) because RC QPs are per-connection: PE X's QP for
         * PE Y has a different QPN than PE X's QP for PE Z.
         */
        my_info->qpn = 0; /* filled via all_qpns exchange below */
        my_info->proxy_qpn = 0;
        my_info->rkey = my_rkey;
        my_info->heap_base = ishmemi_ibgda_heap_iova();
        my_info->port = IB_PORT;
        ::memcpy(my_info->gid, my_gid.raw, 16);
        my_info->lid = port_attr.lid;

        ishmemi_runtime->fcollect(local_info, my_info, sizeof(ishmemi_ibgda_qp_info_t));

        delete my_info;

        /* ------------------------------------------------------------------ */
        /* Step D2: All-to-all QPN exchange.                                  */
        /* RC QPs are per-connection: PE X creates nic_qps[Y] to talk to PE Y.*/
        /* With multi-QP: each PE pair has qps_per_pe QPs.                    */
        /* Each PE publishes total_qp_slots QPNs via fcollect.                */
        /* Layout: my_qpns[pe * qps_per_pe + qi], all_qpns[src * total_qp_slots + pe * qps_per_pe +
         * qi] */
        /* PE my_pe connecting to PE pe, qi needs:                            */
        /*   dest_qp = all_qpns[pe * total_qp_slots + my_pe * qps_per_pe + qi] */
        /* ------------------------------------------------------------------ */
        auto *my_qpns = new (std::nothrow) uint32_t[total_qp_slots]{};
        auto *all_qpns = new (std::nothrow) uint32_t[n_pes * total_qp_slots]{};
        if ((my_qpns == nullptr) || (all_qpns == nullptr)) {
            delete[] my_qpns;
            delete[] all_qpns;
            delete[] local_info;
            return false;
        }

        for (size_t pe = 0; pe < n_pes; ++pe) {
            for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;
                if (ishmemi_ibgda_state.devx_qp_mode) {
                    my_qpns[slot] = (ishmemi_ibgda_state.nic_qpns != nullptr)
                                        ? ishmemi_ibgda_state.nic_qpns[slot]
                                        : 0;
                } else {
                    /* ibverbs mode: all QP slots are populated */
                    my_qpns[slot] = (ishmemi_ibgda_state.nic_qps != nullptr &&
                                     ishmemi_ibgda_state.nic_qps[slot] != nullptr)
                                        ? ishmemi_ibgda_state.nic_qps[slot]->qp_num
                                        : 0;
                }
            }
        }

        ishmemi_runtime->fcollect(all_qpns, my_qpns, total_qp_slots * sizeof(uint32_t));
        delete[] my_qpns;

        /* From here on, a PE that fails must still take part in the host channel's
         * collective exchange, or the peers that succeeded would wait in it forever */
        auto fail_after_exchange = [&]() {
            if (ishmemi_params.IBGDA_HOST_RMA) {
                ishmemi_ibgda_host_chan_setup(local_info, port_attr, gid_index, dev_attr, IB_PORT,
                                              false);
            }
            delete[] all_qpns;
            delete[] local_info;
            return false;
        };

        /* ------------------------------------------------------------------ */
        /* Step E: QP INIT → RTR → RTS for each remote PE, each QP slot.     */
        /* DEVX mode:    use mlx5dv_devx_obj_modify with firmware opcodes.    */
        /* ibverbs mode: use ibv_modify_qp (existing libibverbs path).        */
        /* ------------------------------------------------------------------ */
        for (size_t pe = 0; pe < n_pes; ++pe) {
            if (static_cast<int>(pe) == my_pe) {
                continue;
            }
            const ishmemi_ibgda_qp_info_t &ri = local_info[pe];

            for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;

                /* dest_qpn: PE pe's QPN (slot qi) for talking to us (my_pe).
                 * all_qpns layout: [src_pe * total_qp_slots + dst_pe * qps_per_pe + qi].
                 * We want PE pe's QPN for us: all_qpns[pe * total_qp_slots + my_pe * qps_per_pe +
                 * qi]. */
                const uint32_t dest_qpn =
                    all_qpns[pe * total_qp_slots + static_cast<size_t>(my_pe) * qps_per_pe + qi];

                if (ishmemi_ibgda_state.devx_qp_mode) {
#if ISHMEMI_HAS_MLX5DV_HEADER
                    /* ── DEVX INIT2RTR (link-layer-aware) ── */
                    uint8_t i2r_in[DEVX_ST_SZ_BYTES(init2rtr_qp_in)] = {};
                    uint8_t i2r_out[DEVX_ST_SZ_BYTES(init2rtr_qp_out)] = {};
                    DEVX_SET(init2rtr_qp_in, i2r_in, opcode, MLX5_CMD_OP_INIT2RTR_QP);
                    DEVX_SET(init2rtr_qp_in, i2r_in, qpn, ishmemi_ibgda_state.nic_qpns[slot]);
                    void *i2r_qpc = DEVX_ADDR_OF(init2rtr_qp_in, i2r_in, qpc);
                    DEVX_SET(qpc, i2r_qpc, mtu, port_attr.active_mtu);
                    DEVX_SET(qpc, i2r_qpc, log_msg_max, 30);
                    DEVX_SET(qpc, i2r_qpc, remote_qpn, dest_qpn);
                    DEVX_SET(qpc, i2r_qpc, next_rcv_psn, 0);
                    DEVX_SET(qpc, i2r_qpc, min_rnr_nak, 12);
                    DEVX_SET(qpc, i2r_qpc, log_rra_max, log_rra_max);
                    /* Primary address path — link-layer-aware */
                    void *ap = DEVX_ADDR_OF(qpc, i2r_qpc, primary_address_path);
                    DEVX_SET(ads, ap, vhca_port_num, IB_PORT);
                    if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
                        /* RoCEv2: create ibv_ah → mlx5dv_init_obj(AH) to resolve RMAC */
                        if (pfn_ibv_create_ah == nullptr || pfn_ibv_destroy_ah == nullptr ||
                            pfn_mlx5dv_init_obj == nullptr) {
                            ISHMEM_WARN_MSG(
                                "IBGDA provision: ibv_create_ah/destroy_ah/mlx5dv_init_obj "
                                "unavailable for RoCE RMAC resolution\n");
                            return fail_after_exchange();
                        }
                        ibv_ah_attr ah_attr = {};
                        ah_attr.is_global = 1;
                        ah_attr.port_num = IB_PORT;
                        ::memcpy(ah_attr.grh.dgid.raw, ri.gid, 16);
                        ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
                        const int traffic_class =
                            static_cast<int>(std::clamp(ishmemi_params.IB_TRAFFIC_CLASS, 0L, 255L));
                        ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
                        ah_attr.sl = 0;
                        ah_attr.src_path_bits = 0;
                        ah_attr.dlid = port_attr.lid | 0xC000; /* RoCEv2 UDP sport */
                        ibv_ah *ah = pfn_ibv_create_ah(ishmemi_ibgda_state.nic_pd, &ah_attr);
                        if (ah == nullptr) {
                            ISHMEM_WARN_MSG(
                                "IBGDA provision: ibv_create_ah failed pe=%zu qi=%u "
                                "errno=%d\n",
                                pe, qi, errno);
                            return fail_after_exchange();
                        }
                        mlx5dv_obj dv = {};
                        mlx5dv_ah dah = {};
                        dv.ah.in = ah;
                        dv.ah.out = &dah;
                        if (pfn_mlx5dv_init_obj(&dv, MLX5DV_OBJ_AH) != 0) {
                            ISHMEM_WARN_MSG(
                                "IBGDA provision: mlx5dv_init_obj(AH) failed "
                                "pe=%zu qi=%u\n",
                                pe, qi);
                            pfn_ibv_destroy_ah(ah);
                            return fail_after_exchange();
                        }
                        ::memcpy(DEVX_ADDR_OF(ads, ap, rmac_47_32), &dah.av->rmac,
                                 sizeof(dah.av->rmac));
                        DEVX_SET(ads, ap, hop_limit, 255);
                        DEVX_SET(ads, ap, src_addr_index, gid_index);
                        DEVX_SET(ads, ap, tclass, traffic_class);
                        DEVX_SET(ads, ap, eth_prio, 0);
                        DEVX_SET(ads, ap, udp_sport, ah_attr.dlid);
                        DEVX_SET(ads, ap, dscp, traffic_class >> 2);
                        ::memcpy(DEVX_ADDR_OF(ads, ap, rgid_rip), &dah.av->rgid,
                                 sizeof(dah.av->rgid));
                        pfn_ibv_destroy_ah(ah);
                    } else {
                        /* InfiniBand: LID-based path, no AH resolution needed */
                        DEVX_SET(ads, ap, grh, 0);
                        /* The GRH fields (src_addr_index, hop_limit, rgid) must stay unset
                         * without a GRH: INIT2RTR fails with BAD_PARAM otherwise. */
                        DEVX_SET(ads, ap, rlid, ri.lid);
                    }

                    int r = pfn_devx_obj_modify(ishmemi_ibgda_state.nic_devx_qps[slot], i2r_in,
                                                sizeof(i2r_in), i2r_out, sizeof(i2r_out));
                    if (r != 0) {
                        ISHMEM_WARN_MSG(
                            "IBGDA provision: DEVX INIT2RTR failed pe=%zu qi=%u ret=%d "
                            "syndrome=0x%x\n",
                            pe, qi, r, DEVX_GET(init2rtr_qp_out, i2r_out, syndrome));
                        return fail_after_exchange();
                    }

                    /* ── DEVX RTR2RTS ───────────────────────────────────────── */
                    uint8_t r2s_in[DEVX_ST_SZ_BYTES(rtr2rts_qp_in)] = {};
                    uint8_t r2s_out[DEVX_ST_SZ_BYTES(rtr2rts_qp_out)] = {};
                    DEVX_SET(rtr2rts_qp_in, r2s_in, opcode, MLX5_CMD_OP_RTR2RTS_QP);
                    DEVX_SET(rtr2rts_qp_in, r2s_in, qpn, ishmemi_ibgda_state.nic_qpns[slot]);
                    void *r2s_qpc = DEVX_ADDR_OF(rtr2rts_qp_in, r2s_in, qpc);
                    DEVX_SET(qpc, r2s_qpc, next_send_psn, 0);
                    DEVX_SET(qpc, r2s_qpc, retry_count, 7);
                    DEVX_SET(qpc, r2s_qpc, rnr_retry, 7);
                    DEVX_SET(qpc, r2s_qpc, log_ack_req_freq, 4); /* ACK every 16 WQEs */
                    DEVX_SET(qpc, r2s_qpc, primary_address_path.ack_timeout,
                             14); /* 67ms (was 20=4.3s) */
                    DEVX_SET(qpc, r2s_qpc, log_sra_max, log_rra_max);
                    r = pfn_devx_obj_modify(ishmemi_ibgda_state.nic_devx_qps[slot], r2s_in,
                                            sizeof(r2s_in), r2s_out, sizeof(r2s_out));
                    if (r != 0) {
                        ISHMEM_WARN_MSG(
                            "IBGDA provision: DEVX RTR2RTS failed pe=%zu qi=%u ret=%d "
                            "syndrome=0x%x\n",
                            pe, qi, r, DEVX_GET(rtr2rts_qp_out, r2s_out, syndrome));
                        return fail_after_exchange();
                    }
#else
                    /* DEVX path requires mlx5dv header — should not be reached */
                    ISHMEM_WARN_MSG(
                        "IBGDA provision: DEVX mode active but mlx5dv header unavailable\n");
                    return fail_after_exchange();
#endif /* ISHMEMI_HAS_MLX5DV_HEADER */
                } else {
                    /* ── ibverbs INIT→RTR (multi-QP: all slots per PE) ──────── */
                    ibv_qp *qp = ishmemi_ibgda_state.nic_qps[slot];
                    if (qp == nullptr) continue;
                    ibv_qp_attr rtr_attr = {};
                    rtr_attr.qp_state = IBV_QPS_RTR;
                    rtr_attr.path_mtu = port_attr.active_mtu;
                    rtr_attr.dest_qp_num = dest_qpn;
                    rtr_attr.rq_psn = 0;
                    /* Use device maximum to allow concurrent RDMA READ responses */
                    rtr_attr.max_dest_rd_atomic =
                        (dev_attr.max_qp_rd_atom > 0)
                            ? static_cast<uint8_t>(dev_attr.max_qp_rd_atom)
                            : 1;
                    rtr_attr.min_rnr_timer = 12;
                    rtr_attr.ah_attr.is_global = 1;
                    rtr_attr.ah_attr.port_num = IB_PORT;
                    rtr_attr.ah_attr.grh.hop_limit = 64;
                    rtr_attr.ah_attr.grh.traffic_class =
                        static_cast<uint8_t>(std::clamp(ishmemi_params.IB_TRAFFIC_CLASS, 0L, 255L));
                    ::memcpy(rtr_attr.ah_attr.grh.dgid.raw, ri.gid, 16);
                    rtr_attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
                    /* InfiniBand routes on the LID. The GID is left zero there (see the GID
                     * selection above), and a GRH with DGID :: is dropped by the responder,
                     * so every WR would end in IBV_WC_RETRY_EXC_ERR. */
                    if (port_attr.link_layer != IBV_LINK_LAYER_ETHERNET) {
                        rtr_attr.ah_attr.is_global = 0;
                        rtr_attr.ah_attr.dlid = ri.lid;
                    }
                    ISHMEM_DEBUG_MSG(
                        "IBGDA provision: RTR qpn=0x%x dest_qpn=0x%x link=%s dlid=%u "
                        "grh=%d sgid_index=%d mtu=%d\n",
                        qp->qp_num, dest_qpn,
                        port_attr.link_layer == IBV_LINK_LAYER_ETHERNET ? "eth" : "ib",
                        rtr_attr.ah_attr.dlid, rtr_attr.ah_attr.is_global, gid_index,
                        static_cast<int>(rtr_attr.path_mtu));
                    if (pfn_ibv_modify_qp(qp, &rtr_attr,
                                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                              IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) !=
                        0) {
                        ISHMEM_WARN_MSG("IBGDA provision: RTR failed pe=%zu qi=%u\n", pe, qi);
                        return fail_after_exchange();
                    }

                    /* ── ibverbs RTR→RTS ────────────────────────────────────── */
                    ibv_qp_attr rts_attr = {};
                    rts_attr.qp_state = IBV_QPS_RTS;
                    rts_attr.timeout = 14;
                    rts_attr.retry_cnt = 7;
                    rts_attr.rnr_retry = 7;
                    rts_attr.sq_psn = 0;
                    /* Use device maximum to pipeline concurrent RDMA READ requests */
                    rts_attr.max_rd_atomic = (dev_attr.max_qp_rd_atom > 0)
                                                 ? static_cast<uint8_t>(dev_attr.max_qp_rd_atom)
                                                 : 1;
                    if (pfn_ibv_modify_qp(qp, &rts_attr,
                                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                              IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                        ISHMEM_WARN_MSG("IBGDA provision: RTS failed pe=%zu qi=%u\n", pe, qi);
                        return fail_after_exchange();
                    }
                }

                ISHMEM_DEBUG_MSG(
                    "IBGDA provision: QP[%zu] (pe=%zu qi=%u) RTR->RTS done dest_qpn=0x%x\n", slot,
                    pe, qi, dest_qpn);
            } /* for each qi */

            /* Set rkey/lkey/remote_vaddr for all QP slots of this PE */
            for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;
                ishmemi_ibgda_state.peer_ctx[slot].rkey = ri.rkey;
                ishmemi_ibgda_state.peer_ctx[slot].lkey = my_lkey;
                ishmemi_ibgda_state.peer_ctx[slot].rkey_be = htobe32(ri.rkey);
                ishmemi_ibgda_state.peer_ctx[slot].lkey_be = htobe32(my_lkey);
                ishmemi_ibgda_state.peer_ctx[slot].remote_vaddr = ri.heap_base;
            }

            /* Store remote PE's heap base for CPU proxy address translation */
            if (ishmemi_ibgda_state.peer_heap_bases != nullptr) {
                ishmemi_ibgda_state.peer_heap_bases[pe] = ri.heap_base;
            }

            ISHMEM_DEBUG_MSG(
                "IBGDA provision: PE[%zu] all %u QPs RTR->RTS done remote_rkey=0x%x "
                "remote_heap=0x%lx\n",
                pe, qps_per_pe, ri.rkey, ri.heap_base);
        }

        /* The own PE's entry, for the host channel's loopback QP: the address the local heap
         * MR is registered at, which is the mmap alias when DMA-BUF registration fell back */
        if (ishmemi_ibgda_state.peer_heap_bases != nullptr) {
            ishmemi_ibgda_state.peer_heap_bases[static_cast<size_t>(my_pe)] =
                ishmemi_ibgda_heap_iova();
        }

        /* Collective: every PE reaching this point takes part in the exchange, so
         * ISHMEM_IBGDA_HOST_RMA must agree across PEs */
        if (ishmemi_params.IBGDA_HOST_RMA) {
            ishmemi_ibgda_host_chan_setup(local_info, port_attr, gid_index, dev_attr, IB_PORT,
                                          true);
        }

        delete[] all_qpns;
        delete[] local_info;

        /* ── NIC UAR → GPU MMIO mapping (direct-doorbell mode only) ─────────
         * Map per-PE UAR pages and publish per-peer doorbell register VAs.
         * This mirrors myishmem's ownership model and avoids global-UAR sharing. */
#if ISHMEM_HAS_XE_DRM
        if (ishmemi_ibgda_state.direct_doorbell_enabled &&
            (ishmemi_ibgda_state.nic_bdf[0] != '\0') &&
            (ishmemi_ibgda_state.device_ctx != nullptr) &&
            (ishmemi_ibgda_state.peer_ctx != nullptr)) {
            uint64_t bar0_phys = 0, bar0_size = 0;
            const bool have_bar0 =
                (get_nic_bar0_phys(ishmemi_ibgda_state.nic_bdf, &bar0_phys, &bar0_size) == 0 &&
                 bar0_phys != 0);
            /* rdma-core UAR export available? (preferred — no kernel module needed) */
            const bool use_rdma_core = ishmemi_ibgda_state.has_uar_export_dmabuf;
            if (have_bar0 || use_rdma_core) {
                constexpr uint64_t UAR_PAGE_SIZE = 4096;
                size_t mapped_count = 0;
                size_t needed_count = 0;
                ishmemi_ibgda_state.device_ctx->nic_uar_addr = 0;

                /* Determine BAR backend from environment variable */
                const std::string bar_backend = ishmemi_params.IBGDA_BAR_BACKEND;
                const bool use_igub = (bar_backend == "igub");
                if (use_rdma_core) {
                    ISHMEM_DEBUG_MSG(
                        "UAR mapping: using rdma-core mlx5dv_devx_uar_export_dmabuf_fd "
                        "(no kernel module needed)\n");
                } else if (use_igub) {
                    ISHMEM_DEBUG_MSG("UAR mapping: using igub_vmem backend (/dev/igub_vmem)\n");
                } else {
                    ISHMEM_DEBUG_MSG(
                        "UAR mapping: using nic_bar_bridge backend (/dev/nic_bar_bridge)\n");
                }

                for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                    ishmemi_ibgda_peer_context_t &peer = ishmemi_ibgda_state.peer_ctx[slot];
                    if ((peer.sq_num == 0) || (peer.nic_wq_base_addr == 0)) {
                        continue;
                    }
                    needed_count += 1;

                    if (peer.nic_uar_page_id == 0) {
                        ISHMEM_WARN_MSG("UAR xe-map: slot=%zu missing nic_uar_page_id\n", slot);
                        continue;
                    }

                    uint64_t uar_phys =
                        bar0_phys + (static_cast<uint64_t>(peer.nic_uar_page_id) * UAR_PAGE_SIZE);

                    uintptr_t gpu_base = 0;

                    /* Try rdma-core path first (no kernel module needed) */
                    if (use_rdma_core && (ishmemi_ibgda_state.nic_devx_uars != nullptr) &&
                        (ishmemi_ibgda_state.nic_devx_uars[slot] != nullptr)) {
                        gpu_base =
                            map_uar_to_gpu_va_rdma_core(ishmemi_ibgda_state.nic_devx_uars[slot]);
                        /* Track the import: it must be freed before the DEVX UAR, see
                         * ishmemi_ibgda_free_nic_qps */
                        if ((gpu_base != 0) && (ishmemi_ibgda_state.nic_uar_imports != nullptr)) {
                            ishmemi_ibgda_state.nic_uar_imports[slot] =
                                reinterpret_cast<void *>(gpu_base);
                        }
                    }

                    /* Fallback to kernel module path if rdma-core fails or unavailable */
                    if (gpu_base == 0 && have_bar0) {
                        if (use_igub) {
                            gpu_base = map_uar_to_gpu_va_igub(
                                uar_phys, UAR_PAGE_SIZE, ishmemi_ibgda_state.nic_bdf, bar0_phys);
                            /* Also a zeMemAllocDevice import, freed like the rdma-core one */
                            if ((gpu_base != 0) &&
                                (ishmemi_ibgda_state.nic_uar_imports != nullptr)) {
                                ishmemi_ibgda_state.nic_uar_imports[slot] =
                                    reinterpret_cast<void *>(gpu_base);
                            }
                        } else {
                            gpu_base = map_uar_to_gpu_va_xe(uar_phys, UAR_PAGE_SIZE);
                            /* An IPC handle open, closed before the DEVX UAR is freed, see
                             * ishmemi_ibgda_free_nic_qps */
                            if ((gpu_base != 0) &&
                                (ishmemi_ibgda_state.nic_uar_ipc_ptrs != nullptr)) {
                                ishmemi_ibgda_state.nic_uar_ipc_ptrs[slot] =
                                    reinterpret_cast<void *>(gpu_base);
                            }
                        }
                    }

                    if (gpu_base == 0) {
                        ISHMEM_WARN_MSG(
                            "UAR xe-map: slot=%zu map failed for phys=0x%lx page_id=%u\n", slot,
                            (unsigned long) uar_phys, peer.nic_uar_page_id);
                        continue;
                    }

                    uintptr_t reg_offset = ISHMEMI_IBGDA_MLX5_NC_UAR_SQ_DOORBELL_OFFSET;
                    if ((ishmemi_ibgda_state.nic_devx_uars != nullptr) &&
                        (ishmemi_ibgda_state.nic_devx_uars[slot] != nullptr)) {
                        uintptr_t reg_addr = reinterpret_cast<uintptr_t>(
                            ishmemi_ibgda_state.nic_devx_uars[slot]->reg_addr);
                        reg_offset = reg_addr & static_cast<uintptr_t>(UAR_PAGE_SIZE - 1u);
                    }

                    peer.nic_uar_addr = gpu_base + reg_offset;
                    mapped_count += 1;

                    if (ishmemi_ibgda_state.device_ctx->nic_uar_addr == 0) {
                        /* Backward-compatible debug/IGUB fallback field. */
                        ishmemi_ibgda_state.device_ctx->nic_uar_addr = peer.nic_uar_addr;
                    }

                    ISHMEM_DEBUG_MSG(
                        "UAR xe-map: slot=%zu page_id=%u phys=0x%lx base=0x%lx reg_off=0x%lx "
                        "reg=0x%lx\n",
                        slot, peer.nic_uar_page_id, (unsigned long) uar_phys,
                        (unsigned long) gpu_base, (unsigned long) reg_offset,
                        (unsigned long) peer.nic_uar_addr);
                }

                if ((needed_count > 0) && (mapped_count == needed_count)) {
                    ishmemi_ibgda_state.device_ctx->flags |=
                        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID |
                        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED;
                } else {
                    ishmemi_ibgda_state.device_ctx->flags &=
                        ~(ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID |
                          ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED);
                    ISHMEM_WARN_MSG(
                        "UAR xe-map: incomplete mapping (%zu/%zu peers); direct-doorbell will stay "
                        "gated\n",
                        mapped_count, needed_count);
                }
            } else {
                ISHMEM_WARN_MSG(
                    "UAR xe-map: no mapping backend available "
                    "(rdma-core UAR export=%d, BAR0=%d BDF=%s)\n",
                    (int) use_rdma_core, (int) have_bar0, ishmemi_ibgda_state.nic_bdf);
            }
        }
#endif /* ISHMEM_HAS_XE_DRM */

        /* Publish QPS_PROVISIONED bit -> device-side guard will now allow direct doorbell. */
        if (ishmemi_ibgda_state.device_ctx != nullptr) {
            ishmemi_ibgda_state.device_ctx->flags |= ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED;

            /* For bnxt_re DV path, set BNXT_DV_READY so GPU-side can dispatch bnxt WQEs */
#if ISHMEMI_IBGDA_NIC_BNXT
            if (ishmemi_ibgda_state.bnxt_dv_active) {
                ishmemi_ibgda_state.device_ctx->flags |=
                    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_BNXT_DV_READY;
            }
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

            if (ishmemi_ibgda_state.direct_doorbell_enabled) {
                size_t ready_pe_count = 0;
                size_t needed_pe_count = 0;
                if (ishmemi_ibgda_state.peer_ctx != nullptr) {
                    for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                        const ishmemi_ibgda_peer_context_t &peer =
                            ishmemi_ibgda_state.peer_ctx[slot];
                        if ((peer.sq_num == 0) || (peer.nic_wq_base_addr == 0)) {
                            continue;
                        }
                        needed_pe_count += 1;
                        if ((peer.nic_wq_cnt_addr != 0) && (peer.nic_db_record_addr != 0) &&
                            (peer.nic_wq_slots != 0) && (peer.nic_uar_addr != 0)) {
                            ready_pe_count += 1;
                        }
                    }
                }

                const uint32_t direct_ready_mask = ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED |
                                                   ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED;
                const bool direct_ready =
                    ((ishmemi_ibgda_state.device_ctx->flags & direct_ready_mask) ==
                     direct_ready_mask) &&
                    (needed_pe_count > 0) && (ready_pe_count == needed_pe_count);
                if (direct_ready) {
                    ISHMEM_DEBUG_MSG(
                        "IBGDA DIRECT DOORBELL ACTIVE: per-PE SQ/DBR/UAR mapped and QPs "
                        "provisioned "
                        "(ready_pe=%zu/%zu nic_uar_addr=%p flags=0x%x)\n",
                        ready_pe_count, needed_pe_count,
                        reinterpret_cast<void *>(ishmemi_ibgda_state.device_ctx->nic_uar_addr),
                        ishmemi_ibgda_state.device_ctx->flags);
                } else {
                    ISHMEM_WARN_MSG(
                        "IBGDA DIRECT DOORBELL gated: per-PE NIC metadata incomplete "
                        "(ready_pe=%zu/%zu flags=0x%x)\n",
                        ready_pe_count, needed_pe_count, ishmemi_ibgda_state.device_ctx->flags);
                }
            }
        }
        ishmemi_ibgda_state.has_provisioned_qps = true;
        ishmemi_ibgda_publish_qp_descs();

        /* Allocate per-PE round-robin counter for CPU-assisted multi-QP */
        if (!ishmemi_ibgda_state.devx_qp_mode && qps_per_pe > 1) {
            if (ishmemi_ibgda_native_qp_rr_cnt == nullptr) {
                ishmemi_ibgda_native_qp_rr_cnt = new (std::nothrow) uint32_t[n_pes]{};
            }
        }

        if (ishmemi_ibgda_state.direct_doorbell_enabled) {
            ISHMEM_DEBUG_MSG(
                "IBGDA NIC QP provisioning complete: %zu RC QP(s) in RTS state; "
                "direct doorbell path now candidate for NBI operations\n",
                n_pes - 1);
        } else {
            ISHMEM_DEBUG_MSG(
                "IBGDA NIC QP provisioning complete: %zu RC QP(s) in RTS state; "
                "CPU-assisted mode (no NIC MMIO/UAR mapping)\n",
                n_pes - 1);
        }
        return true;
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
    }

    bool ishmemi_ibgda_free_nic_qps()
    {
#if ISHMEMI_HAS_IBVERBS_HEADER
        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
        size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);

        /* ── DEVX QP cleanup (arrays present whether or not devx_qp_mode was
         * fully committed — catches partial-allocation during DEVX failure) ── */
#if ISHMEMI_HAS_MLX5DV_HEADER
        if ((ishmemi_ibgda_state.nic_devx_qps != nullptr ||
             ishmemi_ibgda_state.nic_sq_bufs != nullptr) &&
            (total_qp_slots > 0)) {
            auto mlx5dv_devx_obj_destroy = reinterpret_cast<mlx5dv_devx_obj_destroy_fn>(
                ishmemi_ibgda_state.mlx5_handle
                    ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_obj_destroy")
                    : nullptr);
            auto mlx5dv_devx_umem_dereg = reinterpret_cast<mlx5dv_devx_umem_dereg_fn>(
                ishmemi_ibgda_state.mlx5_handle
                    ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_umem_dereg")
                    : nullptr);

            for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                if (ishmemi_ibgda_state.nic_devx_qps && ishmemi_ibgda_state.nic_devx_qps[slot] &&
                    mlx5dv_devx_obj_destroy) {
                    mlx5dv_devx_obj_destroy(ishmemi_ibgda_state.nic_devx_qps[slot]);
                    ishmemi_ibgda_state.nic_devx_qps[slot] = nullptr;
                }
                /* Release the GPU import of the UAR DMA-BUF (rdma-core or igub_vmem) before
                 * freeing the DEVX UAR.  For the rdma-core export, the kernel otherwise blocks
                 * in rdma_user_mmap_entry_remove waiting for the importer to detach, leaving
                 * the process in D state. */
                if (ishmemi_ibgda_state.nic_uar_imports &&
                    ishmemi_ibgda_state.nic_uar_imports[slot]) {
                    zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.nic_uar_imports[slot]);
                    ishmemi_ibgda_state.nic_uar_imports[slot] = nullptr;
                }
                /* The nic_bar_bridge mapping opens the UAR DMA-BUF as an IPC handle */
                if (ishmemi_ibgda_state.nic_uar_ipc_ptrs &&
                    ishmemi_ibgda_state.nic_uar_ipc_ptrs[slot]) {
                    zeMemCloseIpcHandle(ishmemi_ze_context,
                                        ishmemi_ibgda_state.nic_uar_ipc_ptrs[slot]);
                    ishmemi_ibgda_state.nic_uar_ipc_ptrs[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_devx_uars && ishmemi_ibgda_state.nic_devx_uars[slot]) {
                    auto mlx5dv_devx_free_uar = reinterpret_cast<mlx5dv_devx_free_uar_fn>(
                        ishmemi_ibgda_state.mlx5_handle
                            ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_free_uar")
                            : nullptr);
                    if (mlx5dv_devx_free_uar) {
                        mlx5dv_devx_free_uar(ishmemi_ibgda_state.nic_devx_uars[slot]);
                    }
                    ishmemi_ibgda_state.nic_devx_uars[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_sq_umems && ishmemi_ibgda_state.nic_sq_umems[slot] &&
                    mlx5dv_devx_umem_dereg) {
                    mlx5dv_devx_umem_dereg(ishmemi_ibgda_state.nic_sq_umems[slot]);
                    ishmemi_ibgda_state.nic_sq_umems[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_dbr_umems && ishmemi_ibgda_state.nic_dbr_umems[slot] &&
                    mlx5dv_devx_umem_dereg) {
                    mlx5dv_devx_umem_dereg(ishmemi_ibgda_state.nic_dbr_umems[slot]);
                    ishmemi_ibgda_state.nic_dbr_umems[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_sq_bufs && ishmemi_ibgda_state.nic_sq_bufs[slot]) {
                    zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.nic_sq_bufs[slot]);
                    ishmemi_ibgda_state.nic_sq_bufs[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_dbr_bufs && ishmemi_ibgda_state.nic_dbr_bufs[slot]) {
                    zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.nic_dbr_bufs[slot]);
                    ishmemi_ibgda_state.nic_dbr_bufs[slot] = nullptr;
                }
                /* ── Per-slot DEVX CQ cleanup: CQ obj → CQ UMEMs → CQ bufs ── */
                if (ishmemi_ibgda_state.nic_devx_cqs && ishmemi_ibgda_state.nic_devx_cqs[slot] &&
                    mlx5dv_devx_obj_destroy) {
                    mlx5dv_devx_obj_destroy(ishmemi_ibgda_state.nic_devx_cqs[slot]);
                    ishmemi_ibgda_state.nic_devx_cqs[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_cq_umems && ishmemi_ibgda_state.nic_cq_umems[slot] &&
                    mlx5dv_devx_umem_dereg) {
                    mlx5dv_devx_umem_dereg(ishmemi_ibgda_state.nic_cq_umems[slot]);
                    ishmemi_ibgda_state.nic_cq_umems[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_cq_dbr_umems &&
                    ishmemi_ibgda_state.nic_cq_dbr_umems[slot] && mlx5dv_devx_umem_dereg) {
                    mlx5dv_devx_umem_dereg(ishmemi_ibgda_state.nic_cq_dbr_umems[slot]);
                    ishmemi_ibgda_state.nic_cq_dbr_umems[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_cq_bufs && ishmemi_ibgda_state.nic_cq_bufs[slot]) {
                    zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.nic_cq_bufs[slot]);
                    ishmemi_ibgda_state.nic_cq_bufs[slot] = nullptr;
                }
                if (ishmemi_ibgda_state.nic_cq_dbr_bufs &&
                    ishmemi_ibgda_state.nic_cq_dbr_bufs[slot]) {
                    zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.nic_cq_dbr_bufs[slot]);
                    ishmemi_ibgda_state.nic_cq_dbr_bufs[slot] = nullptr;
                }
            }
            delete[] ishmemi_ibgda_state.nic_devx_qps;
            delete[] ishmemi_ibgda_state.nic_devx_uars;
            delete[] ishmemi_ibgda_state.nic_sq_umems;
            delete[] ishmemi_ibgda_state.nic_dbr_umems;
            delete[] ishmemi_ibgda_state.nic_sq_bufs;
            delete[] ishmemi_ibgda_state.nic_dbr_bufs;
            delete[] ishmemi_ibgda_state.nic_uar_imports;
            delete[] ishmemi_ibgda_state.nic_uar_ipc_ptrs;
            delete[] ishmemi_ibgda_state.nic_qpns;
            delete[] ishmemi_ibgda_state.nic_devx_cqs;
            delete[] ishmemi_ibgda_state.nic_cq_umems;
            delete[] ishmemi_ibgda_state.nic_cq_dbr_umems;
            delete[] ishmemi_ibgda_state.nic_cq_bufs;
            delete[] ishmemi_ibgda_state.nic_cq_dbr_bufs;
            delete[] ishmemi_ibgda_state.nic_cqns;
            ishmemi_ibgda_state.nic_devx_qps = nullptr;
            ishmemi_ibgda_state.nic_devx_uars = nullptr;
            ishmemi_ibgda_state.nic_sq_umems = nullptr;
            ishmemi_ibgda_state.nic_dbr_umems = nullptr;
            ishmemi_ibgda_state.nic_sq_bufs = nullptr;
            ishmemi_ibgda_state.nic_dbr_bufs = nullptr;
            ishmemi_ibgda_state.nic_uar_imports = nullptr;
            ishmemi_ibgda_state.nic_uar_ipc_ptrs = nullptr;
            ishmemi_ibgda_state.nic_qpns = nullptr;
            ishmemi_ibgda_state.nic_devx_cqs = nullptr;
            ishmemi_ibgda_state.nic_cq_umems = nullptr;
            ishmemi_ibgda_state.nic_cq_dbr_umems = nullptr;
            ishmemi_ibgda_state.nic_cq_bufs = nullptr;
            ishmemi_ibgda_state.nic_cq_dbr_bufs = nullptr;
            ishmemi_ibgda_state.nic_cqns = nullptr;
            /* Free shared CQ UAR */
            if (ishmemi_ibgda_state.nic_devx_cq_uar) {
                auto mlx5dv_devx_free_uar = reinterpret_cast<mlx5dv_devx_free_uar_fn>(
                    ishmemi_ibgda_state.mlx5_handle
                        ? dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_free_uar")
                        : nullptr);
                if (mlx5dv_devx_free_uar) {
                    mlx5dv_devx_free_uar(ishmemi_ibgda_state.nic_devx_cq_uar);
                }
                ishmemi_ibgda_state.nic_devx_cq_uar = nullptr;
            }
            ishmemi_ibgda_state.devx_qp_mode = false;
        }
#endif /* ISHMEMI_HAS_MLX5DV_HEADER — end DEVX cleanup */

        auto ibv_dereg_mr = reinterpret_cast<ibv_dereg_mr_fn>(
            ishmemi_ibgda_state.ibverbs_handle
                ? dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_dereg_mr")
                : nullptr);
        auto ibv_destroy_qp = reinterpret_cast<ibv_destroy_qp_fn>(
            ishmemi_ibgda_state.ibverbs_handle
                ? dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_destroy_qp")
                : nullptr);
        auto ibv_destroy_cq = reinterpret_cast<ibv_destroy_cq_fn>(
            ishmemi_ibgda_state.ibverbs_handle
                ? dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_destroy_cq")
                : nullptr);
        auto ibv_dealloc_pd = reinterpret_cast<ibv_dealloc_pd_fn>(
            ishmemi_ibgda_state.ibverbs_handle
                ? dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_dealloc_pd")
                : nullptr);

        if (ishmemi_ibgda_state.nic_qps != nullptr) {
            for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                if ((ishmemi_ibgda_state.nic_qps[slot] != nullptr) && (ibv_destroy_qp != nullptr)) {
                    ibv_destroy_qp(ishmemi_ibgda_state.nic_qps[slot]);
                }
            }
            delete[] ishmemi_ibgda_state.nic_qps;
            ishmemi_ibgda_state.nic_qps = nullptr;
        }
        /* Zero NIC peer context for all QP slots so device-side guard (sq_num != 0) stays closed */
        if (ishmemi_ibgda_state.peer_ctx != nullptr) {
            for (size_t slot = 0; slot < total_qp_slots; ++slot) {
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_base_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_cnt_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_db_record_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_uar_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_slots = 0;
                ishmemi_ibgda_state.peer_ctx[slot].sq_num = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_uar_page_id = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_buf = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_dbr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_num_cqe = 0;
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_ci = 0;
                ishmemi_ibgda_state.peer_ctx[slot].ibuf_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].ibuf_base_addr = 0;
                ishmemi_ibgda_state.peer_ctx[slot].ibuf_lkey_be = 0;
                ishmemi_ibgda_state.peer_ctx[slot].ibuf_num_slots = 0;
                std::memset(ishmemi_ibgda_state.peer_ctx[slot].ibuf_slot_bitmap, 0,
                            sizeof(ishmemi_ibgda_state.peer_ctx[slot].ibuf_slot_bitmap));
            }
        }

        if ((ishmemi_ibgda_state.nic_cq != nullptr) && (ibv_destroy_cq != nullptr)) {
            ibv_destroy_cq(ishmemi_ibgda_state.nic_cq);
            ishmemi_ibgda_state.nic_cq = nullptr;
        }

        /* Free CPU-assisted multi-QP round-robin counter */
        delete[] ishmemi_ibgda_native_qp_rr_cnt;
        ishmemi_ibgda_native_qp_rr_cnt = nullptr;

        if (ishmemi_ibgda_state.nic_srq != nullptr) {
            auto ibv_destroy_srq = reinterpret_cast<ibv_destroy_srq_fn>(
                dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_destroy_srq"));
            if (ibv_destroy_srq != nullptr) {
                ibv_destroy_srq(ishmemi_ibgda_state.nic_srq);
            }
            ishmemi_ibgda_state.nic_srq = nullptr;
            ishmemi_ibgda_state.nic_srqn = 0;
        }

        if ((ishmemi_ibgda_state.nic_pd != nullptr) && (ibv_dealloc_pd != nullptr)) {
            ibv_dealloc_pd(ishmemi_ibgda_state.nic_pd);
            ishmemi_ibgda_state.nic_pd = nullptr;
        }

        if ((ishmemi_ibgda_state.heap_mr != nullptr) && (ibv_dereg_mr != nullptr)) {
            ibv_dereg_mr(ishmemi_ibgda_state.heap_mr);
            ishmemi_ibgda_state.heap_mr = nullptr;
        }

        if ((ishmemi_ibgda_state.amo_staging_mr != nullptr) && (ibv_dereg_mr != nullptr)) {
            ibv_dereg_mr(ishmemi_ibgda_state.amo_staging_mr);
            ishmemi_ibgda_state.amo_staging_mr = nullptr;
        }
        if (ishmemi_ibgda_state.amo_staging_buf != nullptr) {
            ::free(ishmemi_ibgda_state.amo_staging_buf);
            ishmemi_ibgda_state.amo_staging_buf = nullptr;
        }

        if ((ishmemi_ibgda_state.ibuf_mr != nullptr) && (ibv_dereg_mr != nullptr)) {
            ibv_dereg_mr(ishmemi_ibgda_state.ibuf_mr);
            ishmemi_ibgda_state.ibuf_mr = nullptr;
        }
        if (ishmemi_ibgda_state.ibuf_buf != nullptr) {
            zeMemFree(ishmemi_ze_context, ishmemi_ibgda_state.ibuf_buf);
            ishmemi_ibgda_state.ibuf_buf = nullptr;
            ishmemi_ibgda_state.ibuf_alloc_size = 0;
        }

        ishmemi_ibgda_state.has_nic_qps = false;
        ishmemi_ibgda_state.has_provisioned_qps = false;
        /* Clear device-side gate so GPU threads fall back to the staged path immediately. */
        if (ishmemi_ibgda_state.device_ctx != nullptr) {
            ishmemi_ibgda_state.device_ctx->flags &= ~ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED;
        }
        return true;
#else
        return false;
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
    }

/* ============================================================
 * Helpers for DMA-BUF UMEM registration and
 * NIC UAR → GPU VA mapping via nic_bar_bridge or igub_vmem.
 * ============================================================*/
#if ISHMEMI_HAS_MLX5DV_HEADER

/* UAR bridge: nic_bar_bridge ioctl definitions (must match kernel module) */
#define NIC_BAR_BRIDGE_MAGIC 'N'
    struct nic_bar_export_request {
        uint64_t phys_addr;
        uint64_t size;
        int32_t dmabuf_fd;
        uint32_t flags; /* bit 0: EXPORT_FLAG_MMIO - mark region as uncached device MMIO */
        uint32_t vendor;
        uint32_t devid;
    };
#define NIC_BAR_EXPORT_FLAG_MMIO 0x1
#define NIC_BAR_BRIDGE_EXPORT    _IOWR(NIC_BAR_BRIDGE_MAGIC, 1, struct nic_bar_export_request)

    /*
     * Register a USM buffer with NIC via DMA-BUF umem.
     * Exports DMA-BUF fd from L0, then passes to mlx5dv_devx_umem_reg_ex.
     */
    static mlx5dv_devx_umem *devx_umem_reg_dmabuf(ibv_context *ctx, void *ptr, size_t size,
                                                  uint32_t access,
                                                  mlx5dv_devx_umem_reg_ex_fn reg_ex_fn)
    {
        if (!reg_ex_fn) return nullptr;

        int fd = -1;
        int rc = ishmemi_usm_get_dmabuf_fd(ptr, &fd);
        if (rc != 0 || fd < 0) {
            ISHMEM_WARN_MSG("devx_umem_reg_dmabuf: failed to get DMA-BUF fd for %p\n", ptr);
            return nullptr;
        }

        mlx5dv_devx_umem_in umem_in = {};
        umem_in.addr = nullptr; /* offset within DMA-BUF, NOT user VA */
        umem_in.size = size;
        umem_in.access = access;
        umem_in.pgsz_bitmap = UINT64_MAX & ~(4096ULL - 1);
        umem_in.dmabuf_fd = fd;
        umem_in.comp_mask = MLX5DV_UMEM_MASK_DMABUF;
        mlx5dv_devx_umem *umem = reg_ex_fn(ctx, &umem_in);
        if (!umem) {
            ISHMEM_WARN_MSG("devx_umem_reg_dmabuf: umem_reg_ex failed: %s (fd=%d size=%zu)\n",
                            strerror(errno), fd, size);
        }
        /* fd belongs to Level Zero; see ishmemi_usm_get_dmabuf_fd */
        return umem;
    }

    /*
     * Read NIC BAR0 physical address from sysfs resource file.
     * The first line in /sys/bus/pci/devices/<BDF>/resource is BAR0.
     */
    static int get_nic_bar0_phys(const char *pci_bdf, uint64_t *phys_addr, uint64_t *bar_size)
    {
        if (!pci_bdf || !phys_addr || !bar_size) return -1;
        char path[256];
        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource", pci_bdf);
        FILE *f = fopen(path, "r");
        if (!f) return -1;
        uint64_t start = 0, end = 0, flags = 0;
        if (fscanf(f, "0x%lx 0x%lx 0x%lx", &start, &end, &flags) != 3) {
            fclose(f);
            return -1;
        }
        fclose(f);
        if (start == 0 || end <= start) return -1;
        *phys_addr = start;
        *bar_size = end - start + 1;
        return 0;
    }

    static int get_nic_pci_ids(const char *pci_bdf, uint32_t *vendor, uint32_t *devid)
    {
        if (!pci_bdf || !vendor || !devid) return -1;

        char path[256];
        FILE *f = nullptr;

        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/vendor", pci_bdf);
        f = fopen(path, "r");
        if (!f || fscanf(f, "%x", vendor) != 1) {
            if (f) fclose(f);
            return -1;
        }
        fclose(f);

        snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/device", pci_bdf);
        f = fopen(path, "r");
        if (!f || fscanf(f, "%x", devid) != 1) {
            if (f) fclose(f);
            return -1;
        }
        fclose(f);

        return 0;
    }

#if ISHMEM_HAS_XE_DRM
    /*
     * Map NIC MMIO (UAR) region to a GPU pointer in the Level Zero address space.
     *
     * DESIGN CHALLENGE:
     * ================================================================
     * Two conflicting requirements:
     * A) UAR must be UNMAPPED UNCACHED (Write-Combining) for doorbell semantics
     * B) Pointer must be valid in SYCL kernel's Level Zero VM, not a side VM
     *
     * PREVIOUS APPROACH (xe DRM):
     *   - Used: pat_index=1 (WC) binding in separate xe VM
     *   - Gain: ✓ Uncached guaranteed
     *   - Loss: ✗ VA = 0x200000000 not in SYCL kernel VM → page fault → device-lost
     *
     * CURRENT APPROACH (Level Zero IPC import):
     *   - Use: nic_bar_bridge export with MMIO flag + zeMemOpenIpcHandle import
     *   - Gain: ✓ VA valid in SYCL kernel's VM
     *   - Hope: ✓ Drivers respect MMIO/uncached semantics
     *   - Risk: ? If drivers ignore MMIO hint → cached access → CQ hangs
     *
     * MITIGATION: We explicitly mark export as MMIO (flag bit 0).
     * Downstream drivers (xe, Level Zero) should respect BAR regions as uncached.
     * This is a reasonable assumption but not formally guaranteed by all drivers.
     *
     * Flow: nic_bar_bridge export (MMIO flag) -> DMA-BUF fd -> zeMemOpenIpcHandle
     * Returns a Level Zero device pointer on success, 0 on failure.
     */
    static uintptr_t map_uar_to_gpu_va_xe(uint64_t uar_phys, uint64_t uar_size)
    {
        /* Step 1: Export NIC BAR region as DMA-BUF */
        int bridge_fd = open("/dev/nic_bar_bridge", O_RDWR);
        if (bridge_fd < 0) {
            ISHMEM_WARN_MSG("UAR xe-map: cannot open /dev/nic_bar_bridge: %s\n", strerror(errno));
            return 0;
        }
        struct nic_bar_export_request req = {};
        req.phys_addr = uar_phys;
        req.size = uar_size;
        req.flags = NIC_BAR_EXPORT_FLAG_MMIO; /* Mark as MMIO so kernel/drivers know
                                                 to apply uncached/WC semantics */
        if (get_nic_pci_ids(ishmemi_ibgda_state.nic_bdf, &req.vendor, &req.devid) != 0) {
            ISHMEM_WARN_MSG(
                "UAR xe-map: cannot read NIC PCI IDs for BDF=%s\n",
                ishmemi_ibgda_state.nic_bdf[0] ? ishmemi_ibgda_state.nic_bdf : "unknown");
            close(bridge_fd);
            return 0;
        }
        ISHMEM_DEBUG_MSG(
            "UAR xe-map: nic_bar_bridge export BDF=%s vendor=0x%04x devid=0x%04x "
            "phys=0x%lx size=0x%lx\n",
            ishmemi_ibgda_state.nic_bdf, req.vendor, req.devid, (unsigned long) req.phys_addr,
            (unsigned long) req.size);
        if (ioctl(bridge_fd, NIC_BAR_BRIDGE_EXPORT, &req) < 0) {
            ISHMEM_WARN_MSG("UAR xe-map: NIC_BAR_BRIDGE_EXPORT failed: %s\n", strerror(errno));
            close(bridge_fd);
            return 0;
        }
        close(bridge_fd);
        int dmabuf_fd = req.dmabuf_fd;

        /* Step 2: Import DMA-BUF into the active Level Zero context.
         * This produces a pointer that SYCL kernels can legally dereference. */
        ze_ipc_mem_handle_t ipc_handle = {};
        ::memcpy(&ipc_handle, &dmabuf_fd, sizeof(int));

        void *gpu_ptr = nullptr;
        ze_result_t zrc =
            zeMemOpenIpcHandle(ishmemi_ze_context, ishmemi_gpu_device, ipc_handle, 0, &gpu_ptr);
        if ((zrc != ZE_RESULT_SUCCESS) || (gpu_ptr == nullptr)) {
            ISHMEM_WARN_MSG("UAR xe-map: zeMemOpenIpcHandle failed: 0x%x\n", zrc);
            close(dmabuf_fd);
            return 0;
        }

        ISHMEM_DEBUG_MSG("UAR xe-map: NIC MMIO phys=0x%lx -> L0 ptr=%p via IPC import\n",
                         (unsigned long) uar_phys, gpu_ptr);

        close(dmabuf_fd);
        return reinterpret_cast<uintptr_t>(gpu_ptr);
    }

/* ── igub_vmem (intel_gpu_uar_bridge) ioctl definitions ─────────────── */
#define IGUB_VMEM_MAGIC 'g'
    struct igub_pci_bar_export_data {
        int domain;
        int bus;
        int dev;
        int func;
        int bar;
        uint64_t offset;
        uint64_t size;
        struct {
            int nents;
            uint64_t addrs[8];
            uint64_t sz[8];
        } pfn_list;
        int fd;
    };
#define IGUB_VMEM_IOCTL_EXPORT_PCI_BAR _IOWR(IGUB_VMEM_MAGIC, 2, struct igub_pci_bar_export_data)

    /*
     * Map NIC MMIO (UAR) region to GPU via igub_vmem (/dev/igub_vmem).
     *
     * Same DMA-BUF → zeMemOpenIpcHandle import approach as the nic_bar_bridge
     * path, but uses the igub_vmem kernel module with a PCI BDF-based ioctl
     * that validates the BAR region before export.
     *
     * Flow: igub_vmem export (BDF + BAR0 + offset) → DMA-BUF fd → zeMemOpenIpcHandle
     */
    static uintptr_t map_uar_to_gpu_va_igub(uint64_t uar_phys, uint64_t uar_size,
                                            const char *nic_bdf, uint64_t bar0_phys)
    {
        /* Parse NIC BDF  (format: "0000:XX:XX.X") */
        unsigned int domain = 0, bus = 0, dev = 0, func = 0;
        if (!nic_bdf || sscanf(nic_bdf, "%x:%x:%x.%x", &domain, &bus, &dev, &func) != 4) {
            ISHMEM_WARN_MSG("UAR igub-map: cannot parse NIC BDF '%s'\n",
                            nic_bdf ? nic_bdf : "(null)");
            return 0;
        }

        int igub_fd = open("/dev/igub_vmem", O_RDWR);
        if (igub_fd < 0) {
            ISHMEM_WARN_MSG("UAR igub-map: cannot open /dev/igub_vmem: %s\n", strerror(errno));
            return 0;
        }

        struct igub_pci_bar_export_data req = {};
        req.domain = static_cast<int>(domain);
        req.bus = static_cast<int>(bus);
        req.dev = static_cast<int>(dev);
        req.func = static_cast<int>(func);
        req.bar = 0;                       /* BAR0 */
        req.offset = uar_phys - bar0_phys; /* offset within BAR0 */
        req.size = uar_size;

        if (ioctl(igub_fd, IGUB_VMEM_IOCTL_EXPORT_PCI_BAR, &req) < 0) {
            ISHMEM_WARN_MSG(
                "UAR igub-map: IGUB_VMEM_IOCTL_EXPORT_PCI_BAR failed: %s "
                "(BDF=%04x:%02x:%02x.%x off=0x%lx size=0x%lx)\n",
                strerror(errno), domain, bus, dev, func, (unsigned long) req.offset,
                (unsigned long) req.size);
            close(igub_fd);
            return 0;
        }
        close(igub_fd);
        int dmabuf_fd = req.fd;

        /* Import DMA-BUF into Level Zero via zeMemAllocDevice + external memory
         * import descriptor.  This is the correct API for importing external MMIO
         * DMA-BUFs (as used by intel_gpu_uar_bridge).  zeMemOpenIpcHandle is for
         * inter-process GPU memory sharing and does NOT correctly handle MMIO
         * regions — writes may never reach the peer PCIe device. */
        ze_external_memory_import_fd_t import_fd_desc = {};
        import_fd_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
        import_fd_desc.pNext = nullptr;
        import_fd_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
        import_fd_desc.fd = dmabuf_fd;

        ze_device_mem_alloc_desc_t dev_alloc_desc = {};
        dev_alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dev_alloc_desc.pNext = &import_fd_desc;
        dev_alloc_desc.flags = 0;
        dev_alloc_desc.ordinal = 0;

        void *gpu_ptr = nullptr;
        ze_result_t zrc = zeMemAllocDevice(ishmemi_ze_context, &dev_alloc_desc, uar_size, 0,
                                           ishmemi_gpu_device, &gpu_ptr);
        if ((zrc != ZE_RESULT_SUCCESS) || (gpu_ptr == nullptr)) {
            ISHMEM_WARN_MSG("UAR igub-map: zeMemAllocDevice(external DMA-BUF) failed: 0x%x\n", zrc);
            close(dmabuf_fd);
            return 0;
        }

        ISHMEM_DEBUG_MSG(
            "UAR igub-map: NIC MMIO phys=0x%lx -> L0 ptr=%p via igub_vmem (zeMemAllocDevice)\n",
            (unsigned long) uar_phys, gpu_ptr);

        close(dmabuf_fd);
        return reinterpret_cast<uintptr_t>(gpu_ptr);
    }

    /*
     * Map NIC UAR MMIO to GPU VA via mlx5dv_devx_uar_export_dmabuf_fd (rdma-core >= v62).
     *
     * This is the preferred path when available — it eliminates the need for
     * nic_bar_bridge or igub_vmem kernel modules entirely.  The rdma-core library
     * itself exports the UAR page as a DMA-BUF fd that we import into Level Zero.
     *
     * Flow: mlx5dv_devx_uar_export_dmabuf_fd(uar) → DMA-BUF fd → zeMemAllocDevice(import)
     *
     * Returns GPU VA on success, 0 on failure.
     */
    static uintptr_t map_uar_to_gpu_va_rdma_core(mlx5dv_devx_uar *uar)
    {
        if (uar == nullptr || ishmemi_ibgda_state.mlx5_handle == nullptr) {
            return 0;
        }

        auto pfn_export = reinterpret_cast<mlx5dv_devx_uar_export_dmabuf_fd_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_uar_export_dmabuf_fd"));
        if (pfn_export == nullptr) {
            return 0;
        }

        size_t uar_length = 0;
        int dmabuf_fd = pfn_export(uar, &uar_length);
        if (dmabuf_fd < 0) {
            ISHMEM_WARN_MSG("UAR rdma-core: mlx5dv_devx_uar_export_dmabuf_fd failed: %s\n",
                            strerror(errno));
            return 0;
        }
        if (uar_length == 0) {
            uar_length = 4096; /* UAR page is always 4KB */
        }

        /* Import DMA-BUF fd into Level Zero via zeMemAllocDevice with external import descriptor */
        ze_external_memory_import_fd_t import_fd_desc = {};
        import_fd_desc.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
        import_fd_desc.pNext = nullptr;
        import_fd_desc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
        import_fd_desc.fd = dmabuf_fd;

        ze_device_mem_alloc_desc_t dev_alloc_desc = {};
        dev_alloc_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dev_alloc_desc.pNext = &import_fd_desc;
        dev_alloc_desc.flags = 0;
        dev_alloc_desc.ordinal = 0;

        void *gpu_ptr = nullptr;
        ze_result_t zrc = zeMemAllocDevice(ishmemi_ze_context, &dev_alloc_desc, uar_length, 0,
                                           ishmemi_gpu_device, &gpu_ptr);
        if ((zrc != ZE_RESULT_SUCCESS) || (gpu_ptr == nullptr)) {
            ISHMEM_WARN_MSG("UAR rdma-core: zeMemAllocDevice(DMA-BUF import) failed: 0x%x\n", zrc);
            close(dmabuf_fd);
            return 0;
        }

        ISHMEM_DEBUG_MSG(
            "UAR rdma-core: uar=%p length=%zu -> L0 ptr=%p via "
            "mlx5dv_devx_uar_export_dmabuf_fd\n",
            reinterpret_cast<void *>(uar), uar_length, gpu_ptr);

        close(dmabuf_fd);
        return reinterpret_cast<uintptr_t>(gpu_ptr);
    }

#endif /* ISHMEM_HAS_XE_DRM */

    /*
     * GPU-side memory fill via Level Zero immediate command list.
     * Needed for device memory (VRAM) which is not CPU-accessible.
     */
    static void devx_gpu_memset(void *dev_ptr, uint8_t val, size_t size)
    {
        ze_command_queue_desc_t cq_desc = {};
        cq_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        cq_desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        ze_command_list_handle_t cl = nullptr;
        ze_result_t rc =
            zeCommandListCreateImmediate(ishmemi_ze_context, ishmemi_gpu_device, &cq_desc, &cl);
        if (rc != ZE_RESULT_SUCCESS || !cl) {
            ISHMEM_WARN_MSG("devx_gpu_memset: zeCommandListCreateImmediate failed: 0x%x\n", rc);
            return;
        }
        uint8_t pattern = val;
        rc = zeCommandListAppendMemoryFill(cl, dev_ptr, &pattern, 1, size, nullptr, 0, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            ISHMEM_WARN_MSG("devx_gpu_memset: zeCommandListAppendMemoryFill failed: 0x%x\n", rc);
        }
        zeCommandListDestroy(cl);
    }

#endif /* ISHMEMI_HAS_MLX5DV_HEADER */

    /* ============================================================
     * DEVX-based NIC QP initialisation — GPU device memory path.
     *
     * Memory strategy (best → fallback):
     *   A. zeMemAllocDevice  (true GPU VRAM, GPU-local bandwidth)
     *      + L0 DMA-buf export (ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)
     *      + mlx5dv_devx_umem_reg_ex(dmabuf_fd=…, MLX5DV_UMEM_MASK_DMABUF)
     *      ⇒ NIC DMAs WQEs via PCIe P2P without CPU page-table involvement
     *      ⇒ GPU kernel writes WQEs at full GPU-local bandwidth
     *   B. zeMemAllocHost (fallback, pinned host memory)
     *      + mlx5dv_devx_umem_reg (CPU-VA path, get_user_pages)
     *      ⇒ GPU can still write (shared VA), NIC DMA via host DRAM
     *
     * Why plain mlx5dv_devx_umem_reg cannot take a GPU VA:
     *   It calls get_user_pages() in the RDMA kernel driver, which requires
     *   the address to be present in the CPU's page table.
     *   zeMemAllocDevice places pages in GPU VRAM with no CPU PTE by default.
     *   Solution: export a DMA-buf fd from the GPU driver,
     *   then pass it to mlx5dv_devx_umem_reg_ex — this bypasses
     *   get_user_pages() and uses the DMA-buf framework instead.
     * ============================================================*/
    [[maybe_unused]] bool ishmemi_ibgda_init_nic_qps_devx()
    {
#if !ISHMEMI_HAS_MLX5DV_HEADER
        return false;
#else
        ibv_context *ctx = ishmemi_ibgda_state.nic_ctx;
        if ((ctx == nullptr) || (ishmemi_ibgda_state.nic_pd == nullptr) ||
            (ishmemi_ibgda_state.nic_cq == nullptr) ||
            (ishmemi_ibgda_state.nic_wq_counters == nullptr)) {
            return false;
        }

        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        if (n_pes == 0) return false;
        uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
        size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);

        /* GPU BDF should already be detected by probe_mlx5dv_uar().
         * Fall back to env var only if still empty. */
        if (ishmemi_ibgda_state.gpu_bdf_hint[0] == '\0') {
            const char *gpu_bdf_env = getenv("ISHMEM_IBGDA_GPU_BDF");
            std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                          sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "%s",
                          (gpu_bdf_env && gpu_bdf_env[0]) ? gpu_bdf_env : "unknown");
        }
        ISHMEM_DEBUG_MSG(
            "IBGDA DEVX endpoints: GPU BDF=%s <-> NIC BDF=%s (ibdev=%s)\n",
            ishmemi_ibgda_state.gpu_bdf_hint,
            ishmemi_ibgda_state.nic_bdf[0] ? ishmemi_ibgda_state.nic_bdf : "unknown",
            ishmemi_ibgda_state.nic_ibdev_name[0] ? ishmemi_ibgda_state.nic_ibdev_name : "unknown");

        /* ── Load DEVX function pointers ──────────────────────────────── */
        auto mlx5dv_devx_umem_reg = reinterpret_cast<mlx5dv_devx_umem_reg_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_umem_reg"));
        auto mlx5dv_devx_alloc_uar = reinterpret_cast<mlx5dv_devx_alloc_uar_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_alloc_uar"));
        /* reg_ex: accepts mlx5dv_devx_umem_in with optional DMA-buf fd.
         * Available in rdma-core >= 35.  NULL on older libibmlx5. */
        auto mlx5dv_devx_umem_reg_ex = reinterpret_cast<mlx5dv_devx_umem_reg_ex_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_umem_reg_ex"));
        auto mlx5dv_devx_umem_dereg = reinterpret_cast<mlx5dv_devx_umem_dereg_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_umem_dereg"));
        auto mlx5dv_devx_obj_create = reinterpret_cast<mlx5dv_devx_obj_create_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_obj_create"));
        auto mlx5dv_devx_obj_destroy = reinterpret_cast<mlx5dv_devx_obj_destroy_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_obj_destroy"));
        auto mlx5dv_devx_obj_modify = reinterpret_cast<mlx5dv_devx_obj_modify_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_obj_modify"));
        auto mlx5dv_init_obj = reinterpret_cast<mlx5dv_init_obj_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_init_obj"));

        (void) mlx5dv_devx_umem_dereg; /* used in free path only */
        (void) mlx5dv_devx_obj_destroy;

        if (!mlx5dv_devx_umem_reg || !mlx5dv_devx_alloc_uar || !mlx5dv_devx_obj_create ||
            !mlx5dv_devx_obj_modify || !mlx5dv_init_obj) {
            ISHMEM_WARN_MSG(
                "IBGDA DEVX NIC QP: missing mlx5dv_devx symbol(s) — "
                "falling back to high-level QP path\n");
            return false;
        }

        /* Determine whether we can use GPU device memory (DMA-buf path).
         * Requirements:
         *   - mlx5dv_devx_umem_reg_ex must be present (rdma-core >= 35)
         *   - Intel GPU driver (XE / i915) must support DMA-buf PRIME export
         *     (checked lazily per-allocation via zeMemGetAllocProperties)    */
        [[maybe_unused]] const bool have_dmabuf_api = (mlx5dv_devx_umem_reg_ex != nullptr);

        /* ── Query PDN from Protection Domain ───────────────────────── */
        mlx5dv_pd dv_pd = {};
        mlx5dv_obj obj_pd = {};
        obj_pd.pd.in = ishmemi_ibgda_state.nic_pd;
        obj_pd.pd.out = &dv_pd;
        if (mlx5dv_init_obj(&obj_pd, MLX5DV_OBJ_PD) != 0) {
            ISHMEM_WARN_MSG("IBGDA DEVX NIC QP: mlx5dv_init_obj(PD) failed\n");
            return false;
        }
        const uint32_t pdn = dv_pd.pdn;

        /* ── Query CQN from send/recv CQ ────────────────────────────── */
        mlx5dv_cq dv_cq = {};
        mlx5dv_obj obj_cq = {};
        obj_cq.cq.in = ishmemi_ibgda_state.nic_cq;
        obj_cq.cq.out = &dv_cq;
        if (mlx5dv_init_obj(&obj_cq, MLX5DV_OBJ_CQ) != 0) {
            ISHMEM_WARN_MSG("IBGDA DEVX NIC QP: mlx5dv_init_obj(CQ) failed\n");
            return false;
        }
        const uint32_t cqn = dv_cq.cqn;

        /* ── Allocate per-QP-slot pointer arrays ───────────────────── */
        ishmemi_ibgda_state.nic_devx_qps = new (std::nothrow) mlx5dv_devx_obj *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_devx_uars = new (std::nothrow) mlx5dv_devx_uar *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_sq_umems = new (std::nothrow) mlx5dv_devx_umem *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_dbr_umems =
            new (std::nothrow) mlx5dv_devx_umem *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_sq_bufs = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_dbr_bufs = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_uar_imports = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_uar_ipc_ptrs = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_qpns = new (std::nothrow) uint32_t[total_qp_slots]{};
        /* Per-QP-slot DEVX CQ arrays */
        ishmemi_ibgda_state.nic_devx_cqs = new (std::nothrow) mlx5dv_devx_obj *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_cq_umems = new (std::nothrow) mlx5dv_devx_umem *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_cq_dbr_umems =
            new (std::nothrow) mlx5dv_devx_umem *[total_qp_slots] {};
        ishmemi_ibgda_state.nic_cq_bufs = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_cq_dbr_bufs = new (std::nothrow) void *[total_qp_slots]{};
        ishmemi_ibgda_state.nic_cqns = new (std::nothrow) uint32_t[total_qp_slots]{};

        if (!ishmemi_ibgda_state.nic_devx_qps || !ishmemi_ibgda_state.nic_devx_uars ||
            !ishmemi_ibgda_state.nic_sq_umems || !ishmemi_ibgda_state.nic_dbr_umems ||
            !ishmemi_ibgda_state.nic_sq_bufs || !ishmemi_ibgda_state.nic_dbr_bufs ||
            !ishmemi_ibgda_state.nic_uar_imports || !ishmemi_ibgda_state.nic_uar_ipc_ptrs ||
            !ishmemi_ibgda_state.nic_qpns || !ishmemi_ibgda_state.nic_devx_cqs ||
            !ishmemi_ibgda_state.nic_cq_umems || !ishmemi_ibgda_state.nic_cq_dbr_umems ||
            !ishmemi_ibgda_state.nic_cq_bufs || !ishmemi_ibgda_state.nic_cq_dbr_bufs ||
            !ishmemi_ibgda_state.nic_cqns) {
            ISHMEM_WARN_MSG("IBGDA DEVX NIC QP: out-of-memory allocating PE arrays\n");
            ishmemi_ibgda_free_nic_qps();
            return false;
        }

        /* mlx5 WQE building-block = 64 B; depth must be power-of-2 */
        static_assert(
            (ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE & (ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE - 1)) == 0,
            "ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE must be a power of 2");
        constexpr uint32_t MLX5_SEND_WQE_BB_BYTES = 64u;
        constexpr uint32_t NUM_WQEBB = ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE;
        /* log2(16384) = 14 — update if NUM_WQEBB changes */
        constexpr uint32_t LOG_SQ_SIZE = 14u;
        static_assert((1u << LOG_SQ_SIZE) == NUM_WQEBB, "LOG_SQ_SIZE does not match NUM_WQEBB");
        constexpr size_t SQ_BUF_BYTES = static_cast<size_t>(NUM_WQEBB) * MLX5_SEND_WQE_BB_BYTES;
        constexpr size_t DBR_BUF_BYTES = 8u; /* 2 × uint32: [31:0]=RQ_counter [63:32]=SQ_counter */
        constexpr uint32_t NUM_CQE = 256u; /* CQ ring size — collapsed CQ overwrites single slot */
        constexpr uint32_t LOG_CQ_SIZE = 8u; /* log2(256) */
        static_assert((1u << LOG_CQ_SIZE) == NUM_CQE, "LOG_CQ_SIZE does not match NUM_CQE");
        constexpr uint32_t UMEM_ACCESS = IBV_ACCESS_LOCAL_WRITE;
        auto dump_hex_bytes = [](const char *tag, const uint8_t *buf, size_t len) {
            if ((tag == nullptr) || (buf == nullptr) || (len == 0)) {
                return;
            }
            const size_t dump_len = std::min<size_t>(len, 64u);
            for (size_t off = 0; off < dump_len; off += 16) {
                const size_t rem = std::min<size_t>(16u, dump_len - off);
                char line[128] = {};
                int n = std::snprintf(line, sizeof(line), "%s +0x%02zx:", tag, off);
                for (size_t i = 0; (i < rem) && (n > 0) && (static_cast<size_t>(n) < sizeof(line));
                     ++i) {
                    n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %02x",
                                       static_cast<unsigned>(buf[off + i]));
                }
                ISHMEM_WARN_MSG("%s\n", line);
            }
        };

        /* ── Step 1 helper: Allocate SQ + DBR buffers ───────────────────
         * Pure IBGDA: SQ and DBR MUST reside in GPU VRAM (device memory).
         *   - GPU kernel writes WQEs directly at full local bandwidth.
         *   - NIC reads SQ via PCIe P2P DMA from VRAM.
         *   - Buffers must be zero-filled via devx_gpu_memset to prevent NIC from
         *     reading garbage VRAM as WQEs (root cause of SIGSEGV in libmpi.so).
         * This matches myishmem: ishmemi_usm_alloc_device + devx_gpu_memset.
         *
         * DBR_BUF_BYTES is rounded up to MIN_USM_ALLOC_SIZE (64 KiB) to satisfy
         * Level Zero minimum alignment / DMA-BUF export constraints.
         */
        constexpr size_t MIN_USM_ALLOC_SIZE = 65536u; /* same as myishmem MIN_USM_SIZE */
        const size_t ACTUAL_SQ_ALLOC = std::max<size_t>(SQ_BUF_BYTES, MIN_USM_ALLOC_SIZE);
        const size_t ACTUAL_DBR_ALLOC = MIN_USM_ALLOC_SIZE; /* always full page for DMA-BUF */
        const size_t ACTUAL_CQ_ALLOC =
            std::max<size_t>(static_cast<size_t>(NUM_CQE) * 64u, MIN_USM_ALLOC_SIZE);

        /* ── Query EQN for DEVX CQ (required for CQ → EQ wiring) ────── */
        auto mlx5dv_devx_query_eqn = reinterpret_cast<mlx5dv_devx_query_eqn_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_query_eqn"));
        uint32_t eqn = 0;
        if (mlx5dv_devx_query_eqn && mlx5dv_devx_query_eqn(ctx, 0, &eqn) == 0) {
            ISHMEM_DEBUG_MSG("IBGDA DEVX CQ: query_eqn(0) = %u\n", eqn);
        } else {
            ISHMEM_WARN_MSG(
                "IBGDA DEVX CQ: mlx5dv_devx_query_eqn failed (errno=%d); "
                "CQ creation may fail\n",
                errno);
        }

        /* Shared CQ UAR (not GPU-mapped, only for CQ doorbell by NIC side) */
        ishmemi_ibgda_state.nic_devx_cq_uar =
            mlx5dv_devx_alloc_uar(ctx, static_cast<int>(MLX5DV_UAR_ALLOC_TYPE_NC));
        if (ishmemi_ibgda_state.nic_devx_cq_uar == nullptr) {
            ISHMEM_WARN_MSG("IBGDA DEVX CQ: alloc_uar for CQ failed\n");
            ishmemi_ibgda_free_nic_qps();
            return false;
        }

        auto alloc_buffers_for_pe = [&](size_t pe, void **out_sq_buf, void **out_dbr_buf,
                                        bool *out_using_device_mem) -> bool {
            if ((out_sq_buf == nullptr) || (out_dbr_buf == nullptr) ||
                (out_using_device_mem == nullptr)) {
                return false;
            }

            void *sq_buf = nullptr;
            void *dbr_buf = nullptr;

            ISHMEM_DEBUG_MSG(
                "IBGDA DEVX STAGE rank=%d pe=%zu: alloc_device begin "
                "(SQ=%zu, DBR=%zu)\n",
                ishmemi_my_pe, pe, ACTUAL_SQ_ALLOC, ACTUAL_DBR_ALLOC);

            int rc1 = ishmemi_usm_alloc_device(&sq_buf, ACTUAL_SQ_ALLOC);
            int rc2 = ishmemi_usm_alloc_device(&dbr_buf, ACTUAL_DBR_ALLOC);
            if (rc1 != 0 || rc2 != 0 || !sq_buf || !dbr_buf) {
                if (sq_buf) ishmemi_usm_free(sq_buf);
                if (dbr_buf) ishmemi_usm_free(dbr_buf);
                ISHMEM_WARN_MSG(
                    "IBGDA DEVX NIC QP pe=%zu: ishmemi_usm_alloc_device "
                    "failed (rc1=%d rc2=%d)\n",
                    pe, rc1, rc2);
                return false;
            }

            /* Zero-fill VRAM buffers via Level Zero immediate command list.
             * This is CRITICAL: prevents NIC from reading uninitialized VRAM as
             * valid WQEs after QP reaches RTS state. myishmem does the same. */
            devx_gpu_memset(sq_buf, 0, ACTUAL_SQ_ALLOC);
            devx_gpu_memset(dbr_buf, 0, ACTUAL_DBR_ALLOC);
            ISHMEM_DEBUG_MSG(
                "IBGDA DEVX STAGE rank=%d pe=%zu: alloc_device + gpu_memset "
                "done sq=%p dbr=%p\n",
                ishmemi_my_pe, pe, sq_buf, dbr_buf);

            *out_sq_buf = sq_buf;
            *out_dbr_buf = dbr_buf;
            *out_using_device_mem = true; /* always device (VRAM) memory */
            return true;
        };

        /* ── Step 2 helper: Register one buffer as DEVX umem ─────────────
         * Preferred: devx_umem_reg_dmabuf for device memory (DMA-BUF path).
         * Host memory: mlx5dv_devx_umem_reg (CPU VA path). */
        auto umem_reg_one = [&](size_t pe, bool using_device_mem, void *buf, size_t bufsz,
                                mlx5dv_devx_umem **out_umem) -> bool {
            if (using_device_mem && mlx5dv_devx_umem_reg_ex) {
                *out_umem =
                    devx_umem_reg_dmabuf(ctx, buf, bufsz, UMEM_ACCESS, mlx5dv_devx_umem_reg_ex);
                if (*out_umem) return true;
                ISHMEM_WARN_MSG(
                    "IBGDA DEVX NIC QP pe=%zu: dmabuf umem_reg failed; "
                    "retrying as host-memory umem_reg\n",
                    pe);
            }
            *out_umem = mlx5dv_devx_umem_reg(ctx, buf, bufsz, UMEM_ACCESS);
            return (*out_umem != nullptr);
        };

        /* ── Step 2 helper (composite): Register SQ + DBR umems per slot ── */
        auto register_umems_for_slot = [&](size_t slot, void *sq_buf, void *dbr_buf,
                                           bool sq_using_device_mem,
                                           bool dbr_using_device_mem) -> bool {
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: umem_reg SQ begin (%s)\n",
                             ishmemi_my_pe, slot, sq_using_device_mem ? "DEVICE" : "HOST");
            if (!umem_reg_one(slot, sq_using_device_mem, sq_buf, SQ_BUF_BYTES,
                              &ishmemi_ibgda_state.nic_sq_umems[slot])) {
                ISHMEM_WARN_MSG("IBGDA DEVX NIC QP slot=%zu: umem_reg SQ failed (errno=%d)\n", slot,
                                errno);
                return false;
            }
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: umem_reg SQ done umem_id=%u\n",
                             ishmemi_my_pe, slot, ishmemi_ibgda_state.nic_sq_umems[slot]->umem_id);
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: umem_reg DBR begin (%s)\n",
                             ishmemi_my_pe, slot, dbr_using_device_mem ? "DEVICE" : "HOST");
            if (!umem_reg_one(slot, dbr_using_device_mem, dbr_buf, DBR_BUF_BYTES,
                              &ishmemi_ibgda_state.nic_dbr_umems[slot])) {
                ISHMEM_WARN_MSG("IBGDA DEVX NIC QP slot=%zu: umem_reg DBR failed (errno=%d)\n",
                                slot, errno);
                return false;
            }
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: umem_reg DBR done umem_id=%u\n",
                             ishmemi_my_pe, slot, ishmemi_ibgda_state.nic_dbr_umems[slot]->umem_id);

            ISHMEM_DEBUG_MSG(
                "IBGDA DEVX NIC QP slot=%zu: SQ=%s DBR=%s sq_umem_id=%u dbr_umem_id=%u\n", slot,
                sq_using_device_mem ? "DEVICE(DMA-buf)" : "HOST(pinned)",
                dbr_using_device_mem ? "DEVICE(DMA-buf)" : "HOST(pinned)",
                ishmemi_ibgda_state.nic_sq_umems[slot]->umem_id,
                ishmemi_ibgda_state.nic_dbr_umems[slot]->umem_id);
            ISHMEM_DEBUG_MSG("IBGDA DEVX NIC QP slot=%zu: buffers sq=%p dbr=%p\n", slot, sq_buf,
                             dbr_buf);
            return true;
        };

        /* ── Step 3/4/5 helper: CREATE_QP + RST2INIT + publish peer_ctx ─
         * Step 3: DEVX CREATE_QP
         * Step 4: DEVX RST2INIT
         * Step 5: Publish SQ/DBR/QPN into peer_ctx for device side use. */
        auto create_qp_for_slot = [&](size_t slot, void *sq_buf, void *dbr_buf) -> bool {
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: create_qp begin\n", ishmemi_my_pe,
                             slot);

            /* Per-QP UAR ownership (myishmem-aligned): each QP gets its own UAR page. */
            mlx5dv_devx_uar *slot_uar =
                mlx5dv_devx_alloc_uar(ctx, static_cast<int>(MLX5DV_UAR_ALLOC_TYPE_BF));
            uint32_t slot_uar_alloc_type = static_cast<uint32_t>(MLX5DV_UAR_ALLOC_TYPE_BF);
            if (slot_uar == nullptr) {
                slot_uar = mlx5dv_devx_alloc_uar(ctx, static_cast<int>(MLX5DV_UAR_ALLOC_TYPE_NC));
                slot_uar_alloc_type = static_cast<uint32_t>(MLX5DV_UAR_ALLOC_TYPE_NC);
            }
            if (slot_uar == nullptr) {
                ISHMEM_WARN_MSG("IBGDA DEVX NIC QP slot=%zu: failed to allocate UAR\n", slot);
                return false;
            }
            ishmemi_ibgda_state.nic_devx_uars[slot] = slot_uar;

            uint8_t cr_in[DEVX_ST_SZ_BYTES(create_qp_in)] = {};
            uint8_t cr_out[DEVX_ST_SZ_BYTES(create_qp_out)] = {};

            DEVX_SET(create_qp_in, cr_in, opcode, MLX5_CMD_OP_CREATE_QP);
            DEVX_SET(create_qp_in, cr_in, wq_umem_id,
                     ishmemi_ibgda_state.nic_sq_umems[slot]->umem_id);
            DEVX_SET64(create_qp_in, cr_in, wq_umem_offset, 0);
            DEVX_SET(create_qp_in, cr_in, wq_umem_valid, 1);

            void *qpc = DEVX_ADDR_OF(create_qp_in, cr_in, qpc);
            DEVX_SET(qpc, qpc, st, 0);
            DEVX_SET(qpc, qpc, pm_state, 3);
            DEVX_SET(qpc, qpc, pd, pdn);
            DEVX_SET(qpc, qpc, uar_page, static_cast<uint32_t>(slot_uar->page_id));
            /* Wire to per-slot DEVX CQ (VRAM, collapsed) instead of shared ibverbs CQ */
            const uint32_t slot_cqn =
                ishmemi_ibgda_state.nic_cqns[slot] ? ishmemi_ibgda_state.nic_cqns[slot] : cqn;
            DEVX_SET(qpc, qpc, cqn_snd, slot_cqn);
            DEVX_SET(qpc, qpc, cqn_rcv, slot_cqn);
            DEVX_SET(qpc, qpc, log_sq_size, LOG_SQ_SIZE);
            DEVX_SET(qpc, qpc, log_rq_size, 0);
            /* When inline RQ is disabled (log_rq_size=0), FW requires rq_type=SRQ
             * with a valid srqn — otherwise CREATE_QP returns BAD_PARAM_ERR. */
            if (ishmemi_ibgda_state.nic_srqn != 0) {
                DEVX_SET(qpc, qpc, rq_type, 0x1); /* SRQ mode */
                DEVX_SET(qpc, qpc, srqn_rmpn_xrqn, ishmemi_ibgda_state.nic_srqn);
            }
            /* Keep these explicit (even if zero) for FW compatibility across OFED/FW combos. */
            DEVX_SET(qpc, qpc, cs_req, 0);
            DEVX_SET(qpc, qpc, cs_res, 0);
            DEVX_SET(qpc, qpc, dbr_umem_valid, 1);
            DEVX_SET(qpc, qpc, dbr_umem_id, ishmemi_ibgda_state.nic_dbr_umems[slot]->umem_id);
            DEVX_SET64(qpc, qpc, dbr_addr, 0);
            DEVX_SET(qpc, qpc, user_index, static_cast<uint32_t>(slot));
            DEVX_SET(qpc, qpc, page_offset, 0);

            ishmemi_ibgda_state.nic_devx_qps[slot] =
                mlx5dv_devx_obj_create(ctx, cr_in, sizeof(cr_in), cr_out, sizeof(cr_out));
            if (ishmemi_ibgda_state.nic_devx_qps[slot] == nullptr) {
                const uint32_t fw_status = DEVX_GET(create_qp_out, cr_out, status);
                const uint32_t fw_syndrome = DEVX_GET(create_qp_out, cr_out, syndrome);
                ISHMEM_WARN_MSG(
                    "IBGDA DEVX NIC QP slot=%zu: mlx5dv_devx_obj_create failed "
                    "(errno=%d fw_status=0x%x fw_syndrome=0x%x pdn=%u cqn=%u uar_page=%u "
                    "sq_umem_id=%u dbr_umem_id=%u log_sq=%u)\n",
                    slot, errno, fw_status, fw_syndrome, pdn, cqn,
                    static_cast<uint32_t>(slot_uar->page_id),
                    ishmemi_ibgda_state.nic_sq_umems[slot]->umem_id,
                    ishmemi_ibgda_state.nic_dbr_umems[slot]->umem_id, LOG_SQ_SIZE);
                dump_hex_bytes("IBGDA DEVX create_qp_out", cr_out, sizeof(cr_out));
                return false;
            }
            ishmemi_ibgda_state.nic_qpns[slot] = DEVX_GET(create_qp_out, cr_out, qpn);
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: create_qp done qpn=0x%x\n",
                             ishmemi_my_pe, slot, ishmemi_ibgda_state.nic_qpns[slot]);

            uint8_t r2i_in[DEVX_ST_SZ_BYTES(rst2init_qp_in)] = {};
            uint8_t r2i_out[DEVX_ST_SZ_BYTES(rst2init_qp_out)] = {};
            DEVX_SET(rst2init_qp_in, r2i_in, opcode, MLX5_CMD_OP_RST2INIT_QP);
            DEVX_SET(rst2init_qp_in, r2i_in, qpn, ishmemi_ibgda_state.nic_qpns[slot]);

            void *r2i_qpc = DEVX_ADDR_OF(rst2init_qp_in, r2i_in, qpc);
            DEVX_SET(qpc, r2i_qpc, pm_state, 3);
            DEVX_SET(qpc, r2i_qpc, primary_address_path.vhca_port_num, 1);
            DEVX_SET(qpc, r2i_qpc, rwe, 1);
            DEVX_SET(qpc, r2i_qpc, rre, 1);
            DEVX_SET(qpc, r2i_qpc, rae, 1); /* remote atomic enable */
            DEVX_SET(qpc, r2i_qpc, atomic_mode,
                     3); /* MLX5_ATOMIC_MODE_8B: extended 64-bit atomics */

            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: rst2init begin\n", ishmemi_my_pe,
                             slot);
            int r = mlx5dv_devx_obj_modify(ishmemi_ibgda_state.nic_devx_qps[slot], r2i_in,
                                           sizeof(r2i_in), r2i_out, sizeof(r2i_out));
            if (r != 0) {
                ISHMEM_WARN_MSG(
                    "IBGDA DEVX NIC QP slot=%zu: RST2INIT failed ret=%d "
                    "syndrome=0x%x\n",
                    slot, r, DEVX_GET(rst2init_qp_out, r2i_out, syndrome));
                return false;
            }
            ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: rst2init done\n", ishmemi_my_pe,
                             slot);

            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_base_addr =
                reinterpret_cast<uintptr_t>(sq_buf);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_cnt_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_counters[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_commit_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_commit_counters[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_ready_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_ready_counters[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_seq_addr = reinterpret_cast<uintptr_t>(
                &ishmemi_ibgda_state
                     .nic_wq_slot_sequences[slot * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE]);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_db_lock_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_db_locks[slot]);
            ishmemi_ibgda_state.peer_ctx[slot].nic_db_record_addr =
                reinterpret_cast<uintptr_t>(dbr_buf);
            ishmemi_ibgda_state.peer_ctx[slot].nic_wq_slots = NUM_WQEBB;
            ishmemi_ibgda_state.peer_ctx[slot].sq_num = ishmemi_ibgda_state.nic_qpns[slot];
            ishmemi_ibgda_state.peer_ctx[slot].nic_uar_page_id =
                static_cast<uint32_t>(slot_uar->page_id);
            /* Populate per-slot DEVX CQ fields for GPU-side backpressure */
            if (ishmemi_ibgda_state.nic_cq_bufs && ishmemi_ibgda_state.nic_cq_bufs[slot]) {
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_buf =
                    reinterpret_cast<uintptr_t>(ishmemi_ibgda_state.nic_cq_bufs[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_dbr =
                    reinterpret_cast<uintptr_t>(ishmemi_ibgda_state.nic_cq_dbr_bufs[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_num_cqe = NUM_CQE;
                ishmemi_ibgda_state.peer_ctx[slot].nic_cq_ci = 0;
            }

            ISHMEM_DEBUG_MSG(
                "IBGDA DEVX NIC QP slot=%zu: qpn=0x%x sq_buf=%p dbr_buf=%p "
                "sq_umem_id=%u dbr_umem_id=%u uar_page=%u uar_type=%u\n",
                slot, ishmemi_ibgda_state.nic_qpns[slot], sq_buf, dbr_buf,
                ishmemi_ibgda_state.nic_sq_umems[slot]->umem_id,
                ishmemi_ibgda_state.nic_dbr_umems[slot]->umem_id,
                ishmemi_ibgda_state.peer_ctx[slot].nic_uar_page_id, slot_uar_alloc_type);

            return true;
        };

        for (size_t pe = 0; pe < n_pes; ++pe) {
            /* Skip self-PE: no RDMA QP to ourselves (matches myishmem). */
            if (static_cast<int>(pe) == ishmemi_my_pe) {
                continue;
            }

            for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;

                void *sq_buf = nullptr;
                void *dbr_buf = nullptr;
                bool using_device_mem = false;

                ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d pe=%zu qi=%u slot=%zu: loop begin\n",
                                 ishmemi_my_pe, pe, qi, slot);

                /* Step 1: allocate SQ/DBR buffers (always host pinned memory). */
                if (!alloc_buffers_for_pe(slot, &sq_buf, &dbr_buf, &using_device_mem)) {
                    ishmemi_ibgda_free_nic_qps();
                    return false;
                }
                ISHMEM_DEBUG_MSG(
                    "IBGDA DEVX STAGE rank=%d slot=%zu: step1 alloc done sq=%p dbr=%p "
                    "device_mem=%d\n",
                    ishmemi_my_pe, slot, sq_buf, dbr_buf, static_cast<int>(using_device_mem));

                ishmemi_ibgda_state.nic_sq_bufs[slot] = sq_buf;
                ishmemi_ibgda_state.nic_dbr_bufs[slot] = dbr_buf;

                /* Step 2: register SQ/DBR buffers to NIC as DEVX umems.
                 * Both SQ and DBR are in device VRAM (using_device_mem=true). */
                if (!register_umems_for_slot(slot, sq_buf, dbr_buf, true, true)) {
                    ishmemi_ibgda_free_nic_qps();
                    return false;
                }
                ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: step2 umem done\n",
                                 ishmemi_my_pe, slot);

                /* Step 2b: Create per-slot DEVX CQ (collapsed mode, cc=1).
                 * When host-CQ mode is enabled, the CQ lives in host-pinned memory so
                 * both the host polling thread and the GPU read wc_counter over PCIe;
                 * otherwise VRAM.
                 * CQ buf: filled with 0xFF (owner bit inverted).
                 * CQ DBR: zero-filled. */
                {
                    void *cq_buf = nullptr;
                    void *cq_dbr = nullptr;
                    bool cq_in_host_mem = ishmemi_ibgda_state.amo_host_cq_enabled;
                    if (cq_in_host_mem) {
                        /* Host-pinned memory with DMA-BUF export: accessible from CPU,
                         * GPU, and registrable as UMEM via the dmabuf path. */
                        int cq_rc1 = ishmemi_usm_alloc_host(&cq_buf, ACTUAL_CQ_ALLOC);
                        int cq_rc2 = ishmemi_usm_alloc_host(&cq_dbr, MIN_USM_ALLOC_SIZE);
                        if (cq_rc1 != 0 || cq_rc2 != 0 || !cq_buf || !cq_dbr) {
                            if (cq_buf) ishmemi_usm_free(cq_buf);
                            if (cq_dbr) ishmemi_usm_free(cq_dbr);
                            ISHMEM_WARN_MSG(
                                "IBGDA DEVX CQ slot=%zu: usm_alloc_host failed "
                                "(rc1=%d rc2=%d)\n",
                                slot, cq_rc1, cq_rc2);
                            ishmemi_ibgda_free_nic_qps();
                            return false;
                        }
                        ::memset(cq_buf, 0xFF, ACTUAL_CQ_ALLOC);
                        ::memset(cq_dbr, 0, MIN_USM_ALLOC_SIZE);
                    } else {
                        /* VRAM via DMA-BUF (default) */
                        int cq_rc1 = ishmemi_usm_alloc_device(&cq_buf, ACTUAL_CQ_ALLOC);
                        int cq_rc2 = ishmemi_usm_alloc_device(&cq_dbr, MIN_USM_ALLOC_SIZE);
                        if (cq_rc1 != 0 || cq_rc2 != 0 || !cq_buf || !cq_dbr) {
                            if (cq_buf) ishmemi_usm_free(cq_buf);
                            if (cq_dbr) ishmemi_usm_free(cq_dbr);
                            ISHMEM_WARN_MSG(
                                "IBGDA DEVX CQ slot=%zu: alloc_device failed "
                                "(rc1=%d rc2=%d)\n",
                                slot, cq_rc1, cq_rc2);
                            ishmemi_ibgda_free_nic_qps();
                            return false;
                        }
                        devx_gpu_memset(cq_buf, 0xFF, ACTUAL_CQ_ALLOC);
                        devx_gpu_memset(cq_dbr, 0, MIN_USM_ALLOC_SIZE);
                    }

                    ishmemi_ibgda_state.nic_cq_bufs[slot] = cq_buf;
                    ishmemi_ibgda_state.nic_cq_dbr_bufs[slot] = cq_dbr;

                    /* Register CQ buf/DBR as UMEM.
                     * Both host-dmabuf and device-dmabuf use the dmabuf registration path. */
                    if (!umem_reg_one(slot, true, cq_buf, ACTUAL_CQ_ALLOC,
                                      &ishmemi_ibgda_state.nic_cq_umems[slot])) {
                        ISHMEM_WARN_MSG("IBGDA DEVX CQ slot=%zu: umem_reg CQ buf failed\n", slot);
                        ishmemi_ibgda_free_nic_qps();
                        return false;
                    }
                    if (!umem_reg_one(slot, true, cq_dbr, MIN_USM_ALLOC_SIZE,
                                      &ishmemi_ibgda_state.nic_cq_dbr_umems[slot])) {
                        ISHMEM_WARN_MSG("IBGDA DEVX CQ slot=%zu: umem_reg CQ DBR failed\n", slot);
                        ishmemi_ibgda_free_nic_qps();
                        return false;
                    }

                    /* DEVX CREATE_CQ: collapsed CQ (cc=1, oi=1).
                     * log_page_size: host=0 (4KB pages), VRAM=9 (2MB pages). */
                    uint8_t cq_in[DEVX_ST_SZ_BYTES(create_cq_in)] = {};
                    uint8_t cq_out[DEVX_ST_SZ_BYTES(create_cq_out)] = {};

                    DEVX_SET(create_cq_in, cq_in, opcode, MLX5_CMD_OP_CREATE_CQ);
                    DEVX_SET(create_cq_in, cq_in, cq_umem_id,
                             ishmemi_ibgda_state.nic_cq_umems[slot]->umem_id);
                    DEVX_SET(create_cq_in, cq_in, cq_umem_valid, 1);
                    DEVX_SET64(create_cq_in, cq_in, cq_umem_offset, 0);

                    void *cqc = DEVX_ADDR_OF(create_cq_in, cq_in, cq_context);
                    DEVX_SET(cqc, cqc, dbr_umem_valid, 1);
                    DEVX_SET(cqc, cqc, dbr_umem_id,
                             ishmemi_ibgda_state.nic_cq_dbr_umems[slot]->umem_id);
                    DEVX_SET(cqc, cqc, cqe_sz, 0); /* 64B CQE */
                    DEVX_SET(cqc, cqc, cc, 1);     /* Collapsed CQ */
                    DEVX_SET(cqc, cqc, oi, 1);     /* Overrun ignore */
                    DEVX_SET(cqc, cqc, log_page_size,
                             cq_in_host_mem ? 0 : 9); /* host=4KB, VRAM=2MB */
                    DEVX_SET(cqc, cqc, log_cq_size, LOG_CQ_SIZE);
                    DEVX_SET(cqc, cqc, uar_page, ishmemi_ibgda_state.nic_devx_cq_uar->page_id);
                    DEVX_SET(cqc, cqc, c_eqn, eqn);
                    DEVX_SET64(cqc, cqc, dbr_addr, 0);

                    ishmemi_ibgda_state.nic_devx_cqs[slot] =
                        mlx5dv_devx_obj_create(ctx, cq_in, sizeof(cq_in), cq_out, sizeof(cq_out));
                    if (ishmemi_ibgda_state.nic_devx_cqs[slot] == nullptr) {
                        ISHMEM_WARN_MSG(
                            "IBGDA DEVX CQ slot=%zu: create_cq failed "
                            "(errno=%d cq_umem=%u cq_dbr_umem=%u eqn=%u)\n",
                            slot, errno, ishmemi_ibgda_state.nic_cq_umems[slot]->umem_id,
                            ishmemi_ibgda_state.nic_cq_dbr_umems[slot]->umem_id, eqn);
                        ishmemi_ibgda_free_nic_qps();
                        return false;
                    }
                    ishmemi_ibgda_state.nic_cqns[slot] = DEVX_GET(create_cq_out, cq_out, cqn);
                    ISHMEM_DEBUG_MSG("IBGDA DEVX CQ slot=%zu: created cqn=%u (collapsed, %s)\n",
                                     slot, ishmemi_ibgda_state.nic_cqns[slot],
                                     cq_in_host_mem ? "HOST" : "VRAM");
                }

                /* Step 3/4/5: create+init QP and publish GPU-visible addresses. */
                if (!create_qp_for_slot(slot, sq_buf, dbr_buf)) {
                    ishmemi_ibgda_free_nic_qps();
                    return false;
                }
                ISHMEM_DEBUG_MSG("IBGDA DEVX STAGE rank=%d slot=%zu: step3-5 done\n", ishmemi_my_pe,
                                 slot);
            } /* for each qi */
        } /* for each PE */

        ishmemi_ibgda_state.has_nic_qps = true;
        ishmemi_ibgda_state.devx_qp_mode = true;
        if (ishmemi_ibgda_state.device_ctx) {
            ishmemi_ibgda_state.device_ctx->vram_cq = 1;
        }
        ISHMEM_DEBUG_MSG(
            "IBGDA DEVX NIC QP: %zu RC QP(s) (%u per PE) created with GPU-accessible "
            "SQ/DBR (zeMemAllocDevice + DMA-buf umem_reg_ex preferred, "
            "zeMemAllocHost + umem_reg fallback); rkey/lkey pending provision_qps\n",
            total_qp_slots, qps_per_pe);
        return true;
#endif /* ISHMEMI_HAS_MLX5DV_HEADER */
    }

/* ── bnxt_re DV dlopen helpers (BNXT builds only) ── */
#if ISHMEMI_IBGDA_NIC_BNXT

    [[maybe_unused]] static bool ishmemi_ibgda_bnxt_dv_dlopen()
    {
        void *h = dlopen("libbnxt_re.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) {
            h = dlopen("/usr/local/lib/libbnxt_re.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!h) {
            ISHMEM_DEBUG_MSG("IBGDA bnxt DV: could not dlopen libbnxt_re.so: %s\n", dlerror());
            return false;
        }
        ishmemi_ibgda_state.bnxt_dv_handle = h;

#define BNXT_DLSYM(field, name)                                                                    \
    do {                                                                                           \
        ishmemi_ibgda_state.bnxt_dv.field =                                                        \
            reinterpret_cast<decltype(ishmemi_ibgda_state.bnxt_dv.field)>(                         \
                dlsym(h, "bnxt_re_dv_" #name));                                                    \
        if (!ishmemi_ibgda_state.bnxt_dv.field) {                                                  \
            ISHMEM_WARN_MSG("IBGDA bnxt DV: missing symbol bnxt_re_dv_%s\n", #name);               \
        }                                                                                          \
    } while (0)

        BNXT_DLSYM(init_obj, init_obj);
        BNXT_DLSYM(create_qp, create_qp);
        BNXT_DLSYM(destroy_qp, destroy_qp);
        BNXT_DLSYM(modify_qp, modify_qp);
        BNXT_DLSYM(qp_mem_alloc, qp_mem_alloc);
        BNXT_DLSYM(create_cq, create_cq);
        BNXT_DLSYM(destroy_cq, destroy_cq);
        BNXT_DLSYM(cq_mem_alloc, cq_mem_alloc);
        BNXT_DLSYM(umem_reg, umem_reg);
        BNXT_DLSYM(umem_dereg, umem_dereg);
        BNXT_DLSYM(alloc_db_region, alloc_db_region);
        BNXT_DLSYM(free_db_region, free_db_region);
#undef BNXT_DLSYM

        /* Verify critical symbols are present */
        if (!ishmemi_ibgda_state.bnxt_dv.create_qp || !ishmemi_ibgda_state.bnxt_dv.create_cq ||
            !ishmemi_ibgda_state.bnxt_dv.umem_reg || !ishmemi_ibgda_state.bnxt_dv.qp_mem_alloc ||
            !ishmemi_ibgda_state.bnxt_dv.alloc_db_region) {
            ISHMEM_WARN_MSG("IBGDA bnxt DV: critical DV symbols missing; cannot use DV path\n");
            return false;
        }

        ISHMEM_DEBUG_MSG("IBGDA bnxt DV: libbnxt_re.so loaded successfully\n");
        return true;
    }

    /**
     * Initialize bnxt_re NIC QPs using the Broadcom Direct Verb (DV) API.
     * This enables GPU-direct doorbell support for bnxt_re NICs by:
     *   1. Allocating SQ/CQ buffers in GPU-accessible host memory (zeMemAllocHost)
     *   2. Registering them as UMEM with the bnxt_re driver
     *   3. Creating CQ/QP objects through the DV API
     *   4. Allocating a host-registered doorbell page accessible from GPU
     *
     * Unlike mlx5 DEVX (which uses BAR0 MMIO for doorbell), bnxt_re uses a
     * host-registered doorbell page (DBR) where GPU writes 64-bit atomic store.
     * This is actually simpler than mlx5's MMIO mapping.
     *
     * References rocSHMEM's backend_gda_bnxt.cpp for the DV API flow.
     */
    [[maybe_unused]] bool ishmemi_ibgda_init_nic_qps_bnxt()
    {
#if !ISHMEMI_HAS_IBVERBS_HEADER
        return false;
#else
        if (ishmemi_ibgda_state.nic_vendor != ISHMEMI_NIC_VENDOR_BNXT) {
            return false;
        }
        if (!ishmemi_ibgda_state.direct_doorbell_requested) {
            ISHMEM_DEBUG_MSG("IBGDA bnxt DV: skipping (direct_doorbell not requested)\n");
            return false;
        }

        /* Step 0: dlopen libbnxt_re.so and load DV function pointers */
        if (!ishmemi_ibgda_bnxt_dv_dlopen()) {
            return false;
        }

        ibv_context *ctx = ishmemi_ibgda_state.nic_ctx;
        if (ctx == nullptr) return false;

        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        if (n_pes == 0) return false;

        auto &dv = ishmemi_ibgda_state.bnxt_dv;

        auto ibv_alloc_pd_p = reinterpret_cast<ibv_alloc_pd_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_alloc_pd"));
        auto ibv_query_port_p = reinterpret_cast<ibv_query_port_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_port"));
        if (!ibv_alloc_pd_p) return false;

        /* Allocate PD */
        if (ishmemi_ibgda_state.nic_pd == nullptr) {
            ishmemi_ibgda_state.nic_pd = ibv_alloc_pd_p(ctx);
            if (ishmemi_ibgda_state.nic_pd == nullptr) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV: ibv_alloc_pd failed\n");
                return false;
            }
        }

        /* Query active MTU */
        uint32_t active_mtu_bytes = 4096; /* default */
        if (ibv_query_port_p) {
            ibv_port_attr port_attr = {};
            if (ibv_query_port_p(ctx, 1, &port_attr) == 0) {
                switch (port_attr.active_mtu) {
                    case IBV_MTU_256:
                        active_mtu_bytes = 256;
                        break;
                    case IBV_MTU_512:
                        active_mtu_bytes = 512;
                        break;
                    case IBV_MTU_1024:
                        active_mtu_bytes = 1024;
                        break;
                    case IBV_MTU_2048:
                        active_mtu_bytes = 2048;
                        break;
                    case IBV_MTU_4096:
                        active_mtu_bytes = 4096;
                        break;
                    default:
                        active_mtu_bytes = 4096;
                        break;
                }
            }
        }

        constexpr uint32_t sq_length = ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE;
        constexpr int cqe_count = 1; /* CQE compression: only need 1 CQE */

        /* Allocate per-PE resource arrays */
        ishmemi_ibgda_state.bnxt_scq_bufs = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_scq_handles = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_scq_umems = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_scq_cqs = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_sq_bufs_dv = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_sq_umems = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_rq_bufs = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_rq_umems = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_db_regions = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_rcq_bufs = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_rcq_handles = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_rcq_umems = new (std::nothrow) void *[n_pes]{};
        ishmemi_ibgda_state.bnxt_qp_mems = new (std::nothrow) bnxt_re_dv_qp_mem_info[n_pes]{};
        ishmemi_ibgda_state.nic_qps = new (std::nothrow) ibv_qp *[n_pes] {};

        auto *qp_mems = static_cast<bnxt_re_dv_qp_mem_info *>(ishmemi_ibgda_state.bnxt_qp_mems);

        for (size_t pe = 0; pe < n_pes; ++pe) {
            /* ── Step 1: Create SCQ (Send Completion Queue) with ncqe=1 ── */
            bnxt_re_dv_cq_attr cq_attr = {};
            void *cq_handle = dv.cq_mem_alloc(ctx, cqe_count, &cq_attr);
            if (!cq_handle) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: cq_mem_alloc failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_scq_handles[pe] = cq_handle;

            /* Force ncqe=1 for CQE compression */
            cq_attr.ncqe = static_cast<uint32_t>(cqe_count);

            size_t cq_buf_len = static_cast<size_t>(cq_attr.ncqe) * cq_attr.cqe_size;

            /* Allocate CQ buffer in GPU-accessible host memory */
            void *cq_buf = nullptr;
            ze_host_mem_alloc_desc_t cq_host_desc = {};
            cq_host_desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
            ze_result_t zr =
                zeMemAllocHost(ishmemi_ze_context, &cq_host_desc, cq_buf_len, 64, &cq_buf);
            if (zr != ZE_RESULT_SUCCESS || !cq_buf) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: zeMemAllocHost CQ failed (0x%x)\n", pe,
                                static_cast<unsigned>(zr));
                goto bnxt_fail;
            }
            std::memset(cq_buf, 0, cq_buf_len);
            ishmemi_ibgda_state.bnxt_scq_bufs[pe] = cq_buf;

            /* Register CQ buffer as UMEM */
            bnxt_re_dv_umem_reg_attr umem_attr = {};
            umem_attr.addr = cq_buf;
            umem_attr.size = cq_buf_len;
            umem_attr.access_flags = IBV_ACCESS_LOCAL_WRITE;
            void *cq_umem = dv.umem_reg(ctx, &umem_attr);
            if (!cq_umem) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: umem_reg CQ failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_scq_umems[pe] = cq_umem;

            /* Create CQ via DV API */
            bnxt_re_dv_cq_init_attr cq_init = {};
            cq_init.cq_handle = reinterpret_cast<uint64_t>(cq_handle);
            cq_init.umem_handle = cq_umem;
            cq_init.ncqe = cq_attr.ncqe;
            ibv_cq *scq = dv.create_cq(ctx, &cq_init);
            if (!scq) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: create_cq SCQ failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_scq_cqs[pe] = scq;

            /* ── Step 1b: Create RCQ (Recv CQ) — minimal, ncqe=1 ── */
            /* (bnxt_re requires separate send/recv CQs for DV QP creation) */
            bnxt_re_dv_cq_attr rcq_attr = {};
            void *rcq_handle = dv.cq_mem_alloc(ctx, cqe_count, &rcq_attr);
            if (!rcq_handle) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: cq_mem_alloc RCQ failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_rcq_handles[pe] = rcq_handle;

            size_t rcq_buf_len = static_cast<size_t>(rcq_attr.ncqe) * rcq_attr.cqe_size;
            void *rcq_buf = nullptr;
            ze_host_mem_alloc_desc_t rcq_host_desc = {};
            rcq_host_desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
            zr = zeMemAllocHost(ishmemi_ze_context, &rcq_host_desc, rcq_buf_len, 64, &rcq_buf);
            if (zr != ZE_RESULT_SUCCESS || !rcq_buf) goto bnxt_fail;
            std::memset(rcq_buf, 0, rcq_buf_len);
            ishmemi_ibgda_state.bnxt_rcq_bufs[pe] = rcq_buf;

            bnxt_re_dv_umem_reg_attr rcq_umem_attr = {};
            rcq_umem_attr.addr = rcq_buf;
            rcq_umem_attr.size = rcq_buf_len;
            rcq_umem_attr.access_flags = IBV_ACCESS_LOCAL_WRITE;
            void *rcq_umem = dv.umem_reg(ctx, &rcq_umem_attr);
            if (!rcq_umem) goto bnxt_fail;
            ishmemi_ibgda_state.bnxt_rcq_umems[pe] = rcq_umem;

            bnxt_re_dv_cq_init_attr rcq_init = {};
            rcq_init.cq_handle = reinterpret_cast<uint64_t>(rcq_handle);
            rcq_init.umem_handle = rcq_umem;
            rcq_init.ncqe = rcq_attr.ncqe;
            ibv_cq *rcq = dv.create_cq(ctx, &rcq_init);
            if (!rcq) goto bnxt_fail;
            ishmemi_ibgda_state.bnxt_rcq_cqs[pe] = rcq;

            /* ── Step 2: Allocate QP memory layout ── */
            ibv_qp_init_attr ib_qp_attr = {};
            ib_qp_attr.send_cq = scq;
            ib_qp_attr.recv_cq = rcq;
            ib_qp_attr.cap.max_send_wr = sq_length;
            ib_qp_attr.cap.max_recv_wr = 0;
            ib_qp_attr.cap.max_send_sge = 1;
            ib_qp_attr.cap.max_recv_sge = 0;
            ib_qp_attr.cap.max_inline_data = 0;
            ib_qp_attr.qp_type = IBV_QPT_RC;
            ib_qp_attr.sq_sig_all = 0;

            std::memset(&qp_mems[pe], 0, sizeof(bnxt_re_dv_qp_mem_info));
            int err = dv.qp_mem_alloc(ishmemi_ibgda_state.nic_pd, &ib_qp_attr, &qp_mems[pe]);
            if (err != 0) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: qp_mem_alloc failed (err=%d)\n", pe, err);
                goto bnxt_fail;
            }

            /* ── Step 3: Allocate SQ buffer in GPU-accessible host memory ── */
            void *sq_buf = nullptr;
            {
                ze_host_mem_alloc_desc_t sq_host_desc = {};
                sq_host_desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
                zr = zeMemAllocHost(ishmemi_ze_context, &sq_host_desc, qp_mems[pe].sq_len, 64,
                                    &sq_buf);
                if (zr != ZE_RESULT_SUCCESS || !sq_buf) {
                    ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: zeMemAllocHost SQ failed\n", pe);
                    goto bnxt_fail;
                }
                std::memset(sq_buf, 0, qp_mems[pe].sq_len);
                qp_mems[pe].sq_va = reinterpret_cast<uint64_t>(sq_buf);
                ishmemi_ibgda_state.bnxt_sq_bufs_dv[pe] = sq_buf;
            }

            /* Register SQ UMEM */
            bnxt_re_dv_umem_reg_attr sq_umem_attr = {};
            sq_umem_attr.addr = sq_buf;
            sq_umem_attr.size = qp_mems[pe].sq_len;
            sq_umem_attr.access_flags = IBV_ACCESS_LOCAL_WRITE;
            void *sq_umem = dv.umem_reg(ctx, &sq_umem_attr);
            if (!sq_umem) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: umem_reg SQ failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_sq_umems[pe] = sq_umem;

            /* ── Step 4: Allocate RQ buffer ── */
            void *rq_buf = nullptr;
            if (qp_mems[pe].rq_len > 0) {
                ze_host_mem_alloc_desc_t rq_host_desc = {};
                rq_host_desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
                zr = zeMemAllocHost(ishmemi_ze_context, &rq_host_desc, qp_mems[pe].rq_len, 64,
                                    &rq_buf);
                if (zr != ZE_RESULT_SUCCESS || !rq_buf) goto bnxt_fail;
                std::memset(rq_buf, 0, qp_mems[pe].rq_len);
                qp_mems[pe].rq_va = reinterpret_cast<uint64_t>(rq_buf);
                ishmemi_ibgda_state.bnxt_rq_bufs[pe] = rq_buf;

                bnxt_re_dv_umem_reg_attr rq_umem_attr = {};
                rq_umem_attr.addr = rq_buf;
                rq_umem_attr.size = qp_mems[pe].rq_len;
                rq_umem_attr.access_flags = IBV_ACCESS_LOCAL_WRITE;
                void *rq_umem = dv.umem_reg(ctx, &rq_umem_attr);
                if (!rq_umem) goto bnxt_fail;
                ishmemi_ibgda_state.bnxt_rq_umems[pe] = rq_umem;
            }

            /* ── Step 5: Allocate doorbell region ── */
            auto *db_region = dv.alloc_db_region(ctx);
            if (!db_region) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: alloc_db_region failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.bnxt_db_regions[pe] = db_region;

            /* ── Step 6: Create QP via DV API ── */
            bnxt_re_dv_qp_init_attr dv_qp_attr = {};
            dv_qp_attr.send_cq = scq;
            dv_qp_attr.recv_cq = rcq;
            dv_qp_attr.max_send_wr = sq_length;
            dv_qp_attr.max_recv_wr = 0;
            dv_qp_attr.max_send_sge = 1;
            dv_qp_attr.max_recv_sge = 0;
            dv_qp_attr.max_inline_data = 0;
            dv_qp_attr.qp_type = IBV_QPT_RC;
            dv_qp_attr.qp_handle = qp_mems[pe].qp_handle;
            dv_qp_attr.dbr_handle = db_region;
            dv_qp_attr.sq_umem_handle = sq_umem;
            dv_qp_attr.sq_len = qp_mems[pe].sq_len;
            dv_qp_attr.sq_slots = qp_mems[pe].sq_slots;
            dv_qp_attr.sq_wqe_sz = qp_mems[pe].sq_wqe_sz;
            dv_qp_attr.sq_psn_sz = qp_mems[pe].sq_psn_sz;
            dv_qp_attr.sq_npsn = qp_mems[pe].sq_npsn;
            dv_qp_attr.rq_umem_handle = ishmemi_ibgda_state.bnxt_rq_umems[pe];
            dv_qp_attr.rq_len = qp_mems[pe].rq_len;
            dv_qp_attr.rq_slots = qp_mems[pe].rq_slots;
            dv_qp_attr.rq_wqe_sz = qp_mems[pe].rq_wqe_sz;
            dv_qp_attr.comp_mask = qp_mems[pe].comp_mask;

            ibv_qp *qp = dv.create_qp(ishmemi_ibgda_state.nic_pd, &dv_qp_attr);
            if (!qp) {
                ISHMEM_WARN_MSG("IBGDA bnxt DV pe=%zu: create_qp failed\n", pe);
                goto bnxt_fail;
            }
            ishmemi_ibgda_state.nic_qps[pe] = qp;

            /* ── Step 7: Export CQ info via DV init_obj ── */
            uint32_t cqn = 0;
            if (dv.init_obj) {
                bnxt_re_dv_cq dv_cq = {};
                bnxt_re_dv_obj dv_obj = {};
                dv_obj.cq.in = scq;
                dv_obj.cq.out = &dv_cq;
                if (dv.init_obj(&dv_obj, BNXT_RE_DV_OBJ_CQ) == 0) {
                    cqn = dv_cq.cqn;
                }
            }

            /* ── Step 8: Compute MSN table pointer ── */
            uint64_t msntbl_len =
                static_cast<uint64_t>(qp_mems[pe].sq_psn_sz) * qp_mems[pe].sq_npsn;
            uint64_t msntbl_offset = qp_mems[pe].sq_len - msntbl_len;
            void *msntbl =
                reinterpret_cast<void *>(reinterpret_cast<uint8_t *>(sq_buf) + msntbl_offset);

            /* ── Step 9: Wire bnxt-specific fields into peer context ── */
            size_t bnxt_slot = pe * static_cast<size_t>(ishmemi_ibgda_state.qps_per_pe);
            auto &peer = ishmemi_ibgda_state.peer_ctx[bnxt_slot];
            peer.nic_wq_base_addr = reinterpret_cast<uintptr_t>(sq_buf);
            peer.nic_wq_cnt_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_counters[bnxt_slot]);
            peer.nic_wq_commit_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_commit_counters[bnxt_slot]);
            peer.nic_wq_ready_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_ready_counters[bnxt_slot]);
            peer.nic_wq_seq_addr = reinterpret_cast<uintptr_t>(
                &ishmemi_ibgda_state
                     .nic_wq_slot_sequences[bnxt_slot * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE]);
            peer.nic_wq_db_lock_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_db_locks[bnxt_slot]);
            peer.nic_wq_slots = qp_mems[pe].sq_slots;
            peer.sq_num = qp->qp_num;
            /* For bnxt, nic_db_record_addr and nic_uar_addr are NOT used
             * (those are mlx5-specific). Instead we use bnxt_dbr_addr. */
            peer.nic_db_record_addr = 0; /* not used for bnxt */
            peer.nic_uar_addr = 0;       /* not used for bnxt */
            /* bnxt-specific doorbell and SQ management fields */
            peer.bnxt_dbr_addr = reinterpret_cast<uintptr_t>(db_region->dbr);
            peer.bnxt_msntbl_addr = reinterpret_cast<uintptr_t>(msntbl);
            peer.bnxt_msn_tbl_sz = qp_mems[pe].sq_npsn;
            peer.bnxt_psn_sz_log2 = 0;
            {
                uint32_t psz = qp_mems[pe].sq_psn_sz;
                while (psz > 1) {
                    psz >>= 1;
                    peer.bnxt_psn_sz_log2++;
                }
            }
            peer.bnxt_sq_depth = qp_mems[pe].sq_slots;
            peer.bnxt_sq_head = 0;
            peer.bnxt_sq_tail = 0;
            peer.bnxt_sq_slot = 0;
            peer.bnxt_posted = 0;
            peer.bnxt_sq_epoch = 0;
            peer.bnxt_msn = 0;
            peer.bnxt_psn = 0;
            peer.bnxt_mtu = active_mtu_bytes;
            peer.bnxt_cq_id = cqn;
            peer.bnxt_lock = 0;
            /* CQ buffer is the SCQ buf — used for GPU-side polling */
            peer.nic_cq_buf = reinterpret_cast<uintptr_t>(cq_buf);
            peer.nic_num_cqe = cq_attr.ncqe;

            ISHMEM_DEBUG_MSG(
                "IBGDA bnxt DV pe=%zu: qpn=0x%x sq_slots=%u sq_len=%u sq_buf=%p "
                "dbr=%p msntbl=%p cqn=%u mtu=%u\n",
                pe, qp->qp_num, qp_mems[pe].sq_slots, qp_mems[pe].sq_len, sq_buf,
                static_cast<void *>(db_region->dbr), msntbl, cqn, active_mtu_bytes);
        }

        ishmemi_ibgda_state.has_nic_qps = true;
        ishmemi_ibgda_state.bnxt_dv_active = true;
        ISHMEM_DEBUG_MSG("IBGDA bnxt DV: %zu QPs created successfully\n", n_pes);
        return true;

    bnxt_fail:
        ISHMEM_WARN_MSG("IBGDA bnxt DV: initialization failed; falling back to ibverbs path\n");
        /* TODO: clean up partially-allocated bnxt DV resources */
        ishmemi_ibgda_state.bnxt_dv_active = false;
        return false;
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
    }

#else /* !ISHMEMI_IBGDA_NIC_BNXT */

    /* Stub: bnxt_re DV path is compiled out of MLX5-only builds.  [[maybe_unused]] because its
     * only caller sits inside ISHMEMI_HAS_IBVERBS_HEADER, so a host with no rdma-core headers
     * at all preprocesses the call site away.  Matches the real definition above. */
    [[maybe_unused]] bool ishmemi_ibgda_init_nic_qps_bnxt()
    {
        return false;
    }

#endif /* ISHMEMI_IBGDA_NIC_BNXT */

    /**
     * Create NIC QPs using standard ibverbs API (vendor-agnostic).
     * Used for Broadcom bnxt_re and as a fallback when mlx5dv is unavailable.
     * These QPs support ibv_post_send() from the CPU proxy thread.
     */
    [[maybe_unused]] bool ishmemi_ibgda_init_nic_qps_ibverbs()
    {
#if !ISHMEMI_HAS_IBVERBS_HEADER
        return false;
#else
        ibv_context *ctx = ishmemi_ibgda_state.nic_ctx;
        if (ctx == nullptr) {
            return false;
        }

        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        if (n_pes == 0) {
            return false;
        }
        uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;

        auto ibv_alloc_pd = reinterpret_cast<ibv_alloc_pd_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_alloc_pd"));
        auto ibv_create_cq = reinterpret_cast<ibv_create_cq_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_create_cq"));
        auto pfn_ibv_create_qp = reinterpret_cast<ibv_create_qp_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_create_qp"));

        if ((ibv_alloc_pd == nullptr) || (ibv_create_cq == nullptr) ||
            (pfn_ibv_create_qp == nullptr)) {
            ISHMEM_WARN_MSG("IBGDA NIC QP (ibverbs): missing required ibverbs symbol(s); skip\n");
            return false;
        }

        /* Query device limits to clamp max_send_wr and CQ size */
        auto pfn_ibv_query_device = reinterpret_cast<ibv_query_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_device"));
        int dev_max_qp_wr = static_cast<int>(ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);
        int dev_max_cqe = static_cast<int>(n_pes * static_cast<size_t>(qps_per_pe) *
                                           ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);
        if (pfn_ibv_query_device != nullptr) {
            ibv_device_attr dattr = {};
            if (pfn_ibv_query_device(ctx, &dattr) == 0) {
                if (dattr.max_qp_wr > 0 && dattr.max_qp_wr < dev_max_qp_wr) {
                    dev_max_qp_wr = dattr.max_qp_wr;
                }
                if (dattr.max_cqe > 0 && dattr.max_cqe < dev_max_cqe) {
                    dev_max_cqe = dattr.max_cqe;
                }
                ISHMEM_DEBUG_MSG(
                    "IBGDA NIC QP (ibverbs): device max_qp_wr=%d max_cqe=%d "
                    "→ using send_wr=%d cq=%d\n",
                    dattr.max_qp_wr, dattr.max_cqe, dev_max_qp_wr, dev_max_cqe);
            }
        }

        if (ishmemi_ibgda_state.nic_pd == nullptr) {
            ishmemi_ibgda_state.nic_pd = ibv_alloc_pd(ctx);
            if (ishmemi_ibgda_state.nic_pd == nullptr) {
                ISHMEM_WARN_MSG("IBGDA NIC QP (ibverbs): ibv_alloc_pd failed\n");
                return false;
            }
        }

        if (ishmemi_ibgda_state.nic_cq == nullptr) {
            ishmemi_ibgda_state.nic_cq = ibv_create_cq(ctx, dev_max_cqe, nullptr, nullptr, 0);
            if (ishmemi_ibgda_state.nic_cq == nullptr) {
                ISHMEM_WARN_MSG("IBGDA NIC QP (ibverbs): ibv_create_cq failed\n");
                ishmemi_ibgda_free_nic_qps();
                return false;
            }
        }

        size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);
        ishmemi_ibgda_state.nic_qps = new (std::nothrow) ibv_qp *[total_qp_slots] {};
        if (ishmemi_ibgda_state.nic_qps == nullptr) {
            ishmemi_ibgda_free_nic_qps();
            return false;
        }

        for (size_t pe = 0; pe < n_pes; ++pe) {
            for (uint32_t qi = 0; qi < qps_per_pe; ++qi) {
                size_t slot = pe * static_cast<size_t>(qps_per_pe) + qi;

                ibv_qp_init_attr qp_init = {};
                qp_init.qp_type = IBV_QPT_RC;
                qp_init.sq_sig_all = 0;
                qp_init.send_cq = ishmemi_ibgda_state.nic_cq;
                qp_init.recv_cq = ishmemi_ibgda_state.nic_cq;
                qp_init.cap.max_send_wr = static_cast<uint32_t>(dev_max_qp_wr);
                qp_init.cap.max_send_sge = 1;
                /* Try max_recv_wr=0 first (send-only RC QPs — no RQ needed).
                 * Some drivers (mlx5, bnxt_re) accept this; fall back to 1 if rejected. */
                qp_init.cap.max_recv_wr = 0;
                qp_init.cap.max_recv_sge = 0;
                qp_init.cap.max_inline_data = 0;

                ibv_qp *qp = pfn_ibv_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
                if (qp == nullptr) {
                    /* Retry with max_recv_wr=1 for drivers that require at least one recv WR */
                    qp_init.cap.max_recv_wr = 1;
                    qp_init.cap.max_recv_sge = 1;
                    qp = pfn_ibv_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
                }
                /* Some CX8/DOCA drivers reject max_send_wr > actual hw limit even though
                 * ibv_query_device reports a larger value.  Halve max_send_wr until it
                 * succeeds or we reach a minimal threshold (32). */
                if (qp == nullptr && errno == EINVAL && dev_max_qp_wr > 32) {
                    int try_wr = dev_max_qp_wr;
                    while (qp == nullptr && try_wr > 32) {
                        try_wr /= 2;
                        qp_init.cap.max_send_wr = static_cast<uint32_t>(try_wr);
                        qp_init.cap.max_recv_wr = 0;
                        qp_init.cap.max_recv_sge = 0;
                        qp = pfn_ibv_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
                        if (qp == nullptr) {
                            qp_init.cap.max_recv_wr = 1;
                            qp_init.cap.max_recv_sge = 1;
                            qp = pfn_ibv_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
                        }
                    }
                    if (qp != nullptr) {
                        dev_max_qp_wr = try_wr;
                        ISHMEM_DEBUG_MSG(
                            "IBGDA NIC QP (ibverbs): driver rejected original "
                            "max_send_wr; reduced to %d\n",
                            dev_max_qp_wr);
                    }
                }
                if (qp == nullptr) {
                    ISHMEM_WARN_MSG(
                        "IBGDA NIC QP (ibverbs): ibv_create_qp failed for pe=%zu qi=%u errno=%d "
                        "(%s)\n",
                        pe, qi, errno, strerror(errno));
                    ishmemi_ibgda_free_nic_qps();
                    return false;
                }

                /* Read back actual SQ depth granted by driver (may be < requested). */
                uint32_t actual_send_wr = qp_init.cap.max_send_wr;
                if (slot == 0) {
                    ISHMEM_DEBUG_MSG(
                        "IBGDA NIC QP (ibverbs): requested max_send_wr=%d, "
                        "driver granted max_send_wr=%u\n",
                        dev_max_qp_wr, actual_send_wr);
                    dev_max_qp_wr = static_cast<int>(actual_send_wr);
                } else if (static_cast<int>(actual_send_wr) < dev_max_qp_wr) {
                    dev_max_qp_wr = static_cast<int>(actual_send_wr);
                }

                ishmemi_ibgda_state.nic_qps[slot] = qp;

                /* For ibverbs QPs: SQ buffer is driver-managed (CPU-side).
                 * GPU cannot directly write NIC WQEs; all posting goes through
                 * CPU proxy via ibv_post_send(). */
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_base_addr = 0; /* CPU-managed */
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_cnt_addr =
                    reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_counters[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_commit_addr =
                    reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_commit_counters[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_ready_addr =
                    reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_ready_counters[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_seq_addr = reinterpret_cast<uintptr_t>(
                    &ishmemi_ibgda_state
                         .nic_wq_slot_sequences[slot * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_db_lock_addr =
                    reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_db_locks[slot]);
                ishmemi_ibgda_state.peer_ctx[slot].nic_db_record_addr = 0; /* CPU-managed */
                ishmemi_ibgda_state.peer_ctx[slot].nic_wq_slots = actual_send_wr;
                ishmemi_ibgda_state.peer_ctx[slot].sq_num = qp->qp_num;

                ISHMEM_DEBUG_MSG(
                    "IBGDA NIC QP (ibverbs) pe=%zu qi=%u: qpn=0x%x actual_sq=%u vendor=%s\n", pe,
                    qi, qp->qp_num, actual_send_wr,
                    ishmemi_ibgda_state.nic_vendor == ISHMEMI_NIC_VENDOR_BNXT ? "bnxt_re"
                                                                              : "generic");
            }
        }

        ishmemi_ibgda_state.has_nic_qps = true;
        ishmemi_ibgda_state.nic_qp_depth = static_cast<uint32_t>(dev_max_qp_wr);
        ISHMEM_DEBUG_MSG(
            "IBGDA NIC QP (ibverbs) initialised for %zu PE(s) x %u QP(s) vendor=%s qp_depth=%d; "
            "rkey/lkey unset -> proxy fallback remains active until provision_qps\n",
            n_pes, qps_per_pe,
            ishmemi_ibgda_state.nic_vendor == ISHMEMI_NIC_VENDOR_BNXT   ? "bnxt_re"
            : ishmemi_ibgda_state.nic_vendor == ISHMEMI_NIC_VENDOR_MLX5 ? "mlx5"
                                                                        : "unknown",
            dev_max_qp_wr);
        return true;
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
    }

    bool ishmemi_ibgda_init_nic_qps()
    {
#if !ISHMEMI_HAS_IBVERBS_HEADER
        return false;
#elif !ISHMEMI_HAS_MLX5DV_HEADER
        /* Without mlx5dv header, always use the generic ibverbs path */
        if (ishmemi_ibgda_state.nic_ctx != nullptr) {
            return ishmemi_ibgda_init_nic_qps_ibverbs();
        }
        return false;
#else
        ibv_context *ctx = ishmemi_ibgda_state.nic_ctx;
        if (ctx == nullptr) {
            return false;
        }

        /* For Broadcom NICs: try bnxt_re DV path first for direct-doorbell GPU-direct,
         * fall back to ibverbs for CPU-assisted mode. */
        if (ishmemi_ibgda_state.nic_vendor == ISHMEMI_NIC_VENDOR_BNXT) {
            if (ishmemi_ibgda_state.direct_doorbell_requested) {
                ISHMEM_DEBUG_MSG(
                    "IBGDA NIC QP: Broadcom NIC + direct-doorbell; trying bnxt DV path\n");
                if (ishmemi_ibgda_init_nic_qps_bnxt()) {
                    return true;
                }
                ISHMEM_WARN_MSG("IBGDA NIC QP: bnxt DV path failed; falling back to ibverbs\n");
            }
            ISHMEM_DEBUG_MSG("IBGDA NIC QP: Broadcom NIC; using ibverbs-only QP path\n");
            return ishmemi_ibgda_init_nic_qps_ibverbs();
        }

        /* CPU-assisted mode: use plain ibverbs QPs (no scatter-to-CQE).
         *
         * mlx5dv_create_qp with MLX5DV_QP_CREATE_ALLOW_SCATTER_TO_CQE causes
         * the mlx5 driver's ibv_poll_cq to inline small RDMA_READ responses
         * into CQE and memcpy them to sge.addr.  In CPU-assisted mode, sge.addr
         * is a GPU virtual address that the host cannot dereference → segfault
         * during ibv_poll_cq for GET operations.
         *
         * The mlx5dv QP path is reserved for direct-doorbell DEVX mode where the
         * GPU polls CQ directly and can access its own device addresses.         */
        if (!ishmemi_ibgda_state.direct_doorbell_requested) {
            ISHMEM_DEBUG_MSG(
                "IBGDA NIC QP: CPU-assisted mode; using ibverbs-only QP path "
                "(no scatter-to-CQE)\n");
            return ishmemi_ibgda_init_nic_qps_ibverbs();
        }

        /* If libmlx5.so was not loaded, fall back to standard ibverbs QP. */
        if (ishmemi_ibgda_state.mlx5_handle == nullptr) {
            ISHMEM_DEBUG_MSG("IBGDA NIC QP: libmlx5 not loaded; using ibverbs-only QP path\n");
            return ishmemi_ibgda_init_nic_qps_ibverbs();
        }

        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        if (n_pes == 0) {
            return false;
        }

        auto ibv_alloc_pd = reinterpret_cast<ibv_alloc_pd_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_alloc_pd"));
        auto ibv_create_cq = reinterpret_cast<ibv_create_cq_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_create_cq"));
        auto mlx5dv_create_qp = reinterpret_cast<mlx5dv_create_qp_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_create_qp"));
        auto mlx5dv_init_obj = reinterpret_cast<mlx5dv_init_obj_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_init_obj"));

        if ((ibv_alloc_pd == nullptr) || (ibv_create_cq == nullptr) ||
            (mlx5dv_create_qp == nullptr) || (mlx5dv_init_obj == nullptr)) {
            ISHMEM_WARN_MSG("IBGDA NIC QP: missing required ibv/mlx5dv symbol(s); skip\n");
            return false;
        }

        ishmemi_ibgda_state.nic_pd = ibv_alloc_pd(ctx);
        if (ishmemi_ibgda_state.nic_pd == nullptr) {
            ISHMEM_WARN_MSG("IBGDA NIC QP: ibv_alloc_pd failed\n");
            return false;
        }

        /* Shared CQ — large enough for all signaled WQEs across all QPs.
         * Each QP has ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE WQE slots. */
        const int cq_size = static_cast<int>(n_pes * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);
        ishmemi_ibgda_state.nic_cq = ibv_create_cq(ctx, cq_size, nullptr, nullptr, 0);
        if (ishmemi_ibgda_state.nic_cq == nullptr) {
            ISHMEM_WARN_MSG("IBGDA NIC QP: ibv_create_cq failed\n");
            ishmemi_ibgda_free_nic_qps();
            return false;
        }

        /* Shared Receive Queue — required for DEVX QP with log_rq_size=0.
         * The firmware rejects CREATE_QP (BAD_PARAM_ERR) when inline RQ is disabled
         * unless rq_type=SRQ and a valid srqn are provided in the QPC. */
        auto ibv_create_srq = reinterpret_cast<ibv_create_srq_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_create_srq"));
        if (ibv_create_srq != nullptr) {
            ibv_srq_init_attr srq_init_attr = {};
            srq_init_attr.attr.max_wr = 1; /* minimal; no actual receive expected */
            srq_init_attr.attr.max_sge = 1;
            ishmemi_ibgda_state.nic_srq =
                ibv_create_srq(ishmemi_ibgda_state.nic_pd, &srq_init_attr);
            if (ishmemi_ibgda_state.nic_srq != nullptr) {
                mlx5dv_srq dv_srq = {};
                dv_srq.comp_mask = MLX5DV_SRQ_MASK_SRQN;
                mlx5dv_obj dv_obj_srq = {};
                dv_obj_srq.srq.in = ishmemi_ibgda_state.nic_srq;
                dv_obj_srq.srq.out = &dv_srq;
                if (mlx5dv_init_obj(&dv_obj_srq, MLX5DV_OBJ_SRQ) == 0) {
                    ishmemi_ibgda_state.nic_srqn = dv_srq.srqn;
                    ISHMEM_DEBUG_MSG("IBGDA NIC QP: SRQ created (srqn=%u)\n",
                                     ishmemi_ibgda_state.nic_srqn);
                } else {
                    ISHMEM_WARN_MSG(
                        "IBGDA NIC QP: mlx5dv_init_obj(SRQ) failed; "
                        "DEVX QP may fail without srqn\n");
                }
            } else {
                ISHMEM_WARN_MSG(
                    "IBGDA NIC QP: ibv_create_srq failed (errno=%d); "
                    "DEVX QP path may fall back to ibverbs\n",
                    errno);
            }
        } else {
            ISHMEM_WARN_MSG("IBGDA NIC QP: ibv_create_srq symbol not found\n");
        }

        /* ── Attempt DEVX path first (SQ/DBR in zeMemAllocHost = GPU-writable) ──
         * DEVX mode is ONLY for pure GPU direct doorbell (direct_doorbell_requested=true).
         * For CPU-assisted mode (direct_doorbell_requested=false), skip DEVX and use
         * regular ibverbs QPs which support ibv_post_send() from the CPU proxy thread.
         * If DEVX is not available (older libibmlx5 or symbol missing) we fall
         * through to the mlx5dv_create_qp (ibverbs-managed SQ) path below.         */
        if (ishmemi_ibgda_state.direct_doorbell_requested && ishmemi_ibgda_init_nic_qps_devx()) {
            /* DEVX QPs created successfully for GPU-direct doorbell mode.
             * No additional proxy QPs needed; pure GPU direct path. */
            return true;
        }
        if (ishmemi_ibgda_state.direct_doorbell_requested) {
            ISHMEM_WARN_MSG(
                "IBGDA NIC QP: DEVX QP creation unavailable/failed; "
                "falling back to mlx5dv_create_qp (GPU cannot write SQ directly)\n");
        } else {
            ISHMEM_DEBUG_MSG("IBGDA NIC QP: CPU-assisted mode selected; skipping DEVX path\n");
        }

        /* The DEVX failure path called free_nic_qps() which destroys nic_pd and
         * nic_cq (since devx_qp_mode was not yet set to true at that point).
         * Re-create them here so the ibverbs QP path below has valid objects. */
        if (ishmemi_ibgda_state.nic_pd == nullptr) {
            ishmemi_ibgda_state.nic_pd = ibv_alloc_pd(ctx);
            if (ishmemi_ibgda_state.nic_pd == nullptr) {
                ISHMEM_WARN_MSG("IBGDA NIC QP: ibv_alloc_pd failed (retry after DEVX failure)\n");
                return false;
            }
        }
        if (ishmemi_ibgda_state.nic_cq == nullptr) {
            const int cq_size_retry =
                static_cast<int>(n_pes * static_cast<size_t>(ishmemi_ibgda_state.qps_per_pe) *
                                 ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE);
            ishmemi_ibgda_state.nic_cq = ibv_create_cq(ctx, cq_size_retry, nullptr, nullptr, 0);
            if (ishmemi_ibgda_state.nic_cq == nullptr) {
                ISHMEM_WARN_MSG("IBGDA NIC QP: ibv_create_cq failed (retry after DEVX failure)\n");
                ishmemi_ibgda_free_nic_qps();
                return false;
            }
        }

        ishmemi_ibgda_state.nic_qps = new (std::nothrow) ibv_qp *[n_pes] {};
        if (ishmemi_ibgda_state.nic_qps == nullptr) {
            ishmemi_ibgda_free_nic_qps();
            return false;
        }

        for (size_t pe = 0; pe < n_pes; ++pe) {
            ibv_qp_init_attr_ex qp_attr = {};
            qp_attr.qp_type = IBV_QPT_RC;
            qp_attr.sq_sig_all = 0;
            qp_attr.send_cq = ishmemi_ibgda_state.nic_cq;
            qp_attr.recv_cq = ishmemi_ibgda_state.nic_cq;
            qp_attr.pd = ishmemi_ibgda_state.nic_pd;
            qp_attr.cap.max_send_wr = ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE;
            qp_attr.cap.max_send_sge = 1;
            qp_attr.cap.max_recv_wr = 0;
            qp_attr.cap.max_recv_sge = 0;
            qp_attr.cap.max_inline_data = 0;
            qp_attr.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
            qp_attr.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_RDMA_READ |
                                     IBV_QP_EX_WITH_ATOMIC_CMP_AND_SWP |
                                     IBV_QP_EX_WITH_ATOMIC_FETCH_AND_ADD;

            mlx5dv_qp_init_attr mlx5_attr = {};
            mlx5_attr.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_QP_CREATE_FLAGS;
            mlx5_attr.create_flags = MLX5DV_QP_CREATE_ALLOW_SCATTER_TO_CQE;

            ibv_qp *qp = mlx5dv_create_qp(ctx, &qp_attr, &mlx5_attr);
            if (qp == nullptr) {
                ISHMEM_WARN_MSG("IBGDA NIC QP: mlx5dv_create_qp failed for pe=%zu\n", pe);
                ishmemi_ibgda_free_nic_qps();
                return false;
            }

            ishmemi_ibgda_state.nic_qps[pe] = qp;

            /* Retrieve mlx5-specific SQ layout via mlx5dv_init_obj */
            mlx5dv_qp dv_qp = {};
            mlx5dv_obj dv_obj = {};
            dv_obj.qp.in = qp;
            dv_obj.qp.out = &dv_qp;
            if (mlx5dv_init_obj(&dv_obj, MLX5DV_OBJ_QP) != 0) {
                ISHMEM_WARN_MSG("IBGDA NIC QP: mlx5dv_init_obj failed for pe=%zu\n", pe);
                ishmemi_ibgda_free_nic_qps();
                return false;
            }

            /* Wire NIC SQ layout into GPU-visible per-PE context (slot 0) */
            /*
             * TODO: dv_qp.sq.buf and dv_qp.dbrec are currently host-process virtual
             * addresses discovered via mlx5dv.  A completed Intel GPU direct path
             * must translate/export these resources through intel_gpu_uar_bridge
             * before publishing GPU-consumable addresses into peer_ctx.
             */
            size_t dv_slot = pe * static_cast<size_t>(ishmemi_ibgda_state.qps_per_pe);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_base_addr =
                reinterpret_cast<uintptr_t>(dv_qp.sq.buf);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_cnt_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_counters[dv_slot]);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_commit_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_commit_counters[dv_slot]);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_ready_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_ready_counters[dv_slot]);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_seq_addr = reinterpret_cast<uintptr_t>(
                &ishmemi_ibgda_state
                     .nic_wq_slot_sequences[dv_slot * ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE]);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_db_lock_addr =
                reinterpret_cast<uintptr_t>(&ishmemi_ibgda_state.nic_wq_db_locks[dv_slot]);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_db_record_addr =
                reinterpret_cast<uintptr_t>(dv_qp.dbrec);
            ishmemi_ibgda_state.peer_ctx[dv_slot].nic_wq_slots =
                static_cast<uint32_t>(dv_qp.sq.wqe_cnt);
            ishmemi_ibgda_state.peer_ctx[dv_slot].sq_num = qp->qp_num;

            /*
             * rkey / lkey left zero until ishmemi_ibgda_provision_qp_for_pe() is
             * implemented (requires MR registration + QP RESET->INIT->RTR->RTS via
             * peer QPN/LID/GID exchange).  While sq_num != 0 the GPU-side guard
             * passes and the GPU will build WQEs; the NIC will reject them with a
             * protection fault until rkey/lkey are set.  The staged/proxy path
             * remains the effective data-plane path.
             */
            ISHMEM_DEBUG_MSG("IBGDA NIC QP pe=%zu: qpn=0x%x wqe_cnt=%u sq_buf=%p dbrec=%p ctr=%p\n",
                             pe, qp->qp_num, dv_qp.sq.wqe_cnt, dv_qp.sq.buf,
                             static_cast<void *>(dv_qp.dbrec),
                             static_cast<void *>(&ishmemi_ibgda_state.nic_wq_counters[dv_slot]));
        }

        ishmemi_ibgda_state.has_nic_qps = true;
        ISHMEM_DEBUG_MSG(
            "IBGDA NIC QP skeleton initialised for %zu PE(s); "
            "rkey/lkey unset -> proxy fallback remains active until provision_qps\n",
            n_pes);
        return true;
#endif /* ISHMEMI_HAS_MLX5DV_HEADER */
    }

    void ishmemi_ibgda_release_igub_integration()
    {
        /* igub_vmem is accessed via ioctl (open/close per call), no persistent state.
         * Clear legacy dlopen handle fields if any were set. */
        if (ishmemi_ibgda_state.igub_handle != nullptr) {
            dlclose(ishmemi_ibgda_state.igub_handle);
            ishmemi_ibgda_state.igub_handle = nullptr;
        }
        ishmemi_ibgda_state.igub_ctx = nullptr;
        ishmemi_ibgda_state.igub_qp_ctx = nullptr;
    }

    void ishmemi_ibgda_close_ibverbs()
    {
        if (ishmemi_ibgda_state.ibverbs_handle != nullptr) {
            dlclose(ishmemi_ibgda_state.ibverbs_handle);
            ishmemi_ibgda_state.ibverbs_handle = nullptr;
        }
    }

    void ishmemi_ibgda_close_mlx5dv()
    {
        ishmemi_ibgda_release_igub_integration();
        ishmemi_ibgda_free_nic_qps();

#if ISHMEMI_HAS_MLX5DV_HEADER
        if ((ishmemi_ibgda_state.mlx5_handle != nullptr) &&
            (ishmemi_ibgda_state.mlx5_uar != nullptr)) {
            auto mlx5dv_devx_free_uar = reinterpret_cast<mlx5dv_devx_free_uar_fn>(
                dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_free_uar"));
            if (mlx5dv_devx_free_uar != nullptr) {
                mlx5dv_devx_free_uar(ishmemi_ibgda_state.mlx5_uar);
            }
            ishmemi_ibgda_state.mlx5_uar = nullptr;
        }
#endif

        if ((ishmemi_ibgda_state.ibverbs_handle != nullptr) &&
            (ishmemi_ibgda_state.nic_ctx != nullptr)) {
            auto ibv_close_device = reinterpret_cast<ibv_close_device_fn>(
                dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_close_device"));
            if (ibv_close_device != nullptr) {
                ibv_close_device(ishmemi_ibgda_state.nic_ctx);
            }
            ishmemi_ibgda_state.nic_ctx = nullptr;
        }

        if (ishmemi_ibgda_state.mlx5_handle != nullptr) {
            dlclose(ishmemi_ibgda_state.mlx5_handle);
            ishmemi_ibgda_state.mlx5_handle = nullptr;
        }

        ishmemi_ibgda_state.has_mlx5dv = false;
        ishmemi_ibgda_state.has_devx_uar = false;
        ishmemi_ibgda_state.mlx5_uar_addr = 0;
        ishmemi_ibgda_state.mlx5_uar_page_id = 0;
    }

    /**
     * Enumerate supported NIC devices for diagnostic logging.
     * Used in proxy mode where probe_mlx5dv_uar() is not called.
     */
    /* NIC candidate info used by the common enumeration helper */
    struct ishmemi_ibgda_nic_candidate_t {
        char name[64] = {};
        char bdf[32] = {};
        ishmemi_ibgda_nic_vendor_t vendor = ISHMEMI_NIC_VENDOR_UNKNOWN;
        int score = -1;
        int dev_idx = -1; /* index into ibv_device** list */
    };

    /* Forward declarations — defined later in this file */
    static int ishmemi_ibgda_score_nic(const char *gpu_bdf, const char *nic_bdf);
    static const char *ishmemi_ibgda_resolve_nic_override();
    static int ishmemi_ibgda_enumerate_nic_candidates(const char *nic_override, bool mlx5_only,
                                                      ishmemi_ibgda_nic_candidate_t *out,
                                                      int max_out, int my_pe);

    static void ishmemi_ibgda_log_nic_list(int my_pe)
    {
        ishmemi_ibgda_nic_candidate_t candidates[32] = {};
        int n = ishmemi_ibgda_enumerate_nic_candidates(nullptr, false, candidates, 32, my_pe);

        if (n > 0) {
            bool have_gpu_bdf = (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0');
            ISHMEM_DEBUG_MSG(
                "[PE %d] IBGDA NIC best affinity: ibdev=%s bdf=%s score=%d gpu_bdf=%s\n", my_pe,
                candidates[0].name, candidates[0].bdf, candidates[0].score,
                have_gpu_bdf ? ishmemi_ibgda_state.gpu_bdf_hint : "unknown");
        }
    }

    bool ishmemi_ibgda_probe_ibverbs()
    {
        ishmemi_ibgda_state.ibverbs_handle = dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (ishmemi_ibgda_state.ibverbs_handle == nullptr) {
            ishmemi_ibgda_state.ibverbs_handle = dlopen("libibverbs.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (ishmemi_ibgda_state.ibverbs_handle == nullptr) {
            return false;
        }

        auto ibv_get_device_list = reinterpret_cast<ibv_get_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_list"));
        auto ibv_free_device_list = reinterpret_cast<ibv_free_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_free_device_list"));

        if ((ibv_get_device_list == nullptr) || (ibv_free_device_list == nullptr)) {
            ishmemi_ibgda_close_ibverbs();
            return false;
        }

        int ndevices = 0;
        /* auto: ibv_get_device_list_fn degrades to void **(*)(int *) when the
         * ibverbs headers are not installed, so ibv_device cannot be named. */
        auto *devices = ibv_get_device_list(&ndevices);
        if (devices == nullptr) {
            ishmemi_ibgda_close_ibverbs();
            return false;
        }

        ibv_free_device_list(devices);
        ishmemi_ibgda_state.has_ib_devices = (ndevices > 0);
        return true;
    }

    /* ── GPU–NIC affinity selection helpers ──────────────────────────── */

    /**
     * Retrieve the GPU PCI BDF via Level-Zero zeDevicePciGetPropertiesExt and
     * store the result in ishmemi_ibgda_state.gpu_bdf_hint.
     */
    static bool ishmemi_ibgda_detect_gpu_bdf()
    {
#if defined(ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES)
        ze_pci_ext_properties_t pci_props = {};
        pci_props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        pci_props.pNext = nullptr;

        ze_result_t res = zeDevicePciGetPropertiesExt(ishmemi_gpu_device, &pci_props);
        if (res == ZE_RESULT_SUCCESS) {
            std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                          sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "%04x:%02x:%02x.%x",
                          pci_props.address.domain, pci_props.address.bus, pci_props.address.device,
                          pci_props.address.function);
            ISHMEM_DEBUG_MSG("IBGDA: GPU PCI BDF detected via Level-Zero: %s\n",
                             ishmemi_ibgda_state.gpu_bdf_hint);
            return true;
        }
        ISHMEM_DEBUG_MSG(
            "IBGDA: zeDevicePciGetPropertiesExt failed (res=0x%x), trying sysfs fallback\n",
            static_cast<unsigned>(res));
#endif

        /* Sysfs fallback: extract PCI BDF directly from the Level-Zero device UUID.
         * For Intel GPUs the UUID layout is:
         *   bytes[0..1] : vendor ID (0x8086, little-endian)
         *   bytes[2..3] : device ID (little-endian)
         *   bytes[8]    : PCI bus number
         *   bytes[9]    : PCI device number
         *   bytes[10]   : PCI function number
         * Domain is always 0x0000 for current Intel platforms.
         * This works correctly with ZE_AFFINITY_MASK since the UUID is read
         * from the already-filtered ishmemi_gpu_device handle. */
        ze_device_properties_t dev_props = {};
        dev_props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (zeDeviceGetProperties(ishmemi_gpu_device, &dev_props) == ZE_RESULT_SUCCESS) {
            const uint8_t *u = dev_props.uuid.id;
            /* Sanity: bytes[0..1] should be Intel vendor 0x8086 */
            if (u[0] == 0x86 && u[1] == 0x80) {
                uint8_t bus = u[8];
                uint8_t dev = u[9];
                uint8_t func = u[10];

                /* UUID does not encode PCI domain.  Try domain 0000 first, then
                 * scan sysfs for a matching bus:dev.func under other domains. */
                bool found = false;
                char candidate[32] = {};
                std::snprintf(candidate, sizeof(candidate), "0000:%02x:%02x.%x", bus, dev, func);
                char sysfs_path[256] = {};
                std::snprintf(sysfs_path, sizeof(sysfs_path), "/sys/bus/pci/devices/%s", candidate);
                if (::access(sysfs_path, F_OK) == 0) {
                    found = true;
                } else {
                    /* Scan /sys/bus/pci/devices/ for XXXX:BB:DD.F with matching BB:DD.F */
                    char suffix[16] = {};
                    std::snprintf(suffix, sizeof(suffix), ":%02x:%02x.%x", bus, dev, func);
                    DIR *dir = ::opendir("/sys/bus/pci/devices");
                    if (dir) {
                        struct dirent *ent;
                        while ((ent = ::readdir(dir)) != nullptr) {
                            const char *name = ent->d_name;
                            size_t nlen = std::strlen(name);
                            size_t slen = std::strlen(suffix);
                            if (nlen > slen && std::strcmp(name + nlen - slen, suffix) == 0) {
                                std::snprintf(candidate, sizeof(candidate), "%s", name);
                                found = true;
                                break;
                            }
                        }
                        ::closedir(dir);
                    }
                }

                if (found) {
                    std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                                  sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "%s", candidate);
                } else {
                    /* Fallback: assume domain 0000 (works for all current Intel platforms) */
                    std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                                  sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "0000:%02x:%02x.%x",
                                  bus, dev, func);
                }
                ISHMEM_DEBUG_MSG("IBGDA: GPU PCI BDF detected via UUID fallback: %s%s\n",
                                 ishmemi_ibgda_state.gpu_bdf_hint,
                                 found ? "" : " (domain assumed 0000)");
                return true;
            }
        }

        ISHMEM_DEBUG_MSG("IBGDA: GPU PCI BDF detection failed (all methods)\n");
        return false;
    }

    /**
     * Read NUMA node for a PCI BDF from sysfs.  Returns -1 on failure.
     */
    static int ishmemi_ibgda_get_numa_node(const char *bdf)
    {
        char path[256];
        std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);
        FILE *fp = std::fopen(path, "r");
        if (fp == nullptr) return -1;
        int node = -1;
        if (std::fscanf(fp, "%d", &node) != 1) node = -1;
        std::fclose(fp);
        return node;
    }

    /**
     * Resolve a PCI BDF to its canonical sysfs device path via realpath().
     * @param bdf  PCI BDF string, e.g. "0000:04:00.0"
     * @param buf  Output buffer, must be at least PATH_MAX bytes.
     * @return true on success.
     */
    static bool ishmemi_ibgda_sysfs_realpath(const char *bdf, char *buf, size_t bufsz)
    {
        char link[256];
        std::snprintf(link, sizeof(link), "/sys/bus/pci/devices/%s", bdf);
        char *rp = realpath(link, nullptr);
        if (rp == nullptr) return false;
        std::snprintf(buf, bufsz, "%s", rp);
        free(rp);
        return true;
    }

    /**
     * Count common path segments (delimited by '/') shared between two sysfs
     * real-paths.  A higher count means the two devices share more of the PCIe
     * topology hierarchy and are therefore topologically closer.
     */
    static int ishmemi_ibgda_common_path_depth(const char *a, const char *b)
    {
        int depth = 0;
        while (*a && *b && *a == *b) {
            if (*a == '/') depth++;
            a++;
            b++;
        }
        return depth;
    }

#if ISHMEMI_HAS_HWLOC
    /**
     * Initialize the hwloc topology object for PCIe device affinity queries.
     * Safe to call multiple times; creates the topology only once.
     */
    static bool ishmemi_ibgda_hwloc_init_topo()
    {
        if (ishmemi_ibgda_state.hwloc_topo != nullptr) return true;
        hwloc_topology_t topo;
        if (hwloc_topology_init(&topo) != 0) return false;
        /* Enable PCIe bridge and device objects in the topology tree */
        hwloc_topology_set_io_types_filter(topo, HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
        if (hwloc_topology_load(topo) != 0) {
            hwloc_topology_destroy(topo);
            return false;
        }
        ishmemi_ibgda_state.hwloc_topo = topo;
        return true;
    }

    static void ishmemi_ibgda_hwloc_fini_topo()
    {
        if (ishmemi_ibgda_state.hwloc_topo != nullptr) {
            hwloc_topology_destroy(ishmemi_ibgda_state.hwloc_topo);
            ishmemi_ibgda_state.hwloc_topo = nullptr;
        }
    }

    /**
     * Query hwloc for the PCIe topology distance between a GPU and a NIC.
     * Returns an additional score:
     *   +1000 : share a PCIe bridge/switch (common ancestor is HWLOC_OBJ_BRIDGE)
     *   +100  : share a NUMA node (common non-IO ancestor is NUMANODE)
     *   +50   : share a CPU package (common non-IO ancestor is PACKAGE)
     *   +10   : share some other non-IO ancestor
     *   0     : cross-package or device not found in topology
     */
    static int ishmemi_ibgda_hwloc_nic_score(const char *gpu_bdf, const char *nic_bdf)
    {
        hwloc_topology_t topo = ishmemi_ibgda_state.hwloc_topo;
        if (topo == nullptr) return 0;

        unsigned gpu_dom = 0, gpu_bus = 0, gpu_dev = 0, gpu_func = 0;
        unsigned nic_dom = 0, nic_bus = 0, nic_dev_id = 0, nic_func = 0;

        /* Accept both "DDDD:BB:DD.F" and "BB:DD.F" formats */
        if (std::sscanf(gpu_bdf, "%x:%x:%x.%x", &gpu_dom, &gpu_bus, &gpu_dev, &gpu_func) != 4) {
            if (std::sscanf(gpu_bdf, "%x:%x.%x", &gpu_bus, &gpu_dev, &gpu_func) != 3) return 0;
        }
        if (std::sscanf(nic_bdf, "%x:%x:%x.%x", &nic_dom, &nic_bus, &nic_dev_id, &nic_func) != 4) {
            if (std::sscanf(nic_bdf, "%x:%x.%x", &nic_bus, &nic_dev_id, &nic_func) != 3) return 0;
        }

        hwloc_obj_t gpu_obj = hwloc_get_pcidev_by_busid(topo, gpu_dom, gpu_bus, gpu_dev, gpu_func);
        hwloc_obj_t nic_obj =
            hwloc_get_pcidev_by_busid(topo, nic_dom, nic_bus, nic_dev_id, nic_func);
        if (gpu_obj == nullptr || nic_obj == nullptr) return 0;

        /* First check: walk the IO parent chain to detect shared PCIe bridge/switch.
         *
         * NOTE: We cannot use hwloc_get_common_ancestor_obj() here because it has a
         * known bug with I/O objects whose parent chains have mixed negative (I/O)
         * and positive (non-I/O) depths.  When two PCI devices diverge at different
         * levels of the I/O subtree the depth-comparison loop can walk past the root
         * and dereference NULL.  Instead, collect the ancestor sets and intersect. */
        {
            /* Collect GPU ancestor set (limited depth — PCI topologies are shallow) */
            constexpr int MAX_ANCESTORS = 32;
            hwloc_obj_t gpu_chain[MAX_ANCESTORS];
            int gpu_len = 0;
            for (hwloc_obj_t p = gpu_obj; p != nullptr && gpu_len < MAX_ANCESTORS; p = p->parent)
                gpu_chain[gpu_len++] = p;

            /* Walk NIC chain and look for the first match in GPU chain */
            for (hwloc_obj_t p = nic_obj; p != nullptr; p = p->parent) {
                for (int i = 0; i < gpu_len; i++) {
                    if (p == gpu_chain[i]) {
                        if (p->type == HWLOC_OBJ_BRIDGE) return 1000;
                        goto non_io_fallback;
                    }
                }
            }
        }

    non_io_fallback:
        /* Fallback: compare non-IO ancestors for NUMA / package affinity */
        {
            hwloc_obj_t gpu_anc = hwloc_get_non_io_ancestor_obj(topo, gpu_obj);
            hwloc_obj_t nic_anc = hwloc_get_non_io_ancestor_obj(topo, nic_obj);
            if (gpu_anc == nullptr || nic_anc == nullptr) return 0;

            if (gpu_anc == nic_anc) {
                if (gpu_anc->type == HWLOC_OBJ_NUMANODE) return 100;
                if (gpu_anc->type == HWLOC_OBJ_PACKAGE) return 50;
                return 10;
            }
        }
        return 0;
    }
#endif /* ISHMEMI_HAS_HWLOC */

    /**
     * Score a NIC candidate's PCIe affinity to the current GPU.
     *   +1000 : share a PCIe bridge/switch (via hwloc when available)
     *   +100  : same NUMA node
     *   +N*10 : shared sysfs path depth beyond /sys/devices/pciXXXX:XX prefix
     *   +1    : device is reachable (base)
     */
    static int ishmemi_ibgda_score_nic(const char *gpu_bdf, const char *nic_bdf)
    {
        int score = 1;

        /* ── NUMA node comparison ──────────────────────────────── */
        int gpu_numa = ishmemi_ibgda_get_numa_node(gpu_bdf);
        int nic_numa = ishmemi_ibgda_get_numa_node(nic_bdf);
        if (gpu_numa >= 0 && gpu_numa == nic_numa) {
            score += 100;
        }

        /* ── Sysfs realpath comparison ─────────────────────────── */
        char gpu_path[PATH_MAX] = {};
        char nic_path[PATH_MAX] = {};
        if (ishmemi_ibgda_sysfs_realpath(gpu_bdf, gpu_path, sizeof(gpu_path)) &&
            ishmemi_ibgda_sysfs_realpath(nic_bdf, nic_path, sizeof(nic_path))) {
            int depth = ishmemi_ibgda_common_path_depth(gpu_path, nic_path);
            /* /sys/devices/pciDDDD:BB = ~4 segments baseline */
            if (depth > 4) {
                score += (depth - 4) * 10;
            }
        }

        /* ── PCIe topology affinity (hwloc) ───────────────────────── */
#if ISHMEMI_HAS_HWLOC
        score += ishmemi_ibgda_hwloc_nic_score(gpu_bdf, nic_bdf);
#endif
        /* Without hwloc, sysfs path depth above serves as topology proxy. */

        return score;
    }

    /**
     * Detect NIC vendor from ibv_device_attr.vendor_id.
     */
    [[maybe_unused]] static ishmemi_ibgda_nic_vendor_t ishmemi_ibgda_classify_vendor(
        uint32_t vendor_id)
    {
        if (vendor_id == ISHMEMI_IBGDA_MLX5_VENDOR_ID) {
            return ISHMEMI_NIC_VENDOR_MLX5;
        }
        if (vendor_id == ISHMEMI_IBGDA_BNXT_VENDOR_ID) {
            return ISHMEMI_NIC_VENDOR_BNXT;
        }
        return ISHMEMI_NIC_VENDOR_UNKNOWN;
    }

    /**
     * Check whether an ibdev belongs to a supported NIC vendor.
     * mlx5 devices have names like "mlx5_0"; bnxt_re devices have names like "bnxt_re0".
     * udev may rename them by PCI location (e.g. "rocep49s0"), so a name that matches
     * neither is classified by the PCI vendor ID of its device in sysfs.
     * Returns the detected vendor or UNKNOWN.
     */
    static ishmemi_ibgda_nic_vendor_t ishmemi_ibgda_classify_ibdev_name(const char *dev_name)
    {
        if (dev_name == nullptr) return ISHMEMI_NIC_VENDOR_UNKNOWN;
        if (std::strstr(dev_name, "mlx5") != nullptr) return ISHMEMI_NIC_VENDOR_MLX5;
        if (std::strstr(dev_name, "bnxt_re") != nullptr) return ISHMEMI_NIC_VENDOR_BNXT;

        char path[256] = {};
        std::snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/vendor", dev_name);
        std::FILE *f = std::fopen(path, "r");
        if (f == nullptr) return ISHMEMI_NIC_VENDOR_UNKNOWN;
        unsigned int vendor_id = 0;
        const bool have_id = (std::fscanf(f, "%x", &vendor_id) == 1);
        std::fclose(f);
        return have_id ? ishmemi_ibgda_classify_vendor(vendor_id) : ISHMEMI_NIC_VENDOR_UNKNOWN;
    }

    static const char *ishmemi_ibgda_vendor_name(ishmemi_ibgda_nic_vendor_t v)
    {
        switch (v) {
            case ISHMEMI_NIC_VENDOR_MLX5:
                return "mlx5";
            case ISHMEMI_NIC_VENDOR_BNXT:
                return "bnxt_re";
            default:
                return "unknown";
        }
    }

    /**
     * Resolve the NIC override string from params / environment variables.
     * Priority: IB_DEV param > ISHMEM_IB_DEV env > IBGDA_NIC param > ISHMEM_IBGDA_NIC env.
     * Returns nullptr if no override is configured.
     */
    [[maybe_unused]] static const char *ishmemi_ibgda_resolve_nic_override()
    {
        if (!ishmemi_params.IB_DEV.empty()) {
            return ishmemi_params.IB_DEV.c_str();
        }
        const char *ib_dev_env = getenv("ISHMEM_IB_DEV");
        if (ib_dev_env && ib_dev_env[0]) {
            return ib_dev_env;
        }
        if (!ishmemi_params.IBGDA_NIC.empty()) {
            return ishmemi_params.IBGDA_NIC.c_str();
        }
        const char *nic_env = getenv("ISHMEM_IBGDA_NIC");
        if (nic_env && nic_env[0]) {
            return nic_env;
        }
        return nullptr;
    }

    /**
     * Enumerate all IB devices and score each candidate against the current GPU.
     * Stores up to max_out candidates sorted by score descending.
     * Returns the number of candidates found (may be 0).
     *
     * @param nic_override   If non-null/non-empty, only match this ibdev name.
     * @param mlx5_only      If true, only consider mlx5 devices (for DEVX UAR path).
     * @param out            Output array of candidates.
     * @param max_out        Size of output array.
     * @param my_pe          PE index for logging.
     */
    static int ishmemi_ibgda_enumerate_nic_candidates(const char *nic_override, bool mlx5_only,
                                                      ishmemi_ibgda_nic_candidate_t *out,
                                                      int max_out, int my_pe)
    {
        auto ibv_get_device_list = reinterpret_cast<ibv_get_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_list"));
        auto ibv_free_device_list = reinterpret_cast<ibv_free_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_free_device_list"));
        auto ibv_get_device_name = reinterpret_cast<ibv_get_device_name_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_name"));

        if (!ibv_get_device_list || !ibv_free_device_list || !ibv_get_device_name) return 0;

        int ndevices = 0;
        /* auto: ibv_get_device_list_fn degrades to void **(*)(int *) when the
         * ibverbs headers are not installed, so ibv_device cannot be named. */
        auto *devices = ibv_get_device_list(&ndevices);
        if (!devices || ndevices <= 0) return 0;

        bool have_gpu_bdf = (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0');
        int n_candidates = 0;

        for (int i = 0; i < ndevices && n_candidates < max_out; i++) {
            const char *dev_name = ibv_get_device_name(devices[i]);
            if (!dev_name) continue;

            /* Vendor classification by name */
            ishmemi_ibgda_nic_vendor_t vendor = ishmemi_ibgda_classify_ibdev_name(dev_name);

            /* In mlx5-only mode, filter by name prefix */
            if (mlx5_only && vendor != ISHMEMI_NIC_VENDOR_MLX5) continue;

            /* If not mlx5_only, accept mlx5 + bnxt_re + log warning for unknown */
            if (!mlx5_only && vendor == ISHMEMI_NIC_VENDOR_UNKNOWN) {
                ISHMEM_DEBUG_MSG(
                    "[PE %d] IBGDA NIC enumerate: skipping unrecognized ibdev=%s "
                    "(not mlx5/bnxt_re); set ISHMEM_IB_DEV=%s to force selection\n",
                    my_pe, dev_name, dev_name);
                continue;
            }

            /* If user requested a specific NIC, skip non-matching devices */
            if (nic_override && nic_override[0] && std::strcmp(dev_name, nic_override) != 0) {
                continue;
            }

            /* Read NIC BDF for affinity scoring */
            char nic_bdf[32] = {};
            if (!ishmemi_ibgda_read_nic_bdf(dev_name, nic_bdf, sizeof(nic_bdf))) nic_bdf[0] = '\0';

            int score = 1;
            if (have_gpu_bdf && nic_bdf[0])
                score = ishmemi_ibgda_score_nic(ishmemi_ibgda_state.gpu_bdf_hint, nic_bdf);

            ISHMEM_DEBUG_MSG("[PE %d] IBGDA NIC candidate: ibdev=%s bdf=%s vendor=%s score=%d\n",
                             my_pe, dev_name, nic_bdf[0] ? nic_bdf : "unknown",
                             ishmemi_ibgda_vendor_name(vendor), score);

            /* Insert sorted by score descending (simple insertion for small N) */
            int pos = n_candidates;
            while (pos > 0 && out[pos - 1].score < score) {
                if (pos < max_out) out[pos] = out[pos - 1];
                pos--;
            }
            if (pos < max_out) {
                auto &c = out[pos];
                std::snprintf(c.name, sizeof(c.name), "%s", dev_name);
                std::snprintf(c.bdf, sizeof(c.bdf), "%s", nic_bdf[0] ? nic_bdf : "unknown");
                c.vendor = vendor;
                c.score = score;
                c.dev_idx = i;
                if (n_candidates < max_out) n_candidates++;
            }
        }

        ibv_free_device_list(devices);
        return n_candidates;
    }

    /**
     * Compute the preferred starting index among tied top-scoring NIC candidates.
     *
     * When a physical NIC has multiple ports (e.g., mlx5_0 and mlx5_1), both ports
     * get the same affinity score. Without tie-breaking, all PEs on the same node
     * would bind to the same port. This function uses the PE index to distribute
     * PEs across equally-scored candidates in round-robin fashion.
     *
     * @param candidates  Sorted candidate array (descending by score).
     * @param n_candidates  Number of candidates.
     * @param my_pe  Current PE index.
     * @return  The index to start trying candidates from.
     */
    [[maybe_unused]] static int ishmemi_ibgda_tie_break_start(
        const ishmemi_ibgda_nic_candidate_t *candidates, int n_candidates, int my_pe)
    {
        if (n_candidates <= 1) return 0;

        /* Count how many candidates share the top score */
        int top_score = candidates[0].score;
        int num_tied = 1;
        while (num_tied < n_candidates && candidates[num_tied].score == top_score) {
            num_tied++;
        }

        if (num_tied <= 1) return 0;

        /* Distribute PEs across tied candidates using PE index */
        int start = my_pe % num_tied;
        ISHMEM_DEBUG_MSG(
            "[PE %d] IBGDA NIC tie-break: %d candidates with top score %d, "
            "starting at index %d\n",
            my_pe, num_tied, top_score, start);
        return start;
    }

    /**
     * Probe and open the best available IB device for CPU-assisted IBGDA mode.
     * Supports both mlx5 and Broadcom bnxt_re NICs (vendor-agnostic via ibverbs).
     * Does NOT allocate DEVX UAR — that is mlx5-specific and only needed for
     * direct-doorbell mode.
     *
     * On success:
     *   - ishmemi_ibgda_state.nic_ctx is set (reusing field name for compat)
     *   - ishmemi_ibgda_state.nic_vendor is set
     *   - ishmemi_ibgda_state.nic_ibdev_name and nic_bdf are filled
     *
     * Returns true on success, false if no suitable NIC found.
     */
    bool ishmemi_ibgda_probe_nic_generic()
    {
#if !ISHMEMI_HAS_IBVERBS_HEADER
        return false;
#else
        auto ibv_get_device_list = reinterpret_cast<ibv_get_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_list"));
        auto ibv_free_device_list = reinterpret_cast<ibv_free_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_free_device_list"));
        auto ibv_get_device_name = reinterpret_cast<ibv_get_device_name_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_name"));
        auto ibv_open_device = reinterpret_cast<ibv_open_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_open_device"));
        auto ibv_close_device = reinterpret_cast<ibv_close_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_close_device"));
        auto pfn_ibv_query_device = reinterpret_cast<ibv_query_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_device"));

        if ((ibv_get_device_list == nullptr) || (ibv_free_device_list == nullptr) ||
            (ibv_get_device_name == nullptr) || (ibv_open_device == nullptr)) {
            return false;
        }

        int my_pe = ishmemi_my_pe;
        bool have_gpu_bdf = (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0');
        const char *nic_override = ishmemi_ibgda_resolve_nic_override();

#if ISHMEMI_HAS_HWLOC
        if (!ishmemi_ibgda_hwloc_init_topo()) {
            ISHMEM_DEBUG_MSG("IBGDA generic probe: hwloc init failed; fallback to sysfs\n");
        }
#endif

        /* Use common enumeration to get sorted candidates */
        ishmemi_ibgda_nic_candidate_t candidates[32] = {};
        int n_candidates =
            ishmemi_ibgda_enumerate_nic_candidates(nic_override, false, candidates, 32, my_pe);

#if ISHMEMI_HAS_HWLOC
        ishmemi_ibgda_hwloc_fini_topo();
#endif

        if (n_candidates <= 0) {
            return false;
        }

        /* Try candidates in score order with tie-breaking: open device, verify vendor.
         * Distribute PEs across equally-scored NIC ports so that two GPUs under the
         * same PCIe switch don't both bind to the same NIC port. */
        ibv_context *best_ctx = nullptr;
        ishmemi_ibgda_nic_vendor_t best_vendor = ISHMEMI_NIC_VENDOR_UNKNOWN;
        int best_idx = -1;

        int ndevices = 0;
        /* auto: ibv_get_device_list_fn degrades to void **(*)(int *) when the
         * ibverbs headers are not installed, so ibv_device cannot be named. */
        auto *devices = ibv_get_device_list(&ndevices);
        if ((devices == nullptr) || (ndevices <= 0)) {
            return false;
        }

        {
            int start_idx = ishmemi_ibgda_tie_break_start(candidates, n_candidates, my_pe);
            int top_score = candidates[0].score;
            int num_tied = 0;
            while (num_tied < n_candidates && candidates[num_tied].score == top_score)
                num_tied++;

            for (int iter = 0; iter < n_candidates; iter++) {
                int ci = (iter < num_tied) ? (start_idx + iter) % num_tied : iter;
                auto &cand = candidates[ci];
                if (cand.dev_idx < 0 || cand.dev_idx >= ndevices) continue;

                ibv_context *ctx = ibv_open_device(devices[cand.dev_idx]);
                if (ctx == nullptr) continue;

                /* Authoritative vendor classification via ibv_query_device */
                ishmemi_ibgda_nic_vendor_t vendor = cand.vendor;
                if (pfn_ibv_query_device != nullptr) {
                    ibv_device_attr attr = {};
                    if (pfn_ibv_query_device(ctx, &attr) == 0) {
                        ishmemi_ibgda_nic_vendor_t id_vendor =
                            ishmemi_ibgda_classify_vendor(attr.vendor_id);
                        if (id_vendor != ISHMEMI_NIC_VENDOR_UNKNOWN) {
                            vendor = id_vendor;
                        }
                    }
                }

                /* Skip devices that are still unrecognized after vendor_id check */
                if (vendor == ISHMEMI_NIC_VENDOR_UNKNOWN) {
                    ISHMEM_WARN_MSG(
                        "[PE %d] IBGDA generic probe: ibdev=%s has unrecognized vendor_id; "
                        "set ISHMEM_IB_DEV=%s to force selection\n",
                        my_pe, cand.name, cand.name);
                    if (ibv_close_device != nullptr) ibv_close_device(ctx);
                    continue;
                }

                best_ctx = ctx;
                best_vendor = vendor;
                best_idx = ci;
                break; /* First successful candidate wins */
            }
        }

        ibv_free_device_list(devices);

        if (best_ctx == nullptr) {
            return false;
        }

        auto &best = candidates[best_idx];
        ishmemi_ibgda_state.nic_ctx = best_ctx;
        ishmemi_ibgda_state.nic_vendor = best_vendor;
        std::snprintf(ishmemi_ibgda_state.nic_ibdev_name,
                      sizeof(ishmemi_ibgda_state.nic_ibdev_name), "%s", best.name);
        std::snprintf(ishmemi_ibgda_state.nic_bdf, sizeof(ishmemi_ibgda_state.nic_bdf), "%s",
                      best.bdf);

        /* For mlx5 NICs, try to dlopen libmlx5 so that init_nic_qps() can use
         * mlx5dv_create_qp (supports ALLOW_SCATTER_TO_CQE, zero recv WRs, etc.)
         * instead of falling back to the generic ibverbs QP path.                */
        if (best_vendor == ISHMEMI_NIC_VENDOR_MLX5 && ishmemi_ibgda_state.mlx5_handle == nullptr) {
            ishmemi_ibgda_state.mlx5_handle = dlopen("libmlx5.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (ishmemi_ibgda_state.mlx5_handle == nullptr) {
                ishmemi_ibgda_state.mlx5_handle = dlopen("libmlx5.so", RTLD_LAZY | RTLD_LOCAL);
            }
            if (ishmemi_ibgda_state.mlx5_handle != nullptr) {
                ISHMEM_DEBUG_MSG(
                    "[PE %d] IBGDA generic probe: loaded libmlx5 for mlx5dv QP support\n", my_pe);
            } else {
                ISHMEM_DEBUG_MSG(
                    "[PE %d] IBGDA generic probe: libmlx5 not found; "
                    "will use ibverbs-only QP path\n",
                    my_pe);
            }
        }

        ISHMEM_DEBUG_MSG(
            "[PE %d] IBGDA generic NIC selected: ibdev=%s bdf=%s vendor=%s score=%d gpu_bdf=%s\n",
            my_pe, ishmemi_ibgda_state.nic_ibdev_name, ishmemi_ibgda_state.nic_bdf,
            ishmemi_ibgda_vendor_name(best_vendor), best.score,
            have_gpu_bdf ? ishmemi_ibgda_state.gpu_bdf_hint : "unknown");

        return true;
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
    }

    bool ishmemi_ibgda_probe_mlx5dv_uar()
    {
#if !ISHMEMI_HAS_MLX5DV_HEADER
        ISHMEM_WARN_MSG("mlx5dv headers not available at build time; skip DEVX UAR bring-up\n");
        return false;
#else
        auto ibv_get_device_list = reinterpret_cast<ibv_get_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_list"));
        auto ibv_free_device_list = reinterpret_cast<ibv_free_device_list_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_free_device_list"));
        auto ibv_get_device_name = reinterpret_cast<ibv_get_device_name_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_get_device_name"));
        auto ibv_open_device = reinterpret_cast<ibv_open_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_open_device"));
        auto ibv_close_device = reinterpret_cast<ibv_close_device_fn>(
            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_close_device"));

        if ((ibv_get_device_list == nullptr) || (ibv_free_device_list == nullptr) ||
            (ibv_get_device_name == nullptr) || (ibv_open_device == nullptr)) {
            return false;
        }

        ishmemi_ibgda_state.mlx5_handle = dlopen("libmlx5.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (ishmemi_ibgda_state.mlx5_handle == nullptr) {
            ishmemi_ibgda_state.mlx5_handle = dlopen("libmlx5.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (ishmemi_ibgda_state.mlx5_handle == nullptr) {
            return false;
        }

        auto mlx5dv_devx_alloc_uar = reinterpret_cast<mlx5dv_devx_alloc_uar_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_alloc_uar"));
        auto mlx5dv_devx_free_uar = reinterpret_cast<mlx5dv_devx_free_uar_fn>(
            dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_free_uar"));

        if ((mlx5dv_devx_alloc_uar == nullptr) || (mlx5dv_devx_free_uar == nullptr)) {
            ishmemi_ibgda_close_mlx5dv();
            return false;
        }

        /* ── Step 0: Get PE index for logging ───────────────────────── */
        int my_pe = ishmemi_my_pe;

        /* ── Step 1: Detect GPU BDF ─────────────────────────────────── */
        if (ishmemi_ibgda_state.gpu_bdf_hint[0] == '\0') {
            if (!ishmemi_ibgda_detect_gpu_bdf()) {
                const char *gpu_bdf_env = getenv("ISHMEM_IBGDA_GPU_BDF");
                if (gpu_bdf_env && gpu_bdf_env[0]) {
                    std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                                  sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "%s", gpu_bdf_env);
                }
            }
        }

        bool have_gpu_bdf = (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0');
        ISHMEM_DEBUG_MSG("[PE %d] IBGDA GPU detected: %s\n", my_pe,
                         have_gpu_bdf ? ishmemi_ibgda_state.gpu_bdf_hint : "unknown");

        /* ── Step 2: Use common enumeration for mlx5-only candidates ── */
        const char *nic_override = ishmemi_ibgda_resolve_nic_override();

#if ISHMEMI_HAS_HWLOC
        if (!ishmemi_ibgda_hwloc_init_topo()) {
            ISHMEM_DEBUG_MSG(
                "IBGDA: hwloc topology init failed; NIC scoring falls back to sysfs heuristics\n");
        }
#endif

        ishmemi_ibgda_nic_candidate_t candidates[32] = {};
        int n_candidates = ishmemi_ibgda_enumerate_nic_candidates(
            nic_override, true /* mlx5_only */, candidates, 32, my_pe);

#if ISHMEMI_HAS_HWLOC
        ishmemi_ibgda_hwloc_fini_topo();
#endif

        if (n_candidates <= 0) {
            ishmemi_ibgda_close_mlx5dv();
            return false;
        }

        /* ── Step 3: Try candidates with tie-breaking: open device + alloc UAR.
         * Distribute PEs across equally-scored NIC ports so that two GPUs under
         * the same PCIe switch don't both bind to the same NIC port. ── */
        int ndevices = 0;
        /* auto: ibv_get_device_list_fn degrades to void **(*)(int *) when the
         * ibverbs headers are not installed, so ibv_device cannot be named. */
        auto *devices = ibv_get_device_list(&ndevices);
        if ((devices == nullptr) || (ndevices <= 0)) {
            ishmemi_ibgda_close_mlx5dv();
            return false;
        }

        ibv_context *best_ctx = nullptr;
        mlx5dv_devx_uar *best_uar = nullptr;
        int best_idx = -1;

        {
            int start_idx = ishmemi_ibgda_tie_break_start(candidates, n_candidates, my_pe);
            int top_score = candidates[0].score;
            int num_tied = 0;
            while (num_tied < n_candidates && candidates[num_tied].score == top_score)
                num_tied++;

            for (int iter = 0; iter < n_candidates; iter++) {
                int ci = (iter < num_tied) ? (start_idx + iter) % num_tied : iter;
                auto &cand = candidates[ci];
                if (cand.dev_idx < 0 || cand.dev_idx >= ndevices) continue;

                ibv_context *ctx = ibv_open_device(devices[cand.dev_idx]);
                if (ctx == nullptr) continue;

                auto *uar = mlx5dv_devx_alloc_uar(ctx, static_cast<int>(MLX5DV_UAR_ALLOC_TYPE_NC));
                if (uar == nullptr) {
                    if (ibv_close_device != nullptr) ibv_close_device(ctx);
                    continue;
                }

                best_ctx = ctx;
                best_uar = uar;
                best_idx = ci;
                break; /* First successful candidate wins */
            }
        }

        ibv_free_device_list(devices);

        if (best_ctx == nullptr) {
            ishmemi_ibgda_close_mlx5dv();
            return false;
        }

        /* ── Step 4: Store the selected NIC into global state ───────── */
        auto &best = candidates[best_idx];
        ishmemi_ibgda_state.nic_ctx = best_ctx;
        ishmemi_ibgda_state.mlx5_uar = best_uar;
        ishmemi_ibgda_state.mlx5_uar_addr = reinterpret_cast<uintptr_t>(best_uar->reg_addr);
        ishmemi_ibgda_state.mlx5_uar_page_id = static_cast<uint32_t>(best_uar->page_id);
        std::snprintf(ishmemi_ibgda_state.nic_ibdev_name,
                      sizeof(ishmemi_ibgda_state.nic_ibdev_name), "%s", best.name);
        std::snprintf(ishmemi_ibgda_state.nic_bdf, sizeof(ishmemi_ibgda_state.nic_bdf), "%s",
                      best.bdf);

        ISHMEM_DEBUG_MSG(
            "[PE %d] IBGDA NIC selected: ibdev=%s bdf=%s score=%d gpu_bdf=%s uar_page_id=%u\n",
            my_pe, ishmemi_ibgda_state.nic_ibdev_name, ishmemi_ibgda_state.nic_bdf, best.score,
            have_gpu_bdf ? ishmemi_ibgda_state.gpu_bdf_hint : "unknown",
            ishmemi_ibgda_state.mlx5_uar_page_id);

        ishmemi_ibgda_state.has_mlx5dv = true;
        ishmemi_ibgda_state.has_devx_uar = true;

        /* Probe for rdma-core UAR DMA-BUF export support (rdma-core >= v62).
         * When available, this eliminates the need for nic_bar_bridge/igub_vmem kernel modules. */
        if (ishmemi_ibgda_state.mlx5_handle != nullptr) {
            void *sym = dlsym(ishmemi_ibgda_state.mlx5_handle, "mlx5dv_devx_uar_export_dmabuf_fd");
            if (sym != nullptr) {
                ishmemi_ibgda_state.has_uar_export_dmabuf = true;
                ISHMEM_DEBUG_MSG(
                    "[PE %d] rdma-core mlx5dv_devx_uar_export_dmabuf_fd detected "
                    "— will use native UAR DMA-BUF export\n",
                    my_pe);
            }
        }

        ishmemi_ibgda_state.nic_vendor = ISHMEMI_NIC_VENDOR_MLX5;
        return true;
#endif
    }

    int ishmemi_ibgda_warn_or_fail(const char *msg)
    {
        ISHMEM_WARN_MSG("%s\n", msg);
        return ishmemi_ibgda_state.strict ? -1 : 0;
    }

    struct ishmemi_ibgda_binding_info_t {
        uint32_t pe = 0;
        char gpu_bdf[32] = {};
        char nic_bdf[32] = {};
        char nic_name[64] = {};
        char ze_affinity_mask[32] = {};
        char expected_nic[64] = {};
    };

    static void ishmemi_ibgda_log_binding_summary()
    {
        if ((ishmemi_runtime == nullptr) || (ishmemi_n_pes <= 0)) {
            return;
        }

        const size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        auto *all = new (std::nothrow) ishmemi_ibgda_binding_info_t[n_pes]{};
        if (all == nullptr) {
            return;
        }

        ishmemi_ibgda_binding_info_t local = {};
        local.pe = static_cast<uint32_t>(ishmemi_my_pe);

        std::snprintf(local.gpu_bdf, sizeof(local.gpu_bdf), "%s",
                      (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0')
                          ? ishmemi_ibgda_state.gpu_bdf_hint
                          : "unknown");
        std::snprintf(
            local.nic_bdf, sizeof(local.nic_bdf), "%s",
            (ishmemi_ibgda_state.nic_bdf[0] != '\0') ? ishmemi_ibgda_state.nic_bdf : "unknown");
        std::snprintf(local.nic_name, sizeof(local.nic_name), "%s",
                      (ishmemi_ibgda_state.nic_ibdev_name[0] != '\0')
                          ? ishmemi_ibgda_state.nic_ibdev_name
                          : "unknown");

        const char *ze_mask = ::getenv("ZE_AFFINITY_MASK");
        std::snprintf(local.ze_affinity_mask, sizeof(local.ze_affinity_mask), "%s",
                      (ze_mask && ze_mask[0]) ? ze_mask : "unset");

        const char *expected_nic = nullptr;
        if (!ishmemi_params.IBGDA_NIC.empty()) {
            expected_nic = ishmemi_params.IBGDA_NIC.c_str();
        } else {
            expected_nic = ::getenv("ISHMEM_IBGDA_NIC");
        }
        std::snprintf(local.expected_nic, sizeof(local.expected_nic), "%s",
                      (expected_nic && expected_nic[0]) ? expected_nic : "auto");

        ishmemi_runtime->fcollect(all, &local, sizeof(local));

        if (ishmemi_my_pe == 0) {
            ISHMEM_DEBUG_MSG("IBGDA GPU-NIC mapping summary (all PEs):\n");
            ISHMEM_DEBUG_MSG(
                "  columns: pe, ZE_AFFINITY_MASK, expected_nic, selected_nic, nic_bdf, gpu_bdf\n");
            for (size_t i = 0; i < n_pes; ++i) {
                ISHMEM_DEBUG_MSG(
                    "  pe=%u ze_mask=%s expected_nic=%s selected_nic=%s nic_bdf=%s gpu_bdf=%s\n",
                    all[i].pe, all[i].ze_affinity_mask, all[i].expected_nic, all[i].nic_name,
                    all[i].nic_bdf, all[i].gpu_bdf);
            }
        }

        delete[] all;
    }

    [[maybe_unused]] bool ishmemi_ibgda_try_integrate_igub()
    {
        using igub_context_handle_t = void *;
        struct igub_nic_device_abi_t {
            uint16_t device_id;
            uint32_t pci_domain;
            uint16_t pci_bus;
            uint16_t pci_dev;
            uint16_t pci_func;
            uint8_t iommu_group;
            char name[64];
        };
        using igub_init_fn = igub_context_handle_t (*)();
        using igub_finalize_fn = int (*)(igub_context_handle_t);
        using igub_set_debug_fn = void (*)(igub_context_handle_t, bool);
        using igub_dump_diagnostics_fn = void (*)(igub_context_handle_t);
        using igub_query_nic_devices_fn =
            int (*)(igub_context_handle_t, igub_nic_device_abi_t *, int);
        using igub_create_qp_mapping_fn =
            void *(*)(igub_context_handle_t, struct ibv_qp *, const void *, const void *);
        /* DEVX variant: no ibv_qp needed, accepts qp_num + uar_page_id directly */
        using igub_create_devx_qp_mapping_fn =
            void *(*)(igub_context_handle_t, uint32_t, /* qp_num */
                      uint32_t,                        /* uar_page_id */
                      const void *,                    /* gpu (optional) */
                      const void *);                   /* nic (optional) */
        using igub_destroy_qp_mapping_fn = int (*)(void *);
        using igub_set_qp_uar_page_id_fn = int (*)(void *, uint32_t);
        using igub_get_uar_gpu_addr_fn = int (*)(void *, uint64_t *);

        if (!ishmemi_ibgda_state.direct_doorbell_enabled || !ishmemi_ibgda_state.has_devx_uar ||
            !ishmemi_ibgda_state.has_nic_qps || (ishmemi_ibgda_state.device_ctx == nullptr) ||
            (ishmemi_ibgda_state.peer_ctx == nullptr)) {
            return false;
        }

        ishmemi_ibgda_state.stats_igub_attempts.fetch_add(1, std::memory_order_relaxed);

        static bool warned_no_lib = false;
        static bool warned_no_symbols = false;
        static bool warned_no_ctx = false;
        /* Only reachable in the mlx5dv-enabled branch below. */
        [[maybe_unused]] static bool warned_no_local_qp = false;
        [[maybe_unused]] static bool warned_no_uar = false;
        [[maybe_unused]] static bool warned_nic_hint_miss = false;
        [[maybe_unused]] static bool warned_backfill_done = false;

        if ((ishmemi_ibgda_state.igub_qp_ctx != nullptr) &&
            (ishmemi_ibgda_state.device_ctx->nic_uar_addr != 0)) {
            return true;
        }

        const char *candidates[] = {"libintel_gpu_uar_bridge.so.1", "libintel_gpu_uar_bridge.so",
                                    "libigub.so.1", "libigub.so"};

        if (ishmemi_ibgda_state.igub_handle == nullptr) {
            for (size_t i = 0; i < (sizeof(candidates) / sizeof(candidates[0])); ++i) {
                ishmemi_ibgda_state.igub_handle = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
                if (ishmemi_ibgda_state.igub_handle != nullptr) {
                    break;
                }
            }
        }

        if (ishmemi_ibgda_state.igub_handle == nullptr) {
            if (!warned_no_lib) {
                warned_no_lib = true;
                ISHMEM_WARN_MSG(
                    "IBGDA TODO: intel_gpu_uar_bridge runtime library not found; "
                    "direct doorbell path remains disabled\n");
            }
            return false;
        }

        auto igub_init =
            reinterpret_cast<igub_init_fn>(dlsym(ishmemi_ibgda_state.igub_handle, "igub_init"));
        auto igub_finalize = reinterpret_cast<igub_finalize_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_finalize"));
        auto igub_set_debug = reinterpret_cast<igub_set_debug_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_set_debug"));
        auto igub_dump_diagnostics = reinterpret_cast<igub_dump_diagnostics_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_dump_diagnostics"));
        /* Only consulted in the mlx5dv-enabled branch below. */
        [[maybe_unused]] auto igub_query_nic_devices = reinterpret_cast<igub_query_nic_devices_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_query_nic_devices"));
        auto igub_create_qp_mapping = reinterpret_cast<igub_create_qp_mapping_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_create_qp_mapping"));
        auto igub_create_devx_qp_mapping = reinterpret_cast<igub_create_devx_qp_mapping_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_create_devx_qp_mapping"));
        auto igub_destroy_qp_mapping = reinterpret_cast<igub_destroy_qp_mapping_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_destroy_qp_mapping"));
        auto igub_set_qp_uar_page_id = reinterpret_cast<igub_set_qp_uar_page_id_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_set_qp_uar_page_id"));
        auto igub_get_uar_gpu_addr = reinterpret_cast<igub_get_uar_gpu_addr_fn>(
            dlsym(ishmemi_ibgda_state.igub_handle, "igub_get_uar_gpu_addr"));

        /* igub_create_devx_qp_mapping is optional (older IGUB may not export it).
         * It is only required when devx_qp_mode == true. */
        if ((igub_init == nullptr) || (igub_finalize == nullptr) ||
            (igub_destroy_qp_mapping == nullptr) || (igub_set_qp_uar_page_id == nullptr) ||
            (igub_get_uar_gpu_addr == nullptr) ||
            ((igub_create_qp_mapping == nullptr) && (igub_create_devx_qp_mapping == nullptr))) {
            ishmemi_ibgda_state.stats_igub_fail_symbol.fetch_add(1, std::memory_order_relaxed);
            if (!warned_no_symbols) {
                warned_no_symbols = true;
                ISHMEM_WARN_MSG(
                    "IBGDA TODO: intel_gpu_uar_bridge symbols are incomplete for UAR backfill "
                    "integration; "
                    "direct doorbell path remains disabled\n");
            }
            dlclose(ishmemi_ibgda_state.igub_handle);
            ishmemi_ibgda_state.igub_handle = nullptr;
            return false;
        }

        if (ishmemi_ibgda_state.igub_ctx == nullptr) {
            ishmemi_ibgda_state.igub_ctx = igub_init();
            if ((ishmemi_ibgda_state.igub_ctx != nullptr) && (igub_set_debug != nullptr) &&
                ishmemi_params.DEBUG) {
                igub_set_debug(ishmemi_ibgda_state.igub_ctx, true);
                if (igub_dump_diagnostics != nullptr) {
                    igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
                }
            }
        }

        if (ishmemi_ibgda_state.igub_ctx == nullptr) {
            ishmemi_ibgda_state.stats_igub_fail_ctx.fetch_add(1, std::memory_order_relaxed);
            if (!warned_no_ctx) {
                warned_no_ctx = true;
                ISHMEM_WARN_MSG(
                    "IBGDA TODO: intel_gpu_uar_bridge initialization failed; "
                    "direct doorbell path remains disabled\n");
            }
            ishmemi_ibgda_release_igub_integration();
            return false;
        }

#if !ISHMEMI_HAS_MLX5DV_HEADER
        ishmemi_ibgda_release_igub_integration();
        return false;
#else
        igub_nic_device_abi_t nic_hint = {};
        bool nic_hint_valid = false;
        if ((igub_query_nic_devices != nullptr) && (ishmemi_ibgda_state.igub_ctx != nullptr)) {
            constexpr int max_nics = 8;
            igub_nic_device_abi_t nic_list[max_nics] = {};
            int nic_count =
                igub_query_nic_devices(ishmemi_ibgda_state.igub_ctx, nic_list, max_nics);
            if (nic_count > 0) {
                auto format_bdf = [](char *out, size_t out_sz, const igub_nic_device_abi_t &nic) {
                    std::snprintf(
                        out, out_sz, "%04x:%02x:%02x.%u", static_cast<unsigned>(nic.pci_domain),
                        static_cast<unsigned>(nic.pci_bus), static_cast<unsigned>(nic.pci_dev),
                        static_cast<unsigned>(nic.pci_func));
                };
                for (int i = 0; i < nic_count; ++i) {
                    if (std::strcmp(nic_list[i].name, ishmemi_ibgda_state.nic_ibdev_name) == 0) {
                        nic_hint = nic_list[i];
                        nic_hint_valid = true;
                        break;
                    }
                }
                if (!nic_hint_valid && (ishmemi_ibgda_state.nic_bdf[0] != '\0')) {
                    for (int i = 0; i < nic_count; ++i) {
                        char nic_bdf[32] = {};
                        format_bdf(nic_bdf, sizeof(nic_bdf), nic_list[i]);
                        if (std::strcmp(nic_bdf, ishmemi_ibgda_state.nic_bdf) == 0) {
                            nic_hint = nic_list[i];
                            nic_hint_valid = true;
                            break;
                        }
                    }
                }
            }
        }
        const void *nic_hint_ptr = nic_hint_valid ? static_cast<const void *>(&nic_hint) : nullptr;
        if (!nic_hint_valid && !warned_nic_hint_miss) {
            warned_nic_hint_miss = true;
            ISHMEM_WARN_MSG(
                "IBGDA: unable to resolve selected NIC (%s, %s) in intel_gpu_uar_bridge; "
                "falling back to bridge-side NIC autodetect\n",
                ishmemi_ibgda_state.nic_ibdev_name, ishmemi_ibgda_state.nic_bdf);
        }

        if (ishmemi_ibgda_state.igub_qp_ctx == nullptr) {
            size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
            size_t local_pe = 0;
            if ((ishmemi_my_pe >= 0) && (static_cast<size_t>(ishmemi_my_pe) < n_pes)) {
                local_pe = static_cast<size_t>(ishmemi_my_pe);
            }

            if (ishmemi_ibgda_state.devx_qp_mode) {
                /* DEVX mode: use QP number + UAR page id directly -- no ibv_qp handle needed */
                if (igub_create_devx_qp_mapping == nullptr) {
                    ishmemi_ibgda_state.stats_igub_fail_qp.fetch_add(1, std::memory_order_relaxed);
                    if (!warned_no_local_qp) {
                        warned_no_local_qp = true;
                        ISHMEM_WARN_MSG(
                            "IBGDA: DEVX mode requires igub_create_devx_qp_mapping but it is "
                            "absent in this IGUB build; direct doorbell path remains disabled\n");
                    }
                    if (ishmemi_params.DEBUG && (igub_dump_diagnostics != nullptr) &&
                        (ishmemi_ibgda_state.igub_ctx != nullptr)) {
                        igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
                    }
                    return false;
                }
                uint32_t devx_local_qpn =
                    ((ishmemi_ibgda_state.nic_qpns != nullptr) && (local_pe < n_pes))
                        ? ishmemi_ibgda_state.nic_qpns[local_pe]
                        : 0u;
                if (devx_local_qpn == 0) {
                    ishmemi_ibgda_state.stats_igub_fail_qp.fetch_add(1, std::memory_order_relaxed);
                    if (!warned_no_local_qp) {
                        warned_no_local_qp = true;
                        ISHMEM_WARN_MSG(
                            "IBGDA: DEVX QP number for local PE is 0; "
                            "direct doorbell path remains disabled\n");
                    }
                    if (ishmemi_params.DEBUG && (igub_dump_diagnostics != nullptr) &&
                        (ishmemi_ibgda_state.igub_ctx != nullptr)) {
                        igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
                    }
                    return false;
                }
                ishmemi_ibgda_state.igub_qp_ctx = igub_create_devx_qp_mapping(
                    ishmemi_ibgda_state.igub_ctx, devx_local_qpn,
                    ishmemi_ibgda_state.mlx5_uar_page_id, nullptr, nic_hint_ptr);
            } else {
                /* ibverbs mode: use ibv_qp handle (first QP slot for local_pe) */
                size_t local_slot = static_cast<size_t>(local_pe) * ishmemi_ibgda_state.qps_per_pe;
                ibv_qp *local_qp = ((ishmemi_ibgda_state.nic_qps != nullptr) && (local_pe < n_pes))
                                       ? ishmemi_ibgda_state.nic_qps[local_slot]
                                       : nullptr;
                if (local_qp == nullptr) {
                    ishmemi_ibgda_state.stats_igub_fail_qp.fetch_add(1, std::memory_order_relaxed);
                    if (!warned_no_local_qp) {
                        warned_no_local_qp = true;
                        ISHMEM_WARN_MSG(
                            "IBGDA TODO: local NIC QP is unavailable for IGUB UAR mapping; "
                            "direct doorbell path remains disabled\n");
                    }
                    if (ishmemi_params.DEBUG && (igub_dump_diagnostics != nullptr) &&
                        (ishmemi_ibgda_state.igub_ctx != nullptr)) {
                        igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
                    }
                    return false;
                }
                ishmemi_ibgda_state.igub_qp_ctx = igub_create_qp_mapping(
                    ishmemi_ibgda_state.igub_ctx, local_qp, nullptr, nic_hint_ptr);
                /* Set DEVX UAR page id so IGUB can resolve the UAR mapping lazily */
                if (ishmemi_ibgda_state.igub_qp_ctx != nullptr) {
                    igub_set_qp_uar_page_id(ishmemi_ibgda_state.igub_qp_ctx,
                                            ishmemi_ibgda_state.mlx5_uar_page_id);
                }
            }

            if (ishmemi_ibgda_state.igub_qp_ctx == nullptr) {
                ishmemi_ibgda_state.stats_igub_fail_qp.fetch_add(1, std::memory_order_relaxed);
                if (!warned_no_local_qp) {
                    warned_no_local_qp = true;
                    ISHMEM_WARN_MSG(
                        "IBGDA TODO: IGUB could not create QP mapping context; "
                        "direct doorbell path remains disabled\n");
                }
                if (ishmemi_params.DEBUG && (igub_dump_diagnostics != nullptr) &&
                    (ishmemi_ibgda_state.igub_ctx != nullptr)) {
                    igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
                }
                return false;
            }
        }

        uint64_t igub_uar_gpu_addr = 0;
        int igub_uar_ret =
            igub_get_uar_gpu_addr(ishmemi_ibgda_state.igub_qp_ctx, &igub_uar_gpu_addr);
        if ((igub_uar_ret != 0) || (igub_uar_gpu_addr == 0)) {
            ishmemi_ibgda_state.stats_igub_fail_uar.fetch_add(1, std::memory_order_relaxed);
            if (!warned_no_uar) {
                warned_no_uar = true;
                ISHMEM_WARN_MSG(
                    "IBGDA TODO: IGUB UAR address backend is not ready (ret=%d); "
                    "direct doorbell path remains disabled\n",
                    igub_uar_ret);
            }
            if (ishmemi_params.DEBUG && (igub_dump_diagnostics != nullptr) &&
                (ishmemi_ibgda_state.igub_ctx != nullptr)) {
                igub_dump_diagnostics(ishmemi_ibgda_state.igub_ctx);
            }
            return false;
        }

        ishmemi_ibgda_state.device_ctx->nic_uar_addr = static_cast<uintptr_t>(igub_uar_gpu_addr);
        ishmemi_ibgda_state.device_ctx->flags |= ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID;
        ishmemi_ibgda_state.stats_igub_success.fetch_add(1, std::memory_order_relaxed);

        if (!warned_backfill_done) {
            warned_backfill_done = true;
            ISHMEM_DEBUG_MSG("IBGDA: IGUB UAR backfill succeeded, nic_uar_addr=0x%llx\n",
                             static_cast<unsigned long long>(igub_uar_gpu_addr));
        }
        return true;
#endif
    }

/* ============================================================
 * IBGDA Native AMO via RDMA Atomic Verbs
 * ============================================================
 * When IBGDA is enabled, the MPI window is a dummy 1-byte buffer,
 * so MPI RMA (including AMO) cannot operate on the symmetric heap.
 * These functions implement AMO using ibv_post_send with
 * IBV_WR_ATOMIC_FETCH_AND_ADD and IBV_WR_ATOMIC_CMP_AND_SWP.
 *
 * Constraints:
 * - RDMA atomics operate on 64-bit values at 8-byte-aligned addresses
 * - Only two verbs: FETCH_AND_ADD, CMP_AND_SWP
 * - Bitwise ops (AND/OR/XOR) require GET + local compute + CAS loop
 * - 32-bit types widened to 64-bit CAS on containing 8-byte word
 */
#if ISHMEMI_HAS_IBVERBS_HEADER

    /* Compute rebased remote RDMA address for a given PE */
    static inline uint64_t ibgda_amo_rebase_addr(int pe, const void *addr)
    {
        uint64_t raddr = reinterpret_cast<uint64_t>(addr);
        const uint64_t local_heap = reinterpret_cast<uint64_t>(ishmemi_heap_base);
        const uint64_t *peer_bases = ishmemi_ibgda_state.peer_heap_bases;
        if (peer_bases != nullptr && local_heap != 0) {
            uint64_t remote_heap = peer_bases[static_cast<size_t>(pe)];
            if (remote_heap != 0 && remote_heap != local_heap) {
                raddr = static_cast<uint64_t>(static_cast<int64_t>(raddr) +
                                              static_cast<int64_t>(remote_heap) -
                                              static_cast<int64_t>(local_heap));
            }
        }
        return raddr;
    }

    /* Outstanding WR counter shared between AMO helpers and batch RDMA path.
     * Tracks actual posted WRs (not signaled CQEs) so the SQ drain threshold
     * compares correctly against nic_qp_depth.  Each signaled WR stores its
     * chunk's WR count in wr_id so the CQ poll can decrement accurately. */
    static std::atomic<uint32_t> ishmemi_ibgda_native_outstanding_wrs{0};

    /* AMOs over the host channel's QPs, own-PE loopback included (defined with it below) */
    static bool host_chan_has_loopback();
    static int host_chan_amo_post_and_poll(int pe, ibv_send_wr *wr);

    /* Post a single RDMA WR and poll for its completion.
     * MUST be called from the proxy thread only.
     * Drains any outstanding batch completions first. */
    static int ibgda_amo_post_and_poll(int pe, ibv_send_wr *wr)
    {
        /* The own PE has no connected data QP; the target's NIC is reached over the
         * loopback, so these stay atomic with the peers' AMOs on the same word.  Without
         * native QPs (direct-doorbell mode) the host channel serves every PE. */
        if (pe == ishmemi_my_pe || !ishmemi_ibgda_has_native_qps())
            return host_chan_amo_post_and_poll(pe, wr);

        /* Flush outstanding batch WRs so the next completion is ours */
        ishmemi_ibgda_native_flush();

        if (ishmemi_ibgda_state.nic_qps == nullptr) return -1;

        /* Multi-QP round-robin selection for AMO */
        const uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
        uint32_t qi = 0;
        if (qps_per_pe > 1 && ishmemi_ibgda_native_qp_rr_cnt != nullptr) {
            qi = ishmemi_ibgda_native_qp_rr_cnt[pe] % qps_per_pe;
            ishmemi_ibgda_native_qp_rr_cnt[pe]++;
        }
        const size_t qp_slot = static_cast<size_t>(pe) * qps_per_pe + qi;
        ibv_qp *qp = ishmemi_ibgda_state.nic_qps[qp_slot];
        if (qp == nullptr) return -1;

        ibv_send_wr *bad_wr = nullptr;
        wr->wr_id = 1; /* 1 WR in this post — used by CQ poll to decrement outstanding_wrs */
        wr->send_flags = IBV_SEND_SIGNALED;
        wr->next = nullptr;

        ISHMEM_DEBUG_MSG("IBGDA AMO: pe=%d qpn=0x%x opcode=%u\n", pe, qp->qp_num, wr->opcode);

        int ret = ibv_post_send(qp, wr, &bad_wr);
        if (__builtin_expect(ret == ENOMEM, 0)) {
            /* SQ full — drain CQ and retry */
            for (int drain = 0; drain < 500; ++drain) {
                ishmemi_ibgda_native_poll_cq_all();
                ret = ibv_post_send(qp, wr, &bad_wr);
                if (ret != ENOMEM) break;
                _mm_pause();
            }
        }
        if (__builtin_expect(ret != 0, 0)) {
            ISHMEM_WARN_MSG("IBGDA AMO: ibv_post_send failed (pe=%d ret=%d errno=%d)\n", pe, ret,
                            errno);
            return ret;
        }

        /* Poll until our signaled completion arrives.
         * Also count any batch completions that arrive before ours. */
        ibv_wc wc[4];
        for (;;) {
            int ne = ibv_poll_cq(ishmemi_ibgda_state.nic_cq, 4, wc);
            if (ne > 0) {
                for (int i = 0; i < ne; ++i) {
                    if (__builtin_expect(wc[i].status != IBV_WC_SUCCESS, 0)) {
                        ISHMEM_WARN_MSG("IBGDA AMO: completion error status=%d\n", wc[i].status);
                        return -1;
                    }
                }
                /* Drain batch WR completions that arrived alongside ours.
                 * Each CQE's wr_id holds the WR count for that signaled chunk.
                 * Our AMO CQE has wr_id=1; skip it, drain only batch CQEs. */
                uint32_t wr_dec = 0;
                for (int j = 0; j < ne - 1; ++j) {
                    wr_dec += static_cast<uint32_t>(wc[j].wr_id);
                }
                if (wr_dec > 0) {
                    uint32_t old_wrs =
                        ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed);
                    uint32_t actual_dec = std::min(wr_dec, old_wrs);
                    ishmemi_ibgda_native_outstanding_wrs.fetch_sub(actual_dec,
                                                                   std::memory_order_relaxed);
                }
                return 0;
            }
            if (__builtin_expect(ne < 0, 0)) return -1;
            _mm_pause();
        }
    }

    /* Forward declarations for software atomic fallback */
    static int ibgda_rdma_write64(int pe, uint64_t remote_addr, uint64_t value);
    static int ibgda_rdma_read64(int pe, uint64_t remote_addr, uint64_t *result);

    /* RDMA CMP_AND_SWP: atomically compares and swaps remote 64-bit word, returns old value */
    static int ibgda_rdma_cas64(int pe, uint64_t remote_addr, uint64_t compare, uint64_t swap_val,
                                uint64_t *old_val)
    {
        uint64_t *staging = static_cast<uint64_t *>(ishmemi_ibgda_state.amo_staging_buf);
        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uint64_t>(staging);
        sge.length = 8;
        sge.lkey = ishmemi_ibgda_state.amo_staging_mr->lkey;

        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_ATOMIC_CMP_AND_SWP;
        wr.wr.atomic.remote_addr = remote_addr;
        wr.wr.atomic.rkey =
            ishmemi_ibgda_state.peer_ctx[static_cast<size_t>(pe) * ishmemi_ibgda_state.qps_per_pe]
                .rkey;
        wr.wr.atomic.compare_add = compare;
        wr.wr.atomic.swap = swap_val;

        int ret = ibgda_amo_post_and_poll(pe, &wr);
        if (ret == 0 && old_val != nullptr) {
            *old_val = *staging;
        }
        return ret;
    }

    /* RDMA READ 8 bytes synchronously (for CAS loop initial value) */
    static int ibgda_rdma_read64(int pe, uint64_t remote_addr, uint64_t *result)
    {
        uint64_t *staging = static_cast<uint64_t *>(ishmemi_ibgda_state.amo_staging_buf);
        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uint64_t>(staging);
        sge.length = 8;
        sge.lkey = ishmemi_ibgda_state.amo_staging_mr->lkey;

        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey =
            ishmemi_ibgda_state.peer_ctx[static_cast<size_t>(pe) * ishmemi_ibgda_state.qps_per_pe]
                .rkey;

        int ret = ibgda_amo_post_and_poll(pe, &wr);
        if (ret == 0 && result != nullptr) {
            *result = *staging;
        }
        return ret;
    }

    /* RDMA WRITE 8 bytes synchronously (for AMO_SET) */
    static int ibgda_rdma_write64(int pe, uint64_t remote_addr, uint64_t value)
    {
        uint64_t *staging = static_cast<uint64_t *>(ishmemi_ibgda_state.amo_staging_buf);
        *staging = value;

        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uint64_t>(staging);
        sge.length = 8;
        sge.lkey = ishmemi_ibgda_state.amo_staging_mr->lkey;

        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey =
            ishmemi_ibgda_state.peer_ctx[static_cast<size_t>(pe) * ishmemi_ibgda_state.qps_per_pe]
                .rkey;

        return ibgda_amo_post_and_poll(pe, &wr);
    }

    /*
     * Generic CAS loop: reads the 8-byte-aligned word containing the target,
     * applies a local transform, and CAS-es it back.  Retries on contention.
     * `transform` takes (old_word) and returns new_word.
     * Returns the old 8-byte word value (before transform).
     */
    template <typename Fn>
    static int ibgda_cas_loop64(int pe, uint64_t aligned_addr, uint64_t *old_out, Fn transform)
    {
        uint64_t cur;
        int ret = ibgda_rdma_read64(pe, aligned_addr, &cur);
        if (ret != 0) return ret;

        for (int attempt = 0; attempt < 1000; ++attempt) {
            uint64_t desired = transform(cur);
            uint64_t prev;
            ret = ibgda_rdma_cas64(pe, aligned_addr, cur, desired, &prev);
            if (ret != 0) return ret;
            if (prev == cur) {
                /* CAS succeeded */
                if (old_out) *old_out = cur;
                return 0;
            }
            /* CAS failed, retry with updated value */
            cur = prev;
        }
        ISHMEM_WARN_MSG("IBGDA AMO CAS loop: exceeded max retries (pe=%d)\n", pe);
        return -1;
    }

    /* Atomic ADD as a compare-and-swap loop.  IBV_WR_ATOMIC_FETCH_AND_ADD does not
     * work reliably on GPU VRAM via ibverbs (CQE SUCCESS but value not updated), and
     * a read-add-write is not atomic with any concurrent update of the word. */
    static int ibgda_rdma_fetch_add64(int pe, uint64_t remote_addr, uint64_t add_val,
                                      uint64_t *old_val)
    {
        return ibgda_cas_loop64(pe, remote_addr, old_val,
                                [&](uint64_t cur) -> uint64_t { return cur + add_val; });
    }

    /* ── Type-generic AMO via RDMA atomics ────────────────────────────────── */

    /* Helper: widen a T value into the correct position within a 64-bit word,
     * based on the sub-word offset of the target address. */
    template <typename T>
    static inline void amo_subword_pack(uint64_t *word, T val, unsigned byte_offset)
    {
        static_assert(sizeof(T) <= 8, "AMO type must fit in 8 bytes");
        ::memcpy(reinterpret_cast<uint8_t *>(word) + byte_offset, &val, sizeof(T));
    }

    template <typename T>
    static inline T amo_subword_extract(uint64_t word, unsigned byte_offset)
    {
        T val;
        ::memcpy(&val, reinterpret_cast<const uint8_t *>(&word) + byte_offset, sizeof(T));
        return val;
    }

    /* Store a non-blocking AMO's result.  fetch may be device memory, which the proxy
     * thread cannot store to: heap buffers go through the heap's host mapping, other
     * device buffers through a copy. */
    template <typename T>
    static int ibgda_amo_store_fetch(T *fetch, T value)
    {
        if (fetch == nullptr) return 0;
        if (ISHMEMI_HOST_IN_HEAP(fetch)) {
            *ISHMEMI_DEVICE_TO_MMAP_ADDR(T, fetch) = value;
            return 0;
        }
        ze_memory_type_t type = ZE_MEMORY_TYPE_UNKNOWN;
        if ((ishmemi_get_memory_type(fetch, &type) == 0) && (type == ZE_MEMORY_TYPE_DEVICE)) {
            return (ishmemi_copy(fetch, &value, sizeof(T)) == nullptr) ? -1 : 0;
        }
        *fetch = value;
        return 0;
    }

    /*
     * ibgda_amo_fetch_op: proxy function for fetch-returning AMOs via RDMA atomics.
     * Handles: AMO_FETCH, AMO_FETCH_ADD, AMO_FETCH_INC, AMO_SWAP, AMO_COMPARE_SWAP,
     *          AMO_FETCH_AND, AMO_FETCH_OR, AMO_FETCH_XOR,
     *          and their _NBI variants.
     */
    template <typename T, ishmemi_op_t OP>
    static int ibgda_amo_fetch_op(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        T *dest = static_cast<T *>(msg->dst);
        T *fetch = static_cast<T *>(msg->fetch);
        const T *src = static_cast<const T *>(msg->src);
        int pe = msg->dest_pe;
        T val = ishmemi_union_get_field_value<T, OP>(msg->value);
        T cond = ishmemi_union_get_field_value<T, OP>(msg->cond);

        T result_val = static_cast<T>(0);
        int ret = 0;

        /*
         * Own PE without the host loopback QP: CPU atomics on the host mapping of
         * the heap.  These are not atomic with the NIC's atomics from the peers on
         * the same word; with the loopback, the RDMA path below is used instead.
         * For float/double: use integer CAS loop since __atomic_* doesn't support FP.
         */
        if (pe == ishmemi_my_pe && !host_chan_has_loopback()) {
            T *gpu_ptr;
            /* AMO_FETCH passes its target as src; every other AMO, AMO_FETCH_NBI included,
             * as dst (src aliases fetch) */
            if constexpr (OP == AMO_FETCH) {
                gpu_ptr = const_cast<T *>(src);
            } else {
                gpu_ptr = dest;
            }
            /* Translate GPU VA to host-visible mmap address */
            T *local_ptr = ISHMEMI_DEVICE_TO_MMAP_ADDR(T, gpu_ptr);

            if constexpr (std::is_floating_point_v<T>) {
                /* Float/double: use integer-width CAS loop */
                using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
                U *iptr = reinterpret_cast<U *>(local_ptr);

                if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
                    U tmp;
                    __atomic_load(iptr, &tmp, __ATOMIC_SEQ_CST);
                    ::memcpy(&result_val, &tmp, sizeof(T));
                } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
                    U exp_i, des_i;
                    ::memcpy(&exp_i, &cond, sizeof(T));
                    ::memcpy(&des_i, &val, sizeof(T));
                    __atomic_compare_exchange_n(iptr, &exp_i, des_i, false, __ATOMIC_SEQ_CST,
                                                __ATOMIC_SEQ_CST);
                    ::memcpy(&result_val, &exp_i, sizeof(T));
                } else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
                    U des_i;
                    ::memcpy(&des_i, &val, sizeof(T));
                    U old_i = __atomic_exchange_n(iptr, des_i, __ATOMIC_SEQ_CST);
                    ::memcpy(&result_val, &old_i, sizeof(T));
                } else {
                    /* ADD/INC/AND/OR/XOR on float: CAS loop */
                    U cur_i;
                    __atomic_load(iptr, &cur_i, __ATOMIC_SEQ_CST);
                    for (int att = 0; att < 1000; ++att) {
                        T cur_t;
                        ::memcpy(&cur_t, &cur_i, sizeof(T));
                        T new_t;
                        if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI)
                            new_t = cur_t + val;
                        else if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI)
                            new_t = cur_t + static_cast<T>(1);
                        else new_t = cur_t; /* shouldn't happen for float */
                        U new_i;
                        ::memcpy(&new_i, &new_t, sizeof(T));
                        U exp_i = cur_i;
                        if (__atomic_compare_exchange_n(iptr, &exp_i, new_i, false,
                                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                            ::memcpy(&result_val, &cur_t, sizeof(T));
                            break;
                        }
                        cur_i = exp_i;
                    }
                }
            } else {
                /* Integer types: direct __atomic builtins */
                if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
                    __atomic_load(local_ptr, &result_val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI) {
                    result_val = __atomic_fetch_add(local_ptr, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
                    result_val = __atomic_fetch_add(local_ptr, static_cast<T>(1), __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
                    T expected = cond;
                    __atomic_compare_exchange_n(local_ptr, &expected, val, false, __ATOMIC_SEQ_CST,
                                                __ATOMIC_SEQ_CST);
                    result_val = expected;
                } else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
                    result_val = __atomic_exchange_n(local_ptr, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI) {
                    result_val = __atomic_fetch_and(local_ptr, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI) {
                    result_val = __atomic_fetch_or(local_ptr, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI) {
                    result_val = __atomic_fetch_xor(local_ptr, val, __ATOMIC_SEQ_CST);
                }
            }

            if constexpr (OP == AMO_FETCH_NBI || OP == AMO_COMPARE_SWAP_NBI || OP == AMO_SWAP_NBI ||
                          OP == AMO_FETCH_INC_NBI || OP == AMO_FETCH_ADD_NBI ||
                          OP == AMO_FETCH_AND_NBI || OP == AMO_FETCH_OR_NBI ||
                          OP == AMO_FETCH_XOR_NBI) {
                return ibgda_amo_store_fetch(fetch, result_val);
            } else {
                if (comp != nullptr)
                    ishmemi_union_set_field_value<T, OP>(comp->completion.ret, result_val);
            }
            return 0;
        }

        /* ── Remote-PE path: RDMA atomics ── */
        const void *target_ptr;
        if constexpr (OP == AMO_FETCH) {
            target_ptr = src;
        } else {
            target_ptr = dest;
        }

        /* Compute 8-byte-aligned remote address and sub-word offset */
        uint64_t raddr = ibgda_amo_rebase_addr(pe, target_ptr);
        uint64_t aligned_raddr = raddr & ~uint64_t(7);
        unsigned byte_offset = static_cast<unsigned>(raddr & 7);

        result_val = static_cast<T>(0);
        ret = 0;

        /* Fast path: 64-bit types at 8-byte-aligned address → direct RDMA atomic */
        if constexpr (sizeof(T) == 8) {
            uint64_t old64 = 0;

            if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
                ret = ibgda_rdma_read64(pe, aligned_raddr, &old64);
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI ||
                                 OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
                uint64_t add_val;
                if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI) {
                    T one = static_cast<T>(1);
                    ::memcpy(&add_val, &one, sizeof(T));
                } else {
                    ::memcpy(&add_val, &val, sizeof(T));
                }
                ret = ibgda_rdma_fetch_add64(pe, aligned_raddr, add_val, &old64);
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
                uint64_t cmp64, swap64;
                ::memcpy(&cmp64, &cond, sizeof(T));
                ::memcpy(&swap64, &val, sizeof(T));
                ret = ibgda_rdma_cas64(pe, aligned_raddr, cmp64, swap64, &old64);
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) {
                /* swap = CAS loop until success */
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t) -> uint64_t {
                    uint64_t new64;
                    ::memcpy(&new64, &val, sizeof(T));
                    return new64;
                });
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI) {
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t, new_t;
                    ::memcpy(&cur_t, &cur, sizeof(T));
                    new_t = cur_t & val;
                    uint64_t r;
                    ::memcpy(&r, &new_t, sizeof(T));
                    return r;
                });
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI) {
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t, new_t;
                    ::memcpy(&cur_t, &cur, sizeof(T));
                    new_t = cur_t | val;
                    uint64_t r;
                    ::memcpy(&r, &new_t, sizeof(T));
                    return r;
                });
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            } else if constexpr (OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI) {
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t, new_t;
                    ::memcpy(&cur_t, &cur, sizeof(T));
                    new_t = cur_t ^ val;
                    uint64_t r;
                    ::memcpy(&r, &new_t, sizeof(T));
                    return r;
                });
                if (ret == 0) ::memcpy(&result_val, &old64, sizeof(T));
            }
        } else {
            /* Sub-word (< 8 bytes): CAS loop on containing 8-byte word */
            uint64_t old64 = 0;

            if constexpr (OP == AMO_FETCH || OP == AMO_FETCH_NBI) {
                ret = ibgda_rdma_read64(pe, aligned_raddr, &old64);
                if (ret == 0) result_val = amo_subword_extract<T>(old64, byte_offset);
            } else if constexpr (OP == AMO_COMPARE_SWAP || OP == AMO_COMPARE_SWAP_NBI) {
                /* CAS on sub-word: read word, check sub-field matches cond, replace with val */
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t = amo_subword_extract<T>(cur, byte_offset);
                    if (::memcmp(&cur_t, &cond, sizeof(T)) != 0) {
                        return cur; /* condition not met, don't change → CAS will succeed trivially
                                     */
                    }
                    uint64_t new_word = cur;
                    amo_subword_pack<T>(&new_word, val, byte_offset);
                    return new_word;
                });
                if (ret == 0) result_val = amo_subword_extract<T>(old64, byte_offset);
            } else {
                /* Generic CAS loop for all other sub-word fetch ops */
                auto apply_op = [&](T cur_t) -> T {
                    if constexpr (OP == AMO_FETCH_ADD || OP == AMO_FETCH_ADD_NBI)
                        return cur_t + val;
                    else if constexpr (OP == AMO_FETCH_INC || OP == AMO_FETCH_INC_NBI)
                        return cur_t + static_cast<T>(1);
                    else if constexpr (OP == AMO_SWAP || OP == AMO_SWAP_NBI) return val;
                    else if constexpr (OP == AMO_FETCH_AND || OP == AMO_FETCH_AND_NBI)
                        return cur_t & val;
                    else if constexpr (OP == AMO_FETCH_OR || OP == AMO_FETCH_OR_NBI)
                        return cur_t | val;
                    else if constexpr (OP == AMO_FETCH_XOR || OP == AMO_FETCH_XOR_NBI)
                        return cur_t ^ val;
                    else return cur_t;
                };
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t = amo_subword_extract<T>(cur, byte_offset);
                    T new_t = apply_op(cur_t);
                    uint64_t new_word = cur;
                    amo_subword_pack<T>(&new_word, new_t, byte_offset);
                    return new_word;
                });
                if (ret == 0) result_val = amo_subword_extract<T>(old64, byte_offset);
            }
        }

        if (ret == 0) {
            if constexpr (OP == AMO_FETCH_NBI || OP == AMO_COMPARE_SWAP_NBI || OP == AMO_SWAP_NBI ||
                          OP == AMO_FETCH_INC_NBI || OP == AMO_FETCH_ADD_NBI ||
                          OP == AMO_FETCH_AND_NBI || OP == AMO_FETCH_OR_NBI ||
                          OP == AMO_FETCH_XOR_NBI) {
                /* NBI: write result to fetch pointer */
                ret = ibgda_amo_store_fetch(fetch, result_val);
            } else {
                /* Blocking: write result to completion */
                if (comp != nullptr)
                    ishmemi_union_set_field_value<T, OP>(comp->completion.ret, result_val);
            }
        }
        return ret;
    }

    /*
     * ibgda_amo_op: proxy function for non-fetch AMOs (SET, ADD, INC, AND, OR, XOR).
     */
    template <typename T, ishmemi_op_t OP>
    static int ibgda_amo_op(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        T *dest = static_cast<T *>(msg->dst);
        int pe = msg->dest_pe;
        T val = ishmemi_union_get_field_value<T, OP>(msg->value);

        /* Own PE without the host loopback QP: CPU atomics on the host mapping, not
         * atomic with the peers' NIC atomics; with the loopback, the RDMA path below */
        if (pe == ishmemi_my_pe && !host_chan_has_loopback()) {
            /* Translate GPU VA to host-visible mmap address */
            T *local_dest = ISHMEMI_DEVICE_TO_MMAP_ADDR(T, dest);
            if constexpr (std::is_floating_point_v<T>) {
                using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
                U *iptr = reinterpret_cast<U *>(local_dest);
                if constexpr (OP == AMO_SET) {
                    U vi;
                    ::memcpy(&vi, &val, sizeof(T));
                    __atomic_store_n(iptr, vi, __ATOMIC_SEQ_CST);
                } else {
                    /* ADD/INC on float: CAS loop */
                    U cur_i;
                    __atomic_load(iptr, &cur_i, __ATOMIC_SEQ_CST);
                    for (int att = 0; att < 1000; ++att) {
                        T cur_t;
                        ::memcpy(&cur_t, &cur_i, sizeof(T));
                        T new_t;
                        if constexpr (OP == AMO_ADD) new_t = cur_t + val;
                        else if constexpr (OP == AMO_INC) new_t = cur_t + static_cast<T>(1);
                        else new_t = cur_t;
                        U new_i;
                        ::memcpy(&new_i, &new_t, sizeof(T));
                        U exp_i = cur_i;
                        if (__atomic_compare_exchange_n(iptr, &exp_i, new_i, false,
                                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                            break;
                        cur_i = exp_i;
                    }
                }
            } else {
                if constexpr (OP == AMO_SET) {
                    __atomic_store_n(local_dest, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_ADD) {
                    __atomic_fetch_add(local_dest, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_INC) {
                    __atomic_fetch_add(local_dest, static_cast<T>(1), __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_AND) {
                    __atomic_fetch_and(local_dest, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_OR) {
                    __atomic_fetch_or(local_dest, val, __ATOMIC_SEQ_CST);
                } else if constexpr (OP == AMO_XOR) {
                    __atomic_fetch_xor(local_dest, val, __ATOMIC_SEQ_CST);
                }
            }
            return 0;
        }

        /* ── Remote-PE path: RDMA atomics ── */
        uint64_t raddr = ibgda_amo_rebase_addr(pe, dest);
        uint64_t aligned_raddr = raddr & ~uint64_t(7);
        unsigned byte_offset = static_cast<unsigned>(raddr & 7);

        int ret = 0;

        if constexpr (OP == AMO_SET) {
            /* SET: fire-and-forget RDMA WRITE (sufficient for shmem_set semantics) */
            if constexpr (sizeof(T) == 8) {
                uint64_t val64;
                ::memcpy(&val64, &val, sizeof(T));
                ret = ibgda_rdma_write64(pe, aligned_raddr, val64);
            } else {
                /* Sub-word SET: CAS loop to preserve other bytes */
                uint64_t old64;
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    uint64_t new_word = cur;
                    amo_subword_pack<T>(&new_word, val, byte_offset);
                    return new_word;
                });
            }
        } else if constexpr (sizeof(T) == 8 && (OP == AMO_ADD || OP == AMO_INC)) {
            /* 64-bit ADD/INC: use RDMA FETCH_AND_ADD (ignore result) */
            uint64_t add_val;
            if constexpr (OP == AMO_INC) {
                T one = static_cast<T>(1);
                ::memcpy(&add_val, &one, sizeof(T));
            } else {
                ::memcpy(&add_val, &val, sizeof(T));
            }
            ret = ibgda_rdma_fetch_add64(pe, aligned_raddr, add_val, nullptr);
        } else {
            /* All other non-fetch ops: CAS loop */
            auto apply_op = [&](T cur_t) -> T {
                if constexpr (OP == AMO_ADD) return cur_t + val;
                else if constexpr (OP == AMO_INC) return cur_t + static_cast<T>(1);
                else if constexpr (OP == AMO_AND) return cur_t & val;
                else if constexpr (OP == AMO_OR) return cur_t | val;
                else if constexpr (OP == AMO_XOR) return cur_t ^ val;
                else return cur_t;
            };

            if constexpr (sizeof(T) == 8) {
                uint64_t old64;
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t;
                    ::memcpy(&cur_t, &cur, sizeof(T));
                    T new_t = apply_op(cur_t);
                    uint64_t r;
                    ::memcpy(&r, &new_t, sizeof(T));
                    return r;
                });
            } else {
                uint64_t old64;
                ret = ibgda_cas_loop64(pe, aligned_raddr, &old64, [&](uint64_t cur) -> uint64_t {
                    T cur_t = amo_subword_extract<T>(cur, byte_offset);
                    T new_t = apply_op(cur_t);
                    uint64_t new_word = cur;
                    amo_subword_pack<T>(&new_word, new_t, byte_offset);
                    return new_word;
                });
            }
        }
        return ret;
    }

    /*
     * ibgda_put_signal_up: proxy upcall for PUT_SIGNAL using native RDMA.
     * Performs RDMA WRITE for data + native flush + RDMA atomic for signal.
     */
    static int ibgda_put_signal_up(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int pe = msg->dest_pe;
        size_t nbytes = msg->nelems;

        /* Data put via native RDMA WRITE */
        int ret = ishmemi_ibgda_native_post_rdma(pe, ISHMEMI_IBGDA_WQE_OP_PUT, msg->src, msg->dst,
                                                 nbytes);
        if (ret != 0) return ret;

        /* Flush to ensure data has landed before signaling */
        ret = ishmemi_ibgda_native_flush();
        if (ret != 0) return ret;

        /* Signal: atomic operation on remote sig_addr */
        uint64_t sig_raddr = ibgda_amo_rebase_addr(pe, msg->sig_addr);
        if (msg->sig_op == ISHMEM_SIGNAL_SET) {
            ret = ibgda_rdma_write64(pe, sig_raddr, msg->signal);
        } else {
            ret = ibgda_rdma_fetch_add64(pe, sig_raddr, msg->signal, nullptr);
        }
        if (ret != 0) return ret;

        /* Final flush for signal completion */
        return ishmemi_ibgda_native_flush();
    }

    /*
     * ibgda_put_signal_nbi_up: proxy upcall for PUT_SIGNAL_NBI using native RDMA.
     * Non-blocking: posts RDMA WRITE for data + RDMA atomic for signal without flush.
     */
    static int ibgda_put_signal_nbi_up(ishmemi_request_t *msg, ishmemi_ringcompletion_t *comp)
    {
        int pe = msg->dest_pe;
        size_t nbytes = msg->nelems;

        /* Data put via native RDMA WRITE */
        int ret = ishmemi_ibgda_native_post_rdma(pe, ISHMEMI_IBGDA_WQE_OP_PUT, msg->src, msg->dst,
                                                 nbytes);
        if (ret != 0) return ret;

        /* Flush data before signal — NIC guarantees ordering within a QP but we
         * need the data RDMA WRITE to complete before the atomic arrives. */
        ret = ishmemi_ibgda_native_flush();
        if (ret != 0) return ret;

        /* Signal: atomic operation on remote sig_addr */
        uint64_t sig_raddr = ibgda_amo_rebase_addr(pe, msg->sig_addr);
        if (msg->sig_op == ISHMEM_SIGNAL_SET) {
            ret = ibgda_rdma_write64(pe, sig_raddr, msg->signal);
        } else {
            ret = ibgda_rdma_fetch_add64(pe, sig_raddr, msg->signal, nullptr);
        }
        return ret;
    }

    /* ── Host-initiated RMA channel ──────────────────────────────────────────
     * With IBGDA on, the MPI window is a 1-byte dummy (see heap_create in
     * runtime_mpi.cpp), so host-initiated RMA cannot use MPI RMA.  The data
     * QPs above belong to the GPU (DEVX) or to the proxy thread, and neither
     * expects a second poster, so host calls get one RC QP per peer and a CQ
     * of their own.  The QPs share the heap MR's PD, so heap buffers are used
     * in place; other local buffers are staged through a registered host
     * bounce buffer.  Every WR is signaled; all state is guarded by `lock`. */
    constexpr uint32_t ISHMEMI_IBGDA_HOST_SQ_DEPTH = 256;
    constexpr size_t ISHMEMI_IBGDA_HOST_BOUNCE_SIZE = 1UL << 20;
    constexpr size_t ISHMEMI_IBGDA_HOST_MAX_WR_BYTES = 1UL << 30;
    constexpr auto ISHMEMI_IBGDA_HOST_POLL_TIMEOUT = std::chrono::seconds(10);

    struct ishmemi_ibgda_host_chan_t {
        std::mutex lock;
        ibv_cq *cq = nullptr;
        ibv_qp **qps = nullptr; /* [n_pes]; own PE is a loopback, nullptr when unconnected */
        void *bounce_buf = nullptr;
        ibv_mr *bounce_mr = nullptr;
        uint32_t sq_depth = 0;
        uint32_t outstanding = 0; /* signaled WRs posted but not yet completed */
        bool ready = false;
        std::atomic<bool> loopback{false}; /* qps[my_pe] is connected */
    };
    static ishmemi_ibgda_host_chan_t ishmemi_ibgda_host_chan;

    template <typename FN>
    static FN host_chan_sym(const char *name)
    {
        return reinterpret_cast<FN>(dlsym(ishmemi_ibgda_state.ibverbs_handle, name));
    }

    static void ishmemi_ibgda_host_chan_destroy()
    {
        ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
        std::lock_guard<std::mutex> guard(hc.lock);
        hc.ready = false;
        hc.loopback = false;
        if (ishmemi_ibgda_state.ibverbs_handle == nullptr) return;

        auto pfn_destroy_qp = host_chan_sym<ibv_destroy_qp_fn>("ibv_destroy_qp");
        auto pfn_destroy_cq = host_chan_sym<ibv_destroy_cq_fn>("ibv_destroy_cq");
        auto pfn_dereg_mr = host_chan_sym<ibv_dereg_mr_fn>("ibv_dereg_mr");

        if (hc.qps != nullptr) {
            for (int pe = 0; pe < ishmemi_n_pes; ++pe) {
                if (hc.qps[pe] != nullptr && pfn_destroy_qp != nullptr) pfn_destroy_qp(hc.qps[pe]);
            }
            delete[] hc.qps;
            hc.qps = nullptr;
        }
        if (hc.cq != nullptr && pfn_destroy_cq != nullptr) pfn_destroy_cq(hc.cq);
        hc.cq = nullptr;
        if (hc.bounce_mr != nullptr && pfn_dereg_mr != nullptr) pfn_dereg_mr(hc.bounce_mr);
        hc.bounce_mr = nullptr;
        ::free(hc.bounce_buf);
        hc.bounce_buf = nullptr;
        hc.outstanding = 0;
    }

    /* Collective.  A PE whose own QP provisioning failed (local_ok false) still takes part in
     * the exchanges, so every PE sees the failure and destroys its channel */
    static void ishmemi_ibgda_host_chan_setup(const ishmemi_ibgda_qp_info_t *peer_info,
                                              const ibv_port_attr &port_attr, int gid_index,
                                              const ibv_device_attr &dev_attr, uint8_t ib_port,
                                              bool local_ok)
    {
        ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
        const size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        const size_t my_pe = static_cast<size_t>(ishmemi_my_pe);

        auto pfn_create_cq = host_chan_sym<ibv_create_cq_fn>("ibv_create_cq");
        auto pfn_create_qp = host_chan_sym<ibv_create_qp_fn>("ibv_create_qp");
        auto pfn_destroy_qp = host_chan_sym<ibv_destroy_qp_fn>("ibv_destroy_qp");
        auto pfn_modify_qp = host_chan_sym<ibv_modify_qp_fn>("ibv_modify_qp");
        auto pfn_reg_mr = host_chan_sym<ibv_reg_mr_fn>("ibv_reg_mr");

        /* my_qpns[pe] is our QP for pe, 0 when there is none.  The exchange
         * always runs so that a local failure cannot hang the other PEs. */
        std::vector<uint32_t> my_qpns(n_pes, 0);
        std::vector<uint32_t> all_qpns(n_pes * n_pes, 0);

        hc.sq_depth = ISHMEMI_IBGDA_HOST_SQ_DEPTH;
        if (dev_attr.max_qp_wr > 0 && static_cast<uint32_t>(dev_attr.max_qp_wr) < hc.sq_depth)
            hc.sq_depth = static_cast<uint32_t>(dev_attr.max_qp_wr);
        int cq_size = static_cast<int>(hc.sq_depth);
        if (dev_attr.max_cqe > 0 && dev_attr.max_cqe < cq_size) {
            /* Posting drains the shared CQ once sq_depth WRs are outstanding, so it must hold
             * that many completions */
            cq_size = dev_attr.max_cqe;
            hc.sq_depth = static_cast<uint32_t>(cq_size);
        }

        bool ok = local_ok && pfn_create_cq && pfn_create_qp && pfn_destroy_qp && pfn_modify_qp &&
                  pfn_reg_mr && ishmemi_ibgda_state.nic_ctx && ishmemi_ibgda_state.nic_pd &&
                  ishmemi_ibgda_state.heap_mr;
        if (ok) {
            hc.qps = new (std::nothrow) ibv_qp *[n_pes] {};
            hc.bounce_buf = ::aligned_alloc(4096, ISHMEMI_IBGDA_HOST_BOUNCE_SIZE);
            ok = (hc.qps != nullptr) && (hc.bounce_buf != nullptr);
        }
        if (ok) {
            hc.bounce_mr = pfn_reg_mr(ishmemi_ibgda_state.nic_pd, hc.bounce_buf,
                                      ISHMEMI_IBGDA_HOST_BOUNCE_SIZE, IBV_ACCESS_LOCAL_WRITE);
            /* Completions are drained before the SQ fills, so the CQ never
             * holds more than sq_depth entries across all QPs. */
            hc.cq = pfn_create_cq(ishmemi_ibgda_state.nic_ctx, cq_size, nullptr, nullptr, 0);
            ok = (hc.bounce_mr != nullptr) && (hc.cq != nullptr);
        }
        /* The own PE gets a loopback QP too: its AMOs then go through the same NIC as
         * the peers' and stay atomic with them (the NIC's atomics are only atomic with
         * each other, not with CPU or GPU atomics on the same word) */
        for (size_t pe = 0; ok && pe < n_pes; ++pe) {
            ibv_qp_init_attr qp_init = {};
            qp_init.qp_type = IBV_QPT_RC;
            qp_init.sq_sig_all = 0;
            qp_init.send_cq = hc.cq;
            qp_init.recv_cq = hc.cq;
            qp_init.cap.max_send_wr = hc.sq_depth;
            qp_init.cap.max_send_sge = 1;
            ibv_qp *qp = pfn_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
            if (qp == nullptr) {
                /* Some drivers reject send-only RC QPs */
                qp_init.cap.max_recv_wr = 1;
                qp_init.cap.max_recv_sge = 1;
                qp = pfn_create_qp(ishmemi_ibgda_state.nic_pd, &qp_init);
            }
            if (qp == nullptr) {
                ISHMEM_WARN_MSG("IBGDA host RMA: ibv_create_qp failed pe=%zu errno=%d\n", pe,
                                errno);
                ok = false;
                break;
            }

            /* Remote access flags: the peer's host QP targets our heap through this QP */
            ibv_qp_attr init_attr = {};
            init_attr.qp_state = IBV_QPS_INIT;
            init_attr.pkey_index = 0;
            init_attr.port_num = ib_port;
            init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                        IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
            if (pfn_modify_qp(
                    qp, &init_attr,
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                ISHMEM_WARN_MSG("IBGDA host RMA: QP INIT failed pe=%zu\n", pe);
                pfn_destroy_qp(qp);
                ok = false;
                break;
            }
            hc.qps[pe] = qp;
            my_qpns[pe] = qp->qp_num;
        }
        if (!ok) std::fill(my_qpns.begin(), my_qpns.end(), 0u);

        ishmemi_runtime->fcollect(all_qpns.data(), my_qpns.data(), n_pes * sizeof(uint32_t));

        const uint8_t rd_atom =
            (dev_attr.max_qp_rd_atom > 0) ? static_cast<uint8_t>(dev_attr.max_qp_rd_atom) : 1;
        size_t connected = 0;
        for (size_t pe = 0; ok && pe < n_pes; ++pe) {
            ibv_qp *qp = hc.qps[pe];
            if (qp == nullptr) continue;
            const uint32_t dest_qpn = all_qpns[pe * n_pes + my_pe];

            bool qp_ok = (dest_qpn != 0);
            if (qp_ok) {
                ibv_qp_attr rtr_attr = {};
                rtr_attr.qp_state = IBV_QPS_RTR;
                rtr_attr.path_mtu = port_attr.active_mtu;
                rtr_attr.dest_qp_num = dest_qpn;
                rtr_attr.rq_psn = 0;
                rtr_attr.max_dest_rd_atomic = rd_atom;
                rtr_attr.min_rnr_timer = 12;
                rtr_attr.ah_attr.is_global = 1;
                rtr_attr.ah_attr.port_num = ib_port;
                rtr_attr.ah_attr.grh.hop_limit = 64;
                rtr_attr.ah_attr.grh.traffic_class =
                    static_cast<uint8_t>(std::clamp(ishmemi_params.IB_TRAFFIC_CLASS, 0L, 255L));
                ::memcpy(rtr_attr.ah_attr.grh.dgid.raw, peer_info[pe].gid, 16);
                rtr_attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
                /* InfiniBand: route on the LID, no GRH (see provision_qps_impl) */
                if (port_attr.link_layer != IBV_LINK_LAYER_ETHERNET) {
                    rtr_attr.ah_attr.is_global = 0;
                    rtr_attr.ah_attr.dlid = peer_info[pe].lid;
                }
                qp_ok = pfn_modify_qp(qp, &rtr_attr,
                                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                                          IBV_QP_MIN_RNR_TIMER) == 0;
            }
            if (qp_ok) {
                ibv_qp_attr rts_attr = {};
                rts_attr.qp_state = IBV_QPS_RTS;
                rts_attr.timeout = 14;
                rts_attr.retry_cnt = 7;
                rts_attr.rnr_retry = 7;
                rts_attr.sq_psn = 0;
                rts_attr.max_rd_atomic = rd_atom;
                qp_ok = pfn_modify_qp(qp, &rts_attr,
                                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                          IBV_QP_MAX_QP_RD_ATOMIC) == 0;
            }
            if (!qp_ok) {
                ISHMEM_WARN_MSG("IBGDA host RMA: cannot connect to pe=%zu (dest_qpn=0x%x)\n", pe,
                                dest_qpn);
                pfn_destroy_qp(qp);
                hc.qps[pe] = nullptr;
                continue;
            }
            ++connected;
        }

        /* Every PE must route through the channel or none: its entries replace the
         * runtime's, and a missing QP would silently drop that PE's operations.  The
         * exchange also keeps any PE from posting before every peer's QP left INIT. */
        int my_connected = (ok && connected == n_pes) ? 1 : 0; /* own-PE loopback included */
        std::vector<int> all_connected(n_pes, 0);
        ishmemi_runtime->fcollect(all_connected.data(), &my_connected, sizeof(int));
        for (size_t pe = 0; ok && pe < n_pes; ++pe) {
            if (all_connected[pe] == 0) {
                ISHMEM_WARN_MSG("IBGDA host RMA: pe=%zu did not connect all its QPs\n", pe);
                ok = false;
            }
        }

        if (ok) {
            hc.ready = true;
            hc.loopback = (hc.qps[my_pe] != nullptr);
            ISHMEM_DEBUG_MSG("IBGDA host RMA: %zu of %zu QP(s) connected, loopback %s\n", connected,
                             n_pes, hc.qps[my_pe] != nullptr ? "on" : "off");
        } else {
            ISHMEM_WARN_MSG(
                "IBGDA host RMA: channel setup failed; host-initiated RMA to remote PEs is "
                "unavailable\n");
            ishmemi_ibgda_host_chan_destroy();
        }
    }

    /* Poll the host CQ until at most `target` WRs are outstanding.  Caller holds the lock. */
    static int host_chan_poll(uint32_t target)
    {
        ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
        ibv_wc wc[16];
        int ret = 0;
        unsigned idle_polls = 0;
        const auto start = std::chrono::steady_clock::now();

        while (hc.outstanding > target) {
            int ne = ibv_poll_cq(hc.cq, 16, wc);
            if (ne < 0) {
                ISHMEM_WARN_MSG("IBGDA host RMA: ibv_poll_cq failed (%d)\n", ne);
                return -1;
            }
            if (ne == 0) {
                if ((++idle_polls % 4096) == 0 &&
                    std::chrono::steady_clock::now() - start > ISHMEMI_IBGDA_HOST_POLL_TIMEOUT) {
                    ISHMEM_WARN_MSG("IBGDA host RMA: timeout with %u WR(s) outstanding\n",
                                    hc.outstanding);
                    return -1;
                }
                continue;
            }
            idle_polls = 0;
            /* Errored and flushed WRs still complete, so keep counting after an error */
            for (int i = 0; i < ne; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    if (ret == 0) {
                        ISHMEM_WARN_MSG("IBGDA host RMA: completion error status=%d qpn=0x%x\n",
                                        wc[i].status, wc[i].qp_num);
                    }
                    ret = -1;
                }
            }
            hc.outstanding -= static_cast<uint32_t>(ne);
        }
        return ret;
    }

    static bool host_chan_has_loopback()
    {
        return ishmemi_ibgda_host_chan.loopback;
    }

    /* One AMO WR on the host QP for pe, waited for.  Its buffers must be in the heap
     * MR's PD. */
    static int host_chan_amo_post_and_poll(int pe, ibv_send_wr *wr)
    {
        ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
        std::lock_guard<std::mutex> guard(hc.lock);
        if (!hc.ready || pe < 0 || pe >= ishmemi_n_pes || hc.qps[pe] == nullptr) return -1;
        if (hc.outstanding >= hc.sq_depth) {
            int ret = host_chan_poll(hc.sq_depth - 1);
            if (ret != 0) return ret;
        }

        wr->send_flags = IBV_SEND_SIGNALED;
        wr->next = nullptr;
        ibv_send_wr *bad_wr = nullptr;
        int ret = ibv_post_send(hc.qps[pe], wr, &bad_wr);
        if (ret != 0) {
            ISHMEM_WARN_MSG("IBGDA host-channel AMO: ibv_post_send failed pe=%d ret=%d\n", pe, ret);
            return ret;
        }
        ++hc.outstanding;
        return host_chan_poll(0);
    }

    /* Post one signaled RDMA WRITE/READ.  Caller holds the lock. */
    /* The own PE has no peer context: its loopback QP uses the local heap MR */
    static inline uint32_t host_chan_rkey(int pe)
    {
        if (pe == ishmemi_my_pe) return ishmemi_ibgda_state.heap_mr->rkey;
        return ishmemi_ibgda_state
            .peer_ctx[static_cast<size_t>(pe) * ishmemi_ibgda_state.qps_per_pe]
            .rkey;
    }

    static int host_chan_post(int pe, ibv_wr_opcode opcode, uint64_t laddr, uint32_t lkey,
                              uint64_t raddr, uint32_t len)
    {
        ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
        if (hc.outstanding >= hc.sq_depth) {
            int ret = host_chan_poll(hc.sq_depth - 1);
            if (ret != 0) return ret;
        }

        ibv_sge sge = {};
        sge.addr = laddr;
        sge.length = len;
        sge.lkey = lkey;

        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = opcode;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = raddr;
        wr.wr.rdma.rkey = host_chan_rkey(pe);

        ibv_send_wr *bad_wr = nullptr;
        int ret = ibv_post_send(hc.qps[pe], &wr, &bad_wr);
        if (ret != 0) {
            ISHMEM_WARN_MSG("IBGDA host RMA: ibv_post_send failed pe=%d ret=%d\n", pe, ret);
            return ret;
        }
        ++hc.outstanding;
        return 0;
    }

    static inline bool host_chan_in_heap(const void *p, size_t nbytes)
    {
        const uintptr_t base = reinterpret_cast<uintptr_t>(ishmemi_heap_base);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        return addr >= base && nbytes <= ishmemi_heap_length &&
               addr - base <= ishmemi_heap_length - nbytes;
    }

    /* Copy between a user buffer and the host bounce buffer; device USM needs a GPU copy */
    static int host_chan_copy(void *dest, const void *src, size_t nbytes, bool device)
    {
        if (!device) {
            ::memcpy(dest, src, nbytes);
            return 0;
        }
        return (ishmemi_copy(dest, src, nbytes) == nullptr) ? -1 : 0;
    }

#endif /* ISHMEMI_HAS_IBVERBS_HEADER */

}  // namespace

bool ishmemi_ibgda_provision_qps(void)
{
    return ishmemi_ibgda_provision_qps_impl();
}

/* Set once the IBGDA AMO upcalls replace the runtime's */
static bool ishmemi_ibgda_amo_upcalls_registered = false;

bool ishmemi_ibgda_own_pe_amo_via_nic(void)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    return ishmemi_ibgda_amo_upcalls_registered && host_chan_has_loopback();
#else
    return false;
#endif
}

void ishmemi_ibgda_register_amo_upcalls(void)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    /* Native QPs, or the host channel (direct-doorbell mode), carry the WRs */
    if (!ishmemi_ibgda_has_native_qps() && !host_chan_has_loopback()) return;
    if (ishmemi_ibgda_state.amo_staging_mr == nullptr) return;
    if (ishmemi_upcall_funcs == nullptr) return;
    ishmemi_ibgda_amo_upcalls_registered = true;

    ISHMEM_DEBUG_MSG("IBGDA: registering native AMO upcall functions\n");

    /* Macro: register non-bitwise AMO ops (valid for all types including float/double) */
#define REG_AMO_BASE(TYPE, TENUM)                                                                  \
    do {                                                                                           \
        ishmemi_upcall_funcs[AMO_FETCH][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH>;              \
        ishmemi_upcall_funcs[AMO_SET][TENUM] = ibgda_amo_op<TYPE, AMO_SET>;                        \
        ishmemi_upcall_funcs[AMO_COMPARE_SWAP][TENUM] =                                            \
            ibgda_amo_fetch_op<TYPE, AMO_COMPARE_SWAP>;                                            \
        ishmemi_upcall_funcs[AMO_SWAP][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_SWAP>;                \
        ishmemi_upcall_funcs[AMO_FETCH_INC][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_INC>;      \
        ishmemi_upcall_funcs[AMO_INC][TENUM] = ibgda_amo_op<TYPE, AMO_INC>;                        \
        ishmemi_upcall_funcs[AMO_FETCH_ADD][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_ADD>;      \
        ishmemi_upcall_funcs[AMO_ADD][TENUM] = ibgda_amo_op<TYPE, AMO_ADD>;                        \
        ishmemi_upcall_funcs[AMO_FETCH_NBI][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_NBI>;      \
        ishmemi_upcall_funcs[AMO_COMPARE_SWAP_NBI][TENUM] =                                        \
            ibgda_amo_fetch_op<TYPE, AMO_COMPARE_SWAP_NBI>;                                        \
        ishmemi_upcall_funcs[AMO_SWAP_NBI][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_SWAP_NBI>;        \
        ishmemi_upcall_funcs[AMO_FETCH_INC_NBI][TENUM] =                                           \
            ibgda_amo_fetch_op<TYPE, AMO_FETCH_INC_NBI>;                                           \
        ishmemi_upcall_funcs[AMO_FETCH_ADD_NBI][TENUM] =                                           \
            ibgda_amo_fetch_op<TYPE, AMO_FETCH_ADD_NBI>;                                           \
    } while (0)

    /* Macro: register bitwise AMO ops (integer types only) */
#define REG_AMO_BITWISE(TYPE, TENUM)                                                               \
    do {                                                                                           \
        ishmemi_upcall_funcs[AMO_FETCH_AND][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_AND>;      \
        ishmemi_upcall_funcs[AMO_AND][TENUM] = ibgda_amo_op<TYPE, AMO_AND>;                        \
        ishmemi_upcall_funcs[AMO_FETCH_OR][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_OR>;        \
        ishmemi_upcall_funcs[AMO_OR][TENUM] = ibgda_amo_op<TYPE, AMO_OR>;                          \
        ishmemi_upcall_funcs[AMO_FETCH_XOR][TENUM] = ibgda_amo_fetch_op<TYPE, AMO_FETCH_XOR>;      \
        ishmemi_upcall_funcs[AMO_XOR][TENUM] = ibgda_amo_op<TYPE, AMO_XOR>;                        \
        ishmemi_upcall_funcs[AMO_FETCH_AND_NBI][TENUM] =                                           \
            ibgda_amo_fetch_op<TYPE, AMO_FETCH_AND_NBI>;                                           \
        ishmemi_upcall_funcs[AMO_FETCH_OR_NBI][TENUM] =                                            \
            ibgda_amo_fetch_op<TYPE, AMO_FETCH_OR_NBI>;                                            \
        ishmemi_upcall_funcs[AMO_FETCH_XOR_NBI][TENUM] =                                           \
            ibgda_amo_fetch_op<TYPE, AMO_FETCH_XOR_NBI>;                                           \
    } while (0)

    /* Integer types within proxy_func_num_types (first 14 type enum entries): base + bitwise.
     * Types like UINT, ULONG, INT, LONG, SIZE, PTRDIFF are beyond the proxy_func_num_types
     * boundary (=14) and must NOT be registered here — they alias to the same C types as
     * UINT32/UINT64/INT32/INT64 and are handled by the amo_impl.h template dispatch. */
    REG_AMO_BASE(uint32_t, UINT32);
    REG_AMO_BITWISE(uint32_t, UINT32);
    REG_AMO_BASE(uint64_t, UINT64);
    REG_AMO_BITWISE(uint64_t, UINT64);
    REG_AMO_BASE(int32_t, INT32);
    REG_AMO_BITWISE(int32_t, INT32);
    REG_AMO_BASE(int64_t, INT64);
    REG_AMO_BITWISE(int64_t, INT64);
    REG_AMO_BASE(unsigned long long, ULONGLONG);
    REG_AMO_BITWISE(unsigned long long, ULONGLONG);
    REG_AMO_BASE(long long, LONGLONG);
    REG_AMO_BITWISE(long long, LONGLONG);

    /* Float/double: base only (no bitwise ops) */
    REG_AMO_BASE(float, FLOAT);
    REG_AMO_BASE(double, DOUBLE);

    /* Signal operations: reuse AMO infrastructure for SIGNAL_SET/SIGNAL_ADD.
     * These ops use the same RDMA atomic mechanism as AMO_SET/AMO_ADD. */
    ishmemi_upcall_funcs[SIGNAL_SET][UINT64] = ibgda_amo_op<uint64_t, AMO_SET>;
    ishmemi_upcall_funcs[SIGNAL_ADD][UINT64] = ibgda_amo_op<uint64_t, AMO_ADD>;

    /* PUT_SIGNAL / PUT_SIGNAL_NBI: native RDMA WRITE + atomic signal */
    ishmemi_upcall_funcs[PUT_SIGNAL][UINT8] = ibgda_put_signal_up;
    ishmemi_upcall_funcs[PUT_SIGNAL_NBI][UINT8] = ibgda_put_signal_nbi_up;

#undef REG_AMO_BASE
#undef REG_AMO_BITWISE
#endif /* ISHMEMI_HAS_IBVERBS_HEADER */
}

int ishmemi_ibgda_preinit(bool gpu_enabled)
{
    if (!ishmemi_params.IB_ENABLE_IBGDA) {
        return 0;
    }

    const bool strict = ishmemi_params.IBGDA_STRICT;
    const char *reason = nullptr;

    if (!gpu_enabled) {
        reason = "GPU support is disabled";
    } else if (!ishmemi_ibgda_probe_ibverbs()) {
        reason = "libibverbs is unavailable";
    } else if (!ishmemi_ibgda_state.has_ib_devices) {
        reason = "no InfiniBand devices were detected";
    }

    /* ishmemi_ibgda_init() repeats the probe from a clean state. */
    ishmemi_ibgda_close_ibverbs();
    ishmemi_ibgda_reset_state();

    if (reason == nullptr) {
        return 0;
    }

    ISHMEM_WARN_MSG("ISHMEM_IB_ENABLE_IBGDA=1 requested, but %s; disabling IBGDA\n", reason);
    ishmemi_params.IB_ENABLE_IBGDA = false;
    return strict ? -1 : 0;
}

int ishmemi_ibgda_init(bool gpu_enabled)
{
    ishmemi_ibgda_free_direct_resources();
    ishmemi_ibgda_close_ibverbs();
    ishmemi_ibgda_close_mlx5dv();
    ishmemi_ibgda_reset_state();

    ishmemi_ibgda_state.requested = ishmemi_params.IB_ENABLE_IBGDA;
    ishmemi_ibgda_state.strict = ishmemi_params.IBGDA_STRICT;
    ishmemi_ibgda_state.direct_doorbell_requested = ishmemi_params.IBGDA_DIRECT_DOORBELL;
    /* Direct doorbell is on by default.  ISHMEM_IBGDA_STRICT only fails init on it when the
     * user asked for it: by default, IBGDA falls back to the CPU-assisted mode. */
    ishmemi_ibgda_state.direct_doorbell_explicit = ishmemi_env["IBGDA_DIRECT_DOORBELL"].second;
    ishmemi_ibgda_state.uar_mmio_mapped = ishmemi_params.IBGDA_ASSUME_UAR_MMIO_MAPPED;
    ishmemi_ibgda_state.amo_host_cq_enabled =
        ishmemi_params.IBGDA_HOST_CQ || ishmemi_params.IBGDA_AMO_HOST_CQ;

    /* Multi-QP: read QPs per PE, round to power-of-2, clamp to the device-side capacity. */
    {
        size_t q = ishmemi_params.IBGDA_QPS_PER_PE;
        if (q == 0) q = 1;
        if (q > ISHMEMI_IBGDA_MAX_QPS_PER_PE) q = ISHMEMI_IBGDA_MAX_QPS_PER_PE;
        uint32_t v = static_cast<uint32_t>(q);
        v--;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        v++;
        ishmemi_ibgda_state.qps_per_pe = v;
        if (v > 1) {
            ISHMEM_DEBUG_MSG("IBGDA: multi-QP mode: %u QPs per PE pair\n", v);
        }
    }

    /* Doorbell batch size: 0 = inline (fastest, single-thread only),
     * >0 = batched (multi-thread safe). Round >0 to power-of-2, clamp [1, 256]. */
    {
        size_t b = ishmemi_params.IBGDA_DB_BATCH_SIZE;
        if (b == 0) {
            ishmemi_ibgda_state.db_batch_size = 0;
        } else {
            if (b > 256) b = 256;
            uint32_t v = static_cast<uint32_t>(b);
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v++;
            ishmemi_ibgda_state.db_batch_size = v;
            ISHMEM_DEBUG_MSG("IBGDA: doorbell batch size: %u\n", v);
        }
    }

    if (!ishmemi_ibgda_state.requested) {
        return 0;
    }

    if (!gpu_enabled) {
        return ishmemi_ibgda_warn_or_fail(
            "ISHMEM_IB_ENABLE_IBGDA=1 requested, but GPU support is disabled");
    }

    ishmemi_ibgda_state.has_ibverbs = ishmemi_ibgda_probe_ibverbs();
    if (!ishmemi_ibgda_state.has_ibverbs) {
        return ishmemi_ibgda_warn_or_fail(
            "ISHMEM_IB_ENABLE_IBGDA=1 requested, but libibverbs is unavailable");
    }

    if (!ishmemi_ibgda_state.has_ib_devices) {
        ishmemi_ibgda_close_ibverbs();
        return ishmemi_ibgda_warn_or_fail(
            "ISHMEM_IB_ENABLE_IBGDA=1 requested, but no InfiniBand devices were detected");
    }

    ishmemi_ibgda_state.enabled = true;
    ishmemi_ibgda_state.proxy_batch_size = std::max<size_t>(1, ishmemi_params.IBGDA_PROXY_BATCH);

    /* ── Always: detect GPU BDF and enumerate NICs for diagnostics ─── */
    {
        int log_pe = ishmemi_my_pe;
        if (ishmemi_ibgda_state.gpu_bdf_hint[0] == '\0') {
            if (!ishmemi_ibgda_detect_gpu_bdf()) {
                const char *gpu_bdf_env = getenv("ISHMEM_IBGDA_GPU_BDF");
                if (gpu_bdf_env && gpu_bdf_env[0]) {
                    std::snprintf(ishmemi_ibgda_state.gpu_bdf_hint,
                                  sizeof(ishmemi_ibgda_state.gpu_bdf_hint), "%s", gpu_bdf_env);
                }
            }
        }
        ISHMEM_DEBUG_MSG("[PE %d] IBGDA GPU BDF: %s\n", log_pe,
                         ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0'
                             ? ishmemi_ibgda_state.gpu_bdf_hint
                             : "unknown");
        /* In proxy mode probe_mlx5dv_uar() is not called, so enumerate NICs here */
        if (!ishmemi_ibgda_state.direct_doorbell_requested) {
#if ISHMEMI_HAS_HWLOC
            if (!ishmemi_ibgda_hwloc_init_topo()) {
                ISHMEM_DEBUG_MSG("IBGDA: hwloc init failed for proxy-mode NIC logging\n");
            }
#endif
            ishmemi_ibgda_log_nic_list(log_pe);
#if ISHMEMI_HAS_HWLOC
            ishmemi_ibgda_hwloc_fini_topo();
#endif
        }
    }

    /*
     * CPU-assisted mode still needs staged device metadata (device_ctx/peer_ctx + staged WQ)
     * so device kernels can emit staged WQEs for host proxy consumption.
     */
    if (!ishmemi_ibgda_state.direct_doorbell_requested) {
        if (ishmemi_ibgda_init_direct_resources() != 0) {
            int staged_ret = ishmemi_ibgda_warn_or_fail(
                "ISHMEM_IB_ENABLE_IBGDA=1 requested, but CPU-assisted staged resources "
                "could not be created; falling back to legacy proxy path");
            if (staged_ret != 0) {
                ishmemi_ibgda_close_ibverbs();
                ishmemi_ibgda_state.enabled = false;
                return staged_ret;
            }
        }

        /*
         * CPU-assisted mode also needs NIC QP skeletons so the host proxy can
         * bypass MPI upcalls and post native ibverbs RDMA operations.
         * Use the vendor-agnostic probe to select the best NIC (mlx5 or bnxt_re).
         * For mlx5, optionally try the mlx5dv probe if the generic one fails.
         */
        if (!ishmemi_ibgda_probe_nic_generic()) {
            /* Generic probe failed — try mlx5-specific probe as last resort */
            if (!ishmemi_ibgda_probe_mlx5dv_uar()) {
                ISHMEM_WARN_MSG(
                    "ISHMEM CPU-assisted IBGDA: no supported NIC found (tried bnxt_re + mlx5); "
                    "proxy will fall back to runtime upcalls\n");
            } else {
                ishmemi_ibgda_state.nic_vendor = ISHMEMI_NIC_VENDOR_MLX5;
            }
        } else {
            ISHMEM_DEBUG_MSG(
                "ISHMEM CPU-assisted IBGDA: NIC selected via generic probe: %s vendor=%s\n",
                ishmemi_ibgda_state.nic_ibdev_name,
                ishmemi_ibgda_vendor_name(ishmemi_ibgda_state.nic_vendor));
        }

        if (ishmemi_ibgda_state.nic_ctx != nullptr) {
            const bool nic_qps_ready = ishmemi_ibgda_init_nic_qps();
            if (!nic_qps_ready) {
                ISHMEM_WARN_MSG(
                    "ISHMEM CPU-assisted IBGDA: NIC QP skeleton initialization failed; "
                    "proxy will fall back to runtime upcalls\n");
            }
        }
    }

    if (ishmemi_ibgda_state.direct_doorbell_requested) {
        const char *strict_msg =
            "ISHMEM_IBGDA_DIRECT_DOORBELL=1 requested with ISHMEM_IBGDA_STRICT=1, but mlx5dv "
            "DEVX UAR bring-up is unavailable";

        /* These are the staged resources the CPU-assisted mode needs as well: STRICT fails on
         * them whether or not direct doorbell was set explicitly */
        if (ishmemi_ibgda_init_direct_resources() != 0) {
            int direct_ret = ishmemi_ibgda_warn_or_fail(
                "ISHMEM_IBGDA_DIRECT_DOORBELL=1 requested, but direct-doorbell staging resources "
                "could not be created; continuing with CPU-assisted IBGDA-like mode");
            if (direct_ret != 0) {
                ishmemi_ibgda_close_ibverbs();
                ishmemi_ibgda_state.enabled = false;
                return direct_ret;
            }
        } else {
            ishmemi_ibgda_state.direct_doorbell_enabled = true;

            if (ishmemi_ibgda_probe_mlx5dv_uar()) {
                ishmemi_ibgda_state.device_ctx->flags |=
                    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_MLX5DV_READY |
                    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID;
                /* Must be GPU VA of mapped NIC UAR MMIO page, not CPU UAR VA. */
                ishmemi_ibgda_state.device_ctx->nic_uar_addr = 0;
                ishmemi_ibgda_state.device_ctx->nic_uar_page_id =
                    ishmemi_ibgda_state.mlx5_uar_page_id;
#if ISHMEMI_HAS_MLX5DV_HEADER
                ishmemi_ibgda_state.device_ctx->nic_uar_alloc_type =
                    static_cast<uint32_t>(MLX5DV_UAR_ALLOC_TYPE_NC);
#else
                ishmemi_ibgda_state.device_ctx->nic_uar_alloc_type = 0;
#endif

                /* Provision NIC QPs: fill SQ layout into GPU-visible peer contexts */
                const bool nic_qps_ready = ishmemi_ibgda_init_nic_qps();

                bool bridge_available = false;
#if ISHMEM_HAS_XE_DRM
                {
                    /* Prefer rdma-core UAR export (no kernel module needed) */
                    if (ishmemi_ibgda_state.has_uar_export_dmabuf) {
                        bridge_available = true;
                        ISHMEM_DEBUG_MSG(
                            "UAR bridge: using rdma-core "
                            "mlx5dv_devx_uar_export_dmabuf_fd\n");
                    } else {
                        const std::string bar_be = ishmemi_params.IBGDA_BAR_BACKEND;
                        if (bar_be == "igub") {
                            bridge_available = (::access("/dev/igub_vmem", R_OK | W_OK) == 0);
                        } else {
                            bridge_available = (::access("/dev/nic_bar_bridge", R_OK | W_OK) == 0);
                        }
                    }
                }
#endif

                if (ishmemi_ibgda_state.uar_mmio_mapped) {
                    ishmemi_ibgda_state.device_ctx->flags |=
                        ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED;
                    ISHMEM_WARN_MSG(
                        "ISHMEM_IBGDA_ASSUME_UAR_MMIO_MAPPED=1: enabling experimental direct "
                        "doorbell skeleton path without verified nic_bar_bridge mapping\n");
                }

                /*
                 * QP provisioning (MR + RESET->INIT->RTR->RTS + fcollect exchange)
                 * must run AFTER ibgda_init returns and the final barrier_all completes
                 * so all PEs participate in the fcollect.  We call it here as a
                 * post-init hook; if runtime is not yet ready these are no-ops.
                 */
                if (!nic_qps_ready) {
                    ISHMEM_WARN_MSG(
                        "ISHMEM mlx5dv/devx UAR enabled: page_id=%u addr=%p, but NIC QP skeleton "
                        "initialization failed; direct path remains gated and proxy fallback stays "
                        "active\n",
                        ishmemi_ibgda_state.mlx5_uar_page_id,
                        reinterpret_cast<void *>(ishmemi_ibgda_state.mlx5_uar_addr));
                } else if (bridge_available) {
                    ISHMEM_DEBUG_MSG(
                        "ISHMEM mlx5dv/devx skeleton enabled: UAR page_id=%u cpu_addr=%p; "
                        "BAR backend is available (IBGDA_BAR_BACKEND=%s), UAR GPU mapping will be "
                        "completed during post-init QP provisioning\n",
                        ishmemi_ibgda_state.mlx5_uar_page_id,
                        reinterpret_cast<void *>(ishmemi_ibgda_state.mlx5_uar_addr),
                        ishmemi_params.IBGDA_BAR_BACKEND.c_str());
                } else if (ishmemi_ibgda_state.uar_mmio_mapped) {
                    ISHMEM_WARN_MSG(
                        "ISHMEM mlx5dv/devx skeleton enabled: UAR page_id=%u cpu_addr=%p; GPU MMIO "
                        "mapping is assumed via ISHMEM_IBGDA_ASSUME_UAR_MMIO_MAPPED=1, direct path "
                        "now waits for post-init QP provisioning\n",
                        ishmemi_ibgda_state.mlx5_uar_page_id,
                        reinterpret_cast<void *>(ishmemi_ibgda_state.mlx5_uar_addr));
                } else {
                    ISHMEM_WARN_MSG(
                        "ISHMEM mlx5dv/devx skeleton enabled: UAR page_id=%u cpu_addr=%p; "
                        "BAR backend unavailable (IBGDA_BAR_BACKEND=%s), falling back to "
                        "CPU-assisted IBGDA\n",
                        ishmemi_ibgda_state.mlx5_uar_page_id,
                        reinterpret_cast<void *>(ishmemi_ibgda_state.mlx5_uar_addr),
                        ishmemi_params.IBGDA_BAR_BACKEND.c_str());

                    /* Direct-doorbell requires GPU-visible UAR MMIO mapping.
                     * If BAR backend is unavailable, downgrade to CPU-assisted IBGDA
                     * instead of falling back to MPI upcalls. */
                    ishmemi_ibgda_free_nic_qps();
                    ishmemi_ibgda_state.direct_doorbell_enabled = false;
                    ishmemi_ibgda_state.direct_doorbell_requested = false;
                    if (ishmemi_ibgda_state.device_ctx != nullptr) {
                        ishmemi_ibgda_state.device_ctx->nic_uar_addr = 0;
                        ishmemi_ibgda_state.device_ctx->flags &=
                            ~(ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED |
                              ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID);
                    }

                    const bool cpu_nic_qps_ready = ishmemi_ibgda_init_nic_qps();
                    if (!cpu_nic_qps_ready) {
                        ISHMEM_WARN_MSG(
                            "ISHMEM fallback to CPU-assisted IBGDA failed to create ibverbs QPs; "
                            "runtime upcall path may still be used\n");
                    } else {
                        ISHMEM_DEBUG_MSG(
                            "ISHMEM fallback active: CPU-assisted IBGDA ibverbs QPs initialized\n");
                    }
                }
            } else {
                ISHMEM_WARN_MSG(
                    "ISHMEM mlx5dv/devx skeleton probe failed; falling back to CPU-assisted "
                    "IBGDA mode\n");
                /* Direct doorbell requires mlx5 DEVX UAR which isn't available
                 * (e.g. Broadcom NIC).  Downgrade gracefully to CPU-assisted IBGDA
                 * so the host proxy can still post ibverbs RDMA ops. */
                ishmemi_ibgda_state.direct_doorbell_enabled = false;
                ishmemi_ibgda_state.direct_doorbell_requested = false;
                if (ishmemi_ibgda_state.device_ctx != nullptr) {
                    ishmemi_ibgda_state.device_ctx->nic_uar_addr = 0;
                    ishmemi_ibgda_state.device_ctx->flags &=
                        ~(ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED |
                          ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID);
                }

                if (!ishmemi_ibgda_probe_nic_generic()) {
                    if (!ishmemi_ibgda_probe_mlx5dv_uar()) {
                        ISHMEM_WARN_MSG(
                            "ISHMEM CPU-assisted IBGDA fallback: no supported NIC found; "
                            "proxy will use runtime upcalls\n");
                    } else {
                        ishmemi_ibgda_state.nic_vendor = ISHMEMI_NIC_VENDOR_MLX5;
                    }
                }

                if (ishmemi_ibgda_state.nic_ctx != nullptr) {
                    const bool cpu_nic_qps_ready = ishmemi_ibgda_init_nic_qps();
                    if (!cpu_nic_qps_ready) {
                        ISHMEM_WARN_MSG(
                            "ISHMEM fallback to CPU-assisted IBGDA failed to create ibverbs QPs; "
                            "runtime upcall path may still be used\n");
                    } else {
                        ISHMEM_DEBUG_MSG(
                            "ISHMEM fallback active: CPU-assisted IBGDA ibverbs QPs initialized "
                            "via vendor-agnostic probe\n");
                    }
                }
            }

            if (ishmemi_ibgda_state.strict && ishmemi_ibgda_state.direct_doorbell_explicit &&
                !ishmemi_ibgda_state.has_devx_uar) {
                ishmemi_ibgda_free_direct_resources();
                ishmemi_ibgda_state.direct_doorbell_enabled = false;
                ishmemi_ibgda_state.enabled = false;
                ishmemi_ibgda_close_mlx5dv();
                ishmemi_ibgda_close_ibverbs();
                return ishmemi_ibgda_warn_or_fail(strict_msg);
            }
        }
    }

    /*
     * Keep libibverbs loaded while the direct-doorbell skeleton is active.
     * Post-init provisioning runs after barrier_all and still depends on
     * dlsym() lookups from the ibverbs handle.
     */
    if (!ishmemi_ibgda_state.direct_doorbell_enabled && !ishmemi_ibgda_state.has_nic_qps) {
        ishmemi_ibgda_close_ibverbs();
    }

    if (ishmemi_ibgda_state.direct_doorbell_enabled) {
        ISHMEM_DEBUG_MSG(
            "Enabled IBGDA-like path (direct-doorbell path enabled; batch=%zu, "
            "qps_provisioned=%s)\n",
            ishmemi_ibgda_state.proxy_batch_size,
            ishmemi_ibgda_state.has_provisioned_qps ? "yes" : "no");
    } else {
        ISHMEM_DEBUG_MSG("Enabled IBGDA-like path (CPU-assisted proxy mode, batch=%zu)\n",
                         ishmemi_ibgda_state.proxy_batch_size);
    }

    /* Print a one-shot global mapping table so users can verify GPU<->NIC affinity. */
    ishmemi_ibgda_log_binding_summary();

    return 0;
}

void ishmemi_ibgda_fini(void)
{
    ishmemi_ibgda_amo_upcalls_registered = false;
    if (ishmemi_ibgda_state.enabled) {
        if (ishmemi_ibgda_state.direct_doorbell_enabled) {
            /* Final drain: catch any lingering CQEs before shutdown */
            ISHMEM_DEBUG_MSG("IBGDA fini: performing final CQ drain\n");
            ishmemi_ibgda_drain_direct_cq();
        }

        /* Print selected GPU-NIC binding info */
        int my_pe = ishmemi_my_pe;
        const char *ze_mask = ::getenv("ZE_AFFINITY_MASK");
        const char *expected_nic = !ishmemi_params.IBGDA_NIC.empty()
                                       ? ishmemi_params.IBGDA_NIC.c_str()
                                       : ::getenv("ISHMEM_IBGDA_NIC");
        ISHMEM_DEBUG_MSG(
            "[PE %d] IBGDA GPU-NIC Binding: ZE_AFFINITY_MASK=%s expected_nic=%s GPU_BDF=%s, "
            "NIC_BDF=%s, NIC_ID=%s\n",
            my_pe, (ze_mask && ze_mask[0]) ? ze_mask : "unset",
            (expected_nic && expected_nic[0]) ? expected_nic : "auto",
            ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0' ? ishmemi_ibgda_state.gpu_bdf_hint
                                                        : "unknown",
            ishmemi_ibgda_state.nic_bdf[0] != '\0' ? ishmemi_ibgda_state.nic_bdf : "unknown",
            ishmemi_ibgda_state.nic_ibdev_name[0] != '\0' ? ishmemi_ibgda_state.nic_ibdev_name
                                                          : "unknown");

        /* Harvest GPU-side counters into host stats before printing */
        if (ishmemi_ibgda_state.device_ctx != nullptr) {
            ishmemi_ibgda_state.stats_fast_path_hit.store(
                ishmemi_ibgda_state.device_ctx->stats_direct_hit, std::memory_order_relaxed);
        }
        ISHMEM_DEBUG_MSG(
            "\n=== IBGDA Statistics (PE %d) ===\n"
            "  device_ctx flags:                 0x%x\n"
            "  device_ctx nic_uar_addr:          %p\n"
            "  device_ctx direct_inflight:       %lu\n"
            "  Direct doorbell hits (GPU):       %lu\n"
            "  Staged WQE hits (GPU):            %lu\n"
            "  Queue full fallbacks:             %lu\n"
            "  Proxy staged WQEs processed:      %lu\n"
            "  IGUB integrate attempts:          %lu\n"
            "  IGUB integrate success:           %lu\n"
            "  IGUB fail: symbols missing:       %lu\n"
            "  IGUB fail: context init:          %lu\n"
            "  IGUB fail: QP mapping:            %lu\n"
            "  IGUB fail: UAR backfill:          %lu\n",
            my_pe,
            (ishmemi_ibgda_state.device_ctx != nullptr) ? ishmemi_ibgda_state.device_ctx->flags
                                                        : 0u,
            (ishmemi_ibgda_state.device_ctx != nullptr)
                ? reinterpret_cast<void *>(ishmemi_ibgda_state.device_ctx->nic_uar_addr)
                : nullptr,
            (ishmemi_ibgda_state.device_ctx != nullptr)
                ? ishmemi_ibgda_state.device_ctx->direct_inflight
                : 0UL,
            ishmemi_ibgda_state.stats_fast_path_hit.load(),
            (ishmemi_ibgda_state.device_ctx != nullptr)
                ? ishmemi_ibgda_state.device_ctx->stats_staged_hit
                : 0UL,
            ishmemi_ibgda_state.stats_queue_full_fallback.load(),
            ishmemi_ibgda_state.stats_proxy_staged_processed.load(),
            ishmemi_ibgda_state.stats_igub_attempts.load(),
            ishmemi_ibgda_state.stats_igub_success.load(),
            ishmemi_ibgda_state.stats_igub_fail_symbol.load(),
            ishmemi_ibgda_state.stats_igub_fail_ctx.load(),
            ishmemi_ibgda_state.stats_igub_fail_qp.load(),
            ishmemi_ibgda_state.stats_igub_fail_uar.load());
        if (ishmemi_ibgda_state.has_provisioned_qps && (ishmemi_ibgda_state.peer_ctx != nullptr)) {
            size_t np = static_cast<size_t>(ishmemi_n_pes);
            uint32_t qpp = ishmemi_ibgda_state.qps_per_pe;
            size_t total_slots = np * static_cast<size_t>(qpp);
            ISHMEM_DEBUG_MSG("  NIC QP provisioned slots (%zu total, %u per PE):\n", total_slots,
                             qpp);
            for (size_t slot = 0; slot < total_slots; ++slot) {
                const ishmemi_ibgda_peer_context_t &pc = ishmemi_ibgda_state.peer_ctx[slot];
                if (pc.sq_num != 0u) {
                    ISHMEM_DEBUG_MSG(
                        "    slot[%zu] (PE=%zu qi=%zu): sq_num=0x%08x  rkey=0x%08x  lkey=0x%08x  "
                        "sq_base=%p  dbr=%p  wq_cnt=%p  slots=%u\n",
                        slot, slot / qpp, slot % qpp, pc.sq_num, pc.rkey, pc.lkey,
                        reinterpret_cast<void *>(pc.nic_wq_base_addr),
                        reinterpret_cast<void *>(pc.nic_db_record_addr),
                        reinterpret_cast<void *>(pc.nic_wq_cnt_addr), pc.nic_wq_slots);
                }
            }
        }
    }
#if ISHMEMI_HAS_IBVERBS_HEADER
    /* Before the heap MR and PD it depends on go away */
    ishmemi_ibgda_host_chan_destroy();
#endif
    ishmemi_ibgda_free_direct_resources();
    ishmemi_ibgda_close_mlx5dv();
    ishmemi_ibgda_close_ibverbs();
#if ISHMEMI_HAS_HWLOC
    ishmemi_ibgda_hwloc_fini_topo();
#endif
    ishmemi_ibgda_reset_state();
}

bool ishmemi_ibgda_is_enabled(void)
{
    return ishmemi_ibgda_state.enabled;
}

bool ishmemi_ibgda_host_rma_is_ready(void)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    std::lock_guard<std::mutex> guard(ishmemi_ibgda_host_chan.lock);
    return ishmemi_ibgda_host_chan.ready;
#else
    return false;
#endif
}

bool ishmemi_ibgda_host_has_loopback(void)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
    std::lock_guard<std::mutex> guard(hc.lock);
    return hc.ready && hc.qps[ishmemi_my_pe] != nullptr;
#else
    return false;
#endif
}

int ishmemi_ibgda_host_rma(int pe, bool is_put, void *local_buf, void *remote_sym, size_t nbytes,
                           bool wait)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
    if (nbytes == 0) return 0;
    if (!host_chan_in_heap(remote_sym, nbytes)) {
        ISHMEM_WARN_MSG("IBGDA host RMA: remote buffer %p (%zu bytes) is outside the heap\n",
                        remote_sym, nbytes);
        return -1;
    }
    if (pe == ishmemi_my_pe) {
        void *dest = is_put ? remote_sym : local_buf;
        const void *src = is_put ? local_buf : remote_sym;
        return (ishmemi_copy(dest, src, nbytes) == nullptr) ? -1 : 0;
    }

    std::lock_guard<std::mutex> guard(hc.lock);
    if (!hc.ready || pe < 0 || pe >= ishmemi_n_pes || hc.qps[pe] == nullptr) {
        ISHMEM_WARN_MSG("IBGDA host RMA: no host QP connected to pe=%d\n", pe);
        return -1;
    }

    const ibv_wr_opcode opcode = is_put ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
    const uint64_t raddr = ibgda_amo_rebase_addr(pe, remote_sym);
    uint8_t *local = static_cast<uint8_t *>(local_buf);
    int ret = 0;

    /* Heap buffer: RDMA straight from or into it */
    if (host_chan_in_heap(local_buf, nbytes)) {
        const ibv_mr *mr = ishmemi_ibgda_state.heap_mr;
        const uintptr_t iova_base = static_cast<uintptr_t>(ishmemi_ibgda_heap_iova());
        const uint64_t laddr = iova_base + (reinterpret_cast<uintptr_t>(local_buf) -
                                            reinterpret_cast<uintptr_t>(ishmemi_heap_base));
        for (size_t off = 0; off < nbytes && ret == 0; off += ISHMEMI_IBGDA_HOST_MAX_WR_BYTES) {
            const size_t len = std::min(ISHMEMI_IBGDA_HOST_MAX_WR_BYTES, nbytes - off);
            ret = host_chan_post(pe, opcode, laddr + off, mr->lkey, raddr + off,
                                 static_cast<uint32_t>(len));
        }
        if (ret == 0 && wait) ret = host_chan_poll(0);
        return ret;
    }

    /* Any other buffer: stage through the bounce buffer, which must drain before reuse */
    ze_memory_type_t type = ZE_MEMORY_TYPE_UNKNOWN;
    const bool device =
        (ishmemi_get_memory_type(local_buf, &type) == 0) && (type == ZE_MEMORY_TYPE_DEVICE);
    const uint64_t bounce = reinterpret_cast<uint64_t>(hc.bounce_buf);
    for (size_t off = 0; off < nbytes && ret == 0; off += ISHMEMI_IBGDA_HOST_BOUNCE_SIZE) {
        const size_t len = std::min(ISHMEMI_IBGDA_HOST_BOUNCE_SIZE, nbytes - off);
        if (is_put) ret = host_chan_copy(hc.bounce_buf, local + off, len, device);
        if (ret == 0)
            ret = host_chan_post(pe, opcode, bounce, hc.bounce_mr->lkey, raddr + off,
                                 static_cast<uint32_t>(len));
        if (ret == 0) ret = host_chan_poll(0);
        if (ret == 0 && !is_put) ret = host_chan_copy(local + off, hc.bounce_buf, len, device);
    }
    return ret;
#else
    (void) pe;
    (void) is_put;
    (void) local_buf;
    (void) remote_sym;
    (void) nbytes;
    (void) wait;
    return -1;
#endif
}

int ishmemi_ibgda_host_rma_quiet(void)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    std::lock_guard<std::mutex> guard(ishmemi_ibgda_host_chan.lock);
    if (!ishmemi_ibgda_host_chan.ready) return 0;
    return host_chan_poll(0);
#else
    return 0;
#endif
}

int ishmemi_ibgda_host_atomic64(int pe, void *remote_sym, bool cas, uint64_t compare, uint64_t swap,
                                uint64_t *old_val)
{
#if ISHMEMI_HAS_IBVERBS_HEADER
    ishmemi_ibgda_host_chan_t &hc = ishmemi_ibgda_host_chan;
    if ((reinterpret_cast<uintptr_t>(remote_sym) & 7) != 0 || !host_chan_in_heap(remote_sym, 8)) {
        ISHMEM_WARN_MSG("IBGDA host AMO: remote word %p is unaligned or outside the heap\n",
                        remote_sym);
        return -1;
    }

    std::lock_guard<std::mutex> guard(hc.lock);
    if (!hc.ready || pe < 0 || pe >= ishmemi_n_pes || hc.qps[pe] == nullptr) {
        ISHMEM_WARN_MSG("IBGDA host AMO: no host QP connected to pe=%d\n", pe);
        return -1;
    }
    /* Free to use: every bounce-buffer user drains the CQ before releasing the lock */
    uint64_t *result = static_cast<uint64_t *>(hc.bounce_buf);
    const uint64_t raddr = ibgda_amo_rebase_addr(pe, remote_sym);

    int ret = 0;
    if (cas) {
        if (hc.outstanding >= hc.sq_depth) ret = host_chan_poll(hc.sq_depth - 1);
        if (ret != 0) return ret;

        ibv_sge sge = {};
        sge.addr = reinterpret_cast<uint64_t>(result);
        sge.length = 8;
        sge.lkey = hc.bounce_mr->lkey;

        ibv_send_wr wr = {};
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_ATOMIC_CMP_AND_SWP;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.atomic.remote_addr = raddr;
        wr.wr.atomic.rkey = host_chan_rkey(pe);
        wr.wr.atomic.compare_add = compare;
        wr.wr.atomic.swap = swap;

        ibv_send_wr *bad_wr = nullptr;
        ret = ibv_post_send(hc.qps[pe], &wr, &bad_wr);
        if (ret != 0) {
            ISHMEM_WARN_MSG("IBGDA host AMO: ibv_post_send failed pe=%d ret=%d\n", pe, ret);
            return ret;
        }
        ++hc.outstanding;
    } else {
        ret = host_chan_post(pe, IBV_WR_RDMA_READ, reinterpret_cast<uint64_t>(result),
                             hc.bounce_mr->lkey, raddr, 8);
        if (ret != 0) return ret;
    }

    ret = host_chan_poll(0);
    if (ret == 0 && old_val != nullptr) *old_val = *result;
    return ret;
#else
    (void) pe;
    (void) remote_sym;
    (void) cas;
    (void) compare;
    (void) swap;
    (void) old_val;
    return -1;
#endif
}

bool ishmemi_ibgda_direct_doorbell_is_enabled(void)
{
    return ishmemi_ibgda_state.enabled && ishmemi_ibgda_state.direct_doorbell_enabled;
}

size_t ishmemi_ibgda_proxy_batch_size(void)
{
    return ishmemi_ibgda_state.enabled ? ishmemi_ibgda_state.proxy_batch_size : 1;
}

ishmemi_ibgda_device_context_t *ishmemi_ibgda_device_context(void)
{
    return ishmemi_ibgda_state.device_ctx;
}

/* Copy the context to VRAM for device code, which reads it on every operation; the host keeps
 * using its own copy (see ishmemi_ibgda_device_context_t).  Call once init has written the
 * context for the last time.  Returns the copy device code must use: the VRAM one, or the host
 * one if VRAM cannot be allocated or written. */
ishmemi_ibgda_device_context_t *ishmemi_ibgda_publish_device_context(void)
{
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_state.device_ctx;
    if (ctx == nullptr) return nullptr;
    if (ishmemi_ibgda_state.device_ctx_vram == nullptr) {
        if (ishmemi_usm_alloc_device((void **) &ishmemi_ibgda_state.device_ctx_vram,
                                     sizeof(ishmemi_ibgda_device_context_t)) != 0) {
            ishmemi_ibgda_state.device_ctx_vram = nullptr;
            ISHMEM_WARN_MSG(
                "IBGDA: VRAM alloc for the device context failed, the GPU reads it "
                "from host memory\n");
            return ctx;
        }
    }
    if (!ibgda_gpu_memcpy(ishmemi_ibgda_state.device_ctx_vram, ctx,
                          sizeof(ishmemi_ibgda_device_context_t))) {
        ISHMEMI_FREE(ishmemi_usm_free, ishmemi_ibgda_state.device_ctx_vram);
        ISHMEM_WARN_MSG(
            "IBGDA: copying the device context to VRAM failed, the GPU reads it from "
            "host memory\n");
        return ctx;
    }
    return ishmemi_ibgda_state.device_ctx_vram;
}

void ishmemi_ibgda_get_stats(ishmemi_ibgda_stats_t *stats)
{
    if (stats != nullptr) {
        /* Harvest GPU-side direct doorbell counter */
        if (ishmemi_ibgda_state.device_ctx != nullptr) {
            ishmemi_ibgda_state.stats_fast_path_hit.store(
                ishmemi_ibgda_state.device_ctx->stats_direct_hit, std::memory_order_relaxed);
        }
        stats->fast_path_hit = ishmemi_ibgda_state.stats_fast_path_hit.load();
        stats->queue_full_fallback = ishmemi_ibgda_state.stats_queue_full_fallback.load();
        stats->proxy_staged_processed = ishmemi_ibgda_state.stats_proxy_staged_processed.load();
    }
}

void ishmemi_ibgda_record_proxy_staged_processed(uint64_t count)
{
    if (count != 0) {
        ishmemi_ibgda_state.stats_proxy_staged_processed.fetch_add(count,
                                                                   std::memory_order_relaxed);
    }
}

bool ishmemi_ibgda_has_native_qps(void)
{
    /* Mode split:
     * - CPU-assisted mode (DIRECT_DOORBELL=0): use ibverbs/native proxy QPs.
     * - Direct-doorbell mode (DIRECT_DOORBELL=1): DEVX/GPU-triggered path.
     * Keep these paths strictly separated to avoid behavioral confusion. */
    if (!ishmemi_ibgda_state.enabled || !ishmemi_ibgda_state.has_provisioned_qps) return false;

    /* DEVX direct-doorbell mode does not use CPU native_post_rdma path. */
    if (ishmemi_ibgda_state.devx_qp_mode) {
        return false;
    }

    /* Non-DEVX: CPU-assisted ibverbs/proxy data path (works for mlx5 + bnxt_re). */
    return ishmemi_ibgda_state.has_nic_qps && (ishmemi_ibgda_state.nic_qps != nullptr) &&
           (ishmemi_ibgda_state.heap_mr != nullptr) && (ishmemi_ibgda_state.nic_cq != nullptr);
}

/* Forward declaration — defined below native_post_rdma */
int ishmemi_ibgda_native_poll_cq_all(void);

int ishmemi_ibgda_native_post_rdma(int pe, uint32_t opcode, const void *local_addr,
                                   void *remote_addr, size_t nbytes)
{
#if !ISHMEMI_HAS_IBVERBS_HEADER
    (void) pe;
    (void) opcode;
    (void) local_addr;
    (void) remote_addr;
    (void) nbytes;
    return -1;
#else
    ishmemi_ibgda_wqe_t wqe = {};
    wqe.opcode = opcode;
    wqe.remote_pe = pe;
    wqe.local_addr = reinterpret_cast<uintptr_t>(local_addr);
    wqe.remote_addr = reinterpret_cast<uintptr_t>(remote_addr);
    wqe.nbytes = static_cast<uint64_t>(nbytes);
    return ishmemi_ibgda_native_post_rdma_batch(pe, &wqe, 1);
#endif
}

/* Post a 64-bit atomic op (ADD or SET) via the native QP.
 * remote_addr is the local symmetric heap address (will be rebased to remote).
 * For ATOMIC_SET: uses RDMA WRITE 8 bytes.
 * For ATOMIC_ADD: uses RDMA FETCH_AND_ADD (result discarded). */
int ishmemi_ibgda_native_post_atomic64(int pe, uint32_t opcode, uint64_t remote_addr, uint64_t val)
{
#if !ISHMEMI_HAS_IBVERBS_HEADER
    (void) pe;
    (void) opcode;
    (void) remote_addr;
    (void) val;
    return -1;
#else
    /* Rebase address from local heap VA to remote heap VA */
    uint64_t raddr = ibgda_amo_rebase_addr(pe, reinterpret_cast<const void *>(remote_addr));
    if (opcode == ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET) {
        return ibgda_rdma_write64(pe, raddr, val);
    } else if (opcode == ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD) {
        return ibgda_rdma_fetch_add64(pe, raddr, val, nullptr);
    }
    return -1;
#endif
}

int ishmemi_ibgda_native_post_rdma_batch(int pe, const ishmemi_ibgda_wqe_t *wqes, size_t count)
{
#if !ISHMEMI_HAS_IBVERBS_HEADER
    (void) pe;
    (void) wqes;
    (void) count;
    return -1;
#else
    if ((wqes == nullptr) || (count == 0)) {
        return -1;
    }
    if ((pe < 0) || (pe >= ishmemi_n_pes) || (pe == ishmemi_my_pe)) {
        return -1;
    }

    if (ishmemi_ibgda_state.nic_qps == nullptr) return -1;

    /* ── CPU-assisted QP selection policy ───────────────────────────────── */
    /* PUT is generally bandwidth-bound without rd_atom window pressure;
     * keep it on slot 0 to avoid RR software overhead and cache churn.
     * GET is window-limited by max_qp_rd_atom, so keep RR across QPs. */
    const uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
    uint32_t qi = 0;
    bool all_get = true;
    for (size_t i = 0; i < count; ++i) {
        if (wqes[i].opcode != ISHMEMI_IBGDA_WQE_OP_GET) {
            all_get = false;
            break;
        }
    }
    if (all_get && qps_per_pe > 1 && ishmemi_ibgda_native_qp_rr_cnt != nullptr) {
        qi = ishmemi_ibgda_native_qp_rr_cnt[pe] % qps_per_pe;
        ishmemi_ibgda_native_qp_rr_cnt[pe]++;
    }
    const size_t qp_slot = static_cast<size_t>(pe) * qps_per_pe + qi;
    ibv_qp *qp = ishmemi_ibgda_state.nic_qps[qp_slot];
    if (qp == nullptr) {
        return -1;
    }

    /* ── Hot-path cached values ────────────────────────────────────────── */
    const uint32_t lkey = ishmemi_ibgda_state.heap_lkey;
    const size_t peer_slot = static_cast<size_t>(pe) * qps_per_pe;
    const uint32_t rkey = ishmemi_ibgda_state.peer_ctx[peer_slot].rkey;
    const uint64_t *peer_heap_bases = ishmemi_ibgda_state.peer_heap_bases;
    const uint64_t local_heap = reinterpret_cast<uint64_t>(ishmemi_heap_base);
    const uint64_t remote_heap =
        (peer_heap_bases != nullptr) ? peer_heap_bases[static_cast<size_t>(pe)] : 0;
    /* Pre-compute rebase delta: remote_addr_rebased = addr + rebase_delta
     * where rebase_delta = remote_heap - local_heap (when both non-zero). */
    const bool do_rebase = (remote_heap != 0) && (local_heap != 0) && (remote_heap != local_heap);
    const int64_t rebase_delta =
        static_cast<int64_t>(remote_heap) - static_cast<int64_t>(local_heap);

    constexpr size_t MAX_CHAIN = 64;
    /* CPU-assisted IBRC large RDMA READ chunking: split messages into
     * multiple WRs to fill the NIC max_rd_atomic pipeline.
     * Without this, a single large READ on one QP only occupies 1 of the
     * 16 outstanding READ slots, capping bandwidth at ~50% link rate. */
    constexpr size_t GET_CHUNK_THRESH = ISHMEMI_IBRC_GET_CHUNK_THRESHOLD;
    constexpr size_t GET_CHUNK_SZ = ISHMEMI_IBRC_GET_CHUNK_SIZE;

    size_t posted = 0;
    while (posted < count) {
        ibv_sge sges[MAX_CHAIN];
        ibv_send_wr wrs[MAX_CHAIN];
        ibv_send_wr *bad_wr = nullptr;
        size_t wr_count = 0;

        /* Expand WQEs into ibverbs WRs, chunking large GETs */
        while (posted < count && wr_count < MAX_CHAIN) {
            const ishmemi_ibgda_wqe_t &wqe = wqes[posted];
            const bool is_get = (wqe.opcode == ISHMEMI_IBGDA_WQE_OP_GET);
            const bool needs_chunk = is_get && (wqe.nbytes >= GET_CHUNK_THRESH);

            if (needs_chunk) {
                /* Split this large GET into multiple 128KB WRs */
                uint64_t total_bytes = wqe.nbytes;
                uint64_t laddr = static_cast<uint64_t>(wqe.local_addr);
                uint64_t raddr_base = static_cast<uint64_t>(wqe.remote_addr);

                size_t offset = 0;
                uint64_t remaining = total_bytes;

                while (remaining > 0 && wr_count < MAX_CHAIN) {
                    size_t this_chunk =
                        (remaining > GET_CHUNK_SZ) ? GET_CHUNK_SZ : static_cast<size_t>(remaining);
                    size_t wi = wr_count;

                    sges[wi].addr = laddr + offset;
                    sges[wi].length = static_cast<uint32_t>(this_chunk);
                    sges[wi].lkey = lkey;

                    wrs[wi].wr_id = 0;
                    wrs[wi].sg_list = &sges[wi];
                    wrs[wi].num_sge = 1;
                    wrs[wi].opcode = IBV_WR_RDMA_READ;

                    uint64_t raddr = raddr_base + offset;
                    if (do_rebase) {
                        raddr = static_cast<uint64_t>(static_cast<int64_t>(raddr) + rebase_delta);
                    }
                    wrs[wi].wr.rdma.remote_addr = raddr;
                    wrs[wi].wr.rdma.rkey = rkey;
                    wrs[wi].send_flags = 0;
                    wrs[wi].next = nullptr;

                    wr_count++;
                    offset += this_chunk;
                    remaining -= this_chunk;
                }

                /* Only advance posted when ALL chunks have been emitted.
                 * If the message is larger than MAX_CHAIN * GET_CHUNK_SZ (8MB),
                 * we partially chunk it in this pass and continue in the next
                 * outer loop iteration with the remaining bytes. */
                if (remaining == 0) {
                    posted++;
                } else {
                    auto &mut_wqe = const_cast<ishmemi_ibgda_wqe_t &>(wqes[posted]);
                    mut_wqe.local_addr += offset;
                    mut_wqe.remote_addr += offset;
                    mut_wqe.nbytes = remaining;
                }
            } else {
                /* Normal path: 1 WQE -> 1 WR */
                size_t wi = wr_count;

                sges[wi].addr = static_cast<uint64_t>(wqe.local_addr);
                sges[wi].length = static_cast<uint32_t>(wqe.nbytes);
                sges[wi].lkey = lkey;

                wrs[wi].wr_id = 0;
                wrs[wi].sg_list = &sges[wi];
                wrs[wi].num_sge = 1;
                wrs[wi].opcode = is_get ? IBV_WR_RDMA_READ : IBV_WR_RDMA_WRITE;

                uint64_t raddr = static_cast<uint64_t>(wqe.remote_addr);
                if (do_rebase) {
                    raddr = static_cast<uint64_t>(static_cast<int64_t>(raddr) + rebase_delta);
                }
                wrs[wi].wr.rdma.remote_addr = raddr;
                wrs[wi].wr.rdma.rkey = rkey;
                wrs[wi].send_flags = 0;
                wrs[wi].next = nullptr;

                wr_count++;
                posted++;
            }
        }

        if (wr_count == 0) break;

        /* DEBUG: print PUT/GET WR addresses for diagnosing putmem_wg verify failures */
        if (getenv("ISHMEM_DEBUG_RDMA_POST")) {
            for (size_t i = 0; i < wr_count; ++i) {
                fprintf(stderr,
                        "[PE %d] native_post pe=%d wr[%zu]: opcode=%s "
                        "sge.addr=0x%lx len=%u lkey=0x%x remote=0x%lx rkey=0x%x\n",
                        ishmemi_my_pe, pe, i,
                        (wrs[i].opcode == IBV_WR_RDMA_WRITE) ? "WRITE" : "READ", sges[i].addr,
                        sges[i].length, sges[i].lkey, wrs[i].wr.rdma.remote_addr,
                        wrs[i].wr.rdma.rkey);
            }
        }

        /* Link WRs and set signal on the last one */
        for (size_t i = 0; i + 1 < wr_count; ++i) {
            wrs[i].next = &wrs[i + 1];
        }
        wrs[wr_count - 1].send_flags = IBV_SEND_SIGNALED;
        wrs[wr_count - 1].wr_id = wr_count;

        /* Drain completed CQEs only when SQ pressure is notable.
         * Skipping the poll when outstanding is low avoids an empty
         * ibv_poll_cq call (~200-400 ns) on every small-message post. */
        if (ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed) >
            (ishmemi_ibgda_state.nic_qp_depth / 2)) {
            if (ishmemi_ibgda_native_poll_cq_all() != 0) {
                return -1; /* QP is in Error state — stop posting */
            }
        }

        int ret = ibv_post_send(qp, &wrs[0], &bad_wr);
        if (__builtin_expect(ret == ENOMEM, 0)) {
            /* SQ full — drain completions adaptively until there's room.
             *
             * With many CTAs (128) posting large messages (>=32KB), the NIC
             * SQ fills faster than completions arrive.  A fixed retry count
             * (e.g., 5000) is insufficient because RDMA completions for large
             * payloads take longer (DMA time proportional to message size).
             *
             * Strategy: keep polling CQ as long as there are outstanding WRs
             * (they WILL eventually complete unless QP is in error state).
             * Use progressive backoff: spin initially, then yield/sleep. */
            ishmemi_ibgda_native_flush();
            ret = ibv_post_send(qp, &wrs[0], &bad_wr);
            if (ret == ENOMEM) {
                uint32_t drain_iters = 0;
                constexpr uint32_t MAX_SPIN_ITERS = 200;
                while (ret == ENOMEM) {
                    int poll_ret = ishmemi_ibgda_native_poll_cq_all();
                    if (poll_ret != 0) {
                        return -1; /* QP in Error state */
                    }
                    ret = ibv_post_send(qp, &wrs[0], &bad_wr);
                    if (ret != ENOMEM) break;

                    /* If no outstanding WRs remain and still ENOMEM, the SQ is
                     * stuck (shouldn't happen, but guard against infinite loop) */
                    if (ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed) == 0) {
                        break; /* Give up: SQ empty but still can't post — driver bug? */
                    }

                    if (drain_iters < MAX_SPIN_ITERS) {
                        _mm_pause();
                    } else {
                        /* Yield CPU instead of sleeping to avoid 50-100µs wakeup latency */
                        for (int p = 0; p < 16; p++)
                            _mm_pause();
                        sched_yield();
                    }
                    ++drain_iters;
                }
            }
        }
        if (__builtin_expect(ret != 0, 0)) {
            ISHMEM_WARN_MSG(
                "IBGDA native_post_rdma_batch: ibv_post_send failed "
                "(pe=%d ret=%d wr_count=%zu outstanding_wrs=%u qp_depth=%u)\n",
                pe, ret, wr_count,
                ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed),
                ishmemi_ibgda_state.nic_qp_depth);
            return ret;
        }

        /* Track actual posted WRs (not CQEs) for accurate SQ pressure. */
        ishmemi_ibgda_native_outstanding_wrs.fetch_add(static_cast<uint32_t>(wr_count),
                                                       std::memory_order_relaxed);
    }

    return 0;
#endif
}

int ishmemi_ibgda_native_poll_cq_all(void)
{
#if !ISHMEMI_HAS_IBVERBS_HEADER
    return 0;
#else
    if (ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed) == 0) {
        return 0;
    }

    ibv_wc wc[32];
    for (;;) {
        int ne = ibv_poll_cq(ishmemi_ibgda_state.nic_cq, 32, wc);
        if (ne <= 0) {
            if (__builtin_expect(ne < 0, 0)) {
                ISHMEM_WARN_MSG("IBGDA native_poll_cq_all: ibv_poll_cq error ne=%d\n", ne);
                return -1;
            }
            break;
        }
        uint32_t wr_dec = 0;
        for (int i = 0; i < ne; ++i) {
            if (__builtin_expect(wc[i].status != IBV_WC_SUCCESS, 0)) {
                ISHMEM_WARN_MSG("IBGDA native completion failed: status=%d\n", wc[i].status);
                return -1;
            }
            wr_dec += static_cast<uint32_t>(wc[i].wr_id);
        }
        uint32_t old = ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed);
        uint32_t dec = (wr_dec <= old) ? wr_dec : old;
        ishmemi_ibgda_native_outstanding_wrs.fetch_sub(dec, std::memory_order_relaxed);
        if (ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed) == 0) {
            break;
        }
    }
    return 0;
#endif
}

int ishmemi_ibgda_native_flush(void)
{
#if !ISHMEMI_HAS_IBVERBS_HEADER
    return 0;
#else
    if (!ishmemi_ibgda_has_native_qps()) {
        return 0;
    }

    ibv_wc wc[16];
    int idle_polls = 0;
    const auto flush_start = std::chrono::steady_clock::now();
    constexpr int FLUSH_IDLE_CHECK_PERIOD = 1024;
    /* Soft timeout: log warning and check QP health.
     * Hard timeout: abort (QP is stuck or in error state).
     * Proxy batching can cause NIC congestion + ACK retries at high PE counts,
     * so the soft timeout must accommodate several RDMA retry cycles
     * (ack_timeout=14 → ~67ms per retry, retry_cnt=7 → ~470ms worst case). */
    constexpr auto FLUSH_SOFT_TIMEOUT = std::chrono::milliseconds(1000);
    constexpr auto FLUSH_HARD_TIMEOUT = std::chrono::milliseconds(10000);
    bool warned = false;
    while (ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed) > 0) {
        int ne = ibv_poll_cq(ishmemi_ibgda_state.nic_cq, 16, wc);
        if (ne > 0) {
            idle_polls = 0;
            uint32_t wr_dec = 0;
            for (int i = 0; i < ne; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr,
                            "[IBGDA native_flush CQE_ERROR] wc[%d].status=%d qp_num=0x%x "
                            "vendor_err=0x%x wr_id=%llu\n",
                            i, wc[i].status, wc[i].qp_num, wc[i].vendor_err,
                            (unsigned long long) wc[i].wr_id);
                    ISHMEM_WARN_MSG("IBGDA native_flush: completion failed status=%d\n",
                                    wc[i].status);
                    ishmemi_ibgda_native_outstanding_wrs.store(0, std::memory_order_relaxed);
                    return -1;
                }
                wr_dec += static_cast<uint32_t>(wc[i].wr_id);
            }
            uint32_t old = ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed);
            uint32_t dec = (wr_dec <= old) ? wr_dec : old;
            ishmemi_ibgda_native_outstanding_wrs.fetch_sub(dec, std::memory_order_relaxed);
        } else if (ne < 0) {
            fprintf(stderr, "[IBGDA native_flush POLL_ERROR] ibv_poll_cq returned %d\n", ne);
            ISHMEM_WARN_MSG("IBGDA native_flush: ibv_poll_cq error ne=%d\n", ne);
            ishmemi_ibgda_native_outstanding_wrs.store(0, std::memory_order_relaxed);
            return -1;
        } else {
            ++idle_polls;
            if ((idle_polls % FLUSH_IDLE_CHECK_PERIOD) == 0) {
                auto waited = std::chrono::steady_clock::now() - flush_start;
                if (waited > FLUSH_HARD_TIMEOUT) {
                    uint32_t outstanding =
                        ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed);
                    fprintf(stderr, "[IBGDA native_flush TIMEOUT] waited=%.3fms outstanding=%u\n",
                            static_cast<double>(waited.count()) / 1e6, outstanding);
                    ISHMEM_WARN_MSG("IBGDA native_flush: hard timeout, outstanding=%u\n",
                                    outstanding);
                    ishmemi_ibgda_native_outstanding_wrs.store(0, std::memory_order_relaxed);
                    return -1;
                }
                if (!warned && waited > FLUSH_SOFT_TIMEOUT) {
                    /* Check if any QP has entered error state — if so, abort early */
                    warned = true;
                    bool qp_error = false;
                    if (ishmemi_ibgda_state.nic_qps != nullptr) {
                        auto pfn = reinterpret_cast<int (*)(ibv_qp *, ibv_qp_attr *, int,
                                                            ibv_qp_init_attr *)>(
                            dlsym(ishmemi_ibgda_state.ibverbs_handle, "ibv_query_qp"));
                        if (pfn != nullptr) {
                            const uint32_t qpp = ishmemi_ibgda_state.qps_per_pe;
                            for (int pe = 0; pe < ishmemi_n_pes; ++pe) {
                                if (pe == ishmemi_my_pe) continue;
                                for (uint32_t qi = 0; qi < qpp; ++qi) {
                                    size_t slot = static_cast<size_t>(pe) * qpp + qi;
                                    ibv_qp *qp = ishmemi_ibgda_state.nic_qps[slot];
                                    if (qp == nullptr) continue;
                                    ibv_qp_attr attr = {};
                                    ibv_qp_init_attr iattr = {};
                                    if (pfn(qp, &attr, IBV_QP_STATE, &iattr) == 0) {
                                        if (attr.qp_state == IBV_QPS_ERR ||
                                            attr.qp_state == IBV_QPS_SQE) {
                                            fprintf(stderr,
                                                    "[IBGDA native_flush] QP pe=%d qi=%u "
                                                    "in error state=%d\n",
                                                    pe, qi, attr.qp_state);
                                            qp_error = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (qp_error) {
                        uint32_t outstanding =
                            ishmemi_ibgda_native_outstanding_wrs.load(std::memory_order_relaxed);
                        ISHMEM_WARN_MSG("IBGDA native_flush: QP error detected, outstanding=%u\n",
                                        outstanding);
                        ishmemi_ibgda_native_outstanding_wrs.store(0, std::memory_order_relaxed);
                        return -1;
                    }
                    /* QPs healthy — continue waiting (NIC retries in progress) */
                }
            }
            _mm_pause();
        }
    }
    return 0;
#endif
}

void ishmemi_ibgda_clear_cq_buffers(void)
{
    /* Clear CQ buffers after quiet using GPU operations to ensure VRAM buffers
     * are properly cleared. Collapsed CQ (cc=1) reuses the same CQE slot; owner
     * bit must be initialized to allow NIC to write new CQEs with correct owner
     * bit flip. Use GPU memfill (via devx_gpu_memset) for VRAM buffers. */
#if ISHMEMI_HAS_MLX5DV_HEADER
    if (!ishmemi_ibgda_state.nic_cq_bufs) {
        return;
    }
    size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
    uint32_t qps_per_pe = ishmemi_ibgda_state.qps_per_pe;
    size_t total_qp_slots = n_pes * static_cast<size_t>(qps_per_pe);

    /* Check if we can do GPU fills or fall back to host memset */
    for (size_t slot = 0; slot < total_qp_slots; ++slot) {
        void *cq_buf = ishmemi_ibgda_state.nic_cq_bufs[slot];
        if (!cq_buf) continue;

        /* Try GPU fill for VRAM buffers; fall back to host memset for host memory */
        ze_memory_allocation_properties_t mem_props = {
            .stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
            .pNext = nullptr,
            .type = ZE_MEMORY_TYPE_UNKNOWN,
            .id = 0,
            .pageSize = 0};
        ze_device_handle_t tmp_dev = nullptr;
        zeMemGetAllocProperties(ishmemi_ze_context, cq_buf, &mem_props, &tmp_dev);

        if (mem_props.type == ZE_MEMORY_TYPE_DEVICE) {
            /* VRAM: use GPU memfill (same as initialization) */
            devx_gpu_memset(cq_buf, 0x00, 64);
        } else {
            /* Host memory: use CPU memset */
            ::memset(cq_buf, 0x00, 64);
        }
    }
    fprintf(stderr, "[IBGDA clear_cq_buffers] cleared %zu CQ buffers (first CQE slot only)\n",
            total_qp_slots);
#endif
}

void ishmemi_ibgda_drain_direct_cq(void)
{
#if ISHMEMI_HAS_MLX5DV_HEADER
    auto log_peer_diag = []() {
        if (ishmemi_ibgda_state.peer_ctx == nullptr) {
            return;
        }
        size_t n_pes = static_cast<size_t>(ishmemi_n_pes);
        uint32_t qpp = ishmemi_ibgda_state.qps_per_pe;
        size_t total_slots = n_pes * static_cast<size_t>(qpp);
        for (size_t slot = 0; slot < total_slots; ++slot) {
            const ishmemi_ibgda_peer_context_t &peer = ishmemi_ibgda_state.peer_ctx[slot];
            if ((peer.sq_num == 0) && (peer.nic_wq_base_addr == 0)) {
                continue;
            }
            uint32_t nic_cnt = 0; /* low 32 bits of the 64-bit claimed counter */
            uint32_t commit_cnt = 0;
            if (peer.nic_wq_cnt_addr != 0) {
                nic_cnt = static_cast<uint32_t>(__atomic_load_n(
                    reinterpret_cast<const uint64_t *>(peer.nic_wq_cnt_addr), __ATOMIC_ACQUIRE));
            }
            if (peer.nic_wq_commit_addr != 0) {
                commit_cnt = __atomic_load_n(
                    reinterpret_cast<const uint32_t *>(peer.nic_wq_commit_addr), __ATOMIC_ACQUIRE);
            }
            ISHMEM_WARN_MSG(
                "IBGDA direct diag slot=%zu qpn=0x%x nic_cnt=%u commit_cnt=%u last_wqe_idx=%u "
                "last_opcode=0x%x last_prod=%u dbr=0x%llx uar=0x%llx\n",
                slot, peer.sq_num, nic_cnt, commit_cnt, peer.last_direct_wqe_idx,
                peer.last_direct_opcode, peer.last_direct_prod,
                static_cast<unsigned long long>(peer.nic_db_record_addr),
                static_cast<unsigned long long>(peer.nic_uar_addr));
        }
    };

    if (!ishmemi_ibgda_state.enabled || !ishmemi_ibgda_state.direct_doorbell_enabled) {
        ISHMEM_DEBUG_MSG("IBGDA drain_direct_cq: skipped (not enabled)\n");
        return;
    }
    if ((ishmemi_ibgda_state.device_ctx == nullptr) || (ishmemi_ibgda_state.nic_cq == nullptr)) {
        ISHMEM_DEBUG_MSG("IBGDA drain_direct_cq: skipped (null ctx/cq)\n");
        return;
    }

    /*
     * ibv_poll_cq() is a static-inline wrapper in <infiniband/verbs.h> that
     * calls cq->context->ops.poll_cq().  It is NOT an exported symbol, so
     * dlsym("ibv_poll_cq") always returns NULL.  Call through the CQ
     * function-pointer table directly.
     *
     * When per-PE DEVX CQs in VRAM are active, completions go to the DEVX CQs
     * and the shared ibverbs CQ is unused.  GPU-side CQ backpressure ensures
     * SQ slot reuse is safe; host-side drain just resets the inflight counter.
     */
    if (ishmemi_ibgda_state.devx_qp_mode && ishmemi_ibgda_state.nic_devx_cqs != nullptr) {
        volatile uint64_t *inflight_ptr = &ishmemi_ibgda_state.device_ctx->direct_inflight;
        uint64_t remaining = __atomic_load_n(inflight_ptr, __ATOMIC_ACQUIRE);
        ISHMEM_DEBUG_MSG(
            "IBGDA drain_direct_cq: DEVX CQ mode — GPU backpressure active, "
            "resetting inflight=%lu to 0\n",
            remaining);
        __atomic_store_n(inflight_ptr, 0, __ATOMIC_RELEASE);
        return;
    }

    auto *cq = ishmemi_ibgda_state.nic_cq;
    auto poll_cq_fn = cq->context->ops.poll_cq;
    if (poll_cq_fn == nullptr) {
        ISHMEM_DEBUG_MSG("IBGDA drain_direct_cq: cq->context->ops.poll_cq is NULL\n");
        return;
    }

    /*
     * Spin-poll the NIC CQ until all inflight direct doorbell WQEs complete.
     * The GPU kernel increments direct_inflight on each post; we decrement
     * here for each CQE polled.  Timeout after ~100ms to avoid infinite hang.
     */
    volatile uint64_t *inflight_ptr = &ishmemi_ibgda_state.device_ctx->direct_inflight;
    const uint64_t initial_inflight = __atomic_load_n(inflight_ptr, __ATOMIC_ACQUIRE);
    ISHMEM_DEBUG_MSG("IBGDA drain_direct_cq: entering, inflight=%lu\n", initial_inflight);

    constexpr int POLL_BATCH = 16;
    ibv_wc wc[POLL_BATCH];
    uint64_t spins = 0;
    uint64_t total_polled = 0;
    uint64_t total_errors = 0;
    constexpr uint64_t MAX_SPINS = 10000000ULL; /* ~100ms at tight loop rates */

    while (__atomic_load_n(inflight_ptr, __ATOMIC_ACQUIRE) > 0) {
        int n = poll_cq_fn(cq, POLL_BATCH, wc);
        if (n > 0) {
            total_polled += static_cast<uint64_t>(n);
            uint64_t old = __atomic_load_n(inflight_ptr, __ATOMIC_RELAXED);
            uint64_t dec = (static_cast<uint64_t>(n) <= old) ? static_cast<uint64_t>(n) : old;
            __atomic_fetch_sub(inflight_ptr, dec, __ATOMIC_RELEASE);
            spins = 0;
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) {
                    ++total_errors;
                    ISHMEM_WARN_MSG(
                        "IBGDA direct CQ drain: CQE error status=%d (%s) qpn=0x%x "
                        "vendor_err=0x%x\n",
                        wc[i].status,
                        (wc[i].status == 1)    ? "LOC_LEN_ERR"
                        : (wc[i].status == 2)  ? "LOC_QP_OP_ERR"
                        : (wc[i].status == 3)  ? "LOC_EE_CTX_OP_ERR"
                        : (wc[i].status == 4)  ? "LOC_PROT_ERR"
                        : (wc[i].status == 5)  ? "WR_FLUSH_ERR"
                        : (wc[i].status == 6)  ? "MW_BIND_ERR"
                        : (wc[i].status == 7)  ? "BAD_RESP_ERR"
                        : (wc[i].status == 8)  ? "LOC_ACCESS_ERR"
                        : (wc[i].status == 10) ? "REM_INV_REQ_ERR"
                        : (wc[i].status == 11) ? "REM_ACCESS_ERR"
                        : (wc[i].status == 12) ? "REM_OP_ERR"
                        : (wc[i].status == 13) ? "RETRY_EXC_ERR"
                        : (wc[i].status == 14) ? "RNR_RETRY_EXC_ERR"
                                               : "UNKNOWN",
                        wc[i].qp_num, wc[i].vendor_err);
#if ISHMEMI_HAS_IBVERBS_HEADER
                    ishmemi_ibgda_report_qp_state_if_error("direct_cq_cqe_error", wc[i].qp_num,
                                                           false);
#endif
                }
            }
        } else if (n < 0) {
            int saved_errno = errno;
            ISHMEM_WARN_MSG(
                "IBGDA direct CQ drain: ibv_poll_cq error n=%d errno=%d (%s) "
                "cq=%p cqe=%d ctx=%p poll_fn=%p inflight=%lu direct_enabled=%d devx_mode=%d\n",
                n, saved_errno, strerror(saved_errno), static_cast<void *>(cq), cq->cqe,
                static_cast<void *>(cq->context), reinterpret_cast<void *>(poll_cq_fn),
                __atomic_load_n(inflight_ptr, __ATOMIC_RELAXED),
                ishmemi_ibgda_state.direct_doorbell_enabled ? 1 : 0,
                ishmemi_ibgda_state.devx_qp_mode ? 1 : 0);
#if ISHMEMI_HAS_IBVERBS_HEADER
            ishmemi_ibgda_report_qp_state_if_error("direct_cq_poll_error", 0, true);
#endif
            log_peer_diag();
            /* Prevent repeated direct-path retries after CQ poll failure.
             * This allows subsequent operations to fall back to staged/proxy path. */
            __atomic_store_n(inflight_ptr, 0, __ATOMIC_RELEASE);
            ishmemi_ibgda_state.direct_doorbell_enabled = false;
            ISHMEM_WARN_MSG(
                "IBGDA direct CQ drain: disabling direct-doorbell path after poll error\n");
            break;
        } else {
            if (++spins > MAX_SPINS) {
                ISHMEM_WARN_MSG("IBGDA direct CQ drain: timeout, inflight=%lu remaining\n",
                                __atomic_load_n(inflight_ptr, __ATOMIC_RELAXED));
#if ISHMEMI_HAS_IBVERBS_HEADER
                ishmemi_ibgda_report_qp_state_if_error("direct_cq_timeout", 0, true);
#endif
                log_peer_diag();
                /* Reset to avoid blocking subsequent quiets */
                __atomic_store_n(inflight_ptr, 0, __ATOMIC_RELEASE);
                break;
            }
        }
    }

    ISHMEM_DEBUG_MSG(
        "IBGDA drain_direct_cq: exiting, total_polled=%lu errors=%lu "
        "remaining_inflight=%lu\n",
        total_polled, total_errors, __atomic_load_n(inflight_ptr, __ATOMIC_RELAXED));

    /* Also do a bonus poll even if inflight was 0, to catch orphaned CQEs */
    if (total_polled == 0 && initial_inflight == 0) {
        int n = poll_cq_fn(cq, POLL_BATCH, wc);
        if (n > 0) {
            ISHMEM_DEBUG_MSG("IBGDA drain_direct_cq: bonus poll found %d orphaned CQE(s)\n", n);
            for (int i = 0; i < n; ++i) {
                ISHMEM_DEBUG_MSG("  CQE[%d]: status=%d qpn=0x%x vendor_err=0x%x\n", i, wc[i].status,
                                 wc[i].qp_num, wc[i].vendor_err);
            }
        }
    }
#endif /* ISHMEMI_HAS_MLX5DV_HEADER */
}

bool ishmemi_ibgda_has_pending_doorbells(void)
{
    if (!ishmemi_ibgda_state.enabled) {
        return false;
    }

    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_state.device_ctx;
    if ((ctx == nullptr) || (ctx->peers == nullptr) ||
        ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY) == 0) ||
        ((ctx->flags & ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE) == 0) ||
        (ctx->tx_wq_stride_bytes < sizeof(ishmemi_ibgda_wqe_t))) {
        return false;
    }

    for (uint32_t pe = 0; pe < ctx->n_pes; ++pe) {
        ishmemi_ibgda_peer_context_t *peer_ctx = &ctx->peers[pe];
        if ((peer_ctx->tx_wq_slots == 0) || (peer_ctx->tx_wq_head_addr == 0) ||
            (peer_ctx->tx_wq_base_addr == 0) || (peer_ctx->doorbell_record_addr == 0)) {
            continue;
        }

        /* Authoritative, host-safe outstanding-work measure.
         *
         * IMPORTANT: this runs on the host proxy thread.  tx_wq_tail lives in
         * GPU/VRAM (see ishmemi_usm_alloc_device for tx_wq_tails) and must NOT
         * be dereferenced here.  doorbell_record, tx_wq_head and the WQE ring
         * (tx_wq_storage) are all host USM and are safe to read.
         *
         * doorbell_record is maintained by producers as a MONOTONIC published-
         * WQE count via fetch_add(1) (see emit_staged_wqe). tx_wq_head counts
         * slots the proxy has CONSUMED. Work is pending iff head is below the
         * published count. The proxy QUIET drain spins on this until head
         * catches up, so every published WQE is processed even when PCIe makes
         * a later slot visible before an earlier one (which would otherwise
         * leave a transient gap at head and cause a premature drain).
         *
         * A producer publishes producer_idx BEFORE bumping the doorbell, so a
         * slot can briefly be published-but-not-yet-counted.  Also report
         * pending when the head slot is already published (producer_idx ==
         * head + 1 in its sequence bits) to close that window. */
        auto *tx_wq_head = reinterpret_cast<uint32_t *>(peer_ctx->tx_wq_head_addr);
        auto *doorbell_record = reinterpret_cast<uint64_t *>(peer_ctx->doorbell_record_addr);
        uint32_t head = __atomic_load_n(tx_wq_head, __ATOMIC_ACQUIRE);
        uint64_t published_count = __atomic_load_n(doorbell_record, __ATOMIC_ACQUIRE);
        if (static_cast<uint64_t>(head) < published_count) {
            return true;
        }

        auto *tx_wq_base = reinterpret_cast<uint8_t *>(peer_ctx->tx_wq_base_addr);
        uint32_t slot = head % peer_ctx->tx_wq_slots;
        uint8_t *slot_base = tx_wq_base + (static_cast<size_t>(slot) * ctx->tx_wq_stride_bytes);
        auto *wqe = reinterpret_cast<ishmemi_ibgda_wqe_t *>(slot_base);
        uint64_t published = __atomic_load_n(&wqe->producer_idx, __ATOMIC_ACQUIRE);
        if ((published & 0x00ffffffffffffffull) == static_cast<uint64_t>(head) + 1) {
            return true;
        }
    }
    return false;
}

const char *ishmemi_ibgda_gpu_bdf(void)
{
    if (ishmemi_ibgda_state.gpu_bdf_hint[0] != '\0') return ishmemi_ibgda_state.gpu_bdf_hint;
    return nullptr;
}

#endif /* ISHMEM_ENABLE_IBGDA_BUILD */
