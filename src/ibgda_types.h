/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_IBGDA_TYPES_H
#define ISHMEM_IBGDA_TYPES_H

#include <cstddef>
#include <cstdint>

/* NIC vendor selection.  Normally supplied by the build as
 * -DISHMEMI_IBGDA_NIC_MLX5/-DISHMEMI_IBGDA_NIC_BNXT (see ISHMEM_IBGDA_NIC_VENDOR
 * in the top-level CMakeLists.txt); default to MLX5 so any out-of-band compile
 * of these headers still preprocesses to a coherent single-vendor layout. */
#ifndef ISHMEMI_IBGDA_NIC_BNXT
#define ISHMEMI_IBGDA_NIC_BNXT 0
#endif
#ifndef ISHMEMI_IBGDA_NIC_MLX5
#define ISHMEMI_IBGDA_NIC_MLX5 (!ISHMEMI_IBGDA_NIC_BNXT)
#endif

/* Optional noinline attribute for the BNXT SQ/CQ device helpers; expands to
 * nothing unless -DISHMEMI_IBGDA_BNXT_NOINLINE is passed.  Without this the
 * BNXT device path fails to compile whenever the CMake option is OFF. */
#ifndef ISHMEMI_IBGDA_BNXT_NOINLINE
#define ISHMEMI_IBGDA_BNXT_NOINLINE
#endif

enum : uint32_t {
    ISHMEMI_IBGDA_DEVICE_CTX_VERSION = 1u,
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_META_READY = (1u << 0),
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_POST_CAPABLE = (1u << 1),
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_MLX5DV_READY = (1u << 2),
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_VALID = (1u << 3),
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_UAR_MMIO_MAPPED = (1u << 4),
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_QPS_PROVISIONED = (1u << 5), /* all RC QPs reached RTS state */
    ISHMEMI_IBGDA_DEVICE_CTX_FLAG_BNXT_DV_READY = (1u << 6),   /* bnxt_re DV path active */
};

enum : uint32_t {
    ISHMEMI_IBGDA_WQE_OP_INVALID = 0u,
    ISHMEMI_IBGDA_WQE_OP_PUT = 1u,
    ISHMEMI_IBGDA_WQE_OP_GET = 2u,
    ISHMEMI_IBGDA_WQE_OP_QUIET = 3u, /* Staged quiet: proxy drains + flushes, then signals GPU */
    ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD = 4u, /* RDMA FETCH_AND_ADD 64-bit (result discarded) */
    ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET = 5u, /* RDMA WRITE 64-bit (signal set) */
};

/* MLX5 NIC opcode constants for GPU-direct WQE emission.
 * Values from <infiniband/mlx5dv.h>. */
enum : uint32_t {
    ISHMEMI_IBGDA_MLX5_OPCODE_RDMA_WRITE = 0x08u,
    ISHMEMI_IBGDA_MLX5_OPCODE_RDMA_READ = 0x10u,
    ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_CS = 0x11u, /* Compare-And-Swap (64-bit) */
    ISHMEMI_IBGDA_MLX5_OPCODE_ATOMIC_FA = 0x12u, /* Fetch-And-Add (64-bit) */
};

enum : uint32_t {
    /* Number of 8-byte atomic result slots provisioned per peer for pure IBGDA AMO.
     * Must be >= max sub-group size (32 on Xe2) to avoid SIMD-internal contention.
     * 256 supports large-scale MoE with many concurrent expert WGs doing AMOs. */
    ISHMEMI_IBGDA_AMO_IBUF_SLOTS_PER_PE = 256u,
};

/* Direct-doorbell IBGDA chunking.  RDMA READ needs enough WQEs to fill the
 * max_rd_atomic window; a single large READ stalls on this mlx5 path. */
enum : size_t {
    ISHMEMI_IBGDA_BLOCKING_GET_CHUNK_THRESHOLD = (64u * 1024u * 1024u),
    ISHMEMI_IBGDA_BLOCKING_GET_CHUNK_SIZE = (16u * 1024u * 1024u),
    ISHMEMI_IBGDA_BLOCKING_PUT_CHUNK_THRESHOLD = (64u * 1024u * 1024u),
    ISHMEMI_IBGDA_BLOCKING_PUT_CHUNK_SIZE = (4u * 1024u * 1024u),
    ISHMEMI_IBGDA_NBI_GET_CHUNK_THRESHOLD = (128u * 1024u),
    ISHMEMI_IBGDA_NBI_GET_CHUNK_SIZE = (512u * 1024u),
    /* Group-cooperative PUT batch chunk size (workgroup/subgroup modes).
     * The SQ-ring-wraparound bandwidth cliff this used to cause at large
     * message sizes was fixed at the protocol level (ready_pi CAS-advance
     * replacing a blocking claim-order commit gate in
     * ishmemi_ibgda_device_put_nbi_batch()); this value is now purely a
     * WQE-construction-overhead/pipeline-depth tradeoff. Matches
     * ISHMEMI_IBGDA_NBI_GET_CHUNK_SIZE: too small and large messages pay
     * per-WQE construction cost (num_wqes lane-strided writes) for no
     * benefit, since a single-lane unchunked PUT (device/qp modes) has
     * no such overhead. */
    ISHMEMI_IBGDA_NBI_PUT_CHUNK_SIZE = (4096u * 1024u),
};

/* CPU-assisted IBRC/ibverbs chunking.  Keep this separate from direct IBGDA:
 * small chunks let ibv_post_send() build a WR chain that fills max_rd_atomic. */
enum : size_t {
    ISHMEMI_IBRC_GET_CHUNK_THRESHOLD = (128u * 1024u),
    ISHMEMI_IBRC_GET_CHUNK_SIZE = (128u * 1024u),
};

typedef struct ishmemi_ibgda_wqe_t {
    uint32_t opcode = ISHMEMI_IBGDA_WQE_OP_INVALID;
    uint32_t flags = 0;
    int32_t remote_pe = -1;
    uint32_t reserved0 = 0;
    uintptr_t local_addr = 0;
    uintptr_t remote_addr = 0; /* For ATOMIC ops: target address */
    uint64_t nbytes = 0;
    uint64_t producer_idx = 0;
    uint64_t atomic_val = 0; /* For ATOMIC_ADD/SET: the 64-bit operand */
    uint64_t reserved2 = 0;
} ishmemi_ibgda_wqe_t;

static_assert(sizeof(ishmemi_ibgda_wqe_t) <= 64,
              "IBGDA software WQE must fit into the configured staging stride");

/*
 * Minimal mlx5 NIC WQE segment types for GPU-direct doorbell posting.
 * All multi-byte fields are stored in NIC byte order (big-endian).
 */
typedef struct ishmemi_ibgda_mlx5_ctrl_seg_t {
    uint32_t opmod_idx_opcode; /* BE: [31:24]=opmod [23:8]=wqe_idx_low16 [7:0]=opcode */
    uint32_t qpn_ds;           /* BE: [31:8]=qpn [7:0]=ds (16B units) */
    uint8_t signature;
    uint8_t rsvd[2];
    uint8_t fm_ce_se; /* fence/completion/solicited-event flags */
    uint32_t imm;     /* immediate data (BE) */
} ishmemi_ibgda_mlx5_ctrl_seg_t;
static_assert(sizeof(ishmemi_ibgda_mlx5_ctrl_seg_t) == 16, "ctrl_seg must be 16B");

typedef struct ishmemi_ibgda_mlx5_rdma_seg_t {
    uint64_t remote_addr; /* BE */
    uint32_t rkey;        /* BE */
    uint32_t reserved;
} ishmemi_ibgda_mlx5_rdma_seg_t;
static_assert(sizeof(ishmemi_ibgda_mlx5_rdma_seg_t) == 16, "rdma_seg must be 16B");

typedef struct ishmemi_ibgda_mlx5_data_seg_t {
    uint32_t byte_count; /* BE */
    uint32_t lkey;       /* BE */
    uint64_t addr;       /* BE, RDMA buffer local address */
} ishmemi_ibgda_mlx5_data_seg_t;
static_assert(sizeof(ishmemi_ibgda_mlx5_data_seg_t) == 16, "data_seg must be 16B");

/*
 * MLX5 atomic segment (16B): swap_add + compare fields.
 * Used in RDMA FETCH_AND_ADD (opcode 0x12) and COMPARE_AND_SWAP (opcode 0x14) WQEs.
 * All fields are big-endian (NIC byte order).
 */
typedef struct ishmemi_ibgda_mlx5_atomic_seg_t {
    uint64_t swap_add; /* BE: add value (FADD) or new/swap value (CAS) */
    uint64_t compare;  /* BE: compare value (CAS only, 0 for FADD) */
} ishmemi_ibgda_mlx5_atomic_seg_t;
static_assert(sizeof(ishmemi_ibgda_mlx5_atomic_seg_t) == 16, "atomic_seg must be 16B");

/*
 * One mlx5 building block (64B): ctrl + rdma + data segments + 16B pad.
 * RDMA WRITE/READ WQE = 3 octowords (ds=3) + pad = 64B total.
 */
typedef struct ishmemi_ibgda_mlx5_send_wqe_t {
    ishmemi_ibgda_mlx5_ctrl_seg_t ctrl;
    ishmemi_ibgda_mlx5_rdma_seg_t rdma;
    ishmemi_ibgda_mlx5_data_seg_t data;
    uint32_t pad[4]; /* pad to full 64B building block */
} ishmemi_ibgda_mlx5_send_wqe_t;
static_assert(sizeof(ishmemi_ibgda_mlx5_send_wqe_t) == 64,
              "mlx5 send WQE must be exactly one 64B building block");

/* ── NIC vendor enum (runtime vendor dispatch for GPU-side WQE emission) ── */
enum : uint32_t {
    ISHMEMI_IBGDA_NIC_VENDOR_UNKNOWN = 0u,
    ISHMEMI_IBGDA_NIC_VENDOR_MLX5 = 1u,
    ISHMEMI_IBGDA_NIC_VENDOR_BNXT = 2u,
};

/* ── Broadcom bnxt_re NIC WQE opcode constants ── */
#if ISHMEMI_IBGDA_NIC_BNXT
enum : uint32_t {
    ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_WRITE = 0x04u,
    ISHMEMI_IBGDA_BNXT_OPCODE_RDMA_READ = 0x06u,
    ISHMEMI_IBGDA_BNXT_OPCODE_ATOMIC_CS = 0x08u,
    ISHMEMI_IBGDA_BNXT_OPCODE_ATOMIC_FA = 0x0Bu,
};

/*
 * Broadcom bnxt_re NIC WQE segment types for GPU-direct doorbell posting.
 * All multi-byte fields are in little-endian (host) byte order.
 *
 * WQE layout (64B = 4 × 16B slots):
 *   slot0: bsqe header (16B)
 *   slot1: rdma/atomic segment (16B)
 *   slot2: sge segment (16B)
 *   slot3: padding (16B)
 */

/* Slot 0: Base SQE header (16 bytes) */
typedef struct ishmemi_ibgda_bnxt_bsqe_t {
    uint8_t type;      /* opcode (BNXT_RE_WR_OPCD_*) */
    uint8_t flags;     /* SIGNALED=0x01, SE=0x08, etc */
    uint16_t wqe_size; /* total WQE size in 16B slots (4 for standard WQE) */
    uint32_t reserved;
    uint32_t key_immd;
    uint32_t reserved2;
} ishmemi_ibgda_bnxt_bsqe_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_bsqe_t) == 16, "bnxt bsqe must be 16B");

/* Slot 1 (RDMA variant): remote address + rkey + length (16 bytes) */
typedef struct ishmemi_ibgda_bnxt_rdma_seg_t {
    uint32_t length;    /* transfer length in bytes */
    uint32_t rkey;      /* remote memory key */
    uint64_t remote_va; /* remote virtual address */
} ishmemi_ibgda_bnxt_rdma_seg_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_rdma_seg_t) == 16, "bnxt rdma_seg must be 16B");

/* Slot 1 (atomic variant): swap/add + compare operands (16 bytes) */
typedef struct ishmemi_ibgda_bnxt_atomic_seg_t {
    uint64_t swap_add; /* add (FADD) or swap/new (CAS) value */
    uint64_t compare;  /* compare (CAS only), 0 for FADD */
} ishmemi_ibgda_bnxt_atomic_seg_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_atomic_seg_t) == 16, "bnxt atomic_seg must be 16B");

/* Slot 2: local SGE (16 bytes) */
typedef struct ishmemi_ibgda_bnxt_sge_t {
    uint64_t va;     /* local virtual address */
    uint32_t lkey;   /* local memory key */
    uint32_t length; /* local buffer length in bytes */
} ishmemi_ibgda_bnxt_sge_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_sge_t) == 16, "bnxt sge must be 16B");

/* bnxt_re MSN table entry (8 bytes) */
typedef struct ishmemi_ibgda_bnxt_msns_t {
    uint32_t start_idx_next_psn; /* [31:24]=idx_lo, [23:0]=next_PSN */
    uint32_t start_idx_psn;      /* [31:24]=idx_hi, [23:0]=start_PSN */
} ishmemi_ibgda_bnxt_msns_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_msns_t) == 8, "bnxt msns must be 8B");

/*
 * Complete bnxt_re RDMA/Atomic WQE (64B = 4 slots).
 * Used for RDMA WRITE/READ.  For atomics, slot1 is atomic_seg instead of rdma.
 */
typedef struct ishmemi_ibgda_bnxt_send_wqe_t {
    ishmemi_ibgda_bnxt_bsqe_t hdr;      /* slot 0 */
    ishmemi_ibgda_bnxt_rdma_seg_t rdma; /* slot 1 */
    ishmemi_ibgda_bnxt_sge_t sge;       /* slot 2 */
    uint32_t pad[4];                    /* slot 3: pad to 64B */
} ishmemi_ibgda_bnxt_send_wqe_t;
static_assert(sizeof(ishmemi_ibgda_bnxt_send_wqe_t) == 64,
              "bnxt send WQE must be exactly one 64B building block");

/* ── bnxt_re doorbell constants ── */
enum : uint64_t {
    ISHMEMI_IBGDA_BNXT_DB_IDX_MASK = 0x00FFFFFFuLL,
    ISHMEMI_IBGDA_BNXT_DB_EPOCH_SHIFT = 24u,
    ISHMEMI_IBGDA_BNXT_DB_XID_SHIFT = 25u,
    ISHMEMI_IBGDA_BNXT_DB_TYPE_SQ = 0u,
    ISHMEMI_IBGDA_BNXT_DB_TYPE_CQ = 3u,
    ISHMEMI_IBGDA_BNXT_DB_TYPE_SHIFT = 60u,
    ISHMEMI_IBGDA_BNXT_DB_VALID_SHIFT = 62u,
};
#endif /* ISHMEMI_IBGDA_NIC_BNXT */

/*
 * Cache-line layout (64B each) — hot fields must stay in CL0–CL1.
 *   CL0 [  0– 63]: staging WQ + nic_wq_base/cnt/db_record (NBI emit entry)
 *   CL1 [ 64–127]: nic_uar, sq_num, rkey/lkey, remote_vaddr, CQ ptrs (NBI+blocking emit)
 *   CL2 [128–191]: CQ metadata, amo_lock, diagnostics, ibuf (AMO path)
 *   CL3 [192–255]: bnxt_re (cold for mlx5, hot only for bnxt_re NICs)
 *   CL4 [256–271]: bnxt tail / ibuf_lkey (cold overflow)
 *
 * IMPORTANT: do NOT insert fields before CL2 without verifying that the
 * hot-path fields remain in their original cache lines.  Use the
 * static_assert guards below to catch regressions at compile time.
 */
typedef struct alignas(64) ishmemi_ibgda_peer_context_t {
    /* ════════ CL0: staging WQ + NIC SQ base (hot: every NBI WQE) ════════ */
    uintptr_t doorbell_record_addr = 0;
    uintptr_t tx_wq_base_addr = 0;
    uintptr_t tx_wq_head_addr = 0;
    uintptr_t tx_wq_tail_addr = 0;
    uint32_t tx_wq_slots = 0;
    uint32_t qp_rr_cnt = 0;           /* Multi-QP round-robin counter (slot 0 only, atomic incr) */
    uintptr_t nic_wq_base_addr = 0;   /* GPU-mapped NIC SQ WQE ring base */
    uintptr_t nic_wq_cnt_addr = 0;    /* GPU-visible NIC WQE counter (uint64_t*) */
    uintptr_t nic_db_record_addr = 0; /* NIC QP SND_DBR base (8-byte aligned; SND_DBR at +4) */

    /* ════════ CL1: UAR + keys + remote VA + CQ ptrs (hot: WQE build + doorbell) ════════ */
    uintptr_t nic_uar_addr = 0;   /* GPU-mapped NIC UAR doorbell register VA (per-PE) */
    uint32_t nic_wq_slots = 0;    /* Number of WQE slots in NIC SQ ring */
    uint32_t sq_num = 0;          /* NIC QP/SQ number used in UAR doorbell */
    uint32_t nic_uar_page_id = 0; /* UAR page id used by this PE's QP */
    uint32_t rkey = 0;            /* Remote MR access key */
    uint32_t lkey = 0;            /* Local MR access key */
    uint32_t rkey_be = 0;         /* rkey pre-swapped to big-endian (avoids per-WQE swap) */
    uint32_t lkey_be = 0;         /* lkey pre-swapped to big-endian (avoids per-WQE swap) */
    uint64_t remote_vaddr = 0;    /* Remote PE symmetric heap base VA (for RDMA addr translation) */
    uintptr_t nic_cq_buf = 0;     /* CQ buffer base (VRAM, GPU-readable via UC load) */
    uintptr_t nic_cq_dbr = 0;     /* CQ doorbell record (consumer index) */

    /* ════════ CL2: CQ metadata, AMO, diagnostics, ibuf (warm: blocking/AMO) ════════ */
    uint32_t nic_num_cqe = 0;  /* CQ ring size (power of 2) */
    uint32_t nic_cq_ci = 0;    /* CQ consumer index (GPU tracks for polling) */
    uint32_t amo_lock = 0;     /* GPU-side spinlock (0=free, 1=held) */
    uint32_t reserved_amo = 0; /* padding to match original struct size */
    uint32_t last_direct_wqe_idx = 0;
    uint32_t last_direct_opcode = 0;
    uint32_t last_direct_prod = 0;
    uint32_t reserved_diag = 0;
    uintptr_t nic_wq_commit_addr =
        0; /* ordered commit counter for blocking doorbell serialization */
    uintptr_t nic_wq_ready_addr =
        0; /* ready producer index: highest WQE idx+1 with UC stores flushed */
    uintptr_t nic_wq_seq_addr = 0;     /* full 32-bit publication sequence per SQ slot */
    uintptr_t nic_wq_db_lock_addr = 0; /* GPU lock for monotonic doorbell publication */
    uintptr_t ibuf_addr = 0;           /* slot0 address kept for compatibility/diagnostics */
    uintptr_t ibuf_base_addr = 0;      /* base address of this PE's ibuf slot array */
    uint32_t ibuf_lkey_be = 0;         /* ibuf MR lkey, pre-swapped big-endian */
    uint32_t ibuf_num_slots = 0;       /* active number of 8-byte slots */

    /* ════════ CL3: ibuf tail + bnxt_re fields (cold for mlx5) ════════ */
    uint64_t ibuf_slot_bitmap[4] = {}; /* in-use bitmap, 4×64 = 256 slots max */
#if ISHMEMI_IBGDA_NIC_BNXT
    uintptr_t bnxt_dbr_addr = 0;    /* GPU-accessible host-registered doorbell page VA */
    uintptr_t bnxt_msntbl_addr = 0; /* MSN table base (at end of SQ buffer) */
    uint32_t bnxt_msn_tbl_sz = 0;   /* number of MSN table entries */
    uint32_t bnxt_psn_sz_log2 = 0;  /* log2(psn_entry_size), for MSN fill stride */
    uint32_t bnxt_sq_depth = 0;     /* SQ depth in WQE slots (bnxt_re WQE count) */
    uint32_t bnxt_sq_head = 0;      /* GPU-side SQ head pointer (after CQ poll) */
    uint32_t bnxt_sq_tail = 0;      /* GPU-side SQ tail pointer (after WQE post) */
    uint32_t bnxt_sq_epoch = 0;     /* doorbell epoch (toggles on SQ wrap) */
    uint32_t bnxt_msn = 0;          /* message sequence number counter */
    uint32_t bnxt_psn = 0;          /* packet sequence number counter */
    uint32_t bnxt_mtu = 0;          /* active MTU in bytes (for PSN calculation) */
    uint32_t bnxt_cq_id = 0;        /* CQ number for bnxt doorbell */

    /* ════════ CL4: bnxt overflow (cold) ════════ */
    uint32_t bnxt_lock = 0; /* GPU-side spinlock for SQ serialization */
    /* SQ slot of the next WQE, 0 .. bnxt_sq_depth - 1.  Kept apart from bnxt_sq_tail: tail % depth
     * jumps when the 32-bit tail wraps, unless the depth is a power of two. */
    uint32_t bnxt_sq_slot = 0;
    /* Set by the first post: bnxt_sq_tail is 0 again after 2^32 posts, so it cannot tell an unused
     * QP from a busy one. */
    uint32_t bnxt_posted = 0;
    uint32_t ibuf_lkey = 0; /* ibuf MR lkey (host byte order for bnxt) */
#endif                      /* ISHMEMI_IBGDA_NIC_BNXT */
    uint32_t pad_cl4 = 0;   /* alignment padding */
} ishmemi_ibgda_peer_context_t;

/* Compile-time guards: hot-path fields must not drift across cache-line boundaries.
 * If any of these fire, a field was inserted that pushed hot data to a slower CL. */
static_assert(offsetof(ishmemi_ibgda_peer_context_t, nic_wq_base_addr) < 64,
              "nic_wq_base_addr must be in CL0");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, nic_wq_cnt_addr) < 64,
              "nic_wq_cnt_addr must be in CL0");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, nic_db_record_addr) < 64,
              "nic_db_record_addr must be in CL0");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, nic_uar_addr) < 128,
              "nic_uar_addr must be in CL0 or CL1");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, rkey_be) < 128,
              "rkey_be must be in CL0 or CL1");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, lkey_be) < 128,
              "lkey_be must be in CL0 or CL1");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, remote_vaddr) < 128,
              "remote_vaddr must be in CL0 or CL1");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, sq_num) < 128, "sq_num must be in CL0 or CL1");
static_assert(offsetof(ishmemi_ibgda_peer_context_t, nic_cq_buf) < 128,
              "nic_cq_buf must be in CL0 or CL1");

/*
 * Cache-line layout for device_context_t (64B cache line):
 *   CL0 [  0– 63]: ALL hot fields — read on every GPU WQE post
 *   CL1 [ 64– 87]: cold stats counters (written infrequently)
 *
 * IMPORTANT: keep all fields accessed in the WQE emit hot path within
 * the first 64 bytes (CL0).  Statistics and inflight counters go in CL1.
 */
/* VRAM mirror of the peer-context fields quiet()/fence() need.
 *
 * peers[] lives in host USM, so every cache line quiet touches costs a PCIe
 * transaction, and quiet walks each QP three times.  That measured ~16 us per
 * additional QP; the CQ wait itself was only ~2 us of it.  One 64-byte VRAM
 * line per QP removes the host traffic entirely. */
typedef struct alignas(64) ishmemi_ibgda_qp_desc_t {
    /* CL0: WQE emit hot path */
    uintptr_t nic_wq_base_addr;
    uintptr_t nic_wq_ready_addr;
    uint64_t remote_vaddr; /* remote PE heap base for RDMA addr translation */
    uint32_t nic_wq_slots;
    uint32_t sq_num;
    uint32_t rkey_be; /* pre-swapped big-endian rkey */
    uint32_t lkey_be; /* pre-swapped big-endian lkey */
    uintptr_t nic_cq_buf;
    /* CL1: doorbell / quiet cold path */
    uintptr_t nic_db_record_addr;
    uintptr_t nic_uar_addr;
    uintptr_t nic_wq_commit_addr;
    uint32_t ibuf_lkey_be; /* ibuf MR lkey for AMO data segment */
    uint32_t pad;
} ishmemi_ibgda_qp_desc_t;

/* Bound resource provisioning and the qp_id space of the per-QP APIs. */
constexpr uint32_t ISHMEMI_IBGDA_MAX_QPS_PER_PE = 4096u;

/* Bound device-side per-QP temporary arrays. */
constexpr uint32_t ISHMEMI_IBGDA_MAX_CHUNK_QPS = 64u;
/* Spins a post waits (for commit, or for a free SQ slot) before it rings the QP's written
 * WQEs itself */
constexpr uint32_t ISHMEMI_IBGDA_WAIT_RING_SPINS = 256u;

static_assert(sizeof(ishmemi_ibgda_qp_desc_t) == 128, "qp desc must be exactly two cache lines");

/* The host builds the context in host USM and keeps reading it there (the proxy polls with it).
 * Device code reads a VRAM copy instead, published by ishmemi_ibgda_publish_device_context()
 * once init has written the last field: from the GPU, every host USM read after a fence is a
 * PCIe round trip, and work-groups reading the same line serialize on it.  So the context is
 * write-once; state that changes at run time belongs in the QP control block. */
/* Byte offset of the 64-bit GET tracking arrays in the QP control block: after the 64-bit claimed
 * counters and the 32-bit quiesced counters and round-robin selectors, rounded up to 8 bytes. */
#define ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET(slots, n_pes)                                             \
    ((static_cast<size_t>(slots) * sizeof(uint64_t) +                                              \
      (static_cast<size_t>(slots) + static_cast<size_t>(n_pes)) * sizeof(uint32_t) + 7u) &         \
     ~static_cast<size_t>(7u))

typedef struct alignas(64) ishmemi_ibgda_device_context_t {
    /* ════════ CL0: hot — read on every WQE emit ════════ */
    uint32_t version = ISHMEMI_IBGDA_DEVICE_CTX_VERSION;
    uint32_t n_pes = 0;
    uint32_t tx_wq_stride_bytes = 0;
    uint32_t flags = 0;
    ishmemi_ibgda_peer_context_t *peers = nullptr;
    uintptr_t heap_base = 0; /* Local symmetric heap base (for remote addr offset calculation) */
    /* Base of the contiguous VRAM counter block:
     *   uint64_t [0 .. slots)          claimed SQ producer index   (nic_wq_counters)
     *   then, as uint32_t:
     *            [0 .. slots)          quiesced SQ producer index
     *            [slots .. +n_pes)     per-PE round-robin QP selector
     *   then, as uint64_t from ISHMEMI_IBGDA_QP_CTRL_GET_OFFSET (8-byte aligned):
     *            get_head, then get_tail, slots each: PCIe flush tracking of GETs
     *            (see ishmemi_ibgda_device_get_head_ptr)
     * where slots = n_pes * num_qps_per_pe. */
    uintptr_t qp_ctrl_base = 0;
    /* VRAM array of ishmemi_ibgda_qp_desc_t, one per QP slot.  quiet() walks
     * every QP, and reading peers[] (host USM) costs a PCIe transaction per
     * cache line; mirroring the addresses it needs keeps the walk GPU-local. */
    uintptr_t qp_desc_base = 0;
    uint32_t vram_cq = 0;        /* 1 = per-PE CQ in VRAM, GPU backpressure via UC load */
    uint32_t num_qps_per_pe = 1; /* QPs per PE pair; peers indexed as [pe * num_qps_per_pe + qi] */
    uint32_t db_batch_size = 32; /* Doorbell batch size: ring DB every N WQEs (power of 2) */
    uint32_t nic_vendor =
        ISHMEMI_IBGDA_NIC_VENDOR_UNKNOWN; /* runtime vendor for GPU-side dispatch */

    /* ════════ CL1: cold — host-only UAR info, statistics ════════ */
    uintptr_t nic_uar_addr = 0;
    uint32_t nic_uar_page_id = 0;
    uint32_t nic_uar_alloc_type = 0;
    uint64_t stats_direct_hit = 0;
    uint64_t stats_staged_hit = 0;
    uint64_t direct_inflight = 0;
    /* Initial value of the SQ counters: 0, or ISHMEM_IBGDA_DEBUG_COUNTER_START (testing only).
     * Read by the cold "nothing posted / published yet" checks (ishmemi_ibgda_device_sq_initial).
     */
    uint64_t sq_counter_start = 0;
} ishmemi_ibgda_device_context_t;

/* Compile-time guards: every hot field must live in CL0 (< 64 bytes). */
static_assert(offsetof(ishmemi_ibgda_device_context_t, peers) < 64, "peers must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, qp_ctrl_base) < 64,
              "qp_ctrl_base must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, qp_desc_base) < 64,
              "qp_desc_base must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, heap_base) < 64, "heap_base must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, nic_vendor) < 64,
              "nic_vendor must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, db_batch_size) < 64,
              "db_batch_size must be in CL0");
static_assert(offsetof(ishmemi_ibgda_device_context_t, vram_cq) < 64, "vram_cq must be in CL0");
/* Cold stats must start at CL1 boundary or beyond. */
static_assert(offsetof(ishmemi_ibgda_device_context_t, stats_direct_hit) >= 64,
              "stats_direct_hit should not pollute CL0");

#endif /* ISHMEM_IBGDA_TYPES_H */
