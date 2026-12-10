/* Copyright (C) 2025, Broadcom. All rights reserved.
 * Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause OR GPL-2.0
 *
 * Broadcom bnxt_re Hardware-Software Interface (HSI) definitions.
 * WQE, CQE, doorbell, and MSN table formats for GPU-direct operation.
 *
 * Adapted from rocSHMEM's bnxt_re_hsi.h for use with Intel SHMEM IBGDA.
 * All multi-byte fields are little-endian (unlike mlx5 which is big-endian).
 */

#ifndef ISHMEM_BNXT_RE_HSI_H
#define ISHMEM_BNXT_RE_HSI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── WQE geometry ── */

#define BNXT_RE_SLOT_SIZE_BB           16
#define BNXT_RE_STATIC_WQE_SIZE_SLOTS  4
#define BNXT_RE_STATIC_WQE_BB          (BNXT_RE_STATIC_WQE_SIZE_SLOTS * BNXT_RE_SLOT_SIZE_BB)
#define BNXT_RE_STATIC_WQE_SHIFT       6

#define BNXT_RE_STATIC_CQE_BB          64
#define BNXT_RE_STATIC_CQE_SHIFT       6

#define BNXT_RE_QUEUE_START_PHASE      0x01

/* ── WQE opcodes ── */

enum bnxt_re_wr_opcode {
    BNXT_RE_WR_OPCD_SEND           = 0x00,
    BNXT_RE_WR_OPCD_SEND_IMM       = 0x01,
    BNXT_RE_WR_OPCD_SEND_INVAL     = 0x02,
    BNXT_RE_WR_OPCD_RDMA_WRITE     = 0x04,
    BNXT_RE_WR_OPCD_RDMA_WRITE_IMM = 0x05,
    BNXT_RE_WR_OPCD_RDMA_READ      = 0x06,
    BNXT_RE_WR_OPCD_ATOMIC_CS      = 0x08,
    BNXT_RE_WR_OPCD_ATOMIC_FA      = 0x0B,
    BNXT_RE_WR_OPCD_INVAL          = 0xFF
};

/* ── WQE flags ── */

enum bnxt_re_wr_flags {
    BNXT_RE_WR_FLAGS_INLINE    = 0x10,
    BNXT_RE_WR_FLAGS_SE        = 0x08,
    BNXT_RE_WR_FLAGS_UC_FENCE  = 0x04,
    BNXT_RE_WR_FLAGS_RD_FENCE  = 0x02,
    BNXT_RE_WR_FLAGS_SIGNALED  = 0x01
};

/* ── CQE types ── */

enum bnxt_re_wc_type {
    BNXT_RE_WC_TYPE_SEND    = 0x00,
    BNXT_RE_WC_TYPE_RECV_RC = 0x01,
    BNXT_RE_WC_TYPE_RECV_UD = 0x02,
    BNXT_RE_WC_TYPE_TERM    = 0x0E,
    BNXT_RE_WC_TYPE_COFF    = 0x0F,
};

/* ── WQE segment structures (all little-endian) ── */

/* Slot 0: Base SQE header (16 bytes) */
struct bnxt_re_bsqe {
    uint8_t  type;       /* opcode */
    uint8_t  flags;      /* SIGNALED, SE, FENCE etc */
    uint16_t wqe_size;   /* total WQE size in 16B slots */
    uint32_t reserved;
    uint32_t key_immd;
    uint32_t reserved2;
};

/* Slot 1-variant: RDMA segment (16 bytes) */
struct bnxt_re_rdma {
    uint32_t length;       /* transfer length in bytes */
    uint32_t rkey;         /* remote memory key */
    uint64_t remote_va;    /* remote virtual address */
};

/* Slot 1-variant: Atomic segment (16 bytes) */
struct bnxt_re_atomic {
    uint64_t swap_add;     /* add (FADD) or swap (CAS) value */
    uint64_t compare;      /* compare value (CAS only, 0 for FADD) */
};

/* Slot 2: SGE segment (16 bytes) — local scatter/gather entry */
struct bnxt_re_sge {
    uint64_t va;           /* local virtual address */
    uint32_t lkey;         /* local memory key */
    uint32_t length;       /* local buffer length in bytes */
};

/* ── CQE structures ── */

/* Request CQE (32 bytes — first 32B of 64B CQE) */
struct bnxt_re_req_cqe {
    uint64_t qp_handle;
    uint32_t con_indx;     /* bits[15:0] = WQE consumer index */
    uint32_t reserved;
    uint64_t mr_handle;
    uint16_t flags;
    uint16_t reserved2;
    uint32_t reserved3;
};

/* Base CQE (32 bytes — second 32B of 64B CQE) */
struct bnxt_re_bcqe {
    uint32_t reserved[4];
    uint32_t reserved2[2];
    uint8_t  status;       /* CQE status: 0 = success */
    uint8_t  typ_toggle;   /* bits[7:4]=type, bit[0]=toggle (phase) */
};

/* ── MSN table entry (8 bytes) ── */

struct bnxt_re_msns {
    uint32_t start_idx_next_psn; /* bits[31:24]=start_idx[7:0], bits[23:0]=next_PSN */
    uint32_t start_idx_psn;      /* bits[31:24]=start_idx[15:8], bits[23:0]=start_PSN */
};

/* MSN table field accessors */
#define BNXT_RE_MSN_IDX_MASK       0xFFFFu
#define BNXT_RE_MSN_NPSN_MASK      0x00FFFFFFu
#define BNXT_RE_MSN_NPSN_SHIFT     0u
#define BNXT_RE_MSN_IDX_LO_SHIFT   24u
#define BNXT_RE_MSN_PSN_MASK       0x00FFFFFFu
#define BNXT_RE_MSN_PSN_SHIFT      0u
#define BNXT_RE_MSN_IDX_HI_SHIFT   24u

/* ── Doorbell format ── */

/* bnxt_re doorbell is a 64-bit atomic store to a host-registered page.
 * Format (little-endian):
 *   bits[23:0]  = index (WQE tail index / CQ consumer index)
 *   bits[25:24] = epoch (toggles on wrap)
 *   bits[44:25] = xID (QP number for SQ, CQ number for CQ)
 *   bits[59:45] = reserved
 *   bits[61:60] = type (0=SQ, 1=RQ, 2=SRQ, 3=CQ)
 *   bit[62]     = valid (must be 1)
 *   bit[63]     = reserved
 */

#define BNXT_RE_DB_IDX_MASK        0x00FFFFFFu
#define BNXT_RE_DB_IDX_SHIFT       0u
#define BNXT_RE_DB_EPOCH_MASK      0x03u
#define BNXT_RE_DB_EPOCH_SHIFT     24u
#define BNXT_RE_DB_XID_MASK        0x000FFFFFu
#define BNXT_RE_DB_XID_SHIFT       25u
#define BNXT_RE_DB_TYPE_MASK       0x03u
#define BNXT_RE_DB_TYPE_SHIFT      60u
#define BNXT_RE_DB_VALID_SHIFT     62u

/* Doorbell type values */
#define BNXT_RE_DB_TYPE_SQ         0u
#define BNXT_RE_DB_TYPE_RQ         1u
#define BNXT_RE_DB_TYPE_SRQ        2u
#define BNXT_RE_DB_TYPE_CQ         3u

/* Helper to build a 64-bit doorbell value */
static inline uint64_t bnxt_re_build_db(uint32_t index, uint32_t epoch,
                                         uint32_t xid, uint32_t type)
{
    uint64_t db = 0;
    db |= (uint64_t)(index & BNXT_RE_DB_IDX_MASK) << BNXT_RE_DB_IDX_SHIFT;
    db |= (uint64_t)(epoch & BNXT_RE_DB_EPOCH_MASK) << BNXT_RE_DB_EPOCH_SHIFT;
    db |= (uint64_t)(xid & BNXT_RE_DB_XID_MASK) << BNXT_RE_DB_XID_SHIFT;
    db |= (uint64_t)(type & BNXT_RE_DB_TYPE_MASK) << BNXT_RE_DB_TYPE_SHIFT;
    db |= (1ULL << BNXT_RE_DB_VALID_SHIFT);  /* valid bit */
    return db;
}

#ifdef __cplusplus
}
#endif

#endif /* ISHMEM_BNXT_RE_HSI_H */
