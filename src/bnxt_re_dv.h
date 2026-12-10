/* Copyright (C) 2025, Broadcom. All rights reserved.
 * Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause OR GPL-2.0
 *
 * Broadcom bnxt_re Direct Verb (DV) API definitions.
 * Adapted from rocSHMEM's bnxt_re_dv.h for use with Intel SHMEM IBGDA.
 *
 * These types are used to dlopen libbnxt_re.so and call vendor-specific
 * functions for GPU-direct QP creation with user-managed SQ/CQ/DBR buffers.
 */

#ifndef ISHMEM_BNXT_RE_DV_H
#define ISHMEM_BNXT_RE_DV_H

#include <stdint.h>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

/* ── DV object introspection ── */

struct bnxt_re_dv_qp {
    uint64_t wqe_cnt;
    uint64_t comp_mask;
};

struct bnxt_re_dv_cq {
    uint32_t cqn;
    uint32_t cqe_size;
    uint64_t comp_mask;
};

struct bnxt_re_dv_srq {
    uint32_t srqn;
    uint64_t comp_mask;
};

struct bnxt_re_dv_ah {
    uint32_t avid;
    uint64_t comp_mask;
};

struct bnxt_re_dv_pd {
    uint32_t pdn;
    uint64_t comp_mask;
};

struct bnxt_re_dv_obj {
    struct { struct ibv_qp  *in; struct bnxt_re_dv_qp  *out; } qp;
    struct { struct ibv_cq  *in; struct bnxt_re_dv_cq  *out; } cq;
    struct { struct ibv_srq *in; struct bnxt_re_dv_srq *out; } srq;
    struct { struct ibv_ah  *in; struct bnxt_re_dv_ah  *out; } ah;
    struct { struct ibv_pd  *in; struct bnxt_re_dv_pd  *out; } pd;
};

enum bnxt_re_dv_obj_type {
    BNXT_RE_DV_OBJ_QP  = 1 << 0,
    BNXT_RE_DV_OBJ_CQ  = 1 << 1,
    BNXT_RE_DV_OBJ_SRQ = 1 << 2,
    BNXT_RE_DV_OBJ_AH  = 1 << 3,
    BNXT_RE_DV_OBJ_PD  = 1 << 4,
};

/* ── Doorbell region ── */

struct bnxt_re_dv_db_region_attr {
    uint32_t handle;
    uint32_t dpi;
    uint64_t umdbr;
    uint64_t *dbr;  /* host-mapped doorbell page pointer */
};

/* ── UMEM registration ── */

struct bnxt_re_dv_umem_reg_attr {
    void    *addr;
    size_t   size;
    uint32_t access_flags;
    uint64_t pgsz_bitmap;
    uint64_t comp_mask;
    int      dmabuf_fd;
};

/* ── CQ attributes ── */

struct bnxt_re_dv_cq_attr {
    uint32_t ncqe;
    uint32_t cqe_size;
};

struct bnxt_re_dv_cq_init_attr {
    uint64_t cq_handle;
    void    *umem_handle;
    uint64_t cq_umem_offset;
    uint32_t ncqe;
};

/* ── QP attributes ── */

struct bnxt_re_dv_qp_init_attr {
    uint32_t qp_type;  /* IBV_QPT_RC etc — stored as uint32_t to avoid ibv_qp_type forward ref */
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
    struct ibv_cq  *send_cq;
    struct ibv_cq  *recv_cq;
    struct ibv_srq *srq;

    /* DV-specific params */
    uint64_t qp_handle;
    void    *dbr_handle;
    void    *sq_umem_handle;
    uint64_t sq_umem_offset;
    uint32_t sq_len;
    uint32_t sq_slots;
    void    *rq_umem_handle;
    uint64_t rq_umem_offset;
    uint32_t sq_wqe_sz;
    uint32_t sq_psn_sz;
    uint32_t sq_npsn;
    uint32_t rq_len;
    uint32_t rq_slots;
    uint32_t rq_wqe_sz;
    uint64_t comp_mask;
};

struct bnxt_re_dv_qp_mem_info {
    uint64_t qp_handle;
    uint64_t sq_va;
    uint32_t sq_len;
    uint32_t sq_slots;
    uint32_t sq_wqe_sz;
    uint32_t sq_psn_sz;
    uint32_t sq_npsn;
    uint64_t rq_va;
    uint32_t rq_len;
    uint32_t rq_slots;
    uint32_t rq_wqe_sz;
    uint64_t comp_mask;
};

/* ── Function pointer types for dlsym ── */

typedef int (*bnxt_re_dv_init_obj_fn)(struct bnxt_re_dv_obj *obj, uint64_t obj_type);
typedef struct ibv_qp *(*bnxt_re_dv_create_qp_fn)(struct ibv_pd *pd,
                                                    struct bnxt_re_dv_qp_init_attr *attr);
typedef int (*bnxt_re_dv_destroy_qp_fn)(struct ibv_qp *qp);
typedef int (*bnxt_re_dv_modify_qp_fn)(struct ibv_qp *qp, struct ibv_qp_attr *attr,
                                        int attr_mask, uint32_t type, uint32_t value);
typedef int (*bnxt_re_dv_qp_mem_alloc_fn)(struct ibv_pd *pd,
                                           struct ibv_qp_init_attr *attr,
                                           struct bnxt_re_dv_qp_mem_info *mem);
typedef struct ibv_cq *(*bnxt_re_dv_create_cq_fn)(struct ibv_context *ctx,
                                                    struct bnxt_re_dv_cq_init_attr *attr);
typedef int (*bnxt_re_dv_destroy_cq_fn)(struct ibv_cq *cq);
typedef void *(*bnxt_re_dv_cq_mem_alloc_fn)(struct ibv_context *ctx, int ncqe,
                                             struct bnxt_re_dv_cq_attr *attr);
typedef void *(*bnxt_re_dv_umem_reg_fn)(struct ibv_context *ctx,
                                         struct bnxt_re_dv_umem_reg_attr *attr);
typedef int (*bnxt_re_dv_umem_dereg_fn)(void *umem);
typedef struct bnxt_re_dv_db_region_attr *(*bnxt_re_dv_alloc_db_region_fn)(
    struct ibv_context *ctx);
typedef int (*bnxt_re_dv_free_db_region_fn)(struct ibv_context *ctx,
                                             struct bnxt_re_dv_db_region_attr *attr);

/* ── DV function table (populated by dlsym at runtime) ── */

struct ishmemi_bnxt_dv_funcs {
    bnxt_re_dv_init_obj_fn         init_obj;
    bnxt_re_dv_create_qp_fn       create_qp;
    bnxt_re_dv_destroy_qp_fn      destroy_qp;
    bnxt_re_dv_modify_qp_fn       modify_qp;
    bnxt_re_dv_qp_mem_alloc_fn    qp_mem_alloc;
    bnxt_re_dv_create_cq_fn       create_cq;
    bnxt_re_dv_destroy_cq_fn      destroy_cq;
    bnxt_re_dv_cq_mem_alloc_fn    cq_mem_alloc;
    bnxt_re_dv_umem_reg_fn        umem_reg;
    bnxt_re_dv_umem_dereg_fn      umem_dereg;
    bnxt_re_dv_alloc_db_region_fn alloc_db_region;
    bnxt_re_dv_free_db_region_fn  free_db_region;
};

#ifdef __cplusplus
}
#endif

#endif /* ISHMEM_BNXT_RE_DV_H */
