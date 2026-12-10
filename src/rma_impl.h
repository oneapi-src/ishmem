/* Copyright (C) 2023-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef RMA_IMPL_H
#define RMA_IMPL_H

#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"

ISHMEM_DEVICE_ATTRIBUTES inline bool ishmemi_ibgda_device_use_direct_blocking()
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    return ishmemi_ibgda_device_can_direct_doorbell(ctx) ||
           ishmemi_ibgda_device_can_bnxt_direct(ctx);
#else
    return false;
#endif
}

/* Staged quiet: emit a QUIET WQE into the staged TX WQ and wait for the proxy
 * to advance tx_wq_head past it. This avoids using the proxy request ring
 * (which is only 4096 entries) for every blocking put/get. */
ISHMEM_DEVICE_ATTRIBUTES inline void ishmemi_ibgda_staged_quiet_pe(int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    uint32_t quiet_producer = 0;
    while (!ishmemi_ibgda_device_emit_staged_quiet(pe, quiet_producer))
        ;
    ishmemi_ibgda_device_wait_staged_head(pe, quiet_producer);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
#else
    (void) pe;
#endif
}
#endif /* ISHMEM_ENABLE_IBGDA_BUILD */

/* Put */
template <typename T>
ISHMEM_DEVICE_ATTRIBUTES void ishmem_internal_put(T *dest, const T *src, size_t nelems, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, nbytes);
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER) {
            vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems);
            return;
        }

#if ISHMEM_ENABLE_IBGDA_BUILD
        if (global_info->ibgda_enabled) {
            if (ishmemi_ibgda_device_use_direct_blocking()) {
                /* Use NBI post (deferred doorbell) + global quiet to avoid
                 * SIMD UAR collision: when multiple work-items in the same
                 * subgroup call blocking put concurrently, their UAR doorbell
                 * writes (to the same shared IGUB UAR MMIO address) get
                 * coalesced by the GPU PCIe controller, causing all but one
                 * QP's WQE to never be processed by the NIC → CQ poll hang.
                 *
                 * NBI defers the doorbell entirely.  ishmem_quiet() then
                 * rings each QP's doorbell sequentially in a for-loop, so
                 * only one UAR write is in-flight at a time. */
                while (!ishmemi_ibgda_device_post_put_nbi(src, dest, nbytes, pe))
                    ;
                ishmem_quiet();
            } else {
                while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dest,
                                                             nbytes, pe))
                    ;
                ishmemi_ibgda_staged_quiet_pe(pe);
            }
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = PUT;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    int ret = 1;
    if (local_index != 0) ret = ishmemi_ipc_put(dest, src, nelems, pe);
    if (ret != 0) ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* Put (work-group) */
template <typename T, typename Group>
void ishmemx_internal_put_work_group(T *dest, const T *src, size_t nelems, int pe, const Group &grp)
{
    if constexpr (ishmemi_is_device) {
        size_t nbytes = nelems * sizeof(T);
        sycl::group_barrier(grp);
        if constexpr (enable_error_checking) {
            if (grp.leader()) validate_parameters(pe, (void *) dest, (void *) src, nbytes);
        }
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER) {
            vec_copy_work_group_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems, grp);
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled) {
                    if (ishmemi_ibgda_device_use_direct_blocking()) {
                        while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                                     dest, nbytes, pe))
                            ;
                        ishmemi_ibgda_staged_quiet_pe(pe);
                    }
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nbytes;
                    req.op = PUT;
                    req.type = UINT8;

                    ishmemi_proxy_blocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ISHMEMX_PUT_WORK_GROUP routines are not callable from host\n");
    }
}

/* Get */
template <typename T>
ISHMEM_DEVICE_ATTRIBUTES void ishmem_internal_get(T *dest, const T *src, size_t nelems, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) src, (void *) dest, nbytes);
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER) {
            vec_copy_pull(dest, ISHMEMI_ADJUST_PTR(T, local_index, src), nelems);
            return;
        }

#if ISHMEM_ENABLE_IBGDA_BUILD
        if (global_info->ibgda_enabled) {
            if (ishmemi_ibgda_device_use_direct_blocking()) {
                /* NBI + quiet: same SIMD UAR collision fix as put (see above) */
                while (!ishmemi_ibgda_device_post_get_nbi(dest, src, nbytes, pe))
                    ;
                ishmem_quiet();
            } else {
                while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_GET, dest, src,
                                                             nbytes, pe))
                    ;
                ishmemi_ibgda_staged_quiet_pe(pe);
            }
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = GET;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    int ret = 1;
    if (local_index != 0) ret = ishmemi_ipc_get(dest, src, nelems, pe);
    if (ret != 0) ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* Get (work-group) */
template <typename T, typename Group>
void ishmemx_internal_get_work_group(T *dest, const T *src, size_t nelems, int pe, const Group &grp)
{
    if constexpr (ishmemi_is_device) {
        size_t nbytes = nelems * sizeof(T);
        sycl::group_barrier(grp);
        if constexpr (enable_error_checking) {
            if (grp.leader()) validate_parameters(pe, (void *) src, (void *) dest, nbytes);
        }
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER) {
            vec_copy_work_group_pull(dest, ISHMEMI_ADJUST_PTR(T, local_index, src), nelems, grp);
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled) {
                    if (ishmemi_ibgda_device_use_direct_blocking()) {
                        while (!ishmemi_ibgda_device_post_get(dest, src, nbytes, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_GET, dest,
                                                                     src, nbytes, pe))
                            ;
                        ishmemi_ibgda_staged_quiet_pe(pe);
                    }
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nbytes;
                    req.op = GET;
                    req.type = UINT8;

                    ishmemi_proxy_blocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ISHMEMX_GET_WORK_GROUP routines are not callable from host\n");
    }
}

#endif /* RMA_IMPL_H */
