/* Copyright (C) 2023-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef NBI_IMPL_H
#define NBI_IMPL_H

#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"
#endif

/* Non-blocking Put */
template <typename T>
ISHMEM_DEVICE_ATTRIBUTES void ishmem_internal_put_nbi(T *dest, const T *src, size_t nelems, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, nbytes);
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* GPU-direct: the work-item builds and posts the WQE itself.  The node-local
     * shortcut is skipped when IBGDA is active and the size is above cutover. */
    if (local_index != 0 && (!ISHMEM_RMA_CUTOVER || !global_info->ibgda_enabled)) {
        vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems);
        return;
    }
    /* Post directly only while IBGDA is active at run time.  With IBGDA built but
     * disabled there is no device context, post_put_nbi can never succeed, and the
     * retry loop would spin forever; fall through to the proxy instead, which is
     * what a build without IBGDA does. */
    if (global_info->ibgda_enabled) {
        while (!ishmemi_ibgda_device_post_put_nbi(src, dest, nbytes, pe))
            ;
        return;
    }
#else
    /* Node-local, on-device implementation */
    if (local_index != 0 && !ISHMEM_RMA_CUTOVER) {
        vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems);
        return;
    }
#endif

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = PUT_NBI;
    req.type = UINT8;

    ishmemi_proxy_nonblocking_request(req);
#else
    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = PUT_NBI;
    req.type = UINT8;

    int ret = 1;
    if (local_index != 0) ret = ishmemi_ipc_put_nbi(dest, src, nelems, pe);
    if (ret != 0) ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* Non-blocking Put (work-group) */
template <typename T, typename Group>
void ishmemx_internal_put_nbi_work_group(T *dest, const T *src, size_t nelems, int pe,
                                         const Group &grp)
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
            bool use_proxy = true;
#if ISHMEM_ENABLE_IBGDA_BUILD
            /* Cooperative batch WQE construction: all work-items in the group
             * participate in splitting the transfer into chunks and writing
             * WQEs in parallel, matching the subgroup-parallel pattern.  The
             * context is only consulted while IBGDA is active at run time, so a
             * build with IBGDA disabled still reaches the proxy below instead of
             * spinning on a post that can never succeed. */
            ishmemi_ibgda_device_context_t *ctx =
                global_info->ibgda_enabled ? ishmemi_ibgda_device_get_context() : nullptr;
            const bool can_direct = (ctx != nullptr) &&
                                    ishmemi_ibgda_device_can_direct_doorbell(ctx) &&
                                    (ctx->nic_vendor != ISHMEMI_IBGDA_NIC_VENDOR_BNXT);
            use_proxy = (ctx == nullptr);
            if (can_direct) {
                /* Leader selects QP; all lanes must use the same peer_ctx */
                uintptr_t peer_addr = 0;
                if (grp.leader()) {
                    peer_addr =
                        reinterpret_cast<uintptr_t>(ishmemi_ibgda_device_peer_context_rr(ctx, pe));
                }
                peer_addr = sycl::group_broadcast(grp, peer_addr, 0);
                auto *peer_ctx = reinterpret_cast<ishmemi_ibgda_peer_context_t *>(peer_addr);
                if (peer_ctx != nullptr) {
                    ishmemi_ibgda_device_put_nbi_batch(ctx, peer_ctx, src, dest, nbytes, grp,
                                                       false);
                } else if (grp.leader()) {
                    while (!ishmemi_ibgda_device_post_put_nbi(src, dest, nbytes, pe))
                        ;
                }
            } else if (ctx != nullptr && grp.leader()) {
                while (!ishmemi_ibgda_device_post_put_nbi(src, dest, nbytes, pe))
                    ;
            }
#endif
            if (use_proxy && grp.leader()) {
                ishmemi_request_t req;
                req.dest_pe = pe;
                req.src = src;
                req.dst = dest;
                req.nelems = nbytes;
                req.op = PUT_NBI;
                req.type = UINT8;

                ishmemi_proxy_nonblocking_request(req);
            }
        }
    } else {
        RAISE_ERROR_MSG("ISHMEMX_PUT_NBI_WORK_GROUP routines are not callable from host\n");
    }
}

/* Non-blocking Get */
template <typename T>
ISHMEM_DEVICE_ATTRIBUTES void ishmem_internal_get_nbi(T *dest, const T *src, size_t nelems, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) src, (void *) dest, nbytes);
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* GPU-direct: the work-item builds and posts the WQE itself.  The node-local
     * shortcut is skipped when IBGDA is active and the size is above cutover. */
    if (local_index != 0 && (!ISHMEM_RMA_CUTOVER || !global_info->ibgda_enabled)) {
        vec_copy_pull(dest, ISHMEMI_ADJUST_PTR(T, local_index, src), nelems);
        return;
    }
    /* See ishmem_internal_put_nbi: only post directly while IBGDA is active. */
    if (global_info->ibgda_enabled) {
        while (!ishmemi_ibgda_device_post_get_nbi(dest, src, nbytes, pe))
            ;
        return;
    }
#else
    /* Node-local, on-device implementation */
    if (local_index != 0 && !ISHMEM_RMA_CUTOVER) {
        vec_copy_pull(dest, ISHMEMI_ADJUST_PTR(T, local_index, src), nelems);
        return;
    }
#endif

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = GET_NBI;
    req.type = UINT8;

    ishmemi_proxy_nonblocking_request(req);
#else
    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nbytes;
    req.op = GET_NBI;
    req.type = UINT8;

    int ret = 1;
    if (local_index != 0) ret = ishmemi_ipc_get_nbi(dest, src, nelems, pe);
    if (ret != 0) ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* Non-blocking Get (work-group) */
template <typename T, typename Group>
void ishmemx_internal_get_nbi_work_group(T *dest, const T *src, size_t nelems, int pe,
                                         const Group &grp)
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
                /* See ishmem_internal_get_nbi for codegen bug workaround rationale */
                if (global_info->ibgda_enabled) {
                    while (!ishmemi_ibgda_device_post_get_nbi(dest, src, nbytes, pe))
                        ;
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nbytes;
                    req.op = GET_NBI;
                    req.type = UINT8;

                    ishmemi_proxy_nonblocking_request(req);
                }
            }
        }
    } else {
        RAISE_ERROR_MSG("ISHMEMX_GET_NBI_WORK_GROUP routines are not callable from host\n");
    }
}

#endif /* RMA_IMPL_H */
