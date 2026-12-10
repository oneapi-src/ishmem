/* Copyright (C) 2024-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_MEMORY_ORDERING_H
#define ISHMEM_MEMORY_ORDERING_H

#include "proxy_impl.h"
#include "runtime.h"
#include "on_queue.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "accelerator.h"
#include "ibgda_device_impl.h"

#include <mutex>

/* A host quiet or barrier must complete device-initiated operations whose kernel has
 * finished.  With direct doorbell the GPU posts its WQEs to the NIC itself and only a
 * device-side quiet waits for them, so run one.  It cannot start while another kernel
 * occupies the GPU. */
void ishmemi_ibgda_host_device_quiet()
{
    ishmemi_info_t *info = ishmemi_mmap_gpu_info;
    if (info == nullptr || !info->ibgda_enabled || !info->ibgda_direct_doorbell) return;

    static std::mutex lock;
    static sycl::queue *q = nullptr; /* never freed: must outlive any late caller */
    const std::lock_guard<std::mutex> guard(lock);
    try {
        if (q == nullptr)
            q = new sycl::queue(ishmemi_get_selected_sycl_device(),
                                sycl::property::queue::in_order());
        q->single_task([=]() { ishmem_quiet(); }).wait_and_throw();
    } catch (...) {
        /* Returning would claim completion of operations that may still be in flight */
        RAISE_ERROR_MSG("IBGDA: device quiet for a host quiet/barrier failed\n");
    }
}
#endif

void ishmem_fence()
{
    if constexpr (enable_error_checking) validate_init();
    ishmemi_request_t req;
    req.op = FENCE;
    req.type = NONE;

#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* IBGDA DD=1: all data ops use the direct NIC SQ — device_fence() doorbells
     * any pending WQEs to enforce NIC ordering.  No proxy WQEs exist in this mode.
     * DD=0 or IBGDA disabled: proxy handles all data, use proxy blocking fence. */
    if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
        ishmemi_ibgda_device_fence();
    } else {
        ishmemi_proxy_blocking_request(req);
    }
#else
    ishmemi_proxy_blocking_request(req);
#endif
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    ishmemi_ringcompletion_t comp;
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, &comp);
#endif
}

template void ishmemx_fence_work_group<sycl::group<1>>(const sycl::group<1> &grp);
template void ishmemx_fence_work_group<sycl::group<2>>(const sycl::group<2> &grp);
template void ishmemx_fence_work_group<sycl::group<3>>(const sycl::group<3> &grp);
template void ishmemx_fence_work_group<sycl::sub_group>(const sycl::sub_group &grp);
template <typename Group>
void ishmemx_fence_work_group(const Group &grp)
{
    if constexpr (enable_error_checking) validate_init();
    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
            if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
                ishmemi_ibgda_device_fence();
            } else
#endif
            {
                ishmemi_request_t req;
                req.op = FENCE;
                req.type = NONE;
                ishmemi_proxy_blocking_request(req);
            }
        }
        atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_fence_work_group not callable from host\n");
    }
}

#if defined(__SYCL_DEVICE_ONLY__) && ISHMEM_ENABLE_IBGDA_BUILD
/* Per-QP fence body, run by a single work-item.  Mirrors ishmem_fence: with
 * direct doorbells the WQEs live on the GPU-owned SQs, so doorbelling the one
 * QP (or, failing that, all of them) orders delivery.  Otherwise the data went
 * through the proxy, which must perform the fence. */
static inline void ishmemi_fence_qp_leader(int pe, unsigned int qp_id)
{
    if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
        if (!ishmemi_ibgda_device_fence_qp(pe, static_cast<uint32_t>(qp_id))) {
            ishmemi_ibgda_device_fence();
        }
    } else {
        ishmemi_request_t req;
        req.op = FENCE;
        req.type = NONE;
        ishmemi_proxy_blocking_request(req);
    }
}
#endif

/* Per-QP fence — doorbell only the specified QP's pending WQEs. Device-only. */
void ishmemx_fence_qp(int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) validate_init();
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    ishmemi_fence_qp_leader(pe, qp_id);
    atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#else
    /* No IBGDA: there are no per-QP doorbells to ring, so the QP-agnostic
     * fence is the correct, and only, ordering point. */
    (void) pe;
    (void) qp_id;
    ishmem_fence();
#endif
#else
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_fence_qp not callable from host\n");
#endif
}

/* clang-format off */
template void ishmemx_fence_work_group_qp<sycl::group<1>>(int, const sycl::group<1> &, unsigned int);
template void ishmemx_fence_work_group_qp<sycl::group<2>>(int, const sycl::group<2> &, unsigned int);
template void ishmemx_fence_work_group_qp<sycl::group<3>>(int, const sycl::group<3> &, unsigned int);
template void ishmemx_fence_work_group_qp<sycl::sub_group>(int, const sycl::sub_group &, unsigned int);
/* clang-format on */

template <typename Group>
void ishmemx_fence_work_group_qp(int pe, const Group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    sycl::group_barrier(grp);
    if (grp.leader()) ishmemi_fence_qp_leader(pe, qp_id);
    atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    sycl::group_barrier(grp);
#else
    /* No IBGDA: no per-QP doorbells, so this is the QP-agnostic work-group
     * fence. */
    (void) pe;
    (void) qp_id;
    ishmemx_fence_work_group(grp);
#endif
#else
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_fence_work_group_qp not callable from host\n");
#endif
}

void ishmemx_fence_subgroup_qp(int pe, const sycl::sub_group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    sycl::group_barrier(grp);
    if (grp.leader()) ishmemi_fence_qp_leader(pe, qp_id);
    atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    sycl::group_barrier(grp);
#else
    /* No IBGDA: no per-QP doorbells, so this is the QP-agnostic work-group
     * fence. */
    (void) pe;
    (void) qp_id;
    ishmemx_fence_work_group(grp);
#endif
#else
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_fence_subgroup_qp not callable from host\n");
#endif
}

void ishmem_quiet()
{
    if constexpr (enable_error_checking) validate_init();
    ishmemi_request_t req;
    req.op = QUIET;
    req.type = NONE;

#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* GPU-side CQ polling for direct doorbell WQEs (VRAM CQ mode).
     * In direct-doorbell mode (DD=1) this waits for all NIC completions on the
     * GPU.  In staged mode (DD=0) it returns quickly (no VRAM CQ) and the proxy
     * quiet below performs the actual drain + flush. */
    bool direct_done = ishmemi_ibgda_device_quiet();
    if (!direct_done) {
        /* DD=0 path: the ring-based sendwait is unreliable on Intel Xe2 dGPU
         * due to L3/LMEM coherence asymmetry (completions[] in VRAM are not
         * visible to GPU system-scope reads after L3 eviction).
         *
         * Use host-pinned quiet counters instead:
         *   quiet_request / quiet_done live in USM host memory — GPU accesses
         *   them via PCIe with no L3 caching, always coherent with host.
         *   The proxy poll loop detects request != done, drains all staged
         *   WQEs, calls native_flush, then sets done = request. */
        ishmemi_info_t *info = global_info;
        if (info != nullptr && info->quiet_request != nullptr && info->quiet_done != nullptr) {
            int *qreq = info->quiet_request;
            int *qdone = info->quiet_done;
            sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::generic_space>
                req_ref(*qreq);
            int my_seq = req_ref.fetch_add(1) + 1;
            /* UC load bypasses GPU L3 cache — required to see proxy's write */
            while (static_cast<int>(
                       ishmemi_ibgda_uc_load32(reinterpret_cast<const volatile void *>(qdone))) -
                       my_seq <
                   0)
                ;
        } else {
            ishmemi_proxy_blocking_request(req);
        }
    }
    /* PCIe posted-write visibility:
     *
     * DD=1 path (direct_done == true):
     *   device_quiet() already posts a DUMP WQE (MLX5 opcode 0x23) which causes
     *   the NIC to issue a PCIe READ from GPU VRAM.  When its CQE arrives, PCIe
     *   Transaction Ordering guarantees all prior NIC→VRAM DMA writes (incoming
     *   RDMA payload) are committed and visible to GPU loads.  No additional
     *   drain needed — just invalidate GPU caches for correctness.
     *
     * DD=0 path (direct_done == false):
     *   Proxy native_flush() polls host CQ — confirms all OUTGOING RDMA ops
     *   completed.  For INCOMING data: IB protocol guarantees RDMA WRITE data
     *   is placed at target VRAM before ACK (requester gets CQE only after
     *   responder ACKs).  So data is in VRAM by the time proxy quiet returns.
     *   GPU cache invalidation ensures subsequent loads see fresh VRAM data. */
    __builtin_IB_lsc_fence_global_untyped(LSC_FS_SYSTEM_ACQUIRE, LSC_FT_INVALIDATE);
    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    ishmemi_proxy_blocking_request(req);
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#endif
#else
    ishmemi_drain_ring();
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* For IBGDA DD=0: the GPU proxy ring sendwait is unreliable due to Intel
     * Xe2 dGPU L3/LMEM coherence asymmetry.  Drain staged WQEs and flush
     * native QPs directly from the host to guarantee RDMA completion. */
    extern int ishmemi_ibgda_host_quiet(void);
    ishmemi_ibgda_host_device_quiet();
    ishmemi_ibgda_host_quiet();
#endif
    ishmemi_ringcompletion_t comp;
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, &comp);
#endif
}

sycl::event ishmemx_quiet_on_queue(sycl::queue &q, const std::vector<sycl::event> &deps)
{
    if constexpr (enable_error_checking) validate_init();
    bool entry_already_exists = true;
    const std::lock_guard<std::mutex> lock(ishmemi_on_queue_events_map.map_mtx);
    auto iter = ishmemi_on_queue_events_map.get_entry_info(q, entry_already_exists);

    auto e = q.submit([&](sycl::handler &cgh) {
        set_cmd_grp_dependencies(cgh, entry_already_exists, iter->second->event, deps);
        cgh.single_task([=]() { ishmem_quiet(); });
    });
    iter->second->event = e;
    return e;
}

template void ishmemx_quiet_work_group<sycl::group<1>>(const sycl::group<1> &grp);
template void ishmemx_quiet_work_group<sycl::group<2>>(const sycl::group<2> &grp);
template void ishmemx_quiet_work_group<sycl::group<3>>(const sycl::group<3> &grp);
template void ishmemx_quiet_work_group<sycl::sub_group>(const sycl::sub_group &grp);
template <typename Group>
void ishmemx_quiet_work_group(const Group &grp)
{
    if constexpr (enable_error_checking) validate_init();
    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
            if (!ishmemi_ibgda_device_quiet()) {
                ishmemi_info_t *info = global_info;
                int *qreq = info->quiet_request;
                int *qdone = info->quiet_done;
                if (qreq != nullptr && qdone != nullptr) {
                    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                     sycl::access::address_space::generic_space>
                        req_ref(*qreq);
                    int my_seq = req_ref.fetch_add(1) + 1;
                    while (static_cast<int>(ishmemi_ibgda_uc_load32(
                               reinterpret_cast<const volatile void *>(qdone))) -
                               my_seq <
                           0)
                        ;
                } else {
                    ishmemi_request_t req;
                    req.op = QUIET;
                    req.type = NONE;
                    ishmemi_proxy_blocking_request(req);
                }
            }
#else
            ishmemi_request_t req;
            req.op = QUIET;
            req.type = NONE;

            ishmemi_proxy_blocking_request(req);
#endif
        }
        atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_quiet_work_group not callable from host\n");
    }
}

/* ================================================================
 *  Per-PE quiet — wait for completions targeting a single PE only.
 *  pe < 0 falls back to global quiet (all PEs).
 * ================================================================ */

void ishmemx_quiet_pe(int pe)
{
    if constexpr (enable_error_checking) validate_init();
    ishmemi_request_t req;
    req.op = QUIET_PE;
    req.type = NONE;
    req.dest_pe = pe;

#ifdef __SYCL_DEVICE_ONLY__
    /* When IBGDA quiesced the PE itself there is nothing left for the proxy to
     * drain, and the upcall would only add latency. */
    bool need_proxy = true;
#if ISHMEM_ENABLE_IBGDA_BUILD
    if (global_info->ibgda_enabled) {
        need_proxy = !ishmemi_ibgda_device_quiet_pe(pe);
    }
#endif
    if (need_proxy) {
        ishmemi_proxy_blocking_request(req);
    }
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    ishmemi_drain_ring();
    ishmemi_ringcompletion_t comp;
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, &comp);
#endif
}

sycl::event ishmemx_quiet_pe_on_queue(int pe, sycl::queue &q, const std::vector<sycl::event> &deps)
{
    if constexpr (enable_error_checking) validate_init();
    bool entry_already_exists = true;
    const std::lock_guard<std::mutex> lock(ishmemi_on_queue_events_map.map_mtx);
    auto iter = ishmemi_on_queue_events_map.get_entry_info(q, entry_already_exists);

    auto e = q.submit([&](sycl::handler &cgh) {
        set_cmd_grp_dependencies(cgh, entry_already_exists, iter->second->event, deps);
        cgh.single_task([=]() { ishmemx_quiet_pe(pe); });
    });
    iter->second->event = e;
    return e;
}

template void ishmemx_quiet_pe_work_group<sycl::group<1>>(int, const sycl::group<1> &);
template void ishmemx_quiet_pe_work_group<sycl::group<2>>(int, const sycl::group<2> &);
template void ishmemx_quiet_pe_work_group<sycl::group<3>>(int, const sycl::group<3> &);
template void ishmemx_quiet_pe_work_group<sycl::sub_group>(int, const sycl::sub_group &);
template <typename Group>
void ishmemx_quiet_pe_work_group(int pe, const Group &grp)
{
    if constexpr (enable_error_checking) validate_init();
    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
            if (!ishmemi_ibgda_device_quiet_pe(pe)) {
                ishmemi_request_t req;
                req.op = QUIET_PE;
                req.type = NONE;
                req.dest_pe = pe;
                ishmemi_proxy_blocking_request(req);
            }
#else
            ishmemi_request_t req;
            req.op = QUIET_PE;
            req.type = NONE;
            req.dest_pe = pe;
            ishmemi_proxy_blocking_request(req);
#endif
        }
        atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_quiet_pe_work_group not callable from host\n");
    }
}

/* ================================================================
 *  Per-QP quiet — drain a SINGLE QP.  Device-only: it is meant to be called
 *  from a kernel leader after posting NBI puts on (pe, qp_id) with force_db=false
 *  to guarantee those puts have landed on the peer before any later flag.
 * ================================================================ */
void ishmemx_quiet_qp(int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) validate_init();
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    if (!ishmemi_ibgda_device_quiet_qp(pe, qp_id)) {
        /* Single-QP drain unavailable (e.g. staged/proxy mode) → coarser quiet. */
        if (!ishmemi_ibgda_device_quiet_pe(pe)) {
            ishmemi_request_t req;
            req.op = QUIET_PE;
            req.type = NONE;
            req.dest_pe = pe;
            ishmemi_proxy_blocking_request(req);
        }
    }
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
#else
    /* No IBGDA: no single-QP drain exists, so per-PE quiet is the finest
     * granularity available. */
    (void) qp_id;
    ishmemx_quiet_pe(pe);
#endif
#else
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_quiet_qp not callable from host\n");
#endif
}

/* clang-format off */
template void ishmemx_quiet_work_group_qp<sycl::group<1>>(int, const sycl::group<1> &, unsigned int);
template void ishmemx_quiet_work_group_qp<sycl::group<2>>(int, const sycl::group<2> &, unsigned int);
template void ishmemx_quiet_work_group_qp<sycl::group<3>>(int, const sycl::group<3> &, unsigned int);
template void ishmemx_quiet_work_group_qp<sycl::sub_group>(int, const sycl::sub_group &, unsigned int);
/* clang-format on */

template <typename Group>
void ishmemx_quiet_work_group_qp(int pe, const Group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    sycl::group_barrier(grp);
    if (grp.leader()) {
        if (!ishmemi_ibgda_device_quiet_qp(pe, qp_id)) {
            if (!ishmemi_ibgda_device_quiet_pe(pe)) {
                ishmemi_request_t req;
                req.op = QUIET_PE;
                req.type = NONE;
                req.dest_pe = pe;
                ishmemi_proxy_blocking_request(req);
            }
        }
    }
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
    sycl::group_barrier(grp);
#else
    /* No IBGDA: no single-QP drain exists, so per-PE quiet is the finest
     * granularity available. */
    (void) qp_id;
    ishmemx_quiet_pe_work_group(pe, grp);
#endif
#else
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_quiet_work_group_qp not callable from host\n");
#endif
}

void ishmemx_quiet_subgroup_qp(int pe, const sycl::sub_group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    sycl::group_barrier(grp);
    if (grp.leader()) {
        if (!ishmemi_ibgda_device_quiet_qp(pe, qp_id)) {
            if (!ishmemi_ibgda_device_quiet_pe(pe)) {
                ishmemi_request_t req;
                req.op = QUIET_PE;
                req.type = NONE;
                req.dest_pe = pe;
                ishmemi_proxy_blocking_request(req);
            }
        }
    }
    atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
    sycl::group_barrier(grp);
#else
    /* No IBGDA: no single-QP drain exists, so per-PE quiet is the finest
     * granularity available. */
    (void) qp_id;
    ishmemx_quiet_pe_work_group(pe, grp);
#endif
#else
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_quiet_subgroup_qp not callable from host\n");
#endif
}

#endif  // ISHMEM_MEMORY_ORDERING_H
