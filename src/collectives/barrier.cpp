/* Copyright (C) 2025-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "ishmem/err.h"
#include "proxy_impl.h"
#include "collectives.h"
#include "sync_impl.h"
#include "runtime.h"
#include "on_queue.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"
#endif

void ishmem_barrier_all()
{
    ishmemi_request_t req;
    req.type = NONE;
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_info_t *info = global_info;

    /* shmem_barrier_all is defined as quiet + sync, so decide up front whether
     * this configuration still owes a quiet:
     *
     *  - only_intra_node with a non-blocking request outstanding at the proxy:
     *    required.  The fast path below is pure GPU work and never reaches the
     *    host proxy, so nothing else flushes operations the proxy still owns.  A
     *    fetching AMO NBI is the visible case: the proxy issues
     *    MPI_Fetch_and_op and the result does not land in the caller's fetch
     *    buffer until Win_flush_all, which only happens inside a proxy
     *    quiet/fence/barrier handler.  ishmemi_proxy_flush_owed() tells us
     *    whether any such request exists; when it does not -- device atomics on
     *    with IPC available, so every op is served on the GPU -- the barrier
     *    stays GPU-only, which is worth the check (measured on Arc Pro B60:
     *    4.0 us for the sync alone against 6.6 us once a proxy quiet is added).
     *  - ibgda_enabled: required.  In DD=1 mode ishmem_putmem_nbi defers the
     *    doorbell to quiet(); without this the proxy BARRIER handler (which
     *    only drains the staged WQ) would complete MPI_Barrier while the NIC
     *    has never processed the GPU-posted WQEs, losing remote data.
     *    ishmem_quiet() covers both DD=1 (GPU CQ poll) and DD=0 (host-pinned
     *    counter / proxy drain).
     *  - otherwise: not needed.  The BARRIER request below lands in the proxy,
     *    whose barrier_impl already does Win_flush_all before MPI_Barrier. */
    bool need_quiet = info->only_intra_node && ishmemi_proxy_flush_owed(info);
#if ISHMEM_ENABLE_IBGDA_BUILD
    need_quiet = need_quiet || info->ibgda_enabled;
#endif
    if (need_quiet) ishmem_quiet();

    if (info->only_intra_node) {
        ishmemi_team_sync(ISHMEM_TEAM_WORLD);
    } else {
        req.op = BARRIER;
        ishmemi_proxy_blocking_request(req);
    }
#else
    req.op = BARRIER;
    ishmemi_drain_ring();
#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Barrier = quiet + sync: complete device-initiated operations first, as ishmem_quiet does */
    extern void ishmemi_ibgda_host_device_quiet(void);
    extern int ishmemi_ibgda_host_quiet(void);
    ishmemi_ibgda_host_device_quiet();
    ishmemi_ibgda_host_quiet();
#endif
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

sycl::event ishmemx_barrier_all_on_queue(sycl::queue &q, const std::vector<sycl::event> &deps)
{
    bool entry_already_exists = true;
    const std::lock_guard<std::mutex> lock(ishmemi_on_queue_events_map.map_mtx);
    auto iter = ishmemi_on_queue_events_map.get_entry_info(q, entry_already_exists);

    auto e = q.submit([&](sycl::handler &cgh) {
        set_cmd_grp_dependencies(cgh, entry_already_exists, iter->second->event, deps);
        ishmemi_submit_on_queue<false>([=]() { ishmem_barrier_all(); }, cgh);
    });
    iter->second->event = e;
    return e;
}

template void ishmemx_barrier_all_work_group<sycl::group<1>>(const sycl::group<1> &grp);
template void ishmemx_barrier_all_work_group<sycl::group<2>>(const sycl::group<2> &grp);
template void ishmemx_barrier_all_work_group<sycl::group<3>>(const sycl::group<3> &grp);
template void ishmemx_barrier_all_work_group<sycl::sub_group>(const sycl::sub_group &grp);
template <typename Group>
void ishmemx_barrier_all_work_group(const Group &grp)
{
    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        if (grp.leader()) ishmem_barrier_all();
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_barrier_all_work_group not callable from host\n");
    }
}

void ishmemx_barrier_all_subgroup(const sycl::sub_group &grp)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::group_barrier(grp);
    if (grp.leader()) ishmem_barrier_all();
    sycl::group_barrier(grp);
#else
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_barrier_all_subgroup not callable from host\n");
#endif
}

/* Team barrier: quiet + team sync. */
template void ishmemx_barrier_work_group<sycl::group<1>>(ishmem_team_t, const sycl::group<1> &);
template void ishmemx_barrier_work_group<sycl::group<2>>(ishmem_team_t, const sycl::group<2> &);
template void ishmemx_barrier_work_group<sycl::group<3>>(ishmem_team_t, const sycl::group<3> &);
template void ishmemx_barrier_work_group<sycl::sub_group>(ishmem_team_t, const sycl::sub_group &);
template <typename Group>
void ishmemx_barrier_work_group(ishmem_team_t team, const Group &grp)
{
    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        if (grp.leader()) {
            ishmem_quiet();
            ishmemi_team_sync(team);
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_barrier_work_group not callable from host\n");
    }
}

void ishmemx_barrier_subgroup(ishmem_team_t team, const sycl::sub_group &grp)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::group_barrier(grp);
    if (grp.leader()) {
        ishmem_quiet();
        ishmemi_team_sync(team);
    }
    sycl::group_barrier(grp);
#else
    (void) team;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_barrier_subgroup not callable from host\n");
#endif
}
