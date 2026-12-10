/* Copyright (C) 2025-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "ishmem/err.h"
#include "ishmem/types.h"
#include "ishmem/util.h"
#include "proxy_impl.h"
#include "runtime.h"
#include "memory.h"
#include "on_queue.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"
#endif

#if ISHMEM_ENABLE_IBGDA_BUILD
/* Own PE with IBGDA: there is no data QP to the own PE.  The signal goes to the proxy,
 * which runs it through the NIC over the host loopback QP, like own-PE AMOs, so it
 * stays atomic with the peers' NIC updates of the word.  Blocking. */
static inline void ishmemi_ibgda_own_pe_signal(uint64_t *sig_addr, uint64_t signal, int sig_op)
{
    ishmemi_request_t req;
    req.dest_pe = global_info->my_pe;
    req.dst = sig_addr;
    req.op = (sig_op == ISHMEM_SIGNAL_SET) ? SIGNAL_SET : SIGNAL_ADD;
    req.type = UINT64;
    ishmemi_union_set_field_value<uint64_t, SIGNAL_SET>(req.value, signal);
    ishmemi_proxy_blocking_request(req);
}

/* Put-with-signal to the own PE: local copy, then the signal as above.  Only called from device
 * branches, so the host pass never emits it. */
[[maybe_unused]] static inline void ishmemi_ibgda_own_pe_put_signal(void *dest, const void *src,
                                                                    size_t nbytes,
                                                                    uint64_t *sig_addr,
                                                                    uint64_t signal, int sig_op)
{
    vec_copy_push(static_cast<uint8_t *>(dest), static_cast<const uint8_t *>(src), nbytes);
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    ishmemi_ibgda_own_pe_signal(sig_addr, signal, sig_op);
}
#endif

/* Put with signal */
template <typename T>
void ishmem_put_signal(T *dest, const T *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,
                       int sig_op, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                            sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER && info->device_atomics) {
            vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems);
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            if (sig_op == ISHMEM_SIGNAL_SET) {
                atomic_p.store(signal);
            } else {
                atomic_p += signal;
            }
            return;
        }

        /* GPU-direct IBGDA path: put data via RDMA WRITE + signal via RDMA atomic */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            /* Data put: blocking — must complete before issuing signal */
            while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                ;
            /* Signal: atomic SET or ADD on remote sig_addr (spin until ibuf slot available) */
            if (sig_op == ISHMEM_SIGNAL_SET) {
                while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                    ;
            } else {
                while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(sig_addr, signal, pe))
                    ;
            }
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy path (DD=0): data + signal via staged WQ */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            /* Data: emit PUT WQE to staged work queue */
            while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dest,
                                                         nbytes, pe))
                ;
            /* Signal: emit ATOMIC WQE (proxy flushes data before executing atomic) */
            uint32_t sig_producer = 0;
            uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET) ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                                                : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
            while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal, pe,
                                                            sig_producer))
                ;
            /* Wait for proxy to complete both data and signal */
            ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nelems * sizeof(T);
    req.sig_addr = sig_addr;
    req.sig_op = sig_op;
    req.signal = signal;
    req.op = PUT_SIGNAL;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

void ishmem_putmem_signal(void *dest, const void *src, size_t nelems, uint64_t *sig_addr,
                          uint64_t signal, int sig_op, int pe)
{
    size_t nbytes = nelems * sizeof(char);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                            sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER && info->device_atomics) {
            vec_copy_push(ISHMEMI_ADJUST_PTR(uint8_t, local_index, (uint8_t *) dest),
                          (uint8_t *) src, nelems);
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            if (sig_op == ISHMEM_SIGNAL_SET) {
                atomic_p.store(signal);
            } else {
                atomic_p += signal;
            }
            return;
        }

        /* GPU-direct IBGDA path: put data via RDMA WRITE + signal */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                ;
            if (sig_op == ISHMEM_SIGNAL_SET) {
                while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                    ;
            } else {
                while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(sig_addr, signal, pe))
                    ;
            }
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy path (DD=0): data + signal via staged WQ */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dest,
                                                         nbytes, pe))
                ;
            uint32_t sig_producer = 0;
            uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET) ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                                                : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
            while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal, pe,
                                                            sig_producer))
                ;
            ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nelems;
    req.sig_addr = sig_addr;
    req.sig_op = sig_op;
    req.signal = signal;
    req.op = PUT_SIGNAL;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

template <typename T>
sycl::event ishmemx_put_signal_on_queue(T *dest, const T *src, size_t nelems, uint64_t *sig_addr,
                                        uint64_t signal, int sig_op, int pe, sycl::queue &q,
                                        const std::vector<sycl::event> &deps)
{
    bool entry_already_exists = true;
    const std::lock_guard<std::mutex> lock(ishmemi_on_queue_events_map.map_mtx);
    auto iter = ishmemi_on_queue_events_map.get_entry_info(q, entry_already_exists);

    size_t nbytes = nelems * sizeof(T);
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    auto e = q.submit([&](sycl::handler &cgh) {
        set_cmd_grp_dependencies(cgh, entry_already_exists, iter->second->event, deps);
        ishmemi_info_t *info = ishmemi_mmap_gpu_info;
        if ((nelems != 0) && (local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER &&
            info->device_atomics) {
            size_t max_work_group_size = iter->second->max_work_group_size;
            size_t range_size = (nelems < max_work_group_size) ? nelems : max_work_group_size;
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(range_size), sycl::range<1>(range_size)),
                [=](sycl::nd_item<1> it) {
                    ishmemx_put_signal_work_group(dest, src, nelems, sig_addr, signal, sig_op, pe,
                                                  it.get_group());
                });
        } else {
            ishmemi_submit_on_queue<true>(
                [=]() { ishmem_put_signal(dest, src, nelems, sig_addr, signal, sig_op, pe); }, cgh);
        }
    });
    iter->second->event = e;
    return e;
}

sycl::event ishmemx_putmem_signal_on_queue(void *dest, const void *src, size_t nelems,
                                           uint64_t *sig_addr, uint64_t signal, int sig_op, int pe,
                                           sycl::queue &q, const std::vector<sycl::event> &deps)
{
    return ishmemx_put_signal_on_queue((uint8_t *) dest, (uint8_t *) src, nelems, sig_addr, signal,
                                       sig_op, pe, q, deps);
}

/* Put with signal (work-group) */
template <typename T, typename Group>
void ishmemx_put_signal_work_group(T *dest, const T *src, size_t nelems, uint64_t *sig_addr,
                                   uint64_t signal, int sig_op, int pe, const Group &grp)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        if (grp.leader())
            validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                                sizeof(uint64_t));
    }

    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            if (grp.leader())
                ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            sycl::group_barrier(grp);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER && info->device_atomics) {
            size_t my_nelems_work_item;
            size_t work_item_start_idx;
            ishmemi_work_item_calculate_offset(nelems, grp, my_nelems_work_item,
                                               work_item_start_idx);
            vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest + work_item_start_idx),
                          src + work_item_start_idx, my_nelems_work_item);
            sycl::group_barrier(grp); /* To make sure all copies are complete */
            if (grp.leader()) {
                uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
                sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    atomic_p(*p);
                if (sig_op == ISHMEM_SIGNAL_SET) {
                    atomic_p.store(signal);
                } else {
                    atomic_p += signal;
                }
            }
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
                    /* Work-group leaders may share a QP, so publish the signal
                     * through the ordered AMO path after the blocking data put. */
                    while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                        ;
                    if (sig_op == ISHMEM_SIGNAL_SET) {
                        while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(
                            sig_addr, signal, pe, true))
                            ;
                    }
                } else if (global_info->ibgda_enabled) {
                    /* CPU-assisted IBGDA proxy path (DD=0) */
                    while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                                 dest, nbytes, pe))
                        ;
                    uint32_t sig_producer = 0;
                    uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET)
                                              ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                              : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
                    while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal,
                                                                    pe, sig_producer))
                        ;
                    ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nelems * sizeof(T);
                    req.sig_addr = sig_addr;
                    req.sig_op = sig_op;
                    req.signal = signal;
                    req.op = PUT_SIGNAL;
                    req.type = UINT8;

                    ishmemi_proxy_blocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_put_signal_work_group not callable from host\n");
    }
}

/* clang-format off */
template void ishmemx_putmem_signal_work_group<sycl::group<1>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<1> &grp);
template void ishmemx_putmem_signal_work_group<sycl::group<2>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<2> &grp);
template void ishmemx_putmem_signal_work_group<sycl::group<3>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<3> &grp);
template void ishmemx_putmem_signal_work_group<sycl::sub_group>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::sub_group &grp);
/* clang-format on */

template <typename Group>
void ishmemx_putmem_signal_work_group(void *dest, const void *src, size_t nelems,
                                      uint64_t *sig_addr, uint64_t signal, int sig_op, int pe,
                                      const Group &grp)
{
    size_t nbytes = nelems * sizeof(char);

    if constexpr (enable_error_checking) {
        if (grp.leader())
            validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                                sizeof(uint64_t));
    }

    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            if (grp.leader())
                ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            sycl::group_barrier(grp);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER && info->device_atomics) {
            size_t my_nelems_work_item;
            size_t work_item_start_idx;
            ishmemi_work_item_calculate_offset(nelems, grp, my_nelems_work_item,
                                               work_item_start_idx);
            vec_copy_push(
                ISHMEMI_ADJUST_PTR(uint8_t, local_index, (uint8_t *) dest + work_item_start_idx),
                (uint8_t *) src + work_item_start_idx, my_nelems_work_item);
            sycl::group_barrier(grp); /* To make sure all copies are complete */
            if (grp.leader()) {
                uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
                sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    atomic_p(*p);
                if (sig_op == ISHMEM_SIGNAL_SET) {
                    atomic_p.store(signal);
                } else {
                    atomic_p += signal;
                }
            }
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
                    /* GPU-direct IBGDA path: blocking put + atomic signal */
                    while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                        ;
                    if (sig_op == ISHMEM_SIGNAL_SET) {
                        while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(
                            sig_addr, signal, pe, true))
                            ;
                    }
                } else if (global_info->ibgda_enabled) {
                    /* CPU-assisted IBGDA proxy path (DD=0) */
                    while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                                 dest, nbytes, pe))
                        ;
                    uint32_t sig_producer = 0;
                    uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET)
                                              ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                              : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
                    while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal,
                                                                    pe, sig_producer))
                        ;
                    ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nelems;
                    req.sig_addr = sig_addr;
                    req.op = PUT_SIGNAL;
                    req.type = UINT8;

                    req.sig_op = sig_op;
                    req.signal = signal;
                    ishmemi_proxy_blocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_putmem_signal_work_group not callable from host\n");
    }
}

/* clang-format off */
#define ISHMEMI_API_IMPL_PUT_SIGNAL(TYPENAME, TYPE)                                                                                                                                                                            \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                                                                                                                                                                                  \
    void ishmem_##TYPENAME##_put_signal(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe) { return ishmem_put_signal(dest, src, nelems, sig_addr, signal, sig_op, pe); }    \
    sycl::event ishmemx_##TYPENAME##_put_signal_on_queue(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, sycl::queue &q, const std::vector<sycl::event> &deps) {          \
        return ishmemx_put_signal_on_queue(dest, src, nelems, sig_addr, signal, sig_op, pe, q, deps);                                                                                                                          \
    }                                                                                                                                                                                                                          \
    template void ishmemx_##TYPENAME##_put_signal_work_group<sycl::group<1>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<1> &grp);                  \
    template void ishmemx_##TYPENAME##_put_signal_work_group<sycl::group<2>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<2> &grp);                  \
    template void ishmemx_##TYPENAME##_put_signal_work_group<sycl::group<3>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<3> &grp);                  \
    template void ishmemx_##TYPENAME##_put_signal_work_group<sycl::sub_group>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::sub_group &grp);                \
    template <typename Group> void ishmemx_##TYPENAME##_put_signal_work_group(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const Group &grp) { ishmemx_put_signal_work_group(dest, src, nelems, sig_addr, signal, sig_op, pe, grp); }

#define ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(SIZE, ELEMSIZE)                                                                                                                                                                                                                                   \
    void ishmem_put##SIZE##_signal(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe) { return ishmem_put_signal((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe); }  \
    sycl::event ishmemx_put##SIZE##_signal_on_queue(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, sycl::queue &q, const std::vector<sycl::event> &deps) {                                                                          \
        return ishmemx_put_signal_on_queue((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe, q, deps);                                                                                                                   \
    }                                                                                                                                                                                                                                                                                     \
    template void ishmemx_put##SIZE##_signal_work_group<sycl::group<1>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<1> &grp);                                                                                  \
    template void ishmemx_put##SIZE##_signal_work_group<sycl::group<2>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<2> &grp);                                                                                  \
    template void ishmemx_put##SIZE##_signal_work_group<sycl::group<3>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<3> &grp);                                                                                  \
    template void ishmemx_put##SIZE##_signal_work_group<sycl::sub_group>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::sub_group &grp);                                                                                \
    template <typename Group> void ishmemx_put##SIZE##_signal_work_group(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const Group &grp) { ishmemx_put_signal_work_group((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe, grp); }

#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_put_signal(TYPE *, const TYPE *, size_t, uint64_t *, uint64_t, int, int)
ISHMEMI_API_IMPL_PUT_SIGNAL(float, float)
ISHMEMI_API_IMPL_PUT_SIGNAL(double, double)
ISHMEMI_API_IMPL_PUT_SIGNAL(char, char)
ISHMEMI_API_IMPL_PUT_SIGNAL(schar, signed char)
ISHMEMI_API_IMPL_PUT_SIGNAL(short, short)
ISHMEMI_API_IMPL_PUT_SIGNAL(int, int)
ISHMEMI_API_IMPL_PUT_SIGNAL(long, long)
ISHMEMI_API_IMPL_PUT_SIGNAL(longlong, long long)
ISHMEMI_API_IMPL_PUT_SIGNAL(uchar, unsigned char)
ISHMEMI_API_IMPL_PUT_SIGNAL(ushort, unsigned short)
ISHMEMI_API_IMPL_PUT_SIGNAL(uint, unsigned int)
ISHMEMI_API_IMPL_PUT_SIGNAL(ulong, unsigned long)
ISHMEMI_API_IMPL_PUT_SIGNAL(ulonglong, unsigned long long)
ISHMEMI_API_IMPL_PUT_SIGNAL(int8, int8_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(int16, int16_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(int32, int32_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(int64, int64_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(uint8, uint8_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(uint16, uint16_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(uint32, uint32_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(uint64, uint64_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(size, size_t)
ISHMEMI_API_IMPL_PUT_SIGNAL(ptrdiff, ptrdiff_t)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(8, 8)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(16, 16)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(32, 32)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(64, 64)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL(128, 64)
#undef ISHMEM_INSTANTIATE_TYPE
/* clang-format on */

/* Non-blocking Put with signal */
template <typename T>
void ishmem_put_signal_nbi(T *dest, const T *src, size_t nelems, uint64_t *sig_addr,
                           uint64_t signal, int sig_op, int pe)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                            sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER && info->device_atomics) {
            vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest), src, nelems);
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            if (sig_op == ISHMEM_SIGNAL_SET) {
                atomic_p.store(signal);
            } else {
                atomic_p += signal;
            }
            return;
        }

        /* GPU-direct IBGDA NBI path: use blocking put to ensure doorbell/commit
         * before AMO; NBI semantic is preserved at kernel-submission level. */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                ;
            if (sig_op == ISHMEM_SIGNAL_SET) {
                while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                    ;
            } else {
                while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(sig_addr, signal, pe))
                    ;
            }
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy NBI path (DD=0): emit to staged WQ, no wait */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dest,
                                                         nbytes, pe))
                ;
            uint32_t sig_producer = 0;
            uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET) ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                                                : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
            while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal, pe,
                                                            sig_producer))
                ;
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nelems * sizeof(T);
    req.sig_addr = sig_addr;
    req.sig_op = sig_op;
    req.signal = signal;
    req.op = PUT_SIGNAL_NBI;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_nonblocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

void ishmem_putmem_signal_nbi(void *dest, const void *src, size_t nelems, uint64_t *sig_addr,
                              uint64_t signal, int sig_op, int pe)
{
    size_t nbytes = nelems * sizeof(char);

    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                            sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_CUTOVER && info->device_atomics) {
            vec_copy_push(ISHMEMI_ADJUST_PTR(uint8_t, local_index, (uint8_t *) dest),
                          (uint8_t *) src, nelems);
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            if (sig_op == ISHMEM_SIGNAL_SET) {
                atomic_p.store(signal);
            } else {
                atomic_p += signal;
            }
            return;
        }

        /* GPU-direct IBGDA NBI path: use blocking put to ensure doorbell/commit
         * before AMO; NBI semantic is preserved at kernel-submission level. */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                ;
            if (sig_op == ISHMEM_SIGNAL_SET) {
                while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                    ;
            } else {
                while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(sig_addr, signal, pe))
                    ;
            }
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy NBI path (DD=0): emit to staged WQ, no wait */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src, dest,
                                                         nbytes, pe))
                ;
            uint32_t sig_producer = 0;
            uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET) ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                                                : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
            while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal, pe,
                                                            sig_producer))
                ;
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.src = src;
    req.dst = dest;
    req.nelems = nelems;
    req.sig_addr = sig_addr;
    req.sig_op = sig_op;
    req.signal = signal;
    req.op = PUT_SIGNAL_NBI;
    req.type = UINT8;

#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_proxy_nonblocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

template <typename T>
sycl::event ishmemx_put_signal_nbi_on_queue(T *dest, const T *src, size_t nelems,
                                            uint64_t *sig_addr, uint64_t signal, int sig_op, int pe,
                                            sycl::queue &q, const std::vector<sycl::event> &deps)
{
    bool entry_already_exists = true;
    const std::lock_guard<std::mutex> lock(ishmemi_on_queue_events_map.map_mtx);
    auto iter = ishmemi_on_queue_events_map.get_entry_info(q, entry_already_exists);

    size_t nbytes = nelems * sizeof(T);
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

    auto e = q.submit([&](sycl::handler &cgh) {
        set_cmd_grp_dependencies(cgh, entry_already_exists, iter->second->event, deps);
        ishmemi_info_t *info = ishmemi_mmap_gpu_info;
        if ((nelems != 0) && (local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER &&
            info->device_atomics) {
            size_t max_work_group_size = iter->second->max_work_group_size;
            size_t range_size = (nelems < max_work_group_size) ? nelems : max_work_group_size;
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(range_size), sycl::range<1>(range_size)),
                [=](sycl::nd_item<1> it) {
                    ishmemx_put_signal_nbi_work_group(dest, src, nelems, sig_addr, signal, sig_op,
                                                      pe, it.get_group());
                });
        } else {
            ishmemi_submit_on_queue<true>(
                [=]() { ishmem_put_signal_nbi(dest, src, nelems, sig_addr, signal, sig_op, pe); },
                cgh);
        }
    });
    iter->second->event = e;
    return e;
}

sycl::event ishmemx_putmem_signal_nbi_on_queue(void *dest, const void *src, size_t nelems,
                                               uint64_t *sig_addr, uint64_t signal, int sig_op,
                                               int pe, sycl::queue &q,
                                               const std::vector<sycl::event> &deps)
{
    return ishmemx_put_signal_nbi_on_queue((uint8_t *) dest, (uint8_t *) src, nelems, sig_addr,
                                           signal, sig_op, pe, q, deps);
}

/* Non-blocking Put with signal (work-group) */
template <typename T, typename Group>
void ishmemx_put_signal_nbi_work_group(T *dest, const T *src, size_t nelems, uint64_t *sig_addr,
                                       uint64_t signal, int sig_op, int pe, const Group &grp)
{
    size_t nbytes = nelems * sizeof(T);

    if constexpr (enable_error_checking) {
        if (grp.leader())
            validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                                sizeof(uint64_t));
    }

    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            if (grp.leader())
                ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            sycl::group_barrier(grp);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER && info->device_atomics) {
            size_t my_nelems_work_item;
            size_t work_item_start_idx;
            ishmemi_work_item_calculate_offset(nelems, grp, my_nelems_work_item,
                                               work_item_start_idx);
            vec_copy_push(ISHMEMI_ADJUST_PTR(T, local_index, dest + work_item_start_idx),
                          src + work_item_start_idx, my_nelems_work_item);
            sycl::group_barrier(grp); /* To make sure all copies are complete */
            if (grp.leader()) {
                uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
                sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    atomic_p(*p);
                if (sig_op == ISHMEM_SIGNAL_SET) {
                    atomic_p.store(signal);
                } else {
                    atomic_p += signal;
                }
            }
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
                    /* GPU-direct IBGDA NBI path: blocking put + AMO */
                    while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                        ;
                    if (sig_op == ISHMEM_SIGNAL_SET) {
                        while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(
                            sig_addr, signal, pe, true))
                            ;
                    }
                } else if (global_info->ibgda_enabled) {
                    /* CPU-assisted IBGDA proxy NBI path (DD=0) */
                    while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                                 dest, nbytes, pe))
                        ;
                    uint32_t sig_producer = 0;
                    uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET)
                                              ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                              : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
                    while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal,
                                                                    pe, sig_producer))
                        ;
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nelems * sizeof(T);
                    req.op = PUT_SIGNAL_NBI;
                    req.type = UINT8;

                    req.sig_op = sig_op;
                    req.signal = signal;

                    ishmemi_proxy_nonblocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_put_signal_nbi_work_group not callable from host\n");
    }
}

/* clang-format off */
template void ishmemx_putmem_signal_nbi_work_group<sycl::group<1>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<1> &grp);
template void ishmemx_putmem_signal_nbi_work_group<sycl::group<2>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<2> &grp);
template void ishmemx_putmem_signal_nbi_work_group<sycl::group<3>>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::group<3> &grp);
template void ishmemx_putmem_signal_nbi_work_group<sycl::sub_group>(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const sycl::sub_group &grp);
/* clang-format on */

template <typename Group>
void ishmemx_putmem_signal_nbi_work_group(void *dest, const void *src, size_t nelems,
                                          uint64_t *sig_addr, uint64_t signal, int sig_op, int pe,
                                          const Group &grp)
{
    size_t nbytes = nelems * sizeof(char);

    if constexpr (enable_error_checking) {
        if (grp.leader())
            validate_parameters(pe, (void *) dest, (void *) src, (void *) sig_addr, nbytes,
                                sizeof(uint64_t));
    }

    if constexpr (ishmemi_is_device) {
        sycl::group_barrier(grp);
        uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            if (grp.leader())
                ishmemi_ibgda_own_pe_put_signal(dest, src, nbytes, sig_addr, signal, sig_op);
            sycl::group_barrier(grp);
            return;
        }
#endif
        if ((local_index != 0) && !ISHMEM_RMA_GROUP_CUTOVER && info->device_atomics) {
            size_t my_nelems_work_item;
            size_t work_item_start_idx;
            ishmemi_work_item_calculate_offset(nelems, grp, my_nelems_work_item,
                                               work_item_start_idx);
            vec_copy_push(
                ISHMEMI_ADJUST_PTR(uint8_t, local_index, (uint8_t *) dest + work_item_start_idx),
                (uint8_t *) src + work_item_start_idx, my_nelems_work_item);
            sycl::group_barrier(grp); /* To make sure all copies are complete */
            if (grp.leader()) {
                uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
                sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    atomic_p(*p);
                if (sig_op == ISHMEM_SIGNAL_SET) {
                    atomic_p.store(signal);
                } else {
                    atomic_p += signal;
                }
            }
        } else {
            if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
                if (global_info->ibgda_enabled && global_info->ibgda_direct_doorbell) {
                    /* GPU-direct IBGDA NBI path: blocking put + AMO */
                    while (!ishmemi_ibgda_device_post_put(src, dest, nbytes, pe))
                        ;
                    if (sig_op == ISHMEM_SIGNAL_SET) {
                        while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, signal, pe))
                            ;
                    } else {
                        while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(
                            sig_addr, signal, pe, true))
                            ;
                    }
                } else if (global_info->ibgda_enabled) {
                    /* CPU-assisted IBGDA proxy NBI path (DD=0) */
                    while (!ishmemi_ibgda_device_emit_staged_wqe(ISHMEMI_IBGDA_WQE_OP_PUT, src,
                                                                 dest, nbytes, pe))
                        ;
                    uint32_t sig_producer = 0;
                    uint32_t sig_opcode = (sig_op == ISHMEM_SIGNAL_SET)
                                              ? ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET
                                              : ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD;
                    while (!ishmemi_ibgda_device_emit_staged_atomic(sig_opcode, sig_addr, signal,
                                                                    pe, sig_producer))
                        ;
                } else
#endif
                {
                    ishmemi_request_t req;
                    req.dest_pe = pe;
                    req.src = src;
                    req.dst = dest;
                    req.nelems = nelems;
                    req.op = PUT_SIGNAL_NBI;
                    req.type = UINT8;

                    req.sig_op = sig_op;
                    req.signal = signal;

                    ishmemi_proxy_nonblocking_request(req);
                }
            }
        }
        sycl::group_barrier(grp);
    } else {
        RAISE_ERROR_MSG("ishmemx_putmem_signal_nbi_work_group not callable from host\n");
    }
}

/* clang-format off */
#define ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(TYPENAME, TYPE)                                                                                                                                                                                \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                                                                                                                                                                                          \
    void ishmem_##TYPENAME##_put_signal_nbi(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe) { return ishmem_put_signal_nbi(dest, src, nelems, sig_addr, signal, sig_op, pe); }    \
    sycl::event ishmemx_##TYPENAME##_put_signal_nbi_on_queue(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, sycl::queue &q, const std::vector<sycl::event> &deps) {              \
        return ishmemx_put_signal_nbi_on_queue(dest, src, nelems, sig_addr, signal, sig_op, pe, q, deps);                                                                                                                              \
    }                                                                                                                                                                                                                                  \
    template void ishmemx_##TYPENAME##_put_signal_nbi_work_group<sycl::group<1>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<1> &grp);                      \
    template void ishmemx_##TYPENAME##_put_signal_nbi_work_group<sycl::group<2>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<2> &grp);                      \
    template void ishmemx_##TYPENAME##_put_signal_nbi_work_group<sycl::group<3>>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<3> &grp);                      \
    template void ishmemx_##TYPENAME##_put_signal_nbi_work_group<sycl::sub_group>(TYPE * dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::sub_group &grp);                    \
    template <typename Group> void ishmemx_##TYPENAME##_put_signal_nbi_work_group(TYPE *dest, const TYPE *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const Group &grp) { ishmemx_put_signal_nbi_work_group(dest, src, nelems, sig_addr, signal, sig_op, pe, grp); }

#define ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(SIZE, ELEMSIZE)                                                                                                                                                                                                                                       \
    void ishmem_put##SIZE##_signal_nbi(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe) { return ishmem_put_signal_nbi((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe); }  \
    sycl::event ishmemx_put##SIZE##_signal_nbi_on_queue(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, sycl::queue &q, const std::vector<sycl::event> &deps) {                                                                              \
        return ishmemx_put_signal_nbi_on_queue((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe, q, deps);                                                                                                                       \
    }                                                                                                                                                                                                                                                                                             \
    template void ishmemx_put##SIZE##_signal_nbi_work_group<sycl::group<1>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<1> &grp);                                                                                      \
    template void ishmemx_put##SIZE##_signal_nbi_work_group<sycl::group<2>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<2> &grp);                                                                                      \
    template void ishmemx_put##SIZE##_signal_nbi_work_group<sycl::group<3>>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::group<3> &grp);                                                                                      \
    template void ishmemx_put##SIZE##_signal_nbi_work_group<sycl::sub_group>(void * dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal,int sig_op, int pe, const sycl::sub_group &grp);                                                                                    \
    template <typename Group> void ishmemx_put##SIZE##_signal_nbi_work_group(void *dest, const void *src, size_t nelems, uint64_t *sig_addr, uint64_t signal, int sig_op, int pe, const Group &grp) { ishmemx_put_signal_nbi_work_group((uint##ELEMSIZE##_t *) dest, (uint##ELEMSIZE##_t *) src, nelems * (SIZE / ELEMSIZE), sig_addr, signal, sig_op, pe, grp); }

#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_put_signal_nbi(TYPE *, const TYPE *, size_t, uint64_t *, uint64_t, int, int)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(float, float)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(double, double)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(char, char)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(schar, signed char)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(short, short)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(int, int)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(long, long)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(longlong, long long)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uchar, unsigned char)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(ushort, unsigned short)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uint, unsigned int)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(ulong, unsigned long)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(ulonglong, unsigned long long)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(int8, int8_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(int16, int16_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(int32, int32_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(int64, int64_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uint8, uint8_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uint16, uint16_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uint32, uint32_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(uint64, uint64_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(size, size_t)
ISHMEMI_API_IMPL_PUT_SIGNAL_NBI(ptrdiff, ptrdiff_t)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(8, 8)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(16, 16)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(32, 32)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(64, 64)
ISHMEMI_API_IMPL_PUTSIZE_SIGNAL_NBI(128, 64)
#undef ISHMEM_INSTANTIATE_TYPE
/* clang-format on */

/* Signal fetch */
uint64_t ishmem_signal_fetch(uint64_t *sig_addr)
{
    uint64_t ret = static_cast<uint64_t>(0);

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* On-device: signal_fetch reads the CALLING PE's own sig_addr (always local).
     * No remote operation needed — direct atomic load is always valid, and with
     * IBGDA the proxy AMO_FETCH upcall used below may not be available.
     *
     * Local, but written by a remote PE, so on the GPUs that do not invalidate L3
     * for such writes the cached load returns a stale signal value. */
    if constexpr (ishmemi_is_device) {
        if (global_info->use_uc_sync) return ishmemi_uc_load(sig_addr);
        sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            atomic_sig(*sig_addr);
        ret = atomic_sig.load();
        return ret;
    }
#else
    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (info->only_intra_node && info->device_atomics) {
            /* See the comment above: a peer PE's IPC write may not be visible
             * through L3 on this GPU. */
            if (info->use_uc_sync) return ishmemi_uc_load(sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_sig(*sig_addr);
            ret = atomic_sig.load();
            return ret;
        }
    }
#endif

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = ishmem_my_pe();
    req.src = (void *) sig_addr;
    req.op = AMO_FETCH;
    req.type = UINT64;

#if __SYCL_DEVICE_ONLY__
    ret = ishmemi_proxy_blocking_request_return<uint64_t, AMO_FETCH>(req);
#else
    ishmemi_ringcompletion_t comp;
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, &comp);
    ret = ishmemi_union_get_field_value<uint64_t, AMO_FETCH>(comp.completion.ret);
#endif
    return ret;
}

/* Signal set */
void ishmemx_signal_set(uint64_t *sig_addr, uint64_t val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) sig_addr, sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_signal(sig_addr, val, ISHMEM_SIGNAL_SET);
            return;
        }
#endif
        if (local_index != 0 && info->only_intra_node && info->device_atomics) {
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            atomic_p = val;
            return;
        }

        /* GPU-direct IBGDA path: atomic SET on remote sig_addr */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, val, pe))
                ;
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy path (DD=0): signal SET via staged WQ */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            uint32_t sig_producer = 0;
            while (!ishmemi_ibgda_device_emit_staged_atomic(ISHMEMI_IBGDA_WQE_OP_ATOMIC_SET,
                                                            sig_addr, val, pe, sig_producer))
                ;
            ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = sig_addr;
    req.op = SIGNAL_SET;
    req.type = ishmemi_union_get_base_type<uint64_t, SIGNAL_SET>();

    ishmemi_union_set_field_value<uint64_t, SIGNAL_SET>(req.value, val);

#if __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* Non-blocking signal set (fire-and-forget).
 * Same WQE as signal_set but skips ordered commit spin and CQ poll.
 * Must be followed by a blocking operation on the same QP to ensure delivery. */
void ishmemx_signal_set_nbi(uint64_t *sig_addr, uint64_t val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) sig_addr, sizeof(uint64_t));
    }

#if ISHMEM_ENABLE_IBGDA_BUILD
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_signal(sig_addr, val, ISHMEM_SIGNAL_SET);
            return;
        }
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_post_signal_set_inline(sig_addr, val, pe))
                ;
            return;
        }
    }
#endif

    /* Fallback to blocking version */
    ishmemx_signal_set(sig_addr, val, pe);
}

/* Signal add */
void ishmemx_signal_add(uint64_t *sig_addr, uint64_t val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) sig_addr, sizeof(uint64_t));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
    /* Node-local, on-device implementation */
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (pe == info->my_pe && info->ibgda_own_pe_amo_via_proxy) {
            ishmemi_ibgda_own_pe_signal(sig_addr, val, ISHMEM_SIGNAL_ADD);
            return;
        }
#endif
        if (local_index != 0 && info->only_intra_node && info->device_atomics) {
            uint64_t *p = ISHMEMI_ADJUST_PTR(uint64_t, local_index, sig_addr);
            sycl::atomic_ref<uint64_t, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);
            atomic_p += val;
            return;
        }

        /* GPU-direct IBGDA path: atomic ADD on remote sig_addr */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled && info->ibgda_direct_doorbell) {
            while (!ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_ADD>(sig_addr, val, pe))
                ;
            return;
        }
#endif

        /* CPU-assisted IBGDA proxy path (DD=0): signal ADD via staged WQ */
#if ISHMEM_ENABLE_IBGDA_BUILD
        if (info->ibgda_enabled) {
            uint32_t sig_producer = 0;
            while (!ishmemi_ibgda_device_emit_staged_atomic(ISHMEMI_IBGDA_WQE_OP_ATOMIC_ADD,
                                                            sig_addr, val, pe, sig_producer))
                ;
            ishmemi_ibgda_device_wait_staged_head(pe, sig_producer);
            return;
        }
#endif
    }

    /* Otherwise */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = sig_addr;
    req.op = SIGNAL_ADD;
    req.type = ishmemi_union_get_base_type<uint64_t, SIGNAL_ADD>();

    ishmemi_union_set_field_value<uint64_t, SIGNAL_ADD>(req.value, val);

#if __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

/* QP-pinned PUT + SIGNAL: data and signal on the same QP for ordering. */
void ishmemx_putmem_signal_qp(void *dest, const void *src, size_t nelems, uint64_t *sig_addr,
                              uint64_t signal, int sig_op, int pe, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    ishmemi_info_t *info = global_info;
    /* No QP to the own PE: putmem_signal handles it */
    if (info->ibgda_enabled && info->ibgda_direct_doorbell && pe != info->my_pe) {
        while (!ishmemi_ibgda_device_post_put_signal_qp(src, dest, nelems, sig_addr, signal, sig_op,
                                                        pe, qp_id))
            ;
        return;
    }
#else
    /* No IBGDA: there is no QP to pin the signal to, so the QP-agnostic
     * put_signal already provides the required data-before-signal ordering. */
    (void) qp_id;
#endif
    /* Fallback: standard put_signal (QP-agnostic). */
    ishmem_putmem_signal(dest, src, nelems, sig_addr, signal, sig_op, pe);
#else
    (void) dest;
    (void) src;
    (void) nelems;
    (void) sig_addr;
    (void) signal;
    (void) sig_op;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_putmem_signal_qp is not callable from host\n");
#endif
}

/* clang-format off */
template void ishmemx_putmem_signal_work_group_qp<sycl::group<1>>(void *, const void *, size_t, uint64_t *, uint64_t, int, int, const sycl::group<1> &, unsigned int);
template void ishmemx_putmem_signal_work_group_qp<sycl::group<2>>(void *, const void *, size_t, uint64_t *, uint64_t, int, int, const sycl::group<2> &, unsigned int);
template void ishmemx_putmem_signal_work_group_qp<sycl::group<3>>(void *, const void *, size_t, uint64_t *, uint64_t, int, int, const sycl::group<3> &, unsigned int);
template void ishmemx_putmem_signal_work_group_qp<sycl::sub_group>(void *, const void *, size_t, uint64_t *, uint64_t, int, int, const sycl::sub_group &, unsigned int);
/* clang-format on */

template <typename Group>
void ishmemx_putmem_signal_work_group_qp(void *dest, const void *src, size_t nelems,
                                         uint64_t *sig_addr, uint64_t signal, int sig_op, int pe,
                                         const Group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::group_barrier(grp);
    if (grp.leader()) {
#if ISHMEM_ENABLE_IBGDA_BUILD
        ishmemi_info_t *info = global_info;
        /* No QP to the own PE: putmem_signal handles it */
        if (info->ibgda_enabled && info->ibgda_direct_doorbell && pe != info->my_pe) {
            while (!ishmemi_ibgda_device_post_put_signal_qp(src, dest, nelems, sig_addr, signal,
                                                            sig_op, pe, qp_id))
                ;
        } else
#else
        /* No IBGDA: fall through to the QP-agnostic put_signal. */
        (void) qp_id;
#endif
        {
            ishmem_putmem_signal(dest, src, nelems, sig_addr, signal, sig_op, pe);
        }
    }
    sycl::group_barrier(grp);
#else
    (void) dest;
    (void) src;
    (void) nelems;
    (void) sig_addr;
    (void) signal;
    (void) sig_op;
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_putmem_signal_work_group_qp is not callable from host\n");
#endif
}
