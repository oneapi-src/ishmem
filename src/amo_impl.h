/* Copyright (C) 2025-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM_AMO_IMPL_H
#define ISHMEM_AMO_IMPL_H

#include "ishmem/err.h"
#include "ishmem/types.h"
#include "proxy_impl.h"
#include "runtime.h"
#include "memory.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"
#endif

/* Generator for bitwise datatypes */
#define ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API)                                            \
    ISHMEMI_API(uint, unsigned int)                                                                \
    ISHMEMI_API(ulong, unsigned long)                                                              \
    ISHMEMI_API(ulonglong, unsigned long long)                                                     \
    ISHMEMI_API(int32, int32_t)                                                                    \
    ISHMEMI_API(int64, int64_t)                                                                    \
    ISHMEMI_API(uint32, uint32_t)                                                                  \
    ISHMEMI_API(uint64, uint64_t)

/* Generator for standard datatypes */
#define ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API)                                            \
    ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API)                                                \
    ISHMEMI_API(int, int)                                                                          \
    ISHMEMI_API(long, long)                                                                        \
    ISHMEMI_API(longlong, long long)                                                               \
    ISHMEMI_API(size, size_t)                                                                      \
    ISHMEMI_API(ptrdiff, ptrdiff_t)

/* Generator for extended datatypes */
#define ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API)                                            \
    ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API)                                                \
    ISHMEMI_API(float, float)                                                                      \
    ISHMEMI_API(double, double)

/* Blocking fetching AMO through the proxy */
template <typename T, ishmemi_op_t OP>
static inline T amo_proxy_return(T *dest, T cond, T val, int pe)
{
    T ret = static_cast<T>(0);
    ishmemi_request_t req;
    req.dest_pe = pe;
    if constexpr (OP == AMO_FETCH) {
        req.src = dest;
    } else {
        req.dst = dest;
    }
    req.op = OP;
    req.type = ishmemi_union_get_base_type<T, OP>();

    if constexpr (OP != AMO_FETCH && OP != AMO_FETCH_INC) {
        ishmemi_union_set_field_value<T, OP>(req.value, val);
    }
    if constexpr (OP == AMO_COMPARE_SWAP) {
        ishmemi_union_set_field_value<T, OP>(req.cond, cond);
    }

#if __SYCL_DEVICE_ONLY__
    ret = ishmemi_proxy_blocking_request_return<T, OP>(req);
#else
    ishmemi_ringcompletion_t comp;
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, &comp);
    ret = ishmemi_union_get_field_value<T, OP>(comp.completion.ret);
#endif

    return ret;
}

/* Blocking non-fetching AMO through the proxy */
template <typename T, ishmemi_op_t OP>
static inline void amo_proxy(T *dest, T val, int pe)
{
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = dest;
    req.op = OP;
    req.type = ishmemi_union_get_base_type<T, OP>();

    ishmemi_union_set_field_value<T, OP>(req.value, val);

#if __SYCL_DEVICE_ONLY__
    ishmemi_proxy_blocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

#if ISHMEM_ENABLE_IBGDA_BUILD
/* The blocking fetching AMO matching a non-blocking one */
template <ishmemi_op_t OP>
constexpr ishmemi_op_t amo_blocking_op()
{
    if constexpr (OP == AMO_FETCH_NBI) return AMO_FETCH;
    else if constexpr (OP == AMO_COMPARE_SWAP_NBI) return AMO_COMPARE_SWAP;
    else if constexpr (OP == AMO_SWAP_NBI) return AMO_SWAP;
    else if constexpr (OP == AMO_FETCH_INC_NBI) return AMO_FETCH_INC;
    else if constexpr (OP == AMO_FETCH_ADD_NBI) return AMO_FETCH_ADD;
    else if constexpr (OP == AMO_FETCH_AND_NBI) return AMO_FETCH_AND;
    else if constexpr (OP == AMO_FETCH_OR_NBI) return AMO_FETCH_OR;
    else {
        static_assert(OP == AMO_FETCH_XOR_NBI, "Unsupported non-blocking AMO");
        return AMO_FETCH_XOR;
    }
}
#endif

/* Generalized implementations for all atomic memory operations */
template <typename T, ishmemi_op_t OP>
static inline T amo_impl_return(T *dest, T cond, T val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(T));
    }

    T ret = static_cast<T>(0);
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Own PE.  With IBGDA on, the peers' AMOs on this word are executed by our NIC, and
     * its atomics are only atomic with each other, so ours go to the proxy, which sends
     * them through the NIC as well, when it can.  Otherwise a sycl::atomic_ref on local
     * VRAM. */
    if constexpr (ishmemi_is_device) {
        if (pe == global_info->my_pe) {
            if (global_info->ibgda_own_pe_amo_via_proxy)
                return amo_proxy_return<T, OP>(dest, cond, val, pe);
            sycl::atomic_ref<T, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*dest);

            if constexpr (OP == AMO_FETCH) {
                ret = atomic_p.load();
            } else if constexpr (OP == AMO_COMPARE_SWAP) {
                ret = cond;
                atomic_p.compare_exchange_strong(ret, val, sycl::memory_order::seq_cst,
                                                 sycl::memory_scope::system);
            } else if constexpr (OP == AMO_SWAP) {
                ret =
                    atomic_p.exchange(val, sycl::memory_order::seq_cst, sycl::memory_scope::system);
            } else if constexpr (OP == AMO_FETCH_ADD) {
                ret = atomic_p.fetch_add(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_INC) {
                ret = atomic_p.fetch_add(static_cast<T>(1));
            } else if constexpr (OP == AMO_FETCH_AND) {
                ret = atomic_p.fetch_and(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_OR) {
                ret = atomic_p.fetch_or(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_XOR) {
                ret = atomic_p.fetch_xor(static_cast<T>(val));
            }
            return ret;
        }
    }
#endif

    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (local_index != 0 && info->only_intra_node && info->device_atomics) {
            T *p = ISHMEMI_ADJUST_PTR(T, local_index, dest);
            sycl::atomic_ref<T, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);

            if constexpr (OP == AMO_FETCH) {
                ret = atomic_p.load();
            } else if constexpr (OP == AMO_COMPARE_SWAP) {
                ret = cond;
                atomic_p.compare_exchange_strong(ret, val, sycl::memory_order::seq_cst,
                                                 sycl::memory_scope::system);
            } else if constexpr (OP == AMO_SWAP) {
                ret =
                    atomic_p.exchange(val, sycl::memory_order::seq_cst, sycl::memory_scope::system);
            } else if constexpr (OP == AMO_FETCH_ADD) {
                ret = atomic_p.fetch_add(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_INC) {
                ret = atomic_p.fetch_add(static_cast<T>(1));
            } else if constexpr (OP == AMO_FETCH_AND) {
                ret = atomic_p.fetch_and(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_OR) {
                ret = atomic_p.fetch_or(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_XOR) {
                ret = atomic_p.fetch_xor(static_cast<T>(val));
            } else {
                static_assert(false, "Unknown or unsupported type");
            }

            return ret;
        }
    }

    /* GPU-direct IBGDA AMO path: bypass proxy if NIC direct doorbell is available */
#if ISHMEM_ENABLE_IBGDA_BUILD
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (info->ibgda_enabled) {
            T ibgda_ret;
            if (ishmemi_ibgda_device_amo_fetch<T, OP>(dest, cond, val, pe, &ibgda_ret)) {
                return ibgda_ret;
            }
        }
    }
#endif

    return amo_proxy_return<T, OP>(dest, cond, val, pe);
}

template <typename T, ishmemi_op_t OP>
static inline void amo_impl(T *dest, T val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(T));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Own PE: through the proxy and the NIC when it can, as in amo_impl_return */
    if constexpr (ishmemi_is_device) {
        if (pe == global_info->my_pe) {
            if (global_info->ibgda_own_pe_amo_via_proxy) {
                amo_proxy<T, OP>(dest, val, pe);
                return;
            }
            sycl::atomic_ref<T, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*dest);

            if constexpr (OP == AMO_SET) {
                atomic_p.store(val);
            } else if constexpr (OP == AMO_ADD) {
                atomic_p.fetch_add(val);
            } else if constexpr (OP == AMO_INC) {
                atomic_p.fetch_add(static_cast<T>(1));
            } else if constexpr (OP == AMO_AND) {
                atomic_p.fetch_and(val);
            } else if constexpr (OP == AMO_OR) {
                atomic_p.fetch_or(val);
            } else if constexpr (OP == AMO_XOR) {
                atomic_p.fetch_xor(val);
            }
            return;
        }
    }
#endif

    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (local_index != 0 && info->only_intra_node && info->device_atomics) {
            T *p = ISHMEMI_ADJUST_PTR(T, local_index, dest);
            sycl::atomic_ref<T, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);

            if constexpr (OP == AMO_SET) {
                atomic_p = val;
            } else if constexpr (OP == AMO_ADD) {
                atomic_p += val;
            } else if constexpr (OP == AMO_INC) {
                atomic_p += 1;
            } else if constexpr (OP == AMO_AND) {
                atomic_p &= val;
            } else if constexpr (OP == AMO_OR) {
                atomic_p |= val;
            } else if constexpr (OP == AMO_XOR) {
                atomic_p ^= val;
            } else {
                static_assert(false, "Unknown or unsupported type");
            }

            return;
        }
    }

    /* GPU-direct IBGDA AMO path (non-fetching) */
#if ISHMEM_ENABLE_IBGDA_BUILD
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (info->ibgda_enabled) {
            /* Fast path for AMO_SET on 8-byte types: use inline RDMA WRITE
             * instead of AMO_SWAP (FADD + CAS loop).
             *
             * AMO_SET semantics = "store val, discard old".  An 8-byte aligned
             * RDMA WRITE is atomically visible on the responder (PCIe TLP
             * guarantee), so the full RDMA atomic CAS machinery is unnecessary.
             *
             * This eliminates:
             *  - 2 RDMA round-trips (FADD + CAS) → 1 RDMA Write
             *  - ibuf slot allocation (no result buffer needed)
             *  - CAS contention when multiple WGs set the same address
             *  - ~47µs → ~5µs per operation */
            if constexpr (OP == AMO_SET && sizeof(T) == 8) {
                uint64_t val64;
                __builtin_memcpy(&val64, &val, 8);
                if (ishmemi_ibgda_device_post_signal_set_inline(reinterpret_cast<uint64_t *>(dest),
                                                                val64, pe)) {
                    return;
                }
            }
            if (ishmemi_ibgda_device_amo_nonfetch<T, OP>(dest, val, pe)) {
                return;
            }
        }
    }
#endif

    amo_proxy<T, OP>(dest, val, pe);
}

/* Generalized implementation for all non-blocking atomic memory operations */
template <typename T, ishmemi_op_t OP>
static inline void amo_nbi_impl(T *fetch, T *dest, T cond, T val, int pe)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(T));
    }

    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* Own PE: through the proxy and the NIC when it can, as in amo_impl_return.
     * Blocking, so it is complete on return and the result is written here rather than
     * by the proxy. */
    if constexpr (ishmemi_is_device) {
        if (pe == global_info->my_pe && global_info->ibgda_own_pe_amo_via_proxy) {
            *fetch = amo_proxy_return<T, amo_blocking_op<OP>()>(dest, cond, val, pe);
            return;
        }
    }
#endif

    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (local_index != 0 && info->only_intra_node && info->device_atomics) {
            T *p = ISHMEMI_ADJUST_PTR(T, local_index, dest);
            sycl::atomic_ref<T, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                atomic_p(*p);

            if constexpr (OP == AMO_FETCH_NBI) {
                *fetch = atomic_p.load();
            } else if constexpr (OP == AMO_COMPARE_SWAP_NBI) {
                *fetch = cond;
                atomic_p.compare_exchange_strong(*fetch, val, sycl::memory_order::seq_cst,
                                                 sycl::memory_scope::system);
            } else if constexpr (OP == AMO_SWAP_NBI) {
                *fetch =
                    atomic_p.exchange(val, sycl::memory_order::seq_cst, sycl::memory_scope::system);
            } else if constexpr (OP == AMO_FETCH_ADD_NBI) {
                *fetch = atomic_p.fetch_add(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_INC_NBI) {
                *fetch = atomic_p.fetch_add(static_cast<T>(1));
            } else if constexpr (OP == AMO_FETCH_AND_NBI) {
                *fetch = atomic_p.fetch_and(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_OR_NBI) {
                *fetch = atomic_p.fetch_or(static_cast<T>(val));
            } else if constexpr (OP == AMO_FETCH_XOR_NBI) {
                *fetch = atomic_p.fetch_xor(static_cast<T>(val));
            } else {
                static_assert(false, "Unknown or unsupported type");
            }

            return;
        }
    }

    /* GPU-direct IBGDA AMO NBI path: fetch variant writes result to *fetch */
#if ISHMEM_ENABLE_IBGDA_BUILD
    if constexpr (ishmemi_is_device) {
        ishmemi_info_t *info = global_info;
        if (info->ibgda_enabled) {
            T ibgda_ret;
            if (ishmemi_ibgda_device_amo_fetch<T, OP>(dest, cond, val, pe, &ibgda_ret)) {
                *fetch = ibgda_ret;
                return;
            }
        }
    }
#endif

    ishmemi_request_t req;
    req.dest_pe = pe;
    /* For amo_fetch_nbi, the dest variable represents src */
    req.dst = dest;
    req.fetch = fetch;
    req.op = OP;
    req.type = ishmemi_union_get_base_type<T, OP>();

    if constexpr (OP != AMO_FETCH_NBI && OP != AMO_FETCH_INC_NBI) {
        ishmemi_union_set_field_value<T, OP>(req.value, val);
    }
    if constexpr (OP == AMO_COMPARE_SWAP_NBI) {
        ishmemi_union_set_field_value<T, OP>(req.cond, cond);
    }

#if __SYCL_DEVICE_ONLY__
    ishmemi_proxy_nonblocking_request(req);
#else
    ishmemi_runtime->proxy_funcs[req.op][req.type](&req, nullptr);
#endif
}

#endif
