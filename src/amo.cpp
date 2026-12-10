/* Copyright (C) 2024-2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "amo_impl.h"
#if ISHMEM_ENABLE_IBGDA_BUILD
#include "ibgda_device_impl.h"
#endif

/* Blocking AMOs */
template <typename T>
T ishmem_atomic_fetch(T *src, int pe)
{
    return amo_impl_return<T, AMO_FETCH>(src, 0, 0, pe);
}

template <typename T>
T ishmem_atomic_compare_swap(T *dest, T cond, T val, int pe)
{
    return amo_impl_return<T, AMO_COMPARE_SWAP>(dest, cond, val, pe);
}

template <typename T>
T ishmem_atomic_swap(T *dest, T val, int pe)
{
    return amo_impl_return<T, AMO_SWAP>(dest, 0, val, pe);
}

template <typename T>
T ishmem_atomic_fetch_inc(T *dest, int pe)
{
    return amo_impl_return<T, AMO_FETCH_INC>(dest, 0, 0, pe);
}

template <typename T>
T ishmem_atomic_fetch_add(T *dest, T val, int pe)
{
    return amo_impl_return<T, AMO_FETCH_ADD>(dest, 0, val, pe);
}

template <typename T>
T ishmem_atomic_fetch_and(T *dest, T val, int pe)
{
    return amo_impl_return<T, AMO_FETCH_AND>(dest, 0, val, pe);
}

template <typename T>
T ishmem_atomic_fetch_or(T *dest, T val, int pe)
{
    return amo_impl_return<T, AMO_FETCH_OR>(dest, 0, val, pe);
}

template <typename T>
T ishmem_atomic_fetch_xor(T *dest, T val, int pe)
{
    return amo_impl_return<T, AMO_FETCH_XOR>(dest, 0, val, pe);
}

template <typename T>
void ishmem_atomic_set(T *dest, T val, int pe)
{
    amo_impl<T, AMO_SET>(dest, val, pe);
}

template <typename T>
void ishmem_atomic_inc(T *dest, int pe)
{
    amo_impl<T, AMO_INC>(dest, 0, pe);
}

template <typename T>
void ishmem_atomic_add(T *dest, T val, int pe)
{
    amo_impl<T, AMO_ADD>(dest, val, pe);
}

template <typename T>
void ishmem_atomic_and(T *dest, T val, int pe)
{
    amo_impl<T, AMO_AND>(dest, val, pe);
}

template <typename T>
void ishmem_atomic_or(T *dest, T val, int pe)
{
    amo_impl<T, AMO_OR>(dest, val, pe);
}

template <typename T>
void ishmem_atomic_xor(T *dest, T val, int pe)
{
    amo_impl<T, AMO_XOR>(dest, val, pe);
}

/* clang-format off */
#define ISHMEMI_API_IMPL_ATOMIC_FETCH(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);         \
    TYPE ishmem_##TYPENAME##_atomic_fetch(TYPE *src, int pe) { return ishmem_atomic_fetch<TYPE>(src, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_COMPARE_SWAP(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                \
    TYPE ishmem_##TYPENAME##_atomic_compare_swap(TYPE *dest, TYPE cond, TYPE val, int pe) { return ishmem_atomic_compare_swap<TYPE>(dest, cond, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_SWAP(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);        \
    TYPE ishmem_##TYPENAME##_atomic_swap(TYPE *dest, TYPE val, int pe) { return ishmem_atomic_swap<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_INC(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);             \
    TYPE ishmem_##TYPENAME##_atomic_fetch_inc(TYPE *dest, int pe) { return ishmem_atomic_fetch_inc<TYPE>(dest, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_ADD(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);             \
    TYPE ishmem_##TYPENAME##_atomic_fetch_add(TYPE *dest, TYPE val, int pe) { return ishmem_atomic_fetch_add<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_AND(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);             \
    TYPE ishmem_##TYPENAME##_atomic_fetch_and(TYPE *dest, TYPE val, int pe) { return ishmem_atomic_fetch_and<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_OR(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);            \
    TYPE ishmem_##TYPENAME##_atomic_fetch_or(TYPE *dest, TYPE val, int pe) { return ishmem_atomic_fetch_or<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_XOR(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);             \
    TYPE ishmem_##TYPENAME##_atomic_fetch_xor(TYPE *dest, TYPE val, int pe) { return ishmem_atomic_fetch_xor<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_SET(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);       \
    void ishmem_##TYPENAME##_atomic_set(TYPE *dest, TYPE val, int pe) { ishmem_atomic_set<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_INC(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);       \
    void ishmem_##TYPENAME##_atomic_inc(TYPE *dest, int pe) { ishmem_atomic_inc<TYPE>(dest, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_ADD(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);       \
    void ishmem_##TYPENAME##_atomic_add(TYPE *dest, TYPE val, int pe) { ishmem_atomic_add<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_AND(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);       \
    void ishmem_##TYPENAME##_atomic_and(TYPE *dest, TYPE val, int pe) { ishmem_atomic_and<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_OR(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);      \
    void ishmem_##TYPENAME##_atomic_or(TYPE *dest, TYPE val, int pe) { ishmem_atomic_or<TYPE>(dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_XOR(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);       \
    void ishmem_##TYPENAME##_atomic_xor(TYPE *dest, TYPE val, int pe) { ishmem_atomic_xor<TYPE>(dest, val, pe); }

#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch(TYPE *, int)
ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_compare_swap(TYPE *, TYPE, TYPE, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_COMPARE_SWAP)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_swap(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API_IMPL_ATOMIC_SWAP)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch_inc(TYPE *, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_INC)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch_add(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_ADD)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch_and(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_AND)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch_or(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_OR)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template TYPE ishmem_atomic_fetch_xor(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_XOR)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_set(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API_IMPL_ATOMIC_SET)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_inc(TYPE *, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_INC)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_add(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_ADD)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_and(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_AND)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_or(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_OR)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_xor(TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_XOR)
#undef ISHMEM_INSTANTIATE_TYPE
/* clang-format on */

/* Non-Blocking AMOs */
template <typename T>
void ishmem_atomic_fetch_nbi(T *fetch, T *src, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_NBI>(fetch, src, 0, 0, pe);
}

template <typename T>
void ishmem_atomic_compare_swap_nbi(T *fetch, T *dest, T cond, T val, int pe)
{
    amo_nbi_impl<T, AMO_COMPARE_SWAP_NBI>(fetch, dest, cond, val, pe);
}

template <typename T>
void ishmem_atomic_swap_nbi(T *fetch, T *dest, T val, int pe)
{
    amo_nbi_impl<T, AMO_SWAP_NBI>(fetch, dest, 0, val, pe);
}

template <typename T>
void ishmem_atomic_fetch_inc_nbi(T *fetch, T *dest, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_INC_NBI>(fetch, dest, 0, 0, pe);
}

template <typename T>
void ishmem_atomic_fetch_add_nbi(T *fetch, T *dest, T val, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_ADD_NBI>(fetch, dest, 0, val, pe);
}

template <typename T>
void ishmem_atomic_fetch_and_nbi(T *fetch, T *dest, T val, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_AND_NBI>(fetch, dest, 0, val, pe);
}

template <typename T>
void ishmem_atomic_fetch_or_nbi(T *fetch, T *dest, T val, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_OR_NBI>(fetch, dest, 0, val, pe);
}

template <typename T>
void ishmem_atomic_fetch_xor_nbi(T *fetch, T *dest, T val, int pe)
{
    amo_nbi_impl<T, AMO_FETCH_XOR_NBI>(fetch, dest, 0, val, pe);
}

/* clang-format off */
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);             \
    void ishmem_##TYPENAME##_atomic_fetch_nbi(TYPE *fetch, TYPE *src, int pe) { ishmem_atomic_fetch_nbi<TYPE>(fetch, src, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_COMPARE_SWAP_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                    \
    void ishmem_##TYPENAME##_atomic_compare_swap_nbi(TYPE *fetch, TYPE *dest, TYPE cond, TYPE val, int pe) { ishmem_atomic_compare_swap_nbi<TYPE>(fetch, dest, cond, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_SWAP_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);            \
    void ishmem_##TYPENAME##_atomic_swap_nbi(TYPE *fetch, TYPE *dest, TYPE val, int pe) { ishmem_atomic_swap_nbi<TYPE>(fetch, dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_INC_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                 \
    void ishmem_##TYPENAME##_atomic_fetch_inc_nbi(TYPE *fetch, TYPE *dest, int pe) { ishmem_atomic_fetch_inc_nbi<TYPE>(fetch, dest, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_ADD_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                 \
    void ishmem_##TYPENAME##_atomic_fetch_add_nbi(TYPE *fetch, TYPE *dest, TYPE val, int pe) { ishmem_atomic_fetch_add_nbi<TYPE>(fetch, dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_AND_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                 \
    void ishmem_##TYPENAME##_atomic_fetch_and_nbi(TYPE *fetch, TYPE *dest, TYPE val, int pe) { ishmem_atomic_fetch_and_nbi<TYPE>(fetch, dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_OR_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                \
    void ishmem_##TYPENAME##_atomic_fetch_or_nbi(TYPE *fetch, TYPE *dest, TYPE val, int pe) { ishmem_atomic_fetch_or_nbi<TYPE>(fetch, dest, val, pe); }
#define ISHMEMI_API_IMPL_ATOMIC_FETCH_XOR_NBI(TYPENAME, TYPE) \
    ISHMEM_INSTANTIATE_TYPE_##TYPENAME(TYPE);                 \
    void ishmem_##TYPENAME##_atomic_fetch_xor_nbi(TYPE *fetch, TYPE *dest, TYPE val, int pe) { ishmem_atomic_fetch_xor_nbi<TYPE>(fetch, dest, val, pe); }

#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_nbi(TYPE *, TYPE *, int)
ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_compare_swap_nbi(TYPE *, TYPE *, TYPE, TYPE, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_COMPARE_SWAP_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_swap_nbi(TYPE *, TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_EXT_TYPES(ISHMEMI_API_IMPL_ATOMIC_SWAP_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_inc_nbi(TYPE *, TYPE *, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_INC_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_add_nbi(TYPE *, TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_STD_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_ADD_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_and_nbi(TYPE *, TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_AND_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_or_nbi(TYPE *, TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_OR_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
#define ISHMEM_INSTANTIATE_TYPE(TYPE) template void ishmem_atomic_fetch_xor_nbi(TYPE *, TYPE *, TYPE, int)
ISHMEMI_API_GENERATE_AMO_BIT_TYPES(ISHMEMI_API_IMPL_ATOMIC_FETCH_XOR_NBI)
#undef ISHMEM_INSTANTIATE_TYPE
/* clang-format on */

/* ================================================================
 *  Per-QP non-fetch atomic add.
 *
 *  Posts the atomic-add WQE on the SAME QP that ishmemx_putmem_nbi_warp with
 *  the same qp_id uses (qp_idx = qp_id & (num_qps_per_pe-1)), so RC in-order
 *  delivery guarantees the flag is delivered AFTER every payload WQE on that QP
 *  — the barrier-free "flag-after-payload" ordering DeepEP-LL relies on.
 *  Device-only.
 * ================================================================ */
void ishmemx_int_atomic_add_qp(int *dest, int val, int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(int));
    }
#ifdef __SYCL_DEVICE_ONLY__
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
    ishmemi_info_t *info = global_info;

    /* Intra-node fast path: a local coherent store is QP-agnostic. */
    if (local_index != 0 && info->only_intra_node && info->device_atomics) {
        int *p = ISHMEMI_ADJUST_PTR(int, local_index, dest);
        sycl::atomic_ref<int, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            atomic_p(*p);
        atomic_p += val;
        return;
    }

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* GPU-direct IBGDA path, PINNED to qp_id (same QP as the matching warp put). */
    if (info->ibgda_enabled) {
        if (ishmemi_ibgda_device_amo_nonfetch<int, AMO_ADD>(dest, val, pe, qp_id)) {
            return;
        }
    }
#else
    (void) qp_id; /* no IBGDA: the request is QP-agnostic */
#endif

    /* Fallback: proxy (QP-agnostic; only reached when direct doorbell is off). */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = dest;
    req.op = AMO_ADD;
    req.type = ishmemi_union_get_base_type<int, AMO_ADD>();
    ishmemi_union_set_field_value<int, AMO_ADD>(req.value, val);
    ishmemi_proxy_blocking_request(req);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_int_atomic_add_qp is not callable from host\n");
#endif
}

/* ================================================================
 *  ishmemx_long_atomic_add_qp  (64-bit variant)
 *  Same QP pinning / RC in-order "flag-after-payload" semantics as
 *  ishmemx_int_atomic_add_qp, but on a full 8-byte word so the IBGDA
 *  path posts a SINGLE native mlx5 fetch-add WQE (no 32-bit read-modify-
 *  CAS emulation, no CAS-retry-exhaustion silent-drop under concurrency).
 * ================================================================ */
void ishmemx_long_atomic_add_qp(long *dest, long val, int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(long));
    }
#ifdef __SYCL_DEVICE_ONLY__
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
    ishmemi_info_t *info = global_info;

    /* Intra-node fast path: a local coherent store is QP-agnostic. */
    if (local_index != 0 && info->only_intra_node && info->device_atomics) {
        long *p = ISHMEMI_ADJUST_PTR(long, local_index, dest);
        sycl::atomic_ref<long, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            atomic_p(*p);
        atomic_p += val;
        return;
    }

#if ISHMEM_ENABLE_IBGDA_BUILD
    /* GPU-direct IBGDA path, PINNED to qp_id (same QP as the matching warp put).
     * sizeof(long)==8 selects the native single-FADD path in amo_nonfetch. */
    if (info->ibgda_enabled) {
        if (ishmemi_ibgda_device_amo_nonfetch<long, AMO_ADD>(dest, val, pe, qp_id)) {
            return;
        }
    }
#else
    (void) qp_id; /* no IBGDA: the request is QP-agnostic */
#endif

    /* Fallback: proxy (QP-agnostic; only reached when direct doorbell is off). */
    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = dest;
    req.op = AMO_ADD;
    req.type = ishmemi_union_get_base_type<long, AMO_ADD>();
    ishmemi_union_set_field_value<long, AMO_ADD>(req.value, val);
    ishmemi_proxy_blocking_request(req);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_long_atomic_add_qp is not callable from host\n");
#endif
}

/* QP-pinned atomic fetch_add: returns old value, targets a specific QP. */
long ishmemx_long_atomic_fetch_add_qp(long *dest, long val, int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(long));
    }
#ifdef __SYCL_DEVICE_ONLY__
    uint8_t local_index = ISHMEMI_LOCAL_PES[pe];
    ishmemi_info_t *info = global_info;

    if (local_index != 0 && info->only_intra_node && info->device_atomics) {
        long *p = ISHMEMI_ADJUST_PTR(long, local_index, dest);
        sycl::atomic_ref<long, sycl::memory_order::seq_cst, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            atomic_p(*p);
        return atomic_p.fetch_add(val);
    }

#if ISHMEM_ENABLE_IBGDA_BUILD
    if (info->ibgda_enabled) {
        long ret;
        if (ishmemi_ibgda_device_amo_fetch_qp<long, AMO_FETCH_ADD>(dest, 0L, val, pe, &ret, qp_id))
            return ret;
    }
#else
    (void) qp_id; /* no IBGDA: the request is QP-agnostic */
#endif

    ishmemi_request_t req;
    req.dest_pe = pe;
    req.dst = dest;
    req.op = AMO_FETCH_ADD;
    req.type = ishmemi_union_get_base_type<long, AMO_FETCH_ADD>();
    ishmemi_union_set_field_value<long, AMO_FETCH_ADD>(req.value, val);
    ishmemi_proxy_blocking_request(req);
    return ishmemi_union_get_field_value<long, AMO_FETCH_ADD>(req.value);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_long_atomic_fetch_add_qp is not callable from host\n");
    return 0;
#endif
}

/* ═══════════════════════════════════════════════════════════════════════════════
 * QP-pinned NBI atomic set — fire-and-forget inline RDMA Write on a specific QP.
 * ═══════════════════════════════════════════════════════════════════════════════ */

void ishmemx_uint64_atomic_set_nbi_qp(uint64_t *dest, uint64_t val, int pe, unsigned int qp_id)
{
    if constexpr (enable_error_checking) {
        validate_parameters(pe, (void *) dest, sizeof(uint64_t));
    }
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    if (global_info->ibgda_enabled) {
        /* Inline RDMA Write on qp_id.  RC in-order delivery orders this after
         * any NBI put already posted to the same QP. */
        if (ishmemi_ibgda_device_post_signal_set_inline_qp(dest, val, pe,
                                                           static_cast<uint32_t>(qp_id)))
            return;
        if (ishmemi_ibgda_device_amo_nonfetch<uint64_t, AMO_SET>(dest, val, pe,
                                                                 static_cast<uint32_t>(qp_id)))
            return;
    }
#else
    (void) qp_id; /* no IBGDA: the store is QP-agnostic */
#endif

    /* Fallback: the QP-agnostic blocking set.  Blocking is stronger than NBI, so
     * this is still correct; it is the only path when IBGDA is not active. */
    ishmem_uint64_atomic_set(dest, val, pe);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_uint64_atomic_set_nbi_qp is not callable from host\n");
#endif
}

/* clang-format off */
template void ishmemx_uint64_atomic_set_nbi_work_group_qp<sycl::group<1>>(uint64_t *, uint64_t, int, const sycl::group<1> &, unsigned int);
template void ishmemx_uint64_atomic_set_nbi_work_group_qp<sycl::group<2>>(uint64_t *, uint64_t, int, const sycl::group<2> &, unsigned int);
template void ishmemx_uint64_atomic_set_nbi_work_group_qp<sycl::group<3>>(uint64_t *, uint64_t, int, const sycl::group<3> &, unsigned int);
template void ishmemx_uint64_atomic_set_nbi_work_group_qp<sycl::sub_group>(uint64_t *, uint64_t, int, const sycl::sub_group &, unsigned int);
/* clang-format on */

template <typename Group>
void ishmemx_uint64_atomic_set_nbi_work_group_qp(uint64_t *dest, uint64_t val, int pe,
                                                 const Group &grp, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
    sycl::group_barrier(grp);
    if (grp.get_local_linear_id() == 0) {
        ishmemx_uint64_atomic_set_nbi_qp(dest, val, pe, qp_id);
    }
    sycl::group_barrier(grp);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    (void) grp;
    RAISE_ERROR_MSG("ishmemx_uint64_atomic_set_nbi_work_group_qp is not callable from host\n");
#endif
}

template <typename T>
static inline void ishmemx_atomic_add_nbi_qp_impl(T *dest, T val, int pe, unsigned int qp_id)
{
#ifdef __SYCL_DEVICE_ONLY__
#if ISHMEM_ENABLE_IBGDA_BUILD
    if (global_info->ibgda_enabled) {
        if (ishmemi_ibgda_device_amo_add_nbi_qp<T>(dest, val, pe, static_cast<uint32_t>(qp_id))) {
            return;
        }
    }
#else
    (void) qp_id; /* no IBGDA: the add is QP-agnostic */
#endif

    /* Fallback: the QP-agnostic blocking add.  Blocking is stronger than NBI, so
     * this is still correct; it is the only path when IBGDA is not active. */
    amo_impl<T, AMO_ADD>(dest, val, pe);
#else
    (void) dest;
    (void) val;
    (void) pe;
    (void) qp_id;
    RAISE_ERROR_MSG("ishmemx_<T>_atomic_add_nbi[_qp] is not callable from host\n");
#endif
}

void ishmemx_long_atomic_add_nbi_qp(long *dest, long val, int pe, unsigned int qp_id)
{
    ishmemx_atomic_add_nbi_qp_impl<long>(dest, val, pe, qp_id);
}

void ishmemx_longlong_atomic_add_nbi_qp(long long *dest, long long val, int pe, unsigned int qp_id)
{
    ishmemx_atomic_add_nbi_qp_impl<long long>(dest, val, pe, qp_id);
}

void ishmemx_int64_atomic_add_nbi_qp(int64_t *dest, int64_t val, int pe, unsigned int qp_id)
{
    ishmemx_atomic_add_nbi_qp_impl<int64_t>(dest, val, pe, qp_id);
}

void ishmemx_uint64_atomic_add_nbi_qp(uint64_t *dest, uint64_t val, int pe, unsigned int qp_id)
{
    ishmemx_atomic_add_nbi_qp_impl<uint64_t>(dest, val, pe, qp_id);
}

void ishmemx_long_atomic_add_nbi(long *dest, long val, int pe)
{
    ishmemx_atomic_add_nbi_qp_impl<long>(dest, val, pe, 0u);
}

void ishmemx_longlong_atomic_add_nbi(long long *dest, long long val, int pe)
{
    ishmemx_atomic_add_nbi_qp_impl<long long>(dest, val, pe, 0u);
}

void ishmemx_int64_atomic_add_nbi(int64_t *dest, int64_t val, int pe)
{
    ishmemx_atomic_add_nbi_qp_impl<int64_t>(dest, val, pe, 0u);
}

void ishmemx_uint64_atomic_add_nbi(uint64_t *dest, uint64_t val, int pe)
{
    ishmemx_atomic_add_nbi_qp_impl<uint64_t>(dest, val, pe, 0u);
}
