/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * IBGDA per-QP GET flush tracking after a long run of other WQEs.
 *
 * A quiet flushes PCIe for a QP when its get_tail is behind its get_head.  The two move only when
 * a GET is posted and when a quiet flushes, so any number of other WQEs can pass between them.
 * The test starts the SQ counters at 2^32 (ISHMEM_IBGDA_DEBUG_COUNTER_START) with one QP per PE,
 * sets get_head and get_tail of the QP to the next PE to 2^31 WQEs behind its claimed counter (as
 * after 2^31 WQEs that were not GETs), then posts one NBI get.  The QP must then report a GET that
 * needs a flush, until the quiet; the get must return the peer's value.  Compared as 32-bit SQ
 * indices, the GET's end is "behind" get_head at that distance, so it was not recorded and the
 * quiet skipped the flush.  It skips (exit code 77) unless the IBGDA direct doorbell is active
 * with those settings.
 */
#include <common.h>
/* proxy_impl.h before ibgda_device_impl.h, as in the library: its accessors read global_info */
#include "proxy_impl.h"
#include "ibgda_device_impl.h"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

constexpr uint64_t COUNTER_START = 4294967296ull; /* 2^32 */
constexpr uint64_t LAG = 2147483648ull;           /* 2^31 */

static inline bool setup_active()
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    return ctx != nullptr && ishmemi_ibgda_device_can_direct_doorbell(ctx) &&
           ctx->num_qps_per_pe == 1 && ctx->qp_ctrl_base != 0 &&
           ctx->sq_counter_start == COUNTER_START;
#else
    return false;
#endif
}

/* Set get_head and get_tail of the QP to pe to LAG WQEs behind its claimed counter */
static inline void age_get_counters(int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    const uint32_t slot = static_cast<uint32_t>(pe) * ctx->num_qps_per_pe;
    const uint64_t claimed =
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(
            *ishmemi_ibgda_device_claimed_ptr(ctx, slot))
            .load();
    auto *head = ishmemi_ibgda_device_get_head_ptr(ctx, slot);
    auto *tail = ishmemi_ibgda_device_get_tail_ptr(ctx, slot);
    using T = std::remove_pointer_t<decltype(head)>; /* the counter width of this build */
    const T aged = static_cast<T>(claimed - LAG);
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*head)
        .store(aged);
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*tail)
        .store(aged);
#else
    (void) pe;
#endif
}

static inline bool get_unflushed(int pe)
{
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    return ishmemi_ibgda_device_get_unflushed(ctx, static_cast<uint32_t>(pe) * ctx->num_qps_per_pe);
#else
    (void) pe;
    return false;
#endif
}

int main()
{
    /* Overwrite: other values would not give a valid index 2^31 behind claimed */
    setenv("ISHMEM_IBGDA_DEBUG_COUNTER_START", "4294967296", 1);
    setenv("ISHMEM_IBGDA_QPS_PER_PE", "1", 1);
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;

    int *ints = (int *) ishmem_malloc(4 * sizeof(int));
    CHECK_ALLOC(ints);
    q.single_task([=]() {
         ints[0] = setup_active() ? 1 : 0;
         ishmem_int_min_reduce(ints + 1, ints, 1);
     }).wait_and_throw();
    int all_active = 0;
    q.memcpy(&all_active, ints + 1, sizeof(int)).wait_and_throw();
    if (!all_active) {
        if (mype == 0)
            std::printf(
                "ibgda_get_flush_wrap: SKIP: the IBGDA direct doorbell with one QP per PE "
                "and ISHMEM_IBGDA_DEBUG_COUNTER_START is not active\n");
        ishmem_free(ints);
        ishmem_finalize();
        return 77; /* ctest's skip code (see SKIP_RETURN_CODE) */
    }

    /* ints[2]: this PE's value, read by its left neighbour; ints[3]: the get's destination (on the
     * symmetric heap, which the NIC can write) */
    const int value = 1000 + mype;
    q.single_task([=]() {
         ints[2] = value;
         ints[3] = -1;
     }).wait_and_throw();
    int *res = sycl::malloc_host<int>(3, q);
    CHECK_ALLOC(res);
    res[0] = res[1] = res[2] = -1;
    ishmem_barrier_all();

    q.single_task([=]() { age_get_counters(right); }).wait_and_throw();
    q.single_task([=]() {
         ishmem_int_get_nbi(&ints[3], &ints[2], 1, right);
         res[0] = get_unflushed(right) ? 1 : 0;
         ishmem_quiet();
         res[1] = get_unflushed(right) ? 1 : 0;
         res[2] = ints[3];
     }).wait_and_throw();
    ishmem_barrier_all();

    int errors = 0;
    if (res[0] != 1) {
        std::fprintf(stderr, "[%d] the GET was not recorded as needing a flush\n", mype);
        errors++;
    }
    if (res[1] != 0) {
        std::fprintf(stderr, "[%d] the quiet left the GET unflushed\n", mype);
        errors++;
    }
    if (res[2] != 1000 + right) {
        std::fprintf(stderr, "[%d] get returned %d, expected %d\n", mype, res[2], 1000 + right);
        errors++;
    }
    if (mype == 0) std::printf("ibgda_get_flush_wrap: %s\n", errors ? "FAILED" : "PASSED");

    sycl::free(res, q);
    ishmem_free(ints);
    ishmem_finalize();
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
