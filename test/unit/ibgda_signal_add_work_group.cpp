/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * IBGDA work-group put-with-signal with ISHMEM_SIGNAL_ADD, repeated on one shared QP.
 *
 * With the direct doorbell the work-group leader posts the data and then the signal through the
 * ordered AMO path (rdma_atomic64 with ordered_commit).  Every slot must be published (ready) by
 * its poster: a signal slot left unpublished stalls every later post on the QP, here the next
 * iteration's data put.  GROUPS work-groups each post ITERS put-with-signal ADDs to the next PE
 * on one QP (ISHMEM_IBGDA_QPS_PER_PE=1); then a later kernel posts AFTER blocking puts to the
 * same PE (a stuck slot stays in device memory, so a later kernel hangs on it too).  After a
 * barrier each signal must hold ITERS, each block the last iteration's data, and the later
 * puts' destination their data.
 */
#include <common.h>
#include <cstdio>
#include <cstdlib>

constexpr unsigned int GROUPS = 4;
constexpr unsigned int WG_SIZE = 32;
constexpr unsigned int ITERS = 64;
constexpr size_t WORDS = 64; /* per work-group block */
constexpr size_t AFTER = 8;  /* blocking puts in the later kernel */

int main()
{
    setenv("ISHMEM_IBGDA_QPS_PER_PE", "1", 1);
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;
    const int left = (mype + npes - 1) % npes;

    uint64_t *sig = (uint64_t *) ishmem_calloc(GROUPS, sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(GROUPS * WORDS, sizeof(uint64_t));
    uint64_t *src = (uint64_t *) ishmem_malloc(GROUPS * WORDS * sizeof(uint64_t));
    uint64_t *after = (uint64_t *) ishmem_calloc(2 * AFTER, sizeof(uint64_t)); /* dst, then src */
    CHECK_ALLOC(after);
    CHECK_ALLOC(sig);
    CHECK_ALLOC(dst);
    CHECK_ALLOC(src);
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{GROUPS * WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> it) {
         auto grp = it.get_group();
         const unsigned int g = grp.get_group_linear_id();
         const unsigned int l = it.get_local_id(0);
         for (unsigned int i = 0; i < ITERS; i++) {
             for (size_t w = l; w < WORDS; w += WG_SIZE)
                 src[g * WORDS + w] = (static_cast<uint64_t>(mype) << 40) |
                                      (static_cast<uint64_t>(g) << 20) | (i << 8) | w;
             sycl::group_barrier(grp);
             ishmemx_putmem_signal_work_group(&dst[g * WORDS], &src[g * WORDS],
                                              WORDS * sizeof(uint64_t), &sig[g], 1,
                                              ISHMEM_SIGNAL_ADD, right, grp);
         }
     }).wait_and_throw();
    /* A later kernel: blocking puts to the same PE on the same QP */
    q.single_task([=]() {
         for (size_t k = 0; k < AFTER; k++) {
             after[AFTER + k] = (static_cast<uint64_t>(mype) << 40) | 0xA0000u | k;
             ishmem_putmem(&after[k], &after[AFTER + k], sizeof(uint64_t), right);
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t hsig[GROUPS];
    uint64_t hafter[AFTER];
    q.memcpy(hafter, after, sizeof(hafter)).wait_and_throw();
    uint64_t *hdst = (uint64_t *) std::malloc(GROUPS * WORDS * sizeof(uint64_t));
    q.memcpy(hsig, sig, sizeof(hsig)).wait_and_throw();
    q.memcpy(hdst, dst, GROUPS * WORDS * sizeof(uint64_t)).wait_and_throw();
    int errors = 0;
    for (unsigned int g = 0; g < GROUPS; g++) {
        if (hsig[g] != ITERS) {
            std::fprintf(stderr, "[%d] signal %u = %lu, expected %u\n", mype, g,
                         static_cast<unsigned long>(hsig[g]), ITERS);
            errors++;
        }
        for (size_t w = 0; w < WORDS; w++) {
            const uint64_t expected = (static_cast<uint64_t>(left) << 40) |
                                      (static_cast<uint64_t>(g) << 20) | ((ITERS - 1) << 8) | w;
            if (hdst[g * WORDS + w] != expected) {
                if (errors < 10)
                    std::fprintf(stderr, "[%d] dst[%u][%zu] = %lx, expected %lx\n", mype, g, w,
                                 static_cast<unsigned long>(hdst[g * WORDS + w]),
                                 static_cast<unsigned long>(expected));
                errors++;
            }
        }
    }
    for (size_t k = 0; k < AFTER; k++) {
        const uint64_t expected = (static_cast<uint64_t>(left) << 40) | 0xA0000u | k;
        if (hafter[k] != expected) {
            std::fprintf(stderr, "[%d] later put %zu = %lx, expected %lx\n", mype, k,
                         static_cast<unsigned long>(hafter[k]),
                         static_cast<unsigned long>(expected));
            errors++;
        }
    }
    if (mype == 0) std::printf("ibgda_signal_add_work_group: %s\n", errors ? "FAILED" : "PASSED");

    std::free(hdst);
    ishmem_free(after);
    ishmem_free(src);
    ishmem_free(dst);
    ishmem_free(sig);
    ishmem_finalize();
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
