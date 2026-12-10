/* Copyright (C) 2025 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Multi-QP correctness test — verifies data integrity when IBGDA uses
 * multiple QPs (ISHMEM_IBGDA_QPS_PER_PE > 1) with round-robin distribution.
 *
 * Tests single_task, multi-WI, work-group, multi-WG using standard ishmem APIs.
 * The QP selection is internal (round-robin). Correctness verified by data patterns.
 *
 * Run: ISHMEM_IBGDA_QPS_PER_PE=4 mpirun -n 2 ... qp_pinned_test
 */

#include <common.h>
#include <chrono>

static int test_single_task_qp(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr size_t N = 256;
    int64_t *src = (int64_t *) ishmem_malloc(N * sizeof(int64_t));
    int64_t *dst = (int64_t *) ishmem_calloc(N, sizeof(int64_t));
    int64_t *got = (int64_t *) ishmem_calloc(N, sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;
    int remote_pe = (mype + 1) % npes;

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (size_t i = 0; i < N; i++)
                 src[i] = (int64_t) (mype * 1000 + i);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() { ishmem_putmem(dst, src, N * sizeof(int64_t), remote_pe); });
     }).wait_and_throw();
    ishmem_barrier_all();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int sender = (mype + npes - 1) % npes;
             for (size_t i = 0; i < N; i++)
                 if (dst[i] != (int64_t) (sender * 1000 + i)) *errors += 1;
         });
     }).wait_and_throw();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() { ishmem_getmem(got, src, N * sizeof(int64_t), remote_pe); });
     }).wait_and_throw();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (size_t i = 0; i < N; i++)
                 if (got[i] != (int64_t) (remote_pe * 1000 + i)) *errors += 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_single_task_qp: %d\n", mype, *errors);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(got);
    ishmem_free(dst);
    ishmem_free(src);
    return rc;
}

static int test_multi_wi_nbi_qp(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int NUM_WI = 16;
    constexpr size_t CHUNK = 128;
    const size_t total = NUM_WI * CHUNK;
    uint8_t *src = (uint8_t *) ishmem_malloc(total);
    uint8_t *dst = (uint8_t *) ishmem_calloc(total, 1);
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;
    int remote_pe = (mype + 1) % npes;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(total),
                        [=](sycl::id<1> i) { src[i] = (uint8_t) ((mype * 31 + i) & 0xFF); });
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{NUM_WI, NUM_WI}, [=](sycl::nd_item<1> item) {
         int wi = static_cast<int>(item.get_global_id(0));
         ishmem_putmem_nbi(dst + wi * CHUNK, src + wi * CHUNK, CHUNK, remote_pe);
     }).wait_and_throw();

    q.submit([&](sycl::handler &h) { h.single_task([=]() { ishmem_quiet(); }); }).wait_and_throw();
    ishmem_barrier_all();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int sender = (mype + npes - 1) % npes;
             for (size_t i = 0; i < total; i++)
                 if (dst[i] != (uint8_t) ((sender * 31 + i) & 0xFF)) *errors += 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_multi_wi_nbi_qp: %d\n", mype, *errors);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(dst);
    ishmem_free(src);
    return rc;
}

static int test_wg_put_signal_qp(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr size_t N = 512;
    int64_t *src = (int64_t *) ishmem_malloc(N * sizeof(int64_t));
    int64_t *dst = (int64_t *) ishmem_calloc(N, sizeof(int64_t));
    uint64_t *flag = (uint64_t *) ishmem_calloc(1, sizeof(uint64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;
    int remote_pe = (mype + 1) % npes;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(N),
                        [=](sycl::id<1> i) { src[i] = (int64_t) (mype * 9999 + i); });
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{16, 16}, [=](sycl::nd_item<1> item) {
         ishmemx_putmem_signal_work_group(dst, src, N * sizeof(int64_t), flag, 77,
                                          ISHMEM_SIGNAL_SET, remote_pe, item.get_group());
     }).wait_and_throw();
    ishmem_barrier_all();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             if (flag[0] != 77) {
                 *errors = 1;
                 return;
             }
             int sender = (mype + npes - 1) % npes;
             for (size_t i = 0; i < N; i++)
                 if (dst[i] != (int64_t) (sender * 9999 + i)) {
                     *errors += 1;
                 }
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_wg_put_signal_qp: %d\n", mype, *errors);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(flag);
    ishmem_free(dst);
    ishmem_free(src);
    return rc;
}

static int test_multi_wg_nbi_qp(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int NUM_WG = 4;
    constexpr int WG_SIZE = 16;
    constexpr size_t STRIPE = 1024;
    const size_t total = NUM_WG * STRIPE;
    uint8_t *src = (uint8_t *) ishmem_malloc(total);
    uint8_t *dst = (uint8_t *) ishmem_calloc(total, 1);
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;
    int remote_pe = (mype + 1) % npes;

    q.submit([&](sycl::handler &h) {
         h.parallel_for(sycl::range<1>(total),
                        [=](sycl::id<1> i) { src[i] = (uint8_t) ((mype * 13 + i * 7) & 0xFF); });
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{NUM_WG * WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> item) {
         auto grp = item.get_group();
         int wg_id = static_cast<int>(grp.get_group_id(0));
         ishmemx_putmem_nbi_work_group(dst + wg_id * STRIPE, src + wg_id * STRIPE, STRIPE,
                                       remote_pe, grp);
     }).wait_and_throw();

    q.parallel_for(sycl::nd_range<1>{16, 16}, [=](sycl::nd_item<1> item) {
         ishmemx_quiet_work_group(item.get_group());
     }).wait_and_throw();
    ishmem_barrier_all();

    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int sender = (mype + npes - 1) % npes;
             for (size_t i = 0; i < total; i++)
                 if (dst[i] != (uint8_t) ((sender * 13 + i * 7) & 0xFF)) *errors += 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_multi_wg_nbi_qp: %d\n", mype, *errors);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(dst);
    ishmem_free(src);
    return rc;
}

int main(int argc, char *argv[])
{
    (void) argc;
    (void) argv;
    ishmem_init();
    sycl::queue q;
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    if (mype == 0) {
        std::cout << "Selected device: " << q.get_device().get_info<sycl::info::device::name>()
                  << std::endl;
        std::cout << "qp_pinned_test: npes=" << npes << std::endl;
    }

    int rc = EXIT_SUCCESS, sub;
#define RUN_TEST(name)                                                                             \
    do {                                                                                           \
        if (mype == 0) std::printf("  %-40s ... ", #name);                                         \
        std::fflush(stdout);                                                                       \
        ishmem_barrier_all();                                                                      \
        auto t0 = std::chrono::high_resolution_clock::now();                                       \
        sub = name(q, mype, npes);                                                                 \
        ishmem_barrier_all();                                                                      \
        auto t1 = std::chrono::high_resolution_clock::now();                                       \
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();                    \
        if (sub != EXIT_SUCCESS) rc = EXIT_FAILURE;                                                \
        if (mype == 0) std::printf("%-4s  %8.1f us\n", sub ? "FAIL" : "PASS", us);                 \
        std::fflush(stdout);                                                                       \
    } while (0)

    RUN_TEST(test_single_task_qp);
    RUN_TEST(test_multi_wi_nbi_qp);
    RUN_TEST(test_wg_put_signal_qp);
    RUN_TEST(test_multi_wg_nbi_qp);

    ishmem_finalize();
    if (mype == 0) std::printf("qp_pinned_test: overall %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
