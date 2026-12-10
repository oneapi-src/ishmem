/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Work-group QP-pinned API performance benchmark.
 * Compares latency of:
 *   1) Standard work_group API (round-robin QP)
 *   2) Device-level QP-pinned API (single_task, leader only)
 *   3) Work_group QP-pinned API (nd_range with group barriers)
 *
 * Run: mpirun -n 2 ... wg_qp_perf
 */

#include <ishmem.h>
#include <ishmemx.h>
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>

static constexpr int WARMUP = 100;
static constexpr int ITERS = 1000;
static constexpr int WG_SIZE = 32;

/* Payload size: override with -m <bytes> on command line */
static size_t payload = 512;

struct perf_result3 {
    double std_wg_us; /* standard work_group */
    double dev_qp_us; /* device-level _qp */
    double wg_qp_us;  /* work_group _qp */
};

/* ========== Blocking PUT ========== */
static perf_result3 bench_put(sycl::queue &q, int mype, int npes, size_t nbytes)
{
    uint8_t *src = (uint8_t *) ishmem_calloc(1, nbytes);
    uint8_t *dst = (uint8_t *) ishmem_calloc(1, nbytes);
    int remote_pe = (mype + 1) % npes;
    perf_result3 r{};
    sycl::nd_range<1> ndr{sycl::range<1>{WG_SIZE}, sycl::range<1>{WG_SIZE}};

    /* --- standard work_group --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_work_group(dst, src, nbytes, remote_pe, grp);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    auto t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_work_group(dst, src, nbytes, remote_pe, grp);
         });
     }).wait_and_throw();
    auto t1 = std::chrono::high_resolution_clock::now();
    r.std_wg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- device-level QP-pinned --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_qp(dst, src, nbytes, remote_pe, 0);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_qp(dst, src, nbytes, remote_pe, 0);
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.dev_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- work_group QP-pinned --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.wg_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    ishmem_free(src);
    ishmem_free(dst);
    return r;
}

/* ========== NBI PUT + quiet ========== */
static perf_result3 bench_put_nbi(sycl::queue &q, int mype, int npes, size_t nbytes)
{
    uint8_t *src = (uint8_t *) ishmem_calloc(1, nbytes);
    uint8_t *dst = (uint8_t *) ishmem_calloc(1, nbytes);
    int remote_pe = (mype + 1) % npes;
    perf_result3 r{};
    sycl::nd_range<1> ndr{sycl::range<1>{WG_SIZE}, sycl::range<1>{WG_SIZE}};

    /* --- standard work_group --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_work_group(dst, src, nbytes, remote_pe, grp);
                 ishmemx_quiet_work_group(grp);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    auto t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_work_group(dst, src, nbytes, remote_pe, grp);
                 ishmemx_quiet_work_group(grp);
             }
         });
     }).wait_and_throw();
    auto t1 = std::chrono::high_resolution_clock::now();
    r.std_wg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- device-level QP-pinned --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_qp(dst, src, nbytes, remote_pe, 0);
                 ishmemx_quiet_qp(remote_pe, 0);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_qp(dst, src, nbytes, remote_pe, 0);
                 ishmemx_quiet_qp(remote_pe, 0);
             }
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.dev_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- work_group QP-pinned --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
                 ishmemx_quiet_work_group_qp(remote_pe, grp, 0);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
                 ishmemx_quiet_work_group_qp(remote_pe, grp, 0);
             }
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.wg_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    ishmem_free(src);
    ishmem_free(dst);
    return r;
}

/* ========== PUT + SIGNAL ========== */
static perf_result3 bench_put_signal(sycl::queue &q, int mype, int npes, size_t nbytes)
{
    uint8_t *src = (uint8_t *) ishmem_calloc(1, nbytes);
    uint8_t *dst = (uint8_t *) ishmem_calloc(1, nbytes);
    uint64_t *sig = (uint64_t *) ishmem_calloc(1, sizeof(uint64_t));
    int remote_pe = (mype + 1) % npes;
    perf_result3 r{};
    sycl::nd_range<1> ndr{sycl::range<1>{WG_SIZE}, sycl::range<1>{WG_SIZE}};

    /* --- standard work_group --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_signal_work_group(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET,
                                                  remote_pe, grp);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    auto t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_signal_work_group(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET,
                                                  remote_pe, grp);
         });
     }).wait_and_throw();
    auto t1 = std::chrono::high_resolution_clock::now();
    r.std_wg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- device-level QP-pinned --- */
    ishmem_barrier_all();
    q.memset(sig, 0, sizeof(uint64_t)).wait();
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_signal_qp(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET, remote_pe,
                                          0);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_signal_qp(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET, remote_pe,
                                          0);
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.dev_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- work_group QP-pinned --- */
    ishmem_barrier_all();
    q.memset(sig, 0, sizeof(uint64_t)).wait();
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++)
                 ishmemx_putmem_signal_work_group_qp(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET,
                                                     remote_pe, grp, 0);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++)
                 ishmemx_putmem_signal_work_group_qp(dst, src, nbytes, sig, 1UL, ISHMEM_SIGNAL_SET,
                                                     remote_pe, grp, 0);
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.wg_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    ishmem_free(src);
    ishmem_free(dst);
    ishmem_free(sig);
    return r;
}

/* ========== Quiet only (NBI batch then quiet) ========== */
static perf_result3 bench_quiet(sycl::queue &q, int mype, int npes, size_t nbytes)
{
    uint8_t *src = (uint8_t *) ishmem_calloc(1, nbytes);
    uint8_t *dst = (uint8_t *) ishmem_calloc(1, nbytes);
    int remote_pe = (mype + 1) % npes;
    perf_result3 r{};
    sycl::nd_range<1> ndr{sycl::range<1>{WG_SIZE}, sycl::range<1>{WG_SIZE}};

    /* --- standard work_group quiet --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_work_group(dst, src, nbytes, remote_pe, grp);
                 ishmemx_quiet_work_group(grp);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    auto t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_work_group(dst, src, nbytes, remote_pe, grp);
                 ishmemx_quiet_work_group(grp);
             }
         });
     }).wait_and_throw();
    auto t1 = std::chrono::high_resolution_clock::now();
    r.std_wg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- device-level quiet_qp --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_qp(dst, src, nbytes, remote_pe, 0);
                 ishmemx_quiet_qp(remote_pe, 0);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_qp(dst, src, nbytes, remote_pe, 0);
                 ishmemx_quiet_qp(remote_pe, 0);
             }
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.dev_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    /* --- work_group quiet_qp --- */
    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < WARMUP; i++) {
                 ishmemx_putmem_nbi_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
                 ishmemx_quiet_work_group_qp(remote_pe, grp, 0);
             }
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    t0 = std::chrono::high_resolution_clock::now();
    q.submit([&](sycl::handler &h) {
         h.parallel_for(ndr, [=](sycl::nd_item<1> it) {
             auto grp = it.get_group();
             for (int i = 0; i < ITERS; i++) {
                 ishmemx_putmem_nbi_work_group_qp(dst, src, nbytes, remote_pe, grp, 0);
                 ishmemx_quiet_work_group_qp(remote_pe, grp, 0);
             }
         });
     }).wait_and_throw();
    t1 = std::chrono::high_resolution_clock::now();
    r.wg_qp_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

    ishmem_free(src);
    ishmem_free(dst);
    return r;
}

int main(int argc, char *argv[])
{
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "-m" && i + 1 < argc)
            payload = static_cast<size_t>(std::atol(argv[++i]));
    }
    ishmem_init();
    sycl::queue q;
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    if (mype == 0) {
        std::cout << "Device: " << q.get_device().get_info<sycl::info::device::name>() << std::endl;
        std::printf("\n=== Work-Group QP-Pinned Performance (%zuB, %d iters, WG=%d) ===\n\n",
                    payload, ITERS, WG_SIZE);
        std::printf("%-22s %14s %14s %14s  %8s %8s\n", "Operation", "Std WG (us)", "Dev QP (us)",
                    "WG QP (us)", "WG/Dev", "WG_QP/Dev");
        std::printf("%-22s %14s %14s %14s  %8s %8s\n", "---------", "-----------", "-----------",
                    "-----------", "------", "---------");
    }

    auto print = [&](const char *name, perf_result3 r) {
        if (mype == 0)
            std::printf("%-22s %12.2f   %12.2f   %12.2f   %7.2fx %7.2fx\n", name, r.std_wg_us,
                        r.dev_qp_us, r.wg_qp_us, r.std_wg_us / r.dev_qp_us,
                        r.wg_qp_us / r.dev_qp_us);
    };

    ishmem_barrier_all();
    print("Blocking PUT", bench_put(q, mype, npes, payload));
    ishmem_barrier_all();
    print("NBI PUT+quiet", bench_put_nbi(q, mype, npes, payload));
    ishmem_barrier_all();
    print("PUT+SIGNAL", bench_put_signal(q, mype, npes, payload));
    ishmem_barrier_all();
    print("Quiet (NBI+quiet)", bench_quiet(q, mype, npes, payload));

    if (mype == 0) std::printf("\n");
    ishmem_finalize();
    return EXIT_SUCCESS;
}
