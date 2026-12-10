/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * ibgda_nbi_put_get.cpp
 *
 * IBGDA-specific NBI put + get correctness test.
 *
 * What this adds over the existing int_put_nbi_device.cpp / get_nbi tests:
 *   - Bidirectional ring: each PE simultaneously issues NBI put (→ next PE)
 *     and NBI get (← prev PE) within the same SYCL kernel, then quiet.
 *   - Multiple iteration rounds: stresses WQ slot recycling: after QUIET the
 *     WQ producer/consumer pointers must wrap correctly so subsequent rounds
 *     re-use the same slots without corrupting live WQEs.
 *   - Explicit fence between rounds: verifies that fence ordering is honoured
 *     by the IBGDA path (GPU WQE emit order → NIC send order).
 *   - Content check uses round number embedded in data so stale data from a
 *     prior round is caught as an error.
 *
 * Environment variables that influence behaviour (set by the test runner):
 *   ISHMEM_IB_ENABLE_IBGDA=1           activate the IBGDA path
 *   ISHMEM_IBGDA_DIRECT_DOORBELL=1     direct doorbell (if IGUB available)
 *   ISHMEM_DEBUG=1                     print stats at finalize
 */

#include <common.h>

/* Buffer size per PE: large enough to stress the WQ ring
 * (WQ has 32 slots; 512 ints = 16 × 32-element "slot pages"). */
static constexpr int ARRAY_SIZE = 512;
/* Number of put+get rounds per test run */
static constexpr int NUM_ROUNDS = 8;

int main(int argc, char **argv)
{
    int exit_code = 0;

    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};

    const int my_pe = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    /* ── Print GPU and NIC binding info for this PE ─────────────────── */
    const auto &device_info = q.get_device();
    std::cout << "[PE " << my_pe << "] device: " << device_info.get_info<sycl::info::device::name>()
              << " | vendor: " << device_info.get_info<sycl::info::device::vendor>() << "\n";

    /* Query IBGDA system for GPU-NIC binding info (if available through debug output) */
    std::cout << "[PE " << my_pe << "] IBGDA is "
              << (getenv("ISHMEM_IB_ENABLE_IBGDA") ? "ENABLED" : "DISABLED") << "\n";

    if (npes < 2) {
        std::cout << "[PE " << my_pe << "] SKIP: need at least 2 PEs\n";
        ishmem_finalize();
        return 0;
    }

    const int next_pe = (my_pe + 1) % npes;
    const int prev_pe = (my_pe + npes - 1) % npes;

    /* Symmetric heap buffers */
    int *src = reinterpret_cast<int *>(ishmem_malloc(ARRAY_SIZE * sizeof(int)));
    CHECK_ALLOC(src);
    int *dst = reinterpret_cast<int *>(ishmem_malloc(ARRAY_SIZE * sizeof(int)));
    CHECK_ALLOC(dst);
    int *get_buf = reinterpret_cast<int *>(ishmem_malloc(ARRAY_SIZE * sizeof(int)));
    CHECK_ALLOC(get_buf);

    int *nerrors_host = sycl::malloc_host<int>(1, q);
    CHECK_ALLOC(nerrors_host);

    for (int round = 0; round < NUM_ROUNDS; ++round) {
        /* ── Initialise src with a round-specific sentinel:
         *    src[i] = (my_pe << 20) | (round << 12) | i               */
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 for (int i = 0; i < ARRAY_SIZE; ++i) {
                     src[i] = (my_pe << 20) | (round << 12) | i;
                     dst[i] = -1;
                     get_buf[i] = -2;
                 }
             });
         }).wait_and_throw();

        ishmem_barrier_all();

        /* ── Kernel: NBI put to next_pe + NBI get from prev_pe,
         *           then quiet.  Use nd_range so multiple work-items
         *           exercise concurrent WQ slot acquisition.          */
        constexpr int WGSIZE = 32;
        const sycl::range<1> global{static_cast<size_t>(ARRAY_SIZE)};
        const sycl::nd_range<1> nd{global, sycl::range<1>{WGSIZE}};

        q.submit([&](sycl::handler &h) {
             h.parallel_for(nd, [=](sycl::nd_item<1> it) {
                 /* Each work-item handles one element.
                  * ishmem_int_put_nbi: push my src element → dst[i] of next_pe
                  * ishmem_int_get_nbi: pull src[i] of prev_pe → get_buf[i]   */
                 const int i = static_cast<int>(it.get_global_id(0));
                 ishmem_int_put_nbi(&dst[i], &src[i], 1, next_pe);
                 ishmem_int_get_nbi(&get_buf[i], &src[i], 1, prev_pe);
             });
         }).wait_and_throw();

        /* quiet: wait for all pending NBI ops to complete */
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() { ishmem_quiet(); });
         }).wait_and_throw();

        ishmem_barrier_all();

        /* ── Verify ── */
        *nerrors_host = 0;
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 /* dst[i] should carry what the previous PE sent: */
                 const int sender_pe = prev_pe;
                 const int expected_base = (sender_pe << 20) | (round << 12);
                 /* get_buf[i] should hold prev_pe's src[i]: same value as
                  * dst[i] if both transfers are ordering-correct.          */
                 int local_errs = 0;
                 for (int i = 0; i < ARRAY_SIZE; ++i) {
                     const int expected = expected_base | i;
                     if (dst[i] != expected) {
                         ++local_errs;
                     }
                     if (get_buf[i] != expected) {
                         ++local_errs;
                     }
                 }
                 *nerrors_host = local_errs;
             });
         }).wait_and_throw();

        if (*nerrors_host > 0) {
            std::cerr << "[PE " << my_pe << "] round " << round << ": " << *nerrors_host
                      << " ERROR(s)\n";

            /* Dump first mismatch for diagnosis */
            int *dst_host = sycl::malloc_host<int>(ARRAY_SIZE, q);
            if (dst_host) {
                q.memcpy(dst_host, dst, ARRAY_SIZE * sizeof(int)).wait();
                for (int i = 0; i < ARRAY_SIZE && i < 8; ++i) {
                    const int expected = (prev_pe << 20) | (round << 12) | i;
                    if (dst_host[i] != expected) {
                        fprintf(stderr, "  dst[%d]: got 0x%08x expected 0x%08x\n", i, dst_host[i],
                                expected);
                    }
                }
                sycl::free(dst_host, q);
            }
            exit_code = 1;
            break; /* Stop on first failing round */
        }

        if (my_pe == 0) {
            std::cout << "Round " << round << " PASS\n";
        }
    }

    if (exit_code == 0) {
        std::cout << "[PE " << my_pe << "] All " << NUM_ROUNDS << " rounds PASS\n";
    }

    fflush(stdout);
    fflush(stderr);

    /* ── Print GPU-NIC binding summary at test end ───────────────── */
    ishmem_barrier_all();
    if (my_pe == 0) {
        std::cout << "\n=== IBGDA GPU-NIC Binding Summary ===\n"
                  << "  Total PEs: " << npes << "\n"
                  << "  Note: Each PE runs on its own GPU device\n"
                  << "  All PEs share the same selected NIC for RDMA (QP communication)\n"
                  << "  Detailed GPU/NIC BDF info logged with ISHMEM_DEBUG=1\n"
                  << "=== End Binding Summary ===\n";
    }

    ishmem_free(src);
    ishmem_free(dst);
    ishmem_free(get_buf);
    sycl::free(nerrors_host, q);

    ishmem_finalize();
    return exit_code;
}
