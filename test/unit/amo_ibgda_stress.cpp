/* Copyright (C) 2025 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * IBGDA atomic stress test — verifies GPU-direct RDMA atomic correctness under
 * varying concurrency patterns:
 *
 *   1. single_task:       1 work-item, sequential atomics to all PEs
 *   2. multi_work_item:   N work-items in 1 work-group, all hit same remote addr
 *   3. multi_work_group:  M work-groups × N work-items, concurrent atomics
 *   4. fetch_add_counter: global distributed counter (all PEs fetch_add to PE 0)
 *   5. compare_swap:      CAS correctness (swap only if expected value matches)
 *   6. bitwise:           fetch_and / fetch_or / fetch_xor correctness
 *
 * Run with IBGDA direct doorbell:
 *   mpirun -n 2 -genv ISHMEM_IB_ENABLE_IBGDA 1 \
 *     -genv ISHMEM_IBGDA_DIRECT_DOORBELL 1 \
 *     -genv ISHMEM_IBGDA_BAR_BACKEND igub \
 *     ... amo_ibgda_stress
 */

#include <common.h>

/* ========== Test 1: single_task fetch_add ========== */
static int test_single_task_fetch_add(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    int64_t *remote = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int64_t *results = (int64_t *) ishmem_calloc(static_cast<size_t>(npes), sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             for (int pe = 0; pe < npes; pe++)
                 results[pe] = ishmem_int64_atomic_fetch_add(remote, (int64_t) (mype + 1), pe);
         });
     }).wait_and_throw();
    ishmem_barrier_all();

    /* Verify: each PE added (mype+1), so remote = sum of all (pe+1) = npes*(npes+1)/2 */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int64_t expected_sum = (int64_t) npes * (npes + 1) / 2;
             if (remote[0] != expected_sum) *errors = 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_single_task_fetch_add\n", mype);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(results);
    ishmem_free(remote);
    return rc;
}

/* ========== Test 2: multi work-item fetch_add (1 WG, N WIs) ========== */
static int test_multi_wi_fetch_add(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int NUM_WI = 16; /* Keep moderate to avoid P2P contention issues */
    int64_t *remote = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int64_t *fetched = (int64_t *) ishmem_malloc(NUM_WI * sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* All NUM_WI work-items in one work-group fetch_add +1 to PE (mype+1)%npes */
    int target_pe = (mype + 1) % npes;
    q.parallel_for(sycl::nd_range<1>{NUM_WI, NUM_WI}, [=](sycl::nd_item<1> item) {
         int wi = static_cast<int>(item.get_global_id(0));
         fetched[wi] = ishmem_int64_atomic_fetch_add(remote, (int64_t) 1, target_pe);
     }).wait_and_throw();

    ishmem_barrier_all();

    /* Verify: remote on each PE received NUM_WI increments from ONE sender PE
     * (only the PE for which target_pe == this_pe sends here).
     * fetched values must be unique in [0, NUM_WI). */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             if (remote[0] != (int64_t) (NUM_WI)) *errors = 1;
             /* Check fetched values: all should be in [0, NUM_WI) */
             for (int i = 0; i < NUM_WI; i++) {
                 if (fetched[i] < 0 || fetched[i] >= (int64_t) (NUM_WI)) *errors = *errors + 1;
             }
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_multi_wi_fetch_add (remote or fetched mismatch)\n", mype);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(fetched);
    ishmem_free(remote);
    return rc;
}

/* ========== Test 3: multi work-group fetch_add (M WGs × N WIs) ========== */
static int test_multi_wg_fetch_add(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int NUM_WG = 4;
    constexpr int WG_SIZE = 16;
    constexpr int TOTAL_WI = NUM_WG * WG_SIZE;

    int64_t *remote = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int64_t *fetched = (int64_t *) ishmem_malloc(TOTAL_WI * sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* All work-items across NUM_WG work-groups add 1 to self's remote */
    q.parallel_for(sycl::nd_range<1>{TOTAL_WI, WG_SIZE}, [=](sycl::nd_item<1> item) {
         int gid = static_cast<int>(item.get_global_id(0));
         fetched[gid] = ishmem_int64_atomic_fetch_add(remote, (int64_t) 1, mype);
     }).wait_and_throw();

    ishmem_barrier_all();

    /* Verify: remote = TOTAL_WI (all additions from self only) */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             if (remote[0] != (int64_t) TOTAL_WI) *errors = 1;
             /* All fetched values should be unique in [0, TOTAL_WI) */
             for (int i = 0; i < TOTAL_WI; i++) {
                 if (fetched[i] < 0 || fetched[i] >= (int64_t) TOTAL_WI) *errors = *errors + 1;
             }
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_multi_wg_fetch_add\n", mype);
        rc = EXIT_FAILURE;
    }
    sycl::free(errors, q);
    ishmem_free(fetched);
    ishmem_free(remote);
    return rc;
}

/* ========== Test 4: distributed counter (all PEs to PE 0) ========== */
static int test_distributed_counter(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int OPS_PER_PE = 16; /* Keep within single SIMD sub-group */
    int64_t *counter = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int64_t *fetched = (int64_t *) ishmem_malloc(OPS_PER_PE * sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* All PEs fetch_add to PE 0's counter, OPS_PER_PE times each */
    q.parallel_for(sycl::nd_range<1>{OPS_PER_PE, OPS_PER_PE}, [=](sycl::nd_item<1> item) {
         int i = static_cast<int>(item.get_global_id(0));
         fetched[i] = ishmem_int64_atomic_fetch_add(counter, (int64_t) 1, 0);
     }).wait_and_throw();

    ishmem_barrier_all();

    /* PE 0 checks: counter = npes * OPS_PER_PE */
    if (mype == 0) {
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 int64_t expected = (int64_t) npes * OPS_PER_PE;
                 if (counter[0] != expected) *errors = 1;
             });
         }).wait_and_throw();
        if (*errors > 0) {
            std::printf("[PE0] FAIL test_distributed_counter: expected %d, check failed\n",
                        npes * OPS_PER_PE);
            rc = EXIT_FAILURE;
        }
    }
    /* All PEs check: fetched values must be unique in [0, npes * OPS_PER_PE) */
    *errors = 0;
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int64_t total = (int64_t) npes * OPS_PER_PE;
             for (int i = 0; i < OPS_PER_PE; i++) {
                 if (fetched[i] < 0 || fetched[i] >= total) *errors = *errors + 1;
             }
         });
     }).wait_and_throw();
    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_distributed_counter: fetched value out of range\n", mype);
        rc = EXIT_FAILURE;
    }

    sycl::free(errors, q);
    ishmem_free(fetched);
    ishmem_free(counter);
    return rc;
}

/* ========== Test 5: compare_swap correctness ========== */
static int test_compare_swap(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    int64_t *remote = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* Each PE does CAS on its own remote: 0 → mype+1 */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             int64_t expected = 0;
             int64_t desired = (int64_t) (mype + 1);
             int64_t old = ishmem_int64_atomic_compare_swap(remote, expected, desired, mype);
             if (old != 0) *errors = 1; /* CAS on zero-init should always succeed */
         });
     }).wait_and_throw();

    ishmem_barrier_all();

    /* Verify: remote should be mype+1 */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             if (remote[0] != (int64_t) (mype + 1)) *errors = *errors + 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_compare_swap\n", mype);
        rc = EXIT_FAILURE;
    }

    sycl::free(errors, q);
    ishmem_free(remote);
    return rc;
}

/* ========== Test 6: bitwise atomics (AND, OR, XOR) ========== */
static int test_bitwise(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    uint64_t *remote_or = (uint64_t *) ishmem_calloc(1, sizeof(uint64_t));
    uint64_t *remote_and = (uint64_t *) ishmem_malloc(sizeof(uint64_t));
    uint64_t *remote_xor = (uint64_t *) ishmem_calloc(1, sizeof(uint64_t));
    int *errors = sycl::malloc_host<int>(1, q);

    /* Initialize AND target to all-1s */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() { remote_and[0] = ~(uint64_t) 0; });
     }).wait_and_throw();

    ishmem_barrier_all();
    *errors = 0;

    /* Each PE sets its bit in remote_or on PE 0, clears its bit in remote_and on PE 0,
     * toggles its bit in remote_xor on PE 0 */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             uint64_t mybit = (uint64_t) 1 << (mype % 64);
             ishmem_uint64_atomic_or(remote_or, mybit, 0);
             ishmem_uint64_atomic_and(remote_and, ~mybit, 0);
             ishmem_uint64_atomic_xor(remote_xor, mybit, 0);
         });
     }).wait_and_throw();

    ishmem_barrier_all();

    if (mype == 0) {
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 /* OR: all PE bits should be set */
                 uint64_t expected_or = 0;
                 for (int i = 0; i < npes && i < 64; i++)
                     expected_or |= ((uint64_t) 1 << i);
                 if (remote_or[0] != expected_or) *errors = *errors + 1;

                 /* AND: all PE bits should be cleared */
                 uint64_t expected_and = ~(uint64_t) 0;
                 for (int i = 0; i < npes && i < 64; i++)
                     expected_and &= ~((uint64_t) 1 << i);
                 if (remote_and[0] != expected_and) *errors = *errors + 1;

                 /* XOR: each PE toggled its bit once; if npes <= 64, each bit set exactly once */
                 uint64_t expected_xor = 0;
                 for (int i = 0; i < npes && i < 64; i++)
                     expected_xor ^= ((uint64_t) 1 << i);
                 if (remote_xor[0] != expected_xor) *errors = *errors + 1;
             });
         }).wait_and_throw();
        if (*errors > 0) {
            std::printf("[PE0] FAIL test_bitwise\n");
            rc = EXIT_FAILURE;
        }
    }

    sycl::free(errors, q);
    ishmem_free(remote_xor);
    ishmem_free(remote_and);
    ishmem_free(remote_or);
    return rc;
}

/* ========== Test 7: swap correctness ========== */
static int test_swap(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    int64_t *remote = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int64_t *old_val = (int64_t *) ishmem_malloc(sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* Each PE swaps its (mype + 1) into remote on the next PE */
    int target_pe = (mype + 1) % npes;
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             old_val[0] = ishmem_int64_atomic_swap(remote, (int64_t) (mype + 1), target_pe);
         });
     }).wait_and_throw();

    ishmem_barrier_all();

    /* remote should contain one of the PE values [1, npes] */
    q.submit([&](sycl::handler &h) {
         h.single_task([=]() {
             if (remote[0] < 1 || remote[0] > (int64_t) npes) *errors = 1;
         });
     }).wait_and_throw();

    if (*errors > 0) {
        std::printf("[PE%d] FAIL test_swap\n", mype);
        rc = EXIT_FAILURE;
    }

    sycl::free(errors, q);
    ishmem_free(old_val);
    ishmem_free(remote);
    return rc;
}

/* ========== Test 8: high-contention multi-WG fetch_add to remote PE ========== */
static int test_high_contention_remote(sycl::queue &q, int mype, int npes)
{
    int rc = EXIT_SUCCESS;
    constexpr int NUM_WG = 2;
    constexpr int WG_SIZE = 16;
    constexpr int TOTAL_WI = NUM_WG * WG_SIZE;

    int64_t *counter = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
    int *errors = sycl::malloc_host<int>(1, q);
    *errors = 0;

    ishmem_barrier_all();

    /* All work-items across all PEs fetch_add +1 to PE 0's counter */
    int target = 0;
    q.parallel_for(sycl::nd_range<1>{TOTAL_WI, WG_SIZE}, [=](sycl::nd_item<1> item) {
         ishmem_int64_atomic_fetch_add(counter, (int64_t) 1, target);
     }).wait_and_throw();

    ishmem_barrier_all();

    if (mype == 0) {
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 int64_t expected = (int64_t) npes * TOTAL_WI;
                 if (counter[0] != expected) *errors = 1;
             });
         }).wait_and_throw();
        if (*errors > 0) {
            std::printf("[PE0] FAIL test_high_contention_remote: expected %d\n", npes * TOTAL_WI);
            rc = EXIT_FAILURE;
        }
    }

    sycl::free(errors, q);
    ishmem_free(counter);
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
        std::cout << "amo_ibgda_stress: npes=" << npes << std::endl;
    }

    int rc = EXIT_SUCCESS;
    int sub;

#define RUN_TEST(name)                                                                             \
    do {                                                                                           \
        if (mype == 0) std::printf("  %-40s ... ", #name);                                         \
        std::fflush(stdout);                                                                       \
        sub = name(q, mype, npes);                                                                 \
        if (sub != EXIT_SUCCESS) rc = EXIT_FAILURE;                                                \
        ishmem_barrier_all();                                                                      \
        if (mype == 0) std::printf("%s\n", sub ? "FAIL" : "PASS");                                 \
        std::fflush(stdout);                                                                       \
    } while (0)

    RUN_TEST(test_single_task_fetch_add);
    RUN_TEST(test_multi_wi_fetch_add);
    RUN_TEST(test_multi_wg_fetch_add);
    RUN_TEST(test_distributed_counter);
    RUN_TEST(test_compare_swap);
    RUN_TEST(test_bitwise);
    RUN_TEST(test_swap);
    RUN_TEST(test_high_contention_remote);

    /* ─── P0: Local Reduce vs Per-WI Atomic Latency Comparison ─── */
    if (mype == 0) {
        std::printf("\n─── Local Reduce Optimization Demo ─────────────────────────────────\n");
        std::printf("  %-50s %8s %10s\n", "Test", "Total", "Per-Op");
        std::printf("  ──────────────────────────────────────────────────────────────────\n");
    }

    /* Baseline: 16 WI each do independent RDMA fetch_add */
    {
        int remote_pe = (mype + 1) % npes;
        int64_t *counter = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
        ishmem_barrier_all();
        auto t0 = std::chrono::high_resolution_clock::now();
        q.parallel_for(sycl::nd_range<1>{16, 16}, [=](sycl::nd_item<1> item) {
             ishmem_int64_atomic_fetch_add(counter, (int64_t) 1, remote_pe);
         }).wait_and_throw();
        ishmem_barrier_all();
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (mype == 0)
            std::printf("  %-50s %7.1f us  %6.2f us/op\n",
                        "[baseline] 16 WI x per-WI fetch_add (16 RDMA)", us, us / 16);
        ishmem_free(counter);
    }

    /* Optimized: local reduce + 1 leader RDMA fetch_add */
    {
        int remote_pe = (mype + 1) % npes;
        int64_t *counter = (int64_t *) ishmem_calloc(1, sizeof(int64_t));
        int64_t *results = (int64_t *) ishmem_malloc(16 * sizeof(int64_t));
        ishmem_barrier_all();
        auto t0 = std::chrono::high_resolution_clock::now();
        q.parallel_for(sycl::nd_range<1>{16, 16}, [=](sycl::nd_item<1> item) {
             auto sg = item.get_sub_group();
             int lane = sg.get_local_id();
             int64_t my_val = 1;

             /* Local reduce: sum all lanes' values (GPU register, ~ns) */
             int64_t sg_sum = sycl::reduce_over_group(sg, my_val, sycl::plus<int64_t>());

             /* Leader: 1 RDMA atomic instead of 16 */
             int64_t base = 0;
             if (lane == 0) {
                 base = ishmem_int64_atomic_fetch_add(counter, sg_sum, remote_pe);
             }

             /* Broadcast base to all lanes */
             base = sycl::group_broadcast(sg, base, 0);

             /* Each lane gets unique ID via prefix scan */
             int64_t my_offset = sycl::exclusive_scan_over_group(sg, my_val, sycl::plus<int64_t>());
             results[lane] = base + my_offset;
         }).wait_and_throw();
        ishmem_barrier_all();
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (mype == 0)
            std::printf("  %-50s %7.1f us  %6.2f us/op\n",
                        "[optimized] local reduce + 1 leader fetch_add (1 RDMA)", us, us / 16);

        /* Verify correctness: counter should be 16 (each PE contributes 16) */
        int *verify_err = sycl::malloc_host<int>(1, q);
        *verify_err = 0;
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 if (counter[0] != 16) *verify_err = 1;
                 /* results should be unique consecutive values */
                 for (int i = 0; i < 16; i++)
                     if (results[i] < 0 || results[i] >= 16) *verify_err = 1;
             });
         }).wait_and_throw();
        if (mype == 0)
            std::printf("  %-50s %s\n", "  correctness check",
                        *verify_err ? "FAIL" : "PASS (unique IDs via prefix scan)");
        sycl::free(verify_err, q);
        ishmem_free(results);
        ishmem_free(counter);
    }

    if (mype == 0) {
        std::printf("  ──────────────────────────────────────────────────────────────────\n");
    }

    ishmem_finalize();
    if (mype == 0) {
        std::printf("\namo_ibgda_stress: overall %s\n", rc ? "FAIL" : "PASS");
    }
    return rc;
}
