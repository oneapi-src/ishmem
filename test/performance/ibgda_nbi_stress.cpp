/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * IBGDA-like NBI stress test:
 * - Multiple GPU kernels issue high-rate NBI put/get operations.
 * - Focus on queue full behavior (fallback to ring upcall).
 * - Measure throughput and correctness.
 * - Requires ISHMEM_IB_ENABLE_IBGDA=1 and ISHMEM_IBGDA_DIRECT_DOORBELL=1
 */

#include <common.h>
#include <chrono>
#include <iostream>
#include <cstring>
#include <algorithm>
#include <atomic>

/* Test configuration */
constexpr int ARRAY_SIZE = (1 << 20);   // 1M long elements
constexpr int BULK_OPS = 16;            // Number of concurrent NBI ops per kernel
constexpr int KERNEL_ITERATIONS = 100;  // Total NBI operations per PE

int main(int argc, char **argv)
{
    int exit_code = 0;

    ishmem_init();

    sycl::queue q;

    std::cout << "=== IBGDA NBI Stress Test ===" << std::endl;
    std::cout << "Selected GPU: " << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;

    int my_pe = ishmem_my_pe();
    int npes = ishmem_n_pes();

    if (npes < 2) {
        std::cerr << "This test requires at least 2 PEs" << std::endl;
        ishmem_finalize();
        return 1;
    }

    /* Allocate symmetric memory */
    long *src = (long *) ishmem_malloc(ARRAY_SIZE * sizeof(long));
    if (!src) {
        std::cerr << "Failed to allocate source buffer" << std::endl;
        ishmem_finalize();
        return 1;
    }

    long *dst = (long *) ishmem_malloc(ARRAY_SIZE * sizeof(long));
    if (!dst) {
        std::cerr << "Failed to allocate destination buffer" << std::endl;
        ishmem_free(src);
        ishmem_finalize();
        return 1;
    }

    /* Use atomic for thread-safe error counting */
    std::atomic<int> *errors = new std::atomic<int>(0);
    if (!errors) {
        std::cerr << "Failed to allocate error counter" << std::endl;
        ishmem_free(src);
        ishmem_free(dst);
        ishmem_finalize();
        return 1;
    }

    /* Initialize source with PE-specific pattern */
    auto e_init = q.submit([&](sycl::handler &h) {
        h.single_task([=]() {
            for (size_t i = 0; i < ARRAY_SIZE; ++i) {
                src[i] = static_cast<long>((static_cast<unsigned long>(my_pe) << 40) |
                                           static_cast<unsigned long>(i));
                dst[i] = 0xdeadbeef;
            }
        });
    });
    e_init.wait_and_throw();

    ishmem_barrier_all();

    /* Stress test: Issue many NBI operations with target PE = (my_pe + 1) % npes */
    int target_pe = (my_pe + 1) % npes;

    std::cout << "[PE " << my_pe << "] Target PE: " << target_pe << std::endl;

    /* Measure time for NBI operations */
    auto start = std::chrono::high_resolution_clock::now();

    auto e_nbi = q.submit([&](sycl::handler &h) {
        h.single_task([=]() {
            /* Issue multiple PUT_NBI operations */
            for (int iter = 0; iter < KERNEL_ITERATIONS; ++iter) {
                /* Unroll several NBI ops to allow better pipeline overlap */
                for (int b = 0; b < BULK_OPS; ++b) {
                    const size_t offset =
                        (static_cast<size_t>(iter) * static_cast<size_t>(BULK_OPS) +
                         static_cast<size_t>(b)) %
                        ARRAY_SIZE;
                    /* Each iteration targets different address to reduce contention */
                    const size_t src_off =
                        (offset + static_cast<size_t>(b) * static_cast<size_t>(1024)) % ARRAY_SIZE;
                    const size_t dst_off =
                        (offset + static_cast<size_t>(b) * static_cast<size_t>(1024)) % ARRAY_SIZE;

                    ishmem_long_put_nbi(&dst[dst_off], &src[src_off], 1, target_pe);
                }
                /* Allow some queuing before quiet to test WQ depth */
                if ((iter + 1) % 4 == 0) {
                    ishmem_quiet();
                }
            }
            ishmem_quiet();

            /* Issue multiple GET_NBI operations */
            for (int iter = 0; iter < KERNEL_ITERATIONS; ++iter) {
                for (int b = 0; b < BULK_OPS; ++b) {
                    const size_t offset =
                        (static_cast<size_t>(iter) * static_cast<size_t>(BULK_OPS) +
                         static_cast<size_t>(b)) %
                        ARRAY_SIZE;
                    const size_t src_off =
                        (offset + static_cast<size_t>(b) * static_cast<size_t>(256)) % ARRAY_SIZE;
                    const size_t dst_off =
                        (offset + static_cast<size_t>(b) * static_cast<size_t>(256)) % ARRAY_SIZE;

                    ishmem_long_get_nbi(&dst[dst_off], &src[src_off], 1, target_pe);
                }
                if ((iter + 1) % 4 == 0) {
                    ishmem_quiet();
                }
            }
            ishmem_quiet();
        });
    });

    e_nbi.wait_and_throw();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();

    /* Barrier to ensure all PEs finish before validation */
    ishmem_barrier_all();

    /* Validate: Check that received data matches expected pattern */
    auto e_validate = q.submit([&](sycl::handler &h) {
        h.single_task([=]() {
            int err = 0;
            /* Sample validation: check first 1% of received data */
            for (size_t i = 0; i < ARRAY_SIZE / 100; ++i) {
                const long expected = static_cast<long>(
                    (static_cast<unsigned long>(target_pe) << 40) | static_cast<unsigned long>(i));
                if (dst[i] != expected && dst[i] != 0xdeadbeef) {
                    err++;
                }
            }
            if (err > 0) {
                /* Try to atomically set error counter if not already set */
                int expected_val = 0;
                errors->compare_exchange_strong(expected_val, err);
            }
        });
    });

    e_validate.wait_and_throw();

    /* Report results */
    int total_ops = KERNEL_ITERATIONS * BULK_OPS * 2; /* PUT + GET */
    const double duration_us_d = static_cast<double>(duration_us);
    double throughput_kops =
        (static_cast<double>(total_ops) * 1e6) / (duration_us_d * 1024.0); /* KOPS = 1000 ops */

    std::cout << "[PE " << my_pe << "] "
              << "Operations: " << total_ops << " | "
              << "Time: " << duration_us << " us | "
              << "Throughput: " << throughput_kops << " KOPS" << std::endl;

    if (errors->load() > 0) {
        std::cerr << "[PE " << my_pe << "] Validation failed with " << errors->load() << " errors"
                  << std::endl;
        exit_code = 1;
    }

    /* Print brief IBGDA statistics if available */
    std::cout << "[PE " << my_pe << "] Barrier and finalize..." << std::endl;

    /* Cleanup */
    ishmem_barrier_all();
    ishmem_free(src);
    ishmem_free(dst);
    delete errors;
    ishmem_finalize();

    return exit_code;
}
