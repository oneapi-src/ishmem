/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Blocking per-QP puts from every work-item of a work-group, to the next PE and then to the
 * own PE: ishmemx_putmem_qp and ishmemx_putmem_signal_qp, each work-item with its own data and
 * signal words, all on QP 0 */

#include <common.h>

constexpr size_t num_items = 32;

int main(int argc, char **argv)
{
    int exit_code = 0;

    sycl::queue q{sycl::property::queue::in_order()};

    std::cout << "Selected device: " << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;
    std::cout << "Selected vendor: " << q.get_device().get_info<sycl::info::device::vendor>()
              << std::endl;

    ishmem_init();

    int my_pe = ishmem_my_pe();
    int npes = ishmem_n_pes();
    int next_pe = (my_pe + 1) % npes;
    int prev_pe = (my_pe + npes - 1) % npes;

    long *src = (long *) ishmem_malloc(num_items * sizeof(long));
    CHECK_ALLOC(src);
    long *dst = (long *) ishmem_calloc(2 * num_items, sizeof(long));
    CHECK_ALLOC(dst);
    uint64_t *sig = (uint64_t *) ishmem_calloc(num_items, sizeof(uint64_t));
    CHECK_ALLOC(sig);

    q.parallel_for(sycl::range<1>(num_items), [=](sycl::id<1> i) {
         src[i] = 1000 * my_pe + static_cast<long>(i);
     }).wait_and_throw();

    int errors = 0;
    for (int target : {next_pe, my_pe}) {
        const int source = (target == my_pe) ? my_pe : prev_pe;
        q.memset(dst, 0, 2 * num_items * sizeof(long)).wait_and_throw();
        q.memset(sig, 0, num_items * sizeof(uint64_t)).wait_and_throw();
        ishmem_barrier_all();

        /* putmem_qp into the first half, putmem_signal_qp into the second */
        q.parallel_for(sycl::nd_range<1>{num_items, num_items}, [=](sycl::nd_item<1> it) {
             size_t i = it.get_global_id(0);
             ishmemx_putmem_qp(&dst[i], &src[i], sizeof(long), target, 0);
             ishmemx_putmem_signal_qp(&dst[num_items + i], &src[i], sizeof(long), &sig[i], 1,
                                      ISHMEM_SIGNAL_SET, target, 0);
         }).wait_and_throw();
        ishmem_barrier_all();

        long got[2 * num_items] = {};
        uint64_t got_sig[num_items] = {};
        q.memcpy(got, dst, sizeof(got)).wait_and_throw();
        q.memcpy(got_sig, sig, sizeof(got_sig)).wait_and_throw();

        for (size_t i = 0; i < 2 * num_items; ++i) {
            const long want = 1000 * source + static_cast<long>(i % num_items);
            if (got[i] != want) {
                std::printf("[%d] target %d, slot %zu: data %ld (expected %ld)\n", my_pe, target, i,
                            got[i], want);
                ++errors;
            }
        }
        for (size_t i = 0; i < num_items; ++i) {
            if (got_sig[i] != 1) {
                std::printf("[%d] target %d, signal %zu: %lu (expected 1)\n", my_pe, target, i,
                            (unsigned long) got_sig[i]);
                ++errors;
            }
        }
    }

    if (errors > 0) {
        std::cerr << "[ERROR] Validation check(s) failed: " << errors << std::endl;
        exit_code = 1;
    } else {
        std::cout << "No errors" << std::endl;
    }

    ishmem_free(sig);
    ishmem_free(dst);
    ishmem_free(src);

    ishmem_finalize();

    return exit_code;
}
