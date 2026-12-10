/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Blocking put-with-signal (SIGNAL_SET) from every work-item of a work-group to the
 * next PE, each work-item with its own data and signal words */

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
    long *dst = (long *) ishmem_calloc(num_items, sizeof(long));
    CHECK_ALLOC(dst);
    uint64_t *sig = (uint64_t *) ishmem_calloc(num_items, sizeof(uint64_t));
    CHECK_ALLOC(sig);

    q.parallel_for(sycl::range<1>(num_items), [=](sycl::id<1> i) {
         src[i] = 1000 * my_pe + static_cast<long>(i);
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{num_items, num_items}, [=](sycl::nd_item<1> it) {
         size_t i = it.get_global_id(0);
         ishmem_long_put_signal(&dst[i], &src[i], 1, &sig[i], 1, ISHMEM_SIGNAL_SET, next_pe);
     }).wait_and_throw();
    ishmem_barrier_all();

    long got[num_items] = {};
    uint64_t got_sig[num_items] = {};
    q.memcpy(got, dst, sizeof(got)).wait_and_throw();
    q.memcpy(got_sig, sig, sizeof(got_sig)).wait_and_throw();

    int errors = 0;
    for (size_t i = 0; i < num_items; ++i) {
        const long want = 1000 * prev_pe + static_cast<long>(i);
        const uint64_t want_sig = 1;
        if (got[i] != want || got_sig[i] != want_sig) {
            std::printf("[%d] slot %zu: data %ld (expected %ld), signal %lu (expected %lu)\n",
                        my_pe, i, got[i], want, (unsigned long) got_sig[i],
                        (unsigned long) want_sig);
            ++errors;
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
