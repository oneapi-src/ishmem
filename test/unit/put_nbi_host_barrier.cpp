/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Host-initiated non-blocking puts from the symmetric heap to the next PE, completed only by
 * ishmem_barrier_all: the barrier must complete them before any PE leaves it */

#include <common.h>

constexpr size_t max_elems = 4 * 1024 * 1024;
constexpr int iters = 4;

int main(int argc, char **argv)
{
    int exit_code = 0;

    sycl::queue q;

    std::cout << "Selected device: " << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;
    std::cout << "Selected vendor: " << q.get_device().get_info<sycl::info::device::vendor>()
              << std::endl;

    ishmem_init();

    int my_pe = ishmem_my_pe();
    int npes = ishmem_n_pes();
    int next_pe = (my_pe + 1) % npes;
    int prev_pe = (my_pe + npes - 1) % npes;

    long *src = (long *) ishmem_malloc(max_elems * sizeof(long));
    CHECK_ALLOC(src);
    long *dst = (long *) ishmem_malloc(max_elems * sizeof(long));
    CHECK_ALLOC(dst);
    int *errors = sycl::malloc_host<int>(1, q);
    CHECK_ALLOC(errors);
    *errors = 0;

    for (size_t nelems = 1; nelems <= max_elems; nelems *= 16) {
        for (int iter = 0; iter < iters; ++iter) {
            const long tag = static_cast<long>(nelems) * 100 + iter;
            q.parallel_for(sycl::range<1>(nelems), [=](sycl::id<1> i) {
                 src[i] = tag * 10 + my_pe;
                 dst[i] = -1;
             }).wait_and_throw();
            ishmem_barrier_all();

            ishmem_putmem_nbi(dst, src, nelems * sizeof(long), next_pe);
            ishmem_barrier_all();

            const long want = tag * 10 + prev_pe;
            q.parallel_for(sycl::range<1>(nelems), [=](sycl::id<1> i) {
                 if (dst[i] != want) {
                     sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                      sycl::access::address_space::generic_space>(*errors)
                         .fetch_add(1);
                 }
             }).wait_and_throw();
            if (*errors > 0) {
                std::printf("[%d] %zu elements, iteration %d: %d not delivered by the barrier\n",
                            my_pe, nelems, iter, *errors);
                exit_code = 1;
                *errors = 0;
            }
        }
    }

    if (exit_code != 0) {
        std::cerr << "[ERROR] Validation check(s) failed" << std::endl;
    } else {
        std::cout << "No errors" << std::endl;
    }

    sycl::free(errors, q);
    ishmem_free(dst);
    ishmem_free(src);

    ishmem_finalize();

    return exit_code;
}
