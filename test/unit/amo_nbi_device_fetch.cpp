/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Device-initiated non-blocking fetching AMOs on the next PE, fetching into device
 * memory that is not on the symmetric heap.  Compare-and-swap is in
 * amo_compare_swap_nbi. */

#include <common.h>

constexpr int num_ops = 7;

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

    uint64_t *w64 = (uint64_t *) ishmem_malloc(num_ops * sizeof(uint64_t));
    CHECK_ALLOC(w64);
    uint32_t *w32 = (uint32_t *) ishmem_malloc(num_ops * sizeof(uint32_t));
    CHECK_ALLOC(w32);
    uint64_t *f64 = sycl::malloc_device<uint64_t>(num_ops, q);
    CHECK_ALLOC(f64);
    uint32_t *f32 = sycl::malloc_device<uint32_t>(num_ops, q);
    CHECK_ALLOC(f32);

    /* Every word starts as 0x10 + PE, so each fetch returns the next PE's value */
    q.single_task([=]() {
         for (int i = 0; i < num_ops; ++i) {
             w64[i] = 0x10 + my_pe;
             w32[i] = 0x10 + my_pe;
             f64[i] = 0;
             f32[i] = 0;
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    q.single_task([=]() {
         ishmem_uint64_atomic_fetch_nbi(&f64[0], &w64[0], next_pe);
         ishmem_uint64_atomic_swap_nbi(&f64[1], &w64[1], 0x20, next_pe);
         ishmem_uint64_atomic_fetch_inc_nbi(&f64[2], &w64[2], next_pe);
         ishmem_uint64_atomic_fetch_add_nbi(&f64[3], &w64[3], 5, next_pe);
         ishmem_uint64_atomic_fetch_and_nbi(&f64[4], &w64[4], 0x1, next_pe);
         ishmem_uint64_atomic_fetch_or_nbi(&f64[5], &w64[5], 0x100, next_pe);
         ishmem_uint64_atomic_fetch_xor_nbi(&f64[6], &w64[6], 0x3, next_pe);

         ishmem_uint32_atomic_fetch_nbi(&f32[0], &w32[0], next_pe);
         ishmem_uint32_atomic_swap_nbi(&f32[1], &w32[1], 0x20, next_pe);
         ishmem_uint32_atomic_fetch_inc_nbi(&f32[2], &w32[2], next_pe);
         ishmem_uint32_atomic_fetch_add_nbi(&f32[3], &w32[3], 5, next_pe);
         ishmem_uint32_atomic_fetch_and_nbi(&f32[4], &w32[4], 0x1, next_pe);
         ishmem_uint32_atomic_fetch_or_nbi(&f32[5], &w32[5], 0x100, next_pe);
         ishmem_uint32_atomic_fetch_xor_nbi(&f32[6], &w32[6], 0x3, next_pe);
         ishmem_quiet();
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t got64[num_ops] = {};
    uint32_t got32[num_ops] = {};
    q.memcpy(got64, f64, sizeof(got64)).wait_and_throw();
    q.memcpy(got32, f32, sizeof(got32)).wait_and_throw();

    int errors = 0;
    const uint64_t old = 0x10 + next_pe;
    for (int i = 0; i < num_ops; ++i) {
        if (got64[i] != old) {
            std::printf("[%d] 64-bit op %d: fetched 0x%lx, expected 0x%lx\n", my_pe, i,
                        (unsigned long) got64[i], (unsigned long) old);
            ++errors;
        }
        if (got32[i] != static_cast<uint32_t>(old)) {
            std::printf("[%d] 32-bit op %d: fetched 0x%x, expected 0x%x\n", my_pe, i, got32[i],
                        static_cast<uint32_t>(old));
            ++errors;
        }
    }

    if (errors > 0) {
        std::cerr << "[ERROR] Validation check(s) failed: " << errors << std::endl;
        exit_code = 1;
    } else {
        std::cout << "No errors" << std::endl;
    }

    sycl::free(f32, q);
    sycl::free(f64, q);
    ishmem_free(w32);
    ishmem_free(w64);

    ishmem_finalize();

    return exit_code;
}
