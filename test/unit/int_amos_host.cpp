/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Host-initiated AMOs: one of each operation on the next PE, contended updates on
 * PE 0, and own-PE reads of what the previous PE wrote.  Compare-and-swap is in
 * int_amos_host_compare_swap. */

#include <common.h>

constexpr int num_words = 8;
constexpr int num_iters = 500;

#define CHECK_EQ(actual, expected, fmt)                                                            \
    do {                                                                                           \
        if (!((actual) == (expected))) {                                                           \
            std::printf("[%d] line %d: " #actual " expected " fmt " got " fmt "\n", my_pe,         \
                        __LINE__, (expected), (actual));                                           \
            errors += 1;                                                                           \
        }                                                                                          \
    } while (0)

int main(int argc, char **argv)
{
    int exit_code = 0;
    int errors = 0;

    sycl::queue q;

    std::cout << "Selected device: " << q.get_device().get_info<sycl::info::device::name>()
              << std::endl;
    std::cout << "Selected vendor: " << q.get_device().get_info<sycl::info::device::vendor>()
              << std::endl;

    ishmem_init();

    int my_pe = ishmem_my_pe();
    int npes = ishmem_n_pes();
    int next_pe = (my_pe + 1) % npes;

    uint64_t *w64 = (uint64_t *) ishmem_malloc(num_words * sizeof(uint64_t));
    CHECK_ALLOC(w64);
    uint32_t *w32 = (uint32_t *) ishmem_malloc(num_words * sizeof(uint32_t));
    CHECK_ALLOC(w32);
    uint64_t *dev_fetch = sycl::malloc_device<uint64_t>(1, q);
    CHECK_ALLOC(dev_fetch);

    float *f = reinterpret_cast<float *>(&w32[4]);
    double *d = reinterpret_cast<double *>(&w64[4]);
    long long *ll = reinterpret_cast<long long *>(&w64[5]);

    /* Initialize on the own PE */
    for (int i = 0; i < num_words; ++i) {
        ishmem_uint64_atomic_set(&w64[i], 0, my_pe);
        ishmem_uint32_atomic_set(&w32[i], 0, my_pe);
    }
    ishmem_barrier_all();

    /* Contended updates on PE 0: an 8-byte word and a 4-byte value at offset 4 */
    for (int i = 0; i < num_iters; ++i) {
        ishmem_uint64_atomic_fetch_add(&w64[0], 1, 0);
        ishmem_uint32_atomic_fetch_inc(&w32[1], 0);
    }
    ishmem_barrier_all();

    if (my_pe == 0) {
        CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[0], 0), (uint64_t) num_iters * npes, "%lu");
        CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[1], 0), (uint32_t) num_iters * npes, "%u");
        /* Shares an 8-byte word with w32[1] */
        CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[0], 0), 0u, "%u");
    }
    ishmem_barrier_all();

    /* One of each operation on the next PE */
    ishmem_uint64_atomic_set(&w64[1], 0x1122334455667788ull, next_pe);
    ishmem_uint64_atomic_set(&w64[2], 5, next_pe);
    CHECK_EQ(ishmem_uint64_atomic_swap(&w64[2], 7, next_pe), (uint64_t) 5, "%lu");

    ishmem_uint32_atomic_set(&w32[2], 0xF0F0, next_pe);
    ishmem_uint32_atomic_and(&w32[2], 0xFF00, next_pe);
    ishmem_uint32_atomic_or(&w32[3], 0x5, next_pe);
    ishmem_uint32_atomic_xor(&w32[3], 0x3, next_pe);
    CHECK_EQ(ishmem_uint32_atomic_fetch_and(&w32[2], 0xFFFF, next_pe), 0xF000u, "%x");

    ishmem_float_atomic_set(f, 1.5f, next_pe);
    CHECK_EQ(ishmem_float_atomic_swap(f, 2.5f, next_pe), 1.5f, "%f");
    ishmem_double_atomic_set(d, 3.25, next_pe);
    CHECK_EQ(ishmem_double_atomic_fetch(d, next_pe), 3.25, "%f");
    CHECK_EQ(ishmem_longlong_atomic_fetch_add(ll, -4, next_pe), 0ll, "%lld");

    /* Non-blocking fetch into host and device memory */
    uint64_t host_fetch = 0;
    uint64_t dev_check = 0;
    ishmem_uint64_atomic_fetch_nbi(&host_fetch, &w64[1], next_pe);
    ishmem_uint64_atomic_fetch_nbi(dev_fetch, &w64[2], next_pe);
    ishmem_quiet();
    q.memcpy(&dev_check, dev_fetch, sizeof(dev_check)).wait_and_throw();
    CHECK_EQ(host_fetch, (uint64_t) 0x1122334455667788ull, "%lx");
    CHECK_EQ(dev_check, (uint64_t) 7, "%lu");

    ishmem_barrier_all();

    /* What the previous PE wrote here, read on the own PE */
    CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[1], my_pe), (uint64_t) 0x1122334455667788ull, "%lx");
    CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[2], my_pe), (uint64_t) 7, "%lu");
    CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[2], my_pe), 0xF000u, "%x");
    CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[3], my_pe), 0x6u, "%x");
    CHECK_EQ(ishmem_float_atomic_fetch(f, my_pe), 2.5f, "%f");
    CHECK_EQ(ishmem_double_atomic_fetch(d, my_pe), 3.25, "%f");
    CHECK_EQ(ishmem_longlong_atomic_fetch(ll, my_pe), -4ll, "%lld");

    ishmem_barrier_all();

    if (errors > 0) {
        std::cerr << "[ERROR] Validation check(s) failed: " << errors << std::endl;
        exit_code = 1;
    } else {
        std::cout << "No errors" << std::endl;
    }

    sycl::free(dev_fetch, q);
    ishmem_free(w32);
    ishmem_free(w64);

    ishmem_finalize();

    return exit_code;
}
