/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Host-initiated compare-and-swap: hit and miss on the next PE, blocking and
 * non-blocking, contended increments on PE 0, and own-PE reads of what the
 * previous PE wrote */

#include <common.h>

constexpr int num_words = 4;
constexpr int num_iters = 200;

#define CHECK_EQ(actual, expected, fmt)                                                            \
    do {                                                                                           \
        if (!((actual) == (expected))) {                                                           \
            std::printf("[%d] line %d: " #actual " expected " fmt " got " fmt "\n", my_pe,         \
                        __LINE__, (expected), (actual));                                           \
            errors += 1;                                                                           \
        }                                                                                          \
    } while (0)

/* Increment with a compare-and-swap retry loop */
template <typename T, typename Fetch, typename Cswap>
void cswap_increment(T *dest, int pe, Fetch fetch, Cswap cswap)
{
    T cur = fetch(dest, pe);
    for (;;) {
        T prev = cswap(dest, cur, static_cast<T>(cur + 1), pe);
        if (prev == cur) break;
        cur = prev;
    }
}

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

    /* Initialize on the own PE */
    for (int i = 0; i < num_words; ++i) {
        ishmem_uint64_atomic_set(&w64[i], 0, my_pe);
        ishmem_uint32_atomic_set(&w32[i], 0, my_pe);
    }
    ishmem_barrier_all();

    /* Contended increments on PE 0: an 8-byte word and a 4-byte value at offset 4 */
    for (int i = 0; i < num_iters; ++i) {
        cswap_increment<uint64_t>(&w64[0], 0, ishmem_uint64_atomic_fetch,
                                  ishmem_uint64_atomic_compare_swap);
        cswap_increment<uint32_t>(&w32[1], 0, ishmem_uint32_atomic_fetch,
                                  ishmem_uint32_atomic_compare_swap);
    }
    ishmem_barrier_all();

    if (my_pe == 0) {
        CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[0], 0), (uint64_t) num_iters * npes, "%lu");
        CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[1], 0), (uint32_t) num_iters * npes, "%u");
        /* Shares an 8-byte word with w32[1] */
        CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[0], 0), 0u, "%u");
    }
    ishmem_barrier_all();

    /* Hit, then miss, on the next PE */
    CHECK_EQ(ishmem_uint64_atomic_compare_swap(&w64[1], 0, 9, next_pe), (uint64_t) 0, "%lu");
    CHECK_EQ(ishmem_uint64_atomic_compare_swap(&w64[1], 0, 10, next_pe), (uint64_t) 9, "%lu");
    CHECK_EQ(ishmem_uint32_atomic_compare_swap(&w32[2], 0, 0xABCD, next_pe), 0u, "%x");
    CHECK_EQ(ishmem_uint32_atomic_compare_swap(&w32[2], 1, 0x1234, next_pe), 0xABCDu, "%x");

    /* Non-blocking, fetching into host and device memory */
    uint64_t host_fetch = 1;
    uint64_t dev_check = 1;
    ishmem_uint64_atomic_compare_swap_nbi(&host_fetch, &w64[2], 0, 5, next_pe);
    ishmem_quiet();
    ishmem_uint64_atomic_compare_swap_nbi(dev_fetch, &w64[2], 5, 6, next_pe);
    ishmem_quiet();
    q.memcpy(&dev_check, dev_fetch, sizeof(dev_check)).wait_and_throw();
    CHECK_EQ(host_fetch, (uint64_t) 0, "%lu");
    CHECK_EQ(dev_check, (uint64_t) 5, "%lu");

    ishmem_barrier_all();

    /* What the previous PE wrote here, read on the own PE */
    CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[1], my_pe), (uint64_t) 9, "%lu");
    CHECK_EQ(ishmem_uint32_atomic_fetch(&w32[2], my_pe), 0xABCDu, "%x");
    CHECK_EQ(ishmem_uint64_atomic_fetch(&w64[2], my_pe), (uint64_t) 6, "%lu");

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
