/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Device-initiated signaling to the own PE: signal set and add, and put-with-signal
 * (blocking and non-blocking) */

#include <common.h>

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

    uint64_t *sig = (uint64_t *) ishmem_calloc(4, sizeof(uint64_t));
    CHECK_ALLOC(sig);
    long *src = (long *) ishmem_malloc(2 * sizeof(long));
    CHECK_ALLOC(src);
    long *dst = (long *) ishmem_calloc(2, sizeof(long));
    CHECK_ALLOC(dst);

    q.single_task([=]() {
         src[0] = 1000 + my_pe;
         src[1] = 2000 + my_pe;
     }).wait_and_throw();
    ishmem_barrier_all();

    q.single_task([=]() {
         ishmemx_signal_set(&sig[0], 7, my_pe);
         ishmemx_signal_add(&sig[1], 5, my_pe);
         ishmemx_signal_add(&sig[1], 5, my_pe);
         ishmem_long_put_signal(&dst[0], &src[0], 1, &sig[2], 3, ISHMEM_SIGNAL_SET, my_pe);
         ishmem_long_put_signal_nbi(&dst[1], &src[1], 1, &sig[3], 4, ISHMEM_SIGNAL_ADD, my_pe);
         ishmem_quiet();
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t got_sig[4] = {};
    long got[2] = {};
    q.memcpy(got_sig, sig, sizeof(got_sig)).wait_and_throw();
    q.memcpy(got, dst, sizeof(got)).wait_and_throw();

    const uint64_t want_sig[4] = {7, 10, 3, 4};
    const long want[2] = {1000 + my_pe, 2000 + my_pe};
    int errors = 0;
    for (int i = 0; i < 4; ++i) {
        if (got_sig[i] != want_sig[i]) {
            std::printf("[%d] signal %d: %lu (expected %lu)\n", my_pe, i,
                        (unsigned long) got_sig[i], (unsigned long) want_sig[i]);
            ++errors;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (got[i] != want[i]) {
            std::printf("[%d] data %d: %ld (expected %ld)\n", my_pe, i, got[i], want[i]);
            ++errors;
        }
    }

    if (errors > 0) {
        std::cerr << "[ERROR] Validation check(s) failed: " << errors << std::endl;
        exit_code = 1;
    } else {
        std::cout << "No errors" << std::endl;
    }

    ishmem_free(dst);
    ishmem_free(src);
    ishmem_free(sig);

    ishmem_finalize();

    return exit_code;
}
