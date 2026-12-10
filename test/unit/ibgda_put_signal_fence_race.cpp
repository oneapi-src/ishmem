/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Blocking put-with-signal on one QP while other work-groups fence that QP.
 *
 * SENDERS work-groups each post ITERS blocking ishmemx_putmem_signal_qp calls
 * to the next PE on QP 0, and FENCERS work-groups call ishmemx_fence_qp on the
 * same QP until the senders are done.  With several senders on one QP, a
 * signal WQE often sits written but not yet rung while its sender waits for
 * the earlier ones; a fence that scans the SQ then rings past it.  The sender
 * must treat its WQE as rung (commit already beyond it) instead of waiting for
 * commit to equal its slot, which never happens again.
 *
 * Checked after a barrier: every signal holds ITERS and every payload holds
 * the last iteration's pattern.
 */

#include <common.h>
#include <cstdio>

constexpr unsigned int SENDERS = 8;
constexpr unsigned int FENCERS = 8;
constexpr unsigned int ITERS = 512;
constexpr size_t WORDS = 8; /* uint64_t per sender payload (64 B) */

static inline uint64_t pattern(int pe, unsigned int g, unsigned int it, size_t i)
{
    return (static_cast<uint64_t>(pe) << 56) | (static_cast<uint64_t>(g) << 48) |
           (static_cast<uint64_t>(it) << 16) | static_cast<uint64_t>(i);
}

int main(int argc, char *argv[])
{
    (void) argc;
    (void) argv;
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;
    const int left = (mype + npes - 1) % npes;

    uint64_t *src = (uint64_t *) ishmem_malloc(SENDERS * WORDS * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(SENDERS * WORDS, sizeof(uint64_t));
    uint64_t *sig = (uint64_t *) ishmem_calloc(SENDERS, sizeof(uint64_t));
    unsigned int *done = sycl::malloc_device<unsigned int>(1, q);
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    CHECK_ALLOC(sig);
    CHECK_ALLOC(done);
    q.memset(done, 0, sizeof(unsigned int)).wait_and_throw();
    ishmem_barrier_all();

    /* One work-item per work-group: senders and fencers run in separate groups. */
    q.parallel_for(sycl::nd_range<1>{SENDERS + FENCERS, 1}, [=](sycl::nd_item<1> item) {
         const unsigned int g = static_cast<unsigned int>(item.get_group(0));
         sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                          sycl::access::address_space::global_space>
             done_ref(*done);
         if (g < SENDERS) {
             uint64_t *s = src + g * WORDS;
             for (unsigned int it = 0; it < ITERS; it++) {
                 for (size_t i = 0; i < WORDS; i++)
                     s[i] = pattern(mype, g, it, i);
                 ishmemx_putmem_signal_qp(dst + g * WORDS, s, WORDS * sizeof(uint64_t), &sig[g],
                                          it + 1, ISHMEM_SIGNAL_SET, right, 0);
             }
             done_ref.fetch_add(1u, sycl::memory_order::release);
         } else {
             while (done_ref.load(sycl::memory_order::acquire) < SENDERS)
                 ishmemx_fence_qp(right, 0);
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t host_sig[SENDERS];
    uint64_t host_dst[SENDERS * WORDS];
    q.memcpy(host_sig, sig, sizeof(host_sig)).wait_and_throw();
    q.memcpy(host_dst, dst, sizeof(host_dst)).wait_and_throw();

    int errors = 0;
    for (unsigned int g = 0; g < SENDERS; g++) {
        if (host_sig[g] != ITERS) {
            std::printf("[PE%d] sender %u: signal %lu, expected %u\n", mype, g,
                        static_cast<unsigned long>(host_sig[g]), ITERS);
            errors++;
        }
        for (size_t i = 0; i < WORDS; i++) {
            if (host_dst[g * WORDS + i] != pattern(left, g, ITERS - 1, i)) {
                const uint64_t v = host_dst[g * WORDS + i];
                std::printf(
                    "[PE%d] sender %u: payload word %zu is pe %lu iter %lu word %lu, "
                    "expected iter %u\n",
                    mype, g, i, static_cast<unsigned long>(v >> 56),
                    static_cast<unsigned long>((v >> 16) & 0xFFFFFFFFu),
                    static_cast<unsigned long>(v & 0xFFFFu), ITERS - 1);
                errors++;
                break;
            }
        }
    }

    sycl::free(done, q);
    ishmem_free(sig);
    ishmem_free(dst);
    ishmem_free(src);
    ishmem_finalize();
    if (mype == 0) std::printf("ibgda_put_signal_fence_race: %s\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
