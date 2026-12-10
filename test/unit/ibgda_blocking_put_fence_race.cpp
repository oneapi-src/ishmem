/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Blocking device puts while other work-groups fence the QP.
 *
 * The data a work-item stores to the source before a blocking put must be
 * the data the put sends.  Other work-items may ring the doorbell past the
 * put's WQE (a fence or quiet that scans the SQ, or another poster), so the
 * put has to flush the calling work-item's earlier source stores before its
 * WQE can be rung, or the NIC may read old data.
 *
 * The cases use the APIs that reach the IBGDA blocking put emitters with
 * direct doorbell.  Device ishmem_putmem does not: it posts an NBI put and
 * then quiets (src/rma_impl.h).  Each case runs FENCERS work-groups calling
 * ishmem_fence until the senders are done:
 *  - small: SENDERS work-groups each post ITERS blocking 64 B
 *    ishmemx_putmem_qp on QP 0 (emit_direct_wqe_blocking_one);
 *  - chunked: one work-group of one work-item posts LARGE_ITERS
 *    ishmemx_putmem_work_group of LARGE_BYTES (at or above the chunking
 *    threshold, so emit_direct_put_blocking_chunked_one).  Each iteration
 *    rewrites one marker word per 4 MiB chunk, so the check stays cheap.
 * After a barrier the destination must hold the last iteration's data.
 */

#include <common.h>
#include <cstdio>

constexpr unsigned int SENDERS = 8;
constexpr unsigned int FENCERS = 8;
constexpr unsigned int ITERS = 512;
constexpr size_t WORDS = 8; /* uint64_t per small payload (64 B) */
/* At or above the IBGDA chunked blocking-put threshold (64 MiB); 4 MiB chunks */
constexpr size_t LARGE_BYTES = 64u * 1024u * 1024u;
constexpr size_t LARGE_WORDS = LARGE_BYTES / sizeof(uint64_t);
constexpr size_t MARKER_STRIDE = (4u * 1024u * 1024u) / sizeof(uint64_t);
constexpr size_t MARKERS = LARGE_WORDS / MARKER_STRIDE;
constexpr unsigned int LARGE_ITERS = 16;

static inline uint64_t pattern(int pe, unsigned int g, unsigned int it, size_t i)
{
    return (static_cast<uint64_t>(pe) << 56) | (static_cast<uint64_t>(g) << 48) |
           (static_cast<uint64_t>(it) << 24) | static_cast<uint64_t>(i);
}

static void print_word(int mype, const char *what, unsigned int g, size_t i, uint64_t v,
                       unsigned int expected_iter)
{
    std::printf("[PE%d] %s sender %u word %zu: pe %lu iter %lu, expected iter %u\n", mype, what, g,
                i, static_cast<unsigned long>(v >> 56),
                static_cast<unsigned long>((v >> 24) & 0xFFFFFFu), expected_iter);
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
    int errors = 0;

    unsigned int *done = sycl::malloc_device<unsigned int>(1, q);
    CHECK_ALLOC(done);

    /* Small case: one WQE per put */
    {
        uint64_t *src = (uint64_t *) ishmem_malloc(SENDERS * WORDS * sizeof(uint64_t));
        uint64_t *dst = (uint64_t *) ishmem_calloc(SENDERS * WORDS, sizeof(uint64_t));
        CHECK_ALLOC(src);
        CHECK_ALLOC(dst);
        q.memset(done, 0, sizeof(unsigned int)).wait_and_throw();
        ishmem_barrier_all();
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
                     ishmemx_putmem_qp(dst + g * WORDS, s, WORDS * sizeof(uint64_t), right, 0);
                 }
                 done_ref.fetch_add(1u, sycl::memory_order::release);
             } else {
                 while (done_ref.load(sycl::memory_order::acquire) < SENDERS)
                     ishmem_fence();
             }
         }).wait_and_throw();
        ishmem_barrier_all();
        uint64_t host[SENDERS * WORDS];
        q.memcpy(host, dst, sizeof(host)).wait_and_throw();
        for (unsigned int g = 0; g < SENDERS; g++) {
            for (size_t i = 0; i < WORDS; i++) {
                const uint64_t v = host[g * WORDS + i];
                if (v != pattern(left, g, ITERS - 1, i)) {
                    print_word(mype, "small", g, i, v, ITERS - 1);
                    errors++;
                    break;
                }
            }
        }
        ishmem_free(dst);
        ishmem_free(src);
    }

    /* Chunked case: one large put split into chunk WQEs */
    {
        uint64_t *src = (uint64_t *) ishmem_malloc(LARGE_BYTES);
        uint64_t *dst = (uint64_t *) ishmem_malloc(LARGE_BYTES);
        CHECK_ALLOC(src);
        CHECK_ALLOC(dst);
        q.fill(src, pattern(mype, 0, 0, 0), LARGE_WORDS).wait_and_throw();
        q.fill(dst, uint64_t(0), LARGE_WORDS).wait_and_throw();
        q.memset(done, 0, sizeof(unsigned int)).wait_and_throw();
        ishmem_barrier_all();
        q.parallel_for(sycl::nd_range<1>{1 + FENCERS, 1}, [=](sycl::nd_item<1> item) {
             const unsigned int g = static_cast<unsigned int>(item.get_group(0));
             sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                              sycl::access::address_space::global_space>
                 done_ref(*done);
             if (g == 0) {
                 for (unsigned int it = 0; it < LARGE_ITERS; it++) {
                     for (size_t m = 0; m < MARKERS; m++)
                         src[m * MARKER_STRIDE] = pattern(mype, 0, it, m);
                     ishmemx_putmem_work_group(dst, src, LARGE_BYTES, right, item.get_group());
                 }
                 done_ref.fetch_add(1u, sycl::memory_order::release);
             } else {
                 while (done_ref.load(sycl::memory_order::acquire) < 1u)
                     ishmem_fence();
             }
         }).wait_and_throw();
        ishmem_barrier_all();
        for (size_t m = 0; m < MARKERS; m++) {
            uint64_t v = 0;
            q.memcpy(&v, dst + m * MARKER_STRIDE, sizeof(v)).wait_and_throw();
            if (v != pattern(left, 0, LARGE_ITERS - 1, m)) {
                print_word(mype, "chunked", 0, m * MARKER_STRIDE, v, LARGE_ITERS - 1);
                errors++;
                break;
            }
        }
        ishmem_free(dst);
        ishmem_free(src);
    }

    sycl::free(done, q);
    ishmem_finalize();
    if (mype == 0) std::printf("ibgda_blocking_put_fence_race: %s\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
