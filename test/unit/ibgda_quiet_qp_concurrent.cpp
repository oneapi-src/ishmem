/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Several work-groups posting to one QP while each of them calls
 * ishmemx_quiet_qp on it.
 *
 * A quiet must not publish (ready/commit) or ring past slots that another
 * work-group has claimed but not finished writing: the next doorbell would make
 * the NIC execute them (zeros on the first pass through the SQ, which puts the
 * QP into error; stale WQEs later, which repeat old operations).
 *
 * GROUPS work-groups of one work-item, all on QP 0 to the next PE, ITERS times:
 *  - put case: write the source, ishmemx_putmem_nbi_qp, ishmemx_quiet_qp;
 *  - put + get case: the same plus an ishmem_getmem_nbi before the quiet, so the
 *    quiet also runs its PCIe flush (a DUMP WQE on the QP).
 * The quiet completes the put before the next iteration rewrites its source, so
 * after a barrier each destination holds the last iteration, and each get
 * returned the peer's constant pattern.
 *
 * The test sets ISHMEM_IBGDA_QPS_PER_PE=1 before ishmem_init so that the get
 * uses the same QP as the puts.
 */

#include <common.h>
#include <cstdio>
#include <cstdlib>

constexpr unsigned int GROUPS = 8;
constexpr unsigned int ITERS = 256;
constexpr size_t WORDS = 8; /* uint64_t per payload (64 B) */

static inline uint64_t pattern(int pe, unsigned int g, unsigned int it)
{
    return (static_cast<uint64_t>(pe) << 56) | (static_cast<uint64_t>(g) << 48) |
           static_cast<uint64_t>(it);
}

static inline uint64_t get_pattern(int pe, unsigned int g)
{
    return (static_cast<uint64_t>(pe) << 56) | (static_cast<uint64_t>(g) << 48) | 0xABCDu;
}

static int run(sycl::queue &q, int mype, int right, int left, bool with_get, const char *name)
{
    uint64_t *src = (uint64_t *) ishmem_malloc(GROUPS * WORDS * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(GROUPS * WORDS, sizeof(uint64_t));
    uint64_t *gsrc = (uint64_t *) ishmem_malloc(GROUPS * sizeof(uint64_t));
    uint64_t *gdst = (uint64_t *) ishmem_calloc(GROUPS, sizeof(uint64_t));
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    CHECK_ALLOC(gsrc);
    CHECK_ALLOC(gdst);
    q.parallel_for(sycl::range<1>{GROUPS}, [=](sycl::id<1> g) {
         gsrc[g] = get_pattern(mype, static_cast<unsigned int>(g));
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{GROUPS, 1}, [=](sycl::nd_item<1> item) {
         const unsigned int g = static_cast<unsigned int>(item.get_group(0));
         uint64_t *s = src + g * WORDS;
         for (unsigned int it = 0; it < ITERS; it++) {
             for (size_t i = 0; i < WORDS; i++)
                 s[i] = pattern(mype, g, it);
             ishmemx_putmem_nbi_qp(dst + g * WORDS, s, WORDS * sizeof(uint64_t), right, 0);
             if (with_get) ishmem_getmem_nbi(&gdst[g], &gsrc[g], sizeof(uint64_t), right);
             ishmemx_quiet_qp(right, 0);
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t host[GROUPS * WORDS];
    uint64_t host_get[GROUPS];
    q.memcpy(host, dst, sizeof(host)).wait_and_throw();
    q.memcpy(host_get, gdst, sizeof(host_get)).wait_and_throw();
    int errors = 0;
    for (unsigned int g = 0; g < GROUPS; g++) {
        for (size_t i = 0; i < WORDS; i++) {
            if (host[g * WORDS + i] != pattern(left, g, ITERS - 1)) {
                std::printf("[PE%d] %s: group %u word %zu is 0x%016lx, expected 0x%016lx\n", mype,
                            name, g, i, static_cast<unsigned long>(host[g * WORDS + i]),
                            static_cast<unsigned long>(pattern(left, g, ITERS - 1)));
                errors++;
                break;
            }
        }
        if (with_get && host_get[g] != get_pattern(right, g)) {
            std::printf("[PE%d] %s: group %u get returned 0x%016lx, expected 0x%016lx\n", mype,
                        name, g, static_cast<unsigned long>(host_get[g]),
                        static_cast<unsigned long>(get_pattern(right, g)));
            errors++;
        }
    }
    ishmem_free(gdst);
    ishmem_free(gsrc);
    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

int main(int argc, char *argv[])
{
    (void) argc;
    (void) argv;
    setenv("ISHMEM_IBGDA_QPS_PER_PE", "1", 1);
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;
    const int left = (mype + npes - 1) % npes;

    int errors = run(q, mype, right, left, false, "put");
    errors += run(q, mype, right, left, true, "put + get");

    ishmem_finalize();
    if (mype == 0) std::printf("ibgda_quiet_qp_concurrent: %s\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
