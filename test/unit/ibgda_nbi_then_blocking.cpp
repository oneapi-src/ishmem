/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * A blocking post behind an NBI post that did not ring its doorbell.
 *
 * With ISHMEM_IBGDA_DB_BATCH_SIZE 0 (doorbell deferred to quiet) or > 1 (ring
 * every N WQEs), an NBI WQE may stay unrung.  A later post on the same QP waits
 * either for commit to reach its own slot, or, when the SQ is full, for the NIC
 * to complete the previous occupant of its slot; both need the unrung WQEs to
 * be rung, so the waiting post must ring them itself instead of waiting forever.
 *
 * The test sets ISHMEM_IBGDA_DB_BATCH_SIZE before ishmem_init (default 0, or
 * --batch N) and, on QP 0 to the next PE:
 *  - one work-item: ITERS times putmem_nbi_qp then blocking putmem_qp;
 *  - GROUPS work-groups of one work-item doing the same concurrently;
 *  - batch 0 only, full SQ: one work-item posts SQ_DEPTH NBI puts (none rung),
 *    then a blocking putmem_qp, whose slot's previous occupant is the first of them.
 * After an ishmem_quiet and a barrier the destinations hold the last values
 * written.  (ishmem_quiet, not ishmemx_quiet_qp: the per-QP quiet has its own bug
 * with several work-groups on one QP.)
 */

#include <common.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr unsigned int ITERS = 256;
constexpr unsigned int GROUPS = 8;
constexpr size_t WORDS = 8; /* uint64_t per payload (64 B) */
/* SQ depth on the mlx5 direct-doorbell path (ISHMEMI_IBGDA_TX_WQ_SLOTS_PER_PE in src/ibgda.cpp) */
constexpr unsigned int SQ_DEPTH = 16384;

static inline uint64_t pattern(int pe, unsigned int g, unsigned int it, unsigned int which)
{
    return (static_cast<uint64_t>(pe) << 56) | (static_cast<uint64_t>(g) << 48) |
           (static_cast<uint64_t>(which) << 40) | static_cast<uint64_t>(it);
}

static int run(sycl::queue &q, int mype, int right, int left, unsigned int groups, const char *name)
{
    /* Per group: [nbi src | blocking src], and the matching destinations */
    uint64_t *src = (uint64_t *) ishmem_malloc(groups * 2 * WORDS * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(groups * 2 * WORDS, sizeof(uint64_t));
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    ishmem_barrier_all();
    q.parallel_for(sycl::nd_range<1>{groups, 1}, [=](sycl::nd_item<1> item) {
         const unsigned int g = static_cast<unsigned int>(item.get_group(0));
         uint64_t *s = src + g * 2 * WORDS;
         uint64_t *d = dst + g * 2 * WORDS;
         for (unsigned int it = 0; it < ITERS; it++) {
             for (size_t i = 0; i < WORDS; i++) {
                 s[i] = pattern(mype, g, it, 0);
                 s[WORDS + i] = pattern(mype, g, it, 1);
             }
             ishmemx_putmem_nbi_qp(d, s, WORDS * sizeof(uint64_t), right, 0);
             ishmemx_putmem_qp(d + WORDS, s + WORDS, WORDS * sizeof(uint64_t), right, 0);
             /* The NBI source is reused next iteration: complete it first */
             ishmem_quiet();
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t *host = (uint64_t *) malloc(groups * 2 * WORDS * sizeof(uint64_t));
    q.memcpy(host, dst, groups * 2 * WORDS * sizeof(uint64_t)).wait_and_throw();
    int errors = 0;
    for (unsigned int g = 0; g < groups && errors < 4; g++)
        for (unsigned int which = 0; which < 2; which++)
            if (host[(g * 2 + which) * WORDS] != pattern(left, g, ITERS - 1, which)) {
                std::printf("[PE%d] %s group %u %s payload wrong\n", mype, name, g,
                            which ? "blocking" : "nbi");
                errors++;
            }
    free(host);
    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

/* Fill the SQ with unrung NBI WQEs, then post a blocking one that must reuse the first slot */
static int run_full_sq(sycl::queue &q, int mype, int right, int left)
{
    uint64_t *src = (uint64_t *) ishmem_malloc(2 * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(2, sizeof(uint64_t));
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    ishmem_barrier_all();
    q.single_task([=]() {
         src[0] = pattern(mype, 0, SQ_DEPTH, 0);
         src[1] = pattern(mype, 0, SQ_DEPTH, 1);
         /* The source does not change, so it may be read when the WQEs are rung later */
         for (unsigned int i = 0; i < SQ_DEPTH; i++)
             ishmemx_putmem_nbi_qp(dst, src, sizeof(uint64_t), right, 0);
         ishmemx_putmem_qp(dst + 1, src + 1, sizeof(uint64_t), right, 0);
         ishmem_quiet();
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t host[2];
    q.memcpy(host, dst, sizeof(host)).wait_and_throw();
    int errors = 0;
    for (unsigned int which = 0; which < 2; which++)
        if (host[which] != pattern(left, 0, SQ_DEPTH, which)) {
            std::printf("[PE%d] full SQ: %s payload wrong\n", mype, which ? "blocking" : "nbi");
            errors++;
        }
    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

int main(int argc, char *argv[])
{
    std::string batch = "0";
    for (int i = 1; i < argc; i++)
        if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc) batch = argv[++i];
    /* The bug needs a batch size other than 1 (scripts/ishmrun exports 1) */
    setenv("ISHMEM_IBGDA_DB_BATCH_SIZE", batch.c_str(), 1);
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;
    const int left = (mype + npes - 1) % npes;
    if (mype == 0)
        std::printf("ibgda_nbi_then_blocking: ISHMEM_IBGDA_DB_BATCH_SIZE=%s\n", batch.c_str());

    int errors = run(q, mype, right, left, 1, "one work-item");
    errors += run(q, mype, right, left, GROUPS, "work-groups");
    if (batch == "0") errors += run_full_sq(q, mype, right, left);

    ishmem_finalize();
    if (mype == 0) std::printf("ibgda_nbi_then_blocking: %s\n", errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
