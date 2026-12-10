/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * IBGDA SQ counters crossing 2^32.
 *
 * The direct-doorbell SQ counters wrap: claimed is 64-bit, and ready, commit and done are 32-bit
 * and compared wrap-safely.  A wrong comparison across 2^32 posts on one QP, such as "commit has
 * reached my slot" or "the SQ slot is free", hangs or skips a backpressure wait and overwrites
 * WQEs the NIC has not read.
 *
 * The test sets ISHMEM_IBGDA_DEBUG_COUNTER_START to 2^32 - 65536 and ISHMEM_IBGDA_QPS_PER_PE
 * to 1 before ishmem_init (overwriting any value already set), so that every post goes to one
 * QP and the counters cross 2^32 after 65536 WQEs.  It skips (exit code 77) unless the IBGDA
 * direct doorbell is active with those settings, and fails unless the QP to the next PE has
 * passed 2^32 at the end.  One phase per run, each posting more than 65536 WQEs to the next PE:
 *  - mixed: one work-item; each iteration does an NBI put, an NBI get, a blocking put
 *    (putmem_qp), an NBI and a blocking AMO, a long_p, a signal_set, a put-with-signal NBI
 *    and an ishmem_quiet (whose PCIe flush posts a DUMP WQE);
 *  - concurrent: GROUPS work-groups of one work-item; NBI puts, an NBI get every 4th
 *    iteration, and ishmemx_quiet_qp;
 *  - work_group: one work-group; ishmemx_putmem_nbi_work_group (one WQE per call) and a
 *    work-group quiet every QUIET_EVERY calls;
 *  - nbi_only: one work-item, NBI puts only, with no quiet until the end: done, commit and ready
 *    must stay within 2 SQ depths of claimed (the wrap-safe comparisons reverse at 2^31, and only
 *    the refresh every half SQ moves done and commit without a quiet).
 * After a barrier each destination holds the last value written, the AMO counters and signals
 * hold the iteration count, the fetch-adds returned consecutive values, and the gets returned
 * the peer's constant pattern.
 */

#include <common.h>
/* proxy_impl.h before ibgda_device_impl.h, as in the library: its accessors read global_info */
#include "proxy_impl.h"
#include "ibgda_device_impl.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr unsigned int K = 64; /* destination words, reused round-robin */
constexpr unsigned int MIXED_ITERS = 8192;
constexpr unsigned int GROUPS = 8;
constexpr unsigned int CONCURRENT_ITERS = 10240;
constexpr unsigned int WG_SIZE = 16;
constexpr unsigned int WG_ITERS = 81920;
constexpr unsigned int QUIET_EVERY = 256;
constexpr unsigned int NBI_ONLY_ITERS = 81920;
constexpr uint64_t COUNTER_START = 4294901760ull; /* 2^32 - 65536 */

/* The SQ counters of the QP to pe (one QP per PE), read on the device */
struct sq_counters {
    uint64_t claimed;
    uint32_t done, commit, ready, depth;
};

static inline sq_counters read_sq_counters(int pe)
{
    sq_counters c{};
#ifdef __SYCL_DEVICE_ONLY__
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    const uint32_t slot = static_cast<uint32_t>(pe) * ctx->num_qps_per_pe;
    const ishmemi_ibgda_qp_desc_t *desc = ishmemi_ibgda_device_qp_desc(ctx, slot);
    c.claimed = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(
                    *ishmemi_ibgda_device_claimed_ptr(ctx, slot))
                    .load();
    const uint32_t slots = ctx->n_pes * ctx->num_qps_per_pe;
    c.done = ishmemi_ibgda_uc_load32(
        reinterpret_cast<uint32_t *>(reinterpret_cast<uint64_t *>(ctx->qp_ctrl_base) + slots) +
        slot);
    c.commit = ishmemi_ibgda_uc_load32(reinterpret_cast<const void *>(desc->nic_wq_commit_addr));
    c.ready = ishmemi_ibgda_uc_load32(reinterpret_cast<const void *>(desc->nic_wq_ready_addr));
    c.depth = desc->nic_wq_slots;
#else
    (void) pe;
#endif
    return c;
}

/* Whether the IBGDA direct doorbell is active with one QP per PE and the counters starting at
 * COUNTER_START: otherwise the posts would not cross 2^32 on one QP. */
static inline bool wrap_setup_active()
{
#ifdef __SYCL_DEVICE_ONLY__
    if (!global_info->ibgda_enabled) return false;
    ishmemi_ibgda_device_context_t *ctx = ishmemi_ibgda_device_get_context();
    return ishmemi_ibgda_device_can_direct_doorbell(ctx) && ctx->num_qps_per_pe == 1 &&
           ctx->sq_counter_start == COUNTER_START;
#else
    return false;
#endif
}

static inline uint64_t value(int pe, unsigned int i)
{
    return (static_cast<uint64_t>(pe) << 48) | static_cast<uint64_t>(i);
}

static inline uint64_t get_pattern(int pe, unsigned int k)
{
    return (static_cast<uint64_t>(pe) << 48) | (0xABCDull << 16) | k;
}

/* Last iteration i < iters with i % m == k, so the destination word k holds value(left, it). */
static inline unsigned int last_iter(unsigned int iters, unsigned int m, unsigned int k)
{
    return ((iters - 1 - k) / m) * m + k;
}

static int check_words(const char *what, const uint64_t *host, unsigned int n, unsigned int iters,
                       int left, int mype)
{
    int errors = 0;
    for (unsigned int k = 0; k < n; k++) {
        const uint64_t expected = value(left, last_iter(iters, n, k));
        if (host[k] != expected) {
            if (errors < 4)
                std::printf("[PE%d] %s: word %u is 0x%016lx, expected 0x%016lx\n", mype, what, k,
                            static_cast<unsigned long>(host[k]),
                            static_cast<unsigned long>(expected));
            errors++;
        }
    }
    return errors;
}

static int run_mixed(sycl::queue &q, int mype, int right, int left)
{
    uint64_t *src = (uint64_t *) ishmem_malloc(K * sizeof(uint64_t));
    uint64_t *nbi_dst = (uint64_t *) ishmem_calloc(K, sizeof(uint64_t));
    uint64_t *blk_dst = (uint64_t *) ishmem_calloc(K, sizeof(uint64_t));
    uint64_t *ps_dst = (uint64_t *) ishmem_calloc(K, sizeof(uint64_t));
    long *p_dst = (long *) ishmem_calloc(K, sizeof(long));
    uint64_t *gsrc = (uint64_t *) ishmem_malloc(K * sizeof(uint64_t));
    uint64_t *gdst = (uint64_t *) ishmem_calloc(K, sizeof(uint64_t));
    uint64_t *amo = (uint64_t *) ishmem_calloc(2, sizeof(uint64_t));
    uint64_t *sig = (uint64_t *) ishmem_calloc(2, sizeof(uint64_t));
    unsigned int *bad = sycl::malloc_device<unsigned int>(2, q);
    CHECK_ALLOC(src);
    CHECK_ALLOC(nbi_dst);
    CHECK_ALLOC(blk_dst);
    CHECK_ALLOC(ps_dst);
    CHECK_ALLOC(p_dst);
    CHECK_ALLOC(gsrc);
    CHECK_ALLOC(gdst);
    CHECK_ALLOC(amo);
    CHECK_ALLOC(sig);
    CHECK_ALLOC(bad);
    q.memset(bad, 0, 2 * sizeof(unsigned int)).wait_and_throw();
    q.parallel_for(sycl::range<1>{K}, [=](sycl::id<1> k) {
         gsrc[k] = get_pattern(mype, static_cast<unsigned int>(k));
     }).wait_and_throw();
    ishmem_barrier_all();

    q.single_task([=]() {
         for (unsigned int i = 0; i < MIXED_ITERS; i++) {
             const unsigned int k = i % K;
             src[k] = value(mype, i);
             ishmem_putmem_nbi(&nbi_dst[k], &src[k], sizeof(uint64_t), right);
             ishmem_getmem_nbi(&gdst[k], &gsrc[k], sizeof(uint64_t), right);
             ishmemx_putmem_qp(&blk_dst[k], &src[k], sizeof(uint64_t), right, 0);
             ishmem_uint64_atomic_add(&amo[0], 1, right);
             if (ishmem_uint64_atomic_fetch_add(&amo[1], 1, right) != i) bad[0]++;
             ishmem_long_p(&p_dst[k], static_cast<long>(value(mype, i)), right);
             ishmemx_signal_set(&sig[0], i + 1, right);
             ishmem_putmem_signal_nbi(&ps_dst[k], &src[k], sizeof(uint64_t), &sig[1], i + 1,
                                      ISHMEM_SIGNAL_SET, right);
             ishmem_quiet();
             if (gdst[k] != get_pattern(right, k)) bad[1]++;
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t h[K];
    int errors = 0;
    q.memcpy(h, nbi_dst, sizeof(h)).wait_and_throw();
    errors += check_words("mixed: NBI put", h, K, MIXED_ITERS, left, mype);
    q.memcpy(h, blk_dst, sizeof(h)).wait_and_throw();
    errors += check_words("mixed: putmem_qp", h, K, MIXED_ITERS, left, mype);
    q.memcpy(h, ps_dst, sizeof(h)).wait_and_throw();
    errors += check_words("mixed: put-with-signal", h, K, MIXED_ITERS, left, mype);
    q.memcpy(h, p_dst, sizeof(h)).wait_and_throw();
    errors += check_words("mixed: long_p", h, K, MIXED_ITERS, left, mype);
    uint64_t ha[2], hs[2];
    unsigned int hb[2];
    q.memcpy(ha, amo, sizeof(ha)).wait_and_throw();
    q.memcpy(hs, sig, sizeof(hs)).wait_and_throw();
    q.memcpy(hb, bad, sizeof(hb)).wait_and_throw();
    for (int j = 0; j < 2; j++) {
        if (ha[j] != MIXED_ITERS || hs[j] != MIXED_ITERS) {
            std::printf("[PE%d] mixed: amo[%d] = %lu, sig[%d] = %lu, expected %u\n", mype, j,
                        static_cast<unsigned long>(ha[j]), j, static_cast<unsigned long>(hs[j]),
                        MIXED_ITERS);
            errors++;
        }
    }
    if (hb[0] || hb[1]) {
        std::printf("[PE%d] mixed: %u fetch-adds returned a wrong value, %u gets a wrong pattern\n",
                    mype, hb[0], hb[1]);
        errors++;
    }

    sycl::free(bad, q);
    ishmem_free(sig);
    ishmem_free(amo);
    ishmem_free(gdst);
    ishmem_free(gsrc);
    ishmem_free(p_dst);
    ishmem_free(ps_dst);
    ishmem_free(blk_dst);
    ishmem_free(nbi_dst);
    ishmem_free(src);
    return errors;
}

static int run_concurrent(sycl::queue &q, int mype, int right, int left)
{
    uint64_t *src = (uint64_t *) ishmem_malloc(GROUPS * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(GROUPS, sizeof(uint64_t));
    uint64_t *gsrc = (uint64_t *) ishmem_malloc(GROUPS * sizeof(uint64_t));
    uint64_t *gdst = (uint64_t *) ishmem_calloc(GROUPS, sizeof(uint64_t));
    unsigned int *bad = sycl::malloc_device<unsigned int>(1, q);
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    CHECK_ALLOC(gsrc);
    CHECK_ALLOC(gdst);
    CHECK_ALLOC(bad);
    q.memset(bad, 0, sizeof(unsigned int)).wait_and_throw();
    q.parallel_for(sycl::range<1>{GROUPS}, [=](sycl::id<1> g) {
         gsrc[g] = get_pattern(mype, static_cast<unsigned int>(g));
     }).wait_and_throw();
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{GROUPS, 1}, [=](sycl::nd_item<1> item) {
         const unsigned int g = static_cast<unsigned int>(item.get_group(0));
         for (unsigned int i = 0; i < CONCURRENT_ITERS; i++) {
             src[g] = value(mype, i * GROUPS + g);
             ishmemx_putmem_nbi_qp(&dst[g], &src[g], sizeof(uint64_t), right, 0);
             if ((i & 3u) == 0u) ishmem_getmem_nbi(&gdst[g], &gsrc[g], sizeof(uint64_t), right);
             ishmemx_quiet_qp(right, 0);
             if ((i & 3u) == 0u && gdst[g] != get_pattern(right, g)) {
                 sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed,
                                  sycl::memory_scope::device>(*bad)
                     .fetch_add(1u);
             }
         }
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t h[GROUPS];
    unsigned int hb = 0;
    q.memcpy(h, dst, sizeof(h)).wait_and_throw();
    q.memcpy(&hb, bad, sizeof(hb)).wait_and_throw();
    int errors = 0;
    for (unsigned int g = 0; g < GROUPS; g++) {
        const uint64_t expected = value(left, (CONCURRENT_ITERS - 1) * GROUPS + g);
        if (h[g] != expected) {
            std::printf("[PE%d] concurrent: group %u is 0x%016lx, expected 0x%016lx\n", mype, g,
                        static_cast<unsigned long>(h[g]), static_cast<unsigned long>(expected));
            errors++;
        }
    }
    if (hb) {
        std::printf("[PE%d] concurrent: %u gets returned a wrong pattern\n", mype, hb);
        errors++;
    }

    sycl::free(bad, q);
    ishmem_free(gdst);
    ishmem_free(gsrc);
    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

static int run_work_group(sycl::queue &q, int mype, int right, int left)
{
    /* Sources are not rewritten: each call k sends its own word, rewritten only after a quiet */
    uint64_t *src = (uint64_t *) ishmem_malloc(QUIET_EVERY * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(QUIET_EVERY, sizeof(uint64_t));
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    ishmem_barrier_all();

    q.parallel_for(sycl::nd_range<1>{WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> item) {
         auto grp = item.get_group();
         for (unsigned int i = 0; i < WG_ITERS; i++) {
             const unsigned int k = i % QUIET_EVERY;
             if (grp.leader()) src[k] = value(mype, i);
             sycl::group_barrier(grp);
             ishmemx_putmem_nbi_work_group(&dst[k], &src[k], sizeof(uint64_t), right, grp);
             if (k == QUIET_EVERY - 1) ishmemx_quiet_work_group(grp);
         }
         ishmemx_quiet_work_group(grp);
     }).wait_and_throw();
    ishmem_barrier_all();

    uint64_t h[QUIET_EVERY];
    q.memcpy(h, dst, sizeof(h)).wait_and_throw();
    int errors = check_words("work_group", h, QUIET_EVERY, WG_ITERS, left, mype);

    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

static int run_nbi_only(sycl::queue &q, int mype, int right, int left)
{
    uint64_t *src = (uint64_t *) ishmem_malloc(K * sizeof(uint64_t));
    uint64_t *dst = (uint64_t *) ishmem_calloc(K, sizeof(uint64_t));
    sq_counters *c = sycl::malloc_device<sq_counters>(1, q);
    CHECK_ALLOC(src);
    CHECK_ALLOC(dst);
    CHECK_ALLOC(c);
    q.parallel_for(sycl::range<1>{K}, [=](sycl::id<1> k) {
         src[k] = value(mype, NBI_ONLY_ITERS - K + static_cast<unsigned int>(k));
     }).wait_and_throw();
    ishmem_barrier_all();

    /* The sources are not rewritten without a quiet, so each word sends a constant value */
    q.single_task([=]() {
         for (unsigned int i = 0; i < NBI_ONLY_ITERS; i++)
             ishmem_putmem_nbi(&dst[i % K], &src[i % K], sizeof(uint64_t), right);
         *c = read_sq_counters(right);
         ishmem_quiet();
     }).wait_and_throw();
    ishmem_barrier_all();

    sq_counters h;
    q.memcpy(&h, c, sizeof(h)).wait_and_throw();
    int errors = 0;
    const uint32_t claimed = static_cast<uint32_t>(h.claimed);
    const uint32_t bound = 2u * h.depth;
    const uint32_t lag[3] = {claimed - h.done, claimed - h.commit, claimed - h.ready};
    const char *name[3] = {"done", "commit", "ready"};
    for (int j = 0; j < 3; j++) {
        if (static_cast<int32_t>(lag[j]) > static_cast<int32_t>(bound)) {
            std::printf("[PE%d] nbi_only: %s lags claimed by %u, more than 2 SQ depths (%u)\n",
                        mype, name[j], lag[j], bound);
            errors++;
        }
    }
    uint64_t hd[K];
    q.memcpy(hd, dst, sizeof(hd)).wait_and_throw();
    for (unsigned int k = 0; k < K; k++) {
        if (hd[k] != value(left, NBI_ONLY_ITERS - K + k)) {
            if (errors < 4)
                std::printf("[PE%d] nbi_only: word %u is 0x%016lx\n", mype, k,
                            static_cast<unsigned long>(hd[k]));
            errors++;
        }
    }

    sycl::free(c, q);
    ishmem_free(dst);
    ishmem_free(src);
    return errors;
}

int main(int argc, char *argv[])
{
    const std::string phase = (argc > 1) ? argv[1] : "mixed";
    if (phase != "mixed" && phase != "concurrent" && phase != "work_group" && phase != "nbi_only") {
        std::fprintf(stderr, "usage: %s [mixed|concurrent|work_group|nbi_only]\n", argv[0]);
        return 1;
    }
    /* Overwrite: a value already in the environment could keep the posts from crossing 2^32 */
    setenv("ISHMEM_IBGDA_DEBUG_COUNTER_START", "4294901760", 1);
    setenv("ISHMEM_IBGDA_QPS_PER_PE", "1", 1);
    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    const int right = (mype + 1) % npes;
    const int left = (mype + npes - 1) % npes;

    /* Skip unless the setup is active on every PE (the phases synchronize with the peers) */
    int *active = (int *) ishmem_malloc(2 * sizeof(int));
    CHECK_ALLOC(active);
    q.single_task([=]() {
         active[0] = wrap_setup_active() ? 1 : 0;
         ishmem_int_min_reduce(active + 1, active, 1);
     }).wait_and_throw();
    int all_active = 0;
    q.memcpy(&all_active, active + 1, sizeof(int)).wait_and_throw();
    ishmem_free(active);
    if (!all_active) {
        if (mype == 0)
            std::printf(
                "ibgda_counter_wrap %s: SKIP: the IBGDA direct doorbell with one QP per "
                "PE and ISHMEM_IBGDA_DEBUG_COUNTER_START is not active\n",
                phase.c_str());
        ishmem_finalize();
        return 77; /* ctest's skip code (see SKIP_RETURN_CODE) */
    }

    int errors = 0;
    if (phase == "mixed") errors = run_mixed(q, mype, right, left);
    else if (phase == "concurrent") errors = run_concurrent(q, mype, right, left);
    else if (phase == "work_group") errors = run_work_group(q, mype, right, left);
    else errors = run_nbi_only(q, mype, right, left);

    /* The phase must have taken the QP to the next PE past 2^32 */
    sq_counters *c = sycl::malloc_device<sq_counters>(1, q);
    CHECK_ALLOC(c);
    q.single_task([=]() { *c = read_sq_counters(right); }).wait_and_throw();
    sq_counters h;
    q.memcpy(&h, c, sizeof(h)).wait_and_throw();
    sycl::free(c, q);
    if (h.claimed < (1ull << 32)) {
        std::printf("[PE%d] %s: claimed is %lu, the SQ counters did not cross 2^32\n", mype,
                    phase.c_str(), static_cast<unsigned long>(h.claimed));
        errors++;
    }

    ishmem_finalize();
    if (mype == 0)
        std::printf("ibgda_counter_wrap %s: %s\n", phase.c_str(), errors ? "FAIL" : "PASS");
    return errors ? 1 : 0;
}
