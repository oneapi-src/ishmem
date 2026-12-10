/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Per-QP fence/quiet correctness test.  Covers ishmemx_fence_qp,
 * ishmemx_fence_work_group_qp, ishmemx_fence_subgroup_qp, ishmemx_quiet_qp,
 * ishmemx_quiet_work_group_qp and ishmemx_quiet_subgroup_qp.
 *
 * Each kernel runs NUM_QP sender groups and NUM_QP receiver groups.  Sender
 * group q owns QP q and, for every iteration, sends to the next PE:
 *   put_nbi payload (q) -> fence (q) -> put_nbi flag (q) -> wait for ack -> quiet (q)
 * Receiver group q is already polling when the kernel starts: it waits for the
 * flag, checks the payload, then acks.  Nothing completes the payload between
 * the fence and the receiver's check, so a fence that does not order the flag
 * after the payload shows up as an ordering error.  The check is inherently
 * probabilistic: it can only fail on a transport that can reorder the two puts
 * (e.g. MPI RMA through the proxy); on one RC QP the NIC keeps them in order
 * regardless of the fence.
 *
 * The ack makes the payload land before each quiet, so quiet gets its own
 * phase at the end: each sender posts a fresh payload, quiets, and overwrites
 * its source at once.  If quiet returned before the NIC read the source, the
 * scribble reaches the peer, which a check after ishmem_barrier_all catches.
 *
 * Without IBGDA the calls fall back to the QP-agnostic fence/quiet, so the
 * test runs in every build.  It skips (exit 77) where device waits are proxy
 * requests, which the receivers' waits would turn into a deadlock.  The test
 * raises ISHMEM_IBGDA_QPS_PER_PE to NUM_QP if it is unset or smaller.
 *
 * Run: mpirun -n 2 ... qp_fence_quiet
 */

#include <common.h>
/* For global_info: the skip check reads the same fields as the library. */
#include "proxy_impl.h"
#include <cstdio>
#include <cstdlib>
#include <string>

constexpr unsigned int NUM_QP = 4;
constexpr unsigned int ITERS = 256;
constexpr size_t STRIPE = 512; /* uint64_t elements per QP */
constexpr size_t STRIPE_BYTES = STRIPE * sizeof(uint64_t);
constexpr size_t WG_SIZE = 64;
constexpr size_t SG_SIZE = 16;
constexpr uint64_t SCRIBBLE = 0xdeadbeefdeadbeefULL;

struct test_bufs {
    uint64_t *src;
    uint64_t *dst;
    uint64_t *flag_src;
    uint64_t *flag;
    uint64_t *ack;
    /* errors[qp] = ordering errors seen by receiver qp; errors[NUM_QP] = quiet check */
    int *errors;
    int mype;
    int right;
    int left;
};

static inline uint64_t pattern(int pe, unsigned int iter, size_t i)
{
    return (static_cast<uint64_t>(pe) << 48) | (static_cast<uint64_t>(iter) << 32) |
           static_cast<uint64_t>(i);
}

static inline int stripe_errors(const uint64_t *dst, unsigned int qp, int sender, unsigned int iter)
{
    int n = 0;
    const size_t off = qp * STRIPE;
    for (size_t i = 0; i < STRIPE; i++)
        if (dst[off + i] != pattern(sender, iter, off + i)) n++;
    return n;
}

/* Run by one work-item per receiver group, for the whole test. */
static inline void receive(const test_bufs &b, unsigned int qp)
{
    for (unsigned int it = 0; it < ITERS; it++) {
        ishmem_uint64_wait_until(&b.flag[qp], ISHMEM_CMP_EQ, it + 1);
        b.errors[qp] += stripe_errors(b.dst, qp, b.left, it);
        ishmem_uint64_atomic_set(&b.ack[qp], it + 1, b.left);
    }
}

enum class qp_mode {
    device,
    work_group,
    subgroup
};

static int run_test(sycl::queue &q, int mype, int npes, qp_mode mode, const char *name)
{
    int rc = EXIT_SUCCESS;
    const size_t total = NUM_QP * STRIPE;
    test_bufs b;
    b.src = (uint64_t *) ishmem_malloc(total * sizeof(uint64_t));
    b.dst = (uint64_t *) ishmem_calloc(total, sizeof(uint64_t));
    b.flag_src = (uint64_t *) ishmem_malloc(NUM_QP * sizeof(uint64_t));
    b.flag = (uint64_t *) ishmem_calloc(NUM_QP, sizeof(uint64_t));
    b.ack = (uint64_t *) ishmem_calloc(NUM_QP, sizeof(uint64_t));
    b.errors = sycl::malloc_host<int>(NUM_QP + 1, q);
    CHECK_ALLOC(b.src);
    CHECK_ALLOC(b.dst);
    CHECK_ALLOC(b.flag_src);
    CHECK_ALLOC(b.flag);
    CHECK_ALLOC(b.ack);
    CHECK_ALLOC(b.errors);
    for (unsigned int i = 0; i <= NUM_QP; i++)
        b.errors[i] = 0;
    b.mype = mype;
    b.right = (mype + 1) % npes;
    b.left = (mype + npes - 1) % npes;

    ishmem_barrier_all();

    switch (mode) {
        case qp_mode::device:
            /* One work-item per work-group, so no two spinning lanes share a sub-group. */
            q.parallel_for(sycl::nd_range<1>{2 * NUM_QP, 1}, [=](sycl::nd_item<1> item) {
                 const unsigned int g = static_cast<unsigned int>(item.get_group(0));
                 if (g >= NUM_QP) {
                     receive(b, g - NUM_QP);
                     return;
                 }
                 const unsigned int qp = g;
                 const size_t off = qp * STRIPE;
                 for (unsigned int it = 0; it < ITERS; it++) {
                     for (size_t i = 0; i < STRIPE; i++)
                         b.src[off + i] = pattern(b.mype, it, off + i);
                     b.flag_src[qp] = it + 1;
                     ishmemx_putmem_nbi_qp(b.dst + off, b.src + off, STRIPE_BYTES, b.right, qp);
                     ishmemx_fence_qp(b.right, qp);
                     ishmemx_putmem_nbi_qp(&b.flag[qp], &b.flag_src[qp], sizeof(uint64_t), b.right,
                                           qp);
                     /* Rings the flag's doorbell; orders nothing further. */
                     ishmemx_fence_qp(b.right, qp);
                     ishmem_uint64_wait_until(&b.ack[qp], ISHMEM_CMP_EQ, it + 1);
                     ishmemx_quiet_qp(b.right, qp);
                 }
                 /* Quiet check: fresh payload, quiet, overwrite the source at once. */
                 for (size_t i = 0; i < STRIPE; i++)
                     b.src[off + i] = pattern(b.mype, ITERS, off + i);
                 ishmemx_putmem_nbi_qp(b.dst + off, b.src + off, STRIPE_BYTES, b.right, qp);
                 ishmemx_quiet_qp(b.right, qp);
                 for (size_t i = 0; i < STRIPE; i++)
                     b.src[off + i] = SCRIBBLE;
             }).wait_and_throw();
            break;
        case qp_mode::work_group:
            q.parallel_for(sycl::nd_range<1>{2 * NUM_QP * WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1>
                                                                                     item) {
                 auto grp = item.get_group();
                 const unsigned int g = static_cast<unsigned int>(grp.get_group_id(0));
                 if (g >= NUM_QP) {
                     if (grp.leader()) receive(b, g - NUM_QP);
                     return;
                 }
                 const unsigned int qp = g;
                 const size_t off = qp * STRIPE;
                 const size_t lid = grp.get_local_linear_id();
                 for (unsigned int it = 0; it < ITERS; it++) {
                     for (size_t i = lid; i < STRIPE; i += WG_SIZE)
                         b.src[off + i] = pattern(b.mype, it, off + i);
                     if (grp.leader()) b.flag_src[qp] = it + 1;
                     sycl::group_barrier(grp);
                     ishmemx_putmem_nbi_work_group_qp(b.dst + off, b.src + off, STRIPE_BYTES,
                                                      b.right, grp, qp);
                     ishmemx_fence_work_group_qp(b.right, grp, qp);
                     ishmemx_putmem_nbi_work_group_qp(&b.flag[qp], &b.flag_src[qp],
                                                      sizeof(uint64_t), b.right, grp, qp);
                     /* Rings the flag's doorbell; orders nothing further. */
                     ishmemx_fence_work_group_qp(b.right, grp, qp);
                     if (grp.leader()) ishmem_uint64_wait_until(&b.ack[qp], ISHMEM_CMP_EQ, it + 1);
                     sycl::group_barrier(grp);
                     ishmemx_quiet_work_group_qp(b.right, grp, qp);
                 }
                 /* Quiet check: fresh payload, quiet, overwrite the source at once. */
                 for (size_t i = lid; i < STRIPE; i += WG_SIZE)
                     b.src[off + i] = pattern(b.mype, ITERS, off + i);
                 sycl::group_barrier(grp);
                 ishmemx_putmem_nbi_work_group_qp(b.dst + off, b.src + off, STRIPE_BYTES, b.right,
                                                  grp, qp);
                 ishmemx_quiet_work_group_qp(b.right, grp, qp);
                 for (size_t i = lid; i < STRIPE; i += WG_SIZE)
                     b.src[off + i] = SCRIBBLE;
             }).wait_and_throw();
            break;
        case qp_mode::subgroup:
            /* Work-group == one pinned-width sub-group, so the group id picks the QP. */
            q.parallel_for(sycl::nd_range<1>{2 * NUM_QP * SG_SIZE, SG_SIZE},
                           [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                               auto sg = item.get_sub_group();
                               const unsigned int g = static_cast<unsigned int>(item.get_group(0));
                               if (g >= NUM_QP) {
                                   if (sg.leader()) receive(b, g - NUM_QP);
                                   return;
                               }
                               const unsigned int qp = g;
                               const size_t off = qp * STRIPE;
                               const size_t lid = sg.get_local_linear_id();
                               for (unsigned int it = 0; it < ITERS; it++) {
                                   for (size_t i = lid; i < STRIPE; i += SG_SIZE)
                                       b.src[off + i] = pattern(b.mype, it, off + i);
                                   if (sg.leader()) b.flag_src[qp] = it + 1;
                                   sycl::group_barrier(sg);
                                   ishmemx_putmem_nbi_work_group_qp(b.dst + off, b.src + off,
                                                                    STRIPE_BYTES, b.right, sg, qp);
                                   ishmemx_fence_subgroup_qp(b.right, sg, qp);
                                   ishmemx_putmem_nbi_work_group_qp(&b.flag[qp], &b.flag_src[qp],
                                                                    sizeof(uint64_t), b.right, sg,
                                                                    qp);
                                   /* Rings the flag's doorbell; orders nothing further. */
                                   ishmemx_fence_subgroup_qp(b.right, sg, qp);
                                   if (sg.leader())
                                       ishmem_uint64_wait_until(&b.ack[qp], ISHMEM_CMP_EQ, it + 1);
                                   sycl::group_barrier(sg);
                                   ishmemx_quiet_subgroup_qp(b.right, sg, qp);
                               }
                               /* Quiet check: fresh payload, quiet, overwrite the source. */
                               for (size_t i = lid; i < STRIPE; i += SG_SIZE)
                                   b.src[off + i] = pattern(b.mype, ITERS, off + i);
                               sycl::group_barrier(sg);
                               ishmemx_putmem_nbi_work_group_qp(b.dst + off, b.src + off,
                                                                STRIPE_BYTES, b.right, sg, qp);
                               ishmemx_quiet_subgroup_qp(b.right, sg, qp);
                               for (size_t i = lid; i < STRIPE; i += SG_SIZE)
                                   b.src[off + i] = SCRIBBLE;
                           })
                .wait_and_throw();
            break;
    }
    ishmem_barrier_all();

    /* The quiet phase overwrote its source right after quiet; if quiet returned
     * early the scribble reached the peer. */
    q.single_task([=]() {
         int n = 0;
         for (unsigned int qp = 0; qp < NUM_QP; qp++)
             n += stripe_errors(b.dst, qp, b.left, ITERS);
         b.errors[NUM_QP] = n;
     }).wait_and_throw();

    for (unsigned int qp = 0; qp < NUM_QP; qp++) {
        if (b.errors[qp] > 0) {
            std::printf("[PE%d] FAIL %s: ordering: qp %u saw %d payload errors after the flag\n",
                        mype, name, qp, b.errors[qp]);
            rc = EXIT_FAILURE;
        }
    }
    if (b.errors[NUM_QP] > 0) {
        std::printf("[PE%d] FAIL %s: quiet: %d payload errors after barrier\n", mype, name,
                    b.errors[NUM_QP]);
        rc = EXIT_FAILURE;
    }

    sycl::free(b.errors, q);
    ishmem_free(b.ack);
    ishmem_free(b.flag);
    ishmem_free(b.flag_src);
    ishmem_free(b.dst);
    ishmem_free(b.src);
    return rc;
}

int main(int argc, char *argv[])
{
    (void) argc;
    (void) argv;
    /* Each sender group needs its own physical QP: qp_id is masked by the QP
     * count, and two groups sharing a QP would fence/quiet it while the other
     * is building a WQE.  Raise the count to NUM_QP unless it is already enough. */
    const char *qps_env = std::getenv("ISHMEM_IBGDA_QPS_PER_PE");
    const std::string qps_old = qps_env ? qps_env : "unset";
    const bool qps_raised = qps_env == nullptr || std::strtoul(qps_env, nullptr, 0) < NUM_QP;
    if (qps_raised) setenv("ISHMEM_IBGDA_QPS_PER_PE", std::to_string(NUM_QP).c_str(), 1);
    ishmem_init();
    sycl::queue q;
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    if (mype == 0) {
        std::cout << "Selected device: " << q.get_device().get_info<sycl::info::device::name>()
                  << std::endl;
        std::cout << "qp_fence_quiet: npes=" << npes << " qps=" << NUM_QP << " iters=" << ITERS
                  << std::endl;
        if (qps_raised)
            std::cout << "qp_fence_quiet: ISHMEM_IBGDA_QPS_PER_PE " << qps_old << " -> " << NUM_QP
                      << std::endl;
    }

    int rc = EXIT_SUCCESS;
#define RUN_TEST(mode, name)                                                                       \
    do {                                                                                           \
        ishmem_barrier_all();                                                                      \
        int sub = run_test(q, mype, npes, mode, name);                                             \
        ishmem_barrier_all();                                                                      \
        if (sub != EXIT_SUCCESS) rc = EXIT_FAILURE;                                                \
        if (mype == 0) std::printf("  %-40s ... %s\n", name, sub ? "FAIL" : "PASS");               \
        std::fflush(stdout);                                                                       \
    } while (0)

    /* Both checks must agree on every PE, since run_test synchronizes with the
     * peer, so take the minimum across PEs.
     * [0] Device waits poll the GPU, the condition in ishmemi_device_polls_locally
     *     (src/synchronization.cpp).  Otherwise a device wait_until is a proxy
     *     request that spins in the proxy until it holds, and the senders' puts
     *     would queue behind the receivers' waits forever: skip the test.
     * [1] The sub-group case pins SG_SIZE, which a SYCL device need not support. */
    int have_sg = 0;
    for (size_t s : q.get_device().get_info<sycl::info::device::sub_group_sizes>())
        if (s == SG_SIZE) have_sg = 1;
    int *checks = (int *) ishmem_malloc(4 * sizeof(int));
    CHECK_ALLOC(checks);
    q.single_task([=]() {
         const ishmemi_info_t *info = global_info;
         checks[0] = (info->device_atomics || (info->ibgda_enabled && info->use_uc_sync)) ? 1 : 0;
         checks[1] = have_sg;
         ishmem_int_min_reduce(checks + 2, checks, 2);
     }).wait_and_throw();
    int agreed[2];
    q.memcpy(agreed, checks + 2, sizeof(agreed)).wait_and_throw();
    ishmem_free(checks);
    have_sg = agreed[1];
    if (!agreed[0]) {
        if (mype == 0)
            std::printf(
                "qp_fence_quiet: SKIP: device waits go through the proxy here, so the "
                "receivers' waits would block the senders' puts\n");
        ishmem_finalize();
        return 77; /* ctest's skip code (see SKIP_RETURN_CODE) */
    }

    RUN_TEST(qp_mode::device, "fence_qp/quiet_qp");
    RUN_TEST(qp_mode::work_group, "fence_work_group_qp/quiet_work_group_qp");
    if (have_sg) {
        RUN_TEST(qp_mode::subgroup, "fence_subgroup_qp/quiet_subgroup_qp");
    } else if (mype == 0) {
        std::printf("  %-40s ... SKIP (no %zu-wide sub-groups)\n",
                    "fence_subgroup_qp/quiet_subgroup_qp", SG_SIZE);
    }

    ishmem_finalize();
    if (mype == 0) std::printf("qp_fence_quiet: overall %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
