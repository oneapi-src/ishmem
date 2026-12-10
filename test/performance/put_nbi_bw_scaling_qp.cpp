/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * put_nbi_bw_scaling_qp — QP-specific NBI PUT bandwidth scaling benchmark.
 *
 * Exercises pure QP-specific interfaces:
 *   - ishmemx_putmem_nbi_work_group_qp  (NBI data put on pinned QP)
 *   - ishmemx_quiet_work_group_qp        (Per-QP drain)
 *
 * Each work-group uses qp_id = group_linear_id, so different WGs operate on
 * independent QPs.  Each WG performs `iters` NBI puts and drains its own QP
 * independently via quiet_work_group_qp, eliminating inter-WG atomic barriers.
 *
 * The device masks qp_id into [0, ISHMEM_IBGDA_QPS_PER_PE), which must be a
 * power of two.  Set it to at least max_groups * BENCH_QP_STRIDE, or work
 * groups silently share QPs.
 */

#include <ishmem.h>
#include <ishmemx.h>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

/* Debug knob (BENCH_QP_STRIDE, default 1): spread the work-group -> QP
 * mapping by a stride, so the active QP count can be held fixed while
 * changing which QPs are touched. */
static unsigned int qp_stride = 1;
/* Debug knob (BENCH_WG_PITCH, bytes): force the per-work-group buffer pitch,
 * so small messages do not put several work groups on one cache line.
 * 0 = legacy behaviour (pitch == msg_bytes). */
static size_t wg_pitch = 0;

struct PutNbiBwQpKernel {
    uint8_t *src;
    uint8_t *dest;
    size_t per_wg_bytes;
    int peer;
    int32_t num_groups;
    int32_t iters;
    unsigned int stride;
    size_t pitch;

    void operator()(sycl::nd_item<1> it) const
    {
        auto grp = it.get_group();
        int32_t gid = static_cast<int32_t>(grp.get_group_linear_id());
        const unsigned int qp_id = static_cast<unsigned int>(gid) * stride;

        uint8_t *my_src = src + static_cast<size_t>(gid) * pitch;
        uint8_t *my_dest = dest + static_cast<size_t>(gid) * pitch;

        for (int32_t i = 0; i < iters; i++) {
            ishmemx_putmem_nbi_work_group_qp(my_dest, my_src, per_wg_bytes, peer, grp, qp_id);
        }

        /* Per-QP quiet: each WG drains ONLY its own QP */
        ishmemx_quiet_work_group_qp(peer, grp, qp_id);
    }
};

/* Iterations for one timing trial.  Every PE must use the same count, or the
 * measured window on PE 0 includes a stretch where its peer has already
 * stopped sending.  A closed form in (msg, groups) agrees by construction, so
 * no calibration launch and no broadcast are needed.
 *
 * target_bytes is the payload one trial moves per PE: 0.05 s at ~20 GB/s,
 * which is where the timed calibration this replaces used to land.  The
 * [5, 2000] clamp is carried over from it; the upper bound binds for every
 * small message, where launch overhead rather than payload sets the duration.
 */
static size_t trial_iters(size_t msg, size_t groups, size_t override_iters)
{
    if (override_iters > 0) return override_iters;
    constexpr size_t target_bytes = size_t{1} << 30;
    return std::clamp(target_bytes / (msg * groups), size_t{5}, size_t{2000});
}

static double run_bw(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t groups, size_t wg_size,
                     size_t msg_bytes, int peer, int32_t iters)
{
    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(groups * wg_size), sycl::range<1>(wg_size)),
        PutNbiBwQpKernel{src, dest, msg_bytes, peer, static_cast<int32_t>(groups), iters, qp_stride,
                         (wg_pitch > msg_bytes) ? wg_pitch : msg_bytes});
    e.wait_and_throw();

    auto t0 = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto t1 = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(t1 - t0) * 1e-9;
}

int main(int argc, char **argv)
{
    ishmem_init();
    int my_pe = ishmem_my_pe();
    int n_pes = ishmem_n_pes();
    int peer = (my_pe + 1) % n_pes;

    sycl::queue q(sycl::property_list{sycl::property::queue::enable_profiling{}});

    size_t max_groups = 64;
    size_t wg_size = 32;
    size_t iterations = 0;
    size_t min_bytes = 8;
    size_t max_bytes = 1048576;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--max-groups") && i + 1 < argc)
            max_groups = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) wg_size = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "-i") && i + 1 < argc)
            iterations = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc)
            max_bytes = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--min") && i + 1 < argc)
            min_bytes = strtoull(argv[++i], nullptr, 10);
    }

    if (max_groups == 0 || wg_size == 0 || min_bytes == 0 || min_bytes > max_bytes) {
        if (my_pe == 0)
            fprintf(stderr, "--max-groups, -w, and --min must be positive and --min <= -m\n");
        ishmem_finalize();
        return 2;
    }

    if (const char *e = getenv("BENCH_QP_STRIDE")) {
        unsigned long v = strtoul(e, nullptr, 10);
        if (v >= 1) qp_stride = static_cast<unsigned int>(v);
    }

    if (const char *e = getenv("BENCH_WG_PITCH")) wg_pitch = strtoull(e, nullptr, 10);

    /* The rate table always moves 8 bytes per WG and the correctness check
     * moves check_bytes from one WG, whatever -m says. */
    constexpr size_t check_bytes = 4096;
    size_t buf_size =
        std::max(max_groups * std::max({wg_pitch, max_bytes, size_t{8}}), check_bytes);
    uint8_t *src = static_cast<uint8_t *>(ishmem_malloc(buf_size));
    uint8_t *dest = static_cast<uint8_t *>(ishmem_malloc(buf_size));
    int *errors = static_cast<int *>(ishmem_malloc(sizeof(int)));

    if (!src || !dest || !errors) {
        fprintf(stderr, "[%d] allocation failed\n", my_pe);
        ishmem_finalize();
        return 1;
    }

    q.memset(src, 0xAB, buf_size).wait();
    q.memset(dest, 0, buf_size).wait();
    ishmem_barrier_all();

    constexpr int warmup_iters = 5;
    constexpr int trials = 5;

    if (my_pe == 0) {
        printf("\n=== PUT Bandwidth Scaling (QP-Specific APIs) (GB/s) ===\n");
        printf("  PEs=%d, wg_size=%zu, QPS_PER_PE should >= max_groups * stride=%zu (stride=%u)\n",
               n_pes, wg_size, max_groups * static_cast<size_t>(qp_stride), qp_stride);
        printf("  APIs: putmem_nbi_work_group_qp + quiet_work_group_qp\n");
        printf("%-12s", "msg_bytes");
        for (size_t g = 1; g <= max_groups; g *= 2)
            printf("%-14zu", g);
        printf("\n");
    }

    for (size_t msg = min_bytes; msg <= max_bytes; msg *= 2) {
        if (my_pe == 0) printf("%-12zu", msg);

        for (size_t groups = 1; groups <= max_groups; groups *= 2) {
            const size_t iters = trial_iters(msg, groups, iterations);

            run_bw(q, src, dest, groups, wg_size, msg, peer, static_cast<int32_t>(warmup_iters));
            ishmem_barrier_all();

            double best_bw = 0;
            for (int t = 0; t < trials; t++) {
                ishmem_barrier_all();
                double dur =
                    run_bw(q, src, dest, groups, wg_size, msg, peer, static_cast<int32_t>(iters));
                if (my_pe == 0) {
                    double bw = static_cast<double>(msg * groups * iters) / dur / 1e9;
                    if (bw > best_bw) best_bw = bw;
                }
            }

            if (my_pe == 0) printf("%-14.3f", best_bw);
            ishmem_barrier_all();
        }

        if (my_pe == 0) printf("\n");
        fflush(stdout);
    }

    /* Put Rate table for 8B messages */
    if (my_pe == 0) {
        printf("\n=== PUT Rate Scaling (8B messages, MOPS) ===\n");
        printf("%-8s %-10s %-12s %-12s\n", "#WG", "#threads", "MOPS", "BW(MB/s)");
    }

    for (size_t groups = 1; groups <= max_groups; groups *= 2) {
        size_t msg = 8;
        const size_t iters = trial_iters(msg, groups, iterations);

        run_bw(q, src, dest, groups, wg_size, msg, peer, static_cast<int32_t>(warmup_iters));
        ishmem_barrier_all();

        double best_mops = 0;
        for (int t = 0; t < trials; t++) {
            ishmem_barrier_all();
            double dur =
                run_bw(q, src, dest, groups, wg_size, msg, peer, static_cast<int32_t>(iters));
            if (my_pe == 0) {
                double mops = static_cast<double>(groups * iters) / dur / 1e6;
                if (mops > best_mops) best_mops = mops;
            }
        }

        if (my_pe == 0) {
            printf("%-8zu %-10zu %-12.3f %-12.3f\n", groups, groups * wg_size, best_mops,
                   best_mops * 8.0);
        }
        ishmem_barrier_all();
    }

    /* Correctness Check */
    if (my_pe == 0) printf("\n--- Correctness check ---\n");
    q.memset(dest, 0, buf_size).wait();
    ishmem_barrier_all();
    run_bw(q, src, dest, 1, wg_size, check_bytes, peer, 1);
    ishmem_barrier_all();

    std::vector<uint8_t> host(check_bytes);
    q.memcpy(host.data(), dest, check_bytes).wait();
    int local_errors = 0;
    for (size_t i = 0; i < check_bytes; i++) {
        if (host[i] != 0xAB) local_errors++;
    }

    /* Every PE checks what its neighbour put; sum so a failure on any PE fails the run. */
    q.memcpy(errors, &local_errors, sizeof(int)).wait();
    ishmem_int_sum_reduce(ISHMEM_TEAM_WORLD, errors, errors, 1);
    int total_errors = 0;
    q.memcpy(&total_errors, errors, sizeof(int)).wait();
    if (my_pe == 0) {
        if (total_errors == 0) printf("PASS: correctness check passed\n");
        else printf("FAIL: %d errors in correctness check across all PEs\n", total_errors);
    }

    ishmem_free(errors);
    ishmem_free(src);
    ishmem_free(dest);
    ishmem_finalize();
    return (total_errors == 0) ? 0 : 1;
}
