/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * put_nbi_bw_scaling — NBI PUT bandwidth scaling benchmark.
 *
 * Based on put_nbi_bw.cpp's core loop (NBI put + tail quiet), extended to:
 *   - Sweep 1..128 work-groups
 *   - Sweep message sizes from --min to -m
 *   - Output a matrix: rows=msg_size, columns=#WG
 *
 * Each WG does `iterations` NBI puts, then the last WG to finish calls quiet
 * once.  No inter-WG barrier inside the iteration loop.  With
 * ISHMEM_IBGDA_DIRECT_DOORBELL=1 each WG is pinned to its own QP through
 * ishmemx_putmem_nbi_work_group_qp; otherwise it uses the default QP selection.
 */

#include <ishmem.h>
#include <ishmemx.h>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <strings.h>

struct PutNbiBwKernel {
    uint8_t *src;
    uint8_t *dest;
    uint32_t *counter;
    size_t per_wg_bytes;
    int peer;
    int32_t num_groups;
    int32_t iters;
    int32_t use_qp_api;

    void operator()(sycl::nd_item<1> it) const
    {
        auto grp = it.get_group();
        int32_t gid = static_cast<int32_t>(grp.get_group_linear_id());
        int32_t lid = static_cast<int32_t>(it.get_local_linear_id());
        const unsigned int qp_id = static_cast<unsigned int>(gid);

        uint8_t *my_src = src + static_cast<size_t>(gid) * per_wg_bytes;
        uint8_t *my_dest = dest + static_cast<size_t>(gid) * per_wg_bytes;

        for (int32_t i = 0; i < iters; i++) {
            if (use_qp_api)
                ishmemx_putmem_nbi_work_group_qp(my_dest, my_src, per_wg_bytes, peer, grp, qp_id);
            else ishmemx_putmem_nbi_work_group(my_dest, my_src, per_wg_bytes, peer, grp);
        }

        /* Tail quiet: the last WG to arrive drains all outstanding WQEs.  The
         * kernel cannot complete before that WG does, so the other WGs need not
         * wait for it -- and must not spin, since that would require every WG
         * to be resident at once. */
        sycl::group_barrier(grp);
        if (lid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                ctr_ref(*counter);
            if (ctr_ref.fetch_add(1u) == static_cast<uint32_t>(num_groups - 1)) ishmem_quiet();
        }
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

static double run_bw(sycl::queue &q, uint8_t *src, uint8_t *dest, uint32_t *counter, size_t groups,
                     size_t wg_size, size_t msg_bytes, int peer, int32_t iters, bool use_qp)
{
    q.memset(counter, 0, sizeof(uint32_t)).wait();

    auto e =
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * wg_size), sycl::range<1>(wg_size)),
                       PutNbiBwKernel{src, dest, counter, msg_bytes, peer,
                                      static_cast<int32_t>(groups), iters, use_qp ? 1 : 0});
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

    size_t max_groups = 128;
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

    size_t buf_size = max_groups * std::max(max_bytes, size_t{8});
    uint8_t *src = static_cast<uint8_t *>(ishmem_malloc(buf_size));
    uint8_t *dest = static_cast<uint8_t *>(ishmem_malloc(buf_size));
    uint32_t *counter = static_cast<uint32_t *>(sycl::malloc_device(sizeof(uint32_t), q));

    if (!src || !dest || !counter) {
        fprintf(stderr, "[%d] allocation failed\n", my_pe);
        ishmem_finalize();
        return 1;
    }

    q.memset(src, 0xAB, buf_size).wait();
    q.memset(dest, 0, buf_size).wait();
    ishmem_barrier_all();

    /* Use the explicit QP API only for the direct doorbell.  It is off by
     * default; parse the variable the way src/env_utils.cpp does. */
    const char *dd_env = std::getenv("ISHMEM_IBGDA_DIRECT_DOORBELL");
    const bool use_qp =
        (dd_env != nullptr && strcmp(dd_env, "0") != 0 && strcasecmp(dd_env, "false") != 0);

    constexpr int warmup_iters = 5;
    constexpr int trials = 5;

    if (my_pe == 0) {
        printf("\n=== PUT Bandwidth Scaling (GB/s) ===\n");
        printf("  PEs=%d, wg_size=%zu, QPS_PER_PE should >= max_groups=%zu\n", n_pes, wg_size,
               max_groups);
        printf("%-12s", "msg_bytes");
        for (size_t g = 1; g <= max_groups; g *= 2)
            printf("%-14zu", g);
        printf("\n");
    }

    for (size_t msg = min_bytes; msg <= max_bytes; msg *= 2) {
        if (my_pe == 0) printf("%-12zu", msg);

        for (size_t groups = 1; groups <= max_groups; groups *= 2) {
            const size_t iters = trial_iters(msg, groups, iterations);

            run_bw(q, src, dest, counter, groups, wg_size, msg, peer,
                   static_cast<int32_t>(warmup_iters), use_qp);
            ishmem_barrier_all();

            double best_bw = 0;
            for (int t = 0; t < trials; t++) {
                ishmem_barrier_all();
                double dur = run_bw(q, src, dest, counter, groups, wg_size, msg, peer,
                                    static_cast<int32_t>(iters), use_qp);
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

        run_bw(q, src, dest, counter, groups, wg_size, msg, peer,
               static_cast<int32_t>(warmup_iters), use_qp);
        ishmem_barrier_all();

        double best_mops = 0;
        for (int t = 0; t < trials; t++) {
            ishmem_barrier_all();
            double dur = run_bw(q, src, dest, counter, groups, wg_size, msg, peer,
                                static_cast<int32_t>(iters), use_qp);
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

    sycl::free(counter, q);
    ishmem_free(src);
    ishmem_free(dest);
    ishmem_finalize();
    return 0;
}
