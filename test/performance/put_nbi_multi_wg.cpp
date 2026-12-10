/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * put_nbi_multi_wg — Multi-work-group put_nbi correctness + bandwidth test.
 *
 * Purpose: stress-test the concurrent WQE posting path where multiple GPU
 * work-groups simultaneously call ishmem_putmem_nbi() / ishmemx_putmem_nbi_work_group()
 * targeting the same remote PE (same QP).  This exercises:
 *   - Concurrent fetch_add on nic_wq_cnt (slot claiming)
 *   - Parallel WQE construction
 *   - ready_pi contiguous prefix protocol
 *   - quiet() doorbell + CQ polling for all outstanding WQEs
 *
 * Correctness: each WG writes a unique pattern to a distinct region of the
 * remote symmetric buffer.  After quiet + barrier, the target PE verifies
 * every byte matches the expected pattern.
 *
 * Modes:
 *   --mode device    : WG leader calls ishmem_putmem_nbi (single-thread NBI)
 *   --mode workgroup : all threads in WG call ishmemx_putmem_nbi_work_group
 *
 * Usage:
 *   put_nbi_multi_wg [-g <num_groups>] [-w <wg_size>] [-m <max_bytes>]
 *                    [--min <min_bytes>] [-i <iterations>] [--mode device|workgroup|both]
 *                    [-c] [--no-verify]
 */

#include <ishmem.h>
#include <ishmemx.h>
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [-g groups] [-w wg_size] [-m max_bytes] [--min min_bytes]\n"
            "          [-i iters] [--mode device|workgroup|subgroup|qp|subgroup_qp]\n"
            "          [--num-qps N] [-c] [--no-verify]\n",
            prog);
}

/* Fill pattern: each WG writes (gid * 137 + byte_offset + 1) & 0xFF
 * This is a simple hash that varies by both WG and byte position. */
static inline uint8_t expected_pattern(size_t gid, size_t byte_offset)
{
    return static_cast<uint8_t>((gid * 137 + byte_offset + 1) & 0xFF);
}

/* ─── Correctness verification kernel ─── */
static size_t verify_data(sycl::queue &q, uint8_t *dest, size_t num_groups, size_t msg_bytes,
                          int *d_errors)
{
    q.memset(d_errors, 0, sizeof(int)).wait();

    size_t total_bytes = num_groups * msg_bytes;
    size_t verify_threads = std::min(total_bytes, (size_t) 1024);
    if (verify_threads == 0) verify_threads = 1;

    q.parallel_for(sycl::range<1>(verify_threads), [=](sycl::id<1> id) {
         size_t tid = id[0];
         size_t stride = verify_threads;
         for (size_t i = tid; i < total_bytes; i += stride) {
             size_t gid = i / msg_bytes;
             size_t off = i % msg_bytes;
             uint8_t expected = expected_pattern(gid, off);
             if (dest[i] != expected) {
                 sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                  sycl::access::address_space::global_space>
                     err_ref(*d_errors);
                 err_ref.fetch_add(1);
             }
         }
     }).wait();

    int h_errors = 0;
    q.memcpy(&h_errors, d_errors, sizeof(int)).wait();
    return static_cast<size_t>(h_errors);
}

/* ─── Mode: device (single WG, each thread independently does ishmem_putmem_nbi) ─── */
static double run_device_mode(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t num_groups,
                              size_t /*wg_size*/, size_t msg_bytes, size_t iters, int target_pe,
                              int * /*d_done*/)
{
    size_t per_wg_offset = msg_bytes;

    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_groups), sycl::range<1>(num_groups)),
        [=](sycl::nd_item<1> it) {
            size_t gid = it.get_local_linear_id();

            uint8_t *my_src = src + gid * per_wg_offset;
            uint8_t *my_dest = dest + gid * per_wg_offset;
            for (size_t i = 0; i < iters; i++) {
                ishmem_putmem_nbi(my_dest, my_src, msg_bytes, target_pe);
            }
            sycl::group_barrier(it.get_group());

            if (gid == 0) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                ishmem_quiet();
            }
        });
    e.wait_and_throw();

    auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (end - start) * 1e-9;
}

/* ─── Mode: workgroup (all threads call ishmemx_putmem_nbi_work_group) ─── */
static double run_workgroup_mode(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t num_groups,
                                 size_t wg_size, size_t msg_bytes, size_t iters, int target_pe,
                                 int *d_done)
{
    size_t total_threads = num_groups * wg_size;
    size_t per_wg_offset = msg_bytes;

    q.memset(d_done, 0, sizeof(int)).wait();

    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_threads), sycl::range<1>(wg_size)),
        [=](sycl::nd_item<1> it) {
            auto grp = it.get_group();
            size_t gid = grp.get_group_linear_id();
            size_t lid = it.get_local_linear_id();

            uint8_t *my_src = src + gid * per_wg_offset;
            uint8_t *my_dest = dest + gid * per_wg_offset;
            for (size_t i = 0; i < iters; i++) {
                ishmemx_putmem_nbi_work_group(my_dest, my_src, msg_bytes, target_pe, grp);
            }
            sycl::group_barrier(grp);

            if (lid == 0) {
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    done_ref(*d_done);
                int prev = done_ref.fetch_add(1);
                if (prev == static_cast<int>(num_groups) - 1) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    ishmem_quiet();
                }
            }
        });
    e.wait_and_throw();

    auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (end - start) * 1e-9;
}

/* ─── Mode: subgroup (each subgroup cooperatively does NBI) ─── */
static double run_subgroup_mode(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t num_groups,
                                size_t wg_size, size_t msg_bytes, size_t iters, int target_pe,
                                int *d_done, size_t num_qps)
{
    size_t total_threads = num_groups * wg_size;
    size_t per_wg_offset = msg_bytes;

    q.memset(d_done, 0, sizeof(int)).wait();

    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_threads), sycl::range<1>(wg_size)),
        [=](sycl::nd_item<1> it) {
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            size_t gid = grp.get_group_linear_id();
            size_t lid = it.get_local_linear_id();
            size_t sg_id = sg.get_group_linear_id();
            unsigned int qp_id = static_cast<unsigned int>(gid % num_qps);

            uint8_t *my_src = src + gid * per_wg_offset;
            uint8_t *my_dest = dest + gid * per_wg_offset;

            /* Only the first subgroup in each WG posts data */
            bool active = (sg_id == 0);
            for (size_t i = 0; i < iters; i++) {
                ishmemx_putmem_nbi_subgroup(my_dest, my_src, msg_bytes, target_pe, qp_id, active,
                                            sg, (i == iters - 1));
            }
            sycl::group_barrier(grp);

            if (lid == 0) {
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    done_ref(*d_done);
                int prev = done_ref.fetch_add(1);
                if (prev == static_cast<int>(num_groups) - 1) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    ishmem_quiet();
                }
            }
        });
    e.wait_and_throw();

    auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (end - start) * 1e-9;
}

/* ─── Mode: qp (each thread uses explicit QP round-robin) ─── */
static double run_qp_mode(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t num_groups,
                          size_t /*wg_size*/, size_t msg_bytes, size_t iters, int target_pe,
                          int *d_done, size_t num_qps)
{
    size_t per_wg_offset = msg_bytes;

    q.memset(d_done, 0, sizeof(int)).wait();

    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_groups), sycl::range<1>(num_groups)),
        [=](sycl::nd_item<1> it) {
            size_t gid = it.get_local_linear_id();
            unsigned int qp_id = static_cast<unsigned int>(gid % num_qps);

            uint8_t *my_src = src + gid * per_wg_offset;
            uint8_t *my_dest = dest + gid * per_wg_offset;
            for (size_t i = 0; i < iters; i++) {
                ishmemx_putmem_nbi_qp(my_dest, my_src, msg_bytes, target_pe, qp_id);
            }
            sycl::group_barrier(it.get_group());

            if (gid == 0) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                ishmem_quiet();
            }
        });
    e.wait_and_throw();

    auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (end - start) * 1e-9;
}

/* ─── Mode: subgroup_qp (subgroup cooperative NBI with explicit QP) ─── */
static double run_subgroup_qp_mode(sycl::queue &q, uint8_t *src, uint8_t *dest, size_t num_groups,
                                   size_t wg_size, size_t msg_bytes, size_t iters, int target_pe,
                                   int *d_done, size_t num_qps)
{
    size_t total_threads = num_groups * wg_size;
    size_t per_wg_offset = msg_bytes;

    q.memset(d_done, 0, sizeof(int)).wait();

    auto e = q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(total_threads), sycl::range<1>(wg_size)),
        [=](sycl::nd_item<1> it) {
            auto grp = it.get_group();
            auto sg = it.get_sub_group();
            size_t gid = grp.get_group_linear_id();
            size_t lid = it.get_local_linear_id();
            size_t sg_id = sg.get_group_linear_id();
            unsigned int qp_id = static_cast<unsigned int>(gid % num_qps);

            uint8_t *my_src = src + gid * per_wg_offset;
            uint8_t *my_dest = dest + gid * per_wg_offset;

            bool active = (sg_id == 0);
            for (size_t i = 0; i < iters; i++) {
                ishmemx_putmem_nbi_subgroup(my_dest, my_src, msg_bytes, target_pe, qp_id, active,
                                            sg, (i == iters - 1));
            }
            sycl::group_barrier(grp);

            if (lid == 0) {
                sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    done_ref(*d_done);
                int prev = done_ref.fetch_add(1);
                if (prev == static_cast<int>(num_groups) - 1) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    ishmem_quiet();
                }
            }
        });
    e.wait_and_throw();

    auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (double) (end - start) * 1e-9;
}

int main(int argc, char **argv)
{
    ishmem_init();

    int my_pe = ishmem_my_pe();
    int n_pes = ishmem_n_pes();
    int target_pe = (my_pe + 1) % n_pes;

    sycl::queue q(sycl::property_list{sycl::property::queue::enable_profiling{}});

    /* Defaults */
    size_t num_groups = 8;
    size_t wg_size = 32;
    size_t iterations = 0; /* 0 = auto-tune */
    size_t min_bytes = 8;
    size_t max_bytes = 4194304; /* 4 MiB */
    bool csv = false;
    bool verify = true;
    int mode = 0; /* 0=device, 1=workgroup, 3=subgroup, 4=qp, 5=subgroup_qp */
    size_t num_qps = 2;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-c") == 0) csv = true;
        else if (strcmp(argv[i], "--no-verify") == 0) verify = false;
        else if (strcmp(argv[i], "-g") == 0 && i + 1 < argc) num_groups = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "-w") == 0 && i + 1 < argc) wg_size = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) iterations = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) max_bytes = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "--min") == 0 && i + 1 < argc)
            min_bytes = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "--num-qps") == 0 && i + 1 < argc)
            num_qps = (size_t) atol(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "device") == 0) mode = 0;
            else if (strcmp(argv[i], "workgroup") == 0) mode = 1;
            else if (strcmp(argv[i], "subgroup") == 0) mode = 3;
            else if (strcmp(argv[i], "qp") == 0) mode = 4;
            else if (strcmp(argv[i], "subgroup_qp") == 0) mode = 5;
            else {
                usage(argv[0]);
                return 1;
            }
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    /* Allocate: each WG gets its own src/dest region to enable correctness check.
     * Total per-PE buffer = num_groups * max_bytes. */
    size_t per_wg_buf = max_bytes;
    size_t total_buf = num_groups * per_wg_buf;

    uint8_t *src = (uint8_t *) ishmem_malloc(total_buf);
    uint8_t *dest = (uint8_t *) ishmem_malloc(total_buf);
    int *d_errors = (int *) sycl::malloc_device(sizeof(int), q);
    int *d_done = (int *) sycl::malloc_device(sizeof(int), q);

    if (!src || !dest || !d_errors || !d_done) {
        fprintf(stderr, "[%d] allocation failed (total=%zu bytes)\n", my_pe, total_buf);
        ishmem_finalize();
        return 1;
    }

    /* Initialize src with unique pattern per WG — will be re-initialized per msg_bytes */
    q.memset(src, 0, total_buf).wait();
    q.memset(dest, 0, total_buf).wait();
    ishmem_barrier_all();

    size_t total_errors = 0;
    const char *mode_name;
    switch (mode) {
        case 0:
            mode_name = "device";
            break;
        case 1:
            mode_name = "workgroup";
            break;
        case 3:
            mode_name = "subgroup";
            break;
        case 4:
            mode_name = "qp";
            break;
        case 5:
            mode_name = "subgroup_qp";
            break;
        default:
            mode_name = "unknown";
            break;
    }

    auto run_mode = [&](size_t msg_bytes, size_t iters) -> double {
        switch (mode) {
            case 0:
                return run_device_mode(q, src, dest, num_groups, wg_size, msg_bytes, iters,
                                       target_pe, d_done);
            case 1:
                return run_workgroup_mode(q, src, dest, num_groups, wg_size, msg_bytes, iters,
                                          target_pe, d_done);
            case 3:
                return run_subgroup_mode(q, src, dest, num_groups, wg_size, msg_bytes, iters,
                                         target_pe, d_done, num_qps);
            case 4:
                return run_qp_mode(q, src, dest, num_groups, wg_size, msg_bytes, iters, target_pe,
                                   d_done, num_qps);
            case 5:
                return run_subgroup_qp_mode(q, src, dest, num_groups, wg_size, msg_bytes, iters,
                                            target_pe, d_done, num_qps);
            default:
                return 1e30;
        }
    };

    if (my_pe == 0) {
        if (csv) {
            printf("csv,put_nbi_multi_wg,mode,%s,npes,%d,groups,%zu,wg_size,%zu\n", mode_name,
                   n_pes, num_groups, wg_size);
            printf("csv,bytes,iters,lat_us,per_wg_bw_mb,agg_bw_mb,errors\n");
        } else {
            printf("\n=== put_nbi_multi_wg [%s] ===\n", mode_name);
            printf("  PEs=%d, target=%d, groups=%zu, wg_size=%zu, verify=%s\n", n_pes, target_pe,
                   num_groups, wg_size, verify ? "ON" : "OFF");
            printf("%-10s %-8s %-12s %-14s %-14s %-8s\n", "bytes", "iters", "lat(us)",
                   "per-WG(MB/s)", "agg(MB/s)", "errors");
        }
    }

    for (size_t msg_bytes = min_bytes; msg_bytes <= max_bytes; msg_bytes *= 2) {
        size_t iters = iterations;
        if (iters == 0) {
            q.memset(dest, 0, total_buf).wait();
            ishmem_barrier_all();
            double cal_t = run_mode(msg_bytes, 1);
            ishmem_barrier_all();
            if (cal_t < 1e-9) cal_t = 1e-6;
            iters = (size_t) (0.01 / cal_t);
            if (iters < 5) iters = 5;
            if (iters > 1000) iters = 1000;
        }

        /* Initialize src with per-WG pattern */
        size_t src_total = num_groups * msg_bytes;
        size_t init_threads = std::min(src_total, (size_t) 1024);
        if (init_threads == 0) init_threads = 1;
        q.parallel_for(sycl::range<1>(init_threads), [=](sycl::id<1> id) {
             size_t tid = id[0];
             for (size_t i = tid; i < src_total; i += init_threads) {
                 size_t gid = i / msg_bytes;
                 size_t off = i % msg_bytes;
                 src[i] = expected_pattern(gid, off);
             }
         }).wait();

        /* ─── Correctness check ─── */
        size_t errors = 0;
        if (verify) {
            q.memset(dest, 0, total_buf).wait();
            ishmem_barrier_all();
            run_mode(msg_bytes, 1);
            ishmem_barrier_all();
            errors = verify_data(q, dest, num_groups, msg_bytes, d_errors);
            total_errors += errors;
        }

        /* ─── Bandwidth measurement ─── */
        q.memset(dest, 0, total_buf).wait();
        ishmem_barrier_all();

        for (int w = 0; w < 3; w++) {
            run_mode(msg_bytes, iters);
        }
        ishmem_barrier_all();

        double best_duration = 1e30;
        for (int trial = 0; trial < 5; trial++) {
            ishmem_barrier_all();
            double t = run_mode(msg_bytes, iters);
            if (my_pe == 0 && t < best_duration) best_duration = t;
        }

        if (my_pe == 0) {
            double per_wg_bw_mb = (double) (msg_bytes * iters) / best_duration / 1e6;
            double agg_bw_mb = per_wg_bw_mb * static_cast<double>(num_groups);
            double lat_us = best_duration * 1e6 / static_cast<double>(iters);

            if (csv) {
                printf("csv,%zu,%zu,%.3f,%.3f,%.3f,%zu\n", msg_bytes, iters, lat_us, per_wg_bw_mb,
                       agg_bw_mb, errors);
            } else {
                printf("%-10zu %-8zu %-12.3f %-14.3f %-14.3f %-8zu\n", msg_bytes, iters, lat_us,
                       per_wg_bw_mb, agg_bw_mb, errors);
            }
            fflush(stdout);
        }
        ishmem_barrier_all();
    }

    /* Final result */
    if (my_pe == 0) {
        if (total_errors == 0) {
            printf("\n[%d] Test PASSED (all data verified correct)\n", my_pe);
        } else {
            printf("\n[%d] Test FAILED (%zu verification errors)\n", my_pe, total_errors);
        }
    }

    sycl::free(d_errors, q);
    sycl::free(d_done, q);
    ishmem_free(src);
    ishmem_free(dest);
    ishmem_finalize();
    return (total_errors > 0) ? 1 : 0;
}
