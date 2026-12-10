/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Ring allgather over IBGDA -- standalone benchmark.
 *
 * Required run configuration:
 *   ISHMEM_IB_ENABLE_IBGDA=1
 *   ISHMEM_IBGDA_DIRECT_DOORBELL=1
 *   ISHMEM_ENABLE_GPU_IPC=0
 *   ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=0   <-- must be 0, not 1
 *   ISHMEM_IBGDA_QPS_PER_PE=4
 *   ISHMEM_IBGDA_BAR_BACKEND=igub
 *   ISHMEM_IB_TRAFFIC_CLASS=96
 */

#include <common.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <algorithm>

/* Upper bound on work-groups; the pad is sized n_pes * this so the runtime
 * (shard-dependent) num_wg can vary per call without reallocating.  Parallelism
 * comes from running one independent ring pipeline per work-group, so this
 * wants to be > 1. */
static int32_t g_max_wg = 16;
constexpr int32_t RING_MAX_WG_CAP = 16;
constexpr int64_t RING_THREADS = 256;

/* Deterministic, rank-independent split of a shard into work-group slices.
 * Must be identical on every PE because the pad slot layout depends on it. */
static void compute_launch(int64_t shard_bytes, int64_t threads, int32_t &num_wg,
                           int64_t &slice_bytes)
{
    constexpr int64_t kAlign = 16; /* keep every slice offset 16B-aligned */
    const int64_t per_wg = threads * kAlign;
    int64_t nwg = (shard_bytes + per_wg - 1) / per_wg;
    if (nwg < 1) nwg = 1;
    if (nwg > g_max_wg) nwg = g_max_wg;
    int64_t sb = (shard_bytes + nwg - 1) / nwg;
    sb = ((sb + kAlign - 1) / kAlign) * kAlign;
    nwg = (shard_bytes + sb - 1) / sb;
    if (nwg < 1) nwg = 1;
    num_wg = static_cast<int32_t>(nwg);
    slice_bytes = sb;
}

struct RingAllgatherKernel {
    uint8_t *symm_base; /* symmetric data region: n_pes slots of shard_bytes */
    uint64_t *pad;      /* symmetric signal pad: n_pes * num_wg uint64 */
    int64_t shard_bytes;
    int64_t slice_bytes;
    int32_t rank;
    int32_t world_size;
    int32_t right;
    int32_t num_wg;
    uint64_t tag;

    void operator()(sycl::nd_item<1> item) const
    {
        auto grp = item.get_group();
        const int32_t wg = static_cast<int32_t>(item.get_group(0));
        const int32_t lid = static_cast<int32_t>(item.get_local_id(0));

        /* This work-group's byte slice of one slot. */
        const int64_t base = static_cast<int64_t>(wg) * slice_bytes;
        int64_t cnt = shard_bytes - base;
        if (cnt > slice_bytes) cnt = slice_bytes;
        if (cnt < 0) cnt = 0;

        /* Phase 0: push our own slice plus the matching flag on the same RC QP,
         * so the flag is never visible before the data.
         *
         * Use the work-group collective form.  Its direct-doorbell branch goes
         * through the IBGDA AMO for the signal half, which works provided the
         * run uses ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=0 (see the header
         * comment). */
        const int64_t local_off = static_cast<int64_t>(rank) * shard_bytes + base;
        ishmemx_putmem_signal_work_group(static_cast<void *>(symm_base + local_off),
                                         static_cast<const void *>(symm_base + local_off),
                                         static_cast<size_t>(cnt), pad + wg, tag, ISHMEM_SIGNAL_SET,
                                         right, grp);

        /* Steps 1..ws-1: at step t the left peer has delivered slot
         * (rank-t) mod ws and bumped our pad[(t-1)*num_wg + wg]. */
        for (int32_t t = 1; t < world_size; ++t) {
            if (lid == 0) {
                ishmem_uint64_wait_until(pad + ((t - 1) * num_wg + wg), ISHMEM_CMP_EQ, tag);
                /* Only the leader observes the flag, so only the leader has an
                 * acquire that pairs with the remote NIC's release of the
                 * slice.  Establish that edge here, before the barrier. */
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            }
            /* Fences global memory, not just local: the barrier both
             * rendezvouses the group and propagates the leader's acquired view
             * of the delivered slice to every work-item that is about to read
             * or forward it. */
            sycl::group_barrier(grp);

            if (t < world_size - 1) {
                const int32_t idx = (rank - t + world_size) % world_size;
                const int64_t off = static_cast<int64_t>(idx) * shard_bytes + base;
                ishmemx_putmem_signal_work_group(static_cast<void *>(symm_base + off),
                                                 static_cast<const void *>(symm_base + off),
                                                 static_cast<size_t>(cnt), pad + (t * num_wg + wg),
                                                 tag, ISHMEM_SIGNAL_SET, right, grp);
            }
        }

        /* No global quiet here: another work-group may still be filling a
         * claimed SQ slot on the same QP. */
    }
};

int main(int argc, char **argv)
{
    ishmem_init();

    sycl::queue q;
    const int my_pe = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    if (npes < 2) {
        if (my_pe == 0) std::cerr << "This benchmark requires at least 2 PEs\n";
        ishmem_finalize();
        return 1;
    }

    /* Sweep configuration */
    size_t max_shard = 8u << 20; /* 8 MB per PE */
    size_t min_shard = 1024;
    int iters = 50;
    bool csv = false;
    bool run_baseline = true;
    bool skip_ring = false; /* negative control: prove the checker catches a miss */
    for (int i = 1; i < argc; i += 1) {
        std::string a = argv[i];
        if (a == "--csv") csv = true;
        else if (a == "--no-baseline") run_baseline = false;
        else if (a == "--skip-ring") skip_ring = true;
        else if (a == "-m" && i + 1 < argc) max_shard = std::stoul(argv[++i]);
        else if (a == "-n" && i + 1 < argc) min_shard = std::stoul(argv[++i]);
        else if (a == "-i" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (a == "--max-wg" && i + 1 < argc) {
            g_max_wg = std::stoi(argv[++i]);
            if (g_max_wg < 1) g_max_wg = 1;
            if (g_max_wg > RING_MAX_WG_CAP) g_max_wg = RING_MAX_WG_CAP;
        } else if (a == "-h" || a == "--help") {
            if (my_pe == 0)
                std::cout << "Usage: ring_allgather_ibgda [--csv] [--no-baseline] [--skip-ring]"
                             " [-n min_shard_bytes] [-m max_shard_bytes]"
                             " [-i iterations] [--max-wg N]\n"
                             "  -n must be >= 8 and a multiple of 8; the sweep doubles it\n"
                             "     until it exceeds -m, so every shard stays 8B aligned\n"
                             "  --skip-ring is a negative control: it never launches the ring,\n"
                             "     so both verify() calls must FAIL.  Timings are meaningless.\n";
            ishmem_finalize();
            return 0;
        }
    }

    /* The fill and verify kernels view a shard as an array of uint64_t, so the
     * sweep must never produce a shard that is smaller than 8 bytes (verify
     * would divide by zero) or unaligned (misaligned access plus unchecked
     * tail bytes).  Every shard comes from doubling min_shard, so constraining
     * min_shard is enough; max_shard is only a loop bound. */
    if (min_shard < sizeof(uint64_t) || (min_shard % sizeof(uint64_t)) != 0) {
        if (my_pe == 0)
            std::cerr << "-n must be >= " << sizeof(uint64_t) << " and a multiple of "
                      << sizeof(uint64_t) << " bytes (got " << min_shard << ")\n";
        ishmem_finalize();
        return 1;
    }
    if (max_shard < min_shard) {
        if (my_pe == 0)
            std::cerr << "-m (" << max_shard << ") must be >= -n (" << min_shard << ")\n";
        ishmem_finalize();
        return 1;
    }

    const size_t symm_bytes = max_shard * static_cast<size_t>(npes);
    uint8_t *symm = static_cast<uint8_t *>(ishmem_malloc(symm_bytes));
    uint8_t *ref = static_cast<uint8_t *>(ishmem_malloc(symm_bytes));
    const size_t pad_slots = static_cast<size_t>(npes) * RING_MAX_WG_CAP;
    uint64_t *pad = static_cast<uint64_t *>(ishmem_malloc(pad_slots * sizeof(uint64_t)));

    if (symm == nullptr || ref == nullptr || pad == nullptr) {
        if (my_pe == 0) std::cerr << "ishmem_malloc failed\n";
        ishmem_finalize();
        return 1;
    }

    /* Pads are never cleared again: the strictly increasing tag makes stale
     * values from earlier calls unmatchable. */
    q.memset(pad, 0, pad_slots * sizeof(uint64_t)).wait_and_throw();
    ishmem_barrier_all();

    if (my_pe == 0) {
        if (csv) {
            std::cout << "csv,test,npes,shard_bytes,total_bytes,num_wg,threads,"
                         "latency_us,algo_bw_mb,bus_bw_mb\n";
        } else {
            std::cout << "=== Ring Allgather over IBGDA (" << npes << " PEs) ===\n"
                      << "GPU: " << q.get_device().get_info<sycl::info::device::name>() << "\n\n"
                      << std::setw(12) << "shard" << std::setw(8) << "wg" << std::setw(14)
                      << "ring_us" << std::setw(14) << "ring_GB/s";
            if (run_baseline)
                std::cout << std::setw(14) << "fcollect_us" << std::setw(14) << "fcol_GB/s"
                          << std::setw(10) << "speedup";
            std::cout << "\n";
        }
    }

    uint64_t tag = 0;
    size_t errors = 0;

    for (size_t shard = min_shard; shard <= max_shard; shard <<= 1) {
        const size_t total = shard * static_cast<size_t>(npes);
        const int32_t right = (my_pe + 1) % npes;

        int32_t num_wg = 1;
        int64_t slice_bytes = static_cast<int64_t>(shard);
        compute_launch(static_cast<int64_t>(shard), RING_THREADS, num_wg, slice_bytes);

        /* Fill our own slot with a pattern that uniquely identifies (slot,
         * offset).  A 64-bit tag means any misplacement, truncation or stale
         * byte is detectable -- an 8-bit pattern would alias. */
        const size_t my_off = static_cast<size_t>(my_pe) * shard;
        const size_t sh64 = shard / sizeof(uint64_t);
        q.submit([&](sycl::handler &h) {
             uint64_t *b64 = reinterpret_cast<uint64_t *>(symm + my_off);
             uint64_t pe = static_cast<uint64_t>(my_pe);
             h.parallel_for(sycl::range<1>(sh64), [=](sycl::id<1> i) {
                 b64[i[0]] = (pe << 40) | static_cast<uint64_t>(i[0]);
             });
         }).wait_and_throw();
        ishmem_barrier_all();

        /* Verify every slot r holds PE r's pattern, element for element. */
        auto verify = [&](const char *phase) {
            size_t *d_err = static_cast<size_t *>(sycl::malloc_device(sizeof(size_t), q));
            if (d_err == nullptr) {
                if (my_pe == 0) {
                    std::cerr << "  [FAIL] shard " << shard << " (" << phase
                              << "): device allocation for the error counter failed\n";
                }
                errors += 1;
                return;
            }
            q.memset(d_err, 0, sizeof(size_t)).wait_and_throw();
            uint64_t *b64 = reinterpret_cast<uint64_t *>(symm);
            size_t total64 = (shard * static_cast<size_t>(npes)) / sizeof(uint64_t);
            size_t s64 = sh64;
            q.submit([&](sycl::handler &h) {
                 h.parallel_for(sycl::range<1>(total64), [=](sycl::id<1> i) {
                     size_t idx = i[0];
                     uint64_t want = (static_cast<uint64_t>(idx / s64) << 40) |
                                     static_cast<uint64_t>(idx % s64);
                     if (b64[idx] != want) {
                         sycl::atomic_ref<size_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::device,
                                          sycl::access::address_space::global_space>
                             a(*d_err);
                         a.fetch_add(1);
                     }
                 });
             }).wait_and_throw();
            size_t h_err = 0;
            q.memcpy(&h_err, d_err, sizeof(size_t)).wait_and_throw();
            sycl::free(d_err, q);
            errors += h_err;
            if (h_err != 0 && my_pe == 0) {
                std::cerr << "  [FAIL] shard " << shard << " (" << phase << "): " << h_err
                          << " mismatches\n";
            }
        };

        auto launch_ring = [&](uint64_t t) {
            return q.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_wg) * RING_THREADS),
                                  sycl::range<1>(RING_THREADS)),
                RingAllgatherKernel{symm, pad, static_cast<int64_t>(shard), slice_bytes,
                                    static_cast<int32_t>(my_pe), static_cast<int32_t>(npes), right,
                                    num_wg, t});
        };

        /* Warmup + correctness */
        if (!skip_ring) launch_ring(++tag).wait_and_throw();
        ishmem_barrier_all();
        verify("warmup");

        /* Timed loop.  Each iteration must be joined before the next one
         * reuses a pad slot with a higher tag, otherwise a peer still spinning
         * on wait_until(EQ, old_tag) can have its slot overwritten.
         *
         * --skip-ring also suppresses the ring here, not just in the warmup:
         * the flag is a negative control that must leave the destination
         * unwritten for both verify() calls, so that a verify() which cannot
         * actually detect corruption shows up as a false PASS.  The reported
         * timings are meaningless in that mode. */
        ishmem_barrier_all();
        double best = 1e30;
        for (int rep = 0; rep < 3; rep += 1) {
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < iters; i += 1) {
                if (!skip_ring) launch_ring(++tag).wait_and_throw();
                ishmem_barrier_all();
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            best = std::min(best, us);
        }

        /* Re-verify after the timed loop: the warmup check alone would not
         * catch a race that only shows up under sustained back-to-back calls. */
        ishmem_barrier_all();
        verify("post-timing");

        /* Baseline: the stock fcollect on the same data volume. */
        double base_us = 0.0;
        if (run_baseline) {
            ishmem_barrier_all();
            double bb = 1e30;
            for (int rep = 0; rep < 3; rep += 1) {
                auto t0 = std::chrono::high_resolution_clock::now();
                for (int i = 0; i < iters; i += 1) {
                    q.submit([&](sycl::handler &h) {
                         uint8_t *src = symm + my_off;
                         uint8_t *dst = ref;
                         size_t n = shard;
                         h.single_task([=]() { ishmem_uint8_fcollect(dst, src, n); });
                     }).wait_and_throw();
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                bb = std::min(bb, us);
            }
            base_us = bb;
        }

        /* Algorithm bandwidth: total bytes materialized per PE.
         * Bus bandwidth: bytes actually crossing the wire, (ws-1)/ws of total. */
        const double algo_mb = (double) total / best;             /* B/us == MB/s */
        const double bus_mb = (double) shard * (npes - 1) / best; /* per-PE wire traffic */

        if (my_pe == 0) {
            if (csv) {
                std::cout << "csv,ring_allgather," << npes << "," << shard << "," << total << ","
                          << num_wg << "," << RING_THREADS << "," << best << "," << algo_mb << ","
                          << bus_mb << "\n";
                if (run_baseline) {
                    std::cout << "csv,fcollect," << npes << "," << shard << "," << total << ",1,1,"
                              << base_us << "," << (double) total / base_us << ","
                              << (double) shard * (npes - 1) / base_us << "\n";
                }
            } else {
                std::cout << std::fixed << std::setprecision(2) << std::setw(12) << shard
                          << std::setw(8) << num_wg << std::setw(14) << best << std::setw(14)
                          << algo_mb / 1000.0;
                if (run_baseline) {
                    std::cout << std::setw(14) << base_us << std::setw(14)
                              << ((double) total / base_us) / 1000.0 << std::setw(9)
                              << base_us / best << "x";
                }
                std::cout << "\n";
            }
        }
    }

    ishmem_barrier_all();
    if (my_pe == 0) {
        std::cout << (errors == 0 ? "\nAll sizes verified OK\n" : "\nVERIFICATION FAILED\n");
    }

    ishmem_free(pad);
    ishmem_free(ref);
    ishmem_free(symm);
    ishmem_finalize();
    return errors == 0 ? 0 : 1;
}
