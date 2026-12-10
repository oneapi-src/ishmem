/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Reproducer for the DeepEP internode NORMAL-dispatch F-K3a2 / F-K3b / F6
 * pattern that hangs (or silently corrupts data) with the current iSHMEM
 * IBGDA build. Stresses the SUBGROUP cooperative NBI put on a specific qp
 * with deferred-doorbell (force_db=false) — the exact API path touched by
 * recent iSHMEM commits:
 *   - "Fix cross-subgroup WQE visibility for workgroup QP"
 *   - "fix: stabilize IBGDA cooperative WQE publication"
 *   - "Add cooperative IBGDA NBI put and QP support"
 *   - "Add ishmemx_putmem_nbi_subgroup: sub-group cooperative NBI put"
 *
 * Sender kernel-A (F-K3a2): parallel_for with nqp WGs (each WG owns one qp).
 *   Per WG: 5 field slabs posted via ishmemx_putmem_nbi_subgroup(..., qp,
 *   aligned=true, sg, force_db=false) — mirrors DeepEP's warp-collective
 *   deferred-doorbell NBI put across 5 fields (x/meta/idx/wt/scales).
 *
 * Sender kernel-B (F-K3b, SEPARATE kernel = kernel boundary):
 *   Per WG: WI0 issues ishmemx_quiet_qp(peer, qp) then a system-scope release
 *   fence then ishmemx_long_atomic_add_qp(&flag[qp], -total-1, peer, qp).
 *
 * Receiver kernel (F6): wait for every flag[qp] < 0, then byte-verify payload.
 *
 * Failure modes reproduced (any is sufficient to fingerprint the DeepEP bug):
 *   (a) HANG           : any flag[qp] never lands (poll_cap hit)
 *   (b) DATA CORRUPT   : all flags observed but payload bytes wrong
 *
 * Run (matches DeepEP internode env, 2 PEs 1 per node):
 *   ISHMEM_IBGDA_QPS_PER_PE=4 \
 *   mpirun -n 2 -ppn 1 -hosts node0,node1 ... ./deepep_dispatch_flag_qp
 */

#include <sycl/sycl.hpp>
#include <ishmem.h>
#include <ishmemx.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace {
    inline long getenv_long(const char *k, long dflt)
    {
        const char *s = std::getenv(k);
        if (!s || !*s) return dflt;
        return std::strtol(s, nullptr, 10);
    }
}  // namespace

static constexpr int kSGSize = 32;
static constexpr int kWGSize = 32;

int main(int argc, char **argv)
{
    (void) argc;
    (void) argv;
    ishmem_init();
    const int mype = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    if (npes < 2) {
        if (mype == 0) std::fprintf(stderr, "need >=2 PEs, got %d\n", npes);
        ishmem_finalize();
        return EXIT_FAILURE;
    }
    const int peer = (mype + 1) % npes;

    const long iters = getenv_long("DEEPEP_UT_ITERS", 100);
    const long tokens_per_qp = getenv_long("DEEPEP_UT_TOKENS_PER_QP", 16);
    const long x_row_bytes = getenv_long("DEEPEP_UT_X_ROW_BYTES", 2048);
    const long m_row_bytes = getenv_long("DEEPEP_UT_M_ROW_BYTES", 64);
    const long i_row_bytes = getenv_long("DEEPEP_UT_I_ROW_BYTES", 16);
    const long w_row_bytes = getenv_long("DEEPEP_UT_W_ROW_BYTES", 8);
    const long sc_row_bytes = getenv_long("DEEPEP_UT_SC_ROW_BYTES", 32);
    const long nqp = getenv_long("DEEPEP_UT_NQP", getenv_long("ISHMEM_IBGDA_QPS_PER_PE", 4));
    // DEEPEP_UT_CH_PER_QP: number of channel-WGs that share the SAME qp
    // concurrently. This reproduces DeepEP's num_use_channels x num_qp_ch grid
    // where several WGs alias onto one qp — the exact "cross-subgroup WQE
    // visibility for workgroup QP" case behind commit e2812784. Default 1
    // (single WG per qp) matches the previous UT behaviour; set >=2 to stress
    // the aliasing.
    const long ch_per_qp = getenv_long("DEEPEP_UT_CH_PER_QP", 1);
    const long poll_cap = getenv_long("DEEPEP_UT_POLL_CAP", 50000000);
    const long force_db_l = getenv_long("DEEPEP_UT_FORCE_DB", 0);
    const long post_amo_quiet_l = getenv_long("DEEPEP_UT_POST_AMO_QUIET", 0);

    sycl::queue q(sycl::gpu_selector_v);

    auto slab_bytes = [&](long row) {
        // Per-qp region = ch_per_qp * tokens_per_qp rows; total = nqp regions.
        return static_cast<size_t>(row) * tokens_per_qp * ch_per_qp * nqp;
    };
    const size_t x_bytes = slab_bytes(x_row_bytes);
    const size_t m_bytes = slab_bytes(m_row_bytes);
    const size_t i_bytes = slab_bytes(i_row_bytes);
    const size_t w_bytes = slab_bytes(w_row_bytes);
    const size_t sc_bytes = slab_bytes(sc_row_bytes);

    uint8_t *src_x = static_cast<uint8_t *>(ishmem_malloc(x_bytes));
    uint8_t *src_m = static_cast<uint8_t *>(ishmem_malloc(m_bytes));
    uint8_t *src_i = static_cast<uint8_t *>(ishmem_malloc(i_bytes));
    uint8_t *src_w = static_cast<uint8_t *>(ishmem_malloc(w_bytes));
    uint8_t *src_sc = static_cast<uint8_t *>(ishmem_malloc(sc_bytes));
    uint8_t *dst_x = static_cast<uint8_t *>(ishmem_malloc(x_bytes));
    uint8_t *dst_m = static_cast<uint8_t *>(ishmem_malloc(m_bytes));
    uint8_t *dst_i = static_cast<uint8_t *>(ishmem_malloc(i_bytes));
    uint8_t *dst_w = static_cast<uint8_t *>(ishmem_malloc(w_bytes));
    uint8_t *dst_sc = static_cast<uint8_t *>(ishmem_malloc(sc_bytes));
    long *flag = static_cast<long *>(ishmem_calloc(static_cast<size_t>(nqp), sizeof(long)));

    int *host_err = sycl::malloc_host<int>(1, q);
    long *host_hang_qp = sycl::malloc_host<long>(1, q);
    long *host_spins = sycl::malloc_host<long>(1, q);
    int rc = EXIT_SUCCESS;

    const bool force_db = (force_db_l != 0);
    const bool post_amo_quiet = (post_amo_quiet_l != 0);

    if (mype == 0) {
        std::printf(
            "deepep_dispatch_flag_qp[v2/subgroup]: PEs=%d peer=%d nqp=%ld ch_per_qp=%ld "
            "iters=%ld tokens_per_qp=%ld poll_cap=%ld force_db=%d post_amo_quiet=%d\n"
            "  field row_bytes: x=%ld m=%ld i=%ld w=%ld sc=%ld\n",
            npes, peer, nqp, ch_per_qp, iters, tokens_per_qp, poll_cap, (int) force_db,
            (int) post_amo_quiet, x_row_bytes, m_row_bytes, i_row_bytes, w_row_bytes, sc_row_bytes);
        std::fflush(stdout);
    }

    // F-K3a2 payload grid: num_use_channels * num_qp_ch WGs. channel_id and
    // qp are decoded as (linear / num_qp_ch, linear % num_qp_ch). Multiple
    // channel_ids alias onto the same qp = "cross-subgroup WQE visibility"
    // stress. Payload rows tile per-(channel_id, qp) into disjoint slabs so
    // there's no data-side race — only the WQE/qp state race is exercised.
    const size_t nWG_payload = static_cast<size_t>(nqp) * static_cast<size_t>(ch_per_qp);
    // F-K3b flag grid: one WG per qp (matches DeepEP's num_rdma_ranks *
    // num_qp_ch → we have num_rdma_ranks=1 in the 2-PE UT).
    const size_t nWG_flag = static_cast<size_t>(nqp);

    for (long it = 0; it < iters; ++it) {
        const long seed = mype * 1000000L + it * 131 + 1;
        const long total_tokens = tokens_per_qp * ch_per_qp * nqp;
        (void) total_tokens;

        auto init_slab = [&](uint8_t *base, size_t bytes, long seed_off) {
            q.submit([&](sycl::handler &h) {
                const long s = seed + seed_off;
                h.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> id) {
                    base[id] = static_cast<uint8_t>((s + static_cast<long>(id[0])) & 0xFF);
                });
            });
        };
        init_slab(src_x, x_bytes, 0);
        init_slab(src_m, m_bytes, 1);
        init_slab(src_i, i_bytes, 2);
        init_slab(src_w, w_bytes, 3);
        init_slab(src_sc, sc_bytes, 4);

        q.submit([&](sycl::handler &h) {
            const long nqp_c = nqp;
            h.single_task([=]() {
                for (long qp = 0; qp < nqp_c; ++qp)
                    flag[qp] = 0;
            });
        });
        q.memset(dst_x, 0xAA, x_bytes);
        q.memset(dst_m, 0xAA, m_bytes);
        q.memset(dst_i, 0xAA, i_bytes);
        q.memset(dst_w, 0xAA, w_bytes);
        q.memset(dst_sc, 0xAA, sc_bytes).wait();
        // Deliberately NO ishmem_barrier_all() here — DeepEP's dispatch/combine
        // loop doesn't quiesce between iters, so qp WQE indices / CQ state
        // accumulate. Set DEEPEP_UT_BARRIER=1 to restore per-iter barrier for
        // A/B.
        static const long ut_barrier_every = getenv_long("DEEPEP_UT_BARRIER", 0);
        if (ut_barrier_every) ishmem_barrier_all();

        *host_err = 0;
        *host_hang_qp = -1;
        *host_spins = 0;

        // Sender kernel A: DeepEP F-K3a2 grid = nqp * ch_per_qp WGs, each a
        // (channel_id, qp) pair, MANY WGs sharing each qp concurrently.
        q.submit([&](sycl::handler &h) {
             const long tpq = tokens_per_qp;
             const long xrb = x_row_bytes;
             const long mrb = m_row_bytes;
             const long irb = i_row_bytes;
             const long wrb = w_row_bytes;
             const long srb = sc_row_bytes;
             const long nqp_c = nqp;
             const long cpq = ch_per_qp;
             const bool fdb = force_db;
             h.parallel_for(
                 sycl::nd_range<1>(nWG_payload * kWGSize, kWGSize),
                 [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSGSize)]] {
                     auto sg = item.get_sub_group();
                     const int linear = static_cast<int>(item.get_group_linear_id());
                     // DeepEP: channel_id = linear / num_qp_ch, ch (=qp) = linear % num_qp_ch.
                     const long channel_id = linear / nqp_c;  // 0..cpq-1
                     const unsigned qp = static_cast<unsigned>(linear % nqp_c);
                     // Each (qp, channel_id) owns disjoint rows in the per-field slab:
                     //   slab layout: [qp][channel_id][row][col]
                     const long region_rows = cpq * tpq;  // rows per qp
                     const long region_start = static_cast<long>(qp) * region_rows +
                                               channel_id * tpq;  // first row for this WG
                     auto off = [&](long rb) {
                         return static_cast<size_t>(region_start) * static_cast<size_t>(rb);
                     };
                     const size_t len_x = static_cast<size_t>(tpq) * xrb;
                     const size_t len_m = static_cast<size_t>(tpq) * mrb;
                     const size_t len_i = static_cast<size_t>(tpq) * irb;
                     const size_t len_w = static_cast<size_t>(tpq) * wrb;
                     const size_t len_sc = static_cast<size_t>(tpq) * srb;
                     ishmemx_putmem_nbi_subgroup(dst_x + off(xrb), src_x + off(xrb), len_x, peer,
                                                 qp, true, sg, fdb);
                     ishmemx_putmem_nbi_subgroup(dst_m + off(mrb), src_m + off(mrb), len_m, peer,
                                                 qp, true, sg, fdb);
                     ishmemx_putmem_nbi_subgroup(dst_i + off(irb), src_i + off(irb), len_i, peer,
                                                 qp, true, sg, fdb);
                     ishmemx_putmem_nbi_subgroup(dst_w + off(wrb), src_w + off(wrb), len_w, peer,
                                                 qp, true, sg, fdb);
                     ishmemx_putmem_nbi_subgroup(dst_sc + off(srb), src_sc + off(srb), len_sc, peer,
                                                 qp, true, sg, fdb);
                     sycl::group_barrier(sg);
                 });
         }).wait();

        // Sender kernel B: DeepEP F-K3b grid = one WG per qp posts quiet_qp +
        // release fence + AMO. Total token count for this qp = tpq * ch_per_qp
        // (all channels aliased on that qp).
        q.submit([&](sycl::handler &h) {
             const long per_qp_total = tokens_per_qp * ch_per_qp;
             const bool paq = post_amo_quiet;
             h.parallel_for(
                 sycl::nd_range<1>(nWG_flag * kWGSize, kWGSize),
                 [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSGSize)]] {
                     if (item.get_local_id(0) != 0) return;
                     const unsigned qp = static_cast<unsigned>(item.get_group_linear_id());
                     ishmemx_quiet_qp(peer, qp);
                     sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                     ishmemx_long_atomic_add_qp(&flag[qp], -per_qp_total - 1, peer, qp);
                     if (paq) ishmemx_quiet_qp(peer, qp);
                 });
         }).wait();

        // Receiver kernel: wait every flag[qp] < 0, then byte-verify payload.
        q.submit([&](sycl::handler &h) {
             const long expected_seed = peer * 1000000L + it * 131 + 1;
             const long nqp_c = nqp;
             const long tpq = tokens_per_qp;
             const long cpq = ch_per_qp;
             const long cap = poll_cap;
             const long xrb = x_row_bytes;
             const long mrb = m_row_bytes;
             const long irb = i_row_bytes;
             const long wrb = w_row_bytes;
             const long srb = sc_row_bytes;
             int *err = host_err;
             long *hang_qp = host_hang_qp;
             long *spins_out = host_spins;
             h.single_task([=]() {
                 long spins = 0;
                 long which_hang = -1;
                 for (long qp = 0; qp < nqp_c; ++qp) {
                     auto ref =
                         sycl::atomic_ref<long, sycl::memory_order::acq_rel,
                                          sycl::memory_scope::system,
                                          sycl::access::address_space::global_space>(flag[qp]);
                     long v = 0, local = 0;
                     while (local < cap) {
                         v = ref.load(sycl::memory_order::acquire);
                         if (v < 0) break;
                         ++local;
                     }
                     spins += local;
                     if (v >= 0) {
                         which_hang = qp;
                         break;
                     }
                 }
                 spins_out[0] = spins;
                 if (which_hang >= 0) {
                     hang_qp[0] = which_hang;
                     err[0] = -1;
                     return;
                 }

                 int e = 0;
                 auto check = [&](const uint8_t *base, long row_bytes, long seed_off) {
                     const size_t bytes =
                         static_cast<size_t>(row_bytes) * static_cast<size_t>(tpq) * cpq * nqp_c;
                     for (size_t j = 0; j < bytes; ++j) {
                         uint8_t want = static_cast<uint8_t>(
                             ((expected_seed + seed_off) + static_cast<long>(j)) & 0xFF);
                         if (base[j] != want) {
                             ++e;
                             if (e > 8) return;
                         }
                     }
                 };
                 check(dst_x, xrb, 0);
                 check(dst_m, mrb, 1);
                 check(dst_i, irb, 2);
                 check(dst_w, wrb, 3);
                 check(dst_sc, srb, 4);
                 err[0] = e;
             });
         }).wait();
        if (ut_barrier_every) ishmem_barrier_all();

        if (*host_err != 0) {
            if (*host_err == -1) {
                std::fprintf(stderr,
                             "[PE%d] iter=%ld HANG: flag[qp=%ld] never delivered "
                             "(poll_cap=%ld spins=%ld) — quiet_qp/AMO on that qp did not land\n",
                             mype, it, *host_hang_qp, poll_cap, *host_spins);
            } else {
                std::fprintf(stderr,
                             "[PE%d] iter=%ld DATA CORRUPTION: %d byte mismatches (spins=%ld) "
                             "— subgroup NBI put payload NOT visible after AMO flag on same qp\n",
                             mype, it, *host_err, *host_spins);
            }
            std::fflush(stderr);
            rc = EXIT_FAILURE;
            break;
        }
    }

    if (mype == 0) {
        std::printf("deepep_dispatch_flag_qp: overall %s\n", rc ? "FAIL" : "PASS");
        std::fflush(stdout);
    }

    sycl::free(host_err, q);
    sycl::free(host_hang_qp, q);
    sycl::free(host_spins, q);
    ishmem_free(flag);
    ishmem_free(dst_sc);
    ishmem_free(dst_w);
    ishmem_free(dst_i);
    ishmem_free(dst_m);
    ishmem_free(dst_x);
    ishmem_free(src_sc);
    ishmem_free(src_w);
    ishmem_free(src_i);
    ishmem_free(src_m);
    ishmem_free(src_x);
    ishmem_finalize();
    return rc;
}
