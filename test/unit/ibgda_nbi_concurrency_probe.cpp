/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * ibgda_nbi_concurrency_probe.cpp
 *
 * Diagnostic reduction of the ibgda_nbi_put_get failure: how many concurrent
 * work-items can issue per-work-item (non-collective) NBI ops before results
 * are lost?
 *
 * Sweeps the number of concurrent work-items, each issuing exactly one 4-byte
 * ishmem_int_put_nbi (and, in a second sweep, one ishmem_int_get_nbi) to its
 * own distinct slot, then quiets from a separate single-task kernel — the same
 * shape as ibgda_nbi_put_get.cpp, minus everything else.
 *
 * For each width it reports:
 *   lost     — slot still holds the poison value, i.e. the transfer never landed
 *   corrupt  — slot holds neither poison nor the expected value
 * A clean run prints lost=0 corrupt=0 on every line.
 *
 * Args: [--min-threads N] [--max-threads N] [--wg-size N] [--sg-size 0|16|32]
 *       [--reps N] [--ops LIST]
 *   The sweep runs width = min-threads, 2*min-threads, ... up to max-threads, so
 *   --min-threads 32 --max-threads 32 exercises exactly one width in a fresh
 *   process, separating "N concurrent lanes" from "N ops issued so far".
 *   --ops takes a comma-separated, ordered list of put, get, both; the order is
 *   run as given, so `--ops get,put` shows whether puts still work after gets
 *   have started failing (i.e. whether the QP itself is dead).
 *
 * The probe stops at the first width where any PE sees a lost or corrupt slot:
 * a QP that has started dropping work may not survive further submissions.
 * All PEs agree on that through a reduction, so none is left in a barrier.
 */

#include <common.h>
#include <cstring>
#include <cstdlib>

static constexpr int POISON_PUT = -1;
static constexpr int POISON_GET = -2;

/* dst[i] carries the sender's pe, the sweep width and the slot index so a
 * stale value from an earlier width is distinguishable from a lost transfer.
 * Computed unsigned so large PE numbers do not shift into the sign bit; the
 * fields only stay distinct for width < 4096 and fewer than 16 PEs, which is
 * plenty for telling one sweep step from the next. */
static inline int expected_val(int sender_pe, int width, int i)
{
    const unsigned v = (static_cast<unsigned>(sender_pe) << 28) |
                       ((static_cast<unsigned>(width) & 0xFFFu) << 16) |
                       (static_cast<unsigned>(i) & 0xFFFFu);
    return static_cast<int>(v);
}

/* The op kernel, with the subgroup size either left to the compiler (SG == 0) or
 * pinned.  Pinning separates "how many subgroups are live" from "which SIMD
 * width the emit path was compiled for". */
template <int SG>
static void submit_ops(sycl::queue &q, const sycl::nd_range<1> &nd, int op, int *dst, int *src,
                       int *get_buf, int next_pe, int prev_pe, int *sg_report)
{
    q.submit([&](sycl::handler &h) {
         h.parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
             const int i = static_cast<int>(it.get_global_id(0));
             if (i == 0) *sg_report = static_cast<int>(it.get_sub_group().get_local_range()[0]);
             if (op != 1) ishmem_int_put_nbi(&dst[i], &src[i], 1, next_pe);
             if (op != 0) ishmem_int_get_nbi(&get_buf[i], &src[i], 1, prev_pe);
         });
     }).wait_and_throw();
}

template <>
void submit_ops<0>(sycl::queue &q, const sycl::nd_range<1> &nd, int op, int *dst, int *src,
                   int *get_buf, int next_pe, int prev_pe, int *sg_report)
{
    q.submit([&](sycl::handler &h) {
         h.parallel_for(nd, [=](sycl::nd_item<1> it) {
             const int i = static_cast<int>(it.get_global_id(0));
             if (i == 0) *sg_report = static_cast<int>(it.get_sub_group().get_local_range()[0]);
             if (op != 1) ishmem_int_put_nbi(&dst[i], &src[i], 1, next_pe);
             if (op != 0) ishmem_int_get_nbi(&get_buf[i], &src[i], 1, prev_pe);
         });
     }).wait_and_throw();
}

int main(int argc, char **argv)
{
    int max_threads = 512;
    int min_threads = 1;
    int wg_size = 32;
    int sg_size = 0; /* 0 = let the compiler choose */
    int reps = 1;
    /* Sweeps to run, in order.  The order matters: running a put sweep *after*
     * a failing get sweep says whether the QP is still usable at all. */
    int op_seq[8] = {0, 1, 2};
    int op_count = 3;

    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--max-threads") == 0 && a + 1 < argc) max_threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "--min-threads") == 0 && a + 1 < argc)
            min_threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "--wg-size") == 0 && a + 1 < argc) wg_size = atoi(argv[++a]);
        else if (strcmp(argv[a], "--sg-size") == 0 && a + 1 < argc) {
            sg_size = atoi(argv[++a]);
            if (sg_size != 0 && sg_size != 16 && sg_size != 32) {
                fprintf(stderr, "--sg-size must be 0 (compiler's choice), 16, or 32\n");
                return 2;
            }
        } else if (strcmp(argv[a], "--reps") == 0 && a + 1 < argc) reps = atoi(argv[++a]);
        else if (strcmp(argv[a], "--ops") == 0 && a + 1 < argc) {
            /* comma-separated list, e.g. --ops get,put or --ops put,both,put */
            op_count = 0;
            char buf[128];
            strncpy(buf, argv[++a], sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            for (char *tok = strtok(buf, ","); tok != nullptr; tok = strtok(nullptr, ",")) {
                int code = -1;
                if (strcmp(tok, "put") == 0) code = 0;
                else if (strcmp(tok, "get") == 0) code = 1;
                else if (strcmp(tok, "both") == 0) code = 2;
                else {
                    fprintf(stderr, "--ops entries must be put, get, or both\n");
                    return 2;
                }
                if (op_count == 8) {
                    fprintf(stderr, "--ops takes at most 8 entries\n");
                    return 2;
                }
                op_seq[op_count++] = code;
            }
            if (op_count == 0) {
                fprintf(stderr, "--ops needs at least one entry\n");
                return 2;
            }
        }
    }

    /* --max-threads < 2^30 keeps the int `width *= 2` sweeps from overflowing. */
    if (min_threads < 1 || max_threads < min_threads || max_threads >= (1 << 30) || wg_size < 1 ||
        reps < 1) {
        fprintf(stderr,
                "need 1 <= --min-threads <= --max-threads < 2^30, --wg-size >= 1, and "
                "--reps >= 1\n");
        return 2;
    }
    /* Each width at or above --wg-size becomes an nd_range of wg_size groups. */
    for (int width = min_threads; width <= max_threads; width *= 2) {
        if (width >= wg_size && width % wg_size != 0) {
            fprintf(stderr, "width %d is not a multiple of --wg-size %d\n", width, wg_size);
            return 2;
        }
    }

    ishmem_init();
    sycl::queue q{sycl::property::queue::in_order()};

    const int my_pe = ishmem_my_pe();
    const int npes = ishmem_n_pes();
    if (npes < 2) {
        if (my_pe == 0) std::cout << "SKIP: need at least 2 PEs\n";
        ishmem_finalize();
        return 0;
    }

    const int next_pe = (my_pe + 1) % npes;
    const int prev_pe = (my_pe + npes - 1) % npes;

    int *src = reinterpret_cast<int *>(ishmem_malloc(max_threads * sizeof(int)));
    CHECK_ALLOC(src);
    int *dst = reinterpret_cast<int *>(ishmem_malloc(max_threads * sizeof(int)));
    CHECK_ALLOC(dst);
    int *get_buf = reinterpret_cast<int *>(ishmem_malloc(max_threads * sizeof(int)));
    CHECK_ALLOC(get_buf);
    int *host_buf = sycl::malloc_host<int>(max_threads, q);
    CHECK_ALLOC(host_buf);
    /* Host USM, not shared: with UseKmdMigration=1 a GPU store to shared USM can hang on CRI */
    int *sg_report = sycl::malloc_host<int>(1, q);
    CHECK_ALLOC(sg_report);
    *sg_report = 0;
    int *any_bad = reinterpret_cast<int *>(ishmem_malloc(sizeof(int)));
    CHECK_ALLOC(any_bad);

    int exit_code = 0;

    /* op == 0: put only, op == 1: get only, op == 2: put + get (as in the
     * failing test).  Each is swept independently so a put failure and a get
     * failure cannot be confused. */
    for (int s = 0; s < op_count && exit_code == 0; ++s) {
        const int op = op_seq[s];
        const char *op_name = (op == 0) ? "put_nbi" : (op == 1) ? "get_nbi" : "put_nbi+get_nbi";
        if (my_pe == 0) std::cout << "\n--- sweep " << s << ": " << op_name << " ---\n";

        for (int width = min_threads; width <= max_threads && exit_code == 0; width *= 2) {
            const int wg = (width < wg_size) ? width : wg_size;
            int worst_lost_put = 0, worst_lost_get = 0, worst_corrupt = 0, worst_rep = -1;

            for (int rep = 0; rep < reps; ++rep) {
                q.submit([&](sycl::handler &h) {
                     h.single_task([=]() {
                         for (int i = 0; i < max_threads; ++i) {
                             src[i] = expected_val(my_pe, width, i);
                             dst[i] = POISON_PUT;
                             get_buf[i] = POISON_GET;
                         }
                     });
                 }).wait_and_throw();

                ishmem_barrier_all();

                const sycl::nd_range<1> nd{sycl::range<1>{static_cast<size_t>(width)},
                                           sycl::range<1>{static_cast<size_t>(wg)}};
                if (sg_size == 16)
                    submit_ops<16>(q, nd, op, dst, src, get_buf, next_pe, prev_pe, sg_report);
                else if (sg_size == 32)
                    submit_ops<32>(q, nd, op, dst, src, get_buf, next_pe, prev_pe, sg_report);
                else submit_ops<0>(q, nd, op, dst, src, get_buf, next_pe, prev_pe, sg_report);

                /* quiet from a separate single-task kernel, as the failing test does */
                q.submit([&](sycl::handler &h) {
                     h.single_task([=]() { ishmem_quiet(); });
                 }).wait_and_throw();

                ishmem_barrier_all();

                /* Host-side check of whichever buffer(s) this op touched, kept
                 * separate so a put loss and a get loss are never conflated. */
                int lost[2] = {0, 0};
                int corrupt[2] = {0, 0};
                for (int which = 0; which < 2; ++which) {
                    if (which == 0 && op == 1) continue; /* no put issued */
                    if (which == 1 && op == 0) continue; /* no get issued */
                    const int *dev = (which == 0) ? dst : get_buf;
                    const int poison = (which == 0) ? POISON_PUT : POISON_GET;
                    q.memcpy(host_buf, dev, width * sizeof(int)).wait();
                    for (int i = 0; i < width; ++i) {
                        const int want = expected_val(prev_pe, width, i);
                        if (host_buf[i] == want) continue;
                        if (host_buf[i] == poison) ++lost[which];
                        else ++corrupt[which];
                    }
                }

                const int bad = lost[0] + lost[1] + corrupt[0] + corrupt[1];
                if (bad > worst_lost_put + worst_lost_get + worst_corrupt) {
                    worst_lost_put = lost[0];
                    worst_lost_get = lost[1];
                    worst_corrupt = corrupt[0] + corrupt[1];
                    worst_rep = rep;
                }
            }

            const int total_bad = worst_lost_put + worst_lost_get + worst_corrupt;
            /* PE 0 always reports; any other PE reports only its failures. */
            if (my_pe == 0 || total_bad != 0) {
                printf(
                    "[pe %d] %-16s width=%4d wg=%3d sg=%3d lost_put=%4d/%4d lost_get=%4d/%4d "
                    "corrupt=%4d %s",
                    my_pe, op_name, width, wg, *sg_report, worst_lost_put, (op == 1) ? 0 : width,
                    worst_lost_get, (op == 0) ? 0 : width, worst_corrupt,
                    (total_bad == 0) ? "PASS" : "FAIL");
                if (total_bad != 0) printf(" (worst rep %d)", worst_rep);
                printf("\n");
                fflush(stdout);
            }

            q.memcpy(any_bad, &total_bad, sizeof(int)).wait();
            ishmem_int_max_reduce(ISHMEM_TEAM_WORLD, any_bad, any_bad, 1);
            int global_bad = 0;
            q.memcpy(&global_bad, any_bad, sizeof(int)).wait();
            if (global_bad != 0) {
                if (my_pe == 0) printf("FAIL reproduced at width=%d; stopping\n", width);
                exit_code = 1;
            }
        }
    }

    ishmem_free(any_bad);
    ishmem_free(src);
    ishmem_free(dst);
    ishmem_free(get_buf);
    sycl::free(host_buf, q);
    sycl::free(sg_report, q);

    ishmem_finalize();
    return exit_code;
}
