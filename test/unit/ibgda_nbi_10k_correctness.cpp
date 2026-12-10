/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * ibgda_nbi_10k_correctness.cpp
 *
 * PUT/GET NBI correctness test with 10000 bytes payload.
 *
 * Each PE:
 *   1. Fills src buffer with a known pattern (pe_id + byte_index)
 *   2. PUT NBI: pushes 10000 bytes to the next PE's dst buffer
 *   3. GET NBI: pulls 10000 bytes from the previous PE's src buffer
 *   4. After quiet, verifies both dst and get_buf contain expected data
 *
 * This validates that the IBGDA IBRC (CPU-assisted) path correctly
 * transfers 10000-byte payloads without data corruption.
 */

#include <common.h>
#include <cstring>
#include <cstdint>

#include <chrono>

/* 32 MB = 33554432 bytes */
static constexpr size_t TEST_BYTES = 32 * 1024 * 1024;
static constexpr size_t NUM_ROUNDS = 10;

int main(int argc, char **argv)
{
    int exit_code = 0;
    const auto t0 = std::chrono::steady_clock::now();

    ishmem_init();
    sycl::queue q;

    const int my_pe = ishmem_my_pe();
    const int npes = ishmem_n_pes();

    std::cout << "[PE " << my_pe
              << "] device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";

    if (npes < 2) {
        std::cout << "[PE " << my_pe << "] SKIP: need at least 2 PEs\n";
        ishmem_finalize();
        return 0;
    }

    const int next_pe = (my_pe + 1) % npes;
    const int prev_pe = (my_pe + npes - 1) % npes;

    auto log_stage = [&](size_t round, const char *stage) {
        if (my_pe != 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - t0).count();
        fprintf(stderr, "[PE %d] round %zu stage=%s t=%.3fs\n", my_pe, round, stage, secs);
        fflush(stderr);
    };

    /* Allocate symmetric heap buffers (aligned to 8 bytes, padded) */
    const size_t alloc_bytes = ((TEST_BYTES + 7) / 8) * 8 + 64; /* pad for alignment */

    uint8_t *src = reinterpret_cast<uint8_t *>(ishmem_malloc(alloc_bytes));
    CHECK_ALLOC(src);
    uint8_t *dst = reinterpret_cast<uint8_t *>(ishmem_malloc(alloc_bytes));
    CHECK_ALLOC(dst);
    uint8_t *get_buf = reinterpret_cast<uint8_t *>(ishmem_malloc(alloc_bytes));
    CHECK_ALLOC(get_buf);

    /* Host-side verification buffers */
    uint8_t *dst_host = sycl::malloc_host<uint8_t>(TEST_BYTES, q);
    uint8_t *get_buf_host = sycl::malloc_host<uint8_t>(TEST_BYTES, q);
    CHECK_ALLOC(dst_host);
    CHECK_ALLOC(get_buf_host);

    int *nerrors_dev = reinterpret_cast<int *>(ishmem_malloc(sizeof(int)));
    CHECK_ALLOC(nerrors_dev);

    for (size_t round = 0; round < NUM_ROUNDS; ++round) {
        log_stage(round, "init");
        /* ── Initialize src with pattern: src[i] = (my_pe + round + i) & 0xFF ── */
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() {
                 for (size_t i = 0; i < TEST_BYTES; ++i) {
                     src[i] = static_cast<uint8_t>((my_pe + round + i) & 0xFF);
                 }
                 for (size_t i = 0; i < TEST_BYTES; ++i) {
                     dst[i] = 0xDE;     /* poison */
                     get_buf[i] = 0xAD; /* poison */
                 }
                 *reinterpret_cast<int *>(nerrors_dev) = 0;
             });
         }).wait_and_throw();

        log_stage(round, "barrier_before_ops");
        ishmem_barrier_all();

        /* ── PUT NBI: send 10000 bytes to next_pe's dst ── */
        log_stage(round, "put_nbi");
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() { ishmem_uint8_put_nbi(dst, src, TEST_BYTES, next_pe); });
         }).wait_and_throw();

        /* ── GET NBI: pull 10000 bytes from prev_pe's src into get_buf ── */
        log_stage(round, "get_nbi");
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() { ishmem_uint8_get_nbi(get_buf, src, TEST_BYTES, prev_pe); });
         }).wait_and_throw();

        /* ── Quiet: wait for all NBI ops to complete ── */
        log_stage(round, "quiet");
        q.submit([&](sycl::handler &h) {
             h.single_task([=]() { ishmem_quiet(); });
         }).wait_and_throw();

        log_stage(round, "barrier_after_quiet");
        ishmem_barrier_all();

        /* ── Verify on host ── */
        log_stage(round, "verify");
        q.memcpy(dst_host, dst, TEST_BYTES).wait();
        q.memcpy(get_buf_host, get_buf, TEST_BYTES).wait();

        int put_errors = 0;
        int get_errors = 0;

        /* dst should contain what prev_pe wrote (prev_pe's src pattern) */
        for (size_t i = 0; i < TEST_BYTES; ++i) {
            uint8_t expected = static_cast<uint8_t>((prev_pe + round + i) & 0xFF);
            if (dst_host[i] != expected) {
                if (put_errors < 8) {
                    fprintf(stderr,
                            "[PE %d] round %zu PUT ERROR: dst[%zu] = 0x%02x, expected 0x%02x\n",
                            my_pe, round, i, dst_host[i], expected);
                }
                ++put_errors;
            }
        }

        /* get_buf should contain prev_pe's src pattern */
        for (size_t i = 0; i < TEST_BYTES; ++i) {
            uint8_t expected = static_cast<uint8_t>((prev_pe + round + i) & 0xFF);
            if (get_buf_host[i] != expected) {
                if (get_errors < 8) {
                    fprintf(stderr,
                            "[PE %d] round %zu GET ERROR: get_buf[%zu] = 0x%02x, expected 0x%02x\n",
                            my_pe, round, i, get_buf_host[i], expected);
                }
                ++get_errors;
            }
        }

        if (put_errors > 0 || get_errors > 0) {
            fprintf(stderr,
                    "[PE %d] round %zu FAILED: %d PUT errors, %d GET errors (out of %zu bytes)\n",
                    my_pe, round, put_errors, get_errors, TEST_BYTES);
            exit_code = 1;
            break;
        }

        if (my_pe == 0) {
            printf("[PE %d] round %zu PASS — PUT/GET NBI %zu bytes verified\n", my_pe, round,
                   TEST_BYTES);
            fflush(stdout);
        }
    }

    if (exit_code == 0 && my_pe == 0) {
        printf("\n=== ALL %zu ROUNDS PASS: PUT/GET NBI %zu bytes correctness verified ===\n",
               NUM_ROUNDS, TEST_BYTES);
    }

    fflush(stdout);
    fflush(stderr);

    ishmem_barrier_all();
    ishmem_free(src);
    ishmem_free(dst);
    ishmem_free(get_buf);
    ishmem_free(nerrors_dev);
    sycl::free(dst_host, q);
    sycl::free(get_buf_host, q);

    ishmem_finalize();
    return exit_code;
}
