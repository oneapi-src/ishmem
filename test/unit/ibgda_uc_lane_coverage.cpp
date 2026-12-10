/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * ibgda_uc_lane_coverage.cpp
 *
 * Lane-coverage guard for the IBGDA uncached (UC) device helpers.
 *
 * The helpers in src/ibgda_device_impl.h used to spell their accesses as inline
 * VISA asm, and inline asm has to name an execution size.  The size they named
 * was 16, so in a kernel IGC compiled SIMD32 the instruction executed lanes 0-15
 * only: the upper half of every sub-group stored nothing (leaving WQE fields,
 * including the control word, unwritten) and loaded nothing (leaving the
 * destination register holding whatever it held before).  They now use the IGC
 * LSC builtins, which IGC emits at the kernel's actual width.
 *
 * This test calls the shipped helpers -- not a copy of them -- from kernels with
 * the sub-group size pinned by [[sycl::reqd_sub_group_size]], once at 16 and once
 * at 32, and checks that every lane's store landed and every lane's load returned
 * its own slot.  Pinning the width is the whole point: without the attribute IGC
 * picks a width, and a passing run then proves nothing about SIMD32.
 *
 * No NIC and no ishmem runtime are involved -- the helpers run against plain
 * device USM -- so unlike the functional IBGDA tests this runs on any GPU.
 */

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <vector>

/* proxy_impl.h first for the same reason every library translation unit includes
 * it before ibgda_device_impl.h: the latter's inline accessors dereference
 * global_info, so ishmemi_info_t has to be complete. */
#include "proxy_impl.h"
#include "ibgda_device_impl.h"

/* Sub-group widths to cover.  16 is universally supported and is the width the
 * old hardcoded asm happened to be correct for; 32 is the one it dropped. */
static constexpr int SG_16 = 16;
static constexpr int SG_32 = 32;

/* Sub-groups per width, so the kernels span more than one work-group. */
static constexpr size_t NUM_SUB_GROUPS = 4;

/* Dwords per pseudo-WQE, matching the 64-byte WQEBB the helpers build. */
static constexpr size_t WQE_DWORDS = 16;

static constexpr uint32_t SENTINEL32 = 0xDEADBEEFu;
static constexpr uint64_t SENTINEL64 = 0xDEADBEEFDEADBEEFull;
static constexpr uint32_t FAKE_SQ_NUM = 0x123456u;
static constexpr uint32_t FAKE_DS = 4u;
static constexpr uint32_t NIC_OPCODE_RDMA_WRITE = 0x08u;

/* Byte swap for computing expected values on the host.  Deliberately not
 * ishmemi_ibgda_htobe32(): the point is to check the device path against an
 * independent reference, not against itself. */
static inline uint32_t host_be32(uint32_t x)
{
    return __builtin_bswap32(x);
}

/* Per-lane test values.  Every lane gets a distinct value in every field, so a
 * lane that was skipped (sentinel left behind) and a lane that picked up another
 * lane's data are both caught. */
static inline uint32_t lane_u32(size_t lane)
{
    return 0xA5A50000u | static_cast<uint32_t>(lane);
}

static inline uint64_t lane_u64(size_t lane)
{
    return 0x0123456789AB0000ull | static_cast<uint64_t>(lane);
}

/* The 16-bit UC load reads the naturally aligned 32-bit word containing the value
 * and returns its lower half, which is why the CQE fields it reads sit at 4-byte
 * aligned offsets.  Keep the upper half distinct so a load that returned the
 * wrong half is caught too. */
static inline uint32_t lane_u16_word(size_t lane)
{
    return 0x5A5A0000u | static_cast<uint32_t>(lane);
}

struct failure_report {
    int failures = 0;

    void check(bool ok, const char *what, size_t lane, uint64_t expected, uint64_t got)
    {
        if (ok) return;
        ++failures;
        if (failures <= 8) { /* enough to see the pattern, without flooding */
            printf("    FAIL %-10s lane %3zu expected 0x%016llx got 0x%016llx\n", what, lane,
                   static_cast<unsigned long long>(expected), static_cast<unsigned long long>(got));
        }
    }
};

/* Stores through the UC helpers: one dword per lane, plus a whole pseudo-WQE per
 * lane built with the WQE segment helpers, which is how the send paths write
 * every WQE field -- control word last. */
template <int SG>
static int check_uc_stores(sycl::queue &q, size_t n_lanes, uint32_t *observed_sg)
{
    uint32_t *scalar = sycl::malloc_device<uint32_t>(n_lanes, q);
    uint32_t *wqes = sycl::malloc_device<uint32_t>(n_lanes * WQE_DWORDS, q);

    q.fill(scalar, SENTINEL32, n_lanes).wait();
    q.fill(wqes, SENTINEL32, n_lanes * WQE_DWORDS).wait();

    const sycl::nd_range<1> nd{sycl::range<1>{n_lanes}, sycl::range<1>{static_cast<size_t>(SG)}};
    q.submit([&](sycl::handler &h) {
         h.parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
             const size_t lane = it.get_global_id(0);
             if (lane == 0) {
                 *observed_sg = static_cast<uint32_t>(it.get_sub_group().get_local_range()[0]);
             }

             ishmemi_ibgda_uc_store32(&scalar[lane], lane_u32(lane));

             volatile uint32_t *wqe = &wqes[lane * WQE_DWORDS];
             ishmemi_ibgda_uc_store32(
                 &wqe[1], ishmemi_ibgda_htobe32(((FAKE_SQ_NUM & 0xFFFFFFu) << 8u) | FAKE_DS));
             ishmemi_ibgda_uc_store32(&wqe[2], ishmemi_ibgda_htobe32(0x08u));
             ishmemi_ibgda_uc_store32(&wqe[3], 0);
             ishmemi_ibgda_uc_store_wqe_raddr_seg(wqe, lane_u32(lane), lane_u32(lane) + 1u,
                                                  ishmemi_ibgda_htobe32(lane_u32(lane) + 2u));
             ishmemi_ibgda_uc_store_wqe_inline_u64(wqe, 8u, lane_u64(lane));
             ishmemi_ibgda_uc_store_wqe_tail_zero(wqe);
             ishmemi_ibgda_uc_store_wqe_ctrl_last(wqe, static_cast<uint32_t>(lane) & 0xFFFFu,
                                                  NIC_OPCODE_RDMA_WRITE);
         });
     }).wait_and_throw();

    std::vector<uint32_t> host_scalar(n_lanes);
    std::vector<uint32_t> host_wqes(n_lanes * WQE_DWORDS);
    q.memcpy(host_scalar.data(), scalar, host_scalar.size() * sizeof(uint32_t)).wait();
    q.memcpy(host_wqes.data(), wqes, host_wqes.size() * sizeof(uint32_t)).wait();

    failure_report r;
    for (size_t lane = 0; lane < n_lanes; ++lane) {
        r.check(host_scalar[lane] == lane_u32(lane), "uc_store32", lane, lane_u32(lane),
                host_scalar[lane]);

        const uint32_t v = lane_u32(lane);
        const uint64_t d = lane_u64(lane);
        const uint32_t expected[WQE_DWORDS] = {
            host_be32((static_cast<uint32_t>(lane) << 8u) | NIC_OPCODE_RDMA_WRITE),
            host_be32(((FAKE_SQ_NUM & 0xFFFFFFu) << 8u) | FAKE_DS),
            host_be32(0x08u),
            0u,
            host_be32(v),
            host_be32(v + 1u),
            host_be32(v + 2u),
            0u,
            host_be32(0x80000000u | 8u),
            static_cast<uint32_t>(d & 0xFFFFFFFFu),
            static_cast<uint32_t>(d >> 32u),
            0u,
            0u,
            0u,
            0u,
            0u};
        for (size_t dw = 0; dw < WQE_DWORDS; ++dw) {
            char what[16];
            snprintf(what, sizeof(what), "wqe[%zu]", dw);
            const uint32_t got = host_wqes[lane * WQE_DWORDS + dw];
            r.check(got == expected[dw], what, lane, expected[dw], got);
        }
    }

    sycl::free(scalar, q);
    sycl::free(wqes, q);
    return r.failures;
}

/* Loads through the UC helpers.  The source buffers are written by the host, so a
 * lane whose load was dropped returns whatever its destination register held --
 * in practice another lane's value or leftover garbage, either way not the value
 * the host put in that lane's slot. */
template <int SG>
static int check_uc_loads(sycl::queue &q, size_t n_lanes)
{
    uint32_t *src16 = sycl::malloc_device<uint32_t>(n_lanes, q);
    uint32_t *src32 = sycl::malloc_device<uint32_t>(n_lanes, q);
    uint64_t *src64 = sycl::malloc_device<uint64_t>(n_lanes, q);
    uint32_t *got16 = sycl::malloc_device<uint32_t>(n_lanes, q);
    uint32_t *got32 = sycl::malloc_device<uint32_t>(n_lanes, q);
    uint64_t *got64 = sycl::malloc_device<uint64_t>(n_lanes, q);

    std::vector<uint32_t> h16(n_lanes), h32(n_lanes);
    std::vector<uint64_t> h64(n_lanes);
    for (size_t i = 0; i < n_lanes; ++i) {
        h16[i] = lane_u16_word(i);
        h32[i] = lane_u32(i);
        h64[i] = lane_u64(i);
    }
    q.memcpy(src16, h16.data(), n_lanes * sizeof(uint32_t)).wait();
    q.memcpy(src32, h32.data(), n_lanes * sizeof(uint32_t)).wait();
    q.memcpy(src64, h64.data(), n_lanes * sizeof(uint64_t)).wait();
    q.fill(got16, SENTINEL32, n_lanes).wait();
    q.fill(got32, SENTINEL32, n_lanes).wait();
    q.fill(got64, SENTINEL64, n_lanes).wait();

    const sycl::nd_range<1> nd{sycl::range<1>{n_lanes}, sycl::range<1>{static_cast<size_t>(SG)}};
    q.submit([&](sycl::handler &h) {
         h.parallel_for(nd, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
             const size_t lane = it.get_global_id(0);
             /* Plain stores of the results: only the loads are under test. */
             got16[lane] = ishmemi_ibgda_uc_load16(&src16[lane]);
             got32[lane] = ishmemi_ibgda_uc_load32(&src32[lane]);
             got64[lane] = ishmemi_ibgda_uc_load64(&src64[lane]);
         });
     }).wait_and_throw();

    std::vector<uint32_t> r16(n_lanes), r32(n_lanes);
    std::vector<uint64_t> r64(n_lanes);
    q.memcpy(r16.data(), got16, n_lanes * sizeof(uint32_t)).wait();
    q.memcpy(r32.data(), got32, n_lanes * sizeof(uint32_t)).wait();
    q.memcpy(r64.data(), got64, n_lanes * sizeof(uint64_t)).wait();

    failure_report r;
    for (size_t lane = 0; lane < n_lanes; ++lane) {
        const uint32_t e16 = lane_u16_word(lane) & 0xFFFFu;
        r.check(r16[lane] == e16, "uc_load16", lane, e16, r16[lane]);
        r.check(r32[lane] == lane_u32(lane), "uc_load32", lane, lane_u32(lane), r32[lane]);
        r.check(r64[lane] == lane_u64(lane), "uc_load64", lane, lane_u64(lane), r64[lane]);
    }

    sycl::free(src16, q);
    sycl::free(src32, q);
    sycl::free(src64, q);
    sycl::free(got16, q);
    sycl::free(got32, q);
    sycl::free(got64, q);
    return r.failures;
}

template <int SG>
static int run_width(sycl::queue &q)
{
    const size_t n_lanes = static_cast<size_t>(SG) * NUM_SUB_GROUPS;
    /* Host USM, not shared: with UseKmdMigration=1 a GPU store to shared USM can hang on CRI */
    uint32_t *observed_sg = sycl::malloc_host<uint32_t>(1, q);
    *observed_sg = 0;

    int failures = check_uc_stores<SG>(q, n_lanes, observed_sg);
    failures += check_uc_loads<SG>(q, n_lanes);

    /* Report the width the kernel actually ran at: a run that quietly fell back
     * to 16 says nothing about the SIMD32 case this exists to cover. */
    if (*observed_sg != static_cast<uint32_t>(SG)) {
        printf("    FAIL requested sub-group size %d, kernel ran at %u\n", SG, *observed_sg);
        ++failures;
    }
    printf("  sub-group %2d (%3zu lanes): %s\n", SG, n_lanes,
           failures == 0 ? "all lanes stored and loaded" : "LANES LOST");
    fflush(stdout);

    sycl::free(observed_sg, q);
    return failures;
}

int main()
{
    sycl::queue q{sycl::property::queue::in_order()};
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    bool have_sg32 = false;
    printf("supported sub-group sizes:");
    for (size_t s : q.get_device().get_info<sycl::info::device::sub_group_sizes>()) {
        printf(" %zu", s);
        if (s == static_cast<size_t>(SG_32)) have_sg32 = true;
    }
    printf("\n");

    if (!have_sg32) {
        /* Without SIMD32 the regression under test cannot occur here, so a pass
         * would be misleading.  77 is ctest's skip code (see SKIP_RETURN_CODE). */
        printf("SKIP: device does not support 32-wide sub-groups\n");
        return 77;
    }

    int failures = run_width<SG_16>(q);
    failures += run_width<SG_32>(q);

    printf("%s\n", failures == 0 ? "PASSED" : "FAILED");
    return failures == 0 ? 0 : 1;
}
