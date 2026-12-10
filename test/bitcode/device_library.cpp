/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <ishmem.h>
#include <ishmemx.h>
#include <sycl/sycl.hpp>
#include <cstdlib>
#include <cstdio>
int main()
{
    ishmemx_attr_t attr{};
    const char *rank_env = std::getenv("MPI_LOCALRANKID");
    if (!rank_env) rank_env = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    // Count only Level Zero GPUs, matching the backend used by ISHMEM.
    // Launchers may already restrict each rank to one GPU via ZE_AFFINITY_MASK.
    size_t visible_gpus = 0;
    for (const auto &device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (device.get_backend() == sycl::backend::ext_oneapi_level_zero) ++visible_gpus;
    }
    attr.device_idx = visible_gpus == 1 || !rank_env ? 0 : std::atoi(rank_env);
    ishmemx_init_attr(&attr);
    const int rank = ishmem_my_pe(), n = ishmem_n_pes(), peer = (rank + 1) % n;
    sycl::queue q(ishmemx_my_device());
    int *src = static_cast<int *>(ishmem_malloc(sizeof(int)));
    int *dst = static_cast<int *>(ishmem_malloc(sizeof(int)));
    int *out = sycl::malloc_shared<int>(6, q);
    auto *sig = static_cast<uint64_t *>(ishmem_malloc(sizeof(uint64_t)));
    q.fill(sig, uint64_t{0}, 1).wait_and_throw();
    q.fill(src, rank + 100, 1).wait_and_throw();
    q.fill(dst, -1, 1).wait_and_throw();
    ishmem_barrier_all();
    q.single_task([=] {
         out[0] = ishmem_my_pe();
         out[1] = ishmem_n_pes();
         out[2] = ishmem_ptr(src, peer) != nullptr;
         ishmem_int_get(dst, src, 1, peer);
         ishmem_quiet();
         out[3] = *dst;
         ishmem_barrier_all();
         ishmem_int_put(dst, src, 1, peer);
         ishmem_quiet();
         ishmem_barrier_all();
         out[4] = *dst;
         ishmemx_signal_set(sig, 7, peer);
         ishmem_quiet();
         ishmem_barrier_all();
         out[5] = static_cast<int>(*sig);
     }).wait_and_throw();
    // A null peer pointer is valid across nodes or when GPU IPC is disabled.
    bool ok = out[0] == rank && out[1] == n && out[3] == peer + 100 &&
              out[4] == (rank + n - 1) % n + 100 && out[5] == 7;
    std::printf("rank=%d query=%d/%d ptr=%d get=%d expected=%d %s\n", rank, out[0], out[1], out[2],
                out[3], peer + 100, ok ? "PASS" : "FAIL");
    std::printf("rank=%d put=%d signal=%d %s\n", rank, out[4], out[5], ok ? "PASS" : "FAIL");
    ishmem_barrier_all();
    ishmem_free(sig);
    sycl::free(out, q);
    ishmem_free(dst);
    ishmem_free(src);
    ishmem_finalize();
    return ok ? 0 : 1;
}
