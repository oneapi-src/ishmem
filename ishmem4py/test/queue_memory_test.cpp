/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <ishmemx.h>

#include <cstring>
#include <iostream>
#include <stdexcept>

#include "../csrc/ishmem4py_queue.h"

static void check(int status)
{
    if (status == 0) return;
    char error[4096];
    ishmem4py_queue_last_error(error, sizeof(error));
    throw std::runtime_error(error);
}

static void test_memory(sycl::queue &q, int *remote, int *local, bool accessible)
{
    // Interior pointers exercise the offsets accepted by the Python wrappers.
    ++local;
    ++remote;
    if (!accessible) {
        int put = ishmem4py_putmem_on_queue(remote, local, sizeof(int), 0, &q);
        int get = ishmem4py_getmem_on_queue(local, remote, sizeof(int), 0, &q);
        char error[4096];
        ishmem4py_queue_last_error(error, sizeof(error));
        if (put == 0 || get == 0 || std::strstr(error, "local buffer") == nullptr)
            throw std::runtime_error("inaccessible local memory was not rejected");
        return;
    }

    int input = 42;
    q.memcpy(local, &input, sizeof(int)).wait_and_throw();
    check(ishmem4py_putmem_on_queue(remote, local, sizeof(int), 0, &q));
    check(ishmem4py_quiet_on_queue(&q));
    q.wait_and_throw();
    q.memset(local, 0, sizeof(int)).wait_and_throw();
    check(ishmem4py_getmem_on_queue(local, remote, sizeof(int), 0, &q));
    check(ishmem4py_quiet_on_queue(&q));
    q.wait_and_throw();
    int output = 0;
    q.memcpy(&output, local, sizeof(int)).wait_and_throw();
    if (output != input) throw std::runtime_error("queued USM transfer returned wrong data");
}

int main()
{
    try {
        ishmem_init();
        auto *remote = static_cast<int *>(ishmem_malloc(2 * sizeof(int)));
        auto *symmetric_local = static_cast<int *>(ishmem_malloc(2 * sizeof(int)));
        for (bool in_order : {true, false}) {
            sycl::queue q(ishmemx_my_device(),
                          in_order ? sycl::property_list{sycl::property::queue::in_order{}}
                                   : sycl::property_list{});
            int ordinary[2] = {};
            test_memory(q, remote, ordinary,
                        q.get_device().has(sycl::aspect::usm_system_allocations));
            test_memory(q, remote, symmetric_local, true);
            for (auto kind :
                 {sycl::usm::alloc::device, sycl::usm::alloc::host, sycl::usm::alloc::shared}) {
                auto aspect = kind == sycl::usm::alloc::host ? sycl::aspect::usm_host_allocations
                              : kind == sycl::usm::alloc::shared
                                  ? sycl::aspect::usm_shared_allocations
                                  : sycl::aspect::usm_device_allocations;
                if (!q.get_device().has(aspect)) continue;
                auto *local = sycl::malloc<int>(2, q, kind);
                if (local == nullptr) throw std::bad_alloc();
                test_memory(q, remote, local, true);
                sycl::free(local, q);
            }
            std::cout << (in_order ? "in-order" : "out-of-order") << " queued memory checks passed"
                      << std::endl;
        }
        // The ordinary host entry points must continue accepting CPU memory.
        int input = 17;
        int output = 0;
        ishmem_int_put(remote, &input, 1, 0);
        ishmem_quiet();
        ishmem_int_get(&output, remote, 1, 0);
        if (output != input) throw std::runtime_error("host transfer returned wrong data");
        ishmem_free(symmetric_local);
        ishmem_free(remote);
        ishmem_finalize();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
