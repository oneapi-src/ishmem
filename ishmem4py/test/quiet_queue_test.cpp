/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <ishmemx.h>

#include <chrono>
#include <exception>
#include <future>
#include <iostream>
#include <utility>

#include "../csrc/ishmem4py_queue.h"

static void check(int status)
{
    if (status == 0) return;
    char error[4096];
    ishmem4py_queue_last_error(error, sizeof(error));
    throw std::runtime_error(error);
}

// Keep earlier RMA pending while submitting quiet, so a blocking implementation
// fails reliably instead of passing because a small transfer already finished.
static bool test_quiet(bool in_order)
{
    void *handle = nullptr;
    void *queue = nullptr;
    check(ishmem4py_queue_create(in_order, &handle, &queue));
    sycl::queue q = *static_cast<sycl::queue *>(queue);
    check(ishmem4py_queue_destroy(handle));
    auto *src = static_cast<int *>(ishmem_malloc(sizeof(int)));
    auto *dst = static_cast<int *>(ishmem_malloc(sizeof(int)));
    auto *recv = static_cast<int *>(ishmem_malloc(sizeof(int)));
    q.fill(src, 42, 1).wait_and_throw();
    q.fill(dst, 0, 1).wait_and_throw();
    q.fill(recv, 0, 1).wait_and_throw();

    // Also exercise quiet on a queue with no previous ISHMEM event.
    check(ishmem4py_quiet_on_queue(&q));
    q.wait_and_throw();

    std::promise<void> release;
    auto released = release.get_future().share();
    auto gate =
        q.submit([&](sycl::handler &cgh) { cgh.host_task([released]() { released.wait(); }); });
    auto put = ishmemx_int_put_on_queue(dst, src, 1, ishmem_my_pe(), q, {std::move(gate)});
    auto submitted = std::async(std::launch::async, [&]() { check(ishmem4py_quiet_on_queue(&q)); });
    bool nonblocking = submitted.wait_for(std::chrono::seconds(5)) == std::future_status::ready;

    bool chained = false;
    if (nonblocking) {
        submitted.get();
        // Inspect public event dependencies: the following get must depend on
        // an intervening quiet event, which in turn must depend on the put.
        auto get = ishmemx_int_get_on_queue(recv, dst, 1, ishmem_my_pe(), q);
        for (auto &quiet : get.get_wait_list()) {
            if (quiet == put) continue;
            for (const auto &dep : quiet.get_wait_list()) {
                chained |= dep == put;
            }
        }
        check(ishmem4py_quiet_on_queue(&q));
    }

    // Release even on failure, so the old blocking implementation fails cleanly.
    release.set_value();
    if (!nonblocking) submitted.get();
    q.wait_and_throw();
    int result = 0;
    q.memcpy(&result, recv, sizeof(result)).wait_and_throw();
    ishmem_free(recv);
    ishmem_free(dst);
    ishmem_free(src);

    bool passed = nonblocking && chained && result == 42;
    std::cout << (in_order ? "in-order" : "out-of-order") << " quiet: nonblocking=" << nonblocking
              << ", chained=" << chained << ", result=" << result << std::endl;
    return passed;
}

// Host quiet does not wait for a queued operation that has not executed yet.
// Releasing the queue must also leave that operation alive without waiting.
// Keep its event so completion can be observed after the queue handle is gone.
static bool test_host_quiet_and_queue_release(bool in_order)
{
    void *handle = nullptr;
    void *queue = nullptr;
    check(ishmem4py_queue_create(in_order, &handle, &queue));
    auto *q = static_cast<sycl::queue *>(queue);
    sycl::queue copy_queue(q->get_device());
    auto *src = static_cast<int *>(ishmem_malloc(sizeof(int)));
    auto *dst = static_cast<int *>(ishmem_malloc(sizeof(int)));
    copy_queue.fill(src, 42, 1).wait_and_throw();
    copy_queue.fill(dst, 0, 1).wait_and_throw();

    std::promise<void> release;
    auto released = release.get_future().share();
    auto gate =
        q->submit([&](sycl::handler &cgh) { cgh.host_task([released]() { released.wait(); }); });
    auto put = ishmemx_int_put_on_queue(dst, src, 1, ishmem_my_pe(), *q, {std::move(gate)});
    auto quiet = std::async(std::launch::async, []() { ishmem_quiet(); });
    bool host_quiet_returned = quiet.wait_for(std::chrono::seconds(5)) == std::future_status::ready;

    // On failure, unblock quiet before testing destruction or cleaning up.
    if (!host_quiet_returned) release.set_value();
    quiet.get();
    auto destroyed =
        std::async(std::launch::async, [handle]() { check(ishmem4py_queue_destroy(handle)); });
    bool release_nonblocking =
        destroyed.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    if (host_quiet_returned) release.set_value();
    destroyed.get();

    put.wait_and_throw();
    ishmem_quiet();
    int result = 0;
    copy_queue.memcpy(&result, dst, sizeof(result)).wait_and_throw();
    ishmem_free(dst);
    ishmem_free(src);

    std::cout << (in_order ? "in-order" : "out-of-order")
              << " queue release: host_quiet_returned=" << host_quiet_returned
              << ", release_nonblocking=" << release_nonblocking << ", result=" << result
              << std::endl;
    return host_quiet_returned && release_nonblocking && result == 42;
}

int main()
{
    try {
        ishmem_init();
        bool passed = test_quiet(true);
        passed = test_quiet(false) && passed;
        passed = test_host_quiet_and_queue_release(true) && passed;
        passed = test_host_quiet_and_queue_release(false) && passed;
        check(ishmem4py_queue_drain());
        ishmem_finalize();
        return passed ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "Queue regression failed: " << e.what() << std::endl;
    } catch (...) {
        std::cerr << "Queue regression failed: unknown exception" << std::endl;
    }
    return 1;
}
