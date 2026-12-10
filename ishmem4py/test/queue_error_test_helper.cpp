/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "../csrc/ishmem4py_error.h"

#include <stdexcept>
#include <string>
#include <thread>

namespace {
    thread_local ishmem4py::error_record last_error;

    void fail(int kind)
    {
        switch (kind) {
            case 1:
                throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),
                                      "injected SYCL failure");
            case 2:
                throw std::bad_alloc();
            case 3:
                throw std::runtime_error("injected standard failure");
            case 4:
                throw 42;
            case 5:
                throw std::runtime_error(std::string(5000, 'x'));
            default:
                break;
        }
    }
}  // namespace

// Test-only library: exercise the same exception boundary without deliberately
// exhausting memory or corrupting a device. None of these symbols is packaged.
extern "C" {
int ishmem4py_test_fail(int kind) noexcept
{
    return ishmem4py::guard(last_error, [&]() { fail(kind); });
}

size_t ishmem4py_test_last_error(char *buffer, size_t size) noexcept
{
    return last_error.copy(buffer, size);
}

int ishmem4py_test_submit_failure(void *queue, int kind, int count) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto &q = *static_cast<sycl::queue *>(queue);
        for (int i = 0; i < count; ++i) {
            q.submit([=](sycl::handler &cgh) { cgh.host_task([=]() { fail(kind); }); });
        }
    });
}

// Consume the runtime's exception list on another thread using a queue copy.
// The owning Python Queue must still receive these errors at its next wait.
int ishmem4py_test_wait_copy(void *queue) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto q = *static_cast<sycl::queue *>(queue);
        ishmem4py::error_record error;
        std::thread waiter([&]() { ishmem4py::guard(error, [&]() { q.wait_and_throw(); }); });
        waiter.join();
        last_error = error;
    });
}
}
