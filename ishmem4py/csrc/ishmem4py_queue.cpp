/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Entry points the ctypes loader cannot reach on its own: the queue variants,
 * whose signatures take a sycl::queue reference, and heap properties that live
 * in Intel SHMEM's internal state rather than behind a public accessor.
 */

#include <ishmemx.h>

#include "ishmem/env_utils.h"
#include "ishmem4py_error.h"
#include "ishmem4py_queue.h"

#include <atomic>
#include <memory>
#include <stdexcept>

namespace {

    thread_local ishmem4py::error_record last_error;

    // A queue's handler can run on a different thread from its Python caller.
    // Keep async errors with the queue, not in the caller's thread-local record.
    // Fixed storage and a short, allocation-free critical section also allow
    // the handler to report bad_alloc without throwing during destruction.
    class async_errors {
        std::atomic_flag locked = ATOMIC_FLAG_INIT;
        ishmem4py::error_record pending;
        size_t count = 0;

        void lock() noexcept
        {
            while (locked.test_and_set(std::memory_order_acquire)) {
            }
        }

      public:
        void record(const sycl::exception_list &exceptions) noexcept
        {
            for (const auto &exception : exceptions) {
                ishmem4py::error_record error;
                ishmem4py::guard(error, [&]() { std::rethrow_exception(exception); });
                lock();
                if (count++ == 0) {
                    pending = error;
                } else {
                    // Preserve the first diagnostic and count every error even
                    // if the bounded diagnostic buffer fills up.
                    size_t length = std::strlen(pending.message);
                    std::snprintf(pending.message + length, sizeof(pending.message) - length,
                                  "\n%s", error.message);
                    if (error.status != pending.status) pending.status = ishmem4py::runtime_error;
                }
                locked.clear(std::memory_order_release);
            }
        }

        void take(ishmem4py::error_record &error) noexcept
        {
            lock();
            if (count != 0) {
                error.set(pending.status, "%zu asynchronous SYCL error(s): %s", count,
                          pending.message);
                pending = {};
                count = 0;
            }
            locked.clear(std::memory_order_release);
        }
    };

    struct queue_handle {
        std::shared_ptr<async_errors> errors = std::make_shared<async_errors>();
        sycl::queue queue;
        queue_handle *next = nullptr;

        explicit queue_handle(bool in_order)
            : queue(
                  ishmemx_my_device(),
                  [state = errors](sycl::exception_list exceptions) noexcept {
                      state->record(exceptions);
                  },
                  in_order ? sycl::property_list{sycl::property::queue::in_order{}}
                           : sycl::property_list{})
        {
        }
    };

    // Retire handles without allocating or blocking in Python's __del__. SYCL
    // can otherwise lose the handler for a destroyed queue while a host task
    // is still running, and later invoke its terminating default handler.
    std::atomic<queue_handle *> retired_queues{nullptr};
    std::atomic<bool> queues_drained{false};

    template <typename T>
    T &checked(void *pointer)
    {
        if (pointer == nullptr) throw std::invalid_argument("null queue handle");
        return *static_cast<T *>(pointer);
    }

    void check_local_buffer(const void *pointer, const sycl::queue &queue)
    {
        const auto context = queue.get_context();
        const auto device = queue.get_device();
        bool accessible = false;
        switch (sycl::get_pointer_type(pointer, context)) {
            case sycl::usm::alloc::host:
                accessible = device.has(sycl::aspect::usm_host_allocations);
                break;
            case sycl::usm::alloc::device:
            case sycl::usm::alloc::shared:
                accessible = sycl::get_pointer_device(pointer, context) == device;
                break;
            case sycl::usm::alloc::unknown:
                accessible = device.has(sycl::aspect::usm_system_allocations);
                break;
        }
        // Even when on_queue currently chooses a host task, require memory
        // suitable for its GPU path so validity does not depend on topology.
        if (!accessible) {
            throw std::invalid_argument(
                "queued RMA local buffer must be accessible to the queue's device; "
                "use a compatible USM allocation or omit queue for ordinary CPU memory");
        }
    }

}  // namespace

extern "C" {

int ishmem4py_queue_abi_version() noexcept
{
    return 2;
}

int ishmem4py_putmem_on_queue(void *dest, const void *src, size_t nbytes, int pe,
                              void *queue) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto &q = checked<sycl::queue>(queue);
        check_local_buffer(src, q);
        ishmemx_putmem_on_queue(dest, src, nbytes, pe, q, {});
    });
}

int ishmem4py_getmem_on_queue(void *dest, const void *src, size_t nbytes, int pe,
                              void *queue) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto &q = checked<sycl::queue>(queue);
        check_local_buffer(dest, q);
        ishmemx_getmem_on_queue(dest, src, nbytes, pe, q, {});
    });
}

// Create on the device Intel SHMEM selected at init: on_queue operations reject
// queues on any other device. Return both the owned handle and a borrowed
// sycl::queue* for interoperability.
// Copies of the SYCL queue retain the async state through the handler capture.
int ishmem4py_queue_create(int in_order, void **handle, void **queue) noexcept
{
    if (handle != nullptr) *handle = nullptr;
    if (queue != nullptr) *queue = nullptr;
    return ishmem4py::guard(last_error, [&]() {
        if (handle == nullptr || queue == nullptr) throw std::invalid_argument("null queue output");
        auto owned = std::make_unique<queue_handle>(in_order != 0);
        *queue = &owned->queue;
        *handle = owned.release();
    });
}

// Nonblocking: retain the underlying SYCL queue and its nonthrowing handler
// until finalization. Python finalizers cannot report errors to callers;
// users receive execution failures at wait() or when retired queues are drained.
int ishmem4py_queue_destroy(void *handle) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto *owned = static_cast<queue_handle *>(handle);
        if (owned == nullptr) return;
        // Finalization requires all live queues to have been synchronized.
        if (queues_drained.load()) {
            delete owned;
            return;
        }
        owned->next = retired_queues.load();
        while (!retired_queues.compare_exchange_weak(owned->next, owned)) {
        }
    });
}

// Called before Intel SHMEM finalization, while its resources are still alive.
// Drain every retired handle even if one fails, retaining the first diagnostic.
// On failure Python leaves Intel SHMEM initialized so finalize can be retried.
int ishmem4py_queue_drain() noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto *owned = retired_queues.exchange(nullptr);
        while (owned != nullptr) {
            auto *next = owned->next;
            ishmem4py::error_record error;
            ishmem4py::guard(error, [&]() {
                owned->queue.wait_and_throw();
                owned->errors->take(error);
            });
            if (last_error.status == ishmem4py::success) last_error = error;
            delete owned;
            owned = next;
        }
        if (last_error.status == ishmem4py::success) queues_drained.store(true);
    });
}

int ishmem4py_queue_wait(void *handle) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        auto &owned = checked<queue_handle>(handle);
        owned.queue.wait_and_throw();
        owned.errors->take(last_error);
    });
}

int ishmem4py_queue_is_in_order(void *handle, int *result) noexcept
{
    return ishmem4py::guard(last_error, [&]() {
        if (result == nullptr) throw std::invalid_argument("null queue query output");
        *result = checked<queue_handle>(handle).queue.is_in_order() ? 1 : 0;
    });
}

size_t ishmem4py_queue_last_error(char *buffer, size_t size) noexcept
{
    return last_error.copy(buffer, size);
}

int ishmem4py_quiet_on_queue(void *queue) noexcept
{
    return ishmem4py::guard(last_error,
                            [&]() { ishmemx_quiet_on_queue(checked<sycl::queue>(queue), {}); });
}

// Whether the symmetric heap is host USM, dereferenceable from the host at
// the same address device kernels use. The parameters are populated by init.
int ishmem4py_heap_is_host_accessible() noexcept
{
    return ishmemi_params.ENABLE_ACCESSIBLE_HOST_HEAP ? 1 : 0;
}

}  // extern "C"
