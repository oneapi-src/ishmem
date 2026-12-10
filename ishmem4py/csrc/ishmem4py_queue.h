/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM4PY_QUEUE_H
#define ISHMEM4PY_QUEUE_H

#include <cstddef>

// Private ctypes bridge ABI. Queue lifetime/query functions use an owned
// handle; on_queue functions accept a raw sycl::queue*, including borrowed ones.
extern "C" {
int ishmem4py_queue_abi_version() noexcept;
int ishmem4py_queue_create(int in_order, void **handle, void **queue) noexcept;
int ishmem4py_queue_destroy(void *handle) noexcept;
int ishmem4py_queue_wait(void *handle) noexcept;
int ishmem4py_queue_drain() noexcept;
int ishmem4py_queue_is_in_order(void *handle, int *result) noexcept;
size_t ishmem4py_queue_last_error(char *buffer, size_t size) noexcept;
int ishmem4py_putmem_on_queue(void *dest, const void *src, size_t nbytes, int pe,
                              void *queue) noexcept;
int ishmem4py_getmem_on_queue(void *dest, const void *src, size_t nbytes, int pe,
                              void *queue) noexcept;
int ishmem4py_quiet_on_queue(void *queue) noexcept;
int ishmem4py_heap_is_host_accessible() noexcept;
}

#endif  // ISHMEM4PY_QUEUE_H
