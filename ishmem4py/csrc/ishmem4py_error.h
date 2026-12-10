/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef ISHMEM4PY_ERROR_H
#define ISHMEM4PY_ERROR_H

#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstring>
#include <exception>
#include <new>

namespace ishmem4py {

    // Private bridge status codes, also used by _lib.py. Error reporting must not
    // allocate: it must work even when the exception being reported is bad_alloc.
    enum error_status {
        success = 0,
        runtime_error = 1,
        memory_error = 2
    };

    struct error_record {
        int status = success;
        char message[4096] = {};

        template <typename... Args>
        void set(int code, const char *format, Args... args) noexcept
        {
            status = code;
            int length = std::snprintf(message, sizeof(message), format, args...);
            if (length >= static_cast<int>(sizeof(message))) {
                constexpr char suffix[] = "... [truncated]";
                std::memcpy(message + sizeof(message) - sizeof(suffix), suffix, sizeof(suffix));
            }
        }

        size_t copy(char *buffer, size_t size) const noexcept
        {
            size_t length = std::strlen(message);
            if (buffer != nullptr && size > 0) {
                size_t copied = length < size - 1 ? length : size - 1;
                std::memcpy(buffer, message, copied);
                buffer[copied] = '\0';
            }
            return length;
        }
    };

    template <typename Fn>
    int guard(error_record &error, Fn &&fn) noexcept
    {
        error = {};
        try {
            fn();
        } catch (const sycl::exception &e) {
            error.set(runtime_error, "SYCL %s:%d: %s", e.code().category().name(), e.code().value(),
                      e.what());
        } catch (const std::bad_alloc &e) {
            error.set(memory_error, "%s", e.what());
        } catch (const std::exception &e) {
            error.set(runtime_error, "%s", e.what());
        } catch (...) {
            error.set(runtime_error, "%s", "unknown C++ exception");
        }
        return error.status;
    }

}  // namespace ishmem4py

#endif  // ISHMEM4PY_ERROR_H
