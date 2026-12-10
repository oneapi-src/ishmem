/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FUZZ_TEST_TYPES_H
#define FUZZ_TEST_TYPES_H

#include <cstddef>
#include <cstdint>

/* Fuzz testing wrapper type */
typedef int (*fuzz_test)(const uint8_t *, size_t);

/* Fuzz test structure */
typedef struct fuzz_data_t {
    char *test_name = nullptr;
    fuzz_test test_func = nullptr;
} fuzz_data_t;

#endif
