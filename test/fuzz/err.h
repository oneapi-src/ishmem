/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FUZZ_TEST_ERR_H
#define FUZZ_TEST_ERR_H

/* Input validation */
#define FUZZ_DIAG_STRLEN 1024
#define FUZZ_COMMON_MSG_INTERNAL(typestring, ...)                                                  \
    do {                                                                                           \
        char str[FUZZ_DIAG_STRLEN];                                                                \
        size_t off;                                                                                \
        off = (size_t) snprintf(str, sizeof(str), "%s\n", typestring);                             \
        off += (size_t) snprintf(str + off, sizeof(str) - off, __VA_ARGS__);                       \
        fprintf(stderr, "%s", str);                                                                \
    } while (0)

#define FUZZ_COMMON_MSG(typestring, ...) FUZZ_COMMON_MSG_INTERNAL(typestring, __VA_ARGS__)

#define FUZZ_WARN_MSG(...) FUZZ_COMMON_MSG("WARN", __VA_ARGS__)

#define FUZZ_CHECK_GOTO_MSG(ret, lbl, ...)                                                         \
    do {                                                                                           \
        if (ret) {                                                                                 \
            FUZZ_WARN_MSG(__VA_ARGS__);                                                            \
            goto lbl;                                                                              \
        }                                                                                          \
    } while (0)

#define FUZZ_CHECK_RETURN_MSG(ret, ...)                                                            \
    do {                                                                                           \
        if (ret) {                                                                                 \
            FUZZ_WARN_MSG(__VA_ARGS__);                                                            \
            return ret;                                                                            \
        }                                                                                          \
    } while (0)

#endif
