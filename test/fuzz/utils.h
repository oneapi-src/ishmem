/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FUZZ_TEST_UTILS_H
#define FUZZ_TEST_UTILS_H

#include <getopt.h>
#include "types.h"
#include "err.h"
#include "tests/tests.h"

extern int opterr;

/* Input IDs */
#define OPTION_TEST_NAME 1000
#define STRING_TEST_NAME "test_name"

static inline int parse_input(int *argc, char ***argv, fuzz_data_t *fuzz_data)
{
    int option = 0;

    /* Parse command-line arguments */
    /* Ignore invalid options */
    opterr = 0;

    /* Input definitions */
    static struct option long_options[] = {
        {STRING_TEST_NAME, required_argument, nullptr, OPTION_TEST_NAME},
        {nullptr, 0, nullptr, 0}};

    /* Don't specify short options - they are reserved for libfuzzer input */
    while ((option = getopt_long(*argc, *argv, "", long_options, nullptr)) != -1) {
        switch (option) {
            case OPTION_TEST_NAME:
                fuzz_data->test_name = optarg;
                break;
            case '?':
                break;
            default:
                fprintf(stderr, "Unexpected case '%d' in getopt_long\n", option);
                return -1;
        }
    }

    /* Parse environment options */
    /* TODO */

    return 0;
}

#define CONVERT_STR_TO_FUNC(FUNC_NAME)                                                             \
    else if (strcasecmp(name, #FUNC_NAME) == 0)                                                    \
    {                                                                                              \
        *test = FUNC_NAME;                                                                         \
        return 0;                                                                                  \
    }

static inline int convert_name(const char *name, fuzz_test *test)
{
    if (strcasecmp(name, "") == 0) {
        return 1;
    }

    /* Misc */
    CONVERT_STR_TO_FUNC(fuzz_malloc)
    /* RMA */
    CONVERT_STR_TO_FUNC(fuzz_put)
    CONVERT_STR_TO_FUNC(fuzz_get)
    /* Teams */
    CONVERT_STR_TO_FUNC(fuzz_team_my_pe)
    CONVERT_STR_TO_FUNC(fuzz_team_n_pes)

    return 1;
}

/* Setup fuzz data */
static inline int setup_fuzz_test(fuzz_data_t *fuzz_data)
{
    int ret = 0;

    /* Confirm that a test name is provided */
    FUZZ_CHECK_RETURN_MSG(fuzz_data->test_name == nullptr,
                          "No test provided - specify via --%s=<NAME>\n", STRING_TEST_NAME);

    /* Match the test name to the correct function */
    ret = convert_name(fuzz_data->test_name, &fuzz_data->test_func);
    FUZZ_CHECK_RETURN_MSG(ret, "Test '%s' not found\n", fuzz_data->test_name);
    return ret;
}

/* Convert type to 'pretty' string */
template <typename T>
struct type_to_string {
    static const char *get()
    {
        return typeid(T).name();
    }
};

#define TYPE_TO_STRING(TYPE)                                                                       \
    template <>                                                                                    \
    struct type_to_string<TYPE> {                                                                  \
        static const char *get()                                                                   \
        {                                                                                          \
            return #TYPE;                                                                          \
        }                                                                                          \
    };

TYPE_TO_STRING(uint8_t)
TYPE_TO_STRING(uint16_t)
TYPE_TO_STRING(uint32_t)
TYPE_TO_STRING(uint64_t)
TYPE_TO_STRING(unsigned long long)
TYPE_TO_STRING(int8_t)
TYPE_TO_STRING(int16_t)
TYPE_TO_STRING(int32_t)
TYPE_TO_STRING(int64_t)
TYPE_TO_STRING(long long)
TYPE_TO_STRING(float)
TYPE_TO_STRING(double)

#endif
