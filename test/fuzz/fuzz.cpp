/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <getopt.h>
#include <ishmem.h>
#include <ishmemx.h>
#include <common.h>
#include "utils.h"

extern int opterr;

int main(int argc, char **argv)
{
    int ret = 0;
    fuzz_data_t fuzz_data = {};

    /* Initialize ishmem */
    ishmem_init();

    /* Ensure the library finalizes at exit - LLVMFuzzerRunDriver will exit the program */
    std::atexit(ishmem_finalize);

    /* Parse commandline arguments */
    ret = parse_input(&argc, &argv, &fuzz_data);
    FUZZ_CHECK_RETURN_MSG(ret, "Unable to parse input\n");

    /* Setup the fuzz test */
    ret = setup_fuzz_test(&fuzz_data);
    FUZZ_CHECK_RETURN_MSG(ret, "Unable to setup fuzz data\n");

    /* Invoke libfuzzer */
    LLVMFuzzerRunDriver(&argc, &argv, fuzz_data.test_func);

    return 0;
}
