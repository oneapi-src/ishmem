/* Copyright (C) 2023 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef FUZZ_TESTS_H
#define FUZZ_TESTS_H

/* Reference to Fuzz testing initiation */
extern "C" int LLVMFuzzerRunDriver(int *, char ***, int (*)(const uint8_t *, size_t));

/* Fuzz test declarations */
/* Misc */
extern "C" int fuzz_malloc(const uint8_t *, size_t);
/* RMA */
extern "C" int fuzz_put(const uint8_t *, size_t);
extern "C" int fuzz_get(const uint8_t *, size_t);
/* Teams */
extern "C" int fuzz_team_my_pe(const uint8_t *, size_t);
extern "C" int fuzz_team_n_pes(const uint8_t *, size_t);

#endif
