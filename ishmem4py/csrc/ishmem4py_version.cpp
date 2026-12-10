/* Copyright (C) 2026 Intel Corporation
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Version macros are compile-time constants in ishmem.h, so the ctypes loader
 * cannot read them out of libishmem_host.so. This shim is built alongside the
 * library and copied into the Python package, which keeps the library version
 * the bindings report tied to the headers they were built against instead of to a
 * second copy of the numbers maintained in Python.
 */

#include <ishmem.h>

#include <cstddef>

extern "C" {

void ishmem4py_vendor_get_version(int *major, int *minor, int *patch)
{
    *major = ISHMEM_MAJOR_VERSION;
    *minor = ISHMEM_MINOR_VERSION;
    *patch = ISHMEM_PATCH_VERSION;
}

void ishmem4py_vendor_get_name(char *name, size_t nbytes)
{
    char const *vendor_string = ISHMEM_VENDOR_STRING;
    size_t i = 0;

    if (nbytes == 0) return;
    for (; vendor_string[i] != '\0' && i < nbytes - 1; i += 1) {
        name[i] = vendor_string[i];
    }
    name[i] = '\0';
}

}  // extern "C"
