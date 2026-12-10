#include <ishmem.h>
#include <ishmemx.h>
#include <ishmem/err.h>
#include <ishmem/copy.h>
#include "tools/tools.h"

/* Fuzzing will fail only if ishmem_malloc or ishmem_free crashes */
extern "C" int fuzz_malloc(const uint8_t *data, size_t size)
{
    int ret = 0;
    void *ishmem_buffer = nullptr;
    size_t *temp = nullptr;
    size_t buffer_sz;

    /* Setup data provider */
    FuzzedDataProvider input_data(data, size);
    temp = (size_t *) ishmem_malloc(sizeof(size_t));
    if (temp == nullptr) {
        return -1; /* Ignore the input */
    }
    /* Grab input */
    if (ishmem_my_pe() == 0) {
        buffer_sz = input_data.ConsumeIntegralInRange<size_t>(0, 2lu << 30);
        ishmem_copy(temp, &buffer_sz, sizeof(size_t));
    }
    ishmem_broadcast(ISHMEM_TEAM_WORLD, temp, temp, sizeof(size_t), 0);
    ishmem_copy(&buffer_sz, temp, sizeof(size_t));

    /* Allocation check */
    ishmem_buffer = ishmem_malloc(buffer_sz);
    if (ishmem_buffer == nullptr) {
        ret = -1; /* Ignore the input */
    }

    /* Cleanup */
    if (ret == 0)
        ishmem_free(ishmem_buffer);
    ishmem_free(temp);

    return ret;
}
