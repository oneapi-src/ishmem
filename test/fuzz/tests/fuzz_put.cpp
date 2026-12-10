#include <ishmem.h>
#include <ishmemx.h>
#include <ishmem/err.h>
#include <ishmem/copy.h>
#include <cstdlib>
#include "tools/tools.h"
#include "utils.h"

auto put_iterator = []<typename T>(void *buff, size_t buffer_sz, size_t bytes) -> int {
    int ret = 0;
    size_t nelems = bytes / sizeof(T);
    int my_pe = ishmem_my_pe();
    int n_pes = ishmem_n_pes();

    T *dest = (T *) buff;
    T *src = (T *) malloc(bytes);

    if (src == nullptr) return -1;

    try {
        ishmem_put(dest, src, nelems, (my_pe + 1) % n_pes);
    } catch (std::exception &e) {
        /* (bytes > buffer_sz) is an expected failure, so catching and continuing is done */
        if (bytes > buffer_sz) {
            ret = -1;
        } else {
            /* Need to free the symmetric heap allocation */
            ishmem_free(buff);
            buff = nullptr;

            /* (bytes <= buffer_sz) is an unexpected failure, so re-throw an exception */
            throw std::runtime_error("Unexpected failure");
        }
    }

    free(src);
    return ret;
};

extern "C" int fuzz_put(const uint8_t *data, size_t size)
{
    int ret = 0;
    void *ishmem_buffer = nullptr;
    size_t *temp = nullptr;
    size_t buffer_sz, put_sz;

    /* Input size not large enough - skip */
    if (size < (sizeof(size_t) * 2)) {
        return -1;
    }

    /* Setup data provider */
    FuzzedDataProvider input_data(data, size);
    temp = (size_t *) ishmem_malloc(sizeof(size_t));
    if (temp == nullptr) {
        return -1; /* Ignore the input */
    }
    /* Grab input */
    /* Limit range from 0 - (heap_size * 2) */
    if (ishmem_my_pe() == 0) {
        buffer_sz = input_data.ConsumeIntegralInRange<size_t>(0, 2lu << 30);
        ishmem_copy(temp, &buffer_sz, sizeof(size_t));
    }
    ishmem_broadcast(ISHMEM_TEAM_WORLD, temp, temp, sizeof(size_t), 0);
    ishmem_copy(&buffer_sz, temp, sizeof(size_t));

    ishmem_buffer = ishmem_malloc(buffer_sz);
    if (ishmem_buffer == nullptr) {
        return -1; /* Libfuzzer does not add this input to the corpus */
    }

    put_sz = input_data.ConsumeIntegralInRange<size_t>(1, 2lu << 28);

    if (put_sz > buffer_sz) {
        ret = -1;
    }

    if (ret == 0) {
        if (getenv("ISHMEM_FUZZ_VERBOSE") != nullptr) {
            fprintf(stderr, "[%2d] buffer %p (%lu bytes) : performing put on %lu bytes\n",
                    ishmem_my_pe(), ishmem_buffer, buffer_sz, put_sz);
        }
        ret = for_each_type_tuple<base_types>::run<put_iterator>(ishmem_buffer, buffer_sz, put_sz);
    }

    ishmem_free(ishmem_buffer);
    ishmem_free(temp);

    return ret;
}
