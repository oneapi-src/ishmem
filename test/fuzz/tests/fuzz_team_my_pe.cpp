#include <ishmem.h>
#include <ishmemx.h>
#include "tools/tools.h"

extern "C" int fuzz_team_my_pe(const uint8_t *data, size_t size)
{
    int ret = 0;

    /* Setup data provider */
    FuzzedDataProvider input_data(data, size);

    /* Grab input */
    ishmem_team_t team = (ishmem_team_t) input_data.ConsumeIntegral<int>();

    /* Fuzzing will fail only if ishmem_malloc crashes */
    ret = ishmem_team_my_pe(team);
    if (ret < 0) {
        return -1; /* Libfuzzer does not add this input to the corpus */
    } else {
        return 0;
    }
}
