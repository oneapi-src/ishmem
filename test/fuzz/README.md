# Intel® SHMEM Fuzz Testing

This directory contains libFuzzer-based tests for Intel® SHMEM behavior.

The fuzz test binary is built from:
- `test/fuzz/fuzz.cpp`
- `test/fuzz/tests/*.cpp`

CTest runs the same binary with different `--test_name=<name>` values.

## Available Fuzz Tests

Current test names are:
- `fuzz_get`
- `fuzz_malloc`
- `fuzz_put`
- `fuzz_team_my_pe`
- `fuzz_team_n_pes`

## Configure and Build

Enable fuzz tests during configure:

```bash
cmake -S . -B build/ishmem -DBUILD_FUZZ_TESTS=ON
cmake --build build/ishmem --target fuzz_test -j
```

## Run With CTest (Recommended)

From the repository root:

```bash
LD_LIBRARY_PATH=$BASE/install/ofi/lib:$BASE/install/sos/lib:$LD_LIBRARY_PATH \
  ctest --test-dir build/ishmem/test/fuzz
```

Run one test only:

```bash
LD_LIBRARY_PATH=$BASE/install/ofi/lib:$BASE/install/sos/lib:$LD_LIBRARY_PATH \
  ctest --test-dir build/ishmem/test/fuzz -R fuzz_put -V
```

## Runtime Notes

- Tests are launched through the project ctest wrapper and `scripts/ishmrun`.
- Fuzz tests are configured to run with `SYCL_DEVICE_FILTER=:gpu`.
- The fuzz executable is linked with `libclang_rt.fuzzer_no_main.a` and run via
  `LLVMFuzzerRunDriver`.

## Fuzzer Inputs Used by CTest

Common flags passed by CMake:
- `-only_ascii=1`
- `-print_final_stats=1`

Default fuzzing settings:
- `-runs=100`
- `-max_len=4`
- `-prefer_small=1`

Per-test overrides currently used:
- `fuzz_malloc`: `-runs=100000 -max_len=8`
- `fuzz_put`: `-runs=100000 -max_len=10`
- `fuzz_get`: `-runs=100000 -max_len=10`

## Manual Invocation (Advanced)

The test binary expects a test name via:

```text
--test_name=<fuzz_test_name>
```

Example (if launching the binary directly in your environment):

```bash
./fuzz_test --test_name=fuzz_get -runs=1000
```

If `--test_name` is missing or unknown, setup fails before fuzzing starts.
