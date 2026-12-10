# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)

file(GLOB MAIN_SOURCE_FILES *.cpp)
file(GLOB TEST_SOURCE_FILES tests/*.cpp)

set(PROJECT_NAME "ishmem fuzz tests")
set(PROJECT_FULL_NAME "Intel® SHMEM fuzz tests")

project(${PROJECT_NAME})

# -------------------------------------------------------------------
# Perform common test setup

set(ISHMEM_ROOT_DIR "${PROJECT_SOURCE_DIR}/../..")
set(ISHMEM_TEST_ROOT_DIR "${PROJECT_SOURCE_DIR}/..")

include(${ISHMEM_TEST_ROOT_DIR}/cmake/common.cmake)

set(CMAKE_CXX_STANDARD 20)
set(EXE "fuzz_test")
set(LIBFUZZER "libclang_rt.fuzzer_no_main.a")

# There is an issue with -fsanitize=fuzzer when building with SYCL enabled. A work-around
# is to directly link with the tool's static library. The command below gets the directory which
# includes this static library
execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -print-runtime-dir
    RESULT_VARIABLE _fuzz_rt_dir_rc
    OUTPUT_VARIABLE FUZZ_LIBDIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if (NOT _fuzz_rt_dir_rc EQUAL 0)
    message(FATAL_ERROR "Failed to query compiler runtime dir via '${CMAKE_CXX_COMPILER} -print-runtime-dir'")
endif()

# -------------------------------------------------------------------
# Setup the common source files

add_library(ishmem-test-common-fuzz STATIC ${TEST_COMMON_SOURCE_FILES})
target_include_directories(ishmem-test-common-fuzz PUBLIC ${ISHMEM_TEST_INCLUDE_DIRS})
target_link_libraries(ishmem-test-common-fuzz PUBLIC ${ISHMEM_TEST_LINK_LIBS})

# -------------------------------------------------------------------
# Setup default test values

set(FUZZ_INPUT_COMMON "-only_ascii=1 -print_final_stats=1")
set(FUZZ_INPUT_DEFAULT "-runs=100 -max_len=4 -prefer_small=1")
set(FUZZ_NPES_DEFAULT "2")

# Test-specific inputs (if not defined, test will use 'FUZZ_INPUT_DEFAULT'
set(FUZZ_INPUT_fuzz_malloc "-runs=100000 -max_len=8")
set(FUZZ_INPUT_fuzz_put "-runs=100000 -max_len=10")
set(FUZZ_INPUT_fuzz_get "-runs=100000 -max_len=10")

enable_testing()

# -------------------------------------------------------------------
# Show build summary

message(STATUS "\n======= Fuzz tests summary =======")
message(STATUS "Build type:                  ${CMAKE_BUILD_TYPE_CASE_INSENSITIVE}")
message(STATUS "PE count(s):                 ${ISHMEM_PE_COUNTS_UNIT_TESTS}")
message(STATUS "CTest launcher:              ${CTEST_LAUNCHER}")
message(STATUS "Enable AOT compilation:      ${ENABLE_AOT_COMPILATION}")
if (ENABLE_AOT_COMPILATION)
    message(STATUS "    AOT Device type(s): ${ISHMEM_AOT_DEVICE_TYPES}")
endif()
message(STATUS "Enable OpenSHMEM support:    ${ENABLE_OPENSHMEM}")
message(STATUS "Enable MPI support:          ${ENABLE_MPI}")
message(STATUS "==================================\n")

# -------------------------------------------------------------------
# Build binary for test

add_executable(${EXE} ${MAIN_SOURCE_FILES} ${TEST_SOURCE_FILES})
# Enable libFuzzer instrumentation without linking the fuzzer runtime via the flag.
target_compile_options(${EXE} PRIVATE -fsanitize=fuzzer-no-link)
target_link_options(${EXE} PRIVATE -fsanitize=fuzzer-no-link)
set_target_properties(${EXE} PROPERTIES ENABLE_EXPORTS TRUE)
target_link_libraries(${EXE} PRIVATE ishmem-test-common-fuzz ${FUZZ_LIBDIR}/${LIBFUZZER})
target_include_directories(${EXE} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# Note: cannot use address sanitizer because it causes failures in SOS/MPI while setting up libfabric

# -------------------------------------------------------------------
# Add ctests

foreach(TEST_SOURCE_FILE ${TEST_SOURCE_FILES})
    get_filename_component(TEST_NAME ${TEST_SOURCE_FILE} NAME_WE)
    if (NOT DEFINED FUZZ_INPUT_${TEST_NAME})
        set(FUZZ_INPUT "${FUZZ_INPUT_COMMON} ${FUZZ_INPUT_DEFAULT} --test_name=${TEST_NAME}")
    else()
        set(FUZZ_INPUT "${FUZZ_INPUT_COMMON} ${FUZZ_INPUT_${TEST_NAME}} --test_name=${TEST_NAME}")
    endif()
    if (NOT DEFINED FUZZ_NPES_${TEST_NAME})
        set(FUZZ_NPES ${FUZZ_NPES_DEFAULT})
    else()
        set(FUZZ_NPES ${FUZZ_NPES_${TEST_NAME}})
    endif()
    add_test(
        NAME ${TEST_NAME}
        COMMAND ${CTEST_WRAPPER} ${FUZZ_NPES} ${ISHMEM_RUN_SCRIPT} ${CMAKE_CURRENT_BINARY_DIR}/${EXE} ${FUZZ_INPUT}
        COMMAND_EXPAND_LISTS)
    set_tests_properties(${TEST_NAME} PROPERTIES ENVIRONMENT SYCL_DEVICE_FILTER=:gpu)
endforeach()
