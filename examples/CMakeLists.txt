# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)

file(GLOB TEST_SOURCE_FILES *.cpp)

set(PROJECT_NAME "ishmem examples")
set(PROJECT_FULL_NAME "Intel(R) SHMEM examples")

project(${PROJECT_NAME})

# -------------------------------------------------------------------
# Configuration Options
option(ENABLE_AOT_COMPILATION "Enables AOT compilation for GPU kernels" TRUE)

# Set default device type(s) for AOT compilation
if (NOT ISHMEM_AOT_DEVICE_TYPES)
    # xe-hpc: Intel(R) Data Center GPU Max Series
    # xe2: Intel(R) Arc(TM) B-Series GPU Family
    set(ISHMEM_AOT_DEVICE_TYPES "xe-hpc,xe2")
endif()

# -------------------------------------------------------------------
# Perform common test setup

set(ISHMEM_ROOT_DIR "${PROJECT_SOURCE_DIR}/..")
set(ISHMEM_TEST_ROOT_DIR "${PROJECT_SOURCE_DIR}/../test")

include(${ISHMEM_TEST_ROOT_DIR}/cmake/common.cmake)

# -------------------------------------------------------------------
# Setup the common source files

add_library(ishmem-test-common-examples STATIC ${TEST_COMMON_SOURCE_FILES})
target_include_directories(ishmem-test-common-examples PUBLIC ${ISHMEM_TEST_INCLUDE_DIRS})
target_link_libraries(ishmem-test-common-examples PUBLIC ${ISHMEM_TEST_LINK_LIBS})

# -------------------------------------------------------------------
# Setup default test values

set(ISHMEM_PE_COUNTS_EXAMPLES "2" CACHE STRING "Number of PEs to use for each test")
set(ISHMEM_NON_STANDARD_CTEST_FILES
    7_uid)

set(ISHMEM_STANDALONE_RUN_SCRIPT "${SCRIPTS_DIR}/ctest/standalone_wrapper")

enable_testing()

set(ISHMEM_7_UID_STATUS "enabled (runtime checks in 7_uid.cpp)")

# -------------------------------------------------------------------
# Show build summary
message(STATUS "\n======== Examples summary ========")
message(STATUS "Build type:                  ${CMAKE_BUILD_TYPE_CASE_INSENSITIVE}")
message(STATUS "PE count(s):                 ${ISHMEM_PE_COUNTS_EXAMPLES}")
message(STATUS "CTest launcher:              ${CTEST_LAUNCHER}")
message(STATUS "Host link type:              ${ISHMEM_HOST_LINK_TYPE}")
message(STATUS "Enable AOT compilation:      ${ENABLE_AOT_COMPILATION}")
if (ENABLE_AOT_COMPILATION)
    message(STATUS "    AOT Device type(s): ${ISHMEM_AOT_DEVICE_TYPES}")
endif()
message(STATUS "Enable OpenSHMEM support:    ${ENABLE_OPENSHMEM}")
message(STATUS "Enable MPI support:          ${ENABLE_MPI}")
message(STATUS "Example 7_uid status:        ${ISHMEM_7_UID_STATUS}")
message(STATUS "==================================\n")

# -------------------------------------------------------------------
# Set build properties for all tests

foreach(TEST_SOURCE_FILE ${TEST_SOURCE_FILES})
    get_filename_component(EXE ${TEST_SOURCE_FILE} NAME_WE)
    add_executable(${EXE} ${TEST_SOURCE_FILE})
    set_target_properties(${EXE} PROPERTIES ENABLE_EXPORTS TRUE)
    target_link_libraries(${EXE} PRIVATE ishmem-test-common-examples)
endforeach()

# -------------------------------------------------------------------
# Add ctests

foreach(TEST_SOURCE_FILE ${TEST_SOURCE_FILES})
    get_filename_component(EXE ${TEST_SOURCE_FILE} NAME_WE)

    foreach (N ${ISHMEM_PE_COUNTS_EXAMPLES})
        if (EXE STREQUAL "7_uid")
            # 7_uid uses a custom launch script that sets up environment
            # similar to torchrun. Runtime compatibility checks are handled
            # inside 7_uid.cpp.
            add_test(NAME 7_uid-${N} COMMAND
                ${ISHMEM_STANDALONE_RUN_SCRIPT} ${N} ./${EXE})
        else()
            add_test(NAME ${EXE}-${N} COMMAND ${CTEST_WRAPPER} ${N} ${ISHMEM_RUN_SCRIPT}
                ./${EXE} COMMAND_EXPAND_LISTS)
        endif()
    endforeach()
endforeach()
