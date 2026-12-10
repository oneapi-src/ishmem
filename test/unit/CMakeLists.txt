# Copyright (C) 2024-2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)

file(GLOB TEST_SOURCE_FILES *.cpp)

# IBGDA-specific unit tests require the IBGDA feature to be built, and all but
# ibgda_uc_lane_coverage also need a GPU-Direct-Async capable NIC at run time, so
# they are only registered when cmake is configured with -DENABLE_IBGDA=ON.
set(ISHMEM_IBGDA_TEST_FILES
    amo_ibgda_stress.cpp
    deepep_dispatch_flag_qp.cpp
    ibgda_blocking_put_fence_race.cpp
    ibgda_counter_wrap.cpp
    ibgda_get_flush_wrap.cpp
    ibgda_nbi_10k_correctness.cpp
    ibgda_nbi_concurrency_probe.cpp
    ibgda_nbi_put_get.cpp
    ibgda_nbi_then_blocking.cpp
    ibgda_put_signal_fence_race.cpp
    ibgda_qp_lanes.cpp
    ibgda_quiet_qp_concurrent.cpp
    ibgda_signal_add_work_group.cpp
    ibgda_uc_lane_coverage.cpp
    qp_pinned_test.cpp)
if (NOT ENABLE_IBGDA)
    foreach (IBGDA_TEST_FILE ${ISHMEM_IBGDA_TEST_FILES})
        list(REMOVE_ITEM TEST_SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/${IBGDA_TEST_FILE}")
    endforeach()
endif()

set(PROJECT_NAME "ishmem unit tests")
set(PROJECT_FULL_NAME "Intel(R) SHMEM unit tests")

project(${PROJECT_NAME})

# -------------------------------------------------------------------
# Perform common test setup

set(ISHMEM_ROOT_DIR "${PROJECT_SOURCE_DIR}/../..")
set(ISHMEM_TEST_ROOT_DIR "${PROJECT_SOURCE_DIR}/..")

include(${ISHMEM_TEST_ROOT_DIR}/cmake/common.cmake)

# -------------------------------------------------------------------
# Setup the common source files

add_library(ishmem-test-common-unit STATIC ${TEST_COMMON_SOURCE_FILES})
target_include_directories(ishmem-test-common-unit PUBLIC ${ISHMEM_TEST_INCLUDE_DIRS})
target_link_libraries(ishmem-test-common-unit PUBLIC ${ISHMEM_TEST_LINK_LIBS})

# -------------------------------------------------------------------
# Setup default test values

set(ISHMEM_PE_COUNTS_UNIT_TESTS "2" CACHE STRING "Number of PEs to use for each test")
set(ISHMEM_NON_STANDARD_CTEST_FILES
    ibgda_counter_wrap
    init_attr_device_idx)
# deepep_dispatch_flag_qp is built but not registered with ctest.  Its default
# configuration deliberately omits a per-iteration barrier, so it is only correct
# when the payload puts and the flag AMO share one RC QP and are delivered in
# order -- which is the property it exists to test.  With IBGDA inactive the two
# travel separate paths and it reports a payload mismatch, then desynchronises.
# Run it by hand on a node with a real NIC; DEEPEP_UT_BARRIER=1 makes it pass
# anywhere but removes the ordering assumption under test.
# ibgda_nbi_concurrency_probe's full sweep is not registered with ctest: it is a
# hand-run diagnostic that sweeps thread counts to find where concurrent NBI
# put/get starts losing data, and exits nonzero as soon as it reproduces that.
# One short configuration runs as a regression test instead (see below).
set(ISHMEM_SKIP_CTEST_FILES
    deepep_dispatch_flag_qp
    ibgda_nbi_concurrency_probe)

set(ISHMEM_TESTER_MODES host_device_device device)
set(ISHMEM_TESTER_CTEST_FILES
    alltoall
    broadcast
    collect
    exscan
    fcollect
    get
    get_nbi
    ibget
    ibput
    inscan
    put
    put_nbi
    reduce_and
    reduce_max
    reduce_min
    reduce_or
    reduce_prod
    reduce_sum
    reduce_xor
    signal_wait_until
    test_all
    test_all_vector
    test_any
    test_any_vector
    test_single
    test_some
    test_some_vector
    wait_until
    wait_until_all
    wait_until_all_vector
    wait_until_any
    wait_until_any_vector
    wait_until_some
    wait_until_some_vector)

set(ISHMEM_TESTER_GROUP_MODES device_grp1)
set(ISHMEM_TESTER_GROUP_TESTS
    put
    get)

set(ISHMEM_TESTER_ON_QUEUE_MODES on_queue)
set(ISHMEM_TESTER_ON_QUEUE_TESTS
    alltoall
    broadcast
    collect
    exscan
    fcollect
    get
    get_nbi
    ibget
    ibput
    inscan
    put
    put_nbi
    reduce_and
    reduce_max
    reduce_min
    reduce_or
    reduce_prod
    reduce_sum
    reduce_xor
    signal_wait_until
    wait_until
    wait_until_all
    wait_until_all_vector
    wait_until_any
    wait_until_any_vector
    wait_until_some
    wait_until_some_vector)

set(ISHMEM_ALL_VISIBLE_RUN_SCRIPT "${SCRIPTS_DIR}/ctest/all_visible_wrapper")

enable_testing()

# -------------------------------------------------------------------
# Show build summary
message(STATUS "\n======= Unit tests summary =======")
message(STATUS "Build type:                  ${CMAKE_BUILD_TYPE_CASE_INSENSITIVE}")
message(STATUS "PE count(s):                 ${ISHMEM_PE_COUNTS_UNIT_TESTS}")
message(STATUS "CTest launcher:              ${CTEST_LAUNCHER}")
message(STATUS "Host link type:              ${ISHMEM_HOST_LINK_TYPE}")
message(STATUS "Enable AOT compilation:      ${ENABLE_AOT_COMPILATION}")
if (ENABLE_AOT_COMPILATION)
    message(STATUS "    AOT Device type(s): ${ISHMEM_AOT_DEVICE_TYPES}")
endif()
message(STATUS "Enable OpenSHMEM support:    ${ENABLE_OPENSHMEM}")
message(STATUS "Enable MPI support:          ${ENABLE_MPI}")
message(STATUS "==================================\n")

# -------------------------------------------------------------------
# Set build properties for all tests

foreach(TEST_SOURCE_FILE ${TEST_SOURCE_FILES})
    get_filename_component(EXE ${TEST_SOURCE_FILE} NAME_WE)
    add_executable(${EXE} ${TEST_SOURCE_FILE})
    set_target_properties(${EXE} PROPERTIES ENABLE_EXPORTS TRUE)
    target_link_libraries(${EXE} PRIVATE ishmem-test-common-unit)
endforeach()

foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
    add_test(NAME init_attr_device_idx-flat-${N} COMMAND ${CTEST_WRAPPER} ${N}
        ${ISHMEM_ALL_VISIBLE_RUN_SCRIPT} ./init_attr_device_idx${CMAKE_EXECUTABLE_SUFFIX})
    set_tests_properties(init_attr_device_idx-flat-${N} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# -------------------------------------------------------------------
# Add ctests

foreach(TEST_SOURCE_FILE ${TEST_SOURCE_FILES})
    get_filename_component(EXE ${TEST_SOURCE_FILE} NAME_WE)

    if (${EXE} IN_LIST ISHMEM_SKIP_CTEST_FILES)
        continue()
    elseif (${EXE} IN_LIST ISHMEM_NON_STANDARD_CTEST_FILES)
        continue()
    elseif (${EXE} IN_LIST ISHMEM_TESTER_CTEST_FILES)
        # These are all tests that use the 'ishmem_tester' framework
        # Default test settings
        foreach (MODE IN LISTS ISHMEM_TESTER_MODES)
            foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
                add_test(NAME ${EXE}-${MODE}-${N} COMMAND ${CTEST_WRAPPER} ${N} ${ISHMEM_RUN_SCRIPT}
                    ./${EXE} --test_modes ${MODE} --csv COMMAND_EXPAND_LISTS)
            endforeach()
        endforeach()
        # Special test settings
        if (${EXE} IN_LIST ISHMEM_TESTER_GROUP_TESTS)
            foreach (MODE IN LISTS ISHMEM_TESTER_GROUP_MODES)
                foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
                    add_test(NAME ${EXE}-${MODE}-${N} COMMAND ${CTEST_WRAPPER} ${N} ${ISHMEM_RUN_SCRIPT}
                        ./${EXE} --test_modes ${MODE} --csv COMMAND_EXPAND_LISTS)
                endforeach()
            endforeach()
        endif()
        if (${EXE} IN_LIST ISHMEM_TESTER_ON_QUEUE_TESTS)
            foreach (MODE IN LISTS ISHMEM_TESTER_ON_QUEUE_MODES)
                foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
                    add_test(NAME ${EXE}-${MODE}-${N} COMMAND ${CTEST_WRAPPER} ${N} ${ISHMEM_RUN_SCRIPT}
                        ./${EXE} --test_modes ${MODE} --csv COMMAND_EXPAND_LISTS)
                endforeach()
            endforeach()
        endif()
    else ()
        # These are standard tests
        foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
            add_test(NAME ${EXE}-${N} COMMAND ${CTEST_WRAPPER} ${N} ${ISHMEM_RUN_SCRIPT}
                ./${EXE} COMMAND_EXPAND_LISTS)
        endforeach()
    endif()
endforeach()

# ibgda_uc_lane_coverage pins the sub-group size to 32 to cover the width the old
# fixed-execution-size asm dropped.  Where the device cannot run 32-wide
# sub-groups it exits 77 so ctest reports a skip rather than a hollow pass.
if (ENABLE_IBGDA)
    foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
        set_tests_properties(ibgda_uc_lane_coverage-${N} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

# A short ibgda_nbi_concurrency_probe configuration (about 2 s) as a regression test for lost
# NBI puts and gets: it fails on CRI without the PUT WQE flush, and passes with IBGDA
# disabled at run time.
if (ENABLE_IBGDA)
    foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
        add_test(NAME ibgda_nbi_concurrency_probe-regress-${N} COMMAND ${CTEST_WRAPPER} ${N}
            ${ISHMEM_RUN_SCRIPT} ./ibgda_nbi_concurrency_probe --sg-size 32 --min-threads 512
            --max-threads 4096 --reps 20 COMMAND_EXPAND_LISTS)
    endforeach()
endif()

# qp_fence_quiet exits 77 where device waits are proxy requests (no device
# atomics and no IBGDA uncached polling): they would block the senders' puts.
foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
    set_tests_properties(qp_fence_quiet-${N} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# ibgda_get_flush_wrap starts the SQ counters at 2^32 and skips (77) when the IBGDA direct
# doorbell is not active.
if (ENABLE_IBGDA)
    foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
        set_tests_properties(ibgda_get_flush_wrap-${N} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

# ibgda_counter_wrap starts the SQ counters at 2^32 - 65536 (ISHMEM_IBGDA_DEBUG_COUNTER_START)
# so that they cross 2^32 in each run; one run per phase and doorbell batch size: 1 (the
# default), 0 (deferred) and 16.  It skips (77) when IBGDA is not active.
if (ENABLE_IBGDA)
    foreach (N ${ISHMEM_PE_COUNTS_UNIT_TESTS})
        foreach (PHASE mixed concurrent work_group nbi_only)
            foreach (BATCH 1 0 16)
                set(WRAP_TEST ibgda_counter_wrap-${PHASE}-b${BATCH}-${N})
                add_test(NAME ${WRAP_TEST} COMMAND ${CTEST_WRAPPER} ${N}
                    ${ISHMEM_RUN_SCRIPT} ./ibgda_counter_wrap${CMAKE_EXECUTABLE_SUFFIX} ${PHASE})
                set_tests_properties(${WRAP_TEST} PROPERTIES SKIP_RETURN_CODE 77
                    ENVIRONMENT ISHMEM_IBGDA_DB_BATCH_SIZE=${BATCH})
            endforeach()
        endforeach()
    endforeach()
endif()
