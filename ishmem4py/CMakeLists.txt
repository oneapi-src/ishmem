# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.20)

set(PROJECT_NAME "ishmem4py")
set(PROJECT_FULL_NAME "Intel(R) SHMEM Python bindings")

project(${PROJECT_NAME})

if (ISHMEM4PY_TEST_STRICT)
    find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)
    # Bake this into the test commands so strictness survives build-tree transfer
    # to a test node without relying on its environment.
    set(ISHMEM4PY_TEST_ARGS --strict)
else()
    find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
endif()
if (NOT Python3_Interpreter_FOUND)
    message(STATUS
        "Python 3.10+ not found: building ishmem4py libraries and package files, "
        "but skipping Python tests. Set Python3_EXECUTABLE to enable them.")
endif()

set(ISHMEM4PY_BUILD_ROOT "${CMAKE_CURRENT_BINARY_DIR}")
set(ISHMEM4PY_PYTHON_BUILD_ROOT "${ISHMEM4PY_BUILD_ROOT}/python")
set(ISHMEM4PY_PKG_BUILD_DIR "${ISHMEM4PY_PYTHON_BUILD_ROOT}/ishmem4py")
set(ISHMEM4PY_SOURCE_PYTHON_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/python")
set(ISHMEM4PY_SOURCE_PKG_DIR "${ISHMEM4PY_SOURCE_PYTHON_ROOT}/ishmem4py")

add_custom_target(ishmem4py-package-files
    COMMAND ${CMAKE_COMMAND} -E make_directory "${ISHMEM4PY_PYTHON_BUILD_ROOT}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ISHMEM4PY_SOURCE_PYTHON_ROOT}/pyproject.toml"
        "${ISHMEM4PY_PYTHON_BUILD_ROOT}/pyproject.toml"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ISHMEM4PY_SOURCE_PYTHON_ROOT}/README.md"
        "${ISHMEM4PY_PYTHON_BUILD_ROOT}/README.md"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ISHMEM4PY_SOURCE_PYTHON_ROOT}/setup.py"
        "${ISHMEM4PY_PYTHON_BUILD_ROOT}/setup.py"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/test"
        "${ISHMEM4PY_BUILD_ROOT}/test"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/examples"
        "${ISHMEM4PY_BUILD_ROOT}/examples"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${ISHMEM4PY_SOURCE_PKG_DIR}"
        "${ISHMEM4PY_PKG_BUILD_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:ishmem-host-shared>"
        "${ISHMEM4PY_PKG_BUILD_DIR}/$<TARGET_FILE_NAME:ishmem-host-shared>"
    DEPENDS ishmem-host-shared
    VERBATIM)

add_library(ishmem4py-version SHARED
    csrc/ishmem4py_version.cpp)

target_include_directories(ishmem4py-version PRIVATE
    "${ISHMEM_BUILD_ROOT}/include"
    "${PROJECT_SOURCE_DIR}/src")
target_compile_options(ishmem4py-version PRIVATE
    ${ISHMEM_SYCL_COMPILE_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_options(ishmem4py-version PRIVATE
    ${ISHMEM_SYCL_LINK_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
set_target_properties(ishmem4py-version PROPERTIES
    OUTPUT_NAME "_ishmem4py_version"
    PREFIX ""
    BUILD_RPATH "${ISHMEM_BUILD_DIR};$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    LIBRARY_OUTPUT_DIRECTORY "${ISHMEM4PY_PKG_BUILD_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${ISHMEM4PY_PKG_BUILD_DIR}"
    POSITION_INDEPENDENT_CODE 1)
add_dependencies(ishmem4py-version ishmem4py-package-files)

add_library(ishmem4py-queue SHARED
    csrc/ishmem4py_queue.cpp)

# The queue bridge reads heap properties from ishmem/env_utils.h, so it needs
# the runtime's own sources as well as the installed headers.
target_include_directories(ishmem4py-queue PRIVATE
    "${ISHMEM_BUILD_ROOT}/include"
    "${CMAKE_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/src")
target_compile_options(ishmem4py-queue PRIVATE
    ${ISHMEM_SYCL_COMPILE_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_options(ishmem4py-queue PRIVATE
    ${ISHMEM_SYCL_LINK_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_libraries(ishmem4py-queue PRIVATE
    ishmem-host-shared)
set_target_properties(ishmem4py-queue PROPERTIES
    OUTPUT_NAME "_ishmem4py_queue"
    PREFIX ""
    BUILD_RPATH "${ISHMEM_BUILD_DIR};$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    LIBRARY_OUTPUT_DIRECTORY "${ISHMEM4PY_PKG_BUILD_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${ISHMEM4PY_PKG_BUILD_DIR}"
    POSITION_INDEPENDENT_CODE 1)
add_dependencies(ishmem4py-queue ishmem4py-package-files)

add_custom_target(ishmem4py ALL
    DEPENDS ishmem4py-package-files ishmem4py-queue ishmem4py-version)

# -------------------------------------------------------------------
# Register ctests
#
# The Python tests launch exactly like the C++ suites: the wrapper for the
# configured launcher runs ishmrun once per rank, which applies the CPU and GPU
# binding the tests depend on. Naming them "ishmem4py-<test>-<pes>" also means
# the per-config skip/xfail lists in .github/scripts/test-configs/*.tests apply
# to them with no special-casing in scripts/test-ishmem.sh.

set(CTEST_LAUNCHER srun CACHE STRING "Job scheduler used for ctest")
set(ISHMEM4PY_PE_COUNT "2" CACHE STRING "Number of PEs to use for the multi-PE ishmem4py tests")

set(ISHMEM_ROOT_DIR "${PROJECT_SOURCE_DIR}/..")
file(RELATIVE_PATH SCRIPTS_DIR ${CMAKE_CURRENT_BINARY_DIR} "${ISHMEM_ROOT_DIR}/scripts")

set(CTEST_WRAPPER "${SCRIPTS_DIR}/ctest/${CTEST_LAUNCHER}_wrapper")
if (NOT DEFINED ISHMEM_RUN_SCRIPT)
    set(ISHMEM_RUN_SCRIPT "${SCRIPTS_DIR}/ishmrun")
endif()

enable_testing()

if (Python3_Interpreter_FOUND)
    # These tests need neither a native runtime nor a GPU launcher.
    foreach (TEST_NAME launcher_validation_test allocation_device_test queue_copy_test
                       test_dependencies_test)
        add_test(NAME ishmem4py-${TEST_NAME}
            COMMAND bash test/run_python_test.sh ${ISHMEM4PY_TEST_ARGS} ${Python3_EXECUTABLE} -u test/${TEST_NAME}.py)
        set_tests_properties(ishmem4py-${TEST_NAME} PROPERTIES
            TIMEOUT 60
            SKIP_RETURN_CODE 77
            ENVIRONMENT "PYTHONPATH=python:test;PYTHONFAULTHANDLER=1")
    endforeach()
endif()

# Native queue control lets this regression keep preceding RMA pending while
# checking that Python's queue bridge submits quiet without waiting for it.
add_executable(ishmem4py-quiet-queue-test test/quiet_queue_test.cpp)
target_include_directories(ishmem4py-quiet-queue-test PRIVATE
    "${ISHMEM_BUILD_ROOT}/include"
    "${CMAKE_SOURCE_DIR}/src")
target_compile_options(ishmem4py-quiet-queue-test PRIVATE
    ${ISHMEM_SYCL_COMPILE_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_options(ishmem4py-quiet-queue-test PRIVATE
    ${ISHMEM_SYCL_LINK_OPTIONS}
    ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_libraries(ishmem4py-quiet-queue-test PRIVATE ishmem4py-queue ishmem-host-shared)
# CI relocates this build tree between runners; keep its library paths relative.
# SOS also needs the executable's data-segment symbols exported during initialization.
set_target_properties(ishmem4py-quiet-queue-test PROPERTIES
    BUILD_RPATH_USE_ORIGIN TRUE
    ENABLE_EXPORTS TRUE)
add_dependencies(ishmem4py ishmem4py-quiet-queue-test)
add_test(NAME ishmem4py-quiet_queue_test-1
    COMMAND ${CTEST_WRAPPER} 1 ${ISHMEM_RUN_SCRIPT} ./ishmem4py-quiet-queue-test)
set_tests_properties(ishmem4py-quiet_queue_test-1 PROPERTIES TIMEOUT 60)

# Validate real allocation properties before queued RMA can touch local memory.
add_executable(ishmem4py-queue-memory-test test/queue_memory_test.cpp)
target_include_directories(ishmem4py-queue-memory-test PRIVATE "${ISHMEM_BUILD_ROOT}/include")
target_compile_options(ishmem4py-queue-memory-test PRIVATE
    ${ISHMEM_SYCL_COMPILE_OPTIONS} ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_options(ishmem4py-queue-memory-test PRIVATE
    ${ISHMEM_SYCL_LINK_OPTIONS} ${ISHMEM_AOT_INTERFACE_OPTIONS})
target_link_libraries(ishmem4py-queue-memory-test PRIVATE ishmem4py-queue ishmem-host-shared)
set_target_properties(ishmem4py-queue-memory-test PROPERTIES
    BUILD_RPATH_USE_ORIGIN TRUE ENABLE_EXPORTS TRUE)
add_dependencies(ishmem4py ishmem4py-queue-memory-test)
add_test(NAME ishmem4py-queue_memory_test-1
    COMMAND ${CTEST_WRAPPER} 1 ${ISHMEM_RUN_SCRIPT} ./ishmem4py-queue-memory-test)
set_tests_properties(ishmem4py-queue_memory_test-1 PROPERTIES TIMEOUT 60)

if (Python3_Interpreter_FOUND)
    # A separate, unpackaged helper injects native failures without exhausting host
    # memory or faulting the GPU. CTest isolates fatal regressions in a subprocess.
    add_library(ishmem4py-queue-error-test-helper SHARED test/queue_error_test_helper.cpp)
    target_compile_options(ishmem4py-queue-error-test-helper PRIVATE ${ISHMEM_SYCL_COMPILE_OPTIONS})
    target_link_options(ishmem4py-queue-error-test-helper PRIVATE ${ISHMEM_SYCL_LINK_OPTIONS})
    set_target_properties(ishmem4py-queue-error-test-helper PROPERTIES
        BUILD_RPATH_USE_ORIGIN TRUE)
    add_dependencies(ishmem4py ishmem4py-queue-error-test-helper)
    add_test(NAME ishmem4py-queue_error_test-1
        COMMAND ${CTEST_WRAPPER} 1 ${ISHMEM_RUN_SCRIPT}
            bash test/run_python_test.sh ${ISHMEM4PY_TEST_ARGS} ${Python3_EXECUTABLE} -u test/queue_error_test.py
            $<TARGET_FILE_NAME:ishmem4py-queue-error-test-helper>)
    set_tests_properties(ishmem4py-queue_error_test-1 PROPERTIES
        TIMEOUT 60
        SKIP_RETURN_CODE 77
        ENVIRONMENT "PYTHONPATH=python:test;PYTHONFAULTHANDLER=1")
endif()

# smoke_test asserts n_pes() == 1, so it is the one test that cannot run at the
# default PE count.
set(ISHMEM4PY_SINGLE_PE_TESTS
    smoke_test)

# buffer_test works at any PE count; the rest require at least 2 and raise
# otherwise.
set(ISHMEM4PY_MULTI_PE_TESTS
    buffer_test
    collective_test
    queue_test
    ring_test)

# init_device_id_test is registered separately, below: it is the one test that
# has to see every device rather than the one its rank was bound to.

if (ISHMEM4PY_TEST_TORCH)
    list(APPEND ISHMEM4PY_MULTI_PE_TESTS
        torch_buffer_test
        torch_queue_get_test
        torch_queue_put_test
        torch_ring_tensor_test
        torch_tensor_test)
endif()

# docs_coverage_test is deliberately not registered here. It locates the
# repository from its own __file__, which resolves inside the build tree for the
# staged copy, and it needs no PEs or devices. The docs workflow runs it against
# the source tree instead.

# Paths stay relative to the working directory, which ctest sets to this
# directory. The build tree is produced on the build node and unpacked on a test
# node, so absolute paths baked in at configure time would not survive the trip.
# Any extra arguments are passed to the per-rank launcher, ahead of the
# interpreter.
function(ishmem4py_add_test name pes)
    if (NOT Python3_Interpreter_FOUND)
        return()
    endif()
    # -u matters more here than it looks. These tests can be killed by an abort
    # in the runtime rather than exiting on their own, and block-buffered output
    # is lost when that happens, leaving a failure with no indication of how far
    # the test got.
    add_test(NAME ishmem4py-${name}-${pes}
        COMMAND ${CTEST_WRAPPER} ${pes} ${ISHMEM_RUN_SCRIPT} ${ARGN}
            bash test/run_python_test.sh ${ISHMEM4PY_TEST_ARGS} ${Python3_EXECUTABLE} -u test/${name}.py
        COMMAND_EXPAND_LISTS)

    # The tests import the staged package and their own helpers (utils.py) as
    # top-level modules. PYTHONFAULTHANDLER turns a fatal signal into a Python
    # traceback, which is the difference between a bare 'Aborted' and knowing
    # which call was on the stack.
    set_tests_properties(ishmem4py-${name}-${pes} PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "PYTHONPATH=python:test;PYTHONFAULTHANDLER=1")
endfunction()

foreach (TEST_NAME ${ISHMEM4PY_SINGLE_PE_TESTS})
    ishmem4py_add_test(${TEST_NAME} 1)
endforeach()

foreach (TEST_NAME ${ISHMEM4PY_MULTI_PE_TESTS})
    foreach (N ${ISHMEM4PY_PE_COUNT})
        ishmem4py_add_test(${TEST_NAME} ${N})
    endforeach()
endforeach()

# ishmem.init(device_id=...) is for the case where the launcher has *not* masked
# devices and the application selects one itself; the default of None is what
# covers the bound case. So this test needs the devices the launcher would
# otherwise hide: with the usual per-rank binding it sees a single device and
# skips itself, which is how it went unexercised when it was first registered.
# Disable the MPI launcher's GPU pinning too: --disable-gpu-bind
# leaves inherited masks untouched, hiding all but one GPU per rank on BMG.
foreach (N ${ISHMEM4PY_PE_COUNT})
    ishmem4py_add_test(init_device_id_test ${N} --disable-gpu-bind)
    if (Python3_Interpreter_FOUND)
        set_property(TEST ishmem4py-init_device_id_test-${N}
            APPEND PROPERTY ENVIRONMENT "I_MPI_OFFLOAD_PIN=0")
    endif()
endforeach()

# Native defaults select visible GPU 0 even if PyTorch currently uses another
# GPU. Use one PE so unmasked default selection does not bind multiple PEs to 0.
if (Python3_Interpreter_FOUND)
    foreach (MODE default negative-default)
        add_test(NAME ishmem4py-init_device_id_test-${MODE}-1
            COMMAND ${CTEST_WRAPPER} 1 ${ISHMEM_RUN_SCRIPT} --disable-gpu-bind
                bash test/run_python_test.sh ${ISHMEM4PY_TEST_ARGS} ${Python3_EXECUTABLE} -u test/init_device_id_test.py ${MODE})
        set_tests_properties(ishmem4py-init_device_id_test-${MODE}-1 PROPERTIES
            TIMEOUT 90
            SKIP_RETURN_CODE 77
            ENVIRONMENT "PYTHONPATH=python:test;PYTHONFAULTHANDLER=1;I_MPI_OFFLOAD_PIN=0")
    endforeach()
endif()

message(STATUS "\n======= ishmem4py summary ========")
message(STATUS "Python interpreter:          ${Python3_EXECUTABLE}")
message(STATUS "Python tests enabled:        ${Python3_Interpreter_FOUND}")
message(STATUS "Python package root:         ${ISHMEM4PY_PYTHON_BUILD_ROOT}")
message(STATUS "Native library copy:         ${ISHMEM4PY_PKG_BUILD_DIR}")
message(STATUS "Torch/XPU test option:       ${ISHMEM4PY_TEST_TORCH}")
message(STATUS "Strict Python/Torch tests:   ${ISHMEM4PY_TEST_STRICT}")
message(STATUS "CTest launcher:              ${CTEST_LAUNCHER}")
message(STATUS "PE count(s):                 ${ISHMEM4PY_PE_COUNT}")
message(STATUS "==================================\n")
