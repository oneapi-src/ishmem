# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause
#
# Common CMakeLists.txt to build ishmem, tests, examples

cmake_minimum_required(VERSION 3.21)

set(CMAKE_DISABLE_SOURCE_CHANGES ON)
set(CMAKE_DISABLE_IN_SOURCE_BUILD ON)

set(PROJECT_NAME "ishmem")
set(PROJECT_FULL_NAME "Intel(R) SHMEM")

set(ISHMEM_MAJOR_VERSION "1")
set(ISHMEM_MINOR_VERSION "6")
set(ISHMEM_PATCH_VERSION "1")
set(PROJECT_VERSION "${ISHMEM_MAJOR_VERSION}.${ISHMEM_MINOR_VERSION}.${ISHMEM_PATCH_VERSION}")

project(${PROJECT_NAME} VERSION ${PROJECT_VERSION} LANGUAGES C CXX)

set(ISHMEM_GIT_HASH "unknown")
find_package(Git QUIET)
if (GIT_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/.git")
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        RESULT_VARIABLE ISHMEM_GIT_HASH_RESULT
        OUTPUT_VARIABLE ISHMEM_GIT_HASH_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if (ISHMEM_GIT_HASH_RESULT EQUAL 0 AND NOT ISHMEM_GIT_HASH_OUTPUT STREQUAL "")
        set(ISHMEM_GIT_HASH "${ISHMEM_GIT_HASH_OUTPUT}")
    endif()
endif()

set(COMMON_CMAKE_DIR "${PROJECT_SOURCE_DIR}/cmake")
include(${COMMON_CMAKE_DIR}/utils.cmake)

# -------------------------------------------------------------------
# Configuration Options
option(BUILD_UNIT_TESTS "Build unit tests" FALSE)
option(BUILD_PERF_TESTS "Build performance tests" FALSE)
option(BUILD_EXAMPLES "Build examples" FALSE)
option(BUILD_APPS "Build apps" FALSE)
option(BUILD_FUZZ_TESTS "Build Fuzz Tests" OFF)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" FALSE)
option(ISHMEM4PY_TEST_TORCH "Enable ishmem4py tests requiring PyTorch with XPU support" FALSE)
option(ISHMEM4PY_TEST_STRICT "Require Python and Torch tests and treat skips as failures" FALSE)
if (ISHMEM4PY_TEST_STRICT AND (NOT BUILD_PYTHON_BINDINGS OR NOT ISHMEM4PY_TEST_TORCH))
    message(FATAL_ERROR
        "ISHMEM4PY_TEST_STRICT requires BUILD_PYTHON_BINDINGS=ON and ISHMEM4PY_TEST_TORCH=ON")
endif()
option(BUILD_CMAKE_CONFIG "Build CMake config files" TRUE)
option(ISHMEM_BUILD_DEVICE_BITCODE
    "Build and install libishmem_device.bc (requires llvm-link from the SYCL compiler)" ON)
option(ENABLE_ERROR_CHECKING "Validate API inputs" FALSE)
option(ENABLE_DLMALLOC "Enable dlmalloc for shared heap" TRUE)
option(ENABLE_IBGDA "Enable IBGDA support by default at runtime" FALSE)
option(ENABLE_REDUCED_LINK_ENGINES "Enable reduced link engines (i.e. for single tile devices)" FALSE)
option(ENABLE_AOT_COMPILATION "Enables AOT compilation for GPU kernels" TRUE)
set(ISHMEM_HOST_LINK_TYPE "STATIC" CACHE STRING "Host library link type for tests, examples, and CMake package consumers (STATIC or SHARED)")
set_property(CACHE ISHMEM_HOST_LINK_TYPE PROPERTY STRINGS STATIC SHARED)

# -------------------------------------------------------------------
# IBGDA NIC vendor selection.  The host-side DV/DEVX QP+CQ setup and the
# device-side WQE emission for Mellanox mlx5 and Broadcom bnxt_re are mutually
# exclusive at compile time, so one vendor must be chosen when IBGDA is built.
# Only meaningful with ENABLE_IBGDA; an OFF build compiles no IBGDA code at all.
set(ISHMEM_IBGDA_NIC_VENDOR "MLX5" CACHE STRING "IBGDA NIC vendor: MLX5 or BNXT")
set_property(CACHE ISHMEM_IBGDA_NIC_VENDOR PROPERTY STRINGS MLX5 BNXT)
if (ENABLE_IBGDA)
    string(TOUPPER "${ISHMEM_IBGDA_NIC_VENDOR}" ISHMEM_IBGDA_NIC_VENDOR_UC)
    if (ISHMEM_IBGDA_NIC_VENDOR_UC STREQUAL "MLX5")
        set(ISHMEM_IBGDA_NIC_DEFS ISHMEMI_IBGDA_NIC_MLX5=1 ISHMEMI_IBGDA_NIC_BNXT=0)
    elseif (ISHMEM_IBGDA_NIC_VENDOR_UC STREQUAL "BNXT")
        set(ISHMEM_IBGDA_NIC_DEFS ISHMEMI_IBGDA_NIC_MLX5=0 ISHMEMI_IBGDA_NIC_BNXT=1)
    else()
        message(FATAL_ERROR
            "ISHMEM_IBGDA_NIC_VENDOR must be MLX5 or BNXT, "
            "e.g. -DISHMEM_IBGDA_NIC_VENDOR=BNXT (got: '${ISHMEM_IBGDA_NIC_VENDOR}')")
    endif()
    # Directory scope so host compiles of the library, tests and examples all
    # agree; src/CMakeLists.txt adds the same macros to the device flag list,
    # which is built by hand and does not inherit directory properties.
    add_compile_definitions(${ISHMEM_IBGDA_NIC_DEFS})
endif()

# Other options defined elsewhere
# - SKIP_COMPILER_CHECK - default: FALSE  (cmake/utils.cmake)
# - ENABLE_OPENSHMEM    - default: TRUE   (cmake/utils.cmake)
# - ENABLE_MPI          - default: FALSE  (cmake/utils.cmake)
# - ISHMEM_HOST_ONLY_COMPILE - default: TRUE, FALSE with oneAPI >= 2026.2 (cmake/utils.cmake)
# - LEVEL_ZERO_DIR      - default: unset  (cmake/utils.cmake)

# Set default device type(s) for AOT compilation
if (NOT ISHMEM_AOT_DEVICE_TYPES)
    # xe-hpc: Intel(R) Data Center GPU Max Series
    # xe2: Intel(R) Arc(TM) B-Series GPU Family
    set(ISHMEM_AOT_DEVICE_TYPES "xe-hpc,xe2")
endif()

set(_ISHMEM_VALID_HOST_LINK_TYPES STATIC SHARED)
string(TOUPPER "${ISHMEM_HOST_LINK_TYPE}" ISHMEM_HOST_LINK_TYPE)
set(ISHMEM_HOST_LINK_TYPE "${ISHMEM_HOST_LINK_TYPE}" CACHE STRING
    "Host library link type for tests, examples, and CMake package consumers (STATIC or SHARED)" FORCE)
if (NOT ISHMEM_HOST_LINK_TYPE IN_LIST _ISHMEM_VALID_HOST_LINK_TYPES)
    string(REPLACE ";" ", " _ISHMEM_VALID_HOST_LINK_TYPES_CSV "${_ISHMEM_VALID_HOST_LINK_TYPES}")
    message(FATAL_ERROR
        "Invalid value for ISHMEM_HOST_LINK_TYPE: ${ISHMEM_HOST_LINK_TYPE}\n"
        "Supported values: ${_ISHMEM_VALID_HOST_LINK_TYPES_CSV}")
endif()

# -------------------------------------------------------------------
# Set default install path
if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/_install" CACHE PATH "Default install path" FORCE)
endif()

# -------------------------------------------------------------------
# Setup compiler
setup_compiler_options()

# Set default build type
# Options are: Debug, Release, RelWithDebInfo, and MinSizeRel
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

string(TOLOWER "${CMAKE_BUILD_TYPE}" CMAKE_BUILD_TYPE_CASE_INSENSITIVE)

# -------------------------------------------------------------------
# Setup dependencies and runtimes

setup_dependencies()
setup_runtime_backends()

# -------------------------------------------------------------------
# Show build summary
message(STATUS "\n========== Build summary ==========")
message(STATUS "Installation directory:      ${CMAKE_INSTALL_PREFIX}")
message(STATUS "CXX compiler:                ${CMAKE_CXX_COMPILER}")
message(STATUS "Build type:                  ${CMAKE_BUILD_TYPE_CASE_INSENSITIVE}")
message(STATUS "Build unit tests:            ${BUILD_UNIT_TESTS}")
message(STATUS "Build performance tests:     ${BUILD_PERF_TESTS}")
message(STATUS "Build fuzz tests:            ${BUILD_FUZZ_TESTS}")
message(STATUS "Build examples:              ${BUILD_EXAMPLES}")
message(STATUS "Build apps:                  ${BUILD_APPS}")
message(STATUS "Build Python bindings:       ${BUILD_PYTHON_BINDINGS}")
message(STATUS "ishmem4py Torch tests:       ${ISHMEM4PY_TEST_TORCH}")
message(STATUS "Build CMake configs:         ${BUILD_CMAKE_CONFIG}")
message(STATUS "Host link type:              ${ISHMEM_HOST_LINK_TYPE}")
message(STATUS "Enable input validation:     ${ENABLE_ERROR_CHECKING}")
message(STATUS "Enable dlmalloc:             ${ENABLE_DLMALLOC}")
message(STATUS "Enable IBGDA (default env):  ${ENABLE_IBGDA}")
if (ENABLE_IBGDA)
    message(STATUS "    IBGDA NIC vendor:   ${ISHMEM_IBGDA_NIC_VENDOR_UC}")
endif()
message(STATUS "Enable reduced link engines: ${ENABLE_REDUCED_LINK_ENGINES}")
message(STATUS "Enable AOT compilation:      ${ENABLE_AOT_COMPILATION}")
if (ENABLE_AOT_COMPILATION)
    message(STATUS "    AOT Device type(s): ${ISHMEM_AOT_DEVICE_TYPES}")
endif()
message(STATUS "Enable OpenSHMEM support:    ${ENABLE_OPENSHMEM}")
message(STATUS "Enable MPI support:          ${ENABLE_MPI}")
message(STATUS "Default Runtime:             ${ISHMEM_DEFAULT_RUNTIME_STR}")
message(STATUS "Git hash:                    ${ISHMEM_GIT_HASH}")
message(STATUS "===================================\n")

# -------------------------------------------------------------------
# Set installation options

include(GNUInstallDirs)

set(CMAKE_INSTALL_LIBDIR "lib")
set(ISHMEM_INSTALL_LIB "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
set(ISHMEM_INSTALL_INC "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_INCLUDEDIR}")
set(ISHMEM_INSTALL_DOC "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DOCDIR}")
set(ISHMEM_INSTALL_BIN "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}")
set(ISHMEM_INSTALL_ENV "${CMAKE_INSTALL_PREFIX}/env")
set(ISHMEM_INSTALL_ETC "${CMAKE_INSTALL_PREFIX}/etc")
set(ISHMEM_INSTALL_SHARE "${CMAKE_INSTALL_PREFIX}/share")
set(ISHMEM_INSTALL_LICENSE "${ISHMEM_INSTALL_SHARE}/doc/ishmem/licensing")
set(ISHMEM_INSTALL_TESTS "${CMAKE_INSTALL_PREFIX}/tests")
set(ISHMEM_INSTALL_EXAMPLES "${ISHMEM_INSTALL_SHARE}/doc/ishmem/examples")
set(ISHMEM_INSTALL_MODULE "${ISHMEM_INSTALL_ETC}/modulefiles")
set(ISHMEM_INSTALL_CMAKE "${ISHMEM_INSTALL_LIB}/cmake/ishmem")

# -------------------------------------------------------------------
# Misc project settings

set(ISHMEM_BUILD_ROOT "${CMAKE_CURRENT_BINARY_DIR}")
set(ISHMEM_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/src")

# -------------------------------------------------------------------
# Generate and install files
configure_file(${PROJECT_SOURCE_DIR}/src/ishmem_config.h.in ${CMAKE_CURRENT_BINARY_DIR}/include/ishmem/config.h @ONLY)
configure_file(${PROJECT_SOURCE_DIR}/cmake/ishmem ${CMAKE_CURRENT_BINARY_DIR}/ishmem @ONLY)
configure_file(${PROJECT_SOURCE_DIR}/cmake/vars.sh.in ${CMAKE_CURRENT_BINARY_DIR}/vars.sh @ONLY)
configure_file(${PROJECT_SOURCE_DIR}/pkgconfig/ishmem.pc.in ${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/ishmem.pc @ONLY)
configure_file(${PROJECT_SOURCE_DIR}/pkgconfig/ishmem-shared.pc.in ${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/ishmem-shared.pc @ONLY)

install(PROGRAMS scripts/ishmrun scripts/ishmperf_ab DESTINATION bin)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/ishmem DESTINATION ${ISHMEM_INSTALL_MODULE})
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/vars.sh DESTINATION ${ISHMEM_INSTALL_ENV})
install(FILES ${PROJECT_SOURCE_DIR}/third-party-programs.txt DESTINATION ${ISHMEM_INSTALL_LICENSE})
install(FILES ${PROJECT_SOURCE_DIR}/LICENSE DESTINATION ${ISHMEM_INSTALL_LICENSE} RENAME license.txt)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/ishmem.pc DESTINATION ${ISHMEM_INSTALL_LIB}/pkgconfig)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/pkgconfig/ishmem-shared.pc DESTINATION ${ISHMEM_INSTALL_LIB}/pkgconfig)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/examples/ DESTINATION ${ISHMEM_INSTALL_EXAMPLES}
        FILES_MATCHING PATTERN "*.cpp"
                       PATTERN "build" EXCLUDE)

if (BUILD_CMAKE_CONFIG)
    # Setup default values
    set(ISHMEM_ENABLE_SPIRV_COMPILATION ${ENABLE_AOT_COMPILATION})
    set(ISHMEM_SPIRV_COMPILATION_TARGETS ${ISHMEM_AOT_DEVICE_TYPES})
    set(ISHMEM_SPIRV_SUPPRESS_COMPILATION_OUTPUT ${ENABLE_AOT_COMPILATION})

    # Generate cmake config files
    configure_file("cmake/templates/ISHMEMConfig.cmake.in"
                   "${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/ishmem/ISHMEMConfig.cmake"
                   @ONLY)
    configure_file("cmake/templates/ISHMEMConfigVersion.cmake.in"
                   "${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/ishmem/ISHMEMConfigVersion.cmake"
                   @ONLY)

    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/ishmem/ISHMEMConfig.cmake DESTINATION ${ISHMEM_INSTALL_CMAKE})
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/lib/cmake/ishmem/ISHMEMConfigVersion.cmake DESTINATION ${ISHMEM_INSTALL_CMAKE})
endif()

# -------------------------------------------------------------------
# Include other CMakeLists.txt

add_subdirectory(pmi-simple)
add_subdirectory(src)

# Build options for tests are handled directly in test/CMakeLists.txt
add_subdirectory(test)

if (BUILD_PYTHON_BINDINGS)
    add_subdirectory(ishmem4py)
endif()

if (BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
