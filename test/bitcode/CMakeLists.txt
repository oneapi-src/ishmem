# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.20)
project(ishmem_bitcode_test LANGUAGES CXX)
find_package(ISHMEM CONFIG REQUIRED)
if (NOT ISHMEM_DEVICE_BITCODE_LIBRARY)
    message(FATAL_ERROR
        "The installed ISHMEM has no device bitcode library. "
        "Rebuild and install ISHMEM with -DISHMEM_BUILD_DEVICE_BITCODE=ON.")
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
enable_testing()

# Deliberately do not link ISHMEM::DEVICE: all device definitions must come
# from the installed bitcode module. A bundle gives the SYCL driver its normal
# device-input format; JIT consumers read the .bc directly instead.
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-prog-name=clang-offload-bundler
    OUTPUT_VARIABLE bundler OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -dumpmachine
    OUTPUT_VARIABLE host_triple OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/empty.cpp CONTENT "")
add_library(empty OBJECT ${CMAKE_CURRENT_BINARY_DIR}/empty.cpp)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/device.o
    COMMAND ${bundler} -type=o
        -targets=sycl-spir64-unknown-unknown,host-${host_triple}
        -input=${ISHMEM_DEVICE_BITCODE_LIBRARY} -input=$<TARGET_OBJECTS:empty>
        -output=${CMAKE_CURRENT_BINARY_DIR}/device.o
    DEPENDS empty ${ISHMEM_DEVICE_BITCODE_LIBRARY} VERBATIM)
add_executable(device_library device_library.cpp ${CMAKE_CURRENT_BINARY_DIR}/device.o)
target_compile_features(device_library PRIVATE cxx_std_20)
target_compile_options(device_library PRIVATE -fsycl)
target_link_options(device_library PRIVATE -fsycl)
if(ISHMEM_HOST_LINK_TYPE STREQUAL "SHARED")
    target_link_libraries(device_library PRIVATE ISHMEM::HOST_SHARED)
else()
    target_link_libraries(device_library PRIVATE ISHMEM::HOST ${ISHMEM_EXTRA_LINK_LIBRARIES})
endif()
add_test(NAME bitcode-device-library-2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:device_library> ${MPIEXEC_POSTFLAGS})
set_tests_properties(bitcode-device-library-2 PROPERTIES RUN_SERIAL TRUE TIMEOUT 120)
