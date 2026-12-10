#!/bin/bash

set -e

BASE_DIR=$(dirname $(dirname $(dirname $(dirname $(realpath "${BASH_SOURCE[0]}")))))
REPO_DIR=$(realpath -m ${REPO_DIR:-${BASE_DIR}/repos})
BUILD_DIR=$(realpath -m ${BUILD_DIR:-${BASE_DIR}/build})
INSTALL_DIR=$(realpath -m ${INSTALL_DIR:-${BASE_DIR}/install})

SOS_INSTALL=$(realpath -m ${SOS_INSTALL:-${INSTALL_DIR}/sos})

ISHMEM_SRC=$(realpath -m ${ISHMEM_SRC:-${REPO_DIR}/ishmem})
ISHMEM_BUILD=$(realpath -m ${ISHMEM_BUILD:-${BUILD_DIR}/ishmem})
ISHMEM_INSTALL=$(realpath -m ${ISHMEM_INSTALL:-${INSTALL_DIR}/ishmem})
ENABLE_AOT_COMPILATION=${ENABLE_AOT_COMPILATION:-ON}

# Everything but the library itself is optional. The Coverity scan turns these
# off so that it only reports on the code that ships.
BUILD_APPS=${BUILD_APPS:-ON}
BUILD_EXAMPLES=${BUILD_EXAMPLES:-ON}
BUILD_PERF_TESTS=${BUILD_PERF_TESTS:-ON}
BUILD_UNIT_TESTS=${BUILD_UNIT_TESTS:-ON}

# The Torch/XPU tests need PyTorch at run time in the Python environment selected
# by CMake. CI provisions it with .github/scripts/setup-python-env.sh.
# Set ISHMEM4PY_TEST_TORCH=OFF to omit these tests; the bindings still support
# symmetric tensors through DLPack whenever PyTorch is installed.
BUILD_PYTHON_BINDINGS=${BUILD_PYTHON_BINDINGS:-ON}
ISHMEM4PY_TEST_TORCH=${ISHMEM4PY_TEST_TORCH:-ON}
ISHMEM4PY_TEST_STRICT=${ISHMEM4PY_TEST_STRICT:-OFF}

HOST_LINK_TYPE=${HOST_LINK_TYPE:-SHARED}

# IBGDA is off by default and CI does not build it. Set ENABLE_IBGDA=ON to build
# it; the NIC vendor (MLX5 or BNXT) is only used when IBGDA is enabled.
ENABLE_IBGDA=${ENABLE_IBGDA:-OFF}
ISHMEM_IBGDA_NIC_VENDOR=${ISHMEM_IBGDA_NIC_VENDOR:-MLX5}

# Options are: Debug, Release, RelWithDebInfo, and MinSizeRel
BUILD_TYPE=${BUILD_TYPE:-Release}

# Optional command that the compile step runs under. The Coverity scan uses it
# to wrap the build in cov-build. Deliberately unquoted below so that it splits
# into arguments.
BUILD_WRAPPER=${BUILD_WRAPPER:-}

build_and_install() {
    local name=$1
    echo "::group::${name} build"
    local start_time=$SECONDS
    ${BUILD_WRAPPER} make -j
    echo "::endgroup::"
    echo "    ${name} build elapsed: $((SECONDS - start_time))s"

    echo "::group::${name} install"
    start_time=$SECONDS
    make install
    echo "::endgroup::"
    echo "    ${name} install elapsed: $((SECONDS - start_time))s"
}

build_ishmem() {
    if [ ! -d ${ISHMEM_SRC} ]; then
        echo "ERROR: ishmem source not found at ${ISHMEM_SRC}"
        exit 1
    fi

    if [ ! -d ${SOS_INSTALL} ]; then
        echo "ERROR: SOS installation not found at ${SOS_INSTALL}"
        echo "Please build SOS first using build-sos.sh"
        exit 1
    fi

    mkdir -p ${ISHMEM_BUILD}
    cd ${ISHMEM_BUILD}

    echo "::group::iSHMEM configure"
    local start_time=$SECONDS
    cmake ${ISHMEM_SRC} \
        -DCMAKE_INSTALL_PREFIX=${ISHMEM_INSTALL} \
        -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
        -DCMAKE_C_COMPILER=icx \
        -DCMAKE_CXX_COMPILER=icpx \
        -DENABLE_MPI=ON \
        -DENABLE_AOT_COMPILATION=${ENABLE_AOT_COMPILATION} \
        -DCTEST_LAUNCHER=mpi \
        -DENABLE_OPENSHMEM=ON \
        -DSHMEM_DIR=${SOS_INSTALL} \
        -DCTEST_LAUNCHER=mpi \
        -DBUILD_APPS=${BUILD_APPS} \
        -DBUILD_EXAMPLES=${BUILD_EXAMPLES} \
        -DBUILD_PERF_TESTS=${BUILD_PERF_TESTS} \
        -DBUILD_UNIT_TESTS=${BUILD_UNIT_TESTS} \
        -DBUILD_PYTHON_BINDINGS=${BUILD_PYTHON_BINDINGS} \
        -DISHMEM4PY_TEST_TORCH=${ISHMEM4PY_TEST_TORCH} \
        -DISHMEM4PY_TEST_STRICT=${ISHMEM4PY_TEST_STRICT} \
        -DISHMEM_HOST_LINK_TYPE=${HOST_LINK_TYPE} \
        -DENABLE_IBGDA=${ENABLE_IBGDA} \
        -DISHMEM_IBGDA_NIC_VENDOR=${ISHMEM_IBGDA_NIC_VENDOR}
    echo "::endgroup::"
    echo "    iSHMEM configure elapsed: $((SECONDS - start_time))s"

    build_and_install iSHMEM
}

build_ishmem
