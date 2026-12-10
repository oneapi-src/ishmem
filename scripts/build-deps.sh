#!/bin/bash

set -e

# layout is
#
# repos  (REPO_DIR)
#   ishmem
#     scripts/build-deps.sh
#   ofi
#   sos
# build  (BUILD_DIR)
#   ishmem
#   ofi
#   sos
# install (INSTALL_DIR)
#   ishmem
#   ofi
#   sos

BASE_DIR=$(dirname $(dirname $(dirname $(dirname $(realpath $0)))))
REPO_DIR=$(realpath -m ${REPO_DIR:-${BASE_DIR}/repos})
BUILD_DIR=$(realpath -m ${BUILD_DIR:-${BASE_DIR}/build})
INSTALL_DIR=$(realpath -m ${INSTALL_DIR:-${BASE_DIR}/install})

OFI_SRC=$(realpath -m ${OFI_SRC:-${REPO_DIR}/ofi})
OFI_BUILD=$(realpath -m ${OFI_BUILD:-${BUILD_DIR}/ofi})
OFI_INSTALL=$(realpath -m ${OFI_INSTALL:-${INSTALL_DIR}/ofi})

SOS_SRC=$(realpath -m ${SOS_SRC:-${REPO_DIR}/sos})
SOS_BUILD=$(realpath -m ${SOS_BUILD:-${BUILD_DIR}/sos})
SOS_INSTALL=$(realpath -m ${SOS_INSTALL:-${INSTALL_DIR}/sos})

SOS_COMPILERS=${SOS_COMPILERS:-"CXX=mpicxx CC=mpicc"}
OFI_COMPILERS=${OFI_COMPILERS:-"CXX=icpx CC=icx"}

# Options are: Debug, Release, RelWithDebInfo
BUILD_TYPE=${BUILD_TYPE:-Release}

SOS_CONFIGURE_FLAGS=""
SOS_CFLAGS=""
case ${BUILD_TYPE} in
Debug)
    # SOS_CONFIGURE_FLAGS="--enable-debug --enable-error-checking"
    SOS_CONFIGURE_FLAGS="--enable-debug"
    SOS_CFLAGS="-g -O0"
    ;;
RelWithDebInfo)
    SOS_CFLAGS="-g -O2"
    ;;
Release)
    ;;
*)
    echo "ERROR: unknown BUILD_TYPE '${BUILD_TYPE}'"
    echo "Options are: Debug, Release, RelWithDebInfo"
    exit 1
    ;;
esac

# CFLAGS must be one word when it reaches configure, so it cannot go in the
# unquoted SOS_CONFIGURE_FLAGS. Left empty for Release so that configure keeps
# its own default optimization flags.
SOS_CFLAGS_ARG=()
if [ -n "${SOS_CFLAGS}" ]; then
    SOS_CFLAGS_ARG=(CFLAGS="${SOS_CFLAGS}")
fi

autogen() {
    if [ -f configure ]; then
        echo "configure exists, skipping autogen.sh"
    else
        ./autogen.sh
    fi
}

build_and_install() {
    local name=$1
    echo "::group::${name} build"
    local start_time=$SECONDS
    make -j
    echo "::endgroup::"
    echo "    ${name} build elapsed: $((SECONDS - start_time))s"

    echo "::group::${name} install"
    start_time=$SECONDS
    make install
    echo "::endgroup::"
    echo "    ${name} install elapsed: $((SECONDS - start_time))s"
}

build_ofi() {
    if [ ! -d ${OFI_SRC} ]; then
        echo "ERROR: OFI source not found at ${OFI_SRC}"
        exit 1
    fi

    echo "::group::OFI configure"
    local start_time=$SECONDS
    cd ${OFI_SRC}
    autogen

    mkdir -p ${OFI_BUILD}
    cd ${OFI_BUILD}

    ${OFI_SRC}/configure \
        --prefix=${OFI_INSTALL} \
        --with-dlopen=no \
        --disable-psm2 \
        ${OFI_COMPILERS}
    echo "::endgroup::"
    echo "    OFI configure elapsed: $((SECONDS - start_time))s"

    build_and_install OFI
}

build_sos() {
    if [ ! -d ${SOS_SRC} ]; then
        echo "ERROR: SOS source not found at ${SOS_SRC}"
        exit 1
    fi

    echo "::group::SOS configure"
    local start_time=$SECONDS
    cd ${SOS_SRC}
    autogen

    mkdir -p ${SOS_BUILD}
    cd ${SOS_BUILD}

    ${SOS_SRC}/configure \
        --prefix=${SOS_INSTALL} \
        ${SOS_CONFIGURE_FLAGS} \
        --with-ofi=${OFI_INSTALL} \
        --disable-fortran \
        --disable-libtool-wrapper \
        --enable-hard-polling \
        --enable-mr-endpoint \
        --enable-ofi-hmem \
        --enable-ofi-mr=basic \
        --enable-pmi-mpi \
        ${SOS_COMPILERS} \
        "${SOS_CFLAGS_ARG[@]}"
    echo "::endgroup::"
    echo "    SOS configure elapsed: $((SECONDS - start_time))s"

    build_and_install SOS
}

build_ofi
build_sos
