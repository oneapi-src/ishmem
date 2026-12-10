# Intel® SHMEM <!-- omit in toc --> <img align="right" width="100" height="100" src="https://spec.oneapi.io/oneapi-logo-white-scaled.jpg">

[Installation](#installation)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Usage](#usage)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Release Notes](RELEASE_NOTES.md)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[Documentation](https://oneapi-src.github.io/ishmem/intro.html)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[How to Contribute](CONTRIBUTING.md)&nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp;[License](LICENSE)

Intel® SHMEM provides an efficient implementation of GPU-initiated communication on systems with Intel GPUs.

## Table of Contents <!-- omit in toc -->

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
  - [Launching Example Application](#launching-example-application)
- [Additional Resources](#additional-resources)
  - [OpenSHMEM Specification](#openshmem-spec)
  - [Specification](#ishmem-spec)

## Prerequisites

- Linux OS
- Intel® oneAPI DPC++/C++ Compiler 2026.0 or higher.
- C++20 with SYCL to build Intel® SHMEM; applications can still use C++17.

### SYCL support <!-- omit in toc -->
Intel® oneAPI DPC++/C++ Compiler with Level Zero support.


## Installation

### Building Level Zero
For detailed information on Level Zero, refer to the [Intel® Graphics Compute Runtime for oneAPI Level Zero and OpenCL™ Driver repository](https://github.com/intel/compute-runtime/releases) or to the [installation guide](https://dgpu-docs.intel.com/installation-guides/index.html) for Intel® oneAPI Toolkit users.

To install, download the oneAPI Level Zero from the repository.

```
git clone https://github.com/oneapi-src/level-zero.git
```

Build Level Zero following instructions below.

```
cd level-zero
mkdir build
cd build
cmake -DCMAKE_INSTALL_PREFIX=<level_zero_dir> ..
make -j
make install
```
### The Host Backend Library
Intel® SHMEM requires a host OpenSHMEM or MPI backend to be used for scale-out communication. In particular, the OpenSHMEM backend relies on a collection of extension APIs (`shmemx_heap_create`, `shmemx_heap_preinit`, and `shmemx_heap_postinit`) to coordinate the Intel® SHMEM and OpenSHMEM heaps. We recommend [Sandia OpenSHMEM v1.5.3](https://github.com/Sandia-OpenSHMEM/SOS/releases/tag/v1.5.3) or newer for this purpose. See the [Building Sandia OpenSHMEM (SOS)](#building-sandia-openshmem-sos) section below for more details.

We recommend the Intel® MPI Library as the MPI backend option for the current version of Intel® SHMEM. See the [Building Intel® SHMEM](#building-intel-shmem) section below for more details.

### Building Sandia OpenSHMEM (SOS)
Download the SOS repo to be configured as a backend for Intel® SHMEM.

```
git clone -b v1.5.3 --recurse-submodules https://github.com/Sandia-OpenSHMEM/SOS.git SOS
```

Build SOS following instructions below. `FI_HMEM` support in the provider is required for use with Intel® SHMEM. To enable `FI_HMEM` with a supported provider, we recommend a specific set of config flags. Below are two examples for configuring and building SOS with two providers supporting `FI_HMEM`. To configure SOS with the `verbs;ofi_rxm` provider, use the following instructions:

```
cd SOS
./autogen.sh
CC=icx CXX=icpx ./configure --prefix=<shmem_dir> --with-ofi=<ofi_installation> --enable-pmi-simple --enable-ofi-mr=basic --disable-ofi-inject --enable-ofi-hmem --disable-bounce-buffers --enable-hard-polling
make -j
make install
```
To configure SOS with the HPE Slingshot provider `cxi` and `libfabric/2.3.1` or later, please use the following instructions:
```
cd SOS
./autogen.sh
CC=mpicc CXX=mpicxx ./configure --prefix=<shmem_dir> --with-ofi=/opt/cray/libfabric/2.3.1 --disable-fortran --disable-libtool-wrapper --enable-ofi-mr=basic --enable-mr-endpoint --enable-ofi-manual-progress --enable-ofi-hmem --enable-pmi-mpi
make -j
make install
```
To configure SOS with the `psm3` provider, please use the following instructions:
```
cd SOS
./autogen.sh
CC=icx CXX=icpx ./configure --prefix=<shmem_dir> --with-ofi=<ofi_installation> --enable-pmi-simple --enable-manual-progress --enable-ofi-hmem --disable-bounce-buffers --enable-ofi-mr=basic --enable-mr-endpoint
make -j
make install
```

Please choose an appropriate PMI configure flag based on the available PMI client library in the system. Please check for further instructions on [SOS Wiki pages](https://github.com/Sandia-OpenSHMEM/SOS/wiki). Optionally, users may also choose to add `--disable-fortran` since fortran interfaces will not be used.

### Building Intel® SHMEM
Check that the SOS build process has successfully created a `<shmem_dir>` directory with `include` and `lib` as subdirectories. Please find `shmem.h` and `shmemx.h` in `include`.

Build Intel® SHMEM with an OpenSHMEM backend using the following instructions:

```
cd ishmem
mkdir build
cd build
cmake .. -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DENABLE_OPENSHMEM=ON -DSHMEM_DIR=<shmem_dir> -DCMAKE_INSTALL_PREFIX=<ishmem_install_dir>
make -j
```
Alternatively, Intel® SHMEM can be built by enabling an Intel® MPI Library backend.
Here is information on how to [Get Started with Intel® MPI Library on Linux](https://www.intel.com/content/www/us/en/docs/mpi-library/get-started-guide-linux/2021-11/overview.html).

```
cmake .. -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DENABLE_MPI=ON -DMPI_DIR=<impi_dir> -DCMAKE_INSTALL_PREFIX=<ishmem_install_dir>
```
where `<impi_dir>` is the path to the Intel® MPI Library installation.

Enabling both the OpenSHMEM and MPI backends is also supported. You may specify the default runtime at configure time with `-DISHMEM_DEFAULT_RUNTIME=<backend>` where `<backend>` is `MPI` or `OPENSHMEM` (case-insensitive). Furthermore, the desired backend can be selected at runtime via the environment variable `ISHMEM_RUNTIME=<backend>` where is `MPI` or `OPENSHMEM` (case-insensitive). If a default runtime is not specified, it will be automatically selected from the enabled backends in the following order: `OPENSHMEM` then `MPI`.

#### Build Variables

The commands above use only a few of the available CMake variables. These are the ones most often needed:

| Variable | Purpose |
| --- | --- |
| `LEVEL_ZERO_DIR` | Level Zero install prefix — the `<level_zero_dir>` from [Building Level Zero](#building-level-zero). Only needed when `level-zero.pc` is not already on the default `pkg-config` path. |
| `SHMEM_DIR` | OpenSHMEM (SOS) install prefix. Required with `ENABLE_OPENSHMEM=ON`. |
| `MPI_DIR` | MPI install prefix. Optional when `I_MPI_ROOT` is already set, as `setvars.sh` does; CMake warns when the two disagree. |
| `ISHMEM_DEFAULT_RUNTIME` | `MPI` or `OPENSHMEM`, when both backends are enabled. |
| `BUILD_PYTHON_BINDINGS` | Build the `ishmem4py` Python bindings. Defaults to `OFF`; see [ishmem4py](ishmem4py/README.md). |
| `ENABLE_IBGDA` | Build InfiniBand GPU Direct Async (IBGDA) support, in which the GPU sends operations to remote PEs through the NIC without the host proxy; see the [IBGDA guide](docs/ibgda/IBGDA_ENV_SETUP_AND_PERF_TUNING.md). |
| `ISHMEM_IBGDA_NIC_VENDOR` | NIC vendor of an IBGDA build: `MLX5` or `BNXT`. |

All CMake options, with their defaults, are listed in [CMake Build Options](docs/programming-guide/building_ishmem.rst#cmake-build-options), and the environment variables in [Environment Variables](docs/programming-guide/library_constants.rst#environment-variables).

Level Zero is located through `pkg-config`, so no variable is needed when the driver's
development package has registered `level-zero.pc` in a standard prefix. When it lives
elsewhere, set `LEVEL_ZERO_DIR=<prefix>` (searched as `<prefix>/lib64/pkgconfig`) or add
that directory to `PKG_CONFIG_PATH`. Two details make this harder to diagnose than it
should be: the failure is `No package 'level-zero' found`, which names no variable to
set, and `LEVEL_ZERO_DIR` is ignored without error when the path does not exist — so
check it for typos if the message persists.

The Python bindings are not built by default and are not part of `make install`. See
[`ishmem4py/README.md`](ishmem4py/README.md) for the API and
[`ishmem4py/python/README.md`](ishmem4py/python/README.md) for installation, the
`ishmem4py`-specific CMake variables, and the runtime environment.

## Usage

### Launching Example Application

Validate that Intel® SHMEM was built correctly by running an example program.
Intel® SHMEM installs `libishmem_host.a`, `libishmem_host.so`, and
`libishmem_device.a`. Application builds use the static host archive by default
and always use the static device archive. CMake consumers may select the shared
host library with `-DISHMEM_HOST_LINK_TYPE=SHARED`, and pkg-config consumers may
use `ishmem-shared.pc`.

1. Add the path for the backend library to the environment, for example:

```
export LD_LIBRARY_PATH=<shmem_dir>/lib:$LD_LIBRARY_PATH
source <impi_dir>/env/vars.sh
```

2. Run the example program or test on an allocated node using a process launcher:

```
ISHMEM_RUNTIME=<backend> mpiexec.hydra -n 2 -hosts <allocated_node_id> ./scripts/ishmrun ./test/unit/int_get_device
```

To build source-tree tests or examples with the shared host library, configure
with:

```
cmake .. -DISHMEM_HOST_LINK_TYPE=SHARED
```

For launcher-independent execution (for example, manual launch or ``torchrun``-style launchers),
use UID-based initialization via ``ishmemx_attr_t.use_uid``. The
``examples/7_uid.cpp`` sample demonstrates this mode.

Example manual launch:

```
export WORLD_SIZE=4
export MASTER_ADDR=localhost
export ISHMEM_RUNTIME=MPI
RANK=0 ./build/examples/7_uid &
RANK=1 ./build/examples/7_uid &
RANK=2 ./build/examples/7_uid &
RANK=3 ./build/examples/7_uid &
wait
```

MPCP uses ``I_MPI_MPCP_SERVER_PORT`` if provided, otherwise it defaults to
``35555``. If ``MASTER_PORT`` is set, it must be different from
``I_MPI_MPCP_SERVER_PORT``.

To enable launcher independent execution for the OpenSHMEM backend, Intel® SHMEM
launches an embedded PMI server on rank 0. The OpenSHMEM ranks must know how to
locate the PMI server. By default, it will work with a torchrun launcher. We
also allow explicit control:

The PMI server listens to a socket at address (listed in priority
order):
* ``I_SHMEM_PMI_SERVER_NAME:I_SHMEM_PMI_SERVER_PORT``
* ``PMI_PORT``
* ``MASTER_ADDR:I_SHMEM_PMI_SERVER_PORT``
* ``MASTER_ADDR:35555``
* ``localhost:35555``

``torchrun`` runs its own server on rank 0 that is accessed with
``MASTER_ADDR:MASTER_PORT``. The PMI server must connect via a different port.

- *Note:* Current supported launchers include: MPI process launchers (i.e. `mpiexec`, `mpiexec.hydra`, `mpirun`, etc.), Slurm (i.e. `srun`, `salloc`, etc.), and PBS (i.e. `qsub`).

- *Note:* Intel® SHMEM execution model requires applications to use a 1:1 mapping between PEs and GPU devices. The default `ishmrun` launcher maintains that mapping by restricting each PE to a single visible GPU device. When multiple GPUs remain visible to a PE, GPU 0 is selected by default. Users may set `ishmemx_attr_t.device_idx` explicitly before calling `ishmemx_init_attr` to select a specific one.
  - For further details on launcher-based device selection, please see [the ONEAPI_DEVICE_SELECTOR](https://github.com/intel/llvm/blob/sycl/sycl/doc/EnvironmentVariables.md#oneapi_device_selector).
  - To choose the devices instead, set `ISHMRUN_GPUS` to the `ZE_AFFINITY_MASK` value of each local rank, and optionally `ISHMRUN_NICS` to the NIC (`ISHMEM_IB_DEV`) paired with it, both comma separated and indexed by the local rank id. For example, with IBGDA, pairing each GPU with its affine NIC:
    ```
    ISHMRUN_GPUS=0,2 ISHMRUN_NICS=mlx5_0,mlx5_2 ISHMEM_IB_ENABLE_IBGDA=1 mpiexec.hydra -n 2 ./scripts/ishmrun ./test/unit/int_get_device
    ```
  - With GPU binding on (the default), `ishmrun` discards any `ZE_AFFINITY_MASK`, `ONEAPI_DEVICE_SELECTOR` and `SYCL_DEVICE_FILTER` from the environment, then sets `ZE_AFFINITY_MASK` for each rank (from `ISHMRUN_GPUS` if set, automatically otherwise) and `ONEAPI_DEVICE_SELECTOR=level_zero:0`. A `ZE_AFFINITY_MASK` you set yourself is therefore ignored; use `ISHMRUN_GPUS` instead. To keep your own `ZE_AFFINITY_MASK`, run with `--disable-gpu-bind` (or `--disable-bind`): `ishmrun` then leaves it unchanged, applies the same value to every rank, and ignores `ISHMRUN_GPUS` and `ISHMRUN_NICS`.
  - `ISHMRUN_GPUS` entries use the `ZE_AFFINITY_MASK` syntax (`<gpu>` or `<gpu>.<tile>`), with GPUs numbered in PCI order (`ishmrun` sets `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1` unless it is already set). `ISHMRUN_NICS` without `ISHMRUN_GPUS` keeps the automatic GPU choice, so the NIC given for a rank may not be the one affine to its GPU.

3. Validate the application ran successfully; example output:

```
Selected device: Intel(R) Data Center GPU Max 1550
Selected vendor: Intel(R) Corporation
Selected device: Intel(R) Data Center GPU Max 1550
Selected vendor: Intel(R) Corporation
No errors
No errors
```

### Launching Example Application w/ CTest

`ctest` can be used to run Intel® SHMEM tests that are generated at compile-time. To see a list of tests available via `ctest`, run:

```
ctest -N
```

To launch a single test, execute:

```
ctest -R <test_name>
```

Alternatively, all the tests in a directory (such as `test/unit/`) can be run with the following command:

```
ctest --test-dir <directory_name>
```

By default, a passed or failed test can be detected by the output:
```
    Start 69: sync-2-gpu
1/1 Test #69: sync-2-gpu .......................   Passed    2.29 sec

100% tests passed, 0 tests failed out of 1
```

To have a test's output printed to the console, add either the `--verbose` or `--output-on-failure` flag to the `ctest` command

### Performance A/B Mode for IBGDA-like Path

When performance tests are enabled (`-DBUILD_PERF_TESTS=ON`), you can generate
baseline and IBGDA-like variants of each test using CMake cache options:

- `ISHMEM_IBGDA_PERF_MODE=OFF|ON|AB`
  - `OFF` keeps the current behavior (default)
  - `ON` generates only IBGDA-like variants
  - `AB` generates paired baseline and IBGDA-like variants
- `ISHMEM_IBGDA_PERF_BATCH=<N>` sets `ISHMEM_IBGDA_PROXY_BATCH`
- `ISHMEM_IBGDA_PERF_STRICT=0|1` sets `ISHMEM_IBGDA_STRICT`

Example (AB mode with batch 16):

```
cmake -S test -B build/test -DBUILD_PERF_TESTS=ON -DISHMEM_IBGDA_PERF_MODE=AB -DISHMEM_IBGDA_PERF_BATCH=16
cmake --build build/test --target put_bw
ctest --test-dir build/test/performance -R put_bw --output-on-failure
```

In AB mode, generated tests are suffixed with `-baseline` and `-ibgda`.

For a one-command workflow, use:

```bash
./scripts/ishmperf_ab -R put_bw -b 16 -p 2
```

This script configures AB mode, runs matched baseline/ibgda tests, and writes:

- `raw_results.csv` with tagged raw CSV records
- `compare_results.csv` with joined baseline vs ibgda bandwidth/latency speedups

### Available Scheduler Wrappers for Jobs Run via CTest
The following values may be assigned to `CTEST_LAUNCHER` at configure-time (ex. `-DCTEST_LAUNCHER=mpi`) to set which scheduler will be used to run tests launched through a call to `ctest`:
 - srun (default)
   - Launches CTest jobs on a single node using Slurm's `srun`.
 - mpi
   - Uses `mpirun` to launch CTest jobs with the appropriate number of processes.
 - qsub
   - Launches CTest jobs on a single node using `qsub`. If this option is being used on a system where a reservation must be made (i.e. via `pbsresnode`) prior to running a test, assign the `JOB_QUEUE` environment variable to the queue associated with your reservation:
   ```
   export JOB_QUEUE=<queue>
   ```
### Hardware-specific Environment Settings
The following environment settings are either **required** or *recommended* when running Intel® SHMEM on the specified hardware. For GPU-specific environment settings, the launch script `ishmrun` will automatically detect and set the appropriate environment. For interconnect-specific environment settings, it is up to the user to ensure the appropriate environment is set:

- HPE Slingshot Interconnect
  - `FI_CXI_OPTIMIZED_MRS=0` is **required** when running with an OpenSHMEM backend.
  - `FI_CXI_DEFAULT_CQ_SIZE=131072` is *recommended* for all backends.
- Mellanox ConnectX® Interconnects
  - `MLX5_SCATTER_TO_CQE=0` is **required** when running with an OpenSHMEM backend.
- Intel® Data Center GPU Max Series
  - `EnableImplicitScaling=0` is **required**. *Note:* you will also need to ensure `NEOReadDebugKeys=1` in case it is not already set.
- Intel® Arc™ B-Series GPUs
  - `RenderCompressedBuffersEnabled=0` is **required**. *Note:* you will also need to ensure `NEOReadDebugKeys=1` in case it is not already set.
- IBGDA (`ISHMEM_IB_ENABLE_IBGDA=1`)
  - `ISHMEM_ENABLE_GPU_IPC=0` is **required**: the NIC's atomics are not atomic with GPU atomics over IPC, so IBGDA and GPU IPC are not used together. `ishmrun` sets it when `ISHMEM_IB_ENABLE_IBGDA` is enabled.
  - `OverrideL1CachePolicyInSurfaceStateAndStateless` must **not** be set: it keeps GPU writes from reaching the memory the NIC reads, and IBGDA runs hang. `ishmrun` unsets it when `ISHMEM_IB_ENABLE_IBGDA` is enabled.
  - When `ISHMEM_IB_ENABLE_IBGDA` is enabled, `ishmrun` also sets the following defaults, unless they are already set: `ISHMEM_IBGDA_DIRECT_DOORBELL=1`, `ISHMEM_IBGDA_QPS_PER_PE=1`, `ISHMEM_IBGDA_DB_BATCH_SIZE=1`, `ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP=0`, and `ISHMEM_SYMMETRIC_SIZE=268435456`.
  - `ishmrun` does not set `I_MPI_FABRICS`. With Intel® MPI Library, `I_MPI_FABRICS=shm` is *recommended* for single-node IBGDA runs; runs spanning multiple nodes need a fabric that reaches the other nodes, e.g. `shm:ofi`. See [IBGDA Environment Setup and Performance Tuning](docs/ibgda/IBGDA_ENV_SETUP_AND_PERF_TUNING.md).

## Additional Resources

### OpenSHMEM Specification

- [OpenSHMEM](http://openshmem.org/site/)
- [Specification](http://openshmem.org/site/sites/default/site_files/OpenSHMEM-1.5.pdf)

### Intel® SHMEM Specification

- [Intel® SHMEM Specification](https://oneapi-src.github.io/ishmem/intro.html)
