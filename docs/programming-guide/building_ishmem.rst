.. _building_ishmem:

=====================
Building Intel® SHMEM
=====================

To download Intel® SHMEM, either clone the repository::

    git clone https://github.com/oneapi-src/ishmem.git

or download a release tarball from: https://github.com/oneapi-src/ishmem/releases.

The ``README.md`` file describes how to build the dependencies of Intel® SHMEM.

The :ref:`CMake Build Options<cmake_options>` section lists all the available
CMake build options for customizing Intel® SHMEM.

Level Zero is a build-time requirement, located through ``pkg-config``. Set
``LEVEL_ZERO_DIR`` or ``PKG_CONFIG_PATH`` when it is installed outside a standard
prefix; see ``README.md`` for details.

Intel® SHMEM requires enabling at least one host back-end, either:

#. a suitable OpenSHMEM v1.5 library
#. Intel® MPI Library (Message Passing Interface)

.. #. PMI (Process Manager Interface)

These options are covered in sections :ref:`Enabling
OpenSHMEM<enabling_openshmem>` and :ref:`Enabling MPI<enabling_mpi>`,
respectively.

.. and :ref:`Enabling PMI<enabling_pmi>`, respectively.

.. _enabling_openshmem:

^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Enabling the OpenSHMEM back-end
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

As of version |release|, Intel® SHMEM supports the Sandia OpenSHMEM library:

- |sos_url| - please use the ``v1.5.3`` release.

The OpenSHMEM back-end is disabled by default; enable it with the
``ENABLE_OPENSHMEM`` CMake option. The installation path is discovered via
``pkg-config``. This can be specified either by adding OpenSHMEM to the
``PKG_CONFIG_PATH`` environment variable, or by using the ``SHMEM_DIR``
CMake option. For example::

    CC=icx CXX=icpx cmake .. -DENABLE_OPENSHMEM=ON -DSHMEM_DIR=<shmem_dir> -DCMAKE_INSTALL_PREFIX=<ishmem_install_dir>

where ``<shmem_dir>`` is the path to the Sandia OpenSHMEM installation
directory, and ``<ishmem_install_dir>`` is the path to the desired Intel®
SHMEM installation directory.

After successfully running the ``cmake`` command, run ``make`` to build the
library and ``make install`` to install the library to
``<ishmem_install_dir>``.

.. |sos_url| raw:: html

   <a href="https://github.com/Sandia-OpenSHMEM/SOS.git" target="_blank">Sandia OpenSHMEM</a>

.. _enabling_mpi:

^^^^^^^^^^^^^^^^^^^^^^^^^
Enabling the MPI back-end
^^^^^^^^^^^^^^^^^^^^^^^^^

As of version |release|, Intel® SHMEM supports the following MPI libraries:

- |impi_url| - please use the ``2021.18.0`` release or newer.

.. note:: UID-based launcher-independent initialization
    (``ishmemx_attr_t.use_uid = true``) requires the ``2021.18`` release or newer.

.. |impi_url| raw:: html

   <a href="https://www.intel.com/content/www/us/en/developer/tools/oneapi/mpi-library-download.html" target="_blank">Intel® MPI Library</a>

The MPI installation path is discovered via CMake's ``find_package``. Depending on the
CMake version, it is typically not necessary to include any extra CMake options. However,
``MPI_DIR`` may be provided to hint at the MPI installation path. For example, to enable
the MPI back-end only::

    CC=icx CXX=icpx cmake .. -DENABLE_MPI=ON -DMPI_DIR=<impi_install_dir> -DCMAKE_INSTALL_PREFIX=<ishmem_install_dir>

where ``<impi_install_dir>`` is the path to the Intel® MPI Library installation.

After successfully running the ``cmake`` command, run ``make`` to build the
library and ``make install`` to install the library to
``<ishmem_install_dir>``.

Note that enabling *both* the OpenSHMEM and MPI back-ends is also supported.
In this case, the desired backend can be selected via the environment variable,
``ISHMEM_RUNTIME``, which can be set to either "OpenSHMEM" or "MPI". For
example building with both runtimes enabled::

    CC=icx CXX=icpx cmake .. -DENABLE_OPENSHMEM=ON -DSHMEM_DIR=<shmem_dir> -DENABLE_MPI=ON -DMPI_DIR=<impi_install_dir>

And running with either ``ISHMEM_RUNTIME=OPENSHMEM`` or ``ISHMEM_RUNTIME=MPI``.
The back-end used when ``ISHMEM_RUNTIME`` is not set is chosen at build time with
``ISHMEM_DEFAULT_RUNTIME`` (see :ref:`CMake Build Options<cmake_options>`).

.. TODO: add "PMI" as a possible ISHMEM_RUNTIME option above
.. .. _enabling_pmi:
..
.. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. Enabling the PMI back-end (experimental)
.. ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
..
.. The Process Management Interface (PMI) is planned to be supported as an Intel®
.. SHMEM back-end in a future release.

.. _enabling_ibgda:

^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Enabling InfiniBand GPU Direct Async (IBGDA)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

IBGDA lets the GPU post RDMA operations to remote PEs directly to the network
interface card (NIC), instead of forwarding them to the host proxy thread. It is
built with the ``ENABLE_IBGDA`` CMake option, for one NIC vendor per build,
selected with ``ISHMEM_IBGDA_NIC_VENDOR``: ``MLX5`` (NVIDIA Mellanox ConnectX, the
default) or ``BNXT`` (Broadcom). For example, with the MPI back-end::

    CC=icx CXX=icpx cmake .. -DENABLE_MPI=ON -DENABLE_IBGDA=ON -DISHMEM_IBGDA_NIC_VENDOR=MLX5 -DCMAKE_INSTALL_PREFIX=<ishmem_install_dir>

A build with ``ENABLE_IBGDA=ON`` turns IBGDA on at run time by default (see
``ISHMEM_IB_ENABLE_IBGDA`` in :ref:`Environment Variables<env_vars>`, which also
lists the other IBGDA variables). IBGDA turns GPU IPC off, so traffic to other
PEs on the same node also goes through the NIC (see ``ISHMEM_ENABLE_GPU_IPC``). A
build without it contains no IBGDA code, and the IBGDA variables have no effect. If the hwloc library is found through
``pkg-config``, IBGDA uses it to pick the NIC closest to each GPU; otherwise the
NIC is chosen from NUMA and sysfs information. No CMake option controls this.

The IBGDA guide, ``docs/ibgda/IBGDA_ENV_SETUP_AND_PERF_TUNING.md``, describes the
system setup (NIC drivers and firmware, kernel modules) and performance tuning.

.. _cmake_options:

^^^^^^^^^^^^^^^^^^^
CMake Build Options
^^^^^^^^^^^^^^^^^^^

+---------------------------------+--------------------------------------------------------------+--------------+
| **CMake Variable**              | Description                                                  | Default      |
+=================================+==============================================================+==============+
| ``ENABLE_OPENSHMEM``            | Enable the OpenSHMEM back-end                                | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_MPI``                  | Enable the MPI back-end                                      | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_DEFAULT_RUNTIME``      | Back-end used when ``ISHMEM_RUNTIME`` is not set:            | see [#rt]_   |
|                                 | ``OPENSHMEM`` or ``MPI``                                     |              |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_IBGDA``                | Build IBGDA support, and turn it on at run time by default   | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_IBGDA_NIC_VENDOR``     | IBGDA NIC vendor: ``MLX5`` or ``BNXT`` (with                 | MLX5         |
|                                 | ``ENABLE_IBGDA`` only)                                       |              |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEMI_IBGDA_BNXT_NOINLINE`` | Keep the Broadcom (``BNXT``) send and completion queue       | OFF          |
|                                 | helpers out of line, to lower register pressure in large     |              |
|                                 | fused kernels that otherwise hang                            |              |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_UNIT_TESTS``            | Build unit tests                                             | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_PERF_TESTS``            | Build performance tests                                      | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_EXAMPLES``              | Build examples                                               | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_APPS``                  | Build apps                                                   | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_FUZZ_TESTS``            | Build fuzz tests                                             | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_PYTHON_BINDINGS``       | Build the ishmem4py Python bindings                          | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM4PY_TEST_TORCH``        | Register the ishmem4py tests that need PyTorch with XPU      | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM4PY_TEST_STRICT``       | Treat skipped ishmem4py tests as failures; needs both above  | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``BUILD_CMAKE_CONFIG``          | Build CMake config files                                     | ON           |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_HOST_LINK_TYPE``       | Host library used by tests, examples and CMake package       | STATIC       |
|                                 | consumers: ``STATIC`` or ``SHARED``                          |              |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_ERROR_CHECKING``       | Validate API inputs                                          | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_DLMALLOC``             | Enable dlmalloc for shared heap                              | ON           |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_REDUCED_LINK_ENGINES`` | Enable reduced link engines (i.e. for single tile devices)   | OFF          |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ENABLE_AOT_COMPILATION``      | Enables Ahead-Of-Time compilation for GPU kernels            | ON           |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_AOT_DEVICE_TYPES``     | Device types for Ahead-Of-Time compilation                   | xe-hpc,xe2   |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_HOST_ONLY_COMPILE``    | Compile the host library for the host only; leave it OFF     | see [#hoc]_  |
|                                 | with oneAPI 2026.2 or newer, where the ``*_on_queue``        |              |
|                                 | routines need its device code                                |              |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_BUILD_DEVICE_BITCODE`` | Build and install ``libishmem_device.bc`` (see below)        | ON           |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``ISHMEM_LLVM_LINK``            | ``llvm-link`` used for the device bitcode                    | found with   |
|                                 |                                                              | the compiler |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``SHMEM_DIR``                   | Sandia OpenSHMEM installation directory                      | unset        |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``MPI_DIR``                     | MPI installation directory hint for ``find_package(MPI)``    | unset        |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``MPI_CXX_COMPILER``            | MPI C++ compiler wrapper for ``find_package(MPI)``           | unset        |
+---------------------------------+--------------------------------------------------------------+--------------+
| ``LEVEL_ZERO_DIR``              | Level Zero installation directory (see ``README.md``)        | unset        |
+---------------------------------+--------------------------------------------------------------+--------------+

.. [#rt] ``OPENSHMEM`` when the OpenSHMEM back-end is enabled, otherwise ``MPI``.
.. [#hoc] OFF with oneAPI 2026.2 or newer, ON with older compilers.

The static Intel® SHMEM build installs separate host and device archives:
``libishmem_host.a`` contains host objects, while ``libishmem_device.a``
contains the bundled SYCL device objects. Applications should link both
archives directly or use the ``ISHMEM::ISHMEM`` CMake target.

LLVM device bitcode library
---------------------------

The normal build installs ``lib/libishmem_device.bc`` alongside the host libraries
and ``libishmem_device.a``. Compiler/JIT consumers can discover it through
``ISHMEM_DEVICE_BITCODE_LIBRARY`` in the CMake package. It is a linkable LLVM
module, not an input to an ordinary host linker.

``ISHMEM_BUILD_DEVICE_BITCODE`` defaults to ``ON``. Set it to ``OFF`` to build
without ``llvm-link``; this skips linking and installing the bitcode module and
its compiler metadata. The host libraries and device archive are still built.
``ISHMEM_DEVICE_BITCODE_LIBRARY`` is set only when the installed module exists.

Device sources are compiled once to generic ``spir64`` LLVM IR. The same
intermediates are linked with the selected SYCL compiler's ``llvm-link`` and
bundled into the device archive. AOT selection remains in the bundle labels and
final SYCL link options. CMake 3.21 or newer is required for generator expressions
in configuration-specific output and compiler depfile paths.
``ISHMEM_LLVM_LINK`` can override tool discovery;
the replacement must be compatible with the selected compiler's bitcode.

The module preserves native C++ device symbols, external runtime globals and
SYCL metadata. Consumers must supply a compatible LLVM/SPIR-V pipeline and import
only needed definitions (the full module also contains on-queue kernels). Device
builtins are resolved by the consuming compiler. Construction performs no
internalization, SPIR-V generation, textual rewriting or C-name alias synthesis.
LLVM bitcode compatibility is toolchain-specific, not a stable cross-version ABI.
The adjacent ``libishmem_device.compiler`` records the producer compiler ID and
version for consumers that also depend on compiler-specific SYCL state layouts.

A JIT loading a native module must initialize its ISHMEM device state before
launch; linking the module does not register it with the SYCL runtime. Preserve
external globals during optimization and the required SPIR-V device-global
decorations. Ordinary SYCL initialization handles registered SYCL images.

The installed artifact has a separate integration test, which intentionally
links no device archive::

    cmake -S test/bitcode -B build-bitcode-test \
      -DCMAKE_CXX_COMPILER=icpx -DISHMEM_DIR=<prefix>/lib/cmake/ishmem \
      -DISHMEM_HOST_LINK_TYPE=SHARED
    cmake --build build-bitcode-test
    ctest --test-dir build-bitcode-test --output-on-failure

The test requires an installation built with ``ISHMEM_BUILD_DEVICE_BITCODE=ON``.
It uses two GPUs, selects device 0 when the launcher exposes only one Level Zero
GPU per process and otherwise selects by MPI local rank. It exercises query,
pointer, get, put, signal, quiet and barrier operations; a null peer pointer is
reported but is valid when direct peer access is unavailable. Configure the runtime
and provider for your system before running; run GPU tests serially. Repeat with
``ISHMEM_HOST_LINK_TYPE=STATIC`` to cover static host linkage.
