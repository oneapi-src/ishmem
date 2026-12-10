.. _ishmem4py_building:

-----------------------------------
Building and Installing (ishmem4py)
-----------------------------------

Build Intel® SHMEM with Python bindings enabled:

.. code-block:: bash

   cmake -S /path/to/ishmem -B /path/to/build -DBUILD_PYTHON_BINDINGS=ON ...
   cmake --build /path/to/build --target ishmem4py -j4

The CMake variables below control the bindings. Configuration echoes all of them
in the ``======= ishmem4py summary ========`` block. Everything else — the host
back-end, Level Zero discovery, and the remaining build options — is an ordinary
Intel® SHMEM build setting, covered in :ref:`building_ishmem` and
:ref:`CMake Build Options<cmake_options>`.

.. list-table::
   :header-rows: 1
   :widths: 28 12 60

   * - Variable
     - Default
     - Effect
   * - ``BUILD_PYTHON_BINDINGS``
     - ``OFF``
     - Required. Adds the ``ishmem4py`` subdirectory to the build.
   * - ``Python3_EXECUTABLE``
     - autodetected
     - Interpreter used by the registered tests. Python 3.10 or newer is
       required; if none is found, the native libraries and the package still
       build but every Python test is silently dropped.
   * - ``ISHMEM4PY_TEST_TORCH``
     - ``OFF``
     - Registers the Torch/XPU tests. Does not affect tensor support, which is
       always built into the package.
   * - ``ISHMEM4PY_TEST_STRICT``
     - ``OFF``
     - Turns missing Python, PyTorch, or XPU support into a failure instead of a
       skip. Requires the two options above.
   * - ``ISHMEM4PY_PE_COUNT``
     - ``2``
     - PE count used for the multi-PE tests.
   * - ``CTEST_LAUNCHER``
     - ``srun``
     - Scheduler wrapper ``ctest`` launches jobs through. Set to ``mpi`` on a
       machine without Slurm.

Torch/XPU symmetric tensor support uses DLPack and needs PyTorch with XPU
support only at run time. No PyTorch C++ extension is built. To register the
optional Torch tests, select their Python interpreter and enable the test
option:

.. code-block:: bash

   cmake -S /path/to/ishmem -B /path/to/build \
     -DBUILD_PYTHON_BINDINGS=ON \
     -DISHMEM4PY_TEST_TORCH=ON \
     -DPython3_EXECUTABLE=/path/to/python-from-torch-xpu-env ...
   cmake --build /path/to/build --target ishmem4py -j4

Install from the build tree:

.. code-block:: bash

   pip install /path/to/build/ishmem4py/python

``ishmem4py`` defines no CMake install rules, so it is not part of
``make install`` and ``CMAKE_INSTALL_PREFIX`` does not apply to it. Nothing
appears under the Intel® SHMEM install tree; the staged package lives in the
build tree and ``pip`` is the only install path. Configuration reports the
staged directory as ``Python package root``.

For editable development, install the source tree and point it at the built
native host library:

.. code-block:: bash

   pip install -e /path/to/ishmem/ishmem4py/python
   export ISHMEM4PY_LIBRARY=/path/to/build/src/libishmem_host.so
   export ISHMEM4PY_QUEUE_LIBRARY=/path/to/build/ishmem4py/python/ishmem4py/_ishmem4py_queue.so
   export ISHMEM4PY_VERSION_LIBRARY=/path/to/build/ishmem4py/python/ishmem4py/_ishmem4py_version.so

See :ref:`ishmem4py_testing` for the test environment and for running the
registered suite.
