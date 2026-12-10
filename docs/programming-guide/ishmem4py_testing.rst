.. _ishmem4py_testing:

-------------------
Testing (ishmem4py)
-------------------

Python tests are registered only when CMake finds Python 3.10 or newer. If it
cannot, configuration reports that Python tests are omitted; the native
libraries, package staging, and native queue tests remain available. Set
``Python3_EXECUTABLE`` and reconfigure to enable Python tests later.

With ``ISHMEM4PY_TEST_TORCH=ON``, Torch tests check their dependencies on the
test machine before initializing Intel® SHMEM. Missing PyTorch or an unavailable
XPU produces a clear skip message and exit code 77, which CTest recognizes as
skipped. CTest also skips Python tests if the configured interpreter is absent
on the test machine. Broken installations and test errors still fail.

Set ``ISHMEM4PY_TEST_STRICT=ON`` to require test coverage. This requires
``BUILD_PYTHON_BINDINGS=ON`` and ``ISHMEM4PY_TEST_TORCH=ON``, fails
configuration without Python 3.10+, and treats every Python test skip as a
failure, including
missing Python, PyTorch, or XPU support at run time. Strict mode defaults to
off for local builds and is enabled in CI. It is embedded in the CTest commands
so that it also applies when a build tree is transferred to a test machine.

See :ref:`ishmem4py_building` for the CMake variables named above.

Typical source-tree test environment:

.. code-block:: bash

   unset ISHMEM_DIR
   export PYTHONPATH=/path/to/ishmem/ishmem4py/python:/path/to/ishmem/ishmem4py/test
   export ISHMEM4PY_LIBRARY=/path/to/build/src/libishmem_host.so
   export ISHMEM4PY_QUEUE_LIBRARY=/path/to/build/ishmem4py/python/ishmem4py/_ishmem4py_queue.so
   export ISHMEM4PY_VERSION_LIBRARY=/path/to/build/ishmem4py/python/ishmem4py/_ishmem4py_version.so
   export LD_LIBRARY_PATH=/path/to/openshmem/lib:$LD_LIBRARY_PATH
   export ISHMEM_RUNTIME=OPENSHMEM

Examples:

.. code-block:: bash

   mpiexec -n 1 ishmrun python3 /path/to/ishmem/ishmem4py/test/smoke_test.py
   mpiexec -n 2 ishmrun python3 /path/to/ishmem/ishmem4py/test/ring_test.py
   mpiexec -n 2 ishmrun python3 /path/to/ishmem/ishmem4py/test/collective_test.py
   mpiexec -n 1 ishmrun python3 /path/to/ishmem/ishmem4py/test/torch_tensor_test.py
   mpiexec -n 2 ishmrun python3 /path/to/ishmem/ishmem4py/test/torch_queue_get_test.py

``docs_coverage_test.py`` checks that every public name is declared somewhere in
this API reference. It only imports the package, so it needs no launcher,
no devices, and no built native library:

.. code-block:: bash

   python3 /path/to/ishmem/ishmem4py/test/docs_coverage_test.py

Use real script files for multi-PE validation rather than ``python - <<'PY'``
heredoc launches; the latter can appear to hang under ``mpiexec`` because of
stdin interaction with the process manager.
