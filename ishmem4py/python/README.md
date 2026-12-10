# ishmem4py Python Package

This is the reference for installing `ishmem4py`, for the CMake variables that
control it, and for its runtime environment. See
[`../README.md`](../README.md) for the public API and design notes, and
[`../examples/README.md`](../examples/README.md) for launching applications
under `mpirun` and `torchrun`.

`ishmem4py` supports two install modes. The base package provides host-side Intel® SHMEM
allocation, RMA, collectives, and team APIs by loading Intel® SHMEM's native shared host
library directly. Queue-based RMA is routed through a tiny C ABI bridge for the native
`sycl::queue` APIs. Symmetric `torch.Tensor` allocation uses DLPack and requires
PyTorch with XPU support only at run time.

## Standard Install

Build `ishmem` with `-DBUILD_PYTHON_BINDINGS=ON`, then install from the build tree:

```bash
pip install /path/to/ishmem-build/ishmem4py/python
```

That package directory includes `libishmem_host.so`, `_ishmem4py_queue.so`, and
`_ishmem4py_version.so`, so `ISHMEM4PY_LIBRARY`, `ISHMEM4PY_QUEUE_LIBRARY`, and
`ISHMEM4PY_VERSION_LIBRARY` are not needed.

Installing and importing the package requires Python 3.10 or newer, independently of
which interpreter the build used. `Python3_EXECUTABLE` below affects only the registered
tests.

The bindings are deliberately not part of `make install`. `ishmem4py` defines no
CMake install rules, so `CMAKE_INSTALL_PREFIX` does not apply to it and nothing
appears under the Intel® SHMEM install tree: the staged package lives in the build
tree and `pip` is the only install path. Configure reports the staged directory
as `Python package root` in the `======= ishmem4py summary ========` block.

## CMake Variables

These control the bindings. Configure echoes all of them in the
`======= ishmem4py summary ========` block; read it rather than assuming.

| Variable | Default | Effect |
| --- | --- | --- |
| `BUILD_PYTHON_BINDINGS` | `OFF` | Required. Adds the `ishmem4py` subdirectory to the build. |
| `Python3_EXECUTABLE` | autodetected | Interpreter used by the registered tests. Python 3.10 or newer is required; if none is found, the native libraries and the package still build but **every Python test is silently dropped**, with only a CMake status message. |
| `ISHMEM4PY_TEST_TORCH` | `OFF` | Registers the Torch/XPU tests. Does not affect tensor support, which is always built into the package. |
| `ISHMEM4PY_TEST_STRICT` | `OFF` | Turns missing Python, PyTorch, or XPU support into a failure instead of a skip. Requires the two options above. |
| `ISHMEM4PY_PE_COUNT` | `2` | PE count used for the multi-PE tests. |
| `CTEST_LAUNCHER` | `srun` | Scheduler wrapper `ctest` launches jobs through. Set to `mpi` on a machine without Slurm. |

`CMAKE_INSTALL_PREFIX` has no effect here, as described above. Everything not in the
table — the host backend, Level Zero, and the remaining build options — is an ordinary
Intel® SHMEM build setting; see the top-level [README](../../README.md).

### Torch/XPU tests

`ISHMEM4PY_TEST_TORCH` needs an interpreter that has PyTorch with XPU support
when the tests run:

```bash
cmake -S /path/to/ishmem-src -B /path/to/ishmem-build \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DISHMEM4PY_TEST_TORCH=ON \
  -DPython3_EXECUTABLE=/path/to/python
cmake --build /path/to/ishmem-build --target ishmem4py -j4
```

Building the native libraries and staging the package requires neither Python
nor PyTorch, so `Python3_EXECUTABLE` can be set and the build reconfigured to
add the tests later.

At run time these tests exit with skip code 77 when PyTorch is absent or no XPU
is available, which CTest reports as skipped — as it does when the configured
interpreter is missing on the test machine. Broken PyTorch installations and
actual test failures remain errors. `ISHMEM4PY_TEST_STRICT=ON` turns the skips
into failures as well; it is enabled in CI, and because the setting is stored in
the CTest commands it still applies when the build tree is moved to another
machine.

## Editable / Dev Install

For active development:

```bash
pip install -e /path/to/ishmem-src/ishmem4py/python
```

Point the editable package at the CMake-built native host library and shims:

```bash
export ISHMEM4PY_LIBRARY=/path/to/ishmem-build/src/libishmem_host.so
export ISHMEM4PY_QUEUE_LIBRARY=/path/to/ishmem-build/ishmem4py/python/ishmem4py/_ishmem4py_queue.so
export ISHMEM4PY_VERSION_LIBRARY=/path/to/ishmem-build/ishmem4py/python/ishmem4py/_ishmem4py_version.so
```

## Runtime Environment

The package still depends on the surrounding Intel® SHMEM runtime setup:

```bash
source /opt/intel/oneapi/setvars.sh
unset ISHMEM_DIR
export ISHMEM_RUNTIME=OPENSHMEM
export LD_LIBRARY_PATH=/path/to/openshmem/lib:$LD_LIBRARY_PATH
```

`unset ISHMEM_DIR` matters when oneAPI ships its own Intel® SHMEM: `setvars.sh` points
`ISHMEM_DIR` at the prebuilt `/opt/intel/oneapi/ishmem/<version>`, which does not contain
ishmem4py. Leaving it set risks resolving `libishmem_host.so` to that installation instead
of the one the bindings were built against.

For source-tree testing:

```bash
export PYTHONPATH=/path/to/ishmem-src/ishmem4py/python:/path/to/ishmem-src/ishmem4py/test
```

## Notes

- `import ishmem4py` and `import ishmem4py.core` both expose the full public API.
- Torch/XPU interop is imported lazily through `ishmem4py.tensor(...)`,
  `ishmem4py.buffer_of(...)`, `ishmem4py.free_tensor(...)`, `ishmem4py.tensor_base(...)`, and
  `ishmem4py.is_symmetric_tensor(...)` so that plain package import does not eagerly import
  PyTorch.
- A symmetric tensor is a view over a symmetric `Buffer`. `ishmem4py.buffer_of(t)` returns the
  buffer behind a tensor or a slice of one, `Buffer.as_tensor(...)` goes the other way, and
  `ishmem4py.free(...)` accepts either form. Storage is adopted through DLPack, so symmetric
  tensors do not require a PyTorch C++ extension or a separate build option.
- The runtime library is loaded lazily, so importing the package for documentation or static
  inspection does not require a live Intel® SHMEM runtime.
- `ishmem.init(device_id=...)` selects the one XPU used by each PE's symmetric heap.
  `device_id` may be an integer, an XPU device string such as `xpu:1`, or a
  `torch.device("xpu", 1)`. Under torchrun, leaving it unset selects `LOCAL_RANK`
  and also sets PyTorch's current XPU. Other launchers default to the first visible
  device. `tensor()`, `buffer()`, and `IshmemMemoryResource()` have no device argument;
  changing PyTorch's current device does not change symmetric allocation placement.
  See the [examples launch guide](../examples/README.md)
  for both launchers, backend selection, bootstrap ports, and regression commands.
- `put`, `get`, and `quiet` accept `queue=` for queue-based host-initiated XPU RMA.
- The current Torch/XPU MVP is focused on symmetric XPU tensor allocation and host-driven
  one-sided transfers.
- The exported API is limited to functionality that has been validated in the current
  OpenSHMEM-backed test environment.
