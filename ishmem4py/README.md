# ishmem4py

`ishmem4py` is the in-tree Python binding layer for Intel® SHMEM.

The binding stays close to Intel® SHMEM/OpenSHMEM naming where that produces a clear Python API
and provides:

- synchronous host-side `put` / `get`
- queue-based host-side XPU RMA through `queue=`
- symmetric-memory handles managed from Python
- world/team queries and team objects
- host collectives over symmetric buffers

The current implementation is intentionally host-driven. Device-initiated APIs remain future
work.

## Public API

Main imports:

```python
import ishmem4py as ishmem

# or
import ishmem4py.core as ishmem
```

Primary entry points:

- setup and queries
  - `init`, `finalize`, `init_status`
  - `my_pe`, `n_pes`
  - `get_version`, `info_get_name`
- symmetric memory
  - `buffer`, `free`
  - `Buffer`, `BufferKind`
  - `get_peer_buffer`; `ptr`, `ishmem_ptr` compatibility aliases
- RMA
  - `put`, `get`, `quiet`, `fence`
  - `putmem`, `getmem` compatibility aliases
- collectives
  - `barrier_all`, `sync_all`
  - `barrier`, `sync`
  - `broadcast`, `collect`, `fcollect`, `alltoall`, `reduce`, `reducescatter`
  - `reducescatter` is implemented as a software fallback on top of `reduce`
- teams
  - `TEAM_WORLD`, `TEAM_SHARED`, `TEAM_INVALID`
  - `Team`
  - `team_my_pe`, `team_n_pes`, `team_translate_pe`, `team_sync`

Supported reduction dtypes:

- `int32`
- `int64`
- `uint32`
- `uint64`
- `float32` and `float64` for arithmetic reductions

## Design Notes

`ishmem4py` keeps symmetric allocations as explicit Python objects instead of exposing the
symmetric heap as a direct Python buffer. That matches Intel® SHMEM more closely than pretending
every symmetric allocation is safely CPU-dereferenceable.

The Python loader uses Intel® SHMEM's native `libishmem_host.so` directly for normal host APIs.
Two tiny C ABI shims cover what a ctypes loader cannot reach on its own:

- `_ishmem4py_queue.so` for queue-based RMA, because the native queue APIs take C++
  `sycl::queue` references.
- `_ishmem4py_version.so` for `get_version`, because the Intel® SHMEM version is a set of
  preprocessor macros rather than an exported symbol. Building the shim alongside the library
  keeps the reported version tied to the headers instead of to a second copy kept in Python.

The package target copies all three libraries into the generated Python package, so an
installed package needs no path configuration. Editable source-tree installs can override
those locations; see [`python/README.md`](python/README.md).

Data movement is therefore centered on ordinary Python buffers and explicit SHMEM operations:

```python
buf = ishmem.buffer(16)
buf.write(b"abcd")

host = bytearray(16)
ishmem.get(host, buf, pe=0)
```

## Build

`ishmem4py` builds as part of Intel® SHMEM and is off by default. The minimum
configuration adds a single option to an otherwise ordinary build:

```bash
source /path/to/oneapi/setvars.sh

cmake -S /path/to/ishmem-src -B /path/to/ishmem-build \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DBUILD_PYTHON_BINDINGS=ON

cmake --build /path/to/ishmem-build --target ishmem4py -j4
pip install /path/to/ishmem-build/ishmem4py/python
```

A host backend is still required; see the top-level [README](../README.md) for
`ENABLE_OPENSHMEM` / `ENABLE_MPI`, Level Zero, and the other build prerequisites.
`-DENABLE_MPI=ON` is usually the quickest way to a working build, since the
Intel® MPI Library ships with oneAPI, whereas `ENABLE_OPENSHMEM` additionally
requires building libfabric and Sandia OpenSHMEM.

[`python/README.md`](python/README.md) is the reference for installation, for
every `ishmem4py` CMake variable, and for the runtime environment.
[`examples/README.md`](examples/README.md) covers launching applications under
`mpirun` and `torchrun`.

## Running Tests

Environment setup for both installed and source-tree use is in
[`python/README.md`](python/README.md). Individual tests run under any supported
launcher, from the repository root:

```bash
mpiexec -n 1 ./scripts/ishmrun python3 ishmem4py/test/smoke_test.py
mpiexec -n 2 ./scripts/ishmrun python3 ishmem4py/test/ring_test.py
mpiexec -n 2 ./scripts/ishmrun python3 ishmem4py/test/collective_test.py
```

The registered suite runs through `ctest` from the build tree. `CTEST_LAUNCHER`
decides which scheduler wrapper it uses, so configure with `-DCTEST_LAUNCHER=mpi`
on a machine without Slurm:

```bash
ctest --test-dir /path/to/ishmem-build/ishmem4py --output-on-failure
```

## Current Scope

The public Python surface covers host-driven RMA, collectives, teams, and memory management.
Host atomics and dynamic team-split helpers are not currently exported.
