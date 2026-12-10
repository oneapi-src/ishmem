# Running the Python examples

Build and install the Python bindings with Torch interop using the
[package installation instructions](../python/README.md). Activate that Python
environment and configure the native runtime dependencies for your system.
Ensure `mpirun`, `ishmrun`, and `torchrun` are on `PATH`. Commands below run from
the repository root.

```bash
# OpenSHMEM backend, launched by torchrun:
export ISHMEM_RUNTIME=openshmem
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
    ishmem4py/examples/dot_product.py

# The same example, launched by the Intel® MPI Library process launcher:
mpirun -n 2 ishmrun python ishmem4py/examples/dot_product.py
```

All five examples use the same `ishmem.init()` call for either launcher:

| Example | What it exercises |
| --- | --- |
| `init_fini.py` | Initialization, PE rank/count, version, finalization |
| `ring_put_get.py` | Host-buffer ring put/get, with value assertions |
| `fenced_put.py` | XPU tensor puts and ordering, with value assertions |
| `dot_product.py` | XPU tensors, Triton kernels, distributed reduction, numerical check |
| `benchmark_p2p.py` | Pairwise XPU puts, timing, and received-data checks |

The benchmark defaults to 512 MiB **per buffer**, with two symmetric buffers per
PE. Set `ISHMEM_SYMMETRIC_SIZE=2G` for that default. For a quick correctness run
with a smaller heap:

```bash
ISHMEM_SYMMETRIC_SIZE=512M torchrun --standalone --nproc-per-node=2 \
    ishmem4py/examples/benchmark_p2p.py --nbytes 4194304
```

## Launcher and backend are separate choices

`mpirun` launches processes; `ISHMEM_RUNTIME` selects the communication backend.
Both launchers can use either backend when Intel® SHMEM was built with both.
To select the MPI backend:

```bash
export ISHMEM_RUNTIME=mpi
```

Then use either launch command above. Torchrun with the MPI backend requires
Intel® MPI Library 2021.18 or newer with MPCP support. The OpenSHMEM backend
uses Intel® SHMEM's embedded PMI server and the installed SOS library.

## What initialization does

`ishmem.init()` detects torchrun through `TORCHELASTIC_RUN_ID`, passes `RANK` and
`WORLD_SIZE` to Intel® SHMEM's UID initialization API, and selects XPU
`LOCAL_RANK` for both Intel® SHMEM and PyTorch. It does not create a
`torch.distributed` process group. `launcher="torchrun"` explicitly selects this
path; `launcher="native"` disables detection.

Launch at most one worker per visible XPU. Under torchrun, keep the devices
visible to all local workers; initialization selects each worker's device.
Use `ishmrun` per worker under `mpirun`, as shown above. Wrapping the whole
torchrun command in `ishmrun` would restrict every worker to the same GPU.
If your scheduler already masks one GPU per worker, pass `device_id=0`
explicitly to `ishmem.init()`.

The UID bootstrap uses a separate TCP port on `MASTER_ADDR`, default `35555`.
Set `I_SHMEM_PMI_SERVER_PORT` for OpenSHMEM or `I_MPI_MPCP_SERVER_PORT` for MPI to
choose another port. All workers must agree on it. It must differ from
torchrun's `MASTER_PORT` and other jobs' bootstrap ports. `--standalone` chooses
the PyTorch rendezvous port, but does not choose the SHMEM bootstrap port.

These commands and the regression runner cover single-node jobs. Configure the
transport for your MPI or OpenSHMEM installation. Multi-node transport
configuration and elastic worker restarts are not validated here.

## Repeatable verification

With the installed environment sourced, run the examples plus rank/device/queue
RMA checks under both launchers and both backends, sequentially:

```bash
export SHMEM_SYMMETRIC_SIZE=512M ISHMEM_SYMMETRIC_SIZE=512M
python ishmem4py/test/launcher_validation_test.py
bash ishmem4py/test/launchers.sh
```

The runner prints its log directory and writes `results.tsv` plus one log per
case. It checks transferred values, uses a 4 MiB benchmark buffer by default,
and times out each job after 90 seconds. Set `RUNTIMES=openshmem`,
`LAUNCHERS=torchrun`, `NPROCS=4`, `TEST_TIMEOUT=180`, `BENCHMARK_NBYTES=...`, or
`LOG_DIR=...` to narrow or adjust the run. It does not retry failed tests.
