.. _library_constants:

=================
Library Constants
=================

.. c:macro:: ISHMEM_THREAD_SINGLE

The thread support level which specifies that the program must not be multithreaded.
See Section :ref:`Thread Support<thread_support_routines>` for more
detail about its use.

.. c:macro:: ISHMEM_THREAD_FUNNELED

The thread support level which specifies that the program may be multithreaded
but must ensure that only the main thread invokes the ``ishmem`` interfaces.
See Section :ref:`Thread Support<thread_support_routines>` for more
detail about its use.

.. c:macro:: ISHMEM_THREAD_SERIALIZED

The thread support level which specifies that the program may be multithreaded
but must ensure that the ``ishmem`` interfaces are not invoked concurrently
by multiple threads. See Section :ref:`Thread Support<thread_support_routines>` for more
detail about its use.

.. c:macro:: ISHMEM_THREAD_MULTIPLE

The thread support level which specifies that the program may be multithreaded
and any thread may invoke the ``ishmem`` interfaces. See
Section :ref:`Thread Support<thread_support_routines>` for more
detail about its use.

.. c:macro:: ISHMEM_MAJOR_VERSION

Integer representing the major version of Intel® SHMEM Specification
in use.

.. c:macro:: ISHMEM_MINOR_VERSION

Integer representing the minor version of Intel® SHMEM Specification
in use.

.. c:macro:: ISHMEM_MAX_NAME_LEN

Integer representing the maximum length of ``ISHMEM_VENDOR_STRING``.

.. c:macro:: ISHMEM_VENDOR_STRING

String representing vendor defined information of size at  most
``ISHMEM_MAX_NAME_LEN``. The string ``ISHMEM_VENDOR_STRING`` is terminated by a
null character.

.. c:macro:: ISHMEM_CMP_EQ

An integer constant expression corresponding to the “equal to” comparison
operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. c:macro:: ISHMEM_CMP_NE

An integer constant expression corresponding to the “not equal to” comparison
operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. c:macro:: ISHMEM_CMP_LT

An integer constant expression corresponding to the “less than” comparison
operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. c:macro:: ISHMEM_CMP_LE

An integer constant expression corresponding to the “less than or equal to”
comparison operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. c:macro:: ISHMEM_CMP_GT

An integer constant expression corresponding to the “greater than” comparison
operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. c:macro:: ISHMEM_CMP_GE

An integer constant expression corresponding to the “greater than or equal to”
comparison operation.
See Section :ref:`Point-to-Point Synchronization<point_to_point>` for more
detail about its use.

.. ISHMEM_TEAM_NUM_CONTEXTS

.. c:macro:: ISHMEM_TEAM_INVALID

A value corresponding to an invalid team.
This value can be used to initialize or update team handles to indicate that
they do not reference a valid team.
When managed in this way, applications can use an equality comparison to test
whether a given team handle references a valid team.
See Section :ref:`Team Management Routines<team>` for more detail about its
use.

.. ISHMEM_CTX_INVALID
.. ISHMEM_CTX_SERIALIZED
.. ISHMEM_CTX_PRIVATE
.. ISHMEM_CTX_NOSTORE
.. ISHMEM_SIGNAL_SET
.. ISHMEM_SIGNAL_ADD
.. ISHMEM_MALLOC_ATOMICS_REMOTE
.. ISHMEM_MALLOC_SIGNAL_REMOTE

.. _library_handles:

===============
Library Handles
===============

.. c:macro:: ISHMEM_TEAM_WORLD

Handle of type **ishmem_team_t** that corresponds to the world team that
contains all PEs in the ``ishmem`` program.
All point-to-point communication operations occur on PE numbers relative to the
world team, and all collective synchronizations that do not specify a team are
performed on the world team.
See Section :ref:`Team Management Routines<team>` for more detail about its
use.

.. c:macro:: ISHMEM_TEAM_SHARED

Handle of type **ishmem_team_t** that corresponds to a team of PEs that share
a memory domain.
``ISHMEM_TEAM_SHARED`` refers to the team of all PEs that would mutually
return a non-null address from a call to :ref:`ishmem_ptr<ishmem_ptr>` for
all symmetric heap objects.
That is, :ref:`ishmem_ptr<ishmem_ptr>` must return a non-null pointer to the
local PE for all symmetric heap objects on all target PEs in the team.
This means that symmetric heap objects on each PE are directly load/store
accessible by all PEs in the team.
See Section :ref:`Team Management Routines<team>` for more detail about its
use.

.. .. c:macro:: ISHMEM_CTX_DEFAULT

.. _env_vars:

=====================
Environment Variables
=====================

The Intel® SHMEM specification provides a set of environment
variables that allows users to configure the implementation and receive
information about the implementation.

On/off variables are on for any value other than ``0`` or ``false`` (in any
case). Size variables accept the same suffixes as ``ISHMEM_SYMMETRIC_SIZE``.

.. c:macro:: ISHMEM_VERSION

If set to any value, print the library version at startup.

.. c:macro:: ISHMEM_INFO

If set to any value, print helpful text about all these environment variables.

.. c:macro:: ISHMEM_SYMMETRIC_SIZE

Specifies the size (in bytes) of the symmetric heap memory per PE.
The resulting size is implementation-defined and must be at least as large as
the integer ceiling of the product of the numeric prefix and the scaling
factor.
The allowed character suffixes for the scaling factor are as follows:

* k or K multiplies by :math:`2^{10}` (kibibytes)

* m or M multiplies by :math:`2^{20}` (mebibytes)

* g or G multiplies by :math:`2^{30}` (gibibytes)

* t or T multiplies by :math:`2^{40}` (tebibytes)

For example, string "20m" is equivalent to the integer value 20971520, or 20
mebibytes.
Similarly the string "3.1M" is equivalent to the integer value 3250586.
Only one multiplier is recognized, and nothing may follow it: "20kk" or "1GB"
is an invalid value.
Usage of string ".5m" will yield the same result as the string "0.5m".
An invalid value for ``ISHMEM_SYMMETRIC_SIZE`` is an error, which causes the
Intel® SHMEM library to terminate the program.

.. c:macro:: ISHMEM_DEBUG

Enables debugging messages. Off by default.

.. c:macro:: ISHMEM_DEBUG_RDMA_POST

If set, the host proxy prints every RDMA work request it posts for IBGDA (its
addresses, length and keys).  For debugging.  Read directly from the
environment: setting it also prints "Environment variable
'ISHMEM_DEBUG_RDMA_POST' is not a supported variable", and the value is still
used.

.. c:macro:: ISHMEM_SHMEM_LIB_NAME

Informs the Intel® SHMEM library of the shared object name (e.g.
``libshmem.so``) of the host-side OpenSHMEM library to be dynamically loaded.
The default value is ``libsma.so``.

.. c:macro:: ISHMEM_MPI_LIB_NAME

Informs the Intel® SHMEM library of the shared object name of the host-side
MPI library to be dynamically loaded.
The default value is ``libmpi.so``.

.. c:macro:: ISHMEM_ENABLE_GPU_IPC

Enables the intra-node inter-process communication (IPC) implementation.
The default value is 1 which enables use of the Intel® :math:`\text{X}^e` Link
fabric for inter-GPU communications on the same super-node.
The value can be set to 0 for situations in which Intel® :math:`\text{X}^e`
Link fabric is not available or does not connect all the GPUs.
With ``ISHMEM_IB_ENABLE_IBGDA=1`` GPU IPC is turned off, with a warning: IBGDA
and GPU IPC are not used together.

.. c:macro:: ISHMEM_ENABLE_GPU_IPC_PIDFD

Enables the pidfd implementation of IPC.
This is enabled by default, but will fail on older Linux kernels that do not
support the necessary system calls.
In such cases, use ISHMEM_ENABLE_GPU_IPC_PIDFD=0

.. c:macro:: ISHMEM_ENABLE_UC_SYNC

Selects how device-side polling loops (``ishmem_test``, ``ishmem_wait_until``,
``ishmem_signal_wait_until``, ``ishmem_signal_fetch``) read the variable they
are watching.
On some GPUs a write arriving from another PE -- over IPC from a peer GPU, or by
NIC inbound DMA -- lands in device memory without invalidating this GPU's L3
cache, so a cached read spins on a stale value.
Those GPUs must poll with uncached loads instead.
The default value is ``auto``, which decides from the GPU class: uncached loads
are used on discrete non-datacenter GPUs, and whenever IBGDA is active.
Set to ``on`` or ``off`` to override the detection, for example if a GPU is
misclassified.

.. warning::
   Neither setting is universally safe, because the two fail in opposite
   directions.
   A cached read cannot see a writer that bypassed the caches; an uncached read
   cannot see a writer whose data is still in them.
   On an Intel(R) Data Center GPU Max Series, where cached polling is what works, forcing
   ``on`` makes ``ishmem_wait_until`` block forever rather than merely run
   slower.
   Override the detection only for a GPU whose required setting is known.

.. c:macro:: ISHMEM_ENABLE_DEVICE_ATOMICS

On by default: the GPU performs atomic operations, signal updates and team
synchronization on PEs it reaches over GPU IPC itself (atomic operations only
when all PEs are on one node).
If set to ``0``, these operations go through the host proxy instead.

.. c:macro:: ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP

Places symmetric heap in `host` unified shared memory (allocated on the host and
accessible by the host and device).

.. c:macro:: ISHMEM_ENABLE_VERBOSE_PRINT

Includes the file, line, and function along with messages printed by the utility
routines and other output for debug, warning, or error reporting.

.. c:macro:: ISHMEM_STACK_PRINT_LIMIT

Number of stack frames printed when the library reports a fatal error, from 10
to 50. The default value is ``10``.

.. c:macro:: ISHMEM_TEAMS_MAX

Maximum number of teams per PE, including the three predefined teams; at most
64. The default value is ``64``.

.. c:macro:: ISHMEM_TEAM_SHARED_ONLY_SELF

If set, ``ISHMEM_TEAM_SHARED`` contains only the calling PE instead of all PEs
that share memory with it. Off by default.

.. c:macro:: ISHMEM_NBI_COUNT

Number of non-blocking operations the library reserves room for in its
internal command lists before growing them. The default value is ``1024``.

.. c:macro:: ISHMEM_MWAIT_BURST

If set to a non-zero value, the host proxy thread waits for new requests with
the ``UMONITOR``/``UMWAIT`` instructions (about 1 microsecond at a time in IBGDA
builds, about 5 otherwise) when it is idle, instead of polling continuously. The
default value is ``0`` (poll).

.. c:macro:: ISHMEM_RUNTIME

Selects the host back-end library. Valid options are ``OPENSHMEM`` or ``MPI``.
These options are case-insensitive strings, so ``OPENSHMEM``, ``OpenSHMEM``,
``opEnshmem``, etc., select the OpenSHMEM back-end, and ``MPI``, ``mpi``,
``mPi``, etc., select the MPI back-end.
See :ref:`Building Intel® SHMEM<building_ishmem>` for more information about
using this variable.

.. c:macro:: ISHMEM_OPENSHMEM_PUT_SIGNAL_STAGING_SIZE

With the OpenSHMEM back-end, the largest put-with-signal source, in bytes,
in the symmetric heap that is copied to host memory before it is passed to
the OpenSHMEM library. Larger sources are passed as device addresses.
Default: 16384.

The following variables control the InfiniBand GPU Direct Async
(IBGDA) path, in which the GPU sends operations to remote PEs through the
network interface card (NIC) without the host proxy thread
(see :ref:`Enabling IBGDA<enabling_ibgda>`).
They have no effect in a build without IBGDA support.

.. c:macro:: ISHMEM_IB_ENABLE_IBGDA

Enables the IBGDA path for traffic to remote PEs.
The default value is ``1`` in a build configured with ``-DENABLE_IBGDA=ON`` and
``0`` otherwise.
How work requests reach the NIC is selected with
``ISHMEM_IBGDA_DIRECT_DOORBELL``.
IBGDA turns GPU IPC off (see ``ISHMEM_ENABLE_GPU_IPC``), so traffic to other PEs
on the same node also goes through the NIC.

.. c:macro:: ISHMEM_IBGDA_PROXY_BATCH

Sets the maximum number of proxy requests handled in one poll iteration when
``ISHMEM_IB_ENABLE_IBGDA=1``.
The default value is ``64``.

.. c:macro:: ISHMEM_IBGDA_STRICT

Controls fallback behavior when ``ISHMEM_IB_ENABLE_IBGDA=1`` but required
InfiniBand capabilities are unavailable.
If set to ``0`` (default), Intel(R) SHMEM falls back to the default proxy path.
If set to ``1``, initialization fails.  For the direct-doorbell path it does not
catch every failure; see ``ISHMEM_IBGDA_DIRECT_DOORBELL``.

.. c:macro:: ISHMEM_IBGDA_DIRECT_DOORBELL

Selects the direct-doorbell mode when ``ISHMEM_IB_ENABLE_IBGDA=1``: the GPU
writes the work requests to the NIC's send queues and rings the NIC doorbell
itself.
The default value is ``1``; set it to ``0`` for the CPU-assisted mode, in
which the host proxy posts the work requests.
If the direct-doorbell path cannot be set up (for example, when the NIC
doorbell page cannot be mapped for the GPU), Intel(R) SHMEM falls back to the
CPU-assisted mode, with a warning.
If ``ISHMEM_IBGDA_DIRECT_DOORBELL=1`` is set explicitly together with
``ISHMEM_IBGDA_STRICT=1``, initialization fails instead when the NIC's doorbell
page cannot be set up; other failures, such as a missing mapping module (see
``ISHMEM_IBGDA_BAR_BACKEND``), still fall back.
With the MPI runtime, a failure to set up the NIC queue pairs is not a fallback:
every PE aborts (set ``ISHMEM_IB_ENABLE_IBGDA=0`` to run without IBGDA).

.. c:macro:: ISHMEM_IBGDA_QPS_PER_PE

Number of RC queue pairs (QPs) per pair of PEs when IBGDA is active, default
``2``.  Initialization uses ``1`` for ``0``, caps the value at 4096 and rounds
it up to a power of two (``3`` gives four QPs).  The standard routines choose
among the QPs round-robin; the :ref:`QP-pinned extensions<qp_pinned>` select
one with ``qp_id`` modulo the resulting number of QPs.

.. c:macro:: ISHMEM_IBGDA_DB_BATCH_SIZE

How often a non-blocking post by one work-item (an NBI put or get, or an NBI
put-with-signal) rings the NIC doorbell on the direct-doorbell path: ``N``
rings every ``N`` work requests (default ``1``; capped at 256 and rounded up to
a power of two); ``0`` defers the ring to the next quiet, fence or blocking
operation on the QP (large NBI gets still ring after their chunks).  Blocking
operations ring when they post.  The work-group and sub-group NBI puts ring
the work requests they have published, whatever this setting is, once no
earlier work request on the QP is still being written.

.. c:macro:: ISHMEM_IBGDA_HOST_RMA

Controls how RMA operations that reach the host proxy are sent to remote PEs
when ``ISHMEM_IB_ENABLE_IBGDA=1``.
Without IBGDA, these operations go through the host runtime, MPI or OpenSHMEM.
With IBGDA active, the MPI runtime's window does not cover the symmetric heap,
so these operations cannot go through MPI.
If set to ``1`` (default), Intel(R) SHMEM creates one InfiniBand QP per remote
PE for the host and sends host-initiated put, get, ``p``, ``g``, strided,
atomic, put-with-signal and signal operations over it, as well as
device-initiated ``p``, ``g`` and strided operations that are forwarded to the
host proxy.
This applies with either runtime.
If set to ``0``, these operations stay on the host runtime.
With MPI, that only works for peers reached over GPU IPC.
OpenSHMEM has not been validated with IBGDA and may have similar issues.
The value must be the same on every PE.

.. c:macro:: ISHMEM_IBGDA_ASSUME_UAR_MMIO_MAPPED

Assumes mlx5 UAR MMIO pages are GPU-mapped and allows the device UAR doorbell
write path to be considered. This option is intended for bring-up
and validation only.

.. c:macro:: ISHMEM_IBGDA_NIC

Name of the RDMA device this PE uses for IBGDA, for example ``mlx5_3``.
By default the NIC closest to the PE's GPU in the PCIe topology is chosen.
It is read directly from the environment, so setting it also prints
"Environment variable 'ISHMEM_IBGDA_NIC' is not a supported variable"; the
value is still used.

.. c:macro:: ISHMEM_IBGDA_GPU_BDF

PCI address of the PE's GPU, used to pair it with a NIC only when it cannot be
detected.  For bring-up.  Read directly from the environment: setting it also
prints the "not a supported variable" warning, and the value is still used.

.. c:macro:: ISHMEM_IB_DEV

Same as ``ISHMEM_IBGDA_NIC``; takes precedence when both are set.

.. c:macro:: ISHMEM_IB_TRAFFIC_CLASS

RoCE traffic class of the IBGDA queue pairs, from 0 to 255; the DSCP value is
bits 7:2. The default value is ``0``. The IBGDA guide,
``docs/ibgda/IBGDA_ENV_SETUP_AND_PERF_TUNING.md``, describes how to choose it.

.. c:macro:: ISHMEM_IBGDA_HOST_CQ

If set, the IBGDA completion queues are placed in host-pinned memory instead
of GPU memory, and the GPU polls them over PCIe, which can lower the latency of
detecting completions. Off by default.
``ISHMEM_IBGDA_AMO_HOST_CQ`` is a deprecated alias.
It applies to mlx5 NICs only: on Broadcom (bnxt) NICs the completion queues are
always in host memory.

.. c:macro:: ISHMEM_IBGDA_BAR_BACKEND

Kernel module that maps the NIC doorbell page for the GPU in direct-doorbell
mode: ``nic_bar_bridge`` (default, ``/dev/nic_bar_bridge``) or ``igub``
(``/dev/igub_vmem``, intel_gpu_uar_bridge).
If rdma-core can export the doorbell page as a dma-buf, that is used and this
variable is ignored.  Any value other than ``igub`` selects ``nic_bar_bridge``;
if its device is missing, initialization falls back to the CPU-assisted mode.
