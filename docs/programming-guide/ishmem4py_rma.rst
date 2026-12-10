.. _ishmem4py_rma:

------------------------------------------
Remote Memory Access (RMA) (ishmem4py)
------------------------------------------

.. currentmodule:: ishmem4py

One-sided reads from and writes to symmetric memory.

These operations are one-sided: the PE named by ``pe`` does not participate,
and no synchronization with it is implied. The symmetric side of every transfer
must be a :py:class:`Buffer` from :py:func:`buffer` or a symmetric tensor from
:py:func:`~ishmem4py.torch.tensor`; the local side may be any contiguous
buffer, including ``bytes``, ``bytearray``, and ``memoryview``.

To transfer part of an allocation, slice the buffer — ``ishmem.put(dst[64:],
src, pe=peer)``. The ``dest_offset`` and ``src_offset`` arguments do the same
thing and predate :py:meth:`Buffer.view`; they are retained for compatibility.

Nothing here waits for completion. Use :py:func:`quiet` before relying on
transferred data, and :py:func:`fence` when ordering alone is enough — both are
documented under :ref:`ishmem4py_memory_ordering`.

Passing ``queue=`` routes the transfer through a SYCL queue instead of issuing
it on the host, which is the path XPU workflows use with a
``torch.xpu.Stream``. Completion stays host-driven regardless. Where PyTorch is
not available, :py:class:`Queue` supplies an equivalent queue of its own.
Enqueue :py:func:`quiet` on the same queue, then call ``stream.synchronize()``
or ``queue.wait()`` before relying on completion on the host.

Queued transfers borrow the supplied storage without copying it. Read-only
Python sources such as ``bytes`` and read-only ``memoryview`` objects are
rejected because their conversion would create a temporary copy. They remain
supported by ``put`` without a queue. The caller must retain the backing
allocations without freeing, resizing, or replacing their storage until
completion. Sources must not be modified and destinations must not be read
or written while the transfer uses them, including through aliases. See
:ref:`ishmem4py_queued_buffer_lifetime` for the full contract and completion
example. Before submitting a nonempty queued transfer, the native bridge checks
that the local buffer is accessible to the queue's device. Compatible device,
host, and shared USM allocations are accepted. Ordinary CPU buffers, including
``bytearray`` objects and ordinary CPU tensors, are rejected with
:py:class:`IshmemError` unless the device supports USM system allocations.
Omit ``queue`` to transfer ordinary CPU buffers through the host path.
This check applies even when Intel® SHMEM would select a host task for the queue,
so buffer validity does not depend on the job's topology. Empty transfers submit
no work and do not require device-accessible storage; the other Python argument
and read-only-source checks still apply.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   put
   get
   putmem
   getmem
   Queue

Routines
^^^^^^^^

.. autofunction:: put

.. autofunction:: get

.. autofunction:: putmem

.. autofunction:: getmem

Queues
^^^^^^

.. autoclass:: Queue
   :members:
