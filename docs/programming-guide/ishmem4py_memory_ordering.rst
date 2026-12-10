.. _ishmem4py_memory_ordering:

----------------------------------
Memory Ordering (ishmem4py)
----------------------------------

.. currentmodule:: ishmem4py

Ordering and completion of outstanding RMA operations.

:py:func:`fence` orders operations without waiting for them: puts issued before
it become visible to a given destination PE before puts issued after it, per
destination PE. :py:func:`quiet` ensures local and remote completion. Without
a queue it calls native host quiet immediately and blocks for completion;
it does not wait for unfinished queue submissions. With ``queue=...`` it
calls native ``ishmemx_quiet_on_queue`` and returns without waiting.
Wait on that queue afterward for host-visible completion: ``queue.wait()``
for :py:class:`Queue`, or ``stream.synchronize()`` for a ``torch.xpu.Stream``.

Queued quiet participates in Intel® SHMEM's per-queue ordering, including on
out-of-order queues. Other application work needs explicit synchronization
on out-of-order queues. Wait for queued quiet before dependent host
collectives, freeing buffers, or finalizing Intel® SHMEM.

Neither routine synchronizes PEs. Reaching a point where every PE agrees the
data has landed additionally requires a collective such as
:py:func:`~ishmem4py.barrier_all`.

.. _ishmem4py_queued_buffer_lifetime:

Buffer lifetime for queued operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Passing ``queue=`` to :py:func:`put` or :py:func:`get` submits work that may
execute after the Python call returns. This also applies to ``putmem``,
``getmem``, :py:meth:`Buffer.copy_to`, and :py:meth:`Buffer.copy_from` when
given a queue. Submission borrows the buffer addresses; it does not copy the
data or retain Python references to the operands until completion.

The caller must satisfy the following requirements until the operations using
the storage have completed:

* Keep the backing allocations alive. Retain the objects that own externally
  allocated storage, including the owners of tensor views and memoryviews.
  Passing a temporary expression is unsafe if its storage can be released
  before the queued work finishes.
* Keep the storage address and extent stable. Do not resize, reallocate, or
  replace the backing storage, including through an alias. For example, do
  not resize a ``bytearray`` or call tensor ``resize_()`` or ``set_()`` on
  storage still used by queued work.
* Do not explicitly release the allocation with :py:func:`free`,
  :py:meth:`Buffer.close`, or by exiting its ``with`` block. Keeping a Python
  reference to a symmetric buffer or tensor does not prevent an explicit free.
* Do not modify a source range while a transfer may read it, or read or write
  a destination range while a transfer may write it. These rules apply to
  accesses through every alias, on the host, on other queues, and on other
  PEs. Dependent device work must be ordered after the transfer's completion.

For host-visible completion, enqueue :py:func:`quiet` on the same queue as
the transfers, then wait for that queue. For example, with live, compatible
``src`` and ``dst`` allocations:

.. code-block:: python

   q = ishmem.Queue()
   ishmem.put(dst, src, pe=peer, queue=q)
   # Keep src and dst alive with unchanged storage while the work is pending.
   ishmem.quiet(queue=q)
   q.wait()
   # This transfer is complete; it no longer uses src or dst.

For a ``torch.xpu.Stream``, use ``stream.synchronize()`` after
``ishmem.quiet(queue=stream)``. Calling queued ``quiet`` alone only submits
the completion operation. Host ``quiet()`` without a queue does not wait for
unfinished queue submissions, and releasing the queue object is not a wait.
If several queues use an allocation, complete its outstanding uses on all of
them before releasing or repurposing the storage. Coordinate with other PEs
as well before releasing symmetric storage that they may still access;
completion on one queue does not wait for other PEs' independent operations.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   fence
   quiet

Routines
^^^^^^^^

.. autofunction:: fence

.. autofunction:: quiet
