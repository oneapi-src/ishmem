.. _ishmem4py_types:

--------------------------------
Types and Exceptions (ishmem4py)
--------------------------------

.. currentmodule:: ishmem4py

Exceptions raised across the bindings.

``ishmem4py`` raises :py:exc:`IshmemStateError` for process-state and
object-lifetime mistakes — using the API before :py:func:`init`, finalizing
with allocations still live, touching a freed allocation — and
:py:exc:`IshmemError` when a native routine reports a failure. Both derive from
``RuntimeError``, so ``except RuntimeError`` catches either. Argument
validation raises the ordinary ``TypeError`` and ``ValueError``.

The queue bridge translates synchronous native exceptions into
:py:exc:`IshmemError`. Pending asynchronous failures on an
:py:class:`Queue` are reported by :py:meth:`Queue.wait`; SYCL error messages
include the native error category, code, and diagnostic. Native C++ host
allocation failures (``std::bad_alloc``) raise ``MemoryError`` instead.

Call :py:meth:`Queue.wait` explicitly to receive execution errors; releasing a
queue is nonblocking and its finalizer cannot deliver exceptions to the caller.
Released native queues retain their handlers until :py:func:`finalize` drains
them. Unobserved errors are raised there before Intel® SHMEM is finalized; handle
the error and retry finalization. Always synchronize queues before freeing
buffers used by their pending work.
Catching an error does not guarantee that the queue or device can be reused.
For borrowed queues such as ``torch.xpu.Stream``, submission exceptions crossing
our bridge are translated, while later asynchronous reporting remains governed
by the owner's handler and synchronization API.

Types documented elsewhere: :py:class:`InitStatus` and :py:class:`Version` with
:ref:`ishmem4py_setup`, :py:class:`Buffer` and :py:class:`BufferKind` with
:ref:`ishmem4py_memory`, and :py:class:`Team` with :ref:`ishmem4py_teams`.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   IshmemError
   IshmemStateError

Exceptions
^^^^^^^^^^

.. autoexception:: IshmemError
   :show-inheritance:

.. autoexception:: IshmemStateError
   :show-inheritance:
