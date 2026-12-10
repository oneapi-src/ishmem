.. _ishmem4py_memory:

----------------------------------
Memory Management (ishmem4py)
----------------------------------

.. currentmodule:: ishmem4py

Allocation and release of symmetric heap storage.

:py:func:`buffer` is the only allocator in the Python surface; it covers both
``ishmem_malloc`` and ``ishmem_calloc`` through its ``zero`` keyword.
Allocation and release are collective: every PE must call :py:func:`buffer` and
:py:func:`free` the same number of times and in the same order, because that is
what places the allocations at matching offsets across PEs.

The Buffer object
^^^^^^^^^^^^^^^^^

Everything symmetric is a :py:class:`Buffer`. Symmetric memory is not exposed as
a Python buffer, since it is not host-dereferenceable in every runtime mode, so
move data with :py:meth:`Buffer.read` and :py:meth:`Buffer.write`, buffer to
buffer with :py:meth:`Buffer.copy_to` and :py:meth:`Buffer.copy_from`, hand the
object to the :ref:`RMA routines <ishmem4py_rma>`, or export it to a framework
with :py:meth:`Buffer.__dlpack__`. For symmetric storage that is also a
``torch.Tensor``, see :ref:`ishmem4py_torch`.

:py:class:`Buffer` records an address
(:py:attr:`~Buffer.handle`), a :py:attr:`~Buffer.size`, and the
:py:attr:`~Buffer.memory_resource` that produced them. It is constructed through
:py:meth:`~Buffer.from_handle` rather than by calling the class itself.
The accessibility properties — :py:attr:`~Buffer.is_device_accessible`,
:py:attr:`~Buffer.is_host_accessible`, :py:attr:`~Buffer.is_managed`,
:py:attr:`~Buffer.is_mapped` — describe how the storage can be accessed.
Symmetric heap storage has the following requirements and operations:

* Allocation and release are **collective**, so nothing is ever released
  implicitly. A free that ran on one PE and not another would hang the job, so
  ``ishmem4py`` requires :py:func:`free`, :py:meth:`Buffer.close`, or a ``with``
  block, and :py:func:`~ishmem4py.finalize` reports anything still live.
* The ``queue`` argument is ignored by allocation and release: they are host
  operations that no queue orders. Before freeing an allocation or exiting
  its ``with`` block, complete all queued operations that use its storage,
  including through views or tensors. See :ref:`ishmem4py_queued_buffer_lifetime`.
* :py:attr:`~Buffer.kind`, :py:meth:`~Buffer.view` and slicing,
  :py:meth:`~Buffer.peer`, :py:meth:`~Buffer.read`, :py:meth:`~Buffer.write`,
  and :py:meth:`~Buffer.as_tensor` describe and manipulate the storage.
  :py:func:`get_peer_buffer` provides direct access to a peer's allocation
  when supported by the runtime and topology.

A buffer's :py:attr:`~Buffer.kind` says what it refers to and who owns the
storage:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Kind
     - Meaning
   * - ``SYMMETRIC``
     - An allocation of this PE's symmetric heap, from :py:func:`buffer`.
       Freeing it releases the storage.
   * - ``PEER``
     - A directly addressable window onto a peer's copy, from
       :py:func:`get_peer_buffer`. Device kernels load and store through
       :py:attr:`~Buffer.handle` with no RMA call. Freeing it does nothing.
   * - ``LOCAL``
     - A sub-range of another buffer, from :py:meth:`Buffer.view` or a slice.
       Freeing it releases the whole :py:attr:`~Buffer.base` allocation.

Views and peer windows borrow their storage rather than owning it: they name the
allocation they came from as their :py:attr:`~Buffer.owner`, and report
:py:attr:`~Buffer.freed` as soon as it is released — so a window left over from
a freed allocation raises instead of reading memory that is no longer there. An
allocation has no :py:attr:`~Buffer.owner`;
:py:attr:`~Buffer.base` is the same relation with the allocation itself
substituted for ``None``, so it always names a buffer.

:py:func:`free` closes every handle onto the allocation. A closed handle still
answers :py:attr:`~Buffer.freed` and ``repr()``, and reports a
:py:attr:`~Buffer.size` of zero, but operating on it raises
:py:exc:`IshmemStateError` — and so does reading its :py:attr:`~Buffer.handle`,
which would otherwise hand a stale address to a kernel or a native call long
after the storage went away. A symmetric tensor backed by the allocation is
emptied in place at the same time, for the same reason; see
:ref:`ishmem4py_torch`.

.. code-block:: python

   with ishmem.buffer(1024) as buf:
       header, body = buf[:64], buf[64:]
       header.write(descriptor)

       window = buf.peer(pe=1)
       if window is not None:
           kernel(window.handle)     # device-side stores, no put()

A window's :py:attr:`~Buffer.handle` is what a device kernel dereferences; it is
not part of the calling PE's symmetric heap and is not host-addressable — hence
:py:attr:`~Buffer.is_mapped` and never
:py:attr:`~Buffer.is_host_accessible`. A window is therefore a device-side object
only: :py:meth:`~Buffer.read`, :py:meth:`~Buffer.write`, :py:meth:`~Buffer.fill`,
and the copies raise on one. Reach the same bytes from the host through the local
allocation the window came from, naming the peer explicitly —
``buf.read(4, pe=1)``.

A buffer records where memory lives, not which PE it belongs to. The PE is an
argument to :py:func:`put`, :py:func:`get`, :py:meth:`~Buffer.peer`, and the
copies, and is never carried on the handle.

Slicing and :py:meth:`~Buffer.view` are the idiomatic way to address part of an
allocation. The ``dest_offset`` and ``src_offset`` arguments carried by
:py:func:`put`, :py:func:`get`, and the collectives predate them and are
retained for compatibility.

The heap itself
^^^^^^^^^^^^^^^

:py:class:`IshmemMemoryResource` is the allocator :py:func:`buffer` calls. There
is one per PE, bound to the device selected by :py:func:`init`. Every
:py:class:`Buffer` carries it as its
:py:attr:`~Buffer.memory_resource`, and it is where to ask what the heap is made
of — in particular :py:attr:`~IshmemMemoryResource.is_host_accessible`, which
follows ``ISHMEM_ENABLE_ACCESSIBLE_HOST_HEAP``. Reach it through a buffer rather
than constructing one:

.. code-block:: python

   heap = buf.memory_resource
   heap.is_host_accessible      # False unless the heap is host USM

Peer buffers
^^^^^^^^^^^^

:py:func:`get_peer_buffer` is the Python spelling of ``ishmem_ptr``. Whether a
peer is directly addressable depends on the runtime and the topology, so it
returns ``None`` rather than raising when it is not — treat it as an
optimization to probe for, never something to depend on. :py:func:`ptr` and
:py:func:`ishmem_ptr` are aliases, kept for the C naming.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   buffer
   free
   get_peer_buffer
   ptr
   ishmem_ptr
   IshmemMemoryResource

Routines
^^^^^^^^

.. autofunction:: buffer

.. autofunction:: free

.. autofunction:: get_peer_buffer

.. autofunction:: ptr

.. autofunction:: ishmem_ptr

Types
^^^^^

.. autoclass:: Buffer
   :members:
   :special-members: __dlpack__, __dlpack_device__, __getitem__

.. autoclass:: BufferKind
   :members:

.. autoclass:: IshmemMemoryResource
   :members:
