.. _ishmem4py:

---------------------
Overview and Contents
---------------------

``ishmem4py`` provides a Python interface for Intel(R) SHMEM.  Currently,
``ishmem4py`` supports only host-initiated operations.

.. currentmodule:: ishmem4py

Import styles:

.. code-block:: python

   import ishmem4py as ishmem
   # or
   import ishmem4py.core as ishmem

API Reference
^^^^^^^^^^^^^

The full reference — signatures, parameter types, return values, and the
exceptions each routine raises — is split by topic, mirroring the Intel® SHMEM
API chapters:

- :ref:`ishmem4py_setup` — :py:func:`init`, :py:func:`finalize`,
  :py:func:`init_status`, :py:func:`my_pe`, :py:func:`n_pes`,
  :py:func:`get_version`, :py:func:`info_get_name`
- :ref:`ishmem4py_memory` — :py:func:`buffer`, :py:func:`free`,
  :py:func:`get_peer_buffer`, :py:class:`Buffer`, :py:class:`BufferKind`
- :ref:`ishmem4py_rma` — :py:func:`put`, :py:func:`get`, :py:func:`putmem`,
  :py:func:`getmem`
- :ref:`ishmem4py_collectives` — :py:func:`barrier_all`, :py:func:`broadcast`,
  :py:func:`collect`, :py:func:`fcollect`, :py:func:`alltoall`,
  :py:func:`reduce`, :py:func:`reducescatter`
- :ref:`ishmem4py_teams` — :py:data:`TEAM_WORLD`, :py:func:`team_my_pe`,
  :py:func:`team_n_pes`, :py:func:`team_translate_pe`, :py:func:`team_sync`
- :ref:`ishmem4py_memory_ordering` — :py:func:`fence`, :py:func:`quiet`
- :ref:`ishmem4py_torch` — :py:func:`~ishmem4py.torch.tensor`,
  :py:func:`~ishmem4py.torch.buffer_of`
- :ref:`ishmem4py_types` — :py:exc:`IshmemError`, :py:exc:`IshmemStateError`

Build, Install, and Test
^^^^^^^^^^^^^^^^^^^^^^^^

- :ref:`ishmem4py_building` — ``BUILD_PYTHON_BINDINGS`` and the other CMake
  variables, ``pip`` installation from the build tree, editable installs
- :ref:`ishmem4py_testing` — which tests get registered, the source-tree test
  environment, and running the suite

Basic Example
^^^^^^^^^^^^^

.. literalinclude:: ../../ishmem4py/examples/init_fini.py
   :language: python

RMA Example
^^^^^^^^^^^

.. literalinclude:: ../../ishmem4py/examples/ring_put_get.py
   :language: python

Memory Model
^^^^^^^^^^^^

``ishmem4py`` keeps symmetric allocations as explicit :py:class:`Buffer` objects instead of
exposing the symmetric heap as a general Python buffer.
That is deliberate:

- Intel® SHMEM symmetric memory may not be directly host-accessible in every runtime mode.
- Explicit ``put`` and ``get`` calls are the portable host-side mechanism.
- Python can still use ordinary local buffers such as ``bytes``, ``bytearray``, and
  ``memoryview`` as the source or destination for host-initiated RMA.

A :py:class:`Buffer` can be sliced into views, asked for a directly addressable window onto a
peer, used as a context manager, and exported to any DLPack consumer.
See :ref:`ishmem4py_memory` for what each kind of buffer owns.

Example:

.. code-block:: python

   ishmem.init()
   try:
       buf = ishmem.buffer(16)
       buf.write(b"abcd")

       host = bytearray(16)
       ishmem.get(host, buf, pe=ishmem.my_pe())
   finally:
       ishmem.free(buf)
       ishmem.finalize()

When multiple XPU devices are visible to a process, pass ``device_id=...`` to
``ishmem.init(...)`` to select the visible device ordinal for Intel® SHMEM.
``device_id`` may be an integer visible-device ordinal, a string like
``"xpu:3"``, or a ``torch.device("xpu", 3)``:

.. code-block:: python

   local_rank = int(os.environ["MPI_LOCALRANKID"])
   ishmem.init(device_id=local_rank)

Device selection applies to the lifetime of Intel® SHMEM in that PE. All
``ishmem.buffer(...)`` and ``ishmem.tensor(...)`` allocations use that device;
neither accepts an allocation-time device argument. Changing PyTorch's current
device does not change the symmetric heap's device.

Torch/XPU interop is available whenever PyTorch with XPU support is installed.
Those helpers allocate symmetric memory directly as ``torch.Tensor`` objects backed by the
Intel® SHMEM heap, which is useful for host-driven one-sided XPU workflows:

.. code-block:: python

   import torch
   import ishmem4py as ishmem

   ishmem.init()
   try:
       src = ishmem.tensor((4,), dtype=torch.float32)
       dst = ishmem.tensor((4,), dtype=torch.float32)

       src.fill_(7.0)
       stream = torch.xpu.current_stream()
       ishmem.put(dst, src, pe=ishmem.my_pe(), queue=stream)
       ishmem.quiet(queue=stream)
       stream.synchronize()
   finally:
       ishmem.free(dst)
       ishmem.free(src)
       ishmem.finalize()

A symmetric tensor is a view over an ordinary symmetric :py:class:`Buffer`, so the two are
interchangeable as operands and :py:func:`free` accepts either.
``ishmem.buffer_of(t)`` returns the :py:class:`Buffer` behind a tensor or a slice of one, and
:py:meth:`Buffer.as_tensor` goes the other way; neither copies.

The top-level module exposes ``tensor``, ``buffer_of``, ``free_tensor``, ``tensor_base``, and
``is_symmetric_tensor`` lazily so that plain ``import ishmem4py`` does not require importing
PyTorch up front.

Queue-Based RMA
^^^^^^^^^^^^^^^

``ishmem4py.put`` and ``ishmem4py.get`` accept an optional ``queue=...`` argument for
host-initiated queue-based Intel® SHMEM operations.
This is intended for XPU workflows that pass a ``torch.xpu.Stream`` or a raw SYCL queue handle.

Normal host APIs are loaded directly from Intel® SHMEM's native ``libishmem_host.so``.
Queue-based RMA is one of two exceptions: it is routed through ``_ishmem4py_queue.so``, a small
C ABI bridge for the C++ ``sycl::queue`` entry points.
The other is :py:func:`get_version`, which reads the Intel® SHMEM version macros through
``_ishmem4py_version.so``.

``ishmem.quiet(queue=stream)`` calls native ``ishmemx_quiet_on_queue``
and returns without waiting. Later work on the same in-order stream follows queued quiet.
Call ``stream.synchronize()`` afterward when completion is needed on the host.
For an ``ishmem4py.Queue``, use ``queue.wait()`` instead.
Without a queue, ``ishmem.quiet()`` calls native host quiet immediately and blocks for
completion; it does not wait for unfinished queue submissions.

Example:

.. code-block:: python

   stream = torch.xpu.Stream()
   ishmem.get(dst, src, pe=peer, queue=stream)
   ishmem.quiet(queue=stream)
   stream.synchronize()

Collectives and Teams
^^^^^^^^^^^^^^^^^^^^^

World-team collectives are available directly from Python:

.. code-block:: python

   reduce_src = ishmem.buffer(4)
   reduce_dst = ishmem.buffer(4, zero=True)

   reduce_src.write((ishmem.my_pe() + 1).to_bytes(4, "little", signed=True))
   ishmem.reduce("sum", reduce_dst, reduce_src, dtype="int32")

``reducescatter`` is also available.
Intel® SHMEM does not currently expose a host-side primitive for it, so ``ishmem4py`` implements
that operation as a small software fallback on top of ``reduce``.

The binding also exposes team objects and team query or synchronization routines.
Those APIs use Intel® SHMEM handles.

Limitations
^^^^^^^^^^^
Intel® SHMEM's Python bindings currently only support host-initiated operations.
The Python layer may also have slightly more overhead than the original C++ API.
Not all Intel® SHMEM API functions are currently implemented.
