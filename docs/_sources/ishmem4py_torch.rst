.. _ishmem4py_torch:

------------------------------------------
Torch/XPU Interoperability (ishmem4py)
------------------------------------------

.. currentmodule:: ishmem4py.torch

Symmetric memory allocated directly as ``torch.Tensor`` objects.

:py:func:`tensor` is the symmetric-heap counterpart to
:py:func:`ishmem4py.buffer`: the result is an ordinary ``torch.Tensor`` usable
with torch operations, whose storage happens to live in the Intel® SHMEM heap.
That makes it accepted directly by :py:func:`ishmem4py.put`,
:py:func:`ishmem4py.get`, and the collectives, with no staging through host
buffers.

Each PE uses the device selected by :py:func:`ishmem4py.init` for all symmetric
allocations. Select it with ``ishmem.init(device_id=...)``; :py:func:`tensor`
has no device argument. Changing PyTorch's current device does not move the
symmetric heap, and allocating a symmetric tensor preserves that current device.

Symmetric tensors are released with :py:func:`ishmem4py.free`, like every other
symmetric allocation, and must all be released before
:py:func:`ishmem4py.finalize`. :py:func:`free_tensor` is an alias for it, kept
for symmetry with :py:func:`tensor`.

Freeing empties the tensor in place — zero elements, null ``data_ptr()`` — so
that what is left cannot be read or written against released memory. Views the
caller took of it name the same storage but cannot be reached from the free, and
are left dangling; do not use them afterwards.

Queued RMA borrows tensor storage without retaining the tensor until
completion. Keep its owner alive, do not resize or replace its storage
(``resize_()`` or ``set_()``), and do not free symmetric storage while queued
work still uses it. A view or another reference does not protect against
explicitly freeing the underlying allocation. These requirements and the
rules for accessing pending source and destination ranges are described in
:ref:`ishmem4py_queued_buffer_lifetime`.

Tensors and buffers
^^^^^^^^^^^^^^^^^^^

A symmetric tensor is a view over an ordinary symmetric
:py:class:`ishmem4py.Buffer` — the same allocation, named two ways.
:py:func:`buffer_of` goes from tensor to buffer and
:py:meth:`ishmem4py.Buffer.as_tensor` goes back, neither copying:

.. code-block:: python

   t = ishmem.tensor((1024,), dtype=torch.float32)

   buf = ishmem.buffer_of(t)            # the Buffer behind the tensor
   window = buf.peer(pe=1)              # reach peer windows from a tensor
   rows = ishmem.buffer_of(t[64:128])   # a slice resolves to a LOCAL view

Because both name one allocation, either form can be passed wherever a
symmetric operand is expected, and :py:func:`ishmem4py.free` accepts both.

Availability
^^^^^^^^^^^^

These helpers require PyTorch with XPU support at run time, and raise
``RuntimeError`` if it is missing. They need no special build: storage is
adopted through DLPack, so symmetric tensors require no PyTorch C++ extension.

Equivalent wrappers are available at the top level: ``ishmem4py.tensor``
delegates to ``ishmem4py.torch.tensor``. These wrappers import PyTorch lazily,
so a plain ``import ishmem4py`` never pays for it.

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

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   tensor
   buffer_of
   free_tensor
   tensor_base
   is_symmetric_tensor

Routines
^^^^^^^^

.. autofunction:: tensor

.. autofunction:: buffer_of

.. autofunction:: free_tensor

.. autofunction:: tensor_base

.. autofunction:: is_symmetric_tensor
