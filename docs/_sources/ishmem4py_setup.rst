.. _ishmem4py_setup:

------------------------------------------
Library Setup, Exit, and Query (ishmem4py)
------------------------------------------

.. currentmodule:: ishmem4py

Routines that start and stop Intel® SHMEM, and that report what the process is
running against.

:py:func:`init` must be called by every PE before any other routine that
touches the runtime, and :py:func:`finalize` releases it. Both are collective.
Initialization state is tracked per process and is not recoverable after
finalization, so :py:func:`init_status` never returns to
:py:attr:`InitStatus.UNINITIALIZED` once the process has moved on.

:py:func:`get_version` is the exception to the "initialize first" rule: it
reads compile-time version macros through a native shim rather than entering
the library, so it works before :py:func:`init`.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   init
   finalize
   init_status
   my_pe
   n_pes
   get_version
   info_get_name

Routines
^^^^^^^^

.. autofunction:: init

.. autofunction:: finalize

.. autofunction:: init_status

.. autofunction:: my_pe

.. autofunction:: n_pes

.. autofunction:: get_version

.. autofunction:: info_get_name

Types
^^^^^

.. autoclass:: InitStatus
   :members:
   :undoc-members:

.. autoclass:: Version
   :members:
