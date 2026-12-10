.. _ishmem4py_collectives:

------------------------------
Collectives (ishmem4py)
------------------------------

.. currentmodule:: ishmem4py

Synchronization and data-movement operations across a team.

Every routine here is collective: all PEs in the team must call it, the same
number of times and in the same order, with equivalent arguments. Sources and
destinations must be symmetric objects — a :py:class:`Buffer` from
:py:func:`buffer`, a view or slice of one, or a symmetric tensor from
:py:func:`~ishmem4py.torch.tensor` — and ``team`` defaults to
:py:data:`TEAM_WORLD`.

The synchronization routines come in pairs. :py:func:`barrier_all` and
:py:func:`barrier` complete outstanding RMA operations before returning;
:py:func:`sync_all` and :py:func:`sync` are rendezvous only, and need
:py:func:`~ishmem4py.quiet` alongside them if the data must also be visible.

Intel® SHMEM exposes no host-side primitive for :py:func:`reducescatter`, so
``ishmem4py`` implements it on top of :py:func:`reduce`, which makes it
collective in the allocation sense as well.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   barrier_all
   barrier
   sync_all
   sync
   broadcast
   collect
   fcollect
   alltoall
   reduce
   reducescatter

Synchronization
^^^^^^^^^^^^^^^

.. autofunction:: barrier_all

.. autofunction:: barrier

.. autofunction:: sync_all

.. autofunction:: sync

Data Movement
^^^^^^^^^^^^^

.. autofunction:: broadcast

.. autofunction:: collect

.. autofunction:: fcollect

.. autofunction:: alltoall

Reductions
^^^^^^^^^^

.. autofunction:: reduce

.. autofunction:: reducescatter
