.. _ishmem4py_teams:

------------------------
Teams (ishmem4py)
------------------------

.. currentmodule:: ishmem4py

Team handles, team-relative queries, and team synchronization.

A team is a subset of PEs with its own rank numbering. Every routine that
accepts a ``team`` argument also accepts a bare integer handle, or ``None`` to
mean :py:data:`TEAM_WORLD`. Ranks reported by :py:func:`team_my_pe` are
relative to the team, and differ from the global rank
:py:func:`~ishmem4py.my_pe` reports for every team other than
:py:data:`TEAM_WORLD`; :py:func:`team_translate_pe` converts between them.

The Python surface exposes the predefined teams only. Dynamic team creation
(``ishmem_team_split_strided`` and friends) is not part of the current
bindings.

Summary
^^^^^^^

.. autosummary::
   :nosignatures:

   TEAM_WORLD
   TEAM_SHARED
   TEAM_INVALID
   team_my_pe
   team_n_pes
   team_translate_pe
   team_sync

Predefined Teams
^^^^^^^^^^^^^^^^

The predefined teams are :py:class:`Team` instances. They are declared
explicitly here rather than pulled from the source, because ``autodata``
resolves a re-exported constant to the docstring of its value's class.

.. py:data:: TEAM_WORLD
   :type: Team
   :value: Team(handle=0, name='TEAM_WORLD')

   Team containing every PE in the job. Used whenever a ``team`` argument is
   ``None``, and the team whose numbering :py:func:`~ishmem4py.my_pe` and
   :py:func:`~ishmem4py.n_pes` report.

.. py:data:: TEAM_SHARED
   :type: Team
   :value: Team(handle=1, name='TEAM_SHARED')

   Team containing the PEs that share a physical node with the calling PE.
   Useful for splitting work between intra-node and inter-node communication.

.. py:data:: TEAM_INVALID
   :type: Team
   :value: Team(handle=-1, name='TEAM_INVALID')

   Sentinel denoting an invalid or nonexistent team. Team routines report
   failure by returning this rather than by raising, and
   :py:attr:`Team.valid` is ``False`` for it alone.

Routines
^^^^^^^^

.. autofunction:: team_my_pe

.. autofunction:: team_n_pes

.. autofunction:: team_translate_pe

.. autofunction:: team_sync

Types
^^^^^

.. autoclass:: Team
   :members:
