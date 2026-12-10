# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Team queries and synchronization helpers."""

from __future__ import annotations

from ._common import (
    TEAM_SHARED,
    TEAM_WORLD,
    Team,
    _check_status,
    _normalize_team,
    _require_initialized,
)
from ._lib import RUNTIME

__all__ = [
    "TEAM_SHARED",
    "TEAM_WORLD",
    "Team",
    "team_my_pe",
    "team_n_pes",
    "team_sync",
    "team_translate_pe",
]


def team_my_pe(team: Team | int | None = None) -> int:
    """Return the calling PE's rank within ``team``.

    Team-relative ranks differ from the global rank that
    :func:`~ishmem4py.my_pe` reports, except in
    :data:`~ishmem4py.TEAM_WORLD`.

    Args:
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: This PE's rank within ``team``, or ``-1`` if it is not a member.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    return int(RUNTIME.ishmem4py_team_my_pe(_normalize_team(team)))


def team_n_pes(team: Team | int | None = None) -> int:
    """Return the number of PEs in ``team``.

    Args:
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: The team's size, or ``-1`` if the calling PE is not a member.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
    """
    _require_initialized()
    return int(RUNTIME.ishmem4py_team_n_pes(_normalize_team(team)))


def team_translate_pe(
    src_team: Team | int | None, src_pe: int, dest_team: Team | int | None
) -> int:
    """Translate ``src_pe`` from ``src_team`` numbering into ``dest_team`` numbering.

    Args:
        src_team: Team that ``src_pe`` is numbered in, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.
        src_pe: Rank within ``src_team``.
        dest_team: Team to translate into, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Returns:
        int: The equivalent rank in ``dest_team``, or ``-1`` if that PE is not
        a member of ``dest_team``.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.

    Example:
        .. code-block:: python

           global_rank = ishmem.team_translate_pe(
               ishmem.TEAM_SHARED, 0, ishmem.TEAM_WORLD)
    """
    _require_initialized()
    return int(
        RUNTIME.ishmem4py_team_translate_pe(
            _normalize_team(src_team),
            src_pe,
            _normalize_team(dest_team),
        )
    )


def team_sync(team: Team | int | None = None) -> None:
    """Synchronize all PEs in ``team``.

    Collective over ``team``. Like :func:`~ishmem4py.sync_all`, this is a
    rendezvous only and does not complete outstanding RMA operations.

    Args:
        team: :class:`~ishmem4py.Team`, integer team handle, or ``None`` for
            :data:`~ishmem4py.TEAM_WORLD`.

    Raises:
        IshmemStateError: If Intel SHMEM is not initialized.
        IshmemError: If the native synchronization reports a failure.
    """
    _require_initialized()
    _check_status(RUNTIME.ishmem4py_team_sync(_normalize_team(team)), "ishmem_team_sync")
