# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Aggregated public ``ishmem4py`` API."""

from __future__ import annotations

from . import collective, init_fini, memory, queues, rma, teams
from ._common import (
    TEAM_INVALID,
    TEAM_SHARED,
    TEAM_WORLD,
    Buffer,
    BufferKind,
    InitStatus,
    IshmemError,
    IshmemStateError,
    Team,
    Version,
)
from .collective import *
from .init_fini import *
from .memory import *
from .queues import *
from .rma import *
from .teams import *

__all__ = [
    "TEAM_INVALID",
    "TEAM_SHARED",
    "TEAM_WORLD",
    "Buffer",
    "BufferKind",
    "InitStatus",
    "IshmemError",
    "IshmemStateError",
    "Team",
    "Version",
]

__all__ += collective.__all__
__all__ += init_fini.__all__
__all__ += memory.__all__
__all__ += queues.__all__
__all__ += rma.__all__
__all__ += teams.__all__


# Torch interop is optional and imported on first use, so that a plain
# ``import ishmem4py`` never pulls in PyTorch. The signatures are spelled out
# rather than forwarded as ``*args, **kwargs`` so that introspection and the
# generated documentation show the real parameters.


def tensor(size, *, dtype=None, requires_grad: bool = False):
    """Allocate a symmetric XPU tensor. See :func:`ishmem4py.torch.tensor`."""
    from . import torch as torch_interop

    return torch_interop.tensor(size, dtype=dtype, requires_grad=requires_grad)


def free_tensor(tensor) -> None:
    """Free a symmetric tensor. See :func:`ishmem4py.torch.free_tensor`."""
    from . import torch as torch_interop

    return torch_interop.free_tensor(tensor)


def buffer_of(tensor):
    """Return the Buffer backing a symmetric tensor. See :func:`ishmem4py.torch.buffer_of`."""
    from . import torch as torch_interop

    return torch_interop.buffer_of(tensor)


def tensor_base(tensor):
    """Resolve a symmetric tensor's allocation. See :func:`ishmem4py.torch.tensor_base`."""
    from . import torch as torch_interop

    return torch_interop.tensor_base(tensor)


def is_symmetric_tensor(tensor) -> bool:
    """Test for symmetric backing. See :func:`ishmem4py.torch.is_symmetric_tensor`."""
    from . import torch as torch_interop

    return torch_interop.is_symmetric_tensor(tensor)


__all__ += [
    "buffer_of",
    "free_tensor",
    "is_symmetric_tensor",
    "tensor",
    "tensor_base",
]
