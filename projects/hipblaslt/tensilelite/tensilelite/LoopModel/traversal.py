# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compatibility re-export of the structural :mod:`geometry` API."""

from . import geometry as _geometry
from .geometry import *  # noqa: F401,F403

# ``import *`` omits leading-underscore structural helpers used by older callers.
for _name in dir(_geometry):
    if _name.startswith("_") and not _name.startswith("__"):
        globals()[_name] = getattr(_geometry, _name)
del _name, _geometry
