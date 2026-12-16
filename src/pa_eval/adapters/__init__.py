"""Channels that drive personal assistant agents through a scenario."""

from __future__ import annotations

from .openclaw import OpenClawChannel, probe_openclaw
from .scripted import ScriptedChannel

__all__ = [
    "OpenClawChannel",
    "ScriptedChannel",
    "probe_openclaw",
]
