"""Black-box fake personal world (mail, calendar, web, search, browser, proxy)."""

from __future__ import annotations

from .backend import WorldBackend, WorldEndpoints
from .gws_shim import ensure_gws_shim
from .http_sites import WorldHttpServer
from .mcp_server import McpServer
from .proxy import RoutingProxy
from .state import WorldState

__all__ = [
    "McpServer",
    "RoutingProxy",
    "WorldBackend",
    "WorldEndpoints",
    "WorldHttpServer",
    "WorldState",
    "ensure_gws_shim",
]
