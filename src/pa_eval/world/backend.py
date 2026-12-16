"""Abstract WorldBackend protocol so local fake worlds and live sandboxes share one contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class WorldEndpoints:
    """Network and tool endpoints exposed by a running WorldBackend."""

    proxy_url: str
    anthropic_proxy_url: str = ""
    mcp_http_url: str | None = None
    mcp_stdio_cmd: tuple[str, ...] = ()
    sites_url: str | None = None
    search_url: str | None = None
    push_url: str | None = None
    control_url: str | None = None
    gws_shim_path: str | None = None
    gws_root_dir: str | None = None
    # Gmail REST API: clients set their root URL to google_api_url (Gmail under /gmail/v1/) and use one
    # google_accounts entry ({account, email, access_token, refresh_token}) per mailbox; google_token_url
    # refreshes an access token like oauth2.googleapis.com/token.
    # HTTPS: the world's per-run CA certificate (trust it per process) and the TLS port of sites and APIs.
    ca_cert_path: str | None = None
    https_port: int = 0
    # The world's forward proxy: set it as HTTPS_PROXY/HTTP_PROXY (with NO_PROXY=127.0.0.1,localhost) to reach
    # world hosts by their real names, including Google's API hosts. Every other host is refused.
    https_proxy_url: str | None = None
    google_api_url: str | None = None
    google_token_url: str | None = None
    google_accounts: tuple[dict[str, str], ...] = ()
    site_hosts: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


class WorldBackend(Protocol):
    """Contract implemented by LocalWorldBackend (v1) and future LiveSandboxWorldBackend."""

    @property
    def start_ms(self) -> int: ...

    def start(self) -> WorldEndpoints: ...

    def current_endpoints(self) -> WorldEndpoints: ...

    def seed(self, world_spec: dict[str, Any]) -> None: ...

    def configure_reference(self, ref_doc: dict[str, Any]) -> None: ...

    def advance_clock(self, new_virtual_ms: int) -> None: ...

    def is_stalled(self) -> bool: ...

    def wait_for_request(self, gate: str, timeout_sec: float) -> bool: ...

    def release_request(self, gate: str) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...

    def stop(self) -> None: ...
