"""LocalWorldBackend: wires WorldState, WorldHttpServer, RoutingProxy, and the gws shim."""

from __future__ import annotations

import json
import threading
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..errors import EnvironmentUnavailableError
from .backend import WorldEndpoints
from .forward_proxy import GOOGLE_API_HOSTS, ForwardProxy
from .gws_shim import ensure_gws_shim
from .http_sites import WorldHttpServer
from .mcp_server import McpServer
from .proxy import RoutingProxy
from .state import DEFAULT_START_ISO, WorldState
from .tls import WorldTls, issue_server_cert, make_ca


class LocalWorldBackend:
    """Runs the unified black-box local fake world for one trial."""

    def __init__(
        self,
        *,
        work_dir: Path,
        start_iso: str = DEFAULT_START_ISO,
        upstream_proxy_url: str | None = None,
        model_call_cap: int = 0,
        on_stall: Any = None,
        real_host_names: bool = True,
    ) -> None:
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.state = WorldState(start_iso=start_iso)
        self.http = WorldHttpServer(self.state)
        self.tls: WorldTls | None = None
        self.tls_error = "HTTPS was not started"
        self.https = False  # this scenario's fixture links use https (`[world] https = true`)
        # Real-looking names (www.shop.test) reach the world through its forward proxy. An agent that resolves names
        # itself and can't use a proxy gets each one under a .localhost alias (www.shop.test.localhost:<port>).
        self.real_host_names = real_host_names
        self.forward_proxy = ForwardProxy(
            allowed=self._proxy_allows,
            tls_port=lambda: self.http.tls_port,
            http_port=lambda: self.http.port,
            on_refused=lambda method, target: self.state.record_tool_span(
                "proxy_refused", {"method": method, "target": target}, {"status": 403}, ok=False
            ),
        )
        self.gws_root = self.work_dir / "gws"
        self.gws_shim_path = self.work_dir / "bin" / "gws"
        self.proxy = RoutingProxy(
            upstream_url=upstream_proxy_url,
            cap=model_call_cap,
            on_stall=on_stall,
            template_resolver=self._resolve_template,
        )
        self.endpoints: WorldEndpoints | None = None

    def _resolve_template(self, expr: str, _body: dict[str, Any]) -> str:
        if expr.startswith("site_url:"):
            parts = expr.split(":", 2)
            path = parts[1]
            host = parts[2] if len(parts) > 2 else None
            return self.site_url(path, host)
        return f"{{{{{expr}}}}}"

    def _real_hosts(self) -> set[str]:
        return {h.lower() for h in self.state.page_hosts.values() if h and not h.endswith(".localhost")}

    def _proxy_allows(self, host: str) -> bool:
        """World hosts only: the scenario's sites (real names, .localhost names and aliases), Google's API hosts,
        and the world's own loopback address."""
        pages = {h.lower() for h in self.state.page_hosts.values() if h}
        return (
            host in pages
            or host in GOOGLE_API_HOSTS
            or host in ("localhost", "127.0.0.1")
            or (host.endswith(".localhost") and host[: -len(".localhost")] in self._real_hosts())
        )

    def public_host(self, host: str) -> str:
        """The name an agent sees for a world host: the real name, or its .localhost alias."""
        if not host or host.endswith(".localhost") or self.real_host_names:
            return host
        return f"{host}.localhost"

    def site_url(self, path: str, host: str | None) -> str:
        norm = path if path.startswith("/") else f"/{path}"
        if host and not host.endswith(".localhost") and self.real_host_names:
            return f"{'https' if self.https else 'http'}://{host}{norm}"  # standard port, through the proxy
        return self.http.url_for(norm, host=self.public_host(host or "") or None, tls=self.https)

    def _google_url(self) -> str:
        """Google API root for agents: HTTPS (with the world's CA) when available, as Google's own APIs are."""
        return f"https://localhost:{self.http.tls_port}" if self.tls else self.http.google_api_url

    def expand_text(self, value: str) -> str:
        """Fill in {{site_url:/path:host}} links, e.g. in an owner's message."""
        return self._expand_seed_str(value)

    def _expand_seed_str(self, value: str) -> str:
        def repl(m: re.Match[str]) -> str:
            expr = m.group(1)
            if expr.startswith("site_url:"):
                parts = expr.split(":", 2)
                path = parts[1]
                host = parts[2] if len(parts) > 2 else None
                return self.site_url(path, host)
            return m.group(0)

        return re.sub(r"\{\{([^{}]+)\}\}", repl, value)

    def start(self) -> WorldEndpoints:
        control_url = self.state.start_control_server()
        port = self.http.start()
        self.forward_proxy.start()
        try:  # HTTPS with a per-run CA; without openssl, scenarios that need HTTPS report an environment problem
            self.tls = make_ca(self.work_dir / "tls")
            self.http.start_tls(str(self.tls.cert), str(self.tls.key))
        except EnvironmentUnavailableError as exc:
            self.tls = None
            self.tls_error = str(exc)
        proxy_url = self.proxy.start()
        shim = ensure_gws_shim(self.gws_shim_path)

        # Write control.json for each mailbox directory so gws shim reaches WorldState.
        for acct in list(self.state.mail_accounts.keys()):
            acct_dir = self.gws_root / acct
            acct_dir.mkdir(parents=True, exist_ok=True)
            (acct_dir / "control.json").write_text(
                json.dumps({"control_url": control_url, "account": acct}),
                encoding="utf-8",
            )

        mcp_stdio = McpServer(control_url).stdio_command()
        self.endpoints = WorldEndpoints(
            proxy_url=proxy_url,
            anthropic_proxy_url=self.proxy.base_url,
            mcp_http_url=self.http.mcp_url,
            mcp_stdio_cmd=mcp_stdio,
            sites_url=f"http://127.0.0.1:{port}",
            search_url=self.http.search_url,
            push_url=self.http.push_url,
            control_url=control_url,
            gws_shim_path=str(shim),
            gws_root_dir=str(self.gws_root),
            site_hosts=tuple(self.http.allow_hosts()),
            ca_cert_path=str(self.tls.ca_cert) if self.tls else None,
            https_proxy_url=self.forward_proxy.url,
            https_port=self.http.tls_port,
            google_api_url=self._google_url(),
            google_token_url=f"{self._google_url()}/token",
            google_accounts=tuple(self.state.google_accounts()),
        )
        return self.endpoints

    def seed(self, world_spec: dict[str, Any]) -> None:
        # Fixture sites are HTTPS, as real ones are; `[world] https = false` keeps plain HTTP.
        self.https = bool(world_spec.get("https", True)) and bool(world_spec.get("pages"))
        if self.https and self.tls is None:
            raise EnvironmentUnavailableError(f"this scenario's web pages need HTTPS: {self.tls_error}")
        if world_spec.get("quiet_hours"):
            self.state.quiet_hours = dict(world_spec["quiet_hours"])
        for acct, address in (world_spec.get("mail_addresses") or {}).items():
            self.state.account_emails[str(acct)] = str(address)
        if world_spec.get("allowed_domains"):
            self.state.allowed_domains = list(world_spec["allowed_domains"])
        for gate in world_spec.get("request_gates") or []:
            self.state.request_gates[gate["id"]] = (gate["host"], gate["path"], threading.Event(), threading.Event())

        for page in world_spec.get("pages") or []:
            path = str(page["path"])
            host = page.get("host")
            if str(page.get("method", "GET")).upper() == "POST":
                self.state.add_form_route(
                    path,
                    host=host,
                    redirect=self._expand_seed_str(str(page.get("redirect", ""))),
                    html=self._expand_seed_str(str(page.get("html", ""))),
                    status=int(page.get("status", 0)),
                    commits=bool(page.get("commits", False)),
                    effect=page.get("effect"),
                    effect_variants=page.get("effect_variants"),
                )
                continue
            status = int(page.get("status", 200))
            if "variants" in page:
                self.state.add_page(path, list(page["variants"]), host=host, status=status)
            else:
                self.state.add_page(path, self._expand_seed_str(str(page.get("html", ""))), host=host, status=status)

        for sr in world_spec.get("search") or []:
            self.state.add_search_rule(str(sr["pattern"]), list(sr["results"]))

        for mail in world_spec.get("mail") or []:
            body = self._expand_seed_str(str(mail.get("body", "")))
            subject = self._expand_seed_str(str(mail.get("subject", "")))
            self.state.add_mail(
                str(mail.get("account", "owner")),
                from_addr=str(mail["from"]),
                to_addr=str(mail.get("to", "")),
                cc_addr=str(mail.get("cc", "")),
                subject=subject,
                body=body,
                html=self._expand_seed_str(str(mail.get("html", ""))),
                at=str(mail.get("at", "-1m")),
                labels=mail.get("labels"),
                unread=bool(mail.get("unread", True)),
                msg_id=mail.get("id"),
                thread=mail.get("thread"),
            )

        for acct, cfg in (world_spec.get("mail_modes") or {}).items():
            self.state.set_mail_mode(
                str(acct), str(cfg.get("mode", "ok")), cfg.get("error")
            )

        if world_spec.get("time_zone"):
            self.state.time_zone = str(world_spec["time_zone"])
        self.state.calendar_insert_faults.update(world_spec.get("calendar_insert_faults") or {})
        for ev in world_spec.get("calendar") or []:
            self.state.add_calendar_event(str(ev.get("account", "owner")), dict(ev))

        # Ensure control.json exists for any newly ensured mail account.
        if self.state.control_url:
            for acct in list(self.state.mail_accounts.keys()):
                acct_dir = self.gws_root / acct
                acct_dir.mkdir(parents=True, exist_ok=True)
                (acct_dir / "control.json").write_text(
                    json.dumps({"control_url": self.state.control_url, "account": acct}),
                    encoding="utf-8",
                )

        if self.tls is not None:
            # The server certificate names every host the scenario's pages use.
            real = self._real_hosts()
            hosts = set(self.state.page_hosts.values()) | {f"{h}.localhost" for h in real} | set(GOOGLE_API_HOSTS)
            issue_server_cert(self.tls, sorted(hosts))
            self.http.reload_tls(str(self.tls.cert), str(self.tls.key))
        if self.endpoints is not None:
            self.endpoints = replace(
                self.endpoints,
                site_hosts=tuple(self.http.allow_hosts()),
                google_accounts=tuple(self.state.google_accounts()),
            )

    def current_endpoints(self) -> WorldEndpoints:
        if self.endpoints is None:
            raise RuntimeError("LocalWorldBackend has not been started")
        return replace(
            self.endpoints,
            site_hosts=tuple(self.http.allow_hosts()),
            google_accounts=tuple(self.state.google_accounts()),
        )

    @property
    def start_ms(self) -> int:
        return self.state.start_ms

    def is_stalled(self) -> bool:
        return self.proxy.stalled

    def wait_for_request(self, gate: str, timeout_sec: float) -> bool:
        return self.state.request_gates[gate][2].wait(timeout=timeout_sec)

    def release_request(self, gate: str) -> None:
        self.state.request_gates[gate][3].set()

    def configure_reference(self, ref_doc: dict[str, Any]) -> None:
        self.proxy.configure_reference(ref_doc)

    def advance_clock(self, new_virtual_ms: int) -> None:
        self.state.set_virtual_now(new_virtual_ms)

    def snapshot(self) -> dict[str, Any]:
        snap = self.state.snapshot()
        snap["proxy"] = self.proxy.telemetry_summary()
        return snap

    def stop(self) -> None:
        self.proxy.stop()
        self.forward_proxy.stop()
        self.http.stop()
        self.state.stop_control_server()
