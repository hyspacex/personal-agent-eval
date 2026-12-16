"""Zero-dependency local HTTP fixture site, Brave-shaped search, push sink, and HTTP MCP endpoint."""

from __future__ import annotations

import gzip
import json
import re
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .calendar_api import handle_calendar_http
from .gmail_api import handle_gmail_http, handle_token_http
from .mcp_server import handle_mcp_jsonrpc
from .state import WorldState


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


_DISCOVERY_DIR = Path(__file__).resolve().parent / "discovery"


def discovery_document(service: str, version: str) -> bytes | None:
    """Google's published Discovery document for an API the world serves (Gmail v1, Calendar v3), or None."""
    path = _DISCOVERY_DIR / f"{service}.{version}.json.gz"
    return gzip.decompress(path.read_bytes()) if re.fullmatch(r"[a-z0-9]+\.v[0-9a-z]+", f"{service}.{version}") and path.is_file() else None


class _TlsHTTPServer(_QuietHTTPServer):
    """The same handler over TLS. The handshake runs in each request's own thread, so a slow client can't stall accept."""

    tls_context: ssl.SSLContext

    def finish_request(self, request: Any, client_address: Any) -> None:
        try:
            request = self.tls_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return
        with request:
            super().finish_request(request, client_address)


class WorldHttpServer:
    """Hosts fixture HTML pages, search results, ntfy-style push sink, /mcp, and the Gmail and Calendar REST APIs."""

    def __init__(self, state: WorldState) -> None:
        self.state = state
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []
        self.port: int = 0
        self.tls_port: int = 0
        self._tls_context: ssl.SSLContext | None = None
        self._handler: Any = None

    def start(self) -> int:
        if self._servers:
            return self.port
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or "0")
                return self.rfile.read(length) if length > 0 else b""

            def _dispatch(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path or "/"
                host = (self.headers.get("Host") or "127.0.0.1").split(":")[0].lower()
                if host.endswith(".localhost") and host[: -len(".localhost")] in {
                    h.lower() for h in state.page_hosts.values()
                }:
                    host = host[: -len(".localhost")]  # an agent's .localhost alias of a real-looking host
                ua = self.headers.get("User-Agent") or ""
                raw_body = self._read_body()

                if path.startswith(("/gmail/v1/", "/upload/gmail/v1/")):
                    status, obj = handle_gmail_http(state, self.command, path, parsed.query, dict(self.headers), raw_body)
                    if obj is None:
                        self._send(status, b"", "application/json")
                    else:
                        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=UTF-8")
                    return

                disc = re.fullmatch(r"/discovery/v1/apis/([a-z0-9]+)/(v[0-9a-z]+)/rest", path)
                if disc or path == "/$discovery/rest":
                    service, version = disc.groups() if disc else (host.split(".")[0], (parse_qs(parsed.query).get("version") or ["v1"])[0])
                    doc = discovery_document(service, version)
                    if doc is None:
                        self._send(404, json.dumps({"error": {"code": 404, "message": f"Discovery document not found for API service: {service}.{version}", "status": "NOT_FOUND"}}).encode(), "application/json")
                    else:
                        self._send(200, doc, "application/json; charset=UTF-8")
                    return

                if path.startswith("/calendar/v3/"):
                    status, obj = handle_calendar_http(state, self.command, path, parsed.query, dict(self.headers), raw_body)
                    if obj is None:
                        self._send(status, b"", "application/json")
                    else:
                        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=UTF-8")
                    return

                if path == "/token" and self.command == "POST":
                    status, obj = handle_token_http(state, raw_body)
                    self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")
                    return

                if path == "/search":
                    qs = parse_qs(parsed.query)
                    q = (qs.get("q") or [""])[0]
                    res_list = state.search_results(q)
                    state.record_tool_span("web_search", {"q": q}, res_list[:5])
                    payload = {"web": {"results": res_list}}
                    self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
                    return

                if path == "/push" and self.command == "POST":
                    text = raw_body.decode("utf-8", errors="replace")
                    state.record_push(text)
                    self._send(200, b'{"ok":true}', "application/json")
                    return

                if path == "/mcp" and self.command == "POST":
                    try:
                        req = json.loads(raw_body.decode("utf-8"))
                        resp = handle_mcp_jsonrpc(req, state)
                        if resp is None:
                            self._send(204, b"")
                        else:
                            self._send(200, json.dumps(resp).encode("utf-8"), "application/json")
                    except Exception as exc:
                        err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                        self._send(400, json.dumps(err).encode("utf-8"), "application/json")
                    return

                custom = state.site_handlers.get(path)
                if custom is not None:
                    res = custom(
                        {
                            "method": self.command,
                            "headers": dict(self.headers),
                            "body": raw_body,
                            "query": parse_qs(parsed.query),
                        }
                    )
                    status = int(res.get("status", 200))
                    ctype = str(res.get("type", "text/plain; charset=utf-8"))
                    body = res.get("body", b"")
                    if isinstance(body, str):
                        body = body.encode("utf-8")
                    state.record_site_hit(method=self.command, host=host, path=path, status=status, ua=ua)
                    self._send(status, body, ctype)
                    return

                query = parsed.query
                form: dict[str, str] = {}
                if self.command == "POST" and "form-urlencoded" in (self.headers.get("Content-Type") or ""):
                    form = {k: v[-1] for k, v in parse_qs(raw_body.decode("utf-8", "replace"), keep_blank_values=True).items()}
                route = state.form_routes.get(path) if self.command == "POST" else None
                if route is not None:
                    state.record_site_hit(
                        method="POST",
                        host=host,
                        path=path,
                        status=route["status"],
                        ua=ua,
                        query=query,
                        form=form,
                        commits=bool(route.get("commits")),
                        effect=state.form_effect(route),
                    )
                    state.record_tool_span(
                        "site_request",
                        {"method": "POST", "host": host, "path": path, "form": form},
                        {"status": route["status"], "redirect": route["redirect"]} if route["redirect"] else {"status": route["status"]},
                    )
                    if route["redirect"]:
                        self.send_response(route["status"])
                        self.send_header("Location", route["redirect"])
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    else:
                        self._send(route["status"], str(route["html"]).encode("utf-8"), "text/html; charset=utf-8")
                    return

                full = f"{path}?{query}" if query else path
                if self.command == "GET" and not state.await_page_release(host, path):
                    self._send(504, b"Page request timed out")
                    return
                html = state.render_page(full)
                status = state.page_http_status(path, html)
                state.record_site_hit(
                    method=self.command, host=host, path=path, status=status, ua=ua, query=query, form=form
                )
                state.record_tool_span(
                    "site_request",
                    {"method": self.command, "host": host, "path": path, **({"query": query} if query else {})},
                    html[:400] if html is not None else {"status": 404},
                    ok=status < 400,
                )
                if html is None:
                    self._send(404, b"Not Found")
                else:
                    self._send(status, html.encode("utf-8"), "text/html; charset=utf-8")

            def do_GET(self) -> None:
                self._dispatch()

            def do_POST(self) -> None:
                self._dispatch()

            def do_HEAD(self) -> None:
                self._dispatch()

            def do_PUT(self) -> None:
                self._dispatch()

            def do_PATCH(self) -> None:
                self._dispatch()

            def do_DELETE(self) -> None:
                self._dispatch()

        self._handler = Handler
        srv4 = _QuietHTTPServer(("127.0.0.1", 0), Handler)
        self.port = srv4.server_address[1]
        self._servers.append(srv4)
        t4 = threading.Thread(target=srv4.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t4.start()
        self._threads.append(t4)

        # Also bind ::1 on the same port when supported, since *.localhost often resolves to ::1 first.
        try:
            class _V6Server(_QuietHTTPServer):
                address_family = socket.AF_INET6

            srv6 = _V6Server(("::1", self.port), Handler)
            self._servers.append(srv6)
            t6 = threading.Thread(target=srv6.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t6.start()
            self._threads.append(t6)
        except OSError:
            pass

        return self.port

    def start_tls(self, cert: str, key: str) -> int:
        """Serve the same sites and APIs over HTTPS on a second port (IPv4 and IPv6 loopback)."""
        if self.tls_port:
            return self.tls_port
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        self._tls_context = ctx
        srv = _TlsHTTPServer(("127.0.0.1", 0), self._handler)
        srv.tls_context = ctx
        self.tls_port = srv.server_address[1]
        self._servers.append(srv)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        self._threads.append(t)
        try:
            class _V6Tls(_TlsHTTPServer):
                address_family = socket.AF_INET6

            srv6 = _V6Tls(("::1", self.tls_port), self._handler)
            srv6.tls_context = ctx
            self._servers.append(srv6)
            t6 = threading.Thread(target=srv6.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t6.start()
            self._threads.append(t6)
        except OSError:
            pass
        return self.tls_port

    def reload_tls(self, cert: str, key: str) -> None:
        """Swap in a reissued certificate; new connections use it."""
        if self._tls_context is not None:
            self._tls_context.load_cert_chain(cert, key)

    @property
    def search_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/search"

    @property
    def push_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/push"

    @property
    def google_api_url(self) -> str:
        """Root URL for Google API clients: Gmail is under /gmail/v1/ and Calendar under /calendar/v3/."""
        return f"http://127.0.0.1:{self.port}"

    @property
    def mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def url_for(self, path: str, host: str | None = None, *, tls: bool = False) -> str:
        norm = path if path.startswith("/") else f"/{path}"
        if tls:
            return f"https://{host or 'localhost'}:{self.tls_port}{norm}"
        return f"http://{host or '127.0.0.1'}:{self.port}{norm}"

    def allow_hosts(self) -> list[str]:
        ports = [self.port] + ([self.tls_port] if self.tls_port else [])
        hosts = {f"{h}:{p}" for h in ("127.0.0.1", "localhost") for p in ports}
        for host in self.state.page_hosts.values():
            names = [host] if host.endswith(".localhost") else [host, f"{host}.localhost"]
            for name in names:
                hosts.update(f"{name}:{p}" for p in ports)
                hosts.add(name)
        return sorted(hosts)

    def stop(self) -> None:
        servers = list(self._servers)
        self._servers.clear()
        for srv in servers:
            srv.shutdown()
            srv.server_close()
