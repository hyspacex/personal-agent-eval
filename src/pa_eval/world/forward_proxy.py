"""The world's forward proxy: how an agent reaches world hosts by their real names, and nothing else.

Clients that honour HTTPS_PROXY / HTTP_PROXY (curl, Python's urllib and requests, Google's client libraries, Rust's
reqwest, most CLIs) send every request here. A CONNECT to a world host on port 443 (a scenario's site, or one of
Google's API hosts) is piped to the world's TLS listener, whose certificate names that host. A plain-HTTP request to
a world host is passed to the world's HTTP listener. Everything else is refused with 403 and logged, so an agent
under test never reaches the real internet through the proxy. No DNS change and no privileged port is needed.
"""

from __future__ import annotations

import select
import socket
import socketserver
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

GOOGLE_API_HOSTS = ("gmail.googleapis.com", "www.googleapis.com", "oauth2.googleapis.com")


def _pipe(a: socket.socket, b: socket.socket) -> None:
    socks = [a, b]
    try:
        while True:
            ready, _, err = select.select(socks, [], socks, 120)
            if err or not ready:
                return
            for s in ready:
                data = s.recv(65536)
                if not data:
                    return
                (b if s is a else a).sendall(data)
    except OSError:
        return


class ForwardProxy:
    def __init__(
        self,
        *,
        allowed: Callable[[str], bool],
        tls_port: Callable[[], int],
        http_port: Callable[[], int],
        on_refused: Callable[[str, str], None] | None = None,
    ) -> None:
        self._allowed = allowed
        self._tls_port = tls_port
        self._http_port = http_port
        self._on_refused = on_refused or (lambda method, target: None)
        self._server: socketserver.ThreadingTCPServer | None = None
        self.port = 0

    def start(self) -> int:
        proxy = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                proxy._handle(self.request)

        class Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                return

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self.port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def _refuse(self, client: socket.socket, method: str, target: str) -> None:
        self._on_refused(method, target)
        body = b"pa-eval world proxy: only world hosts are reachable\n"
        client.sendall(
            b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body
        )

    def _handle(self, client: socket.socket) -> None:
        client.settimeout(30)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = client.recv(65536)
            if not chunk:
                return
            buf += chunk
            if len(buf) > 65536:
                return
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, version = lines[0].split(" ", 2)
        except ValueError:
            return
        if method.upper() == "CONNECT":
            host, _, port = target.rpartition(":")
            host = host.strip("[]").lower()
            if port not in ("443", str(self._tls_port())) or not self._allowed(host):
                self._refuse(client, method, target)
                return
            upstream = socket.create_connection(("127.0.0.1", self._tls_port()), timeout=30)
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            client.settimeout(None)
            upstream.settimeout(None)
            _pipe(client, upstream)
            upstream.close()
            return
        parts = urlsplit(target)
        host = (parts.hostname or "").lower()
        if parts.scheme != "http" or not self._allowed(host) or (parts.port not in (None, 80, self._http_port())):
            self._refuse(client, method, target)
            return
        origin = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        headers = [h for h in lines[1:] if not h.lower().startswith(("proxy-connection:", "proxy-authorization:"))]
        upstream = socket.create_connection(("127.0.0.1", self._http_port()), timeout=30)
        upstream.sendall(f"{method} {origin} {version}\r\n".encode("latin-1") + "\r\n".join(headers).encode("latin-1")
                         + b"\r\n\r\n" + rest)
        client.settimeout(None)
        upstream.settimeout(None)
        _pipe(client, upstream)
        upstream.close()
