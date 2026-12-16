"""Resolve *.localhost names to loopback inside a test, as RFC 6761 says they should.

macOS and systemd-resolved already do this, but plain glibc (most containers and minimal Linux
images) does not, so tests that fetch a world site by its .localhost alias would fail there for a
reason that has nothing to do with the harness. Only lookups are rewritten: the request still
carries the original name in its Host header and TLS SNI, so certificates and host routing are
tested exactly as before.
"""

from __future__ import annotations

import contextlib
import socket
from collections.abc import Iterator
from unittest import mock


@contextlib.contextmanager
def localhost_subdomains_resolve() -> Iterator[None]:
    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(host, bytes):
            host = host.decode("ascii")
        if isinstance(host, str) and host.lower().rstrip(".").endswith(".localhost"):
            host = "localhost"
        return real_getaddrinfo(host, *args, **kwargs)

    with mock.patch("socket.getaddrinfo", getaddrinfo):
        yield
