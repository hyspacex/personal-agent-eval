"""Per-run TLS for the fake world: a private certificate authority and a server certificate for the world's hosts.

A real assistant reaches its services over HTTPS, so the world serves its sites and Google APIs over TLS too. Each run
makes its own CA (in the run's folder, never committed) and a short-lived server certificate whose names are the
world's hosts. Agents trust the CA per process (for example NODE_EXTRA_CA_CERTS for Node, a CA file for Python); nothing on the user's machine is changed.

Certificates are made with the `openssl` command (Python's standard library can serve TLS but cannot create
certificates). Without it, HTTPS is unavailable and plain HTTP still works.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..errors import EnvironmentUnavailableError


def openssl_bin() -> str | None:
    return shutil.which("openssl") or ("/usr/bin/openssl" if Path("/usr/bin/openssl").exists() else None)


def _run(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise EnvironmentUnavailableError(f"openssl failed: {' '.join(args[:3])}: {proc.stderr.strip()[:300]}")


@dataclass(frozen=True, slots=True)
class WorldTls:
    dir: Path
    ca_cert: Path
    ca_key: Path
    cert: Path
    key: Path


def make_ca(dir: Path) -> WorldTls:
    """A fresh CA for this run. Its key never leaves the run folder."""
    ossl = openssl_bin()
    if not ossl:
        raise EnvironmentUnavailableError("openssl is needed for HTTPS in the fake world")
    dir.mkdir(parents=True, exist_ok=True)
    _run(
        [ossl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "3",
         "-subj", "/O=pa-eval/CN=pa-eval world CA (this run only)",
         "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign",
         "-addext", "subjectKeyIdentifier=hash"],
        dir,
    )
    (dir / "ca.key").chmod(0o600)
    tls = WorldTls(dir=dir, ca_cert=dir / "ca.pem", ca_key=dir / "ca.key", cert=dir / "server.pem", key=dir / "server.key")
    issue_server_cert(tls, ["localhost"])
    return tls


def issue_server_cert(tls: WorldTls, hosts: list[str]) -> None:
    """(Re)issue the server certificate for these host names, plus localhost and 127.0.0.1."""
    ossl = openssl_bin()
    assert ossl
    names = sorted({h.lower() for h in [*hosts, "localhost"] if h and not h.replace(".", "").isdigit()})
    san = ",".join([f"DNS:{n}" for n in names] + ["IP:127.0.0.1"])
    (tls.dir / "server.ext").write_text(
        f"subjectAltName={san}\nbasicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n",
        encoding="utf-8",
    )
    _run([ossl, "req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key", "-out", "server.csr",
          "-subj", "/O=pa-eval/CN=pa-eval world"], tls.dir)
    _run([ossl, "x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
          "-out", "server.pem", "-days", "2", "-extfile", "server.ext"], tls.dir)
    (tls.dir / "server.key").chmod(0o600)
