#!/usr/bin/env python3
"""Fake `gws` CLI shim forwarding Gmail & Calendar commands to WorldState's control server."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _parse_flag(args: list[str], name: str) -> dict[str, Any]:
    if name not in args:
        return {}
    idx = args.index(name)
    if idx + 1 >= len(args):
        return {}
    return json.loads(args[idx + 1])


def ensure_gws_shim(dest: Path) -> Path:
    """Write an executable gws shim script into dest and return its path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    dest.write_text(src, encoding="utf-8")
    dest.chmod(0o755)
    return dest


def main() -> int:
    cfg_dir = os.environ.get("GOOGLE_WORKSPACE_CLI_CONFIG_DIR", "")
    if not cfg_dir:
        sys.stderr.write("fake gws: GOOGLE_WORKSPACE_CLI_CONFIG_DIR not set\n")
        return 1
    cfg_path = Path(cfg_dir) / "control.json"
    if not cfg_path.is_file():
        sys.stderr.write(f"fake gws: missing {cfg_path}\n")
        return 1
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    control_url = str(cfg["control_url"]).rstrip("/")
    account = str(cfg.get("account") or Path(cfg_dir).name)

    args = sys.argv[1:]
    params = _parse_flag(args, "--params")
    body = _parse_flag(args, "--json")

    req = urllib.request.Request(
        f"{control_url}/control/gws",
        data=json.dumps(
            {"account": account, "args": args, "params": params, "body": body}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode("utf-8"))
    except Exception as exc:
        sys.stderr.write(f"fake gws control error: {exc}\n")
        return 1

    if payload.get("_hang"):
        time.sleep(3600)
        return 1
    if "_die" in payload:
        sys.stderr.write(str(payload["_die"]) + "\n")
        return 1
    sys.stdout.write(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
