"""Record comparable evaluation inputs without storing credentials or command lines."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import __version__
from .schema import ScenarioSpec

if TYPE_CHECKING:
    from .channel import AgentChannel


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def git_version(root: Path) -> dict[str, Any]:
    """A package or exported source tree can run without Git."""
    if (root / ".git").exists():
        try:

            def git(*args: str) -> str:
                return subprocess.check_output(
                    ["git", "-C", str(root), *args],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                ).strip()

            return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
        except (OSError, subprocess.SubprocessError):
            pass
    return {"commit": None, "dirty": None}


def run_manifest(
    channel: AgentChannel,
    scenarios: list[ScenarioSpec],
    *,
    references: bool,
) -> dict[str, Any]:
    package = Path(__file__).resolve().parents[1]
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source.update(path.relative_to(package).as_posix().encode() + b"\0")
        source.update(bytes.fromhex(file_digest(path)))
    selected = []
    for scenario in scenarios:
        item: dict[str, Any] = {
            "id": scenario.id,
            "sha256": file_digest(scenario.path) if scenario.path.is_file() else None,
        }
        if references:
            item["references"] = {
                kind: file_digest(scenario.path.parent / scenario.references[kind])
                for kind in ("good", "bad")
                if kind in scenario.references
                and (scenario.path.parent / scenario.references[kind]).is_file()
            }
        selected.append(item)
    agent = {"name": channel.name}
    identity = getattr(channel, "run_identity", None)
    if identity is not None:
        try:
            agent = identity()
        except (OSError, ValueError, subprocess.SubprocessError):
            # Let trial startup report a missing binary or malformed adapter config.
            agent["identity_status"] = "unavailable"
    return {
        "started_at": datetime.now(UTC).isoformat(),
        "harness": {
            "version": __version__,
            "python": platform.python_version(),
            **git_version(package.parents[1]),
            "source_sha256": source.hexdigest(),
        },
        "agent": agent,
        "scenarios": selected,
    }
