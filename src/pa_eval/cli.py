"""Dependency-free command line interface for personal-agent-eval (pa-eval)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__
from .assistant_cli import add_assistant_commands
from .errors import PaEvalError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pa-eval",
        description="Capability, Reliability, and Utility eval harness for personal assistant agents",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    add_assistant_commands(commands)
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        result = arguments.handler(arguments)
    except PaEvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if result is not None:
        _print_json(result)
        if isinstance(result, dict):
            summary = result.get("summary") if isinstance(result.get("summary"), dict) else result
            gates = summary.get("gates") if isinstance(summary, dict) else None
            if isinstance(gates, dict) and gates.get("pass") is False:
                return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli())


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
