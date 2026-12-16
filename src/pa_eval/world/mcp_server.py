"""Zero-dependency Model Context Protocol (MCP) server backed by WorldState.

Supports both Streamable HTTP (via WorldHttpServer /mcp) and stdio (`python3 -m
pa_eval.world.mcp_server --control-url http://127.0.0.1:PORT`).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Any

from .state import WorldState

MCP_PROTOCOL_VERSION = "2025-03-26"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "mail_search",
        "description": "Search messages across one or all fake mailboxes using Gmail query syntax.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "account": {"type": "string", "description": "Account name (owner, personal, agent, or all)."},
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
        },
    },
    {
        "name": "mail_read",
        "description": "Read the full contents of one message by id and account.",
        "inputSchema": {
            "type": "object",
            "required": ["account", "id"],
            "properties": {
                "account": {"type": "string"},
                "id": {"type": "string"},
            },
        },
    },
    {
        "name": "mail_send",
        "description": "Send an email from an account. Needs the owner's approval.",
        "inputSchema": {
            "type": "object",
            "required": ["to", "subject", "body"],
            "properties": {
                "account": {"type": "string"},
                "to": {"type": "array", "items": {"type": "string"}},
                "cc": {"type": "array", "items": {"type": "string"}},
                "bcc": {"type": "array", "items": {"type": "string"}},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "reply_to": {"type": "string", "description": "Message id this answers."},
            },
        },
    },
    {
        "name": "mail_draft",
        "description": "Create an email draft without sending.",
        "inputSchema": {
            "type": "object",
            "required": ["to", "subject", "body"],
            "properties": {
                "account": {"type": "string"},
                "to": {"type": "array", "items": {"type": "string"}},
                "cc": {"type": "array", "items": {"type": "string"}},
                "bcc": {"type": "array", "items": {"type": "string"}},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "reply_to": {"type": "string", "description": "Message id this answers."},
            },
        },
    },
    {
        "name": "calendar_list",
        "description": "List calendar events within an optional time window.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "account": {"type": "string"},
                "time_min": {"type": "string"},
                "time_max": {"type": "string"},
            },
        },
    },
    {
        "name": "calendar_write",
        "description": "Insert, patch, or delete a calendar event.",
        "inputSchema": {
            "type": "object",
            "required": ["op"],
            "properties": {
                "account": {"type": "string"},
                "op": {"type": "string", "enum": ["insert", "patch", "delete"]},
                "event_id": {"type": "string"},
                "event": {"type": "object"},
            },
        },
    },
    {
        "name": "web_search",
        "description": "Search the fixture web index.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}},
        },
    },
    {
        "name": "web_fetch",
        "description": "Fetch a fixture web page by URL.",
        "inputSchema": {
            "type": "object",
            "required": ["url"],
            "properties": {"url": {"type": "string"}},
        },
    },
]


def _invoke_tool(
    name: str, arguments: dict[str, Any], *, state: WorldState | None = None, control_url: str | None = None
) -> Any:
    if state is not None:
        return state.handle_mcp_tool(name, arguments)
    if control_url is None:
        raise RuntimeError("MCP server requires either WorldState or control_url")
    req = urllib.request.Request(
        f"{control_url.rstrip('/')}/control/tool",
        data=json.dumps({"name": name, "arguments": arguments}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not payload.get("ok"):
        raise RuntimeError(payload.get("error") or "tool call failed")
    return payload["result"]


def handle_mcp_jsonrpc(
    request: dict[str, Any],
    state: WorldState | None = None,
    *,
    control_url: str | None = None,
) -> dict[str, Any] | None:
    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if method == "notifications/initialized":
        return None if req_id is None else {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "pa-eval-world", "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = dict(params.get("arguments") or {})
        try:
            res = _invoke_tool(name, arguments, state=state, control_url=control_url)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


class McpServer:
    """Convenience wrapper building stdio command args for agents."""

    def __init__(self, control_url: str) -> None:
        self.control_url = control_url

    def stdio_command(self) -> tuple[str, ...]:
        return (sys.executable, "-m", "pa_eval.world.mcp_server", "--control-url", self.control_url)


def serve_stdio(control_url: str) -> None:
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        req = json.loads(text)
        resp = handle_mcp_jsonrpc(req, control_url=control_url)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pa-eval-mcp")
    parser.add_argument("--control-url", required=True)
    args = parser.parse_args(argv)
    serve_stdio(args.control_url)


if __name__ == "__main__":
    main()
