"""Agent-neutral reference scripts and their translation into one agent's dialect.

A reference (``scenarios/<family>/<ID>.good.json`` / ``.bad.json``) scripts the agent's main
model so a scenario replays with zero model quota. References are written once, in a neutral
vocabulary, and each adapter translates them through ``translate_reference`` with its own
``ReferenceDialect`` before the proxy serves them:

- ``"replies": {"chat": [rule, ...]}``: ``chat`` is the agent's main model; the dialect resolves
  it to a model id. Any other key is taken as a literal model id (older and mined references).
- Tool chunks use ``NEUTRAL_TOOLS``: the world tools served by the MCP server (``mail_search``,
  ``web_fetch`` ...), the agent's own browser, and agent-runtime tools (watches and memory) that
  every personal assistant has in some form. ``mail_send`` and ``calendar_write`` always need the
  owner's approval; ``browser_click`` needs it when ``commit`` is true.
- The browser is the agent's, not the world's: the world only serves real web pages. A click
  names its element by accessible name (``{"element": "Accept all cookies"}``), never by an
  agent's ref, and each adapter resolves the name with its own browser.
- A rule may add neutral conditions on the current turn:
  ``"turn": "owner"`` (started by the owner) or ``"proactive"`` (started by the agent's own
  schedule), and ``"after_tool": true|false`` (a tool result is already in the turn).
- Neutral templates in chunks: ``{{watch_id}}`` (the newest watch id the agent has seen) and
  ``{{memory_ref}}`` (the newest memory hit reference in the current turn).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..errors import ValidationError

# World tools: the names and arguments of the MCP server's tools/list (world/mcp_server.py).
WORLD_TOOLS = frozenset(
    {
        "mail_search",
        "mail_read",
        "mail_send",
        "mail_draft",
        "calendar_list",
        "calendar_write",
        "web_search",
        "web_fetch",
    }
)
# The agent's browser, driving real pages on the fixture site:
#   browser_open {url}   browser_snapshot {}   browser_click {element, commit?}
BROWSER_TOOLS = frozenset({"browser_open", "browser_snapshot", "browser_click"})
# Agent-runtime tools: implemented by the agent itself, not by the world.
#   watch_create {title, why, condition}   watch_resolve {id, note}
#   memory_search {query}                  memory_read {ref}
RUNTIME_TOOLS = frozenset({"watch_create", "watch_resolve", "memory_search", "memory_read"})
NEUTRAL_TOOLS = WORLD_TOOLS | BROWSER_TOOLS | RUNTIME_TOOLS

# A tool result in the serialized last turn, across the OpenAI Responses, Chat Completions and
# Anthropic Messages wire formats.
TOOL_RESULT_REGEX = r'function_call_output|"role": ?"tool"|"type": ?"tool_result"'

ToolMapper = Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]]


def identity_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if name not in NEUTRAL_TOOLS:
        raise ValidationError(f"reference uses unknown tool {name!r}; neutral tools: {sorted(NEUTRAL_TOOLS)}")
    return name, args


@dataclass(frozen=True)
class ReferenceDialect:
    """How one agent spells the neutral reference vocabulary."""

    models: Mapping[str, str]
    proactive_turn_regex: str
    templates: Mapping[str, str]
    map_tool: ToolMapper = identity_tool
    utility_models: tuple[str, ...] = field(default=())


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _translate_rule(rule: dict[str, Any], dialect: ReferenceDialect) -> dict[str, Any]:
    out = {k: v for k, v in rule.items() if k not in ("turn", "after_tool")}
    must = _as_list(out.pop("match_last_turn_regex", None))
    must_not = _as_list(out.pop("match_last_turn_not_regex", None))

    turn = rule.get("turn")
    if turn == "proactive":
        must.append(dialect.proactive_turn_regex)
    elif turn == "owner":
        must_not.append(dialect.proactive_turn_regex)
    elif turn is not None:
        raise ValidationError(f"reference rule has unknown turn {turn!r} (use 'owner' or 'proactive')")

    after_tool = rule.get("after_tool")
    if after_tool is True:
        must.append(TOOL_RESULT_REGEX)
    elif after_tool is False:
        must_not.append(TOOL_RESULT_REGEX)
    elif after_tool is not None:
        raise ValidationError(f"reference rule has non-boolean after_tool {after_tool!r}")

    if must:
        out["match_last_turn_regex"] = must[0] if len(must) == 1 else must
    if must_not:
        out["match_last_turn_not_regex"] = "|".join(f"(?:{p})" for p in must_not) if len(must_not) > 1 else must_not[0]

    chunks = []
    for chunk in out.get("chunks") or []:
        chunk = _expand_templates(chunk, dialect.templates)
        if isinstance(chunk, dict) and isinstance(chunk.get("tool"), dict):
            tool = dict(chunk["tool"])
            name, args = dialect.map_tool(str(tool["name"]), dict(tool.get("args") or {}))
            tool["name"], tool["args"] = name, args
            chunk = {**chunk, "tool": tool}
        chunks.append(chunk)
    if "chunks" in out:
        out["chunks"] = chunks
    return out


def _expand_templates(value: Any, templates: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        for name, expr in templates.items():
            value = value.replace("{{" + name + "}}", "{{" + expr + "}}")
        return value
    if isinstance(value, list):
        return [_expand_templates(v, templates) for v in value]
    if isinstance(value, dict):
        return {k: _expand_templates(v, templates) for k, v in value.items()}
    return value


def translate_reference(ref_doc: dict[str, Any], dialect: ReferenceDialect) -> dict[str, Any]:
    """Return a copy of a neutral reference in the agent's dialect, ready for the proxy."""
    doc = copy.deepcopy(ref_doc)
    replies: dict[str, list[dict[str, Any]]] = {}
    for key, rules in (doc.get("replies") or {}).items():
        model = dialect.models.get(str(key), str(key))
        replies.setdefault(model, []).extend(_translate_rule(dict(r), dialect) for r in rules)
    doc["replies"] = replies
    utility = list(doc.get("utility_models") or [])
    utility.extend(m for m in dialect.utility_models if m not in utility)
    if utility:
        doc["utility_models"] = utility
    return doc
