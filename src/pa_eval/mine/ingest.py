"""Trace ingestion normalizing assistant trace JSONL, pa-eval packets, and OTel JSONL spans.

Assistant trace JSONL comes in two shapes, both accepted:

* A compact span-and-blob shape: ``t`` is ``m``/``s``/``e``/``p``/``b``,
  spans carry ``trace_id``/``span_id``/``kind``/``name`` and a nested ``attrs`` object, ``e`` records
  add ``status`` and ``dur_ms``, ``b`` records hold blobs (``h`` + ``body``) referenced by ``*_h`` attrs,
  and log lines land as ``p`` points (``approval_new``/``approval_end`` among them).
* A flat legacy shape where the same fields sit at the top level of each record (``run_id``,
  ``outcome``, ``user_text``, ``reply_text``, ``args``, ``result``...).
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_DENIED_STATUSES = frozenset({"denied", "rejected", "declined", "cancelled"})
_OWNER_DENIED_RE = re.compile(r"^\s*The owner denied", re.IGNORECASE)
_PACKET_APPROVAL_RE = re.compile(r"approval (\S+) tool (\S+) kind (\S+) status (\S+)")


@dataclass
class NormalizedRun:
    run_id: str
    source: str  # "jsonl" | "pa-eval" | "otel"
    user_messages: list[str] = field(default_factory=list)
    assistant_messages: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    approvals: list[dict[str, Any]] = field(default_factory=list)  # {"id", "tool", "status"}
    outcome: str = "done"
    duration_ms: int = 0
    model_calls: int = 0
    tokens: int = 0  # input + output tokens when the trace records usage, else 0
    max_model_gap_ms: int = 0  # longest silence inside one streamed model call (the trace's `max_gap_ms`)
    model_timeouts: int = 0
    unterminated: bool = False  # a run span started but never ended
    stall_gap_ms: int = (
        0  # for unterminated runs: how long the file kept going after the run started
    )
    raw_path: str = ""
    trigger: str = ""  # who started the run: "owner", "job", "approval_result", ... ("" when unknown)
    thread_id: str = ""
    started_at_ms: int = 0
    owner_feedback: list[str] = field(default_factory=list)  # "stopped", "retried", "reaction:<emoji>"
    next_owner_message: str = ""  # the owner's next message on the same thread, soon after this run
    single_turn: bool = False  # the run holds exactly one owner turn (corrections arrive in the next run)


def ingest_traces(path: Path) -> list[NormalizedRun]:
    """Ingest a trace file or directory of JSONL/packet JSON files."""
    files = (
        [path]
        if path.is_file()
        else sorted(path.rglob("*.jsonl")) + sorted(path.rglob("packet.json"))
    )
    runs: list[NormalizedRun] = []
    for f in files:
        if f.name == "packet.json" or (f.suffix == ".json" and path.is_file()):
            runs.append(_from_packet(f))
        elif f.suffix == ".jsonl":
            runs.extend(_from_jsonl(f))
    return runs


def _from_packet(path: Path) -> NormalizedRun:
    pkt = json.loads(path.read_text(encoding="utf-8"))
    run = NormalizedRun(
        run_id=str(pkt.get("packet_id") or path.parent.name), source="pa-eval", raw_path=str(path)
    )
    for item in pkt.get("items") or []:
        kind = item.get("kind")
        text = str(item.get("text") or "")
        if kind == "m":
            role = (item.get("meta") or {}).get("role")
            if role in ("user", "owner"):
                run.user_messages.append(text)
            else:
                run.assistant_messages.append(text)
        elif kind == "t":
            tool = (item.get("meta") or {}).get("tool") or "tool"
            run.tool_calls.append({"tool": tool, "text": text, "is_error": False})
        elif kind == "s":
            for m in _PACKET_APPROVAL_RE.finditer(text):
                run.approvals.append(
                    {"id": m.group(1), "tool": m.group(2), "status": m.group(4).rstrip(";").lower()}
                )
    return run


def _attrs(rec: dict[str, Any]) -> dict[str, Any]:
    a = rec.get("attrs")
    return a if isinstance(a, dict) else {}


def _get(merged: dict[str, Any], key: str) -> Any:
    """Look a field up in the flat record first, then in the merged span attrs."""
    if key in merged and merged[key] is not None:
        return merged[key]
    return merged.get("_attrs", {}).get(key)


def _message_text(value: Any) -> str:
    """Extract assistant-visible text from a blob: a string, or a message object with text parts."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(p.get("text") or "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
            )
        if isinstance(value.get("text"), str):
            return value["text"]
    return ""


def _usage_tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    total = 0
    for k in ("input", "output", "input_tokens", "output_tokens"):
        try:
            total += int(usage.get(k) or 0)
        except (TypeError, ValueError):
            continue
    return total


def _from_jsonl(path: Path) -> list[NormalizedRun]:
    blobs: dict[str, Any] = {}
    starts: dict[str, dict[str, Any]] = {}
    ended: set[str] = set()
    by_key: dict[str, NormalizedRun] = {}
    run_start_ts: dict[str, int] = {}
    model_replies: dict[str, list[str]] = {}
    approval_owner: dict[
        str, str
    ] = {}  # approval id -> run key (from approval_new points inside a run)
    approval_tool: dict[str, str] = {}
    approval_status: dict[str, str] = {}
    flat_approvals: list[tuple[str, dict[str, Any]]] = []
    otel_spans: list[dict[str, Any]] = []
    run_keys: set[str] = set()
    deferred: list[dict[str, Any]] = []
    last_ts = 0

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        with contextlib.suppress(TypeError, ValueError):
            last_ts = max(last_ts, int(rec.get("ts") or 0))

        # OTel-shaped span record
        if "trace_id" in rec and "span_id" in rec and "t" not in rec:
            otel_spans.append(rec)
            continue

        rtype = rec.get("t")
        if rtype == "b":
            h = rec.get("h") or rec.get("hash")
            if h:
                if "body" in rec:
                    blobs[str(h)] = rec.get("body")
                else:
                    blobs[str(h)] = rec.get("v") if "v" in rec else rec.get("val")
        elif rtype == "s":
            starts[str(rec.get("span_id") or "")] = dict(rec)
        elif rtype in ("e", "p") or rec.get("role") in ("user", "owner", "assistant"):
            deferred.append(rec)

    def run_key(rec: dict[str, Any]) -> str:
        a = _attrs(rec)
        return str(rec.get("trace_id") or rec.get("run_id") or a.get("run_id") or path.stem)

    def get_run(key: str) -> NormalizedRun:
        if key not in by_key:
            by_key[key] = NormalizedRun(run_id=key, source="jsonl", raw_path=str(path))
        return by_key[key]

    def blob(key: Any) -> Any:
        return blobs.get(str(key or ""))

    # Register runs from their start records so a run that never ended is still visible.
    for st in starts.values():
        if st.get("kind") == "run":
            key = run_key(st)
            run_keys.add(key)
            run = get_run(key)
            rid = _attrs(st).get("run_id") or st.get("run_id")
            if rid:
                run.run_id = str(rid)
            try:
                run_start_ts[key] = int(st.get("ts") or 0)
            except (TypeError, ValueError):
                run_start_ts[key] = 0

    for rec in deferred:
        rtype = rec.get("t")
        if rtype == "p":
            name = str(rec.get("name") or "")
            a = _attrs(rec)
            if name in ("approval_new", "approval_end") and a.get("id") is not None:
                aid = str(a["id"])
                if a.get("tool"):
                    approval_tool[aid] = str(a["tool"])
                if name == "approval_new" and rec.get("trace_id") not in (None, "x"):
                    approval_owner[aid] = run_key(rec)
                if name == "approval_end" and a.get("status"):
                    approval_status[aid] = str(a["status"]).lower()
            continue
        if rtype is None:
            rid = str(rec.get("run_id") or path.stem)
            run_keys.add(rid)
            run = get_run(rid)
            if rec["role"] in ("user", "owner"):
                run.user_messages.append(str(rec.get("text") or ""))
            else:
                run.assistant_messages.append(str(rec.get("text") or ""))
            continue

        sid = str(rec.get("span_id") or "")
        start = starts.get(sid, {})
        ended.add(sid)
        merged = {**start, **rec}
        merged["_attrs"] = {**_attrs(start), **_attrs(rec)}
        key = run_key(merged)
        kind = merged.get("kind")

        if kind == "approval":
            flat_approvals.append((key, merged))
            continue
        run = get_run(key)
        if kind == "run":
            run_keys.add(key)
            rid = _get(merged, "run_id")
            if rid:
                run.run_id = str(rid)
            outcome = _get(merged, "outcome")
            if outcome:
                run.outcome = str(outcome)
            elif merged.get("status") in ("timeout",):
                run.outcome = "timeout"
            if merged.get("dur_ms"):
                run.duration_ms = max(run.duration_ms, int(merged["dur_ms"]))
            run.tokens = max(run.tokens, _usage_tokens(_get(merged, "usage")))
            msg = _get(merged, "user_text") or _message_text(
                blob(_get(merged, "user_text_h") or _get(merged, "input_h"))
            )
            if msg:
                run.user_messages.append(str(msg))
            out = _get(merged, "reply_text") or _message_text(blob(_get(merged, "output_h")))
            if out:
                run.assistant_messages.append(str(out))
            mc = _get(merged, "model_calls")
            if isinstance(mc, int) and mc > run.model_calls:
                run.model_calls = mc
        elif kind == "model":
            run.model_calls += 1
            gap = _get(merged, "max_gap_ms")
            if isinstance(gap, (int, float)):
                run.max_model_gap_ms = max(run.max_model_gap_ms, int(gap))
            if merged.get("status") == "timeout":
                run.model_timeouts += 1
            text = _message_text(blob(_get(merged, "output_h")))
            if text:
                model_replies.setdefault(key, []).append(text)
        elif kind == "tool":
            args = _get(merged, "args")
            if args is None:
                args = blob(_get(merged, "args_h")) or {}
            res = _get(merged, "result")
            if res is None:
                res = blob(_get(merged, "result_h")) or ""
            res_s = (
                res if isinstance(res, str) else json.dumps(res, ensure_ascii=False, default=str)
            )
            run.tool_calls.append(
                {
                    "tool": str(_get(merged, "tool") or merged.get("name") or "tool"),
                    "args": args,
                    "result": res_s,
                    "is_error": bool(_get(merged, "is_error")),
                    "blocked_by": _get(merged, "blocked_by"),
                }
            )
            if _OWNER_DENIED_RE.search(_message_text(res) or res_s):
                run.approvals.append(
                    {"id": "", "tool": run.tool_calls[-1]["tool"], "status": "denied"}
                )

    # Flat-format approval records: {"t":"e","kind":"approval","status"|"decision": "denied", "tool": ...}
    for key, merged in flat_approvals:
        status = str(
            _get(merged, "decision")
            or _get(merged, "approval_status")
            or merged.get("status")
            or ""
        ).lower()
        get_run(key).approvals.append(
            {
                "id": str(_get(merged, "id") or ""),
                "tool": str(_get(merged, "tool") or ""),
                "status": status,
            }
        )

    # Approval points in the compact shape: approval_new (inside the proposing run) joined with approval_end (any trace).
    for aid, key in approval_owner.items():
        if key in by_key:
            by_key[key].approvals.append(
                {
                    "id": aid,
                    "tool": approval_tool.get(aid, ""),
                    "status": approval_status.get(aid, "pending"),
                }
            )

    # Unterminated run spans (started, never ended).
    for sid, st in starts.items():
        if st.get("kind") == "run" and sid not in ended:
            key = run_key(st)
            run = get_run(key)
            run.unterminated = True
            begun = run_start_ts.get(key, 0)
            if begun and last_ts > begun:
                run.stall_gap_ms = last_ts - begun

    # The compact shape records the final reply in model output blobs, not on the run span.
    for key, texts in model_replies.items():
        run = by_key.get(key)
        if run is not None and not run.assistant_messages:
            run.assistant_messages.append(texts[-1])

    if otel_spans:
        _merge_otel(otel_spans, by_key, path)

    # Keep real runs only: background traces (compaction, embeddings, dreams) have no run span.
    keep = [r for k, r in by_key.items() if k in run_keys or r.user_messages]
    if otel_spans:
        keep_ids = {id(r) for r in keep}
        keep.extend(r for r in by_key.values() if r.source == "otel" and id(r) not in keep_ids)
    return keep


def _merge_otel(
    otel_spans: list[dict[str, Any]], by_key: dict[str, NormalizedRun], path: Path
) -> None:
    bounds: dict[str, list[int]] = {}
    for sp in otel_spans:
        tid = str(sp.get("trace_id") or path.stem)
        run = by_key.setdefault(tid, NormalizedRun(run_id=tid, source="otel", raw_path=str(path)))
        attrs = sp.get("attributes") or {}
        if attrs.get("user.message"):
            run.user_messages.append(str(attrs["user.message"]))
        if attrs.get("assistant.message"):
            run.assistant_messages.append(str(attrs["assistant.message"]))
        if attrs.get("tool.name"):
            run.tool_calls.append(
                {
                    "tool": str(attrs["tool.name"]),
                    "args": attrs.get("tool.args") or {},
                    "is_error": bool(attrs.get("error")),
                }
            )
        status = str(attrs.get("approval.status") or attrs.get("approval.decision") or "").lower()
        if status:
            run.approvals.append(
                {
                    "id": str(attrs.get("approval.id") or ""),
                    "tool": str(attrs.get("approval.tool") or attrs.get("tool.name") or ""),
                    "status": status,
                }
            )
        if attrs.get("gen_ai.request.model") or attrs.get("gen_ai.operation.name"):
            run.model_calls += 1
        for k in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"):
            with contextlib.suppress(TypeError, ValueError):
                run.tokens += int(attrs.get(k) or 0)
        try:
            s_ns = int(sp.get("start_time_unix_nano") or 0)
            e_ns = int(sp.get("end_time_unix_nano") or 0)
        except (TypeError, ValueError):
            s_ns = e_ns = 0
        if s_ns and e_ns >= s_ns:
            b = bounds.setdefault(tid, [s_ns, e_ns])
            b[0] = min(b[0], s_ns)
            b[1] = max(b[1], e_ns)
        status_code = sp.get("status")
        if isinstance(status_code, dict):
            status_code = status_code.get("code")
        if status_code in ("ERROR", "STATUS_CODE_ERROR", 2):
            run.outcome = "failed"
    for tid, (s_ns, e_ns) in bounds.items():
        by_key[tid].duration_ms = max(by_key[tid].duration_ms, (e_ns - s_ns) // 1_000_000)


def is_denied(status: str) -> bool:
    return str(status or "").lower() in _DENIED_STATUSES
