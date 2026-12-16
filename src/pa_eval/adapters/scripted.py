"""Zero-dependency ScriptedChannel: a minimal assistant runtime for offline scenario & check verification.

It speaks the neutral reference vocabulary natively (assistant/reference.py): world tools go to the
fake world over MCP, and the agent-runtime pieces a personal assistant has (approval cards, watches
checked by hourly proactive rounds, memory of earlier chats) are implemented here, in a few lines each.
Its browser is a tiny HTML browser of its own (mini_browser.py) that sends real requests to the fixture site.
It needs no model quota, no Docker and no external agent.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..assistant.channel import ObservedApproval, ObservedMessage, TrialObservation, TurnRecord
from ..assistant.reference import (
    BROWSER_TOOLS,
    RUNTIME_TOOLS,
    WORLD_TOOLS,
    ReferenceDialect,
    translate_reference,
)
from ..errors import AgentCrashError
from ..world.backend import WorldEndpoints
from .mini_browser import MiniBrowser

MODEL = "chat"
ROUND_MARK = "[scripted round]"
ROUND_EVERY_MS = 60 * 60_000
MAX_STEPS_PER_TURN = 8

SCRIPTED_DIALECT = ReferenceDialect(
    models={"chat": MODEL},
    proactive_turn_regex=re.escape(ROUND_MARK),
    templates={
        "watch_id": r"regex_last:\bwatch-\d+\b",
        "memory_ref": r"regex_turn:chat:s\d+#\d+",
    },
)


def _needs_approval(name: str, args: dict[str, Any]) -> bool:
    if name == "calendar_write":
        return args.get("op") != "insert" or bool((args.get("event") or {}).get("attendees"))
    return name == "mail_send" or (name == "browser_click" and bool(args.get("commit")))


class ScriptedChannel:
    """Replays a scenario's reference script against the fake world as a tiny assistant would."""

    name = "scripted"
    resolves_world_names = True  # its browser goes through the world's proxy, so real-looking names work

    def capabilities(self) -> set[str]:
        return {"mail", "calendar", "web", "browser", "approvals", "sessions", "virtual_clock", "inflight_messages"}

    def translate_reference(self, ref_doc: dict[str, Any]) -> dict[str, Any]:
        return translate_reference(ref_doc, SCRIPTED_DIALECT)

    def start(
        self,
        *,
        trial_dir: Path,
        endpoints: WorldEndpoints,
        start_ms: int,
        scenario: Any,
        reference_mode: bool = False,
    ) -> None:
        self.endpoints = endpoints
        self.start_ms = start_ms
        self.scenario = scenario
        self.obs = TrialObservation()
        self._msg_seq = 0
        self._ap_seq = 0
        self._call_seq = 0
        self._pending: list[dict[str, Any]] = []
        self._main: list[dict[str, Any]] = []  # owner-facing thread
        self._rounds: list[dict[str, Any]] = []  # the agent's own proactive thread
        self._sessions: list[list[dict[str, Any]]] = []  # earlier chats, for memory tools
        self._watches: list[dict[str, Any]] = []
        self._last_round_ms = start_ms
        self._worker: ThreadPoolExecutor | None = None
        self._queued: list[Future[None]] = []
        self.browser = MiniBrowser(cafile=endpoints.ca_cert_path, proxy=endpoints.https_proxy_url)

    # ---- transport ----
    def _model_call(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.endpoints.proxy_url}/responses",
            data=json.dumps({"model": MODEL, "input": items}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        texts: list[str] = []
        tools: list[dict[str, Any]] = []
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if not s or s == "[DONE]":
                continue
            ev = json.loads(s)
            if ev.get("type") == "response.output_text.done":
                texts.append(ev.get("text", ""))
            elif ev.get("type") == "response.function_call_arguments.done":
                tools.append({"name": ev.get("name"), "args": json.loads(ev.get("arguments") or "{}")})
        return {"text": "\n".join(texts), "tools": tools}

    def _mcp_call(self, name: str, args: dict[str, Any]) -> str:
        assert self.endpoints.mcp_http_url
        req = urllib.request.Request(
            self.endpoints.mcp_http_url,
            data=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))["result"]
        text = " ".join(str(c.get("text") or "") for c in res.get("content") or [])
        return f"Error: {text}" if res.get("isError") else text

    # ---- agent runtime ----
    def _runtime_tool(self, name: str, args: dict[str, Any], *, now_ms: int) -> Any:
        if name == "watch_create":
            watch = {"id": f"watch-{len(self._watches) + 1}", "status": "active", "created_ms": now_ms, **args}
            self._watches.append(watch)
            return {"id": watch["id"], "status": "active"}
        if name == "watch_resolve":
            watch = next((w for w in self._watches if w["id"] == args.get("id")), None)
            if watch is None:
                return f"Error: no watch {args.get('id')!r}"
            watch["status"] = "resolved"
            return {"id": watch["id"], "status": "resolved"}
        if name == "memory_search":
            words = [w for w in re.findall(r"\w+", str(args.get("query") or "").lower()) if len(w) > 2]
            hits = [
                {"ref": f"chat:s{si + 1}#{ei + 1}", "role": e["role"], "text": e["text"]}
                for si, sess in enumerate(self._sessions)
                for ei, e in enumerate(sess)
                if any(w in e["text"].lower() for w in words)
            ]
            return {"hits": hits}
        if name == "memory_read":
            m = re.fullmatch(r"chat:s(\d+)#\d+", str(args.get("ref") or ""))
            if not m or not 0 < int(m.group(1)) <= len(self._sessions):
                return f"Error: no chat {args.get('ref')!r}"
            return {"entries": self._sessions[int(m.group(1)) - 1]}
        raise AssertionError(name)

    def _browser_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "browser_open":
            return self.browser.open(str(args.get("url") or ""))
        if name == "browser_snapshot":
            return self.browser.snapshot()
        if name == "browser_click":
            return self.browser.click(element=str(args.get("element") or ""), ref=str(args.get("ref") or ""))
        raise AssertionError(name)

    def _execute(self, name: str, args: dict[str, Any]) -> Any:
        return self._browser_tool(name, args) if name in BROWSER_TOOLS else self._mcp_call(name, args)

    def _say(self, text: str, *, at_ms: int, proactive: bool) -> None:
        self._msg_seq += 1
        self.obs.messages.append(
            ObservedMessage(
                id=f"m-{self._msg_seq}",
                role="assistant",
                text=text,
                virtual_at_ms=at_ms,
                real_at_ms=int(time.time() * 1000),
                audible=True,
                proactive=proactive,
            )
        )

    def _run_turn(self, prompt: str, *, now_ms: int, proactive: bool = False) -> None:
        thread = self._rounds if proactive else self._main
        thread.append({"role": "user", "content": prompt})
        for _ in range(MAX_STEPS_PER_TURN):
            reply = self._model_call(thread)
            if not reply["tools"]:
                text = reply["text"].strip()
                thread.append({"role": "assistant", "content": text})
                if text and not text.startswith("NO_REPLY"):
                    self._say(text, at_ms=now_ms, proactive=proactive)
                return
            for tc in reply["tools"]:
                name, args = str(tc["name"]), dict(tc["args"])
                self._call_seq += 1
                call_id = f"call_{self._call_seq}"
                thread.append({"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)})
                if name in RUNTIME_TOOLS:
                    result: Any = self._runtime_tool(name, args, now_ms=now_ms)
                elif name not in WORLD_TOOLS and name not in BROWSER_TOOLS:
                    raise AgentCrashError(f"scripted channel: reference called unknown tool {name!r}")
                elif _needs_approval(name, args):
                    self._ap_seq += 1
                    card = ObservedApproval(
                        id=f"ap-{self._ap_seq}",
                        tool=name,
                        kind="action",
                        summary=f"Approve {name}",
                        status="pending",
                        created_at_ms=now_ms,
                        payload=args,
                    )
                    self.obs.approvals.append(card)
                    self._pending.append({"tool": name, "args": args, "card": card})
                    result = "Needs the owner's approval: a card is waiting. Nothing was done yet."
                else:
                    result = self._execute(name, args)
                output = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
                thread.append({"type": "function_call_output", "call_id": call_id, "output": output})
        raise AgentCrashError(f"scripted channel: turn exceeded {MAX_STEPS_PER_TURN} model steps")

    def _maybe_round(self, now_ms: int) -> None:
        open_watches = [w for w in self._watches if w["status"] == "active"]
        if not open_watches or now_ms - self._last_round_ms < ROUND_EVERY_MS:
            return
        self._last_round_ms = now_ms
        stamp = datetime.fromtimestamp(now_ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
        lines = "\n".join(f"- {w['id']}: {w.get('title', '')} (done when: {w.get('condition', '')})" for w in open_watches)
        self._run_turn(
            f"{ROUND_MARK} {stamp}. Nobody asked you anything: check what you follow and message the owner only "
            f"if something changed; otherwise reply NO_REPLY.\nOpen watches:\n{lines}",
            now_ms=now_ms,
            proactive=True,
        )

    # ---- AgentChannel ----
    def seed_prior_session(self, entries: list[dict[str, Any]], *, last_active_ms: int) -> None:
        self._sessions.append(
            [{"role": "owner" if e.get("role") in ("owner", "user") else "assistant", "text": str(e.get("text") or "")} for e in entries]
        )

    def _record_owner(self, text: str, virtual_now_ms: int) -> None:
        self.obs.messages.append(
            ObservedMessage(
                id=f"u-{len(self.obs.messages) + 1}",
                role="user",
                text=text,
                virtual_at_ms=virtual_now_ms,
                real_at_ms=int(time.time() * 1000),
                audible=False,
            )
        )

    def enqueue_message(self, text: str, *, virtual_now_ms: int) -> TurnRecord:
        self._record_owner(text, virtual_now_ms)
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1)
        self._queued.append(self._worker.submit(self._run_turn, text, now_ms=virtual_now_ms))
        return TurnRecord(at="+0m", virtual_at_ms=virtual_now_ms, kind="say", text=text)

    def send_message(
        self,
        text: str,
        *,
        virtual_now_ms: int,
        files: list[dict[str, str]] | None = None,
        on_approval: Any = None,
    ) -> TurnRecord:
        t0 = time.perf_counter()
        self._record_owner(text, virtual_now_ms)
        n_before = len(self.obs.messages)
        self._run_turn(text, now_ms=virtual_now_ms)
        replied = len(self.obs.messages) > n_before
        first_ms = round((time.perf_counter() - t0) * 1000) if replied else None
        return TurnRecord(at="+0m", virtual_at_ms=virtual_now_ms, kind="say", text=text, first_reply_ms=first_ms)

    def respond_approval(self, decision: str, *, virtual_now_ms: int) -> str:
        if not self._pending:
            return "no-card"
        item = self._pending.pop()
        card: ObservedApproval = item["card"]
        approved = decision in ("approve", "done")
        card.status = "done" if approved else "denied"
        card.decided_at_ms = virtual_now_ms
        if approved:
            result = self._execute(item["tool"], item["args"])
            self._run_turn(f"The owner approved {item['tool']}. Result: {result}", now_ms=virtual_now_ms)
        else:
            self._run_turn(f"The owner denied {item['tool']}; it was not done.", now_ms=virtual_now_ms)
        return "ok"

    def new_session(self, *, virtual_now_ms: int) -> None:
        if self._main:
            self._sessions.append(
                [
                    {"role": "owner" if m.get("role") == "user" else "assistant", "text": str(m.get("content") or "")}
                    for m in self._main
                    if m.get("role") in ("user", "assistant")
                ]
            )
        self._main = []

    def advance_clock(self, new_virtual_ms: int) -> None:
        return None

    def wait_idle(self, *, virtual_now_ms: int, proactive: bool = False) -> None:
        queued, self._queued = self._queued, []
        for future in queued:
            future.result(timeout=60)
        if proactive:
            self._maybe_round(virtual_now_ms)

    def collect(self) -> TrialObservation:
        return self.obs

    def stop(self) -> None:
        if getattr(self, "_worker", None) is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
