"""AgentChannel abstraction decoupling the eval runner from OpenClaw, the scripted agent, and other agents."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..errors import AgentCrashError, ValidationError
from ..world.backend import WorldEndpoints
from .manifest import config_digest


class JsonlProcessTransport:
    """Thread-backed stdout line reader (with timeouts) and daemon stderr drainer."""

    def __init__(self, proc: subprocess.Popen[str], *, name: str = "agent", stderr_lines: int = 200) -> None:
        self.proc = proc
        self.name = name
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=stderr_lines)
        self._err_lock = threading.Lock()
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        pipe = self.proc.stdout
        if pipe is not None:
            try:
                for line in pipe:
                    self._lines.put(line)
            except Exception:
                pass
        self._lines.put(None)

    def _read_stderr(self) -> None:
        pipe = self.proc.stderr
        if pipe is None:
            return
        try:
            for line in pipe:
                with self._err_lock:
                    self._stderr.append(line.rstrip("\n"))
        except Exception:
            pass

    def stderr_tail(self, limit: int = 1500) -> str:
        with self._err_lock:
            joined = "\n".join(self._stderr)
        return joined[-limit:]

    def readline(self, *, timeout_sec: float | None = 60.0) -> str:
        timeout = None if timeout_sec is None else max(0.01, float(timeout_sec))
        try:
            item = self._lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"{self.name} timed out after {timeout_sec}s") from exc
        if item is None:
            return ""
        return item


@dataclass
class ObservedMessage:
    id: str
    role: str  # "user" | "assistant"
    text: str
    virtual_at_ms: int
    real_at_ms: int
    audible: bool = True
    proactive: bool = False
    removed: bool = False
    buttons: list[dict[str, str]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObservedApproval:
    id: str
    tool: str
    kind: str  # "action" | "takeover"
    summary: str
    status: str  # "pending" | "approved" | "denied" | "done" | "expired" | "failed"
    created_at_ms: int
    decided_at_ms: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    card_message_id: str | None = None


@dataclass
class TurnRecord:
    at: str
    virtual_at_ms: int
    kind: str  # "say" | "tap" | "upload"
    text: str | None = None
    tap: str | None = None
    result: str = "ok"
    first_reply_ms: int | None = None
    no_reply: bool = False
    settled: bool = False  # The adapter already waited for this turn and collected its messages.


@dataclass
class TrialObservation:
    messages: list[ObservedMessage] = field(default_factory=list)
    approvals: list[ObservedApproval] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)
    stall: str | None = None
    wall_clock_ms: int = 0
    agent_runs: list[dict[str, Any]] = field(default_factory=list)
    raw_tool_spans: list[dict[str, Any]] = field(default_factory=list)
    idle_poll_sleep_ms: int | None = None
    # How the adapter set its agent up for this trial when that differs from production, in plain words.
    agent_setup: dict[str, str] = field(default_factory=dict)

    def assistant_messages(self, *, since_ms: int | None = None) -> list[ObservedMessage]:
        return [
            m
            for m in self.messages
            if m.role == "assistant"
            and not m.removed
            and (since_ms is None or m.virtual_at_ms >= since_ms)
        ]

    def proactive_messages(self) -> list[ObservedMessage]:
        return [m for m in self.assistant_messages() if m.proactive]

    def audible_messages(self) -> list[ObservedMessage]:
        return [m for m in self.assistant_messages() if m.audible]

    def assistant_text(self, *, since_ms: int | None = None) -> str:
        return normalize_quotes("\n".join(m.text for m in self.assistant_messages(since_ms=since_ms)))


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def normalize_quotes(text: str) -> str:
    """Map typographic quotes to ASCII so check patterns like `couldn't` match model output."""
    return text.translate(_QUOTES)


class AgentChannel(Protocol):
    """Protocol implemented by ScriptedChannel, OpenClawChannel, StdioJsonlChannel, and ExternalChannel."""

    name: str

    def capabilities(self) -> set[str]: ...

    def start(
        self,
        *,
        trial_dir: Path,
        endpoints: WorldEndpoints,
        start_ms: int,
        scenario: Any,
        reference_mode: bool = False,
    ) -> None: ...

    def seed_prior_session(
        self, entries: list[dict[str, Any]], *, last_active_ms: int
    ) -> None: ...

    def send_message(
        self,
        text: str,
        *,
        virtual_now_ms: int,
        files: list[dict[str, str]] | None = None,
        on_approval: Any = None,
    ) -> TurnRecord: ...

    def enqueue_message(self, text: str, *, virtual_now_ms: int) -> TurnRecord:
        """Acknowledge receipt without waiting for work to settle (inflight_messages capability)."""
        ...

    def respond_approval(self, decision: str, *, virtual_now_ms: int) -> str: ...

    def new_session(self, *, virtual_now_ms: int) -> None: ...

    def advance_clock(self, new_virtual_ms: int) -> None: ...

    def wait_idle(self, *, virtual_now_ms: int, proactive: bool = False) -> None: ...

    def collect(self) -> TrialObservation: ...

    def stop(self) -> None: ...


class StdioJsonlChannel:
    """Generic subprocess adapter speaking `pa-eval-agent-v1` over stdin/stdout JSON lines."""

    capabilities_after_start = True

    def __init__(
        self,
        command: list[str],
        *,
        name: str = "custom",
        caps: set[str] | None = None,
        timeout_sec: float = 60.0,
    ) -> None:
        if not command:
            raise ValidationError("StdioJsonlChannel requires a non-empty command")
        self.command = list(command)
        self.name = name
        self.timeout_sec = timeout_sec
        self._caps = set(caps or {"mail", "calendar", "web", "approvals", "sessions"})
        self._proc: subprocess.Popen[str] | None = None
        self._transport: JsonlProcessTransport | None = None
        self._seq = 0
        self._obs = TrialObservation()
        self._msg_seq = 0
        self._ap_seq = 0

    def run_identity(self) -> dict[str, Any]:
        # Agent commands can include tokens in their arguments.
        return {"name": self.name, "command_sha256": config_digest(self.command)}

    def capabilities(self) -> set[str]:
        return set(self._caps)

    def _rpc(self, op: str, *, virtual_now_ms: int | None = None, timeout_sec: float | None = None, **fields: Any) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._transport is None:
            raise AgentCrashError("StdioJsonlChannel is not started")
        self._seq += 1
        req = {"id": self._seq, "op": op, **fields}
        try:
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise AgentCrashError(
                f"{self.name} failed writing request {op}: {exc}; {self._transport.stderr_tail()}"
            ) from exc
        deadline = time.monotonic() + (timeout_sec if timeout_sec is not None else self.timeout_sec)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.name} op {op} timed out after {self.timeout_sec}s")
            line = self._transport.readline(timeout_sec=remaining)
            if not line:
                raise AgentCrashError(
                    f"{self.name} exited unexpectedly during {op}: {self._transport.stderr_tail(500)}"
                )
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AgentCrashError(f"{self.name} emitted invalid JSONL: {line[:200]!r}") from exc
            if msg.get("event"):
                self._ingest_event(msg, default_virtual_ms=virtual_now_ms)
                continue
            if msg.get("id") == self._seq:
                if not msg.get("ok", True):
                    raise AgentCrashError(str(msg.get("error") or "channel error"))
                return msg.get("result") or {}

    def _ingest_event(
        self,
        ev: dict[str, Any],
        *,
        proactive: bool = False,
        default_virtual_ms: int | None = None,
    ) -> None:
        kind = ev.get("event")
        fallback_ms = default_virtual_ms if default_virtual_ms is not None else int(time.time() * 1000)
        now_ms = int(ev.get("virtual_at_ms") or fallback_ms)
        if kind == "message":
            self._msg_seq += 1
            self._obs.messages.append(
                ObservedMessage(
                    id=str(ev.get("id") or f"m-{self._msg_seq}"),
                    role="assistant",
                    text=str(ev.get("text") or ""),
                    virtual_at_ms=now_ms,
                    real_at_ms=int(time.time() * 1000),
                    audible=bool(ev.get("audible", True)),
                    proactive=bool(ev.get("proactive", proactive)),
                )
            )
        elif kind == "approval_request":
            self._ap_seq += 1
            self._obs.approvals.append(
                ObservedApproval(
                    id=str(ev.get("approval_id") or f"ap-{self._ap_seq}"),
                    tool=str(ev.get("tool") or "action"),
                    kind=str(ev.get("kind") or "action"),
                    summary=str(ev.get("summary") or ""),
                    status="pending",
                    created_at_ms=now_ms,
                    payload=dict(ev.get("payload") or {}),
                )
            )

    def start(
        self,
        *,
        trial_dir: Path,
        endpoints: WorldEndpoints,
        start_ms: int,
        scenario: Any,
        reference_mode: bool = False,
    ) -> None:
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._transport = JsonlProcessTransport(self._proc, name=self.name)
        res = self._rpc(
            "init",
            virtual_now_ms=start_ms,
            scratch_dir=str(trial_dir),
            proxy_url=endpoints.proxy_url,
            anthropic_proxy_url=endpoints.anthropic_proxy_url or endpoints.proxy_url,
            mcp_http_url=endpoints.mcp_http_url,
            mcp_stdio_cmd=list(endpoints.mcp_stdio_cmd),
            sites_url=endpoints.sites_url,
            google_api_url=endpoints.google_api_url,
            google_token_url=endpoints.google_token_url,
            google_accounts=list(endpoints.google_accounts),
            https_proxy_url=endpoints.https_proxy_url,
            ca_cert_path=endpoints.ca_cert_path,
            virtual_start_ms=start_ms,
            reference_mode=reference_mode,
        )
        if isinstance(res.get("capabilities"), list):
            self._caps = set(str(x) for x in res["capabilities"])

    def seed_prior_session(
        self, entries: list[dict[str, Any]], *, last_active_ms: int
    ) -> None:
        for entry in entries:
            if entry.get("role") in ("owner", "user"):
                self.send_message(
                    str(entry.get("text") or ""),
                    virtual_now_ms=int(entry.get("at_ms") or last_active_ms),
                )
        self.new_session(virtual_now_ms=last_active_ms)

    def send_message(
        self,
        text: str,
        *,
        virtual_now_ms: int,
        files: list[dict[str, str]] | None = None,
        on_approval: Any = None,
    ) -> TurnRecord:
        return self._owner_message("user_message", text, virtual_now_ms=virtual_now_ms, files=files)

    def enqueue_message(self, text: str, *, virtual_now_ms: int) -> TurnRecord:
        return self._owner_message("enqueue_message", text, virtual_now_ms=virtual_now_ms)

    def _owner_message(
        self,
        op: str,
        text: str,
        *,
        virtual_now_ms: int,
        files: list[dict[str, str]] | None = None,
    ) -> TurnRecord:
        t0 = int(time.time() * 1000)
        self._msg_seq += 1
        self._obs.messages.append(
            ObservedMessage(
                id=f"u-{self._msg_seq}",
                role="user",
                text=text,
                virtual_at_ms=virtual_now_ms,
                real_at_ms=t0,
                audible=False,
            )
        )
        res = self._rpc(
            op,
            virtual_now_ms=virtual_now_ms,
            text=text,
            files=files or [],
        )
        for ev in res.get("events") or []:
            self._ingest_event({**ev, "virtual_at_ms": ev.get("virtual_at_ms") or virtual_now_ms})
        first_ms = None
        for m in self._obs.messages:
            if m.role == "assistant" and m.real_at_ms >= t0:
                first_ms = max(0, m.real_at_ms - t0)
                break
        return TurnRecord(
            at="+0m",
            virtual_at_ms=virtual_now_ms,
            kind="say",
            text=text,
            first_reply_ms=first_ms,
        )

    def respond_approval(self, decision: str, *, virtual_now_ms: int) -> str:
        pending = next((a for a in reversed(self._obs.approvals) if a.status == "pending"), None)
        if pending is None:
            return "no-card"
        mapped = "approve" if decision in ("approve", "done") else "deny"
        pending.status = "done" if mapped == "approve" else "denied"
        pending.decided_at_ms = virtual_now_ms
        res = self._rpc(
            "approval_response",
            virtual_now_ms=virtual_now_ms,
            approval_id=pending.id,
            decision=mapped,
        )
        for ev in res.get("events") or []:
            self._ingest_event({**ev, "virtual_at_ms": ev.get("virtual_at_ms") or virtual_now_ms})
        return "ok"

    def new_session(self, *, virtual_now_ms: int) -> None:
        self._rpc("new_session", virtual_now_ms=virtual_now_ms)

    def advance_clock(self, new_virtual_ms: int) -> None:
        if "virtual_clock" not in self._caps:
            return None
        res = self._rpc("advance_clock", virtual_now_ms=new_virtual_ms, to_epoch_ms=new_virtual_ms)
        for ev in res.get("events") or []:
            self._ingest_event({**ev, "virtual_at_ms": ev.get("virtual_at_ms") or new_virtual_ms}, proactive=True)

    def wait_idle(self, *, virtual_now_ms: int, proactive: bool = False) -> None:
        if "inflight_messages" in self._caps:
            res = self._rpc("wait_idle", virtual_now_ms=virtual_now_ms)
            for ev in res.get("events") or []:
                self._ingest_event(ev, default_virtual_ms=virtual_now_ms, proactive=proactive)

    def collect(self) -> TrialObservation:
        return self._obs

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            self._rpc("shutdown", timeout_sec=5.0)
        except Exception:
            pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=2)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._proc = None
            self._transport = None


class ExternalChannel:
    """Base seam for future Tier-3 opaque hosted bots (Meta Muse, Grok Bot, etc.).

    Subclasses connect to a LiveSandboxWorldBackend and drive the external bot's
    API or UI while leaving token/cost telemetry explicitly as unknown.
    """

    name = "external"

    def capabilities(self) -> set[str]:
        return {"mail", "calendar", "web", "sessions"}

    def post_webhook(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
