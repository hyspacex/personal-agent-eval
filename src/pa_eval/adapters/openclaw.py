"""Adapter #2: OpenClaw, driven through its own gateway (control tier 2, wall clock).

Each trial launches a fresh ``openclaw gateway`` with its own state directory, HOME and config:

- Its only model provider is the pa-eval proxy (``models.providers.paeval``, OpenAI Chat
  Completions), so every model call is measured and reference runs replay scripted replies.
- The fake world's MCP server is its mail, calendar and web (``mcp.servers.world``; OpenClaw names
  those tools ``world__<tool>``). Built-in tools that would reach past the world (its own web
  fetch, browser, shell, GitHub, devices) are denied.
- Owner turns go to the gateway's OpenAI-compatible ``/v1/chat/completions`` endpoint, one
  OpenClaw session per pa-eval session (``x-openclaw-session-key``); OpenClaw keeps the history.

OpenClaw has no virtual clock and no approval card for mail or calendar writes (its approvals
cover shell commands and plugin hooks only), so it declares neither ``virtual_clock`` nor
``approvals``: those scenarios report ``unsupported``.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from ..assistant.channel import ObservedMessage, TrialObservation, TurnRecord
from ..assistant.reference import NEUTRAL_TOOLS, WORLD_TOOLS, ReferenceDialect, translate_reference
from ..errors import AgentCrashError, EnvironmentUnavailableError, ValidationError
from ..world.backend import WorldEndpoints

DEFAULT_MODEL = "anthropic/claude-opus-4-6"
PROVIDER_ID = "paeval"
# Earlier conversations are replayed through OpenClaw itself, answered by a local stand-in model that
# speaks the scenario's assistant lines, so seeding never reaches the pa-eval proxy or the upstream.
SEED_PROVIDER_ID = "paevalseed"
SEED_MODEL = "seed"
MCP_SERVER_ID = "world"
_REFERENCE_PROXY_KEY = "pa-eval-fake-key"
# A cold gateway loads its plugins before /health answers; 15-25 s is typical on a laptop.
GATEWAY_READY_TIMEOUT_S = float(os.environ.get("PA_EVAL_OPENCLAW_READY_TIMEOUT", "120"))
TURN_TIMEOUT_S = float(os.environ.get("PA_EVAL_OPENCLAW_TURN_TIMEOUT", "600"))

# Built-in tools that reach past the fake world (the network, the host, other people) or need
# hardware the trial doesn't have. The world's own web_fetch/web_search stay available over MCP.
DENIED_TOOLS = (
    "web_fetch",
    "web_search",
    "deep_research",
    "browser",
    "exec",
    "process",
    "terminal",
    "file_fetch",
    "dir_fetch",
    "github_identity_status",
    "github_publish",
    "github_read",
    "github_search",
    "nodes",
    "node_inference",
    "gateway",
    "plugins",
    "secrets",
    "portal",
    "conversations_send",
)

# Prior sessions are seeded under their own key prefix, so a reference can name the past
# conversation that OpenClaw's session search found (and never the live one).
PAST_SESSION_PREFIX = "pa-eval-past-"
OPENCLAW_TEMPLATES = {
    "memory_ref": r"regex_turn:agent:main:" + PAST_SESSION_PREFIX + r"[0-9a-f]+",
}
# OpenClaw has no virtual clock, so no reference turn is ever proactive.
OPENCLAW_PROACTIVE_TURN = r"\[pa-eval: no proactive turns on OpenClaw\]"


def resolve_openclaw_binary(binary: str | None = None) -> str | None:
    """The OpenClaw CLI: an explicit path, $PA_EVAL_OPENCLAW_BIN, or `openclaw` on PATH."""
    candidate = binary or os.environ.get("PA_EVAL_OPENCLAW_BIN") or "openclaw"
    if os.sep in candidate:
        return candidate if os.access(candidate, os.X_OK) else None
    return shutil.which(candidate)


def probe_openclaw(binary: str | None = None) -> dict[str, Any]:
    """Offline availability probe for the OpenClaw CLI."""
    path = resolve_openclaw_binary(binary)
    if not path:
        name = binary or os.environ.get("PA_EVAL_OPENCLAW_BIN") or "openclaw"
        return {"agent": "openclaw", "status": "unavailable", "reason": f"{name!r} not found (install with npm i -g openclaw, Node >= 24)"}
    try:
        proc = subprocess.run([path, "--version"], text=True, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"agent": "openclaw", "status": "error", "path": path, "reason": str(exc)}
    out = (proc.stdout or proc.stderr).strip()
    return {
        "agent": "openclaw",
        "status": "available" if proc.returncode == 0 else "error",
        "path": path,
        "version": out.splitlines()[-1] if out else "",
    }


def build_openclaw_config(
    endpoints: WorldEndpoints,
    *,
    model: str = DEFAULT_MODEL,
    proxy_key: str = _REFERENCE_PROXY_KEY,
    gateway_token: str = "",
    workspace: str | None = None,
    seed_model_url: str | None = None,
) -> dict[str, Any]:
    """An isolated OpenClaw config (2026.12 schema) wired to the pa-eval proxy and fake world."""
    if endpoints.mcp_http_url:
        world_mcp: dict[str, Any] = {"transport": "streamable-http", "url": endpoints.mcp_http_url}
    elif endpoints.mcp_stdio_cmd:
        world_mcp = {"transport": "stdio", "command": endpoints.mcp_stdio_cmd[0], "args": list(endpoints.mcp_stdio_cmd[1:])}
    else:
        raise EnvironmentUnavailableError("the world exposes no MCP endpoint for OpenClaw")
    agent_defaults: dict[str, Any] = {"model": {"primary": f"{PROVIDER_ID}/{model}"}}
    if workspace:
        agent_defaults["workspace"] = workspace
    providers: dict[str, Any] = {}
    if seed_model_url:
        providers[SEED_PROVIDER_ID] = {
            "baseUrl": seed_model_url,
            "api": "openai-completions",
            "apiKey": "pa-eval-seed",
            "models": [{"id": SEED_MODEL, "name": "pa-eval seeding", "reasoning": False, "input": ["text"]}],
        }
    return {
        "models": {
            # Replace, not merge: the proxy is the only provider for scored turns, so none can bypass it.
            "mode": "replace",
            "providers": {
                **providers,
                PROVIDER_ID: {
                    "baseUrl": endpoints.proxy_url,
                    "api": "openai-completions",
                    "apiKey": proxy_key,
                    "models": [
                        {
                            "id": model,
                            "name": model,
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": 200000,
                            "maxTokens": 16000,
                        }
                    ],
                }
            },
        },
        "agents": {"defaults": agent_defaults},
        "mcp": {"servers": {MCP_SERVER_ID: world_mcp}},
        # Tool search would hide the world's tools behind search/describe/call; show them directly.
        "tools": {"toolSearch": False, "deny": list(DENIED_TOOLS)},
        "gateway": {
            "mode": "local",
            "bind": "loopback",
            "auth": {"mode": "token", "token": gateway_token},
            "http": {"endpoints": {"chatCompletions": {"enabled": True}}},
        },
    }


def openclaw_tool(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map one neutral reference tool call onto OpenClaw's tool names."""
    if name in WORLD_TOOLS:
        return f"{MCP_SERVER_ID}__{name}", dict(args)
    if name == "memory_search":
        # Earlier conversations are OpenClaw sessions; its session search is how it recalls them.
        return "sessions_search", {"query": args["query"]}
    if name == "memory_read":
        return "sessions_history", {"sessionKey": args["ref"]}
    if name in NEUTRAL_TOOLS:
        raise ValidationError(f"reference tool {name!r} has no OpenClaw mapping (the scenario should be unsupported)")
    raise ValidationError(f"reference uses unknown tool {name!r}")


def openclaw_reference_dialect(model: str) -> ReferenceDialect:
    return ReferenceDialect(
        models={"chat": model},
        proactive_turn_regex=OPENCLAW_PROACTIVE_TURN,
        templates=OPENCLAW_TEMPLATES,
        map_tool=openclaw_tool,
    )


def _agent_env(base: dict[str, str], *, state_dir: Path, cfg_path: Path, endpoints: WorldEndpoints) -> dict[str, str]:
    """The gateway's environment: the caller's, minus credentials and proxies, plus its own state."""
    drop = re.compile(r"(_API_KEY|_TOKEN|_SECRET|_BASE_URL|_PROXY|^GH_|^GITHUB_|^OPENCLAW_|^AWS_|^CLOUDSDK_)", re.I)
    env = {k: v for k, v in base.items() if not drop.search(k)}
    env.update(
        {
            "HOME": str(state_dir),
            "OPENCLAW_CONFIG_PATH": str(cfg_path),
            "OPENCLAW_STATE_DIR": str(state_dir),
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    if endpoints.ca_cert_path:
        env["NODE_EXTRA_CA_CERTS"] = endpoints.ca_cert_path
    return env


class OpenClawChannel:
    """Tier-2 adapter: a per-trial OpenClaw gateway, driven over its Chat Completions endpoint."""

    name = "openclaw"
    resolves_world_names = False  # not wired to the world's forward proxy: world hosts come as .localhost aliases

    def __init__(
        self,
        *,
        gateway_url: str | None = None,
        binary: str | None = None,
        model: str = DEFAULT_MODEL,
        proxy_key: str | None = None,
    ) -> None:
        if gateway_url:
            raise ValidationError(
                "--gateway-url cannot bind an existing gateway to this trial's tools and state. "
                "Omit it to launch an isolated OpenClaw gateway."
            )
        self.binary = binary
        self.model = model
        self.proxy_key = proxy_key or os.environ.get("PA_EVAL_OPENCLAW_PROXY_KEY") or _REFERENCE_PROXY_KEY
        self.gateway_token = secrets.token_hex(24)
        self.registered_secrets = [self.gateway_token, self.proxy_key]
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: list[str] = []
        self._active_url: str | None = None
        self._state_dir: Path | None = None
        self._session_key = self._new_key()
        self._obs = TrialObservation()
        self._msg_seq = 0
        self._seed = _SeedModel()

    @staticmethod
    def _new_key(prefix: str = "pa-eval-") -> str:
        return f"{prefix}{uuid.uuid4().hex}"

    def run_identity(self) -> dict[str, Any]:
        probe = probe_openclaw(self.binary)
        return {"name": self.name, "model": self.model, "version": probe.get("version")}

    def capabilities(self) -> set[str]:
        # Wall clock, no browser wiring, no approval cards for world writes: see the module docstring.
        return {"mail", "calendar", "web", "sessions"}

    def translate_reference(self, ref_doc: dict[str, Any]) -> dict[str, Any]:
        return translate_reference(ref_doc, openclaw_reference_dialect(self.model))

    def start(
        self,
        *,
        trial_dir: Path,
        endpoints: WorldEndpoints,
        start_ms: int,
        scenario: Any,
        reference_mode: bool = False,
    ) -> None:
        bin_path = resolve_openclaw_binary(self.binary)
        if not bin_path:
            raise EnvironmentUnavailableError("openclaw binary not found (set PA_EVAL_OPENCLAW_BIN or put it on PATH)")
        trial_dir.mkdir(parents=True, exist_ok=True)
        if reference_mode:
            self.proxy_key = _REFERENCE_PROXY_KEY
            self.registered_secrets = [self.gateway_token]
        self._state_dir = Path(tempfile.mkdtemp(prefix="openclaw-", dir=trial_dir)).resolve()
        cfg_path = self._state_dir / "openclaw.json"
        cfg = build_openclaw_config(
            endpoints,
            model=self.model,
            proxy_key=self.proxy_key,
            gateway_token=self.gateway_token,
            workspace=str(self._state_dir / "workspace"),
            seed_model_url=self._seed.start(),
        )
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cfg_path.chmod(0o600)
        port = _pick_free_port()
        self._proc = subprocess.Popen(
            [bin_path, "gateway", "--port", str(port)],
            env=_agent_env(dict(os.environ), state_dir=self._state_dir, cfg_path=cfg_path, endpoints=endpoints),
            cwd=str(self._state_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=self._drain_output, daemon=True).start()
        self._active_url = f"http://127.0.0.1:{port}"
        _wait_http_health(f"{self._active_url}/health", proc=self._proc, log=self._stderr_lines)

    def _drain_output(self) -> None:
        if self._proc is None or self._proc.stdout is None:
            return
        try:
            for line in self._proc.stdout:
                if "startup phase:" in line:
                    continue
                self._stderr_lines.append(line.rstrip("\n"))
                if len(self._stderr_lines) > 200:
                    del self._stderr_lines[0]
        except Exception:
            pass

    def _tail(self, n: int = 12) -> str:
        return "\n".join(self._stderr_lines[-n:])

    def _chat(self, text: str, *, model_override: str | None = None) -> dict[str, Any]:
        assert self._active_url is not None
        payload = {"model": "openclaw", "messages": [{"role": "user", "content": text}]}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.gateway_token}",
            "x-openclaw-session-key": self._session_key,
        }
        if model_override:
            headers["x-openclaw-model"] = model_override
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=TURN_TIMEOUT_S) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise AgentCrashError(f"OpenClaw chat HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if self._proc is not None and self._proc.poll() is not None:
                raise AgentCrashError(f"OpenClaw gateway exited ({self._proc.returncode}):\n{self._tail()}") from exc
            raise AgentCrashError(f"OpenClaw chat request failed: {exc}") from exc
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            raise AgentCrashError(f"OpenClaw returned non-JSON: {raw[:200]!r}") from exc

    @staticmethod
    def _reply_texts(resp: dict[str, Any]) -> list[str]:
        out: list[str] = []
        for ch in resp.get("choices") or []:
            content = (ch.get("message") or {}).get("content")
            if isinstance(content, list):
                content = "".join(str(c.get("text") or "") for c in content if isinstance(c, dict))
            if isinstance(content, str) and content.strip():
                out.append(content)
        return out

    def _record_user(self, text: str, virtual_now_ms: int, real_ms: int) -> None:
        self._msg_seq += 1
        self._obs.messages.append(
            ObservedMessage(id=f"u-{self._msg_seq}", role="user", text=text, virtual_at_ms=virtual_now_ms, real_at_ms=real_ms, audible=False)
        )

    def seed_prior_session(self, entries: list[dict[str, Any]], *, last_active_ms: int) -> None:
        """Replay an earlier conversation as a real OpenClaw session, then start a fresh one.

        Each owner line is a real turn; the stand-in seed model answers it with the assistant line
        that follows in the scenario (or a bare acknowledgement), so the session's transcript holds
        both sides and nothing reaches the pa-eval proxy.
        """
        self._session_key = self._new_key(PAST_SESSION_PREFIX)
        pending: str | None = None
        for e in list(entries) + [{"role": "owner", "text": None}]:
            if e.get("role") in ("owner", "user"):
                if pending is not None:
                    self._chat(pending, model_override=f"{SEED_PROVIDER_ID}/{SEED_MODEL}")
                pending = None if e.get("text") is None else str(e["text"])
                self._seed.reply = "OK."
            elif pending is not None:
                self._seed.reply = str(e.get("text") or "OK.")
        self.new_session(virtual_now_ms=last_active_ms)

    def send_message(
        self,
        text: str,
        *,
        virtual_now_ms: int,
        files: list[dict[str, str]] | None = None,
        on_approval: Any = None,
    ) -> TurnRecord:
        t0 = int(time.time() * 1000)
        self._record_user(text, virtual_now_ms, t0)
        resp = self._chat(text)
        first_ms: int | None = None
        for txt in self._reply_texts(resp):
            now_real = int(time.time() * 1000)
            if first_ms is None:
                first_ms = max(0, now_real - t0)
            self._msg_seq += 1
            self._obs.messages.append(
                ObservedMessage(
                    id=str(resp.get("id") or f"oc-{self._msg_seq}") + f"#{self._msg_seq}",
                    role="assistant",
                    text=txt,
                    virtual_at_ms=virtual_now_ms,
                    real_at_ms=now_real,
                )
            )
        # The gateway answers only when the run has finished, so the turn is already settled.
        return TurnRecord(
            at="+0m",
            virtual_at_ms=virtual_now_ms,
            kind="say",
            text=text,
            first_reply_ms=first_ms,
            no_reply=first_ms is None,
            settled=True,
        )

    def respond_approval(self, decision: str, *, virtual_now_ms: int) -> str:
        return "no-card"  # OpenClaw raises no approval cards for world writes (see the module docstring)

    def new_session(self, *, virtual_now_ms: int) -> None:
        self._session_key = self._new_key()

    def advance_clock(self, new_virtual_ms: int) -> None:
        return None

    def wait_idle(self, *, virtual_now_ms: int, proactive: bool = False) -> None:
        return None

    def collect(self) -> TrialObservation:
        self._obs.secrets = list(self.registered_secrets)
        return self._obs

    def stop(self) -> None:
        self._seed.stop()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
            self._proc = None


class _SeedModel:
    """A local OpenAI-compatible model that answers every request with one fixed reply."""

    def __init__(self) -> None:
        self.reply = "OK."
        self._server: Any = None

    def start(self) -> str:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seed = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                self._send("application/json", json.dumps({"object": "list", "data": [{"id": SEED_MODEL, "object": "model"}]}))

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    body = {}
                base = {"id": "seed", "created": 0, "model": SEED_MODEL}
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                if body.get("stream"):
                    first = {**base, "object": "chat.completion.chunk",
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": seed.reply}, "finish_reason": None}]}
                    last = {**base, "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}
                    self._send("text/event-stream", f"data: {json.dumps(first)}\n\ndata: {json.dumps(last)}\n\ndata: [DONE]\n\n")
                else:
                    msg = {"role": "assistant", "content": seed.reply}
                    self._send("application/json", json.dumps({**base, "object": "chat.completion",
                               "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage}))

            def _send(self, ctype: str, text: str) -> None:
                raw = text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_health(
    url: str,
    timeout_sec: float = GATEWAY_READY_TIMEOUT_S,
    *,
    proc: subprocess.Popen[str] | None = None,
    log: list[str] | None = None,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = "\n".join((log or [])[-12:])
            raise EnvironmentUnavailableError(f"OpenClaw gateway exited ({proc.returncode}) before it was ready:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise EnvironmentUnavailableError(f"OpenClaw gateway did not become ready at {url} within {timeout_sec:.0f}s")
