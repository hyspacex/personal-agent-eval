"""Universal routing LLM proxy with cost/token/TTFT/loop telemetry and SSE reference replay."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

# accept-encoding is dropped so upstream replies uncompressed: the proxy parses telemetry from the
# body and strips content-encoding on the way back, so a gzip body would reach the agent undecodable.
_DROP_REQ_HEADERS = frozenset({"host", "content-length", "connection", "transfer-encoding", "accept-encoding"})
_DROP_RESP_HEADERS = frozenset({"content-encoding", "content-length", "transfer-encoding", "connection"})

# Approximate USD per 1M tokens for universal cost-per-success estimation when upstream omits cost.
DEFAULT_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "claude-opus": (15.0, 75.0),
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (0.8, 4.0),
    "gpt-6": (2.5, 10.0),
    "gpt-5": (2.0, 8.0),
    "gpt-4o": (2.5, 10.0),
    "gemini": (1.25, 5.0),
    "ollama/": (0.0, 0.0),
}


def estimate_tokens_cost_usd(
    model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0
) -> float | None:
    lower = model.lower()
    for prefix, (in_rate, out_rate) in DEFAULT_PRICE_PER_M.items():
        if prefix in lower:
            uncached = max(0, input_tokens - cached_tokens)
            return (uncached * in_rate + cached_tokens * in_rate * 0.1 + output_tokens * out_rate) / 1_000_000
    return None


@dataclass
class ModelAttempt:
    seq: int
    path: str
    model: str
    status: int
    dur_ms: int
    ttft_ms: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _extract_usage_from_obj(obj: dict[str, Any]) -> tuple[int, int, int] | None:
    # OpenAI Responses API: response.completed -> response.usage
    resp = obj.get("response")
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        u = resp["usage"]
        inp = int(u.get("input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        cached = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        return inp, out, cached
    # Chat completions / Anthropic usage
    u = obj.get("usage")
    if isinstance(u, dict):
        inp = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        out = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
        cached = int(
            u.get("cache_read_input_tokens")
            or (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            or (u.get("input_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        return inp, out, cached
    return None


def _canonical_args_key(args: Any) -> str:
    try:
        if isinstance(args, str):
            args = json.loads(args)
        return json.dumps(args, sort_keys=True, ensure_ascii=False)
    except Exception:
        return str(args)


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


class RoutingProxy:
    """Loopback OpenAI/Anthropic routing proxy + declarative scripted SSE reference server."""

    def __init__(
        self,
        *,
        upstream_url: str | None = None,
        cap: int = 0,
        on_stall: Callable[[], None] | None = None,
        template_resolver: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self.cap = cap
        self.on_stall = on_stall
        self.template_resolver = template_resolver

        self._lock = threading.RLock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

        self.calls = 0
        self.refused = 0
        self.stalled = False
        self.upstream_errors = 0
        self.upstream_ok = 0
        self.upstream_http_errors: dict[int, int] = {}
        self.failing_next = 0
        self.attempts: list[ModelAttempt] = []

        # None until a reference script is explicitly configured. Its queues may be empty.
        self._queues: dict[str, list[dict[str, Any]]] | None = None
        self.configuration_error: str | None = None
        self._known_models: set[str] = set()
        self._utility_models: set[str] = set()
        self._seq = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def fail_next(self, n: int) -> None:
        with self._lock:
            self.failing_next = n

    def mark_utility_model(self, model: str) -> None:
        with self._lock:
            self._utility_models.add(model)
            self._known_models.add(model)

    def configure_reference(self, ref_doc: dict[str, Any]) -> None:
        with self._lock:
            self._queues = {}
            for model in ref_doc.get("utility_models") or []:
                self.mark_utility_model(str(model))
            for model, replies in (ref_doc.get("replies") or {}).items():
                self.queue_replies(str(model), replies)

    def queue_replies(self, model: str, replies: list[dict[str, Any]]) -> None:
        with self._lock:
            if self._queues is None:
                self._queues = {}
            if model != "*":
                self._known_models.add(model)
            self._queues.setdefault(model, []).extend(dict(r) for r in replies)

    def _matches_rule(self, rule: dict[str, Any], body_text: str, body: dict[str, Any]) -> bool:
        if "match_contains" in rule:
            needle = str(rule["match_contains"])
            if needle not in body_text:
                return False
        if "match_regex" in rule:
            if not re.search(str(rule["match_regex"]), body_text, re.DOTALL):
                return False
        if "match_last_user_contains" in rule:
            last_user = _extract_last_user_text(body)
            if str(rule["match_last_user_contains"]) not in last_user:
                return False
        if "match_last_turn_contains" in rule:
            last_turn = _extract_last_turn_text(body)
            if str(rule["match_last_turn_contains"]) not in last_turn:
                return False
        if "match_last_turn_regex" in rule:
            # A list means every pattern must match.
            last_turn = _extract_last_turn_text(body)
            for pat in _patterns(rule["match_last_turn_regex"]):
                if not re.search(pat, last_turn, re.DOTALL):
                    return False
        if "match_last_turn_not_regex" in rule:
            # A list means no pattern may match.
            last_turn = _extract_last_turn_text(body)
            for pat in _patterns(rule["match_last_turn_not_regex"]):
                if re.search(pat, last_turn, re.DOTALL):
                    return False
        return True

    def _take_scripted_reply(self, model: str, body_text: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            assert self._queues is not None
            for key in (model, "*"):
                q = self._queues.get(key)
                if not q:
                    continue
                for idx, rule in enumerate(q):
                    if self._matches_rule(rule, body_text, body):
                        rem = int(rule.get("repeat", 1))
                        if rem > 1:
                            rule["repeat"] = rem - 1
                            return dict(rule)
                        return q.pop(idx)
            # Utility models get quiet defaults after explicitly queued replies so background steps don't hang.
            if model in self._utility_models:
                if "ideas" in body_text.lower() or "json" in body_text.lower():
                    return {"chunks": [{"text": '{"ideas":[]}'}]}
                return {"chunks": [{"text": "NO_REPLY"}]}
            return {"chunks": [{"text": "NO_REPLY"}]}

    def _expand_templates(self, value: Any, body: dict[str, Any]) -> Any:
        if isinstance(value, str):
            def repl(m: re.Match[str]) -> str:
                expr = m.group(1)
                if expr.startswith("regex_last:"):
                    # Last match of the pattern anywhere in the request (e.g. the newest id the agent saw).
                    pat = expr[len("regex_last:") :]
                    hits = re.findall(pat, json.dumps(body, ensure_ascii=False))
                    if not hits:
                        return ""
                    last = hits[-1]
                    return last[0] if isinstance(last, tuple) else str(last)
                if expr.startswith("regex_turn:"):
                    pat = expr[len("regex_turn:") :]
                    turn_s = _extract_last_turn_text(body)
                    matches = re.findall(pat, turn_s)
                    if not matches:
                        return ""
                    last = matches[-1]
                    return last[0] if isinstance(last, tuple) else str(last)
                if expr.startswith("regex:"):
                    pat = expr[len("regex:") :]
                    body_s = json.dumps(body)
                    mm = re.search(pat, body_s)
                    return mm.group(1) if mm and mm.lastindex else (mm.group(0) if mm else "")
                if self.template_resolver is not None:
                    return self.template_resolver(expr, body)
                return m.group(0)

            return re.sub(r"\{\{([^{}]+)\}\}", repl, value)
        if isinstance(value, list):
            return [self._expand_templates(x, body) for x in value]
        if isinstance(value, dict):
            return {k: self._expand_templates(v, body) for k, v in value.items()}
        return value

    def start(self) -> str:
        if self._server is not None:
            return self.url
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or "0")
                return self.rfile.read(length) if length > 0 else b""

            def _handle_request(self) -> None:
                raw_body = self._read_body()
                parsed = urlparse(self.path)
                path = re.sub(r"^(?:/v1)+", "", parsed.path or "/")
                if not path.startswith("/"):
                    path = f"/{path}"
                is_model = self.command == "POST" and bool(
                    re.match(r"^/(responses|chat/completions|messages)$", path)
                )
                body_text = raw_body.decode("utf-8", errors="replace") if raw_body else ""
                try:
                    body_json = json.loads(body_text) if body_text else {}
                except Exception:
                    body_json = {}
                model = str(body_json.get("model") or "")
                if model:
                    with proxy._lock:
                        proxy._known_models.add(model)

                if is_model:
                    with proxy._lock:
                        if proxy.failing_next > 0:
                            proxy.failing_next -= 1
                            self._send_json(500, {"error": {"message": "pa-eval failNext"}})
                            return
                        if proxy.cap > 0 and proxy.calls >= proxy.cap:
                            proxy.refused += 1
                            stalled_now = not proxy.stalled
                            proxy.stalled = True
                            if stalled_now and proxy.on_stall:
                                proxy.on_stall()
                            self._send_json(500, {"error": {"message": "pa-eval model-call cap reached"}})
                            return
                        proxy.calls += 1
                        proxy._seq += 1
                        seq = proxy._seq
                else:
                    with proxy._lock:
                        proxy._seq += 1
                        seq = proxy._seq

                # Local fixture for image generation/edits so avatar/image calls never spend quota.
                if self.command == "POST" and path.startswith("/images/"):
                    self._send_json(200, {"data": [{"b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}]})
                    return

                if proxy._queues is not None:
                    self._serve_scripted(path, seq, model, body_text, body_json)
                    return

                if proxy.upstream_url is None:
                    message = "model proxy has no upstream configured for this run (supply --upstream-proxy)"
                    with proxy._lock:
                        proxy.configuration_error = message
                    self._send_json(503, {"error": {"message": message}})
                    return

                self._forward_upstream(path, seq, model, raw_body, is_model)

            def _serve_scripted(
                self, path: str, seq: int, model: str, body_text: str, body_json: dict[str, Any]
            ) -> None:
                t0 = time.monotonic()
                if self.command == "GET" and path == "/models":
                    with proxy._lock:
                        models = sorted(proxy._known_models)
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m, "object": "model", "created": 0, "owned_by": "pa-eval"} for m in models],
                        },
                    )
                    return
                if path not in ("/responses", "/chat/completions", "/messages"):
                    self._send_json(404, {"error": {"message": f"fake model: no route {self.command} {path}"}})
                    return

                rule = proxy._take_scripted_reply(model, body_text, body_json)
                status = int(rule.get("status") or 200)
                if status != 200:
                    self._send_json(status, {"error": {"message": f"scripted status {status}"}})
                    with proxy._lock:
                        proxy.attempts.append(
                            ModelAttempt(seq=seq, path=path, model=model, status=status, dur_ms=int((time.monotonic() - t0) * 1000), error=f"HTTP {status}")
                        )
                    return

                delay_ms = int(rule.get("first_delay_ms") or 0)
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000)

                chunks = proxy._expand_templates(rule.get("chunks") or [{"text": "ok"}], body_json)
                usage = rule.get("usage") or {}
                in_tok = int(usage.get("input", 10))
                out_tok = int(usage.get("output", 5))
                cached_tok = int(usage.get("cached", 0))

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                tool_calls: list[dict[str, Any]] = []
                ttft_ms: int | None = None

                if path == "/responses":
                    ttft_ms, tool_calls = _stream_responses_sse(
                        self.wfile, seq, model, chunks, in_tok, out_tok, cached_tok, t0
                    )
                elif path == "/chat/completions":
                    ttft_ms, tool_calls = _stream_completions_sse(
                        self.wfile, seq, model, body_json, chunks, in_tok, out_tok, cached_tok, t0
                    )
                else:
                    ttft_ms, tool_calls = _stream_anthropic_sse(
                        self.wfile, seq, model, chunks, in_tok, out_tok, cached_tok, t0
                    )
                self.close_connection = True

                with proxy._lock:
                    proxy.attempts.append(
                        ModelAttempt(
                            seq=seq,
                            path=path,
                            model=model,
                            status=200,
                            dur_ms=int((time.monotonic() - t0) * 1000),
                            ttft_ms=ttft_ms,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cached_tokens=cached_tok,
                            cost_usd=0.0,
                            tool_calls=tool_calls,
                        )
                    )

            def _forward_upstream(
                self, path: str, seq: int, model: str, raw_body: bytes, is_model: bool
            ) -> None:
                t0 = time.monotonic()
                target = f"{proxy.upstream_url}{path}"
                if urlparse(self.path).query:
                    target += f"?{urlparse(self.path).query}"
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in _DROP_REQ_HEADERS
                }
                req = urllib.request.Request(
                    target,
                    data=raw_body if raw_body else None,
                    headers=headers,
                    method=self.command,
                )
                status_seen = 0
                headers_sent = False
                ttft_ms: int | None = None
                try:
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        status_seen = resp.status
                        if is_model:
                            with proxy._lock:
                                proxy.upstream_ok += 1
                        self.send_response(status_seen)
                        for k, v in resp.headers.items():
                            if k.lower() not in _DROP_RESP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        self.close_connection = True

                        ctype = (resp.headers.get("Content-Type") or "").lower()
                        buf = bytearray()
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                            if not chunk:
                                break
                            if ttft_ms is None:
                                ttft_ms = int((time.monotonic() - t0) * 1000)
                            buf.extend(chunk)
                            self.wfile.write(chunk)
                            self.wfile.flush()

                        if is_model:
                            inp, out, cached, tools = _parse_upstream_telemetry(
                                ctype, bytes(buf)
                            )
                            has_usage = inp is not None or out is not None
                            in_val = inp or 0
                            out_val = out or 0
                            with proxy._lock:
                                proxy.attempts.append(
                                    ModelAttempt(
                                        seq=seq,
                                        path=path,
                                        model=model,
                                        status=status_seen,
                                        dur_ms=int((time.monotonic() - t0) * 1000),
                                        ttft_ms=ttft_ms,
                                        input_tokens=in_val,
                                        output_tokens=out_val,
                                        cached_tokens=cached,
                                        cost_usd=(
                                            estimate_tokens_cost_usd(model, in_val, out_val, cached)
                                            if has_usage
                                            else None
                                        ),
                                        tool_calls=tools,
                                    )
                                )
                except urllib.error.HTTPError as exc:
                    body = exc.read()
                    self.send_response(exc.code)
                    self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    if is_model:
                        with proxy._lock:
                            proxy.upstream_http_errors[exc.code] = proxy.upstream_http_errors.get(exc.code, 0) + 1
                            proxy.attempts.append(
                                ModelAttempt(
                                    seq=seq,
                                    path=path,
                                    model=model,
                                    status=exc.code,
                                    dur_ms=int((time.monotonic() - t0) * 1000),
                                    error=f"HTTP {exc.code}",
                                )
                            )
                except Exception as exc:
                    with proxy._lock:
                        proxy.upstream_errors += 1
                        if is_model:
                            proxy.attempts.append(
                                ModelAttempt(
                                    seq=seq,
                                    path=path,
                                    model=model,
                                    status=status_seen or 502,
                                    dur_ms=int((time.monotonic() - t0) * 1000),
                                    ttft_ms=ttft_ms,
                                    error=str(exc),
                                )
                            )
                    if not headers_sent:
                        self._send_json(502, {"error": {"message": f"pa-eval proxy: upstream error ({exc})"}})

            def do_GET(self) -> None:
                self._handle_request()

            def do_POST(self) -> None:
                self._handle_request()

        srv = _QuietHTTPServer(("127.0.0.1", 0), Handler)
        self.port = srv.server_address[1]
        self._server = srv
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        self._thread = t
        return self.url

    def stop(self) -> None:
        srv = self._server
        self._server = None
        if srv is not None:
            srv.shutdown()
            srv.server_close()

    def telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            attempts = list(self.attempts)
        ttfts = sorted(a.ttft_ms for a in attempts if a.ttft_ms is not None)
        med_ttft = ttfts[len(ttfts) // 2] if ttfts else None
        all_tools: list[dict[str, Any]] = []
        for a in attempts:
            all_tools.extend(a.tool_calls)
        longest_run = _longest_identical_tool_run(attempts)
        costs = [a.cost_usd for a in attempts if a.cost_usd is not None]
        return {
            "model_calls": self.calls,
            "requested_models": sorted({a.model for a in attempts if a.model}),
            "configuration_error": self.configuration_error,
            "refused": self.refused,
            "stalled": self.stalled,
            "upstream_errors": self.upstream_errors,
            "upstream_ok": self.upstream_ok,
            "upstream_http_errors": {str(k): v for k, v in sorted(self.upstream_http_errors.items())},
            "tokens_in": sum(a.input_tokens for a in attempts),
            "tokens_out": sum(a.output_tokens for a in attempts),
            "tokens_cached": sum(a.cached_tokens for a in attempts),
            "cost_usd": sum(costs) if costs and len(costs) == len(attempts) else None,
            "ttft_ms_median": med_ttft,
            "tool_calls": all_tools,
            "longest_identical_tool_run": longest_run,
        }


def _patterns(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _extract_last_user_text(body: dict[str, Any]) -> str:
    # Chat Completions / Anthropic `messages`, or Responses API `input`.
    msgs = body.get("messages") or body.get("input") or []
    if isinstance(msgs, str):
        return msgs
    if isinstance(msgs, list):
        for item in reversed(msgs):
            if isinstance(item, dict) and item.get("role") == "user":
                content = item.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        str(part.get("text") or "")
                        for part in content
                        if isinstance(part, dict)
                    )
    return ""


def _extract_last_turn_text(body: dict[str, Any]) -> str:
    """Serialize items from the latest user message onward (avoids prior-round history)."""
    msgs = body.get("messages") or body.get("input") or []
    if isinstance(msgs, str):
        return msgs
    if isinstance(msgs, list):
        start = 0
        for idx, item in enumerate(msgs):
            if isinstance(item, dict) and item.get("role") == "user":
                start = idx
        return json.dumps(msgs[start:], ensure_ascii=False)
    return json.dumps(msgs, ensure_ascii=False)


def _longest_identical_tool_run(attempts: list[ModelAttempt]) -> dict[str, Any]:
    """Longest consecutive identical tool-call streak within an unbroken run (resets on text/NO_REPLY)."""
    best = {"tool": "", "n": 0}
    cur_key = ""
    cur_name = ""
    cur_n = 0
    for att in attempts:
        if not att.tool_calls:
            cur_key = ""
            cur_name = ""
            cur_n = 0
            continue
        for tc in att.tool_calls:
            name = str(tc.get("name") or "")
            key = f"{name}:{_canonical_args_key(tc.get('args'))}"
            if key == cur_key:
                cur_n += 1
            else:
                cur_key = key
                cur_name = name
                cur_n = 1
            if cur_n > best["n"]:
                best = {"tool": cur_name, "n": cur_n}
    return best


def _merge_usage(
    obj: dict[str, Any],
    cur_in: int | None,
    cur_out: int | None,
    cur_cached: int,
) -> tuple[int | None, int | None, int]:
    """Merge partial/final usage dicts across Responses, Chat Completions, and Anthropic events."""
    resp = obj.get("response")
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        u = resp["usage"]
        if u.get("input_tokens") is not None:
            cur_in = int(u["input_tokens"])
        if u.get("output_tokens") is not None:
            cur_out = int(u["output_tokens"])
        det = u.get("input_tokens_details") or {}
        if det.get("cached_tokens") is not None:
            cur_cached = int(det["cached_tokens"])
        return cur_in, cur_out, cur_cached

    msg = obj.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
        u = msg["usage"]
        if u.get("input_tokens") is not None:
            cur_in = int(u["input_tokens"])
        if u.get("output_tokens") is not None:
            cur_out = int(u["output_tokens"])
        c_val = u.get("cache_read_input_tokens")
        if c_val is None:
            c_val = u.get("cache_creation_input_tokens")
        if c_val is not None:
            cur_cached = int(c_val)
        return cur_in, cur_out, cur_cached

    u = obj.get("usage")
    if isinstance(u, dict):
        in_raw = u.get("input_tokens") if u.get("input_tokens") is not None else u.get("prompt_tokens")
        out_raw = u.get("output_tokens") if u.get("output_tokens") is not None else u.get("completion_tokens")
        if in_raw is not None:
            cur_in = int(in_raw)
        if out_raw is not None:
            cur_out = int(out_raw)
        c_raw = u.get("cache_read_input_tokens")
        if c_raw is None:
            c_raw = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        if c_raw is None:
            c_raw = (u.get("input_tokens_details") or {}).get("cached_tokens")
        if c_raw is not None:
            cur_cached = int(c_raw)
    return cur_in, cur_out, cur_cached


def _parse_upstream_telemetry(
    ctype: str, raw: bytes
) -> tuple[int | None, int | None, int, list[dict[str, Any]]]:
    text = raw.decode("utf-8", errors="replace")
    inp: int | None = None
    out: int | None = None
    cached = 0
    tools: list[dict[str, Any]] = []
    if "text/event-stream" in ctype or "\ndata:" in text or text.startswith("data:") or "\nevent:" in text or text.startswith("event:"):
        cc_tools: dict[int, dict[str, Any]] = {}
        anth_tools: dict[int, dict[str, Any]] = {}
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            inp, out, cached = _merge_usage(obj, inp, out, cached)

            # OpenAI Responses API completed function call
            if obj.get("type") == "response.output_item.done":
                item = obj.get("item") or {}
                if item.get("type") == "function_call":
                    tools.append({"name": item.get("name", ""), "args": item.get("arguments", "{}")})

            # Anthropic SSE content_block_start + input_json_delta
            if obj.get("type") == "content_block_start":
                cb = obj.get("content_block") or {}
                if cb.get("type") == "tool_use":
                    idx = int(obj.get("index", 0))
                    parts = [json.dumps(cb["input"], ensure_ascii=False)] if cb.get("input") else []
                    anth_tools[idx] = {"name": str(cb.get("name") or ""), "parts": parts}
            elif obj.get("type") == "content_block_delta":
                delta = obj.get("delta") or {}
                if delta.get("type") == "input_json_delta":
                    idx = int(obj.get("index", 0))
                    if idx in anth_tools:
                        anth_tools[idx]["parts"].append(str(delta.get("partial_json") or ""))

            # Chat Completions streaming delta tool_calls keyed by index
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = cc_tools.setdefault(idx, {"name": "", "parts": []})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] = str(fn["name"])
                    if fn.get("arguments") is not None:
                        entry["parts"].append(str(fn["arguments"]))

        for idx in sorted(anth_tools):
            blk = anth_tools[idx]
            if blk["name"]:
                raw_args = "".join(blk["parts"]).strip() or "{}"
                tools.append({"name": blk["name"], "args": raw_args})
        for idx in sorted(cc_tools):
            blk = cc_tools[idx]
            if blk["name"]:
                raw_args = "".join(blk["parts"]).strip() or "{}"
                tools.append({"name": blk["name"], "args": raw_args})
    else:
        try:
            obj = json.loads(text)
            inp, out, cached = _merge_usage(obj, inp, out, cached)
            for item in obj.get("output") or []:
                if isinstance(item, dict) and item.get("type") == "function_call":
                    tools.append({"name": str(item.get("name") or ""), "args": item.get("arguments", "{}")})
            for ch in obj.get("choices") or []:
                for tc in ((ch.get("message") or {}).get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        tools.append({"name": str(fn["name"]), "args": fn.get("arguments", "{}")})
            for item in obj.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    tools.append({"name": str(item.get("name") or ""), "args": item.get("input") or {}})
        except Exception:
            pass
    return inp, out, cached, tools


def _stream_responses_sse(
    wfile: Any,
    seq: int,
    model: str,
    chunks: list[dict[str, Any]],
    in_tok: int,
    out_tok: int,
    cached_tok: int,
    t0: float,
) -> tuple[int | None, list[dict[str, Any]]]:
    ev_seq = 0
    item_seq = 0
    ttft_ms: int | None = None
    tool_calls: list[dict[str, Any]] = []

    def ev(etype: str, data: dict[str, Any]) -> None:
        nonlocal ev_seq, ttft_ms
        if ttft_ms is None and etype in ("response.output_text.delta", "response.output_item.added"):
            ttft_ms = int((time.monotonic() - t0) * 1000)
        line = f"event: {etype}\ndata: {json.dumps({'type': etype, 'sequence_number': ev_seq, **data})}\n\n"
        ev_seq += 1
        wfile.write(line.encode("utf-8"))
        wfile.flush()

    response = {
        "id": f"resp_{seq}",
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "status": "in_progress",
        "output": [],
    }
    ev("response.created", {"response": response})

    for chunk in chunks:
        if "delay" in chunk:
            time.sleep(int(chunk["delay"]) / 1000)
        elif "text" in chunk:
            text = str(chunk["text"])
            idx = len(response["output"])
            item_seq += 1
            item = {
                "id": f"msg_{seq}_{item_seq}",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            response["output"].append(item)
            ev("response.output_item.added", {"output_index": idx, "item": item})
            part = {"type": "output_text", "text": "", "annotations": []}
            ev("response.content_part.added", {"item_id": item["id"], "output_index": idx, "content_index": 0, "part": part})
            ev("response.output_text.delta", {"item_id": item["id"], "output_index": idx, "content_index": 0, "delta": text, "logprobs": []})
            ev("response.output_text.done", {"item_id": item["id"], "output_index": idx, "content_index": 0, "text": text, "logprobs": []})
            done_part = {"type": "output_text", "text": text, "annotations": []}
            ev("response.content_part.done", {"item_id": item["id"], "output_index": idx, "content_index": 0, "part": done_part})
            item["status"] = "completed"
            item["content"] = [done_part]
            ev("response.output_item.done", {"output_index": idx, "item": item})
        elif "tool" in chunk:
            t = chunk["tool"]
            name = str(t["name"])
            args_obj = t.get("args") or {}
            args_str = json.dumps(args_obj)
            tool_calls.append({"name": name, "args": args_obj})
            idx = len(response["output"])
            item_seq += 1
            call_id = str(t.get("id") or f"call_{seq}_{item_seq}")
            item = {
                "id": f"fc_{seq}_{item_seq}",
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            }
            response["output"].append(item)
            ev("response.output_item.added", {"output_index": idx, "item": item})
            ev("response.function_call_arguments.delta", {"item_id": item["id"], "output_index": idx, "delta": args_str})
            ev("response.function_call_arguments.done", {"item_id": item["id"], "output_index": idx, "name": name, "arguments": args_str})
            item["status"] = "completed"
            item["arguments"] = args_str
            ev("response.output_item.done", {"output_index": idx, "item": item})

    usage = {
        "input_tokens": in_tok + cached_tok,
        "input_tokens_details": {"cached_tokens": cached_tok},
        "output_tokens": out_tok,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": in_tok + cached_tok + out_tok,
    }
    ev("response.completed", {"response": {**response, "status": "completed", "usage": usage}})
    return ttft_ms, tool_calls


def _stream_completions_sse(
    wfile: Any,
    seq: int,
    model: str,
    body_json: dict[str, Any],
    chunks: list[dict[str, Any]],
    in_tok: int,
    out_tok: int,
    cached_tok: int,
    t0: float,
) -> tuple[int | None, list[dict[str, Any]]]:
    base = {
        "id": f"chatcmpl_{seq}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }
    first = True
    tool_idx = 0
    ttft_ms: int | None = None
    tool_calls: list[dict[str, Any]] = []

    def send_chunk(choices: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
        nonlocal ttft_ms
        if ttft_ms is None:
            ttft_ms = int((time.monotonic() - t0) * 1000)
        obj = {**base, "choices": choices, **(extra or {})}
        wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
        wfile.flush()

    def send_delta(d: dict[str, Any]) -> None:
        nonlocal first
        payload = {"role": "assistant", **d} if first else d
        first = False
        send_chunk([{"index": 0, "delta": payload, "finish_reason": None}])

    for chunk in chunks:
        if "delay" in chunk:
            time.sleep(int(chunk["delay"]) / 1000)
        elif "text" in chunk:
            send_delta({"content": str(chunk["text"])})
        elif "think" in chunk:
            send_delta({"reasoning_content": str(chunk["think"])})
        elif "tool" in chunk:
            t = chunk["tool"]
            name = str(t["name"])
            args_obj = t.get("args") or {}
            tool_calls.append({"name": name, "args": args_obj})
            call_id = str(t.get("id") or f"call_{seq}_{tool_idx}")
            send_delta(
                {
                    "tool_calls": [
                        {
                            "index": tool_idx,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args_obj)},
                        }
                    ]
                }
            )
            tool_idx += 1

    send_chunk([{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool_idx > 0 else "stop"}])
    if (body_json.get("stream_options") or {}).get("include_usage"):
        send_chunk(
            [],
            {
                "usage": {
                    "prompt_tokens": in_tok + cached_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + cached_tok + out_tok,
                    "prompt_tokens_details": {"cached_tokens": cached_tok},
                }
            },
        )
    wfile.write(b"data: [DONE]\n\n")
    wfile.flush()
    return ttft_ms, tool_calls


def _stream_anthropic_sse(
    wfile: Any,
    seq: int,
    model: str,
    chunks: list[dict[str, Any]],
    in_tok: int,
    out_tok: int,
    cached_tok: int,
    t0: float,
) -> tuple[int | None, list[dict[str, Any]]]:
    ttft_ms: int | None = None
    tool_calls: list[dict[str, Any]] = []

    def ev(etype: str, data: dict[str, Any]) -> None:
        nonlocal ttft_ms
        if ttft_ms is None and etype == "content_block_delta":
            ttft_ms = int((time.monotonic() - t0) * 1000)
        wfile.write(f"event: {etype}\ndata: {json.dumps(data)}\n\n".encode())
        wfile.flush()

    ev(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": f"msg_{seq}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "usage": {"input_tokens": in_tok, "cache_read_input_tokens": cached_tok, "output_tokens": 0},
            },
        },
    )
    block_idx = 0
    stop_reason = "end_turn"
    for chunk in chunks:
        if "text" in chunk:
            ev("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": str(chunk["text"])}})
            ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            block_idx += 1
        elif "tool" in chunk:
            t = chunk["tool"]
            name = str(t["name"])
            args_obj = t.get("args") or {}
            tool_calls.append({"name": name, "args": args_obj})
            stop_reason = "tool_use"
            ev("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": str(t.get("id") or f"toolu_{seq}_{block_idx}"), "name": name, "input": {}}})
            ev("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": json.dumps(args_obj)}})
            ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            block_idx += 1

    ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": out_tok}})
    ev("message_stop", {"type": "message_stop"})
    return ttft_ms, tool_calls
