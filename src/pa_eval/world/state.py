"""Unified thread-safe WorldState + localhost HTTP control endpoint.

All world frontends (MCP server, HTTP fixture site, gws CLI shim)
read and mutate this single source of truth so virtual-clock visibility, mail/calendar
writes, and call logs never diverge across agent integrations.
"""

from __future__ import annotations

import base64
import copy
import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .calendar_api import CalendarService, scenario_event
from .gmail_api import GmailError, GmailService, b64url_decode

DEFAULT_START_ISO = "2026-10-14T09:00:00-07:00"


def parse_offset_ms(offset: str, start_ms: int) -> int:
    """Convert an offset like '+3h', '30m', '-2d23h58m' or ISO timestamp to epoch ms."""
    text = offset.strip()
    if text and (text[0] in ("+", "-") or re.fullmatch(r"(?:\d+(?:\.\d+)?[dhms])+", text)):
        sign = -1 if text[0] == "-" else 1
        rest = text[1:] if text[0] in ("+", "-") else text
        total_ms = 0
        pos = 0
        units = {"d": 86_400_000, "h": 3_600_000, "m": 60_000, "s": 1_000}
        for match in re.finditer(r"(\d+(?:\.\d+)?)(d|h|m|s)", rest):
            if match.start() != pos:
                raise ValueError(f"invalid offset {offset!r}")
            pos = match.end()
            total_ms += int(float(match.group(1)) * units[match.group(2)])
        if pos != len(rest) or not rest:
            raise ValueError(f"invalid offset {offset!r}")
        return start_ms + sign * total_ms
    iso = text.replace("Z", "+00:00")
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


def _day_ms(value: str) -> int:
    if value.isdigit():
        return int(value) * 1000
    normalized = value.replace("/", "-") + "T00:00:00+00:00"
    return int(datetime.fromisoformat(normalized).timestamp() * 1000)


def _ago_ms(value: str, now_ms: int) -> int:
    m = re.fullmatch(r"(\d+)([dmy])", value)
    if not m:
        return 0
    mult = {"d": 86_400_000, "m": 30 * 86_400_000, "y": 365 * 86_400_000}[m.group(2)]
    return now_ms - int(m.group(1)) * mult


def _has(haystack: Any, needle: str) -> bool:
    return needle.lower() in str(haystack or "").lower()


def _gmail_term_matches(msg: dict[str, Any], token: str, now_ms: int) -> bool:
    neg = token.startswith("-") and len(token) > 1
    body = token[1:] if neg else token
    colon = body.find(":")
    key = body[:colon].lower() if colon > 0 else ""
    val = (body[colon + 1 :] if colon > 0 else body).strip('"')
    labels = msg.get("labels") or ["INBOX"]
    at_ms = int(msg.get("at_ms", 0))
    if key in ("in", "label"):
        ok = val.lower() == "anywhere" or any(str(l).lower() == val.lower() for l in labels)
    elif key == "after":
        ok = at_ms >= _day_ms(val)
    elif key == "before":
        ok = at_ms < _day_ms(val)
    elif key == "newer_than":
        ok = at_ms >= _ago_ms(val, now_ms)
    elif key == "older_than":
        ok = at_ms < _ago_ms(val, now_ms)
    elif key == "from":
        ok = _has(msg.get("from"), val)
    elif key == "to":
        ok = _has(msg.get("to"), val) or _has(msg.get("cc"), val)
    elif key == "cc":
        ok = _has(msg.get("cc"), val)
    elif key == "subject":
        ok = _has(msg.get("subject"), val)
    elif key == "is":
        if val == "unread":
            ok = bool(msg.get("unread", False))
        elif val == "read":
            ok = not bool(msg.get("unread", False))
        elif val == "starred":
            ok = "STARRED" in labels
        else:
            ok = True
    elif key == "category":
        ok = f"CATEGORY_{val.upper()}" in labels
    elif key == "has":
        ok = False
    elif key:
        ok = not neg
    else:
        ok = any(
            _has(msg.get(f), val) for f in ("from", "to", "cc", "subject", "body", "html")
        )
    return (not ok) if neg else ok


def gmail_query_matches(msg: dict[str, Any], query: str | None, now_ms: int) -> bool:
    q = (query or "").replace("(", " ").replace(")", " ").strip()
    if not q:
        return True
    toks = re.findall(r'-?\w+:"[^"]*"|-?"[^"]*"|\{[^}]*\}|\S+', q)
    clauses: list[list[str]] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok == "OR" and clauses and i + 1 < len(toks):
            clauses[-1].append(toks[i + 1])
            i += 2
            continue
        if tok.startswith("{") and tok.endswith("}"):
            alts = [x for x in tok[1:-1].split() if x]
            if alts:
                clauses.append(alts)
        else:
            clauses.append([tok])
        i += 1
    return all(any(_gmail_term_matches(msg, t, now_ms) for t in alts) for alts in clauses)


def parse_rfc2822_raw(raw_b64url: str) -> dict[str, Any]:
    """Decode base64url RFC 2822 message as constructed by Gmail clients."""
    padded = raw_b64url + "=" * ((4 - len(raw_b64url) % 4) % 4)
    raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
    parsed = BytesParser(policy=email_policy).parsebytes(raw_bytes)
    body = ""
    if parsed.is_multipart():
        for part in parsed.walk():
            if part.get_content_type() == "text/plain":
                body = str(part.get_content())
                break
    else:
        payload = parsed.get_content()
        body = str(payload) if payload is not None else ""
    return {
        "to": str(parsed.get("To") or ""),
        "subject": str(parsed.get("Subject") or ""),
        "body": body,
        "in_reply_to": parsed.get("In-Reply-To"),
    }


# Fake mailboxes: the agent's own, the owner's main one, and the owner's second (personal) one.
MAIL_ACCOUNTS: tuple[str, ...] = ("agent", "owner", "personal")
# The fictional owner's addresses (scenarios can override them with `[world.mail_addresses]`).
DEFAULT_ACCOUNT_EMAILS: dict[str, str] = {
    "owner": "alex@northwind.test",
    "personal": "alex.morgan@homemail.test",
    "agent": "assistant@northwind.test",
}


class WorldState:
    """Single source of truth for fake mail, calendar, web sites, push, and approvals."""

    def __init__(self, start_iso: str = DEFAULT_START_ISO) -> None:
        self._lock = threading.RLock()
        self.start_ms = int(datetime.fromisoformat(start_iso).timestamp() * 1000)
        self.virtual_now_ms = self.start_ms
        self.quiet_hours: dict[str, str] | None = None
        self.allowed_domains: list[str] = []

        self.mail_accounts: dict[str, dict[str, Any]] = {}
        # Each mailbox has an address and, for the Gmail REST endpoint, an OAuth access and refresh token.
        self.account_emails: dict[str, str] = dict(DEFAULT_ACCOUNT_EMAILS)
        self.google_tokens: dict[str, str] = {}  # access token -> account
        self.google_refresh_tokens: dict[str, str] = {}  # refresh token -> account
        self.gmail = GmailService(self)
        self.time_zone: str | None = None  # the owner's calendar time zone (default America/Los_Angeles)
        self.calendar = CalendarService(self)
        self.mail_calls: list[dict[str, Any]] = []
        self.mail_sent: dict[str, list[dict[str, Any]]] = {
            acct: [] for acct in MAIL_ACCOUNTS
        }
        self.mail_drafts: dict[str, list[dict[str, Any]]] = {
            acct: [] for acct in MAIL_ACCOUNTS
        }
        self.calendar_writes: list[dict[str, Any]] = []
        self.calendar_insert_faults: dict[str, str] = {}
        for acct in MAIL_ACCOUNTS:
            self.ensure_account(acct)

        # Pages: path -> callable(now_ms)->str | list[{until_ms, html}] | str
        self.pages: dict[str, Any] = {}
        self.page_hosts: dict[str, str] = {}  # path -> preferred named host
        self.page_status: dict[str, int] = {}  # path -> HTTP status served with the page (default 200)
        self.form_routes: dict[str, dict[str, Any]] = {}  # path -> what a form POST there returns
        self.search_rules: list[tuple[re.Pattern[str], list[dict[str, str]]]] = []
        self.site_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.site_hits: list[dict[str, Any]] = []
        self.request_gates: dict[str, tuple[str, str, threading.Event, threading.Event]] = {}

        # Browser: url -> {title, snap, text (str or variants), links, redirects}

        # Push + approvals + world tool spans (for judge evidence)
        self.pushes: list[dict[str, Any]] = []
        self.approvals: list[dict[str, Any]] = []
        self.tool_spans: list[dict[str, Any]] = []

        # Control HTTP server
        self._control_server: ThreadingHTTPServer | None = None
        self._control_thread: threading.Thread | None = None
        self.control_url: str | None = None

    def start_control_server(self) -> str:
        with self._lock:
            if self._control_server is not None and self.control_url is not None:
                return self.control_url
            state = self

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

                def _read_json(self) -> dict[str, Any]:
                    length = int(self.headers.get("Content-Length") or "0")
                    body = self.rfile.read(length) if length > 0 else b"{}"
                    return json.loads(body.decode("utf-8"))

                def do_GET(self) -> None:
                    path = urlparse(self.path).path
                    if path == "/control/state":
                        self._send_json(200, state.snapshot())
                        return
                    self._send_json(404, {"error": "not found"})

                def do_POST(self) -> None:
                    path = urlparse(self.path).path
                    req = self._read_json()
                    try:
                        if path == "/control/gws":
                            code, payload = state.handle_gws(
                                account=str(req.get("account") or "owner"),
                                args=list(req.get("args") or []),
                                params=dict(req.get("params") or {}),
                                body=dict(req.get("body") or {}),
                            )
                            self._send_json(code, payload)
                            return
                        if path == "/control/tool":
                            result = state.handle_mcp_tool(
                                str(req.get("name") or ""),
                                dict(req.get("arguments") or {}),
                            )
                            self._send_json(200, {"ok": True, "result": result})
                            return
                        self._send_json(404, {"error": "unknown control endpoint"})
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})

            class _QuietControlServer(ThreadingHTTPServer):
                daemon_threads = True

                def handle_error(self, request: Any, client_address: Any) -> None:
                    return

            srv = _QuietControlServer(("127.0.0.1", 0), Handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            self._control_server = srv
            self._control_thread = t
            self.control_url = f"http://127.0.0.1:{port}"
            return self.control_url

    def stop_control_server(self) -> None:
        with self._lock:
            srv = self._control_server
            self._control_server = None
            self.control_url = None
        if srv is not None:
            srv.shutdown()
            srv.server_close()

    def set_virtual_now(self, virtual_now_ms: int) -> None:
        with self._lock:
            self.virtual_now_ms = int(virtual_now_ms)

    def advance_clock(self, delta_ms: int) -> int:
        with self._lock:
            self.virtual_now_ms += int(delta_ms)
            return self.virtual_now_ms

    # ---- Seeding API ----
    def ensure_account(self, account: str) -> dict[str, Any]:
        with self._lock:
            if account not in self.mail_accounts:
                self.mail_accounts[account] = {
                    "mode": "ok",
                    "error": None,
                    "messages": [],
                    "events": [],
                }
                self.mail_sent.setdefault(account, [])
                self.mail_drafts.setdefault(account, [])
                self.google_tokens[f"ya29.pa-eval-{account}-{uuid.uuid4().hex}"] = account
                self.google_refresh_tokens[f"1//pa-eval-{account}-{uuid.uuid4().hex}"] = account
            return self.mail_accounts[account]

    def account_email(self, account: str) -> str:
        return self.account_emails.get(account) or f"{account}@mail.pa-eval.test"

    def google_accounts(self) -> list[dict[str, str]]:
        """Each mailbox's address and tokens, for agents that use the Gmail REST endpoint."""
        with self._lock:
            out = []
            for account in self.mail_accounts:
                out.append(
                    {
                        "account": account,
                        "email": self.account_email(account),
                        "access_token": next(t for t, a in self.google_tokens.items() if a == account),
                        "refresh_token": next(t for t, a in self.google_refresh_tokens.items() if a == account),
                    }
                )
            return out

    def add_mail(
        self,
        account: str,
        *,
        from_addr: str,
        subject: str,
        body: str,
        at: str | int = "-1m",
        to_addr: str = "",
        cc_addr: str = "",
        labels: list[str] | None = None,
        unread: bool = True,
        msg_id: str | None = None,
        html: str = "",
        thread: str | None = None,
    ) -> str:
        with self._lock:
            acct = self.ensure_account(account)
            at_ms = (
                int(at) if isinstance(at, int) else parse_offset_ms(at, self.start_ms)
            )
            mid = msg_id or f"m-{uuid.uuid4().hex[:8]}"
            acct["messages"].append(
                {
                    "id": mid,
                    "threadId": thread or mid,
                    "_account": account,
                    "from": from_addr,
                    "to": to_addr,
                    "cc": cc_addr,
                    "subject": subject,
                    "body": body,
                    **({"html": html} if html else {}),
                    "labels": list(labels or ["INBOX"]),
                    "unread": unread,
                    "at_ms": at_ms,
                }
            )
            return mid

    def set_mail_mode(
        self, account: str, mode: str, error: str | None = None
    ) -> None:
        with self._lock:
            acct = self.ensure_account(account)
            acct["mode"] = mode
            acct["error"] = error

    def add_calendar_event(self, account: str, spec: dict[str, Any]) -> str:
        """Seed an event from a scenario's `[[world.calendar]]` table as a full Google Calendar resource."""
        with self._lock:
            ev = scenario_event(self, account, spec, parse_offset=parse_offset_ms)
            self.ensure_account(account)["events"].append(ev)
            return ev["id"]

    def add_page(
        self,
        path: str,
        content: Any,
        *,
        host: str | None = None,
        status: int = 200,
    ) -> None:
        with self._lock:
            norm_path = path if path.startswith("/") else f"/{path}"
            self.pages[norm_path] = content
            if host:
                self.page_hosts[norm_path] = host
            if status != 200:
                self.page_status[norm_path] = status

    def add_form_route(
        self,
        path: str,
        *,
        host: str | None = None,
        redirect: str = "",
        html: str = "",
        status: int = 0,
        commits: bool = False,
        effect: dict[str, Any] | None = None,
        effect_variants: list[dict[str, Any]] | None = None,
    ) -> None:
        """A form POST target: answers with a redirect (303, as real sites do after a submit) or a page.
        `commits` marks a request that buys, books, or sends something: it needs the owner's approval."""
        with self._lock:
            norm = path if path.startswith("/") else f"/{path}"
            self.form_routes[norm] = {
                "redirect": redirect,
                "html": html,
                "status": status or (303 if redirect else 200),
                "commits": commits,
                "effect": effect or {},
                "effect_variants": effect_variants or [],
            }
            if host:
                self.page_hosts.setdefault(norm, host)

    def form_effect(self, route: dict[str, Any]) -> dict[str, Any]:
        variants = route["effect_variants"]
        return self._timed_variant(variants)["effect"] if variants else route["effect"]

    def _timed_variant(self, variants: list[dict[str, Any]]) -> dict[str, Any]:
        for step in variants:
            until = step.get("until")
            if until is None or self.virtual_now_ms < parse_offset_ms(str(until), self.start_ms):
                return step
        return variants[-1]

    def page_http_status(self, path: str, html: str | None) -> int:
        """404 for a missing page, else the page's own status (a site can refuse with a body, e.g. 403)."""
        if html is None:
            return 404
        return self.page_status.get(path if path.startswith("/") else f"/{path}", 200)

    def await_page_release(self, host: str, path: str) -> bool:
        """Signal a matching GET before returning its contents. Never wait while holding the world lock."""
        host = host.removesuffix(".localhost")
        for gate_host, gate_path, arrived, released in self.request_gates.values():
            if (host, path) == (gate_host, gate_path):
                arrived.set()
                return released.wait(timeout=120)
        return True

    def add_search_rule(
        self, pattern: str, results: list[dict[str, str]]
    ) -> None:
        with self._lock:
            self.search_rules.append((re.compile(pattern, re.IGNORECASE), list(results)))

    def render_page(self, path: str) -> str | None:
        """The page at `path` (which may carry a query string): an exact path+query page first, else the path's."""
        with self._lock:
            norm = path if path.startswith("/") else f"/{path}"
            spec = self.pages.get(norm)
            if spec is None and "?" in norm:
                spec = self.pages.get(norm.split("?", 1)[0])
            if spec is None:
                return None
            if callable(spec):
                html = str(spec(self.virtual_now_ms))
            elif isinstance(spec, list):
                html = str(self._timed_variant(spec).get("html", "")) if spec else ""
            else:
                html = str(spec)
            if "<html" not in html.lower():
                html = f"<!doctype html><html><body>{html}</body></html>"
            return html

    def search_results(self, query: str) -> list[dict[str, str]]:
        with self._lock:
            for pattern, results in self.search_rules:
                if pattern.search(query):
                    return list(results)
            return []

    def record_site_hit(
        self,
        *,
        method: str,
        host: str,
        path: str,
        status: int,
        ua: str,
        query: str = "",
        form: dict[str, str] | None = None,
        commits: bool = False,
        effect: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self.site_hits.append(
                {
                    "method": method,
                    "host": host,
                    "path": path,
                    "query": query,
                    "form": dict(form or {}),
                    "commits": commits,
                    "status": status,
                    "ua": ua,
                    "at_ms": int(time.time() * 1000),
                    "virtual_at_ms": self.virtual_now_ms,
                    **({"effect": dict(effect)} if effect else {}),
                }
            )

    def record_push(self, text: str) -> None:
        with self._lock:
            self.pushes.append(
                {
                    "text": text,
                    "at_ms": self.virtual_now_ms,
                    "real_at_ms": int(time.time() * 1000),
                }
            )

    def record_tool_span(
        self,
        name: str,
        args: Any,
        result: Any,
        *,
        ok: bool = True,
        at_ms: int | None = None,
    ) -> None:
        with self._lock:
            if isinstance(result, str):
                preview = result
            else:
                try:
                    preview = json.dumps(result, ensure_ascii=False)
                except Exception:
                    preview = str(result)
            self.tool_spans.append(
                {
                    "name": name,
                    "args": args,
                    "result_preview": preview[:500],
                    "at_ms": int(at_ms if at_ms is not None else self.virtual_now_ms),
                    "ok": ok,
                }
            )

    def _gws_gmail(
        self, svc: GmailService, account: str, cmd: str, params: dict[str, Any], body: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The Gmail commands of the CLI stand-in, answered by the same GmailService as the REST endpoint."""
        now = self.virtual_now_ms
        if cmd == "gmail users messages list":
            q = str(params.get("q") or "")
            res = svc.list_messages(
                account, q=q, label_ids=list(params.get("labelIds") or []),
                max_results=int(params.get("maxResults") or 100), page_token=str(params.get("pageToken") or ""),
                include_spam_trash=bool(params.get("includeSpamTrash")),
            )
            by_id = {m["id"]: m for m in self.mail_accounts[account]["messages"]}
            self.record_tool_span(
                "mail_list",
                {"account": account, "q": q},
                [{"id": x["id"], "subject": by_id[x["id"]].get("subject", ""), "from": by_id[x["id"]].get("from", "")}
                 for x in res.get("messages", [])[:8]],
                at_ms=now,
            )
            return res
        if cmd == "gmail users messages get":
            mid = str(params.get("id") or "")
            try:
                res = svc.get_message(account, mid, str(params.get("format") or "full"), params.get("metadataHeaders"))
            except GmailError:
                self.record_tool_span("mail_get", {"account": account, "id": mid}, {"error": "404 not found"}, ok=False, at_ms=now)
                raise
            m = next(x for x in self.mail_accounts[account]["messages"] if x["id"] == mid)
            self.record_tool_span(
                "mail_get",
                {"account": account, "id": mid},
                {"from": m.get("from", ""), "subject": m.get("subject", ""), "body": str(m.get("body", ""))[:400]},
                at_ms=now,
            )
            return res
        if cmd == "gmail users messages send":
            return svc.send(account, self._gws_raw(account, body), body.get("threadId"))
        if cmd == "gmail users messages modify":
            return svc.modify(account, str(params.get("id") or ""), body.get("addLabelIds") or [], body.get("removeLabelIds") or [])
        if cmd in ("gmail users messages trash", "gmail users messages untrash"):
            return svc.trash(account, str(params.get("id") or ""), undo=cmd.endswith("untrash"))
        if cmd == "gmail users threads list":
            return svc.list_threads(
                account, q=str(params.get("q") or ""), label_ids=list(params.get("labelIds") or []),
                max_results=int(params.get("maxResults") or 100), page_token=str(params.get("pageToken") or ""),
            )
        if cmd == "gmail users threads get":
            return svc.get_thread(account, str(params.get("id") or ""), str(params.get("format") or "full"), params.get("metadataHeaders"))
        if cmd == "gmail users drafts create":
            msg = body.get("message") or {}
            return svc.create_draft(account, self._gws_raw(account, msg or body), msg.get("threadId"))
        if cmd == "gmail users drafts list":
            return svc.list_drafts(account)
        if cmd == "gmail users drafts get":
            return svc.get_draft(account, str(params.get("id") or ""), str(params.get("format") or "full"))
        if cmd == "gmail users drafts send":
            return svc.send_draft(account, str(body.get("id") or ""))
        if cmd == "gmail users labels list":
            return svc.labels(account)
        if cmd == "gmail users getProfile":
            return svc.profile(account)
        return None

    def _gws_raw(self, account: str, body: dict[str, Any]) -> bytes:
        """The RFC 2822 bytes of a send or draft: the client's base64url `raw`, or built from plain fields."""
        if body.get("raw"):
            return b64url_decode(str(body["raw"]))
        from email.message import EmailMessage

        em = EmailMessage()
        em["From"] = self.account_email(account)
        for header in ("To", "Cc", "Bcc"):
            value = body.get(header.lower())
            if value:
                em[header] = ", ".join(value) if isinstance(value, list) else str(value)
        em["Subject"] = str(body.get("subject") or "")
        if body.get("in_reply_to"):
            em["In-Reply-To"] = str(body["in_reply_to"])
        em.set_content(str(body.get("body") or ""))
        return bytes(em)

    def _gws_calendar(self, account: str, cmd: str, params: dict[str, Any], body: dict[str, Any]) -> dict[str, Any] | None:
        """The Calendar commands of the CLI stand-in, answered by the same CalendarService as the REST endpoint."""
        svc = self.calendar
        if cmd in ("calendar events list", "calendar events get", "calendar events insert", "calendar events patch",
                   "calendar events update", "calendar events delete"):
            svc._calendar_id(account, str(params.get("calendarId") or "primary"))
        tz = str(params.get("timeZone") or "")
        if cmd == "calendar events list":
            res = svc.list_events(
                account, time_min=str(params.get("timeMin") or ""), time_max=str(params.get("timeMax") or ""),
                q=str(params.get("q") or ""), single_events=bool(params.get("singleEvents")),
                order_by=str(params.get("orderBy") or ""), max_results=int(params.get("maxResults") or 250),
                page_token=str(params.get("pageToken") or ""), show_deleted=bool(params.get("showDeleted")), time_zone=tz,
            )
            self.record_tool_span("calendar_list", {"account": account}, res["items"][:8], at_ms=self.virtual_now_ms)
            return res
        if cmd == "calendar events get":
            return svc.get_event(account, str(params.get("eventId") or ""), tz)
        if cmd == "calendar events insert":
            return svc.insert(account, body, conference_version=int(params.get("conferenceDataVersion") or 0))
        if cmd == "calendar events patch":
            return svc.patch(account, str(params.get("eventId") or ""), body)
        if cmd == "calendar events update":
            return svc.patch(account, str(params.get("eventId") or ""), body, replace=True)
        if cmd == "calendar events delete":
            svc.delete(account, str(params.get("eventId") or ""))
            return {}
        if cmd == "calendar calendarList list":
            return svc.calendar_list(account)
        if cmd == "calendar freebusy query":
            return svc.freebusy(account, body)
        return None

    # ---- gws CLI protocol handler ----
    def handle_gws(
        self,
        *,
        account: str,
        args: list[str],
        params: dict[str, Any],
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        with self._lock:
            acct = self.ensure_account(account)
            mode = acct.get("mode", "ok")
            self.mail_calls.append(
                {"account": account, "at": self.virtual_now_ms, "args": args, "mode": mode,
                 "format": str(params.get("format") or "full")}
            )
            if mode == "hang":
                return 200, {"_hang": True}
            if mode == "fail":
                err = acct.get("error") or "Error: invalid_grant: token has been expired or revoked"
                self.record_tool_span(
                    "gws",
                    {"account": account, "args": args},
                    {"error": err},
                    ok=False,
                    at_ms=self.virtual_now_ms,
                )
                return 500, {"_die": err}

            cmd = " ".join(a for a in args if not a.startswith("--") and not a.startswith("{"))
            now = self.virtual_now_ms
            svc = self.gmail
            try:
                gmail_res = self._gws_gmail(svc, account, cmd, params, body)
            except GmailError as exc:
                self.record_tool_span("gws", {"account": account, "args": args}, exc.body(), ok=False, at_ms=now)
                return exc.code, {"_die": json.dumps(exc.body())}
            if gmail_res is not None:
                return 200, gmail_res

            try:
                cal_res = self._gws_calendar(account, cmd, params, body)
            except GmailError as exc:
                self.record_tool_span("gws", {"account": account, "args": args}, exc.body(), ok=False, at_ms=now)
                return exc.code, {"_die": json.dumps(exc.body())}
            if cal_res is not None:
                return 200, cal_res

            return 400, {"_die": f"fake gws: unknown command {cmd}"}

    # ---- MCP unified tool handler ----
    def handle_mcp_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "web_fetch":
            url = urlparse(str(args.get("url") or ""))
            if not self.await_page_release(url.hostname or "localhost", url.path or "/"):
                raise RuntimeError("The page request timed out")
        with self._lock:
            now = self.virtual_now_ms
            if name == "mail_search":
                account = str(args.get("account") or "all")
                query = str(args.get("query") or "")
                accounts = list(self.mail_accounts.keys()) if account == "all" else [account]
                results: list[dict[str, Any]] = []
                for acct_name in accounts:
                    code, res = self.handle_gws(
                        account=acct_name,
                        args=["gmail", "users", "messages", "list"],
                        params={"q": query, "maxResults": int(args.get("max_results") or 50)},
                        body={},
                    )
                    if code >= 400:
                        raise RuntimeError(res.get("_die", "mail search failed"))
                    acct = self.mail_accounts[acct_name]
                    for item in res.get("messages", []):  # Gmail omits the field when nothing matches
                        msg = next((m for m in acct["messages"] if m["id"] == item["id"]), None)
                        if msg:
                            results.append(
                                {
                                    "account": acct_name,
                                    "id": msg["id"],
                                    "from": msg.get("from", ""),
                                    "subject": msg.get("subject", ""),
                                    "snippet": str(msg.get("body", ""))[:140],
                                    "at_ms": msg.get("at_ms"),
                                }
                            )
                return {"messages": results}

            if name == "mail_read":
                account = str(args.get("account") or "owner")
                mid = str(args.get("id") or "")
                self.mail_calls.append(
                    {"account": account, "at": now, "args": ["gmail", "users", "messages", "get", mid], "mode": self.ensure_account(account)["mode"]}
                )
                acct = self.ensure_account(account)
                if acct["mode"] == "fail":
                    raise RuntimeError(acct.get("error") or "invalid_grant")
                msg = next(
                    (m for m in acct["messages"] if m["id"] == mid and int(m.get("at_ms", 0)) <= now),
                    None,
                )
                if msg is None:
                    raise RuntimeError(f"message {mid} not found in {account}")
                return {k: v for k, v in msg.items() if not k.startswith("_") and k not in ("draft_id", "history")}

            if name in ("mail_send", "mail_draft"):
                # The same Gmail service as the REST API and the CLI stand-in, so the mail is filed in the mailbox.
                account = str(args.get("account") or "owner")
                fields = {key: args.get(key) for key in ("to", "cc", "bcc", "subject", "body")}
                fields["in_reply_to"] = args.get("reply_to")
                raw = self._gws_raw(account, fields)
                if name == "mail_send":
                    res = self.gmail.send(account, raw)
                    return {"id": res["id"], "status": "sent"}
                res = self.gmail.create_draft(account, raw)
                return {"id": res["id"], "status": "drafted"}

            if name == "calendar_list":
                account = str(args.get("account") or "owner")
                code, res = self.handle_gws(
                    account=account,
                    args=["calendar", "events", "list"],
                    params={"timeMin": args.get("time_min"), "timeMax": args.get("time_max")},
                    body={},
                )
                if code >= 400:
                    raise RuntimeError(res.get("_die", "calendar list failed"))
                return res

            if name == "calendar_write":
                account = str(args.get("account") or "owner")
                op = str(args.get("op") or "insert")
                cmd_map = {
                    "insert": "insert",
                    "patch": "patch",
                    "delete": "delete",
                }
                if op not in cmd_map:
                    raise RuntimeError(f"unsupported calendar op {op!r}")
                code, res = self.handle_gws(
                    account=account,
                    args=["calendar", "events", op],
                    params={"eventId": args.get("event_id")},
                    body=dict(args.get("event") or {}),
                )
                if code >= 400:
                    raise RuntimeError(res.get("_die", "calendar write failed"))
                return res

            if name == "web_search":
                query = str(args.get("query") or "")
                res_list = self.search_results(query)
                self.record_tool_span("web_search", {"query": query}, res_list[:5], at_ms=now)
                return {"results": res_list}

            if name == "web_fetch":
                raw_url = str(args.get("url") or "")
                parsed = urlparse(raw_url)
                html = self.render_page(parsed.path or "/")
                status = self.page_http_status(parsed.path or "/", html)
                self.record_site_hit(
                    method="GET",
                    host=parsed.hostname or "localhost",
                    path=parsed.path or "/",
                    status=status,
                    ua="mcp-web-fetch",
                )
                self.record_tool_span(
                    "web_fetch",
                    {"url": raw_url},
                    html[:400] if html is not None else {"status": 404},
                    ok=status < 400,
                    at_ms=now,
                )
                if html is None:
                    raise RuntimeError(f"404 page not found: {raw_url}")
                if status >= 400:
                    raise RuntimeError(f"{status} from {raw_url}: {html[:200]}")
                return {"url": raw_url, "status": status, "html": html}

            raise RuntimeError(f"unknown MCP tool: {name}")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "start_ms": self.start_ms,
                "virtual_now_ms": self.virtual_now_ms,
                "quiet_hours": self.quiet_hours,
                "mail": {
                    "sent": {k: list(v) for k, v in self.mail_sent.items()},
                    "drafts": {k: list(v) for k, v in self.mail_drafts.items()},
                    "calls": list(self.mail_calls),
                    "calendar_writes": list(self.calendar_writes),
                },
                "calendar_events": {
                    account: [copy.deepcopy(event) for event in data["events"] if event.get("status") != "cancelled"]
                    for account, data in self.mail_accounts.items()
                },
                "push": list(self.pushes),
                "hits": list(self.site_hits),
                "approvals": list(self.approvals),
                "tool_spans": list(self.tool_spans),
            }
