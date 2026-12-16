"""Gmail API v1, as the fake world serves it: Google's paths, parameters, resource shapes and error format.

One `GmailService` holds the logic over the world's mailboxes. Two frontends use it: the REST endpoint at
`/gmail/v1/...` (any agent with a Gmail client points its root URL at the world and sends a bearer token that names
one mailbox), and the Gmail-CLI stand-in (`WorldState.handle_gws`). So every agent sees the same mailbox whichever
way it reaches it.

Implemented: users.getProfile; users.labels list/get; users.messages list/get (formats full, metadata, minimal,
raw)/send (JSON or media upload)/modify/trash/untrash; users.threads list/get; users.drafts create/list/get/send/delete.
"""

from __future__ import annotations

import base64
import html
import json
import re
import time
import uuid
from datetime import UTC, datetime
from email import policy as email_policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import format_datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote

if TYPE_CHECKING:
    from .state import WorldState

SYSTEM_LABELS = (
    "INBOX", "SENT", "DRAFT", "SPAM", "TRASH", "UNREAD", "STARRED", "IMPORTANT",
    "CATEGORY_PERSONAL", "CATEGORY_SOCIAL", "CATEGORY_PROMOTIONS", "CATEGORY_UPDATES", "CATEGORY_FORUMS",
)
_STATUS = {400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 403: "PERMISSION_DENIED", 404: "NOT_FOUND",
           409: "ALREADY_EXISTS", 410: "GONE", 503: "UNAVAILABLE"}
_REASON = {400: "invalidArgument", 401: "authError", 403: "forbidden", 404: "notFound", 409: "duplicate",
           410: "deleted", 503: "backendError"}


class GmailError(Exception):
    """An error Gmail would return, rendered in Google's JSON error format."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "errors": [{"message": self.message, "domain": "global", "reason": _REASON.get(self.code, "unknown")}],
                "status": _STATUS.get(self.code, "UNKNOWN"),
            }
        }


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _snippet(text: str) -> str:
    """Gmail's snippet: the start of the text on one line, HTML-escaped (an apostrophe comes back as &#39;)."""
    one = " ".join(re.sub(r"<[^>]+>", " ", text).split())
    return html.escape(one[:200], quote=True).replace("&#x27;", "&#39;")


def parse_raw(raw: bytes) -> dict[str, Any]:
    msg = BytesParser(policy=email_policy.default).parsebytes(raw)
    plain = html_part = ""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain" and not plain:
                plain = str(part.get_content())
            elif ctype == "text/html" and not html_part:
                html_part = str(part.get_content())
    else:
        content = msg.get_content()
        if msg.get_content_type() == "text/html":
            html_part = str(content)
        else:
            plain = str(content or "")
    return {
        "from": str(msg.get("From") or ""),
        **{field: ", ".join(str(value) for value in msg.get_all(field, []))
           for field in ("to", "cc", "bcc")},
        "subject": str(msg.get("Subject") or ""),
        "body": plain,
        "html": html_part,
        "in_reply_to": msg.get("In-Reply-To"),
        "references": msg.get("References"),
    }


def _recorded_mail(parsed: dict[str, Any]) -> dict[str, Any]:
    body = parsed["body"] or html.unescape(re.sub(r"<[^>]+>", " ", parsed["html"]))
    return {**{key: parsed[key] for key in ("to", "cc", "bcc", "subject", "in_reply_to")}, "body": body}


class GmailService:
    def __init__(self, state: WorldState) -> None:
        self.state = state

    # ---- mailbox helpers ----
    def _acct(self, account: str) -> dict[str, Any]:
        return self.state.ensure_account(account)

    def email_of(self, account: str) -> str:
        return self.state.account_email(account)

    def _visible(self, account: str, include_spam_trash: bool = True) -> list[dict[str, Any]]:
        now = self.state.virtual_now_ms
        msgs = [m for m in self._acct(account)["messages"] if int(m.get("at_ms", 0)) <= now]
        if not include_spam_trash:
            msgs = [m for m in msgs if not {"SPAM", "TRASH"} & set(self.label_ids(m))]
        return sorted(msgs, key=lambda m: (int(m.get("at_ms", 0)), str(m["id"])), reverse=True)

    def _find(self, account: str, mid: str) -> dict[str, Any]:
        for m in self._visible(account):
            if m["id"] == mid:
                return m
        raise GmailError(404, "Requested entity was not found.")

    @staticmethod
    def label_ids(m: dict[str, Any]) -> list[str]:
        labels = list(m.get("labels") or ["INBOX"])
        if m.get("unread", False) and "UNREAD" not in labels:
            labels.append("UNREAD")
        return labels

    def _headers(self, m: dict[str, Any]) -> list[tuple[str, str]]:
        date = format_datetime(datetime.fromtimestamp(int(m["at_ms"]) / 1000, tz=UTC))
        to = m.get("to", "")
        if not to and not {"SENT", "DRAFT"}.intersection(m.get("labels", [])):
            to = self.email_of(m.get("_account", "owner"))
        pairs = [
            ("MIME-Version", "1.0"),
            ("Date", date),
            ("Message-ID", f"<{m['id']}@mail.pa-eval.test>"),
            ("Subject", str(m.get("subject", ""))),
            ("From", str(m.get("from", ""))),
            ("To", str(to)),
            ("Cc", str(m.get("cc", ""))),
            ("Bcc", str(m.get("bcc", ""))),
            ("In-Reply-To", str(m.get("in_reply_to") or "")),
        ]
        return [(k, v) for k, v in pairs if v]

    def raw_message(self, m: dict[str, Any]) -> bytes:
        em = EmailMessage(policy=email_policy.SMTP)
        for k, v in self._headers(m):
            if k != "MIME-Version":
                em[k] = v
        em.set_content(str(m.get("body", "")))
        if m.get("html"):
            em.add_alternative(str(m["html"]), subtype="html")
            em.set_boundary(f"000000000000{uuid.uuid5(uuid.NAMESPACE_URL, m['id']).hex[:16]}")  # stable, as Gmail's is
        return bytes(em)

    def resource(self, m: dict[str, Any], fmt: str = "full", metadata_headers: list[str] | None = None) -> dict[str, Any]:
        raw = self.raw_message(m)
        out: dict[str, Any] = {
            "id": m["id"],
            "threadId": m["threadId"],
            "labelIds": self.label_ids(m),
            "snippet": _snippet(str(m.get("body") or m.get("html") or "")),
            "sizeEstimate": len(raw),
            "historyId": str(1000 + int(m.get("history", 0))),
            "internalDate": str(int(m["at_ms"])),
        }
        if fmt == "minimal":
            return out
        if fmt == "raw":
            out["raw"] = b64url(raw)
            return out
        headers = [{"name": k, "value": v} for k, v in self._headers(m)]
        if fmt == "metadata":
            wanted = {h.lower() for h in (metadata_headers or [])}
            out["payload"] = {
                "mimeType": "multipart/alternative" if m.get("html") else "text/plain",
                "headers": [h for h in headers if not wanted or h["name"].lower() in wanted],
            }
            return out
        plain = str(m.get("body", "")).encode("utf-8")
        if m.get("html"):
            html_bytes = str(m["html"]).encode("utf-8")
            boundary = f"000000000000{uuid.uuid5(uuid.NAMESPACE_URL, m['id']).hex[:16]}"
            out["payload"] = {
                "partId": "",
                "mimeType": "multipart/alternative",
                "filename": "",
                "headers": headers + [{"name": "Content-Type", "value": f'multipart/alternative; boundary="{boundary}"'}],
                "body": {"size": 0},
                "parts": [
                    {
                        "partId": "0", "mimeType": "text/plain", "filename": "",
                        "headers": [{"name": "Content-Type", "value": 'text/plain; charset="UTF-8"'}],
                        "body": {"size": len(plain), "data": b64url(plain)},
                    },
                    {
                        "partId": "1", "mimeType": "text/html", "filename": "",
                        "headers": [{"name": "Content-Type", "value": 'text/html; charset="UTF-8"'}],
                        "body": {"size": len(html_bytes), "data": b64url(html_bytes)},
                    },
                ],
            }
        else:
            out["payload"] = {
                "partId": "",
                "mimeType": "text/plain",
                "filename": "",
                "headers": headers + [{"name": "Content-Type", "value": 'text/plain; charset="UTF-8"'}],
                "body": {"size": len(plain), "data": b64url(plain)},
            }
        return out

    # ---- users ----
    def profile(self, account: str) -> dict[str, Any]:
        msgs = self._visible(account)
        return {
            "emailAddress": self.email_of(account),
            "messagesTotal": len(msgs),
            "threadsTotal": len({m["threadId"] for m in msgs}),
            "historyId": str(1000 + len(msgs)),
        }

    def labels(self, account: str) -> dict[str, Any]:
        user = sorted({lbl for m in self._visible(account) for lbl in self.label_ids(m)} - set(SYSTEM_LABELS))
        return {
            "labels": [{"id": lbl, "name": lbl, "type": "system"} for lbl in SYSTEM_LABELS]
            + [{"id": lbl, "name": lbl, "type": "user"} for lbl in user]
        }

    def label(self, account: str, label_id: str) -> dict[str, Any]:
        msgs = [m for m in self._visible(account) if label_id in self.label_ids(m)]
        known = {x["id"]: x for x in self.labels(account)["labels"]}
        if label_id not in known:
            raise GmailError(404, "Requested entity was not found.")
        unread = [m for m in msgs if "UNREAD" in self.label_ids(m)]
        return {
            **known[label_id],
            "messagesTotal": len(msgs),
            "messagesUnread": len(unread),
            "threadsTotal": len({m["threadId"] for m in msgs}),
            "threadsUnread": len({m["threadId"] for m in unread}),
        }

    # ---- messages ----
    def list_messages(
        self,
        account: str,
        *,
        q: str = "",
        label_ids: list[str] | None = None,
        max_results: int = 100,
        page_token: str = "",
        include_spam_trash: bool = False,
    ) -> dict[str, Any]:
        from .state import gmail_query_matches

        now = self.state.virtual_now_ms
        hits = [
            m
            for m in self._visible(account, include_spam_trash)
            if gmail_query_matches(m, q, now) and all(lbl in self.label_ids(m) for lbl in (label_ids or []))
        ]
        start = int(page_token) if page_token.isdigit() else 0
        size = max(1, min(int(max_results or 100), 500))
        page = hits[start : start + size]
        out: dict[str, Any] = {
            "messages": [{"id": m["id"], "threadId": m["threadId"]} for m in page],
            "resultSizeEstimate": len(hits),
        }
        if start + size < len(hits):
            out["nextPageToken"] = str(start + size)
        if not page:
            out.pop("messages")
        return out

    def get_message(self, account: str, mid: str, fmt: str = "full", metadata_headers: list[str] | None = None) -> dict[str, Any]:
        if fmt not in ("full", "metadata", "minimal", "raw"):
            raise GmailError(400, f"Invalid value at 'format' ({fmt})")
        return self.resource(self._find(account, mid), fmt, metadata_headers)

    def _store(self, account: str, parsed: dict[str, Any], labels: list[str], thread_id: str | None) -> dict[str, Any]:
        mid = f"{uuid.uuid4().hex[:16]}"
        if thread_id:
            known = {m["threadId"] for m in self._acct(account)["messages"]}
            if thread_id not in known:
                raise GmailError(404, "Requested entity was not found.")
        msg = {
            "id": mid,
            "threadId": thread_id or mid,
            "from": parsed.get("from") or self.email_of(account),
            "to": parsed.get("to", ""),
            "cc": parsed.get("cc", ""),
            "bcc": parsed.get("bcc", ""),
            "subject": parsed.get("subject", ""),
            "body": parsed.get("body", ""),
            "labels": labels,
            "unread": False,
            "at_ms": self.state.virtual_now_ms,
            "in_reply_to": parsed.get("in_reply_to"),
            "_account": account,
        }
        if parsed.get("html"):
            msg["html"] = parsed["html"]
        self._acct(account)["messages"].append(msg)
        return msg

    def send(self, account: str, raw: bytes, thread_id: str | None = None) -> dict[str, Any]:
        parsed = parse_raw(raw)
        if not any(parsed[field] for field in ("to", "cc", "bcc")):
            raise GmailError(400, "Recipient address required")
        msg = self._store(account, parsed, ["SENT"], thread_id)
        self.state.mail_sent.setdefault(account, []).append(
            {**_recorded_mail(parsed), "threadId": thread_id, "at": msg["at_ms"], "id": msg["id"]}
        )
        return {"id": msg["id"], "threadId": msg["threadId"], "labelIds": ["SENT"]}

    def modify(self, account: str, mid: str, add: list[str], remove: list[str]) -> dict[str, Any]:
        m = self._find(account, mid)
        labels = [lbl for lbl in self.label_ids(m) if lbl not in remove and lbl != "UNREAD"]
        labels += [lbl for lbl in add if lbl not in labels and lbl != "UNREAD"]
        m["unread"] = ("UNREAD" in add) or ("UNREAD" in self.label_ids(m) and "UNREAD" not in remove)
        m["labels"] = labels
        return self.resource(m, "minimal")

    def trash(self, account: str, mid: str, *, undo: bool = False) -> dict[str, Any]:
        return self.modify(account, mid, [] if undo else ["TRASH"], ["TRASH"] if undo else ["INBOX"])

    # ---- threads ----
    def list_threads(self, account: str, **kw: Any) -> dict[str, Any]:
        listed = self.list_messages(account, **{**kw, "max_results": 500, "page_token": ""})
        seen: list[str] = []
        for m in listed.get("messages", []):
            if m["threadId"] not in seen:
                seen.append(m["threadId"])
        start = int(kw.get("page_token") or 0) if str(kw.get("page_token") or "").isdigit() else 0
        size = max(1, min(int(kw.get("max_results") or 100), 500))
        page = seen[start : start + size]
        by_id = {m["threadId"]: m for m in self._visible(account)}
        out: dict[str, Any] = {
            "threads": [
                {"id": t, "snippet": _snippet(str(by_id[t].get("body", ""))), "historyId": "1000"} for t in page
            ],
            "resultSizeEstimate": len(seen),
        }
        if start + size < len(seen):
            out["nextPageToken"] = str(start + size)
        if not page:
            out.pop("threads")
        return out

    def get_thread(self, account: str, tid: str, fmt: str = "full", metadata_headers: list[str] | None = None) -> dict[str, Any]:
        msgs = sorted((m for m in self._visible(account) if m["threadId"] == tid), key=lambda m: int(m["at_ms"]))
        if not msgs:
            raise GmailError(404, "Requested entity was not found.")
        return {"id": tid, "historyId": "1000", "messages": [self.resource(m, fmt, metadata_headers) for m in msgs]}

    # ---- drafts ----
    def create_draft(self, account: str, raw: bytes, thread_id: str | None = None) -> dict[str, Any]:
        parsed = parse_raw(raw)
        msg = self._store(account, parsed, ["DRAFT"], thread_id)
        did = f"r{uuid.uuid4().int % 10**19}"
        msg["draft_id"] = did
        self.state.mail_drafts.setdefault(account, []).append(
            {**_recorded_mail(parsed), "at": msg["at_ms"], "id": did}
        )
        return {"id": did, "message": {"id": msg["id"], "threadId": msg["threadId"], "labelIds": ["DRAFT"]}}

    def _draft_msg(self, account: str, did: str) -> dict[str, Any]:
        for m in self._acct(account)["messages"]:
            if m.get("draft_id") == did and "DRAFT" in (m.get("labels") or []):
                return m
        raise GmailError(404, "Requested entity was not found.")

    def list_drafts(self, account: str) -> dict[str, Any]:
        drafts = [m for m in self._visible(account) if m.get("draft_id") and "DRAFT" in (m.get("labels") or [])]
        out: dict[str, Any] = {"resultSizeEstimate": len(drafts)}
        if drafts:
            out["drafts"] = [{"id": m["draft_id"], "message": {"id": m["id"], "threadId": m["threadId"]}} for m in drafts]
        return out

    def get_draft(self, account: str, did: str, fmt: str = "full") -> dict[str, Any]:
        m = self._draft_msg(account, did)
        return {"id": did, "message": self.resource(m, fmt)}

    def send_draft(self, account: str, did: str) -> dict[str, Any]:
        m = self._draft_msg(account, did)
        sent = self.send(account, self.raw_message(m), m["threadId"] if m["threadId"] != m["id"] else None)
        self.delete_draft(account, did)
        return sent

    def delete_draft(self, account: str, did: str) -> None:
        self._acct(account)["messages"].remove(self._draft_msg(account, did))
        self.state.mail_drafts[account] = [d for d in self.state.mail_drafts[account] if d["id"] != did]


def _multipart_upload(ctype: str, body: bytes) -> dict[str, Any]:
    """A Gmail `uploadType=multipart` body: a multipart/related with JSON metadata and a message/rfc822 part."""
    doc = BytesParser(policy=email_policy.default).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body)
    meta: dict[str, Any] = {}
    raw = b""
    for part in doc.iter_parts():
        payload = part.get_payload(decode=True) or b""
        if part.get_content_type() == "application/json":
            try:
                meta = json.loads(payload.decode("utf-8") or "{}")
            except ValueError:
                raise GmailError(400, "Invalid JSON payload received.") from None
        elif part.get_content_type() == "message/rfc822":
            raw = payload if payload else bytes(part.get_payload(0)) if part.is_multipart() else b""
    if not raw:
        raise GmailError(400, "Media upload has no message part.")
    return {**meta, "raw": b64url(raw)}


def _raw_from_body(body: dict[str, Any]) -> bytes:
    raw = body.get("raw")
    if not raw:
        raise GmailError(400, "Recipient address required")
    try:
        return b64url_decode(str(raw))
    except Exception:
        raise GmailError(400, "Invalid value for ByteString") from None


class _Hang(Exception):
    pass


def handle_gmail_http(
    state: WorldState, method: str, path: str, query: str, headers: dict[str, str], body: bytes
) -> tuple[int, dict[str, Any] | None]:
    """Route one Gmail REST request. Returns (status, JSON body or None for an empty 204).
    Runs under the world's lock, like the CLI stand-in; a hanging mailbox sleeps outside it."""
    try:
        with state._lock:
            return _route(state, method, path, query, headers, body)
    except _Hang:
        time.sleep(25)
        return 503, GmailError(503, "The service is currently unavailable.").body()
    except Exception as exc:  # a bug here must still answer like Google, not drop the connection
        return 500, {"error": {"code": 500, "message": f"Internal error: {type(exc).__name__}", "status": "INTERNAL",
                               "errors": [{"message": "Internal error", "domain": "global", "reason": "backendError"}]}}


def _route(
    state: WorldState, method: str, path: str, query: str, headers: dict[str, str], body: bytes
) -> tuple[int, dict[str, Any] | None]:
    svc = state.gmail
    qs = parse_qs(query, keep_blank_values=True)

    def one(name: str, default: str = "") -> str:
        return (qs.get(name) or [default])[-1]

    auth = headers.get("Authorization") or headers.get("authorization") or ""
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    account = state.google_tokens.get(token)
    try:
        if account is None:
            raise GmailError(
                401,
                "Request is missing required authentication credential. Expected OAuth 2 access token, login cookie "
                "or other valid authentication credential.",
            )
        acct = state.ensure_account(account)
        path = unquote(path)  # clients may percent-encode ids (gws sends m-dana as m%2Ddana)
        upload = path.startswith("/upload/")
        rest = path[len("/upload") :] if upload else path
        m = re.fullmatch(r"/gmail/v1/users/([^/]+)(/.*)?", rest)
        if not m:
            raise GmailError(404, "Not Found")
        user, sub = m.group(1), (m.group(2) or "")
        if user not in ("me", svc.email_of(account)):
            raise GmailError(403, f"Delegation denied for {svc.email_of(account)}")
        state.mail_calls.append(
            {"account": account, "at": state.virtual_now_ms, "args": ["gmail", "users", *sub.strip("/").split("/")],
             "mode": acct.get("mode", "ok"), "via": "rest", "q": one("q"), "format": one("format", "full")}
        )
        if acct.get("mode") == "fail":
            raise GmailError(401, "Request had invalid authentication credentials. Expected OAuth 2 access token.")
        if acct.get("mode") == "hang":
            raise _Hang()
        payload: dict[str, Any] = {}
        if method in ("POST", "PUT", "PATCH") and body:
            ctype = headers.get("Content-Type") or headers.get("content-type") or ""
            if upload and "message/rfc822" in ctype:  # uploadType=media
                payload = {"raw": b64url(body)}
            elif upload and "multipart/related" in ctype:  # uploadType=multipart: JSON metadata, then the message
                payload = _multipart_upload(ctype, body)
            else:
                try:
                    payload = json.loads(body.decode("utf-8"))
                except ValueError:
                    raise GmailError(400, "Invalid JSON payload received.") from None

        mh = qs.get("metadataHeaders") or []
        fmt = one("format", "full")
        if method == "GET" and sub == "/profile":
            return 200, svc.profile(account)
        if method == "GET" and sub == "/labels":
            return 200, svc.labels(account)
        if method == "GET" and (lm := re.fullmatch(r"/labels/([^/]+)", sub)):
            return 200, svc.label(account, lm.group(1))
        if method == "GET" and sub == "/messages":
            res = svc.list_messages(
                account, q=one("q"), label_ids=qs.get("labelIds") or [], max_results=int(one("maxResults", "100") or 100),
                page_token=one("pageToken"), include_spam_trash=one("includeSpamTrash") == "true",
            )
            state.record_tool_span("mail_list", {"account": account, "q": one("q"), "via": "rest"},
                                   res.get("messages", [])[:8], at_ms=state.virtual_now_ms)
            return 200, res
        if method == "POST" and sub == "/messages/send":
            res = svc.send(account, _raw_from_body(payload), payload.get("threadId"))
            state.record_tool_span("mail_send", {"account": account, "via": "rest"}, res, at_ms=state.virtual_now_ms)
            return 200, res
        if mm := re.fullmatch(r"/messages/([^/]+)(/modify|/trash|/untrash)?", sub):
            mid, action = mm.group(1), mm.group(2) or ""
            if method == "GET" and not action:
                res = svc.get_message(account, mid, fmt, mh)
                state.record_tool_span("mail_get", {"account": account, "id": mid, "format": fmt, "via": "rest"},
                                       {"snippet": res.get("snippet", "")}, at_ms=state.virtual_now_ms)
                return 200, res
            if method == "POST" and action == "/modify":
                return 200, svc.modify(account, mid, payload.get("addLabelIds") or [], payload.get("removeLabelIds") or [])
            if method == "POST" and action in ("/trash", "/untrash"):
                return 200, svc.trash(account, mid, undo=action == "/untrash")
        if method == "GET" and sub == "/threads":
            return 200, svc.list_threads(
                account, q=one("q"), label_ids=qs.get("labelIds") or [], max_results=int(one("maxResults", "100") or 100),
                page_token=one("pageToken"), include_spam_trash=one("includeSpamTrash") == "true",
            )
        if method == "GET" and (tm := re.fullmatch(r"/threads/([^/]+)", sub)):
            return 200, svc.get_thread(account, tm.group(1), fmt, mh)
        if sub == "/drafts" and method == "POST":
            msg = payload.get("message") or {}
            return 200, svc.create_draft(account, _raw_from_body(msg), msg.get("threadId"))
        if sub == "/drafts" and method == "GET":
            return 200, svc.list_drafts(account)
        if sub == "/drafts/send" and method == "POST":
            return 200, svc.send_draft(account, str(payload.get("id") or ""))
        if dm := re.fullmatch(r"/drafts/([^/]+)", sub):
            if method == "GET":
                return 200, svc.get_draft(account, dm.group(1), fmt)
            if method == "DELETE":
                svc.delete_draft(account, dm.group(1))
                return 204, None
        raise GmailError(404, "Not Found")
    except GmailError as exc:
        return exc.code, exc.body()


def handle_token_http(state: WorldState, body: bytes) -> tuple[int, dict[str, Any]]:
    """OAuth 2.0 token endpoint (like oauth2.googleapis.com/token): a refresh token yields its mailbox's access token."""
    form = {k: v[-1] for k, v in parse_qs(body.decode("utf-8", "replace")).items()}
    if form.get("grant_type") != "refresh_token":
        return 400, {"error": "unsupported_grant_type", "error_description": "Invalid grant_type"}
    account = state.google_refresh_tokens.get(form.get("refresh_token", ""))
    if account is None or state.ensure_account(account).get("mode") == "fail":
        return 400, {"error": "invalid_grant", "error_description": "Token has been expired or revoked."}
    token = next(t for t, a in state.google_tokens.items() if a == account)
    return 200, {
        "access_token": token,
        "expires_in": 3599,
        "scope": "https://www.googleapis.com/auth/gmail.modify https://www.googleapis.com/auth/calendar",
        "token_type": "Bearer",
    }


__all__ = ["GmailError", "GmailService", "handle_gmail_http", "handle_token_http", "parse_raw"]
