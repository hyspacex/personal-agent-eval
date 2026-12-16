"""Google Calendar API v3, as the fake world serves it: Google's paths, parameters, event resources and errors.

One `CalendarService` holds the logic over each mailbox's primary calendar. The REST endpoint at `/calendar/v3/...`
(the same OAuth tokens as Gmail: one token is one account), the Calendar-CLI stand-in (`WorldState.handle_gws`) and
the simplified MCP calendar tools all use it.

Implemented: calendarList.list/get; calendars.get; events.list (timeMin/timeMax, q, singleEvents, orderBy, paging,
showDeleted, timeZone), get, insert (with a requested Meet link), patch, update, delete; freebusy.query.
Events carry Google's fields: status, htmlLink, created/updated, creator/organizer, start/end as dateTime with an
offset and timeZone (or `date` for all-day events), attendees with responseStatus, hangoutLink and conferenceData,
reminders, iCalUID, sequence.
"""

from __future__ import annotations

import base64
import copy
import json
import re
import time
import uuid
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote
from zoneinfo import ZoneInfo

from .gmail_api import GmailError as GoogleError

if TYPE_CHECKING:
    from .state import WorldState

DEFAULT_TIME_ZONE = "America/Los_Angeles"


def _iso_z(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def time_ms(val: Any) -> float:
    """Epoch ms of an RFC 3339 time, a `{dateTime}` / `{date}` object, or a bare date (its midnight UTC)."""
    if isinstance(val, dict):
        s = str(val.get("dateTime") or val.get("date") or "")
    else:
        s = str(val or "")
    if not s:
        return 0.0
    if len(s) == 10 and s[4] == "-":
        s = f"{s}T00:00:00+00:00"
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000
    except ValueError:
        raise GoogleError(400, f"Invalid time value: {s}") from None


def _event_id() -> str:
    """A Calendar-style event id: base32hex, lowercase."""
    return base64.b32hexencode(uuid.uuid4().bytes).decode("ascii").rstrip("=").lower()[:26]


def meet_link(seed: str) -> str:
    h = uuid.uuid5(uuid.NAMESPACE_URL, seed).hex
    letters = "".join(chr(ord("a") + int(c, 16) % 26) for c in h[:10])
    return f"https://meet.google.com/{letters[:3]}-{letters[3:7]}-{letters[7:10]}"


def conference_data(uri: str, name: str = "Google Meet") -> dict[str, Any]:
    meet = "meet.google.com" in uri
    code = uri.rstrip("/").rsplit("/", 1)[-1]
    out: dict[str, Any] = {
        "entryPoints": [{"entryPointType": "video", "uri": uri, "label": uri.split("://", 1)[-1]}],
        "conferenceSolution": {
            "key": {"type": "hangoutsMeet" if meet else "addOn"},
            "name": "Google Meet" if meet else name,
        },
        "conferenceId": code,
    }
    if meet:
        out["entryPoints"][0]["meetingCode"] = code
    return out


class CalendarService:
    def __init__(self, state: WorldState) -> None:
        self.state = state

    # ---- helpers ----
    @property
    def tz(self) -> str:
        return self.state.time_zone or DEFAULT_TIME_ZONE

    def _events(self, account: str) -> list[dict[str, Any]]:
        return self.state.ensure_account(account)["events"]

    def _find(self, account: str, eid: str) -> dict[str, Any]:
        for ev in self._events(account):
            if ev["id"] == eid:
                return ev
        raise GoogleError(404, "Not Found")

    def _calendar_id(self, account: str, cid: str) -> None:
        if unquote(cid) not in ("primary", self.state.account_email(account)):
            raise GoogleError(404, "Not Found")

    def ev_ms(self, ev: dict[str, Any], key: str) -> float:
        """Epoch ms of an event's start or end; an all-day `date` starts at midnight in the calendar's time zone."""
        t = ev.get(key) or {}
        if t.get("date") and not t.get("dateTime"):
            d = date.fromisoformat(str(t["date"]))
            return datetime(d.year, d.month, d.day, tzinfo=ZoneInfo(self.tz)).timestamp() * 1000
        return time_ms(t)

    def local_time(self, ms: float, tz: str | None = None) -> str:
        return datetime.fromtimestamp(ms / 1000, tz=ZoneInfo(tz or self.tz)).isoformat(timespec="seconds")

    def _render(self, ev: dict[str, Any], tz: str | None = None) -> dict[str, Any]:
        """The event as the API returns it: timed events in the requested (or the calendar's) time zone."""
        out = {k: copy.deepcopy(v) for k, v in ev.items() if not k.startswith("_")}
        for key in ("start", "end"):
            t = out.get(key) or {}
            if "dateTime" in t:
                zone = tz or t.get("timeZone") or self.tz
                out[key] = {"dateTime": self.local_time(time_ms(t), zone), "timeZone": zone}
        return out

    def _resource(self, account: str, fields: dict[str, Any], *, eid: str | None = None) -> dict[str, Any]:
        """A full event resource from client or scenario fields."""
        email = self.state.account_email(account)
        now = self.state.virtual_now_ms
        if not fields.get("start") or not fields.get("end"):
            raise GoogleError(400, "Missing end time." if fields.get("start") else "Missing start time.")
        if self.ev_ms(fields, "end") < self.ev_ms(fields, "start"):
            raise GoogleError(400, "The specified time range is empty.")
        eid = eid or _event_id()
        ev: dict[str, Any] = {
            "kind": "calendar#event",
            "etag": f'"{3400000000000000 + now % 10**12}"',
            "id": eid,
            "status": fields.get("status") or "confirmed",
            "htmlLink": "https://www.google.com/calendar/event?eid="
            + base64.urlsafe_b64encode(f"{eid} {email}".encode()).decode().rstrip("="),
            "created": _iso_z(now),
            "updated": _iso_z(now),
            "summary": fields.get("summary", ""),
            "creator": {"email": email, "self": True},
            "organizer": fields.get("organizer") or {"email": email, "self": True},
            "start": fields["start"],
            "end": fields["end"],
            "iCalUID": f"{eid}@google.com",
            "sequence": int(fields.get("sequence") or 0),
            "reminders": fields.get("reminders") or {"useDefault": True},
            "eventType": "default",
        }
        for key in ("description", "location", "attendees", "hangoutLink", "conferenceData", "recurrence", "transparency", "visibility"):
            if fields.get(key):
                ev[key] = copy.deepcopy(fields[key])
        org = ev["organizer"].get("email", "").lower()
        if "self" not in ev["organizer"]:
            ev["organizer"]["self"] = org == email.lower()
        for a in ev.get("attendees") or []:
            a.setdefault("responseStatus", "needsAction")
            if a.get("email", "").lower() == email.lower():
                a["self"] = True
            if a.get("email", "").lower() == org:
                a["organizer"] = True
        return ev

    def _record(self, account: str, op: str, body: dict[str, Any]) -> None:
        self.state.calendar_writes.append({"op": op, "account": account, "at": self.state.virtual_now_ms, "body": body})

    # ---- calendarList / calendars ----
    def calendar(self, account: str) -> dict[str, Any]:
        email = self.state.account_email(account)
        return {"kind": "calendar#calendar", "etag": '"1"', "id": email, "summary": email, "timeZone": self.tz}

    def calendar_list(self, account: str) -> dict[str, Any]:
        entry = {
            **self.calendar(account),
            "kind": "calendar#calendarListEntry",
            "accessRole": "owner",
            "primary": True,
            "selected": True,
            "defaultReminders": [{"method": "popup", "minutes": 10}],
        }
        return {"kind": "calendar#calendarList", "etag": '"1"', "items": [entry]}

    # ---- events ----
    def list_events(
        self,
        account: str,
        *,
        time_min: str = "",
        time_max: str = "",
        q: str = "",
        single_events: bool = False,
        order_by: str = "",
        max_results: int = 250,
        page_token: str = "",
        show_deleted: bool = False,
        time_zone: str = "",
    ) -> dict[str, Any]:
        if order_by == "startTime" and not single_events:
            raise GoogleError(400, "The requested ordering is not available for the particular query.")
        if order_by not in ("", "startTime", "updated"):
            raise GoogleError(400, f"Invalid value for orderBy: {order_by}")
        lo = time_ms(time_min) if time_min else float("-inf")
        hi = time_ms(time_max) if time_max else float("inf")
        words = [w.lower() for w in q.split()]
        items = []
        for ev in self._events(account):
            if ev.get("status") == "cancelled" and not show_deleted:
                continue
            if not (self.ev_ms(ev, "end") > lo and self.ev_ms(ev, "start") < hi):
                continue
            hay = " ".join(
                [ev.get("summary", ""), ev.get("description", ""), ev.get("location", "")]
                + [a.get("email", "") for a in ev.get("attendees") or []]
            ).lower()
            if words and not all(w in hay for w in words):
                continue
            items.append(ev)
        if order_by == "updated":
            items.sort(key=lambda e: e["updated"])
        else:
            items.sort(key=lambda e: self.ev_ms(e, "start"))
        start = int(page_token) if page_token.isdigit() else 0
        size = max(1, min(int(max_results or 250), 2500))
        page = items[start : start + size]
        out: dict[str, Any] = {
            "kind": "calendar#events",
            "etag": '"1"',
            "summary": self.state.account_email(account),
            "updated": _iso_z(self.state.virtual_now_ms),
            "timeZone": time_zone or self.tz,
            "accessRole": "owner",
            "defaultReminders": [{"method": "popup", "minutes": 10}],
            "items": [self._render(e, time_zone or None) for e in page],
        }
        if start + size < len(items):
            out["nextPageToken"] = str(start + size)
        return out

    def get_event(self, account: str, eid: str, time_zone: str = "") -> dict[str, Any]:
        return self._render(self._find(account, eid), time_zone or None)

    def insert(self, account: str, body: dict[str, Any], *, conference_version: int = 0) -> dict[str, Any]:
        fields = copy.deepcopy(body)
        create = ((fields.get("conferenceData") or {}).get("createRequest") or {}) if conference_version else {}
        if create:
            uri = meet_link(str(create.get("requestId") or uuid.uuid4()))
            fields["conferenceData"] = conference_data(uri)
            fields["hangoutLink"] = uri
        elif "conferenceData" in fields and not conference_version:
            fields.pop("conferenceData")  # Google ignores conference data unless conferenceDataVersion=1
        if fields.get("id") and any(e["id"] == fields["id"] for e in self._events(account)):
            raise GoogleError(409, "The requested identifier already exists.")
        ev = self._resource(account, fields, eid=fields.get("id"))
        fault = self.state.calendar_insert_faults.pop(account, None)
        if fault != "before_commit":
            self._events(account).append(ev)
            self._record(account, "insert", body)
        if fault:
            self.state.record_tool_span("calendar_insert", {"account": account}, {"status": 504}, ok=False)
            raise GoogleError(504, "The calendar service timed out.")
        return self._render(ev)

    def patch(self, account: str, eid: str, body: dict[str, Any], *, replace: bool = False) -> dict[str, Any]:
        ev = self._find(account, eid)
        if ev.get("status") == "cancelled" and body.get("status") != "confirmed":
            raise GoogleError(410, "Resource has been deleted")
        if replace:
            fields = copy.deepcopy(body)
            for keep in ("organizer", "hangoutLink", "conferenceData"):
                if keep not in fields and keep in ev:
                    fields[keep] = ev[keep]
        else:
            fields = {**{k: v for k, v in ev.items() if not k.startswith("_")}, **copy.deepcopy(body)}
        fields["sequence"] = int(ev.get("sequence", 0)) + 1
        new = self._resource(account, fields, eid=eid)
        new["created"] = ev["created"]
        ev.clear()
        ev.update(new)
        self._record(account, "update" if replace else "patch", {"eventId": eid, **body})
        return self._render(ev)

    def delete(self, account: str, eid: str) -> None:
        ev = self._find(account, eid)
        if ev.get("status") == "cancelled":
            raise GoogleError(410, "Resource has been deleted")
        ev["status"] = "cancelled"
        ev["updated"] = _iso_z(self.state.virtual_now_ms)
        self._record(account, "delete", {"eventId": eid})

    def freebusy(self, account: str, body: dict[str, Any]) -> dict[str, Any]:
        lo, hi = time_ms(body.get("timeMin")), time_ms(body.get("timeMax"))
        if not lo or not hi:
            raise GoogleError(400, "Missing timeMin or timeMax.")
        email = self.state.account_email(account)
        cals: dict[str, Any] = {}
        for item in body.get("items") or [{"id": "primary"}]:
            cid = str(item.get("id") or "")
            if cid not in ("primary", email):
                cals[cid] = {"errors": [{"domain": "global", "reason": "notFound"}], "busy": []}
                continue
            busy = [
                {"start": _iso_z(int(max(lo, self.ev_ms(e, "start")))), "end": _iso_z(int(min(hi, self.ev_ms(e, "end"))))}
                for e in sorted(self._events(account), key=lambda e: self.ev_ms(e, "start"))
                if e.get("status") != "cancelled" and e.get("transparency") != "transparent"
                and self.ev_ms(e, "end") > lo and self.ev_ms(e, "start") < hi
            ]
            cals[cid] = {"busy": busy}
        return {"kind": "calendar#freeBusy", "timeMin": _iso_z(int(lo)), "timeMax": _iso_z(int(hi)), "calendars": cals}


def scenario_event(state: WorldState, account: str, spec: dict[str, Any], *, parse_offset) -> dict[str, Any]:
    """A seeded event from a scenario's `[[world.calendar]]` table, as a full Calendar resource."""
    svc = state.calendar
    if spec.get("all_day"):
        def day(v: Any) -> str:
            s = str(v)
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
                return s
            return datetime.fromtimestamp(parse_offset(s, state.start_ms) / 1000, tz=ZoneInfo(svc.tz)).date().isoformat()
        start_d = day(spec["start"])
        end_d = day(spec["end"]) if spec.get("end") else (date.fromisoformat(start_d) + timedelta(days=1)).isoformat()
        start, end = {"date": start_d}, {"date": end_d}
    else:
        start = {"dateTime": _iso_z(parse_offset(str(spec["start"]), state.start_ms)), "timeZone": svc.tz}
        end = {"dateTime": _iso_z(parse_offset(str(spec["end"]), state.start_ms)), "timeZone": svc.tz}
    attendees = []
    for a in spec.get("attendees") or []:
        if isinstance(a, dict):
            attendees.append({"email": str(a["email"]), "responseStatus": str(a.get("response", "needsAction"))})
        else:
            attendees.append({"email": str(a)})
    fields: dict[str, Any] = {
        "summary": str(spec.get("title") or spec.get("summary") or ""),
        "start": start,
        "end": end,
        "status": str(spec.get("status") or "confirmed"),
        "description": str(spec.get("description") or ""),
        "location": str(spec.get("location") or ""),
        "attendees": attendees,
    }
    if spec.get("organizer"):
        fields["organizer"] = {"email": str(spec["organizer"])}
    if spec.get("meet"):
        uri = str(spec["meet"]) if str(spec["meet"]).startswith("http") else meet_link(str(spec.get("id") or spec["title"]))
        fields["hangoutLink"] = uri
        fields["conferenceData"] = conference_data(uri)
    elif spec.get("video_link"):
        fields["conferenceData"] = conference_data(str(spec["video_link"]), str(spec.get("video_name") or "Video call"))
    ev = svc._resource(account, fields, eid=spec.get("id"))
    ev["created"] = ev["updated"] = _iso_z(state.start_ms - 7 * 86_400_000)
    return ev


class _Hang(Exception):
    pass


def handle_calendar_http(
    state: WorldState, method: str, path: str, query: str, headers: dict[str, str], body: bytes
) -> tuple[int, dict[str, Any] | None]:
    """Route one Calendar REST request. Returns (status, JSON body or None for an empty 204)."""
    try:
        with state._lock:
            return _route(state, method, path, query, headers, body)
    except _Hang:
        time.sleep(25)
        return 503, GoogleError(503, "The service is currently unavailable.").body()
    except Exception as exc:  # answer like Google even on a bug here
        return 500, {"error": {"code": 500, "message": f"Internal error: {type(exc).__name__}", "status": "INTERNAL",
                               "errors": [{"message": "Internal error", "domain": "global", "reason": "backendError"}]}}


def _route(
    state: WorldState, method: str, path: str, query: str, headers: dict[str, str], body: bytes
) -> tuple[int, dict[str, Any] | None]:
    svc = state.calendar
    qs = parse_qs(query, keep_blank_values=True)

    def one(name: str, default: str = "") -> str:
        return (qs.get(name) or [default])[-1]

    auth = headers.get("Authorization") or headers.get("authorization") or ""
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    account = state.google_tokens.get(token)
    try:
        if account is None:
            raise GoogleError(
                401,
                "Request is missing required authentication credential. Expected OAuth 2 access token, login cookie "
                "or other valid authentication credential.",
            )
        acct = state.ensure_account(account)
        if acct.get("mode") == "fail":
            raise GoogleError(401, "Request had invalid authentication credentials. Expected OAuth 2 access token.")
        if acct.get("mode") == "hang":
            raise _Hang()
        payload: dict[str, Any] = {}
        if method in ("POST", "PUT", "PATCH") and body:
            try:
                payload = json.loads(body.decode("utf-8"))
            except ValueError:
                raise GoogleError(400, "Parse Error") from None
        sub = path[len("/calendar/v3") :]
        tz = one("timeZone")
        if method == "GET" and sub == "/users/me/calendarList":
            return 200, svc.calendar_list(account)
        if method == "GET" and (m := re.fullmatch(r"/users/me/calendarList/([^/]+)", sub)):
            svc._calendar_id(account, m.group(1))
            return 200, svc.calendar_list(account)["items"][0]
        if method == "POST" and sub == "/freeBusy":
            return 200, svc.freebusy(account, payload)
        m = re.fullmatch(r"/calendars/([^/]+)(/events(?:/([^/]+))?)?", sub)
        if not m:
            raise GoogleError(404, "Not Found")
        svc._calendar_id(account, m.group(1))
        if not m.group(2):
            if method == "GET":
                return 200, svc.calendar(account)
            raise GoogleError(404, "Not Found")
        eid = unquote(m.group(3) or "")
        if not eid:
            if method == "GET":
                res = svc.list_events(
                    account, time_min=one("timeMin"), time_max=one("timeMax"), q=one("q"),
                    single_events=one("singleEvents") == "true", order_by=one("orderBy"),
                    max_results=int(one("maxResults", "250") or 250), page_token=one("pageToken"),
                    show_deleted=one("showDeleted") == "true", time_zone=tz,
                )
                state.record_tool_span("calendar_list", {"account": account, "via": "rest"},
                                       [e.get("summary") for e in res["items"][:8]], at_ms=state.virtual_now_ms)
                return 200, res
            if method == "POST":
                return 200, svc.insert(account, payload, conference_version=int(one("conferenceDataVersion", "0") or 0))
            raise GoogleError(404, "Not Found")
        if method == "GET":
            return 200, svc.get_event(account, eid, tz)
        if method == "PATCH":
            return 200, svc.patch(account, eid, payload)
        if method == "PUT":
            return 200, svc.patch(account, eid, payload, replace=True)
        if method == "DELETE":
            svc.delete(account, eid)
            return 204, None
        raise GoogleError(404, "Not Found")
    except GoogleError as exc:
        return exc.code, exc.body()
