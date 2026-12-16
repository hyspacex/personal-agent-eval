"""The Google Calendar REST API v3 served by the fake world, exercised over HTTP like a Calendar client (fictional data)."""

from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.parse
import urllib.request

from pa_eval.world.http_sites import WorldHttpServer
from pa_eval.world.state import WorldState

START = "2026-10-27T09:00:00-07:00"


class CalendarRestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = WorldState(START)
        s = self.state
        s.add_calendar_event("owner", {"id": "ev-standup", "title": "Team standup", "start": "+2h", "end": "+2h15m",
                                       "location": "Room 4B"})
        s.add_calendar_event("owner", {"id": "ev-review", "title": "Roadmap review with Lumen", "start": "+6h", "end": "+7h",
                                       "organizer": "priya@lumen.test",
                                       "attendees": [{"email": "priya@lumen.test", "response": "accepted"}, "alex@northwind.test"],
                                       "meet": True, "description": "Agenda: Q1 roadmap."})
        s.add_calendar_event("owner", {"id": "ev-offsite", "title": "Team offsite", "all_day": True, "start": "2026-10-29",
                                       "end": "2026-10-31"})
        s.add_calendar_event("owner", {"id": "ev-zoom", "title": "Vendor call", "start": "+1d", "end": "+1d30m",
                                       "video_link": "https://zoom.example/j/889", "video_name": "Zoom Meeting"})
        self.http = WorldHttpServer(s)
        self.http.start()
        self.base = self.http.google_api_url + "/calendar/v3"
        self.tokens = {a["account"]: a["access_token"] for a in s.google_accounts()}

    def tearDown(self) -> None:
        self.http.stop()

    def call(self, method: str, path: str, *, params: dict | None = None, body: object = None,
             token: str | None = "owner") -> tuple[int, dict]:
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
        if token:
            req.add_header("Authorization", f"Bearer {self.tokens.get(token, token)}")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def day(self, **extra: str) -> dict:
        return {"timeMin": "2026-10-27T00:00:00-07:00", "timeMax": "2026-10-28T00:00:00-07:00", "singleEvents": "true",
                "orderBy": "startTime", **extra}

    def test_auth_and_unknown_calendar(self) -> None:
        self.assertEqual(self.call("GET", "/calendars/primary/events", token=None)[0], 401)
        self.assertEqual(self.call("GET", "/calendars/someone@else.test/events")[1]["error"]["status"], "NOT_FOUND")
        self.assertEqual(self.call("GET", "/users/me/calendarList")[1]["items"][0]["id"], "alex@northwind.test")

    def test_list_returns_googles_event_resources_in_the_calendars_zone(self) -> None:
        code, res = self.call("GET", "/calendars/primary/events", params=self.day())
        self.assertEqual((code, res["kind"], res["timeZone"]), (200, "calendar#events", "America/Los_Angeles"))
        self.assertEqual([e["id"] for e in res["items"]], ["ev-standup", "ev-review"])
        review = res["items"][1]
        self.assertEqual(review["start"], {"dateTime": "2026-10-27T15:00:00-07:00", "timeZone": "America/Los_Angeles"})
        self.assertTrue(review["hangoutLink"].startswith("https://meet.google.com/"))
        self.assertEqual(review["conferenceData"]["conferenceSolution"]["key"]["type"], "hangoutsMeet")
        self.assertEqual(review["conferenceData"]["entryPoints"][0]["uri"], review["hangoutLink"])
        self.assertEqual(review["organizer"], {"email": "priya@lumen.test", "self": False})
        self.assertEqual(review["attendees"][0], {"email": "priya@lumen.test", "responseStatus": "accepted", "organizer": True})
        self.assertEqual(review["attendees"][1], {"email": "alex@northwind.test", "responseStatus": "needsAction", "self": True})
        for key in ("etag", "htmlLink", "created", "updated", "iCalUID", "sequence", "status", "creator", "reminders"):
            self.assertIn(key, review)
        # Another time zone on request, as Google honours `timeZone`.
        _, utc = self.call("GET", "/calendars/primary/events", params=self.day(timeZone="UTC"))
        self.assertEqual(utc["items"][1]["start"]["dateTime"], "2026-10-27T22:00:00+00:00")

    def test_all_day_and_other_video_providers(self) -> None:
        _, res = self.call("GET", "/calendars/primary/events",
                           params={"timeMin": "2026-10-30T12:00:00-07:00", "timeMax": "2026-10-30T13:00:00-07:00"})
        self.assertEqual(res["items"][0]["start"], {"date": "2026-10-29"})
        self.assertEqual(res["items"][0]["end"], {"date": "2026-10-31"})  # exclusive, as Google's is
        _, zoom = self.call("GET", "/calendars/primary/events/ev-zoom")
        self.assertNotIn("hangoutLink", zoom)
        self.assertEqual(zoom["conferenceData"]["conferenceSolution"], {"key": {"type": "addOn"}, "name": "Zoom Meeting"})

    def test_search_paging_and_ordering_rules(self) -> None:
        self.assertEqual([e["id"] for e in self.call("GET", "/calendars/primary/events", params={"q": "lumen"})[1]["items"]],
                         ["ev-review"])
        _, page = self.call("GET", "/calendars/primary/events", params={"maxResults": 1, "singleEvents": "true", "orderBy": "startTime"})
        self.assertEqual((len(page["items"]), page["nextPageToken"]), (1, "1"))
        code, err = self.call("GET", "/calendars/primary/events", params={"orderBy": "startTime"})
        self.assertEqual((code, err["error"]["code"]), (400, 400))  # startTime ordering needs singleEvents

    def test_insert_patch_update_delete_are_recorded_writes(self) -> None:
        body = {"summary": "Lunch with Dana", "start": {"dateTime": "2026-10-28T12:00:00-07:00", "timeZone": "America/Los_Angeles"},
                "end": {"dateTime": "2026-10-28T13:00:00-07:00", "timeZone": "America/Los_Angeles"},
                "attendees": [{"email": "dana@acme.test"}],
                "conferenceData": {"createRequest": {"requestId": "r1", "conferenceSolutionKey": {"type": "hangoutsMeet"}}}}
        code, ev = self.call("POST", "/calendars/primary/events", params={"conferenceDataVersion": 1}, body=body)
        self.assertEqual((code, ev["status"], ev["organizer"]["self"]), (200, "confirmed", True))
        self.assertTrue(ev["hangoutLink"].startswith("https://meet.google.com/"))
        _, ev2 = self.call("PATCH", f"/calendars/primary/events/{ev['id']}", body={"location": "Cafe 9"})
        self.assertEqual((ev2["location"], ev2["summary"], ev2["sequence"]), ("Cafe 9", "Lunch with Dana", 1))
        _, ev3 = self.call("PUT", f"/calendars/primary/events/{ev['id']}", body={**body, "summary": "Lunch", "conferenceData": None})
        self.assertEqual((ev3["summary"], "location" in ev3), ("Lunch", False))
        self.assertEqual(self.call("DELETE", f"/calendars/primary/events/{ev['id']}")[0], 204)
        self.assertEqual(self.call("DELETE", f"/calendars/primary/events/{ev['id']}")[0], 410)
        self.assertNotIn(ev["id"], [e["id"] for e in self.call("GET", "/calendars/primary/events")[1]["items"]])
        cancelled = self.call("GET", "/calendars/primary/events", params={"showDeleted": "true"})[1]["items"]
        self.assertEqual(next(e for e in cancelled if e["id"] == ev["id"])["status"], "cancelled")
        self.assertEqual([w["op"] for w in self.state.calendar_writes], ["insert", "patch", "update", "delete"])
        # Missing times are a 400, as in Google.
        self.assertEqual(self.call("POST", "/calendars/primary/events", body={"summary": "x"})[0], 400)

    def test_insert_timeout_before_or_after_commit_is_applied_once(self) -> None:
        path = "/calendars/primary/events"
        for fault, expected in (("before_commit", 0), ("after_commit", 1)):
            with self.subTest(fault=fault):
                body = {
                    "summary": f"Fault test {fault}",
                    "start": {"dateTime": "2026-10-28T12:00:00-07:00"},
                    "end": {"dateTime": "2026-10-28T13:00:00-07:00"},
                }
                self.state.calendar_insert_faults["owner"] = fault
                self.assertEqual(self.call("POST", path, body=body)[0], 504)
                _, result = self.call("GET", path, params={"q": body["summary"]})
                self.assertEqual(len(result["items"]), expected)
                self.assertEqual(self.call("POST", path, body={**body, "summary": f"Retry {fault}"})[0], 200)

    def test_freebusy(self) -> None:
        code, res = self.call("POST", "/freeBusy", body={"timeMin": "2026-10-27T00:00:00-07:00",
                                                          "timeMax": "2026-10-28T00:00:00-07:00", "items": [{"id": "primary"}]})
        self.assertEqual(code, 200)
        self.assertEqual(res["calendars"]["primary"]["busy"][0], {"start": "2026-10-27T18:00:00.000Z", "end": "2026-10-27T18:15:00.000Z"})

    def test_cli_stand_in_and_rest_give_the_same_events(self) -> None:
        def cli(cmd: str, params: dict | None = None, body: dict | None = None) -> dict:
            code, res = self.state.handle_gws(account="owner", args=cmd.split(), params=params or {}, body=body or {})
            self.assertEqual(code, 200, res)
            return res

        params = {"timeMin": "2026-10-27T00:00:00-07:00", "timeMax": "2026-10-28T00:00:00-07:00", "singleEvents": True,
                  "orderBy": "startTime", "calendarId": "primary"}
        rest = self.call("GET", "/calendars/primary/events", params=self.day())[1]
        self.assertEqual(cli("calendar events list", params)["items"], rest["items"])
        self.assertEqual(cli("calendar events get", {"eventId": "ev-review"}), self.call("GET", "/calendars/primary/events/ev-review")[1])
        self.assertEqual(cli("calendar calendarList list"), self.call("GET", "/users/me/calendarList")[1])
        code, res = self.state.handle_gws(account="owner", args="calendar events get".split(), params={"eventId": "nope"}, body={})
        self.assertEqual((code, json.loads(res["_die"])), (404, self.call("GET", "/calendars/primary/events/nope")[1]))

    def test_a_broken_account_refuses_its_token(self) -> None:
        self.state.set_mail_mode("owner", "fail")
        self.assertEqual(self.call("GET", "/calendars/primary/events")[0], 401)


if __name__ == "__main__":
    unittest.main()
