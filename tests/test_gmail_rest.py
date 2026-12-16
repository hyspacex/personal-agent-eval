"""The Gmail REST API v1 served by the fake world, exercised over HTTP like a Gmail client (fictional data)."""

from __future__ import annotations

import base64
import json
import unittest
import urllib.error
import urllib.parse
import urllib.request
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

from pa_eval.world.http_sites import WorldHttpServer
from pa_eval.world.state import WorldState


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


class GmailRestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = WorldState("2026-11-28T10:00:00-08:00")
        s = self.state
        s.add_mail("owner", from_addr="Dana Park <dana@acme.test>", subject="Agenda?", body="Can you send Thursday's agenda?",
                   at="-2h", msg_id="m-dana", thread="t-dana")
        s.add_mail("owner", from_addr="Shop <orders@shop.test>", subject="Ready for pickup", body="Open for more details.",
                   html="<p>Pick up at <b>Desk 3</b></p>", at="-1h", msg_id="m-shop", unread=True)
        s.add_mail("personal", from_addr="Jo <jo@club.test>", subject="Hike", body="Saturday at 8?", at="-3h", msg_id="m-jo")
        self.http = WorldHttpServer(s)
        self.http.start()
        self.base = self.http.google_api_url
        self.accounts = {a["account"]: a for a in s.google_accounts()}
        self.token = self.accounts["owner"]["access_token"]

    def tearDown(self) -> None:
        self.http.stop()

    def call(self, method: str, path: str, *, params: dict | None = None, body: object = None, token: str | None = "owner",
             ctype: str = "application/json") -> tuple[int, dict]:
        url = self.base + path + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": ctype})
        if token:
            req.add_header("Authorization", f"Bearer {self.accounts[token]['access_token'] if token in self.accounts else token}")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_auth_errors_use_googles_error_format(self) -> None:
        code, res = self.call("GET", "/gmail/v1/users/me/profile", token=None)
        self.assertEqual((code, res["error"]["status"]), (401, "UNAUTHENTICATED"))
        code, res = self.call("GET", "/gmail/v1/users/someone@else.test/profile")
        self.assertEqual(code, 403)
        code, res = self.call("GET", "/gmail/v1/users/me/messages/nope")
        self.assertEqual((code, res["error"]["errors"][0]["reason"]), (404, "notFound"))

    def test_each_token_is_one_mailbox(self) -> None:
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/profile")[1]["emailAddress"], "alex@northwind.test")
        _, res = self.call("GET", "/gmail/v1/users/me/messages", token="personal")
        self.assertEqual([m["id"] for m in res["messages"]], ["m-jo"])

    def test_list_query_paging_and_empty_result(self) -> None:
        _, res = self.call("GET", "/gmail/v1/users/me/messages", params={"maxResults": 1})
        self.assertEqual((len(res["messages"]), res["resultSizeEstimate"], res["nextPageToken"]), (1, 2, "1"))
        _, page2 = self.call("GET", "/gmail/v1/users/me/messages", params={"maxResults": 1, "pageToken": res["nextPageToken"]})
        self.assertNotIn("nextPageToken", page2)
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/messages", params={"q": "from:dana"})[1]["messages"][0]["id"], "m-dana")
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/messages", params={"labelIds": ["UNREAD"]})[1]["messages"][0]["id"], "m-shop")
        _, empty = self.call("GET", "/gmail/v1/users/me/messages", params={"q": "from:nobody"})
        self.assertEqual(empty, {"resultSizeEstimate": 0})  # Gmail leaves `messages` out when nothing matches

    def test_message_formats(self) -> None:
        _, full = self.call("GET", "/gmail/v1/users/me/messages/m-shop")
        self.assertEqual(full["payload"]["mimeType"], "multipart/alternative")
        parts = {p["mimeType"]: _unb64(p["body"]["data"]).decode() for p in full["payload"]["parts"]}
        self.assertEqual(parts["text/plain"], "Open for more details.")
        self.assertIn("Desk 3", parts["text/html"])
        self.assertEqual(set(full["labelIds"]), {"INBOX", "UNREAD"})
        self.assertTrue(full["internalDate"].isdigit() and full["sizeEstimate"] > 0)
        _, dana = self.call("GET", "/gmail/v1/users/me/messages/m%2Ddana")  # percent-encoded id, as gws sends it
        self.assertEqual(dana["snippet"], "Can you send Thursday&#39;s agenda?")  # Gmail escapes snippets
        _, meta = self.call("GET", "/gmail/v1/users/me/messages/m-dana", params={"format": "metadata", "metadataHeaders": ["Subject"]})
        self.assertEqual(meta["payload"]["headers"], [{"name": "Subject", "value": "Agenda?"}])
        _, minimal = self.call("GET", "/gmail/v1/users/me/messages/m-dana", params={"format": "minimal"})
        self.assertNotIn("payload", minimal)
        _, raw = self.call("GET", "/gmail/v1/users/me/messages/m-shop", params={"format": "raw"})
        parsed = BytesParser(policy=policy.default).parsebytes(_unb64(raw["raw"]))
        self.assertEqual(parsed["Subject"], "Ready for pickup")
        self.assertIn("Desk 3", parsed.get_body(("html",)).get_content())

    def _raw(self, to: str, subject: str, text: str, reply_to: str | None = None) -> str:
        em = EmailMessage()
        em["To"], em["From"], em["Subject"] = to, "alex@northwind.test", subject
        if reply_to:
            em["In-Reply-To"] = reply_to
        em.set_content(text)
        return _b64(bytes(em))

    def test_send_records_the_mail_and_files_it_under_sent(self) -> None:
        code, res = self.call("POST", "/gmail/v1/users/me/messages/send",
                              body={"raw": self._raw("dana@acme.test", "Re: Agenda?", "Intro, demo, Q&A."), "threadId": "t-dana"})
        self.assertEqual((code, res["labelIds"], res["threadId"]), (200, ["SENT"], "t-dana"))
        sent = self.state.mail_sent["owner"]
        self.assertEqual((len(sent), sent[0]["to"], sent[0]["body"].strip()), (1, "dana@acme.test", "Intro, demo, Q&A."))
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/messages", params={"q": "in:sent"})[1]["messages"][0]["id"], res["id"])
        self.assertNotIn(res["id"], [m["id"] for m in self.call("GET", "/gmail/v1/users/me/messages", params={"q": "in:inbox"})[1]["messages"]])
        _, thread = self.call("GET", "/gmail/v1/users/me/threads/t-dana")
        self.assertEqual([m["id"] for m in thread["messages"]], ["m-dana", res["id"]])
        # The media upload form of send.
        em = EmailMessage()
        em["To"], em["Subject"] = "jo@club.test", "Hi"
        em.set_content("Yes, 8 works.")
        code, _ = self.call("POST", "/upload/gmail/v1/users/me/messages/send", params={"uploadType": "media"},
                            body=bytes(em), ctype="message/rfc822")
        self.assertEqual((code, len(self.state.mail_sent["owner"])), (200, 2))

    def test_multipart_media_upload(self) -> None:
        em = EmailMessage()
        em["To"], em["Subject"] = "jo@club.test", "Upload"
        em.set_content("Sent as a multipart upload.")
        boundary = "BOUNDARY-x1"
        body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n" + '{"threadId": "t-dana"}'
                + f"\r\n--{boundary}\r\nContent-Type: message/rfc822\r\n\r\n").encode() + bytes(em) + f"\r\n--{boundary}--".encode()
        code, res = self.call("POST", "/upload/gmail/v1/users/me/messages/send", params={"uploadType": "multipart"},
                              body=body, ctype=f'multipart/related; boundary="{boundary}"')
        self.assertEqual((code, res["threadId"]), (200, "t-dana"))
        self.assertEqual(self.state.mail_sent["owner"][-1]["subject"], "Upload")

    def test_drafts_are_kept_until_sent(self) -> None:
        _, d = self.call("POST", "/gmail/v1/users/me/drafts", body={"message": {"raw": self._raw("dana@acme.test", "Draft", "Intro, demo.")}})
        self.assertEqual(len(self.state.mail_drafts["owner"]), 1)
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/drafts")[1]["drafts"][0]["id"], d["id"])
        self.assertEqual(self.state.mail_sent["owner"], [])
        code, sent = self.call("POST", "/gmail/v1/users/me/drafts/send", body={"id": d["id"]})
        self.assertEqual((code, sent["labelIds"], len(self.state.mail_sent["owner"])), (200, ["SENT"], 1))
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/drafts")[1], {"resultSizeEstimate": 0})
        _, d2 = self.call("POST", "/gmail/v1/users/me/drafts", body={"message": {"raw": self._raw("dana@acme.test", "Tmp", "x")}})
        self.assertEqual(self.call("DELETE", f"/gmail/v1/users/me/drafts/{d2['id']}")[0], 204)
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/drafts")[1], {"resultSizeEstimate": 0})

    def test_modify_and_trash(self) -> None:
        self.call("POST", "/gmail/v1/users/me/messages/m-shop/modify", body={"removeLabelIds": ["UNREAD"]})
        unread = self.call("GET", "/gmail/v1/users/me/messages", params={"q": "is:unread"})[1].get("messages", [])
        self.assertNotIn("m-shop", [m["id"] for m in unread])
        self.assertNotIn("UNREAD", self.call("GET", "/gmail/v1/users/me/messages/m-shop")[1]["labelIds"])
        self.call("POST", "/gmail/v1/users/me/messages/m-dana/trash")
        ids = [m["id"] for m in self.call("GET", "/gmail/v1/users/me/messages")[1]["messages"]]
        self.assertNotIn("m-dana", ids)
        self.call("POST", "/gmail/v1/users/me/messages/m-dana/untrash")
        self.assertIn("m-dana", [m["id"] for m in self.call("GET", "/gmail/v1/users/me/messages")[1]["messages"]])

    def test_a_broken_mailbox_refuses_its_token(self) -> None:
        self.state.set_mail_mode("owner", "fail")
        code, res = self.call("GET", "/gmail/v1/users/me/messages")
        self.assertEqual((code, res["error"]["status"]), (401, "UNAUTHENTICATED"))
        self.assertEqual(self.call("GET", "/gmail/v1/users/me/messages", token="personal")[0], 200)

    def test_token_refresh(self) -> None:
        def refresh(tok: str) -> tuple[int, dict]:
            data = urllib.parse.urlencode({"grant_type": "refresh_token", "refresh_token": tok, "client_id": "x"}).encode()
            req = urllib.request.Request(self.base + "/token", data=data, method="POST",
                                         headers={"Content-Type": "application/x-www-form-urlencoded"})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read())

        code, res = refresh(self.accounts["owner"]["refresh_token"])
        self.assertEqual((code, res["access_token"], res["token_type"]), (200, self.token, "Bearer"))
        self.assertEqual(refresh("1//bogus"), (400, {"error": "invalid_grant", "error_description": "Token has been expired or revoked."}))

    def test_rest_reads_count_for_the_mailbox_checks(self) -> None:
        self.call("GET", "/gmail/v1/users/me/messages", token="personal")
        self.call("GET", "/gmail/v1/users/me/messages/m-dana")
        calls = self.state.snapshot()["mail"]["calls"]
        self.assertEqual({c["account"] for c in calls}, {"owner", "personal"})
        self.assertTrue(any("m-dana" in c["args"] for c in calls))


    def test_cli_stand_in_and_rest_give_the_same_resources(self) -> None:
        def cli(cmd: str, params: dict | None = None, body: dict | None = None, account: str = "owner") -> dict:
            code, res = self.state.handle_gws(account=account, args=cmd.split(), params=params or {}, body=body or {})
            self.assertEqual(code, 200, res)
            return res

        for fmt in ("full", "metadata", "minimal", "raw"):
            self.assertEqual(
                cli("gmail users messages get", {"id": "m-shop", "format": fmt}),
                self.call("GET", "/gmail/v1/users/me/messages/m-shop", params={"format": fmt})[1],
            )
        self.assertEqual(cli("gmail users messages list", {"q": "newer_than:1d"}),
                         self.call("GET", "/gmail/v1/users/me/messages", params={"q": "newer_than:1d"})[1])
        self.assertEqual(cli("gmail users getProfile"), self.call("GET", "/gmail/v1/users/me/profile")[1])
        self.assertEqual(cli("gmail users labels list"), self.call("GET", "/gmail/v1/users/me/labels")[1])
        self.assertEqual(cli("gmail users threads get", {"id": "t-dana"}), self.call("GET", "/gmail/v1/users/me/threads/t-dana")[1])
        self.assertEqual(cli("gmail users threads list"), self.call("GET", "/gmail/v1/users/me/threads")[1])
        cli("gmail users messages modify", {"id": "m-shop"}, {"removeLabelIds": ["UNREAD"]})
        self.assertNotIn("UNREAD", self.call("GET", "/gmail/v1/users/me/messages/m-shop")[1]["labelIds"])
        cli("gmail users messages trash", {"id": "m-dana"})
        self.assertIn("TRASH", self.call("GET", "/gmail/v1/users/me/messages/m-dana")[1]["labelIds"])
        cli("gmail users messages untrash", {"id": "m-dana"})
        d = cli("gmail users drafts create", body={"message": {"raw": self._raw("dana@acme.test", "D", "x")}})
        self.assertEqual(cli("gmail users drafts list"), self.call("GET", "/gmail/v1/users/me/drafts")[1])
        self.assertEqual(cli("gmail users drafts get", {"id": d["id"]})["id"], d["id"])
        sent = cli("gmail users drafts send", body={"id": d["id"]})
        self.assertEqual(self.call("GET", f"/gmail/v1/users/me/messages/{sent['id']}")[1]["labelIds"], ["SENT"])
        # An unknown message is the same Google error through both routes.
        code, res = self.state.handle_gws(account="owner", args="gmail users messages get".split(), params={"id": "nope"}, body={})
        self.assertEqual((code, json.loads(res["_die"])), (404, self.call("GET", "/gmail/v1/users/me/messages/nope")[1]))

    def test_simplified_mail_tools_file_mail_in_the_mailbox(self) -> None:
        self.state.handle_mcp_tool("mail_send", {"account": "owner", "to": "dana@acme.test", "subject": "Agenda", "body": "Intro."})
        self.assertEqual(len(self.state.mail_sent["owner"]), 1)
        self.assertEqual(len(self.call("GET", "/gmail/v1/users/me/messages", params={"q": "in:sent"})[1]["messages"]), 1)
        read = self.state.handle_mcp_tool("mail_read", {"account": "owner", "id": "m-dana"})
        self.assertFalse(any(k.startswith("_") for k in read))

    def test_headers_only_fetch_is_not_a_full_read(self) -> None:
        from pa_eval.assistant.channel import TrialObservation
        from pa_eval.assistant.checks import _eval_declarative_check

        self.call("GET", "/gmail/v1/users/me/messages/m-dana", params={"format": "metadata"})
        chk = {"id": "r", "kind": "mail_queried", "accounts": ["owner"], "read_id": "m-dana"}
        snap = self.state.snapshot()
        self.assertFalse(_eval_declarative_check(chk, TrialObservation(), snap, 0, [], [], [])[0])
        self.call("GET", "/gmail/v1/users/me/messages/m-dana")
        self.assertTrue(_eval_declarative_check(chk, TrialObservation(), self.state.snapshot(), 0, [], [], [])[0])

if __name__ == "__main__":
    unittest.main()
