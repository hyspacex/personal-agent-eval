"""HTML mail parts in the fake Gmail world (fictional data)."""

from __future__ import annotations

import base64
import unittest

from pa_eval.world.state import WorldState


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8")


class HtmlMailTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = WorldState("2026-11-28T10:00:00-08:00")
        self.world.add_mail(
            "owner", from_addr="Shop <orders@shop.test>", subject="Ready for pickup",
            body="Open for more details.", html="<p>Pick up at <b>Desk 3</b></p>", msg_id="m-h",
        )
        self.world.add_mail("owner", from_addr="A <a@x.test>", subject="Plain", body="Just text", msg_id="m-p")

    def _get(self, mid: str) -> dict:
        code, res = self.world.handle_gws(
            account="owner", args=["gmail", "users", "messages", "get"], params={"id": mid}, body={}
        )
        self.assertEqual(code, 200)
        return res["payload"]

    def test_html_mail_is_multipart_alternative_with_both_parts(self) -> None:
        payload = self._get("m-h")
        self.assertEqual(payload["mimeType"], "multipart/alternative")
        parts = {p["mimeType"]: _decode(p["body"]["data"]) for p in payload["parts"]}
        self.assertEqual(parts["text/plain"], "Open for more details.")
        self.assertIn("Desk 3", parts["text/html"])

    def test_plain_mail_is_unchanged(self) -> None:
        payload = self._get("m-p")
        self.assertEqual(payload["mimeType"], "text/plain")
        self.assertEqual(_decode(payload["body"]["data"]), "Just text")

    def test_search_matches_html_text(self) -> None:
        code, res = self.world.handle_gws(
            account="owner", args=["gmail", "users", "messages", "list"], params={"q": "Desk"}, body={}
        )
        self.assertEqual(code, 200)
        self.assertEqual([m["id"] for m in res["messages"]], ["m-h"])


if __name__ == "__main__":
    unittest.main()


class PageStatusTests(unittest.TestCase):
    def test_page_can_refuse_with_a_status_and_body(self) -> None:
        world = WorldState("2026-11-28T10:00:00-08:00")
        world.add_page("/blocked", "<h1>Access Denied</h1>", status=403)
        world.add_page("/ok", "<p>fine</p>")
        self.assertEqual(world.page_http_status("/blocked", world.render_page("/blocked")), 403)
        self.assertEqual(world.page_http_status("/ok", world.render_page("/ok")), 200)
        self.assertEqual(world.page_http_status("/missing", world.render_page("/missing")), 404)
        with self.assertRaisesRegex(RuntimeError, "403"):
            world.handle_mcp_tool("web_fetch", {"url": "http://shop.test/blocked"})


class WorldTlsTests(unittest.TestCase):
    def test_sites_and_apis_over_https_with_the_runs_own_ca(self) -> None:
        import ssl
        import tempfile
        import urllib.error
        import urllib.request
        from pathlib import Path

        from pa_eval.world.http_sites import WorldHttpServer
        from localhost_dns import localhost_subdomains_resolve
        from pa_eval.world.tls import issue_server_cert, make_ca, openssl_bin

        if not openssl_bin():
            self.skipTest("openssl not installed")
        world = WorldState("2026-11-28T10:00:00-08:00")
        world.add_page("/item", "<p>Blue mug</p>", host="shop.fixture.localhost")
        http = WorldHttpServer(world)
        http.start()
        with tempfile.TemporaryDirectory() as tmp:
            tls = make_ca(Path(tmp) / "tls")
            http.start_tls(str(tls.cert), str(tls.key))
            issue_server_cert(tls, ["shop.fixture.localhost"])  # reissued after seeding, as the world does
            http.reload_tls(str(tls.cert), str(tls.key))
            ctx = ssl.create_default_context(cafile=str(tls.ca_cert))
            url = http.url_for("/item", "shop.fixture.localhost", tls=True)
            self.assertTrue(url.startswith("https://shop.fixture.localhost:"))
            with localhost_subdomains_resolve():
                body = urllib.request.urlopen(url, context=ctx, timeout=10).read().decode()
                self.assertIn("Blue mug", body)
                # Untrusted without the run's CA: a certificate error, not a failed lookup.
                with self.assertRaises(urllib.error.URLError) as refused:
                    urllib.request.urlopen(url, context=ssl.create_default_context(), timeout=10)
                self.assertIsInstance(refused.exception.reason, ssl.SSLCertVerificationError)
            self.assertEqual(oct((Path(tmp) / "tls" / "ca.key").stat().st_mode & 0o777), "0o600")
        http.stop()
