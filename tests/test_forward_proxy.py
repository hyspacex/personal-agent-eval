"""The world's forward proxy and real-looking host names (fictional data)."""

from __future__ import annotations

import ssl
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from localhost_dns import localhost_subdomains_resolve

from pa_eval.world.local import LocalWorldBackend
from pa_eval.world.tls import openssl_bin

WORLD = {
    "start": "2026-11-28T10:00:00-08:00",
    "pages": [
        {"path": "/item", "host": "shop.fixture.test", "html": "<p>Blue mug, $18</p>"},
        {"path": "/old", "host": "legacy.fixture.localhost", "html": "<p>Old page</p>"},
    ],
}


@unittest.skipUnless(openssl_bin(), "openssl not installed")
class ForwardProxyTests(unittest.TestCase):
    def world(self, real_names: bool) -> LocalWorldBackend:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        backend = LocalWorldBackend(work_dir=Path(tmp.name), real_host_names=real_names)
        backend.start()
        self.addCleanup(backend.stop)
        backend.seed(WORLD)
        return backend

    def opener(self, backend: LocalWorldBackend) -> urllib.request.OpenerDirector:
        ep = backend.current_endpoints()
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": ep.https_proxy_url, "https": ep.https_proxy_url}),
            urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=ep.ca_cert_path)),
        )

    def test_real_names_reach_the_world_through_the_proxy_on_the_standard_port(self) -> None:
        backend = self.world(real_names=True)
        self.assertEqual(backend.expand_text("{{site_url:/item:shop.fixture.test}}"), "https://shop.fixture.test/item")
        body = self.opener(backend).open("https://shop.fixture.test/item", timeout=10).read().decode()
        self.assertIn("Blue mug", body)
        hit = backend.state.site_hits[-1]
        self.assertEqual((hit["host"], hit["path"]), ("shop.fixture.test", "/item"))
        # Google's API hosts are world hosts too: only through the proxy, never by changing DNS.
        token = backend.current_endpoints().google_accounts[0]["access_token"]
        req = urllib.request.Request("https://gmail.googleapis.com/gmail/v1/users/me/profile",
                                     headers={"Authorization": f"Bearer {token}"})
        self.assertIn("emailAddress", self.opener(backend).open(req, timeout=10).read().decode())

    def test_everything_else_is_refused_and_logged(self) -> None:
        backend = self.world(real_names=True)
        for url in ("https://example.com/", "http://example.com/", "https://shop.fixture.test:8443/item"):
            with self.assertRaises(urllib.error.URLError, msg=url):
                self.opener(backend).open(url, timeout=10)
        refused = [s for s in backend.state.tool_spans if s.get("name") == "proxy_refused"]
        self.assertEqual(len(refused), 3)

    def test_agents_without_proxy_support_get_localhost_aliases(self) -> None:
        backend = self.world(real_names=False)
        ep = backend.current_endpoints()
        url = backend.expand_text("{{site_url:/item:shop.fixture.test}}")
        self.assertEqual(url, f"https://shop.fixture.test.localhost:{ep.https_port}/item")
        self.assertIn(f"shop.fixture.test.localhost:{ep.https_port}", ep.site_hosts)
        ctx = ssl.create_default_context(cafile=ep.ca_cert_path)
        with localhost_subdomains_resolve():
            body = urllib.request.urlopen(url, context=ctx, timeout=10).read()
        self.assertIn(b"Blue mug", body)
        self.assertEqual(backend.state.site_hits[-1]["host"], "shop.fixture.test")  # logged under its real name
        # A scenario that still uses a .localhost name is unchanged.
        self.assertEqual(backend.expand_text("{{site_url:/old:legacy.fixture.localhost}}"),
                         f"https://legacy.fixture.localhost:{ep.https_port}/old")


if __name__ == "__main__":
    unittest.main()
