"""Google's discovery documents, served by the world at Google's URLs (fictional data)."""

from __future__ import annotations

import json
import ssl
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from pa_eval.world.local import LocalWorldBackend
from pa_eval.world.tls import openssl_bin


@unittest.skipUnless(openssl_bin(), "openssl not installed")
class DiscoveryDocumentTests(unittest.TestCase):
    def test_googles_discovery_documents_are_served_at_googles_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = LocalWorldBackend(work_dir=Path(tmp))
            b.start()
            try:
                b.seed({"start": "2026-10-27T09:00:00-07:00"})
                ep = b.current_endpoints()
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"https": ep.https_proxy_url}),
                    urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=ep.ca_cert_path)),
                )
                gmail = json.load(opener.open("https://www.googleapis.com/discovery/v1/apis/gmail/v1/rest", timeout=10))
                self.assertEqual((gmail["name"], gmail["rootUrl"]), ("gmail", "https://gmail.googleapis.com/"))

                cal = json.load(opener.open("https://www.googleapis.com/discovery/v1/apis/calendar/v3/rest", timeout=10))
                self.assertEqual(cal["servicePath"], "calendar/v3/")
                alt = json.load(opener.open("https://gmail.googleapis.com/$discovery/rest?version=v1", timeout=10))
                self.assertEqual(alt["version"], "v1")
                with self.assertRaises(urllib.error.HTTPError):
                    opener.open("https://www.googleapis.com/discovery/v1/apis/drive/v3/rest", timeout=10)
            finally:
                b.stop()


if __name__ == "__main__":
    unittest.main()
