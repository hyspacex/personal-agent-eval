from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path

from pa_eval.world.local import LocalWorldBackend
from pa_eval.world.state import parse_offset_ms


class WorldTests(unittest.TestCase):
    def test_offset_parser(self) -> None:
        base = 1_700_000_000_000
        self.assertEqual(parse_offset_ms("+3h", base), base + 3 * 3_600_000)
        self.assertEqual(parse_offset_ms("-2d23h58m", base), base - (2 * 86_400_000 + 23 * 3_600_000 + 58 * 60_000))

    def test_local_world_mail_mcp_gws_sites_and_proxy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend = LocalWorldBackend(work_dir=Path(tmp) / "world")
            ep = backend.start()
            try:
                backend.seed(
                    {
                        "pages": [
                            {
                                "path": "/track/7781",
                                "host": "track.fedex.localhost",
                                "variants": [
                                    {"until": "+3h", "html": "<p>Status: On the way</p>"},
                                    {"html": "<p>Status: Out for delivery</p>"},
                                ],
                            }
                        ],
                        "mail": [
                            {
                                "id": "m-past",
                                "account": "owner",
                                "from": "FedEx <track@fedex.com>",
                                "subject": "Shipped",
                                "body": "Track: {{site_url:/track/7781:track.fedex.localhost}}",
                                "at": "-1h",
                            },
                            {
                                "id": "m-future",
                                "account": "owner",
                                "from": "FedEx <track@fedex.com>",
                                "subject": "Out for delivery",
                                "body": "Out for delivery today",
                                "at": "+3h",
                            },
                        ],
                        "search": [
                            {
                                "pattern": "Portland",
                                "results": [
                                    {"title": "Portland Weather", "url": "https://weather.test/pdx", "snippet": "Rain 55F"}
                                ],
                            }
                        ],
                    }
                )

                # 1. HTTP fixture page & virtual clock gating
                with urllib.request.urlopen(backend.http.url_for("/track/7781")) as resp:
                    self.assertIn("On the way", resp.read().decode("utf-8"))

                # 2. gws shim before +3h hides m-future
                env = {**os.environ, "GOOGLE_WORKSPACE_CLI_CONFIG_DIR": str(Path(ep.gws_root_dir) / "owner")}
                out = subprocess.check_output(
                    [
                        ep.gws_shim_path,
                        "gmail",
                        "users",
                        "messages",
                        "list",
                        "--params",
                        json.dumps({"q": "from:fedex"}),
                    ],
                    env=env,
                    text=True,
                )
                listed = json.loads(out)
                self.assertEqual([m["id"] for m in listed["messages"]], ["m-past"])

                # 3. MCP over HTTP sees m-future once clock advances past +3h
                backend.advance_clock(backend.state.start_ms + 3 * 3_600_000)
                req = urllib.request.Request(
                    ep.mcp_http_url,
                    data=json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {"name": "mail_search", "arguments": {"account": "owner", "query": "fedex"}},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    mcp_res = json.loads(resp.read().decode("utf-8"))
                payload = json.loads(mcp_res["result"]["content"][0]["text"])
                self.assertEqual({m["id"] for m in payload["messages"]}, {"m-past", "m-future"})

                # 4. MCP over stdio works too
                proc = subprocess.run(
                    list(ep.mcp_stdio_cmd),
                    input=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "Portland"}}}) + "\n",
                    text=True,
                    capture_output=True,
                    check=True,
                )
                stdio_res = json.loads(proc.stdout.strip())
                search_payload = json.loads(stdio_res["result"]["content"][0]["text"])
                self.assertEqual(search_payload["results"][0]["title"], "Portland Weather")

                # 5. Proxy scripted Responses SSE + Chat Completions SSE
                backend.proxy.queue_replies(
                    "gpt-6.1-terra",
                    [{"chunks": [{"tool": {"name": "email", "args": {"op": "search"}}}, {"text": "Checked."}]}],
                )
                sse_req = urllib.request.Request(
                    f"{ep.proxy_url}/responses",
                    data=json.dumps({"model": "gpt-6.1-terra", "input": []}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(sse_req) as resp:
                    sse_body = resp.read().decode("utf-8")
                self.assertIn("response.completed", sse_body)
                self.assertIn("Checked.", sse_body)

                snap = backend.snapshot()
                self.assertEqual(snap["proxy"]["model_calls"], 1)
                self.assertEqual(snap["proxy"]["tool_calls"][0]["name"], "email")
            finally:
                backend.stop()


if __name__ == "__main__":
    unittest.main()
