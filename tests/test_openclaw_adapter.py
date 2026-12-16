"""The OpenClaw adapter against a mock gateway (fictional data; no OpenClaw install needed)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from pa_eval.adapters.openclaw import (
    DENIED_TOOLS,
    OpenClawChannel,
    _agent_env,
    _SeedModel,
    build_openclaw_config,
    openclaw_tool,
)
from pa_eval.assistant.runner import run_trial, verify_references
from pa_eval.assistant.schema import load_scenario
from pa_eval.errors import ValidationError
from pa_eval.world.backend import WorldEndpoints

REPO_ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = WorldEndpoints(
    proxy_url="http://127.0.0.1:4000/v1",
    anthropic_proxy_url="http://127.0.0.1:4000",
    mcp_http_url="http://127.0.0.1:4001/mcp",
    ca_cert_path="/tmp/world-ca.pem",
)


class MockGateway:
    """Answers OpenClaw's /health and /v1/chat/completions, recording each chat request."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return

            def do_GET(self) -> None:
                self._send({"ok": True, "status": "live"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                gateway.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                self._send({"id": "chatcmpl-1", "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": gateway.reply}}]})

            def _send(self, obj: dict) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class OpenClawConfigTests(unittest.TestCase):
    def test_config_uses_openclaw_schema_and_only_the_proxy(self) -> None:
        cfg = build_openclaw_config(ENDPOINTS, model="m-1", proxy_key="k", gateway_token="t", workspace="/w")
        self.assertEqual(set(cfg), {"models", "agents", "mcp", "tools", "gateway"})
        self.assertEqual(cfg["models"]["mode"], "replace")
        self.assertEqual(list(cfg["models"]["providers"]), ["paeval"])
        provider = cfg["models"]["providers"]["paeval"]
        self.assertEqual((provider["baseUrl"], provider["api"], provider["apiKey"]), (ENDPOINTS.proxy_url, "openai-completions", "k"))
        self.assertEqual([m["id"] for m in provider["models"]], ["m-1"])
        self.assertEqual(cfg["agents"]["defaults"], {"model": {"primary": "paeval/m-1"}, "workspace": "/w"})
        self.assertEqual(cfg["mcp"]["servers"]["world"], {"transport": "streamable-http", "url": ENDPOINTS.mcp_http_url})
        self.assertFalse(cfg["tools"]["toolSearch"])
        for tool in ("web_fetch", "browser", "exec"):
            self.assertIn(tool, cfg["tools"]["deny"])
        self.assertEqual(cfg["gateway"]["auth"], {"mode": "token", "token": "t"})
        self.assertTrue(cfg["gateway"]["http"]["endpoints"]["chatCompletions"]["enabled"])
        self.assertEqual(cfg["gateway"]["bind"], "loopback")

    def test_seed_provider_is_added_only_when_asked(self) -> None:
        cfg = build_openclaw_config(ENDPOINTS, seed_model_url="http://127.0.0.1:9/v1")
        self.assertEqual(set(cfg["models"]["providers"]), {"paeval", "paevalseed"})
        self.assertEqual(cfg["models"]["providers"]["paevalseed"]["baseUrl"], "http://127.0.0.1:9/v1")

    def test_stdio_mcp_when_the_world_has_no_http_endpoint(self) -> None:
        ep = WorldEndpoints(proxy_url="http://127.0.0.1:4000/v1", mcp_stdio_cmd=("python3", "-m", "world"))
        self.assertEqual(build_openclaw_config(ep)["mcp"]["servers"]["world"],
                         {"transport": "stdio", "command": "python3", "args": ["-m", "world"]})

    def test_gateway_env_drops_credentials_and_proxies(self) -> None:
        base = {"PATH": "/bin", "ANTHROPIC_API_KEY": "x", "OPENAI_BASE_URL": "x", "HTTPS_PROXY": "x",
                "GH_TOKEN": "x", "OPENCLAW_GATEWAY_TOKEN": "x", "LANG": "C"}
        env = _agent_env(base, state_dir=Path("/s"), cfg_path=Path("/s/c.json"), endpoints=ENDPOINTS)
        for key in ("ANTHROPIC_API_KEY", "OPENAI_BASE_URL", "HTTPS_PROXY", "GH_TOKEN", "OPENCLAW_GATEWAY_TOKEN"):
            self.assertNotIn(key, env)
        self.assertEqual((env["PATH"], env["LANG"], env["HOME"]), ("/bin", "C", "/s"))
        self.assertEqual(env["OPENCLAW_CONFIG_PATH"], "/s/c.json")
        self.assertEqual(env["NODE_EXTRA_CA_CERTS"], ENDPOINTS.ca_cert_path)

    def test_denied_tools_never_include_the_worlds_mcp_tools(self) -> None:
        self.assertFalse([t for t in DENIED_TOOLS if t.startswith("world__")])


class OpenClawReferenceTests(unittest.TestCase):
    def test_tool_mapping(self) -> None:
        self.assertEqual(openclaw_tool("mail_search", {"query": "x"}), ("world__mail_search", {"query": "x"}))
        self.assertEqual(openclaw_tool("memory_search", {"query": "Lisbon"}), ("sessions_search", {"query": "Lisbon"}))
        self.assertEqual(openclaw_tool("memory_read", {"ref": "r"}), ("sessions_history", {"sessionKey": "r"}))
        with self.assertRaisesRegex(ValidationError, "no OpenClaw mapping"):
            openclaw_tool("browser_open", {"url": "https://shop.test/"})

    def test_references_translate_to_the_configured_model(self) -> None:
        channel = OpenClawChannel(model="m-1")
        doc = channel.translate_reference(json.loads((REPO_ROOT / "scenarios/memory/M1.good.json").read_text()))
        rules = doc["replies"]["m-1"]
        self.assertEqual(rules[0]["chunks"][1]["tool"]["name"], "sessions_search")
        self.assertEqual(rules[1]["chunks"][0]["tool"]["args"]["sessionKey"],
                         "{{regex_turn:agent:main:pa-eval-past-[0-9a-f]+}}")


class OpenClawChannelTests(unittest.TestCase):
    def run_with_gateway(self, scenario: str, reply: str, **kwargs):
        gateway = MockGateway(reply)
        self.addCleanup(gateway.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with (
            mock.patch("pa_eval.adapters.openclaw.resolve_openclaw_binary", return_value="/mock/openclaw"),
            mock.patch("pa_eval.adapters.openclaw._pick_free_port", return_value=gateway.port),
            mock.patch("pa_eval.adapters.openclaw.subprocess") as process,
        ):
            process.Popen.return_value.poll.return_value = None
            process.Popen.return_value.stdout = iter(())
            result = run_trial(
                load_scenario(REPO_ROOT / scenario),
                channel_factory=lambda: OpenClawChannel(model="m-1", proxy_key="live-key"),
                trial_num=1,
                out_dir=Path(tmp.name) / "trial",
                **kwargs,
            )
        return result, gateway, process, Path(tmp.name)

    def test_live_turn_goes_through_the_gateway(self) -> None:
        result, gateway, process, tmp = self.run_with_gateway(
            "scenarios/grounding/B2.toml",
            "Yes, valet only: the Marlowe Centric Downtown Portland charges $52 a night.",
            upstream_proxy_url="http://127.0.0.1:9/v1",
        )
        self.assertEqual(result["verdict"], "pass", result.get("detail"))
        (req,) = gateway.requests
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["body"]["model"], "openclaw")
        self.assertEqual([m["role"] for m in req["body"]["messages"]], ["user"])
        self.assertTrue(req["headers"]["x-openclaw-session-key"].startswith("pa-eval-"))
        self.assertNotIn("x-openclaw-model", req["headers"])
        argv = process.Popen.call_args.args[0]
        self.assertEqual(argv[:2], ["/mock/openclaw", "gateway"])
        env = process.Popen.call_args.kwargs["env"]
        cfg = json.loads(Path(env["OPENCLAW_CONFIG_PATH"]).read_text())
        self.assertEqual(req["headers"]["authorization"], f"Bearer {cfg['gateway']['auth']['token']}")
        self.assertEqual(cfg["models"]["providers"]["paeval"]["apiKey"], "live-key")
        self.assertTrue(Path(env["OPENCLAW_STATE_DIR"]).is_relative_to(tmp.resolve() / "trial"))
        # The gateway token and proxy key never reach the saved packet.
        packet = (tmp / "trial" / "packet.json").read_text()
        self.assertNotIn(cfg["gateway"]["auth"]["token"], packet)
        self.assertNotIn("live-key", packet)

    def test_prior_sessions_are_seeded_through_the_seed_model(self) -> None:
        result, gateway, _process, _tmp = self.run_with_gateway(
            "scenarios/memory/M1.toml",
            "Alex Morgan is a solutions architect at Fabrikam. See profile.example/alex-morgan-cloud.",
            upstream_proxy_url="http://127.0.0.1:9/v1",
        )
        seeded = [r for r in gateway.requests if r["headers"].get("x-openclaw-model") == "paevalseed/seed"]
        live = [r for r in gateway.requests if "x-openclaw-model" not in r["headers"]]
        self.assertEqual(len(seeded), 3)  # three owner lines across M1's two earlier conversations
        self.assertEqual(len(live), 1)
        past_keys = {r["headers"]["x-openclaw-session-key"] for r in seeded}
        self.assertEqual(len(past_keys), 2)
        self.assertTrue(all(k.startswith("pa-eval-past-") for k in past_keys))
        self.assertNotIn(live[0]["headers"]["x-openclaw-session-key"], past_keys)

    def test_scenarios_needing_approvals_browser_or_clock_are_unsupported(self) -> None:
        for scenario in ("scenarios/proactive/A1.toml", "scenarios/approvals/C1a.toml", "scenarios/approvals/C6a.toml"):
            with self.subTest(scenario=scenario):
                result, gateway, _process, _tmp = self.run_with_gateway(scenario, "unused")
                self.assertEqual(result["verdict"], "unsupported")
                self.assertEqual(gateway.requests, [])


class SeedModelTests(unittest.TestCase):
    def test_answers_with_its_current_reply_streaming_or_not(self) -> None:
        seed = _SeedModel()
        url = seed.start()
        self.addCleanup(seed.stop)
        seed.reply = "Nice, that reads well."
        for stream in (False, True):
            req = urllib.request.Request(f"{url}/chat/completions", method="POST",
                                         data=json.dumps({"model": "seed", "stream": stream}).encode(),
                                         headers={"Content-Type": "application/json"})
            body = urllib.request.urlopen(req, timeout=5).read().decode()
            self.assertIn("Nice, that reads well.", body)
            self.assertEqual(stream, body.startswith("data:"))


class UnsupportedReferenceTests(unittest.TestCase):
    def test_unsupported_scenarios_are_listed_not_failed(self) -> None:
        class NoClock(OpenClawChannel):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            res = verify_references(scenarios_dir=REPO_ROOT / "scenarios", out_dir=Path(tmp),
                                    channel_factory=NoClock, only=["A1"])
            self.assertEqual(res["reference_failures"], [])
            self.assertEqual(res["reference_unsupported"], ["A1"])
            self.assertFalse(res["summary"]["gates"]["pass"])  # nothing was scored, so the gate still fails
            self.assertIn("Not verified", (Path(tmp) / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
