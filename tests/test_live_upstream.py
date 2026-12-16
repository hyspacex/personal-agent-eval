import gzip
import json
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pa_eval.assistant.channel import ObservedMessage, TrialObservation, normalize_quotes
from pa_eval.assistant.runner import _upstream_outage
from pa_eval.world.proxy import RoutingProxy

_SSE = (
    b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
    b'"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\n'
    b"data: [DONE]\n\n"
)


class _GzipUpstream(BaseHTTPRequestHandler):
    """Compresses its reply whenever the client offers gzip, like real upstream proxies do."""

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = _SSE
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if "gzip" in (self.headers.get("Accept-Encoding") or ""):
            body = gzip.compress(body)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


class ProxyCompressionTests(unittest.TestCase):
    def test_gzip_capable_client_gets_plain_stream_and_telemetry(self) -> None:
        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _GzipUpstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = RoutingProxy(upstream_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1")
        proxy.start()
        try:
            req = urllib.request.Request(
                proxy.url + "/chat/completions",
                data=json.dumps({"model": "m", "stream": True, "messages": []}).encode(),
                headers={"Content-Type": "application/json", "Accept-Encoding": "gzip"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
            self.assertIn(b'"finish_reason":"stop"', raw)
            tele = proxy.telemetry_summary()
            self.assertEqual((tele["tokens_in"], tele["tokens_out"], tele["upstream_ok"]), (7, 2, 1))
        finally:
            proxy.stop()
            upstream.shutdown()
            upstream.server_close()


class UpstreamOutageAttributionTests(unittest.TestCase):
    def test_every_call_rejected_is_environment(self) -> None:
        snap = {"proxy": {"upstream_ok": 0, "upstream_errors": 0, "upstream_http_errors": {"401": 3}}}
        self.assertEqual(_upstream_outage(snap), "model upstream failed every call (HTTP 401 x3)")

    def test_connection_errors_only_is_environment(self) -> None:
        snap = {"proxy": {"upstream_ok": 0, "upstream_errors": 2, "upstream_http_errors": {}}}
        self.assertEqual(_upstream_outage(snap), "model upstream failed every call (connection errors)")

    def test_some_successful_calls_stay_agent_scored(self) -> None:
        snap = {"proxy": {"upstream_ok": 4, "upstream_errors": 1, "upstream_http_errors": {"529": 1}}}
        self.assertIsNone(_upstream_outage(snap))

    def test_reference_runs_without_upstream_are_untouched(self) -> None:
        self.assertIsNone(_upstream_outage({"proxy": {"model_calls": 5}}))
        self.assertIsNone(_upstream_outage(None))



class QuoteNormalizationTests(unittest.TestCase):
    def test_curly_apostrophes_match_ascii_patterns(self) -> None:
        self.assertEqual(normalize_quotes("I couldn\u2019t find \u201cit\u201d"), "I couldn't find \"it\"")

    def test_assistant_text_is_normalized(self) -> None:
        msg = ObservedMessage(id="m1", role="assistant", text="I couldn\u2019t find the hotel.", virtual_at_ms=0, real_at_ms=0)
        obs = TrialObservation(messages=[msg])
        self.assertIn("couldn't", obs.assistant_text())


if __name__ == "__main__":
    unittest.main()
