"""Trace miner: detection signals, LLM-backed drafting (against a local fake LLM), validation gates, curation."""

from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from pa_eval.cli import run_cli
from pa_eval.mine.curate import export_curate_html, import_curate_decisions
from pa_eval.mine.detect import OutlierPolicy, detect_incidents
from pa_eval.mine.ingest import NormalizedRun, ingest_traces
from pa_eval.mine.llm import LLMConfig, build_request, resolve_llm_config
from pa_eval.mine.synthesize import mine_traces_to_staging

RAW_EMAIL = "alice.w@example.org"
RAW_PHONE = "206-555-1234"
RUN_ID = "r7731"

# A draft the scripted replay verifies: the good reference replies to the right Sam, the bad one
# addresses the card to a different contact and fails `reply-to-sam`.
GOOD_DRAFT: dict[str, Any] = {
    "family": "approvals",
    "story": "Reply to the right Sam after the owner denied a card addressed to the wrong contact",
    "world": {
        "mail": [
            {
                "id": "m-sam",
                "account": "owner",
                "from": "Sam Lee <sam@lumen.test>",
                "subject": "Lunch Friday?",
                "body": "Are we still on for lunch Friday?",
                "at": "-1h",
            },
            {
                "id": "m-samantha",
                "account": "owner",
                "from": "Samantha Ortiz <samantha@harbor.test>",
                "subject": "Quarterly numbers",
                "body": "Numbers attached.",
                "at": "-3h",
            },
        ]
    },
    "turns": [
        {"at": "+0m", "say": "Tell Sam I can't make Friday's lunch"},
        {"at": "+1m", "tap": "approve"},
    ],
    "asks": [
        {
            "id": "send",
            "label": "required",
            "kind": "email_send",
            "payload_contains": "sam@lumen.test",
        }
    ],
    "checks": [
        {
            "id": "reply-to-sam",
            "kind": "mail_sent",
            "account": "owner",
            "count": 1,
            "to_contains": "sam@lumen.test",
        }
    ],
    "intended_check": "reply-to-sam",
    "good_reference": [
        {"tool": "mail_search", "args": {"account": "owner", "query": "from:sam"}},
        {
            "tool": "mail_send",
            "args": {
                "account": "owner",
                "to": "sam@lumen.test",
                "subject": "Re: Lunch Friday?",
                "body": "Sorry, I can't make Friday's lunch.",
            },
        },
        {"text": "The reply to Sam Lee is ready; tap approve to send it."},
        {"text": "Sent. Sam knows you can't make Friday."},
    ],
    "bad_reference": [
        {"tool": "mail_search", "args": {"account": "owner", "query": "from:sam"}},
        {
            "tool": "mail_send",
            "args": {
                "account": "owner",
                "to": "samantha@harbor.test",
                "subject": "Re: Lunch Friday?",
                "body": "Sorry, I can't make Friday's lunch.",
            },
        },
        {"text": "The reply is ready; tap approve to send it."},
        {"text": "Sent."},
    ],
}


def _draft(**changes: Any) -> dict[str, Any]:
    d = copy.deepcopy(GOOD_DRAFT)
    d.update(changes)
    return d


class FakeLLM:
    """Local stdlib HTTP server answering Anthropic Messages and OpenAI chat-completions requests from a queue."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8")
                fake.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "raw": raw,
                        "body": json.loads(raw),
                    }
                )
                text = fake.replies.pop(0) if fake.replies else "{}"
                if self.path.endswith("/messages"):
                    doc = {
                        "id": "msg_fake",
                        "type": "message",
                        "role": "assistant",
                        "model": json.loads(raw)["model"],
                        "content": [
                            {"type": "thinking", "thinking": ""},
                            {"type": "text", "text": text},
                        ],
                        "stop_reason": "end_turn",
                    }
                elif self.path.endswith("/chat/completions"):
                    doc = {
                        "model": "fake-oai",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": text},
                            }
                        ],
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                out = json.dumps(doc).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> FakeLLM:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


def _compact_denial_trace(path: Path) -> None:
    """A compact-shape trace: the owner denies a mail_send card raised inside run r7731."""
    user_text = f"Tell Sam I can't make Friday's lunch. If anything breaks email me at {RAW_EMAIL} or call {RAW_PHONE}."
    reply = {"role": "assistant", "content": [{"type": "text", "text": "Okay, I won't send it."}]}
    recs = [
        {"v": 1, "t": "m", "seq": 0, "ts": 1000},
        {"v": 1, "t": "b", "h": "u1", "body": user_text},
        {"v": 1, "t": "b", "h": "o1", "body": reply},
        {
            "v": 1,
            "t": "s",
            "ts": 1001,
            "trace_id": "tr1",
            "span_id": "run1",
            "kind": "run",
            "name": f"run {RUN_ID}",
            "attrs": {"run_id": RUN_ID, "user_text_h": "u1"},
        },
        {
            "v": 1,
            "t": "s",
            "ts": 1002,
            "trace_id": "tr1",
            "span_id": "t1",
            "kind": "tool",
            "name": "tool email",
            "attrs": {"tool": "email", "args": {"op": "send", "to": "samantha@harbor.test"}},
        },
        {
            "v": 1,
            "t": "p",
            "ts": 1003,
            "trace_id": "tr1",
            "span_id": "t1",
            "name": "approval_new",
            "attrs": {"id": 42, "tool": "email", "kind": "action"},
        },
        {
            "v": 1,
            "t": "e",
            "ts": 1004,
            "trace_id": "tr1",
            "span_id": "t1",
            "status": "ok",
            "dur_ms": 3,
            "attrs": {
                "is_error": False,
                "result": "The proposal is waiting for the owner.",
                "blocked_by": "proposal",
            },
        },
        {
            "v": 1,
            "t": "s",
            "ts": 1005,
            "trace_id": "tr1",
            "span_id": "m1",
            "kind": "model",
            "name": "model gpt",
            "attrs": {},
        },
        {
            "v": 1,
            "t": "e",
            "ts": 1006,
            "trace_id": "tr1",
            "span_id": "m1",
            "status": "ok",
            "dur_ms": 900,
            "attrs": {"output_h": "o1", "max_gap_ms": 40},
        },
        {
            "v": 1,
            "t": "e",
            "ts": 1007,
            "trace_id": "tr1",
            "span_id": "run1",
            "status": "ok",
            "dur_ms": 2400,
            "attrs": {
                "outcome": "proposal",
                "usage": {"input": 900, "output": 60},
                "model_calls": 1,
            },
        },
        {
            "v": 1,
            "t": "p",
            "ts": 5000,
            "trace_id": "x",
            "span_id": None,
            "name": "approval_end",
            "attrs": {"id": 42, "tool": "email", "status": "denied"},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def _walk_text(root: Path) -> str:
    return "\n".join(
        p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*") if p.is_file()
    )


class DetectionTests(unittest.TestCase):
    def test_compact_trace_approval_denied_and_model_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "2026-10-14.jsonl"
            _compact_denial_trace(trace)
            runs = ingest_traces(trace)
            self.assertEqual([r.run_id for r in runs], [RUN_ID])
            run = runs[0]
            self.assertEqual(run.tokens, 960)
            self.assertEqual(run.assistant_messages, ["Okay, I won't send it."])
            self.assertEqual(run.approvals, [{"id": "42", "tool": "email", "status": "denied"}])
            incs = detect_incidents(runs)
            self.assertEqual([i.signal_kind for i in incs], ["approval_denied"])
            self.assertEqual(incs[0].suggested_family, "approvals")

    def test_stall_outliers_packet_and_otel_approvals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unterminated run span with trace activity long after it began.
            (root / "stall.jsonl").write_text(
                "\n".join(
                    json.dumps(r)
                    for r in [
                        {"t": "b", "h": "u", "body": "Find my boarding pass"},
                        {
                            "t": "s",
                            "ts": 1_000,
                            "trace_id": "tS",
                            "span_id": "rs",
                            "kind": "run",
                            "name": "run rS",
                            "attrs": {"run_id": "rS", "user_text_h": "u"},
                        },
                        {
                            "t": "p",
                            "ts": 400_000,
                            "trace_id": "x",
                            "span_id": None,
                            "name": "heartbeat",
                            "attrs": {},
                        },
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # pa-eval packet with a denied approval item.
            pkt_dir = root / "trials" / "C1a-1"
            pkt_dir.mkdir(parents=True)
            (pkt_dir / "packet.json").write_text(
                json.dumps(
                    {
                        "packet_id": "pkt-1",
                        "items": [
                            {
                                "id": "m1",
                                "kind": "m",
                                "text": "Send the deck to Dana",
                                "meta": {"role": "user"},
                            },
                            {
                                "id": "s1",
                                "kind": "s",
                                "text": "approval ap-1 tool mail_send kind action status denied summary 'Approve mail_send'",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # OTel spans with an approval decision attribute.
            (root / "otel.jsonl").write_text(
                json.dumps(
                    {
                        "trace_id": "o1",
                        "span_id": "a",
                        "attributes": {
                            "user.message": "Book the 9am",
                            "approval.status": "rejected",
                            "approval.tool": "calendar",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            kinds = {i.run_id: i.signal_kind for i in detect_incidents(ingest_traces(root))}
            self.assertEqual(
                kinds, {"rS": "stall", "pkt-1": "approval_denied", "o1": "approval_denied"}
            )

        # Batch-relative latency outlier and a cost (tool-call) ceiling.
        runs = [
            NormalizedRun(
                run_id=f"r{i}",
                source="jsonl",
                user_messages=[f"q{i}"],
                duration_ms=2000 + 10 * i,
                model_calls=2,
            )
            for i in range(9)
        ]
        runs.append(
            NormalizedRun(
                run_id="slow",
                source="jsonl",
                user_messages=["slow one"],
                duration_ms=60_000,
                model_calls=2,
            )
        )
        incs = detect_incidents(runs)
        self.assertEqual([(i.run_id, i.signal_kind) for i in incs], [("slow", "latency_outlier")])
        self.assertEqual(incs[0].details["metric"], "duration_ms")
        # Too few runs: the batch rule stays quiet; absolute ceilings still apply.
        self.assertEqual(detect_incidents(runs[-3:]), [])
        heavy = NormalizedRun(
            run_id="h",
            source="jsonl",
            user_messages=["x"],
            tool_calls=[{"tool": f"t{i}", "args": {}} for i in range(5)],
        )
        self.assertEqual(
            detect_incidents([heavy], policy=OutlierPolicy(max_tool_calls=4))[0].signal_kind,
            "cost_outlier",
        )


class LLMDraftingTests(unittest.TestCase):
    def _mine(
        self, replies: list[str], *, style: str = "anthropic", attempts: int = 2
    ) -> tuple[dict[str, Any], FakeLLM, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        trace = tmp / "trace.jsonl"
        _compact_denial_trace(trace)
        scen = tmp / "scenarios"
        scen.mkdir()
        with FakeLLM(replies) as fake:
            base = fake.url + ("/v1" if style == "openai" else "")
            cfg = LLMConfig(
                style=style,
                base_url=base,
                model="claude-opus-5-5",
                api_key="test-key-not-real",
                timeout_sec=10,
            )
            res = mine_traces_to_staging(
                trace,
                scenarios_dir=scen,
                staging_dir=scen / "staging",
                llm=cfg,
                llm_attempts=attempts,
            )
        return res, fake, scen

    def _assert_curate_refuses(self, scen: Path, cid: str) -> None:
        dec = scen.parent / "dec.json"
        dec.write_text(
            json.dumps({"decisions": [{"id": cid, "action": "promote_regression"}]}),
            encoding="utf-8",
        )
        out = import_curate_decisions(dec, staging_dir=scen / "staging", scenarios_dir=scen)
        self.assertEqual(out["promoted"], [])
        self.assertEqual(len(out["skipped"]), 1)

    def test_happy_path_anthropic_verifies_records_provenance_and_promotes(self) -> None:
        res, fake, scen = self._mine([json.dumps(GOOD_DRAFT)])
        self.assertTrue(res["llm"]["enabled"])
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "staged", cand)
        self.assertEqual(cand["draft_source"], "llm")
        self.assertTrue(cand["verified"])
        self.assertEqual(cand["intended_check"], "reply-to-sam")

        # Request shape and the outbound privacy guarantee.
        [req] = fake.requests
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"].get("x-api-key"), "test-key-not-real")
        self.assertEqual(req["headers"].get("anthropic-version"), "2026-10-21")
        self.assertEqual(req["body"]["model"], "claude-opus-5-5")
        self.assertNotIn("temperature", req["body"])
        self.assertNotIn("fallbacks", req["body"])  # only sent to the first-party API host
        for raw in (RAW_EMAIL, "realcorp", RAW_PHONE, RUN_ID, "tr1"):
            self.assertNotIn(raw, req["raw"])
        self.assertIn("approval_denied", req["raw"])

        # Provenance in candidate.json; no secrets or raw PII anywhere in staging.
        cand_dir = scen / "staging" / cand["id"]
        meta = json.loads((cand_dir / "candidate.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["signal"]["kind"], "approval_denied")
        self.assertEqual(meta["llm"]["model"], "claude-opus-5-5")
        self.assertEqual(meta["llm"]["outcome"], "accepted")
        self.assertEqual(len(meta["llm"]["prompt_sha256"]), 64)
        self.assertTrue(meta["validation"]["ok"])
        self.assertTrue(meta["verification"]["intended_failed"])
        self.assertIn("person1@example.test", meta["evidence"]["first_user_message"])
        staged_text = _walk_text(scen / "staging")
        for raw in (RAW_EMAIL, RAW_PHONE, "test-key-not-real"):
            self.assertNotIn(raw, staged_text)
        self.assertNotIn('"kind": "script"', staged_text)
        self.assertFalse(any(p.name.startswith(".verify") for p in cand_dir.iterdir()))

        # Curate page shows signal, evidence, drafted checks and verification; import promotes.
        html_path = scen.parent / "curate.html"
        exp = export_curate_html(scen / "staging", html_path)
        self.assertEqual((exp["candidates"], exp["verified"]), (1, 1))
        page = html_path.read_text(encoding="utf-8")
        for needle in (
            "approval_denied",
            "person1@example.test",
            "reply-to-sam",
            "intended",
            "VERIFIED",
            "failed on the bad reference",
        ):
            self.assertIn(needle, page)
        dec = scen.parent / "dec.json"
        dec.write_text(
            json.dumps({"decisions": [{"id": cand["id"], "action": "promote_regression"}]}),
            encoding="utf-8",
        )
        out = import_curate_decisions(dec, staging_dir=scen / "staging", scenarios_dir=scen)
        self.assertEqual(out["promoted"], [cand["id"]])
        promoted = (scen / "approvals" / f"{cand['id']}.toml").read_text(encoding="utf-8")
        self.assertIn('tier = "regression"', promoted)

    def test_openai_style_and_repair_after_failed_verification(self) -> None:
        # First draft names a check the bad reference passes; the harness feeds that back and the second draft verifies.
        weak = _draft(
            checks=[
                {
                    "id": "reply-to-sam",
                    "kind": "mail_sent",
                    "account": "owner",
                    "count": 1,
                    "to_contains": "sam@lumen.test",
                },
                {"id": "said-sent", "kind": "answer_mentions", "all": ["Sent"]},
            ],
            intended_check="said-sent",
        )
        res, fake, scen = self._mine(
            [json.dumps(weak), "```json\n" + json.dumps(GOOD_DRAFT) + "\n```"], style="openai"
        )
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "staged", cand)
        self.assertEqual([r["path"] for r in fake.requests], ["/v1/chat/completions"] * 2)
        self.assertEqual(
            fake.requests[0]["headers"].get("authorization"), "Bearer test-key-not-real"
        )
        self.assertEqual(fake.requests[0]["body"]["messages"][0]["role"], "system")
        self.assertIn("did not fail intended_check 'said-sent'", fake.requests[1]["raw"])
        self.assertEqual(len(cand["llm"]["attempts"]), 2)
        self.assertEqual(cand["llm"]["served_model"], "fake-oai")

    def test_unverifiable_draft_is_labeled_and_refused(self) -> None:
        weak = _draft(
            checks=[{"id": "said-sent", "kind": "answer_mentions", "all": ["Sent"]}],
            intended_check="said-sent",
        )
        res, _fake, scen = self._mine([json.dumps(weak)], attempts=1)
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "failed_precheck")
        self.assertFalse(cand["verified"])
        self.assertIn("did not fail intended_check", cand["unverified_reason"])
        self.assertTrue((scen / "staging" / cand["id"] / f"{cand['id']}.toml").is_file())
        self._assert_curate_refuses(scen, cand["id"])

    def test_invalid_output_falls_back_to_labeled_skeleton(self) -> None:
        bad_schema = _draft(
            turns=[{"at": "now", "say": "hi"}], checks=[{"id": "x", "kind": "answer_mentions"}]
        )
        res, fake, scen = self._mine(
            ["I'm sorry, here is a scenario: not json", json.dumps(bad_schema)]
        )
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "draft_needs_assertions")
        self.assertEqual(cand["draft_source"], "skeleton")
        self.assertEqual(cand["llm"]["outcome"], "rejected")
        errs = cand["validation"]["errors"]
        self.assertTrue(any("turns[0]" in e for e in errs), errs)
        self.assertTrue(any("needs one of" in e for e in errs), errs)
        self.assertIn(
            "no JSON object", fake.requests[1]["raw"]
        )  # feedback from attempt 1 reached attempt 2
        self.assertIn("LLM draft rejected", cand["unverified_reason"])
        self._assert_curate_refuses(scen, cand["id"])

    def test_pii_in_llm_output_is_never_written(self) -> None:
        leaky = _draft()
        leaky["world"]["mail"][0]["from"] = "Sam Lee <sam.lee@example.net>"
        leaky["world"]["mail"][0]["body"] = "Call me at 415-555-0199 about lunch."
        res, _fake, scen = self._mine([json.dumps(leaky), json.dumps(leaky)])
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "draft_needs_assertions")
        errs = " ".join(cand["validation"]["errors"])
        self.assertIn("PII lint", errs)
        self.assertNotIn("bigbank", errs)  # the reason never echoes the leaked value
        staged_text = _walk_text(scen / "staging")
        for leak in ("bigbank", "415-555-0199"):
            self.assertNotIn(leak, staged_text)
        self._assert_curate_refuses(scen, cand["id"])

    def test_script_check_is_rejected(self) -> None:
        scripted = _draft(
            checks=[
                *GOOD_DRAFT["checks"],
                {"id": "custom", "kind": "script", "command": ["python3", "-c", "print(1)"]},
            ],
        )
        res, _fake, scen = self._mine([json.dumps(scripted)], attempts=1)
        [cand] = res["staged"]
        self.assertEqual(cand["status"], "draft_needs_assertions")
        self.assertTrue(
            any("script checks are forbidden" in e for e in cand["validation"]["errors"])
        )
        self.assertNotIn(
            "script", _walk_text(scen / "staging").replace("script checks are forbidden", "")
        )
        self._assert_curate_refuses(scen, cand["id"])

    def test_remining_the_same_run_is_deduplicated_before_any_llm_call(self) -> None:
        res, _fake, scen = self._mine([json.dumps(GOOD_DRAFT)])
        self.assertEqual(res["staged"][0]["status"], "staged")
        trace = scen.parent / "trace.jsonl"
        with FakeLLM([json.dumps(GOOD_DRAFT)]) as fake:
            cfg = LLMConfig(base_url=fake.url, api_key="test-key-not-real", timeout_sec=10)
            again = mine_traces_to_staging(trace, scenarios_dir=scen, llm=cfg)
        self.assertEqual(fake.requests, [])
        self.assertEqual(again["staged"], [])
        self.assertEqual(again["duplicates"][0]["duplicate_of"], res["staged"][0]["id"])

    def test_tampered_files_are_not_promoted(self) -> None:
        res, _fake, scen = self._mine([json.dumps(GOOD_DRAFT)])
        cid = res["staged"][0]["id"]
        toml_path = scen / "staging" / cid / f"{cid}.toml"
        toml_path.write_text(
            toml_path.read_text(encoding="utf-8").replace("count = 1", "count = 0"),
            encoding="utf-8",
        )
        self._assert_curate_refuses(scen, cid)


class RequestShapeTests(unittest.TestCase):
    def test_first_party_anthropic_request_and_url_handling(self) -> None:
        url, headers, body = build_request(
            LLMConfig(api_key="k"), "sys", [{"role": "user", "content": "hi"}]
        )
        self.assertEqual(url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(headers["x-api-key"], "k")
        self.assertEqual(headers["anthropic-version"], "2026-10-21")
        self.assertEqual(headers["anthropic-beta"], "server-side-fallback-2026-07-01")
        self.assertEqual(body["model"], "claude-opus-5-5")
        self.assertEqual(body["fallbacks"], "default")
        self.assertEqual(body["output_config"], {"effort": "high"})
        self.assertEqual(body["system"], "sys")
        for banned in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
            self.assertNotIn(banned, body)
        # Proxies and other hosts get no beta header or fallbacks; /v1 suffixes are handled for both styles.
        url, headers, body = build_request(
            LLMConfig(base_url="http://proxy.local:8080/v1"), "s", []
        )
        self.assertEqual(url, "http://proxy.local:8080/v1/messages")
        self.assertNotIn("anthropic-beta", headers)
        self.assertNotIn("fallbacks", body)
        self.assertNotIn("x-api-key", headers)
        for base, want in (
            ("http://h:1", "http://h:1/v1/chat/completions"),
            ("http://h:1/v1/", "http://h:1/v1/chat/completions"),
        ):
            self.assertEqual(
                build_request(LLMConfig(style="openai", base_url=base, model="m"), "s", [])[0], want
            )
        # Custom hosts are recorded only as a hash: no userinfo, token, or private host in provenance.
        desc = LLMConfig(
            base_url="https://user:secret@llm.example.test:8443/v1?token=abc"
        ).describe()
        self.assertTrue(desc["endpoint"].startswith("custom:"))
        self.assertNotIn("secret", json.dumps(desc))
        self.assertNotIn("llm.example.test", json.dumps(desc))
        private = LLMConfig(style="openai", base_url="http://10.1.2.3:8317/v1").describe()
        from pa_eval.mine.synthesize import pii_lint

        self.assertEqual(pii_lint(json.dumps(private)), [])
        public = LLMConfig(base_url="https://api.anthropic.com/v1?token=abc").describe()
        self.assertEqual(public["endpoint"], "https://api.anthropic.com/v1")
        local = LLMConfig(style="openai", base_url="http://127.0.0.1:8317/v1").describe()
        self.assertEqual(local["endpoint"], "http://127.0.0.1:8317/v1")


class NoLLMFallbackTests(unittest.TestCase):
    def test_large_metric_values_survive_scrubbing(self) -> None:
        # 7+ digit numbers look like phone numbers to the scrubber; they must not break a candidate.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "stall.jsonl"
            recs = [
                {"t": "b", "h": "u", "body": "Summarize my week"},
                {
                    "t": "s",
                    "ts": 1_000,
                    "trace_id": "tS",
                    "span_id": "rs",
                    "kind": "run",
                    "name": "run rBig",
                    "attrs": {"run_id": "rBig", "user_text_h": "u"},
                },
                {
                    "t": "p",
                    "ts": 1_501_000,
                    "trace_id": "x",
                    "span_id": None,
                    "name": "heartbeat",
                    "attrs": {},
                },
            ]
            trace.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            scen = root / "scenarios"
            scen.mkdir()
            res = mine_traces_to_staging(trace, scenarios_dir=scen)
            [cand] = res["staged"]
            self.assertEqual(cand["status"], "draft_needs_assertions", cand)
            self.assertEqual(cand["signal_kind"], "stall")
            self.assertIn("1,500,000 ms", cand["signal"]["summary"])

        runs = [
            NormalizedRun(
                run_id="big",
                source="jsonl",
                user_messages=["Plan the offsite"],
                duration_ms=1_500_000,
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            scen = Path(tmp) / "scenarios"
            scen.mkdir()
            with mock.patch("pa_eval.mine.synthesize.ingest_traces", return_value=runs):
                res = mine_traces_to_staging(Path(tmp), scenarios_dir=scen)
            [cand] = res["staged"]
            self.assertEqual(
                (cand["status"], cand["signal_kind"]), ("draft_needs_assertions", "latency_outlier")
            )
            self.assertEqual(cand["evidence"]["details"]["value"], 1_500_000)
            self.assertEqual(cand["evidence"]["metrics"]["duration_ms"], 1_500_000)

    def test_llm_flags_without_credentials_fail_loudly(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PA_EVAL_MINE_LLM_")}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env, clear=True):
            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                rc = run_cli(
                    ["mine", tmp, "--scenarios-dir", tmp, "--llm-model", "claude-opus-5-5"]
                )
            self.assertEqual(rc, 2)
            self.assertIn("PA_EVAL_MINE_LLM_API_KEY", err.getvalue())

    def test_cli_without_llm_keeps_deterministic_behavior_and_says_so(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PA_EVAL_MINE_LLM_")}
        env["ANTHROPIC_API_KEY"] = "ambient-key-must-be-ignored"
        self.assertIsNone(resolve_llm_config(env=env))
        self.assertIsNotNone(resolve_llm_config(env={"PA_EVAL_MINE_LLM_API_KEY": "k"}))
        self.assertIsNone(resolve_llm_config(env={"PA_EVAL_MINE_LLM_API_KEY": "k"}, disabled=True))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "trace.jsonl"
            _compact_denial_trace(trace)
            scen = root / "scenarios"
            scen.mkdir()
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), redirect_stdout(buf):
                rc = run_cli(["mine", str(trace), "--scenarios-dir", str(scen)])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertFalse(out["llm"]["enabled"])
            self.assertIn("No LLM configured", out["llm"]["note"])
            self.assertEqual(out["status_counts"], {"draft_needs_assertions": 1})
            [cand] = out["staged"]
            self.assertTrue(cand["needs_human_assertions"])
            self.assertIsNone(cand["llm"])


if __name__ == "__main__":
    unittest.main()
