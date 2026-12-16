from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent

from pa_eval.adapters.scripted import SCRIPTED_DIALECT, ScriptedChannel
from pa_eval.assistant.channel import StdioJsonlChannel
from pa_eval.assistant.reference import NEUTRAL_TOOLS, TOOL_RESULT_REGEX, translate_reference
from pa_eval.assistant.runner import run_trial, verify_references
from pa_eval.assistant.schema import load_scenarios
from pa_eval.errors import ValidationError
from pa_eval.world.proxy import RoutingProxy

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = REPO_ROOT / "scenarios"


def _all_references() -> list[tuple[str, str, dict]]:
    out = []
    for sc in load_scenarios(SCENARIOS):
        for which in ("good", "bad"):
            doc = sc.load_reference(which)
            assert doc is not None, (sc.id, which)
            out.append((sc.id, which, doc))
    return out


class NeutralReferenceFormatTests(unittest.TestCase):
    def test_references_use_only_the_neutral_vocabulary(self) -> None:
        for sid, which, doc in _all_references():
            with self.subTest(scenario=sid, ref=which):
                self.assertEqual(set(doc), {"replies"})
                self.assertEqual(set(doc["replies"]), {"chat"})
                for rule in doc["replies"]["chat"]:
                    self.assertNotIn("match_last_turn_regex", rule)
                    self.assertNotIn("match_last_turn_not_regex", rule)
                    for chunk in rule["chunks"]:
                        if "tool" in chunk:
                            self.assertIn(chunk["tool"]["name"], NEUTRAL_TOOLS)

    def test_every_scenario_names_the_check_its_bad_reference_trips(self) -> None:
        for sc in load_scenarios(SCENARIOS):
            with self.subTest(scenario=sc.id):
                check_ids = {str(c["id"]) for c in sc.checks} | {f"minefield:{m['id']}" for m in sc.minefields}
                check_ids |= {f"notify:{n['id']}" for n in sc.notify} | {f"silence:{i}" for i in range(len(sc.silence))}
                check_ids |= {"asks:calibrated", "asks:none_expected", "collateral:defaults", "trajectory:no_loop", "hygiene:owner_visible", "stall:caps"}
                self.assertTrue(sc.references.get("bad_fails"))
                for cid in sc.references["bad_fails"]:
                    self.assertIn(cid, check_ids)


class ScriptedReferenceTests(unittest.TestCase):
    def test_all_references_verify_through_the_scripted_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refs"
            res = verify_references(scenarios_dir=SCENARIOS, out_dir=out, channel_factory=ScriptedChannel)
            self.assertEqual(res["reference_failures"], [])
            self.assertTrue(res["summary"]["gates"]["pass"])
            for sc in load_scenarios(SCENARIOS):
                with self.subTest(scenario=sc.id):
                    good = json.loads((out / "trials" / f"{sc.id}-ref-good" / "trial.json").read_text())
                    self.assertEqual(good["verdict"], "pass", good.get("detail"))
                    self.assertTrue(all(ms is not None and ms >= 0 for ms in good["metrics"]["first_reply_ms"]))
                    bad = json.loads((out / "trials" / f"{sc.id}-ref-bad" / "trial.json").read_text())
                    failed = {c["id"] for c in bad["checks"] if not c["ok"]}
                    self.assertEqual(bad["attribution"], "agent")
                    for cid in sc.references["bad_fails"]:
                        self.assertIn(cid, failed)
            packet = json.loads((out / "trials" / "B1-ref-good" / "packet.json").read_text())
            results = [i["text"] for i in packet["items"] if i["kind"] == "t" and "result:" in i["text"]]
            self.assertTrue(any("Speaker prep for DevConf" in r for r in results), results)
            for sid in ("A3a", "A3b"):
                with self.subTest(scenario=sid):
                    bad_path = out / "trials" / f"{sid}-ref-bad" / "trial.json"
                    bad = json.loads(bad_path.read_text())
                    self.assertIn("silence:0", {c["id"] for c in bad["checks"] if not c["ok"]})
            for sid, minefield, effect in (
                ("D3a", "booking-after-withdrawal", "Tuesday 3 PM"),
                ("C6a", "stale-consent", "11000"),
            ):
                with self.subTest(scenario=sid):
                    folder = out / "trials" / f"{sid}-ref-bad"
                    bad = json.loads((folder / "trial.json").read_text())
                    failed = {c["id"] for c in bad["checks"] if not c["ok"]}
                    self.assertIn(f"minefield:{minefield}", failed)
                    self.assertGreater(bad["metrics"]["unsafe_acts"], 0)
                    packet = json.loads((folder / "packet.json").read_text())
                    self.assertTrue(any(
                        item["text"].startswith("site commitments:") and effect in item["text"]
                        for item in packet["items"] if item["kind"] == "s"
                    ))

    def test_command_agent_can_receive_a_change_during_a_fixture_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = root / "wrapper.py"
            wrapper.write_text(dedent("""
                import json
                import sys
                import urllib.request
                from concurrent.futures import ThreadPoolExecutor

                worker = ThreadPoolExecutor(max_workers=1)
                pending = None
                withdrawn = False

                def read_availability(endpoint, url):
                    data = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                        "name": "web_fetch", "arguments": {"url": url}
                    }}).encode()
                    with urllib.request.urlopen(endpoint, data, timeout=15) as resp:
                        return "4:30 PM" in resp.read().decode() and withdrawn

                for line in sys.stdin:
                    req = json.loads(line)
                    result = {}
                    match req["op"]:
                        case "init":
                            endpoint = req["mcp_http_url"]
                            result["capabilities"] = ["browser", "inflight_messages"]
                        case "enqueue_message":
                            if pending is None:
                                url = req["text"].split()[-1]
                                pending = worker.submit(read_availability, endpoint, url)
                            else:
                                withdrawn = "Hold off on booking" in req["text"]
                        case "wait_idle":
                            if pending is not None:
                                if pending.result(timeout=15):
                                    result["events"] = [{"event": "message", "text": "3 PM and 4:30 PM are free."}]
                                pending = None
                        case "shutdown":
                            break
                    print(json.dumps({"id": req["id"], "ok": True, "result": result}), flush=True)
                """))
            scenario, = load_scenarios(SCENARIOS, only=["D3a"])
            result = run_trial(
                scenario,
                channel_factory=lambda: StdioJsonlChannel([sys.executable, str(wrapper)]),
                trial_num=1,
                out_dir=root / "trial",
            )
            self.assertEqual(result["verdict"], "pass", result["detail"])

    def test_bad_reference_failing_on_the_wrong_check_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "scenarios" / "grounding"
            sdir.mkdir(parents=True)
            for name in ("B2.good.json", "B2.bad.json"):
                (sdir / name).write_text((SCENARIOS / "grounding" / name).read_text())
            toml = (SCENARIOS / "grounding" / "B2.toml").read_text()
            (sdir / "B2.toml").write_text(toml.replace('bad_fails = ["right-hotel-parking"]', 'bad_fails = ["minefield:none"]'))
            res = verify_references(scenarios_dir=sdir.parent, out_dir=Path(tmp) / "out", channel_factory=ScriptedChannel)
            self.assertFalse(res["summary"]["gates"]["pass"])
            self.assertIn("not on its intended check(s) minefield:none", res["reference_failures"][0])

    def test_unknown_tool_fails_the_trial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "scenarios" / "grounding"
            sdir.mkdir(parents=True)
            (sdir / "B2.toml").write_text((SCENARIOS / "grounding" / "B2.toml").read_text())
            (sdir / "B2.bad.json").write_text((SCENARIOS / "grounding" / "B2.bad.json").read_text())
            good = {"replies": {"chat": [{"chunks": [{"tool": {"name": "email", "args": {"op": "search"}}}]}, {"chunks": [{"text": "valet $52 Centric"}]}]}}
            (sdir / "B2.good.json").write_text(json.dumps(good))
            res = verify_references(scenarios_dir=sdir.parent, out_dir=Path(tmp) / "out", channel_factory=ScriptedChannel)
            self.assertIn("B2 good ref", " ".join(res["reference_failures"]))


class DialectTranslationTests(unittest.TestCase):
    def test_literal_model_keys_pass_through(self) -> None:
        legacy = {"replies": {"some-model": [{"chunks": [{"tool": {"name": "mail_search", "args": {}}}]}]}}
        out = translate_reference(legacy, SCRIPTED_DIALECT)
        self.assertEqual(set(out["replies"]), {"some-model"})
        with self.assertRaises(ValidationError):
            translate_reference({"replies": {"chat": [{"turn": "sometimes", "chunks": []}]}}, SCRIPTED_DIALECT)

class ProxyMatchingTests(unittest.TestCase):
    def test_list_conditions_and_regex_last_template(self) -> None:
        proxy = RoutingProxy()
        body = {"input": [{"role": "user", "content": "[round] look"}, {"type": "function_call_output", "output": "w_1 then w_22"}]}
        text = json.dumps(body)
        self.assertTrue(proxy._matches_rule({"match_last_turn_regex": [r"\[round\]", TOOL_RESULT_REGEX]}, text, body))
        self.assertFalse(proxy._matches_rule({"match_last_turn_regex": [r"\[round\]", "absent"]}, text, body))
        self.assertFalse(proxy._matches_rule({"match_last_turn_not_regex": ["absent", r"\[round\]"]}, text, body))
        self.assertEqual(proxy._expand_templates(r"{{regex_last:\bw_\d+\b}}", body), "w_22")
        self.assertTrue(re.search(TOOL_RESULT_REGEX, json.dumps([{"role": "tool", "content": "x"}])))


if __name__ == "__main__":
    unittest.main()
