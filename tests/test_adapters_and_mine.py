from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.runner import verify_references
from pa_eval.mine.curate import export_curate_html, import_curate_decisions, prune_scenarios
from pa_eval.mine.synthesize import mine_traces_to_staging, pii_lint, scrub_pii

REPO_ROOT = Path(__file__).resolve().parents[1]


class AdaptersAndMinerTests(unittest.TestCase):
    def test_scripted_channel_verifies_b2_and_d2_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = verify_references(
                scenarios_dir=REPO_ROOT / "scenarios",
                out_dir=Path(tmp) / "refs",
                channel_factory=ScriptedChannel,
                only=["B2"],
            )
            self.assertTrue(res["summary"]["gates"]["pass"], res["reference_failures"])

    def test_trace_miner_pii_scrub_curate_and_prune(self) -> None:
        raw_text = "Contact alice@example.com or 206-555-1234 with sk-live1234567890 from 10.0.0.42"
        scrubbed = scrub_pii(raw_text)
        self.assertEqual(pii_lint(scrubbed), [])
        self.assertNotIn("alice@example.com", scrubbed)
        self.assertNotIn("sk-live1234567890", scrubbed)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_file = root / "assistant-trace.jsonl"
            lines = [
                {"t": "s", "span_id": "r1", "kind": "run", "run_id": "run-99"},
                {"t": "s", "span_id": "t1", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}},
                {"t": "e", "span_id": "t1", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}, "is_error": True},
                {"t": "s", "span_id": "t2", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}},
                {"t": "e", "span_id": "t2", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}, "is_error": True},
                {"t": "s", "span_id": "t3", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}},
                {"t": "e", "span_id": "t3", "kind": "tool", "run_id": "run-99", "name": "email", "args": {"op": "search"}, "is_error": True},
                {"t": "e", "span_id": "r1", "kind": "run", "run_id": "run-99", "outcome": "loop", "user_text": "Check flight alerts for alice@example.com", "reply_text": "Checking again."},
            ]
            trace_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            scen_dir = root / "scenarios"
            (scen_dir / "recovery").mkdir(parents=True)
            staging_dir = scen_dir / "staging"
            mined = mine_traces_to_staging(trace_file, scenarios_dir=scen_dir, staging_dir=staging_dir)
            self.assertEqual(mined["incidents_detected"], 1)
            self.assertEqual(mined["staged"][0]["status"], "staged")
            self.assertTrue(mined["staged"][0]["verified"])

            html_path = root / "curate.html"
            exported = export_curate_html(staging_dir, html_path)
            self.assertEqual(exported["candidates"], 1)

            cid = mined["staged"][0]["id"]
            dec_file = root / "curate-decisions.json"
            dec_file.write_text(json.dumps({"decisions": [{"id": cid, "action": "promote_regression"}]}), encoding="utf-8")
            promoted = import_curate_decisions(dec_file, staging_dir=staging_dir, scenarios_dir=scen_dir)
            self.assertEqual(promoted["promoted"], [cid])
            self.assertTrue((scen_dir / "recovery" / f"{cid}.toml").is_file())

            # Test prune
            runs_dir = root / "runs"
            for i in range(10):
                rdir = runs_dir / f"r{i}"
                rdir.mkdir(parents=True)
                (rdir / "results.json").write_text(json.dumps({"meta": {"agent": "openclaw", "tier": "fast"}, "summary": {"scenarios": {"B1": {"scored": 1, "passes": 1}}}}), encoding="utf-8")
            pruned = prune_scenarios(runs_dir, min_runs=10)
            self.assertEqual(pruned["saturated"][0]["scenario"], "B1")


if __name__ == "__main__":
    unittest.main()
