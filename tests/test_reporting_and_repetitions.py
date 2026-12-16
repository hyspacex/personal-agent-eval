from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.runner import run_assistant_suite
from pa_eval.assistant.scoring import aggregate_suite
from pa_eval.cli import run_cli
from pa_eval.mine.curate import prune_scenarios


class ReportTests(unittest.TestCase):
    def test_reference_report_preserves_bad_reference_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            good = {"scenario": "B2", "verdict": "pass", "reference": "good"}
            summary = aggregate_suite([good], tier="references")
            failure = "B2 bad reference missed its intended check"
            summary["reference_failures"] = [failure]
            summary["gates"]["pass"] = False
            document = {"meta": {"suite": "references"}, "summary": summary, "trials": [good]}
            (run / "results.json").write_text(json.dumps(document))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_cli(["report", tmp]), 1)
            for name in ("report.md", "report.html"):
                report = (run / name).read_text()
                self.assertIn("GATES: FAIL", report)
                self.assertIn(failure, report)

    def test_prune_counts_only_live_trials_in_old_and_new_result_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, meta in enumerate((
                {"suite": "references", "agent": "openclaw"},
                {"tier": "fast", "agent": "scripted"},
                {"tier": "full", "agent": "openclaw"},
                {"suite": "live", "agent": "openclaw"},
            )):
                run = root / str(i)
                run.mkdir()
                summary = {"scenarios": {"B2": {"scored": 2, "passes": 2}}}
                (run / "results.json").write_text(json.dumps({"meta": meta, "summary": summary}))
            self.assertEqual(prune_scenarios(root, min_runs=5)["saturated"], [])
            self.assertEqual(prune_scenarios(root, min_runs=4)["saturated"][0]["passes"], 4)

    def test_full_run_uses_all_repetitions_for_fixed_k_and_floor(self):
        def trial(sc, *, trial_num, **_):
            return {
                "scenario": sc.id, "tier": sc.tier, "trial": trial_num,
                "verdict": "pass" if trial_num <= 4 else "fail",
            }

        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp, patch("pa_eval.assistant.runner.run_trial", trial):
            for k in (1, 3):
                result = run_assistant_suite(
                    scenarios_dir=repo / "scenarios", out_dir=Path(tmp), only=["B2"],
                    channel_factory=ScriptedChannel, floors_path=repo / "floors.toml",
                    k=k, repetitions=5, tier="full",
                )
                sc = result["summary"]["scenarios"]["B2"]
                self.assertEqual(sc["scored"], 5)
                self.assertAlmostEqual(sc["pass_hat_k"], 0.8 if k == 1 else 0.4)
                lo, hi = sc["pass_hat_k_interval_95"]
                self.assertLess(lo, sc["pass_hat_k"])
                self.assertGreater(hi, sc["pass_hat_k"])
                self.assertEqual(result["summary"]["gates"]["below_floor"], ["B2"])

    def test_cli_rejects_fewer_repetitions_than_k_before_running(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(run_cli([
                "run", "--agent", "scripted", "--upstream-proxy", "http://127.0.0.1:1/v1",
                "--repetitions", "2", "--k", "3",
            ]), 2)
        self.assertIn("repetitions must be at least k", err.getvalue())

