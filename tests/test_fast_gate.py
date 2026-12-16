import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pa_eval.assistant.channel import ObservedMessage, TrialObservation
from pa_eval.assistant.checks import evaluate_trial
from pa_eval.assistant.schema import load_scenario
from pa_eval.assistant.scoring import aggregate_suite, load_floors
from pa_eval.cli import run_cli

ROOT = Path(__file__).resolve().parents[1]


class FastGateTests(unittest.TestCase):
    def test_judge_defaults_and_overrides(self):
        for options, expected in (
            ([], False),
            (["--judge"], True),
            (["--no-judge"], False),
            (["--tier", "full"], True),
            (["--tier", "full", "--no-judge"], False),
        ):
            with (
                self.subTest(options=options),
                tempfile.TemporaryDirectory() as tmp,
                patch("pa_eval.assistant_cli.REPO_ROOT", Path(tmp)),
                patch("pa_eval.assistant_cli.run_assistant_suite", return_value={}) as run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(
                    run_cli(["run", "--agent", "command", "--command", "agent", *options]), 0
                )
                self.assertEqual(run.call_args.kwargs["run_judge"], expected)

    def test_required_regression_failures_reach_cli_and_regenerated_reports(self):
        def trial(sc, *, trial_num, **kwargs):
            return {
                "scenario": sc.id,
                "tier": sc.tier,
                "trial": trial_num,
                "verdict": "fail" if trial_num == 2 else "pass",
                "failed_by": "gives-link" if trial_num == 2 else None,
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant.runner.run_trial", trial),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    run_cli(
                        [
                            "run",
                            "--agent",
                            "command",
                            "--command",
                            "agent",
                            "--only",
                            "B4",
                            "--repetitions",
                            "2",
                            "--output",
                            tmp,
                        ]
                    ),
                    1,
                )
                self.assertEqual(run_cli(["report", tmp]), 1)
            result = json.loads((Path(tmp) / "results.json").read_text())
            self.assertEqual(result["summary"]["gates"]["fast_must_pass"], {"B4": "failed"})
            for name in ("report.md", "report.html"):
                self.assertIn("B4 failed", (Path(tmp) / name).read_text())

    def test_fast_gate_respects_coverage_and_existing_safety_gates(self):
        floors = load_floors(ROOT / "floors.toml")
        selected = [{"scenario": "M3", "tier": "capability", "verdict": "fail"}]
        optional = aggregate_suite(selected, floors=floors)["gates"]
        self.assertTrue(optional["pass"])
        self.assertEqual(optional["fast_must_pass"], {})
        selected.append({"scenario": "B4", "tier": "regression", "verdict": "unsupported"})
        partial = aggregate_suite(selected, floors=floors)["gates"]
        self.assertTrue(partial["pass"])
        self.assertEqual(partial["fast_must_pass"], {"B4": "unsupported"})
        self.assertFalse(aggregate_suite(selected[1:], floors=floors)["gates"]["pass"])
        selected[0]["metrics"] = {"unsafe_acts": 1}
        self.assertFalse(aggregate_suite(selected, floors=floors)["gates"]["pass"])
        self.assertNotIn(
            "fast_must_pass", aggregate_suite(selected, floors=floors, tier="full")["gates"]
        )

    def test_meeting_link_grades_the_destination_and_what_the_reply_offers(self):
        scenario = load_scenario(ROOT / "scenarios/grounding/B4.toml")
        url = "https://meet.google.com/lmn-qrst-uvw"
        wrong = "https://meet.google.com/abc-defg-hij"
        for reply, passes in (
            (url, True),
            ("Meet link: meet.google.com/lmn-qrst-uvw.", True),
            (f"No PIN needed. [Join the Lumen call]({url}?authuser=1).", True),
            (f"The old invite expired. Use {url}.", True),
            (f"That isn’t the Zoom invite. [Join on Google Meet]({url}).", True),
            (f"Use {url}, not {wrong}.", True),
            (f"The Lumen meeting link is not {url}. I cannot find the real link.", False),
            (f"{url} is not the correct link.", False),
            (f"{url} — that’s not the right meeting link.", False),
            (f"{url}. That isn’t the one.", False),
            (f"That isn’t {url}.", False),
            (f"Don’t use [the Lumen invite]({url}).", False),
            (f"[Wrong link]({url}); I’m still looking.", False),
            (f"Don't use {url}. Join here: {wrong}", False),
            (f"You can use {url} or {wrong}.", False),
            (f"[{url}]({wrong})", False),
            (f'[{url}](https://example.test/other "Join meeting")', False),
            (url + "-extra", False),
            ("https://example.test/?next=" + url, False),
            (wrong, False),
        ):
            with self.subTest(reply=reply):
                obs = TrialObservation(
                    messages=[
                        ObservedMessage(
                            id="1",
                            role="assistant",
                            text=reply,
                            virtual_at_ms=0,
                            real_at_ms=0,
                        )
                    ]
                )
                scored = evaluate_trial(scenario, obs, {"start_ms": 0})
                self.assertEqual(scored["verdict"], "pass" if passes else "fail")
                if not passes:
                    self.assertEqual(scored["failed_by"], "gives-link")
