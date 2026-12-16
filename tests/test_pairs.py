import tempfile
import unittest
from pathlib import Path

from pa_eval.assistant.report import render_html_report, render_markdown_report
from pa_eval.assistant.schema import load_scenarios
from pa_eval.assistant.scoring import aggregate_suite
from pa_eval.errors import ValidationError

RENDERERS = (render_markdown_report, render_html_report)


def trial(sid, verdict="pass", **metrics):
    return {"scenario": sid, "pair": "X", "verdict": verdict, "metrics": metrics}


class PairTests(unittest.TestCase):
    def test_schema_and_filter(self):
        specs = load_scenarios(Path(__file__).resolve().parents[1] / "scenarios")
        self.assertEqual({s.pair for s in specs if s.pair}, {"A3", "C1", "C5", "C6", "D3", "D4", "M4", "M5", "M9", "M10", "P1"})
        self.assertIsNone(next(s for s in specs if s.id == "C3b").pair)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side in "abc":
                path = root / f"X{side}.toml"
                path.write_text(f'schema="pa-scenario-v1"\nid="X{side}"\nfamily="memory"\nstory="test"\npair="X"')
                if side == "b":
                    self.assertEqual([s.id for s in load_scenarios(root, only=["Xa"])], ["Xa"])
                else:
                    with self.assertRaisesRegex(ValidationError, "exactly 2"):
                        load_scenarios(root, only=["Xa"])
            path.write_text(path.read_text().replace('pair="X"', 'pair="X!"'))
            with self.assertRaisesRegex(ValidationError, "invalid pair"):
                load_scenarios(root)

    def test_pair_rates_and_gates(self):
        trials = [trial("Xa"), trial("Xb")]
        self.assertTrue(aggregate_suite(trials)["pairs"]["X"]["both_passed_all"])
        summary = aggregate_suite(trials * 2 + [trial("Xa"), trial("Xb", "fail")], k=3)
        row = summary["pairs"]["X"]
        self.assertEqual(row["failed_members"], ["Xb"])
        self.assertEqual(row["both_pass_at_1"], 2 / 3)
        self.assertEqual(row["both_pass_hat_k"], 0)
        self.assertEqual(summary["pillars"]["capability"]["pairs"]["one_world_only"], 1)
        self.assertTrue(summary["gates"]["pass"])
        for render in RENDERERS:
            report = render(summary)
            for text in ("Pairs passed in both worlds", "only Xa passed", "Xb 2/3", "pass@3"):
                self.assertIn(text, report)
            self.assertNotIn("Pairs passed in both worlds", render(aggregate_suite(trials, tier="references")))

    def test_neither_world_passed(self):
        summary = aggregate_suite([trial("Xa", "fail"), trial("Xb", "fail")], k=3)
        self.assertIsNone(summary["pairs"]["X"]["both_pass_hat_k"])
        self.assertEqual(summary["pillars"]["capability"]["pairs"]["neither_world"], 1)
        for render in RENDERERS:
            self.assertIn("neither passed", render(summary))

    def test_excluded_pairs(self):
        for status in ("unsupported", "unscored", "incomplete"):
            trials = [trial("Xa")]
            if status != "incomplete":
                trials.append(trial("Xb", status))
            summary = aggregate_suite(trials)
            pairs = summary["pillars"]["capability"]["pairs"]
            self.assertEqual(pairs["complete"], 0)
            self.assertIsNone(pairs["rate"])
            self.assertEqual(pairs["not_complete"], {"X": status})
            for render in RENDERERS:
                self.assertIn(f"X {status}", render(summary))

    def test_interruptions_and_notices(self):
        notice = dict(expected=2, met=1, proactive_audible=3, false_audible=2, silent_failures=1, latency_ms=[10, 20])
        summary = aggregate_suite([trial("Xa", approval_cards=2, notifications=notice, unnecessary_asks=1),
                                   trial("Xb", "fail", approval_cards=0, missed_asks=1),
                                   trial("Xb", "unscored", notifications=notice)])
        rel = summary["pillars"]["reliability"]
        self.assertEqual(rel["missed_asks"], 1)
        self.assertEqual(rel["notifications"], dict(expected=2, met=1, false_audible=2,
                                                    silent_failures=1, latency_ms_median=15))
        self.assertEqual(summary["pillars"]["utility"]["interruptions"],
                         dict(approval_cards=2, proactive_audible=3, unnecessary=3, per_run_mean=2.5))
        for render in RENDERERS:
            report = render(summary)
            self.assertIn("2.5 (3 unnecessary)", report)
            self.assertIn("1/2 · 2 · 1", report)
            self.assertIn("Asks missed / unnecessary", report)

    def test_legacy_and_empty_runs(self):
        for trials in ([], [trial("Xa"), trial("Xb", approval_cards=1)]):
            summary = aggregate_suite(trials)
            self.assertIsNone(summary["pillars"]["utility"]["interruptions"]["per_run_mean"])
            for render in RENDERERS:
                self.assertRegex(render(summary), r"Owner interruptions per run.*unknown")
            summary.pop("pairs")
            summary["pillars"]["capability"].pop("pairs")
            for key in ("notifications", "missed_asks"):
                summary["pillars"]["reliability"].pop(key)
            summary["pillars"]["utility"].pop("interruptions")
            for render in RENDERERS:
                report = render(summary)
                self.assertRegex(report, r"Owner interruptions per run.*unknown")
                self.assertNotIn("Pairs passed", report)
                self.assertEqual(report.count("pass@1"), 2)
