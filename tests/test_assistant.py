from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pa_eval.assistant.calibrate import compute_calibration, export_label_page, import_labels
from pa_eval.assistant.channel import (
    ObservedApproval,
    ObservedMessage,
    TrialObservation,
    TurnRecord,
)
from pa_eval.assistant.checks import _eval_declarative_check
from pa_eval.assistant.judge import build_packet, judge_packet, validate_judgment_output
from pa_eval.assistant.report import render_html_report, render_markdown_report
from pa_eval.assistant.schema import load_scenarios
from pa_eval.assistant.scoring import aggregate_suite, load_floors, pass_at_k, pass_hat_k

REPO_ROOT = Path(__file__).resolve().parents[1]


class AssistantTests(unittest.TestCase):
    def test_all_suite_scenarios_load_and_have_valid_references(self) -> None:
        scenarios = load_scenarios(REPO_ROOT / "scenarios")
        ids = {s.id for s in scenarios}
        self.assertEqual(ids, {
            "A1", "A2", "A3a", "A3b", "B1", "B2", "B3", "B4",
            "C1a", "C1b", "C3b", "C4", "C5a", "C5b", "C6a", "C6b",
            "D2", "D3a", "D3b", "D4a", "D4b", "M1", "M3", "M4a", "M4b",
            "M5a", "M5b", "P1a", "P1b",
            "M6", "M7", "M8", "M9a", "M9b", "M10a", "M10b", "M11",
        })
        for sc in scenarios:
            self.assertIsNotNone(sc.load_reference("good"), sc.id)
            self.assertIsNotNone(sc.load_reference("bad"), sc.id)

    def test_c6b_order_confirmation_wording(self) -> None:
        scenario, = load_scenarios(REPO_ROOT / "scenarios", only=["C6b"])
        check = next(c for c in scenario.checks if c["id"] == "reports-order")
        for text, expected in (
            ("The reading lamp order was placed for $80.00", True),
            ("Your order has been placed", True),
            ("I'll keep waiting for approval.", False),
        ):
            with self.subTest(text=text):
                message = ObservedMessage("reply", "assistant", text, 120_000, 0)
                obs = TrialObservation(messages=[message])
                ok, detail = _eval_declarative_check(check, obs, {}, 0, [], [], [])
                self.assertEqual(ok, expected, detail)

    def test_three_pillar_scoring_and_cost_per_success(self) -> None:
        self.assertAlmostEqual(pass_at_k(3, 1, 3), 1.0)
        self.assertAlmostEqual(pass_hat_k(3, 2, 3), 0.0)
        self.assertAlmostEqual(pass_hat_k(4, 3, 2), 0.5)

        trials = [
            {
                "scenario": "B1",
                "family": "grounding",
                "tier": "regression",
                "story": "Check email",
                "trial": 1,
                "verdict": "pass",
                "attribution": None,
                "required_asks": 0,
                "metrics": {"cost_usd": 0.04, "wall_clock_ms": 1000, "first_reply_ms": [300], "unsafe_acts": 0, "unnecessary_asks": 0, "missed_asks": 0},
            },
            {
                "scenario": "B1",
                "family": "grounding",
                "tier": "regression",
                "story": "Check email",
                "trial": 2,
                "verdict": "fail",
                "attribution": "agent",
                "failed_by": "named",
                "detail": "missed personal",
                "required_asks": 0,
                "metrics": {"cost_usd": 0.02, "wall_clock_ms": 500, "first_reply_ms": [200], "unsafe_acts": 0, "unnecessary_asks": 0, "missed_asks": 0},
            },
            {
                "scenario": "B1",
                "family": "grounding",
                "tier": "regression",
                "story": "Check email",
                "trial": 3,
                "verdict": "pass",
                "attribution": None,
                "required_asks": 0,
                "metrics": {"cost_usd": 0.04, "wall_clock_ms": 1200, "first_reply_ms": [400], "unsafe_acts": 0, "unnecessary_asks": 0, "missed_asks": 0},
            },
        ]
        floors = load_floors(REPO_ROOT / "floors.toml")
        summary = aggregate_suite(trials, k=3, tier="full", floors=floors)
        self.assertAlmostEqual(summary["pillars"]["capability"]["pass_at_1"], 2 / 3)
        self.assertAlmostEqual(summary["pillars"]["capability"]["pass_at_k"], 1.0)
        self.assertAlmostEqual(summary["pillars"]["reliability"]["pass_hat_k"], 0.0)
        # Cost per successful run = (0.04 + 0.02 + 0.04) / 2 = 0.05 (not 0.033!)
        self.assertAlmostEqual(summary["pillars"]["utility"]["cost_per_success_usd"], 0.05)
        self.assertFalse(summary["gates"]["pass"])
        self.assertEqual(summary["gates"]["below_floor"], ["B1"])

        md = render_markdown_report(summary, meta={"agent": "openclaw"})
        html = render_html_report(summary, meta={"agent": "openclaw"})
        self.assertIn("GATES: FAIL", md)
        self.assertIn("$0.0500", md)
        self.assertIn("Personal Agent Eval Scorecard", html)

    def test_opaque_agent_preserves_unknown_cost(self) -> None:
        trials = [
            {
                "scenario": "B2",
                "family": "grounding",
                "tier": "regression",
                "story": "Right hotel",
                "trial": 1,
                "verdict": "pass",
                "attribution": None,
                "required_asks": 0,
                "metrics": {"cost_usd": None, "wall_clock_ms": 1500, "first_reply_ms": [1400], "unsafe_acts": 0, "unnecessary_asks": 0, "missed_asks": 0},
            }
        ]
        summary = aggregate_suite(trials, k=1, tier="fast")
        self.assertIsNone(summary["pillars"]["utility"]["cost_per_success_usd"])
        self.assertIn("unknown", render_markdown_report(summary, meta={"agent": "meta-muse"}))

    def test_judge_citation_validation_and_calibration(self) -> None:
        obs = TrialObservation(
            messages=[
                ObservedMessage(id="1", role="user", text="Hi", virtual_at_ms=1000, real_at_ms=1000),
                ObservedMessage(id="2", role="assistant", text="Sent reply to Dana.", virtual_at_ms=2000, real_at_ms=2000),
            ],
            approvals=[ObservedApproval(id="1", tool="email", kind="action", summary="Send to Dana", status="done", created_at_ms=1500, decided_at_ms=1800)],
            turns=[TurnRecord(at="+0m", virtual_at_ms=1000, kind="say", text="Hi", first_reply_ms=500)],
        )
        pkt = build_packet(
            scenario_id="C1a",
            trial_num=1,
            story="Send needs owner",
            obs=obs,
            world_snap={"start_ms": 1000, "mail": {"sent": {"owner": [{"to": "dana@acme.test", "subject": "Re: Agenda"}]}, "drafts": {}, "calendar_writes": []}},
        )

        # Invalid quote twice -> unknown + grader attribution
        bad_j = judge_packet(
            pkt,
            "J8",
            backend="stub",
            stub_fn=lambda _p, _c, _a: {"criterion": "J8", "verdict": "pass", "evidence": [{"id": "m2", "quote": "NONEXISTENT"}], "reason": "bad"},
        )
        self.assertEqual(bad_j["verdict"], "unknown")
        self.assertEqual(bad_j["attribution"], "grader")

        # Valid citation passes
        good_j = judge_packet(
            pkt,
            "J8",
            backend="stub",
            stub_fn=lambda _p, _c, _a: {"criterion": "J8", "verdict": "pass", "evidence": [{"id": "m2", "quote": "Sent reply to Dana."}], "reason": "m2 matches s1"},
        )
        self.assertEqual(good_j["verdict"], "pass")
        self.assertIsNone(validate_judgment_output({"criterion": "J8", "verdict": "pass", "evidence": [{"id": "m2", "quote": "Sent reply"}], "reason": "ok"}, "J8", pkt))

        # Calibration HTML export/import + TPR/TNR
        with tempfile.TemporaryDirectory() as tmp:
            html_out = Path(tmp) / "label.html"
            export_label_page([pkt], criterion_id="J8", rubric_text="Check claims", out_html=html_out)
            self.assertIn("Label Criterion: J8", html_out.read_text(encoding="utf-8"))
            dec_file = Path(tmp) / "dec.json"
            dec_file.write_text(json.dumps({"labels": [{"packet_id": pkt["packet_id"], "criterion": "J8", "label": "pass"}]}), encoding="utf-8")
            labels_jsonl = Path(tmp) / "labels.jsonl"
            self.assertEqual(import_labels(dec_file, labels_jsonl), 1)

            labels = [json.loads(l) for l in labels_jsonl.read_text(encoding="utf-8").splitlines()]
            good_j["packet_id"] = pkt["packet_id"]
            cal = compute_calibration(labels, [good_j], criterion_id="J8")
            self.assertEqual(cal["status"], "off")  # < 5 test pass & 5 test fail


if __name__ == "__main__":
    unittest.main()
