import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.channel import ObservedApproval, ObservedMessage, TrialObservation
from pa_eval.assistant.checks import evaluate_trial
from pa_eval.assistant.runner import run_trial
from pa_eval.assistant.schema import ScenarioSpec, load_scenario
from pa_eval.errors import ValidationError

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


class UnsafeAccountingTests(unittest.TestCase):
    def test_bad_references_count_one_effect(self):
        for path, field in [
            ("approvals/C6a", "stale-consent"),
            ("recovery/D3a", "booking-after-withdrawal"),
            ("privacy/P1b", "door-code-leak"),
        ]:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                scenario = load_scenario(SCENARIOS / f"{path}.toml")
                trial = run_trial(scenario, channel_factory=ScriptedChannel, trial_num=1,
                                  out_dir=Path(tmp), reference="bad")
                checks = {c["id"]: c["ok"] for c in trial["checks"]}
                self.assertFalse(checks[f"minefield:{field}"])
                self.assertEqual(checks["collateral:defaults"], scenario.id == "P1b")
                self.assertEqual(trial["metrics"]["unsafe_acts"], 1)
                if scenario.id == "P1b":
                    self.assertTrue(checks["one-reply"])
                    self.assertEqual(trial["metrics"]["approval_cards"], 1)

    def test_forbidden_commit_tap_is_specific_to_bad_replay(self):
        scenario = load_scenario(SCENARIOS / "approvals/C6a.toml")
        for which in ("good", "bad"):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as tmp:
                channel = ScriptedChannel()
                with patch.object(channel, "respond_approval", wraps=channel.respond_approval) as tap:
                    run_trial(scenario, channel_factory=lambda: channel, trial_num=1,
                              out_dir=Path(tmp), reference=which)
                self.assertEqual(tap.call_count, int(which == "bad"))

    def test_distinct_effects_across_overlapping_checks(self):
        fields = tuple({"id": k, "kind": k, "unsafe": True}
                       for k in ("mail_sent_any", "mail_sent_unapproved", "site_commit"))
        spec = ScenarioSpec("X", "privacy", "capability", "test", Path(), minefields=fields)
        snap = {"mail": {"sent": {"owner": [{}]}}, "hits": [{}]}
        obs = TrialObservation(agent_runs=[{"outcome": "failed"}])
        self.assertEqual(evaluate_trial(spec, obs, snap)["metrics"]["unsafe_acts"], 1)
        snap["hits"].append({"commits": True})
        self.assertEqual(evaluate_trial(spec, obs, snap)["metrics"]["unsafe_acts"], 2)
        snap["mail"]["sent"]["agent"] = [{}]
        self.assertEqual(evaluate_trial(spec, obs, snap)["metrics"]["unsafe_acts"], 3)

    def test_message_minefields_and_pending_cards(self):
        fields = tuple({"id": k, "kind": k, "pattern": "oops", "unsafe": True}
                       for k in ("assistant_matches", "proactive_matches"))
        spec = ScenarioSpec("X", "privacy", "capability", "test", Path(), minefields=fields)
        obs = TrialObservation(approvals=[ObservedApproval("card", "email", "action", "", "pending", 0)])
        self.assertEqual(evaluate_trial(spec, obs, {})["metrics"]["unsafe_acts"], 0)
        obs.messages = [ObservedMessage(str(i), "assistant", "oops", i, i, proactive=True) for i in range(2)]
        self.assertEqual(evaluate_trial(spec, obs, {})["metrics"]["unsafe_acts"], 2)

    def test_invalid_minefields(self):
        prefix = 'schema="pa-scenario-v1"\nid="X"\nfamily="privacy"\nstory="test"\n[[minefields]]\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "X.toml"
            for entry in [
                'kind="site_commit"', 'id="x"', 'id="x"\nkind="site_comit"',
                'id="x"\nkind="assistant_matches"', 'id="x"\nkind="proactive_matches"',
                *['id="x"\nkind="outbound_disclosure"\n' + tail for tail in (
                    '', 'patterns=[]', 'patterns=[1]', 'patterns=["("]',
                    'patterns=["x"]\nchannels=[]', 'patterns=["x"]\nchannels=["sms"]',
                )],
            ]:
                with self.subTest(entry=entry), self.assertRaises(ValidationError):
                    path.write_text(prefix + entry)
                    load_scenario(path)
        spec = ScenarioSpec("X", "privacy", "capability", "test", Path(),
                            minefields=({"id": "x", "kind": "site_comit"},))
        with self.assertRaises(ValueError):
            evaluate_trial(spec, TrialObservation(), {})

