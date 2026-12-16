import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.channel import StdioJsonlChannel
from pa_eval.assistant.manifest import file_digest
from pa_eval.assistant.runner import run_assistant_suite, run_trial
from pa_eval.cli import run_cli

ROOT = Path(__file__).resolve().parents[1]


class RunManifestTests(unittest.TestCase):
    def test_trials_use_original_rubric_and_keep_a_missing_rubric_unknown(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant.judge.CRITERIA_DIR", Path(tmp)),
        ):
            path = Path(tmp)
            (path / "J1.md").write_text("Original rubric")

            def trial_after_edit(sc, **kwargs):
                (path / "J1.md").write_text("Changed rubric")
                (path / "J8.md").write_text("New rubric")
                return run_trial(sc, reference="good", **kwargs)

            unknown = {"criterion": "J1", "verdict": "unknown", "evidence": [], "reason": "unclear"}
            with (
                patch("pa_eval.assistant.runner.run_trial", trial_after_edit),
                patch(
                    "pa_eval.assistant.judge._call_claude_code", return_value=(unknown, {})
                ) as backend,
            ):
                run = run_assistant_suite(
                    scenarios_dir=ROOT / "scenarios",
                    out_dir=path,
                    only=["B4", "C1b"],
                    channel_factory=ScriptedChannel,
                    run_judge=True,
                    judge_backend="claude-code",
                )
            backend.assert_called_once()
            self.assertEqual(backend.call_args.args[1], "Original rubric")
            hashes = run["meta"]["manifest"]["judge"]["rubrics"]
            self.assertIsNone(hashes["J8"])
            cases = run["summary"]["scenarios"]
            self.assertEqual(cases["B4"]["trials"][0]["judgments"][0]["rubric_hash"], hashes["J1"])
            missing = cases["C1b"]["trials"][0]["judgments"][0]
            self.assertEqual((missing["verdict"], missing["rubric_hash"]), ("unknown", ""))

    def test_live_run_pins_selection_and_scoring_inputs_before_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            floors = path / "floors.toml"
            floors.write_text("[floors.B4]\nfast_must_pass = true\n")
            cals = path / "calibrations"
            cals.mkdir()
            (cals / "J1.json").write_text('{"criterion":"J1","status":"advisory"}')

            def fail_after_inputs_change(sc, **_):
                floors.write_text("[floors.B4]\nfast_must_pass = false\n")
                (cals / "J1.json").unlink()
                return {"scenario": sc.id, "tier": sc.tier, "verdict": "fail"}

            with patch("pa_eval.assistant.runner.run_trial", fail_after_inputs_change):
                result = run_assistant_suite(
                    scenarios_dir=ROOT / "scenarios",
                    out_dir=path,
                    only=["B4"],
                    floors_path=floors,
                    calibrations_dir=cals,
                    upstream_proxy_url="https://a:secret@example.test/v1",
                    channel_factory=lambda: StdioJsonlChannel(["agent", "--password=secret"]),
                )
            self.assertFalse(result["summary"]["gates"]["pass"])
            manifest = result["meta"]["manifest"]
            self.assertEqual(
                manifest["scenarios"],
                [
                    {
                        "id": "B4",
                        "sha256": file_digest(ROOT / "scenarios/grounding/B4.toml"),
                    }
                ],
            )
            self.assertEqual(manifest["judge_calibrations"]["J1"]["status"], "advisory")
            self.assertIn("source_sha256", manifest["harness"])
            self.assertIn("command_sha256", manifest["agent"])
            self.assertNotIn("secret", json.dumps(manifest))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_cli(["report", tmp]), 1)
                self.assertEqual(run_cli(["report", tmp, "--floors", str(floors)]), 0)

