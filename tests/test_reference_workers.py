from __future__ import annotations

import contextlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from pa_eval.assistant.runner import verify_references
from pa_eval.assistant.schema import ScenarioSpec
from pa_eval.cli import run_cli
from pa_eval.errors import ValidationError


def scenario(sid: str, *, browser: bool = False) -> ScenarioSpec:
    return ScenarioSpec(
        id=sid,
        family="grounding",
        tier="capability",
        story=sid,
        path=Path(sid),
        requires=("browser",) if browser else (),
        references={"bad": "bad.json", "bad_fails": ["source"]},
    )


class ReferenceWorkerTests(unittest.TestCase):
    def test_browser_scenario_runs_its_good_and_bad_trials_concurrently(self) -> None:
        overlap = threading.Barrier(2)

        class Agent:
            name = "own-browser"

        def run(sc, *, reference, **kwargs):
            overlap.wait(timeout=5)
            return {
                "scenario": sc.id,
                "reference": reference,
                "attribution": "agent",
                "verdict": "pass" if reference == "good" else "fail",
                "checks": [{"id": "source", "ok": reference == "good"}],
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "pa_eval.assistant.runner.load_scenarios",
                return_value=[scenario("A", browser=True)],
            ),
            patch("pa_eval.assistant.runner.run_trial", side_effect=run),
        ):
            root = Path(tmp)
            result = verify_references(
                scenarios_dir=root, out_dir=root, channel_factory=Agent, jobs=2
            )
            self.assertTrue(result["summary"]["gates"]["pass"])

    def test_jobs_are_available_only_for_reference_runs(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant_cli.REPO_ROOT", Path(tmp)),
            patch("pa_eval.assistant_cli.verify_references", return_value={}) as verify,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for cmd in (["verify-refs"], ["run", "--reference"]):
                self.assertEqual(run_cli([*cmd, "--agent", "scripted", "--jobs", "4"]), 0)
                self.assertEqual(verify.call_args.kwargs["jobs"], 4)
            self.assertEqual(run_cli(["run", "--agent", "scripted", "--jobs", "4"]), 2)

    def test_invalid_workers_or_duplicate_ids_stop_before_launch(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant.runner.run_trial") as run,
        ):
            for filename in ("one.toml", "two.toml"):
                (Path(tmp) / filename).write_text(
                    'schema="pa-scenario-v1"\nid="A"\nfamily="grounding"\nstory="example"\n'
                )
            for jobs, message in ((0, "positive"), (2, "unique")):
                with self.assertRaisesRegex(ValidationError, message):
                    verify_references(
                        scenarios_dir=Path(tmp),
                        out_dir=Path(tmp),
                        channel_factory=object,
                        jobs=jobs,
                    )
            run.assert_not_called()
