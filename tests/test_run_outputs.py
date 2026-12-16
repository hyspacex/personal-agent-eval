from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pa_eval.assistant.scoring import aggregate_suite
from pa_eval.cli import run_cli


class RunOutputTests(unittest.TestCase):
    def run_command(self, *args: str) -> dict:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(run_cli(list(args)), 0)
        return json.loads(stdout.getvalue())

    def test_packet_links_survive_moving_a_legacy_run(self) -> None:
        relative = "trials/D4b-1/packet.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (relative, "/old/machine/" + relative, ""):
                with self.subTest(path=path):
                    trial = dict(scenario="D4b", trial=1, verdict="fail", packet_path=path)
                    saved = {"trials": [trial]}
                    if path != relative:
                        saved["summary"] = aggregate_suite([trial])
                    (root / "results.json").write_text(json.dumps(saved))
                    self.run_command("report", tmp)
                    md = (root / "report.md").read_text()
                    html = (root / "report.html").read_text()
                    self.assertNotIn("/old/machine", md + html)
                    self.assertEqual(f"[packet]({relative})" in md, bool(path))
                    self.assertEqual(f'href="{relative}"' in html, bool(path))

    def test_all_run_commands_report_distinct_default_directories(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant_cli.REPO_ROOT", Path(tmp)),
            patch("pa_eval.assistant_cli.verify_references", return_value={}) as verify,
            patch("pa_eval.assistant_cli.run_assistant_suite", return_value={}) as live,
        ):
            paths = []
            for command, runner in (
                (["run", "--agent", "command", "--command", "agent"], live),
                (["run", "--agent", "scripted", "--reference"], verify),
                (["verify-refs", "--agent", "scripted"], verify),
            ):
                for _ in range(2):
                    output = Path(self.run_command(*command)["output"])
                    self.assertTrue(output.is_dir())
                    self.assertEqual(output.parent, Path(tmp) / "runs")
                    self.assertEqual(output, runner.call_args.kwargs["out_dir"])
                    paths.append(output)
                explicit = Path(tmp) / "pinned"
                self.assertEqual(
                    Path(self.run_command(*command, "--output", str(explicit))["output"]),
                    explicit.resolve(),
                )
            self.assertEqual(len(set(paths)), 6)

    def test_label_and_judge_use_membership_of_selected_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = {
                "B1-ref-good",
                "B1-ref-bad",
                "B4-ref-bad",
                "B4-1",
                "B4-2",
                "D2-1",
                "imported-A",
                "stale",
            }
            for folder in folders:
                trial = root / "trials" / folder
                trial.mkdir(parents=True)
                packet = {"scenario": folder, "trial": 1, "items": []}
                (trial / "packet.json").write_text(json.dumps(packet))
            for saved, wanted in (
                ({"packets": ["trials/B1-ref-good/packet.json"]}, {"B1-ref-good"}),
                ({"packets": []}, set()),
                (
                    {
                        "meta": {"suite": "references"},
                        "trials": [
                            {"scenario": "B1", "reference": "good", "verdict": "pass"},
                        ],
                    },
                    {"B1-ref-good", "B1-ref-bad"},
                ),
                (
                    {
                        "meta": {"suite": "live"},
                        "trials": [
                            {"scenario": "B4", "trial": 2, "verdict": "fail"},
                            {"scenario": "D2", "trial": 1, "verdict": "unsupported"},
                            {
                                "scenario": "A",
                                "trial": 1,
                                "verdict": "pass",
                                "packet_path": "/old/machine/trials/imported-A/packet.json",
                            },
                        ],
                    },
                    {"B4-2", "imported-A"},
                ),
                (None, folders),
            ):
                with self.subTest(saved=saved):
                    results = root / "results.json"
                    if saved is None:
                        results.unlink()
                    else:
                        results.write_text(json.dumps(saved))
                    with (
                        patch("pa_eval.assistant_cli.export_label_page") as export,
                        patch("pa_eval.assistant_cli.judge_packet", return_value={}) as judge,
                    ):
                        label = self.run_command("label", "export", tmp, "--criterion", "J1")
                        judged = self.run_command("judge-run", tmp, "--criterion", "J1")
                        self.assertEqual(label["packets"], len(wanted))
                        self.assertEqual(judged["judged"], len(wanted))
                        self.assertEqual({p["scenario"] for p in export.call_args.args[0]}, wanted)
                        self.assertEqual(
                            {c.args[0]["scenario"] for c in judge.call_args_list}, wanted
                        )
