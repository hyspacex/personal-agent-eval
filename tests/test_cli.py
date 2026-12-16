from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

from pa_eval.cli import build_parser, run_cli

ASSISTANT_COMMANDS = {
    "run",
    "verify-refs",
    "probe",
    "report",
    "label",
    "calibrate",
    "mine",
    "curate",
    "prune",
    "judge-run",
}


class CliTests(unittest.TestCase):
    def test_expected_failure_is_user_facing(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = run_cli(["report", "/definitely/missing"])
        self.assertEqual(status, 2)
        self.assertIn("error:", stderr.getvalue())

    def test_only_assistant_commands_are_offered(self) -> None:
        parser = build_parser()
        subparsers = next(a for a in parser._actions if a.dest == "command")
        self.assertEqual(set(subparsers.choices), ASSISTANT_COMMANDS)
        help_text = parser.format_help()
        self.assertIn("passed 100% across", help_text)
        self.assertNotIn("option_strings", help_text)

    def test_run_requires_an_assistant_agent(self) -> None:
        parser = build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(["run"])
            with self.assertRaises(SystemExit):
                parser.parse_args(["run", "experiment.toml", "--agent", "scripted"])
            with self.assertRaises(SystemExit):
                parser.parse_args(["probe", "--agent", "claude-code"])
        arguments = parser.parse_args(
            ["run", "--agent", "command", "--command", "my-agent --jsonl"]
        )
        self.assertEqual(arguments.agent_command, "my-agent --jsonl")
        self.assertEqual(arguments.tier, "fast")

    def test_probe_dispatches_to_assistant_probes(self) -> None:
        out = io.StringIO()
        with (
            mock.patch("pa_eval.assistant_cli.probe_openclaw", return_value={"status": "ok"}) as probe,
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(run_cli(["probe", "--agent", "openclaw"]), 0)
        probe.assert_called_once_with()
        self.assertEqual(json.loads(out.getvalue()), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
