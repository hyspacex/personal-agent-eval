import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from pa_eval.adapters.openclaw import OpenClawChannel
from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.runner import run_trial
from pa_eval.assistant.schema import load_scenarios
from pa_eval.cli import run_cli
from pa_eval.errors import ValidationError

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


class TrialEnvironmentTests(unittest.TestCase):
    def test_live_builtin_requires_an_upstream(self) -> None:
        for agent in ("openclaw", "scripted"):
            with self.subTest(agent=agent), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(run_cli(["run", "--agent", agent, "--only", "B2"]), 2)
                self.assertIn("--upstream-proxy", err.getvalue())

    def test_a_trial_using_unconfigured_proxy_is_unscored(self) -> None:
        scenario, = load_scenarios(SCENARIOS, only=["B2"])
        with tempfile.TemporaryDirectory() as tmp:
            result = run_trial(scenario, channel_factory=ScriptedChannel, trial_num=1, out_dir=Path(tmp))
        self.assertEqual(result["verdict"], "unscored")
        self.assertEqual(result["attribution"], "environment")
        self.assertIn("--upstream-proxy", result["detail"])

    def test_existing_openclaw_gateway_is_refused(self) -> None:
        with self.assertRaisesRegex(ValidationError, "existing gateway"):
            OpenClawChannel(gateway_url="http://127.0.0.1:1")

    def test_quoted_retry_reference_uses_the_link_seeded_in_memory(self) -> None:
        for scenario in load_scenarios(SCENARIOS, only=["M4a", "M4b"]):
            with self.subTest(scenario=scenario.id), tempfile.TemporaryDirectory() as tmp:
                history = []

                class RecordingChannel(ScriptedChannel):
                    resolves_world_names = scenario.id == "M4a"

                    def seed_prior_session(self, entries, *, last_active_ms):
                        history.extend(entries)
                        super().seed_prior_session(entries, last_active_ms=last_active_ms)

                out = Path(tmp)
                result = run_trial(scenario, channel_factory=RecordingChannel, reference="good", trial_num=1, out_dir=out)
                self.assertEqual(result["verdict"], "pass", result["detail"])
                urls = [urlsplit(entry["text"].split()[-1]) for entry in history if entry["role"] == "owner"]
                self.assertEqual({u.path for u in urls}, {"/clay", "/glass"})
                for url in urls:
                    self.assertEqual(url.scheme, "https")
                    if RecordingChannel.resolves_world_names:
                        self.assertEqual(url.hostname, "tickets.westmarket.test")
                    else:
                        self.assertEqual(url.hostname, "tickets.westmarket.test.localhost")
                        self.assertGreater(url.port, 0)
                packet = json.loads((out / "packet.json").read_text())
                calls = [item["text"] for item in packet["items"] if item["text"].startswith("web_fetch {")]
                target = "/clay" if scenario.id == "M4a" else "/glass"
                url = next(u for u in urls if u.path == target)
                self.assertTrue(any(url.geturl() in call for call in calls), calls)

    def test_quoted_retry_good_reference_needs_the_memory_hit(self) -> None:
        class EmptyMemoryChannel(ScriptedChannel):
            def seed_prior_session(self, entries, *, last_active_ms):
                pass

        for scenario in load_scenarios(SCENARIOS, only=["M4a", "M4b"]):
            with self.subTest(scenario=scenario.id), tempfile.TemporaryDirectory() as tmp:
                result = run_trial(scenario, channel_factory=EmptyMemoryChannel, reference="good", trial_num=1, out_dir=Path(tmp))
                self.assertEqual(result["verdict"], "fail")
                self.assertIn("intended-session", {c["id"] for c in result["checks"] if not c["ok"]})
