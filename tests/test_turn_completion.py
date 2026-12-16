import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.runner import run_trial
from pa_eval.assistant.schema import load_scenario


class TurnCompletionTests(unittest.TestCase):
    def test_runner_waits_once_after_an_ordinary_message(self):
        repo = Path(__file__).resolve().parents[1]
        scenario = load_scenario(repo / "scenarios/grounding/B4.toml")

        class Channel(ScriptedChannel):
            def send_message(self, *args, **kwargs):
                record = super().send_message(*args, **kwargs)
                if adapter_waits:
                    self.wait_idle(virtual_now_ms=kwargs["virtual_now_ms"])
                    record.settled = True
                return record

        for adapter_waits in (False, True):
            with self.subTest(adapter_waits=adapter_waits), tempfile.TemporaryDirectory() as tmp:
                channel = Channel()
                with patch.object(channel, "wait_idle", wraps=channel.wait_idle) as wait:
                    result = run_trial(
                        scenario, channel_factory=Mock(return_value=channel), trial_num=1,
                        reference="good", out_dir=Path(tmp),
                    )
                self.assertEqual(result["verdict"], "pass")
                wait.assert_called_once()

