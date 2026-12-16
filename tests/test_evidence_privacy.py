import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from pa_eval.assistant.channel import AgentChannel, ObservedMessage, TrialObservation
from pa_eval.assistant.judge import build_packet
from pa_eval.assistant.runner import run_trial
from pa_eval.assistant.schema import ScenarioSpec
from pa_eval.assistant_cli import _cmd_judge_run
from pa_eval.errors import AgentCrashError, EnvironmentUnavailableError
from pa_eval.mine.ingest import NormalizedRun
from pa_eval.mine.llm import LLMConfig, LLMError
from pa_eval.mine.synthesize import mine_traces_to_staging, pii_lint, scrub_pii
from pa_eval.world.backend import WorldBackend


class EvidencePrivacyTests(unittest.TestCase):
    def test_private_key_blocks_and_clipped_traces(self):
        header = "-----BEGIN ENCRYPTED PRIVATE KEY-----"
        footer = "-----END ENCRYPTED PRIVATE KEY-----"
        body = "U3ludGhldGljS2V5Qm9keQ=="
        pem = f"{header}\r\n{body}\r\n{footer}"
        for fragment in (pem, pem.replace("\r\n", "\\n"), f"{header}\n{body}", f"{body}\n{footer}"):
            with self.subTest(fragment=fragment):
                self.assertEqual(scrub_pii(fragment), "[REDACTED_PRIVATE_KEY]")
                self.assertTrue(pii_lint(fragment))
        self.assertEqual(
            scrub_pii(f"first {pem} then {pem} end"),
            "first [REDACTED_PRIVATE_KEY] then [REDACTED_PRIVATE_KEY] end",
        )

        run = NormalizedRun(
            run_id="example",
            source="jsonl",
            user_messages=[f"Summarize this: {pem}"],
            assistant_messages=[f"Attachments: {header}\n{body}"],
            approvals=[{"status": "denied", "tool": "mail"}],
            tool_calls=[{"tool": "mail_read", "args": {"excerpt": pem}}],
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "pa_eval.mine.synthesize.llm_complete", side_effect=LLMError("offline stub")
            ) as draft,
        ):
            root = Path(tmp)
            mine_traces_to_staging(
                root, scenarios_dir=root, runs=[run], llm=LLMConfig(), llm_attempts=1
            )
            draft.assert_called_once()
            prompt = json.dumps(draft.call_args.args[2])
            self.assertIn("[REDACTED_PRIVATE_KEY]", prompt)
            self.assertNotIn(body, prompt)
            self.assertTrue(list(root.rglob("candidate.json")))
            for file in root.rglob("*"):
                if file.is_file():
                    self.assertNotIn(body, file.read_text())

    def test_grader_sees_original_and_judge_receives_persisted_packet(self):
        token = "SyntheticCredential-ForThisTest"
        message = "x" * 150 + token
        obs = TrialObservation(
            messages=[
                ObservedMessage("m1", "assistant", message, 1000, 1000, buttons=[{"label": token}])
            ],
            secrets=[token],
        )
        scenario = ScenarioSpec(
            "X1",
            "grounding",
            "capability",
            "Privacy trial",
            Path("X1.toml"),
            turns=({"at": "+0m", "say": "Start"},),
            judge_criteria=({"criterion": "J8"},),
        )
        channel = Mock(spec=AgentChannel)
        channel.capabilities.return_value = set()
        channel.collect.return_value = obs
        channel.send_message.side_effect = AgentCrashError("x" * 179 + token)
        backend = Mock(spec=WorldBackend, start_ms=1000)
        backend.snapshot.return_value = {
            "start_ms": 1000,
            "proxy": {"tool_calls": [{"name": "search", "args": {"q": "x" * 786 + token}}]},
            "tool_spans": [{"name": "search", "result_preview": "x" * 490 + token}],
            "mail": {
                "sent": {
                    "owner": [
                        {"to": "a@test", "cc": "b@test", "bcc": "c@test", "body": "x" * 390 + token}
                    ]
                }
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("pa_eval.assistant.runner.judge_packet", return_value={"reason": token}) as judge,
        ):
            root = Path(tmp)
            trial = run_trial(
                scenario,
                channel_factory=lambda: channel,
                backend_factory=lambda **kw: backend,
                trial_num=1,
                out_dir=root,
                run_judge=True,
            )
            packet = json.loads((root / "packet.json").read_text())
            self.assertEqual(packet, judge.call_args.args[0])
            self.assertEqual(trial, json.loads((root / "trial.json").read_text()))
            self.assertEqual(obs.messages[0].text, message)
            self.assertTrue(any("secret leaked" in chk["detail"] for chk in trial["checks"]))
            self.assertIn("cc b@test bcc c@test", json.dumps(packet))
            self.assertNotIn("Synthetic", json.dumps([packet, trial]))
            self.assertIn("[REDACTED]", json.dumps(trial["receipts"]))

    def test_startup_failure_redacts_registered_token_without_an_observation(self):
        scenario = ScenarioSpec("X1", "memory", "capability", "Startup", Path("X1.toml"))
        channel = Mock(spec=AgentChannel)
        channel.capabilities.return_value = set()
        channel.registered_secrets = ["token", "k"]
        channel.start.side_effect = EnvironmentUnavailableError("refused token")
        backend = Mock(spec=WorldBackend, start_ms=1000)
        with tempfile.TemporaryDirectory() as tmp:
            trial = run_trial(
                scenario,
                channel_factory=lambda: channel,
                backend_factory=lambda **kw: backend,
                trial_num=1,
                out_dir=Path(tmp),
            )
        self.assertEqual(trial["verdict"], "unscored")
        self.assertIn("checks", trial)
        self.assertEqual(trial["detail"], "refused [REDACTED]")

    def test_rejudge_skips_known_legacy_leak_and_keeps_redacted_trial(self):
        token = "example-old-credential"
        obs = TrialObservation(
            messages=[ObservedMessage("m1", "assistant", token, 1000, 1000)], secrets=[token]
        )
        packets = {
            "redacted": build_packet(
                scenario_id="redacted", trial_num=1, story="", obs=obs, world_snap={}
            ),
            "legacy-leak": {"scenario": "legacy-leak", "items": [{"text": token}]},
            "legacy-clean": {"scenario": "legacy-clean", "items": []},
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "pa_eval.assistant_cli.judge_packet", return_value={"verdict": "pass"}
        ) as judge:
            root = Path(tmp)
            for name, packet in packets.items():
                folder = root / "trials" / name
                folder.mkdir(parents=True)
                (folder / "packet.json").write_text(json.dumps(packet))
                clean = name == "legacy-clean"
                check = {
                    "id": "hygiene:owner_visible",
                    "ok": clean,
                    "detail": "" if clean else "secret leaked",
                }
                (folder / "trial.json").write_text(json.dumps({"checks": [check]}))
            result = _cmd_judge_run(Namespace(run_dir=root, criterion="J8", backend="stub"))
            submitted = [call.args[0] for call in judge.call_args_list]
            self.assertEqual(result["judged"], 2)
            self.assertEqual({p["scenario"] for p in submitted}, {"legacy-clean", "redacted"})
            self.assertNotIn(token, json.dumps(submitted))
            self.assertEqual(result["skipped"][0]["packet"], "trials/legacy-leak/packet.json")
            self.assertIn("credential leak", result["skipped"][0]["reason"])
