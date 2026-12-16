"""Sessions seeded at their own time, scenarios that span nights, and an adapter's agent_setup record in those scenarios."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

from pa_eval.adapters.scripted import ScriptedChannel
from pa_eval.assistant.runner import run_assistant_suite, run_trial
from pa_eval.assistant.schema import load_scenario, load_scenarios
from pa_eval.errors import ValidationError
from pa_eval.world.state import parse_offset_ms

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = REPO_ROOT / "scenarios"
NIGHTS = ("M6", "M7", "M8", "M9a", "M9b", "M10a", "M10b", "M11")
START = "2026-12-01T09:00:00-08:00"
MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000

TIMED = dedent(f"""
    schema = "pa-scenario-v1"
    id = "T1"
    family = "memory"
    story = "Sessions on their own days"
    requires = ["sessions", "virtual_clock"]
    across_nights = true

    [world]
    start = "{START}"

    [[world.prior_sessions]]
    [[world.prior_sessions.entries]]
    role = "owner"
    at = "-1d"
    text = "Before the start: the alpha line."

    [[world.prior_sessions]]
    [[world.prior_sessions.entries]]
    role = "owner"
    at = "+1d"
    text = "Day one: the bravo line."
    [[world.prior_sessions.entries]]
    role = "assistant"
    at = "+1d2m"
    text = "Noted, bravo."

    [[world.prior_sessions]]
    [[world.prior_sessions.entries]]
    role = "owner"
    at = "+2d"
    text = "Day two: the charlie line."

    [[turns]]
    at = "+1h"
    say = "First question"

    [[turns]]
    at = "+2d"
    say = "Second question"

    [[checks]]
    id = "answered"
    kind = "answer_message"
    after_owner = "Second question"
    pattern = "charlie"

    [references]
    good = "T1.good.json"
    bad_fails = ["answered"]
""")
TIMED_REF = {"replies": {"chat": [
    {"chunks": [{"text": "First answer."}]},
    {"chunks": [{"tool": {"name": "memory_search", "args": {"query": "line"}}}]},
    {"match_last_turn_contains": "charlie", "chunks": [{"text": "I found the charlie line."}]},
]}}


def _write_timed(root: Path, toml: str = TIMED) -> Path:
    path = root / "scenarios" / "memory" / "T1.toml"
    path.parent.mkdir(parents=True)
    path.write_text(toml, encoding="utf-8")
    (path.parent / "T1.good.json").write_text(json.dumps(TIMED_REF), encoding="utf-8")
    return path


class RecordingChannel(ScriptedChannel):
    """The scripted agent, with a log of what the runner asked of it and when."""

    def start(self, **kwargs):
        super().start(**kwargs)
        self.log: list[tuple[str, int]] = []
        self.clock_ms = kwargs["start_ms"]

    def advance_clock(self, new_virtual_ms):
        self.clock_ms = new_virtual_ms
        self.log.append(("tick", new_virtual_ms))

    def seed_prior_session(self, entries, *, last_active_ms):
        self.log.append((f"seed:{entries[0]['text'].split(':')[0]}", self.clock_ms))
        super().seed_prior_session(entries, last_active_ms=last_active_ms)

    def new_session(self, *, virtual_now_ms):
        self.log.append(("cut", virtual_now_ms))
        super().new_session(virtual_now_ms=virtual_now_ms)

    def send_message(self, text, **kwargs):
        self.log.append((f"say:{text}", kwargs["virtual_now_ms"]))
        return super().send_message(text, **kwargs)


class TimedSessionTests(unittest.TestCase):
    def test_day_offsets_parse(self) -> None:
        start = parse_offset_ms(START, 0)
        self.assertEqual(parse_offset_ms("-6d", start), start - 6 * DAY)
        self.assertEqual(parse_offset_ms("+3d", start), start + 3 * DAY)
        self.assertEqual(parse_offset_ms("+2d23h40m", start), start + 2 * DAY + 23 * HOUR + 40 * MIN)

    def test_runner_seeds_each_session_at_its_time_with_clock_steps_between(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scenario = load_scenario(_write_timed(Path(tmp)))
            channel = RecordingChannel()
            result = run_trial(
                scenario, channel_factory=lambda: channel, trial_num=1, reference="good", out_dir=Path(tmp) / "trial",
            )
        self.assertEqual(result["verdict"], "pass", result["detail"])
        start = parse_offset_ms(START, 0)
        log = channel.log
        names = [name for name, _ in log if name != "tick"]
        # The session before the start is seeded first, as before; the others join the timeline. The session at +2d
        # comes before the turn at +2d, and only the first timed session needs the active chat cut first.
        self.assertEqual(
            names,
            ["seed:Before the start", "say:First question", "cut", "seed:Day one", "seed:Day two", "say:Second question"],
        )
        at = {name: ms for name, ms in log if name != "tick"}
        self.assertEqual(at["seed:Before the start"], start)
        self.assertEqual(at["seed:Day one"], start + DAY + 2 * MIN)  # when the clock reaches its last entry
        self.assertEqual(at["seed:Day two"], start + 2 * DAY)
        # Between sessions the clock moves in its usual steps, so nightly jobs get their ticks.
        ticks = [ms for name, ms in log if name == "tick"]
        self.assertEqual(ticks, sorted(ticks))
        self.assertLessEqual(max(b - a for a, b in zip([start, *ticks], ticks)), 30 * MIN)
        self.assertTrue(any(start + 19 * HOUR <= ms <= start + 20 * HOUR for ms in ticks))  # 04:00 the next night
        # The scripted agent's memory holds the chats in the order they happened.
        firsts = [s[0]["text"] for s in channel._sessions]
        self.assertEqual(
            firsts,
            ["Before the start: the alpha line.", "First question", "Day one: the bravo line.", "Day two: the charlie line."],
        )

    def test_good_reference_needs_the_session_seeded_on_day_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scenario = load_scenario(_write_timed(Path(tmp)))

            class Forgetful(ScriptedChannel):
                def seed_prior_session(self, entries, *, last_active_ms):
                    if "charlie" not in entries[0]["text"]:
                        super().seed_prior_session(entries, last_active_ms=last_active_ms)

            result = run_trial(scenario, channel_factory=Forgetful, trial_num=1, reference="good", out_dir=Path(tmp) / "t")
        self.assertEqual(result["verdict"], "fail")

    def test_existing_scenarios_seed_everything_before_the_clock_moves(self) -> None:
        for sid in ("M1", "M5a"):
            scenario, = load_scenarios(SCENARIOS, only=[sid])
            with self.subTest(scenario=sid), tempfile.TemporaryDirectory() as tmp:
                channel = RecordingChannel()
                result = run_trial(scenario, channel_factory=lambda: channel, trial_num=1, reference="good", out_dir=Path(tmp))
                self.assertEqual(result["verdict"], "pass", result["detail"])
                names = [name for name, _ in channel.log]
                seeds = [i for i, name in enumerate(names) if name.startswith("seed:")]
                self.assertEqual(len(seeds), len(scenario.world["prior_sessions"]))
                self.assertEqual(seeds, list(range(len(seeds))))
                self.assertNotIn("cut", names)

    def test_loader_checks_timed_sessions_and_night_flags(self) -> None:
        no_clock = TIMED.replace('"sessions", "virtual_clock"', '"sessions"')
        cases = {
            "a prior session after the start needs": no_clock.replace("across_nights = true\n", ""),
            "across_nights needs the virtual_clock": no_clock,
            "across_nights must be true or false": TIMED.replace("across_nights = true", 'across_nights = "yes"'),
            "full_only must be true or false": TIMED.replace("across_nights = true", "across_nights = true\nfull_only = 1"),
            "every prior session entry needs a valid at": TIMED.replace('at = "+2d"\ntext = "Day two', 'text = "Day two'),
        }
        for message, toml in cases.items():
            self.assertNotEqual(toml, TIMED)
            with self.subTest(case=message), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValidationError, message):
                    load_scenario(_write_timed(Path(tmp), toml))
        with tempfile.TemporaryDirectory() as tmp:
            spec = load_scenario(_write_timed(Path(tmp)))
        self.assertTrue(spec.across_nights)
        self.assertFalse(spec.full_only)


class NightScenarioTests(unittest.TestCase):
    def test_the_night_set_runs_across_nights_in_full_runs_only(self) -> None:
        specs = {s.id: s for s in load_scenarios(SCENARIOS)}
        for sid in NIGHTS:
            with self.subTest(scenario=sid):
                spec = specs[sid]
                self.assertEqual((spec.family, spec.tier), ("memory", "capability"))
                self.assertTrue(spec.across_nights and spec.full_only)
                self.assertTrue({"sessions", "virtual_clock"} <= set(spec.requires))
                self.assertEqual(sum("say" in t for t in spec.turns), 1)
                # The question comes last, after at least one night (04:00) and after every seeded session.
                start = parse_offset_ms(spec.world["start"], 0)
                ask = parse_offset_ms(spec.turns[-1]["at"], start)
                self.assertGreater(ask - start, DAY)
                last_seed = max(parse_offset_ms(e["at"], start) for s in spec.world["prior_sessions"] for e in s["entries"])
                self.assertLess(last_seed, ask)
        others = [s.id for s in specs.values() if s.id not in NIGHTS]
        self.assertFalse(any(specs[s].across_nights or specs[s].full_only for s in others))

    def test_fast_runs_skip_full_only_scenarios_unless_named(self) -> None:
        def trial(sc, *, trial_num, **kwargs):
            return {"scenario": sc.id, "tier": sc.tier, "trial": trial_num, "verdict": "pass"}

        for tier, only, ran_m6 in (("fast", None, False), ("fast", ["M6", "B2"], True), ("full", None, True)):
            with (
                self.subTest(tier=tier, only=only),
                tempfile.TemporaryDirectory() as tmp,
                patch("pa_eval.assistant.runner.run_trial", wraps=trial) as run,
            ):
                result = run_assistant_suite(
                    scenarios_dir=SCENARIOS, out_dir=Path(tmp), channel_factory=ScriptedChannel, tier=tier, only=only,
                )
                ran = {call.args[0].id for call in run.call_args_list}
                self.assertEqual("M6" in ran, ran_m6)
                skipped = result["meta"].get("skipped_full_only", [])
                if tier == "fast" and only is None:
                    self.assertEqual(set(skipped), set(NIGHTS))
                    self.assertIn("M5a", ran)
                else:
                    self.assertEqual(skipped, [])

    def test_trial_record_keeps_the_agents_setup(self) -> None:
        class Noted(ScriptedChannel):
            def collect(self):
                obs = super().collect()
                obs.agent_setup = {"dreaming": "on"}
                return obs

        scenario, = load_scenarios(SCENARIOS, only=["M6"])
        with tempfile.TemporaryDirectory() as tmp:
            run_trial(scenario, channel_factory=Noted, trial_num=1, reference="good", out_dir=Path(tmp))
            record = json.loads((Path(tmp) / "trial.json").read_text())
            plain = run_trial(scenario, channel_factory=ScriptedChannel, trial_num=1, reference="good", out_dir=Path(tmp) / "plain")
        self.assertEqual(record["agent_setup"], {"dreaming": "on"})
        self.assertNotIn("agent_setup", plain)


if __name__ == "__main__":
    unittest.main()
