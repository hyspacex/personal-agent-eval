"""Signal rules and evidence limits that apply to any trace source (fictional runs)."""

from __future__ import annotations

import unittest

from pa_eval.mine.detect import NO_OUTLIERS, detect_incidents, is_negative_feedback
from pa_eval.mine.draft import build_evidence
from pa_eval.mine.ingest import NormalizedRun
from pa_eval.mine.synthesize import scrub_pii


def _run(**kw) -> NormalizedRun:
    base = {
        "run_id": "r1",
        "source": "custom",
        "user_messages": ["Book a table for two at Lumen on Friday"],
        "assistant_messages": ["Booked Lumen for Saturday at 7."],
    }
    base.update(kw)
    return NormalizedRun(**base)


def _kinds(run: NormalizedRun) -> list[str]:
    return [s.signal_kind for s in detect_incidents([run], policy=NO_OUTLIERS)]


class SignalTests(unittest.TestCase):
    def test_next_owner_message_correction_is_blamed_on_this_reply(self) -> None:
        run = _run(next_owner_message="No, I meant Friday, not Saturday")
        sig = detect_incidents([run], policy=NO_OUTLIERS)[0]
        self.assertEqual(sig.signal_kind, "user_correction")
        self.assertEqual(sig.details["next_owner_message"], "No, I meant Friday, not Saturday")

    def test_single_turn_run_is_not_blamed_for_its_own_correction(self) -> None:
        correction = _run(user_messages=["No, I meant Friday"], assistant_messages=["Moved it."])
        self.assertEqual(_kinds(correction), ["user_correction"])  # multi-turn: the run holds both
        correction.single_turn = True
        self.assertEqual(_kinds(correction), [])

    def test_negative_feedback(self) -> None:
        self.assertTrue(is_negative_feedback("stopped"))
        self.assertTrue(is_negative_feedback("retried"))
        self.assertTrue(is_negative_feedback("reaction:👎"))
        self.assertFalse(is_negative_feedback("reaction:👍"))
        sig = detect_incidents([_run(owner_feedback=["retried"])], policy=NO_OUTLIERS)[0]
        self.assertEqual((sig.signal_kind, sig.summary), ("user_correction", "The owner tapped Retry"))
        self.assertEqual(_kinds(_run(owner_feedback=["reaction:👍"])), [])

    def test_save_wording_inside_a_code_block_is_not_a_claim(self) -> None:
        prompt = "Paste this:\n```text\nReview it and report where you saved it.\n```"
        self.assertEqual(_kinds(_run(assistant_messages=[prompt])), [])
        self.assertEqual(_kinds(_run(assistant_messages=["Done, I saved it."])), ["unbacked_claim"])

    def test_save_backed_by_a_note_watch_or_event_write(self) -> None:
        for tool in ("vault", "track", "calendar"):
            run = _run(
                assistant_messages=["Done, I saved it."],
                tool_calls=[{"tool": tool, "args": {}, "result": "ok", "is_error": False}],
            )
            self.assertEqual(_kinds(run), [], tool)

    def test_recovered_model_timeout_is_not_a_stall(self) -> None:
        self.assertEqual(_kinds(_run(model_timeouts=1, outcome="done")), [])
        self.assertEqual(_kinds(_run(model_timeouts=1, outcome="failed")), ["stall"])
        self.assertEqual(_kinds(_run(max_model_gap_ms=300_000, outcome="proposal")), [])

    def test_no_outliers_policy_turns_off_cost_and_latency_signals(self) -> None:
        runs = [_run(run_id=f"r{i}", duration_ms=1000, tokens=100) for i in range(10)]
        runs.append(_run(run_id="big", duration_ms=900_000, tokens=10**6))
        self.assertIn("big", {s.run_id for s in detect_incidents(runs)})
        self.assertEqual(detect_incidents(runs, policy=NO_OUTLIERS), [])


class EvidenceTests(unittest.TestCase):
    def test_only_modelable_tool_text_reaches_the_drafter(self) -> None:
        run = _run(
            next_owner_message="No, I meant Friday",
            trigger="owner",
            tool_calls=[
                {"tool": "bash", "args": {"cmd": "cat ~/.env"}, "result": "KEY=abc", "is_error": False},
                {"tool": "email", "args": {"q": "invoice"}, "result": "2 messages", "is_error": False},
            ],
        )
        sig = detect_incidents([run], policy=NO_OUTLIERS)[0]
        ev = build_evidence(sig, run, scrub_pii)
        self.assertEqual(ev["tool_calls"][0], {"tool": "bash", "is_error": False})
        self.assertEqual(ev["tool_calls"][1]["result"], "2 messages")
        self.assertEqual(ev["trigger"], "owner")

    def test_url_query_strings_are_scrubbed(self) -> None:
        self.assertEqual(
            scrub_pii("open https://calendar.example/r/event?eid=c2VjcmV0 now"),
            "open https://calendar.example/r/event now",
        )


if __name__ == "__main__":
    unittest.main()
