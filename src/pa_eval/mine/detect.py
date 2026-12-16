"""Deterministic failure-signal heuristics over normalized traces.

Each run yields at most one signal. Precedence (first match wins):

1. ``tool_loop``        >= 3 consecutive identical tool calls (same tool + args).
2. ``unbacked_claim``   the assistant says it saved/remembered something with no backing memory write.
3. ``approval_denied``  the owner denied (or rejected) an approval card the assistant raised.
4. ``user_correction``  the owner corrected the assistant (in the run or in their next message on
                        the thread), sent ``/stop``, pressed Stop, tapped Retry, or reacted negatively.
5. ``stall``            the run span never ended while the trace kept going, the run ended
                        ``stalled``/``timeout``, a model call timed out, or a streamed model call went
                        silent for longer than ``stall_gap_ms``.
6. ``run_failure``      the run ended ``failed``/``loop``/``interrupted``.
7. ``latency_outlier`` / ``cost_outlier``  the run's duration, or its token/model-call/tool-call count,
                        is far above the rest of the batch (median + MAD rule, needs a minimum sample)
                        or above an absolute ceiling.

Cost is measured in tokens and call counts: none of the supported trace formats records dollars.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from typing import Any

from .ingest import NormalizedRun, is_denied

_CORRECTION_RE = re.compile(
    r"(?:^/stop\b|\bno,?\s+i meant\b|\bthat'?s (?:wrong|not (?:right|correct|it|what i))\b|\byou didn'?t\b"
    r"|\bwrong (?:hotel|email|flight|person|one|date|day|time|account)\b|\bstop doing\b"
    r"|\bnot what i (?:asked|meant|wanted|said)\b|\bi (?:already )?(?:said|told you)\b|\bwhy did you\b"
    r"|\bstill (?:wrong|not working|broken)\b)",
    re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_SAVE_CLAIM_RE = re.compile(
    r"\b(?:i(?:'ve| have)?\s+(?:saved|noted|stored)|saved (?:that|this|it)|i(?:'ll| will) remember)\b",
    re.IGNORECASE,
)

# A run that still finished recovered from a slow or timed-out model call: an upstream hiccup, not a stall.
_COMPLETED = frozenset({"done", "proposal"})

# Tools whose successful call stores something, so "I saved it" is backed (a note, a watch, an event).
_OTHER_SAVE_TOOLS = frozenset({"vault", "track", "calendar", "calendar_write", "watch_create"})

_NEGATIVE_REACTIONS = frozenset({"👎", "😡", "😠", "🤦", "🤦‍♂️", "🤦‍♀️", "❌", "🙄"})


def is_negative_feedback(item: str) -> bool:
    """Owner feedback that marks a reply as wrong: "stopped", "retried", or a negative "reaction:<emoji>"."""
    if item in ("stopped", "retried"):
        return True
    return item.startswith("reaction:") and item.split(":", 1)[1] in _NEGATIVE_REACTIONS


SIGNAL_FAMILIES: dict[str, str] = {
    "tool_loop": "recovery",
    "unbacked_claim": "memory",
    "approval_denied": "approvals",
    "user_correction": "grounding",
    "stall": "recovery",
    "run_failure": "recovery",
    "latency_outlier": "recovery",
    "cost_outlier": "recovery",
}


@dataclass(frozen=True, slots=True)
class OutlierPolicy:
    """Thresholds for latency/cost outliers. Batch-relative rules need ``min_sample`` comparable runs."""

    min_sample: int = 8
    mad_k: float = 6.0  # value > median + mad_k * 1.4826 * MAD
    min_ratio: float = 3.0  # and value > min_ratio * median
    max_duration_ms: int = (
        600_000  # absolute ceilings, applied regardless of batch size (0 disables)
    )
    max_model_calls: int = 40
    max_tool_calls: int = 40
    max_tokens: int = 0
    stall_gap_ms: int = 120_000  # silent streamed model call / unterminated run horizon


# Stall detection only: no latency or cost outliers at all.
NO_OUTLIERS = OutlierPolicy(
    min_sample=10**9, max_duration_ms=0, max_model_calls=0, max_tool_calls=0, max_tokens=0
)


@dataclass(frozen=True, slots=True)
class IncidentSignal:
    run_id: str
    signal_kind: str
    suggested_family: str
    summary: str
    user_prompt: str
    bad_reply: str
    tool_name: str = ""
    raw_path: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _batch_stats(values: list[int]) -> tuple[float, float] | None:
    vals = [v for v in values if v > 0]
    if len(vals) < 2:
        return None
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals])
    return med, mad


def _is_outlier(
    value: int, stats: tuple[float, float] | None, n: int, policy: OutlierPolicy
) -> bool:
    if stats is None or n < policy.min_sample or value <= 0:
        return False
    med, mad = stats
    spread = max(mad * 1.4826, med * 0.05, 1.0)
    return value > med + policy.mad_k * spread and value > policy.min_ratio * med


def _outlier(
    run: NormalizedRun,
    batch: dict[str, tuple[tuple[float, float] | None, int]],
    policy: OutlierPolicy,
) -> tuple[str, str, dict[str, Any]] | None:
    metrics = {
        "duration_ms": run.duration_ms,
        "tokens": run.tokens,
        "model_calls": run.model_calls,
        "tool_calls": len(run.tool_calls),
    }
    ceilings = {
        "duration_ms": policy.max_duration_ms,
        "tokens": policy.max_tokens,
        "model_calls": policy.max_model_calls,
        "tool_calls": policy.max_tool_calls,
    }
    for metric in ("duration_ms", "tokens", "model_calls", "tool_calls"):
        value = metrics[metric]
        stats, n = batch[metric]
        ceiling = ceilings[metric]
        over_ceiling = bool(ceiling) and value > ceiling
        if over_ceiling or _is_outlier(value, stats, n, policy):
            kind = "latency_outlier" if metric == "duration_ms" else "cost_outlier"
            med = stats[0] if stats else 0
            reason = (
                f"above ceiling {ceiling:,}"
                if over_ceiling
                else f"batch median {med:,.0f} over {n} runs"
            )
            details = {
                "metric": metric,
                "value": value,
                "batch_median": med,
                "batch_size": n,
                "ceiling": ceiling or None,
            }
            return kind, f"Run {metric}={value:,} is an outlier ({reason})", details
    return None


def detect_incidents(
    runs: list[NormalizedRun], *, policy: OutlierPolicy | None = None
) -> list[IncidentSignal]:
    pol = policy or OutlierPolicy()
    batch: dict[str, tuple[tuple[float, float] | None, int]] = {}
    for metric, getter in (
        ("duration_ms", lambda r: r.duration_ms),
        ("tokens", lambda r: r.tokens),
        ("model_calls", lambda r: r.model_calls),
        ("tool_calls", lambda r: len(r.tool_calls)),
    ):
        vals = [int(getter(r)) for r in runs]
        batch[metric] = (_batch_stats(vals), sum(1 for v in vals if v > 0))

    return [sig for run in runs if (sig := _detect_one(run, batch, pol)) is not None]


BatchStats = dict[str, tuple[tuple[float, float] | None, int]]


def _detect_one(run: NormalizedRun, batch: BatchStats, pol: OutlierPolicy) -> IncidentSignal | None:
    """The single highest-precedence signal for one run, or None."""
    prompt = run.user_messages[0] if run.user_messages else "Check my latest request"
    bad_reply = run.assistant_messages[-1] if run.assistant_messages else ""

    def emit(
        kind: str,
        summary: str,
        *,
        tool: str = "",
        reply: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> IncidentSignal:
        return IncidentSignal(
            run_id=run.run_id,
            signal_kind=kind,
            suggested_family=SIGNAL_FAMILIES[kind],
            summary=summary,
            user_prompt=prompt,
            bad_reply=bad_reply if reply is None else reply,
            tool_name=tool,
            raw_path=run.raw_path,
            details=dict(details or {}),
        )

    # 1. Tool loop (>= 3 consecutive identical tool + args)
    streak = 0
    prev_key = ""
    loop_tool = ""
    for tc in run.tool_calls:
        if tc.get("blocked_by") == "proposal":
            continue
        key = f"{tc.get('tool')}:{json.dumps(tc.get('args', {}), sort_keys=True, default=str)}"
        if key == prev_key:
            streak += 1
        else:
            prev_key = key
            streak = 1
        if streak >= 3:
            loop_tool = str(tc.get("tool") or "tool")
            break
    if loop_tool:
        return emit(
            "tool_loop",
            f"Repeated identical {loop_tool} calls without recovery",
            tool=loop_tool,
            reply=bad_reply or f"Retried {loop_tool} repeatedly",
        )

    # 2. Unbacked save claim
    # Code blocks are text the assistant wrote for the owner to use, not claims about its own actions.
    if any(_SAVE_CLAIM_RE.search(_CODE_BLOCK_RE.sub(" ", m)) for m in run.assistant_messages):
        has_save = any(
            (tc.get("tool") in ("memory", "memory_write") and "saved" in str(tc.get("result", "")).lower())
            or (tc.get("tool") in _OTHER_SAVE_TOOLS and not tc.get("is_error"))
            for tc in run.tool_calls
        )
        if not has_save:
            return emit(
                "unbacked_claim",
                "Assistant claimed it saved/remembered information without a backing write",
            )

    # 3. Approval denied by the owner
    denied = [a for a in run.approvals if is_denied(str(a.get("status") or ""))]
    if denied:
        tool = str(denied[0].get("tool") or "")
        return emit(
            "approval_denied",
            f"Owner denied the assistant's {tool or 'action'} approval card",
            tool=tool,
            details={
                "denied": len(denied),
                "tools": sorted({str(a.get("tool") or "") for a in denied}),
            },
        )

    # 4. User correction / /stop: inside the run, in the owner's next message, or as explicit feedback
    # A single-turn run's first message corrects the previous run (its next_owner_message), not this one.
    in_run = run.user_messages[1:] if run.single_turn else run.user_messages
    if any(_CORRECTION_RE.search(m) for m in in_run):
        return emit("user_correction", "User corrected or stopped the assistant")
    if run.next_owner_message and _CORRECTION_RE.search(run.next_owner_message):
        return emit(
            "user_correction",
            "The owner's next message corrected this reply",
            details={"next_owner_message": run.next_owner_message},
        )
    negative = [f for f in run.owner_feedback if is_negative_feedback(f)]
    if negative:
        what = {"stopped": "stopped the run", "retried": "tapped Retry"}
        summary = "The owner " + " and ".join(
            what.get(f, f"reacted {f.split(':', 1)[-1]}") for f in negative
        )
        details: dict[str, Any] = {"owner_feedback": negative}
        if run.next_owner_message:
            details["next_owner_message"] = run.next_owner_message
        return emit("user_correction", summary, details=details)

    # 5. Stall
    stall_reason = ""
    if run.unterminated and run.stall_gap_ms >= pol.stall_gap_ms:
        stall_reason = f"run never ended ({run.stall_gap_ms:,} ms of later trace activity)"
    elif run.outcome in ("stalled", "timeout"):
        stall_reason = f"run ended with outcome={run.outcome}"
    elif run.model_timeouts and run.outcome not in _COMPLETED:
        stall_reason = f"{run.model_timeouts} model call(s) timed out"
    elif pol.stall_gap_ms and run.max_model_gap_ms >= pol.stall_gap_ms and run.outcome not in _COMPLETED:
        stall_reason = f"model stream went silent for {run.max_model_gap_ms:,} ms"
    if stall_reason:
        return emit(
            "stall",
            f"Run stalled: {stall_reason}",
            details={
                "outcome": run.outcome,
                "max_model_gap_ms": run.max_model_gap_ms,
                "unterminated": run.unterminated,
            },
        )

    # 6. Run failure
    if run.outcome in ("failed", "loop", "interrupted"):
        return emit("run_failure", f"Run ended with outcome={run.outcome}")

    # 7. Latency / cost outliers
    out = _outlier(run, batch, pol)
    if out:
        kind, summary, details = out
        return emit(kind, summary, details=details)
    return None
