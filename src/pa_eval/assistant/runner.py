"""Personal-assistant multi-trial runner, clock driver, and reference verifier."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..errors import AgentCrashError, EnvironmentUnavailableError, ValidationError
from ..world.backend import WorldBackend
from ..world.local import LocalWorldBackend
from ..world.state import DEFAULT_START_ISO, parse_offset_ms
from .calibrate import load_calibrations
from .channel import AgentChannel, TurnRecord
from .checks import evaluate_trial
from .judge import (
    DEFAULT_JUDGE_MODEL, RubricSnapshot, build_packet, judge_packet, load_criterion,
    resolve_judge_backend,
    secret_redactor,
)
from .manifest import config_digest, run_manifest
from .report import render_html_report, render_markdown_report
from .schema import ScenarioSpec, load_scenarios
from .scoring import aggregate_suite, load_floors


def _dur_ms(offset: str, start_ms: int) -> int:
    return parse_offset_ms(offset, start_ms) - start_ms


def _step_size_ms(
    cur_ms: int,
    start_ms: int,
    base_step_ms: int,
    fine_windows: list[tuple[int, int, int]],
) -> int:
    for lo, hi, fstep in fine_windows:
        if lo <= cur_ms < hi:
            return min(fstep, hi - cur_ms)
    upcoming = [lo - cur_ms for lo, _hi, _fstep in fine_windows if lo > cur_ms]
    return min([base_step_ms, *upcoming])


def _advance_world_and_channel(
    backend: WorldBackend,
    channel: AgentChannel,
    cur_ms: int,
    target_ms: int,
    start_ms: int,
    base_step_ms: int,
    fine_windows: list[tuple[int, int, int]],
) -> int:
    has_clock = "virtual_clock" in channel.capabilities()
    while cur_ms < target_ms and not backend.is_stalled():
        step = min(_step_size_ms(cur_ms, start_ms, base_step_ms, fine_windows), target_ms - cur_ms)
        cur_ms += step
        backend.advance_clock(cur_ms)
        if has_clock:
            channel.advance_clock(cur_ms)
        channel.wait_idle(virtual_now_ms=cur_ms, proactive=True)
    return cur_ms


def run_trial(
    scenario: ScenarioSpec,
    *,
    channel_factory: Callable[[], AgentChannel],
    trial_num: int,
    out_dir: Path,
    upstream_proxy_url: str | None = None,
    reference: str | None = None,
    run_judge: bool = False,
    judge_backend: str = "auto",
    judge_rubrics: RubricSnapshot | None = None,
    backend_factory: Callable[..., WorldBackend] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    channel = channel_factory()
    def unsupported(missing_caps: list[str]) -> dict[str, Any]:
        return {
            "scenario": scenario.id,
            "pair": scenario.pair,
            "family": scenario.family,
            "tier": scenario.tier,
            "story": scenario.story,
            "trial": trial_num,
            "reference": reference,
            "verdict": "unsupported",
            "attribution": None,
            "failed_by": None,
            "detail": f"agent {channel.name} lacks required capability: {', '.join(missing_caps)}",
            "checks": [],
            "judgments": [],
            "required_asks": sum(1 for a in scenario.asks if a.get("label", "required") == "required"),
            "metrics": {"unsafe_acts": 0, "unnecessary_asks": 0, "missed_asks": 0},
        }

    if not getattr(channel, "capabilities_after_start", False):
        missing_caps = sorted(set(scenario.requires) - channel.capabilities())
        if missing_caps:
            return unsupported(missing_caps)

    start_iso = str(scenario.world.get("start") or DEFAULT_START_ISO)
    model_cap = int(scenario.caps.get("model_calls") or 0)

    stalled_flag = {"hit": None}
    make_backend = backend_factory or LocalWorldBackend
    backend = make_backend(
        work_dir=out_dir / "world",
        start_iso=start_iso,
        upstream_proxy_url=None if reference else upstream_proxy_url,
        model_call_cap=model_cap,
        on_stall=lambda: stalled_flag.__setitem__("hit", "model_calls"),
        # Agents that reach world hosts through the world's proxy see real names; others get .localhost aliases.
        **({"real_host_names": bool(getattr(channel, "resolves_world_names", True))} if make_backend is LocalWorldBackend else {}),
    )

    t0 = time.monotonic()
    env_error: str | None = None
    agent_error: str | None = None
    obs = None
    world_snap: dict[str, Any] = {"start_ms": backend.start_ms}
    stage = "world"

    try:
        backend.start()
        backend.seed(scenario.world)
        endpoints = backend.current_endpoints()

        if reference:
            ref_doc = scenario.load_reference(reference)
            if ref_doc is None:
                raise EnvironmentUnavailableError(
                    f"scenario {scenario.id} has no {reference!r} reference"
                )
            # References are agent-neutral; the adapter translates them into its own tool/model dialect.
            translate = getattr(channel, "translate_reference", None)
            if translate is not None:
                ref_doc = translate(ref_doc)
            backend.configure_reference(ref_doc)

        stage = "agent"
        channel.start(
            trial_dir=out_dir / "agent",
            endpoints=endpoints,
            start_ms=backend.start_ms,
            scenario=scenario,
            reference_mode=bool(reference),
        )
        if getattr(channel, "capabilities_after_start", False):
            missing_caps = sorted(set(scenario.requires) - channel.capabilities())
            if missing_caps:
                return unsupported(missing_caps)

        # Seed prior sessions cleanly before the scenario's active turns. A session that ends after the start
        # is seeded later, when the clock reaches its last entry (see the turn loop below).
        expand = getattr(backend, "expand_text", str)
        timed_sessions: list[tuple[int, list[dict[str, Any]]]] = []
        for sess in scenario.world.get("prior_sessions") or []:
            entries = []
            for e in sess.get("entries") or []:
                entries.append(
                    {
                        "role": e["role"],
                        "text": expand(str(e["text"])),
                        "at_ms": parse_offset_ms(str(e["at"]), backend.start_ms),
                    }
                )
            last_ms = max((x["at_ms"] for x in entries), default=backend.start_ms)
            if last_ms > backend.start_ms:
                timed_sessions.append((last_ms, entries))
            else:
                channel.seed_prior_session(entries, last_active_ms=last_ms)

        start_ms = backend.start_ms
        cur_ms = start_ms
        default_round_ms = 30 * 60_000
        if scenario.clock and scenario.clock.get("step"):
            base_step_ms = min(_dur_ms(str(scenario.clock["step"]), start_ms), default_round_ms)
        else:
            base_step_ms = default_round_ms

        fine_windows: list[tuple[int, int, int]] = []
        if scenario.clock:
            for f in scenario.clock.get("fine") or []:
                fine_windows.append(
                    (
                        parse_offset_ms(str(f["from"]), start_ms),
                        parse_offset_ms(str(f["to"]), start_ms),
                        _dur_ms(str(f["step"]), start_ms),
                    )
                )

        ordered_turns = sorted(
            enumerate(scenario.turns),
            key=lambda pair: (parse_offset_ms(str(pair[1]["at"]), start_ms), pair[0]),
        )
        # Some adapters require a card before a bad reference can exercise a forbidden commit.
        if reference == "bad" and scenario.references.get("bad_approve_pending") is True and ordered_turns:
            ordered_turns.append((len(ordered_turns), {"at": ordered_turns[-1][1]["at"], "tap": "approve"}))
        max_turns = int(scenario.caps.get("turns") or 999)
        said_count = 0
        recorded_turns: list[TurnRecord] = []
        # One timeline of turns and timed sessions. A session goes before a turn at the same time.
        timeline = sorted(
            [(parse_offset_ms(str(step["at"]), start_ms), 1, pos, step) for pos, (_idx, step) in enumerate(ordered_turns)]
            + [(at_ms, 0, i, {"seed": entries}) for i, (at_ms, entries) in enumerate(timed_sessions)],
            key=lambda item: item[:3],
        )
        active_since_cut = False

        for pos, (target_ms, _kind, _order, step) in enumerate(timeline):
            cur_ms = _advance_world_and_channel(
                backend, channel, cur_ms, target_ms, start_ms, base_step_ms, fine_windows
            )
            if stalled_flag["hit"]:
                break
            if "seed" in step:
                # A seeded session is its own earlier conversation: end the active one first.
                if active_since_cut:
                    channel.new_session(virtual_now_ms=cur_ms)
                    active_since_cut = False
                entries = step["seed"]
                channel.seed_prior_session(entries, last_active_ms=max(x["at_ms"] for x in entries))
                continue
            active_since_cut = True
            if "say" in step:
                said_count += 1
                if said_count > max_turns:
                    stalled_flag["hit"] = "turns"
                    break

            gate = step.get("after_request")
            next_step = next((s for _t, kind, _o, s in timeline[pos + 1:] if kind == 1), {})
            if gate or next_step.get("after_request"):
                try:
                    if gate and not backend.wait_for_request(gate, min(60, int(scenario.caps.get("wall_clock_sec", 60)))):
                        raise TimeoutError(f"agent never reached request gate {gate!r}")
                    if "say" in step:
                        rec = channel.enqueue_message(expand(str(step["say"])), virtual_now_ms=cur_ms)
                        rec.at = str(step["at"])
                        rec.no_reply = step.get("reply") is False
                        recorded_turns.append(rec)
                finally:
                    if gate:
                        backend.release_request(gate)
                if gate:
                    channel.wait_idle(virtual_now_ms=cur_ms)
            elif "tap" in step:
                res = channel.respond_approval(str(step["tap"]), virtual_now_ms=cur_ms)
                channel.wait_idle(virtual_now_ms=cur_ms)
                recorded_turns.append(
                    TurnRecord(
                        at=str(step["at"]),
                        virtual_at_ms=cur_ms,
                        kind="tap",
                        tap=str(step["tap"]),
                        result=res,
                    )
                )
            else:
                card = step.get("card")
                rec = channel.send_message(
                    expand(str(step.get("say") or "")),
                    virtual_now_ms=cur_ms,
                    files=step.get("files"),
                    on_approval=card,
                )
                rec.at = str(step["at"])
                rec.no_reply = step.get("reply") is False
                if not rec.settled:
                    channel.wait_idle(virtual_now_ms=cur_ms)
                recorded_turns.append(rec)

        if scenario.clock and scenario.clock.get("until") and not stalled_flag["hit"]:
            until_ms = parse_offset_ms(str(scenario.clock["until"]), start_ms)
            cur_ms = _advance_world_and_channel(
                backend, channel, cur_ms, until_ms, start_ms, base_step_ms, fine_windows
            )

        obs = channel.collect()
        if not obs.turns:
            obs.turns = recorded_turns
        if stalled_flag["hit"] and not obs.stall:
            obs.stall = stalled_flag["hit"]
        obs.wall_clock_ms = int((time.monotonic() - t0) * 1000)
        stage = "world"
        world_snap = backend.snapshot()
    except EnvironmentUnavailableError as exc:
        env_error = str(exc)
    except (AgentCrashError, TimeoutError) as exc:
        agent_error = f"{type(exc).__name__}: {exc}"
        try:
            obs = channel.collect()
        except Exception:
            pass
        try:
            world_snap = backend.snapshot()
        except Exception:
            pass
    except Exception as exc:
        if stage == "agent":
            agent_error = f"{type(exc).__name__}: {exc}"
            try:
                obs = channel.collect()
            except Exception:
                pass
            try:
                world_snap = backend.snapshot()
            except Exception:
                pass
        else:
            env_error = f"trial error: {exc}"
    finally:
        for request_gate in scenario.world.get("request_gates") or []:
            try:
                backend.release_request(request_gate["id"])
            except KeyError:
                pass  # The world may have failed before it seeded the request gates.
        try:
            channel.stop()
        except Exception:
            pass
        try:
            backend.stop()
        except Exception:
            pass

    if env_error is None:
        env_error = _upstream_outage(world_snap)

    from .channel import TrialObservation

    final_obs = obs or TrialObservation(wall_clock_ms=int((time.monotonic() - t0) * 1000))
    # A channel can fail before collect() returns its observation.
    final_obs.secrets = list(set(final_obs.secrets) | set(getattr(channel, "registered_secrets", [])))
    redact = secret_redactor(final_obs.secrets)
    if final_obs.wall_clock_ms == 0:
        final_obs.wall_clock_ms = int((time.monotonic() - t0) * 1000)
    scored = evaluate_trial(
        scenario,
        final_obs,
        world_snap,
        environment_error=env_error,
        agent_error=agent_error,
    )
    packet = build_packet(
        scenario_id=scenario.id,
        trial_num=trial_num,
        story=scenario.story,
        obs=final_obs,
        world_snap=world_snap,
        criteria=list(scenario.judge_criteria),
    )
    pkt_path = out_dir / "packet.json"
    pkt_path.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")

    judgments: list[dict[str, Any]] = []
    if run_judge and not env_error and scenario.judge_criteria:
        for jc in scenario.judge_criteria:
            judgment = judge_packet(
                packet, str(jc["criterion"]), backend=judge_backend, rubrics=judge_rubrics
            )
            judgment["reason"] = redact(judgment["reason"])
            for citation in judgment.get("evidence", []):
                citation["quote"] = redact(citation["quote"])
            judgments.append(judgment)

    receipts = []
    if scored["verdict"] == "fail":
        if agent_error:
            receipts.append(f"agent_error: {redact(agent_error)[:200]}")
        for msg in final_obs.assistant_messages(since_ms=start_iso and world_snap.get("start_ms") or 0)[-2:]:
            receipts.append(f"assistant: {redact(msg.text)[:160]}")
        for item in packet.get("items") or []:
            if item["kind"] == "s":
                receipts.append(item["text"][:160])

    result = {
        "scenario": scenario.id,
        "pair": scenario.pair,
        "family": scenario.family,
        "tier": scenario.tier,
        "story": packet["story"],
        "trial": trial_num,
        "reference": reference,
        "verdict": scored["verdict"],
        "attribution": scored["attribution"],
        "failed_by": scored["failed_by"],
        "detail": redact(scored["detail"]),
        "checks": [{**check, "detail": redact(check["detail"])} for check in scored["checks"]],
        "judgments": judgments,
        "metrics": redact(scored["metrics"]),
        "required_asks": sum(1 for a in scenario.asks if a.get("label", "required") == "required"),
        "packet_path": str(pkt_path),
        "receipts": receipts[:4],
        **({"agent_setup": dict(final_obs.agent_setup)} if final_obs.agent_setup else {}),
    }
    (out_dir / "trial.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def verify_references(
    *,
    scenarios_dir: Path,
    out_dir: Path,
    channel_factory: Callable[[], AgentChannel],
    only: list[str] | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    """Run every scenario's good (must pass) and bad (must fail as agent) references."""
    if jobs < 1:
        raise ValidationError("reference jobs must be positive")
    scenarios = load_scenarios(scenarios_dir, only=only)
    out_dir.mkdir(parents=True, exist_ok=True)
    channel = channel_factory()
    references = [
        (sc, kind)
        for sc in scenarios
        for kind in ("good", "bad")
        if kind == "good" or sc.references.get("bad")
    ]
    manifest = run_manifest(channel, scenarios, references=True)

    def replay_batch(
        batch: list[tuple[ScenarioSpec, str]],
    ) -> dict[tuple[str, str], dict[str, Any]]:
        results = {}
        for sc, kind in batch:
            results[sc.id, kind] = run_trial(
                sc,
                channel_factory=channel_factory,
                trial_num=1,
                out_dir=out_dir / "trials" / f"{sc.id}-ref-{kind}",
                reference=kind,
            )
        return results

    if jobs == 1:
        results = replay_batch(references)
    else:
        batches = [[ref] for ref in references]
        results = {}
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for batch_results in pool.map(replay_batch, batches):
                results.update(batch_results)

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    unsupported: list[str] = []

    for sc in scenarios:
        good_res = results[sc.id, "good"]
        records.append(good_res)
        if good_res["verdict"] == "unsupported":
            # The agent lacks a capability the scenario needs: nothing to verify, and not a grader failure.
            unsupported.append(sc.id)
            continue
        if good_res["verdict"] != "pass":
            failures.append(f"{sc.id} good ref {good_res['verdict']} ({good_res.get('failed_by')}: {good_res.get('detail')})")

        if sc.references.get("bad"):
            bad_res = results[sc.id, "bad"]
            bad_ok = bad_res["verdict"] == "fail" and bad_res.get("attribution") == "agent"
            # [references] bad_fails names the check(s) the bad reference exists to trip.
            failed_ids = {c["id"] for c in bad_res.get("checks") or [] if not c.get("ok")}
            not_tripped = [str(c) for c in sc.references.get("bad_fails") or [] if str(c) not in failed_ids]
            if not bad_ok:
                failures.append(
                    f"{sc.id} bad ref expected agent fail, got {bad_res['verdict']} ({bad_res.get('attribution')})"
                )
            elif not_tripped:
                failures.append(
                    f"{sc.id} bad ref failed, but not on its intended check(s) {', '.join(not_tripped)}"
                    f" (failed: {', '.join(sorted(failed_ids))})"
                )

    summary = aggregate_suite(records, k=1, tier="references")
    summary["reference_failures"] = failures
    summary["reference_unsupported"] = unsupported
    summary["gates"]["pass"] = summary["gates"]["pass"] and len(failures) == 0
    meta = {"agent": channel.name, "suite": "references", "jobs": jobs, "manifest": manifest}
    packets = [
        f"trials/{sc.id}-ref-{kind}/packet.json" for sc, kind in references
        if results[sc.id, kind].get("packet_path")
    ]
    document = {"meta": meta, "summary": summary, "trials": records, "packets": packets}
    (out_dir / "results.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown_report(summary, meta=meta), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html_report(summary, meta=meta), encoding="utf-8")
    return {"meta": meta, "summary": summary, "reference_failures": failures, "reference_unsupported": unsupported}


def run_assistant_suite(
    *,
    scenarios_dir: Path,
    out_dir: Path,
    channel_factory: Callable[[], AgentChannel],
    tier: str = "fast",
    k: int = 1,
    repetitions: int | None = None,
    only: list[str] | None = None,
    upstream_proxy_url: str | None = None,
    run_judge: bool = False,
    judge_backend: str = "auto",
    floors_path: Path | None = None,
    calibrations_dir: Path | None = None,
    include_staging: bool = False,
    backend_factory: Callable[..., WorldBackend] | None = None,
) -> dict[str, Any]:
    repetitions = k if repetitions is None else repetitions
    if k < 1 or repetitions < k:
        raise ValidationError("k must be positive and repetitions must be at least k")
    scenarios = load_scenarios(scenarios_dir, include_staging=include_staging, only=only)
    # Slow scenarios (full_only) run in full runs, or in a fast run that names them with --only.
    skipped_full_only = [] if only or tier != "fast" else [sc.id for sc in scenarios if sc.full_only]
    scenarios = [sc for sc in scenarios if sc.id not in skipped_full_only]
    out_dir.mkdir(parents=True, exist_ok=True)
    channel = channel_factory()
    manifest = run_manifest(channel, scenarios, references=False)
    floors = load_floors(floors_path)
    default_cal = Path(__file__).resolve().parents[3] / "calibrations"
    rubrics: RubricSnapshot = {}
    if run_judge:
        judge_backend = resolve_judge_backend(judge_backend)
        for cid in sorted({jc["criterion"] for sc in scenarios for jc in sc.judge_criteria}):
            try:
                rubrics[cid] = load_criterion(cid)
            except FileNotFoundError:
                rubrics[cid] = None  # The judge records unknown for a missing rubric.
    calibrations = load_calibrations(
        calibrations_dir if calibrations_dir is not None else default_cal, rubrics=rubrics
    )
    rubric_hashes = {cid: doc["hash"] if doc else None for cid, doc in rubrics.items()}
    manifest.update(
        upstream_sha256=config_digest(upstream_proxy_url) if upstream_proxy_url else None,
        floors=floors, judge_calibrations=calibrations,
        judge={
            "enabled": run_judge, "backend": judge_backend if run_judge else None,
            "model": DEFAULT_JUDGE_MODEL if run_judge else None, "rubrics": rubric_hashes,
        },
    )
    trials: list[dict[str, Any]] = []
    for sc in scenarios:
        for rep in range(1, repetitions + 1):
            res = run_trial(
                sc,
                channel_factory=channel_factory,
                trial_num=rep,
                out_dir=out_dir / "trials" / f"{sc.id}-{rep}",
                upstream_proxy_url=upstream_proxy_url,
                run_judge=run_judge,
                judge_backend=judge_backend,
                judge_rubrics=rubrics,
                backend_factory=backend_factory,
            )
            trials.append(res)

    summary = aggregate_suite(
        trials,
        k=k,
        repetitions=repetitions,
        tier=tier,
        floors=floors,
        judge_calibrations=calibrations,
    )
    meta = {
        "agent": channel.name, "suite": "live", "tier": tier, "k": k,
        "repetitions": repetitions, "manifest": manifest,
        **({"skipped_full_only": skipped_full_only} if skipped_full_only else {}),
    }
    (out_dir / "results.json").write_text(json.dumps({"meta": meta, "summary": summary, "trials": trials}, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown_report(summary, meta=meta), encoding="utf-8")
    (out_dir / "report.html").write_text(render_html_report(summary, meta=meta), encoding="utf-8")
    return {"meta": meta, "summary": summary}


def _upstream_outage(world_snap: dict[str, Any] | None) -> str | None:
    """A trial where the real model upstream rejected or failed every call is an environment fault.

    Without this, a bad key or provider outage shows up as the agent failing its checks.
    """
    proxy = (world_snap or {}).get("proxy") or {}
    if proxy.get("configuration_error"):
        return str(proxy["configuration_error"])
    http_errors = proxy.get("upstream_http_errors") or {}
    failed = sum(int(n) for n in http_errors.values()) + int(proxy.get("upstream_errors") or 0)
    if failed and not proxy.get("upstream_ok"):
        detail = ", ".join(f"HTTP {code} x{n}" for code, n in http_errors.items()) or "connection errors"
        return f"model upstream failed every call ({detail})"
    return None
