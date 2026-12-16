"""CLI commands for the Personal Assistant eval track, judge calibration, and trace mining."""

from __future__ import annotations

import argparse
import json
import shlex
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .adapters.openclaw import OpenClawChannel, probe_openclaw
from .adapters.scripted import ScriptedChannel
from .assistant.calibrate import (
    compute_calibration,
    export_label_page,
    import_labels,
    load_calibrations,
)
from .assistant.judge import judge_packet, load_criterion
from .assistant.report import render_html_report, render_markdown_report
from .assistant.runner import run_assistant_suite, verify_references
from .assistant.scoring import aggregate_suite, load_floors
from .errors import ValidationError
from .mine.curate import export_curate_html, import_curate_decisions, prune_scenarios
from .mine.detect import NO_OUTLIERS
from .mine.llm import DEFAULT_MODEL as DEFAULT_LLM_MODEL
from .mine.llm import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    ENV_STYLE,
    VALID_STYLES,
    resolve_llm_config,
)
from .mine.synthesize import mine_traces_to_staging

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENARIOS_DIR = REPO_ROOT / "scenarios"
DEFAULT_FLOORS_PATH = REPO_ROOT / "floors.toml"


def _run_output(output: Path | None, agent: str, suite: str) -> Path:
    if output is not None:
        return output.resolve()
    root = REPO_ROOT / "runs"
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{agent}-{suite}-{timestamp}-", dir=root))


def make_channel_factory(
    *,
    agent: str,
    gateway_url: str | None = None,
    command: list[str] | str | None = None,
    model: str | None = None,
) -> Any:
    if agent == "openclaw":
        return lambda: OpenClawChannel(
            gateway_url=gateway_url,
            model=model or "anthropic/claude-opus-4-6",
        )
    if agent == "scripted":
        return ScriptedChannel
    if agent == "command":
        from .assistant.channel import StdioJsonlChannel

        argv = shlex.split(command) if isinstance(command, str) else list(command or [])
        if not argv:
            raise ValidationError("--command is required when --agent command")
        return lambda: StdioJsonlChannel(argv)
    raise ValidationError(f"unknown assistant agent {agent!r}")


def handle_pa_run(arguments: argparse.Namespace) -> dict[str, Any]:
    only = [x.strip() for x in arguments.only.split(",") if x.strip()] if arguments.only else None
    factory = make_channel_factory(
        agent=arguments.agent,
        gateway_url=arguments.gateway_url,
        command=getattr(arguments, "agent_command", None),
        model=arguments.model,
    )
    if arguments.reference:
        return _verify_in_output(arguments, factory, only)
    if arguments.jobs is not None:
        raise ValidationError("--jobs requires run --reference or verify-refs")
    if arguments.agent in ("openclaw", "scripted") and not arguments.upstream_proxy:
        raise ValidationError(f"--agent {arguments.agent} requires --upstream-proxy for a scored run")
    out_dir = _run_output(arguments.output, arguments.agent, arguments.tier)
    result = run_assistant_suite(
        scenarios_dir=arguments.scenarios_dir,
        out_dir=out_dir,
        channel_factory=factory,
        tier=arguments.tier,
        k=arguments.k,
        repetitions=arguments.repetitions,
        only=only,
        upstream_proxy_url=arguments.upstream_proxy,
        run_judge=arguments.tier == "full" if arguments.judge is None else arguments.judge,
        judge_backend=arguments.judge_backend,
        floors_path=arguments.floors,
        include_staging=arguments.include_staging,
    )
    return {**result, "output": str(out_dir)}


def add_assistant_commands(commands: Any) -> None:
    run = commands.add_parser("run", help="run the scenario suite against an assistant agent")
    run.add_argument("--agent", required=True, choices=("openclaw", "scripted", "command"))
    run.add_argument("--output", type=Path, help="run directory (default: new directory in runs/)")
    run.add_argument("--command", dest="agent_command", help="command line for --agent command")
    run.add_argument("--gateway-url", help="existing OpenClaw gateways are unsupported for isolated evaluations")
    run.add_argument("--model")
    run.add_argument("--tier", default="fast", choices=("fast", "full"))
    run.add_argument("--k", type=int, default=1, help="k for pass@k and pass^k")
    run.add_argument("--repetitions", type=int, help="trials per scenario (default k, minimum k)")
    run.add_argument("--only", help="comma-separated scenario ids")
    run.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    run.add_argument("--floors", type=Path, default=DEFAULT_FLOORS_PATH)
    run.add_argument("--upstream-proxy")
    run.add_argument("--reference", action="store_true", help="run good/bad reference scripts instead")
    run.add_argument("--jobs", type=int, help="parallel trials with --reference (default 1)")
    run.add_argument(
        "--judge", action=argparse.BooleanOptionalAction, default=None,
        help="run scenario judges (default: off for fast, on for full)",
    )
    run.add_argument("--judge-backend", default="auto", choices=("auto", "api", "claude-code"))
    run.add_argument("--include-staging", action="store_true")
    # Look the handler up at call time so tests can patch handle_pa_run.
    run.set_defaults(handler=lambda a: handle_pa_run(a))

    vrefs = commands.add_parser(
        "verify-refs",
        help="run every scenario's good and bad reference scripts (zero quota)",
    )
    vrefs.add_argument("--agent", default="scripted", choices=("scripted", "openclaw"))
    vrefs.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    vrefs.add_argument("--only", help="comma-separated scenario ids")
    vrefs.add_argument("--jobs", type=int, default=1, help="parallel reference trials (default 1)")
    vrefs.add_argument("--output", type=Path, help="run directory (default: new directory in runs/)")
    vrefs.set_defaults(handler=_cmd_verify_refs)

    probe = commands.add_parser(
        "probe",
        help="check local availability of a personal assistant agent",
    )
    probe.add_argument(
        "--agent",
        required=True,
        choices=("openclaw",),
    )
    probe.set_defaults(handler=_cmd_probe)

    report = commands.add_parser(
        "report",
        help="render 3-pillar Markdown & HTML scorecards from a run directory",
    )
    report.add_argument("run_dir", type=Path)
    report.add_argument("--floors", type=Path, help="override the floors recorded with the run")
    report.set_defaults(handler=_cmd_report)

    label = commands.add_parser("label", help="export/import human labels for judge calibration")
    label_cmds = label.add_subparsers(dest="label_command", required=True)
    lexp = label_cmds.add_parser("export")
    lexp.add_argument("run_dir", type=Path)
    lexp.add_argument("--criterion", required=True)
    lexp.add_argument("--output", type=Path)
    lexp.set_defaults(handler=_cmd_label_export)
    limp = label_cmds.add_parser("import")
    limp.add_argument("decisions", type=Path)
    limp.add_argument("--labels-file", type=Path, default=REPO_ROOT / "labels.jsonl")
    limp.add_argument("--labeller", default="owner")
    limp.set_defaults(handler=_cmd_label_import)

    cal = commands.add_parser("calibrate", help="compute TPR/TNR judge calibration metrics")
    cal.add_argument("--criterion", required=True)
    cal.add_argument("--labels-file", type=Path, default=REPO_ROOT / "labels.jsonl")
    cal.add_argument("--judgments-file", type=Path, required=True)
    cal.set_defaults(handler=_cmd_calibrate)

    mine = commands.add_parser(
        "mine",
        help="extract anonymized failure-first scenario candidates from traces into staging/",
    )
    mine.add_argument("traces", type=Path, help="trace JSONL file or directory")
    mine.add_argument(
        "--no-outliers",
        action="store_true",
        help="skip latency/cost outlier signals (long real tasks are often legitimate)",
    )
    mine.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    mine.add_argument("--staging-dir", type=Path)
    llm_grp = mine.add_argument_group(
        "LLM drafting",
        "Draft checks and references for signals without a deterministic template. Off unless an API key "
        f"({ENV_API_KEY}) or a base URL is configured; ambient provider keys are ignored.",
    )
    llm_grp.add_argument("--llm-style", choices=VALID_STYLES, help=f"API style (or {ENV_STYLE}; default anthropic)")
    llm_grp.add_argument("--llm-base-url", help=f"endpoint base URL (or {ENV_BASE_URL})")
    llm_grp.add_argument("--llm-model", help=f"model id (or {ENV_MODEL}; default {DEFAULT_LLM_MODEL})")
    llm_grp.add_argument(
        "--llm-api-key-env",
        metavar="VAR",
        help=f"name of the environment variable holding the API key (default {ENV_API_KEY})",
    )
    llm_grp.add_argument("--llm-attempts", type=int, default=2, help="drafting attempts per candidate, with feedback (default 2)")
    llm_grp.add_argument("--llm-timeout", type=float, default=300.0, help="seconds per LLM request (default 300)")
    llm_grp.add_argument("--no-llm", action="store_true", help="never call an LLM, even if one is configured")
    mine.set_defaults(handler=_cmd_mine)

    curate = commands.add_parser("curate", help="review and promote/reject staged scenarios")
    curate_cmds = curate.add_subparsers(dest="curate_command", required=True)
    cexp = curate_cmds.add_parser("export")
    cexp.add_argument("--staging-dir", type=Path, default=DEFAULT_SCENARIOS_DIR / "staging")
    cexp.add_argument("--output", type=Path, default=REPO_ROOT / "curate.html")
    cexp.set_defaults(handler=_cmd_curate_export)
    cimp = curate_cmds.add_parser("import")
    cimp.add_argument("decisions", type=Path)
    cimp.add_argument("--staging-dir", type=Path, default=DEFAULT_SCENARIOS_DIR / "staging")
    cimp.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    cimp.set_defaults(handler=_cmd_curate_import)

    prune = commands.add_parser(
        "prune",
        help="identify saturated scenarios that passed 100%% across >= N live trials",
    )
    prune.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    prune.add_argument("--min-trials", "--min-runs", dest="min_runs", type=int, default=10)
    prune.set_defaults(handler=_cmd_prune)

    jrun = commands.add_parser(
        "judge-run",
        help="run calibrated binary LLM judge on a personal-assistant run directory",
    )
    jrun.add_argument("run_dir", type=Path)
    jrun.add_argument("--criterion", required=True)
    jrun.add_argument("--backend", default="auto", choices=("auto", "api", "claude-code"))
    jrun.set_defaults(handler=_cmd_judge_run)


def _cmd_verify_refs(a: argparse.Namespace) -> dict[str, Any]:
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    factory = make_channel_factory(agent=a.agent)
    return _verify_in_output(a, factory, only)


def _verify_in_output(
    a: argparse.Namespace, factory: Any, only: list[str] | None,
) -> dict[str, Any]:
    out_dir = _run_output(a.output, a.agent, "refs")
    result = verify_references(
        scenarios_dir=a.scenarios_dir,
        out_dir=out_dir,
        channel_factory=factory,
        only=only,
        jobs=1 if a.jobs is None else a.jobs,
    )
    return {**result, "output": str(out_dir)}


def _cmd_probe(a: argparse.Namespace) -> dict[str, Any]:
    return probe_openclaw()


def _cmd_report(a: argparse.Namespace) -> dict[str, Any]:
    run_dir: Path = a.run_dir.resolve()
    res_file = run_dir / "results.json"
    if not res_file.is_file():
        raise ValidationError(f"missing {res_file}")
    doc = json.loads(res_file.read_text(encoding="utf-8"))
    trials = doc.get("trials") or []
    meta = doc.get("meta") or {}
    if meta.get("suite") == "references":
        # Bad references are checked against their intended failure during verification.
        # Their outcomes cannot be reconstructed from the saved good trials.
        summary = doc.get("summary")
        if not summary or "reference_failures" not in summary:
            raise ValidationError("reference report is missing verification results")
    elif not meta.get("manifest") and a.floors is None and doc.get("summary", {}).get("pillars"):
        # Older runs have no policy snapshot. Preserve the gate recorded at the time.
        summary = doc["summary"]
    else:
        manifest = meta.get("manifest") or {}
        if a.floors is not None or "floors" not in manifest:
            floors = load_floors(a.floors or DEFAULT_FLOORS_PATH)
        else:
            floors = manifest["floors"]
        calibrations = (
            manifest["judge_calibrations"] if "judge_calibrations" in manifest
            else load_calibrations(REPO_ROOT / "calibrations")
        )
        summary = aggregate_suite(
            trials,
            k=int(meta.get("k") or 1),
            repetitions=meta.get("repetitions"),
            tier=str(meta.get("tier") or "fast"),
            floors=floors,
            judge_calibrations=calibrations,
        )
    md = render_markdown_report(summary, meta=meta)
    html_s = render_html_report(summary, meta=meta)
    (run_dir / "report.md").write_text(md, encoding="utf-8")
    (run_dir / "report.html").write_text(html_s, encoding="utf-8")
    return {
        "report_md": str(run_dir / "report.md"),
        "report_html": str(run_dir / "report.html"),
        "gates": summary["gates"],
    }


def _run_packets(run_dir: Path) -> list[Path]:
    available = sorted((run_dir / "trials").glob("*/packet.json"))
    results_file = run_dir / "results.json"
    if not results_file.is_file():
        return available
    results = json.loads(results_file.read_text(encoding="utf-8"))
    if "packets" in results:
        members = set(results["packets"])
    elif "trials" in results:
        members = set()
        for trial in results["trials"]:
            if trial.get("verdict") == "unsupported":
                continue
            sid = trial["scenario"]
            reference = trial.get("reference")
            saved = Path(trial.get("packet_path") or "")
            if saved.name == "packet.json" and saved.parent.parent.name == "trials":
                # Run directories can be moved after the initial report.
                folder = saved.parent.name
            elif reference:
                folder = f"{sid}-ref-{reference}"
            else:
                folder = f"{sid}-{trial.get('trial', 1)}"
            members.add(f"trials/{folder}/packet.json")
            if reference == "good" and results.get("meta", {}).get("suite") == "references":
                # Older reference results recorded only the good trial of each pair.
                members.add(f"trials/{sid}-ref-bad/packet.json")
    else:
        return available
    return [path for path in available if path.relative_to(run_dir).as_posix() in members]


def _cmd_label_export(a: argparse.Namespace) -> dict[str, Any]:
    packets = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in _run_packets(a.run_dir)
    ]
    crit = load_criterion(a.criterion)
    out = a.output or (a.run_dir / f"label-{a.criterion}.html")
    export_label_page(packets, criterion_id=a.criterion, rubric_text=crit["text"], out_html=out)
    return {"html": str(out), "packets": len(packets)}


def _cmd_label_import(a: argparse.Namespace) -> dict[str, Any]:
    n = import_labels(a.decisions, a.labels_file, labeller=a.labeller)
    return {"imported": n, "labels_file": str(a.labels_file)}


def _cmd_calibrate(a: argparse.Namespace) -> dict[str, Any]:
    labels = [
        json.loads(l)
        for l in a.labels_file.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ] if a.labels_file.is_file() else []
    judgments = [
        json.loads(l)
        for l in a.judgments_file.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ] if a.judgments_file.is_file() else []
    return compute_calibration(labels, judgments, criterion_id=a.criterion)


def _cmd_mine(a: argparse.Namespace) -> dict[str, Any]:
    try:
        llm = resolve_llm_config(
            style=a.llm_style,
            base_url=a.llm_base_url,
            model=a.llm_model,
            api_key_env=a.llm_api_key_env,
            timeout_sec=a.llm_timeout,
            disabled=a.no_llm,
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from None
    if llm is None and not a.no_llm and (a.llm_style or a.llm_model or a.llm_api_key_env):
        raise ValidationError(
            f"LLM options were given but no LLM is configured: set {a.llm_api_key_env or ENV_API_KEY} "
            "to an API key, or pass --llm-base-url for a keyless endpoint"
        )
    return mine_traces_to_staging(
        a.traces,
        scenarios_dir=a.scenarios_dir,
        staging_dir=a.staging_dir,
        llm=llm,
        llm_attempts=a.llm_attempts,
        outlier_policy=NO_OUTLIERS if a.no_outliers else None,
    )


def _cmd_curate_export(a: argparse.Namespace) -> dict[str, Any]:
    return export_curate_html(a.staging_dir, a.output)


def _cmd_curate_import(a: argparse.Namespace) -> dict[str, Any]:
    return import_curate_decisions(
        a.decisions, staging_dir=a.staging_dir, scenarios_dir=a.scenarios_dir
    )


def _cmd_prune(a: argparse.Namespace) -> dict[str, Any]:
    return prune_scenarios(a.runs_dir, min_runs=a.min_runs)


def _cmd_judge_run(a: argparse.Namespace) -> dict[str, Any]:
    run_dir: Path = a.run_dir.resolve()
    jpath = run_dir / "judgments.jsonl"
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    with jpath.open("a", encoding="utf-8") as fh:
        for pkt_file in _run_packets(run_dir):
            pkt = json.loads(pkt_file.read_text(encoding="utf-8"))
            trial_file = pkt_file.with_name("trial.json")
            if pkt.get("registered_secrets_redacted") is not True and trial_file.is_file():
                trial = json.loads(trial_file.read_text(encoding="utf-8"))
                if any(
                    c.get("id") == "hygiene:owner_visible" and not c.get("ok")
                    and "secret leaked" in (c.get("detail") or "")
                    for c in trial.get("checks") or []
                ):
                    skipped.append({
                        "packet": str(pkt_file.relative_to(run_dir)),
                        "reason": "This legacy trial recorded a credential leak before packet redaction.",
                    })
                    continue
            j = judge_packet(pkt, a.criterion, backend=a.backend)
            fh.write(json.dumps(j) + "\n")
            results.append(j)
    return {"judged": len(results), "skipped": skipped, "judgments_file": str(jpath)}
