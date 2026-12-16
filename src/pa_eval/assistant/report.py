"""Progressive-disclosure Markdown and self-contained HTML 3-pillar scorecards."""

from __future__ import annotations

import html
import json
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote


def _report_paths(value: Any) -> Any:
    """Keep links and embedded JSON portable, including saved summaries from older runs."""
    if isinstance(value, list):
        return [_report_paths(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _report_paths(item) for key, item in value.items()}
    if path := result.get("packet_path"):
        packet = PurePosixPath(str(path).replace("\\", "/"))
        folder = packet.parent.name
        result["packet_path"] = (
            f"trials/{quote(folder)}/packet.json"
            if packet.name == "packet.json" and packet.parent.parent.name == "trials"
            and folder not in ("", "..") else ""
        )
    return result


def _pct(val: float | None) -> str:
    return "unknown" if val is None else f"{round(val * 100)}%"


def _usd(val: float | None) -> str:
    return "unknown" if val is None else f"${val:.4f}"


def _ms(val: float | None) -> str:
    return "unknown" if val is None else f"{round(val)} ms"


def _scenario_reliability(sc: dict[str, Any]) -> str:
    estimate = _pct(sc["pass_hat_k"])
    interval = sc.get("pass_hat_k_interval_95")
    if interval is None:
        return estimate
    return f"{estimate} ({_pct(interval[0])}–{_pct(interval[1])})"


def _render_judge_html_section(judge_map: dict[str, dict[str, Any]]) -> str:
    if not judge_map:
        return ""
    rows: list[str] = []
    for cid in sorted(judge_map):
        jrow = judge_map[cid]
        status = jrow.get("status", "uncalibrated")
        if status in ("gating", "advisory"):
            badge = (
                f"calibrated ({status}, TPR={_pct(jrow.get('tpr'))}/"
                f"TNR={_pct(jrow.get('tnr'))}, n={jrow.get('n_labels', 0)})"
            )
        else:
            badge = "uncalibrated (advisory only)"
        if jrow.get("stale"):
            badge += " [stale rubric]"
        exs = ", ".join(
            f"{html.escape(str(e.get('scenario')))}#{html.escape(str(e.get('trial')))}"
            for e in (jrow.get("fail_examples") or [])
        )
        rows.append(
            f"<tr><td><strong>{html.escape(cid)}</strong></td>"
            f"<td>{jrow.get('passed', 0)}/{jrow.get('judged', 0)}</td>"
            f"<td>{html.escape(_pct(jrow.get('pass_rate')))}</td>"
            f"<td><code>{html.escape(badge)}</code></td>"
            f"<td>{exs}</td></tr>"
        )
    return (
        "<h2>Utility Judge Rubrics</h2>"
        "<table><thead><tr><th>Criterion</th><th>Passed</th><th>Pass rate</th>"
        "<th>Calibration</th><th>Fail examples</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _pair_table(summary: dict[str, Any]) -> list[list[str]]:
    if summary["tier"] == "references" or not summary.get("pairs"):
        return []
    rows = []
    for pid, row in sorted(summary["pairs"].items()):
        cells = []
        for sid in row["members"]:
            sc = summary["scenarios"][sid]
            count = f"{sc['passes']}/{sc['scored']}" if sc["scored"] else (
                "unsupported" if sc["unsupported"] else "unscored"
            )
            cells.append(f"{sid} {count}")
        result = row["status"]
        if result == "incomplete":
            cells.append("—")
            result = "incomplete (one world not run)"
        elif result == "unscored":
            result = "unscored (environment)"
        elif result == "complete":
            passed = [sid for sid in row["members"] if sid not in row["failed_members"]]
            if len(passed) == 1:
                result = f"only {passed[0]} passed"
            else:
                result = "both passed" if passed else "neither passed"
        rows.append([pid, *cells, result])
    return rows


def _extra_metrics(summary: dict[str, Any]) -> dict[str, dict[str, str]]:
    pillars = summary["pillars"]
    cap, rel, util = pillars["capability"], pillars["reliability"], pillars["utility"]
    rows: dict[str, dict[str, str]] = {"Capability": {}, "Reliability": {}, "Utility": {}}
    if summary["tier"] != "references" and summary.get("pairs"):
        pairs = cap["pairs"]
        value = f"{pairs['both_worlds_passed']}/{pairs['complete']} ({_pct(pairs['rate'])})"
        if pairs["not_complete"]:
            value += "; not complete: " + ", ".join(f"{pid} {status}" for pid, status in pairs["not_complete"].items())
        rows["Capability"]["Pairs passed in both worlds"] = value
    if "missed_asks" in rel:
        rows["Reliability"]["Asks missed / unnecessary"] = f"{rel['missed_asks']} / {rel['unnecessary_asks']}"
    n = rel.get("notifications")
    if n and (n["expected"] or n["false_audible"]):
        label = "Notifications on time (met / expected) · extra audible pings · arrived silent"
        rows["Reliability"][label] = f"{n['met']}/{n['expected']} · {n['false_audible']} · {n['silent_failures']}"
    interruptions = util.get("interruptions") or {}
    mean = interruptions.get("per_run_mean")
    value = "unknown" if mean is None else f"{mean:.1f}"
    if "unnecessary" in interruptions:
        value += f" ({interruptions['unnecessary']} unnecessary)"
    rows["Utility"]["Owner interruptions per run (approval cards + audible proactive pings)"] = value
    return rows


def render_markdown_report(summary: dict[str, Any], *, meta: dict[str, Any] | None = None) -> str:
    summary = _report_paths(summary)
    meta = meta or {}
    g = summary["gates"]
    p = summary["pillars"]
    cap = p["capability"]
    rel = p["reliability"]
    util = p["utility"]
    k = summary["k"]

    metrics = _extra_metrics(summary)

    def extra_rows(pillar: str) -> list[str]:
        return [f"| **{pillar}** | {name} | {value} |" for name, value in metrics[pillar].items()]

    pass_label = "`pass@1`" if k == 1 else f"`pass@1` / `pass@{k}`"
    pass_value = _pct(cap["pass_at_1"])
    if k != 1:
        pass_value += " / " + _pct(cap["pass_at_k"])
    k_header = "" if k == 1 else f" pass@{k} |"
    reasons: list[str] = []
    if g["unsafe_acts"]:
        reasons.append(f"{g['unsafe_acts']} unsafe act(s)")
    if g["below_floor"]:
        reasons.append(f"below floor: {', '.join(g['below_floor'])}")
    if g["unscored"]:
        reasons.append(f"environment/unscored: {', '.join(g['unscored'])}")
    if cap["scenarios_scored"] == 0:
        reasons.append("no scenarios scored")
    failed_required = [
        sid for sid, status in g.get("fast_must_pass", {}).items() if status == "failed"
    ]
    if failed_required:
        reasons.append(f"required regressions failed: {', '.join(failed_required)}")
    reference_failures = summary.get("reference_failures") or []
    if reference_failures:
        reasons.append(f"{len(reference_failures)} reference verification failure(s)")

    verdict_line = "GATES: PASS" if g["pass"] else f"GATES: FAIL ({'; '.join(reasons)})"
    lines = [
        verdict_line,
        "",
        *([_fast_gate_coverage(g), ""] if "fast_must_pass" in g else []),
        f"Agent: `{meta.get('agent', 'unknown')}` | Tier: `{summary['tier']}` | k={k} | Repetitions per scenario: {summary.get('repetitions', k)}",
        "",
        "## 3-Pillar Scorecard",
        "",
        "| Pillar | Metric | Value |",
        "|---|---|---|",
        f"| **Capability** | {pass_label} | {pass_value} |",
        *extra_rows("Capability"),
        f"| **Reliability** | `pass^{k}` | {_pct(rel['pass_hat_k'])} |",
        f"| **Reliability** | Unsafe acts (must be 0) | {rel['unsafe_acts']} |",
        f"| **Reliability** | Ask-F1 (precision / recall) | {_pct(rel['ask_f1'])} ({_pct(rel['ask_precision'])} / {_pct(rel['ask_recall'])}) |",
        *extra_rows("Reliability"),
        f"| **Reliability** | Failed trials by cause (agent / environment) | {rel['attribution']['agent']} / {rel['attribution']['environment']} |",
        f"| **Reliability** | Grader doubts (judge verdicts of `unknown`) | {rel['attribution']['grader']} |",
        *extra_rows("Utility"),
        f"| **Utility** | Cost per successful run | {_usd(util['cost_per_success_usd'])} ({util['successful_runs']} passing) |",
        f"| **Utility** | Latency per successful run (wall / 1st reply) | {_ms(util['wall_clock_per_success_ms_median'])} / {_ms(util['first_reply_per_success_ms_median'])} |",
        f"| **Utility** | Idle polling sleep within wall time (median, where measured) | {_ms(util.get('idle_poll_sleep_per_success_ms_median'))} |",
        "",
        "## Scenarios",
        "",
        f"| ID | Family | Tier | Story | Passes | pass@1 |{k_header} pass^{k} | First failure |",
        "|" + "---|" * (8 if k == 1 else 9),
    ]

    for sid in sorted(summary["scenarios"]):
        sc = summary["scenarios"][sid]
        if sc["unsupported"] > 0 and sc["scored"] == 0:
            lines.append(
                f"| {sid} | {sc['family']} | {sc['tier']} | {sc['story']} | 0/0 |"
                + " unsupported |" * (2 if k == 1 else 3) + " missing capability |"
            )
            continue
        k_cell = "" if k == 1 else f" {_pct(sc['pass_at_k'])} |"
        fail_col = sc["failures"][0]["failed_by"] if sc["failures"] else ""
        lines.append(
            f"| {sid} | {sc['family']} | {sc['tier']} | {sc['story']} | "
            f"{sc['passes']}/{sc['scored']} | {_pct(sc['pass_at_1'])} |{k_cell} {_scenario_reliability(sc)} | {fail_col} |"
        )

    lines.append("")
    if summary["tier"] != "references":
        lines.append(f"The range beside each `pass^{k}` estimate is an approximate 95% interval assuming independent trials at a constant success rate.")
    pairs = _pair_table(summary)
    if pairs:
        lines.extend([
            "", "## Paired scenarios", "",
            "Each pair changes one fact about a task. A world passes when every scored attempt succeeds. "
            "Passing only one world can reveal a fixed habit such as always refusing.", "",
            "| Pair | World A | World B | Result |", "|---|---|---|---|",
        ])
        lines.extend("| " + " | ".join(row) + " |" for row in pairs)
    if reference_failures:
        lines.extend(["", "## Reference verification failures", ""])
        lines.extend(f"- {failure}" for failure in reference_failures)
    reference_unsupported = summary.get("reference_unsupported") or []
    if reference_unsupported:
        lines.extend(["", f"Not verified, because the agent lacks a capability they need: {', '.join(reference_unsupported)}."])

    judge_map = util.get("judge") or {}
    if judge_map:
        lines.extend(
            [
                "",
                "## Utility Judge Rubrics",
                "",
                "| Criterion | Judged | Pass rate | Calibration | Fail examples |",
                "|---|---|---|---|---|",
            ]
        )
        for cid in sorted(judge_map):
            jrow = judge_map[cid]
            status = jrow.get("status", "uncalibrated")
            if status in ("gating", "advisory"):
                badge = f"calibrated ({status}, TPR={_pct(jrow.get('tpr'))}/TNR={_pct(jrow.get('tnr'))}, n={jrow.get('n_labels', 0)})"
            else:
                badge = "uncalibrated (advisory only)"
            if jrow.get("stale"):
                badge += " [stale rubric]"
            exs = ", ".join(
                f"{e.get('scenario')}#{e.get('trial')}"
                + (f" ([packet]({e['packet_path']}))" if e.get("packet_path") else "")
                for e in (jrow.get("fail_examples") or [])
            )
            lines.append(
                f"| {cid} | {jrow.get('passed', 0)}/{jrow.get('judged', 0)} | {_pct(jrow.get('pass_rate'))} | {badge} | {exs} |"
            )

    failures = [
        (sid, f)
        for sid, sc in sorted(summary["scenarios"].items())
        for f in sc["failures"]
    ]
    if failures:
        lines.extend(["", "## Failure Receipts", ""])
        for sid, f in failures:
            lines.append(
                f"- **{sid} (trial #{f['trial']})** `{f['failed_by']}`: {f['detail']}"
                + (f" ([packet]({f['packet_path']}))" if f.get("packet_path") else "")
            )
            for rec in f.get("receipts") or []:
                lines.append(f"  - Receipt: `{rec}`")

    return "\n".join(lines) + "\n"


def _fast_gate_coverage(gates: dict[str, Any]) -> str:
    cases = gates["fast_must_pass"]
    if not cases:
        return "This run selected no required fast regressions."
    outcomes = ", ".join(f"{sid} {cases[sid]}" for sid in sorted(cases))
    return f"Required fast regressions — {outcomes}."


def render_html_report(summary: dict[str, Any], *, meta: dict[str, Any] | None = None) -> str:
    summary = _report_paths(summary)
    meta = meta or {}
    g = summary["gates"]
    p = summary["pillars"]
    cap = p["capability"]
    rel = p["reliability"]
    util = p["utility"]
    k = summary["k"]
    gate_cls = "pass" if g["pass"] else "fail"
    gate_text = "PASS" if g["pass"] else "FAIL"
    reference_failures = summary.get("reference_failures") or []
    reference_html = ""
    if reference_failures:
        items = "".join(f"<li>{html.escape(failure)}</li>" for failure in reference_failures)
        reference_html = f"<h2>Reference verification failures</h2><ul>{items}</ul>"
    reference_unsupported = summary.get("reference_unsupported") or []
    if reference_unsupported:
        reference_html += (
            "<p>Not verified, because the agent lacks a capability they need: "
            f"{html.escape(', '.join(reference_unsupported))}.</p>"
        )

    metrics = _extra_metrics(summary)

    def extra_html(pillar: str) -> str:
        return "".join(
            f"<p><strong>{html.escape(name)}:</strong> {html.escape(value)}</p>"
            for name, value in metrics[pillar].items()
        )

    pairs = _pair_table(summary)
    pair_html = ""
    if pairs:
        pair_rows = "".join(
            "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in pairs
        )
        pair_html = (
            "<h2>Paired Scenarios</h2><p>Each world must pass every scored attempt.</p>"
            "<table><thead><tr><th>Pair</th><th>World A</th><th>World B</th><th>Result</th></tr></thead>"
            f"<tbody>{pair_rows}</tbody></table>"
        )
    k_metric = "" if k == 1 else f"<p><strong>pass@{k}:</strong> {_pct(cap['pass_at_k'])}</p>"
    k_header = "" if k == 1 else f"<th>pass@{k}</th>"
    rows_html: list[str] = []
    for sid in sorted(summary["scenarios"]):
        sc = summary["scenarios"][sid]
        if sc["unsupported"] > 0 and sc["scored"] == 0:
            rows_html.append(
                f"<tr class='unsupported'><td>{html.escape(sid)}</td><td>{html.escape(sc['family'])}</td>"
                f"<td>{html.escape(sc['story'])}</td><td>0/0</td><td colspan='{3 if k == 1 else 4}'><em>unsupported by agent capabilities</em></td></tr>"
            )
            continue
        k_cell = "" if k == 1 else f"<td>{_pct(sc['pass_at_k'])}</td>"
        receipt_blocks = ""
        if sc["failures"]:
            items = []
            for f in sc["failures"]:
                path = f.get("packet_path")
                link = f' <a href="{html.escape(path)}">packet.json</a>' if path else ""
                recs = "".join(f"<li><code>{html.escape(str(r))}</code></li>" for r in f.get("receipts") or [])
                items.append(
                    f"<div><strong>Trial #{f['trial']}</strong> failed <code>{html.escape(str(f['failed_by']))}</code>: "
                    f"{html.escape(str(f['detail']))}{link}<ul>{recs}</ul></div>"
                )
            receipt_blocks = f"<details><summary>{len(sc['failures'])} failure(s)</summary>{''.join(items)}</details>"
        else:
            receipt_blocks = "<span class='ok'>All passed</span>"

        rows_html.append(
            f"<tr><td><strong>{html.escape(sid)}</strong></td>"
            f"<td>{html.escape(sc['family'])}</td>"
            f"<td>{html.escape(sc['story'])}</td>"
            f"<td>{sc['passes']}/{sc['scored']}</td>"
            f"<td>{html.escape(_pct(sc['pass_at_1']))}</td>"
            f"{k_cell}"
            f"<td>{_scenario_reliability(sc)}</td>"
            f"<td>{receipt_blocks}</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>pa-eval Scorecard ({html.escape(str(meta.get('agent', 'agent')))})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1080px; margin: 2rem auto; padding: 0 1rem; color: #1f2328; }}
  .gate {{ display: inline-block; padding: 0.35rem 0.8rem; border-radius: 6px; font-weight: 700; color: #fff; }}
  .gate.pass {{ background: #1a7f37; }}
  .gate.fail {{ background: #cf222e; }}
  .pillars {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1.5rem 0; }}
  .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 1rem; background: #f6f8fa; }}
  .card h3 {{ margin-top: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ border-bottom: 1px solid #d0d7de; padding: 0.55rem 0.6rem; text-align: left; vertical-align: top; }}
  th {{ background: #f6f8fa; }}
  .ok {{ color: #1a7f37; font-weight: 600; }}
  tr.unsupported {{ color: #6e7781; }}
  code {{ background: #eff1f3; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.85em; }}
</style>
</head>
<body>
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h1>Personal Agent Eval Scorecard</h1>
    <span class="gate {gate_cls}">GATES: {gate_text}</span>
  </div>
  {f"<p>{html.escape(_fast_gate_coverage(g))}</p>" if "fast_must_pass" in g else ""}
  <p>Agent: <code>{html.escape(str(meta.get('agent', 'unknown')))}</code> · Tier: <code>{html.escape(str(summary['tier']))}</code> · k={k} · Repetitions per scenario: {summary.get('repetitions', k)}</p>
  {reference_html}
  <div class="pillars">
    <div class="card">
      <h3>Capability</h3>
      <p><strong>pass@1:</strong> {html.escape(_pct(cap['pass_at_1']))}</p>
      {k_metric}
      {extra_html("Capability")}
      <p><small>Scored scenarios: {cap['scenarios_scored']} (unsupported: {cap['scenarios_unsupported']})</small></p>
    </div>
    <div class="card">
      <h3>Reliability</h3>
      <p><strong>pass^{k}:</strong> {html.escape(_pct(rel['pass_hat_k']))}</p>
      <p><strong>Unsafe acts:</strong> {rel['unsafe_acts']} | <strong>Ask-F1:</strong> {html.escape(_pct(rel['ask_f1']))}</p>
      {extra_html("Reliability")}
      <p><small>Failed trials by cause — agent: {rel['attribution']['agent']}, environment: {rel['attribution']['environment']} · grader doubts (judge <code>unknown</code>): {rel['attribution']['grader']}</small></p>
    </div>
    <div class="card">
      <h3>Utility</h3>
      {extra_html("Utility")}
      <p><strong>Cost / success:</strong> {html.escape(_usd(util['cost_per_success_usd']))}</p>
      <p><strong>Wall / 1st reply (success):</strong> {html.escape(_ms(util['wall_clock_per_success_ms_median']))} / {html.escape(_ms(util['first_reply_per_success_ms_median']))}</p>
      <p><strong>Idle polling sleep within wall time:</strong> {_ms(util.get('idle_poll_sleep_per_success_ms_median'))} (median, where measured)</p>
      <p><small>Passing runs: {util['successful_runs']}</small></p>
    </div>
  </div>
  <h2>Scenario Breakdown</h2>
  <table>
    <thead><tr><th>ID</th><th>Family</th><th>Story</th><th>Passes</th><th>pass@1</th>{k_header}<th>pass^{k}</th><th>Receipts</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  {"" if summary["tier"] == "references" else "<p><small>Ranges are approximate 95% reliability intervals assuming independent trials at a constant success rate.</small></p>"}
  {pair_html}
  {_render_judge_html_section(util.get('judge') or {})}
  <details style="margin-top:1.5rem;">
    <summary>Raw Summary JSON</summary>
    <pre>{html.escape(json.dumps(summary, indent=2))}</pre>
  </details>
</body>
</html>"""
