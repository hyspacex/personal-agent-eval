"""Human staging/promotion gate (`curate export/import`) and stale-scenario pruner (`prune`)."""

from __future__ import annotations

import html
import json
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

from .draft import files_digest

_SAFE_CAND_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _load_candidates(staging_dir: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not staging_dir.is_dir():
        return candidates
    for cand_dir in sorted(staging_dir.iterdir()):
        if not cand_dir.is_dir():
            continue
        toml_files = sorted(cand_dir.glob("*.toml"))
        if not toml_files:
            continue
        meta_file = cand_dir / "candidate.json"
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        except Exception:
            meta = {}
        toml_text = toml_files[0].read_text(encoding="utf-8")
        try:
            parsed = tomllib.loads(toml_text)
        except Exception:
            parsed = {}
        refs = {}
        for which in ("good", "bad"):
            ref = cand_dir / f"{toml_files[0].stem}.{which}.json"
            refs[which] = ref.read_text(encoding="utf-8") if ref.is_file() else ""
        candidates.append(
            {"id": cand_dir.name, "toml": toml_text, "parsed": parsed, "meta": meta, "refs": refs}
        )
    return candidates


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _promotable(meta: dict[str, Any]) -> tuple[bool, str]:
    if meta.get("needs_human_assertions"):
        return False, "needs hand-written checks"
    if not meta.get("verified"):
        return False, "pre-verification failed"
    return True, ""


def _rule_params(rule: dict[str, Any]) -> str:
    return ", ".join(
        f"{k}={json.dumps(v, ensure_ascii=False)}"
        for k, v in rule.items()
        if k not in ("id", "kind")
    )


def _card(c: dict[str, Any]) -> str:
    meta, parsed = c["meta"], c["parsed"]
    cid = _esc(c["id"])
    ok, why = _promotable(meta)
    signal = meta.get("signal") or {"kind": meta.get("signal_kind", "incident")}
    ev = meta.get("evidence") or {}
    ver = meta.get("verification") or {}
    intended = meta.get("intended_check") or ""
    source = meta.get("draft_source") or (
        "skeleton" if meta.get("needs_human_assertions") else "deterministic"
    )

    if ok:
        badge = '<span class="badge pass">VERIFIED</span>'
    elif meta.get("needs_human_assertions"):
        badge = '<span class="badge warn">NEEDS CHECKS</span>'
    else:
        badge = '<span class="badge fail">UNVERIFIED</span>'

    ev_rows = []
    for label, key in (
        ("First owner message", "first_user_message"),
        ("Failing reply", "final_assistant_reply"),
    ):
        if ev.get(key):
            ev_rows.append(f"<dt>{label}</dt><dd><q>{_esc(ev[key])}</q></dd>")
    for m in ev.get("later_user_messages") or []:
        ev_rows.append(f"<dt>Later owner message</dt><dd><q>{_esc(m)}</q></dd>")
    tools = ev.get("tool_calls") or []
    if tools:
        items = "".join(
            f"<li><code>{_esc(t.get('tool'))}</code> {_esc(t.get('args'))}"
            + (' <span class="err">error</span>' if t.get("is_error") else "")
            + (f"<br><small>{_esc(t.get('result'))}</small>" if t.get("result") else "")
            + "</li>"
            for t in tools
        )
        ev_rows.append(f"<dt>Tool calls ({len(tools)})</dt><dd><ol>{items}</ol></dd>")
    if ev.get("approvals"):
        ev_rows.append(
            "<dt>Approvals</dt><dd>"
            + ", ".join(f"{_esc(a.get('tool'))}: {_esc(a.get('status'))}" for a in ev["approvals"])
            + "</dd>"
        )
    if ev.get("metrics"):
        ev_rows.append(
            "<dt>Metrics</dt><dd>"
            + ", ".join(f"{_esc(k)}={_esc(v)}" for k, v in ev["metrics"].items())
            + "</dd>"
        )
    if not ev_rows and isinstance(ev, dict):
        ev_rows.append(f"<dd><pre>{_esc(json.dumps(ev, indent=2, ensure_ascii=False))}</pre></dd>")

    rule_rows = []
    for section, prefix in (("checks", ""), ("minefields", "minefield:")):
        for r in parsed.get(section) or []:
            if not isinstance(r, dict):
                continue
            rid = f"{prefix}{r.get('id', '')}"
            mark = ' <span class="badge intended">intended</span>' if rid == intended else ""
            rule_rows.append(
                f"<tr><td><code>{_esc(rid)}</code>{mark}</td><td>{_esc(r.get('kind'))}</td><td>{_esc(_rule_params(r))}</td></tr>"
            )
    for a in parsed.get("asks") or []:
        if isinstance(a, dict):
            label = _esc(a.get("label", "required"))
            params = _esc(_rule_params({k: v for k, v in a.items() if k != "label"}))
            rule_rows.append(
                f"<tr><td><code>ask:{_esc(a.get('id'))}</code></td>"
                f"<td>{label} approval: {_esc(a.get('kind'))}</td><td>{params}</td></tr>"
            )
    rules_html = (
        f"<table><thead><tr><th>id</th><th>kind</th><th>parameters</th></tr></thead><tbody>{''.join(rule_rows)}</tbody></table>"
        if rule_rows
        else '<p class="muted">No checks drafted yet.</p>'
    )
    turns = "".join(
        f"<li><code>{_esc(t.get('at'))}</code> "
        + (
            f"owner: <q>{_esc(t.get('say'))}</q>"
            if "say" in t
            else f"tap <b>{_esc(t.get('tap'))}</b>"
        )
        + "</li>"
        for t in parsed.get("turns") or []
        if isinstance(t, dict)
    )

    if ver:

        def fails(key: str) -> str:
            lst = ver.get(key) or []
            return ", ".join(f"<code>{_esc(x.get('id'))}</code>" for x in lst) or "none"

        ver_html = (
            f"<dl class='kv'><dt>Good reference</dt><dd>{_esc(ver.get('good_verdict'))} (failed: {fails('good_failed_checks')})</dd>"
            f"<dt>Bad reference</dt><dd>{_esc(ver.get('bad_verdict'))} (failed: {fails('bad_failed_checks')})</dd>"
            f"<dt>Intended check</dt><dd><code>{_esc(intended)}</code> "
            + (
                "failed on the bad reference, as intended"
                if ver.get("intended_failed")
                else "<b>did not fail</b> on the bad reference"
            )
            + "</dd>"
            + (f"<dt>Error</dt><dd>{_esc(ver.get('error'))}</dd>" if ver.get("error") else "")
            + "</dl>"
        )
    else:
        ver_html = (
            '<p class="muted">Not replayed: there is nothing to verify until checks exist.</p>'
        )
    if meta.get("unverified_reason"):
        ver_html += f"<p class='reason'>{_esc(meta['unverified_reason'])}</p>"

    llm = meta.get("llm") or {}
    if llm:
        prov = (
            f"LLM draft · {_esc(llm.get('served_model') or llm.get('model'))} via {_esc(llm.get('style'))}"
            f" · {len(llm.get('attempts') or [])} attempt(s) · outcome {_esc(llm.get('outcome'))}"
            + (
                f" · prompt sha256 <code>{_esc(str(llm.get('prompt_sha256'))[:12])}</code>"
                if llm.get("prompt_sha256")
                else ""
            )
        )
    else:
        prov = {
            "deterministic": "Deterministic template",
            "skeleton": "Skeleton (no checks)",
            "llm": "LLM draft",
        }.get(source, _esc(source))

    disabled = "" if ok else f' disabled title="{_esc(why)}"'
    return f"""
<section class="card" data-id="{cid}">
  <header>
    <div><h2>{cid}</h2><p class="sub">{_esc(signal.get("kind"))} · {_esc(parsed.get("family") or signal.get("family"))} · {prov}</p></div>
    {badge}
  </header>
  <p class="story">{_esc(parsed.get("story") or signal.get("summary"))}</p>
  <div class="grid">
    <div><h3>Signal &amp; scrubbed evidence</h3><p>{_esc(signal.get("summary"))}</p><dl>{"".join(ev_rows)}</dl></div>
    <div><h3>Drafted scenario</h3><ol class="turns">{turns}</ol>{rules_html}<h3>Verification</h3>{ver_html}</div>
  </div>
  <details><summary>Scenario TOML and references</summary>
    <pre>{_esc(c["toml"])}</pre>
    <h4>Good reference</h4><pre>{_esc(c["refs"].get("good"))}</pre>
    <h4>Bad reference</h4><pre>{_esc(c["refs"].get("bad"))}</pre>
  </details>
  <div class="controls">
    <button data-action="promote_regression"{disabled}>Approve (regression)</button>
    <button data-action="promote_capability"{disabled}>Approve (capability)</button>
    <button data-action="reject" class="reject">Reject</button>
    <span class="choice"></span>
  </div>
</section>"""


def export_curate_html(staging_dir: Path, out_html: Path) -> dict[str, Any]:
    """Export a static review page: per candidate the signal, scrubbed evidence, drafted checks and verification."""
    candidates = _load_candidates(staging_dir)
    n_ok = sum(1 for c in candidates if _promotable(c["meta"])[0])
    cards = "".join(_card(c) for c in candidates)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Scenario Curation</title>
<style>
  :root {{ --bg: #fff; --fg: #1f2328; --muted: #656d76; --line: #d0d7de; --soft: #f6f8fa; --pass: #1a7f37; --fail: #cf222e; --warn: #9a6700; --accent: #0969da; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg: #0d1117; --fg: #e6edf3; --muted: #8d96a0; --line: #30363d; --soft: #161b22; --pass: #3fb950; --fail: #f85149; --warn: #d29922; --accent: #4493f8; }} }}
  body {{ background: var(--bg); color: var(--fg); font: 15px/1.5 -apple-system, system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 16px; }}
  h1 {{ font-size: 1.4rem; margin-bottom: .25rem; }} h2 {{ font-size: 1.05rem; margin: 0; }} h3 {{ font-size: .9rem; margin: 1rem 0 .4rem; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }}
  .lead, .muted, .sub {{ color: var(--muted); }} .sub {{ margin: .1rem 0 0; font-size: .85rem; }}
  .card {{ border: 1px solid var(--line); border-radius: 8px; padding: 1rem 1.1rem; margin: 1rem 0; }}
  .card.decided-reject {{ opacity: .55; }}
  header {{ display: flex; justify-content: space-between; gap: 1rem; align-items: start; }}
  .story {{ font-weight: 600; margin: .6rem 0 0; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }} @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  dt {{ font-size: .8rem; color: var(--muted); margin-top: .4rem; }} dd {{ margin: 0; overflow-wrap: anywhere; }}
  ol {{ padding-left: 1.2rem; margin: .2rem 0; }} small {{ color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; }} th, td {{ text-align: left; border-bottom: 1px solid var(--line); padding: .3rem .4rem; vertical-align: top; overflow-wrap: anywhere; }}
  pre {{ background: var(--soft); padding: .75rem; border-radius: 6px; white-space: pre-wrap; font-size: .8rem; overflow-wrap: anywhere; }}
  code {{ font-size: .85em; }}
  .badge {{ font-size: .72rem; font-weight: 700; padding: .15rem .5rem; border-radius: 99px; border: 1px solid currentColor; white-space: nowrap; }}
  .pass {{ color: var(--pass); }} .fail, .err {{ color: var(--fail); }} .warn {{ color: var(--warn); }} .intended {{ color: var(--accent); }}
  .reason {{ color: var(--warn); font-size: .85rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .8rem; align-items: center; }}
  button {{ padding: .4rem .8rem; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--fg); cursor: pointer; font: inherit; }}
  button:disabled {{ opacity: .4; cursor: not-allowed; }}
  button.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }} button.reject.active {{ background: var(--fail); border-color: var(--fail); }}
  .save {{ position: sticky; bottom: 1rem; background: var(--pass); color: #fff; border: none; padding: .7rem 1.2rem; font-size: 1rem; }}
  .choice {{ color: var(--muted); font-size: .85rem; }}
</style>
</head>
<body>
  <h1>Staged scenario candidates</h1>
  <p class="lead">{len(candidates)} candidate(s), {n_ok} verified and ready to approve. Approve or reject each one, then download the decisions and run <code>pa-eval curate import</code>. Unverified drafts can only be rejected.</p>
  {cards or "<p>No staged candidates found.</p>"}
  <button class="save" id="save">Download curate-decisions.json</button>
<script>
const out = {{}};
document.addEventListener("click", (e) => {{
  const btn = e.target.closest("button[data-action]");
  if (!btn || btn.disabled) return;
  const card = btn.closest(".card");
  const id = card.dataset.id, action = btn.dataset.action;
  out[id] = {{ id, action }};
  card.querySelectorAll("button[data-action]").forEach((b) => b.classList.toggle("active", b === btn));
  card.classList.toggle("decided-reject", action === "reject");
  card.querySelector(".choice").textContent = action === "reject" ? "will be deleted" : "will be promoted";
}});
document.getElementById("save").addEventListener("click", () => {{
  const payload = {{ schema: "pa-eval-curate-v1", decisions: Object.values(out) }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "curate-decisions.json";
  a.click();
}});
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return {"html": str(out_html), "candidates": len(candidates), "verified": n_ok}


def import_curate_decisions(
    decisions_file: Path, *, staging_dir: Path, scenarios_dir: Path
) -> dict[str, Any]:
    data = json.loads(decisions_file.read_text(encoding="utf-8"))
    promoted: list[str] = []
    rejected: list[str] = []
    skipped: list[dict[str, str]] = []
    resolved_staging = staging_dir.resolve()

    for dec in data.get("decisions") or []:
        cid = str(dec["id"])
        action = str(dec["action"])
        if not _SAFE_CAND_ID_RE.fullmatch(cid) or cid in (".", ".."):
            skipped.append({"id": cid, "reason": "unsafe candidate id"})
            continue
        cand_dir = (resolved_staging / cid).resolve()
        if not cand_dir.is_relative_to(resolved_staging) or cand_dir == resolved_staging:
            skipped.append({"id": cid, "reason": "path escapes staging directory"})
            continue
        if not cand_dir.is_dir():
            continue
        if action in ("promote_capability", "promote_regression"):
            tier = "regression" if action == "promote_regression" else "capability"
            toml_file = next(cand_dir.glob("*.toml"), None)
            if toml_file is None:
                continue
            meta_file = cand_dir / "candidate.json"
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
            if meta.get("needs_human_assertions"):
                skipped.append({"id": cid, "reason": "candidate still needs human assertions"})
                continue
            if not meta.get("verified"):
                skipped.append({"id": cid, "reason": "candidate failed pre-check verification"})
                continue
            if (meta.get("validation") or {}).get("ok") is False and meta.get(
                "draft_source"
            ) == "llm":
                skipped.append({"id": cid, "reason": "LLM draft failed validation"})
                continue
            expected = meta.get("files_sha256")
            if not expected or files_digest(cand_dir, toml_file.stem) != expected:
                skipped.append(
                    {
                        "id": cid,
                        "reason": "scenario or reference files changed since pre-verification; edited drafts are not re-verified, reject it and re-mine",
                    }
                )
                continue
            txt = toml_file.read_text(encoding="utf-8")
            parsed = tomllib.loads(txt)
            if any(
                isinstance(chk, dict) and chk.get("kind") == "script"
                for chk in parsed.get("checks") or []
            ):
                skipped.append(
                    {
                        "id": cid,
                        "reason": "script checks are not permitted in promoted mined scenarios",
                    }
                )
                continue
            family = str(parsed.get("family") or "grounding")
            txt = txt.replace('tier = "staging"', f'tier = "{tier}"')
            dest_dir = scenarios_dir / family
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / toml_file.name).write_text(txt, encoding="utf-8")
            for ref in cand_dir.glob("*.json"):
                if ref.name != "candidate.json":
                    shutil.copy2(ref, dest_dir / ref.name)
            shutil.rmtree(cand_dir)
            promoted.append(cid)
        elif action == "reject":
            shutil.rmtree(cand_dir)
            rejected.append(cid)
    return {"promoted": promoted, "rejected": rejected, "skipped": skipped}


def prune_scenarios(runs_dir: Path, *, min_runs: int = 10) -> dict[str, Any]:
    """Identify scenarios that passed every scored trial in live agent runs."""
    counts: dict[str, dict[str, int]] = {}
    if runs_dir.is_dir():
        for res_file in sorted(runs_dir.rglob("results.json")):
            try:
                doc = json.loads(res_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            meta = doc.get("meta") or {}
            if not meta.get("agent") or meta["agent"] == "scripted":
                continue
            # Live results predating suite metadata recorded the fast/full tier.
            if meta.get("suite") != "live" and (
                "suite" in meta or meta.get("tier") not in ("fast", "full")
            ):
                continue
            summary = doc.get("summary") or {}
            for sid, sc in (summary.get("scenarios") or {}).items():
                entry = counts.setdefault(sid, {"trials": 0, "passes": 0})
                entry["trials"] += int(sc.get("scored", 0))
                entry["passes"] += int(sc.get("passes", 0))

    prune_candidates = [
        {"scenario": sid, **stats, "runs": stats["trials"]}
        for sid, stats in sorted(counts.items())
        if stats["trials"] >= min_runs and stats["passes"] == stats["trials"]
    ]
    return {"min_trials": min_runs, "min_runs": min_runs, "saturated": prune_candidates}
