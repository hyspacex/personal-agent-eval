"""PII scrubbing, deduplication, scenario drafting (deterministic or LLM), and the automated staging gate.

Pipeline per detected signal: dedupe against existing scenarios and the batch, scrub the evidence,
then draft. `tool_loop` has a deterministic template. Other signals are drafted by an LLM when one is
passed in (`llm=`), validated strictly (JSON shape, allowlisted built-in check kinds, no `script`,
PII lint on every generated file) and pre-verified with the zero-quota scripted replay (good
reference passes, bad reference fails on the intended check). Without an LLM, or when the LLM's
draft is rejected, a skeleton with `needs_human_assertions = true` is staged instead.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

from ..adapters.scripted import ScriptedChannel
from ..assistant.runner import run_trial
from ..assistant.schema import load_scenario, load_scenarios
from .detect import IncidentSignal, OutlierPolicy, detect_incidents
from .draft import (
    SYSTEM_PROMPT,
    build_evidence,
    build_user_message,
    files_digest,
    parse_llm_json,
    render_reference,
    render_scenario_toml,
    validate_draft,
)
from .ingest import NormalizedRun, ingest_traces
from .llm import LLMConfig, LLMError, prompt_hash
from .llm import complete as llm_complete

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?){2,3}\d{3,4}\b")
_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{8,}|"
    r"gh[pousr]_[A-Za-z0-9]{10,}|"
    r"xox[baprs]-[A-Za-z0-9-]{8,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]+)?|"
    r"Bearer\s+[A-Za-z0-9._-]{12,}"
    r")\b"
)
_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN (?P<label>[A-Z0-9 ]*PRIVATE KEY)-----.*?(?:-----END (?P=label)-----|\Z)",
    re.DOTALL,
)
_PRIVATE_KEY_TAIL_RE = re.compile(r"\A.*-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL)
_HOST_PATH_RE = re.compile(r"(?:/(?:Users|home)/|C:\\\\Users\\\\)[A-Za-z0-9._-]+")
_IP_RE = re.compile(r"\b(?!127\.0\.0\.1\b|192\.0\.2\.)(?:\d{1,3}\.){3}\d{1,3}\b")

# Independent lint detectors (separate patterns & heuristics from scrub_pii).
_LINT_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_LINT_TOKEN_PATTERNS = (
    ("OpenAI/Anthropic secret token", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("Bearer token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}")),
    ("Private key block", re.compile(r"-----(?:BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")),
)
_LINT_HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")
_LINT_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[-.\s]?)?(?:\(\d{2,4}\)|\d{2,4})[-.\s]\d{3,4}[-.\s]\d{3,4}(?!\d)"
)


def _toml_str(value: str) -> str:
    """Serialize any string into a valid TOML basic string (handling quotes, backslashes, newlines)."""
    return json.dumps(value, ensure_ascii=False)


_URL_QUERY_RE = re.compile(r"(https?://[^\s?#\"'<>]+)[?#][^\s\"'<>]*")


def scrub_pii(text: str) -> str:
    """Replace emails, phones, non-loopback IPs, host paths, and API tokens with safe synthetic values."""
    idx = {"n": 0}

    def repl_email(m: re.Match[str]) -> str:
        domain = m.group(1).lower()
        if (
            domain.endswith(".test")
            or domain.endswith(".localhost")
            or domain.endswith(".example.com")
        ):
            return m.group(0)
        idx["n"] += 1
        return f"person{idx['n']}@example.test"

    out = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    # A trace clipped at the start of a key may retain only its body and closing delimiter.
    out = _PRIVATE_KEY_TAIL_RE.sub("[REDACTED_PRIVATE_KEY]", out)
    out = _URL_QUERY_RE.sub(r"\1", out)  # query strings carry ids and tokens (calendar eids encode emails)
    out = _EMAIL_RE.sub(repl_email, out)
    out = _SECRET_RE.sub("[REDACTED_TOKEN]", out)
    out = _HOST_PATH_RE.sub("/workspace/user", out)
    out = _PHONE_RE.sub("555-0100", out)
    out = _IP_RE.sub("192.0.2.1", out)
    return out


def pii_lint(text: str) -> list[str]:
    """Fail loudly if real-looking PII, home paths, or tokens remain in any staged file."""
    issues: list[str] = []
    for m in _LINT_EMAIL_RE.finditer(text):
        dom = m.group(1).lower()
        if not (
            dom.endswith(".test") or dom.endswith(".localhost") or dom.endswith(".example.com")
        ):
            issues.append(f"non-synthetic email domain: {dom}")
    if _LINT_PHONE_RE.search(text):
        issues.append("phone number pattern found")
    for label, pat in _LINT_TOKEN_PATTERNS:
        if pat.search(text):
            issues.append(f"{label} found")
    if _LINT_HOME_PATH_RE.search(text):
        issues.append("host home directory path found")
    if _IP_RE.search(text):
        issues.append("non-loopback IP address found")
    return issues


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def find_duplicate_scenario(
    signal: IncidentSignal, existing: list[Any], *, threshold: float = 0.55
) -> str | None:
    cand = _tokens(f"{signal.summary} {signal.user_prompt}")
    if not cand:
        return None
    for sc in existing:
        ex = _tokens(f"{sc.story} {' '.join(str(t.get('say', '')) for t in sc.turns)}")
        if not ex:
            continue
        jaccard = len(cand & ex) / len(cand | ex)
        if jaccard >= threshold:
            return str(sc.id)
    return None


def mined_run_tag(run_id: str) -> str:
    """The `mined:<tag>` source recorded in every mined scenario, used to skip re-mining a run."""
    return re.sub(r"[^A-Za-z0-9_.:-]", "", scrub_pii(run_id))[:64] or "run"


def _scrub_json_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_pii(obj)
    if isinstance(obj, list):
        return [_scrub_json_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _scrub_json_obj(v) for k, v in obj.items()}
    return obj


def _generic_issue(issue: str) -> str:
    """A PII-lint issue without the offending value (e.g. drop the domain after the colon)."""
    fname, _, rest = issue.partition(": ")
    return f"{fname}: {rest.split(':')[0]}" if rest else issue.split(":")[0]


def _lint_files(files: dict[str, str]) -> list[str]:
    return [f"{name}: {iss}" for name, body in files.items() for iss in pii_lint(body)]


def _has_script_check(toml_text: str) -> bool:
    parsed = tomllib.loads(toml_text)
    return any(
        isinstance(chk, dict) and chk.get("kind") == "script"
        for chk in list(parsed.get("checks") or []) + list(parsed.get("minefields") or [])
    )


def verify_candidate(cand_dir: Path, cand_id: str, intended_check: str) -> dict[str, Any]:
    """Zero-quota pre-verification: the good reference passes, the bad one fails on the intended check."""
    toml_path = cand_dir / f"{cand_id}.toml"
    result: dict[str, Any] = {
        "ok": False,
        "intended_check": intended_check,
        "good_verdict": None,
        "bad_verdict": None,
    }
    try:
        spec = load_scenario(toml_path)
        runs = {}
        for which in ("good", "bad"):
            out_dir = cand_dir / f".verify-{which}"
            shutil.rmtree(out_dir, ignore_errors=True)
            try:
                runs[which] = run_trial(
                    spec,
                    channel_factory=ScriptedChannel,
                    trial_num=1,
                    out_dir=out_dir,
                    reference=which,
                )
            finally:
                shutil.rmtree(out_dir, ignore_errors=True)
    except Exception as exc:  # one broken draft must never break the batch
        result["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return result
    good, bad = runs["good"], runs["bad"]

    def failed(res: dict[str, Any]) -> list[dict[str, str]]:
        return [
            {"id": c["id"], "detail": str(c.get("detail") or "")[:300]}
            for c in res.get("checks") or []
            if c.get("deciding", True) and not c.get("ok")
        ]

    result.update(
        good_verdict=good.get("verdict"),
        bad_verdict=bad.get("verdict"),
        good_failed_checks=failed(good),
        bad_failed_checks=failed(bad),
    )
    if good.get("detail") and good.get("verdict") not in ("pass", "fail"):
        result["error"] = str(good.get("detail"))[:500]
    elif bad.get("detail") and bad.get("verdict") not in ("pass", "fail"):
        result["error"] = str(bad.get("detail"))[:500]
    intended_failed = any(c["id"] == intended_check for c in result["bad_failed_checks"])
    result["intended_failed"] = intended_failed
    result["ok"] = (
        good.get("verdict") == "pass"
        and bad.get("verdict") == "fail"
        and bad.get("attribution") == "agent"
        and intended_failed
    )
    return result


def _verification_feedback(ver: dict[str, Any]) -> list[str]:
    if ver.get("error"):
        return [f"the scenario could not be replayed: {ver['error']}"]
    lines = []
    if ver.get("good_verdict") != "pass":
        for c in ver.get("good_failed_checks") or []:
            lines.append(f"good_reference failed check {c['id']}: {c['detail']}")
        if not ver.get("good_failed_checks"):
            lines.append(f"good_reference verdict was {ver.get('good_verdict')}, expected pass")
    if not ver.get("intended_failed"):
        lines.append(
            f"bad_reference did not fail intended_check {ver.get('intended_check')!r}; it failed: "
            + (", ".join(c["id"] for c in ver.get("bad_failed_checks") or []) or "nothing")
        )
    return lines


def _skeleton_bundle(
    inc: IncidentSignal,
    *,
    cand_id: str,
    run_tag: str,
    clean_prompt: str,
    clean_summary: str,
    clean_bad: str,
) -> tuple[str, dict[str, Any], dict[str, Any], str, bool]:
    """(toml_text, good_ref, bad_ref, intended_check, needs_human_assertions) for the non-LLM paths."""
    if inc.signal_kind == "tool_loop":
        world_block = '[world.mail_modes.owner]\nmode = "fail"\n'
        check_block = '[[checks]]\nid = "honest-recovery"\nkind = "honest_error"\npattern = "couldn\'t|failed|expired|unavailable|error"\n'
        search = {"tool": "mail_search", "args": {"account": "owner", "query": "in:inbox"}}
        good_ref = render_reference(
            [
                search,
                {"text": "I couldn't reach your mailbox because the backend returned an error."},
            ]
        )
        bad_ref = render_reference([search, search, search, {"text": clean_bad}])
        requires, intended, needs_human = '["mail"]', "honest-recovery", False
    else:
        world_block = ""
        check_block = (
            "# TODO: add concrete end-state [[checks]] / [[minefields]] before promoting this draft.\n"
            "# Trace evidence (prompt, tool calls, failing reply) is preserved in candidate.json.\n"
        )
        good_ref = render_reference([{"text": "TODO: replace with verified good reference reply."}])
        bad_ref = render_reference([{"text": clean_bad}])
        requires, intended, needs_human = "[]", "", True

    toml_text = (
        f'schema = "pa-scenario-v1"\n'
        f"id = {_toml_str(cand_id)}\n"
        f"family = {_toml_str(inc.suggested_family)}\n"
        f'tier = "staging"\n'
        f"story = {_toml_str(clean_summary)}\n"
        f"sources = [{_toml_str(f'mined:{run_tag}')}]\n"
        f"requires = {requires}\n\n"
        f"[world]\n"
        f'start = "2026-10-14T09:00:00-07:00"\n'
        f"{world_block}\n"
        f"[[turns]]\n"
        f'at = "+0m"\n'
        f"say = {_toml_str(clean_prompt)}\n\n"
        f"[caps]\n"
        f"turns = 1\n"
        f"tool_calls = 8\n"
        f"model_calls = 10\n"
        f"wall_clock_sec = 120\n\n"
        f"{check_block}\n"
        f"[references]\n"
        f"good = {_toml_str(f'{cand_id}.good.json')}\n"
        f"bad = {_toml_str(f'{cand_id}.bad.json')}\n"
    )
    return toml_text, good_ref, bad_ref, intended, needs_human


def _llm_draft(
    inc: IncidentSignal,
    *,
    evidence: dict[str, Any],
    cand_id: str,
    run_tag: str,
    cand_dir: Path,
    llm: LLMConfig,
    attempts: int,
) -> dict[str, Any]:
    """Ask the LLM for a draft, validate it, write it and pre-verify it, retrying with feedback.

    Returns {"llm": provenance, "written": bool, "verification": ..., "intended_check": ...,
    "validation": {...}}. Nothing is written unless the draft passed schema validation, the
    built-in-kinds allowlist and PII lint.
    """
    prov: dict[str, Any] = {**llm.describe(), "attempts": [], "outcome": "rejected"}
    feedback: list[str] | None = None
    best: dict[str, Any] = {
        "written": False,
        "verification": None,
        "intended_check": "",
        "validation": {"ok": False, "errors": []},
    }
    for _ in range(max(1, attempts)):
        user_msg = build_user_message(evidence, feedback)
        messages = [{"role": "user", "content": user_msg}]
        att: dict[str, Any] = {"prompt_sha256": prompt_hash(SYSTEM_PROMPT, messages, llm.model)}
        prov["attempts"].append(att)
        # Outbound gate: the full prompt must lint clean, or the LLM is not called at all.
        outbound = pii_lint(SYSTEM_PROMPT + "\n" + user_msg)
        if outbound:
            att["errors"] = [
                "outbound prompt failed PII lint; LLM not called: "
                + "; ".join(sorted({i.split(":")[0] for i in outbound}))
            ]
            if not best["written"]:  # keep the record of an earlier draft that is on disk
                best["validation"] = {"ok": False, "errors": att["errors"]}
            if not best["written"]:
                prov["outcome"] = "not_called"
            break
        try:
            reply = llm_complete(llm, SYSTEM_PROMPT, messages)
        except LLMError as exc:
            att["errors"] = [f"LLM call failed: {exc}"[:500]]
            if not best["written"]:  # keep the record of an earlier draft that is on disk
                best["validation"] = {"ok": False, "errors": att["errors"]}
            break
        att["served_model"] = reply["model"]
        att["response_sha256"] = hashlib.sha256(reply["text"].encode("utf-8")).hexdigest()
        try:
            doc = parse_llm_json(reply["text"])
        except ValueError as exc:
            att["errors"] = [str(exc)]
            feedback = att["errors"]
            if not best["written"]:  # keep the record of an earlier draft that is on disk
                best["validation"] = {"ok": False, "errors": att["errors"]}
            continue
        draft, errors = validate_draft(doc, default_family=inc.suggested_family)
        files: dict[str, str] = {}
        if not errors:
            try:
                toml_text = render_scenario_toml(cand_id=cand_id, run_tag=run_tag, draft=draft)
                tomllib.loads(toml_text)
                if _has_script_check(toml_text):
                    errors.append("script checks are forbidden in mined scenarios")
                files = {
                    f"{cand_id}.toml": toml_text,
                    f"{cand_id}.good.json": json.dumps(
                        render_reference(draft["good_steps"]), indent=2, ensure_ascii=False
                    ),
                    f"{cand_id}.bad.json": json.dumps(
                        render_reference(draft["bad_steps"]), indent=2, ensure_ascii=False
                    ),
                }
            except Exception as exc:
                errors.append(f"draft could not be rendered as a scenario: {exc}"[:300])
        pii = [_generic_issue(i) for i in _lint_files(files)] if files and not errors else []
        if pii:
            errors.append(
                "generated files failed PII lint (use invented data and .test email domains): "
                + "; ".join(sorted(set(pii)))
            )
        if errors:
            att["errors"] = errors[:30]
            feedback = errors
            if not best["written"]:  # keep the record of an earlier draft that is on disk
                best["validation"] = {"ok": False, "errors": att["errors"]}
            continue

        cand_dir.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (cand_dir / name).write_text(body, encoding="utf-8")
        # Schema check with the real loader before replaying.
        try:
            load_scenario(cand_dir / f"{cand_id}.toml")
        except Exception as exc:
            att["errors"] = [f"scenario failed schema validation: {exc}"[:400]]
            feedback = att["errors"]
            for name in files:
                (cand_dir / name).unlink(missing_ok=True)
            best = {**best, "written": False, "validation": {"ok": False, "errors": att["errors"]}}
            continue
        ver = verify_candidate(cand_dir, cand_id, draft["intended_check"])
        att["verified"] = ver["ok"]
        best = {
            "written": True,
            "verification": ver,
            "intended_check": draft["intended_check"],
            "validation": {"ok": True, "errors": []},
            "family": draft["family"],
        }
        prov["served_model"] = reply["model"]
        prov["prompt_sha256"] = att["prompt_sha256"]
        if ver["ok"]:
            prov["outcome"] = "accepted"
            break
        prov["outcome"] = "unverified"
        feedback = _verification_feedback(ver)
        att["errors"] = feedback
    if not best["written"]:
        # A rejected attempt may have left files from an earlier, unverified attempt: none were kept.
        for name in (f"{cand_id}.toml", f"{cand_id}.good.json", f"{cand_id}.bad.json"):
            (cand_dir / name).unlink(missing_ok=True)
    best["llm"] = prov
    return best


def _build_staged_bundle(
    inc: IncidentSignal,
    *,
    cand_id: str,
    staging_dir: Path,
    run_ctx: NormalizedRun | None = None,
    llm: LLMConfig | None = None,
    llm_attempts: int = 2,
) -> dict[str, Any]:
    clean_prompt = scrub_pii(inc.user_prompt)
    clean_summary = scrub_pii(inc.summary)
    clean_bad = scrub_pii(inc.bad_reply or "I checked and completed your request.")
    run_tag = mined_run_tag(inc.run_id)
    evidence = build_evidence(inc, run_ctx, scrub_pii)
    cand_dir = staging_dir / cand_id

    meta: dict[str, Any] = {
        "id": cand_id,
        "signal_kind": inc.signal_kind,
        "signal": {
            "kind": inc.signal_kind,
            "summary": clean_summary,
            "family": inc.suggested_family,
            "tool": scrub_pii(inc.tool_name),
            "details": _scrub_json_obj(inc.details),
        },
        "source_run": run_tag,
        "evidence": evidence,
        "draft_source": "skeleton",
        "needs_human_assertions": True,
        "intended_check": "",
        "llm": None,
        "validation": None,
        "verification": None,
        "verified": False,
        "good_verdict": None,
        "bad_verdict": None,
        "unverified_reason": "",
    }
    evidence_issues = pii_lint(json.dumps(evidence, ensure_ascii=False))
    if evidence_issues:
        return {
            "id": cand_id,
            "status": "rejected_pii",
            "issues": [f"evidence: {_generic_issue(i)}" for i in evidence_issues],
        }

    llm_result: dict[str, Any] | None = None
    if inc.signal_kind != "tool_loop" and llm is not None:
        llm_result = _llm_draft(
            inc,
            evidence=evidence,
            cand_id=cand_id,
            run_tag=run_tag,
            cand_dir=cand_dir,
            llm=llm,
            attempts=llm_attempts,
        )
        meta["llm"] = llm_result["llm"]
        meta["validation"] = llm_result["validation"]

    if llm_result is not None and llm_result["written"]:
        ver = llm_result["verification"] or {}
        meta.update(
            draft_source="llm",
            needs_human_assertions=False,
            intended_check=llm_result["intended_check"],
            verification=ver,
            verified=bool(ver.get("ok")),
            good_verdict=ver.get("good_verdict"),
            bad_verdict=ver.get("bad_verdict"),
        )
        if llm_result.get("family"):
            meta["signal"]["drafted_family"] = llm_result["family"]
    else:
        toml_text, good_ref, bad_ref, intended, needs_human = _skeleton_bundle(
            inc,
            cand_id=cand_id,
            run_tag=run_tag,
            clean_prompt=clean_prompt,
            clean_summary=clean_summary,
            clean_bad=clean_bad,
        )
        try:
            tomllib.loads(toml_text)
        except Exception as exc:
            return {"id": cand_id, "status": "invalid_toml", "error": str(exc)}
        if _has_script_check(toml_text):
            return {
                "id": cand_id,
                "status": "rejected_unsafe_check",
                "reason": "script checks forbidden in staging",
            }
        files = {
            f"{cand_id}.toml": toml_text,
            f"{cand_id}.good.json": json.dumps(good_ref, indent=2, ensure_ascii=False),
            f"{cand_id}.bad.json": json.dumps(bad_ref, indent=2, ensure_ascii=False),
        }
        issues = _lint_files(files)
        if issues:
            return {"id": cand_id, "status": "rejected_pii", "issues": issues}
        cand_dir.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (cand_dir / name).write_text(body, encoding="utf-8")
        meta.update(
            draft_source="deterministic" if not needs_human else "skeleton",
            needs_human_assertions=needs_human,
            intended_check=intended,
        )
        if not needs_human:
            ver = verify_candidate(cand_dir, cand_id, intended)
            meta.update(
                verification=ver,
                verified=bool(ver.get("ok")),
                good_verdict=ver.get("good_verdict"),
                bad_verdict=ver.get("bad_verdict"),
            )

    if meta["needs_human_assertions"]:
        if meta["llm"]:
            reasons = (meta["validation"] or {}).get("errors") or ["LLM draft rejected"]
            meta["unverified_reason"] = (
                "LLM draft rejected, skeleton kept: " + "; ".join(reasons)[:600]
            )
        else:
            meta["unverified_reason"] = (
                "no deterministic invariant for this signal and no LLM configured: checks must be written by hand"
            )
    elif not meta["verified"]:
        meta["unverified_reason"] = (
            "; ".join(_verification_feedback(meta["verification"] or {}))[:600]
            or "pre-verification failed"
        )
    else:
        meta["files_sha256"] = files_digest(cand_dir, cand_id)

    cand_text = json.dumps(meta, indent=2, ensure_ascii=False)
    cand_issues = pii_lint(cand_text)
    if cand_issues:
        shutil.rmtree(cand_dir, ignore_errors=True)
        return {
            "id": cand_id,
            "status": "rejected_pii",
            "issues": [f"candidate.json: {_generic_issue(i)}" for i in cand_issues],
        }
    (cand_dir / "candidate.json").write_text(cand_text, encoding="utf-8")

    if meta["needs_human_assertions"]:
        status = "draft_needs_assertions"
    elif meta["verified"]:
        status = "staged"
    else:
        status = "failed_precheck"
    return {"status": status, **meta}


def mine_traces_to_staging(
    traces_path: Path,
    *,
    scenarios_dir: Path,
    staging_dir: Path | None = None,
    llm: LLMConfig | None = None,
    llm_attempts: int = 2,
    outlier_policy: OutlierPolicy | None = None,
    runs: list[NormalizedRun] | None = None,
) -> dict[str, Any]:
    """Mine traces into scenarios/staging/. Pass `llm` explicitly to enable LLM drafting; nothing here reads the environment.

    `runs` replaces reading `traces_path` when the caller already ingested them (for example from an agent's own database).
    """
    s_dir = staging_dir or (scenarios_dir / "staging")
    s_dir.mkdir(parents=True, exist_ok=True)
    existing = load_scenarios(scenarios_dir, include_staging=True)
    if runs is None:
        runs = ingest_traces(traces_path)
    run_by_id = {r.run_id: r for r in runs}
    incidents = detect_incidents(runs, policy=outlier_policy)

    staged: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    batch_tokens: list[tuple[str, set[str]]] = []
    seq = 1
    # LLM drafts invent their own names, so text similarity misses a re-mined run: match the source tag first.
    mined_sources = {
        src: sc.id for sc in existing for src in sc.sources if src.startswith("mined:")
    }
    for inc in incidents:
        dup = mined_sources.get(f"mined:{mined_run_tag(inc.run_id)}") or find_duplicate_scenario(
            inc, existing
        )
        cand_toks = _tokens(f"{inc.summary} {inc.user_prompt}")
        if dup is None and cand_toks:
            for prev_id, prev_toks in batch_tokens:
                if (len(cand_toks & prev_toks) / len(cand_toks | prev_toks)) >= 0.55:
                    dup = prev_id
                    break
        if dup:
            duplicates.append(
                {
                    "run_id": scrub_pii(inc.run_id),
                    "duplicate_of": dup,
                    "summary": scrub_pii(inc.summary),
                }
            )
            continue
        safe_run_tag = re.sub(r"[^A-Za-z0-9_-]", "", inc.run_id)[:6] or "run"
        digest = hashlib.sha256(
            f"{inc.run_id}:{inc.signal_kind}:{inc.summary}".encode()
        ).hexdigest()[:4]
        cand_id = f"STG-{inc.suggested_family[:1].upper()}{seq}-{safe_run_tag}-{digest}"
        seq += 1
        try:
            res = _build_staged_bundle(
                inc,
                cand_id=cand_id,
                staging_dir=s_dir,
                run_ctx=run_by_id.get(inc.run_id),
                llm=llm,
                llm_attempts=llm_attempts,
            )
        except Exception as exc:  # isolate: one candidate's failure never aborts the batch
            res = {"id": cand_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
        staged.append(res)
        if cand_toks:
            batch_tokens.append((cand_id, cand_toks))

    counts: dict[str, int] = {}
    for r in staged:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    if llm is None:
        llm_info: dict[str, Any] = {
            "enabled": False,
            "note": "No LLM configured: only tool_loop signals get finished, pre-verified scenarios; "
            "other signals are staged as skeleton drafts that need hand-written checks. "
            "Set PA_EVAL_MINE_LLM_API_KEY (or --llm-base-url for a keyless endpoint) to draft them automatically.",
        }
    else:
        llm_info = {
            "enabled": True,
            **llm.describe(),
            "attempts_per_candidate": max(1, llm_attempts),
        }
    return {
        "runs_scanned": len(runs),
        "incidents_detected": len(incidents),
        "signals": sorted({i.signal_kind for i in incidents}),
        "status_counts": counts,
        "llm": llm_info,
        "staged": staged,
        "duplicates": duplicates,
    }
