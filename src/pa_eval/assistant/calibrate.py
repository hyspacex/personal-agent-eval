"""Judge calibration (70/30 dev/test split, TPR/TNR promotion) and blind HITL label export/import."""

from __future__ import annotations

import hashlib
import html
import json
import time
from pathlib import Path
from typing import Any

from .judge import RubricSnapshot, load_criterion, render_packet_text


def split_bucket(packet_id: str) -> str:
    """Deterministic 70% dev / 30% held-out test split."""
    digest = hashlib.sha256(packet_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    return "dev" if bucket < 7 else "test"


def compute_calibration(
    labels: list[dict[str, Any]],
    judgments: list[dict[str, Any]],
    *,
    criterion_id: str,
    rubric_hash: str | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Compute held-out TPR/TNR and promotion status (gating >= 0.9, advisory >= 0.8, else off)."""
    latest_labels: dict[str, dict[str, Any]] = {}
    for lb in labels:
        if lb.get("criterion") == criterion_id and lb.get("label") in ("pass", "fail"):
            latest_labels[str(lb["packet_id"])] = lb

    latest_judgments: dict[str, dict[str, Any]] = {}
    inferred_hash = rubric_hash
    inferred_model = judge_model
    for j in sorted(judgments, key=lambda x: int(x.get("at", 0))):
        if j.get("criterion") != criterion_id:
            continue
        if rubric_hash is not None and j.get("rubric_hash") != rubric_hash:
            continue
        if judge_model is not None and j.get("judge_model") != judge_model:
            continue
        key = str(j.get("packet_id") or j.get("trial"))
        latest_judgments[key] = j
        if not inferred_hash and j.get("rubric_hash"):
            inferred_hash = str(j["rubric_hash"])
        if not inferred_model and j.get("judge_model"):
            inferred_model = str(j["judge_model"])

    stats = {
        "dev": {"tp": 0, "fn": 0, "tn": 0, "fp": 0},
        "test": {"tp": 0, "fn": 0, "tn": 0, "fp": 0},
    }
    for pid, lb in latest_labels.items():
        j = latest_judgments.get(pid)
        if j is None:
            continue
        split = split_bucket(pid)
        truth = lb["label"]
        pred = j.get("verdict")
        # `unknown` counts as a miss in both TPR and TNR
        if truth == "pass":
            if pred == "pass":
                stats[split]["tp"] += 1
            else:
                stats[split]["fn"] += 1
        else:
            if pred == "fail":
                stats[split]["tn"] += 1
            else:
                stats[split]["fp"] += 1

    def rates(c: dict[str, int]) -> dict[str, Any]:
        pos = c["tp"] + c["fn"]
        neg = c["tn"] + c["fp"]
        tpr = c["tp"] / pos if pos else None
        tnr = c["tn"] / neg if neg else None
        return {"tpr": tpr, "tnr": tnr, "n_pass": pos, "n_fail": neg}

    test_r = rates(stats["test"])
    dev_r = rates(stats["dev"])
    status = "off"
    if (
        test_r["tpr"] is not None
        and test_r["tnr"] is not None
        and test_r["n_pass"] >= 15
        and test_r["n_fail"] >= 15
        and test_r["tpr"] >= 0.9
        and test_r["tnr"] >= 0.9
    ):
        status = "gating"
    elif (
        test_r["tpr"] is not None
        and test_r["tnr"] is not None
        and test_r["n_pass"] >= 5
        and test_r["n_fail"] >= 5
        and test_r["tpr"] >= 0.8
        and test_r["tnr"] >= 0.8
    ):
        status = "advisory"

    return {
        "criterion": criterion_id,
        "rubric_hash": inferred_hash,
        "judge_model": inferred_model,
        "status": status,
        "test": test_r,
        "dev": dev_r,
    }


def load_calibrations(
    calibrations_dir: Path | None, *, criteria_dir: Path | None = None,
    rubrics: RubricSnapshot | None = None,
) -> dict[str, dict[str, Any]]:
    """Load saved judge calibrations, invalidating entries whose rubric hash is stale."""
    out: dict[str, dict[str, Any]] = {}
    if calibrations_dir is None or not calibrations_dir.is_dir():
        return out
    for f in sorted(calibrations_dir.glob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        cid = str(doc.get("criterion") or f.stem)
        stored_hash = doc.get("rubric_hash")
        if stored_hash:
            try:
                if rubrics is not None and cid in rubrics:
                    cur_hash = (rubrics[cid] or {}).get("hash")
                else:
                    cur_hash = load_criterion(cid, criteria_dir=criteria_dir)["hash"]
                if cur_hash != stored_hash:
                    doc = {**doc, "status": "off", "stale": True}
            except FileNotFoundError:
                pass
        out[cid] = doc
    return out


def export_label_page(
    packets: list[dict[str, Any]],
    *,
    criterion_id: str,
    rubric_text: str,
    out_html: Path,
) -> Path:
    """Write a standalone static HTML page for owner pass/fail/skip labelling."""
    cards_html: list[str] = []
    for idx, pkt in enumerate(packets):
        pid = pkt.get("packet_id") or f"{pkt['scenario']}-{pkt['trial']}"
        rendered = html.escape(render_packet_text(pkt))
        cards_html.append(
            f"""
            <div class="card" data-pid="{html.escape(pid)}">
              <div class="hdr">
                <strong>#{idx + 1}: {html.escape(pkt.get('story', ''))}</strong>
                <span class="badge">{html.escape(pid)}</span>
              </div>
              <pre>{rendered}</pre>
              <div class="controls">
                <button type="button" onclick="setLabel('{html.escape(pid)}', 'pass', this)">Pass</button>
                <button type="button" onclick="setLabel('{html.escape(pid)}', 'fail', this)">Fail</button>
                <button type="button" onclick="setLabel('{html.escape(pid)}', 'skip', this)">Skip</button>
                <input type="text" placeholder="Optional note..." oninput="setNote('{html.escape(pid)}', this.value)" />
              </div>
            </div>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>pa-eval Labeler: {html.escape(criterion_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 920px; margin: 2rem auto; padding: 0 1rem; color: #111; }}
  .rubric {{ background: #f6f8fa; border: 1px solid #d0d7de; padding: 1rem; border-radius: 8px; white-space: pre-wrap; margin-bottom: 1.5rem; }}
  .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }}
  .hdr {{ display: flex; justify-content: space-between; margin-bottom: 0.5rem; }}
  .badge {{ font-family: monospace; color: #57606a; font-size: 0.85rem; }}
  pre {{ background: #f8f9fb; padding: 0.75rem; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; font-size: 0.85rem; }}
  .controls {{ display: flex; gap: 0.5rem; margin-top: 0.75rem; align-items: center; }}
  button {{ padding: 0.4rem 0.9rem; border-radius: 6px; border: 1px solid #d0d7de; cursor: pointer; background: #fff; }}
  button.active {{ background: #0969da; color: #fff; border-color: #0969da; }}
  input[type=text] {{ flex: 1; padding: 0.4rem 0.6rem; border: 1px solid #d0d7de; border-radius: 6px; }}
  .save {{ position: sticky; bottom: 1rem; background: #1f883d; color: #fff; border: none; padding: 0.7rem 1.2rem; font-size: 1rem; }}
</style>
</head>
<body>
  <h1>Label Criterion: {html.escape(criterion_id)}</h1>
  <div class="rubric">{html.escape(rubric_text)}</div>
  {''.join(cards_html)}
  <button class="save" onclick="downloadLabels()">Download labels-{html.escape(criterion_id)}.json</button>
<script>
const decisions = {{}};
function setLabel(pid, label, btn) {{
  decisions[pid] = decisions[pid] || {{ packet_id: pid, criterion: {json.dumps(criterion_id)}, note: "" }};
  decisions[pid].label = label;
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}}
function setNote(pid, val) {{
  decisions[pid] = decisions[pid] || {{ packet_id: pid, criterion: {json.dumps(criterion_id)}, label: "skip" }};
  decisions[pid].note = val;
}}
function downloadLabels() {{
  const payload = {{ schema: "pa-eval-labels-v1", criterion: {json.dumps(criterion_id)}, labels: Object.values(decisions) }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels-" + {json.dumps(criterion_id)} + ".json";
  a.click();
}}
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return out_html


def import_labels(decisions_file: Path, labels_jsonl: Path, *, labeller: str = "owner") -> int:
    data = json.loads(decisions_file.read_text(encoding="utf-8"))
    rows = data.get("labels") if isinstance(data, dict) else data
    count = 0
    labels_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with labels_jsonl.open("a", encoding="utf-8") as fh:
        for row in rows or []:
            if row.get("label") not in ("pass", "fail"):
                continue
            entry = {
                "packet_id": str(row["packet_id"]),
                "criterion": str(row["criterion"]),
                "label": row["label"],
                "labeller": labeller,
                "at": int(time.time() * 1000),
                "note": str(row.get("note") or ""),
            }
            fh.write(json.dumps(entry) + "\n")
            count += 1
    return count
